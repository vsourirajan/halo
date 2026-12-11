"""One organization's episode: the CEO and its hires, each running its own conversation against the shared policy as a
task on the episode's loop, the board and archive between them, the derived-latency deadline, and the shared task
episode every agent's task-tool calls step."""

import asyncio
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal

from halo.config_validation import present
from halo.environments.environment_base import build_action_message
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY
from halo.environments.episodes.messages import (
    EnvStep,
    Message,
    ReasoningCarryScope,
    Trajectory,
    engine_view,
    truncate_text,
)
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.organizations import mandates, toolbox
from halo.environments.organizations.board import (
    FULL,
    Archive,
    Delivery,
    MessageBoard,
    OrganizationError,
    attachment_note,
    require_handle,
)
from halo.environments.organizations.clock import AgentClock, LatencyRates, new_prompt_tokens
from halo.environments.organizations.compaction import (
    SUMMARY_HEADER,
    SUMMARY_PROMPT,
    CompactionSettings,
    elide_old_tool_results,
    message_chars,
    render_for_summary,
    split_for_summary,
)
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import (
    EpisodeDispatcher,
    TurnGeneration,
    TurnRequest,
    describe_exception,
    step_context_from_generation,
)
from halo.environments.rollouts.token_carry import TokenCarry
from halo.environments.tools.accounting import SUCCESSFUL_TOOL_CALLS_KEY, TOTAL_TOOL_CALLS_KEY
from halo.environments.tools.definitions import NativeToolCall, ToolArgumentError
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

CEO = "ceo"
SELF_CHANNEL = "self"
PLAN_PATH = "plan.md"
# Turns the CEO keeps once the task has ended, to file the exit reviews.
REVIEW_TURNS = 6
_RESERVED_HANDLES = frozenset({CEO, SELF_CHANNEL})
_DEFAULT_READ_LIMIT = 20
_MAX_READ_LIMIT = 50
_SEARCH_HITS = 20
_TRACE_MESSAGE_CHARS = 2000
_SNIPPET_CHARS = 200
_MAX_EMOJI_CHARS = 16
_COMMUNICATION_TOOLS = frozenset({toolbox.POST, toolbox.SEND, toolbox.REPORT, toolbox.REACT})
# Every event count an organization logs, each from zero, so a mean over episodes reads the ones that had none too.
EVENT_COUNTS = (
    "posts",
    "messages",
    "reports",
    "reactions",
    "waits",
    "quiescence_wakes",
    "channel_reads",
    "trace_reads",
    "searches",
    "archive_writes",
    "plans",
    "compactions",
    "elisions",
    "communication_turns",
    "malformed_call_turns",
    "failed_call_turns",
    "cut_turns",
    "empty_turns",
    "lost_turns",
    "reviews",
    "specialist_exits",
)

AgentState = Literal["running", "parked", "idle", "stopped"]
EndReason = Literal["answered", "deadline", "task_ended", "turn_limit", "output_budget", "lost_turn"]
END_REASONS: dict[EndReason, str] = {
    "answered": "the CEO answered",
    "deadline": "the deadline passed",
    "task_ended": "the task environment ended the episode",
    "turn_limit": "the turn limit was reached",
    "output_budget": "the output budget was spent",
    "lost_turn": "the CEO's turn was lost",
}


@dataclass(frozen=True)
class OrganizationSettings:
    """The rules every organization of an environment plays under; ``max_turns`` caps the turns of all its agents
    together, ``max_agent_turns`` each one's. ``task_shares_state``: the task's tools act on state other agents' calls
    change, so each task step waits for the clock of the one before it."""

    rates: LatencyRates
    max_agent_turns: int
    max_turns: int
    max_tool_calls_per_turn: int
    max_observation_chars: int
    carry_reasoning: bool
    exit_reviews: bool
    preview_chars: int
    task_shares_state: bool = True
    compaction: CompactionSettings | None = None
    carry_reasoning_scope: ReasoningCarryScope = "last"


@dataclass(eq=False)
class OrgAgent:
    """One agent: ``trace`` holds every message it read or wrote and ``trace_clocks`` its clock at each, ``context``
    what its next request sends (compaction rewrites it), ``window`` the ids the engine holds prefilled for it
    (``None`` where the engine returns none), ``carry`` its last turn's ids for the next request to continue.
    ``stopped`` is final."""

    name: str
    role: str
    description: str
    task_tools: frozenset[str]
    clock: AgentClock = field(default_factory=AgentClock)
    trace: list[Message] = field(default_factory=list)
    trace_clocks: list[AgentClock] = field(default_factory=list)
    context: list[Message] = field(default_factory=list)
    carry: TokenCarry = field(default_factory=TokenCarry)
    inbox: list[Delivery] = field(default_factory=list)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    state: AgentState = "running"
    stop_reason: str | None = None
    fired: bool = False
    review: dict[str, Any] | None = None
    turns: int = 0
    review_turns: int = 0
    generated: int = 0
    hired_at: float = 0.0
    window: list[int] | None = field(default_factory=list)
    window_tokens: int = 0
    # The CEO's quiescence marker counts these, then zeroes them.
    turns_unseen: int = 0
    trace_cursors: dict[str, int] = field(default_factory=dict)
    todos: list[dict[str, str]] = field(default_factory=list)


def _split_task_prompt(observation: list[dict[str, Any]]) -> tuple[str | None, str]:
    """The task environment's opening messages as its instructions (the system turns) and the statement (the rest)."""
    instructions = "\n\n".join(m["content"] for m in observation if m["role"] == "system" and m["content"])
    statement = "\n\n".join(m["content"] for m in observation if m["role"] != "system" and m["content"])
    return instructions or None, statement


def _string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ToolArgumentError(f"{name} must be a list of strings, got {value!r}")
    return value


def _bounded_int(value: Any, name: str, low: int, high: int | None = None) -> int:
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        bounds = f"from {low} to {high}" if high is not None else f"of at least {low}"
        raise ToolArgumentError(f"{name} must be an integer {bounds}, got {value!r}")
    return value


def _render_trace_message(message: Message) -> str:
    parts = [f"{message.role}: {message.content}"]
    if message.thinking:
        parts.append(f"(reasoning) {message.thinking}")
    if message.tool_calls:
        parts.append(f"(tool calls) {message.tool_calls}")
    return truncate_text(" ".join(parts), _TRACE_MESSAGE_CHARS)


def _catch_up(reader: OrgAgent, clocks: Iterable[AgentClock]) -> None:
    """What the reader pulled was written at ``clocks``: reading it waits for the latest."""
    for clock in clocks:
        reader.clock.catch_up(clock)


class Organization:
    """One episode's roster, board, archive and clocks. Every agent runs as a task on the episode's loop, so a
    coordination call reads and writes this state between two awaits, never across one."""

    def __init__(
        self,
        settings: OrganizationSettings,
        *,
        budget: int,
        time_cap_seconds: float,
        task: EpisodeDispatcher,
        task_id: int,
        task_step: EnvStep,
        task_tools: list[dict[str, Any]],
        context: dict[str, Any] | None,
        effort: EpisodeEffort,
        request_turn: TurnRequest,
        rollout: RolloutConfig,
        keep_lost: Callable[[Exception], bool],
    ):
        self.settings = settings
        self.budget = budget
        self.time_cap_seconds = time_cap_seconds
        self.task_trajectory: Trajectory = task_step.trajectory
        self.board = MessageBoard(settings.preview_chars)
        self.archive = Archive()
        self.roster: dict[str, OrgAgent] = {}
        self.plan_mode = budget > 0
        self.terminated: EndReason | None = None
        self.reviewing = False
        self.turns: list[TurnGeneration] = []
        self.generated = 0
        self.total_turns = 0
        # Reserved before each turn is sampled, so turns sampled at once never pass max_turns.
        self._turns_started = 0
        # The CEO's lost turn alone: a specialist's ends that specialist, not the episode.
        self.lost_turn: Exception | None = None
        self.final_answer: str | None = None
        self.malformed_tokens = 0
        self.failed_tokens = 0
        self.peak_team = 0
        self.counts: Counter[str] = Counter()
        self._task, self._task_id = task, task_id
        self._task_tools = {tool["function"]["name"]: tool for tool in task_tools}
        # The task episode is the organization's shared workspace: a step reads the state the last one left.
        self._task_clock = AgentClock()
        self._context = context
        self._effort, self._request_turn, self._rollout, self._keep_lost = effort, request_turn, rollout, keep_lost
        self._queued: list[OrgAgent] = []
        self._end_clock: AgentClock | None = None
        self._task_lock = asyncio.Lock()
        self._group: asyncio.TaskGroup | None = None
        self._task_instructions, self._task_statement = _split_task_prompt(task_step.observation)
        self._handlers = {
            toolbox.ENTER_PLAN_MODE: self._enter_plan_mode,
            toolbox.WRITE_PLAN: self._write_plan,
            toolbox.EXIT_PLAN_MODE: self._exit_plan_mode,
            toolbox.HIRE: self._hire,
            toolbox.FIRE: self._fire,
            toolbox.UPDATE_TOOLS: self._update_tools,
            toolbox.CREATE_CHANNELS: self._create_channels,
            toolbox.POST: self._post,
            toolbox.LIST_CHANNELS: self._list_channels,
            toolbox.VIEW_CHANNEL: self._view_channel,
            toolbox.SEARCH: self._search,
            toolbox.SUBSCRIBE: self._subscribe,
            toolbox.REACT: self._react,
            toolbox.SEND: self._send,
            toolbox.REPORT: self._report,
            toolbox.LIST_ARCHIVE: self._list_archive,
            toolbox.VIEW_ARCHIVE: self._view_archive,
            toolbox.WRITE_ARCHIVE: self._write_archive,
            toolbox.EDIT_ARCHIVE: self._edit_archive,
            toolbox.MOVE_ARCHIVE: self._move_archive,
            toolbox.TODO: self._todo,
        }
        self.ceo = OrgAgent(CEO, "CEO", "Runs the organization.", frozenset(self._task_tools))
        self._begin(
            self.ceo,
            [
                Message.system(mandates.ceo_mandate(budget, time_cap_seconds, self._task_instructions)),
                Message.user(self._task_statement),
            ],
        )

    async def run(self) -> None:
        """Until every agent has stopped. An agent's failure that ``keep_lost`` does not take cancels its teammates and
        raises."""
        try:
            async with asyncio.TaskGroup() as group:
                self._group = group
                self._spawn(self.ceo)
        except BaseExceptionGroup as failed:
            raise failed.exceptions[0] from None

    async def close_task(self) -> Trajectory:
        """The task trajectory, graded: closed truncated where the organization never ended it, stamped with the
        CEO's lost turn so the task prices no overflow on it."""
        if not self.task_trajectory.done:
            if self.lost_turn is not None:
                self.task_trajectory.info[EPISODE_ERROR_KEY] = describe_exception(self.lost_turn)
            self.task_trajectory = (await self._task.finalize_truncated([self._task_id]))[0].trajectory
        return self.task_trajectory

    def merged_trajectory(self) -> Trajectory:
        """Every agent's trace, the CEO's first and the hires' in the order they started: one trajectory, so every
        sampled turn of the organization trains on its one advantage."""
        trajectory = Trajectory(done=True)
        for agent in self.roster.values():
            for message in agent.trace:
                trajectory.add_message(message)
        return trajectory

    def metrics(self) -> dict[str, float]:
        specialists = [agent for agent in self.roster.values() if agent is not self.ceo]
        latest = self._end_clock or self._latest_clock()
        scores = [agent.review["score"] for agent in specialists if agent.review]
        metrics = {
            "budget": float(self.budget),
            "team_peak": float(self.peak_team),
            "hires": float(len(specialists)),
            "underhires": float(self.underhires),
            "derived_latency_s": latest.seconds,
            "critical_path_tokens": float(latest.critical_tokens),
            "output_tokens": float(self.generated),
            "turns": float(self.total_turns),
            "ceo_turns": float(self.ceo.turns),
            "unreviewed": float(sum(not agent.fired for agent in specialists)),
            **{f"ended_{reason}": float(self.terminated == reason) for reason in END_REASONS},
            **dict.fromkeys(EVENT_COUNTS, 0.0),
            **{key: float(value) for key, value in self.counts.items()},
        }
        if scores:
            metrics["review_score"] = sum(scores) / len(scores)
        if self.total_turns:
            metrics["communication_turn_frac"] = self.counts["communication_turns"] / self.total_turns
        return metrics

    @property
    def underhires(self) -> int:
        return max(self.budget - self.peak_team, 0)

    def terminate(self, reason: EndReason) -> None:
        """End the task, its latency read off the clocks as they stand; the CEO then fires each remaining specialist
        with an exit review, where reviews are on."""
        if self.terminated is not None:
            return
        self.terminated = reason
        self._end_clock = self._latest_clock()
        remaining = [agent.name for agent in self._team()]
        if self.settings.exit_reviews and remaining and self.ceo.state != "stopped":
            self.reviewing = True
            self.deliver(self.ceo, Delivery(mandates.review_notice(END_REASONS[reason], remaining)))
        for agent in self.roster.values():
            agent.wake.set()

    def deliver(self, recipient: OrgAgent, delivery: Delivery) -> None:
        if recipient.state == "stopped":
            return
        recipient.inbox.append(delivery)
        recipient.wake.set()

    def _spawn(self, agent: OrgAgent) -> None:
        self._group.create_task(self._live(agent))

    def _latest_clock(self) -> AgentClock:
        """The task's latency is its slowest agent's clock: the longest chain of dependent work."""
        return max((agent.clock for agent in self.roster.values()), key=lambda clock: clock.seconds).snapshot()

    def _begin(self, agent: OrgAgent, opening: list[Message]) -> None:
        agent.context = list(opening)
        agent.trace = list(opening)
        agent.trace_clocks = [agent.clock.snapshot() for _ in opening]
        self.roster[agent.name] = agent

    def _start(self, hire: OrgAgent, hirer: OrgAgent) -> None:
        hire.clock.catch_up(hirer.clock)
        hire.hired_at = hire.clock.seconds
        mandate = mandates.specialist_mandate(
            hire.name, hire.role, hire.description, self.time_cap_seconds, self._task_instructions
        )
        self._begin(hire, [Message.system(mandate), Message.user(mandates.specialist_briefing(self._task_statement))])
        self.peak_team = max(self.peak_team, len(self._team()))
        self._spawn(hire)

    def _team(self) -> list[OrgAgent]:
        """The specialists on the roster: hired and not fired."""
        return [agent for agent in self.roster.values() if agent is not self.ceo and not agent.fired]

    def _members(self) -> list[str]:
        return [agent.name for agent in self.roster.values() if agent.state != "stopped"]

    def _taken_handles(self) -> set[str]:
        return {*_RESERVED_HANDLES, *self.roster, *self.board.channels, *(hire.name for hire in self._queued)}

    async def _live(self, agent: OrgAgent) -> None:
        try:
            while self._continues(agent):
                if agent.state == "idle" and not await self._await_delivery(agent):
                    break
                agent.state = "running"
                await self._take_turn(agent)
        finally:
            self._stop(agent, agent.stop_reason or "its loop ended")

    def _continues(self, agent: OrgAgent) -> bool:
        """Whether the agent takes another turn; every limit that ends it stops it here, so no turn loop spins."""
        if agent.state == "stopped":
            return False
        if agent is self.ceo and self.reviewing:
            if not self._team():
                self._stop(agent, "the exit reviews are done")
            elif agent.review_turns >= REVIEW_TURNS or self._effort.turn_caps(agent.generated) is None:
                self._stop(agent, "its review turns are spent")
            return agent.state != "stopped"
        if self.terminated is not None:
            self._stop(agent, END_REASONS[self.terminated])
            return False
        reason = self._limit_reached(agent)
        if reason is None:
            return True
        if agent is self.ceo or (reason == "turn_limit" and self._turns_started >= self.settings.max_turns):
            self.terminate(reason)
            if agent is self.ceo and self.reviewing:
                return True
        self._stop(agent, END_REASONS[reason])
        return False

    def _limit_reached(self, agent: OrgAgent) -> EndReason | None:
        if self._turns_started >= self.settings.max_turns or agent.turns >= self.settings.max_agent_turns:
            return "turn_limit"
        if self._effort.turn_caps(agent.generated) is None:
            return "output_budget"
        if self.settings.rates.decodable_tokens(self.time_cap_seconds - agent.clock.seconds) < 2:
            return "deadline"
        return None

    def _turn_caps(self, agent: OrgAgent) -> dict[str, int | None] | None:
        """The episode's caps for the agent's next turn, the reply narrowed to what the agent can decode before the
        deadline (none once that is under two tokens); the CEO's exit reviews run past it."""
        caps = self._effort.turn_caps(agent.generated)
        if caps is None or (self.reviewing and agent is self.ceo):
            return caps
        tokens = self.settings.rates.decodable_tokens(self.time_cap_seconds - agent.clock.seconds)
        if tokens < 2:
            return None
        if tokens < caps["max_tokens"]:
            thinking = caps["max_thinking_tokens"]
            caps = {
                "max_tokens": tokens,
                "max_thinking_tokens": None if thinking is None else min(thinking, tokens - 1),
            }
        return caps

    def _stop(self, agent: OrgAgent, reason: str) -> None:
        """Final: a stopped agent takes no turn, holds no mail and reads nothing more."""
        if agent.state == "stopped":
            return
        agent.state = "stopped"
        agent.stop_reason = reason
        agent.inbox.clear()
        agent.wake.set()
        self._check_quiescence()

    async def _await_delivery(self, agent: OrgAgent) -> bool:
        """Whether a delivery arrived: ``False`` once the agent stopped or the task ended (the CEO's reviews aside),
        whatever its inbox holds."""
        while True:
            if agent.state == "stopped" or (
                self.terminated is not None and not (agent is self.ceo and self.reviewing)
            ):
                return False
            if agent.inbox:
                return True
            agent.wake.clear()
            self._check_quiescence()
            if not agent.inbox:
                await agent.wake.wait()

    def _check_quiescence(self) -> None:
        """Wake a waiting CEO with the quiescence marker once no specialist works and no message is on its way. The
        team fell quiet at its latest clock, so the marker carries that clock."""
        ceo = self.ceo
        if ceo.state != "parked" or ceo.inbox or self.terminated is not None:
            return
        team = self._team()
        if any(agent.state == "running" or agent.inbox for agent in team):
            return
        unseen = {agent.name: (agent.turns_unseen, agent.state) for agent in team}
        for agent in team:
            agent.turns_unseen = 0
        self.counts["quiescence_wakes"] += 1
        quiet_at = max((agent.clock for agent in team), key=lambda clock: clock.seconds, default=None)
        self.deliver(ceo, Delivery(mandates.quiescence_marker(unseen), quiet_at and quiet_at.snapshot()))

    def _drain(self, agent: OrgAgent) -> str:
        items, agent.inbox = agent.inbox, []
        _catch_up(agent, (item.sent_at for item in items if item.sent_at is not None))
        return mandates.updates([item.text for item in items])

    def _append(self, agent: OrgAgent, message: Message) -> None:
        agent.context.append(message)
        agent.trace.append(message)
        agent.trace_clocks.append(agent.clock.snapshot())

    def _note(self, agent: OrgAgent, text: str) -> None:
        self._append(agent, Message.user(text))

    async def _take_turn(self, agent: OrgAgent) -> None:
        if agent.inbox:
            self._note(agent, self._drain(agent))
        ended_before = self.terminated is not None
        caps = self._turn_caps(agent)
        if caps is None or not await self._compact(agent, caps) or self._interrupted(agent, ended_before):
            return
        caps = self._turn_caps(agent)
        if caps is None or not self._admit_turn():
            return
        tools = self._tool_schemas(agent)
        messages = self._view(agent)
        prefix = agent.carry.prefix_for(messages) if self._rollout.token_carry else None
        gen = await self._generate(agent, messages, caps, tools, prefix)
        if gen is None:
            return
        if self._rollout.token_carry:
            agent.carry.record(messages, gen.prompt_token_ids, gen.token_ids)
        self._charge_turn(agent, gen, ended_before)
        message = build_action_message(
            gen.text,
            step_context_from_generation(
                self._context,
                gen,
                thinking_cap=self._effort.thinking_cap,
                reasoning_end_token_id=self._rollout.reasoning_end_token_id,
                last_turn=self._effort.turn_caps(agent.generated) is None,
            ),
            self.settings.max_tool_calls_per_turn,
        )
        self._append(agent, message)
        unrun = self._unrun_reason(agent, ended_before)
        if unrun is not None:
            # Nothing of the turn ran, so it trains only on a negative advantage, as a refused one does.
            message.calls_rejected = True
            for call in message.tool_calls or ():
                self._append(agent, Message.tool(unrun, call.get("id") or "", call["function"]["name"]))
        elif message.tool_calls:
            offered = frozenset(tool["function"]["name"] for tool in tools)
            await self._run_calls(agent, message, gen.tokens, offered)
        elif gen.finish_reason in ENGINE_CUT_FINISH_REASONS:
            self.counts["cut_turns"] += 1
            self._note(agent, mandates.CUT_TURN_NOTE)
        elif not message.content.strip():
            message.empty = True
            self.counts["empty_turns"] += 1
            self._note(agent, mandates.EMPTY_TURN_NOTE)
        else:
            await self._close_turn(agent, message)

    def _interrupted(self, agent: OrgAgent, ended_before: bool) -> bool:
        """Whether the agent stopped, or the task ended, while it was compacting: its next turn waits for the loop."""
        return agent.state == "stopped" or (self.terminated is not None and not ended_before)

    def _admit_turn(self) -> bool:
        """Reserve one of the organization's ``max_turns`` before sampling a turn, ending the task once none is left;
        the CEO's exit reviews take none."""
        if self.reviewing:
            return True
        if self._turns_started >= self.settings.max_turns:
            self.terminate("turn_limit")
            return False
        self._turns_started += 1
        return True

    def _unrun_reason(self, agent: OrgAgent, ended_before: bool) -> str | None:
        """Why the turn just sampled runs nothing: its agent left, the task ended while it was sampled, or it finished
        past the deadline."""
        if agent.state == "stopped":
            return mandates.NOT_RUN_FIRED
        if self.terminated is not None and not ended_before:
            return mandates.NOT_RUN_ENDED
        if not self.reviewing and agent.clock.seconds > self.time_cap_seconds:
            return mandates.NOT_RUN_PAST_DEADLINE
        return None

    def _view(self, agent: OrgAgent) -> list[dict[str, Any]]:
        view = engine_view(agent.context, self.settings.carry_reasoning, self.settings.carry_reasoning_scope)
        return [m.to_dict(include_thinking=True) for m in view]

    async def _generate(
        self,
        agent: OrgAgent,
        messages: list[dict[str, Any]],
        caps: dict[str, int | None],
        tools: list[dict[str, Any]],
        prefix_token_ids: list[int] | None = None,
    ) -> TurnGeneration | None:
        """``None`` when ``keep_lost`` takes the failure: the agent stops, and the CEO's loss before the task ended ends
        it."""
        try:
            return await self._request_turn(
                messages,
                replace(self._rollout, **caps),
                self._effort,
                tools=tools,
                **present(prefix_token_ids=prefix_token_ids),
            )
        except Exception as exc:
            if not self._keep_lost(exc):
                raise
            # Stopped first, so a CEO whose turn ended the task is owed no exit reviews.
            self._stop(agent, f"its turn was lost: {describe_exception(exc)}")
            if agent is not self.ceo:
                self.counts["lost_turns"] += 1
            elif self.terminated is None:
                self.lost_turn = exc
                self.terminate("lost_turn")
            return None

    def _charge_turn(self, agent: OrgAgent, gen: TurnGeneration, ended_before: bool) -> None:
        """A turn its agent's stop discarded mid-flight moves no clock: the work never reaches the organization."""
        self.turns.append(gen)
        self.generated += gen.tokens
        self.total_turns += 1
        agent.generated += gen.tokens
        agent.turns += 1
        if agent is self.ceo and self.reviewing and ended_before:
            agent.review_turns += 1
        if agent is not self.ceo:
            agent.turns_unseen += 1
        prompt = gen.prompt_token_ids
        prompt_tokens = len(prompt) if prompt is not None else gen.prompt_tokens or 0
        if prompt is not None and agent.window is not None:
            new = new_prompt_tokens(agent.window, prompt)
        else:
            new = max(prompt_tokens - agent.window_tokens, 0)
        if agent.state != "stopped":
            agent.clock.advance(self.settings.rates.call_seconds(new, gen.tokens), gen.tokens)
        agent.window = None if prompt is None or gen.token_ids is None else [*prompt, *gen.token_ids]
        agent.window_tokens = prompt_tokens + gen.tokens

    def _tools_visible(self, agent: OrgAgent) -> bool:
        """Whether the agent holds its task tools: not in plan mode, and not once the task has ended."""
        return not self.reviewing and not (agent is self.ceo and self.plan_mode)

    def _held(self, agent: OrgAgent) -> tuple[str, ...]:
        return toolbox.held_tool_names(
            ceo=agent is self.ceo, budget=self.budget, plan_mode=self.plan_mode, reviewing=self.reviewing
        )

    def _tool_schemas(self, agent: OrgAgent) -> list[dict[str, Any]]:
        schemas = toolbox.tool_schemas(self._held(agent), list(self._task_tools))
        if self._tools_visible(agent):
            schemas += [schema for name, schema in self._task_tools.items() if name in agent.task_tools]
        return schemas

    async def _run_calls(self, agent: OrgAgent, message: Message, tokens: int, offered: frozenset[str]) -> None:
        """Organization calls run in order, the task calls step the task episode together, and a WaitForMessages
        resolves last, once the turn's own sends are out; results return in call order. A call naming no tool the
        turn's request offered is refused, one to a tool withdrawn since it was sampled fails, and a turn whose every
        call was refused is flagged ``calls_rejected``, so it never trains on a positive advantage."""
        calls = [NativeToolCall.from_openai_format(call) for call in message.tool_calls]
        held = set(self._held(agent))
        task_held = agent.task_tools if self._tools_visible(agent) else frozenset()
        results: list[str | None] = [None] * len(calls)
        refused: set[int] = set()
        task_indices: list[int] = []
        wait_index = None
        failed = False
        for index, call in enumerate(calls):
            if call.name not in offered:
                results[index] = f"Error: Unknown tool '{call.name}'. Available tools: {', '.join(sorted(offered))}"
                refused.add(index)
            elif call.name == toolbox.WAIT and call.name in held:
                if wait_index is None:
                    wait_index = index
                else:
                    results[index], failed = "Error: one WaitForMessages per turn; this one waited for nothing.", True
            elif call.name in held:
                try:
                    results[index] = self._run_organization_tool(agent, call)
                except ToolArgumentError as exc:
                    results[index] = f"Error: {exc}"
                    refused.add(index)
                except OrganizationError as exc:
                    results[index], failed = f"Error: {exc}", True
            elif call.name in task_held:
                task_indices.append(index)
            else:
                results[index], failed = f"Error: {call.name} was withdrawn before the call ran.", True
        notes: list[str] = []
        if task_indices:
            task_results, task_refused, task_failed, notes = await self._step_task(
                agent, message.content, [message.tool_calls[index] for index in task_indices]
            )
            for position, index in enumerate(task_indices):
                results[index] = task_results[position]
                if calls[index].id and calls[index].id in task_refused:
                    refused.add(index)
            failed = failed or task_failed
        if wait_index is not None:
            results[wait_index] = await self._wait(agent)
        cap = self.settings.max_observation_chars
        for call, result in zip(calls, results, strict=True):
            self._append(agent, Message.tool(truncate_text(result, cap) if cap else result, call.id, call.name))
        if notes:
            self._note(agent, "\n\n".join(notes))
        if any(call.name in _COMMUNICATION_TOOLS for call in calls):
            self.counts["communication_turns"] += 1
        if refused:
            message.refused_call_ids = tuple(calls[index].id for index in sorted(refused) if calls[index].id)
            message.calls_rejected = len(refused) == len(calls)
            self.malformed_tokens += tokens
            self.counts["malformed_call_turns"] += 1
        if failed:
            self.failed_tokens += tokens
            self.counts["failed_call_turns"] += 1

    def _run_organization_tool(self, agent: OrgAgent, call: NativeToolCall) -> str:
        handler = self._handlers[call.name]
        schema = toolbox.ORGANIZATION_TOOLS[call.name]
        arguments = replace(schema, handler=partial(handler, agent)).bind(call.arguments)
        return handler(agent, **arguments)

    async def _step_task(
        self, agent: OrgAgent, text: str, calls: list[dict[str, Any]]
    ) -> tuple[list[str], frozenset[str], bool, list[str]]:
        """One task step running ``calls``: each call's result (in order), the ids of those the task refused or did
        not know, whether any ran and failed, and the task's other replies."""
        async with self._task_lock:
            unrun = self._task_unrun_reason(agent)
            if unrun is not None:
                return [unrun] * len(calls), frozenset(), False, []
            before = len(self.task_trajectory.messages)
            info = self.task_trajectory.info
            total, successful = info.get(TOTAL_TOOL_CALLS_KEY, 0), info.get(SUCCESSFUL_TOOL_CALLS_KEY, 0)
            step = await self._task_step(agent, text, calls)
        added = step.trajectory.messages[before:]
        recorded = added[0] if added and added[0].role == "assistant" else None
        refused = frozenset(recorded.refused_call_ids if recorded is not None else ())
        replies = added[1:] if recorded is not None else added
        tool_replies = [reply.content for reply in replies if reply.role == "tool"]
        results = [
            tool_replies[index]
            if index < len(tool_replies)
            else f"Not run: the task runs at most {len(tool_replies)} tool calls per turn."
            for index in range(len(calls))
        ]
        info = step.trajectory.info
        unsuccessful = (
            info.get(TOTAL_TOOL_CALLS_KEY, 0) - total - (info.get(SUCCESSFUL_TOOL_CALLS_KEY, 0) - successful)
        )
        # The task books a refused call as an unsuccessful one: only the calls that ran can have failed.
        ran_failed = unsuccessful > len(refused)
        if step.done:
            self.terminate("task_ended")
        elif self.settings.task_shares_state and self._task_clock.seconds > self.time_cap_seconds:
            # The shared episode ran past the deadline, so no later step, the CEO's answer included, runs in time.
            self.terminate("deadline")
        notes = [reply.content for reply in replies if reply.role != "tool" and reply.content]
        return results, refused, ran_failed, notes

    def _task_unrun_reason(self, agent: OrgAgent) -> str | None:
        """Why the task step an agent's turn asks for does not run, read under the task lock: the agent left, the task
        ended, or the agent's clock, caught up to the task episode's where its tools share state, is past the
        deadline."""
        if agent.state == "stopped":
            return mandates.NOT_RUN_FIRED
        if self.terminated is not None:
            return mandates.NOT_RUN_ENDED
        if self.settings.task_shares_state:
            agent.clock.catch_up(self._task_clock)
        if agent.clock.seconds > self.time_cap_seconds:
            return mandates.NOT_RUN_PAST_DEADLINE
        return None

    async def _task_step(self, agent: OrgAgent, text: str, calls: list[dict[str, Any]]) -> EnvStep:
        """The caller holds the task lock: the task episode is one conversation, stepped one turn at a time. A step that
        runs calls charges its measured time as the agent's tool time, while grading an answer takes none; where the
        task's tools share state, the episode then carries the agent's clock to the next step."""
        gen = TurnGeneration(text=text, tool_calls=calls, reasoning="", tokens=0, finish_reason="stop")
        started = time.monotonic()
        step = (await self._task.step([self._task_id], [text], [step_context_from_generation(self._context, gen)]))[0]
        if calls:
            agent.clock.advance(time.monotonic() - started)
        if self.settings.task_shares_state:
            self._task_clock = agent.clock.snapshot()
        self.task_trajectory = step.trajectory
        return step

    async def _wait(self, agent: OrgAgent) -> str:
        self.counts["waits"] += 1
        if agent.state == "stopped":
            return mandates.NOT_RUN_FIRED
        agent.state = "parked"
        delivered = await self._await_delivery(agent)
        if agent.state == "stopped":
            return mandates.NOT_RUN_FIRED
        agent.state = "running"
        return self._drain(agent) if delivered else mandates.NOT_RUN_ENDED

    async def _close_turn(self, agent: OrgAgent, message: Message) -> None:
        """A turn without tool calls: the CEO's answers the task, a specialist's ends its turn until a message
        arrives, and its text reaches the CEO."""
        if agent is not self.ceo:
            agent.state = "idle"
            self.counts["specialist_exits"] += 1
            self.deliver(self.ceo, Delivery(f"{agent.name} ended its turn: {message.content}", agent.clock.snapshot()))
            self._check_quiescence()
            return
        if self.reviewing:
            self._note(agent, mandates.REVIEW_REMINDER)
            return
        async with self._task_lock:
            if self._task_unrun_reason(agent) is not None:
                # The answer reached a task that had ended, or a shared episode past the deadline: nothing ran.
                message.calls_rejected = True
                return
            before = len(self.task_trajectory.messages)
            step = await self._task_step(agent, message.content, [])
        if step.done:
            self.final_answer = message.content
            self.terminate("answered")
            return
        replies = [reply.content for reply in step.trajectory.messages[before + 1 :] if reply.content]
        self._note(agent, "\n\n".join(replies) or "The task took no answer; reply with it as a plain message.")

    async def _compact(self, agent: OrgAgent, caps: dict[str, int | None]) -> bool:
        """Elide or summarize the agent's context past its thresholds; ``False`` once the summary request was lost. The
        summary decodes within the turn's ``caps``, its deadline and output budget, and trains nothing; a summarized
        context is prefilled again in full."""
        settings = self.settings.compaction
        if settings is None or agent.window_tokens < settings.elide_tokens:
            return True
        if agent.window_tokens < settings.trigger_tokens:
            self.counts["elisions"] += elide_old_tool_results(agent.context)
            return True
        chars = sum(message_chars(message) for message in agent.context)
        split = split_for_summary(agent.context, settings.keep_tokens, agent.window_tokens / max(chars, 1))
        if split is None:
            return True
        pinned, older, kept = split
        request = [Message.system(SUMMARY_PROMPT).to_dict(), Message.user(render_for_summary(older)).to_dict()]
        thinking = settings.summary_tokens if self._effort.thinking_cap is not None else None
        limit = min(settings.summary_tokens + (thinking or 0), caps["max_tokens"])
        summary_caps = {
            "max_tokens": limit,
            "max_thinking_tokens": None if thinking is None else min(thinking, limit - 1),
        }
        gen = await self._generate(agent, request, summary_caps, [])
        if gen is None:
            return False
        self.generated += gen.tokens
        agent.generated += gen.tokens
        prompt_tokens = len(gen.prompt_token_ids) if gen.prompt_token_ids is not None else gen.prompt_tokens or 0
        if agent.state != "stopped":
            agent.clock.advance(self.settings.rates.call_seconds(prompt_tokens, gen.tokens), gen.tokens)
        agent.context = [*pinned, Message.user(SUMMARY_HEADER + gen.text), *kept]
        agent.trace.append(
            Message.user(f"[Context compacted: {len(older)} earlier messages summarized]\n\n{gen.text}")
        )
        agent.trace_clocks.append(agent.clock.snapshot())
        agent.window, agent.window_tokens = [], 0
        self.counts["compactions"] += 1
        return True

    # --- Organization tools: each takes the calling agent and the call's admitted arguments, returns its result, and
    # raises OrganizationError to refuse.

    def _enter_plan_mode(self, agent: OrgAgent) -> str:
        self.plan_mode = True
        return "In plan mode: write the plan, queue hires and create channels; ExitOrgPlanMode starts the hires."

    def _write_plan(self, agent: OrgAgent, content: str) -> str:
        self.archive.write(PLAN_PATH, content, agent.clock.snapshot())
        self.counts["plans"] += 1
        return f"Wrote {PLAN_PATH} ({len(content)} characters)."

    def _exit_plan_mode(self, agent: OrgAgent) -> str:
        if not self.plan_mode:
            raise OrganizationError("you are not in plan mode")
        self.plan_mode = False
        queued, self._queued = self._queued, []
        for hire in queued:
            self._start(hire, agent)
        started = ", ".join(hire.name for hire in queued)
        return f"Plan mode ended; {f'{started} started work' if queued else 'no hires were queued'}."

    def _hire(self, agent: OrgAgent, name: str, role: str, description: str, tools: list[str] | None = None) -> str:
        require_handle("agent", name)
        if name in self._taken_handles():
            raise OrganizationError(f"the handle {name!r} is taken")
        if len(self._team()) + len(self._queued) >= self.budget:
            raise OrganizationError(
                f"the team is full: at most {self.budget} specialists at a time; fire one to free a slot"
            )
        hire = OrgAgent(name, role, description, self._resolve_task_tools(tools))
        if self.plan_mode:
            self._queued.append(hire)
            return f"Queued {name} ({role}); it starts when you leave plan mode."
        self._start(hire, agent)
        return f"Hired {name} ({role}); it starts now."

    def _fire(
        self,
        agent: OrgAgent,
        name: str,
        delivered: str | None = None,
        shortfalls: str | None = None,
        category: str | None = None,
        score: Any = None,
    ) -> str:
        target = self._specialist(name)
        review = {"delivered": delivered, "shortfalls": shortfalls, "category": category, "score": score}
        missing = [field_ for field_, value in review.items() if value is None]
        if len(missing) == len(review):
            if self.reviewing:
                raise OrganizationError(
                    "the task has ended: give the exit review (delivered, shortfalls, category, score)"
                )
        elif missing:
            raise OrganizationError(
                f"an exit review needs delivered, shortfalls, category and score; missing: {', '.join(missing)}"
            )
        else:
            target.review = {**review, "score": _bounded_int(score, "score", 0, 10)}
            self.counts["reviews"] += 1
        target.fired = True
        self._stop(target, "fired")
        return f"{name} has left the organization."

    def _update_tools(self, agent: OrgAgent, name: str, tools: list[str]) -> str:
        target = self._specialist(name)
        target.task_tools = self._resolve_task_tools(_string_list(tools, "tools"))
        return f"{name} now holds the task tools: {', '.join(sorted(target.task_tools)) or 'none'}."

    def _create_channels(
        self, agent: OrgAgent, names: list[str], description: str | None = None, level: str = FULL
    ) -> str:
        names = _string_list(names, "names")
        if not names:
            raise ToolArgumentError("names must hold at least one channel")
        for name in names:
            require_handle("channel", name)
        taken = self._taken_handles()
        clashes = sorted({name for name in names if name in taken or names.count(name) > 1})
        if clashes:
            raise OrganizationError(f"channel names taken: {', '.join(clashes)}")
        for name in names:
            self.board.create_channel(name, description or "", level, agent.clock.snapshot())
        return f"Created {', '.join(f'#{name}' for name in names)}; every teammate starts at {level}."

    def _post(self, agent: OrgAgent, channel: str, content: str, attachments: list[str] | None = None) -> str:
        paths = self.archive.require_attachments(_string_list(attachments, "attachments"))
        post, receipt, deliveries = self.board.post(
            channel, agent.name, content, paths, self._members(), agent.clock.snapshot()
        )
        for name, delivery in deliveries:
            self.deliver(self.roster[name], delivery)
        self.counts["posts"] += 1
        return (
            f"Posted to #{channel.removeprefix('#')} as post {post.post_id}: {receipt.full} received it in full, "
            f"{receipt.preview} in preview, {receipt.muted} muted."
        )

    def _list_channels(self, agent: OrgAgent) -> str:
        channels = list(self.board.channels.values())
        # The listing shows each channel's description and post count, so it carries their writers' clocks.
        _catch_up(agent, (channel.created_at for channel in channels))
        _catch_up(agent, (post.sent_at for channel in channels for post in channel.posts))
        lines = [
            f"#{name} ({channel.level(agent.name)}; {self.board.unread(name, agent.name)} unread of "
            f"{len(channel.posts)}){f' — {channel.description}' if channel.description else ''}"
            for name, channel in self.board.channels.items()
        ]
        traces = ", ".join(agent_.name for agent_ in self.roster.values())
        return "\n".join([*(lines or ["No channels yet."]), f"Trace channels (read-only): {traces}, {SELF_CHANNEL}."])

    def _view_channel(self, agent: OrgAgent, channel: str, cursor: Any = None, limit: Any = None) -> str:
        limit = _DEFAULT_READ_LIMIT if limit is None else _bounded_int(limit, "limit", 1, _MAX_READ_LIMIT)
        cursor = None if cursor is None else _bounded_int(cursor, "cursor", 0)
        name = channel.removeprefix("#")
        target = agent if name == SELF_CHANNEL else self.roster.get(name)
        if target is not None:
            return self._read_trace(agent, target, cursor, limit)
        posts, end = self.board.read(name, agent.name, cursor, limit)
        _catch_up(agent, (post.sent_at for post in posts))
        _catch_up(agent, (post.reacted_at for post in posts if post.reactions))
        self.counts["channel_reads"] += 1
        if not posts:
            return f"No posts in #{name} from {end} on."
        return "\n".join(post.render(name) for post in posts) + f"\n(next cursor: {end})"

    def _read_trace(self, reader: OrgAgent, target: OrgAgent, cursor: int | None, limit: int) -> str:
        held = reader.trace_cursors.get(target.name, 0)
        start = held if cursor is None else min(cursor, len(target.trace))
        end = min(start + limit, len(target.trace))
        reader.trace_cursors[target.name] = max(held, end)
        _catch_up(reader, target.trace_clocks[start:end])
        self.counts["trace_reads"] += 1
        lines = [f"[{index}] {_render_trace_message(target.trace[index])}" for index in range(start, end)]
        return "\n".join([*lines, f"(next cursor: {end} of {len(target.trace)})"])

    def _search(self, agent: OrgAgent, text: str, channel: str | None = None) -> str:
        if not text.strip():
            raise ToolArgumentError("text must hold something to find")
        hits = self.board.search(text, None if channel is None else channel.removeprefix("#"))[:_SEARCH_HITS]
        _catch_up(agent, (post.sent_at for _, post in hits))
        self.counts["searches"] += 1
        lines = [
            f"#{name} post {post.post_id} from {post.author}: {post.content[:_SNIPPET_CHARS]}" for name, post in hits
        ]
        return "\n".join(lines) if lines else "No posts match."

    def _subscribe(self, agent: OrgAgent, channel: str, level: str) -> str:
        self.board.set_level(channel, agent.name, level)
        return f"Your level for #{channel.removeprefix('#')} is {level}."

    def _react(self, agent: OrgAgent, channel: str, post_id: Any, emoji: str) -> str:
        post_id = _bounded_int(post_id, "post_id", 0)
        if not emoji.strip() or len(emoji) > _MAX_EMOJI_CHARS:
            raise ToolArgumentError(f"emoji must be 1 to {_MAX_EMOJI_CHARS} characters, got {emoji!r}")
        added, post = self.board.react(channel, post_id, agent.name, emoji, agent.clock.snapshot())
        author = self.roster.get(post.author)
        name = channel.removeprefix("#")
        if added and author is not None and author is not agent:
            notice = f"{agent.name} reacted {emoji} to your post {post_id} in #{name}"
            self.deliver(author, Delivery(notice, agent.clock.snapshot()))
        self.counts["reactions"] += 1
        return f"{'Added' if added else 'Removed'} {emoji} on #{name} post {post_id}."

    def _send(self, agent: OrgAgent, to: str, content: str, attachments: list[str] | None = None) -> str:
        recipient = self.roster.get(to)
        if recipient is None or recipient is agent or recipient.state == "stopped":
            teammates = ", ".join(name for name in self._members() if name != agent.name) or "none"
            raise OrganizationError(f"no teammate {to!r} to message; teammates: {teammates}")
        paths = self.archive.require_attachments(_string_list(attachments, "attachments"))
        self.deliver(
            recipient,
            Delivery(f"Message from {agent.name}: {content}{attachment_note(paths)}", agent.clock.snapshot()),
        )
        self.counts["messages"] += 1
        return f"Sent to {to}."

    def _report(self, agent: OrgAgent, status: str, summary: str, artifacts: list[str] | None = None) -> str:
        paths = self.archive.require_attachments(_string_list(artifacts, "artifacts"))
        text = f"Report from {agent.name} (status: {status}): {summary}{attachment_note(paths)}"
        self.deliver(self.ceo, Delivery(text, agent.clock.snapshot()))
        self.counts["reports"] += 1
        return "Report filed with the CEO."

    def _list_archive(self, agent: OrgAgent) -> str:
        documents = self.archive.documents
        # The listing shows every document's path and size, so it carries their writers' clocks.
        _catch_up(agent, (document.written_at for document in documents.values()))
        listing = [f"{path} ({len(document.content)} characters)" for path, document in sorted(documents.items())]
        return "\n".join(listing) if listing else "The archive is empty."

    def _view_archive(self, agent: OrgAgent, path: str) -> str:
        document = self.archive.view(path)
        agent.clock.catch_up(document.written_at)
        return document.content

    def _write_archive(self, agent: OrgAgent, path: str, content: str) -> str:
        created = self.archive.write(path, content, agent.clock.snapshot())
        self.counts["archive_writes"] += 1
        return f"{'Created' if created else 'Replaced'} {path}."

    def _edit_archive(self, agent: OrgAgent, path: str, old_text: str, new_text: str) -> str:
        agent.clock.catch_up(self.archive.view(path).written_at)
        self.archive.edit(path, old_text, new_text, agent.clock.snapshot())
        self.counts["archive_writes"] += 1
        return f"Edited {path}."

    def _move_archive(self, agent: OrgAgent, source: str, destination: str) -> str:
        self.archive.move(source, destination)
        return f"Moved {source} to {destination}."

    def _todo(self, agent: OrgAgent, todos: Any) -> str:
        if not isinstance(todos, list) or not all(
            isinstance(item, dict)
            and isinstance(item.get("content"), str)
            and item.get("status") in toolbox.TODO_STATUSES
            and set(item) == {"content", "status"}
            for item in todos
        ):
            raise ToolArgumentError(
                f"todos must be a list of {{content, status}} items, status one of {', '.join(toolbox.TODO_STATUSES)}"
            )
        agent.todos = [dict(item) for item in todos]
        return "\n".join(f"[{item['status']}] {item['content']}" for item in todos) or "Your todo list is empty."

    def _specialist(self, name: str) -> OrgAgent:
        target = self.roster.get(name)
        if target is None or target is self.ceo or target.fired:
            team = ", ".join(agent.name for agent in self._team()) or "none"
            raise OrganizationError(f"no specialist {name!r} on the team; the team: {team}")
        return target

    def _resolve_task_tools(self, tools: Any) -> frozenset[str]:
        """All the task's tools when ``tools`` is ``None``, else those it names; an organization tool it names is
        passed over, since every agent holds its role's own."""
        if tools is None:
            return frozenset(self._task_tools)
        names = set(_string_list(tools, "tools")) - set(toolbox.ORGANIZATION_TOOLS)
        unknown = sorted(names - set(self._task_tools))
        if unknown:
            raise OrganizationError(
                f"no task tool {', '.join(unknown)}; the task's tools: {', '.join(sorted(self._task_tools)) or 'none'}"
            )
        return frozenset(names)
