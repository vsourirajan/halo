"""The organization environment of RLCR (reinforcement learning from collective rewards, arXiv:2611.32539): a CEO
and up to a budget of hired specialists, one shared policy, playing one task episode of a native tool-use environment
under a derived-latency deadline. Every sampled turn of every agent trains on the organization's one advantage."""

import dataclasses
import hashlib
import json
import logging
import random
from collections.abc import Callable, Mapping
from typing import Any

from halo.config_validation import require_bool, require_finite, require_int, require_text
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_ERROR_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    REWARD_COMPONENTS_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import REWARD_PENDING_KEY, EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.episodes.turn_recovery import EMPTY_TURNS_KEY, LENGTH_CUTOFF_TURNS_KEY
from halo.environments.organizations import toolbox
from halo.environments.organizations.clock import LatencyRates
from halo.environments.organizations.compaction import CompactionSettings
from halo.environments.organizations.masks import has_tandem_repeat, holds_misplaced_call, mask_turn
from halo.environments.organizations.organization import Organization, OrganizationSettings
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import EpisodeDispatcher, EpisodePlayerMixin, PlayedEpisode, TurnRequest
from halo.environments.tools.accounting import SUCCESSFUL_TOOL_CALLS_KEY, TOTAL_TOOL_CALLS_KEY
from halo.rewards.terms import OBJECTIVE_REWARD_KEY, EnvironmentTerm

logger = logging.getLogger(__name__)

# Row context keys that set one episode's budget and deadline over the environment's own.
BUDGET_KEY = "org_budget"
TIME_CAP_KEY = "org_time_cap_seconds"
ORGANIZATION_KEY = "organization"
# RLCR's draw: a fifth of the rollouts single-agent, the rest spread evenly over one to eight hires.
DEFAULT_BUDGET_WEIGHTS = ((0, 0.2), *((budget, 0.1) for budget in range(1, 9)))
# The task's grade, priced at weight 1, tops out here: task-tool pay past it would outweigh solving the task.
_OBJECTIVE_CEILING = 1.0
_TRUNCATING_ENDS = frozenset({"turn_limit", "output_budget", "lost_turn"})


def validate_budget_weights(weights: Mapping[int, float] | None) -> tuple[tuple[int, float], ...]:
    """The budget draw as sorted ``(budget, weight)`` pairs; ``None`` is :data:`DEFAULT_BUDGET_WEIGHTS`. Refuses a
    budget that is no non-negative integer, a negative weight and weights that sum to zero."""
    if weights is None:
        return DEFAULT_BUDGET_WEIGHTS
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"budget_weights must map budgets to weights, got {weights!r}")
    for budget, weight in weights.items():
        require_int("budget_weights", ge=0, budget=budget)
        require_finite("budget_weights", ge=0, **{f"weight of budget {budget}": weight})
    if not sum(weights.values()) > 0:
        raise ValueError(f"budget_weights {dict(weights)} sum to zero, so no budget can be drawn")
    return tuple(sorted(weights.items()))


@dataclasses.dataclass(frozen=True)
class TimeCapSchedule:
    """RLCR's horizon curriculum: a training group's deadline ramps linearly from ``start_seconds`` at step 0 to
    ``end_seconds`` at ``ramp_steps``, then holds."""

    start_seconds: float
    end_seconds: float
    ramp_steps: int

    def cap(self, step: int) -> float:
        done = min(max(step, 0), self.ramp_steps) / self.ramp_steps
        return self.start_seconds + (self.end_seconds - self.start_seconds) * done


def validate_time_cap_schedule(schedule: Mapping[str, Any] | None) -> TimeCapSchedule | None:
    """``None`` keeps ``time_cap_seconds`` at every step. Refuses a missing or unknown key, a deadline that is not
    positive and a ramp under one step."""
    if schedule is None:
        return None
    names = sorted(field.name for field in dataclasses.fields(TimeCapSchedule))
    if not isinstance(schedule, Mapping) or sorted(schedule) != names:
        raise ValueError(f"time_cap_schedule takes exactly {names}, got {schedule!r}")
    start, end, ramp = schedule["start_seconds"], schedule["end_seconds"], schedule["ramp_steps"]
    require_finite("time_cap_schedule", gt=0, start_seconds=start, end_seconds=end)
    require_int("time_cap_schedule", ge=1, ramp_steps=ramp)
    return TimeCapSchedule(float(start), float(end), ramp)


def _prompt_text(prompt: str | list[dict[str, Any]]) -> str:
    return prompt if isinstance(prompt, str) else json.dumps(prompt, sort_keys=True, default=str)


class OrganizationEnvironment(EpisodePlayerMixin, EnvironmentBase):
    """``task_environment`` serves the task: its tools become the organization's task tools and its grade the
    objective the organization's ``rewards`` price. One instance serves concurrent episodes, each one's state on its
    :class:`Organization`."""

    DEFAULT_MAX_TURNS = 400
    SHAPING_COMPONENTS = ("org_underhire", "org_malformed_calls", "org_failed_calls")
    # Each agent's request is its own conversation: only the engine's own prompt ids render what a turn saw.
    rewrites_history_in_view = True
    # A training group's budget, and its deadline under a schedule, are drawn per group at each step.
    DRAWS_GROUP_CONTEXT = True

    def __init__(
        self,
        task_environment: EnvironmentBase,
        budget_weights: Mapping[int, float] | None = None,
        time_cap_seconds: float = 7200.0,
        time_cap_schedule: Mapping[str, Any] | None = None,
        prefill_tokens_per_second: float = 15000.0,
        decode_tokens_per_second: float = 50.0,
        max_agent_turns: int = 60,
        max_tool_calls_per_turn: int = 8,
        underhire_penalty: float = 0.0,
        malformed_call_token_penalty: float = 0.0,
        failed_call_token_penalty: float = 0.0,
        mask_zero_reward_episodes: bool = False,
        mask_tandem_repeats: bool = True,
        misplaced_call_markers: list[str] | None = None,
        exit_reviews: bool = True,
        task_shares_state: bool = True,
        channel_preview_chars: int = 200,
        compaction_trigger_tokens: int | None = None,
        compaction_summary_tokens: int = 12000,
        compaction_keep_tokens: int = 32768,
        **kwargs,
    ):
        """``budget_weights`` draws an episode's budget (the most specialists on the team at a time; 0 plays the
        CEO alone): in training once per generation group at each step (:meth:`resolve_group_context`), elsewhere once
        per prompt, so a whole group shares it. ``time_cap_schedule`` (``start_seconds``, ``end_seconds``,
        ``ramp_steps``) ramps a training group's deadline with the step, ``time_cap_seconds`` being the deadline
        elsewhere; the ``org_budget`` and ``org_time_cap_seconds`` row columns override both. The penalties are
        magnitudes: per underhire, and per sampled token of a turn holding a malformed call (refused or unknown) or a
        call that ran and failed.
        ``misplaced_call_markers`` are the strings a tool call opens with in the model's template, masking a turn
        that writes one into its reasoning; ``task_shares_state: false`` declares the task's tools stateless, so
        agents' calls run in parallel in derived time; ``compaction_trigger_tokens`` (``None`` = off) turns on
        per-agent context compaction."""
        super().__init__(**kwargs)
        owner = type(self).__name__
        self._reject_task_environment(task_environment)
        require_finite(
            owner,
            gt=0,
            time_cap_seconds=time_cap_seconds,
        )
        require_finite(
            owner,
            ge=0,
            why=" (a magnitude: the sign is applied where it is charged)",
            underhire_penalty=underhire_penalty,
            malformed_call_token_penalty=malformed_call_token_penalty,
            failed_call_token_penalty=failed_call_token_penalty,
        )
        require_int(
            owner,
            ge=1,
            max_agent_turns=max_agent_turns,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            channel_preview_chars=channel_preview_chars,
        )
        require_bool(
            owner,
            mask_zero_reward_episodes=mask_zero_reward_episodes,
            mask_tandem_repeats=mask_tandem_repeats,
            exit_reviews=exit_reviews,
            task_shares_state=task_shares_state,
        )
        markers = list(misplaced_call_markers or ())
        require_text(owner, **{f"misplaced_call_markers[{i}]": marker for i, marker in enumerate(markers)})
        self.task_environment = task_environment
        if kwargs.get("requires_answer") is None:
            self.requires_answer = task_environment.requires_answer
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.budget_weights = validate_budget_weights(budget_weights)
        self.time_cap_seconds = time_cap_seconds
        self.time_cap_schedule = validate_time_cap_schedule(time_cap_schedule)
        self.underhire_penalty = underhire_penalty
        self.malformed_call_token_penalty = malformed_call_token_penalty
        self.failed_call_token_penalty = failed_call_token_penalty
        self.mask_zero_reward_episodes = mask_zero_reward_episodes
        self.mask_tandem_repeats = mask_tandem_repeats
        self.misplaced_call_markers = tuple(markers)
        self._settings = OrganizationSettings(
            rates=LatencyRates(prefill_tokens_per_second, decode_tokens_per_second),
            max_agent_turns=max_agent_turns,
            max_turns=self.max_turns,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            max_observation_chars=self.max_observation_chars,
            carry_reasoning=self.carry_reasoning,
            carry_reasoning_scope=self.carry_reasoning_scope,
            exit_reviews=exit_reviews,
            preview_chars=channel_preview_chars,
            task_shares_state=task_shares_state,
            compaction=None
            if compaction_trigger_tokens is None
            else CompactionSettings(compaction_trigger_tokens, compaction_summary_tokens, compaction_keep_tokens),
        )

    def reject_settings_without_thinking(self) -> None:
        super().reject_settings_without_thinking()
        self.task_environment.reject_settings_without_thinking()

    def get_tools_schema(self) -> list[dict[str, Any]]:
        """Every tool any agent of an organization can hold; each request carries only its agent's own."""
        task_schemas = self.task_environment.get_tools_schema() or []
        task_tools = [schema["function"]["name"] for schema in task_schemas]
        return [*toolbox.tool_schemas(tuple(toolbox.ORGANIZATION_TOOLS), task_tools), *task_schemas]

    def observation_view(self, messages: list[Message]) -> list[Message]:
        """Refused: an organization holds one conversation per agent, so a turn without the engine's prompt ids has no
        render to train on and its episode leaves the batch."""
        raise ValueError(
            f"{type(self).__name__} trains each turn on the prompt ids its engine returned, and this turn carries none: "
            "serve with vLLM's --return-tokens-as-token-ids (or on SGLang) and train_on_sampled_tokens: true."
        )

    def close(self) -> None:
        self.task_environment.close()
        super().close()

    async def play(
        self,
        prompt: str | list[dict[str, Any]],
        context: dict[str, Any] | None,
        effort: EpisodeEffort,
        request_turn: TurnRequest,
        rollout: RolloutConfig,
        *,
        log_prefix: str,
        keep_lost: Callable[[Exception], bool],
    ) -> PlayedEpisode:
        """The organization plays the task to its end, which the task environment then grades; the trajectory comes
        back settled, its external reward terms scored."""
        task = EpisodeDispatcher(self.task_environment)
        task_ids, task_steps = await task.reset([prompt], [context])
        episode_id = next(self._episode_ids)
        try:
            organization = Organization(
                self._settings,
                budget=self.resolve_budget(prompt, context),
                time_cap_seconds=self.resolve_time_cap(context),
                task=task,
                task_id=task_ids[0],
                task_step=task_steps[0],
                task_tools=self.task_environment.get_tools_schema() or [],
                context=context,
                effort=effort,
                request_turn=request_turn,
                rollout=rollout,
                keep_lost=keep_lost,
            )
            await organization.run()
            trajectory = self._record(organization, await organization.close_task(), context)
            self._trajectories[episode_id] = trajectory
            self._bind_effort_profile(trajectory, context)
            self._settle_grade(trajectory, context)
            if self._rewards.external_terms and not self._cut_short(trajectory):
                trajectory.info[REWARD_PENDING_KEY] = True
                await self.settle_async([episode_id])
            else:
                self._drop_grading_payload(trajectory)
            effort.stamp(trajectory, max(agent.generated for agent in organization.roster.values()))
            return PlayedEpisode(trajectory, organization.turns, organization.generated, organization.lost_turn)
        finally:
            self._trajectories.pop(episode_id, None)
            try:
                self.task_environment.cleanup(task_ids)
            except Exception:  # cleanup must never mask the episode result
                logger.debug("%s: task cleanup failed for episode %s", log_prefix, task_ids, exc_info=True)

    def resolve_group_context(
        self, step: int, rng: random.Random, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """A budget from ``budget_weights`` for each training group at each step, so a prompt seen again draws anew,
        and the scheduled deadline at ``step`` under ``time_cap_schedule``."""
        budgets, weights = zip(*self.budget_weights, strict=True)
        drawn: dict[str, Any] = {BUDGET_KEY: rng.choices(budgets, weights)[0]}
        if self.time_cap_schedule is not None:
            drawn[TIME_CAP_KEY] = self.time_cap_schedule.cap(step)
        return drawn

    def resolve_budget(self, prompt: str | list[dict[str, Any]], context: dict[str, Any] | None) -> int:
        """The row's ``org_budget`` (in training, the group's draw), else a draw from ``budget_weights`` seeded by the
        prompt: every member of a generation group plays the same budget, so the group's advantage compares
        organizations of one size."""
        budget = (context or {}).get(BUDGET_KEY)
        if budget is not None:
            require_int(type(self).__name__, ge=0, **{BUDGET_KEY: budget})
            return budget
        seed = int.from_bytes(hashlib.sha256(_prompt_text(prompt).encode()).digest()[:8], "big")
        budgets, weights = zip(*self.budget_weights, strict=True)
        return random.Random(seed).choices(budgets, weights)[0]

    def resolve_time_cap(self, context: dict[str, Any] | None) -> float:
        cap = (context or {}).get(TIME_CAP_KEY)
        if cap is None:
            return self.time_cap_seconds
        require_finite(type(self).__name__, gt=0, **{TIME_CAP_KEY: cap})
        return float(cap)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """The organization's ``org/*`` metrics beside the task's ``outcome/*``; a task reporting no solve verdict is
        solved on its full grade, so a shaping penalty never turns a correct answer into a miss."""
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info.get(ORGANIZATION_KEY)
        if record is not None:
            metrics.update({f"org/{name}": value for name, value in record["metrics"].items()})
            metrics.update(record["outcome"])
            metrics.setdefault(SOLVE_RATE_KEY, float(record["objective"] >= 1.0))
        return metrics

    def _reject_task_environment(self, task: EnvironmentBase) -> None:
        """A task environment the organization can step for all its agents: native tool calls, tools known before the
        first reset, its grade priced only by the organization's own reward terms, and its tool pay below the
        grade."""
        name = type(task).__name__
        if not isinstance(task, NativeToolUseEnvironment) or isinstance(task, EpisodePlayerMixin):
            raise ValueError(
                f"task_environment {name} is no native tool-use environment: an organization steps one task episode "
                "for every agent with OpenAI-format tool calls."
            )
        if task.TOOLS_ARRIVE_ON_RESET:
            raise ValueError(
                f"task_environment {name} learns its tools on reset; an organization needs them up front."
            )
        if task.reward_terms != (EnvironmentTerm(),):
            raise ValueError(
                f"task_environment {name} sets reward terms of its own: the organization's own rewards price the task's "
                "grade. Move them to the organization's rewards."
            )
        if task.registry.names() and task.tool_success_reward > 0 and task.tool_reward_cap > _OBJECTIVE_CEILING:
            raise ValueError(
                f"task_environment {name} pays up to {task.tool_reward_cap} for successful tool calls, more than its "
                f"grade can earn, and an organization makes many: set tool_reward_cap to at most {_OBJECTIVE_CEILING}, "
                "or tool_success_reward: 0, in task_environment_kwargs."
            )
        taken = sorted(
            set(toolbox.ORGANIZATION_TOOLS) & {tool["function"]["name"] for tool in task.get_tools_schema()}
        )
        if taken:
            raise ValueError(f"task_environment {name} has tools named like the organization's own: {taken}")

    def _record(self, organization: Organization, task: Trajectory, context: dict[str, Any] | None) -> Trajectory:
        """The organization's merged, masked trajectory, carrying the task's grade and return: its objective for the
        environment term, the rest of the task's return as the organization's turn shaping."""
        trajectory = organization.merged_trajectory()
        masked = self._apply_masks(organization)
        objective = task.info.get(REWARD_COMPONENTS_KEY, {}).get(OBJECTIVE_REWARD_KEY, 0.0)
        trajectory.total_reward = task.total_reward - objective
        # Closed truncated as a single agent's episode is; the deadline is not, so its zero return trains speed.
        trajectory.truncated = organization.terminated in _TRUNCATING_ENDS or (
            organization.terminated == "task_ended" and task.truncated
        )
        trajectory.info.update(
            {
                CONTEXT_KEY: context or {},
                COMPLETED_KEY: organization.final_answer is not None,
                EPISODE_SLICES_KEY: {BUDGET_KEY: str(organization.budget)},
                LENGTH_CUTOFF_TURNS_KEY: organization.counts["cut_turns"],
                EMPTY_TURNS_KEY: organization.counts["empty_turns"],
                ORGANIZATION_KEY: {
                    "objective": objective,
                    "final_answer": organization.final_answer,
                    "malformed_tokens": organization.malformed_tokens,
                    "failed_tokens": organization.failed_tokens,
                    "underhires": organization.underhires,
                    "metrics": {**organization.metrics(), **masked},
                    "outcome": {
                        key: value
                        for key, value in self.task_environment.rollout_metrics(task).items()
                        if key.startswith("outcome/")
                    },
                    "agents": [
                        {
                            "name": agent.name,
                            "role": agent.role,
                            "turns": agent.turns,
                            "clock_s": agent.clock.seconds,
                            "hired_at_s": agent.hired_at,
                            "stopped": agent.stop_reason,
                            "review": agent.review,
                        }
                        for agent in organization.roster.values()
                    ],
                },
            }
        )
        for key in (
            EPISODE_INVALID_KEY,
            EPISODE_INVALID_REASON_KEY,
            SANDBOX_FAULT_KEY,
            EPISODE_ERROR_KEY,
            TOTAL_TOOL_CALLS_KEY,
            SUCCESSFUL_TOOL_CALLS_KEY,
        ):
            if key in task.info:
                trajectory.info[key] = task.info[key]
        if self.mask_zero_reward_episodes and task.total_reward == 0 and EPISODE_INVALID_KEY not in trajectory.info:
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = (
                "the organization earned no reward (mask_zero_reward_episodes)"
            )
        return trajectory

    def _apply_masks(self, organization: Organization) -> dict[str, float]:
        """Mask every turn of an agent whose sampled tokens hold a tandem repeat, and each turn writing a tool call
        into its reasoning; their counts."""
        counts = dict.fromkeys(("tandem_masked_agents", "tandem_masked_tokens", "misplaced_masked_turns"), 0.0)
        for agent in organization.roster.values():
            turns = [message for message in agent.trace if message.role == "assistant" and message.token_ids]
            if self.mask_tandem_repeats and any(has_tandem_repeat(message.token_ids) for message in turns):
                counts["tandem_masked_agents"] += 1
                counts["tandem_masked_tokens"] += sum(mask_turn(message) for message in turns)
                continue
            for message in turns:
                if holds_misplaced_call(message, self.misplaced_call_markers):
                    counts["misplaced_masked_turns"] += 1
                    mask_turn(message)
        return counts

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        record = trajectory.info[ORGANIZATION_KEY]
        return EpisodeGrade(
            record["objective"],
            shaping={
                "org_underhire": -self.underhire_penalty * record["underhires"],
                "org_malformed_calls": -self.malformed_call_token_penalty * record["malformed_tokens"],
                "org_failed_calls": -self.failed_call_token_penalty * record["failed_tokens"],
            },
        )

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return (trajectory.info.get(ORGANIZATION_KEY) or {}).get("final_answer")

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        raise TypeError(f"{type(self).__name__} plays whole episodes (play); it is never reset as one conversation.")

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        raise TypeError(f"{type(self).__name__} plays whole episodes (play); it is never stepped as one conversation.")
