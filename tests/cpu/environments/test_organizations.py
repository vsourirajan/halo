#!/usr/bin/env python
"""Agent organizations (RLCR): the board's delivery rules, the derived-latency clock, the loss masks, and whole
episodes against a scripted engine, each graded by its task and priced as one collective reward."""

import asyncio
import math
import random
import re
import threading
import time
from typing import get_args

import pytest

from halo.environments.episodes.episode_keys import (
    EPISODE_ERROR_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_SLICES_KEY,
    REWARD_COMPONENTS_KEY,
)
from halo.environments.episodes.messages import Message
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.organizations import mandates, toolbox
from halo.environments.organizations.board import (
    FULL,
    LIGHT,
    MUTED,
    Archive,
    MessageBoard,
    OrganizationError,
)
from halo.environments.organizations.clock import AgentClock, LatencyRates, new_prompt_tokens
from halo.environments.organizations.compaction import SUMMARY_HEADER
from halo.environments.organizations.environment import (
    BUDGET_KEY,
    ORGANIZATION_KEY,
    TIME_CAP_KEY,
    OrganizationEnvironment,
    validate_budget_weights,
    validate_time_cap_schedule,
)
from halo.environments.organizations.masks import (
    TANDEM_MAX_UNIT,
    TANDEM_MIN_REPEATS,
    TANDEM_MIN_SPAN,
    has_tandem_repeat,
    mask_turn,
)
from halo.environments.organizations.organization import END_REASONS, EVENT_COUNTS, EndReason
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import play_episode
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.trainers.grpo.environmental.environmental_rules import reject_whole_trajectory_render_of_rewritten_view
from tests.common.scripted_engine import ScriptedEngine, Turn, call, has_acted, read_so_far, render, turn_ids

_QUESTION = "What is 6 * 7?"
_RATES = {"prefill_tokens_per_second": 1e12, "decode_tokens_per_second": 10.0}
# An episode that runs this long has hung: a turn loop that never yields would block the test's loop instead.
_EPISODE_DEADLINE_S = 30.0


def _organization(**kwargs) -> OrganizationEnvironment:
    """An exam_qa organization whose clocks charge 10 output tokens a second and prefill nothing measurable."""
    return build_environment("organization", {"task_environment": "exam_qa", **_RATES, **kwargs})


async def _play(
    env: OrganizationEnvironment,
    engine: ScriptedEngine,
    *,
    budget: int,
    max_tokens: int = 1000,
    max_episode_tokens: int | None = None,
    keep_lost=lambda exc: False,
):
    context = {"answer": "42", BUDGET_KEY: budget}
    effort = bind_episode_effort(context, env, max_tokens=max_tokens, max_episode_tokens=max_episode_tokens)
    rollout = RolloutConfig(max_tokens=max_tokens, max_episode_tokens=max_episode_tokens, capture_token_ids=True)
    played = play_episode(env, _QUESTION, context, effort, engine, rollout, log_prefix="test", keep_lost=keep_lost)
    return await asyncio.wait_for(played, _EPISODE_DEADLINE_S)


def _review_all(messages, *names: str) -> Turn:
    reviews = [
        call(toolbox.FIRE, name=name, delivered="an answer", shortfalls="none", category="met", score=8)
        for name in names
    ]
    return Turn(calls=tuple(reviews), tokens=10)


def _tool_results(trajectory) -> list[str]:
    return [message.content for message in trajectory.messages if message.role == "tool"]


def _agent_turns(trajectory, name: str) -> list[Message]:
    """The assistant turns of ``name``'s block of the merged trajectory."""
    blocks, current = {}, None
    for message in trajectory.messages:
        if message.role == "system":
            current = "ceo" if message.content.startswith(("You are the CEO", "You work alone")) else None
            match = re.match(r"You are ([a-z][a-z0-9_-]*), a specialist", message.content)
            current = match.group(1) if match else current
        elif message.role == "assistant":
            blocks.setdefault(current, []).append(message)
    return blocks.get(name, [])


def _hire_and_start(name: str, tokens: int = 10) -> Turn:
    return Turn(
        calls=(call(toolbox.HIRE, name=name, role="Solver", description="Solve."), call(toolbox.EXIT_PLAN_MODE)),
        tokens=tokens,
    )


# --- The board ---


def test_a_post_reaches_each_teammate_at_its_level_and_a_mention_in_full():
    board = MessageBoard(preview_chars=5)
    board.create_channel("work", "", FULL)
    board.set_level("work", "lead", LIGHT)
    board.set_level("work", "tester", MUTED)
    board.set_level("work", "scout", MUTED)

    post, receipt, deliveries = board.post(
        "work", "ceo", "ping @scout about results", (), ["ceo", "lead", "tester", "scout", "coder"], AgentClock(3.0)
    )

    assert (receipt.full, receipt.preview, receipt.muted) == (2, 1, 1)
    texts = dict(deliveries)
    assert set(texts) == {"lead", "scout", "coder"}
    assert texts["coder"].text.endswith("ping @scout about results")
    assert "(preview): ping …" in texts["lead"].text and "cursor=0" in texts["lead"].text
    assert texts["scout"].text.endswith("(mentions you)")
    assert all(delivery.sent_at.seconds == 3.0 for delivery in texts.values())
    assert post.post_id == 0


def test_a_read_without_a_cursor_returns_only_what_is_new():
    board = MessageBoard(preview_chars=50)
    board.create_channel("work", "", FULL)
    for index in range(3):
        board.post("work", "ceo", f"post {index}", (), ["ceo", "lead"], AgentClock())

    first, end = board.read("work", "lead", None, 2)
    second, end_again = board.read("work", "lead", None, 10)
    replay, _ = board.read("work", "lead", 0, 10)

    assert [post.content for post in first] == ["post 0", "post 1"] and end == 2
    assert [post.content for post in second] == ["post 2"] and end_again == 3
    assert [post.content for post in replay] == ["post 0", "post 1", "post 2"]
    assert board.read("work", "lead", None, 10) == ([], 3)
    assert board.unread("work", "ceo") == 0, "an author has read its own posts"


def test_a_reaction_toggles_at_its_clock_and_a_search_matches_text_across_every_channel():
    board = MessageBoard(preview_chars=50)
    for name in ("work", "review"):
        board.create_channel(name, "", FULL)
    board.post("work", "lead", "score 0.91 on Fold 3", (), [], AgentClock())
    board.post("review", "tester", "fold 3 leaks", (), [], AgentClock())

    assert board.react("work", 0, "ceo", "+1", AgentClock(4.0))[0] is True
    assert board.react("work", 0, "ceo", "+1", AgentClock(2.0))[0] is False
    assert board.channels["work"].posts[0].reactions == {}
    assert board.channels["work"].posts[0].reacted_at.seconds == 4.0
    hits = board.search("FOLD 3", None)
    assert [(name, post.post_id) for name, post in hits] == [("work", 0), ("review", 0)]
    assert [name for name, _ in board.search("leaks", "review")] == ["review"]
    assert board.search("(a*)*b", None) == [], "a literal match: no pattern runs"
    with pytest.raises(OrganizationError, match="no post 5"):
        board.react("work", 5, "ceo", "+1", AgentClock())


def test_the_archive_edits_a_passage_only_where_it_occurs_once_and_keeps_its_writers_clock():
    archive = Archive()
    assert archive.write("notes/plan.md", "a b a", AgentClock(2.0)) is True
    with pytest.raises(OrganizationError, match="occurs 2 times"):
        archive.edit("notes/plan.md", "a", "c", AgentClock(3.0))
    archive.edit("notes/plan.md", "b", "c", AgentClock(5.0))
    archive.move("notes/plan.md", "plan.md")
    assert {path: (doc.content, doc.written_at.seconds) for path, doc in archive.documents.items()} == {
        "plan.md": ("a c a", 5.0)
    }
    for path in ("../plan.md", "/plan.md", "a//b", ""):
        with pytest.raises(OrganizationError, match="malformed"):
            archive.write(path, "x", AgentClock())


# --- The clock ---


def test_a_prefilled_context_is_charged_once_and_a_rewritten_one_from_where_it_differs():
    assert new_prompt_tokens([], [1, 2, 3]) == 3
    assert new_prompt_tokens([1, 2, 3], [1, 2, 3, 4, 5]) == 2
    assert new_prompt_tokens([1, 2, 3, 4], [1, 9, 3, 4, 5]) == 4
    rates = LatencyRates(prefill_tokens_per_second=1000.0, decode_tokens_per_second=50.0)
    assert rates.call_seconds(new_prompt_tokens([1, 2], [1, 2, 3, 4]), 100) == pytest.approx(2 / 1000 + 2.0)
    assert rates.decodable_tokens(-3.0) == 0


def test_a_delivery_moves_its_reader_forward_only_and_carries_the_senders_chain():
    reader, sender = AgentClock(5.0, 40), AgentClock(9.0, 70)
    reader.catch_up(AgentClock(4.0, 99))
    assert (reader.seconds, reader.critical_tokens) == (5.0, 40), "waiting for an earlier send costs no time"
    reader.catch_up(sender.snapshot())
    sender.advance(3.0, 30)
    assert (reader.seconds, reader.critical_tokens) == (9.0, 70), "a snapshot is the clock at sending"


# --- The masks ---


def test_a_tandem_repeat_needs_twenty_repeats_over_three_hundred_tokens_of_a_short_unit():
    unit = list(range(1, 16))
    assert has_tandem_repeat([7] + unit * TANDEM_MIN_REPEATS + [8]), "15-token unit x 20 = 300 tokens"
    assert not has_tandem_repeat(list(range(1, 17)) * (TANDEM_MIN_REPEATS - 1)), "19 repeats of 16 cover 304"
    assert not has_tandem_repeat([3] * (TANDEM_MIN_SPAN - 1)), "a run one short of the span"
    assert has_tandem_repeat([3] * TANDEM_MIN_SPAN)
    long_unit = list(range(1, TANDEM_MAX_UNIT + 2))
    assert not has_tandem_repeat(long_unit * TANDEM_MIN_REPEATS), "a unit past the longest one"
    assert not has_tandem_repeat([])


def test_a_masked_turn_keeps_no_sampled_ids_and_reports_its_length():
    message = Message.assistant("x", token_ids=[1, 2, 3], token_logprobs=[-0.1] * 3, prompt_token_ids=[9])
    assert mask_turn(message) == 3
    assert message.token_ids == [] and message.token_logprobs is None and message.prompt_token_ids is None


# --- Construction ---


def test_an_organization_takes_its_answer_gate_and_tools_from_its_task():
    env = _organization()
    assert env.requires_answer and env.rewrites_history_in_view
    names = {tool["function"]["name"] for tool in env.get_tools_schema()}
    assert names == set(toolbox.ORGANIZATION_TOOLS)
    with pytest.raises(ValueError, match="only per-turn training rows"):
        reject_whole_trajectory_render_of_rewritten_view(env, False)


def test_a_hire_offers_the_tasks_own_tools_by_name_and_a_toolless_task_none():
    """The CEO plans before it holds the task's tools, so the hire's schema is where it reads their names."""
    (granting,) = toolbox.tool_schemas((toolbox.HIRE,), ["lookup"])
    (toolless,) = toolbox.tool_schemas((toolbox.HIRE,), [])
    (update,) = toolbox.tool_schemas((toolbox.UPDATE_TOOLS,), [])
    shared = toolbox.ORGANIZATION_TOOLS[toolbox.HIRE].to_openai_schema()["function"]["parameters"]

    assert granting["function"]["parameters"]["properties"]["tools"]["items"]["enum"] == ["lookup"]
    assert "tools" not in toolless["function"]["parameters"]["properties"]
    assert update["function"]["parameters"]["properties"]["tools"]["maxItems"] == 0
    assert "enum" not in shared["properties"]["tools"]["items"], "the declared schema stays as it was"


async def test_a_hire_passes_over_the_organization_tools_it_names():
    env = OrganizationEnvironment(_lookup_task(), **_RATES)

    def ceo(messages):
        if not has_acted(messages):
            hire = call(toolbox.HIRE, name="a", role="Solver", description="Solve.", tools=["lookup", toolbox.POST])
            return Turn(calls=(hire, call(toolbox.EXIT_PLAN_MODE)))
        return _review_all(messages, "a") if "The task has ended" in read_so_far(messages) else Turn(text="42")

    engine = ScriptedEngine(ceo=ceo, a=lambda messages: Turn(text="ok"))
    played = await _play(env, engine, budget=1)
    hire_request = next(request for request in engine.requests if request.agent == "a")

    assert _tool_results(played.trajectory)[0].startswith("Queued a")
    assert {"lookup", toolbox.POST} <= set(hire_request.tools)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"task_environment": "react_math"}, "no native tool-use environment"),
        ({"task_environment_kwargs": {"reward_terms": [{"source": "environment", "weight": 2.0}]}}, "reward terms"),
        ({"budget_weights": {0: -1.0}}, "must be"),
        ({"budget_weights": {0: 0.0, 2: 0.0}}, "sum to zero"),
        ({"budget_weights": {1.5: 1.0}}, "integer"),
        ({"time_cap_seconds": 0.0}, "time_cap_seconds"),
        ({"underhire_penalty": -0.1}, "magnitude"),
        ({"mask_tandem_repeats": "no"}, "mask_tandem_repeats"),
        ({"task_environment": "native_math"}, r"pays up to 20\.0 for successful tool calls"),
    ],
    ids=str,
)
def test_an_organization_refuses_what_it_could_not_honor(config, message):
    with pytest.raises(ValueError, match=message):
        _organization(**config)


def test_the_task_takes_the_organizations_turn_budget_unless_it_sets_its_own():
    """Every agent's task-tool turn is a turn of the one task episode, so the task's own default would end it early."""
    capped = {"tool_reward_cap": 0.5}
    assert _organization(
        task_environment="native_math", task_environment_kwargs=capped
    ).task_environment.max_turns == (OrganizationEnvironment.DEFAULT_MAX_TURNS)
    assert _organization(max_turns=50).task_environment.max_turns == 50
    assert _organization(task_environment_kwargs={"max_turns": 3}).task_environment.max_turns == 3


def test_every_end_reason_has_its_wording():
    assert set(END_REASONS) == set(get_args(EndReason))


def test_a_budget_draw_is_one_per_prompt_and_follows_the_weights():
    env = _organization(budget_weights={0: 1.0, 3: 3.0})
    draws = [env.resolve_budget(f"task {index}", {}) for index in range(2000)]
    assert set(draws) == {0, 3}
    assert abs(draws.count(3) / len(draws) - 0.75) < 0.04
    assert len({env.resolve_budget("one prompt", {}) for _ in range(20)}) == 1, "a group shares its budget"
    assert env.resolve_budget("one prompt", {BUDGET_KEY: 5}) == 5
    assert validate_budget_weights(None)[0] == (0, 0.2)


def test_a_training_group_draws_its_budget_anew_at_each_step_from_the_weights():
    env = _organization(budget_weights={0: 1.0, 3: 3.0})
    rng = random.Random(0)
    draws = [env.resolve_group_context(step, rng)[BUDGET_KEY] for step in range(2000)]
    assert env.DRAWS_GROUP_CONTEXT
    assert set(draws) == {0, 3}
    assert abs(draws.count(3) / len(draws) - 0.75) < 0.04
    assert TIME_CAP_KEY not in env.resolve_group_context(0, rng), "without a schedule the deadline is time_cap_seconds"


def test_a_time_cap_schedule_ramps_a_training_groups_deadline_then_holds():
    schedule = {"start_seconds": 100, "end_seconds": 300, "ramp_steps": 4}
    env = _organization(time_cap_seconds=600, time_cap_schedule=schedule)
    rng = random.Random(0)
    caps = [env.resolve_group_context(step, rng)[TIME_CAP_KEY] for step in (0, 1, 2, 4, 9)]
    assert caps == [100.0, 150.0, 200.0, 300.0, 300.0]
    assert env.resolve_time_cap({TIME_CAP_KEY: caps[1]}) == 150.0
    assert env.resolve_time_cap({}) == 600.0, "outside training the deadline stays time_cap_seconds"


@pytest.mark.parametrize(
    "schedule",
    [
        {"start_seconds": 100, "end_seconds": 300},
        {"start_seconds": 100, "end_seconds": 300, "ramp_steps": 4, "warmup_steps": 1},
        {"start_seconds": 0, "end_seconds": 300, "ramp_steps": 4},
        {"start_seconds": 100, "end_seconds": 300, "ramp_steps": 0},
        {"start_seconds": 100, "end_seconds": 300, "ramp_steps": 2.5},
        [100, 300, 4],
    ],
)
def test_a_time_cap_schedule_names_exactly_its_three_keys_with_a_positive_deadline_and_ramp(schedule):
    with pytest.raises(ValueError, match="time_cap_schedule"):
        validate_time_cap_schedule(schedule)


def test_an_environment_with_no_group_context_draws_none():
    task = build_environment("exam_qa", {})
    assert not task.DRAWS_GROUP_CONTEXT
    assert task.resolve_group_context(3, random.Random(0)) == {}


# --- Episodes ---


async def test_an_organization_trains_every_agents_turns_on_one_reward_and_reads_its_latency_off_the_chain():
    """CEO plans for 2 s and hires two solvers; one reports at 5 s and idles at 6 s, the other messages the CEO at 7 s;
    the CEO answers at 8 s. Waiting costs nothing, so the latency is the chain ceo -> solver_b -> ceo: 20 + 50 + 10
    output tokens at 10 a second."""

    def ceo(messages):
        seen = read_so_far(messages)
        if "Plan mode ended" not in seen:
            return Turn(
                calls=(
                    call(toolbox.WRITE_PLAN, content="Two solvers, one checks."),
                    call(toolbox.HIRE, name="solver_a", role="Solver", description="Solve the task."),
                    call(toolbox.HIRE, name="solver_b", role="Checker", description="Check the answer."),
                    call(toolbox.CREATE_CHANNELS, names=["work"]),
                    call(toolbox.EXIT_PLAN_MODE),
                ),
                tokens=20,
            )
        if "The task has ended" in seen:
            return _review_all(messages, "solver_a", "solver_b")
        if "Report from solver_a" in seen and "Message from solver_b" in seen:
            return Turn(text="42", tokens=10)
        return Turn(calls=(call(toolbox.WAIT),), tokens=0)

    def solver_a(messages):
        if not has_acted(messages):
            return Turn(
                calls=(
                    call(toolbox.POST, channel="work", content="It is 42."),
                    call(toolbox.REPORT, status="done", summary="42"),
                ),
                tokens=30,
            )
        return Turn(text="Reported.", tokens=10)

    def solver_b(messages):
        if not has_acted(messages):
            return Turn(calls=(call(toolbox.SEND, to="ceo", content="I agree: 42"),), tokens=50)
        return Turn(calls=(call(toolbox.WAIT),), tokens=0)

    env = _organization()
    engine = ScriptedEngine(ceo=ceo, solver_a=solver_a, solver_b=solver_b)
    played = await _play(env, engine, budget=2)
    trajectory = played.trajectory
    metrics = env.rollout_metrics(trajectory)

    assert trajectory.total_reward == 1.0
    assert metrics["reward/objective"] == 1.0
    assert metrics["org/derived_latency_s"] == pytest.approx(8.0)
    assert metrics["org/critical_path_tokens"] == 80
    assert metrics["org/output_tokens"] == 20 + 10 + 10 + 30 + 10 + 50, "every turn: plan, answer, reviews, solvers"
    assert (metrics["org/team_peak"], metrics["org/underhires"], metrics["org/ended_answered"]) == (2, 0, 1)
    assert (metrics["org/reviews"], metrics["org/review_score"], metrics["org/unreviewed"]) == (2, 8, 0)
    assert trajectory.info[EPISODE_SLICES_KEY] == {BUDGET_KEY: "2"}
    turns = [message for message in trajectory.messages if message.role == "assistant"]
    assert len(turns) == len(engine.requests) == played.trajectory.num_turns
    assert sorted(map(tuple, (turn.prompt_token_ids for turn in turns))) == sorted(
        tuple(render(request.messages)) for request in engine.requests
    ), "every turn of every agent carries the prompt ids its request rendered"
    systems = [message.content for message in trajectory.messages if message.role == "system"]
    assert systems[0].startswith("You are the CEO")
    assert [text.split(",")[0] for text in systems[1:]] == ["You are solver_a", "You are solver_b"]
    plan_tools = next(request.tools for request in engine.requests if request.agent == "ceo")
    assert toolbox.WAIT not in plan_tools and toolbox.HIRE in plan_tools, "plan mode holds planning tools only"


async def test_the_deadline_narrows_the_last_turn_and_takes_no_late_answer():
    def ceo(messages):
        if not has_acted(messages):
            return Turn(calls=(call(toolbox.TODO, todos=[{"content": "answer", "status": "pending"}]),), tokens=20)
        return Turn(text="42", tokens=10)

    env = _organization(time_cap_seconds=2.55)
    engine = ScriptedEngine(ceo=ceo)
    played = await _play(env, engine, budget=0)
    metrics = env.rollout_metrics(played.trajectory)

    assert [request.max_tokens for request in engine.requests] == [25, 5], "2.55 s, then 0.55 s, of decode at 10/s"
    assert played.trajectory.total_reward == 0.0
    assert (metrics["org/ended_deadline"], metrics["org/ended_answered"]) == (1.0, 0.0)
    assert played.trajectory.messages[-2].truncated, "the turn cut at the deadline never trains as a natural stop"
    assert metrics["episode/length_cutoff_turns"] == 1.0
    assert not played.trajectory.truncated, "a deadline's zero return trains the organization, unmasked"


async def test_a_hire_past_the_budget_fails_and_is_priced_per_token_of_its_turn():
    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(
                calls=(
                    call(toolbox.HIRE, name="a", role="Solver", description="Solve."),
                    call(toolbox.HIRE, name="b", role="Solver", description="Solve."),
                    call(toolbox.EXIT_PLAN_MODE),
                ),
                tokens=30,
            )
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(text="42", tokens=10)

    env = _organization(failed_call_token_penalty=0.01)
    played = await _play(env, ScriptedEngine(ceo=ceo, a=lambda messages: Turn(text="ok")), budget=1)
    metrics = env.rollout_metrics(played.trajectory)

    assert any(result.startswith("Error: the team is full") for result in _tool_results(played.trajectory))
    assert metrics["org/failed_call_turns"] == 1 and metrics["org/team_peak"] == 1
    assert played.trajectory.total_reward == pytest.approx(1.0 - 0.01 * 30)


async def test_an_unfilled_budget_pays_its_underhire_penalty():
    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(
                calls=(call(toolbox.HIRE, name="a", role="Solver", description="Solve."), call(toolbox.EXIT_PLAN_MODE))
            )
        return _review_all(messages, "a") if "The task has ended" in seen else Turn(text="42")

    env = _organization(underhire_penalty=0.1)
    played = await _play(env, ScriptedEngine(ceo=ceo, a=lambda messages: Turn(text="ok")), budget=3)
    metrics = env.rollout_metrics(played.trajectory)

    assert metrics["org/underhires"] == 2
    assert played.trajectory.total_reward == pytest.approx(1.0 - 0.1 * 2)
    assert played.trajectory.info[REWARD_COMPONENTS_KEY]["reward/org_underhire"] == pytest.approx(-0.2)
    assert metrics["outcome/solve_rate"] == 1.0, "a priced underhire leaves the answer solved"


async def test_a_waiting_ceo_is_woken_once_its_team_is_quiet_at_the_teams_clock():
    """The CEO waits from 1 s; its hire parks at 2 s, so the marker reaches the CEO at 2 s and it answers at 3 s."""

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(
                calls=(call(toolbox.HIRE, name="a", role="Scout", description="Wait."), call(toolbox.EXIT_PLAN_MODE))
            )
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        if "No specialist is working" in seen:
            return Turn(text="42")
        return Turn(calls=(call(toolbox.WAIT),), tokens=0)

    env = _organization()
    played = await _play(env, ScriptedEngine(ceo=ceo, a=lambda messages: Turn(calls=(call(toolbox.WAIT),))), budget=1)

    markers = [result for result in _tool_results(played.trajectory) if "No specialist is working" in result]
    metrics = env.rollout_metrics(played.trajectory)
    assert len(markers) == 1 and "a: 1 turns (parked)" in markers[0]
    assert metrics["org/quiescence_wakes"] == 1
    assert metrics["org/derived_latency_s"] == pytest.approx(3.0)
    assert played.trajectory.total_reward == 1.0


async def test_a_solo_agent_holds_its_archive_and_todo_list_only():
    env = _organization()
    engine = ScriptedEngine(ceo=lambda messages: Turn(text="42"))
    played = await _play(env, engine, budget=0)
    metrics = env.rollout_metrics(played.trajectory)

    assert engine.requests[0].tools == sorted(
        (
            toolbox.LIST_ARCHIVE,
            toolbox.VIEW_ARCHIVE,
            toolbox.WRITE_ARCHIVE,
            toolbox.EDIT_ARCHIVE,
            toolbox.MOVE_ARCHIVE,
            toolbox.TODO,
        )
    )
    assert played.trajectory.messages[0].content.startswith("You work alone")
    assert played.trajectory.total_reward == 1.0
    assert {f"org/{key}": metrics[f"org/{key}"] for key in EVENT_COUNTS} == {f"org/{key}": 0.0 for key in EVENT_COUNTS}


async def test_a_malformed_call_is_priced_per_token_of_its_turn():
    def ceo(messages):
        return Turn(calls=(call("Foo", x=1),), tokens=40) if not has_acted(messages) else Turn(text="42")

    env = _organization(malformed_call_token_penalty=0.01)
    played = await _play(env, ScriptedEngine(ceo=ceo), budget=0)

    assert _tool_results(played.trajectory)[0].startswith("Error: Unknown tool 'Foo'")
    assert env.rollout_metrics(played.trajectory)["org/malformed_call_turns"] == 1
    assert played.trajectory.total_reward == pytest.approx(1.0 - 0.01 * 40)


async def test_a_wrong_answer_earns_nothing_and_a_zero_return_can_leave_the_baseline():
    engine = ScriptedEngine(ceo=lambda messages: Turn(text="41"))
    kept = await _play(_organization(), engine, budget=0)
    masked = await _play(_organization(mask_zero_reward_episodes=True), engine, budget=0)

    assert kept.trajectory.total_reward == 0.0 and EPISODE_INVALID_KEY not in kept.trajectory.info
    assert masked.trajectory.info[EPISODE_INVALID_KEY] is True


async def test_a_tandem_repeat_masks_every_turn_of_its_agent_and_no_other():
    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(
                calls=(call(toolbox.HIRE, name="a", role="Solver", description="Solve."), call(toolbox.EXIT_PLAN_MODE))
            )
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(text="42") if "a ended its turn" in seen else Turn(calls=(call(toolbox.WAIT),), tokens=0)

    env = _organization()
    looping = "ab" * 200
    played = await _play(env, ScriptedEngine(ceo=ceo, a=lambda messages: Turn(text=looping)), budget=1)
    metrics = env.rollout_metrics(played.trajectory)

    blocks = played.trajectory.messages
    start = next(index for index, message in enumerate(blocks) if message.content.startswith("You are a,"))
    assert all(message.token_ids == [] for message in blocks[start:] if message.role == "assistant")
    assert all(message.token_ids for message in blocks[:start] if message.role == "assistant")
    assert metrics["org/tandem_masked_agents"] == 1
    assert metrics["org/tandem_masked_tokens"] == len(turn_ids(looping, None))


async def test_a_call_written_into_the_reasoning_masks_its_turn():
    reasoning = '<tool_call>{"name": "TodoWrite"}'

    def ceo(messages):
        return Turn(reasoning=reasoning, tokens=15) if not has_acted(messages) else Turn(text="42")

    env = _organization(misplaced_call_markers=["<tool_call>"])
    played = await _play(env, ScriptedEngine(ceo=ceo), budget=0)
    turns = [message for message in played.trajectory.messages if message.role == "assistant"]

    assert turns[0].thinking == reasoning and turns[0].token_ids == [] and turns[0].empty
    assert turns[1].token_ids
    assert env.rollout_metrics(played.trajectory)["org/misplaced_masked_turns"] == 1
    assert played.trajectory.total_reward == 1.0


async def test_every_tool_the_ceo_holds_runs():
    """A tool the schema offers but no handler runs would answer every call with an error."""
    plan = (
        call(toolbox.WRITE_PLAN, content="Plan."),
        call(toolbox.HIRE, name="x", role="Scout", description="Scout."),
        call(toolbox.CREATE_CHANNELS, names=["work"], level=LIGHT),
        call(toolbox.WRITE_ARCHIVE, path="notes/a.md", content="alpha"),
        call(toolbox.EDIT_ARCHIVE, path="notes/a.md", old_text="alpha", new_text="beta"),
        call(toolbox.MOVE_ARCHIVE, source="notes/a.md", destination="notes/b.md"),
        call(toolbox.VIEW_ARCHIVE, path="notes/b.md"),
        call(toolbox.LIST_ARCHIVE),
        call(toolbox.TODO, todos=[]),
        call(toolbox.EXIT_PLAN_MODE),
    )
    work = (
        call(toolbox.LIST_CHANNELS),
        call(toolbox.POST, channel="work", content="hello @x", attachments=["notes/b.md"]),
        call(toolbox.VIEW_CHANNEL, channel="work"),
        call(toolbox.VIEW_CHANNEL, channel="x", limit=2),
        call(toolbox.SEARCH, text="HELLO"),
        call(toolbox.SUBSCRIBE, channel="work", level=MUTED),
        call(toolbox.REACT, channel="work", post_id=0, emoji="+1"),
        call(toolbox.SEND, to="x", content="hi"),
        call(toolbox.UPDATE_TOOLS, name="x", tools=[]),
        call(toolbox.FIRE, name="x"),
        call(toolbox.ENTER_PLAN_MODE),
    )
    # A turn holds the tools its agent held when it was sampled: leaving plan mode re-entered here takes a turn.
    replan = (call(toolbox.EXIT_PLAN_MODE),)
    script = (plan, work, replan)

    def ceo(messages):
        acted = sum(message["role"] == "assistant" for message in messages)
        return Turn(calls=script[acted]) if acted < len(script) else Turn(text="42")

    env = _organization(max_tool_calls_per_turn=max(map(len, script)))
    played = await _play(env, ScriptedEngine(ceo=ceo, x=lambda messages: Turn(calls=(call(toolbox.WAIT),))), budget=1)
    called = {tool["function"]["name"] for tool in (*plan, *work, *replan)}
    results = _tool_results(played.trajectory)

    assert called | {toolbox.WAIT, toolbox.REPORT} == set(toolbox.ORGANIZATION_TOOLS)
    assert not [result for result in results if result.startswith("Error")], results
    assert len(_agent_turns(played.trajectory, "ceo")) == len(script) + 1, "x was fired, so no review turn follows"
    assert played.trajectory.total_reward == 1.0


async def test_a_fired_specialist_with_mail_never_takes_another_turn():
    """A message sent just before the release must not wake the specialist: a stopped agent stays stopped."""

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return _hire_and_start("a")
        if "has left the organization" in seen:
            return Turn(text="42")
        if "a ended its turn" in seen:
            return Turn(calls=(call(toolbox.SEND, to="a", content="one more thing"), call(toolbox.FIRE, name="a")))
        return Turn(calls=(call(toolbox.WAIT),), tokens=0)

    env = _organization()
    played = await _play(env, ScriptedEngine(ceo=ceo, a=lambda messages: Turn(text="done")), budget=1)
    agents = {agent["name"]: agent for agent in played.trajectory.info[ORGANIZATION_KEY]["agents"]}

    assert len(_agent_turns(played.trajectory, "a")) == 1
    assert agents["a"]["stopped"] == "fired"
    assert played.trajectory.total_reward == 1.0


def test_the_ceo_stops_its_reviews_once_its_output_budget_is_spent():
    """A CEO whose budget holds no review turn stops; looping on it would never yield the actor's loop, so the episode
    runs on a thread the test can give up on."""

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return _hire_and_start("a", tokens=20)
        return (
            Turn(text="42", tokens=20) if "a ended its turn" in seen else Turn(calls=(call(toolbox.WAIT),), tokens=0)
        )

    env = _organization()
    engine = ScriptedEngine(ceo=ceo, a=lambda messages: Turn(text="done"))
    outcome = {}

    def play():
        outcome["played"] = asyncio.run(_play(env, engine, budget=1, max_tokens=20, max_episode_tokens=40))

    worker = threading.Thread(target=play, daemon=True)
    worker.start()
    worker.join(_EPISODE_DEADLINE_S)

    assert not worker.is_alive(), "the episode never finished"
    metrics = env.rollout_metrics(outcome["played"].trajectory)
    assert (metrics["org/ended_answered"], metrics["org/unreviewed"]) == (1.0, 1.0)
    assert outcome["played"].trajectory.total_reward == 1.0


@pytest.mark.parametrize(
    ("read", "found"),
    [
        (call(toolbox.VIEW_ARCHIVE, path="notes/answer.md"), "the answer is 42"),
        (call(toolbox.LIST_ARCHIVE), "notes/answer.md ("),
    ],
    ids=["viewed", "listed"],
)
async def test_a_document_read_or_listed_moves_the_reader_to_its_writers_clock(read, found):
    """Pulled work carries its time: the CEO polling at 2 s finds notes written at 7 s and answers at 8 s, not 3 s.
    Polls cost no tokens, so only the read moves the CEO's clock."""

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return _hire_and_start("a", tokens=20)
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(text="42", tokens=10) if found in seen else Turn(calls=(read,), tokens=0)

    def solver(messages):
        write = call(toolbox.WRITE_ARCHIVE, path="notes/answer.md", content="the answer is 42")
        return Turn(calls=(write, call(toolbox.WAIT)), tokens=50 if not has_acted(messages) else 0)

    env = _organization()
    played = await _play(env, ScriptedEngine(ceo=ceo, a=solver), budget=1)

    assert env.rollout_metrics(played.trajectory)["org/derived_latency_s"] == pytest.approx(8.0)
    assert played.trajectory.total_reward == 1.0


@pytest.mark.parametrize(
    "read",
    [
        call(toolbox.VIEW_CHANNEL, channel="work"),
        call(toolbox.SEARCH, text="answer is"),
        call(toolbox.VIEW_CHANNEL, channel="a"),
    ],
    ids=["channel", "search", "trace"],
)
async def test_a_post_pulled_from_its_channel_a_search_or_its_authors_trace_moves_the_reader(read):
    """A muted channel delivers nothing, so the CEO polling at 2 s learns of the 7 s post only by pulling it."""

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            hire = call(toolbox.HIRE, name="a", role="Solver", description="Solve.")
            channel = call(toolbox.CREATE_CHANNELS, names=["work"], level=MUTED)
            return Turn(calls=(hire, channel, call(toolbox.EXIT_PLAN_MODE)), tokens=20)
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(text="42", tokens=10) if "the answer is 42" in seen else Turn(calls=(read,), tokens=0)

    def solver(messages):
        post = call(toolbox.POST, channel="work", content="the answer is 42")
        return Turn(calls=(post, call(toolbox.WAIT)), tokens=50 if not has_acted(messages) else 0)

    env = _organization()
    played = await _play(env, ScriptedEngine(ceo=ceo, a=solver), budget=1)

    assert env.rollout_metrics(played.trajectory)["org/derived_latency_s"] == pytest.approx(8.0)
    assert played.trajectory.total_reward == 1.0


async def test_task_tools_step_one_shared_task_episode_and_the_tasks_pay_reaches_the_reward():
    """The task prices its own calls: +0.05 for the lookup that ran, -0.1 for the one that raised, which also marks the
    turn failed."""
    table = {"answer": "42"}
    lookup = NativeTool(
        name="lookup",
        description="Look a key up.",
        parameters=[ToolParameter("key", "string", "The key.")],
        handler=lambda key: table[key],
    )
    task = NativeToolUseEnvironment(tool_registry=NativeToolRegistry().register(lookup), tool_reward_cap=0.5)
    env = OrganizationEnvironment(task, **_RATES)

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return _hire_and_start("a")
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(text="42") if "Report from a" in seen else Turn(calls=(call(toolbox.WAIT),), tokens=0)

    def solver(messages):
        if not has_acted(messages):
            return Turn(calls=(call("lookup", key="answer"), call("lookup", key="missing")))
        return Turn(calls=(call(toolbox.REPORT, status="done", summary="42"),))

    played = await _play(env, ScriptedEngine(ceo=ceo, a=solver), budget=1)
    results = _tool_results(played.trajectory)
    metrics = env.rollout_metrics(played.trajectory)

    assert "42" in results and "Error: 'missing'" in results
    assert metrics["org/failed_call_turns"] == 1 and metrics["org/malformed_call_turns"] == 0
    assert metrics["episode/tool_calls"] == 2, "the task's own call count reaches the organization"
    assert played.trajectory.info[REWARD_COMPONENTS_KEY]["reward/turn_shaping"] == pytest.approx(0.05 - 0.1)
    assert played.trajectory.total_reward == pytest.approx(1.0 + 0.05 - 0.1)


async def test_a_task_tools_run_time_is_its_agents_tool_time():
    """The CEO's lookup turn ends at 1 s, the lookup runs 0.2 s and the answer ends 1 s later: 2.2 s, not 2 s."""

    def look_up(key: str) -> str:
        time.sleep(0.2)
        return "42"

    lookup = NativeTool(
        name="lookup",
        description="Look a key up.",
        parameters=[ToolParameter("key", "string", "The key.")],
        handler=look_up,
    )
    task = NativeToolUseEnvironment(tool_registry=NativeToolRegistry().register(lookup), tool_reward_cap=0.5)
    env = OrganizationEnvironment(task, **_RATES)

    def ceo(messages):
        return Turn(text="42") if has_acted(messages) else Turn(calls=(call("lookup", key="answer"),))

    played = await _play(env, ScriptedEngine(ceo=ceo), budget=0)

    assert 2.2 <= env.rollout_metrics(played.trajectory)["org/derived_latency_s"] < 3.0


def _lookup_task(seconds: float = 0.0, **kwargs) -> NativeToolUseEnvironment:
    """A task whose one tool answers any key with 42 after ``seconds`` of run time."""

    def look_up(key: str) -> str:
        time.sleep(seconds)
        return "42"

    lookup = NativeTool(
        name="lookup",
        description="Look a key up.",
        parameters=[ToolParameter("key", "string", "The key.")],
        handler=look_up,
    )
    return NativeToolUseEnvironment(tool_registry=NativeToolRegistry().register(lookup), tool_reward_cap=0.5, **kwargs)


async def test_a_task_call_the_task_refuses_is_malformed_and_never_also_failed():
    env = OrganizationEnvironment(_lookup_task(), **_RATES)

    def ceo(messages):
        return Turn(text="42") if has_acted(messages) else Turn(calls=(call("lookup"),))

    played = await _play(env, ScriptedEngine(ceo=ceo), budget=0)
    metrics = env.rollout_metrics(played.trajectory)

    assert (metrics["org/malformed_call_turns"], metrics["org/failed_call_turns"]) == (1.0, 0.0)


async def test_a_task_step_that_runs_past_the_deadline_ends_a_shared_task():
    """The hire's lookup starts at 1 s and runs 0.3 s against a 1.2 s cap: no later step of the shared episode, the
    CEO's answer included, could run in time, so the organization ends at the deadline."""
    env = OrganizationEnvironment(_lookup_task(0.3), time_cap_seconds=1.2, **_RATES)

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return _hire_and_start("a", tokens=5)
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(calls=(call(toolbox.WAIT),), tokens=0)

    def solver(messages):
        return Turn(text="42", tokens=0) if has_acted(messages) else Turn(calls=(call("lookup", key="x"),), tokens=5)

    played = await _play(env, ScriptedEngine(ceo=ceo, a=solver), budget=1)
    metrics = env.rollout_metrics(played.trajectory)

    assert (metrics["org/ended_deadline"], metrics["reward/objective"]) == (1.0, 0.0)


@pytest.mark.parametrize("shares_state", [True, False], ids=["shared", "stateless"])
async def test_stateless_task_calls_run_in_parallel_and_shared_ones_one_after_another(shares_state):
    """Two hires each run a 0.2 s lookup from 2 s and report 1 s later; the CEO answers 1 s after the last report:
    at 4.2 s when each call charges only its own run, at 4.4 s when the second waits for the first."""
    env = OrganizationEnvironment(_lookup_task(0.2), task_shares_state=shares_state, **_RATES)

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            hires = [call(toolbox.HIRE, name=name, role="Solver", description="Look it up.") for name in ("a", "b")]
            return Turn(calls=(*hires, call(toolbox.EXIT_PLAN_MODE)), tokens=10)
        if "The task has ended" in seen:
            return _review_all(messages, "a", "b")
        if seen.count("Report from") == 2:
            return Turn(text="42", tokens=10)
        return Turn(calls=(call(toolbox.WAIT),), tokens=0)

    def solver(messages):
        if not has_acted(messages):
            return Turn(calls=(call("lookup", key="x"),), tokens=10)
        if "Report filed" in read_so_far(messages):
            return Turn(text="done", tokens=0)
        return Turn(calls=(call(toolbox.REPORT, status="done", summary="42"),), tokens=10)

    played = await _play(env, ScriptedEngine(ceo=ceo, a=solver, b=solver), budget=2)
    expected = 4.4 if shares_state else 4.2

    assert expected <= env.rollout_metrics(played.trajectory)["org/derived_latency_s"] < expected + 0.15


async def test_a_turn_finishing_past_the_deadline_runs_nothing_and_trains_only_on_a_negative_advantage():
    """At 50 prompt tokens a second, prefilling the opening context alone takes the CEO past a 5 s cap."""
    env = _organization(prefill_tokens_per_second=50.0, time_cap_seconds=5.0)
    played = await _play(
        env, ScriptedEngine(ceo=lambda messages: Turn(calls=(call(toolbox.TODO, todos=[]),))), budget=0
    )
    turn = next(message for message in played.trajectory.messages if message.role == "assistant")

    assert turn.calls_rejected and turn.untrainable
    assert _tool_results(played.trajectory) == [mandates.NOT_RUN_PAST_DEADLINE]
    assert env.rollout_metrics(played.trajectory)["org/ended_deadline"] == 1.0


async def test_a_malformed_argument_comes_back_as_an_error_result():
    """A digit int() cannot read, and a regular expression where the search takes text, answer as results."""

    def ceo(messages):
        if not has_acted(messages):
            return Turn(calls=(call(toolbox.CREATE_CHANNELS, names=["work"]), call(toolbox.EXIT_PLAN_MODE)))
        if "No posts match" in read_so_far(messages):
            return Turn(text="42")
        return Turn(calls=(call(toolbox.VIEW_CHANNEL, channel="work", limit="²"), call(toolbox.SEARCH, text="(a*)*b")))

    played = await _play(_organization(), ScriptedEngine(ceo=ceo), budget=1)
    results = _tool_results(played.trajectory)

    assert results[-2].startswith("Error:") and "limit" in results[-2]
    assert results[-1] == "No posts match."
    assert played.trajectory.total_reward == 1.0


async def test_a_lost_turn_ends_the_task_only_when_it_is_the_ceos():
    def lost(messages):
        raise RuntimeError("the served context is full")

    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return _hire_and_start("a")
        if "The task has ended" in seen:
            return _review_all(messages, "a")
        return Turn(text="42") if "No specialist is working" in seen else Turn(calls=(call(toolbox.WAIT),), tokens=0)

    def kept(exc):
        return True

    specialist_lost = await _play(_organization(), ScriptedEngine(ceo=ceo, a=lost), budget=1, keep_lost=kept)
    ceo_lost = await _play(_organization(), ScriptedEngine(ceo=lost), budget=0, keep_lost=kept)
    specialist_metrics = _organization().rollout_metrics(specialist_lost.trajectory)

    assert specialist_lost.lost_turn is None and specialist_lost.trajectory.total_reward == 1.0
    assert specialist_metrics["org/lost_turns"] == 1
    assert isinstance(ceo_lost.lost_turn, RuntimeError) and ceo_lost.trajectory.total_reward == 0.0
    assert ceo_lost.trajectory.truncated and not specialist_lost.trajectory.truncated
    assert ceo_lost.trajectory.info[EPISODE_ERROR_KEY] == "RuntimeError: the served context is full"


async def test_a_queued_hire_and_a_channel_cannot_share_a_name():
    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            hire = call(toolbox.HIRE, name="research", role="Researcher", description="Read.")
            return Turn(calls=(hire, call(toolbox.CREATE_CHANNELS, names=["research"]), call(toolbox.EXIT_PLAN_MODE)))
        return _review_all(messages, "research") if "The task has ended" in seen else Turn(text="42")

    played = await _play(_organization(), ScriptedEngine(ceo=ceo, research=lambda messages: Turn(text="ok")), budget=1)

    assert _tool_results(played.trajectory)[1] == "Error: channel names taken: research"


async def test_a_long_context_is_summarized_between_the_mandate_and_the_latest_round():
    def ceo(messages):
        seen = read_so_far(messages)
        if SUMMARY_HEADER in seen:
            return Turn(text="42")
        if not has_acted(messages):
            return Turn(calls=(call(toolbox.WRITE_ARCHIVE, path="a.md", content="x"),))
        return Turn(calls=(call(toolbox.LIST_ARCHIVE),))

    env = _organization(compaction_trigger_tokens=200, compaction_summary_tokens=20, compaction_keep_tokens=40)
    engine = ScriptedEngine(ceo=ceo, summary=lambda messages: Turn(text="I wrote a.md.", tokens=5))
    played = await _play(env, engine, budget=0)
    summary = next(request for request in engine.requests if request.agent == "summary")
    last = [request for request in engine.requests if request.agent == "ceo"][-1]

    assert summary.tools == [] and toolbox.WRITE_ARCHIVE in summary.messages[1]["content"]
    assert [message["role"] for message in last.messages] == ["system", "user", "user", "assistant", "tool"]
    assert last.messages[2]["content"] == SUMMARY_HEADER + "I wrote a.md."
    assert any(
        message.content.startswith("[Context compacted: 2 earlier messages") for message in played.trajectory.messages
    )
    assert env.rollout_metrics(played.trajectory)["org/compactions"] == 1
    assert played.trajectory.total_reward == 1.0


def test_a_rows_deadline_overrides_the_environments():
    env = _organization(time_cap_seconds=5400.0)
    assert math.isclose(env.resolve_time_cap({}), 5400.0)
    assert env.resolve_time_cap({"org_time_cap_seconds": 60}) == 60.0
    with pytest.raises(ValueError, match="org_time_cap_seconds"):
        env.resolve_time_cap({"org_time_cap_seconds": -1})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
