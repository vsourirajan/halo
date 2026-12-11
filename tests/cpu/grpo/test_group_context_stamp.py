"""The trainer's group-context stamp: each training group's draw from its environment (an organization's budget and
deadline) on every member's context, under a member's own columns, fresh per step, rank and round, and absent from eval
rounds and from environments that draw none."""

import types

import pytest

from halo.environments.organizations.environment import BUDGET_KEY, TIME_CAP_KEY
from halo.environments.registry import build_environment
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer

_SCHEDULE = {"start_seconds": 100, "end_seconds": 300, "ramp_steps": 4}


def _organization(**kwargs):
    return build_environment("organization", {"task_environment": "exam_qa", **kwargs})


def _host(num_generations: int, *, env=None, step: int = 0, rank: int = 0, seed: int = 42, training: bool = True):
    env = env if env is not None else _organization()
    host = types.SimpleNamespace(
        num_generations=num_generations,
        args=types.SimpleNamespace(seed=seed),
        state=types.SimpleNamespace(global_step=step),
        accelerator=types.SimpleNamespace(process_index=rank, device="cpu"),
        model=types.SimpleNamespace(training=training),
        eval_split_rows=lambda rows: rows,
        _rollout_env=env,
        _draws_group_context=env.DRAWS_GROUP_CONTEXT,
        _group_random_effort=False,
        _group_context_rounds=0,
        _batch_errors=BatchBuildFence(),
    )
    host._stamp_group_contexts = DistributedAsyncEnvironmentalGRPOTrainer._stamp_group_contexts.__get__(host)
    host._extract_prompts_and_contexts = (
        DistributedAsyncEnvironmentalGRPOTrainer._extract_prompts_and_contexts.__get__(host)
    )
    return host


class _ReachedTheFence(Exception):
    """Raised by a stand-in's batch fence, which a round reaches once its contexts are settled."""


def _contexts_at_the_fence(host, inputs: list[dict]) -> list[dict | None]:
    """The contexts ``_collect_and_score_rollouts`` settles for ``inputs``, read at the batch fence ahead of the
    rollout."""
    extract, extracted = host._extract_prompts_and_contexts, []

    def recording(rows):
        extracted.append(extract(rows))
        return extracted[-1]

    def reached():
        raise _ReachedTheFence

    host._extract_prompts_and_contexts = recording
    host._batch_errors.reject = reached
    with pytest.raises(_ReachedTheFence):
        DistributedAsyncEnvironmentalGRPOTrainer._collect_and_score_rollouts(host, inputs)
    return extracted[-1][1]


def _budgets(host, rows: int) -> list[int]:
    contexts = [{"answer": "42"} for _ in range(rows)]
    host._stamp_group_contexts(contexts)
    return [ctx[BUDGET_KEY] for ctx in contexts]


def test_a_training_group_shares_one_draw_and_groups_draw_apart():
    budgets = _budgets(_host(4), 256)
    groups = [budgets[start : start + 4] for start in range(0, 256, 4)]
    assert all(len(set(group)) == 1 for group in groups), groups
    assert len({group[0] for group in groups}) > 1


def test_draws_are_fresh_per_step_rank_and_round_and_repeat_for_the_same_ones():
    assert _budgets(_host(4), 256) == _budgets(_host(4), 256), "a resumed run redraws a step's groups alike"
    assert _budgets(_host(4, step=1), 256) != _budgets(_host(4), 256)
    assert _budgets(_host(4, rank=1), 256) != _budgets(_host(4), 256)
    assert _budgets(_host(4, seed=7), 256) != _budgets(_host(4), 256)
    host = _host(4)
    assert _budgets(host, 256) != _budgets(host, 256), "two rounds extracted at one step draw apart"


def test_a_members_own_column_wins_and_a_null_one_takes_the_draw():
    host = _host(2, env=_organization(time_cap_schedule=_SCHEDULE), step=2)
    contexts = [{"answer": "42", BUDGET_KEY: 7}, {"answer": "42", BUDGET_KEY: None}, None, {TIME_CAP_KEY: 50.0}]
    host._stamp_group_contexts(contexts)
    assert contexts[0][BUDGET_KEY] == 7
    assert contexts[1][BUDGET_KEY] is not None and contexts[1][TIME_CAP_KEY] == 200.0
    assert contexts[2][BUDGET_KEY] is not None and contexts[2][TIME_CAP_KEY] == 200.0
    assert contexts[3][TIME_CAP_KEY] == 50.0 and contexts[3][BUDGET_KEY] == contexts[2][BUDGET_KEY]


def test_a_split_group_is_recorded_and_nothing_is_stamped():
    """A rank-local raise would strand the peers in the caller's all-reduce; the fence reports it on every rank."""
    host = _host(4)
    contexts = [None] * 6
    host._stamp_group_contexts(contexts)
    assert "multiple of the group size" in host._batch_errors.reason
    assert contexts == [None] * 6


def test_only_the_training_rounds_of_an_environment_that_draws_are_stamped():
    inputs = [{"prompt": "What is 6 * 7?", "answer": "42"} for _ in range(4)]
    assert all(BUDGET_KEY in ctx for ctx in _contexts_at_the_fence(_host(2), inputs))
    evaluated = _contexts_at_the_fence(_host(2, training=False), inputs)
    assert all(BUDGET_KEY not in ctx for ctx in evaluated), "eval falls back to the prompt's own budget draw"
    plain = _contexts_at_the_fence(_host(2, env=build_environment("exam_qa", {})), inputs)
    assert plain == [{"answer": "42"}] * 4


def test_a_mixture_stamps_the_draw_of_the_route_each_group_plays():
    routes = {
        "team": {"environment_type": "organization", "environment_kwargs": {"task_environment": "exam_qa"}},
        "solo": {"environment_type": "exam_qa"},
    }
    host = _host(2, env=build_environment("mixture", {"environments": routes}))
    contexts = [{"environment": route} for route in ("team", "team", "solo", "solo") * 32]
    host._stamp_group_contexts(contexts)
    team = [ctx[BUDGET_KEY] for ctx in contexts if ctx["environment"] == "team"]
    assert team[0::2] == team[1::2] and len(set(team)) > 1
    assert all(BUDGET_KEY not in ctx for ctx in contexts if ctx["environment"] == "solo")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
