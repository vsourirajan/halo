#!/usr/bin/env python
"""Unit tests for the Reflection AI Beam linear length penalty mixin across single-agent and organization envs."""

import asyncio
import math

import pytest

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.environments.episodes.length_penalty import episode_completion_tokens
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration

_LITMUS_CTX = {"answer": "A", "answer_type": "string", "answer_format": "fmt_07"}


def test_disabled_length_penalty_emits_no_component():
    env = build_environment("litmus", {})
    ids, _ = env.reset(["Pick A or B."], [_LITMUS_CTX])
    step = env.step(ids, ["\\boxed{A}"], [{"token_ids": list(range(5000))}])[0]
    assert step.done
    assert step.trajectory.total_reward == 1.0
    assert "reward/length_penalty" not in step.trajectory.info[REWARD_COMPONENTS_KEY]


def test_linear_length_penalty_ramp_and_saturation():
    env = build_environment(
        "litmus",
        {
            "length_penalty_weight": 0.2,
            "length_penalty_target_tokens": 1000,
            "length_penalty_max_tokens": 2000,
            "length_penalty_correct_only": True,
        },
    )

    # At or below target: 0 penalty.
    ids, _ = env.reset(["Q1"], [_LITMUS_CTX])
    s_short = env.step(ids, ["\\boxed{A}"], [{"token_ids": list(range(800))}])[0]
    assert s_short.trajectory.info[REWARD_COMPONENTS_KEY]["reward/length_penalty"] == 0.0
    assert math.isclose(s_short.trajectory.total_reward, 1.0)

    # Exactly halfway between target (1000) and max (2000): -0.5 * 0.2 = -0.1.
    ids, _ = env.reset(["Q2"], [_LITMUS_CTX])
    s_mid = env.step(ids, ["\\boxed{A}"], [{"token_ids": list(range(1500))}])[0]
    assert math.isclose(s_mid.trajectory.info[REWARD_COMPONENTS_KEY]["reward/length_penalty"], -0.1)
    assert math.isclose(s_mid.trajectory.total_reward, 0.9)

    # Past max_tokens: saturates at -weight = -0.2.
    ids, _ = env.reset(["Q3"], [_LITMUS_CTX])
    s_long = env.step(ids, ["\\boxed{A}"], [{"token_ids": list(range(3500))}])[0]
    assert math.isclose(s_long.trajectory.info[REWARD_COMPONENTS_KEY]["reward/length_penalty"], -0.2)
    assert math.isclose(s_long.trajectory.total_reward, 0.8)


def test_correct_only_gate_spares_wrong_episodes_and_false_penalizes_them():
    env_gated = build_environment(
        "litmus",
        {
            "length_penalty_weight": 0.25,
            "length_penalty_target_tokens": 500,
            "length_penalty_max_tokens": 1000,
            "length_penalty_correct_only": True,
        },
    )
    ids, _ = env_gated.reset(["Q"], [_LITMUS_CTX])
    wrong = env_gated.step(ids, ["\\boxed{B}"], [{"token_ids": list(range(1500))}])[0]
    assert wrong.trajectory.info[REWARD_COMPONENTS_KEY]["reward/objective"] == 0.0
    assert wrong.trajectory.info[REWARD_COMPONENTS_KEY]["reward/length_penalty"] == 0.0
    assert wrong.trajectory.total_reward == 0.0

    env_ungated = build_environment(
        "litmus",
        {
            "length_penalty_weight": 0.25,
            "length_penalty_target_tokens": 500,
            "length_penalty_max_tokens": 1000,
            "length_penalty_correct_only": False,
        },
    )
    ids, _ = env_ungated.reset(["Q"], [_LITMUS_CTX])
    wrong_penalized = env_ungated.step(ids, ["\\boxed{B}"], [{"token_ids": list(range(1500))}])[0]
    assert math.isclose(wrong_penalized.trajectory.info[REWARD_COMPONENTS_KEY]["reward/length_penalty"], -0.25)
    assert math.isclose(wrong_penalized.trajectory.total_reward, -0.25)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"length_penalty_weight": -0.1, "length_penalty_max_tokens": 1000},
        {"length_penalty_weight": 0.2},  # missing max_tokens
        {"length_penalty_weight": 0.2, "length_penalty_target_tokens": 1000, "length_penalty_max_tokens": 1000},
        {"length_penalty_weight": 0.2, "length_penalty_target_tokens": 1200, "length_penalty_max_tokens": 800},
        {"length_penalty_weight": 0.2, "length_penalty_max_tokens": 1000, "length_penalty_correct_only": "no"},
        {"length_penalty_weight": 0.2, "length_penalty_max_tokens": 1000, "length_penalty_correct_only": 1},
        {"length_penalty_weight": 0.2, "length_penalty_max_tokens": 1000, "length_penalty_min_objective": 1.5},
    ],
)
def test_invalid_length_penalty_knobs_rejected(bad_kwargs):
    with pytest.raises(ValueError):
        build_environment("litmus", bad_kwargs)


def test_episode_completion_tokens_prefers_org_critical_path_tokens():
    traj = Trajectory()
    traj.add_message(Message.assistant("x", token_ids=list(range(9999))))
    traj.info["organization"] = {"metrics": {"critical_path_tokens": 600.0, "output_tokens": 2400.0}}
    assert episode_completion_tokens(traj) == 600


def test_length_penalty_integrates_with_organization_drug_discovery():
    org_env = build_environment(
        "organization",
        {
            "task_environment": "drug_discovery",
            "budget_weights": {0: 1.0},
            "exit_reviews": False,
            "length_penalty_weight": 0.2,
            "length_penalty_target_tokens": 100,
            "length_penalty_max_tokens": 300,
            "length_penalty_correct_only": True,
        },
    )

    async def _request_turn(messages, rollout, effort, tools=None):
        # Solo CEO answers immediately with 200 sampled tokens -> midpoint of [100, 300] -> penalty = -0.1.
        return TurnGeneration(
            text="\\boxed{A}",
            tool_calls=[],
            reasoning="",
            tokens=200,
            finish_reason="stop",
            token_ids=list(range(200)),
            prompt_token_ids=list(range(20)),
        )

    effort = EpisodeEffort(level=None, thinking_cap=None, max_tokens=512)
    rollout = RolloutConfig(model_name="test-model", max_tokens=512)
    played = asyncio.run(
        org_env.play(
            "Select the stronger binder: A or B?",
            {**_LITMUS_CTX, "task_family": "litmus_mcq", "grader": "litmus", "is_tool_task": False},
            effort,
            _request_turn,
            rollout,
            log_prefix="test-org-lp",
            keep_lost=lambda exc: False,
        )
    )
    metrics = org_env.rollout_metrics(played.trajectory)
    assert math.isclose(metrics["reward/objective"], 1.0)
    assert math.isclose(metrics["reward/length_penalty"], -0.1)
    assert math.isclose(played.trajectory.total_reward, 0.9)
    assert metrics["org/critical_path_tokens"] == 200.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
