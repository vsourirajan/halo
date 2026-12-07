#!/usr/bin/env python
"""An organization's episode reaches the trainer as one trajectory: every agent's sampled turn becomes one row on the
prompt ids its engine rendered, so all of them train on the trajectory's one advantage, and a turn without those ids
drops the episode rather than training on a render no engine saw."""

import asyncio
import types

import pytest

from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.organizations import toolbox
from halo.environments.organizations.environment import BUDGET_KEY
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import RolloutResult, play_episode
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer as Trainer
from tests.common.scripted_engine import ScriptedEngine, Turn, call, has_acted, read_so_far


def _tokenizer_host(env):
    """The trainer's per-turn tokenization over ``env``, its re-render refused: an organization's rows come from the
    engine's ids alone."""
    host = types.SimpleNamespace(
        _rollout_env=env,
        _rows_over_cap=0,
        _rollout_routing_replay=False,
        eos_token_id=0,
        pad_token_id=0,
        async_config=types.SimpleNamespace(
            rollout_chat_template_kwargs={}, max_train_row_tokens=None, score_centering_top_k=None
        ),
        _tokenizer=types.SimpleNamespace(model_max_length=1_000_000),
        model=types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=1_000_000)),
    )

    def refuse_render(*args, **kwargs):
        raise AssertionError("an organization's turn was re-rendered instead of trained on its engine's prompt ids")

    host._render_messages_to_ids = refuse_render
    for name in (
        "_tokenize_trajectory_turns",
        "_template_kwargs",
        "_admit_row",
        "_sampled_turn_row",
        "_context_limit",
        "_invalidate_unrenderable_episode",
        "_masked_trajectory_tensors",
    ):
        setattr(host, name, types.MethodType(getattr(Trainer, name), host))
    return host


async def _organization_episode():
    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            return Turn(
                calls=(call(toolbox.HIRE, name="a", role="Solver", description="Solve."), call(toolbox.EXIT_PLAN_MODE))
            )
        if "The task has ended" in seen:
            fire = call(toolbox.FIRE, name="a", delivered="42", shortfalls="none", category="met", score=9)
            return Turn(calls=(fire,))
        return Turn(text="42") if "Report from a" in seen else Turn(calls=(call(toolbox.WAIT),))

    def solver(messages):
        if has_acted(messages):
            return Turn(text="done")
        return Turn(calls=(call(toolbox.REPORT, status="done", summary="42"),))

    env = build_environment("organization", {"task_environment": "exam_qa"})
    context = {"answer": "42", BUDGET_KEY: 1}
    played = await play_episode(
        env,
        "What is 6 * 7?",
        context,
        bind_episode_effort(context, env, max_tokens=512),
        ScriptedEngine(ceo=ceo, a=solver),
        RolloutConfig(max_tokens=512, capture_token_ids=True),
        log_prefix="test",
        keep_lost=lambda exc: False,
    )
    return env, RolloutResult(prompt="What is 6 * 7?", trajectory=played.trajectory, total_reward=1.0)


def test_every_agents_turn_trains_as_one_row_on_its_engines_prompt():
    env, result = asyncio.run(_organization_episode())
    turns = [message for message in result.trajectory.messages if message.role == "assistant"]
    rows = _tokenizer_host(env)._tokenize_trajectory_turns(result)

    assert len(rows) == len(turns) > 3, "the CEO's and the specialist's turns, each its own row"
    for row, turn in zip(rows, turns, strict=True):
        assert row.prompt_ids.tolist() == turn.prompt_token_ids
        assert row.completion_ids.tolist() == turn.token_ids
        assert row.loss_mask.all() and not row.negative_only


def test_a_turn_without_its_engines_prompt_ids_drops_the_episode():
    env, result = asyncio.run(_organization_episode())
    lost = next(message for message in result.trajectory.messages if message.role == "assistant")
    lost.prompt_token_ids = None

    rows = _tokenizer_host(env)._tokenize_trajectory_turns(result)

    assert len(rows) == 1 and not rows[0].loss_mask.any()
    assert result.trajectory.info[EPISODE_INVALID_KEY] is True
    assert "prompt ids its engine returned" in result.trajectory.info[EPISODE_INVALID_REASON_KEY]


def test_a_turn_whose_calls_were_all_refused_trains_only_on_a_negative_advantage():
    async def refused_then_answered():
        def ceo(messages):
            return Turn(text="42") if has_acted(messages) else Turn(calls=(call("Foo", x=1),))

        env = build_environment("organization", {"task_environment": "exam_qa"})
        context = {"answer": "42", BUDGET_KEY: 0}
        played = await play_episode(
            env,
            "What is 6 * 7?",
            context,
            bind_episode_effort(context, env, max_tokens=512),
            ScriptedEngine(ceo=ceo),
            RolloutConfig(max_tokens=512, capture_token_ids=True),
            log_prefix="test",
            keep_lost=lambda exc: False,
        )
        return env, RolloutResult(prompt="What is 6 * 7?", trajectory=played.trajectory, total_reward=1.0)

    env, result = asyncio.run(refused_then_answered())
    rows = _tokenizer_host(env)._tokenize_trajectory_turns(result)

    assert [row.negative_only for row in rows] == [True, False]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
