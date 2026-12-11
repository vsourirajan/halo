#!/usr/bin/env python
"""An organization plays a Litmus row: the CEO's answer reaches the litmus grader with the row's contract, which the
organization carries from its context to the task environment it wraps."""

import asyncio
import json

import pytest

from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.organizations import toolbox
from halo.environments.organizations.environment import BUDGET_KEY
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import play_episode
from tests.common.scripted_engine import ScriptedEngine, Turn, call, has_acted, read_so_far

CONTEXT = {
    "answer": "18.02",
    "answer_type": "float",
    "answer_format": "fmt_07",
    "match": json.dumps({"rule": "abs_window", "abs_tol": 0.1}),
    "use_box_format": False,
    BUDGET_KEY: 1,
}


def _play(answer: str):
    def ceo(messages):
        seen = read_so_far(messages)
        if not has_acted(messages):
            hire = call(toolbox.HIRE, name="a", role="Chemist", description="Compute the molecular weight.")
            return Turn(calls=(hire, call(toolbox.EXIT_PLAN_MODE)))
        if "The task has ended" in seen:
            fire = call(toolbox.FIRE, name="a", delivered=answer, shortfalls="none", category="met", score=9)
            return Turn(calls=(fire,))
        return (
            Turn(text=f"It is \\boxed{{{answer}}}") if "Report from a" in seen else Turn(calls=(call(toolbox.WAIT),))
        )

    def chemist(messages):
        if has_acted(messages):
            return Turn(text="done")
        return Turn(calls=(call(toolbox.REPORT, status="done", summary=answer),))

    async def run():
        env = build_environment("organization", {"task_environment": "litmus"})
        played = await play_episode(
            env,
            "MW of water? Give \\boxed{...}.",
            CONTEXT,
            bind_episode_effort(CONTEXT, env, max_tokens=512),
            ScriptedEngine(ceo=ceo, a=chemist),
            RolloutConfig(max_tokens=512, capture_token_ids=True),
            log_prefix="test",
            keep_lost=lambda exc: False,
        )
        return env, played.trajectory

    return asyncio.run(run())


@pytest.mark.parametrize(("answer", "objective"), [("18.05", 1.0), ("18.5", 0.0)])
def test_an_organization_is_graded_by_the_litmus_contract_of_its_row(answer, objective):
    env, trajectory = _play(answer)
    metrics = env.rollout_metrics(trajectory)
    assert metrics["org/hires"] == 1.0
    assert metrics["reward/objective"] == objective


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
