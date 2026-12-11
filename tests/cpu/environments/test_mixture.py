#!/usr/bin/env python
"""A mixture plays each row in the environment its ``environment`` column names: every request carries only that
environment's tools, the row is graded by that environment's contract, and the trajectory is sliced by route."""

import asyncio
import json

import pytest

from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import play_episode
from tests.common.scripted_engine import ScriptedEngine, Turn

CONTRACT = {
    "answer": "18.02",
    "answer_type": "float",
    "answer_format": "fmt_07",
    "match": json.dumps({"rule": "abs_window", "abs_tol": 0.1}),
    "use_box_format": False,
}
ROUTES = {
    "litmus": {"environment_type": "litmus", "environment_kwargs": {"max_turns": 1}},
    "dd": {"environment_type": "drug_discovery"},
    "anchor": {"environment_type": "drug_discovery", "environment_kwargs": {"workbench_tools": False, "max_turns": 1}},
}


def _mixture():
    return build_environment("mixture", {"environments": ROUTES, "max_turns": 16, "tool_error_penalty": 0.0})


def _play(env, route: str, answer: str = "18.05"):
    context = {**CONTRACT, "environment": route}
    engine = ScriptedEngine(ceo=lambda messages: Turn(text=f"It is \\boxed{{{answer}}}"))

    async def run():
        return await play_episode(
            env,
            "MW of water? Give \\boxed{...}.",
            context,
            bind_episode_effort(context, env, max_tokens=512),
            engine,
            RolloutConfig(max_tokens=512, capture_token_ids=True),
            log_prefix="test",
            keep_lost=lambda exc: False,
        )

    return asyncio.run(run()), engine


def test_each_route_offers_only_its_own_tools():
    env = _mixture()
    dd_tools = sorted(tool["function"]["name"] for tool in env.environments["dd"].get_tools_schema())
    assert dd_tools
    offered = {route: _play(env, route)[1].requests[0].tools for route in ROUTES}
    assert offered == {"litmus": [], "dd": dd_tools, "anchor": []}
    assert sorted(tool["function"]["name"] for tool in env.get_tools_schema()) == dd_tools


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize(("answer", "objective"), [("18.05", 1.0), ("18.5", 0.0)])
def test_a_row_is_graded_and_sliced_by_its_route(route, answer, objective):
    env = _mixture()
    played, _ = _play(env, route, answer)
    assert env.rollout_metrics(played.trajectory)["reward/objective"] == objective
    assert played.trajectory.info["slices"]["environment"] == route


def test_a_row_naming_no_route_is_refused():
    with pytest.raises(ValueError, match="names no mixture environment"):
        _play(_mixture(), "swe")


def test_a_route_turn_cap_overrides_the_mixture_default():
    env = _mixture()
    assert (env.environments["litmus"].max_turns, env.environments["dd"].max_turns, env.max_turns) == (1, 16, 16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
