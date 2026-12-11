#!/usr/bin/env python
"""Offline unit tests for the 3-seed Gemma 4 drug-discovery eval harness and Modal runner (no live API calls)."""

import asyncio
import py_compile
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from halo.environments.rollout_config import RolloutConfig
from scripts.environments.inference import eval_drug_discovery

_INFER_DIR = Path(__file__).resolve().parents[3] / "scripts/environments/inference"


def test_gemma4_model_card_sampling_defaults(monkeypatch):
    mod = eval_drug_discovery
    monkeypatch.setattr(
        sys, "argv", ["eval_drug_discovery.py", "--model", "google/gemma-4-26B-A4B-it", "--dataset", "d.jsonl"]
    )
    args = mod.parse_args()
    assert args.temperature == 1.0
    assert args.top_p == 0.95
    assert args.top_k == 64
    assert args.seeds == [42, 43, 44]
    assert args.env_mode == "organization"
    assert args.budget == 0


def test_build_eval_extra_body_includes_top_k_and_per_request_seed():
    mod = eval_drug_discovery
    rollout = RolloutConfig(
        model_name="google/gemma-4-26B-A4B-it",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        max_tokens=4096,
        capture_token_ids=True,
    )
    body = mod.build_eval_extra_body(rollout, None, request_seed=4200100)
    assert body["top_k"] == 64
    assert body["seed"] == 4200100


def test_aggregate_seed_runs_computes_exact_mean_std_and_buckets():
    mod = eval_drug_discovery
    runs = [
        {
            "seed": 42,
            "accuracy": 0.60,
            "mean_reward": 0.62,
            "mean_completion_tokens": 1000.0,
            "mean_critical_path_tokens": 700.0,
            "mean_tool_calls": 3.0,
            "mean_derived_latency_s": 14.0,
            "mean_wall_seconds": 8.0,
            "error_rate": 0.0,
            "by_source": {"litmus_v02": {"count": 150, "accuracy": 0.50, "mean_reward": 0.50}},
            "by_family": {"smdd_3d": {"count": 20, "accuracy": 0.70}},
        },
        {
            "seed": 43,
            "accuracy": 0.66,
            "mean_reward": 0.68,
            "mean_completion_tokens": 1200.0,
            "mean_critical_path_tokens": 800.0,
            "mean_tool_calls": 3.5,
            "mean_derived_latency_s": 16.0,
            "mean_wall_seconds": 9.0,
            "error_rate": 0.0,
            "by_source": {"litmus_v02": {"count": 150, "accuracy": 0.56, "mean_reward": 0.56}},
            "by_family": {"smdd_3d": {"count": 20, "accuracy": 0.76}},
        },
        {
            "seed": 44,
            "accuracy": 0.63,
            "mean_reward": 0.65,
            "mean_completion_tokens": 1100.0,
            "mean_critical_path_tokens": 750.0,
            "mean_tool_calls": 3.25,
            "mean_derived_latency_s": 15.0,
            "mean_wall_seconds": 8.5,
            "error_rate": 0.0,
            "by_source": {"litmus_v02": {"count": 150, "accuracy": 0.53, "mean_reward": 0.53}},
            "by_family": {"smdd_3d": {"count": 20, "accuracy": 0.73}},
        },
    ]
    agg = mod.aggregate_seed_runs(runs)
    assert agg["num_seeds"] == 3
    assert agg["seeds"] == [42, 43, 44]
    assert agg["overall"]["accuracy"] == {"mean": 0.63, "std": 0.03}
    assert agg["overall"]["mean_critical_path_tokens"] == {"mean": 750.0, "std": 50.0}
    assert agg["by_source"]["litmus_v02"]["accuracy"] == {"mean": 0.53, "std": 0.03}
    assert agg["by_source"]["litmus_v02"]["count"] == 150
    assert agg["by_family"]["smdd_3d"]["accuracy"] == {"mean": 0.73, "std": 0.03}


def test_eval_modal_compiles_cleanly():
    py_compile.compile(str(_INFER_DIR / "eval_modal.py"), doraise=True)


def test_episode_binds_the_turn_caps_and_counts_every_generated_token(monkeypatch):
    mod = eval_drug_discovery
    bound = {}

    class _Env:
        reasoning_effort = None

        def get_tools_schema(self):
            return []

        def rollout_metrics(self, trajectory):
            return {"reward/objective": 1.0}

    async def _generate_turn(call, rollout, **_):
        return mod.TurnGeneration(text="", tool_calls=[], reasoning="", tokens=1000)

    async def _play_episode(env, prompt, ctx, effort, request_turn, rollout, **_):
        bound["caps"] = effort.turn_caps(0)
        for _ in range(3):
            await request_turn([], rollout, effort)
        return SimpleNamespace(trajectory=SimpleNamespace(total_reward=1.0))

    monkeypatch.setattr(mod, "generate_turn", _generate_turn)
    monkeypatch.setattr(mod, "play_episode", _play_episode)
    rollout = RolloutConfig(
        max_tokens=8192, max_thinking_tokens=6144, max_answer_tokens=2048, max_episode_tokens=32768
    )
    summary = asyncio.run(
        mod._run_single_seed(
            [{"id": "r0", "prompt": "p", "answer": "a"}],
            env=_Env(),
            client=None,
            rollout=rollout,
            seed=42,
            budget=None,
            success_threshold=0.8,
            max_workers=1,
        )
    )
    assert bound["caps"] == {"max_tokens": 8192, "max_thinking_tokens": 6144}
    assert summary["mean_completion_tokens"] == 3000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
