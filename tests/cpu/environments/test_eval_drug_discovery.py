#!/usr/bin/env python
"""Offline unit tests for the 3-seed Gemma 4 drug-discovery eval harness and Modal runner (no live API calls)."""

import py_compile
import sys
from pathlib import Path

from halo.environments.rollout_config import RolloutConfig

_REPO_ROOT = Path(__file__).resolve().parents[3]
_INFER_DIR = _REPO_ROOT / "scripts/environments/inference"


def _import_eval_module():
    if str(_INFER_DIR) not in sys.path:
        sys.path.insert(0, str(_INFER_DIR))
    import eval_drug_discovery  # type: ignore[import-not-found]

    return eval_drug_discovery


def test_gemma4_model_card_sampling_defaults(monkeypatch):
    mod = _import_eval_module()
    monkeypatch.setattr(sys, "argv", ["eval_drug_discovery.py", "--model", "google/gemma-4-26B-A4B-it", "--dataset", "d.jsonl"])
    args = mod.parse_args()
    assert args.temperature == 1.0
    assert args.top_p == 0.95
    assert args.top_k == 64
    assert args.seeds == [42, 43, 44]
    assert args.env_mode == "organization"
    assert args.budget == 0


def test_build_eval_extra_body_includes_top_k_and_per_request_seed():
    mod = _import_eval_module()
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
    mod = _import_eval_module()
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
