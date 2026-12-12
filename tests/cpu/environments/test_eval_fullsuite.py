#!/usr/bin/env python
"""eval_fullsuite.py's scoring and contract handling, with no server."""

import pytest
import yaml

from scripts.environments.inference import eval_fullsuite

ROWS = {
    "dd0": {"environment": "drug_discovery", "eval_group": "drug_discovery/pocket"},
    "dd1": {"environment": "drug_discovery", "eval_group": "drug_discovery/pocket"},
    "lit0": {"environment": "litmus", "eval_group": "litmus/test"},
    "anc0": {"environment": "anchor", "eval_group": "anchor/math"},
}


def _pass(outcomes: dict[str, tuple[float | None, bool]]) -> list[dict]:
    return [{"id": rid, "samples": [{"reward": r, "success": s}]} for rid, (r, s) in outcomes.items()]


def test_a_drug_discovery_row_is_solved_only_at_full_reward():
    assert eval_fullsuite.solved("drug_discovery", {"reward": 1.0, "success": True})
    assert not eval_fullsuite.solved("drug_discovery", {"reward": 0.85, "success": True})
    assert eval_fullsuite.solved("litmus", {"reward": 0.5, "success": True})
    assert not eval_fullsuite.solved("anchor", {"reward": None, "success": True})


def test_summary_reports_each_seed_their_mean_and_pass_at_k():
    passes = {
        0: _pass({"dd0": (1.0, True), "dd1": (0.9, True), "lit0": (1.0, True), "anc0": (0.0, False)}),
        1: _pass({"dd0": (0.5, False), "dd1": (1.0, True), "lit0": (0.0, False), "anc0": (None, False)}),
    }
    summary = eval_fullsuite.summarize(passes, ROWS)
    dd = summary["groups"]["drug_discovery"]
    assert dd["per_seed"] == [0.5, 0.5]
    assert dd["mean@2"] == 0.5
    assert dd["std"] == 0.0
    assert dd["pass@2"] == 1.0
    assert summary["groups"]["ALL"]["per_seed"] == [0.5, 0.25]
    assert summary["groups"]["anchor/math"]["pass@2"] == 0.0
    assert summary["errors"] == 1


def test_a_row_missing_from_a_pass_is_refused():
    passes = {0: _pass({"dd0": (1.0, True)}), 1: _pass({})}
    with pytest.raises(ValueError, match="dd0 has 1 of 2 passes"):
        eval_fullsuite.summarize(passes, ROWS)


def test_the_written_contract_samples_at_gemma_settings_and_takes_the_base_model(tmp_path):
    args = eval_fullsuite.parse_args(
        ["--dataset", "d.jsonl", "--model", "policy", "--base_url", "http://h:8000/v1", "--output_dir", str(tmp_path)]
    )
    args.base_model = "/models/local-gemma"
    cfg = yaml.safe_load(eval_fullsuite.effective_config(args).read_text())
    assert cfg["model_name_or_path"] == "/models/local-gemma"
    assert (cfg["rollout_temperature"], cfg["rollout_top_p"], cfg["rollout_top_k"]) == (1.0, 0.95, 64)
    assert cfg["environment_type"] == "mixture"
    assert set(cfg["environment_kwargs"]["environments"]) == {"litmus", "drug_discovery", "anchor"}


def test_the_endpoint_defaults_to_vllm_server_url(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_SERVER_URL", "http://vllm:8000/v1")
    args = eval_fullsuite.parse_args(["--dataset", "d.jsonl", "--model", "policy", "--output_dir", str(tmp_path)])
    assert args.base_url == "http://vllm:8000/v1"
    assert args.seeds == [0]


def test_dataset_config_is_parsed_and_forwarded_to_hub_loader(monkeypatch, tmp_path):
    args = eval_fullsuite.parse_args(
        [
            "--dataset",
            "org/suite",
            "--dataset_config",
            "test",
            "--split",
            "test",
            "--model",
            "policy",
            "--base_url",
            "http://h:8000/v1",
            "--output_dir",
            str(tmp_path),
        ]
    )
    assert args.dataset_config == "test"
    seen = {}

    def fake_load(dataset, config=None, *, split=None):
        seen.update(dataset=dataset, config=config, split=split)
        return [{"id": "r0", "environment": "litmus", "eval_group": "litmus/test"}]

    monkeypatch.setattr(eval_fullsuite, "load_dataset", fake_load)
    rows = eval_fullsuite.load_rows(args.dataset, args.split, args.dataset_config)
    assert seen == {"dataset": "org/suite", "config": "test", "split": "test"}
    assert rows == {"r0": {"environment": "litmus", "eval_group": "litmus/test"}}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
