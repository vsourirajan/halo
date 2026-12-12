#!/usr/bin/env python
"""Full-suite eval of a served policy: every row of the suite is routed to its environment by its `environment` column
and graded by its `grading_mode` (examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-mixture-eval-fullsuite.yaml),
one eval_env.py pass per seed, each seed sent as vLLM's per-request `seed`. A drug-discovery row counts as solved only
at reward 1.0 (every site or held-out molecule right); every other row by its environment's success. Writes
<output_dir>/pass_<seed>.json per pass and <output_dir>/summary.json with each domain's per-seed solve rate, its
mean@k +- std over the seeds and pass@k.

    python scripts/environments/inference/eval_fullsuite.py --dataset <hub id or jsonl> --model policy --seeds 0
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import load_dataset

from halo.entrypoints.eval_contract import DEFAULT_SPLIT
from halo.env import env_str

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-mixture-eval-fullsuite.yaml"
CONTEXT_FIELDS = (
    "environment",
    "answer_type",
    "answer_format",
    "output_regex",
    "match",
    "use_box_format",
    "property_type",
    "grading_mode",
    "min_f1",
    "distance_tol",
    "workbench",
)
DRUG_DISCOVERY = "drug_discovery"
SOLVED_REWARD = 1.0 - 1e-9


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, help="Suite rows: a HuggingFace dataset id or a local jsonl.")
    p.add_argument("--dataset_config", default=None, help="Hub dataset config holding the suite (e.g. 'test').")
    p.add_argument("--split", default=None, help="Dataset split (default: eval_env.py's).")
    p.add_argument(
        "--base_url",
        default=env_str("VLLM_SERVER_URL"),
        help="OpenAI-compatible endpoint ending in /v1 (default: $VLLM_SERVER_URL).",
    )
    p.add_argument("--model", required=True, help="Served model name the requests ask for.")
    p.add_argument("--api_key", default=env_str("VLLM_API_KEY", "EMPTY"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="One pass per seed (default: one pass, seed 0).")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="Eval contract YAML.")
    p.add_argument(
        "--base_model",
        default=None,
        help="Tokenizer and config the contract resolves (default: the contract's model_name_or_path).",
    )
    p.add_argument("--max_workers", type=int, default=128, help="Concurrent episodes per pass.")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args(argv)
    if not args.base_url:
        p.error("pass --base_url or set VLLM_SERVER_URL")
    return args


def effective_config(args: argparse.Namespace) -> Path:
    """The contract the passes read, written beside their outputs so the run records what it evaluated under."""
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.base_model:
        cfg["model_name_or_path"] = args.base_model
    out = Path(args.output_dir) / "eval_config.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def run_pass(args: argparse.Namespace, config: Path, seed: int) -> Path:
    out = Path(args.output_dir) / f"pass_{seed}.json"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/environments/inference/eval_env.py"),
        "--training_config",
        str(config),
        "--dataset",
        args.dataset,
        "--prompt_field",
        "prompt",
        "--answer_field",
        "answer",
        "--id_field",
        "id",
        "--context_fields",
        *CONTEXT_FIELDS,
        "--group_by",
        "eval_group",
        "--num_examples",
        "0",
        "--num_samples",
        "1",
        "--base_url",
        args.base_url,
        "--model",
        args.model,
        "--api_key",
        args.api_key,
        "--max_workers",
        str(args.max_workers),
        "--output_path",
        str(out),
        "--save_trajectories",
        str(out.with_suffix(".traj.jsonl")),
    ]
    if args.split:
        cmd += ["--split", args.split]
    if args.dataset_config:
        cmd += ["--config", args.dataset_config]
    env = {**os.environ, "HALO_EVAL_EXTRA_BODY": json.dumps({"seed": seed})}
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, env=env)
    return out


def solved(domain: str, sample: dict) -> bool:
    if sample.get("reward") is None:
        return False
    if domain == DRUG_DISCOVERY:
        return sample["reward"] >= SOLVED_REWARD
    return bool(sample["success"])


def summarize(passes: dict[int, list[dict]], rows: dict[str, dict]) -> dict:
    """Per domain and overall: the solve rate of each seed's pass, their mean and std (ddof=1), and pass@k over the
    seeds; a row counts once per pass."""
    per_row: dict[str, list[bool]] = defaultdict(list)
    errors = 0
    for results in passes.values():
        for result in results:
            sample = result["samples"][0]
            errors += sample.get("reward") is None
            per_row[result["id"]].append(solved(rows[result["id"]]["environment"], sample))
    k = len(passes)
    groups: dict[str, list[str]] = defaultdict(list)
    for row_id, oks in per_row.items():
        if len(oks) != k:
            raise ValueError(f"row {row_id} has {len(oks)} of {k} passes")
        groups["ALL"].append(row_id)
        groups[rows[row_id]["environment"]].append(row_id)
        group = rows[row_id].get("eval_group")
        if group:
            groups[group].append(row_id)
    summary = {}
    for name, ids in sorted(groups.items()):
        rates = [statistics.fmean(per_row[i][s] for i in ids) for s in range(k)]
        summary[name] = {
            "rows": len(ids),
            "per_seed": rates,
            f"mean@{k}": statistics.fmean(rates),
            "std": statistics.stdev(rates) if k > 1 else 0.0,
            f"pass@{k}": statistics.fmean(any(per_row[i]) for i in ids),
        }
    return {"seeds": list(passes), "errors": errors, "groups": summary}


def load_rows(dataset: str, split: str | None, config: str | None = None) -> dict[str, dict]:
    """Each suite row's environment and eval group, from the local jsonl or the hub dataset the passes read."""
    path = Path(dataset)
    if path.is_file():
        with path.open() as fh:
            records = [json.loads(line) for line in fh if line.strip()]
    else:
        records = load_dataset(dataset, config, split=split or DEFAULT_SPLIT)
    return {r["id"]: {"environment": r["environment"], "eval_group": r.get("eval_group")} for r in records}


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    config = effective_config(args)
    passes = {seed: json.loads(run_pass(args, config, seed).read_text()) for seed in args.seeds}
    summary = summarize(passes, load_rows(args.dataset, args.split, args.dataset_config))
    (Path(args.output_dir) / "summary.json").write_text(json.dumps(summary, indent=1))
    k = len(args.seeds)
    for name, s in summary["groups"].items():
        mean = s[f"mean@{k}"]
        pass_k = s[f"pass@{k}"]
        print(f"{name:48s} rows={s['rows']:4d} mean@{k}={mean:.4f} +- {s['std']:.4f} pass@{k}={pass_k:.4f}")
    print(f"errors={summary['errors']}")
    return summary


if __name__ == "__main__":
    main()
