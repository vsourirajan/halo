#!/usr/bin/env python
"""Goldilocks Pass@k degenerate-group filter, stratified mix balancer, and contamination auditor for Halo GRPO."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.environments.preparation.drug_discovery.scaffolds import (
    audit_contamination,
    load_jsonl,
    save_jsonl,
)


def load_pass_rates(path: Path) -> dict[str, float]:
    """Read per-id pass rates from JSONL (``{"id": ..., "pass_rate": ...}`` or ``{"id": ..., "rewards": [...]}``)."""
    rates: dict[str, float] = {}
    for row in load_jsonl(path):
        rid = str(row["id"])
        if "pass_rate" in row:
            rates[rid] = float(row["pass_rate"])
        elif "rewards" in row and row["rewards"]:
            rewards = [float(r) for r in row["rewards"]]
            rates[rid] = sum(r >= 1.0 for r in rewards) / len(rewards)
    return rates


def filter_goldilocks(
    rows: list[dict[str, Any]],
    pass_rates: dict[str, float],
    *,
    min_rate: float = 0.05,
    max_rate: float = 0.90,
    keep_hard_frac: float = 0.05,
    keep_easy_frac: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep frontier rows (``min_rate <= pass_rate <= max_rate``), discarding degenerate 0/8 and 8/8 groups except
    small configurable hard/easy tails."""
    rng = random.Random(seed)
    frontier: list[dict[str, Any]] = []
    hard: list[dict[str, Any]] = []
    easy: list[dict[str, Any]] = []
    unscored: list[dict[str, Any]] = []

    for row in rows:
        rid = str(row.get("id", ""))
        if rid not in pass_rates:
            unscored.append(row)
            continue
        rate = pass_rates[rid]
        enriched = {**row, "base_pass_rate": round(rate, 4)}
        if min_rate <= rate <= max_rate:
            frontier.append(enriched)
        elif rate < min_rate:
            hard.append(enriched)
        else:
            easy.append(enriched)

    n_hard = min(len(hard), int(round(len(frontier) * keep_hard_frac)))
    n_easy = min(len(easy), int(round(len(frontier) * keep_easy_frac)))
    kept = frontier + rng.sample(hard, n_hard) + rng.sample(easy, n_easy)
    rng.shuffle(kept)
    summary = {
        "total_input": len(rows),
        "frontier_kept": len(frontier),
        "hard_discarded": len(hard) - n_hard,
        "hard_tail_kept": n_hard,
        "easy_discarded": len(easy) - n_easy,
        "easy_tail_kept": n_easy,
        "unscored_dropped": len(unscored),
        "total_kept": len(kept),
    }
    return kept, summary


def balance_subtypes(
    rows: list[dict[str, Any]],
    *,
    key: str = "task_family",
    max_share: float = 0.12,
    target_total: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Cap any single ``task_family`` / property bucket at ``max_share`` of the output."""
    rng = random.Random(seed)
    total = target_total or len(rows)
    cap = max(1, int(total * max_share))
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get(key, "default")), []).append(row)

    selected: list[dict[str, Any]] = []
    for bucket_rows in buckets.values():
        rng.shuffle(bucket_rows)
        selected.extend(bucket_rows[:cap])
    rng.shuffle(selected)
    return selected[:total] if target_total is not None else selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Goldilocks Pass@k filter, mix balancer, and contamination auditor.")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="Candidate JSONL files to merge.")
    parser.add_argument("--pass-rates", type=Path, default=None, help="Base Gemma 4 26B Pass@k JSONL.")
    parser.add_argument(
        "--eval-audit", type=Path, nargs="*", default=[], help="Eval JSONL files for 0%-overlap check."
    )
    parser.add_argument("--target-total", type=int, default=3600)
    parser.add_argument("--max-subtype-share", type=float, default=0.12)
    parser.add_argument("--require-rdkit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    merged: list[dict[str, Any]] = []
    for path in args.inputs:
        merged.extend(load_jsonl(path))

    if args.pass_rates is not None:
        rates = load_pass_rates(args.pass_rates)
        merged, filter_stats = filter_goldilocks(merged, rates, seed=args.seed)
        print("Goldilocks filter:", json.dumps(filter_stats, indent=2))

    final_rows = balance_subtypes(
        merged,
        max_share=args.max_subtype_share,
        target_total=min(args.target_total, len(merged)),
        seed=args.seed,
    )

    for eval_path in args.eval_audit:
        report = audit_contamination(final_rows, load_jsonl(eval_path), require_rdkit=args.require_rdkit)
        print(f"Contamination audit vs {eval_path.name}:", json.dumps(report, indent=2))
        if not report["clean"]:
            raise SystemExit(f"Contamination detected against {eval_path}!")

    counts = Counter(str(r.get("task_family", "unknown")) for r in final_rows)
    print("Final family counts:", json.dumps(dict(sorted(counts.items())), indent=2))
    save_jsonl(args.out, final_rows)
    print(f"Wrote {len(final_rows)} calibrated rows to {args.out}")


if __name__ == "__main__":
    main()
