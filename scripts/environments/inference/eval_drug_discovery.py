#!/usr/bin/env python
"""Single-command multi-seed evaluator for ``drug_discovery`` and ``organization(drug_discovery)`` against an
OpenAI-compatible vLLM endpoint.

Defaults match Gemma 4's official model-card sampling settings (``temperature=1.0``, ``top_p=0.95``, ``top_k=64``)
across 3 explicit seeds (``42, 43, 44``), passing per-request ``seed`` and ``top_k`` to vLLM and reporting 3-seed
mean +/- std accuracy plus Step 6 efficiency metrics (completion tokens, tool calls, derived latency, wall time).

Example:
    python scripts/environments/inference/eval_drug_discovery.py \\
        --model google/gemma-4-26B-A4B-it \\
        --base_url http://localhost:8000/v1 \\
        --dataset data/unified/eval_primary.jsonl \\
        --budget 0 --seeds 42 43 44 \\
        --output_path results/base_budget0.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from openai import APIStatusError, AsyncOpenAI
from transformers import AutoTokenizer

from halo.environments.episodes.episode_keys import ANSWER_KEY, solve_verdict
from halo.environments.episodes.reasoning_effort import EpisodeEffort, bind_episode_effort
from halo.environments.organizations.environment import BUDGET_KEY
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig, find_reasoning_end_ids, resolve_reasoning_end_token_id
from halo.environments.rollouts.engine_wire import (
    capture_request_fields,
    generation_control_fields,
    turn_from_chat_completion,
)
from halo.environments.rollouts.episode_loop import TurnGeneration, generate_turn, is_engine_fault, play_episode
from halo.environments.tasks.drug_discovery import CONTRACT_FIELDS, WORKBENCH_FIELD
from halo.inference.openai_client import build_openai_client, chat_completion

EVAL_CONTEXT_FIELDS = (*CONTRACT_FIELDS, WORKBENCH_FIELD)


def load_eval_rows(dataset: str, split: str = "test", num_examples: int = 0) -> list[dict[str, Any]]:
    """Load rows from a local JSONL file or a HuggingFace dataset ID."""
    path = Path(dataset)
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        ds = load_dataset(dataset, split=split)
        rows = [dict(r) for r in ds]
    return rows[:num_examples] if num_examples and num_examples > 0 else rows


def build_eval_extra_body(rollout: RolloutConfig, level: str | None, *, request_seed: int) -> dict[str, Any]:
    """Assemble vLLM OpenAI ``extra_body`` with ``top_k``, ``seed``, and token-ID capture fields."""
    nested = {**capture_request_fields(rollout), **generation_control_fields(rollout, level)}
    nested["seed"] = int(request_seed)
    return nested


def _is_terminal(exc: BaseException) -> bool:
    return not (isinstance(exc, APIStatusError) and is_engine_fault(exc.status_code, exc.message))


def aggregate_seed_runs(seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean +/- std across seeds for headline accuracy, per-source buckets, and efficiency metrics."""

    def _mean_std(values: list[float]) -> dict[str, float]:
        if not values:
            return {"mean": 0.0, "std": 0.0}
        mean = statistics.fmean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        return {"mean": round(mean, 4), "std": round(std, 4)}

    headline_keys = (
        "accuracy",
        "mean_reward",
        "mean_completion_tokens",
        "mean_critical_path_tokens",
        "mean_tool_calls",
        "mean_derived_latency_s",
        "mean_wall_seconds",
        "error_rate",
    )
    overall = {k: _mean_std([float(s[k]) for s in seed_summaries]) for k in headline_keys}

    sources = sorted({src for s in seed_summaries for src in s.get("by_source", {})})
    by_source = {
        src: {
            "accuracy": _mean_std(
                [float(s["by_source"][src]["accuracy"]) for s in seed_summaries if src in s["by_source"]]
            ),
            "mean_reward": _mean_std(
                [float(s["by_source"][src]["mean_reward"]) for s in seed_summaries if src in s["by_source"]]
            ),
            "count": seed_summaries[0]["by_source"][src]["count"],
        }
        for src in sources
    }

    families = sorted({fam for s in seed_summaries for fam in s.get("by_family", {})})
    by_family = {
        fam: {
            "accuracy": _mean_std(
                [float(s["by_family"][fam]["accuracy"]) for s in seed_summaries if fam in s["by_family"]]
            ),
            "count": seed_summaries[0]["by_family"][fam]["count"],
        }
        for fam in families
    }

    return {
        "num_seeds": len(seed_summaries),
        "seeds": [s["seed"] for s in seed_summaries],
        "overall": overall,
        "by_source": by_source,
        "by_family": by_family,
        "per_seed": seed_summaries,
    }


async def _run_single_seed(
    rows: list[dict[str, Any]],
    *,
    env: Any,
    client: AsyncOpenAI,
    rollout: RolloutConfig,
    seed: int,
    budget: int | None,
    success_threshold: float,
    max_workers: int,
) -> dict[str, Any]:
    random.seed(seed)
    sem = asyncio.Semaphore(max_workers)
    t_seed_start = time.monotonic()

    async def _eval_one(index: int, row: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            ctx = {ANSWER_KEY: row["answer"]}
            for field in EVAL_CONTEXT_FIELDS:
                if field in row and row[field] is not None:
                    ctx[field] = row[field]
            if budget is not None:
                ctx[BUDGET_KEY] = budget

            effort = bind_episode_effort(
                ctx,
                env,
                max_tokens=rollout.max_tokens,
                max_thinking_tokens=rollout.max_thinking_tokens,
                max_episode_tokens=rollout.max_episode_tokens,
                max_answer_tokens=rollout.max_answer_tokens,
            )
            turn_counter = 0
            generated = 0

            async def _request_turn(
                messages: list[dict[str, Any]],
                req_rollout: RolloutConfig,
                req_effort: EpisodeEffort,
                tools: list[dict[str, Any]] | None = None,
            ) -> TurnGeneration:
                nonlocal turn_counter, generated
                turn_idx = turn_counter
                turn_counter += 1
                req_seed = seed * 100_000 + index * 100 + turn_idx
                schema = env.get_tools_schema() if tools is None else tools
                extra_body = build_eval_extra_body(req_rollout, req_effort.level, request_seed=req_seed)

                async def _call() -> TurnGeneration:
                    completion = await chat_completion(
                        client,
                        model=req_rollout.model_name,
                        messages=messages,
                        max_tokens=req_rollout.max_tokens,
                        temperature=req_rollout.temperature,
                        top_p=req_rollout.top_p,
                        tools=schema or None,
                        timeout=req_rollout.request_timeout,
                        extra_body=extra_body,
                    )
                    return turn_from_chat_completion(completion.model_dump(), req_rollout)

                gen = await generate_turn(
                    _call,
                    req_rollout,
                    retry_on=(APIStatusError,),
                    giveup=_is_terminal,
                    log_prefix=f"eval seed={seed} idx={index}",
                )
                generated += gen.tokens
                return gen

            t0 = time.monotonic()
            try:
                played = await play_episode(
                    env,
                    row["prompt"],
                    ctx,
                    effort,
                    _request_turn,
                    rollout,
                    log_prefix=f"eval seed={seed} idx={index}",
                    keep_lost=lambda exc: False,
                )
                wall_s = time.monotonic() - t0
                traj = played.trajectory
                metrics = env.rollout_metrics(traj)
                objective = float(metrics.get("reward/objective", traj.total_reward))
                solved = solve_verdict(metrics)
                if solved is None:
                    solved = objective >= success_threshold
                comp_tok = generated
                crit_tok = int(round(metrics.get("org/critical_path_tokens", comp_tok)))
                return {
                    "id": row.get("id", str(index)),
                    "source": row.get("source", "default"),
                    "task_family": row.get("task_family", "default"),
                    "objective": objective,
                    "solved": bool(solved),
                    "completion_tokens": comp_tok,
                    "critical_path_tokens": crit_tok,
                    "tool_calls": float(metrics.get("episode/tool_calls", 0.0)),
                    "derived_latency_s": float(metrics.get("org/derived_latency_s", 0.0)),
                    "wall_seconds": wall_s,
                    "error": None,
                }
            except Exception as exc:
                return {
                    "id": row.get("id", str(index)),
                    "source": row.get("source", "default"),
                    "task_family": row.get("task_family", "default"),
                    "objective": 0.0,
                    "solved": False,
                    "completion_tokens": 0,
                    "critical_path_tokens": 0,
                    "tool_calls": 0.0,
                    "derived_latency_s": 0.0,
                    "wall_seconds": time.monotonic() - t0,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    records = await asyncio.gather(*(_eval_one(i, r) for i, r in enumerate(rows)))
    n = max(1, len(records))
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_src[rec["source"]].append(rec)
        by_fam[rec["task_family"]].append(rec)

    summary = {
        "seed": seed,
        "num_examples": len(records),
        "elapsed_s": round(time.monotonic() - t_seed_start, 2),
        "accuracy": round(sum(r["solved"] for r in records) / n, 4),
        "mean_reward": round(sum(r["objective"] for r in records) / n, 4),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in records) / n, 1),
        "mean_critical_path_tokens": round(sum(r["critical_path_tokens"] for r in records) / n, 1),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in records) / n, 2),
        "mean_derived_latency_s": round(sum(r["derived_latency_s"] for r in records) / n, 2),
        "mean_wall_seconds": round(sum(r["wall_seconds"] for r in records) / n, 2),
        "error_rate": round(sum(r["error"] is not None for r in records) / n, 4),
        "by_source": {
            src: {
                "count": len(items),
                "accuracy": round(sum(r["solved"] for r in items) / len(items), 4),
                "mean_reward": round(sum(r["objective"] for r in items) / len(items), 4),
            }
            for src, items in sorted(by_src.items())
        },
        "by_family": {
            fam: {
                "count": len(items),
                "accuracy": round(sum(r["solved"] for r in items) / len(items), 4),
            }
            for fam, items in sorted(by_fam.items())
        },
    }
    print(
        f"[seed={seed}] acc={summary['accuracy']:.4f} reward={summary['mean_reward']:.4f} "
        f"tok={summary['mean_completion_tokens']:.0f} tools={summary['mean_tool_calls']:.2f} "
        f"wall={summary['elapsed_s']:.1f}s err={summary['error_rate']:.3f}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="3-seed Gemma 4 evaluator for drug_discovery / organization(drug_discovery)."
    )
    p.add_argument("--model", required=True, help="Served model name (base or fine-tuned checkpoint).")
    p.add_argument("--base_url", default="http://localhost:8000/v1", help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--api_key", default=None, help="Optional API key (defaults to EMPTY for local vLLM).")
    p.add_argument("--dataset", required=True, help="Local JSONL path or HuggingFace dataset ID.")
    p.add_argument("--split", default="test", help="HF dataset split (ignored for local JSONL).")
    p.add_argument("--num_examples", type=int, default=0, help="Cap examples (0 = all).")
    p.add_argument("--env_mode", choices=("organization", "direct"), default="organization")
    p.add_argument(
        "--budget", type=int, default=0, help="Specialist budget under organization mode (0=solo, 3=swarm)."
    )
    p.add_argument("--max_turns", type=int, default=24, help="Episode turn cap.")
    p.add_argument("--max_agent_turns", type=int, default=10, help="Per-agent turn cap under organization mode.")
    p.add_argument(
        "--time_cap_seconds", type=float, default=1800.0, help="Derived latency cap (s) under organization."
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Evaluation seeds (default: 42 43 44).")
    # Gemma 4 official model-card defaults
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=64)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--max_thinking_tokens", type=int, default=None, help="Per-turn reasoning cap, as training's.")
    p.add_argument("--max_answer_tokens", type=int, default=None, help="Per-turn room past the reasoning cap.")
    p.add_argument("--max_episode_tokens", type=int, default=None, help="Episode output budget, as training's.")
    p.add_argument("--reasoning_end_token", default="<channel|>", help="Marker the server forces at the cap.")
    p.add_argument("--tokenizer", default=None, help="Tokenizer path; resolves --reasoning_end_token under a cap.")
    p.add_argument("--max_length_cutoff_recoveries", type=int, default=None, help="Cut turns retried per episode.")
    p.add_argument("--request_timeout", type=float, default=300.0)
    p.add_argument("--success_threshold", type=float, default=0.8)
    p.add_argument("--max_workers", type=int, default=32)
    p.add_argument("--output_path", type=Path, default=None, help="Optional JSON summary output path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_eval_rows(args.dataset, split=args.split, num_examples=args.num_examples)
    if args.env_mode == "organization":
        if args.max_length_cutoff_recoveries is not None:
            raise SystemExit("--max_length_cutoff_recoveries applies only under --env_mode direct")
        env = build_environment(
            "organization",
            {
                "task_environment": "drug_discovery",
                "budget_weights": {args.budget: 1.0},
                "max_turns": args.max_turns,
                "max_agent_turns": args.max_agent_turns,
                "time_cap_seconds": args.time_cap_seconds,
                "exit_reviews": False,
            },
        )
    else:
        recoveries = (
            {}
            if args.max_length_cutoff_recoveries is None
            else {"max_length_cutoff_recoveries": args.max_length_cutoff_recoveries}
        )
        env = build_environment("drug_discovery", {"max_turns": args.max_turns, **recoveries})

    capped = args.max_thinking_tokens is not None or args.max_answer_tokens is not None
    reasoning_end_token_id = None
    if capped:
        if args.tokenizer is None:
            raise SystemExit("a thinking cap needs --tokenizer to resolve --reasoning_end_token")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        reasoning_end_token_id = resolve_reasoning_end_token_id(
            find_reasoning_end_ids(tokenizer, args.reasoning_end_token)
        )
    rollout = RolloutConfig(
        model_name=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        max_thinking_tokens=args.max_thinking_tokens,
        max_answer_tokens=args.max_answer_tokens,
        max_episode_tokens=args.max_episode_tokens,
        reasoning_end_token_id=reasoning_end_token_id,
        request_timeout=args.request_timeout,
        capture_token_ids=True,
    )
    client = build_openai_client(
        base_url=args.base_url, api_key_override=args.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    )

    async def _run_all() -> list[dict[str, Any]]:
        summaries = []
        for s in args.seeds:
            summaries.append(
                await _run_single_seed(
                    rows,
                    env=env,
                    client=client,
                    rollout=rollout,
                    seed=s,
                    budget=args.budget if args.env_mode == "organization" else None,
                    success_threshold=args.success_threshold,
                    max_workers=args.max_workers,
                )
            )
        return summaries

    try:
        seed_summaries = asyncio.run(_run_all())
    finally:
        env.close()

    report = {
        "model": args.model,
        "dataset": args.dataset,
        "env_mode": args.env_mode,
        "budget": args.budget if args.env_mode == "organization" else None,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "max_thinking_tokens": args.max_thinking_tokens,
            "max_answer_tokens": args.max_answer_tokens,
            "max_episode_tokens": args.max_episode_tokens,
            "max_turns": args.max_turns,
            "max_agent_turns": args.max_agent_turns if args.env_mode == "organization" else None,
            "max_length_cutoff_recoveries": args.max_length_cutoff_recoveries,
        },
        **aggregate_seed_runs(seed_summaries),
    }
    print("\n=== 3-SEED SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "per_seed"}, indent=2))
    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved full report to {args.output_path}")


if __name__ == "__main__":
    main()
