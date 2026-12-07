#!/usr/bin/env python
"""Multi-seed (mean@k & pass@k) evaluator for ``DrugDiscoveryEnvironment`` against Nebius Token Factory
(or any OpenAI-compatible chat-completions API) without requiring torch/vLLM.

Matches ``eval_drug_discovery.py``'s exact grading contract (``DrugDiscoveryEnvironment``, ``success_threshold=0.8``),
preserves ``reasoning_content`` across multi-turn rollouts, supports incremental JSONL checkpointing/resume, and
reports mean@k +/- std plus pass@k overall, by source (``drug_discovery_v3`` vs ``litmus_v0.2``), and by DD family.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"

SYSTEM_PROMPT = (
    "You are solving a drug-discovery or chemistry task. "
    "When the task references workbench data (molecules, assays, knowledge-base tables, or training sets), "
    "use the available workbench tools (batching calls when helpful) before answering. "
    "When a task is closed-book with no workbench data, answer directly without calling workbench lookup tools. "
    "Once you have verified your answer, reply directly in the exact requested format."
)


def _load_drug_discovery_env_cls():
    """Import ``DrugDiscoveryEnvironment`` on CPU-only hosts without torch/transformers/numpy."""
    try:
        from halo.environments.tasks.drug_discovery import CONTRACT_FIELDS, WORKBENCH_FIELD, DrugDiscoveryEnvironment

        return DrugDiscoveryEnvironment, CONTRACT_FIELDS, WORKBENCH_FIELD
    except ModuleNotFoundError:
        repo_root = Path(__file__).resolve().parents[3]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        if "halo" not in sys.modules:
            pkg = types.ModuleType("halo")
            pkg.__path__ = [str(repo_root / "halo")]
            sys.modules["halo"] = pkg
        if "numpy" not in sys.modules:
            np_stub = types.ModuleType("numpy")
            np_stub.ndarray = object
            sys.modules["numpy"] = np_stub
        if "transformers" not in sys.modules:
            tf_stub = types.ModuleType("transformers")
            tf_stub.AutoTokenizer = object
            sys.modules["transformers"] = tf_stub
        from halo.environments.tasks.drug_discovery import CONTRACT_FIELDS, WORKBENCH_FIELD, DrugDiscoveryEnvironment

        return DrugDiscoveryEnvironment, CONTRACT_FIELDS, WORKBENCH_FIELD


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4)}


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


async def _chat_with_retries(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    max_retries: int = 8,
) -> Any:
    delay = 3.0
    for attempt in range(max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "seed": seed,
            }
            if tools:
                kwargs["tools"] = tools
            return await client.chat.completions.create(**kwargs)
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable(exc):
                raise
            await asyncio.sleep(min(delay, 45.0))
            delay *= 1.8
    raise RuntimeError("Unreachable retry exit")


async def _eval_episode(
    client: AsyncOpenAI,
    env: Any,
    row: dict[str, Any],
    *,
    contract_fields: tuple[str, ...],
    workbench_field: str,
    row_idx: int,
    seed: int,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    max_turns: int,
    success_threshold: float,
) -> dict[str, Any]:
    ctx: dict[str, Any] = {"answer": row["answer"]}
    for field in (*contract_fields, workbench_field):
        if field in row and row[field] is not None:
            ctx[field] = row[field]

    t0 = time.monotonic()
    ids, _ = env.reset([row["prompt"]], [ctx])
    tools = env.get_tools_schema()
    reasoning_by_msg_idx: dict[int, str] = {}
    prompt_tokens = 0
    completion_tokens = 0
    turns = 0

    try:
        for turn_idx in range(max_turns):
            turns += 1
            traj = env.get_trajectories(ids)[0]
            messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
            for idx, m in enumerate(traj.messages):
                entry = m.to_dict()
                if idx in reasoning_by_msg_idx:
                    entry["reasoning_content"] = reasoning_by_msg_idx[idx]
                messages.append(entry)

            req_seed = seed * 100_000 + row_idx * 100 + turn_idx
            resp = await _chat_with_retries(
                client,
                model=model,
                messages=messages,
                tools=tools,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=req_seed,
            )
            if resp.usage is not None:
                prompt_tokens += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                completion_tokens += int(getattr(resp.usage, "completion_tokens", 0) or 0)

            choice = resp.choices[0]
            msg = choice.message
            finish_reason = getattr(choice, "finish_reason", None)
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if reasoning:
                reasoning_by_msg_idx[len(traj.messages)] = reasoning

            tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in (msg.tool_calls or [])
            ]
            step_ctx: dict[str, Any] = {
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "last_turn": turn_idx == max_turns - 1,
            }
            outcome = env.step(ids, [msg.content or ""], [step_ctx])[0]
            if outcome.done or outcome.truncated:
                metrics = env.rollout_metrics(outcome.trajectory)
                objective = float(metrics.get("reward/objective", outcome.trajectory.total_reward))
                return {
                    "seed": seed,
                    "id": str(row.get("id", row_idx)),
                    "source": str(row.get("source", "default")),
                    "task_family": str(row.get("task_family", "default")),
                    "objective": round(objective, 6),
                    "solved": bool(objective >= success_threshold),
                    "turns": turns,
                    "tool_calls": float(metrics.get("episode/tool_calls", 0.0)),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "wall_seconds": round(time.monotonic() - t0, 2),
                    "truncated": bool(outcome.truncated),
                    "error": None,
                }

        traj = env.get_trajectories(ids)[0]
        metrics = env.rollout_metrics(traj)
        objective = float(metrics.get("reward/objective", traj.total_reward))
        return {
            "seed": seed,
            "id": str(row.get("id", row_idx)),
            "source": str(row.get("source", "default")),
            "task_family": str(row.get("task_family", "default")),
            "objective": round(objective, 6),
            "solved": bool(objective >= success_threshold),
            "turns": turns,
            "tool_calls": float(metrics.get("episode/tool_calls", 0.0)),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "wall_seconds": round(time.monotonic() - t0, 2),
            "truncated": True,
            "error": None,
        }
    except Exception as exc:
        return {
            "seed": seed,
            "id": str(row.get("id", row_idx)),
            "source": str(row.get("source", "default")),
            "task_family": str(row.get("task_family", "default")),
            "objective": 0.0,
            "solved": False,
            "turns": turns,
            "tool_calls": 0.0,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "wall_seconds": round(time.monotonic() - t0, 2),
            "truncated": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _family_bucket(rec: dict[str, Any]) -> str:
    if rec["source"] == "litmus_v0.2":
        return "litmus_v0.2"
    return rec["task_family"]


def aggregate_records(records: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_seed[int(rec["seed"])].append(rec)
        by_id[rec["id"]].append(rec)

    per_seed = []
    for s in seeds:
        s_recs = by_seed.get(s, [])
        n = max(1, len(s_recs))
        src_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        fam_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in s_recs:
            src_map[r["source"]].append(r)
            fam_map[_family_bucket(r)].append(r)
        per_seed.append(
            {
                "seed": s,
                "num_examples": len(s_recs),
                "accuracy": round(sum(r["solved"] for r in s_recs) / n, 4),
                "mean_reward": round(sum(r["objective"] for r in s_recs) / n, 4),
                "mean_turns": round(sum(r["turns"] for r in s_recs) / n, 2),
                "mean_tool_calls": round(sum(r["tool_calls"] for r in s_recs) / n, 2),
                "mean_completion_tokens": round(sum(r["completion_tokens"] for r in s_recs) / n, 1),
                "mean_wall_seconds": round(sum(r["wall_seconds"] for r in s_recs) / n, 2),
                "error_rate": round(sum(r["error"] is not None for r in s_recs) / n, 4),
                "prompt_tokens": sum(r["prompt_tokens"] for r in s_recs),
                "completion_tokens": sum(r["completion_tokens"] for r in s_recs),
                "by_source": {
                    src: {
                        "count": len(items),
                        "accuracy": round(sum(r["solved"] for r in items) / len(items), 4),
                        "mean_reward": round(sum(r["objective"] for r in items) / len(items), 4),
                    }
                    for src, items in sorted(src_map.items())
                },
                "by_family": {
                    fam: {
                        "count": len(items),
                        "accuracy": round(sum(r["solved"] for r in items) / len(items), 4),
                        "mean_reward": round(sum(r["objective"] for r in items) / len(items), 4),
                    }
                    for fam, items in sorted(fam_map.items())
                },
            }
        )

    # pass@k across all seeds per item
    pass_overall = sum(any(r["solved"] for r in items) for items in by_id.values()) / max(1, len(by_id))
    src_ids: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    fam_ids: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for items in by_id.values():
        src_ids[items[0]["source"]].append(items)
        fam_ids[_family_bucket(items[0])].append(items)

    headline_keys = (
        "accuracy",
        "mean_reward",
        "mean_turns",
        "mean_tool_calls",
        "mean_completion_tokens",
        "mean_wall_seconds",
        "error_rate",
    )
    overall = {k: _mean_std([float(s[k]) for s in per_seed]) for k in headline_keys}
    overall[f"pass@{len(seeds)}"] = round(pass_overall, 4)
    overall["total_prompt_tokens"] = sum(s["prompt_tokens"] for s in per_seed)
    overall["total_completion_tokens"] = sum(s["completion_tokens"] for s in per_seed)

    sources = sorted({src for s in per_seed for src in s["by_source"]})
    by_source = {
        src: {
            "count": per_seed[0]["by_source"][src]["count"],
            "accuracy": _mean_std([float(s["by_source"][src]["accuracy"]) for s in per_seed if src in s["by_source"]]),
            "mean_reward": _mean_std(
                [float(s["by_source"][src]["mean_reward"]) for s in per_seed if src in s["by_source"]]
            ),
            f"pass@{len(seeds)}": round(
                sum(any(r["solved"] for r in items) for items in src_ids[src]) / max(1, len(src_ids[src])), 4
            ),
        }
        for src in sources
    }

    families = sorted({fam for s in per_seed for fam in s["by_family"]})
    by_family = {
        fam: {
            "count": per_seed[0]["by_family"][fam]["count"],
            "accuracy": _mean_std([float(s["by_family"][fam]["accuracy"]) for s in per_seed if fam in s["by_family"]]),
            "mean_reward": _mean_std(
                [float(s["by_family"][fam]["mean_reward"]) for s in per_seed if fam in s["by_family"]]
            ),
            f"pass@{len(seeds)}": round(
                sum(any(r["solved"] for r in items) for items in fam_ids[fam]) / max(1, len(fam_ids[fam])), 4
            ),
        }
        for fam in families
    }

    return {
        "num_seeds": len(seeds),
        "seeds": seeds,
        "overall": overall,
        "by_source": by_source,
        "by_family": by_family,
        "per_seed": per_seed,
    }


async def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    env_cls, contract_fields, workbench_field = _load_drug_discovery_env_cls()
    with Path(args.dataset).open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if args.num_examples and args.num_examples > 0:
        # Stratified preview: take half Litmus and half DD if mixed
        lit = [r for r in rows if r.get("source") == "litmus_v0.2"]
        dd = [r for r in rows if r.get("source") != "litmus_v0.2"]
        if lit and dd:
            half = max(1, args.num_examples // 2)
            rows = lit[:half] + dd[: args.num_examples - half]
        else:
            rows = rows[: args.num_examples]

    # Load existing clean checkpoint entries (auto-retry any errored rows)
    completed: dict[tuple[int, str], dict[str, Any]] = {}
    ckpt_path: Path | None = args.checkpoint_jsonl
    if ckpt_path is not None and ckpt_path.is_file():
        with ckpt_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("error") is None:
                    completed[(int(rec["seed"]), str(rec["id"]))] = rec
        if completed:
            print(f"Resumed {len(completed)} clean episodes from {ckpt_path}", flush=True)

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    client = AsyncOpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.request_timeout,
        max_retries=0,
    )
    env = env_cls(max_turns=args.max_turns)
    sem = asyncio.Semaphore(args.max_concurrency)
    lock = asyncio.Lock()

    total_jobs = len(args.seeds) * len(rows)
    done_jobs = 0
    t_start = time.monotonic()

    pending: list[tuple[int, int, dict[str, Any]]] = []
    for seed in args.seeds:
        for idx, row in enumerate(rows):
            key = (seed, str(row.get("id", idx)))
            if key in completed:
                done_jobs += 1
            else:
                pending.append((seed, idx, row))

    print(
        f"[{args.model}] dataset={Path(args.dataset).name} rows={len(rows)} seeds={args.seeds} "
        f"pending={len(pending)}/{total_jobs} concurrency={args.max_concurrency} "
        f"temp={args.temperature} top_p={args.top_p} max_tokens={args.max_tokens} max_turns={args.max_turns}",
        flush=True,
    )

    async def _worker(seed: int, idx: int, row: dict[str, Any]) -> None:
        nonlocal done_jobs
        async with sem:
            rec = await _eval_episode(
                client,
                env,
                row,
                contract_fields=contract_fields,
                workbench_field=workbench_field,
                row_idx=idx,
                seed=seed,
                model=args.model,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                max_turns=args.max_turns,
                success_threshold=args.success_threshold,
            )
            async with lock:
                completed[(seed, rec["id"])] = rec
                if ckpt_path is not None:
                    with ckpt_path.open("a", encoding="utf-8") as out_fh:
                        out_fh.write(json.dumps(rec) + "\n")
                done_jobs += 1
                if done_jobs % 50 == 0 or done_jobs == total_jobs:
                    elapsed = time.monotonic() - t_start
                    vals = list(completed.values())
                    acc = sum(r["solved"] for r in vals) / max(1, len(vals))
                    errs = sum(r["error"] is not None for r in vals)
                    print(
                        f"  [{args.model}] {done_jobs}/{total_jobs} ({100*done_jobs/total_jobs:.1f}%) "
                        f"running_acc={acc:.4f} errs={errs} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    try:
        await asyncio.gather(*(_worker(s, i, r) for s, i, r in pending))
    finally:
        await client.close()

    valid_ids = {str(r.get("id", i)) for i, r in enumerate(rows)}
    final_records = [
        rec for (s, rid), rec in completed.items() if s in args.seeds and rid in valid_ids
    ]
    report = {
        "model": args.model,
        "dataset": str(args.dataset),
        "num_rows": len(rows),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "max_turns": args.max_turns,
            "success_threshold": args.success_threshold,
        },
        "wall_seconds": round(time.monotonic() - t_start, 2),
        **aggregate_records(final_records, list(args.seeds)),
    }
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-seed (mean@k & pass@k) Nebius API evaluator for DrugDiscoveryEnvironment.")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--base_url", default=DEFAULT_NEBIUS_BASE_URL)
    p.add_argument("--api_key", default=None)
    p.add_argument("--env_file", type=Path, default=Path("/Users/vaibhavsourirajan/Documents/Programming/halo_competition/halo-private/.env"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--max_turns", type=int, default=16)
    p.add_argument("--success_threshold", type=float, default=0.8)
    p.add_argument("--max_concurrency", type=int, default=24)
    p.add_argument("--request_timeout", type=float, default=180.0)
    p.add_argument("--num_examples", type=int, default=0)
    p.add_argument("--checkpoint_jsonl", type=Path, default=None)
    p.add_argument("--output_path", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.env_file:
        _load_env_file(args.env_file)
    args.api_key = args.api_key or os.environ.get("NEBIUS_API_KEY")
    if not args.api_key:
        raise SystemExit("Missing NEBIUS_API_KEY (pass --api_key or set in --env_file).")

    report = asyncio.run(run_eval(args))
    print(f"\n=== {args.model} SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "per_seed"}, indent=2))
    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
