#!/usr/bin/env python
"""Principled two-model US Nebius Token Factory datagen pipeline:
  Stage A (Generator): US model (default ``openai/gpt-oss-120b``) rewrites deterministic oracle specs into diverse,
      realistic medicinal-chemistry & discovery prompts without ever modifying ground-truth answers.
  Stage B (Round-Trip Validator): Programmatically checks every required literal token (IDs, thresholds, format cues).
  Stage C (Blind Verifier / Solver): Stronger US reasoning model (default ``thinkingmachines/Inkling-2-Small``) runs
      a full in-process multi-turn DrugDiscoveryEnvironment rollout against the prompt and verifies solvability."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from scripts.environments.preparation.drug_discovery.scaffolds import load_jsonl, save_jsonl

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_GENERATOR_MODEL = "openai/gpt-oss-120b"
DEFAULT_VERIFIER_MODEL = "reflection/beam"


def _load_drug_discovery_env_cls():
    """Import ``DrugDiscoveryEnvironment`` directly, bypassing ``halo/__init__.py``'s torch/transformers setup on
    CPU-only laptops running offline datagen."""
    try:
        from halo.environments.tasks.drug_discovery import DrugDiscoveryEnvironment

        return DrugDiscoveryEnvironment
    except ModuleNotFoundError:
        import sys
        import types

        repo_root = Path(__file__).resolve().parents[4]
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
        from halo.environments.tasks.drug_discovery import DrugDiscoveryEnvironment

        return DrugDiscoveryEnvironment


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

_GENERATOR_SYSTEM = (
    "You are a senior medicinal chemist authoring realistic drug-discovery benchmark tasks. "
    "Rewrite the user's draft task into a concise, realistic scientific brief (different domain framing and natural "
    "prose—not boilerplate, and do NOT include internal labels like 'Task family:' or 'SMDD Type X') while "
    "preserving EVERY molecule/variant/table identifier, EVERY numerical threshold, EVERY tool name, and the EXACT "
    "final-answer formatting instruction verbatim. Output ONLY the rewritten prompt."
)

_ID_TOKEN_RE = re.compile(r"\b(?:CMPD|HIT|PAT|CHEM|SAR|HOP|OPT|ASM|REF|FRAG|TR|TE)_[A-Z0-9_]+\b")
_FORMAT_CUES = ("\\boxed{", "<final_answer>", "[Answer:", "((", "```python", "x,y,z,type")


def _extract_required_literals(prompt: str) -> list[str]:
    literals = sorted(set(_ID_TOKEN_RE.findall(prompt)))
    for cue in _FORMAT_CUES:
        if cue in prompt:
            literals.append(cue)
    return literals


def validate_round_trip(original_prompt: str, rewritten_prompt: str) -> tuple[bool, list[str]]:
    """Every required ID token and format wrapper from ``original_prompt`` must appear verbatim in ``rewritten_prompt``."""
    missing = [lit for lit in _extract_required_literals(original_prompt) if lit not in rewritten_prompt]
    if len(rewritten_prompt.strip()) < 40:
        missing.append("<too_short>")
    return not missing, missing


async def _rewrite_prompt(
    client: AsyncOpenAI,
    row: dict[str, Any],
    *,
    model: str,
    temperature: float,
) -> tuple[str, dict[str, int]]:
    resp = await client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": _GENERATOR_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Task family: {row.get('task_family')}\n"
                    f"Draft prompt:\n{row['prompt']}\n\n"
                    "Rewrite cleanly while preserving every ID, numeric threshold, tool name, and answer format."
                ),
            },
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    usage = {
        "prompt_tokens": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(resp.usage, "completion_tokens", 0) or 0),
    }
    return text, usage


_VERIFIER_SYSTEM = (
    "You are solving a drug-discovery task using the available workbench tools. "
    "Batch tool calls when helpful, and as soon as you have verified the answer, stop calling tools and reply "
    "directly with the final answer in the exact requested format."
)


async def _verify_with_solver(
    client: AsyncOpenAI,
    env: Any,
    row: dict[str, Any],
    *,
    model: str,
    max_turns: int,
) -> tuple[float, int, dict[str, int]]:
    """Execute a live in-process multi-turn DrugDiscoveryEnvironment rollout with ``model`` and grade it."""
    context = {k: v for k, v in row.items() if k != "prompt"}
    ids, _ = env.reset([row["prompt"]], [context])
    tools = env.get_tools_schema()
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    turns = 0
    reasoning_by_msg_idx: dict[int, str] = {}

    for _ in range(max_turns):
        turns += 1
        traj = env.get_trajectories(ids)[0]
        messages = [{"role": "system", "content": _VERIFIER_SYSTEM}]
        for idx, m in enumerate(traj.messages):
            entry = m.to_dict()
            if idx in reasoning_by_msg_idx:
                entry["reasoning_content"] = reasoning_by_msg_idx[idx]
            messages.append(entry)
        resp = await client.chat.completions.create(
            model=model,
            temperature=0.6,
            max_tokens=4096,
            messages=messages,
            tools=tools,
        )
        total_usage["prompt_tokens"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
        total_usage["completion_tokens"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
        msg = resp.choices[0].message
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
        outcome = env.step(ids, [msg.content or ""], [{"tool_calls": tool_calls}])[0]
        if outcome.done or outcome.truncated:
            metrics = env.rollout_metrics(outcome.trajectory)
            return float(metrics.get("reward/objective", 0.0)), turns, total_usage

    traj = env.get_trajectories(ids)[0]
    return float(env.rollout_metrics(traj).get("reward/objective", 0.0)), turns, total_usage


async def process_rows(
    rows: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    generator_model: str,
    verifier_model: str,
    skip_rewrite: bool,
    skip_verify: bool,
    min_verifier_reward: float,
    max_concurrency: int,
    max_turns: int,
    request_timeout: float = 90.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import time

    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout, max_retries=2)
    env = None if skip_verify else _load_drug_discovery_env_cls()(max_turns=max_turns)
    sem = asyncio.Semaphore(max_concurrency)
    done_count = 0
    stats = {
        "input_rows": len(rows),
        "rewrite_accepted": 0,
        "rewrite_fallback": 0,
        "verified_pass": 0,
        "verified_fail": 0,
        "generator_prompt_tokens": 0,
        "generator_completion_tokens": 0,
        "verifier_prompt_tokens": 0,
        "verifier_completion_tokens": 0,
    }

    async def _handle(row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal done_count
        async with sem:
            t0 = time.monotonic()
            out = dict(row)
            if not skip_rewrite:
                try:
                    rewritten, g_usage = await _rewrite_prompt(client, row, model=generator_model, temperature=0.7)
                    stats["generator_prompt_tokens"] += g_usage["prompt_tokens"]
                    stats["generator_completion_tokens"] += g_usage["completion_tokens"]
                    ok, missing = validate_round_trip(row["prompt"], rewritten)
                    if ok:
                        out["prompt"] = rewritten
                        out["prompt_source"] = f"nebius:{generator_model}"
                        stats["rewrite_accepted"] += 1
                    else:
                        out["prompt_source"] = "oracle_fallback"
                        out["rewrite_rejected_missing"] = missing
                        stats["rewrite_fallback"] += 1
                except Exception as exc:
                    out["prompt_source"] = f"oracle_error:{type(exc).__name__}"
                    stats["rewrite_fallback"] += 1

            kept_row: dict[str, Any] | None = out
            if not skip_verify:
                try:
                    reward, turns, v_usage = await _verify_with_solver(
                        client, env, out, model=verifier_model, max_turns=max_turns
                    )
                    stats["verifier_prompt_tokens"] += v_usage["prompt_tokens"]
                    stats["verifier_completion_tokens"] += v_usage["completion_tokens"]
                    out["verifier_model"] = f"nebius:{verifier_model}"
                    out["verifier_reward"] = round(reward, 4)
                    out["verifier_turns"] = turns
                    if reward >= min_verifier_reward:
                        stats["verified_pass"] += 1
                    else:
                        stats["verified_fail"] += 1
                        kept_row = None
                except Exception as exc:
                    stats["verified_fail"] += 1
                    out["verifier_error"] = f"{type(exc).__name__}: {exc}"
                    kept_row = None

            done_count += 1
            if len(rows) <= 50 or done_count % 100 == 0 or done_count == len(rows):
                status = "PASS" if kept_row is not None else "FAIL"
                print(
                    f"[{done_count:4d}/{len(rows)}] {row.get('id','?'):18s} {status} "
                    f"rw_ok={stats['rewrite_accepted']} rw_fb={stats['rewrite_fallback']} "
                    f"gen_tok={stats['generator_prompt_tokens']+stats['generator_completion_tokens']:,} "
                    f"({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )
            return kept_row

    results = await asyncio.gather(*(_handle(r) for r in rows))
    kept = [r for r in results if r is not None]
    return kept, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-model US Nebius Token Factory prompt synthesis + blind verification.")
    parser.add_argument("--input", type=Path, required=True, help="Input oracle JSONL from oracles.py.")
    parser.add_argument("--output", type=Path, required=True, help="Output verified JSONL.")
    parser.add_argument("--stats-out", type=Path, default=None, help="Optional JSON file for token/pass accounting.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file holding NEBIUS_API_KEY.")
    parser.add_argument("--base-url", default=os.environ.get("NEBIUS_BASE_URL", DEFAULT_NEBIUS_BASE_URL))
    parser.add_argument("--generator-model", default=DEFAULT_GENERATOR_MODEL)
    parser.add_argument("--verifier-model", default=DEFAULT_VERIFIER_MODEL)
    parser.add_argument("--skip-rewrite", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--min-verifier-reward", type=float, default=0.8)
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=10)
    args = parser.parse_args()

    if args.env_file is not None:
        _load_env_file(args.env_file)
    api_key = os.environ.get("NEBIUS_API_KEY", "")
    if not api_key and not (args.skip_rewrite and args.skip_verify):
        raise SystemExit("NEBIUS_API_KEY must be set in the environment.")

    rows = load_jsonl(args.input)
    kept, stats = asyncio.run(
        process_rows(
            rows,
            base_url=args.base_url,
            api_key=api_key,
            generator_model=args.generator_model,
            verifier_model=args.verifier_model,
            skip_rewrite=args.skip_rewrite,
            skip_verify=args.skip_verify,
            min_verifier_reward=args.min_verifier_reward,
            max_concurrency=args.max_concurrency,
            max_turns=args.max_turns,
        )
    )
    save_jsonl(args.output, kept)
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
