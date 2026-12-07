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

from scripts.environments.preparation.drug_discovery.scaffolds import (
    load_jsonl,
    measure_prompt_diversity,
    save_jsonl,
)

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

_PERSONAS: tuple[str, ...] = (
    "a concise project-lead email to a computational chemist",
    "an Electronic Lab Notebook (ELN) bench handoff note",
    "a CRO / DMPK screening work-order ticket with acceptance criteria",
    "a project-governance milestone briefing note",
    "a direct Slack/Teams handoff message from a medicinal chemistry colleague",
    "a structural-biology & biophysics assay debrief memo",
    "a hit-to-lead candidate nomination packet excerpt",
    "a formal screening study charter",
)

_GENERATOR_SYSTEM = (
    "You are a senior pharmaceutical R&D scientist authoring realistic drug-discovery tasks. "
    "Rewrite the draft task in the requested communication style with genuinely fresh phrasing, sentence structure, "
    "and realistic scientific context (do NOT copy boilerplate sentences verbatim and do NOT include internal tags "
    "like 'Task family:' or 'SMDD Type X').\n"
    "STRICT INVARIANTS — violating ANY of these invalidates the task:\n"
    "1. Preserve EVERY compound/variant/table/region/assay/tool identifier verbatim (e.g. OPT_01, REF_LEAD, DM_01, "
    "CMPD_01, pocket_residues, orthosteric_core, single_mutants, epistasis_pairs, train_summary, inspect_molecule, "
    "eval_predicate, cyp3a4, herg, cl_int, Tm_C, pIC50, logD, anchor_xyz, direction_vec, atom_a_xyz, weights_abc).\n"
    "2. Preserve EVERY numerical threshold, coordinate, count, and assay budget exactly.\n"
    "3. NEVER alter boolean logic: NEVER change 'and' to 'or', NEVER drop a negation ('NO halogen', 'NO sulfonamide', "
    "'NO carboxylic acid', 'NEITHER ... NOR'), and NEVER flip the direction of an inequality or ranking objective.\n"
    "4. Preserve the EXACT final-answer formatting instruction verbatim.\n"
    "Output ONLY the rewritten prompt."
)

_ID_TOKEN_RE = re.compile(r"\b(?:CMPD|HIT|PAT|CHEM|SAR|HOP|OPT|ASM|REF|FRAG|DM|TR|TE)_[A-Z0-9_]+\b")
_BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_EXPLICIT_EXCLUSION_RE = re.compile(r"\b(?:NO\s+[a-z]+|NEITHER\b|must\s+not\b|excluding\b)")
_ANY_NEG_RE = re.compile(r"\b(?:no|not|neither|nor|without|exclude|excluding|ignore|ignoring|omit|free of|lack|lacking|non-)\b", re.I)
_OR_LOGIC_RE = re.compile(r"\bor\b", re.I)
_SMALL_NUM_WORDS = {
    "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
    "8": "eight", "9": "nine", "10": "ten", "12": "twelve", "14": "fourteen", "16": "sixteen",
}
_FORMAT_CUES = ("\\boxed{", "<final_answer>", "[Answer:", "((", "```python", "x,y,z,type")


def _extract_required_literals(prompt: str) -> list[str]:
    literals = set(_ID_TOKEN_RE.findall(prompt))
    # Preserve every backticked technical identifier (table names, assay names, region names, tool names)
    for ident in _BACKTICK_IDENT_RE.findall(prompt):
        if len(ident) >= 3:
            literals.add(ident)
    out = sorted(literals)
    for cue in _FORMAT_CUES:
        if cue in prompt:
            out.append(cue)
    return out


def _normalize_dashes(text: str) -> str:
    return text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")


def _numeric_values(text: str) -> set[str]:
    vals: set[str] = set()
    for tok in _NUM_TOKEN_RE.findall(_normalize_dashes(text)):
        try:
            vals.add(f"{float(tok):.4g}")
        except ValueError:
            pass
    return vals


def validate_round_trip(
    original_prompt: str,
    rewritten_prompt: str,
    *,
    task_family: str = "",
) -> tuple[bool, list[str]]:
    """Strict round-trip guard: verifies every ID/identifier, format cue, numeric threshold, explicit exclusion,
    and conjunction/disjunction fidelity so LLM paraphrasing never corrupts ground-truth logic."""
    missing = [lit for lit in _extract_required_literals(original_prompt) if lit not in rewritten_prompt]
    if len(rewritten_prompt.strip()) < 60:
        missing.append("<too_short>")

    # Every numeric threshold / budget / coordinate must survive (allowing spelled-out small counts like 'eight').
    orig_nums = _numeric_values(original_prompt)
    new_nums = _numeric_values(rewritten_prompt)
    low_rew = rewritten_prompt.lower()
    dropped_nums = []
    for num in sorted(orig_nums - new_nums):
        word = _SMALL_NUM_WORDS.get(num)
        if word and re.search(rf"\b{word}\b", low_rew):
            continue
        dropped_nums.append(num)
    if dropped_nums:
        missing.append(f"<dropped_nums:{','.join(dropped_nums[:6])}>")

    # Preserve explicit exclusions ('NO halogen', 'NEITHER ... NOR', 'excluding rim').
    if _EXPLICIT_EXCLUSION_RE.search(original_prompt) and not _ANY_NEG_RE.search(rewritten_prompt):
        missing.append("<dropped_negation>")

    # Guard against accidental AND -> OR logic flips on conjunctive filter/gating families.
    if task_family not in ("pharmacophore_sar_induction", "pocket_pharmacophore_3d"):
        def _count_logic_or(txt: str) -> int:
            cleaned = re.sub(r"\bBr,?\s+or\s+I\b", "", txt, flags=re.I)
            cleaned = re.sub(r"\bno\s+[a-z\s,]+?\bor\b", "", cleaned, flags=re.I)
            return len(_OR_LOGIC_RE.findall(cleaned))

        if _count_logic_or(rewritten_prompt) > _count_logic_or(original_prompt):
            missing.append("<introduced_logic_or>")

    return not missing, missing


async def _rewrite_prompt(
    client: AsyncOpenAI,
    row: dict[str, Any],
    *,
    model: str,
    temperature: float,
    persona_index: int = 0,
) -> tuple[str, dict[str, int]]:
    persona = _PERSONAS[persona_index % len(_PERSONAS)]
    resp = await client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": _GENERATOR_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Write in the style of {persona}.\n\n"
                    f"Draft task:\n{row['prompt']}\n\n"
                    "Rewrite with fresh, varied phrasing and structure while preserving EVERY identifier, "
                    "numeric threshold, boolean/exclusion logic, tool/table name, and exact final-answer format."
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

    async def _handle(idx_row: int, row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal done_count
        async with sem:
            t0 = time.monotonic()
            out = dict(row)
            if not skip_rewrite:
                accepted = False
                last_missing: list[str] = []
                # Up to 2 attempts with rotating personas so a single strict-guard rejection retries cleanly.
                for attempt in range(2):
                    try:
                        rewritten, g_usage = await _rewrite_prompt(
                            client,
                            row,
                            model=generator_model,
                            temperature=0.85 if attempt == 0 else 0.55,
                            persona_index=idx_row + attempt * 3,
                        )
                        stats["generator_prompt_tokens"] += g_usage["prompt_tokens"]
                        stats["generator_completion_tokens"] += g_usage["completion_tokens"]
                        ok, missing = validate_round_trip(
                            row["prompt"], rewritten, task_family=str(row.get("task_family", ""))
                        )
                        if ok:
                            out["prompt"] = rewritten
                            out["prompt_source"] = f"nebius:{generator_model}"
                            stats["rewrite_accepted"] += 1
                            accepted = True
                            break
                        last_missing = missing
                    except Exception as exc:
                        last_missing = [f"error:{type(exc).__name__}"]
                if not accepted:
                    out["prompt_source"] = "oracle_fallback"
                    out["rewrite_rejected_missing"] = last_missing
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

    results = await asyncio.gather(*(_handle(i, r) for i, r in enumerate(rows)))
    kept = [r for r in results if r is not None]
    stats["diversity_before"] = measure_prompt_diversity(rows)
    stats["diversity_after"] = measure_prompt_diversity(kept)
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
