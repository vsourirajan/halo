#!/usr/bin/env python
"""Build the unified, Arrow-schema-consistent Training Candidate pool and Evaluation splits for Halo's
``DrugDiscoveryEnvironment`` (``drug_discovery``) and ``OrganizationEnvironment(task_environment="drug_discovery")``:

  - train_candidates.jsonl   (~9,400 rows ready for Gemma 4 26B Pass@8 Goldilocks filtering)
      * 35% target slice: 3,500 stratified Litmus v0.2 train rows (0% val molecule overlap)
      * 40% target slice: 3,600 Drug Discovery DDB 7-axis + SMDD 5-type rows (0% scaffold overlap)
      * 15% target slice: 1,500 WebInstruct-verified STEM/Bio/Math rows (numeric/MC/bool only)
      * 10% target slice:   800 deterministic multi-constraint Instruction-Following & format-diversity rows
  - eval_primary.jsonl       (267 rows: 150 stratified Litmus v0.2 val + 117 verified DD held-out scaffolds)
  - eval_litmus_val_full.jsonl (2,056 rows: full Litmus v0.2 validation split)
  - eval_fresh_100.jsonl     (100 verified DD fresh-scaffold rows for Judging Step 2 dry-run)
  - eval_general_check_200.jsonl (200 rows: 50 Math, 50 General Knowledge, 50 IF, 50 Tool Use for Step 4 guard)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from rdkit import Chem, RDLogger

from halo.environments.tasks.drug_discovery import DrugDiscoveryEnvironment
from scripts.environments.preparation.drug_discovery.oracles import generate_tasks, load_molecule_pool
from scripts.environments.preparation.drug_discovery.scaffolds import (
    audit_contamination,
    load_jsonl,
    molecule_identity,
    save_jsonl,
)

RDLogger.DisableLog("rdApp.*")

# Every output row carries these exact keys with consistent types for clean HF Arrow / Halo loading.
_UNIFORM_DEFAULTS: dict[str, Any] = {
    "id": "",
    "source": "",
    "task_family": "",
    "prompt": "",
    "answer": "",
    "answer_type": "",
    "answer_format": "",
    "output_regex": None,
    "match": "",
    "use_box_format": False,
    "property_type": "",
    "grading_mode": "litmus",
    "min_f1": None,
    "distance_tol": 1.5,
    "workbench": "",
}

_FORMATS_WITH_INSTRUCTIONS: tuple[tuple[str, str], ...] = (
    ("fmt_00", "Wrap your final answer in double parentheses: ((answer))."),
    ("fmt_01", "Format your final answer as (Answer: value)."),
    ("fmt_04", "Format your final answer as [Answer: value]."),
    ("fmt_05", "Wrap your final answer in double brackets: [[value]]."),
    ("fmt_07", "Wrap your final answer in \\boxed{value}."),
    ("fmt_09", "Wrap your final answer in double braces: {{value}}."),
    ("fmt_11", "Wrap your final answer in double angle brackets: <<value>>."),
    ("fmt_14", "Format your final answer as <Answer: value>."),
    ("fmt_15", "Wrap your final answer in <final_answer>value</final_answer>."),
    ("fmt_18", "Format your final answer as **Answer: value**."),
    ("fmt_21", "Format your final answer as ## Answer: value ##."),
    ("fmt_24", "End with a line: Final Answer -> value"),
    ("fmt_28", "End with a line: Final Answer = value"),
    ("fmt_30", "End with a line: Final Answer: value"),
)

_MC_LETTER_RE = re.compile(r"^\(?([A-Ja-j])\)?\.?$")
_MC_OPT_A_RE = re.compile(r"(?:^|\n|\s)(?:\(?A[).:]|\*\*A\*\*|A\s*[-–:])")
_MC_OPT_B_RE = re.compile(r"(?:^|\n|\s)(?:\(?B[).:]|\*\*B\*\*|B\s*[-–:])")
_VISUAL_REF_RE = re.compile(
    r"\b(?:shown in the (?:figure|diagram|graph|image|picture)|refer to the (?:figure|diagram|image)|see figure\s*\d*)\b",
    re.I,
)
_CLEAN_NUM_RE = re.compile(r"^[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?$")


def normalize_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce ``raw`` into the exact uniform Arrow-safe schema."""
    row = dict(_UNIFORM_DEFAULTS)
    for k in row:
        if k in raw and raw[k] is not None:
            row[k] = raw[k]
    row["id"] = str(row["id"])
    row["source"] = str(row["source"])
    row["task_family"] = str(row["task_family"])
    row["prompt"] = str(row["prompt"])
    row["answer"] = str(row["answer"])
    row["answer_type"] = str(row["answer_type"] or "")
    row["answer_format"] = str(row["answer_format"] or "")
    row["output_regex"] = None if row["output_regex"] in (None, "") else str(row["output_regex"])
    if isinstance(row["match"], dict):
        row["match"] = json.dumps(row["match"], sort_keys=True)
    else:
        row["match"] = str(row["match"] or "")
    row["use_box_format"] = bool(row["use_box_format"])
    row["property_type"] = str(row["property_type"] or "")
    row["grading_mode"] = str(row["grading_mode"] or "litmus")
    row["min_f1"] = None if row["min_f1"] is None else float(row["min_f1"])
    row["distance_tol"] = float(row["distance_tol"] if row["distance_tol"] is not None else 1.5)
    if isinstance(row["workbench"], dict):
        row["workbench"] = json.dumps(row["workbench"])
    else:
        row["workbench"] = str(row["workbench"] or "")
    return row


def _extract_smiles_from_text(text: str) -> list[str]:
    """In Litmus v0.2, SMILES strings sit on standalone lines (or single non-prose tokens); skip English words."""
    out = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or " " in line or len(line) < 4:
            continue
        if not any(c in line for c in "CNOPSFIBrcnops"):
            continue
        if Chem.MolFromSmiles(line) is not None:
            out.append(line)
    if out:
        return out
    for tok in text.split():
        cand = tok.strip(".,;:()[]{}<>\"'")
        if len(cand) < 5 or cand.isalpha() or not any(c in cand for c in "CNOPSFIBrcnops"):
            continue
        if Chem.MolFromSmiles(cand) is not None:
            out.append(cand)
    return out


def _convert_litmus_row(raw: dict[str, Any], idx: int, split_tag: str) -> dict[str, Any] | None:
    rcp = raw.get("responses_create_params") or {}
    inputs = rcp.get("input") or []
    prompt = inputs[0].get("content", "") if inputs and isinstance(inputs[0], dict) else ""
    if not prompt.strip():
        return None
    output_regex = raw.get("output_regex")
    if output_regex is not None:
        try:
            pat = re.compile(output_regex, re.S)
            if pat.groups != 1:
                return None
        except re.error:
            return None
    meta = raw.get("metadata") or {}
    uid = meta.get("uuid") if isinstance(meta, dict) else None
    prop = str(raw.get("property") or raw.get("question_family") or "litmus")
    return normalize_row(
        {
            "id": f"litmus_{split_tag}_{uid or idx}",
            "source": "litmus_v0.2",
            "task_family": f"litmus_{prop}",
            "prompt": prompt,
            "answer": str(raw.get("expected_answer", "")),
            "answer_type": str(raw.get("answer_type") or ""),
            "answer_format": str(raw.get("answer_format") or ""),
            "output_regex": output_regex,
            "match": raw.get("match") or "",
            "use_box_format": bool(raw.get("use_box_format", False)),
            "property_type": str(raw.get("property_type") or ""),
            "grading_mode": "litmus",
            "workbench": "",
        }
    )


def _stratified_sample(rows: list[dict[str, Any]], key: str, total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get(key, "default"))].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    selected: list[dict[str, Any]] = []
    keys = sorted(buckets)
    idx = 0
    while len(selected) < total and keys:
        next_keys = []
        for k in keys:
            if buckets[k]:
                selected.append(buckets[k].pop())
                if len(selected) >= total:
                    break
                if buckets[k]:
                    next_keys.append(k)
        keys = next_keys
        idx += 1
    rng.shuffle(selected)
    return selected


def build_litmus_splits(
    *,
    train_count: int,
    eval_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load Litmus v0.2 train & validation, enforce 0% molecule overlap from val into train, and stratify."""
    ds_id = "nvidia/Nemotron-RL-litmus-bench-v0.2"
    val_ds = load_dataset(ds_id, split="validation")
    val_all: list[dict[str, Any]] = []
    val_ik: set[str] = set()
    val_prompts: set[str] = set()

    for idx, raw in enumerate(val_ds):
        conv = _convert_litmus_row(dict(raw), idx, "val")
        if conv is None:
            continue
        val_all.append(conv)
        val_prompts.add(conv["prompt"].strip().lower())
        for smi in _extract_smiles_from_text(conv["prompt"]):
            ident = molecule_identity(smi, require_rdkit=True)
            if ident is not None:
                val_ik.add(ident.inchikey_14)

    train_ds = load_dataset(ds_id, split="train")
    train_all: list[dict[str, Any]] = []
    for idx, raw in enumerate(train_ds):
        conv = _convert_litmus_row(dict(raw), idx, "train")
        if conv is not None and conv["prompt"].strip().lower() not in val_prompts:
            train_all.append(conv)

    # Oversample stratified pool first, then RDKit InChIKey-dedup against val so we finish in seconds, not minutes.
    oversampled = _stratified_sample(train_all, "task_family", min(len(train_all), int(train_count * 1.4)), seed=seed)
    train_clean: list[dict[str, Any]] = []
    dropped_overlap = 0
    for conv in oversampled:
        leaked = False
        for smi in _extract_smiles_from_text(conv["prompt"]):
            ident = molecule_identity(smi, require_rdkit=True)
            if ident is not None and ident.inchikey_14 in val_ik:
                leaked = True
                break
        if leaked:
            dropped_overlap += 1
            continue
        train_clean.append(conv)

    print(
        f"Litmus v0.2: val_all={len(val_all)}, oversampled={len(oversampled)}, train_clean={len(train_clean)} "
        f"(dropped {dropped_overlap} rows overlapping val InChIKeys)",
        flush=True,
    )
    train_sample = _stratified_sample(train_clean, "task_family", train_count, seed=seed)
    eval_sample = _stratified_sample(val_all, "task_family", eval_count, seed=seed + 1)
    return train_sample, eval_sample, val_all


def _parse_webinstruct_row(raw: dict[str, Any], rng: random.Random, source: str, prefix: str) -> dict[str, Any] | None:
    q = str(raw.get("question") or "").strip()
    a = str(raw.get("answer") or "").strip()
    atype = str(raw.get("answer_type") or "").strip()
    cat = str(raw.get("category") or "Other").strip()
    if len(q) < 40 or len(q) > 2500 or not a:
        return None
    if _VISUAL_REF_RE.search(q):
        return None

    fmt_id, fmt_instr = rng.choice(_FORMATS_WITH_INSTRUCTIONS)
    if atype == "Integer":
        cleaned = a.replace(",", "").replace("$", "").strip()
        if not re.fullmatch(r"[+-]?\d+", cleaned):
            return None
        lit_type, match_rule, expected = "float", {"rule": "exact"}, cleaned
    elif atype == "Float":
        cleaned = a.replace(",", "").replace("$", "").strip()
        if not _CLEAN_NUM_RE.fullmatch(cleaned):
            return None
        try:
            val = float(cleaned)
        except ValueError:
            return None
        match_rule = (
            {"rule": "abs_window", "abs_tol": 1e-3} if abs(val) < 1e-2 else {"rule": "rel_window", "rel_tol": 0.01}
        )
        lit_type, expected = "float", cleaned
    elif atype == "Boolean":
        low = a.lower()
        if low in ("true", "yes", "1"):
            expected = "true"
        elif low in ("false", "no", "0"):
            expected = "false"
        else:
            return None
        lit_type, match_rule = "bool", {"rule": "bool_eq"}
    elif atype == "Multiple Choice":
        m = _MC_LETTER_RE.fullmatch(a)
        if not m:
            return None
        # Reject broken MC questions that omit explicit choice options in the prompt text.
        if not (_MC_OPT_A_RE.search(q) and _MC_OPT_B_RE.search(q)):
            return None
        lit_type, match_rule, expected = "string", {"rule": "string_eq"}, m.group(1).upper()
    else:
        return None

    prompt = f"{q}\n\n{fmt_instr}"
    slug = re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_") or "other"
    return normalize_row(
        {
            "id": f"{prefix}_{raw.get('id', rng.randrange(10**9))}",
            "source": source,
            "task_family": f"stem_{slug}",
            "prompt": prompt,
            "answer": expected,
            "answer_type": lit_type,
            "answer_format": fmt_id,
            "match": match_rule,
            "grading_mode": "litmus",
        }
    )


def build_webinstruct_slices(
    *,
    train_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream WebInstruct-verified ``train`` (STEM/Bio/Math) and ``test`` (50 Math + 50 General Knowledge)."""
    rng = random.Random(seed)
    test_ds = load_dataset("TIGER-Lab/WebInstruct-verified", split="test")
    test_math: list[dict[str, Any]] = []
    test_gk: list[dict[str, Any]] = []
    test_questions: set[str] = set()

    gk_cats = {
        "History",
        "Economics",
        "Business",
        "Physics",
        "Biology",
        "Psychology",
        "Law",
        "Philosophy",
        "Health",
        "Chemistry",
    }
    for raw in test_ds:
        q_norm = str(raw.get("question") or "").strip().lower()
        if q_norm:
            test_questions.add(q_norm)
        cat = str(raw.get("category") or "")
        if cat == "Mathematics" and len(test_math) < 200:
            row = _parse_webinstruct_row(dict(raw), rng, "general_check_math", "gc_math")
            if row is not None:
                test_math.append(row)
        elif cat in gk_cats and len(test_gk) < 300:
            row = _parse_webinstruct_row(dict(raw), rng, "general_check_knowledge", "gc_gk")
            if row is not None:
                test_gk.append(row)

    rng.shuffle(test_math)
    rng.shuffle(test_gk)
    eval_math = test_math[:50]
    eval_gk = _stratified_sample(test_gk, "task_family", 50, seed=seed + 2)

    # Stream train split into balanced STEM/Bio/Math buckets (strictly excluding test questions)
    quotas = {
        "Mathematics": int(train_count * 0.30),
        "Biology": int(train_count * 0.24),
        "Chemistry": int(train_count * 0.23),
        "Physics": train_count - int(train_count * 0.30) - int(train_count * 0.24) - int(train_count * 0.23),
    }
    cat_map = {
        "Mathematics": "Mathematics",
        "Biology": "Biology",
        "Health": "Biology",
        "Chemistry": "Chemistry",
        "Physics": "Physics",
        "Computer Science": "Physics",
        "Other STEM": "Physics",
        "Engineering": "Physics",
    }
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    train_stream = load_dataset("TIGER-Lab/WebInstruct-verified", split="train", streaming=True)
    for raw in train_stream:
        if all(len(buckets[k]) >= quotas[k] for k in quotas):
            break
        target_bucket = cat_map.get(str(raw.get("category") or ""))
        if target_bucket is None or len(buckets[target_bucket]) >= quotas[target_bucket]:
            continue
        q_norm = str(raw.get("question") or "").strip().lower()
        if q_norm in test_questions:
            continue
        row = _parse_webinstruct_row(dict(raw), rng, "stem_math_bio", "wi_train")
        if row is not None:
            buckets[target_bucket].append(row)

    train_stem = [r for b in buckets.values() for r in b]
    rng.shuffle(train_stem)
    print(
        f"WebInstruct-verified: train_stem={len(train_stem)} "
        f"({ {k: len(v) for k, v in buckets.items()} }), eval_math={len(eval_math)}, eval_gk={len(eval_gk)}",
        flush=True,
    )
    return train_stem, eval_math, eval_gk


def build_instruction_following_rows(
    *,
    count: int,
    seed: int,
    source: str,
    prefix: str,
) -> list[dict[str, Any]]:
    """Hard v2 deterministic multi-constraint instruction-following & format-diversity tasks across all 15 answer
    wrappers and custom output regexes (fixes backtick parsing and scales difficulty to avoid Pass@8 saturation)."""
    rng = random.Random(seed)
    elements = [
        ("Carbon", "C", 12.011, "nonmetal", 4),
        ("Nitrogen", "N", 14.007, "nonmetal", 3),
        ("Oxygen", "O", 15.999, "nonmetal", 2),
        ("Fluorine", "F", 18.998, "halogen", 1),
        ("Phosphorus", "P", 30.974, "nonmetal", 5),
        ("Sulfur", "S", 32.06, "nonmetal", 6),
        ("Chlorine", "Cl", 35.45, "halogen", 1),
        ("Bromine", "Br", 79.904, "halogen", 1),
        ("Iodine", "I", 126.904, "halogen", 1),
        ("Sodium", "Na", 22.99, "metal", 1),
        ("Potassium", "K", 39.098, "metal", 1),
        ("Magnesium", "Mg", 24.305, "metal", 2),
        ("Calcium", "Ca", 40.078, "metal", 2),
        ("Iron", "Fe", 55.845, "metal", 3),
        ("Cobalt", "Co", 58.933, "metal", 3),
        ("Nickel", "Ni", 58.693, "metal", 2),
        ("Copper", "Cu", 63.546, "metal", 2),
        ("Zinc", "Zn", 65.38, "metal", 2),
        ("Selenium", "Se", 78.971, "nonmetal", 6),
        ("Boron", "B", 10.81, "metalloid", 3),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(count):
        kind = i % 5
        # Use rng.choice so every IF kind spans all 15 answer wrappers uniformly.
        fmt_id, fmt_instr = rng.choice(_FORMATS_WITH_INSTRUCTIONS)
        if kind == 0:
            # 16-row compound table: 4 simultaneous filters + custom secondary sort + custom delimiter
            subset = rng.sample(elements, 16)
            excl_cls = rng.choice(["nonmetal", "halogen", "metal"])
            mw_lo = round(rng.uniform(14.0, 28.0), 1)
            mw_hi = round(rng.uniform(56.0, 95.0), 1)
            min_val = rng.choice([2, 3])
            excl_letter = rng.choice(["a", "o", "i"])
            delim = rng.choice(["|", ";", "/"])
            qual_items = [
                (name, sym, mw, cls, val)
                for name, sym, mw, cls, val in subset
                if cls != excl_cls and mw_lo <= mw <= mw_hi and val >= min_val and excl_letter not in name.lower()
            ]
            # Sort by valence DESC, then atomic_mass ASC, then symbol ASC
            qual_items.sort(key=lambda t: (-t[4], t[2], t[1]))
            expected = delim.join(t[1] for t in qual_items) if qual_items else "NONE"
            table = "\n".join(
                f"- {name} ({sym}): atomic_mass={mw}, class={cls}, max_valence={val}"
                for name, sym, mw, cls, val in subset
            )
            prompt = (
                f"From the 16 entries below, keep ONLY elements satisfying ALL 4 rules:\n"
                f"  1. class != {excl_cls}\n"
                f"  2. {mw_lo} <= atomic_mass <= {mw_hi}\n"
                f"  3. max_valence >= {min_val}\n"
                f"  4. element name does NOT contain the letter '{excl_letter}' (case-insensitive)\n"
                f"Sort qualifying entries by max_valence DESCENDING, then atomic_mass ASCENDING, then symbol alphabetically, "
                f"and join ONLY their chemical symbols with '{delim}' and no spaces (output NONE if none qualify).\n\n"
                f"{table}\n\n{fmt_instr}"
            )
            rows.append(
                normalize_row(
                    {
                        "id": f"{prefix}_if_filter_{i:04d}",
                        "source": source,
                        "task_family": "if_multi_constraint_filter",
                        "prompt": prompt,
                        "answer": expected,
                        "answer_type": "string",
                        "answer_format": fmt_id,
                        "match": {"rule": "string_eq"},
                    }
                )
            )
        elif kind == 1:
            # 3-step serial dilution + stoichiometry mass calculation with strict custom output_regex
            stock_mm = round(rng.uniform(5.0, 40.0), 2)  # mM
            df1 = rng.choice([4, 5, 8, 10, 12])  # first dilution factor
            df2 = rng.choice([2.5, 3, 5, 6, 8])  # second dilution factor
            final_vol_ml = round(rng.uniform(12.0, 85.0), 1)  # mL of final working solution
            mw = round(rng.uniform(240.0, 560.0), 2)  # g/mol
            # The final concentration in mM (umol/mL) is the stock over both dilutions; times the final volume gives
            # umol, and 1 umol at MW g/mol weighs MW ug.
            mass_mg = round((stock_mm / (df1 * df2)) * final_vol_ml * mw / 1000.0, 3)
            tag = rng.choice(["MASS_MG", "FINAL_MG", "SOLUTE_MG", "RESULT_MG"])
            prompt = (
                f"A DMSO stock solution of a compound (MW = {mw} g/mol) has concentration {stock_mm} mM. "
                f"You perform a 1:{df1} dilution followed by a 1:{df2} serial dilution to prepare {final_vol_ml} mL "
                f"of final working assay solution. Compute the total mass of compound contained in that {final_vol_ml} mL "
                f"working solution in milligrams (mg), rounded to 3 decimal places. "
                f"End your response with the exact tag {tag}=<number> (no units after the number)."
            )
            rows.append(
                normalize_row(
                    {
                        "id": f"{prefix}_if_regex_{i:04d}",
                        "source": source,
                        "task_family": "if_custom_regex_numeric",
                        "prompt": prompt,
                        "answer": f"{mass_mg:.3f}",
                        "answer_type": "float",
                        "output_regex": rf"{tag}\s*=\s*(-?\d+(?:\.\d+)?)",
                        "match": {"rule": "abs_window", "abs_tol": 0.005},
                    }
                )
            )
        elif kind == 2:
            # 3-level nested boolean + arithmetic + XOR laboratory release gate (no backticks around true/false!)
            a, b, c, d, e, f = (rng.randint(10, 95) for _ in range(6))
            ta, tb, tcd, te, tf = (
                rng.randint(25, 70),
                rng.randint(35, 80),
                rng.randint(75, 130),
                rng.randint(30, 75),
                rng.randint(50, 90),
            )
            cond_main = (a >= ta) and (b <= tb)
            cond_xor = ((c + d) > tcd) != (e < te)
            cond_veto = not (f > tf and (a - b) < 0)
            cond = cond_main and cond_xor and cond_veto
            prompt = (
                f"Evaluate whether the GMP lot passes release QC:\n"
                f"  Values: A={a}, B={b}, C={c}, D={d}, E={e}, F={f}\n"
                f"  Rule 1 (core): A >= {ta} AND B <= {tb}\n"
                f"  Rule 2 (exclusive backup): EXACTLY ONE of (C + D > {tcd}) or (E < {te}) holds (XOR)\n"
                f"  Rule 3 (no veto): It is NOT the case that (F > {tf} AND A - B < 0)\n"
                f"The lot passes iff Rules 1, 2, and 3 ALL hold. "
                f"Output strictly true or false (lowercase, no backticks or punctuation). {fmt_instr}"
            )
            rows.append(
                normalize_row(
                    {
                        "id": f"{prefix}_if_bool_{i:04d}",
                        "source": source,
                        "task_family": "if_boolean_logic",
                        "prompt": prompt,
                        "answer": "true" if cond else "false",
                        "answer_type": "bool",
                        "answer_format": fmt_id,
                        "match": {"rule": "bool_eq"},
                    }
                )
            )
        elif kind == 3:
            # 20-row deduplicated batch audit: 4 rules + count UNIQUE qualifying batch IDs
            n_rows = 20
            prefixes = ["AL", "BX", "CR", "DN", "EK"]
            keep_pfxs = sorted(rng.sample(prefixes, 2))
            lo, hi = rng.randint(40, 58), rng.randint(76, 94)
            codes_pool = [f"{rng.choice(prefixes)}-{rng.randint(100, 125)}" for _ in range(14)]
            records = []
            qual_ids: set[str] = set()
            for j in range(n_rows):
                code = rng.choice(codes_pool)
                pfx = code.split("-")[0]
                score = rng.randint(25, 99)
                flag = rng.choice(["PASS", "PASS", "HOLD", "FAIL"])
                batch_num = int(code.split("-")[1])
                if pfx in keep_pfxs and lo <= score <= hi and flag == "PASS" and batch_num % 2 == 1:
                    qual_ids.add(code)
                records.append(f"{j + 1:02d}. id={code}, score={score}, status={flag}")
            prompt = (
                f"Audit the 20 log rows below and count how many DISTINCT (unique) batch IDs have at least one row "
                f"satisfying ALL 4 rules:\n"
                f"  1. id prefix is in {{{keep_pfxs[0]}, {keep_pfxs[1]}}}\n"
                f"  2. the numeric suffix of id is ODD\n"
                f"  3. {lo} <= score <= {hi}\n"
                f"  4. status == PASS\n"
                f"Give an exact integer count of unique qualifying batch IDs.\n\n"
                + "\n".join(records)
                + f"\n\n{fmt_instr}"
            )
            rows.append(
                normalize_row(
                    {
                        "id": f"{prefix}_if_count_{i:04d}",
                        "source": source,
                        "task_family": "if_structured_counting",
                        "prompt": prompt,
                        "answer": str(len(qual_ids)),
                        "answer_type": "float",
                        "answer_format": fmt_id,
                        "match": {"rule": "exact"},
                    }
                )
            )
        else:
            # 12-item constrained piecewise bonus/penalty ranking with disqualification gate
            items = [f"ITEM_{k + 1:02d}" for k in range(12)]
            w1, w2 = rng.choice([(3, 2), (4, 3), (5, 2), (2, 3)])
            bonus = rng.choice([7, 9, 11])
            pen = rng.choice([6, 8, 10])
            min_z = rng.randint(12, 22)
            scores: dict[str, int] = {}
            lines = []
            for idx_it, it in enumerate(items):
                x, y = rng.randint(5, 35), rng.randint(5, 30)
                z = rng.randint(min_z + 1, 35) if idx_it < 8 else rng.randint(2, min_z - 1)
                flag = rng.choice([True, False])
                val = w1 * x - w2 * y + (bonus if flag else -pen)
                if z >= min_z:
                    while val in scores.values():
                        x += 1
                        val = w1 * x - w2 * y + (bonus if flag else -pen)
                    scores[it] = val
                lines.append(f"- {it}: x={x}, y={y}, z={z}, bonus_flag={str(flag).lower()}")
            rng.shuffle(lines)
            winner = max(scores, key=lambda k: scores[k])
            prompt = (
                f"Evaluate the 12 items below. First DISQUALIFY any item with z < {min_z}. "
                f"For each remaining item, compute:\n"
                f"  score = {w1}*x - {w2}*y + ({bonus} if bonus_flag == true else -{pen})\n"
                f"Return ONLY the qualifying item ID with the strictly highest score.\n\n"
                + "\n".join(lines)
                + f"\n\n{fmt_instr}"
            )
            rows.append(
                normalize_row(
                    {
                        "id": f"{prefix}_if_rank_{i:04d}",
                        "source": source,
                        "task_family": "if_weighted_ranking",
                        "prompt": prompt,
                        "answer": winner,
                        "answer_type": "string",
                        "answer_format": fmt_id,
                        "match": {"rule": "string_eq"},
                    }
                )
            )
    return rows


def verify_all_rows_in_env(rows: list[dict[str, Any]], label: str) -> None:
    """Confirm every row resets cleanly in ``DrugDiscoveryEnvironment`` with valid contracts and workbench JSON."""
    env = DrugDiscoveryEnvironment()
    for i, r in enumerate(rows):
        ctx = {k: v for k, v in r.items() if k != "prompt"}
        try:
            ids, _ = env.reset([r["prompt"]], [ctx])
            assert len(ids) == 1
        except Exception as exc:
            raise RuntimeError(f"[{label}] row {i} id={r.get('id')} failed env.reset: {exc}") from exc
    print(f"Verified {len(rows)}/{len(rows)} rows in [{label}] reset cleanly in DrugDiscoveryEnvironment!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified Halo training candidate pool and eval splits.")
    parser.add_argument("--dd-dir", type=Path, default=Path("data/drug_discovery"))
    parser.add_argument("--dd-train-file", type=str, default="dd_train_stageA.jsonl")
    parser.add_argument("--dd-eval-file", type=str, default="dd_eval_verified.jsonl")
    parser.add_argument("--dd-fresh-file", type=str, default="dd_fresh_verified.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("data/unified"))
    parser.add_argument("--litmus-train-count", type=int, default=7000)
    parser.add_argument("--litmus-eval-count", type=int, default=150)
    parser.add_argument("--stem-train-count", type=int, default=2500)
    parser.add_argument("--if-train-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 1. Litmus v0.2
    litmus_train, litmus_eval, litmus_val_full = build_litmus_splits(
        train_count=args.litmus_train_count,
        eval_count=args.litmus_eval_count,
        seed=args.seed,
    )

    # 2. Drug Discovery (already scaffold-split & Stage A / C processed)
    dd_train = [
        normalize_row(
            {**r, "source": "drug_discovery_smdd" if r["task_family"].startswith("smdd_") else "drug_discovery_ddb"}
        )
        for r in load_jsonl(args.dd_dir / args.dd_train_file)
    ]
    dd_eval = [
        normalize_row(
            {**r, "source": "drug_discovery_smdd" if r["task_family"].startswith("smdd_") else "drug_discovery_ddb"}
        )
        for r in load_jsonl(args.dd_dir / args.dd_eval_file)
    ]
    dd_fresh = [
        normalize_row(
            {**r, "source": "drug_discovery_smdd" if r["task_family"].startswith("smdd_") else "drug_discovery_ddb"}
        )
        for r in load_jsonl(args.dd_dir / args.dd_fresh_file)
    ]

    # 3. WebInstruct-verified STEM/Bio/Math + General Check Math & GK
    stem_train, gc_math, gc_gk = build_webinstruct_slices(train_count=args.stem_train_count, seed=args.seed + 10)

    # 4. Instruction-Following Anchor + General Check IF & Tool Use
    if_train = build_instruction_following_rows(
        count=args.if_train_count, seed=args.seed + 20, source="if_anchor", prefix="train"
    )
    gc_if = build_instruction_following_rows(count=50, seed=args.seed + 9001, source="general_check_if", prefix="gc")
    # 50 disjoint-seed multi-turn tool-use tasks (pure KB/3D-geometry/genetics/protein-eng tool use: 0% SMILES overlap)
    gc_tool_families = (
        "ddb_target_id_genetics",
        "ddb_molecular_biology",
        "smdd_type2_interaction_points_3d",
    )
    gc_tool_raw = generate_tasks(
        load_molecule_pool(None), count=50, seed=args.seed + 9002, families=gc_tool_families, split_tag="GC"
    )
    gc_tool = [
        normalize_row({**r, "id": f"gc_tool_{i:03d}", "source": "general_check_tool"})
        for i, r in enumerate(gc_tool_raw)
    ]

    # Assemble outputs
    rng = random.Random(args.seed)
    train_candidates = litmus_train + dd_train + stem_train + if_train
    rng.shuffle(train_candidates)

    eval_primary = litmus_eval + dd_eval
    eval_general = gc_math + gc_gk + gc_if + gc_tool

    # Verify every single row resets cleanly in DrugDiscoveryEnvironment!
    verify_all_rows_in_env(train_candidates, "train_candidates")
    verify_all_rows_in_env(eval_primary, "eval_primary")
    verify_all_rows_in_env(dd_fresh, "eval_fresh_100")
    verify_all_rows_in_env(eval_general, "eval_general_check_200")
    verify_all_rows_in_env(litmus_val_full, "eval_litmus_val_full")

    # Contamination audit: train_candidates vs eval_primary, eval_fresh_100, eval_general_check_200
    for name, target in [
        ("eval_primary", eval_primary),
        ("eval_fresh_100", dd_fresh),
        ("eval_general_check_200", eval_general),
    ]:
        rep = audit_contamination(train_candidates, target, require_rdkit=True)
        print(f"Contamination audit train_candidates vs {name}: {json.dumps(rep)}", flush=True)
        if not rep["clean"]:
            raise SystemExit(f"CONTAMINATION DETECTED against {name}: {rep}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(args.out_dir / "train_candidates.jsonl", train_candidates)
    save_jsonl(args.out_dir / "eval_primary.jsonl", eval_primary)
    save_jsonl(args.out_dir / "eval_litmus_val_full.jsonl", litmus_val_full)
    save_jsonl(args.out_dir / "eval_fresh_100.jsonl", dd_fresh)
    save_jsonl(args.out_dir / "eval_general_check_200.jsonl", eval_general)

    summary = {
        "train_candidates": dict(Counter(r["source"] for r in train_candidates)),
        "train_candidates_total": len(train_candidates),
        "eval_primary": dict(Counter(r["source"] for r in eval_primary)),
        "eval_primary_total": len(eval_primary),
        "eval_litmus_val_full_total": len(litmus_val_full),
        "eval_fresh_100_total": len(dd_fresh),
        "eval_general_check_200": dict(Counter(r["source"] for r in eval_general)),
        "eval_general_check_200_total": len(eval_general),
    }
    (args.out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nFINAL SUMMARY:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
