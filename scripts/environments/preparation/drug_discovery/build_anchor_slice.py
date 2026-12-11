"""Build the general-reasoning anchor slice mixed into the drug-discovery training set from Nemotron 3 Ultra RLVR rows:
science multiple choice, numeric math, instruction following and JSON-schema structured output. A row is kept only
when a constructed golden response scores 1.0 under the row's own grading contract and its negative controls score 0.0.

    python -m scripts.environments.preparation.drug_discovery.build_anchor_slice --mcqa MCQA.jsonl --math MATH.jsonl \
        --instruction-following IF.jsonl --json-schema SCHEMA.jsonl --out-dir OUT --train 600,600,500,300 --eval 40
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from halo.environments.tasks.drug_discovery_grader import drug_discovery_reward
from halo.environments.tasks.instruction_following import SUPPORTED_INSTRUCTIONS
from halo.environments.tasks.litmus_grader import _read_arithmetic
from halo.environments.tasks.structured_output import strict_schema
from scripts.environments.preparation.drug_discovery.instruction_goldens import golden_response, violating_response

SOURCE = "nemotron3_ultra_rlvr"
KINDS = ("mcqa", "math", "instruction_following", "json_schema")
_NON_NUMERIC_ANSWER_RE = re.compile(r"[=,;%<>]|\\(?:pm|mp|text|in|le|ge|leq|geq|neq|infty|cup|cap|mathbb)(?![A-Za-z])")
_LATEX_NUMBER_RE = re.compile(r"\\(?:frac|dfrac|tfrac|sqrt|pi|cdot|times|left|right)(?![A-Za-z])")
_CHEMISTRY_RE = re.compile(
    r"\b(molecul\w*|reaction|acid\w*|oxidi[sz]\w*|redox|orbital|covalent|ionic|catalys\w*|stoichiometr\w*|molar\w*|"
    r"enthalp\w*|titrat\w*|solvent|organic|alkane|alkene|benzene|isomer\w*|polymer\w*|chemical|chemistry|compound|"
    r"periodic table|valence|electronegativ\w*|ph of|buffer)\b",
    re.I,
)
_MCQA_RENDERINGS = (
    "Answer: \\boxed{{{x}}}",
    "<final_answer>{x}</final_answer>",
    "Answer: {x}",
    "<{x}>",
    "Answer: *{x}*",
    "(Answer: {x})",
    "Option Selected: {x}",
    "{{{{{x}}}}}",
    "Correct Letter: [{x}]",
    "Correct Option: [{x}]",
    "Answer Choice: {{{x}}}",
    "Selected Option -> {x}",
    "**{x}**",
    "[Answer: {x}]",
    "The correct choice is: {x}",
    "Final Answer: {x}",
    "Answer: ({x})",
    "\\boxed{{{x}}}",
)
_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "pattern",
        "$ref",
        "$defs",
        "definitions",
        "oneOf",
        "anyOf",
        "allOf",
        "not",
        "patternProperties",
        "if",
        "then",
        "else",
        "dependentRequired",
        "dependentSchemas",
        "dependencies",
        "propertyNames",
        "contains",
        "unevaluatedProperties",
        "unevaluatedItems",
        "prefixItems",
        "multipleOf",
    }
)
_FORMAT_VALUES = {
    "date": "2024-03-15",
    "date-time": "2024-03-15T09:30:00Z",
    "time": "09:30:00",
    "email": "contact@example.com",
    "uri": "https://example.com/resource",
    "uuid": "123e4567-e89b-12d3-a456-426614174000",
    "ipv4": "192.0.2.10",
    "hostname": "example.com",
}


def _user_prompt(row: dict[str, Any]) -> str:
    messages = row["responses_create_params"].get("input") or []
    return next(m["content"] for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user")


def _row(kind: str, family: str, prompt: str, answer: str, **contract: Any) -> dict[str, Any]:
    row = {
        "id": f"anchor_{kind}_{hashlib.sha1(prompt.encode()).hexdigest()[:16]}",
        "source": SOURCE,
        "task_family": family,
        "prompt": prompt,
        "answer": answer,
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
    row.update(contract)
    return row


def _contract(row: dict[str, Any]) -> dict[str, Any]:
    contract = dict(row)
    if isinstance(contract.get("match"), str):
        contract["match"] = json.loads(contract["match"]) if contract["match"] else None
    return contract


def _score(row: dict[str, Any], response: str) -> float:
    return drug_discovery_reward(response, row["answer"], _contract(row))


def _verified(row: dict[str, Any], golden: str, negatives: list[str]) -> bool:
    return _score(row, golden) == 1.0 and all(_score(row, bad) == 0.0 for bad in negatives)


def mcqa_family(source_row: dict[str, Any], prompt: str) -> str:
    topic = (source_row.get("topic") or "").lower()
    if topic == "chemistry" or (not topic and _CHEMISTRY_RE.search(prompt)):
        return "anchor_mcqa_chemistry"
    return f"anchor_mcqa_{topic}" if topic in ("physics", "biology") else "anchor_mcqa_general"


def mcqa_row(source_row: dict[str, Any]) -> dict[str, Any] | None:
    prompt = _user_prompt(source_row)
    letter = str(source_row["expected_answer"]).strip()
    regex = (source_row.get("template_metadata") or {}).get("output_regex")
    if not re.fullmatch(r"[A-Z]", letter) or not regex or re.compile(regex).groups != 1:
        return None
    labels = set(re.findall(r"(?m)^\s*\(?([A-Z])[\):.]\s", prompt))
    if letter not in labels or len(labels) < 4:
        return None
    other = next(x for x in sorted(labels) if x != letter)
    row = _row(
        "mcqa",
        mcqa_family(source_row, prompt),
        prompt,
        letter,
        answer_type="string",
        output_regex=regex,
        match=json.dumps({"rule": "string_eq"}),
    )
    for template in _MCQA_RENDERINGS:
        golden = f"The best supported option follows from the stem.\n\n{template.format(x=letter)}"
        if _verified(row, golden, [golden.replace(template.format(x=letter), template.format(x=other)), "No answer."]):
            return row
    return None


def math_row(source_row: dict[str, Any]) -> dict[str, Any] | None:
    prompt = _user_prompt(source_row)
    raw = str(source_row["expected_answer"]).strip()
    if (
        "\\boxed" not in prompt
        or _NON_NUMERIC_ANSWER_RE.search(raw)
        or re.search(r"[A-Za-z]", _LATEX_NUMBER_RE.sub("", raw))
    ):
        return None
    value = _read_arithmetic(raw)
    if value is None or not math.isfinite(value):
        return None
    if float(value).is_integer():
        answer, match = str(int(value)), ""
        near_misses = [value + 1, value - 1, value + 0.4]
    else:
        answer, match = f"{value:.12g}", json.dumps({"rule": "rel_window", "rel_tol": 1e-4})
        near_misses = [value * 1.01, -value, value + 1]
    row = _row("math", "anchor_math", prompt, answer, answer_type="float", answer_format="fmt_07", match=match)
    golden = f"Working it through gives the result.\n\n\\boxed{{{raw}}}"
    negatives = [f"\\boxed{{{x:.12g}}}" for x in near_misses] + [f"The answer is {answer}."]
    return row if _verified(row, golden, negatives) and _score(row, f"\\boxed{{{answer}}}") == 1.0 else None


def instruction_row(source_row: dict[str, Any]) -> dict[str, Any] | None:
    ids = source_row["instruction_id_list"]
    ids = json.loads(ids) if isinstance(ids, str) else ids
    kwargs = source_row["kwargs"]
    kwargs = json.loads(kwargs) if isinstance(kwargs, str) else kwargs
    if not ids or not set(ids) <= SUPPORTED_INSTRUCTIONS:
        return None
    prompt = _user_prompt(source_row)
    topic = re.sub(r"\s+", " ", prompt.split("\n")[0])[:80]
    spec = json.dumps({"instruction_id_list": ids, "kwargs": kwargs})
    row = _row("if", "anchor_instruction_following", prompt, spec, grading_mode="instruction_following")
    try:
        golden = golden_response(ids, kwargs, topic)
        negatives = [violating_response(ids, kwargs, i, topic) for i in range(len(ids))]
    except ValueError:
        return None
    if golden is None or any(bad is None for bad in negatives):
        return None
    return row if _verified(row, golden, negatives) else None


def _schema_supported(node: Any) -> bool:
    if isinstance(node, dict):
        if _UNSUPPORTED_SCHEMA_KEYS & node.keys():
            return False
        return all(_schema_supported(v) for k, v in node.items() if k not in ("enum", "default", "examples"))
    if isinstance(node, list):
        return all(_schema_supported(v) for v in node)
    return True


def schema_instance(schema: dict[str, Any], index: int = 0) -> Any:
    """A deterministic instance of a strict schema; ``index`` varies scalars so unique array items differ."""
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][index % len(schema["enum"])]
    kind = schema.get("type", "object" if "properties" in schema else "string")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "null")
    if kind == "object":
        return {key: schema_instance(sub, index) for key, sub in (schema.get("properties") or {}).items()}
    if kind == "array":
        count = max(int(schema.get("minItems", 1)), 1)
        if "maxItems" in schema:
            count = min(count, int(schema["maxItems"]))
        return [schema_instance(schema.get("items") or {}, index + i) for i in range(count)]
    if kind in ("integer", "number"):
        low = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        value = low + (1 if "exclusiveMinimum" in schema else 0) + index
        if "maximum" in schema:
            value = min(value, schema["maximum"])
        if "exclusiveMaximum" in schema:
            value = min(value, schema["exclusiveMaximum"] - 1)
        return int(math.ceil(value)) if kind == "integer" else value
    if kind == "boolean":
        return index % 2 == 0
    if kind == "null":
        return None
    text = _FORMAT_VALUES.get(schema.get("format"), f"value {index + 1}")
    if index and schema.get("format") not in _FORMAT_VALUES:
        text = f"value {index + 1}"
    text = text.ljust(int(schema.get("minLength", 0)), "x")
    return text[: int(schema["maxLength"])] if "maxLength" in schema else text


def json_schema_row(source_row: dict[str, Any]) -> dict[str, Any] | None:
    if source_row.get("schema_type") != "json":
        return None
    schema = json.loads(source_row["schema_str"])
    if not isinstance(schema, dict) or not _schema_supported(schema):
        return None
    strict = strict_schema(schema)
    try:
        Draft202012Validator.check_schema(strict)
    except SchemaError:
        return None
    golden_obj = schema_instance(strict)
    if not isinstance(golden_obj, dict) or not golden_obj or not Draft202012Validator(strict).is_valid(golden_obj):
        return None
    golden = json.dumps(golden_obj)
    dropped = dict(golden_obj)
    dropped.pop(next(iter(dropped)))
    negatives = [
        "",
        "{}",
        f"```json\n{golden}\n```",
        json.dumps(dropped),
        json.dumps({**golden_obj, "unlisted_extra": 1}),
        f"Here is the JSON: {golden}",
    ]
    row = _row(
        "json", "anchor_json_schema", _user_prompt(source_row), source_row["schema_str"], grading_mode="json_schema"
    )
    return row if _verified(row, golden, negatives) else None


BUILDERS = {
    "mcqa": mcqa_row,
    "math": math_row,
    "instruction_following": instruction_row,
    "json_schema": json_schema_row,
}


def _load(path: Path, min_pass: float, max_pass: float) -> list[dict[str, Any]]:
    rows = []
    for line in path.open():
        row = json.loads(line)
        rate = row.get("pass_rate")
        if rate not in (None, "") and not min_pass <= float(rate) <= max_pass:
            continue
        rows.append(row)
    return rows


def _take(candidates: list[dict[str, Any]], count: int, max_chemistry_frac: float) -> list[dict[str, Any]]:
    cap = int(max_chemistry_frac * count)
    chosen, chemistry = [], 0
    for row in candidates:
        if len(chosen) == count:
            break
        if row["task_family"] == "anchor_mcqa_chemistry":
            if chemistry >= cap:
                continue
            chemistry += 1
        chosen.append(row)
    return chosen


def build(
    sources: dict[str, Path],
    train_counts: dict[str, int],
    eval_count: int,
    *,
    seed: int,
    min_pass: float,
    max_pass: float,
    max_chemistry_frac: float,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    train, evaluation, report = [], [], {}
    for kind in KINDS:
        source_rows = _load(sources[kind], min_pass, max_pass)
        random.Random(f"{seed}:{kind}").shuffle(source_rows)
        built, seen_prompts, drops = [], set(), collections.Counter()
        need = train_counts[kind] + eval_count
        for source_row in source_rows:
            if len(built) >= 3 * need:
                break
            row = BUILDERS[kind](source_row)
            if row is None:
                drops["unverified"] += 1
                continue
            key = re.sub(r"\s+", " ", row["prompt"]).strip().lower()
            if key in seen_prompts:
                drops["duplicate_prompt"] += 1
                continue
            seen_prompts.add(key)
            built.append(row)
        held_out = _take(built, eval_count, max_chemistry_frac)
        held_ids = {r["id"] for r in held_out}
        chosen = _take([r for r in built if r["id"] not in held_ids], train_counts[kind], max_chemistry_frac)
        for r in held_out:
            r["id"] = r["id"].replace("anchor_", "anchor_ev_", 1)
        train += chosen
        evaluation += held_out
        report[kind] = {
            "source_rows": len(source_rows),
            "verified": len(built),
            "drops": dict(drops),
            "train": dict(collections.Counter(r["task_family"] for r in chosen)),
            "eval": dict(collections.Counter(r["task_family"] for r in held_out)),
        }
        if len(chosen) < train_counts[kind] or len(held_out) < eval_count:
            raise ValueError(f"{kind}: only {len(chosen)} train / {len(held_out)} eval verified rows")
    return train, evaluation, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mcqa", type=Path, required=True)
    parser.add_argument("--math", type=Path, required=True)
    parser.add_argument("--instruction-following", type=Path, required=True)
    parser.add_argument("--json-schema", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--train", default="600,600,500,300", help="train rows for mcqa,math,instruction_following,json_schema"
    )
    parser.add_argument("--eval", type=int, default=40, help="held-out eval rows per kind")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--min-pass-rate", type=float, default=0.125)
    parser.add_argument("--max-pass-rate", type=float, default=0.875)
    parser.add_argument("--max-chemistry-frac", type=float, default=0.1)
    args = parser.parse_args()
    sources = {
        "mcqa": args.mcqa,
        "math": args.math,
        "instruction_following": args.instruction_following,
        "json_schema": args.json_schema,
    }
    counts = dict(zip(KINDS, (int(x) for x in args.train.split(",")), strict=True))
    train, evaluation, report = build(
        sources,
        counts,
        args.eval,
        seed=args.seed,
        min_pass=args.min_pass_rate,
        max_pass=args.max_pass_rate,
        max_chemistry_frac=args.max_chemistry_frac,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("anchor_train.jsonl", train), ("anchor_eval.jsonl", evaluation)):
        with (args.out_dir / name).open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    (args.out_dir / "anchor_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
