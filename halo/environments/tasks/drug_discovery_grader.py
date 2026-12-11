"""In-process graders for drug-discovery tasks: Litmus answer contracts, AST-guarded 2D pharmacophore predicates
(SMDD Type 1), 3D pharmacophoric interaction points (SMDD Type 2), and the instruction-following and JSON-schema rows
mixed in beside them."""

from __future__ import annotations

import itertools
import json
import math
import re
from typing import Any

from halo.environments.sandbox.inprocess import evaluate_predicate_sandboxed
from halo.environments.tasks.instruction_following import instruction_following_reward
from halo.environments.tasks.litmus_grader import ANSWER_FORMATS, BOXED_FORMATS, litmus_reward
from halo.environments.tasks.structured_output import json_schema_reward
from halo.rewards.graders.matching import extract_last_boxed

INTERACTION_TYPES = frozenset({"donor", "acceptor", "aromatic", "hydrophobic", "cation", "anion"})
PREDICATE_FN_NAMES = ("is_active", "check_pharmacophore")
GRADING_MODES = ("litmus", "predicate_f1", "interaction_points_3d", "instruction_following", "json_schema")

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_POINT_LINE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*([A-Za-z]+)")
_PREDICATE_EVAL_TIMEOUT_S = 2.0
_FULL_CREDIT_BALANCED_ACCURACY = 0.75
# A workbench candidate ID (CMPD_03, HIT_10, OPT_05, ...): the answer of every selection task.
_CANDIDATE_ID_RE = re.compile(r"([A-Z]+)_\d+")
_LATEX_SPACING_RE = re.compile(r"\\[,;:! ]|\\(?:text|mathrm|mathbf|textbf)\b|[{}$*`]")


def extract_python_code(text: str) -> str:
    """Last fenced Python block when present, else the raw response text."""
    blocks = _CODE_BLOCK_RE.findall(text)
    return blocks[-1].strip() if blocks else text.strip()


def evaluate_predicate_on_molecules(
    predicate_code: str,
    molecules: list[dict[str, Any]],
    *,
    timeout: float = _PREDICATE_EVAL_TIMEOUT_S,
) -> dict[str, Any]:
    """Run ``is_active(mol)`` / ``check_pharmacophore(mol)`` in-process under Halo's AST guard against ``molecules``,
    each carrying ``{"id", "active": bool, "features": dict}``. Returns metrics dict or ``{"error": ...}``."""
    code = extract_python_code(predicate_code)
    if not code:
        return {"error": "empty predicate code"}

    feature_dicts = []
    for mol in molecules:
        features = dict(mol.get("features") or {})
        if "smiles" in mol and "smiles" not in features:
            features["smiles"] = mol["smiles"]
        feature_dicts.append(features)

    preds, error = evaluate_predicate_sandboxed(code, PREDICATE_FN_NAMES, feature_dicts, timeout=timeout)
    if error is not None or preds is None:
        return {"error": error or "predicate evaluation failed"}

    tp = fp = tn = fn_count = 0
    misclassified: list[dict[str, Any]] = []
    for mol, pred in zip(molecules, preds, strict=True):
        label = bool(mol["active"])
        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
            if len(misclassified) < 5:
                misclassified.append({"id": mol.get("id"), "expected": False, "predicted": True})
        elif not pred and label:
            fn_count += 1
            if len(misclassified) < 5:
                misclassified.append({"id": mol.get("id"), "expected": True, "predicted": False})
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn_count) if (tp + fn_count) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn_count,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "misclassified_sample": misclassified,
    }


def grade_predicate_f1(
    response: str,
    held_out_molecules: list[dict[str, Any]],
    *,
    min_f1: float | None = None,
    timeout: float = _PREDICATE_EVAL_TIMEOUT_S,
) -> float:
    """Held-out F1 in ``[0, 1]``, scaled down only near chance: full F1 once balanced accuracy reaches
    ``_FULL_CREDIT_BALANCED_ACCURACY``, linearly to 0 at 0.5. Binary 1/0 if ``min_f1`` is set; 0.0 on error or
    constant predictions (``return True`` / ``return False``)."""
    if not held_out_molecules:
        return 0.0
    metrics = evaluate_predicate_on_molecules(response, held_out_molecules, timeout=timeout)
    if "error" in metrics:
        return 0.0
    if metrics["tp"] == 0 or metrics["tn"] == 0:
        return 0.0
    above_chance = (float(metrics["balanced_accuracy"]) - 0.5) / (_FULL_CREDIT_BALANCED_ACCURACY - 0.5)
    score = float(metrics["f1"]) * min(1.0, max(0.0, above_chance))
    return float(score >= min_f1) if min_f1 is not None else score


def parse_interaction_points(text: str, *, max_points: int = 3) -> list[tuple[float, float, float, str]]:
    """Extract ``(x, y, z, type)`` points from JSON list or ``x,y,z,type`` CSV lines (last ``max_points`` matches)."""
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            points = []
            for item in parsed:
                if isinstance(item, dict) and {"x", "y", "z", "type"} <= set(item):
                    ptype = str(item["type"]).strip().lower()
                    if ptype in INTERACTION_TYPES:
                        points.append((float(item["x"]), float(item["y"]), float(item["z"]), ptype))
            if points:
                return points[-max_points:]
    except (ValueError, TypeError):
        pass

    matches = []
    for x, y, z, raw_type in _POINT_LINE_RE.findall(stripped):
        ptype = raw_type.strip().lower()
        if ptype in INTERACTION_TYPES:
            matches.append((float(x), float(y), float(z), ptype))
    return matches[-max_points:]


def grade_interaction_points_3d(
    response: str,
    expected_points: list[dict[str, Any]],
    *,
    distance_tol: float = 1.5,
) -> float:
    """Exact 1-to-1 permutation matching of predicted 3D pharmacophore points against ``expected_points`` (each
    ``{"x", "y", "z", "type"}``). Returns fraction of expected points matched in both type and Euclidean distance."""
    if not expected_points:
        return 0.0
    predicted = parse_interaction_points(response, max_points=len(expected_points))
    if not predicted:
        return 0.0

    targets = [(float(p["x"]), float(p["y"]), float(p["z"]), str(p["type"]).strip().lower()) for p in expected_points]
    n_target = len(targets)
    k = min(len(predicted), n_target)

    best_matches = 0
    for pred_subset in itertools.permutations(predicted, k):
        for tgt_subset in itertools.combinations(targets, k):
            matched = 0
            for (px, py, pz, pt), (tx, ty, tz, tt) in zip(pred_subset, tgt_subset, strict=True):
                if pt != tt:
                    continue
                if math.dist((px, py, pz), (tx, ty, tz)) <= distance_tol:
                    matched += 1
            if matched > best_matches:
                best_matches = matched
                if best_matches == n_target:
                    return 1.0
    return best_matches / n_target


def grade_candidate_id(response: str, expected: str, row_contract: dict[str, Any]) -> float:
    """1.0 when the row's answer wrapper names exactly one candidate ID of the expected answer's prefix and it is the
    expected one, whatever the prompt asked to report beside it; 0.0 otherwise, including several candidates named.
    A LaTeX-escaped underscore (``CMPD\\_06``) reads as the ID."""
    match = _CANDIDATE_ID_RE.fullmatch(expected.strip())
    if match is None:
        return 0.0
    output_regex = row_contract.get("output_regex")
    if output_regex is not None:
        pattern = re.compile(output_regex, re.S)
        if pattern.groups != 1:
            raise ValueError(f"Litmus output_regex={output_regex!r} needs exactly one capture group")
        found = pattern.findall(response.strip())
        body = found[-1] if found else None
    else:
        name = row_contract.get("answer_format") or ("fmt_07" if row_contract.get("use_box_format") else "fmt_00")
        if name in BOXED_FORMATS:
            body = extract_last_boxed(response)
        else:
            found = ANSWER_FORMATS[name].findall(response.strip())
            body = found[-1] if found else None
    if body is None:
        return 0.0
    named = set(re.findall(rf"\b{match.group(1)}_\d+\b", _LATEX_SPACING_RE.sub(" ", body.replace("\\_", "_"))))
    return float(named == {expected.strip()})


def drug_discovery_reward(
    response: str,
    expected: Any,
    row_contract: dict[str, Any],
    *,
    float_rel_tol: float = 1e-6,
    float_abs_tol: float = 1e-6,
) -> float:
    """Dispatch grading by ``grading_mode``: ``litmus`` (default), ``predicate_f1``, ``interaction_points_3d``,
    ``instruction_following`` (``expected`` holds the row's ``instruction_id_list`` and ``kwargs``) or ``json_schema``
    (``expected`` is the schema). A ``litmus`` row whose answer is a workbench candidate ID that the contract's match
    misses falls back to :func:`grade_candidate_id`, since those prompts ask for the ID together with the values behind
    it."""
    mode = row_contract.get("grading_mode") or "litmus"
    if mode == "litmus":
        score = litmus_reward(
            response,
            expected,
            row_contract,
            float_rel_tol=float_rel_tol,
            float_abs_tol=float_abs_tol,
        )
        if score < 1.0 and row_contract.get("answer_type") == "string" and isinstance(expected, str):
            score = max(score, grade_candidate_id(response, expected, row_contract))
        return score
    if mode == "predicate_f1":
        held_out = json.loads(expected) if isinstance(expected, str) else expected
        min_f1 = row_contract.get("min_f1")
        return grade_predicate_f1(response, held_out, min_f1=float(min_f1) if min_f1 is not None else None)
    if mode == "interaction_points_3d":
        points = json.loads(expected) if isinstance(expected, str) else expected
        tol = float(row_contract.get("distance_tol", 1.5))
        return grade_interaction_points_3d(response, points, distance_tol=tol)
    if mode == "instruction_following":
        spec = json.loads(expected) if isinstance(expected, str) else expected
        return instruction_following_reward(response, spec["instruction_id_list"], spec["kwargs"])
    if mode == "json_schema":
        return json_schema_reward(response, expected)
    raise ValueError(f"Unknown drug_discovery grading_mode={mode!r}; expected one of {GRADING_MODES}")
