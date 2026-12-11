"""In-process multi-turn drug-discovery workbench (zero sandbox, stdlib only) covering DrugDiscoveryBench capability
axes, SMDD-Bench task types 1-5, and closed-book Litmus rows under one unified environment."""

from __future__ import annotations

import functools
import json
from typing import Any

from halo.config_validation import require_bool, require_finite
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT
from halo.environments.sandbox.inprocess import calculate_sandboxed
from halo.environments.tasks.drug_discovery_grader import (
    GRADING_MODES,
    drug_discovery_reward,
    evaluate_predicate_on_molecules,
)
from halo.environments.tasks.litmus import CONTRACT_FIELDS as LITMUS_CONTRACT_FIELDS
from halo.environments.tasks.litmus_grader import resolve_contract
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolRegistry,
    ToolBudgetExhausted,
    ToolParameter,
)

# Row columns carried into each episode's context beside ``answer`` and Litmus's contract fields.
WORKBENCH_FIELD = "workbench"
EXTRA_CONTRACT_FIELDS = ("grading_mode", "min_f1", "distance_tol")
CONTRACT_FIELDS = (*LITMUS_CONTRACT_FIELDS, *EXTRA_CONTRACT_FIELDS)

_MAX_KB_ROWS_RETURNED = 25
_ALL_OR_NOTHING_MODES = ("litmus", "interaction_points_3d", "instruction_following", "json_schema")


def _parse_json_field(value: Any, name: str) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"drug_discovery context field {name!r} is not valid JSON: {exc}") from exc
    return value


def _require_workbench() -> tuple[Trajectory, dict[str, Any]]:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:
        raise RuntimeError("drug_discovery tool called outside an active episode")
    workbench = trajectory.info.get("drug_discovery_workbench")
    if not workbench:
        raise ValueError("No workbench data is attached to this closed-book task; answer directly from the prompt.")
    return trajectory, workbench


def _resolve_key_ci(mapping: dict[str, Any], key: str) -> str | None:
    if key in mapping:
        return key
    lower = key.lower()
    return next((k for k in mapping if k.lower() == lower), None)


def _inspect_molecule(mol_id: str) -> str:
    _, wb = _require_workbench()
    molecules: dict[str, Any] = wb.get("molecules") or {}
    if not molecules:
        raise ValueError("This task provides no molecule records to inspect.")
    key = mol_id.strip()
    if key.lower() == "list":
        return json.dumps({"molecule_ids": sorted(molecules.keys()), "count": len(molecules)})
    if key.lower() == "all":
        return json.dumps({"molecules": {k: molecules[k] for k in sorted(molecules)}})
    if "," in key:
        ids = [part.strip() for part in key.split(",") if part.strip()]
        out: dict[str, Any] = {}
        missing: list[str] = []
        for raw_id in ids:
            resolved = _resolve_key_ci(molecules, raw_id)
            if resolved is None:
                missing.append(raw_id)
            else:
                out[resolved] = molecules[resolved]
        if missing:
            raise ValueError(f"Unknown mol_id(s)={missing}. Available IDs: {sorted(molecules.keys())[:20]}")
        return json.dumps({"molecules": out})
    resolved = _resolve_key_ci(molecules, key)
    if resolved is None:
        raise ValueError(f"Unknown mol_id={key!r}. Available IDs: {sorted(molecules.keys())[:20]}")
    return json.dumps({"mol_id": resolved, **molecules[resolved]})


def _query_assay(mol_id: str, assay_name: str) -> str:
    trajectory, wb = _require_workbench()
    assays: dict[str, dict[str, Any]] = wb.get("assays") or {}
    if not assays:
        raise ValueError("This task provides no assay panel to query.")

    mid_raw = mol_id.strip()
    if mid_raw.lower() == "list":
        sample_assays = sorted({name for panel in assays.values() for name in panel})
        budget = wb.get("assay_budget")
        used = len(trajectory.info.get("assay_queries_cache", {}))
        return json.dumps(
            {
                "molecule_ids": sorted(assays.keys()),
                "assays": sample_assays,
                "assay_budget": budget,
                "assay_calls_used": used,
            }
        )

    raw_mids = [p.strip() for p in mid_raw.split(",") if p.strip()] if "," in mid_raw else [mid_raw]
    mids: list[str] = []
    missing_mids: list[str] = []
    for raw_m in raw_mids:
        resolved_m = _resolve_key_ci(assays, raw_m)
        if resolved_m is None:
            missing_mids.append(raw_m)
        else:
            mids.append(resolved_m)
    if missing_mids:
        raise ValueError(
            f"Unknown mol_id(s)={missing_mids} in assay panel. Available IDs: {sorted(assays.keys())[:20]}"
        )

    aname_raw = assay_name.strip()
    if aname_raw.lower() == "list":
        return json.dumps({"mol_id": mids[0], "available_assays": sorted(assays[mids[0]].keys())})

    pairs: list[tuple[str, str]] = []
    for mid in mids:
        panel = assays[mid]
        if aname_raw.lower() == "all":
            req = sorted(panel.keys())
        elif "," in aname_raw:
            req = []
            missing_a = []
            for part in (p.strip() for p in aname_raw.split(",") if p.strip()):
                resolved_a = _resolve_key_ci(panel, part)
                if resolved_a is None:
                    missing_a.append(part)
                else:
                    req.append(resolved_a)
            if missing_a:
                raise ValueError(
                    f"Unknown assay_name(s)={missing_a} for {mid}. Available assays: {sorted(panel.keys())}"
                )
        else:
            resolved_a = _resolve_key_ci(panel, aname_raw)
            if resolved_a is None:
                raise ValueError(
                    f"Unknown assay_name={aname_raw!r} for {mid}. Available assays: {sorted(panel.keys())}"
                )
            req = [resolved_a]
        pairs.extend((mid, a) for a in req)

    cache: dict[str, Any] = trajectory.info.setdefault("assay_queries_cache", {})
    budget = wb.get("assay_budget")
    new_keys = [f"{m}::{a}" for m, a in pairs if f"{m}::{a}" not in cache]
    if budget is not None and len(cache) + len(new_keys) > int(budget):
        raise ToolBudgetExhausted(
            f"query_assay budget exhausted ({len(cache)}/{int(budget)} assay calls spent; "
            f"requested {len(new_keys)} new assay(s)); query fewer assays or synthesize your answer."
        )
    for m, a in pairs:
        cache[f"{m}::{a}"] = assays[m][a]

    remaining = None if budget is None else max(0, int(budget) - len(cache))
    if len(pairs) == 1:
        m, a = pairs[0]
        return json.dumps(
            {
                "mol_id": m,
                "assay": a,
                "value": cache[f"{m}::{a}"],
                "assay_calls_used": len(cache),
                "assay_calls_remaining": remaining,
            }
        )
    results_map: dict[str, dict[str, Any]] = {}
    for m, a in pairs:
        results_map.setdefault(m, {})[a] = cache[f"{m}::{a}"]
    return json.dumps(
        {
            "results": results_map,
            "assay_calls_used": len(cache),
            "assay_calls_remaining": remaining,
        }
    )


def _query_knowledge_base(table: str, query: str = "") -> str:
    _, wb = _require_workbench()
    kb: dict[str, Any] = wb.get("kb") or {}
    if not kb:
        raise ValueError("This task provides no knowledge-base tables.")

    tname = table.strip()
    if tname.lower() == "list":
        summary = {k: (len(v) if isinstance(v, (list, dict)) else 1) for k, v in kb.items()}
        return json.dumps({"tables": summary})
    if tname not in kb:
        raise ValueError(f"Unknown table={tname!r}. Available tables: {sorted(kb.keys())}")

    data = kb[tname]
    terms = [term.strip().lower() for term in query.split(",") if term.strip()]

    def _hit(text: str) -> bool:
        return any(term in text for term in terms)

    if isinstance(data, list):
        rows = [row for row in data if _hit(json.dumps(row, sort_keys=True).lower())] if terms else list(data)
        return json.dumps(
            {
                "table": tname,
                "total_matches": len(rows),
                "rows": rows[:_MAX_KB_ROWS_RETURNED],
                "truncated": len(rows) > _MAX_KB_ROWS_RETURNED,
            }
        )
    if isinstance(data, dict):
        if not terms:
            return json.dumps({"table": tname, "entries": data})
        matched = {
            k: v for k, v in data.items() if _hit(str(k).lower()) or _hit(json.dumps(v, sort_keys=True).lower())
        }
        return json.dumps({"table": tname, "total_matches": len(matched), "entries": matched})
    return json.dumps({"table": tname, "value": data})


def _eval_predicate(predicate_code: str) -> str:
    _, wb = _require_workbench()
    train_molecules: list[dict[str, Any]] = wb.get("predicate_train") or []
    if not train_molecules:
        raise ValueError("This task provides no labeled 2D pharmacophore training molecules for eval_predicate.")
    metrics = evaluate_predicate_on_molecules(predicate_code, train_molecules)
    if "error" in metrics:
        raise ValueError(metrics["error"])
    return json.dumps(metrics)


def build_drug_discovery_tools(calc_timeout: float = SANDBOX_DEFAULT_TIMEOUT) -> NativeToolRegistry:
    """Five stateless/context-bound in-process tools for multi-turn drug discovery (zero sandbox)."""
    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="inspect_molecule",
            description=(
                "Inspect molecules in the current episode's library (SMILES, formula, structural descriptors, "
                "functional groups). Pass a single ID (e.g. 'CMPD_01'), comma-separated IDs, 'all' to inspect "
                "all molecules at once, or 'list' to list IDs."
            ),
            parameters=[
                ToolParameter(
                    name="mol_id",
                    type="string",
                    description="Molecule ID, comma-separated IDs, 'all', or 'list'.",
                )
            ],
            handler=_inspect_molecule,
        )
    )
    registry.register(
        NativeTool(
            name="query_assay",
            description=(
                "Run a precomputed assay readout (e.g., pIC50, logD, TPSA, QED, hERG, caco2, solubility, cyp3a4, "
                "bbb, docking_score, scaffold_tanimoto) for a molecule, consuming 1 unit of the episode's assay "
                "budget. Pass mol_id='list' to see available molecules, assays, and budget."
            ),
            parameters=[
                ToolParameter(
                    name="mol_id",
                    type="string",
                    description="Molecule ID, comma-separated IDs, or 'list' for panel overview.",
                ),
                ToolParameter(
                    name="assay_name",
                    type="string",
                    description="Assay name, comma-separated assay names, 'all' (charges 1 unit per assay), or 'list'.",
                ),
            ],
            handler=_query_assay,
        )
    )
    registry.register(
        NativeTool(
            name="query_knowledge_base",
            description=(
                "Search the episode's in-memory discovery tables (e.g., pocket_residues, patents, genetics, "
                "sar_table, mutations, fragments). Pass table='list' to list available tables."
            ),
            parameters=[
                ToolParameter(
                    name="table",
                    type="string",
                    description="Table name or 'list' to see all tables.",
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description=(
                        "Optional case-insensitive substring filter over rows; comma-separated terms return rows "
                        "matching any of them (empty returns all rows)."
                    ),
                    required=False,
                ),
            ],
            handler=_query_knowledge_base,
        )
    )
    registry.register(
        NativeTool(
            name="eval_predicate",
            description=(
                "Evaluate a Python function `is_active(mol: dict) -> bool` (or `check_pharmacophore(mol)`) "
                "against the episode's labeled active/inactive 2D descriptor training set. Returns precision, "
                "recall, F1, balanced accuracy, and up to 5 misclassified IDs."
            ),
            parameters=[
                ToolParameter(
                    name="predicate_code",
                    type="string",
                    description="Pure Python code defining `def is_active(mol): ...` (no imports).",
                )
            ],
            handler=_eval_predicate,
        )
    )
    registry.register(
        NativeTool(
            name="calculate",
            description=(
                "Evaluate a mathematical expression in-process (supports +, -, *, /, **, sqrt, log, log10, exp, "
                "abs, min, max, round, pi, e) for ligand efficiency, delta-pIC50, 3D Euclidean distances, etc."
            ),
            parameters=[
                ToolParameter(
                    name="expression",
                    type="string",
                    description="Mathematical expression to evaluate.",
                )
            ],
            handler=functools.partial(calculate_sandboxed, timeout=calc_timeout),
        )
    )
    return registry


class DrugDiscoveryEnvironment(NativeToolUseEnvironment):
    """In-process multi-turn drug-discovery environment (zero sandbox) with closed-book Litmus passthrough."""

    DEFAULT_MAX_TURNS = 12
    requires_answer = True

    def __init__(
        self,
        float_rel_tol: float = 1e-6,
        float_abs_tol: float = 1e-6,
        calc_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        tool_success_reward: float = 0.0,
        tool_error_penalty: float = 0.05,
        workbench_tools: bool = True,
        **kwargs,
    ):
        """``workbench_tools: false`` grades the same contracts closed-book, offering no tools."""
        require_finite(
            type(self).__name__,
            gt=0,
            calc_timeout=calc_timeout,
        )
        require_bool(type(self).__name__, workbench_tools=workbench_tools)
        self.float_rel_tol = float(float_rel_tol)
        self.float_abs_tol = float(float_abs_tol)
        super().__init__(
            tool_registry=build_drug_discovery_tools(calc_timeout=calc_timeout)
            if workbench_tools
            else NativeToolRegistry(),
            tool_success_reward=tool_success_reward,
            tool_error_penalty=tool_error_penalty,
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """Validates the row's grading contract and attaches any per-episode in-memory workbench payload."""
        traj = super()._reset_single(prompt, context)
        ctx = context or {}

        mode = ctx.get("grading_mode") or "litmus"
        if mode not in GRADING_MODES:
            raise ValueError(f"drug_discovery grading_mode={mode!r} must be one of {GRADING_MODES}")

        contract = {field: ctx.get(field) for field in CONTRACT_FIELDS}
        contract["grading_mode"] = mode
        if isinstance(contract.get("match"), str):
            contract["match"] = _parse_json_field(contract["match"], "match")
        if mode == "litmus":
            resolve_contract(contract)

        workbench = _parse_json_field(ctx.get(WORKBENCH_FIELD), WORKBENCH_FIELD)
        if workbench is not None and not isinstance(workbench, dict):
            raise ValueError(f"drug_discovery workbench must be a JSON object, got {type(workbench).__name__}")

        traj.info["expected_answer"] = ctx.get(ANSWER_KEY)
        traj.info["drug_discovery_contract"] = contract
        traj.info["drug_discovery_workbench"] = workbench
        traj.info["assay_queries_cache"] = {}
        return traj

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return trajectory.info.get("expected_answer")

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        expected = trajectory.info.get("expected_answer")
        if expected is None:
            return super()._grade_episode(trajectory, context)
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        return EpisodeGrade(
            drug_discovery_reward(
                trajectory.info.get("final_response", ""),
                expected,
                trajectory.info["drug_discovery_contract"],
                float_rel_tol=self.float_rel_tol,
                float_abs_tol=self.float_abs_tol,
            )
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """A Litmus or 3D interaction-point episode is solved only at full credit; a partial predicate score has no
        verdict, so an evaluator's own threshold decides it."""
        metrics = super().rollout_metrics(trajectory)
        mode = (trajectory.info.get("drug_discovery_contract") or {}).get("grading_mode")
        if mode in _ALL_OR_NOTHING_MODES and "reward/objective" in metrics:
            metrics[SOLVE_RATE_KEY] = float(metrics["reward/objective"] >= 1.0)
        cache = trajectory.info.get("assay_queries_cache") or {}
        metrics["drug_discovery/assay_queries_used"] = float(len(cache))
        wb = trajectory.info.get("drug_discovery_workbench") or {}
        budget = wb.get("assay_budget")
        if budget is not None and int(budget) > 0:
            metrics["drug_discovery/assay_budget_frac"] = len(cache) / int(budget)
        return metrics
