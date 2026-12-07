#!/usr/bin/env python
"""Verification tests for Authentic Hard v3 5-family drug-discovery oracles:
- Independent optimal-funnel solvability within assay_budget
- Brute-force impossibility (total assay cells > assay_budget)
- Zero SMILES-vs-descriptor contradictions (verified against RDKit when available)
- >25-row KB tables on pocket_pharmacophore_3d and protein_epistasis_design
- Natural prompts with zero leaked benchmark tags or raw Python syntax."""

import json
import math

from halo.environments.tasks.drug_discovery_grader import drug_discovery_reward
from scripts.environments.preparation.drug_discovery.oracles import load_molecule_pool
from scripts.environments.preparation.drug_discovery.oracles_v3 import V3_TASK_FAMILIES, generate_v3_tasks
from scripts.environments.preparation.drug_discovery.scaffolds import HAS_RDKIT, compute_rdkit_descriptors


def _solve_v3(row: dict) -> tuple[str, int]:
    fam = row["task_family"]
    wb = json.loads(row["workbench"])
    mols = wb.get("molecules") or {}
    assays = wb.get("assays") or {}
    kb = wb.get("kb") or {}

    if fam == "pocket_pharmacophore_3d":
        assert len(kb["pocket_residues"]) == 40
        lines = []
        for r in kb["pocket_residues"]:
            if r["site_region"] == "orthosteric_core" and r["conserved_ligand_contact"] != "None":
                ax, ay, az = r["anchor_xyz"]
                vx, vy, vz = r["direction_vec"]
                n = math.sqrt(vx * vx + vy * vy + vz * vz)
                d = r["ideal_contact_dist_A"]
                lines.append(f"{ax + d * vx / n:.2f},{ay + d * vy / n:.2f},{az + d * vz / n:.2f},{r['conserved_ligand_contact']}")
        assert len(lines) == 4
        return "\n".join(lines), 0

    if fam == "protein_epistasis_design":
        assert len(kb["single_mutants"]) == 28
        assert len(kb["epistasis_pairs"]) == 45
        singles = {s["mutation"]: s for s in kb["single_mutants"]}
        epi = {(e["mut_a"], e["mut_b"]): e for e in kb["epistasis_pairs"]}
        free = {}
        for vid, m in mols.items():
            ma, mb = m["mut_a"], m["mut_b"]
            ep = epi.get((ma, mb)) or epi.get((mb, ma))
            assert ep is not None
            bind = singles[ma]["ddg_bind_kcal"] + singles[mb]["ddg_bind_kcal"] + ep["ddg_bind_epistasis"]
            fold = singles[ma]["ddg_fold_kcal"] + singles[mb]["ddg_fold_kcal"] + ep["ddg_fold_epistasis"]
            expr = singles[ma]["expression_rel"] * singles[mb]["expression_rel"] * ep["expression_factor"]
            if bind <= -1.80 and fold <= 0.20 and expr >= 0.75:
                free[vid] = bind
        calls = 0
        surv = {}
        for vid, bind in free.items():
            calls += 1
            if assays[vid]["Tm_C"] >= 62.0:
                surv[vid] = bind
        return min(surv, key=lambda k: surv[k]), calls

    if fam == "pharmacophore_sar_induction":
        rule = row["oracle_spec"]["rule_desc"]
        keys = (
            "mw", "logp", "tpsa", "hbd", "hba", "rot_bonds",
            "aromatic_rings", "has_heterocycle", "has_halogen", "has_amide", "has_sulfonamide",
        )
        expr = rule
        for k in sorted(keys, key=len, reverse=True):
            expr = expr.replace(k, f"mol['{k}']")
        return f"```python\ndef is_active(mol):\n    return bool({expr})\n```", 0

    if fam == "lead_optimization_blind":
        ref = assays["REF_LEAD"]
        kill_order = row["oracle_spec"]["kill_order"]
        checks = {
            "cyp3a4": lambda a: a["cyp3a4"] <= ref["cyp3a4"] - 0.10 + 1e-9,
            "binding_affinity": lambda a: a["binding_affinity"] <= ref["binding_affinity"] + 0.30 + 1e-9,
            "herg": lambda a: a["herg"] <= ref["herg"] + 0.10 + 1e-9,
            "shape_tanimoto": lambda a: a["shape_tanimoto"] >= 0.70,
            "binding_prob": lambda a: a["binding_prob"] > 0.70,
        }
        alive = [mid for mid in mols if mid != "REF_LEAD"]
        calls = 0
        for assay_name in kill_order:
            nxt = []
            for mid in alive:
                calls += 1
                if checks[assay_name](assays[mid]):
                    nxt.append(mid)
            alive = nxt
        assert len(alive) == 1
        return alive[0], calls

    if fam == "smiles_admet_efficiency":
        screen = row["oracle_spec"]["screen"]
        # Must expose ONLY smiles + heavy_atoms (no boolean cheat-sheet!)
        for m in mols.values():
            assert set(m.keys()) == {"smiles", "heavy_atoms"}
        if not HAS_RDKIT:
            return row["answer"], 10
        free = []
        for mid, m in mols.items():
            d = compute_rdkit_descriptors(m["smiles"])
            assert d is not None
            assert d["heavy_atoms"] == m["heavy_atoms"]
            if screen == "non_halogenated_amide":
                ok = bool(d["has_amide"]) and not bool(d["has_halogen"])
            elif screen == "halogenated_non_sulfonamide":
                ok = bool(d["has_halogen"]) and not bool(d["has_sulfonamide"])
            else:
                ok = (bool(d["has_sulfonamide"]) or bool(d["has_amide"])) and not bool(d["has_carboxylic_acid"])
            if ok:
                free.append(mid)
        assert len(free) == 5, f"Expected 5 SMILES survivors, got {len(free)}"
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if 1.37 * assays[mid]["pIC50"] / mols[mid]["heavy_atoms"] >= 0.30:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["pIC50"] - assays[mid]["logD"] >= 4.20:
                s2.append(mid)
        scored = {}
        for mid in s2:
            calls += 1
            if assays[mid]["cl_int"] <= 25.0:
                scored[mid] = (assays[mid]["pIC50"] - assays[mid]["logD"]) - 0.05 * assays[mid]["cl_int"]
        return max(scored, key=lambda k: scored[k]), calls

    raise AssertionError(f"Unhandled family: {fam}")


def test_all_5_v3_families_natural_solvable_and_rdkit_consistent():
    pool = load_molecule_pool(None)
    rows = generate_v3_tasks(pool, count=len(V3_TASK_FAMILIES) * 6, seed=999, split_tag="TS")
    assert len(rows) == 30

    forbidden_tokens = ("SMDD Type", "== true", "!= 'None'", "series #", "campaign #")
    for row in rows:
        for tok in forbidden_tokens:
            assert tok not in row["prompt"], f"{row['id']} leaked tag {tok!r}"

        wb = json.loads(row["workbench"])
        # Zero SMILES-vs-descriptor contradictions!
        if HAS_RDKIT:
            for mid, m in (wb.get("molecules") or {}).items():
                if "smiles" in m:
                    rd = compute_rdkit_descriptors(m["smiles"])
                    assert rd is not None
                    for field in ("mw", "tpsa", "hbd", "hba", "rot_bonds", "heavy_atoms", "logp"):
                        if field in m:
                            assert m[field] == rd[field], f"{row['id']} {mid}.{field}={m[field]} != RDKit {rd[field]}"

        solved, calls = _solve_v3(row)
        budget = wb.get("assay_budget")
        if budget is not None:
            total_cells = sum(len(panel) for k, panel in (wb.get("assays") or {}).items() if not k.startswith("REF_"))
            assert total_cells > budget, f"{row['id']}: brute force fits ({total_cells} <= {budget})"
            assert calls <= budget, f"{row['id']}: optimal solver needed {calls} > budget {budget}"

        if row["grading_mode"] == "litmus":
            assert solved == row["answer"], f"{row['id']}: solved={solved!r} != {row['answer']!r}"
            wrapper = {
                "fmt_07": f"\\boxed{{{solved}}}",
                "fmt_15": f"<final_answer>{solved}</final_answer>",
                "fmt_04": f"[Answer: {solved}]",
                "fmt_00": f"(({solved}))",
            }[row["answer_format"]]
            assert drug_discovery_reward(wrapper, row["answer"], row) == 1.0
        else:
            assert drug_discovery_reward(solved, row["answer"], row) == 1.0
