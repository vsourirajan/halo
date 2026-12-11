#!/usr/bin/env python
"""Deterministic solvability, unique-winner, budget-feasibility, and anti-truncation tests for Hard v2 oracles,
IF anchors, and WebInstruct MC validation."""

import json
import math
import random

import pytest

from halo.environments.tasks.drug_discovery_grader import drug_discovery_reward
from halo.environments.tasks.litmus_grader import litmus_reward
from scripts.environments.preparation.drug_discovery.build_unified_dataset import (
    _parse_webinstruct_row,
    build_instruction_following_rows,
)
from scripts.environments.preparation.drug_discovery.oracles import (
    TASK_FAMILIES,
    _cns_mpo_free,
    _cns_mpo_paid,
    _patent_blocks_compound,
    generate_tasks,
    load_molecule_pool,
)


def _solve_from_workbench(row: dict) -> tuple[str, int]:
    """Independent reference solver for each of the 12 Hard v2 families. Returns (answer, assay_calls_used)."""
    fam = row["task_family"]
    wb = json.loads(row["workbench"])
    mols = wb.get("molecules") or {}
    assays = wb.get("assays") or {}
    kb = wb.get("kb") or {}

    if fam == "ddb_structural_reasoning":
        free_scores = {mid: _cns_mpo_free(m["mw"], m["tpsa"], m["hbd"]) for mid, m in mols.items()}
        finalists = sorted(free_scores, key=lambda k: free_scores[k], reverse=True)[:5]
        calls = 0
        best_id, best_val = "", -1.0
        for mid in finalists:
            calls += 2
            tot = free_scores[mid] + _cns_mpo_paid(assays[mid]["logD"], assays[mid]["pka_basic"])
            if tot > best_val:
                best_val, best_id = tot, mid
        return best_id, calls

    if fam == "ddb_database_screening":
        free = [
            mid
            for mid, m in mols.items()
            if m["mw"] <= 470 and m["tpsa"] <= 95 and m["rot_bonds"] <= 8 and not m["has_structural_alert"]
        ]
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if assays[mid]["pIC50"] >= 7.5:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["pIC50"] - assays[mid]["pIC50_hERG"] >= 2.2:
                s2.append(mid)
        scored = {}
        for mid in s2:
            calls += 1
            if assays[mid]["cl_int"] <= 25.0:
                scored[mid] = (assays[mid]["pIC50"] - assays[mid]["pIC50_hERG"]) - 0.04 * assays[mid]["cl_int"]
        return max(scored, key=lambda k: scored[k]), calls

    if fam == "ddb_patent_mining":
        pat_by_core = {p["claimed_core"]: p for p in kb["patents"]}
        amend_by_id = {a["patent_id"]: a for a in kb["claim_amendments"]}
        fto = [
            mid
            for mid, m in mols.items()
            if not _patent_blocks_compound(
                m, pat_by_core[m["core_class"]], amend_by_id.get(pat_by_core[m["core_class"]]["patent_id"]), 2026
            )
        ]
        calls = 0
        clean = {}
        for mid in fto:
            calls += 2
            if assays[mid]["cyp3a4"] <= 0.45:
                clean[mid] = assays[mid]["pIC50"]
        return max(clean, key=lambda k: clean[k]), calls

    if fam == "ddb_target_id_genetics":
        gwas = {r["ensembl_id"]: r for r in kb["gwas_loci"]}
        crispr = {r["gene_symbol"]: r for r in kb["crispr_depmap"]}
        scores = {}
        for s in kb["safety_expression"]:
            g = gwas[s["ensembl_id"]]
            c = crispr[s["gene_symbol"]]
            if (
                g["gwas_neg_log10_p"] >= 7.3
                and c["crispr_chronos"] <= -0.65
                and g["tractable_pocket"]
                and s["cardiac_tpm"] <= 15.0
                and s["hepatic_tpm"] <= 30.0
                and not s["essential_toxic_ko"]
            ):
                scores[s["gene_symbol"]] = (
                    0.35 * (g["gwas_neg_log10_p"] / 20.0)
                    + 0.40 * abs(c["crispr_chronos"])
                    + 0.25 * g["tractability_score"]
                )
        return max(scores, key=lambda k: scores[k]), 0

    if fam == "ddb_cheminformatics":
        free = [mid for mid, m in mols.items() if m["mw"] <= 480 and m["hbd"] <= 3 and m["tpsa"] <= 110]
        calls = 0
        s1 = {}
        for mid in free:
            calls += 1
            le = 1.37 * assays[mid]["pIC50"] / mols[mid]["heavy_atoms"]
            if le >= 0.30:
                s1[mid] = le
        s2 = {}
        for mid, le in s1.items():
            calls += 1
            lle = assays[mid]["pIC50"] - assays[mid]["logD"]
            lelp = assays[mid]["logD"] / le
            if lle >= 4.20 and lelp <= 9.00:
                s2[mid] = lle
        scored = {}
        for mid, lle in s2.items():
            calls += 1
            if assays[mid]["cl_int"] <= 25.0:
                scored[mid] = lle - 0.05 * assays[mid]["cl_int"]
        return max(scored, key=lambda k: scored[k]), calls

    if fam == "ddb_molecular_biology":
        singles = {s["mutation"]: s for s in kb["single_mutants"]}
        epi = {(e["mut_a"], e["mut_b"]): e for e in kb["epistasis_pairs"]}
        free = {}
        for vid, m in mols.items():
            ma, mb = m["mut_a"], m["mut_b"]
            ep = (
                epi.get((ma, mb))
                or epi.get((mb, ma))
                or {"ddg_bind_epistasis": 0.0, "ddg_fold_epistasis": 0.0, "expression_factor": 1.0}
            )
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

    if fam == "ddb_sar_affinity_ranking":
        free = [mid for mid, m in mols.items() if m["mw"] <= 490 and not m["has_structural_alert"]]
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if assays[mid]["pIC50_on_target"] >= 7.6:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["pIC50_on_target"] - assays[mid]["pIC50_off1"] >= 2.0:
                s2.append(mid)
        scored = {}
        for mid in s2:
            calls += 1
            if assays[mid]["pIC50_on_target"] - assays[mid]["pIC50_off2"] >= 1.8:
                scored[mid] = min(
                    assays[mid]["pIC50_on_target"] - assays[mid]["pIC50_off1"],
                    assays[mid]["pIC50_on_target"] - assays[mid]["pIC50_off2"],
                )
        return max(scored, key=lambda k: scored[k]), calls

    if fam == "smdd_type1_pharmacophore_2d":
        rule = row["oracle_spec"]["rule_desc"]
        keys = (
            "mw",
            "logp",
            "tpsa",
            "hbd",
            "hba",
            "rot_bonds",
            "aromatic_rings",
            "has_heterocycle",
            "has_halogen",
            "has_amide",
            "has_sulfonamide",
        )
        expr = rule
        for k in sorted(keys, key=len, reverse=True):
            expr = expr.replace(k, f"mol['{k}']")
        return f"```python\ndef is_active(mol):\n    return bool({expr})\n```", 0

    if fam == "smdd_type2_interaction_points_3d":
        lines = []
        for r in kb["pocket_residues"]:
            if r["site_region"] == "orthosteric_core" and r["conserved_ligand_contact"] != "None":
                ax, ay, az = r["anchor_xyz"]
                vx, vy, vz = r["direction_vec"]
                n = math.sqrt(vx * vx + vy * vy + vz * vz)
                d = r["ideal_contact_dist_A"]
                lines.append(
                    f"{ax + d * vx / n:.2f},{ay + d * vy / n:.2f},{az + d * vz / n:.2f},{r['conserved_ligand_contact']}"
                )
        return "\n".join(lines), 0

    if fam == "smdd_type3_scaffold_hopping":
        free = [
            mid
            for mid, m in mols.items()
            if mid != "REF_LIGAND"
            and m["scaffold_similarity"] < 0.60
            and m["morgan_tanimoto"] < 0.45
            and m["mw"] <= 490
        ]
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if assays[mid]["binding_prob"] >= 0.72:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["interactions_preserved"]:
                s2.append(mid)
        scored = {}
        for mid in s2:
            calls += 1
            if assays[mid]["cyp_inhibition"] <= 0.35:
                scored[mid] = assays[mid]["binding_prob"] * (1.0 - mols[mid]["scaffold_similarity"])
        return max(scored, key=lambda k: scored[k]), calls

    if fam == "smdd_type4_lead_optimization":
        ref = assays["REF_LEAD"]
        free = [
            mid
            for mid, m in mols.items()
            if mid != "REF_LEAD" and m["mw"] < 560 and m["tpsa"] < 130 and m["sa_score"] < 4.2 and m["pains_pass"]
        ]
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if assays[mid]["cyp3a4"] <= ref["cyp3a4"] - 0.10 + 1e-9:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["binding_affinity"] <= ref["binding_affinity"] + 0.30 + 1e-9:
                s2.append(mid)
        s3 = []
        for mid in s2:
            calls += 1
            if assays[mid]["herg"] <= ref["herg"] + 0.10 + 1e-9:
                s3.append(mid)
        s4 = []
        for mid in s3:
            calls += 1
            if assays[mid]["tanimoto"] >= 0.70:
                s4.append(mid)
        qual = {}
        for mid in s4:
            calls += 1
            if assays[mid]["binding_prob"] > 0.70:
                qual[mid] = assays[mid]["cyp3a4"]
        return min(qual, key=lambda k: qual[k]), calls

    if fam == "smdd_type5_fragment_assembly":
        f0 = next(f["exit_vector_xyz"] for f in kb["fragments"] if f["fragment_id"] == "FRAG_0")
        f1 = next(f["exit_vector_xyz"] for f in kb["fragments"] if f["fragment_id"] == "FRAG_1")
        dist = math.dist(f0, f1)
        free = [
            mid
            for mid, m in mols.items()
            if mid.startswith("ASM_")
            and {"FRAG_0_CORE", "FRAG_1_CORE"}.issubset(set(m["matched_substructures"]))
            and m["steric_clash_score"] <= 0.15
            and abs(m["linker_span_A"] - dist) <= 0.60
        ]
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if assays[mid]["fragment_pose_rmsd_A"] < 1.80:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["binding_affinity"] < -1.50:
                s2.append(mid)
        scored = {}
        for mid in s2:
            calls += 1
            if assays[mid]["binding_prob"] > 0.72:
                scored[mid] = assays[mid]["binding_prob"] - 0.25 * assays[mid]["fragment_pose_rmsd_A"]
        return max(scored, key=lambda k: scored[k]), calls

    raise AssertionError(f"Unhandled family: {fam}")


def test_all_12_hard_v2_families_solvable_within_budget_and_not_bruteforceable():
    pool = load_molecule_pool(None)
    rows = generate_tasks(pool, count=len(TASK_FAMILIES) * 5, seed=1234)
    assert len(rows) == 60

    for row in rows:
        wb = json.loads(row["workbench"])
        # No KB table may silently truncate at _MAX_KB_ROWS_RETURNED = 25!
        for tname, tdata in (wb.get("kb") or {}).items():
            if isinstance(tdata, list):
                assert len(tdata) <= 25, f"{row['id']} table {tname} has {len(tdata)} > 25 rows"

        solved, calls = _solve_from_workbench(row)
        budget = wb.get("assay_budget")
        if budget is not None:
            total_cells = sum(len(panel) for k, panel in (wb.get("assays") or {}).items() if not k.startswith("REF_"))
            assert total_cells > budget, (
                f"{row['id']} ({row['task_family']}): brute force fits ({total_cells} <= {budget})"
            )
            assert calls <= budget, (
                f"{row['id']} ({row['task_family']}): optimal solver needed {calls} > budget {budget}"
            )

        # Grade solved answer through real drug_discovery_reward
        if row["grading_mode"] == "litmus":
            assert solved == row["answer"], (
                f"{row['id']} ({row['task_family']}): solved={solved!r} != oracle={row['answer']!r}"
            )
            fmt = row["answer_format"]
            wrapper = {
                "fmt_07": f"\\boxed{{{solved}}}",
                "fmt_15": f"<final_answer>{solved}</final_answer>",
                "fmt_04": f"[Answer: {solved}]",
                "fmt_00": f"(({solved}))",
            }[fmt]
            score = drug_discovery_reward(wrapper, row["answer"], row)
        else:
            score = drug_discovery_reward(solved, row["answer"], row)
        assert score == 1.0, f"{row['id']} ({row['task_family']}): score={score}"


def test_hard_v2_if_anchors_fix_backticks_and_rotate_all_formats():
    rows = build_instruction_following_rows(count=150, seed=77, source="if_anchor", prefix="test")
    bool_rows = [r for r in rows if r["task_family"] == "if_boolean_logic"]
    assert len(bool_rows) == 30
    # Must never contain backtick-wrapped `true` or `false`
    for r in bool_rows:
        assert "`true`" not in r["prompt"] and "`false`" not in r["prompt"]
    # Every format wrapper must appear across bool rows (not locked to 3 formats!)
    assert len({r["answer_format"] for r in bool_rows}) >= 8

    # Custom regex numeric rows must grade cleanly
    regex_rows = [r for r in rows if r["task_family"] == "if_custom_regex_numeric"]
    for r in regex_rows[:10]:
        tag = r["output_regex"].split("\\s*")[0]
        contract = {**r, "match": json.loads(r["match"]) if isinstance(r["match"], str) and r["match"] else r["match"]}
        score = litmus_reward(f"Calculation done.\n{tag}={r['answer']}", r["answer"], contract)
        assert score == 1.0


def test_webinstruct_mc_filter_rejects_missing_options_and_figure_refs():
    rng = random.Random(1)
    broken_mc = {
        "id": "1",
        "question": "Which of the following organelles is responsible for ATP synthesis in eukaryotes?",
        "answer": "C",
        "answer_type": "Multiple Choice",
        "category": "Biology",
    }
    assert _parse_webinstruct_row(broken_mc, rng, "stem", "wi") is None

    figure_mc = {
        "id": "2",
        "question": "Based on the reaction pathway shown in the figure, which enzyme is rate-limiting?\n(A) HK\n(B) PFK-1\n(C) PK",
        "answer": "B",
        "answer_type": "Multiple Choice",
        "category": "Biology",
    }
    assert _parse_webinstruct_row(figure_mc, rng, "stem", "wi") is None

    good_mc = {
        "id": "3",
        "question": "Which enzyme catalyzes the committed step of glycolysis?\n(A) Hexokinase\n(B) Phosphofructokinase-1\n(C) Pyruvate kinase\n(D) Aldolase",
        "answer": "B",
        "answer_type": "Multiple Choice",
        "category": "Biology",
    }
    parsed = _parse_webinstruct_row(good_mc, rng, "stem", "wi")
    assert parsed is not None
    assert parsed["answer"] == "B"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
