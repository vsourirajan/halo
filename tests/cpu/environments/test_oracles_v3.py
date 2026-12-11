#!/usr/bin/env python
"""Verification tests for randomized Authentic Hard v3 5-family drug-discovery oracles, n-gram diversity metric,
and strict logical-integrity round-trip guard."""

import json
import math

import pytest

from halo.environments.tasks.drug_discovery_grader import drug_discovery_reward
from scripts.environments.preparation.drug_discovery.nebius_synthesize import validate_round_trip
from scripts.environments.preparation.drug_discovery.oracles import load_molecule_pool
from scripts.environments.preparation.drug_discovery.oracles_v3 import (
    V3_TASK_FAMILIES,
    _centroid_shortcuts,
    _has_nitrile,
    _projection_shortcuts,
    generate_v3_tasks,
)
from scripts.environments.preparation.drug_discovery.scaffolds import (
    HAS_RDKIT,
    compute_rdkit_descriptors,
    measure_prompt_diversity,
)


def _solve_v3(row: dict) -> tuple[str, int]:
    fam = row["task_family"]
    wb = json.loads(row["workbench"])
    spec = row["oracle_spec"]
    mols = wb.get("molecules") or {}
    assays = wb.get("assays") or {}
    kb = wb.get("kb") or {}

    if fam == "pocket_pharmacophore_3d":
        assert len(kb["pocket_residues"]) == 40
        target_reg = spec["target_region"]
        geo_mode = spec["geo_mode"]
        lines = []
        for r in kb["pocket_residues"]:
            if r["site_region"] == target_reg and r["conserved_ligand_contact"] != "None":
                if geo_mode == "vector_projection":
                    ax, ay, az = r["anchor_xyz"]
                    vx, vy, vz = r["direction_vec"]
                    n = math.sqrt(vx * vx + vy * vy + vz * vz)
                    d = r["ideal_contact_dist_A"]
                    px, py, pz = ax + d * vx / n, ay + d * vy / n, az + d * vz / n
                else:
                    a, b, c = r["atom_a_xyz"], r["atom_b_xyz"], r["atom_c_xyz"]
                    wa, wb_w, wc = r["weights_abc"]
                    px = wa * a[0] + wb_w * b[0] + wc * c[0]
                    py = wa * a[1] + wb_w * b[1] + wc * c[1]
                    pz = wa * a[2] + wb_w * b[2] + wc * c[2]
                lines.append(f"{px:.2f},{py:.2f},{pz:.2f},{r['conserved_ligand_contact']}")
        assert len(lines) == spec["n_sites"]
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
            if bind <= spec["bind_cut"] + 1e-9 and fold <= spec["fold_cut"] + 1e-9 and expr >= spec["expr_cut"] - 1e-9:
                free[vid] = bind
        calls = 0
        surv = {}
        for vid, bind in free.items():
            calls += 1
            if assays[vid]["Tm_C"] >= spec["tm_cut"] - 1e-9:
                surv[vid] = (bind, assays[vid]["Tm_C"])
        if spec["objective"] == "min_ddg_bind":
            return min(surv, key=lambda k: surv[k][0]), calls
        return max(surv, key=lambda k: surv[k][1]), calls

    if fam == "pharmacophore_sar_induction":
        rule = spec["rule_desc"]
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

    if fam == "lead_optimization_blind":
        ref = assays["REF_LEAD"]
        p_liab = spec["primary_liab"]
        s_liab = spec["sec_liab"]
        checks = {
            p_liab: lambda a: a[p_liab] <= ref[p_liab] - spec["liab_drop"] + 1e-9,
            s_liab: lambda a: a[s_liab] <= ref[s_liab] + spec["sec_tol"] + 1e-9,
            "binding_affinity": lambda a: a["binding_affinity"] <= ref["binding_affinity"] + spec["aff_tol"] + 1e-9,
            "shape_tanimoto": lambda a: a["shape_tanimoto"] >= spec["shape_cut"] - 1e-9,
            "binding_prob": lambda a: a["binding_prob"] > spec["bp_cut"] - 1e-9,
        }
        alive = [mid for mid in mols if mid != "REF_LEAD"]
        calls = 0
        for assay_name in spec["kill_order"]:
            nxt = []
            for mid in alive:
                calls += 1
                if checks[assay_name](assays[mid]):
                    nxt.append(mid)
            alive = nxt
        assert len(alive) == 1
        return alive[0], calls

    if fam == "smiles_admet_efficiency":
        screen = spec["screen"]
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
            elif screen == "non_acid_amide_or_sulfonamide":
                ok = (bool(d["has_sulfonamide"]) or bool(d["has_amide"])) and not bool(d["has_carboxylic_acid"])
            elif screen == "halogenated_amide":
                ok = bool(d["has_amide"]) and bool(d["has_halogen"])
            elif screen == "nitrile_non_halogen":
                ok = _has_nitrile(m["smiles"]) and not bool(d["has_halogen"])
            elif screen == "halogen_diaromatic_non_acid":
                ok = bool(d["has_halogen"]) and int(d["aromatic_rings"]) >= 2 and not bool(d["has_carboxylic_acid"])
            else:
                ok = bool(d["has_heterocycle"]) and not bool(d["has_halogen"]) and not bool(d["has_sulfonamide"])
            if ok:
                free.append(mid)
        assert len(free) == 5, f"Expected 5 SMILES survivors, got {len(free)}"
        calls = 0
        s1 = []
        for mid in free:
            calls += 1
            if 1.37 * assays[mid]["pIC50"] / mols[mid]["heavy_atoms"] >= spec["le_cut"] - 1e-9:
                s1.append(mid)
        s2 = []
        for mid in s1:
            calls += 1
            if assays[mid]["pIC50"] - assays[mid]["logD"] >= spec["lle_cut"] - 1e-9:
                s2.append(mid)
        scored = {}
        for mid in s2:
            calls += 1
            if assays[mid]["cl_int"] <= spec["cl_cut"] + 1e-9:
                le_v = 1.37 * assays[mid]["pIC50"] / mols[mid]["heavy_atoms"]
                lle_v = assays[mid]["pIC50"] - assays[mid]["logD"]
                if spec["rank_obj"] == "max_le":
                    scored[mid] = le_v
                elif spec["rank_obj"] == "max_lle":
                    scored[mid] = lle_v
                else:
                    scored[mid] = lle_v - spec["cl_weight"] * assays[mid]["cl_int"]
        return max(scored, key=lambda k: scored[k]), calls

    raise AssertionError(f"Unhandled family: {fam}")


def test_all_5_randomized_v3_families_solvable_and_rdkit_consistent():
    pool = load_molecule_pool(None)
    rows = generate_v3_tasks(pool, count=len(V3_TASK_FAMILIES) * 10, seed=999, split_tag="TS")
    assert len(rows) == 50

    forbidden_tokens = ("SMDD Type", "== true", "!= 'None'", "series #", "campaign #")
    for row in rows:
        for tok in forbidden_tokens:
            assert tok not in row["prompt"], f"{row['id']} leaked tag {tok!r}"
        wb = json.loads(row["workbench"])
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

    # Verify parametric randomization actually exercises multiple modes across rows!
    pocket_modes = {r["oracle_spec"]["geo_mode"] for r in rows if r["task_family"] == "pocket_pharmacophore_3d"}
    assert pocket_modes == {"vector_projection", "weighted_centroid"}
    epistasis_objs = {r["oracle_spec"]["objective"] for r in rows if r["task_family"] == "protein_epistasis_design"}
    assert epistasis_objs == {"min_ddg_bind", "max_tm"}
    lead_liabs = {r["oracle_spec"]["primary_liab"] for r in rows if r["task_family"] == "lead_optimization_blind"}
    assert len(lead_liabs) >= 2


def test_strict_round_trip_guard_catches_and_to_or_and_dropped_thresholds():
    orig = (
        "Screen `CMPD_01` through `CMPD_14` under a 10-call budget (`pIC50`, `logD`, `cl_int`). "
        "Eligible structures must contain an amide linkage and contain NO halogen atoms (F, Cl, Br, or I). "
        "Require LE >= 0.30, LLE >= 4.20, and cl_int <= 25.0. Wrap your final answer in \\boxed{...}."
    )
    # Valid faithful paraphrase passes
    good = (
        "Team note: please evaluate CMPD_01 through CMPD_14 with our 10-call assay cap across pIC50, logD, and cl_int. "
        "Only candidates carrying an amide group without any halogen (F, Cl, Br, or I) are eligible. "
        "Acceptance cutoffs are LE >= 0.30, LLE >= 4.2, and cl_int <= 25. Wrap your final answer in \\boxed{...}."
    )
    ok, missing = validate_round_trip(orig, good)
    assert ok, f"Valid rewrite rejected: {missing}"

    # Introducing 'or' to flip AND -> OR must be caught!
    bad_or = good.replace("without any halogen", "or contain no halogen")
    ok_or, miss_or = validate_round_trip(orig, bad_or)
    assert not ok_or and "<introduced_logic_or>" in miss_or

    # Dropping a numeric cutoff must be caught!
    bad_num = good.replace("4.2", "4.0")
    ok_num, miss_num = validate_round_trip(orig, bad_num)
    assert not ok_num and any(m.startswith("<dropped_nums:") for m in miss_num)


def test_measure_prompt_diversity_distinguishes_templated_vs_varied_prompts():
    ident = [
        {
            "task_family": "a",
            "prompt": "Please analyze compound CMPD_01 for target TYK2 with threshold 0.30 and return boxed answer.",
        }
        for _ in range(4)
    ]
    varied = [
        {
            "task_family": "a",
            "prompt": "Email from chemistry lead: review CMPD_01 potency against TYK2 under budget 10.",
        },
        {
            "task_family": "a",
            "prompt": "ELN bench log entry: screen fourteen kinase inhibitors for microsomal stability and clearance.",
        },
        {
            "task_family": "a",
            "prompt": "Governance deck summary: prioritize oral CNS analogs minimizing hERG risk below threshold.",
        },
        {
            "task_family": "a",
            "prompt": "CRO work order ticket: run epistasis calculations on sixteen double mutants prior to DSF.",
        },
    ]
    d_ident = measure_prompt_diversity(ident)
    d_varied = measure_prompt_diversity(varied)
    assert d_ident["overall"]["mean_pairwise_jaccard_5gram"] == 1.0
    assert d_varied["overall"]["mean_pairwise_jaccard_5gram"] == 0.0
    assert d_varied["overall"]["distinct_5gram_ratio"] > d_ident["overall"]["distinct_5gram_ratio"]


def test_negative_controls_fail_on_all_5_v3_families():
    """RL task-factory negative controls: blank answers, constant predicates (return True / return False),
    and dummy 3D coordinates must score 0.0 (killing the F1=0.667 constant-True reward hack)."""
    pool = load_molecule_pool(None)
    rows = generate_v3_tasks(pool, count=len(V3_TASK_FAMILIES) * 4, seed=777, split_tag="NC")
    for row in rows:
        # 1. Blank answer must always score 0.0
        assert drug_discovery_reward("", row["answer"], row) == 0.0
        assert drug_discovery_reward("I cannot determine the answer.", row["answer"], row) == 0.0

        # 2. Constant predicates must score 0.0 on pharmacophore_sar_induction
        if row["grading_mode"] == "predicate_f1":
            const_true = "```python\ndef is_active(mol):\n    return True\n```"
            const_false = "```python\ndef is_active(mol):\n    return False\n```"
            assert drug_discovery_reward(const_true, row["answer"], row) == 0.0
            assert drug_discovery_reward(const_false, row["answer"], row) == 0.0

        # 3. Dummy origin 3D points must score 0.0 on pocket_pharmacophore_3d
        if row["grading_mode"] == "interaction_points_3d":
            assert drug_discovery_reward("0,0,0,Donor\n0,0,0,Acceptor\n0,0,0,Aromatic", row["answer"], row) == 0.0


def _site_truth_and_shortcuts(site: dict) -> tuple[list[float], list[list[float]]]:
    if "weights_abc" in site:
        atoms = [site["atom_a_xyz"], site["atom_b_xyz"], site["atom_c_xyz"]]
        truth = [sum(w * a[i] for w, a in zip(site["weights_abc"], atoms, strict=True)) for i in range(3)]
        return truth, _centroid_shortcuts(atoms, tuple(site["weights_abc"]))
    anchor, vec, dist = site["anchor_xyz"], site["direction_vec"], site["ideal_contact_dist_A"]
    norm = math.sqrt(sum(v * v for v in vec))
    return [a + dist * v / norm for a, v in zip(anchor, vec, strict=True)], _projection_shortcuts(anchor, vec, dist)


def test_pocket_shortcut_methods_score_zero():
    """Averaging the lining atoms, taking one atom, mispairing the weights, or skipping the projection lands
    outside the tolerance on every site, so no shortcut earns credit."""
    rows = generate_v3_tasks(load_molecule_pool(None), count=len(V3_TASK_FAMILIES) * 40, seed=4242, split_tag="SC")
    rows = [r for r in rows if r["task_family"] == "pocket_pharmacophore_3d"]
    assert {r["oracle_spec"]["geo_mode"] for r in rows} == {"vector_projection", "weighted_centroid"}
    for row in rows:
        spec = row["oracle_spec"]
        residues = json.loads(row["workbench"])["kb"]["pocket_residues"]
        sites = [s for s in residues if s["site_region"] == spec["target_region"]]
        solved = [_site_truth_and_shortcuts(s) for s in sites]
        for truth, wrong in solved:
            assert all(math.dist(truth, q) > spec["tol"] for q in wrong), row["id"]
        for k in range(4 if spec["geo_mode"] == "weighted_centroid" else 3):
            points = [w[k] for _, w in solved]
            lines = [
                f"{p[0]:.2f},{p[1]:.2f},{p[2]:.2f},{s['conserved_ligand_contact']}"
                for p, s in zip(points, sites, strict=True)
            ]
            assert drug_discovery_reward("\n".join(lines), row["answer"], row) == 0.0, (row["id"], k)


def test_selection_and_induction_tasks_defeat_their_shortcuts():
    rows = generate_v3_tasks(load_molecule_pool(None), count=len(V3_TASK_FAMILIES) * 40, seed=2468, split_tag="SH")
    by_family = {f: [r for r in rows if r["task_family"] == f] for f in V3_TASK_FAMILIES}

    hottest = 0
    for row in by_family["protein_epistasis_design"]:
        tm = {v: a["Tm_C"] for v, a in json.loads(row["workbench"])["assays"].items()}
        hottest += max(tm, key=tm.get) == row["answer"]
    assert hottest <= 0.25 * len(by_family["protein_epistasis_design"])

    potent = 0
    for row in by_family["smiles_admet_efficiency"]:
        wb, spec = json.loads(row["workbench"]), row["oracle_spec"]
        assays, heavy = wb["assays"], {m: v["heavy_atoms"] for m, v in wb["molecules"].items()}
        potent += max(spec["eligible"], key=lambda m: assays[m]["pIC50"]) == row["answer"]
        assert len({a["cl_int"] for a in assays.values()}) >= 10, row["id"]
        passing = [
            m
            for m, a in assays.items()
            if 1.37 * a["pIC50"] / heavy[m] >= spec["le_cut"]
            and a["pIC50"] - a["logD"] >= spec["lle_cut"]
            and a["cl_int"] <= spec["cl_cut"]
        ]
        assert any(m not in spec["eligible"] for m in passing), f"{row['id']}: skipping the screen loses nothing"
    assert potent <= 0.4 * len(by_family["smiles_admet_efficiency"])

    rules = [r["oracle_spec"]["rule_desc"] for r in by_family["pharmacophore_sar_induction"]]
    assert len(set(rules)) >= 0.9 * len(rules)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
