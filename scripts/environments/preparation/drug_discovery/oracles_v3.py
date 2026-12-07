#!/usr/bin/env python
"""Authentic Hard v3 oracle task generators (5 proven high-headroom medicinal-chemistry & drug-discovery families).

Design principles calibrated from Gemma 4 26B Pass@8 profiling (74k v1 episodes + 290-row Hard v2 pilot):
1. Zero SMILES/descriptor contradictions: every molecule record carries exact, unmodified RDKit descriptors
   computed from real ChEMBL molecules (bucketed by true properties, never overwritten).
2. Natural medicinal-chemistry R&D briefings directly in Python: zero leaked benchmark labels (no 'SMDD Type X'
   or 'TR-00046'), zero Python syntax in prose, zero textbook formula spoon-feeding (LE, LLE, 3D unit-vector
   projection), and zero LLM rewriter logical corruption ('and' -> 'or').
3. Binding information/budget constraints: >25-row KB tables (forcing targeted filtering past Halo's 25-row view
   cap), strict sub-linear assay budgets without hinting triage order, and SMILES-only functional-group inspection.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import random
from pathlib import Path
from typing import Any

from scripts.environments.preparation.drug_discovery.oracles import load_molecule_pool
from scripts.environments.preparation.drug_discovery.scaffolds import (
    HAS_RDKIT,
    load_jsonl,
    molecule_identity,
    partition_by_scaffold,
    save_jsonl,
)

if HAS_RDKIT:
    from rdkit import Chem

    _AMBIGUOUS_AMIDE_SMARTS = (
        Chem.MolFromSmarts("[#7]C(=O)[#7]"),   # urea
        Chem.MolFromSmarts("[#8]C(=O)[#7]"),   # carbamate
        Chem.MolFromSmarts("[#7]S(=O)(=O)[#7]"),  # sulfamide
    )
else:
    _AMBIGUOUS_AMIDE_SMARTS = ()


@functools.lru_cache(maxsize=None)
def _is_unambiguous_fg(smiles: str) -> bool:
    """Exclude ureas, carbamates, and sulfamides so amide/sulfonamide SMILES screening has zero edge-case ambiguity."""
    if not HAS_RDKIT:
        return True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return not any(mol.HasSubstructMatch(pat) for pat in _AMBIGUOUS_AMIDE_SMARTS)

V3_TASK_FAMILIES: tuple[str, ...] = (
    "pocket_pharmacophore_3d",
    "protein_epistasis_design",
    "pharmacophore_sar_induction",
    "lead_optimization_blind",
    "smiles_admet_efficiency",
)

# Realistic medicinal-chemistry R&D programs rotated across rows for authentic context and prompt diversity.
_PROGRAMS: tuple[dict[str, str], ...] = (
    {"target": "LRRK2 kinase", "indication": "Parkinson's disease", "modality": "oral CNS-penetrant"},
    {"target": "TYK2 JH2 pseudokinase", "indication": "moderate-to-severe plaque psoriasis", "modality": "once-daily oral"},
    {"target": "BTK", "indication": "relapsed B-cell lymphoma", "modality": "reversible oral"},
    {"target": "IRAK4", "indication": "autoimmune rheumatoid arthritis", "modality": "oral small-molecule"},
    {"target": "KRAS-G12D", "indication": "pancreatic ductal adenocarcinoma", "modality": "non-covalent"},
    {"target": "BACE1", "indication": "early Alzheimer's disease", "modality": "brain-penetrant oral"},
    {"target": "MALT1 paracaspase", "indication": "activated B-cell DLBCL", "modality": "allosteric oral"},
    {"target": "NLRP3 inflammasome", "indication": "cryopyrin-associated autoinflammatory disease", "modality": "oral CNS-active"},
    {"target": "PRMT5-MTA complex", "indication": "MTAP-deleted solid tumors", "modality": "MTA-cooperative oral"},
    {"target": "WEE1 kinase", "indication": "high-grade serous ovarian cancer", "modality": "selective oral"},
    {"target": "RIPK1 kinase", "indication": "ulcerative colitis", "modality": "peripherally restricted oral"},
    {"target": "KAT6A acetyltransferase", "indication": "ER+/HER2- metastatic breast cancer", "modality": "oral small-molecule"},
)

_ROTATED_FORMATS: tuple[tuple[str, str], ...] = (
    ("fmt_07", "Wrap your final answer in \\boxed{...}."),
    ("fmt_15", "Wrap your final answer in <final_answer>...</final_answer>."),
    ("fmt_04", "Give your final answer as [Answer: ...]."),
    ("fmt_00", "Wrap your final answer in ((...))."),
)


def _pick_program(rng: random.Random) -> dict[str, str]:
    return rng.choice(_PROGRAMS)


def _pick_format(rng: random.Random) -> tuple[str, str]:
    return rng.choice(_ROTATED_FORMATS)


def _sample_matching(
    rng: random.Random,
    pool: list[dict[str, Any]],
    predicate,
    k: int,
    *,
    exclude_smiles: set[str] | None = None,
) -> list[dict[str, Any]]:
    excl = exclude_smiles or set()
    eligible = [m for m in pool if m["smiles"] not in excl and predicate(m)]
    if len(eligible) < k:
        raise RuntimeError(f"Insufficient real molecules matching predicate: need {k}, found {len(eligible)}")
    return rng.sample(eligible, k)


def _build_pocket_pharmacophore_3d(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """4 conserved orthosteric contacts + 36 distractors (40-row KB table > 25-row return cap!).
    Non-axis-aligned unnormalized 3D direction vectors, tol = 0.75 A, no pasted projection formula."""
    prog = _pick_program(rng)
    cx, cy, cz = round(rng.uniform(-25, 45), 2), round(rng.uniform(-25, 45), 2), round(rng.uniform(-25, 45), 2)
    triplets = [
        ("Donor", "ASP", "Acceptor", 2.95),
        ("Acceptor", "LYS", "Donor", 3.05),
        ("Aromatic", "PHE", "Aromatic", 3.80),
        ("Hydrophobic", "LEU", "Hydrophobic", 3.95),
        ("Cation", "GLU", "Anion", 3.15),
        ("Anion", "ARG", "Cation", 3.10),
    ]
    chosen = rng.sample(triplets, 4)
    expected_points: list[dict[str, Any]] = []
    residues: list[dict[str, Any]] = []
    offsets = [(3.4, -2.1, 1.7), (-3.1, 2.7, -1.5), (1.2, 3.3, 2.8), (-1.8, -2.9, 2.4)]

    for k, ((ligand_type, res_name, res_role, dist), (dx, dy, dz)) in enumerate(zip(chosen, offsets, strict=True)):
        ax, ay, az = round(cx + dx, 2), round(cy + dy, 2), round(cz + dz, 2)
        vx = round(rng.choice([-1, 1]) * rng.uniform(1.2, 4.5), 2)
        vy = round(rng.choice([-1, 1]) * rng.uniform(1.2, 4.5), 2)
        vz = round(rng.choice([-1, 1]) * rng.uniform(1.2, 4.5), 2)
        norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        px = round(ax + dist * vx / norm, 2)
        py = round(ay + dist * vy / norm, 2)
        pz = round(az + dist * vz / norm, 2)
        expected_points.append({"x": px, "y": py, "z": pz, "type": ligand_type})
        r_idx = 45 + k * 33 + rng.randint(1, 18)
        residues.append(
            {
                "residue": f"A:{res_name}{r_idx}",
                "site_region": "orthosteric_core",
                "pocket_role": res_role,
                "conserved_ligand_contact": ligand_type,
                "anchor_xyz": [ax, ay, az],
                "direction_vec": [vx, vy, vz],
                "ideal_contact_dist_A": dist,
            }
        )

    # 36 distractors (total 40 rows > 25-row KB cap, forcing targeted query_knowledge_base filtering!)
    distractor_regions = ["rim"] * 18 + ["solvent_exposed"] * 10 + ["allosteric_cryptic"] * 8
    aa_choices = ["ALA", "GLY", "SER", "VAL", "THR", "PRO", "ASN", "GLN", "MET", "ILE"]
    for d, reg in enumerate(distractor_regions):
        is_allo = reg == "allosteric_cryptic"
        residues.append(
            {
                "residue": f"A:{rng.choice(aa_choices)}{200 + d * 7}",
                "site_region": reg,
                "pocket_role": "Acceptor" if is_allo else "NonConserved",
                "conserved_ligand_contact": rng.choice(["Donor", "Acceptor", "Hydrophobic"]) if is_allo else "None",
                "anchor_xyz": [round(cx + rng.uniform(-11, 11), 2), round(cy + rng.uniform(-11, 11), 2), round(cz + rng.uniform(-11, 11), 2)],
                "direction_vec": [round(rng.uniform(-3.5, 3.5), 2), round(rng.uniform(-3.5, 3.5), 2), round(rng.uniform(-3.5, 3.5), 2)],
                "ideal_contact_dist_A": round(rng.uniform(2.9, 3.8), 2) if is_allo else None,
            }
        )
    rng.shuffle(residues)

    wb = {"kb": {"pocket_residues": residues}}
    prompt = (
        f"You are performing structure-based pharmacophore mapping for our {prog['modality']} {prog['target']} "
        f"program targeting {prog['indication']} (crystal structure {tag}-{idx:04d}, active-site centroid "
        f"({cx}, {cy}, {cz}) A). The `pocket_residues` table holds 40 annotated protein residues spanning the "
        "orthosteric pocket, rim, solvent-exposed loops, and a cryptic allosteric cleft (note that unfiltered "
        "queries are truncated at 25 rows, so filter specifically for `orthosteric_core`). Identify the 4 conserved "
        "orthosteric ligand-contact anchors. Each anchor specifies its 3D coordinate (`anchor_xyz`), an unnormalized "
        "direction vector pointing into the binding cavity (`direction_vec`), and the target contact distance "
        "(`ideal_contact_dist_A`). Project each anchor along its direction vector by the ideal contact distance "
        "to obtain the 4 optimal 3D ligand pharmacophore coordinates (evaluated within 0.75 A tolerance). "
        "Output ONLY 4 plain CSV lines `x,y,z,type` with no header (valid types: Donor, Acceptor, Aromatic, "
        "Hydrophobic, Cation, Anion)."
    )
    return {
        "id": f"v3_pocket3d_{tag.lower()}_{idx:05d}",
        "task_family": "pocket_pharmacophore_3d",
        "axis": "pocket_pharmacophore_3d",
        "prompt": prompt,
        "answer": json.dumps(expected_points),
        "answer_type": "",
        "answer_format": "",
        "grading_mode": "interaction_points_3d",
        "distance_tol": 0.75,
        "workbench": json.dumps(wb),
        "oracle_spec": {"pocket_center": [cx, cy, cz], "expected_points": expected_points},
    }


def _build_protein_epistasis_design(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """16 double-mutant biologics across 2 large KB tables (>25 rows each: 28 single_mutants + 45 epistasis_pairs)
    plus thermal stability assay Tm_C (strict budget = 7 calls for 16 variants)."""
    prog = _pick_program(rng)
    fmt_id, fmt_hint = _pick_format(rng)

    positions = sorted(rng.sample(range(35, 310), 28))
    wt_aa = ["A", "L", "V", "F", "Y", "D", "K", "S", "T", "E", "N", "Q", "I", "R"]
    mut_aa = ["G", "I", "W", "E", "R", "T", "N", "H", "V", "L", "A", "S", "Y", "F"]

    all_singles: list[dict[str, Any]] = []
    for p in positions:
        w = rng.choice(wt_aa)
        m_choices = [aa for aa in mut_aa if aa != w]
        m = rng.choice(m_choices)
        all_singles.append(
            {
                "mutation": f"{w}{p}{m}",
                "ddg_bind_kcal": round(rng.uniform(-1.25, -0.55), 2),
                "ddg_fold_kcal": round(rng.uniform(-0.65, 0.35), 2),
                "expression_rel": round(rng.uniform(0.84, 1.12), 2),
            }
        )
    active_singles = all_singles[:8]
    bg_singles = all_singles[8:]
    s_map = {s["mutation"]: s for s in all_singles}

    all_active_pairs = [(active_singles[i]["mutation"], active_singles[j]["mutation"]) for i in range(8) for j in range(i + 1, 8)]
    chosen_pairs = rng.sample(all_active_pairs, 16)
    roles = (
        ["winner", "surv_cool", "surv_tm_fail1", "surv_tm_fail2", "surv_weaker"]
        + ["fail_epi_bind"] * 4
        + ["fail_epi_fold"] * 4
        + ["fail_expr"] * 3
    )
    rng.shuffle(roles)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    epistasis_pairs: list[dict[str, Any]] = []
    winner_id = ""
    eval_bind: dict[str, float] = {}

    for i, ((ma, mb), role) in enumerate(zip(chosen_pairs, roles, strict=True)):
        vid = f"DM_{i + 1:02d}"
        sa, sb = s_map[ma], s_map[mb]
        add_bind = sa["ddg_bind_kcal"] + sb["ddg_bind_kcal"]
        add_fold = sa["ddg_fold_kcal"] + sb["ddg_fold_kcal"]
        expr = round(sa["expression_rel"] * sb["expression_rel"], 3)

        if role == "fail_expr":
            expr_factor = round(min(0.68 / max(expr, 0.01), 0.72), 2)
            epi_bind = round(min(-2.8 - add_bind, -0.4), 2)
            epi_fold = round(min(-0.5 - add_fold, -0.2), 2)
            tm_c = 70.5
        elif role == "fail_epi_bind":
            epi_bind = round(max(0.45, -1.45 - add_bind), 2)
            epi_fold = round(min(-0.3 - add_fold, 0.0), 2)
            expr_factor = 1.0
            tm_c = 69.0
        elif role == "fail_epi_fold":
            epi_bind = round(min(-2.7 - add_bind, -0.4), 2)
            epi_fold = round(max(0.65, 0.75 - add_fold), 2)
            expr_factor = 1.0
            tm_c = 71.0
        else:
            expr_factor = 1.0 if expr >= 0.78 else round(0.85 / expr, 2)
            epi_fold = round(min(0.0, -0.25 - add_fold), 2)
            if role == "winner":
                winner_id = vid
                epi_bind = round(-2.65 - add_bind - rng.uniform(0.18, 0.45), 2)
                tm_c = round(rng.uniform(64.5, 69.5), 1)
            elif role == "surv_weaker":
                epi_bind = round(-2.10 - add_bind - rng.uniform(0.0, 0.18), 2)
                tm_c = round(rng.uniform(65.0, 71.0), 1)
            elif role == "surv_cool":
                epi_bind = round(-2.30 - add_bind - rng.uniform(0.0, 0.14), 2)
                tm_c = round(rng.uniform(63.0, 67.0), 1)
            else:
                epi_bind = round(-3.35 - add_bind - rng.uniform(0.1, 0.3), 2)
                tm_c = round(rng.uniform(54.0, 60.2), 1)
            eval_bind[vid] = round(add_bind + epi_bind, 3)

        epistasis_pairs.append(
            {
                "mut_a": ma,
                "mut_b": mb,
                "ddg_bind_epistasis": epi_bind,
                "ddg_fold_epistasis": epi_fold,
                "expression_factor": expr_factor,
            }
        )
        molecules[vid] = {"mut_a": ma, "mut_b": mb}
        assays[vid] = {"Tm_C": tm_c}

    # Add 29 background epistasis pairs among unused singles -> 45 total rows (> 25-row KB cap!)
    bg_pairs = [(bg_singles[i]["mutation"], bg_singles[j]["mutation"]) for i in range(len(bg_singles)) for j in range(i + 1, len(bg_singles))]
    for ma, mb in rng.sample(bg_pairs, 29):
        epistasis_pairs.append(
            {
                "mut_a": ma,
                "mut_b": mb,
                "ddg_bind_epistasis": round(rng.uniform(-0.8, 0.8), 2),
                "ddg_fold_epistasis": round(rng.uniform(-0.6, 0.9), 2),
                "expression_factor": round(rng.uniform(0.65, 1.15), 2),
            }
        )

    rng.shuffle(all_singles)
    rng.shuffle(epistasis_pairs)
    wb = {
        "molecules": molecules,
        "assays": assays,
        "assay_budget": 7,
        "kb": {"single_mutants": all_singles, "epistasis_pairs": epistasis_pairs},
    }
    prompt = (
        f"You are engineering an affinity-matured protein binder against {prog['target']} for {prog['indication']} "
        f"(construct panel {tag}-{idx:04d}). Sixteen double-mutant candidates (`DM_01` through `DM_16`) are listed "
        "in the workbench, and you have differential scanning fluorimetry (`Tm_C`) budget for at most 7 variants. "
        "Two larger historical characterization tables are available in the knowledge base: `single_mutants` (28 "
        "variants) and `epistasis_pairs` (45 pairwise interaction entries); because unfiltered table queries return "
        "at most 25 rows, query by specific mutation names as needed. For each double mutant (mut_a, mut_b), total "
        "binding free-energy change equals the sum of the two single-mutant `ddg_bind_kcal` values plus the pair's "
        "`ddg_bind_epistasis`; total folding stability change equals the sum of both `ddg_fold_kcal` values plus "
        "`ddg_fold_epistasis`; and total relative expression equals the product of both `expression_rel` values "
        "multiplied by `expression_factor`. Candidate acceptance requires total binding ΔΔG ≤ -1.80 kcal/mol, "
        "total folding ΔΔG ≤ +0.20 kcal/mol, total relative expression ≥ 0.75, and thermal melting point `Tm_C` "
        "≥ 62.0 C. Identify the qualifying double mutant with the strongest target binding (most negative total "
        f"binding ΔΔG). {fmt_hint}"
    )
    return {
        "id": f"v3_epistasis_{tag.lower()}_{idx:05d}",
        "task_family": "protein_epistasis_design",
        "axis": "protein_epistasis_design",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "passing_free_bind": eval_bind},
    }


def _build_pharmacophore_sar_induction(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """2D SAR/pharmacophore hypothesis induction over 100% REAL, UNMODIFIED ChEMBL RDKit descriptors!
    Zero synthetic feature perturbation -> zero SMILES contradictions."""
    prog = _pick_program(rng)
    feature_keys = (
        "mw", "logp", "tpsa", "hbd", "hba", "rot_bonds",
        "aromatic_rings", "has_heterocycle", "has_halogen", "has_amide", "has_sulfonamide",
    )
    rule_specs = [
        ("hbd >= 1 and aromatic_rings >= 2 and (tpsa / mw) <= 0.22", lambda f: f["hbd"] >= 1 and f["aromatic_rings"] >= 2 and (f["tpsa"] / max(f["mw"], 1.0)) <= 0.22),
        ("(has_sulfonamide or has_amide) and hba >= 4 and logp <= 3.8", lambda f: (bool(f["has_sulfonamide"]) or bool(f["has_amide"])) and f["hba"] >= 4 and f["logp"] <= 3.8),
        ("has_halogen and aromatic_rings >= 2 and (logp - 0.5 * hbd) >= 2.0", lambda f: bool(f["has_halogen"]) and f["aromatic_rings"] >= 2 and (f["logp"] - 0.5 * f["hbd"]) >= 2.0),
        ("has_heterocycle and not has_sulfonamide and hba >= 4 and mw <= 430", lambda f: bool(f["has_heterocycle"]) and not bool(f["has_sulfonamide"]) and f["hba"] >= 4 and f["mw"] <= 430),
        ("6 <= (hbd + hba) <= 10 and rot_bonds <= 7 and aromatic_rings >= 2", lambda f: 6 <= (f["hbd"] + f["hba"]) <= 10 and f["rot_bonds"] <= 7 and f["aromatic_rings"] >= 2),
        ("has_amide and (has_halogen or has_heterocycle) and 55 <= tpsa <= 115", lambda f: bool(f["has_amide"]) and (bool(f["has_halogen"]) or bool(f["has_heterocycle"])) and 55 <= f["tpsa"] <= 115),
        ("aromatic_rings >= 2 and rot_bonds <= 6 and 1.8 <= logp <= 4.3 and hbd >= 1", lambda f: f["aromatic_rings"] >= 2 and f["rot_bonds"] <= 6 and 1.8 <= f["logp"] <= 4.3 and f["hbd"] >= 1),
        ("has_heterocycle and hbd >= 1 and (mw <= 370 or tpsa <= 80)", lambda f: bool(f["has_heterocycle"]) and f["hbd"] >= 1 and (f["mw"] <= 370 or f["tpsa"] <= 80)),
        ("3 <= hba <= 7 and (mw / max(hba, 1)) <= 90 and not has_halogen", lambda f: 3 <= f["hba"] <= 7 and (f["mw"] / max(f["hba"], 1)) <= 90 and not bool(f["has_halogen"])),
        ("(has_halogen or has_sulfonamide) and 1 <= hbd <= 3 and mw <= 450", lambda f: (bool(f["has_halogen"]) or bool(f["has_sulfonamide"])) and 1 <= f["hbd"] <= 3 and f["mw"] <= 450),
    ]

    # Pick a rule that has enough genuine real positives (>= 18) and negatives (>= 18) in the pool.
    shuffled_rules = list(rule_specs)
    rng.shuffle(shuffled_rules)
    chosen_rule = None
    pos_pool: list[dict[str, Any]] = []
    neg_pool: list[dict[str, Any]] = []
    for rule_desc, rule_fn in shuffled_rules:
        pos = [m for m in pool if bool(rule_fn(m))]
        neg = [m for m in pool if not bool(rule_fn(m))]
        if len(pos) >= 18 and len(neg) >= 18:
            chosen_rule = (rule_desc, rule_fn)
            pos_pool, neg_pool = pos, neg
            break

    # Fallback only for tiny built-in 24-mol seed corpus in offline unit tests (never triggered on ChEMBL!)
    if chosen_rule is None:
        for rule_desc, rule_fn in shuffled_rules:
            pos = [m for m in pool if bool(rule_fn(m))]
            neg = [m for m in pool if not bool(rule_fn(m))]
            if len(pos) >= 4 and len(neg) >= 4:
                chosen_rule = (rule_desc, rule_fn)
                pos_pool, neg_pool = pos, neg
                break
    assert chosen_rule is not None
    rule_desc, _ = chosen_rule

    def _pick_n(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        if len(items) >= n:
            return rng.sample(items, n)
        return [rng.choice(items) for _ in range(n)]

    picked_pos = _pick_n(pos_pool, 18)
    picked_neg = _pick_n(neg_pool, 18)

    def _rec(tag_id: str, m: dict[str, Any], active: bool) -> dict[str, Any]:
        return {
            "id": tag_id,
            "smiles": m["smiles"],
            "active": active,
            "features": {k: m[k] for k in feature_keys},
        }

    train_mols = [_rec(f"TR_A{i}", m, True) for i, m in enumerate(picked_pos[:10])] + [
        _rec(f"TR_I{i}", m, False) for i, m in enumerate(picked_neg[:10])
    ]
    test_mols = [_rec(f"TE_A{i}", m, True) for i, m in enumerate(picked_pos[10:18])] + [
        _rec(f"TE_I{i}", m, False) for i, m in enumerate(picked_neg[10:18])
    ]
    rng.shuffle(train_mols)
    rng.shuffle(test_mols)

    wb = {
        "predicate_train": train_mols,
        "kb": {"train_summary": [{"id": m["id"], "smiles": m["smiles"], "active": m["active"], **m["features"]} for m in train_mols]},
    }
    prompt = (
        f"Our primary biochemical screen for the {prog['modality']} {prog['target']} program ({prog['indication']}, "
        f"batch {tag}-{idx:04d}) has returned 20 labeled active and inactive screening compounds in the "
        "`train_summary` table, each with its SMILES and exact RDKit 2D physicochemical and functional-group "
        "descriptors (`mw`, `logp`, `tpsa`, `hbd`, `hba`, `rot_bonds`, `aromatic_rings`, `has_heterocycle`, "
        "`has_halogen`, `has_amide`, `has_sulfonamide`). Induce a clean, generalizable 2D pharmacophore rule "
        "explaining activity (rules may combine functional-group alternatives, exclusions, or physicochemical "
        "ratios such as `tpsa / mw`, `logp - 0.5 * hbd`, or `hbd + hba`). Test candidate Python predicates "
        "`def is_active(mol): ...` against the 20 training compounds using `eval_predicate` without memorizing "
        "individual rows, then output your final generalizable `def is_active(mol):` function inside a "
        "```python ... ``` code block (evaluated by F1 on 16 unseen compounds from the next synthesis wave)."
    )
    return {
        "id": f"v3_sar2d_{tag.lower()}_{idx:05d}",
        "task_family": "pharmacophore_sar_induction",
        "axis": "pharmacophore_sar_induction",
        "prompt": prompt,
        "answer": json.dumps(test_mols),
        "answer_type": "",
        "answer_format": "",
        "grading_mode": "predicate_f1",
        "workbench": json.dumps(wb),
        "oracle_spec": {"rule_desc": rule_desc, "n_train": len(train_mols), "n_test": len(test_mols)},
    }


def _build_lead_optimization_blind(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """Restores v1 SMDD Type 4's 84.7% Goldilocks mechanic with 100% REAL unmodified ChEMBL molecules:
    8 drug-like analogs x 5 experimental assays (40 cells), binding budget = 19 calls, NO free structural
    elimination and NO hinted triage order! Randomizes which assay eliminates the most analogs."""
    prog = _pick_program(rng)
    fmt_id, fmt_hint = _pick_format(rng)

    # Pick 9 genuinely drug-like real ChEMBL molecules (1 ref + 8 analogs) with unmodified RDKit descriptors!
    drug_like = [m for m in pool if float(m["mw"]) < 560.0 and float(m["tpsa"]) < 130.0 and not bool(m.get("has_structural_alert"))]
    if len(drug_like) < 9:
        drug_like = list(pool)
    cands = rng.sample(drug_like, 9) if len(drug_like) >= 9 else [rng.choice(drug_like) for _ in range(9)]

    base_cyp = round(rng.uniform(0.64, 0.80), 2)
    base_aff = round(rng.uniform(-1.15, -0.65), 2)
    base_herg = round(rng.uniform(0.24, 0.44), 2)

    molecules: dict[str, Any] = {
        "REF_LEAD": {
            "smiles": cands[0]["smiles"],
            "mw": cands[0]["mw"],
            "logp": cands[0]["logp"],
            "tpsa": cands[0]["tpsa"],
            "hbd": cands[0]["hbd"],
            "hba": cands[0]["hba"],
            "rot_bonds": cands[0]["rot_bonds"],
        }
    }
    assays: dict[str, dict[str, Any]] = {
        "REF_LEAD": {
            "cyp3a4": base_cyp,
            "binding_affinity": base_aff,
            "herg": base_herg,
            "shape_tanimoto": 1.0,
            "binding_prob": 0.88,
        }
    }

    # Randomize which assay eliminates 4 analogs vs 1 vs 1 vs 1 across rows so the model cannot memorize a fixed order!
    # Optimal funnel cost: 8 (top killer) + 4 + 3 + 2 + 1 = 18 calls <= budget 19 (vs 40 total cells!).
    assay_keys = ["cyp3a4", "binding_affinity", "herg", "shape_tanimoto", "binding_prob"]
    kill_order = list(assay_keys)
    rng.shuffle(kill_order)
    # Roles: 4 fail kill_order[0], 1 fails kill_order[1], 1 fails kill_order[2], 1 fails kill_order[3], 1 winner!
    roles = ["winner"] + [f"fail_{kill_order[0]}"] * 4 + [f"fail_{kill_order[1]}", f"fail_{kill_order[2]}", f"fail_{kill_order[3]}"]
    rng.shuffle(roles)

    winner_id = ""
    for i, (m, role) in enumerate(zip(cands[1:], roles, strict=True)):
        mid = f"OPT_{i + 1:02d}"
        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": m["mw"],
            "logp": m["logp"],
            "tpsa": m["tpsa"],
            "hbd": m["hbd"],
            "hba": m["hba"],
            "rot_bonds": m["rot_bonds"],
        }
        # Start with passing values on all 5 assays
        rec = {
            "cyp3a4": round(base_cyp - rng.uniform(0.15, 0.28), 2),
            "binding_affinity": round(base_aff + rng.uniform(-0.15, 0.14), 2),
            "herg": round(base_herg + rng.uniform(-0.06, 0.05), 2),
            "shape_tanimoto": round(rng.uniform(0.74, 0.89), 2),
            "binding_prob": round(rng.uniform(0.76, 0.92), 2),
        }
        if role == "winner":
            winner_id = mid
        elif role == "fail_cyp3a4":
            rec["cyp3a4"] = round(base_cyp - rng.uniform(0.01, 0.06), 2)
        elif role == "fail_binding_affinity":
            rec["binding_affinity"] = round(base_aff + rng.uniform(0.45, 0.78), 2)
        elif role == "fail_herg":
            rec["herg"] = round(base_herg + rng.uniform(0.18, 0.34), 2)
        elif role == "fail_shape_tanimoto":
            rec["shape_tanimoto"] = round(rng.uniform(0.45, 0.63), 2)
        elif role == "fail_binding_prob":
            rec["binding_prob"] = round(rng.uniform(0.38, 0.62), 2)
        assays[mid] = rec

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 19}
    prompt = (
        f"You are leading multi-objective lead optimization for our {prog['modality']} {prog['target']} series "
        f"({prog['indication']}, cycle {tag}-{idx:04d}). Our reference lead (`REF_LEAD`) exhibits `binding_affinity` "
        f"= {base_aff} kcal/mol and `herg` = {base_herg}, but suffers from excessive CYP3A4 inhibition (`cyp3a4` = "
        f"{base_cyp}). Eight newly synthesized analogs (`OPT_01` through `OPT_08`) already satisfy our oral "
        "physicochemical drug-likeness envelope, and the project has experimental capacity for at most 19 assay "
        "measurements across the 5-assay panel (`cyp3a4`, `binding_affinity`, `herg`, `shape_tanimoto`, "
        "`binding_prob` — 40 measurements total). Identify the single qualifying analog that:\n"
        "  - reduces `cyp3a4` by at least 0.10 below `REF_LEAD`,\n"
        "  - retains `binding_affinity` within +0.30 kcal/mol of `REF_LEAD` (more negative is stronger),\n"
        "  - keeps `herg` within +0.10 of `REF_LEAD`,\n"
        "  - maintains 3D `shape_tanimoto` ≥ 0.70, and\n"
        "  - achieves `binding_prob` > 0.70.\n"
        "Because 19 measurements cannot cover all 40 analog-assay pairs, allocate your assay budget adaptively to "
        f"eliminate non-qualifying analogs early. Return the single qualifying analog ID. {fmt_hint}"
    )
    return {
        "id": f"v3_leadopt_{tag.lower()}_{idx:05d}",
        "task_family": "lead_optimization_blind",
        "axis": "lead_optimization_blind",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "kill_order": kill_order, "baseline": assays["REF_LEAD"]},
    }


def _build_smiles_admet_efficiency(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """SMILES-native chemistry + binding assay budget + domain definitions (NO spoon-fed LE/LLE formulas!).
    inspect_molecule exposes ONLY {'smiles', 'heavy_atoms'} (100% real unmodified ChEMBL molecules) — NO boolean
    functional-group cheat-sheet! Model must read SMILES to prune 9 of 14 compounds before spending 10 assay calls."""
    prog = _pick_program(rng)
    fmt_id, fmt_hint = _pick_format(rng)

    # Three crisp, unambiguous SMILES functional-group screens (100% RDKit-verified on real ChEMBL SMILES!)
    screens = [
        (
            "non_halogenated_amide",
            "contain an amide linkage and contain NO halogen atoms (F, Cl, Br, or I)",
            lambda m: bool(m["has_amide"]) and not bool(m["has_halogen"]),
        ),
        (
            "halogenated_non_sulfonamide",
            "contain at least one halogen atom (F, Cl, Br, or I) and contain NO sulfonamide group",
            lambda m: bool(m["has_halogen"]) and not bool(m["has_sulfonamide"]),
        ),
        (
            "non_acid_amide_or_sulfonamide",
            "contain either a sulfonamide or an amide group and contain NO carboxylic acid",
            lambda m: (bool(m["has_sulfonamide"]) or bool(m["has_amide"])) and not bool(m["has_carboxylic_acid"]),
        ),
    ]
    clean_pool = [m for m in pool if _is_unambiguous_fg(m["smiles"])]
    if len(clean_pool) < 14:
        clean_pool = list(pool)

    # Pick a screen with enough true positives (>=5) and true negatives (>=9) in clean_pool
    rng.shuffle(screens)
    screen_name, screen_text, screen_fn = screens[0]
    for s_name, s_text, s_fn in screens:
        if sum(1 for m in clean_pool if s_fn(m)) >= 5 and sum(1 for m in clean_pool if not s_fn(m)) >= 9:
            screen_name, screen_text, screen_fn = s_name, s_text, s_fn
            break

    pos_pool = [m for m in clean_pool if screen_fn(m) and 14 <= int(m["heavy_atoms"]) <= 34]
    if len(pos_pool) < 5:
        pos_pool = [m for m in clean_pool if screen_fn(m) and int(m["heavy_atoms"]) >= 8]
    neg_pool = [m for m in clean_pool if not screen_fn(m) and int(m["heavy_atoms"]) >= 10]
    if len(neg_pool) < 9:
        neg_pool = [m for m in clean_pool if not screen_fn(m)]

    picked_pos = rng.sample(pos_pool, 5) if len(pos_pool) >= 5 else [rng.choice(pos_pool) for _ in range(5)]
    picked_neg = rng.sample(neg_pool, 9) if len(neg_pool) >= 9 else [rng.choice(neg_pool) for _ in range(9)]

    pos_roles = ["winner", "runner", "fail_lle", "fail_le1", "fail_le2"]
    rng.shuffle(pos_roles)
    entries = [(m, role) for m, role in zip(picked_pos, pos_roles, strict=True)] + [(m, "fail_smiles") for m in picked_neg]
    rng.shuffle(entries)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    surv_scores: dict[str, float] = {}

    for i, (m, role) in enumerate(entries):
        mid = f"CMPD_{i + 1:02d}"
        heavy = int(m["heavy_atoms"])
        # Expose ONLY raw SMILES + heavy_atoms (exact RDKit value) — NO pre-computed functional-group booleans!
        molecules[mid] = {"smiles": m["smiles"], "heavy_atoms": heavy}

        if role == "fail_smiles":
            # Tempting assay numbers so skipping SMILES inspection picks a wrong compound!
            pic = round(max(8.5, 0.39 * heavy / 1.37), 2)
            assays[mid] = {"pIC50": pic, "logD": round(pic - 5.9, 2), "cl_int": 6.0}
        elif role.startswith("fail_le"):
            # Guaranteed LE = 1.37 * pIC50 / heavy < 0.28 for any heavy_atoms count
            pic = round(0.265 * heavy / 1.37, 2)
            assays[mid] = {"pIC50": pic, "logD": round(pic - 4.8, 2), "cl_int": 10.0}
        elif role == "fail_lle":
            # Passes LE >= 0.32, fails LLE = pIC50 - logD < 4.20
            pic = round(max(7.2, 0.34 * heavy / 1.37), 2)
            logd = round(pic - rng.uniform(3.2, 3.85), 2)
            assays[mid] = {"pIC50": pic, "logD": logd, "cl_int": 9.0}
        elif role == "runner":
            pic = round(max(7.4, 0.34 * heavy / 1.37), 2)
            logd = round(pic - rng.uniform(4.40, 4.75), 2)
            cl = round(rng.uniform(16.0, 23.0), 1)
            assays[mid] = {"pIC50": pic, "logD": logd, "cl_int": cl}
            surv_scores[mid] = (pic - logd) - 0.05 * cl
        else:
            winner_id = mid
            pic = round(max(7.9, 0.37 * heavy / 1.37), 2)
            logd = round(pic - rng.uniform(5.25, 5.75), 2)
            cl = round(rng.uniform(6.0, 11.5), 1)
            assays[mid] = {"pIC50": pic, "logD": logd, "cl_int": cl}
            surv_scores[mid] = (pic - logd) - 0.05 * cl

    # 5 SMILES survivors -> pIC50 (5 calls, 3 pass LE>=0.30) -> logD (3 calls, 2 pass LLE>=4.20) -> cl_int (2 calls) = 10 == budget!
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 10}
    prompt = (
        f"You are triaging 14 candidate compounds (`CMPD_01` through `CMPD_14`) for our {prog['modality']} "
        f"{prog['target']} hit-to-lead program ({prog['indication']}, lot {tag}-{idx:04d}). The workbench provides "
        "each candidate's SMILES structure and heavy-atom count via `inspect_molecule`, and you have experimental "
        "budget for at most 10 assay measurements across `pIC50`, `logD`, and human microsomal intrinsic clearance "
        "`cl_int` (42 cells total). Because of our synthetic tractability and reactive-metabolite policy, ONLY "
        f"compounds whose chemical structure satisfies this SMILES criterion are eligible: they must {screen_text}. "
        "Inspect the SMILES structures directly to eliminate ineligible compounds before spending your 10-call assay "
        "budget. Among structurally eligible candidates, required potency and ADME thresholds are standard medicinal-"
        "chemistry Ligand Efficiency (LE) ≥ 0.30 kcal/mol per heavy atom, Lipophilic Ligand Efficiency (LLE) ≥ 4.20, "
        "and `cl_int` ≤ 25.0 mL/min/kg. Return the qualifying compound ID maximizing clearance-adjusted lipophilic "
        f"efficiency (LLE - 0.05 * cl_int). {fmt_hint}"
    )
    return {
        "id": f"v3_smiles_admet_{tag.lower()}_{idx:05d}",
        "task_family": "smiles_admet_efficiency",
        "axis": "smiles_admet_efficiency",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {
            "winner": winner_id,
            "screen": screen_name,
            "survivor_scores": {k: round(v, 4) for k, v in surv_scores.items()},
        },
    }


_V3_BUILDERS = {
    "pocket_pharmacophore_3d": _build_pocket_pharmacophore_3d,
    "protein_epistasis_design": _build_protein_epistasis_design,
    "pharmacophore_sar_induction": _build_pharmacophore_sar_induction,
    "lead_optimization_blind": _build_lead_optimization_blind,
    "smiles_admet_efficiency": _build_smiles_admet_efficiency,
}


def generate_v3_tasks(
    pool: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
    families: tuple[str, ...] = V3_TASK_FAMILIES,
    split_tag: str = "TR",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(count):
        family = families[i % len(families)]
        rows.append(_V3_BUILDERS[family](rng, pool, i, split_tag))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Authentic Hard v3 5-family drug-discovery oracle tasks.")
    parser.add_argument("--molecules", type=Path, required=True, help="Local ChEMBL SMILES JSONL/CSV.")
    parser.add_argument("--exclude-litmus", type=Path, default=None, help="Litmus val SMILES JSONL to exclude.")
    parser.add_argument("--split", choices=("train", "eval", "fresh"), default="train")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=30261)
    parser.add_argument("--scaffold-seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pool = load_molecule_pool(args.molecules, require_rdkit=True)
    excl_ik, excl_scaf = set(), set()
    if args.exclude_litmus is not None:
        for row in load_jsonl(args.exclude_litmus):
            ident = molecule_identity(row.get("smiles") or "", require_rdkit=True)
            if ident is not None:
                excl_ik.add(ident.inchikey_14)
                excl_scaf.add(ident.murcko_scaffold)

    splits = partition_by_scaffold(
        pool,
        excluded_inchikeys=excl_ik,
        excluded_scaffolds=excl_scaf,
        seed=args.scaffold_seed,
        require_rdkit=True,
    )
    tag_map = {"train": "TR", "eval": "EV", "fresh": "FR"}
    rows = generate_v3_tasks(splits[args.split], count=args.count, seed=args.seed, split_tag=tag_map[args.split])
    save_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} Hard v3 {args.split} tasks across {len(V3_TASK_FAMILIES)} families to {args.out}")


if __name__ == "__main__":
    main()
