#!/usr/bin/env python
"""Authentic Hard v3 oracle task generators (5 proven high-headroom medicinal-chemistry & drug-discovery families)
with full per-episode parametric & structural randomization:
- Zero SMILES/descriptor contradictions (100% unmodified RDKit descriptors from real ChEMBL molecules).
- Randomized site counts (3-5), 3D geometry modes (vector projection vs weighted centroid), region names,
  epistasis thresholds & ranking objectives (binding vs Tm), 15 SAR rules, randomized lead-opt primary
  liabilities (cyp3a4 / herg / cl_int) & analog counts (8-9), and 7 unambiguous SMILES functional-group screens
  with randomized LE/LLE/cl_int cutoffs & ranking objectives.
- >25-row KB tables (28-45 rows) forcing targeted filtering past Halo's 25-row return cap.
- Designed to pair with guarded Nebius ``gpt-oss-120b`` persona rewriting + ``reflection/beam`` verification."""

from __future__ import annotations

import argparse
import functools
import itertools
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

    _AMBIGUOUS_FG_SMARTS = (
        Chem.MolFromSmarts("[#7]C(=O)[#7]"),  # urea
        Chem.MolFromSmarts("[#8]C(=O)[#7]"),  # carbamate
        Chem.MolFromSmarts("[#7]S(=O)(=O)[#7]"),  # sulfamide
    )
    _NITRILE_SMARTS = Chem.MolFromSmarts("[CX2]#[NX1]")
else:
    _AMBIGUOUS_FG_SMARTS = ()
    _NITRILE_SMARTS = None


@functools.cache
def _is_unambiguous_fg(smiles: str) -> bool:
    """Exclude ureas, carbamates, and sulfamides so amide/sulfonamide SMILES screening has zero edge-case ambiguity."""
    if not HAS_RDKIT:
        return True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return not any(mol.HasSubstructMatch(pat) for pat in _AMBIGUOUS_FG_SMARTS)


@functools.cache
def _has_nitrile(smiles: str) -> bool:
    if not HAS_RDKIT or _NITRILE_SMARTS is None:
        return "C#N" in smiles or "N#C" in smiles
    mol = Chem.MolFromSmiles(smiles)
    return bool(mol is not None and mol.HasSubstructMatch(_NITRILE_SMARTS))


V3_TASK_FAMILIES: tuple[str, ...] = (
    "pocket_pharmacophore_3d",
    "protein_epistasis_design",
    "pharmacophore_sar_induction",
    "lead_optimization_blind",
    "smiles_admet_efficiency",
)

_PROGRAMS: tuple[dict[str, str], ...] = (
    {"target": "LRRK2 kinase", "indication": "Parkinson's disease", "modality": "oral CNS-penetrant"},
    {
        "target": "TYK2 JH2 pseudokinase",
        "indication": "moderate-to-severe plaque psoriasis",
        "modality": "once-daily oral",
    },
    {"target": "BTK", "indication": "relapsed B-cell lymphoma", "modality": "reversible oral"},
    {"target": "IRAK4", "indication": "autoimmune rheumatoid arthritis", "modality": "oral small-molecule"},
    {"target": "KRAS-G12D", "indication": "pancreatic ductal adenocarcinoma", "modality": "non-covalent"},
    {"target": "BACE1", "indication": "early Alzheimer's disease", "modality": "brain-penetrant oral"},
    {"target": "MALT1 paracaspase", "indication": "activated B-cell DLBCL", "modality": "allosteric oral"},
    {
        "target": "NLRP3 inflammasome",
        "indication": "cryopyrin-associated autoinflammatory disease",
        "modality": "oral CNS-active",
    },
    {"target": "PRMT5-MTA complex", "indication": "MTAP-deleted solid tumors", "modality": "MTA-cooperative oral"},
    {"target": "WEE1 kinase", "indication": "high-grade serous ovarian cancer", "modality": "selective oral"},
    {"target": "RIPK1 kinase", "indication": "ulcerative colitis", "modality": "peripherally restricted oral"},
    {
        "target": "KAT6A acetyltransferase",
        "indication": "ER+/HER2- metastatic breast cancer",
        "modality": "oral small-molecule",
    },
    {"target": "USP1 deubiquitinase", "indication": "BRCA-mutant breast cancer", "modality": "oral small-molecule"},
    {"target": "ROCK2 kinase", "indication": "idiopathic pulmonary fibrosis", "modality": "selective oral"},
    {"target": "DGKA kinase", "indication": "checkpoint-refractory solid tumors", "modality": "immuno-oncology oral"},
    {"target": "MAT2A", "indication": "MTAP-null glioblastoma", "modality": "brain-penetrant oral"},
)

_ROTATED_FORMATS: tuple[tuple[str, str], ...] = (
    ("fmt_07", "Wrap your final answer in \\boxed{...}."),
    ("fmt_15", "Wrap your final answer in <final_answer>...</final_answer>."),
    ("fmt_04", "Give your final answer as [Answer: ...]."),
    ("fmt_00", "Wrap your final answer in ((...))."),
)


_POCKET_TOLERANCES_A = (0.40, 0.45, 0.50)
_LINING_ATOM_SPREAD_A = 5.0
_SHORTCUT_MARGIN = 1.5
_MAX_SITE_DRAWS = 500


def _weighted_point(atoms: list[list[float]], weights: tuple[float, ...]) -> list[float]:
    return [round(sum(w * atom[i] for w, atom in zip(weights, atoms, strict=True)), 2) for i in range(3)]


def _centroid_shortcuts(atoms: list[list[float]], weights: tuple[float, ...]) -> list[list[float]]:
    """Points reached by averaging the atoms, taking one atom, or pairing the weights with the wrong atoms."""
    mean = [sum(atom[i] for atom in atoms) / 3 for i in range(3)]
    permuted = [_weighted_point(atoms, p) for p in set(itertools.permutations(weights)) if p != tuple(weights)]
    return [mean, *atoms, *permuted]


def _projection_shortcuts(anchor: list[float], vec: list[float], dist: float) -> list[list[float]]:
    """Points reached by skipping the projection, skipping the normalization, or projecting the wrong way."""
    norm = math.sqrt(sum(c * c for c in vec))
    return [anchor, [anchor[i] + vec[i] for i in range(3)], [anchor[i] - dist * vec[i] / norm for i in range(3)]]


def _clear_of_shortcuts(point: list[float], shortcuts: list[list[float]], tol: float) -> bool:
    return all(math.dist(point, q) > _SHORTCUT_MARGIN * tol for q in shortcuts)


_TM_DECOY_RATE = 0.85


def _epistasis_tm_decoys(
    rng: random.Random,
    totals: dict[str, tuple[float, float, float]],
    cuts: tuple[float, float, float, float],
    tm: dict[str, float],
) -> dict[str, float]:
    """``Tm_C`` for every double mutant that fails a binding, folding or expression gate: drawn between the Tm gate
    and the best qualifier's, except that, at ``_TM_DECOY_RATE``, one failing only the epistatic folding gate tops
    the panel, so the highest ``Tm_C`` is not the answer."""
    bind_cut, fold_cut, expr_cut, tm_cut = cuts
    gated = [v for v, (b, f, e) in totals.items() if not (b <= bind_cut and f <= fold_cut and e >= expr_cut)]
    top = max(tm[v] for v in totals if v not in gated and tm[v] >= tm_cut)
    new = {v: round(rng.uniform(tm_cut + 0.5, max(tm_cut + 0.6, top - 0.3)), 1) for v in gated}
    fold_only = [v for v in gated if totals[v][0] <= bind_cut and totals[v][2] >= expr_cut + 0.02]
    if fold_only and rng.random() < _TM_DECOY_RATE:
        new[rng.choice(fold_only)] = round(top + rng.uniform(0.8, 3.0), 1)
    return new


_POTENT_LLE_FAIL_RATE = 0.75


def _admet_decoy_assays(
    rng: random.Random,
    assays: dict[str, dict[str, float]],
    heavy: dict[str, int],
    roles: dict[str, str],
    cuts: tuple[float, float, float],
) -> None:
    """Rewrites every compound but the winner and runner with no per-role constant: the SMILES-ineligible ones are
    drawn at random except the two smallest, which beat the winner on every ranking objective (they win only if the
    screen is skipped); each efficiency failure gets its own clearance; at ``_POTENT_LLE_FAIL_RATE`` the LLE failure is
    the most potent eligible compound."""
    le_cut, lle_cut, cl_cut = cuts
    win = next(m for m, r in roles.items() if r == "winner")
    w = assays[win]
    w_le, w_lle = 1.37 * w["pIC50"] / heavy[win], w["pIC50"] - w["logD"]
    for k, m in enumerate(sorted((m for m, r in roles.items() if r == "fail_smiles"), key=lambda m: heavy[m])):
        if k < 2:
            pic = math.ceil((max(w_le, le_cut) + rng.uniform(0.01, 0.05)) * heavy[m] / 1.37 * 100) / 100
            lle = max(w_lle, lle_cut) + rng.uniform(0.2, 0.8)
            cl = rng.uniform(4.0, max(4.5, min(w["cl_int"], cl_cut) - 0.5))
            assays[m] = {"pIC50": pic, "logD": round(pic - lle, 2), "cl_int": round(cl, 1)}
        else:
            pic = round(rng.uniform(5.5, 9.5), 2)
            assays[m] = {
                "pIC50": pic,
                "logD": round(rng.uniform(0.2, 4.8), 2),
                "cl_int": round(rng.uniform(4.0, 45.0), 1),
            }
    for m, r in roles.items():
        if r.startswith("fail_le"):
            pic = assays[m]["pIC50"]
            assays[m] = {
                "pIC50": pic,
                "logD": round(pic - (lle_cut + rng.uniform(0.3, 1.2)), 2),
                "cl_int": round(rng.uniform(5.0, cl_cut - 2.0), 1),
            }
    for m, r in roles.items():
        if r == "fail_lle":
            pic = assays[m]["pIC50"]
            if rng.random() < _POTENT_LLE_FAIL_RATE:
                top = max(assays[o]["pIC50"] for o, ro in roles.items() if ro != "fail_smiles" and o != m)
                pic = max(pic, round(top + rng.uniform(0.2, 1.0), 2))
            assays[m] = {
                "pIC50": pic,
                "logD": round(pic - (lle_cut - rng.uniform(0.35, 0.85)), 2),
                "cl_int": round(rng.uniform(5.0, cl_cut - 2.0), 1),
            }


def _pick_program(rng: random.Random) -> dict[str, str]:
    return rng.choice(_PROGRAMS)


def _pick_format(rng: random.Random) -> tuple[str, str]:
    return rng.choice(_ROTATED_FORMATS)


def _build_pocket_pharmacophore_3d(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """Randomized 3/4/5 conserved binding-site contacts inside a 40-row KB table (>25-row cap!).
    Alternates between 3D vector projection and 3-anchor weighted centroid geometry + randomized region names."""
    prog = _pick_program(rng)
    cx, cy, cz = round(rng.uniform(-25, 45), 2), round(rng.uniform(-25, 45), 2), round(rng.uniform(-25, 45), 2)
    n_sites = rng.choice([3, 4, 5])
    geo_mode = rng.choice(["vector_projection", "weighted_centroid"])
    target_region = rng.choice(["orthosteric_core", "hinge_cleft", "catalytic_pocket", "selectivity_pocket"])
    tol = rng.choice(_POCKET_TOLERANCES_A)

    triplets = [
        ("Donor", "ASP", "Acceptor", 2.95),
        ("Acceptor", "LYS", "Donor", 3.05),
        ("Aromatic", "PHE", "Aromatic", 3.80),
        ("Hydrophobic", "LEU", "Hydrophobic", 3.95),
        ("Cation", "GLU", "Anion", 3.15),
        ("Anion", "ARG", "Cation", 3.10),
    ]
    chosen = rng.sample(triplets, n_sites)
    expected_points: list[dict[str, Any]] = []
    residues: list[dict[str, Any]] = []
    offsets = [(3.4, -2.1, 1.7), (-3.1, 2.7, -1.5), (1.2, 3.3, 2.8), (-1.8, -2.9, 2.4), (2.6, 1.4, -3.0)]

    for k, ((ligand_type, res_name, res_role, dist), (dx, dy, dz)) in enumerate(
        zip(chosen, offsets[:n_sites], strict=True)
    ):
        r_idx = 42 + k * 29 + rng.randint(1, 16)
        ax, ay, az = round(cx + dx, 2), round(cy + dy, 2), round(cz + dz, 2)
        if geo_mode == "vector_projection":
            for _ in range(_MAX_SITE_DRAWS):
                vx, vy, vz = (round(rng.choice([-1, 1]) * rng.uniform(1.2, 4.5), 2) for _ in range(3))
                norm = math.sqrt(vx * vx + vy * vy + vz * vz)
                px, py, pz = (round(c + dist * v / norm, 2) for c, v in ((ax, vx), (ay, vy), (az, vz)))
                if _clear_of_shortcuts([px, py, pz], _projection_shortcuts([ax, ay, az], [vx, vy, vz], dist), tol):
                    break
            else:
                raise RuntimeError(
                    "no direction vector keeps the projected point clear of its shortcuts; lower the tolerance"
                )
            expected_points.append({"x": px, "y": py, "z": pz, "type": ligand_type})
            residues.append(
                {
                    "residue": f"A:{res_name}{r_idx}",
                    "site_region": target_region,
                    "pocket_role": res_role,
                    "conserved_ligand_contact": ligand_type,
                    "anchor_xyz": [ax, ay, az],
                    "direction_vec": [vx, vy, vz],
                    "ideal_contact_dist_A": dist,
                }
            )
        else:
            # 3 non-collinear lining atoms with normalized weights (w_a + w_b + w_c = 1.0)
            a_xyz = [ax, ay, az]
            spread = _LINING_ATOM_SPREAD_A
            for _ in range(_MAX_SITE_DRAWS):
                b_xyz = [round(c + rng.uniform(-spread, spread), 2) for c in a_xyz]
                c_xyz = [round(c + rng.uniform(-spread, spread), 2) for c in a_xyz]
                wa, wb_w, wc = rng.choice([(0.5, 0.3, 0.2), (0.4, 0.4, 0.2), (0.6, 0.25, 0.15), (0.45, 0.35, 0.2)])
                px, py, pz = _weighted_point([a_xyz, b_xyz, c_xyz], (wa, wb_w, wc))
                if _clear_of_shortcuts([px, py, pz], _centroid_shortcuts([a_xyz, b_xyz, c_xyz], (wa, wb_w, wc)), tol):
                    break
            else:
                raise RuntimeError(
                    "no lining-atom draw keeps the weighted centroid clear of its shortcuts; widen the atom spread"
                )
            expected_points.append({"x": px, "y": py, "z": pz, "type": ligand_type})
            residues.append(
                {
                    "residue": f"A:{res_name}{r_idx}",
                    "site_region": target_region,
                    "pocket_role": res_role,
                    "conserved_ligand_contact": ligand_type,
                    "atom_a_xyz": a_xyz,
                    "atom_b_xyz": b_xyz,
                    "atom_c_xyz": c_xyz,
                    "weights_abc": [wa, wb_w, wc],
                }
            )

    n_dist = 40 - n_sites
    distractor_regions = (
        ["rim"] * (n_dist // 2)
        + ["solvent_exposed"] * (n_dist // 4)
        + ["allosteric_cryptic"] * (n_dist - n_dist // 2 - n_dist // 4)
    )
    aa_choices = ["ALA", "GLY", "SER", "VAL", "THR", "PRO", "ASN", "GLN", "MET", "ILE"]
    for d, reg in enumerate(distractor_regions):
        is_allo = reg == "allosteric_cryptic"
        base_rec: dict[str, Any] = {
            "residue": f"A:{rng.choice(aa_choices)}{200 + d * 7}",
            "site_region": reg,
            "pocket_role": "Acceptor" if is_allo else "NonConserved",
            "conserved_ligand_contact": rng.choice(["Donor", "Acceptor", "Hydrophobic"]) if is_allo else "None",
        }
        if geo_mode == "vector_projection":
            base_rec.update(
                {
                    "anchor_xyz": [
                        round(cx + rng.uniform(-11, 11), 2),
                        round(cy + rng.uniform(-11, 11), 2),
                        round(cz + rng.uniform(-11, 11), 2),
                    ],
                    "direction_vec": [
                        round(rng.uniform(-3.5, 3.5), 2),
                        round(rng.uniform(-3.5, 3.5), 2),
                        round(rng.uniform(-3.5, 3.5), 2),
                    ],
                    "ideal_contact_dist_A": round(rng.uniform(2.9, 3.8), 2) if is_allo else None,
                }
            )
        else:
            base_rec.update(
                {
                    "atom_a_xyz": [
                        round(cx + rng.uniform(-10, 10), 2),
                        round(cy + rng.uniform(-10, 10), 2),
                        round(cz + rng.uniform(-10, 10), 2),
                    ],
                    "atom_b_xyz": [
                        round(cx + rng.uniform(-10, 10), 2),
                        round(cy + rng.uniform(-10, 10), 2),
                        round(cz + rng.uniform(-10, 10), 2),
                    ],
                    "atom_c_xyz": [
                        round(cx + rng.uniform(-10, 10), 2),
                        round(cy + rng.uniform(-10, 10), 2),
                        round(cz + rng.uniform(-10, 10), 2),
                    ],
                    "weights_abc": [0.5, 0.3, 0.2] if is_allo else None,
                }
            )
        residues.append(base_rec)
    rng.shuffle(residues)

    wb = {"kb": {"pocket_residues": residues}}
    if geo_mode == "vector_projection":
        geo_text = (
            "Each conserved anchor reports its 3D coordinate (`anchor_xyz`), an unnormalized direction vector pointing "
            "into the cavity (`direction_vec`), and the target contact distance (`ideal_contact_dist_A`). Project each "
            "anchor along its direction vector by the ideal contact distance in 3D space."
        )
    else:
        geo_text = (
            "Each conserved contact subpocket reports three flanking lining-atom coordinates (`atom_a_xyz`, "
            "`atom_b_xyz`, `atom_c_xyz`) and their normalized barycentric weights (`weights_abc`). Compute the "
            "weighted 3D centroid of those three atoms for each conserved site."
        )

    prompt = (
        f"You are performing structure-based pharmacophore mapping for our {prog['modality']} {prog['target']} "
        f"program targeting {prog['indication']} (structure {tag}-{idx:04d}, pocket centroid ({cx}, {cy}, {cz}) A). "
        f"The `pocket_residues` table contains 40 residues across the cavity, rim, solvent-exposed loops, and cryptic "
        f"allosteric sites (unfiltered queries truncate at 25 rows, so filter specifically for `{target_region}`). "
        f"Locate the {n_sites} conserved ligand-contact sites in `{target_region}` (excluding rim, solvent-exposed, "
        f"and allosteric distractors). {geo_text} Coordinates are evaluated within {tol} A tolerance. Output ONLY "
        f"{n_sites} plain CSV lines `x,y,z,type` with no header (valid types: Donor, Acceptor, Aromatic, Hydrophobic, "
        "Cation, Anion)."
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
        "distance_tol": tol,
        "workbench": json.dumps(wb),
        "oracle_spec": {
            "geo_mode": geo_mode,
            "target_region": target_region,
            "n_sites": n_sites,
            "tol": tol,
            "expected_points": expected_points,
        },
    }


def _build_protein_epistasis_design(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """16 double-mutant biologics across 2 large KB tables (28 single_mutants + 45 epistasis_pairs > 25-row cap).
    Randomizes all 4 biophysical cutoffs, budget (7-8), AND ranking objective (strongest binding vs highest Tm_C)."""
    prog = _pick_program(rng)
    fmt_id, fmt_hint = _pick_format(rng)

    bind_cut = round(rng.uniform(-2.10, -1.55), 2)
    fold_cut = round(rng.uniform(0.05, 0.35), 2)
    expr_cut = round(rng.uniform(0.70, 0.82), 2)
    tm_cut = round(rng.uniform(59.0, 65.0), 1)
    objective = rng.choice(["min_ddg_bind", "max_tm"])
    budget = rng.choice([7, 8])

    positions = sorted(rng.sample(range(35, 310), 28))
    wt_aa = ["A", "L", "V", "F", "Y", "D", "K", "S", "T", "E", "N", "Q", "I", "R"]
    mut_aa = ["G", "I", "W", "E", "R", "T", "N", "H", "V", "L", "A", "S", "Y", "F"]

    all_singles: list[dict[str, Any]] = []
    for p in positions:
        w = rng.choice(wt_aa)
        m = rng.choice([aa for aa in mut_aa if aa != w])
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

    all_active_pairs = [
        (active_singles[i]["mutation"], active_singles[j]["mutation"]) for i in range(8) for j in range(i + 1, 8)
    ]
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
    totals: dict[str, tuple[float, float, float]] = {}
    winner_id = ""

    for i, ((ma, mb), role) in enumerate(zip(chosen_pairs, roles, strict=True)):
        vid = f"DM_{i + 1:02d}"
        sa, sb = s_map[ma], s_map[mb]
        add_bind = sa["ddg_bind_kcal"] + sb["ddg_bind_kcal"]
        add_fold = sa["ddg_fold_kcal"] + sb["ddg_fold_kcal"]
        expr = round(sa["expression_rel"] * sb["expression_rel"], 3)

        if role == "fail_expr":
            expr_factor = round(min((expr_cut - 0.10) / max(expr, 0.01), 0.70), 2)
            epi_bind = round(min((bind_cut - 1.0) - add_bind, -0.4), 2)
            epi_fold = round(min((fold_cut - 0.5) - add_fold, -0.2), 2)
            tm_c = round(tm_cut + 7.5, 1)
        elif role == "fail_epi_bind":
            epi_bind = round(max(0.45, (bind_cut + 0.35) - add_bind), 2)
            epi_fold = round(min((fold_cut - 0.3) - add_fold, 0.0), 2)
            expr_factor = 1.0
            tm_c = round(tm_cut + 6.0, 1)
        elif role == "fail_epi_fold":
            epi_bind = round(min((bind_cut - 0.9) - add_bind, -0.4), 2)
            epi_fold = round(max(0.65, (fold_cut + 0.55) - add_fold), 2)
            expr_factor = 1.0
            tm_c = round(tm_cut + 8.0, 1)
        else:
            expr_factor = 1.0 if expr >= expr_cut + 0.04 else round((expr_cut + 0.09) / expr, 2)
            epi_fold = round(min(0.0, (fold_cut - 0.35) - add_fold), 2)
            if role == "winner":
                winner_id = vid
                if objective == "min_ddg_bind":
                    epi_bind = round((bind_cut - 0.95) - add_bind - rng.uniform(0.18, 0.45), 2)
                    tm_c = round(tm_cut + rng.uniform(2.5, 6.5), 1)
                else:
                    epi_bind = round((bind_cut - 0.40) - add_bind - rng.uniform(0.05, 0.25), 2)
                    tm_c = round(tm_cut + rng.uniform(8.5, 12.0), 1)
            elif role == "surv_weaker":
                epi_bind = round((bind_cut - 0.30) - add_bind - rng.uniform(0.0, 0.15), 2)
                tm_c = round(tm_cut + rng.uniform(2.0, 5.0), 1)
            elif role == "surv_cool":
                epi_bind = round((bind_cut - 0.50) - add_bind - rng.uniform(0.0, 0.15), 2)
                tm_c = round(tm_cut + rng.uniform(1.0, 4.0), 1)
            else:
                # Best binding/distractor, fails Tm_C < tm_cut!
                epi_bind = round((bind_cut - 1.55) - add_bind - rng.uniform(0.1, 0.3), 2)
                tm_c = round(tm_cut - rng.uniform(1.8, 7.0), 1)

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
        totals[vid] = (add_bind + epi_bind, add_fold + epi_fold, expr * expr_factor)

    tm_now = {v: a["Tm_C"] for v, a in assays.items()}
    for vid, tm_c in _epistasis_tm_decoys(rng, totals, (bind_cut, fold_cut, expr_cut, tm_cut), tm_now).items():
        assays[vid]["Tm_C"] = tm_c

    bg_pairs = [
        (bg_singles[i]["mutation"], bg_singles[j]["mutation"])
        for i in range(len(bg_singles))
        for j in range(i + 1, len(bg_singles))
    ]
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
        "assay_budget": budget,
        "kb": {"single_mutants": all_singles, "epistasis_pairs": epistasis_pairs},
    }
    obj_text = (
        "strongest target binding (most negative total binding ΔΔG)"
        if objective == "min_ddg_bind"
        else "highest thermal stability (largest `Tm_C`)"
    )
    prompt = (
        f"You are engineering an affinity-matured protein binder against {prog['target']} for {prog['indication']} "
        f"(panel {tag}-{idx:04d}). Sixteen double-mutant candidates (`DM_01` through `DM_16`) are listed in the "
        f"workbench, and you have differential scanning fluorimetry (`Tm_C`) budget for at most {budget} variants. "
        "Historical biophysical tables in the knowledge base (`single_mutants` with 28 entries, `epistasis_pairs` "
        "with 45 entries) exceed the 25-row unfiltered query limit, so query by specific mutation IDs as needed. "
        "For each double mutant (mut_a, mut_b), total binding ΔΔG is the sum of both single-mutant `ddg_bind_kcal` "
        "values plus `ddg_bind_epistasis`; total folding ΔΔG is the sum of both `ddg_fold_kcal` values plus "
        "`ddg_fold_epistasis`; and total relative expression is the product of both `expression_rel` values times "
        f"`expression_factor`. Acceptance requires total binding ΔΔG ≤ {bind_cut} kcal/mol, total folding ΔΔG ≤ "
        f"+{fold_cut} kcal/mol, total relative expression ≥ {expr_cut}, and `Tm_C` ≥ {tm_cut} C. Return the "
        f"qualifying double mutant with the {obj_text}. {fmt_hint}"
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
        "oracle_spec": {
            "winner": winner_id,
            "bind_cut": bind_cut,
            "fold_cut": fold_cut,
            "expr_cut": expr_cut,
            "tm_cut": tm_cut,
            "objective": objective,
            "budget": budget,
        },
    }


SAR_FEATURES = (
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
_SAR_THRESHOLD_STEP = {
    "mw": 10.0,
    "logp": 0.1,
    "tpsa": 5.0,
    "hbd": 1.0,
    "hba": 1.0,
    "rot_bonds": 1.0,
    "aromatic_rings": 1.0,
}
_SAR_RULE_DRAWS = 400
_SAR_NEAR_MISSES_PER_CLAUSE = 2


def _clause_holds(clause: tuple[str, str, Any], mol: dict[str, Any]) -> bool:
    key, op, value = clause
    if op == "is":
        return bool(mol[key]) == value
    return float(mol[key]) >= value if op == ">=" else float(mol[key]) <= value


def _clause_text(clause: tuple[str, str, Any]) -> str:
    key, op, value = clause
    if op == "is":
        return key if value else f"not {key}"
    return f"{key} {op} {value:g}"


def _near_misses(clauses: list, negatives: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Inactives failing exactly one clause, by that clause: the molecules that make each clause learnable."""
    out: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(clauses))}
    for m in negatives:
        failed = [i for i, c in enumerate(clauses) if not _clause_holds(c, m)]
        if len(failed) == 1:
            out[failed[0]].append(m)
    return out


def _sample_sar_rule(rng: random.Random, pool: list[dict[str, Any]], need: int) -> list[tuple[str, str, Any]]:
    """2-3 clauses over distinct descriptors, numeric thresholds at random inner quantiles of the pool rounded to a
    readable step; the first draw leaving ``need`` actives and inactives and near misses on every clause wins, else
    the closest."""
    best, best_key = None, None
    for _ in range(_SAR_RULE_DRAWS):
        clauses = []
        for key in rng.sample(SAR_FEATURES, rng.choice([2, 3])):
            if key.startswith("has_"):
                clauses.append((key, "is", rng.random() < 0.6))
                continue
            values = sorted(float(m[key]) for m in pool)
            step = _SAR_THRESHOLD_STEP[key]
            quantile = values[int(rng.uniform(0.25, 0.75) * (len(values) - 1))]
            clauses.append((key, rng.choice([">=", "<="]), round(round(quantile / step) * step, 1)))
        pos = [m for m in pool if all(_clause_holds(c, m) for c in clauses)]
        neg = [m for m in pool if not all(_clause_holds(c, m) for c in clauses)]
        thin = min(len(v) for v in _near_misses(clauses, neg).values())
        key = (max(0, need - len(pos)) + max(0, need - len(neg)), max(0, 2 * _SAR_NEAR_MISSES_PER_CLAUSE - thin))
        if best_key is None or key < best_key:
            best, best_key = clauses, key
        if key == (0, 0):
            break
    return best


def _sar_split(
    rng: random.Random, pool: list[dict[str, Any]], n_train_half: int, n_test_half: int
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """``(rule, train, test)`` with balanced, molecule-disjoint splits; each split's inactives include up to
    ``_SAR_NEAR_MISSES_PER_CLAUSE`` near misses per clause, so every clause is identifiable and tested."""
    pool = list({m["smiles"]: m for m in pool}.values())
    clauses = _sample_sar_rule(rng, pool, n_train_half + n_test_half)
    pos = [m for m in pool if all(_clause_holds(c, m) for c in clauses)]
    neg = [m for m in pool if not all(_clause_holds(c, m) for c in clauses)]
    misses = _near_misses(clauses, neg)
    used: set[str] = set()

    def _take(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        fresh = [m for m in items if m["smiles"] not in used]
        chosen = (
            rng.sample(fresh, n) if len(fresh) >= n else fresh + [rng.choice(items) for _ in range(n - len(fresh))]
        )
        used.update(m["smiles"] for m in chosen)
        return chosen

    def _rec(tag_id: str, m: dict[str, Any], active: bool) -> dict[str, Any]:
        return {"id": tag_id, "smiles": m["smiles"], "active": active, "features": {k: m[k] for k in SAR_FEATURES}}

    splits = []
    for prefix, n in (("TR", n_train_half), ("TE", n_test_half)):
        inactive: list[dict[str, Any]] = []
        for i in misses:
            avail = sum(1 for m in misses[i] if m["smiles"] not in used)
            if avail:
                inactive.extend(_take(misses[i], min(_SAR_NEAR_MISSES_PER_CLAUSE, avail)))
        inactive += _take(neg, n - len(inactive))
        mols = [_rec(f"{prefix}_A{i}", m, True) for i, m in enumerate(_take(pos, n))]
        mols += [_rec(f"{prefix}_I{i}", m, False) for i, m in enumerate(inactive)]
        rng.shuffle(mols)
        splits.append(mols)
    return " and ".join(_clause_text(c) for c in clauses), splits[0], splits[1]


def _build_pharmacophore_sar_induction(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """2D SAR/pharmacophore hypothesis induction over real ChEMBL RDKit descriptors: a rule sampled per task
    (:func:`_sar_split`) and randomized train/test counts (18-22 train, 14-18 test)."""
    prog = _pick_program(rng)
    n_train_half = rng.choice([9, 10, 11])
    n_test_half = rng.choice([7, 8, 9])
    rule_desc, train_mols, test_mols = _sar_split(rng, pool, n_train_half, n_test_half)

    wb = {
        "predicate_train": train_mols,
        "kb": {
            "train_summary": [
                {"id": m["id"], "smiles": m["smiles"], "active": m["active"], **m["features"]} for m in train_mols
            ]
        },
    }
    prompt = (
        f"Our primary biochemical screen for the {prog['modality']} {prog['target']} program ({prog['indication']}, "
        f"batch {tag}-{idx:04d}) returned {len(train_mols)} labeled screening compounds in the `train_summary` table, "
        "each with its SMILES and exact RDKit 2D descriptors (`mw`, `logp`, `tpsa`, `hbd`, `hba`, `rot_bonds`, "
        "`aromatic_rings`, `has_heterocycle`, `has_halogen`, `has_amide`, `has_sulfonamide`). Induce a clean, "
        "generalizable 2D pharmacophore rule explaining activity (rules may involve functional-group alternatives, "
        "exclusions, or derived ratios/differences). Validate candidate Python functions `def is_active(mol): ...` "
        f"on the {len(train_mols)} training compounds via `eval_predicate` without memorizing individual rows, then "
        f"output your final `def is_active(mol):` inside a ```python ... ``` block (scored by F1 on {len(test_mols)} "
        "unseen compounds from the next synthesis wave)."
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
    """Blind multi-objective lead optimization over 100% REAL unmodified ChEMBL molecules.
    Randomizes primary liability (cyp3a4 / herg / cl_int), analog count (8 or 9), cutoffs, and kill order!"""
    prog = _pick_program(rng)
    fmt_id, fmt_hint = _pick_format(rng)

    n_analogs = rng.choice([8, 9])
    primary_liab = rng.choice(["cyp3a4", "herg", "cl_int"])
    budget = 19 if n_analogs == 8 else 21

    drug_like = [
        m
        for m in pool
        if float(m["mw"]) < 560.0 and float(m["tpsa"]) < 130.0 and not bool(m.get("has_structural_alert"))
    ]
    if len(drug_like) < n_analogs + 1:
        drug_like = list(pool)
    cands = (
        rng.sample(drug_like, n_analogs + 1)
        if len(drug_like) >= n_analogs + 1
        else [rng.choice(drug_like) for _ in range(n_analogs + 1)]
    )

    base_cyp = round(rng.uniform(0.62, 0.80) if primary_liab == "cyp3a4" else rng.uniform(0.22, 0.38), 2)
    base_herg = round(rng.uniform(0.62, 0.80) if primary_liab == "herg" else rng.uniform(0.22, 0.40), 2)
    base_cl = round(rng.uniform(42.0, 60.0) if primary_liab == "cl_int" else rng.uniform(14.0, 24.0), 1)
    base_aff = round(rng.uniform(-1.20, -0.65), 2)

    liab_drop = (
        round(rng.uniform(0.10, 0.16), 2) if primary_liab in ("cyp3a4", "herg") else round(rng.uniform(14.0, 20.0), 1)
    )
    aff_tol = round(rng.uniform(0.25, 0.35), 2)
    sec_tol = round(rng.uniform(0.08, 0.12), 2)
    shape_cut = round(rng.uniform(0.68, 0.74), 2)
    bp_cut = round(rng.uniform(0.68, 0.74), 2)

    # Panel has 5 assays: primary_liab + secondary_liab + binding_affinity + shape_tanimoto + binding_prob
    sec_liab = "herg" if primary_liab != "herg" else "cyp3a4"
    assay_keys = [primary_liab, sec_liab, "binding_affinity", "shape_tanimoto", "binding_prob"]
    base_map = {
        "cyp3a4": base_cyp,
        "herg": base_herg,
        "cl_int": base_cl,
        "binding_affinity": base_aff,
        "shape_tanimoto": 1.0,
        "binding_prob": 0.88,
    }

    molecules: dict[str, Any] = {
        "REF_LEAD": {k: cands[0][k] for k in ("smiles", "mw", "logp", "tpsa", "hbd", "hba", "rot_bonds")}
    }
    assays: dict[str, dict[str, Any]] = {"REF_LEAD": {k: base_map[k] for k in assay_keys}}

    kill_order = list(assay_keys)
    rng.shuffle(kill_order)
    # 8 analogs: 4+1+1+1+1=8 -> funnel 8+4+3+2+1=18 <= 19; 9 analogs: 5+1+1+1+1=9 -> funnel 9+4+3+2+1=19 <= 21!
    n_top_kill = n_analogs - 4
    roles = (
        ["winner"]
        + [f"fail_{kill_order[0]}"] * n_top_kill
        + [f"fail_{kill_order[1]}", f"fail_{kill_order[2]}", f"fail_{kill_order[3]}"]
    )
    rng.shuffle(roles)

    winner_id = ""
    for i, (m, role) in enumerate(zip(cands[1:], roles, strict=True)):
        mid = f"OPT_{i + 1:02d}"
        molecules[mid] = {k: m[k] for k in ("smiles", "mw", "logp", "tpsa", "hbd", "hba", "rot_bonds")}
        rec: dict[str, float] = {}
        for k in assay_keys:
            if k == primary_liab:
                rec[k] = round(
                    base_map[k] - liab_drop - (rng.uniform(0.05, 0.14) if k != "cl_int" else rng.uniform(5.0, 12.0)),
                    2 if k != "cl_int" else 1,
                )
            elif k == sec_liab:
                rec[k] = round(base_map[k] + rng.uniform(-0.05, sec_tol - 0.03), 2)
            elif k == "binding_affinity":
                rec[k] = round(base_aff + rng.uniform(-0.14, aff_tol - 0.10), 2)
            elif k == "shape_tanimoto":
                rec[k] = round(rng.uniform(shape_cut + 0.04, 0.90), 2)
            elif k == "binding_prob":
                rec[k] = round(rng.uniform(bp_cut + 0.04, 0.93), 2)

        if role == "winner":
            winner_id = mid
        else:
            fail_k = role.removeprefix("fail_")
            if fail_k == primary_liab:
                rec[fail_k] = round(
                    base_map[fail_k]
                    - (
                        rng.uniform(0.01, liab_drop - 0.04)
                        if fail_k != "cl_int"
                        else rng.uniform(1.0, liab_drop - 5.0)
                    ),
                    2 if fail_k != "cl_int" else 1,
                )
            elif fail_k == sec_liab:
                rec[fail_k] = round(base_map[fail_k] + sec_tol + rng.uniform(0.08, 0.22), 2)
            elif fail_k == "binding_affinity":
                rec[fail_k] = round(base_aff + aff_tol + rng.uniform(0.15, 0.45), 2)
            elif fail_k == "shape_tanimoto":
                rec[fail_k] = round(rng.uniform(0.42, shape_cut - 0.06), 2)
            elif fail_k == "binding_prob":
                rec[fail_k] = round(rng.uniform(0.35, bp_cut - 0.06), 2)
        assays[mid] = rec

    liab_label = {
        "cyp3a4": "CYP3A4 inhibition (`cyp3a4`)",
        "herg": "hERG liability (`herg`)",
        "cl_int": "hepatic intrinsic clearance (`cl_int`)",
    }[primary_liab]
    sec_label = {"cyp3a4": "`cyp3a4`", "herg": "`herg`"}[sec_liab]
    wb = {"molecules": molecules, "assays": assays, "assay_budget": budget}
    prompt = (
        f"You are leading multi-objective lead optimization for our {prog['modality']} {prog['target']} series "
        f"({prog['indication']}, cycle {tag}-{idx:04d}). Our reference lead (`REF_LEAD`) has `binding_affinity` = "
        f"{base_aff} kcal/mol and {sec_label} = {base_map[sec_liab]}, but unacceptable {liab_label} = "
        f"{base_map[primary_liab]}. {n_analogs} synthesized analogs (`OPT_01` through `OPT_{n_analogs:02d}`) all "
        f"meet our physicochemical drug-likeness envelope, and we have experimental budget for at most {budget} "
        f"measurements across the 5-assay panel ({', '.join(f'`{k}`' for k in assay_keys)} — {n_analogs * 5} cells "
        "total). Identify the single qualifying analog that:\n"
        f"  - reduces `{primary_liab}` by at least {liab_drop} below `REF_LEAD`,\n"
        f"  - keeps {sec_label} within +{sec_tol} of `REF_LEAD`,\n"
        f"  - retains `binding_affinity` within +{aff_tol} kcal/mol of `REF_LEAD` (more negative is stronger),\n"
        f"  - maintains 3D `shape_tanimoto` ≥ {shape_cut}, and\n"
        f"  - achieves `binding_prob` > {bp_cut}.\n"
        f"Allocate your {budget}-measurement budget adaptively to prune non-qualifying analogs early. "
        f"Return the single qualifying analog ID. {fmt_hint}"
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
        "oracle_spec": {
            "winner": winner_id,
            "primary_liab": primary_liab,
            "sec_liab": sec_liab,
            "liab_drop": liab_drop,
            "aff_tol": aff_tol,
            "sec_tol": sec_tol,
            "shape_cut": shape_cut,
            "bp_cut": bp_cut,
            "kill_order": kill_order,
            "baseline": assays["REF_LEAD"],
        },
    }


def _build_smiles_admet_efficiency(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "V3"
) -> dict[str, Any]:
    """SMILES-native chemistry + binding 10-call assay budget + domain definitions (NO spoon-fed LE/LLE formulas!).
    7 unambiguous RDKit-verified SMILES screens + randomized LE/LLE/cl_int cutoffs + 3 ranking objectives."""
    prog = _pick_program(rng)
    fmt_id, fmt_hint = _pick_format(rng)

    le_cut = round(rng.uniform(0.28, 0.32), 2)
    lle_cut = round(rng.uniform(3.90, 4.35), 2)
    cl_cut = round(rng.uniform(22.0, 28.0), 1)
    rank_obj = rng.choice(["lle_minus_cl", "max_le", "max_lle"])
    cl_weight = rng.choice([0.04, 0.05, 0.06])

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
        (
            "halogenated_amide",
            "contain both an amide linkage and at least one halogen atom (F, Cl, Br, or I)",
            lambda m: bool(m["has_amide"]) and bool(m["has_halogen"]),
        ),
        (
            "nitrile_non_halogen",
            "contain a nitrile group (-C#N) and contain NO halogen atoms (F, Cl, Br, or I)",
            lambda m: _has_nitrile(m["smiles"]) and not bool(m["has_halogen"]),
        ),
        (
            "halogen_diaromatic_non_acid",
            "contain at least one halogen atom (F, Cl, Br, or I), at least two aromatic rings, and NO carboxylic acid",
            lambda m: bool(m["has_halogen"]) and int(m["aromatic_rings"]) >= 2 and not bool(m["has_carboxylic_acid"]),
        ),
        (
            "heterocycle_non_halogen_non_sulfonamide",
            "contain at least one heterocyclic ring and contain NEITHER halogen atoms NOR a sulfonamide group",
            lambda m: bool(m["has_heterocycle"]) and not bool(m["has_halogen"]) and not bool(m["has_sulfonamide"]),
        ),
    ]
    clean_pool = [m for m in pool if _is_unambiguous_fg(m["smiles"])]
    if len(clean_pool) < 14:
        clean_pool = list(pool)

    rng.shuffle(screens)
    screen_name, screen_text, screen_fn = screens[0]
    for s_name, s_text, s_fn in screens:
        n_pos = sum(1 for m in clean_pool if s_fn(m) and 14 <= int(m["heavy_atoms"]) <= 34)
        n_neg = sum(1 for m in clean_pool if not s_fn(m) and int(m["heavy_atoms"]) >= 10)
        if n_pos >= 5 and n_neg >= 9:
            screen_name, screen_text, screen_fn = s_name, s_text, s_fn
            break
    else:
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
    entries = [(m, role) for m, role in zip(picked_pos, pos_roles, strict=True)] + [
        (m, "fail_smiles") for m in picked_neg
    ]
    rng.shuffle(entries)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    surv_scores: dict[str, float] = {}
    roles: dict[str, str] = {}

    for i, (m, role) in enumerate(entries):
        mid = f"CMPD_{i + 1:02d}"
        heavy = int(m["heavy_atoms"])
        molecules[mid] = {"smiles": m["smiles"], "heavy_atoms": heavy}
        roles[mid] = role

        if role == "fail_smiles":
            pic = round(max(8.5, (le_cut + 0.11) * heavy / 1.37), 2)
            assays[mid] = {"pIC50": pic, "logD": round(pic - (lle_cut + 1.8), 2), "cl_int": 6.0}
        elif role.startswith("fail_le"):
            pic = round((le_cut - 0.035) * heavy / 1.37, 2)
            assays[mid] = {"pIC50": pic, "logD": round(pic - (lle_cut + 0.6), 2), "cl_int": 10.0}
        elif role == "fail_lle":
            pic = round(max(7.2, (le_cut + 0.04) * heavy / 1.37), 2)
            logd = round(pic - (lle_cut - rng.uniform(0.35, 0.85)), 2)
            assays[mid] = {"pIC50": pic, "logD": logd, "cl_int": 9.0}
        elif role == "runner":
            if rank_obj == "max_le":
                pic = round((le_cut + 0.03) * heavy / 1.37, 2)
                logd = round(pic - (lle_cut + rng.uniform(0.25, 0.55)), 2)
                cl = round(rng.uniform(10.0, cl_cut - 4.0), 1)
            else:
                pic = round(max(7.4, (le_cut + 0.04) * heavy / 1.37), 2)
                logd = round(pic - (lle_cut + rng.uniform(0.20, 0.50)), 2)
                cl = round(rng.uniform(cl_cut - 8.0, cl_cut - 2.0), 1)
            assays[mid] = {"pIC50": pic, "logD": logd, "cl_int": cl}
            le_v = 1.37 * pic / heavy
            lle_v = pic - logd
            surv_scores[mid] = (
                le_v if rank_obj == "max_le" else (lle_v if rank_obj == "max_lle" else lle_v - cl_weight * cl)
            )
        else:
            winner_id = mid
            if rank_obj == "max_le":
                pic = round((le_cut + 0.11) * heavy / 1.37, 2)
                logd = round(pic - (lle_cut + rng.uniform(0.30, 0.70)), 2)
                cl = round(rng.uniform(8.0, cl_cut - 5.0), 1)
            else:
                pic = round(max(7.9, (le_cut + 0.08) * heavy / 1.37), 2)
                logd = round(pic - (lle_cut + rng.uniform(1.05, 1.55)), 2)
                cl = round(rng.uniform(5.0, min(11.0, cl_cut - 10.0)), 1)
            assays[mid] = {"pIC50": pic, "logD": logd, "cl_int": cl}
            le_v = 1.37 * pic / heavy
            lle_v = pic - logd
            surv_scores[mid] = (
                le_v if rank_obj == "max_le" else (lle_v if rank_obj == "max_lle" else lle_v - cl_weight * cl)
            )

    heavy_by_id = {mid: mol["heavy_atoms"] for mid, mol in molecules.items()}
    _admet_decoy_assays(rng, assays, heavy_by_id, roles, (le_cut, lle_cut, cl_cut))

    if rank_obj == "max_le":
        obj_phrase = "highest Ligand Efficiency (LE)"
    elif rank_obj == "max_lle":
        obj_phrase = "highest Lipophilic Ligand Efficiency (LLE)"
    else:
        obj_phrase = f"highest clearance-adjusted lipophilic efficiency (LLE - {cl_weight} * cl_int)"

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 10}
    prompt = (
        f"You are triaging 14 candidate compounds (`CMPD_01` through `CMPD_14`) for our {prog['modality']} "
        f"{prog['target']} hit-to-lead program ({prog['indication']}, lot {tag}-{idx:04d}). The workbench provides "
        "each candidate's SMILES structure and heavy-atom count via `inspect_molecule`, and you have experimental "
        "budget for at most 10 assay measurements across `pIC50`, `logD`, and human microsomal intrinsic clearance "
        "`cl_int` (42 cells total). Under our medicinal-chemistry filter policy, ONLY compounds whose SMILES "
        f"structures satisfy this requirement are eligible: they must {screen_text}. Inspect the SMILES directly "
        "to prune ineligible structures before spending your 10 assay calls. Qualifying candidates must meet standard "
        f"Ligand Efficiency (LE) ≥ {le_cut} kcal/mol per heavy atom, Lipophilic Ligand Efficiency (LLE) ≥ {lle_cut}, "
        f"and `cl_int` ≤ {cl_cut} mL/min/kg. Return the qualifying compound ID achieving the {obj_phrase}. {fmt_hint}"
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
            "le_cut": le_cut,
            "lle_cut": lle_cut,
            "cl_cut": cl_cut,
            "rank_obj": rank_obj,
            "cl_weight": cl_weight,
            "survivor_scores": {k: round(v, 4) for k, v in surv_scores.items()},
            "eligible": sorted(mid for mid, role in roles.items() if role != "fail_smiles"),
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
    parser = argparse.ArgumentParser(
        description="Generate randomized Authentic Hard v3 5-family drug-discovery tasks."
    )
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
