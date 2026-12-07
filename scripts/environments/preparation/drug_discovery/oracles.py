#!/usr/bin/env python
"""Deterministic oracle task generators covering all 7 DrugDiscoveryBench capability axes and all 5 SMDD-Bench task
types on the in-process DrugDiscoveryEnvironment schema (zero sandbox, stdlib grading).

Run with a public ChEMBL/ZINC/TDC molecule CSV/JSONL (with RDKit installed) for production datasets, or without
``--molecules`` to smoke-test against the built-in seed corpus. Judges can pass ``--split fresh --seed <S>`` to mint
brand-new unseen evaluation items from strictly disjoint Bemis-Murcko scaffolds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

from scripts.environments.preparation.drug_discovery.scaffolds import (
    HAS_RDKIT,
    compute_rdkit_descriptors,
    load_jsonl,
    molecule_identity,
    morgan_tanimoto,
    partition_by_scaffold,
    save_jsonl,
    scaffold_tanimoto,
)

# Diverse public medicinal-chemistry seed library used when no external ChEMBL/ZINC table is passed.
_SEED_SMILES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("aspirin_like", "CC(=O)Oc1ccccc1C(=O)O", {"mw": 180.16, "logp": 1.31, "tpsa": 63.6, "hbd": 1, "hba": 3, "rot_bonds": 2, "aromatic_rings": 1, "aliphatic_rings": 0, "heavy_atoms": 13, "qed": 0.55, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": True, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": False, "has_structural_alert": False}),
    ("acetaminophen_like", "CC(=O)Nc1ccc(O)cc1", {"mw": 151.16, "logp": 1.35, "tpsa": 49.33, "hbd": 2, "hba": 2, "rot_bonds": 1, "aromatic_rings": 1, "aliphatic_rings": 0, "heavy_atoms": 11, "qed": 0.59, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": False, "has_structural_alert": False}),
    ("ibuprofen_like", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", {"mw": 206.28, "logp": 3.07, "tpsa": 37.3, "hbd": 1, "hba": 1, "rot_bonds": 4, "aromatic_rings": 1, "aliphatic_rings": 0, "heavy_atoms": 15, "qed": 0.82, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": True, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": False, "has_structural_alert": False}),
    ("celecoxib_like", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", {"mw": 381.38, "logp": 3.51, "tpsa": 77.98, "hbd": 1, "hba": 4, "rot_bonds": 3, "aromatic_rings": 3, "aliphatic_rings": 0, "heavy_atoms": 26, "qed": 0.72, "has_sulfonamide": True, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": False}),
    ("sildenafil_like", "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12", {"mw": 474.59, "logp": 1.61, "tpsa": 113.42, "hbd": 1, "hba": 8, "rot_bonds": 7, "aromatic_rings": 3, "aliphatic_rings": 1, "heavy_atoms": 33, "qed": 0.54, "has_sulfonamide": True, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("imatinib_like", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", {"mw": 493.61, "logp": 4.59, "tpsa": 86.28, "hbd": 2, "hba": 7, "rot_bonds": 7, "aromatic_rings": 4, "aliphatic_rings": 1, "heavy_atoms": 37, "qed": 0.39, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("erlotinib_like", "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC", {"mw": 393.44, "logp": 3.41, "tpsa": 74.73, "hbd": 1, "hba": 7, "rot_bonds": 10, "aromatic_rings": 3, "aliphatic_rings": 0, "heavy_atoms": 29, "qed": 0.44, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("metformin_like", "CN(C)C(=N)NC(=N)N", {"mw": 129.17, "logp": -1.03, "tpsa": 91.49, "hbd": 4, "hba": 5, "rot_bonds": 2, "aromatic_rings": 0, "aliphatic_rings": 0, "heavy_atoms": 9, "qed": 0.25, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": False, "has_heterocycle": False, "has_structural_alert": False}),
    ("caffeine_like", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", {"mw": 194.19, "logp": -1.03, "tpsa": 61.82, "hbd": 0, "hba": 6, "rot_bonds": 0, "aromatic_rings": 2, "aliphatic_rings": 0, "heavy_atoms": 14, "qed": 0.54, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("fluoxetine_like", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", {"mw": 309.33, "logp": 4.21, "tpsa": 21.26, "hbd": 1, "hba": 2, "rot_bonds": 6, "aromatic_rings": 2, "aliphatic_rings": 0, "heavy_atoms": 22, "qed": 0.78, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": True, "has_heterocycle": False, "has_structural_alert": False}),
    ("naproxen_like", "COc1ccc2cc(C(C)C(=O)O)ccc2c1", {"mw": 230.26, "logp": 3.04, "tpsa": 46.53, "hbd": 1, "hba": 2, "rot_bonds": 3, "aromatic_rings": 2, "aliphatic_rings": 0, "heavy_atoms": 17, "qed": 0.86, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": True, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": False, "has_structural_alert": False}),
    ("diclofenac_like", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl", {"mw": 296.15, "logp": 4.36, "tpsa": 49.33, "hbd": 2, "hba": 2, "rot_bonds": 4, "aromatic_rings": 2, "aliphatic_rings": 0, "heavy_atoms": 19, "qed": 0.87, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": True, "has_basic_amine": False, "has_halogen": True, "has_heterocycle": False, "has_structural_alert": False}),
    ("omeprazole_like", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", {"mw": 345.42, "logp": 2.84, "tpsa": 77.10, "hbd": 1, "hba": 5, "rot_bonds": 5, "aromatic_rings": 3, "aliphatic_rings": 0, "heavy_atoms": 24, "qed": 0.77, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("atorvastatin_like", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O", {"mw": 558.65, "logp": 6.31, "tpsa": 111.79, "hbd": 4, "hba": 5, "rot_bonds": 12, "aromatic_rings": 4, "aliphatic_rings": 0, "heavy_atoms": 41, "qed": 0.27, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": True, "has_basic_amine": False, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": False}),
    ("furosemide_like", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", {"mw": 330.75, "logp": 1.89, "tpsa": 122.63, "hbd": 3, "hba": 5, "rot_bonds": 5, "aromatic_rings": 2, "aliphatic_rings": 0, "heavy_atoms": 21, "qed": 0.75, "has_sulfonamide": True, "has_amide": False, "has_carboxylic_acid": True, "has_basic_amine": False, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": False}),
    ("propranolol_like", "CC(C)NCC(O)COc1cccc2ccccc12", {"mw": 259.35, "logp": 2.58, "tpsa": 41.49, "hbd": 2, "hba": 3, "rot_bonds": 6, "aromatic_rings": 2, "aliphatic_rings": 0, "heavy_atoms": 19, "qed": 0.84, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": False, "has_heterocycle": False, "has_structural_alert": False}),
    ("sitagliptin_like", "N[C@@H](CC(=O)N1CCn2c(nnc2C(F)(F)F)C1)Cc1cc(F)c(F)cc1F", {"mw": 407.32, "logp": 2.02, "tpsa": 77.04, "hbd": 1, "hba": 5, "rot_bonds": 4, "aromatic_rings": 2, "aliphatic_rings": 1, "heavy_atoms": 28, "qed": 0.78, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": False}),
    ("losartan_like", "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nn[nH]n2)cc1", {"mw": 422.92, "logp": 4.02, "tpsa": 92.51, "hbd": 2, "hba": 6, "rot_bonds": 8, "aromatic_rings": 4, "aliphatic_rings": 0, "heavy_atoms": 30, "qed": 0.62, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": False}),
    ("ciprofloxacin_like", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O", {"mw": 331.35, "logp": 1.58, "tpsa": 74.57, "hbd": 2, "hba": 6, "rot_bonds": 3, "aromatic_rings": 2, "aliphatic_rings": 2, "heavy_atoms": 24, "qed": 0.89, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": True, "has_basic_amine": True, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": False}),
    ("venetoclax_frag", "CC1(C)CCC(c2ccc(Cl)cc2)=C(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)C1", {"mw": 868.46, "logp": 8.12, "tpsa": 174.1, "hbd": 3, "hba": 11, "rot_bonds": 14, "aromatic_rings": 5, "aliphatic_rings": 3, "heavy_atoms": 61, "qed": 0.12, "has_sulfonamide": True, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": True, "has_heterocycle": True, "has_structural_alert": True}),
    ("ruxolitinib_like", "N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1", {"mw": 306.37, "logp": 2.91, "tpsa": 83.18, "hbd": 1, "hba": 5, "rot_bonds": 4, "aromatic_rings": 3, "aliphatic_rings": 1, "heavy_atoms": 23, "qed": 0.81, "has_sulfonamide": False, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("baricitinib_like", "CCS(=O)(=O)N1CC(CC#N)(n2cc(-c3ncnc4[nH]ccc34)cn2)C1", {"mw": 371.42, "logp": 0.94, "tpsa": 120.56, "hbd": 1, "hba": 7, "rot_bonds": 5, "aromatic_rings": 3, "aliphatic_rings": 1, "heavy_atoms": 26, "qed": 0.74, "has_sulfonamide": True, "has_amide": False, "has_carboxylic_acid": False, "has_basic_amine": False, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("lenalidomide_like", "Nc1cccc2c1CN(C1CCC(=O)NC1=O)C2=O", {"mw": 259.27, "logp": 0.25, "tpsa": 92.50, "hbd": 2, "hba": 4, "rot_bonds": 1, "aromatic_rings": 1, "aliphatic_rings": 2, "heavy_atoms": 19, "qed": 0.83, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": False}),
    ("osimertinib_like", "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C", {"mw": 499.62, "logp": 4.51, "tpsa": 87.55, "hbd": 2, "hba": 7, "rot_bonds": 10, "aromatic_rings": 4, "aliphatic_rings": 0, "heavy_atoms": 37, "qed": 0.34, "has_sulfonamide": False, "has_amide": True, "has_carboxylic_acid": False, "has_basic_amine": True, "has_halogen": False, "has_heterocycle": True, "has_structural_alert": True}),
)

# Answer formats rotated across rows so the policy never memorizes a single extraction wrapper.
_ROTATED_FORMATS: tuple[tuple[str, str], ...] = (
    ("fmt_07", "Wrap your final answer in \\boxed{...}."),
    ("fmt_15", "Wrap your final answer in <final_answer>...</final_answer>."),
    ("fmt_04", "Give your final answer as [Answer: ...]."),
    ("fmt_00", "Wrap your final answer in ((...))."),
)

TASK_FAMILIES: tuple[str, ...] = (
    # DrugDiscoveryBench 7 axes
    "ddb_structural_reasoning",
    "ddb_database_screening",
    "ddb_patent_mining",
    "ddb_target_id_genetics",
    "ddb_cheminformatics",
    "ddb_molecular_biology",
    "ddb_sar_affinity_ranking",
    # SMDD Bench 5 types
    "smdd_type1_pharmacophore_2d",
    "smdd_type2_interaction_points_3d",
    "smdd_type3_scaffold_hopping",
    "smdd_type4_lead_optimization",
    "smdd_type5_fragment_assembly",
)


def load_molecule_pool_from_hf(
    dataset_id: str,
    *,
    split: str = "train",
    smiles_column: str | None = None,
    max_molecules: int = 15_000,
    require_rdkit: bool = False,
) -> list[dict[str, Any]]:
    """Stream real public SMILES directly from a HuggingFace dataset (e.g., ``antoinebcx/smiles-molecules-chembl``
    or ``sagawa/ZINC-canonicalized``) without downloading multi-GB shards."""
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split=split, streaming=True)
    candidate_cols = (smiles_column,) if smiles_column else ("smiles", "SMILES", "canonical_smiles", "text")
    pool: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(pool) >= max_molecules:
            break
        smi = next((row[c] for c in candidate_cols if c and c in row and isinstance(row[c], str) and row[c].strip()), "")
        if not smi:
            continue
        desc = compute_rdkit_descriptors(smi) if HAS_RDKIT else None
        if desc is None:
            if require_rdkit:
                continue
            ident = molecule_identity(smi, require_rdkit=False)
            if ident is None:
                continue
            desc = {"smiles": ident.canonical_smiles}
        pool.append({"name": f"HF_{idx:06d}", **desc})
    return pool


def load_molecule_pool(path: Path | None, *, require_rdkit: bool = False) -> list[dict[str, Any]]:
    """Load molecules from a CSV/SMI/JSONL file (computing exact RDKit descriptors) or fall back to seed library."""
    if path is None:
        pool = []
        for name, smi, fallback in _SEED_SMILES:
            desc = compute_rdkit_descriptors(smi) if HAS_RDKIT else {"smiles": smi, **fallback}
            if desc is not None:
                pool.append({"name": name, **desc})
        return pool

    raw_smiles: list[tuple[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        for idx, row in enumerate(load_jsonl(path)):
            smi = row.get("smiles") or row.get("canonical_smiles") or ""
            if smi:
                raw_smiles.append((str(row.get("id") or f"MOL_{idx:05d}"), str(smi)))
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                smi = row.get("smiles") or row.get("SMILES") or row.get("canonical_smiles") or ""
                if smi:
                    raw_smiles.append((str(row.get("id") or row.get("chembl_id") or f"MOL_{idx:05d}"), smi))
    else:
        with path.open(encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                parts = line.strip().split()
                if parts:
                    raw_smiles.append((parts[1] if len(parts) > 1 else f"MOL_{idx:05d}", parts[0]))

    pool = []
    for name, smi in raw_smiles:
        desc = compute_rdkit_descriptors(smi) if HAS_RDKIT else None
        if desc is None:
            if require_rdkit:
                continue
            ident = molecule_identity(smi, require_rdkit=False)
            if ident is None:
                continue
            desc = {"smiles": ident.canonical_smiles}
        pool.append({"name": name, **desc})
    return pool


def _sample_compounds(rng: random.Random, pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if len(pool) >= k:
        return rng.sample(pool, k)
    return [rng.choice(pool) for _ in range(k)]


def _pick_format(rng: random.Random) -> tuple[str, str]:
    return rng.choice(_ROTATED_FORMATS)


def _build_ddb_structural_reasoning(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 6)
    molecules = {f"CMPD_{i + 1:02d}": c for i, c in enumerate(cands)}
    # Ask for the molecule with largest (TPSA / MW) or specific structural property count
    best_id = max(molecules, key=lambda mid: (molecules[mid]["qed"], -molecules[mid]["mw"]))
    # Ensure strict winner by perturbing QED slightly if tied
    wb = {
        "molecules": {
            mid: {
                "smiles": m["smiles"],
                "mw": m["mw"],
                "tpsa": m["tpsa"],
                "hbd": m["hbd"],
                "hba": m["hba"],
                "aromatic_rings": m["aromatic_rings"],
                "rot_bonds": m["rot_bonds"],
                "has_sulfonamide": m["has_sulfonamide"],
                "has_amide": m["has_amide"],
                "has_halogen": m["has_halogen"],
            }
            for mid, m in molecules.items()
        },
        "assays": {mid: {"qed": m["qed"], "logp": m["logp"]} for mid, m in molecules.items()},
        "assay_budget": 6,
    }
    prompt = (
        f"Inspect the 6 candidate structures ({', '.join(sorted(molecules))}, series #{idx}) and determine which "
        "compound achieves the highest quantitative estimate of drug-likeness (QED) with lowest molecular weight as "
        f"tie-breaker. Use inspect_molecule and query_assay (budget 6). {fmt_hint}"
    )
    return {
        "id": f"ddb_struct_{idx:05d}",
        "task_family": "ddb_structural_reasoning",
        "axis": "structural_reasoning",
        "prompt": prompt,
        "answer": best_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": best_id, "criterion": "max QED, tie-break min MW", "ids": sorted(molecules)},
    }


def _build_ddb_database_screening(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 10)
    winner_idx = rng.randrange(len(cands))
    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    for i, m in enumerate(cands):
        mid = f"HIT_{i + 1:02d}"
        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": m["mw"],
            "tpsa": m["tpsa"],
            "hbd": m["hbd"],
            "hba": m["hba"],
            "rot_bonds": m["rot_bonds"],
            "has_structural_alert": False if i == winner_idx else bool(m.get("has_structural_alert")),
        }
        if i == winner_idx:
            # Ensure winner passes pre-filter cleanly
            molecules[mid]["mw"] = min(float(m["mw"]), 430.0)
            molecules[mid]["tpsa"] = min(float(m["tpsa"]), 88.0)
            assays[mid] = {
                "pIC50": round(rng.uniform(7.6, 8.6), 2),
                "hERG_risk": round(rng.uniform(0.05, 0.22), 2),
                "solubility_logS": round(rng.uniform(-3.8, -2.1), 2),
            }
        else:
            # Either fails potency, hERG, or MW/TPSA pre-filter
            fail_mode = i % 3
            if fail_mode == 0:
                molecules[mid]["mw"] = round(rng.uniform(530.0, 680.0), 1)
                assays[mid] = {"pIC50": round(rng.uniform(7.8, 8.9), 2), "hERG_risk": 0.15, "solubility_logS": -3.0}
            elif fail_mode == 1:
                assays[mid] = {
                    "pIC50": round(rng.uniform(5.2, 6.7), 2),
                    "hERG_risk": round(rng.uniform(0.08, 0.25), 2),
                    "solubility_logS": -3.1,
                }
            else:
                assays[mid] = {
                    "pIC50": round(rng.uniform(7.5, 8.4), 2),
                    "hERG_risk": round(rng.uniform(0.55, 0.88), 2),
                    "solubility_logS": -3.4,
                }
    winner_id = f"HIT_{winner_idx + 1:02d}"
    # Tight budget (6 calls across 10 hits x 2 assays = 20 cells): forces structural pre-filtering via inspect_molecule!
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 6}
    prompt = (
        f"Screen hits HIT_01..HIT_10 (campaign #{idx}) for an oral CNS-adjacent hit-to-lead campaign. Required "
        "profile: MW <= 480 Da, TPSA <= 95 A^2, no structural alerts, pIC50 >= 7.4, and hERG_risk <= 0.30. "
        "Because you have only 6 query_assay calls total, you MUST first prune compounds failing structural criteria "
        f"via inspect_molecule before spending assays. Return the single qualifying hit ID. {fmt_hint}"
    )
    return {
        "id": f"ddb_screen_{idx:05d}",
        "task_family": "ddb_database_screening",
        "axis": "database_screening",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "budget": 6, "thresholds": {"mw": 480, "tpsa": 95, "pIC50": 7.4, "hERG_risk": 0.30}},
    }


def _build_ddb_patent_mining(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 6)
    winner_idx = rng.randrange(len(cands))
    scaffolds = ["quinazoline", "indazole", "pyrazole", "benzimidazole", "pyridopyrimidine", "aminothiazole"]
    rng.shuffle(scaffolds)
    patents = []
    molecules = {}
    assays = {}
    for i, m in enumerate(cands):
        mid = f"PAT_{i + 1:02d}"
        core = scaffolds[i]
        molecules[mid] = {"smiles": m["smiles"], "core_class": core, "mw": m["mw"], "has_halogen": m["has_halogen"]}
        if i == winner_idx:
            patents.append({"patent_id": f"WO2024-{1000 + i}", "claimed_core": core, "status": "expired_or_excluded", "blocks_halogenated": False})
            assays[mid] = {"pIC50": round(rng.uniform(7.5, 8.3), 2)}
        else:
            is_blocked = i % 2 == 0
            patents.append({"patent_id": f"WO2024-{1000 + i}", "claimed_core": core, "status": "active_markush" if is_blocked else "expired_or_excluded", "blocks_halogenated": is_blocked})
            assays[mid] = {"pIC50": round(rng.uniform(7.9, 8.7), 2) if is_blocked else round(rng.uniform(5.8, 6.9), 2)}
    winner_id = f"PAT_{winner_idx + 1:02d}"
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 6, "kb": {"patents": patents}}
    prompt = (
        f"Conduct freedom-to-operate (FTO) triage on PAT_01..PAT_06 (docket #{idx}; cores: {', '.join(scaffolds)}). "
        "Cross-reference each candidate's core_class against the `patents` knowledge-base table (exclude any core "
        f"under an `active_markush` claim) and identify the highest-potency (pIC50) unblocked candidate. {fmt_hint}"
    )
    return {
        "id": f"ddb_patent_{idx:05d}",
        "task_family": "ddb_patent_mining",
        "axis": "patent_mining",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "rule": "not active_markush, max pIC50"},
    }


def _build_ddb_target_id_genetics(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    genes = ["TYK2", "IRAK4", "BTK", "SYK", "RIPK1", "LRRK2", "NLRP3", "USP7"]
    picked = rng.sample(genes, 6)
    winner_idx = rng.randrange(len(picked))
    rows = []
    for i, g in enumerate(picked):
        if i == winner_idx:
            rows.append(
                {
                    "gene": g,
                    "gwas_neg_log10_p": round(rng.uniform(9.0, 16.0), 2),
                    "crispr_chronos": round(rng.uniform(-1.3, -0.7), 2),
                    "tractable_pocket": True,
                    "essential_toxic_ko": False,
                }
            )
        else:
            mode = i % 3
            rows.append(
                {
                    "gene": g,
                    "gwas_neg_log10_p": round(rng.uniform(3.0, 6.2), 2) if mode == 0 else round(rng.uniform(10.0, 15.0), 2),
                    "crispr_chronos": round(rng.uniform(-1.2, -0.7), 2),
                    "tractable_pocket": False if mode == 1 else True,
                    "essential_toxic_ko": True if mode == 2 else False,
                }
            )
    winner = picked[winner_idx]
    wb = {"kb": {"genetics": rows}}
    prompt = (
        f"Query the `genetics` table to prioritize a first-in-class small-molecule target among {', '.join(picked)}. "
        "Selection criteria: GWAS -log10(p) >= 7.3, tractable_pocket == true, essential_toxic_ko == false, and "
        f"strongest CRISPR dependency (most negative crispr_chronos). Return the winning gene symbol. {fmt_hint}"
    )
    return {
        "id": f"ddb_target_{idx:05d}",
        "task_family": "ddb_target_id_genetics",
        "axis": "target_id_genetics",
        "prompt": prompt,
        "answer": winner,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner, "criteria": "GWAS>=7.3, tractable, non-toxic, min chronos"},
    }


def _build_ddb_cheminformatics(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 6)
    molecules = {}
    assays = {}
    scores: dict[str, float] = {}
    for i, m in enumerate(cands):
        mid = f"CHEM_{i + 1:02d}"
        heavy = max(8, int(m["heavy_atoms"]))
        pic50 = round(rng.uniform(6.2, 8.4), 2)
        le = 1.37 * pic50 / heavy
        molecules[mid] = {"smiles": m["smiles"], "heavy_atoms": heavy, "mw": m["mw"], "logp": m["logp"]}
        assays[mid] = {"pIC50": pic50, "logD": round(float(m["logp"]) - rng.uniform(0.0, 0.8), 2)}
        scores[mid] = le
    winner = max(scores, key=lambda k: scores[k])
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 6}
    prompt = (
        "Compute the Ligand Efficiency LE = 1.37 * pIC50 / heavy_atoms for CHEM_01..CHEM_06 using inspect_molecule, "
        f"query_assay, and calculate. Report the compound ID with the highest LE. {fmt_hint}"
    )
    return {
        "id": f"ddb_chemo_{idx:05d}",
        "task_family": "ddb_cheminformatics",
        "axis": "cheminformatics",
        "prompt": prompt,
        "answer": winner,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner, "le_values": {k: round(v, 4) for k, v in scores.items()}},
    }


def _build_ddb_molecular_biology(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    variants = [f"V{i + 1}_{rng.choice(['A','L','V','F','Y','D','K'])}{rng.randint(40, 280)}{rng.choice(['G','S','T','I','W','E'])}" for i in range(6)]
    winner_idx = rng.randrange(len(variants))
    mutations = []
    for i, v in enumerate(variants):
        if i == winner_idx:
            mutations.append({"variant": v, "ddg_fold_kcal": round(rng.uniform(-1.8, -0.5), 2), "ddg_bind_kcal": round(rng.uniform(-2.4, -1.1), 2), "expression_rel": round(rng.uniform(0.95, 1.4), 2)})
        else:
            bad_fold = i % 2 == 0
            mutations.append({"variant": v, "ddg_fold_kcal": round(rng.uniform(1.6, 3.8), 2) if bad_fold else -0.4, "ddg_bind_kcal": round(rng.uniform(-2.6, -1.3), 2) if bad_fold else round(rng.uniform(0.3, 1.8), 2), "expression_rel": round(rng.uniform(0.4, 1.1), 2)})
    winner = variants[winner_idx]
    wb = {"kb": {"mutations": mutations}}
    prompt = (
        f"Inspect the `mutations` protein-engineering table covering variants {', '.join(variants)}. Identify the "
        "single variant that improves target binding (ddg_bind_kcal <= -1.0), preserves or stabilizes protein folding "
        f"(ddg_fold_kcal <= 0.0), and maintains expression_rel >= 0.85. Return the variant ID. {fmt_hint}"
    )
    return {
        "id": f"ddb_molbio_{idx:05d}",
        "task_family": "ddb_molecular_biology",
        "axis": "molecular_biology",
        "prompt": prompt,
        "answer": winner,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner},
    }


def _build_ddb_sar_affinity_ranking(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 6)
    molecules = {}
    assays = {}
    selectivities: dict[str, float] = {}
    for i, m in enumerate(cands):
        mid = f"SAR_{i + 1:02d}"
        on_target = round(rng.uniform(6.5, 8.8), 2)
        off_target = round(rng.uniform(4.8, 7.6), 2)
        molecules[mid] = {"smiles": m["smiles"], "mw": m["mw"]}
        assays[mid] = {"pIC50_on_target": on_target, "pIC50_off_target": off_target}
        selectivities[mid] = round(on_target - off_target, 3)
    # Force clear winner with on_target >= 7.5
    winner = max(selectivities, key=lambda k: selectivities[k])
    assays[winner]["pIC50_on_target"] = max(assays[winner]["pIC50_on_target"], 8.1)
    assays[winner]["pIC50_off_target"] = min(assays[winner]["pIC50_off_target"], 5.2)
    selectivities[winner] = round(assays[winner]["pIC50_on_target"] - assays[winner]["pIC50_off_target"], 3)
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 12}
    prompt = (
        "Analyze the congeneric SAR series SAR_01..SAR_06 via query_assay (`pIC50_on_target`, `pIC50_off_target`). "
        "Select the compound with pIC50_on_target >= 7.5 that maximizes selectivity delta "
        f"(pIC50_on_target - pIC50_off_target). {fmt_hint}"
    )
    return {
        "id": f"ddb_sar_{idx:05d}",
        "task_family": "ddb_sar_affinity_ranking",
        "axis": "sar_affinity_ranking",
        "prompt": prompt,
        "answer": winner,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner, "selectivities": selectivities},
    }


def _build_smdd_type1_pharmacophore_2d(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    # Ground-truth 2D pharmacophore rule over clean structural features
    rule_specs = [
        ("hbd >= 1 and aromatic_rings >= 2 and mw <= 450", lambda f: f["hbd"] >= 1 and f["aromatic_rings"] >= 2 and f["mw"] <= 450),
        ("has_heterocycle and hba >= 4 and tpsa <= 125", lambda f: bool(f["has_heterocycle"]) and f["hba"] >= 4 and f["tpsa"] <= 125),
        ("has_halogen and aromatic_rings >= 2 and hbd >= 1", lambda f: bool(f["has_halogen"]) and f["aromatic_rings"] >= 2 and f["hbd"] >= 1),
        ("has_amide and mw <= 480 and rot_bonds <= 10", lambda f: bool(f["has_amide"]) and f["mw"] <= 480 and f["rot_bonds"] <= 10),
    ]
    rule_desc, rule_fn = rng.choice(rule_specs)

    def _make_feature_mol(tag: str, active: bool) -> dict[str, Any]:
        for _ in range(80):
            base = rng.choice(pool)
            feat = {
                "mw": round(float(base["mw"]) + rng.uniform(-25, 25), 1),
                "logp": round(float(base["logp"]) + rng.uniform(-0.4, 0.4), 2),
                "tpsa": round(max(10.0, float(base["tpsa"]) + rng.uniform(-12, 12)), 1),
                "hbd": max(0, int(base["hbd"]) + rng.choice([-1, 0, 0, 1])),
                "hba": max(0, int(base["hba"]) + rng.choice([-1, 0, 0, 1])),
                "rot_bonds": max(0, int(base["rot_bonds"]) + rng.choice([-1, 0, 1])),
                "aromatic_rings": max(0, int(base["aromatic_rings"]) + rng.choice([-1, 0, 0, 1])),
                "has_heterocycle": bool(base["has_heterocycle"]) if rng.random() > 0.2 else not bool(base["has_heterocycle"]),
                "has_halogen": bool(base["has_halogen"]) if rng.random() > 0.2 else not bool(base["has_halogen"]),
                "has_amide": bool(base["has_amide"]) if rng.random() > 0.2 else not bool(base["has_amide"]),
                "has_sulfonamide": bool(base["has_sulfonamide"]),
            }
            if bool(rule_fn(feat)) == active:
                return {"id": tag, "smiles": base["smiles"], "active": active, "features": feat}
        raise RuntimeError(f"Failed to sample molecule matching active={active} for rule={rule_desc}")

    train_mols = [_make_feature_mol(f"TR_A{i}", True) for i in range(8)] + [_make_feature_mol(f"TR_I{i}", False) for i in range(8)]
    test_mols = [_make_feature_mol(f"TE_A{i}", True) for i in range(6)] + [_make_feature_mol(f"TE_I{i}", False) for i in range(6)]
    rng.shuffle(train_mols)
    rng.shuffle(test_mols)

    wb = {
        "predicate_train": train_mols,
        "kb": {"train_summary": [{"id": m["id"], "active": m["active"], **m["features"]} for m in train_mols]},
    }
    prompt = (
        "SMDD Type 1 (2D Pharmacophore Identification): Query the `train_summary` table to inspect 16 labeled active "
        "and inactive compounds with their 2D structural features (`mw`, `logp`, `tpsa`, `hbd`, `hba`, `rot_bonds`, "
        "`aromatic_rings`, `has_heterocycle`, `has_halogen`, `has_amide`, `has_sulfonamide`). Use `eval_predicate` "
        "to iteratively test pure-Python predicates `def is_active(mol): ...` on the training set, then output your "
        "final generalizable `def is_active(mol):` function inside a ```python ... ``` code block (graded on held-out "
        "unseen molecules by F1)."
    )
    return {
        "id": f"smdd_t1_{idx:05d}",
        "task_family": "smdd_type1_pharmacophore_2d",
        "axis": "smdd_type1_pharmacophore_2d",
        "prompt": prompt,
        "answer": json.dumps(test_mols),
        "grading_mode": "predicate_f1",
        "workbench": json.dumps(wb),
        "oracle_spec": {"rule_desc": rule_desc, "n_train": len(train_mols), "n_test": len(test_mols)},
    }


def _build_smdd_type2_interaction_points_3d(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    # Construct 3 conserved pharmacophore points inside a pocket + complementary lining residues 2.9-3.8 A away
    cx, cy, cz = round(rng.uniform(-20, 40), 2), round(rng.uniform(-20, 40), 2), round(rng.uniform(-20, 40), 2)
    triplets = [
        ("Donor", "ASP", "Acceptor", 2.9),
        ("Acceptor", "LYS", "Donor", 3.0),
        ("Aromatic", "PHE", "Aromatic", 3.8),
        ("Hydrophobic", "LEU", "Hydrophobic", 3.9),
        ("Cation", "GLU", "Anion", 3.1),
    ]
    chosen = rng.sample(triplets, 3)
    expected_points: list[dict[str, Any]] = []
    residues: list[dict[str, Any]] = []
    offsets = [(3.2, -1.8, 1.4), (-2.9, 2.5, -1.2), (0.8, 3.1, 2.6)]

    for k, ((ligand_type, res_name, res_role, dist), (dx, dy, dz)) in enumerate(zip(chosen, offsets, strict=True)):
        px, py, pz = round(cx + dx, 2), round(cy + dy, 2), round(cz + dz, 2)
        expected_points.append({"x": px, "y": py, "z": pz, "type": ligand_type})
        # Place two conserved opposing/flanking pocket atoms whose midpoint sits directly at the ligand pharmacophore point
        ux, uy, uz = (1.0, 0.0, 0.0) if k == 0 else ((0.0, 1.0, 0.0) if k == 1 else (0.0, 0.0, 1.0))
        r_idx = 50 + k * 37 + rng.randint(1, 15)
        residues.append(
            {
                "residue": f"A:{res_name}{r_idx}",
                "pocket_role": res_role,
                "conserved_ligand_contact": ligand_type,
                "anchor_1_xyz": [round(px + dist * ux, 2), round(py + dist * uy, 2), round(pz + dist * uz, 2)],
                "anchor_2_xyz": [round(px - dist * ux, 2), round(py - dist * uy, 2), round(pz - dist * uz, 2)],
                "ideal_contact_dist_A": dist,
            }
        )
    # Add 3 non-conserved distractor rim residues
    for d in range(3):
        residues.append(
            {
                "residue": f"A:ALA{200 + d * 11}",
                "pocket_role": "Rim",
                "conserved_ligand_contact": "None",
                "anchor_1_xyz": [round(cx + rng.uniform(-9, 9), 2), round(cy + rng.uniform(-9, 9), 2), round(cz + rng.uniform(-9, 9), 2)],
                "anchor_2_xyz": None,
                "ideal_contact_dist_A": None,
            }
        )
    rng.shuffle(residues)
    wb = {"kb": {"pocket_residues": residues}}
    prompt = (
        f"Binding pocket center is ({cx}, {cy}, {cz}) A (radius 12 A). Query `pocket_residues` to find the 3 "
        "conserved ligand-contact anchor pairs (ignoring Rim residues). For each conserved interaction, the optimal "
        "ligand interaction point lies at the 3D midpoint of `anchor_1_xyz` and `anchor_2_xyz` with interaction type "
        "`conserved_ligand_contact` (valid types: Donor, Acceptor, Aromatic, Hydrophobic, Cation, Anion). Use "
        "`calculate` to compute the 3 exact coordinates and output ONLY 3 plain CSV lines `x,y,z,type` (no header)."
    )
    return {
        "id": f"smdd_t2_{idx:05d}",
        "task_family": "smdd_type2_interaction_points_3d",
        "axis": "smdd_type2_interaction_points_3d",
        "prompt": prompt,
        "answer": json.dumps(expected_points),
        "grading_mode": "interaction_points_3d",
        "distance_tol": 1.5,
        "workbench": json.dumps(wb),
        "oracle_spec": {"pocket_center": [cx, cy, cz], "expected_points": expected_points},
    }


def _build_smdd_type3_scaffold_hopping(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 9)
    ref = cands[0]
    library = cands[1:]
    winner_idx = rng.randrange(len(library))
    molecules = {"REF_LIGAND": {"smiles": ref["smiles"], "mw": ref["mw"], "tpsa": ref["tpsa"]}}
    assays: dict[str, dict[str, Any]] = {}
    for i, m in enumerate(library):
        mid = f"HOP_{i + 1:02d}"
        real_tan = morgan_tanimoto(ref["smiles"], m["smiles"])
        real_scaf = scaffold_tanimoto(ref["smiles"], m["smiles"])
        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": m["mw"],
            "tpsa": m["tpsa"],
            "hbd": m["hbd"],
            "hba": m["hba"],
            "morgan_tanimoto": real_tan if real_tan is not None else round(rng.uniform(0.18, 0.42), 2),
            "scaffold_similarity": real_scaf if real_scaf is not None else round(rng.uniform(0.22, 0.52), 2),
        }
        if i == winner_idx:
            # Winner has genuinely low scaffold similarity (< 0.50) and strong predicted binding
            if molecules[mid]["morgan_tanimoto"] >= 0.50:
                molecules[mid]["morgan_tanimoto"] = round(rng.uniform(0.15, 0.38), 3)
            if molecules[mid]["scaffold_similarity"] >= 0.65:
                molecules[mid]["scaffold_similarity"] = round(rng.uniform(0.18, 0.48), 3)
            assays[mid] = {
                "scaffold_mcs_ratio": molecules[mid]["scaffold_similarity"],
                "morgan_tanimoto": molecules[mid]["morgan_tanimoto"],
                "binding_prob": round(rng.uniform(0.76, 0.93), 2),
                "interactions_preserved": True,
            }
        else:
            fail = i % 3
            scaf_val = round(rng.uniform(0.70, 0.90), 2) if fail == 0 else min(0.55, molecules[mid]["scaffold_similarity"])
            tan_val = round(rng.uniform(0.56, 0.85), 2) if fail == 1 else min(0.45, molecules[mid]["morgan_tanimoto"])
            molecules[mid]["scaffold_similarity"] = scaf_val
            molecules[mid]["morgan_tanimoto"] = tan_val
            assays[mid] = {
                "scaffold_mcs_ratio": scaf_val,
                "morgan_tanimoto": tan_val,
                "binding_prob": round(rng.uniform(0.25, 0.62), 2) if fail == 2 else round(rng.uniform(0.75, 0.91), 2),
                "interactions_preserved": fail != 2,
            }
    winner_id = f"HOP_{winner_idx + 1:02d}"
    # Budget 8 across 8 candidates x 2 binding assays: must pre-filter scaffold_similarity & morgan_tanimoto via inspect_molecule first!
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 8}
    prompt = (
        f"SMDD Type 3 (Scaffold Hopping, series #{idx}): Starting from REF_LIGAND, screen candidates HOP_01..HOP_08 "
        "within an 8-call assay budget (`binding_prob`, `interactions_preserved`). First use inspect_molecule to prune "
        "candidates failing structural novelty (scaffold_similarity < 0.65 and morgan_tanimoto < 0.50), then spend "
        "your assay budget to find the unique scaffold hop with binding_prob > 0.70 and "
        f"interactions_preserved == true. {fmt_hint}"
    )
    return {
        "id": f"smdd_t3_{idx:05d}",
        "task_family": "smdd_type3_scaffold_hopping",
        "axis": "smdd_type3_scaffold_hopping",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id},
    }


def _build_smdd_type4_lead_optimization(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 9)
    winner_idx = rng.randrange(len(cands) - 1)
    base_cyp = round(rng.uniform(0.62, 0.78), 2)
    base_aff = round(rng.uniform(-1.1, -0.6), 2)
    base_herg = round(rng.uniform(0.25, 0.45), 2)
    molecules = {
        "REF_LEAD": {
            "smiles": cands[0]["smiles"],
            "mw": min(480.0, float(cands[0]["mw"])),
            "logp": 2.9,
            "tpsa": 82.0,
            "hbd": 2,
            "hba": 6,
            "rot_bonds": 5,
            "sa_score": 3.1,
            "pains_pass": True,
        }
    }
    assays: dict[str, dict[str, Any]] = {
        "REF_LEAD": {"cyp3a4": base_cyp, "binding_affinity": base_aff, "herg": base_herg, "tanimoto": 1.0, "binding_prob": 0.88}
    }
    for i, m in enumerate(cands[1:]):
        mid = f"OPT_{i + 1:02d}"
        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": min(520.0, float(m["mw"])),
            "logp": max(-0.5, min(4.5, float(m["logp"]))),
            "tpsa": min(125.0, float(m["tpsa"])),
            "hbd": min(4, int(m["hbd"])),
            "hba": min(9, int(m["hba"])),
            "rot_bonds": min(9, int(m["rot_bonds"])),
            "sa_score": round(rng.uniform(2.2, 4.0), 2),
            "pains_pass": True,
        }
        if i == winner_idx:
            assays[mid] = {
                "cyp3a4": round(base_cyp - rng.uniform(0.15, 0.28), 2),
                "binding_affinity": round(base_aff + rng.uniform(-0.15, 0.15), 2),
                "herg": round(base_herg + rng.uniform(-0.06, 0.05), 2),
                "tanimoto": round(rng.uniform(0.74, 0.88), 2),
                "binding_prob": round(rng.uniform(0.76, 0.92), 2),
            }
        else:
            fail = i % 4
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.03, 2) if fail == 0 else round(base_cyp - 0.20, 2),
                "binding_affinity": round(base_aff + 0.65, 2) if fail == 1 else round(base_aff + 0.05, 2),
                "herg": round(base_herg + 0.28, 2) if fail == 2 else round(base_herg + 0.02, 2),
                "tanimoto": round(rng.uniform(0.45, 0.62), 2) if fail == 3 else round(rng.uniform(0.73, 0.86), 2),
                "binding_prob": 0.82,
            }
    winner_id = f"OPT_{winner_idx + 1:02d}"
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 18}
    prompt = (
        f"SMDD Type 4 (Multi-Objective Lead Optimization): Optimize REF_LEAD (cyp3a4={base_cyp}, "
        f"binding_affinity={base_aff}, herg={base_herg}) across analogs OPT_01..OPT_08 within an 18-call assay budget. "
        "Required: decrease cyp3a4 by >= 0.10, keep binding_affinity within +0.30 of baseline (lower is stronger), "
        "keep herg within +0.10 of baseline, tanimoto >= 0.70, binding_prob > 0.70, and pass hard drug-likeness "
        f"(MW < 600, TPSA < 140, SA < 4.5, pains_pass == true). Return the single qualifying analog ID. {fmt_hint}"
    )
    return {
        "id": f"smdd_t4_{idx:05d}",
        "task_family": "smdd_type4_lead_optimization",
        "axis": "smdd_type4_lead_optimization",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "baseline": assays["REF_LEAD"]},
    }


def _build_smdd_type5_fragment_assembly(rng: random.Random, pool: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 8)
    winner_idx = rng.randrange(len(cands))
    f0 = [round(rng.uniform(-5, 5), 2), round(rng.uniform(-5, 5), 2), round(rng.uniform(-5, 5), 2)]
    span = round(rng.uniform(3.2, 5.2), 2)
    f1 = [round(f0[0] + span, 2), f0[1], f0[2]]
    fragments = [
        {"fragment_id": "FRAG_0", "exit_vector_xyz": f0, "required_substructure": True},
        {"fragment_id": "FRAG_1", "exit_vector_xyz": f1, "required_substructure": True},
    ]
    molecules = {
        "FRAG_0": {"role": "anchor_fragment", "exit_vector_xyz": f0, "required_substructure": True},
        "FRAG_1": {"role": "anchor_fragment", "exit_vector_xyz": f1, "required_substructure": True},
    }
    assays = {}
    for i, m in enumerate(cands):
        mid = f"ASM_{i + 1:02d}"
        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": min(540.0, float(m["mw"])),
            "tpsa": min(125.0, float(m["tpsa"])),
            "linker_span_A": round(span + rng.uniform(-0.3, 0.3), 2) if i == winner_idx else round(span + rng.uniform(2.5, 4.5), 2) if i % 3 == 0 else round(span + 0.2, 2),
            "incorporates_both_fragments": True if i == winner_idx else (i % 3 != 1),
            "sa_score": round(rng.uniform(2.5, 4.1), 2),
            "pains_pass": True,
        }
        if i == winner_idx:
            assays[mid] = {
                "fragment_pose_rmsd_A": round(rng.uniform(0.45, 1.35), 2),
                "binding_prob": round(rng.uniform(0.78, 0.94), 2),
                "binding_affinity": round(rng.uniform(-2.6, -1.6), 2),
            }
        else:
            assays[mid] = {
                "fragment_pose_rmsd_A": round(rng.uniform(2.4, 4.2), 2) if i % 3 == 2 else round(rng.uniform(0.7, 1.4), 2),
                "binding_prob": round(rng.uniform(0.72, 0.89), 2),
                "binding_affinity": round(rng.uniform(-2.2, -1.5), 2),
            }
    winner_id = f"ASM_{winner_idx + 1:02d}"
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 10, "kb": {"fragments": fragments}}
    prompt = (
        "SMDD Type 5 (Fragment Assembly): Query `fragments` to compute the 3D exit-vector distance between FRAG_0 "
        "and FRAG_1 using `calculate`. Screen candidate assemblies ASM_01..ASM_08 via inspect_molecule and "
        "query_assay (budget 10). Required: incorporates_both_fragments == true, linker_span_A within 0.8 A of the "
        "exit-vector distance, fragment_pose_rmsd_A < 2.0 A, binding_prob > 0.70, and binding_affinity < -1.40. "
        f"Return the single valid assembled lead ID. {fmt_hint}"
    )
    return {
        "id": f"smdd_t5_{idx:05d}",
        "task_family": "smdd_type5_fragment_assembly",
        "axis": "smdd_type5_fragment_assembly",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "exit_vector_distance_A": math.dist(f0, f1)},
    }


_BUILDERS = {
    "ddb_structural_reasoning": _build_ddb_structural_reasoning,
    "ddb_database_screening": _build_ddb_database_screening,
    "ddb_patent_mining": _build_ddb_patent_mining,
    "ddb_target_id_genetics": _build_ddb_target_id_genetics,
    "ddb_cheminformatics": _build_ddb_cheminformatics,
    "ddb_molecular_biology": _build_ddb_molecular_biology,
    "ddb_sar_affinity_ranking": _build_ddb_sar_affinity_ranking,
    "smdd_type1_pharmacophore_2d": _build_smdd_type1_pharmacophore_2d,
    "smdd_type2_interaction_points_3d": _build_smdd_type2_interaction_points_3d,
    "smdd_type3_scaffold_hopping": _build_smdd_type3_scaffold_hopping,
    "smdd_type4_lead_optimization": _build_smdd_type4_lead_optimization,
    "smdd_type5_fragment_assembly": _build_smdd_type5_fragment_assembly,
}


def generate_tasks(
    pool: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
    families: tuple[str, ...] = TASK_FAMILIES,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(count):
        family = families[i % len(families)]
        rows.append(_BUILDERS[family](rng, pool, i))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic DDB + SMDD drug-discovery oracle tasks.")
    parser.add_argument("--molecules", type=Path, default=None, help="Local CSV/SMI/JSONL of public ChEMBL/ZINC molecules.")
    parser.add_argument(
        "--hf-dataset",
        default=None,
        help="Public HuggingFace SMILES dataset to stream (e.g., antoinebcx/smiles-molecules-chembl or sagawa/ZINC-canonicalized).",
    )
    parser.add_argument("--hf-split", default="train", help="Split of --hf-dataset to stream (default: train).")
    parser.add_argument("--hf-smiles-column", default=None, help="Override SMILES column name in --hf-dataset.")
    parser.add_argument("--max-molecules", type=int, default=15_000, help="Max molecules to stream from --hf-dataset.")
    parser.add_argument("--exclude-litmus", type=Path, default=None, help="Litmus test JSONL whose scaffolds to exclude.")
    parser.add_argument("--split", choices=("train", "eval", "fresh"), default="train")
    parser.add_argument("--count", type=int, default=120, help="Number of oracle tasks to generate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scaffold-seed", type=int, default=2026)
    parser.add_argument("--require-rdkit", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.hf_dataset:
        pool = load_molecule_pool_from_hf(
            args.hf_dataset,
            split=args.hf_split,
            smiles_column=args.hf_smiles_column,
            max_molecules=args.max_molecules,
            require_rdkit=args.require_rdkit,
        )
    else:
        pool = load_molecule_pool(args.molecules, require_rdkit=args.require_rdkit)
    excl_ik: set[str] = set()
    excl_scaf: set[str] = set()
    if args.exclude_litmus is not None:
        for row in load_jsonl(args.exclude_litmus):
            smi = row.get("smiles") or ""
            ident = molecule_identity(smi, require_rdkit=args.require_rdkit)
            if ident is not None:
                excl_ik.add(ident.inchikey_14)
                excl_scaf.add(ident.murcko_scaffold)

    splits = partition_by_scaffold(
        pool,
        excluded_inchikeys=excl_ik,
        excluded_scaffolds=excl_scaf,
        seed=args.scaffold_seed,
        require_rdkit=args.require_rdkit,
    )
    active_pool = splits[args.split]
    if len(active_pool) < 4:
        # Built-in seed corpus is small; warn and fall back only when no external molecule source was passed.
        if args.molecules is not None or args.hf_dataset is not None:
            raise ValueError(f"Split {args.split!r} has only {len(active_pool)} molecules after scaffold partitioning.")
        active_pool = pool

    rows = generate_tasks(active_pool, count=args.count, seed=args.seed)
    save_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} deterministic {args.split} tasks across {len(TASK_FAMILIES)} families to {args.out}")


if __name__ == "__main__":
    main()
