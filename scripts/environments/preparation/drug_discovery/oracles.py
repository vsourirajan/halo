#!/usr/bin/env python
"""Deterministic Hard v2 oracle task generators covering all 7 DrugDiscoveryBench capability axes and all 5 SMDD-Bench
task types on the in-process DrugDiscoveryEnvironment schema (zero sandbox, stdlib grading).

Hard v2 design principles (calibrated from Gemma 4 26B Pass@8 profiling of v1):
- Larger candidate pools (16-20 compounds/genes/variants) with strict sub-linear assay budgets so brute-force
  ``query_assay("all", "all")`` always fails and multi-stage structural/KB pre-filtering is mandatory.
- Multi-table relational joins (2-3 KB tables: Ensembl/symbol crosswalks, conditional Markush clauses + amendments,
  additive + non-additive double-mutant epistasis).
- Genuine 3D vector geometry (non-axis-aligned unit-vector projections and 3D exit-vector Euclidean distances) and
  richer 2D pharmacophore induction rules (disjunctions + derived ratios).
- Guaranteed unique winner and mathematically verified optimal-funnel solvability within ``assay_budget``."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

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
    (
        "aspirin_like",
        "CC(=O)Oc1ccccc1C(=O)O",
        {
            "mw": 180.16,
            "logp": 1.31,
            "tpsa": 63.6,
            "hbd": 1,
            "hba": 3,
            "rot_bonds": 2,
            "aromatic_rings": 1,
            "aliphatic_rings": 0,
            "heavy_atoms": 13,
            "qed": 0.55,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": True,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "acetaminophen_like",
        "CC(=O)Nc1ccc(O)cc1",
        {
            "mw": 151.16,
            "logp": 1.35,
            "tpsa": 49.33,
            "hbd": 2,
            "hba": 2,
            "rot_bonds": 1,
            "aromatic_rings": 1,
            "aliphatic_rings": 0,
            "heavy_atoms": 11,
            "qed": 0.59,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "ibuprofen_like",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        {
            "mw": 206.28,
            "logp": 3.07,
            "tpsa": 37.3,
            "hbd": 1,
            "hba": 1,
            "rot_bonds": 4,
            "aromatic_rings": 1,
            "aliphatic_rings": 0,
            "heavy_atoms": 15,
            "qed": 0.82,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": True,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "celecoxib_like",
        "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
        {
            "mw": 381.38,
            "logp": 3.51,
            "tpsa": 77.98,
            "hbd": 1,
            "hba": 4,
            "rot_bonds": 3,
            "aromatic_rings": 3,
            "aliphatic_rings": 0,
            "heavy_atoms": 26,
            "qed": 0.72,
            "has_sulfonamide": True,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "sildenafil_like",
        "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12",
        {
            "mw": 474.59,
            "logp": 1.61,
            "tpsa": 113.42,
            "hbd": 1,
            "hba": 8,
            "rot_bonds": 7,
            "aromatic_rings": 3,
            "aliphatic_rings": 1,
            "heavy_atoms": 33,
            "qed": 0.54,
            "has_sulfonamide": True,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "imatinib_like",
        "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        {
            "mw": 493.61,
            "logp": 4.59,
            "tpsa": 86.28,
            "hbd": 2,
            "hba": 7,
            "rot_bonds": 7,
            "aromatic_rings": 4,
            "aliphatic_rings": 1,
            "heavy_atoms": 37,
            "qed": 0.39,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "erlotinib_like",
        "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
        {
            "mw": 393.44,
            "logp": 3.41,
            "tpsa": 74.73,
            "hbd": 1,
            "hba": 7,
            "rot_bonds": 10,
            "aromatic_rings": 3,
            "aliphatic_rings": 0,
            "heavy_atoms": 29,
            "qed": 0.44,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "metformin_like",
        "CN(C)C(=N)NC(=N)N",
        {
            "mw": 129.17,
            "logp": -1.03,
            "tpsa": 91.49,
            "hbd": 4,
            "hba": 5,
            "rot_bonds": 2,
            "aromatic_rings": 0,
            "aliphatic_rings": 0,
            "heavy_atoms": 9,
            "qed": 0.25,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": False,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "caffeine_like",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        {
            "mw": 194.19,
            "logp": -1.03,
            "tpsa": 61.82,
            "hbd": 0,
            "hba": 6,
            "rot_bonds": 0,
            "aromatic_rings": 2,
            "aliphatic_rings": 0,
            "heavy_atoms": 14,
            "qed": 0.54,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "fluoxetine_like",
        "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1",
        {
            "mw": 309.33,
            "logp": 4.21,
            "tpsa": 21.26,
            "hbd": 1,
            "hba": 2,
            "rot_bonds": 6,
            "aromatic_rings": 2,
            "aliphatic_rings": 0,
            "heavy_atoms": 22,
            "qed": 0.78,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": True,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "naproxen_like",
        "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
        {
            "mw": 230.26,
            "logp": 3.04,
            "tpsa": 46.53,
            "hbd": 1,
            "hba": 2,
            "rot_bonds": 3,
            "aromatic_rings": 2,
            "aliphatic_rings": 0,
            "heavy_atoms": 17,
            "qed": 0.86,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": True,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "diclofenac_like",
        "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
        {
            "mw": 296.15,
            "logp": 4.36,
            "tpsa": 49.33,
            "hbd": 2,
            "hba": 2,
            "rot_bonds": 4,
            "aromatic_rings": 2,
            "aliphatic_rings": 0,
            "heavy_atoms": 19,
            "qed": 0.87,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": True,
            "has_basic_amine": False,
            "has_halogen": True,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "omeprazole_like",
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
        {
            "mw": 345.42,
            "logp": 2.84,
            "tpsa": 77.10,
            "hbd": 1,
            "hba": 5,
            "rot_bonds": 5,
            "aromatic_rings": 3,
            "aliphatic_rings": 0,
            "heavy_atoms": 24,
            "qed": 0.77,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "atorvastatin_like",
        "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O",
        {
            "mw": 558.65,
            "logp": 6.31,
            "tpsa": 111.79,
            "hbd": 4,
            "hba": 5,
            "rot_bonds": 12,
            "aromatic_rings": 4,
            "aliphatic_rings": 0,
            "heavy_atoms": 41,
            "qed": 0.27,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": True,
            "has_basic_amine": False,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "furosemide_like",
        "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl",
        {
            "mw": 330.75,
            "logp": 1.89,
            "tpsa": 122.63,
            "hbd": 3,
            "hba": 5,
            "rot_bonds": 5,
            "aromatic_rings": 2,
            "aliphatic_rings": 0,
            "heavy_atoms": 21,
            "qed": 0.75,
            "has_sulfonamide": True,
            "has_amide": False,
            "has_carboxylic_acid": True,
            "has_basic_amine": False,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "propranolol_like",
        "CC(C)NCC(O)COc1cccc2ccccc12",
        {
            "mw": 259.35,
            "logp": 2.58,
            "tpsa": 41.49,
            "hbd": 2,
            "hba": 3,
            "rot_bonds": 6,
            "aromatic_rings": 2,
            "aliphatic_rings": 0,
            "heavy_atoms": 19,
            "qed": 0.84,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": False,
            "has_heterocycle": False,
            "has_structural_alert": False,
        },
    ),
    (
        "sitagliptin_like",
        "N[C@@H](CC(=O)N1CCn2c(nnc2C(F)(F)F)C1)Cc1cc(F)c(F)cc1F",
        {
            "mw": 407.32,
            "logp": 2.02,
            "tpsa": 77.04,
            "hbd": 1,
            "hba": 5,
            "rot_bonds": 4,
            "aromatic_rings": 2,
            "aliphatic_rings": 1,
            "heavy_atoms": 28,
            "qed": 0.78,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "losartan_like",
        "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nn[nH]n2)cc1",
        {
            "mw": 422.92,
            "logp": 4.02,
            "tpsa": 92.51,
            "hbd": 2,
            "hba": 6,
            "rot_bonds": 8,
            "aromatic_rings": 4,
            "aliphatic_rings": 0,
            "heavy_atoms": 30,
            "qed": 0.62,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "ciprofloxacin_like",
        "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
        {
            "mw": 331.35,
            "logp": 1.58,
            "tpsa": 74.57,
            "hbd": 2,
            "hba": 6,
            "rot_bonds": 3,
            "aromatic_rings": 2,
            "aliphatic_rings": 2,
            "heavy_atoms": 24,
            "qed": 0.89,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": True,
            "has_basic_amine": True,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "venetoclax_frag",
        "CC1(C)CCC(c2ccc(Cl)cc2)=C(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)c(Oc4cnc5[nH]ccc5c4)c3)CC2)C1",
        {
            "mw": 868.46,
            "logp": 8.12,
            "tpsa": 174.1,
            "hbd": 3,
            "hba": 11,
            "rot_bonds": 14,
            "aromatic_rings": 5,
            "aliphatic_rings": 3,
            "heavy_atoms": 61,
            "qed": 0.12,
            "has_sulfonamide": True,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": True,
            "has_heterocycle": True,
            "has_structural_alert": True,
        },
    ),
    (
        "ruxolitinib_like",
        "N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1",
        {
            "mw": 306.37,
            "logp": 2.91,
            "tpsa": 83.18,
            "hbd": 1,
            "hba": 5,
            "rot_bonds": 4,
            "aromatic_rings": 3,
            "aliphatic_rings": 1,
            "heavy_atoms": 23,
            "qed": 0.81,
            "has_sulfonamide": False,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "baricitinib_like",
        "CCS(=O)(=O)N1CC(CC#N)(n2cc(-c3ncnc4[nH]ccc34)cn2)C1",
        {
            "mw": 371.42,
            "logp": 0.94,
            "tpsa": 120.56,
            "hbd": 1,
            "hba": 7,
            "rot_bonds": 5,
            "aromatic_rings": 3,
            "aliphatic_rings": 1,
            "heavy_atoms": 26,
            "qed": 0.74,
            "has_sulfonamide": True,
            "has_amide": False,
            "has_carboxylic_acid": False,
            "has_basic_amine": False,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "lenalidomide_like",
        "Nc1cccc2c1CN(C1CCC(=O)NC1=O)C2=O",
        {
            "mw": 259.27,
            "logp": 0.25,
            "tpsa": 92.50,
            "hbd": 2,
            "hba": 4,
            "rot_bonds": 1,
            "aromatic_rings": 1,
            "aliphatic_rings": 2,
            "heavy_atoms": 19,
            "qed": 0.83,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": False,
        },
    ),
    (
        "osimertinib_like",
        "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
        {
            "mw": 499.62,
            "logp": 4.51,
            "tpsa": 87.55,
            "hbd": 2,
            "hba": 7,
            "rot_bonds": 10,
            "aromatic_rings": 4,
            "aliphatic_rings": 0,
            "heavy_atoms": 37,
            "qed": 0.34,
            "has_sulfonamide": False,
            "has_amide": True,
            "has_carboxylic_acid": False,
            "has_basic_amine": True,
            "has_halogen": False,
            "has_heterocycle": True,
            "has_structural_alert": True,
        },
    ),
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
    """Stream real public SMILES directly from a HuggingFace dataset without downloading multi-GB shards."""
    ds = load_dataset(dataset_id, split=split, streaming=True)
    candidate_cols = (smiles_column,) if smiles_column else ("smiles", "SMILES", "canonical_smiles", "text")
    pool: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(pool) >= max_molecules:
            break
        smi = next(
            (row[c] for c in candidate_cols if c and c in row and isinstance(row[c], str) and row[c].strip()), ""
        )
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


def _cns_mpo_free(mw: float, tpsa: float, hbd: int) -> float:
    s_mw = 1.0 if mw <= 360.0 else (0.0 if mw >= 500.0 else (500.0 - mw) / 140.0)
    if 40.0 <= tpsa <= 90.0:
        s_tpsa = 1.0
    elif tpsa < 20.0 or tpsa > 120.0:
        s_tpsa = 0.0
    elif tpsa < 40.0:
        s_tpsa = (tpsa - 20.0) / 20.0
    else:
        s_tpsa = (120.0 - tpsa) / 30.0
    s_hbd = max(0.0, 1.0 - 0.25 * hbd)
    return s_mw + s_tpsa + s_hbd


def _cns_mpo_paid(logd: float, pka: float) -> float:
    s_logd = 1.0 if logd <= 2.0 else (0.0 if logd >= 4.0 else (4.0 - logd) / 2.0)
    s_pka = 1.0 if pka <= 8.0 else (0.0 if pka >= 10.0 else (10.0 - pka) / 2.0)
    return s_logd + s_pka


def _build_ddb_structural_reasoning(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 18 candidates, piecewise 5-component CNS-MPO desirability, assay budget 10 (36 cells).
    Forces upper-bound pruning via free inspect_molecule descriptors before assaying top 5 finalists."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 18)
    roles = ["winner", "runner1", "runner2", "finalist3", "finalist4"] + ["pruned"] * 13
    rng.shuffle(roles)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    totals: dict[str, float] = {}
    winner_id = ""

    for i, (m, role) in enumerate(zip(cands, roles, strict=True)):
        mid = f"CMPD_{i + 1:02d}"
        if role == "pruned":
            # Keep free CNS-MPO <= 1.70 so upper bound (free + 2.0 <= 3.70) is provably below winner (>= 4.25).
            mw = round(rng.uniform(445.0, 560.0), 1)
            tpsa = round(rng.choice([rng.uniform(10.0, 26.0), rng.uniform(108.0, 145.0)]), 1)
            hbd = rng.choice([2, 3, 4])
            logd = round(rng.uniform(1.4, 3.6), 2)
            pka = round(rng.uniform(7.2, 9.6), 2)
        elif role == "winner":
            winner_id = mid
            mw = round(rng.uniform(355.0, 395.0), 1)
            tpsa = round(rng.uniform(45.0, 86.0), 1)
            hbd = rng.choice([0, 1])
            logd = round(rng.uniform(1.8, 2.35), 2)
            pka = round(rng.uniform(7.6, 8.35), 2)
        else:
            # Finalists have high free CNS-MPO (2.25-2.85) so they CANNOT be pruned without assays!
            mw = round(rng.uniform(340.0, 405.0), 1)
            tpsa = round(rng.uniform(42.0, 92.0), 1)
            hbd = rng.choice([0, 1])
            logd = round(rng.uniform(2.55, 3.65), 2)
            pka = round(rng.uniform(8.45, 9.75), 2)

        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": mw,
            "tpsa": tpsa,
            "hbd": hbd,
            "hba": int(m["hba"]),
            "aromatic_rings": int(m["aromatic_rings"]),
            "rot_bonds": int(m["rot_bonds"]),
        }
        assays[mid] = {"logD": logd, "pka_basic": pka}
        totals[mid] = _cns_mpo_free(mw, tpsa, hbd) + _cns_mpo_paid(logd, pka)

    # Guarantee winner beats every other finalist by a clean margin [0.10, 0.35] while keeping runner-up close.
    best_other = max(v for k, v in totals.items() if k != winner_id)
    if totals[winner_id] <= best_other + 0.10:
        assays[winner_id]["logD"] = 1.85
        assays[winner_id]["pka_basic"] = 7.75
        molecules[winner_id]["mw"] = 350.0
        molecules[winner_id]["tpsa"] = 68.0
        molecules[winner_id]["hbd"] = 0
        totals[winner_id] = _cns_mpo_free(350.0, 68.0, 0) + _cns_mpo_paid(1.85, 7.75)

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 10}
    prompt = (
        f"Score 18 CNS candidates (CMPD_01..CMPD_18, series {tag}-{idx:05d}) using the 5-component piecewise CNS-MPO score "
        "(sum of 5 terms, each in [0, 1], max 5.0):\n"
        "  1. s_mw: 1.0 if mw <= 360, 0.0 if mw >= 500, else (500 - mw) / 140\n"
        "  2. s_tpsa: 1.0 if 40 <= tpsa <= 90, 0.0 if tpsa < 20 or tpsa > 120, linear ramp on [20,40] and [90,120]\n"
        "  3. s_hbd: max(0, 1.0 - 0.25 * hbd)\n"
        "  4. s_logD (assay `logD`): 1.0 if logD <= 2.0, 0.0 if logD >= 4.0, else (4.0 - logD) / 2.0\n"
        "  5. s_pka (assay `pka_basic`): 1.0 if pka_basic <= 8.0, 0.0 if pka_basic >= 10.0, else (10.0 - pka_basic) / 2.0\n"
        "You have only 10 query_assay calls total (36 assay cells exist). First inspect all molecules via "
        "inspect_molecule, compute each compound's free partial score (s_mw + s_tpsa + s_hbd) and upper bound (+2.0), "
        "prune dominated candidates, and spend assays only on the top finalists to find the unique maximum CNS-MPO "
        f"compound ID. {fmt_hint}"
    )
    return {
        "id": f"ddb_struct_{idx:05d}",
        "task_family": "ddb_structural_reasoning",
        "axis": "structural_reasoning",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "scores": {k: round(v, 4) for k, v in totals.items()}},
    }


def _build_ddb_database_screening(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 18 hits x 3 assays (54 cells), budget 12. 6 pass free structural filter -> sequential funnel:
    pIC50 (6 calls) -> 3 pass -> pIC50_hERG (3 calls) -> 2 pass -> cl_int (2 calls, total 11 <= 12)."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 18)
    roles = (
        ["winner", "runner", "fail_herg", "fail_pic50_a", "fail_pic50_b", "fail_pic50_c"]
        + ["fail_mw"] * 4
        + ["fail_tpsa"] * 3
        + ["fail_rot"] * 3
        + ["fail_alert"] * 2
    )
    rng.shuffle(roles)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    survivor_scores: dict[str, float] = {}

    for i, (m, role) in enumerate(zip(cands, roles, strict=True)):
        mid = f"HIT_{i + 1:02d}"
        mw = round(min(float(m["mw"]), rng.uniform(310.0, 445.0)), 1)
        tpsa = round(min(float(m["tpsa"]), rng.uniform(42.0, 88.0)), 1)
        rot = min(int(m["rot_bonds"]), rng.randint(2, 7))
        alert = False

        if role == "fail_mw":
            mw = round(rng.uniform(495.0, 640.0), 1)
            assays[mid] = {"pIC50": round(rng.uniform(8.3, 9.1), 2), "pIC50_hERG": 5.1, "cl_int": 8.0}
        elif role == "fail_tpsa":
            tpsa = round(rng.uniform(102.0, 148.0), 1)
            assays[mid] = {"pIC50": round(rng.uniform(8.2, 8.9), 2), "pIC50_hERG": 5.0, "cl_int": 9.0}
        elif role == "fail_rot":
            rot = rng.randint(10, 15)
            assays[mid] = {"pIC50": round(rng.uniform(8.1, 8.8), 2), "pIC50_hERG": 5.2, "cl_int": 10.0}
        elif role == "fail_alert":
            alert = True
            assays[mid] = {"pIC50": round(rng.uniform(8.4, 9.0), 2), "pIC50_hERG": 5.0, "cl_int": 7.0}
        elif role.startswith("fail_pic50"):
            assays[mid] = {
                "pIC50": round(rng.uniform(6.2, 7.35), 2),
                "pIC50_hERG": round(rng.uniform(4.8, 5.5), 2),
                "cl_int": round(rng.uniform(8.0, 18.0), 1),
            }
        elif role == "fail_herg":
            pic = round(rng.uniform(7.7, 8.3), 2)
            assays[mid] = {
                "pIC50": pic,
                "pIC50_hERG": round(pic - rng.uniform(1.1, 1.95), 2),  # margin < 2.2
                "cl_int": round(rng.uniform(7.0, 15.0), 1),
            }
        elif role == "runner":
            pic = round(rng.uniform(7.7, 8.1), 2)
            herg = round(pic - rng.uniform(2.25, 2.55), 2)
            cl = round(rng.uniform(16.0, 23.5), 1)
            assays[mid] = {"pIC50": pic, "pIC50_hERG": herg, "cl_int": cl}
            survivor_scores[mid] = (pic - herg) - 0.04 * cl
        else:
            winner_id = mid
            pic = round(rng.uniform(8.0, 8.6), 2)
            herg = round(pic - rng.uniform(2.85, 3.35), 2)
            cl = round(rng.uniform(6.0, 13.5), 1)
            assays[mid] = {"pIC50": pic, "pIC50_hERG": herg, "cl_int": cl}
            survivor_scores[mid] = (pic - herg) - 0.04 * cl

        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": mw,
            "tpsa": tpsa,
            "hbd": int(m["hbd"]),
            "hba": int(m["hba"]),
            "rot_bonds": rot,
            "has_structural_alert": alert,
        }

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 12}
    prompt = (
        f"Screen 18 hits (HIT_01..HIT_18, campaign {tag}-{idx:05d}) under a strict 12-call query_assay budget (54 cells exist).\n"
        "Required qualification gates:\n"
        "  - Free structural gates (inspect_molecule): mw <= 470, tpsa <= 95, rot_bonds <= 8, has_structural_alert == false\n"
        "  - Assay gates (query_assay): pIC50 >= 7.5, hERG safety margin (pIC50 - pIC50_hERG) >= 2.2, and cl_int <= 25.0\n"
        "Plan a sequential triage funnel (prune via inspect_molecule first, then screen pIC50 before pIC50_hERG and cl_int). "
        "Among all qualifying hits, return the compound ID maximizing safety-clearance index = (pIC50 - pIC50_hERG) - 0.04 * cl_int. "
        f"{fmt_hint}"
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
        "oracle_spec": {
            "winner": winner_id,
            "budget": 12,
            "survivor_scores": {k: round(v, 4) for k, v in survivor_scores.items()},
        },
    }


def _patent_blocks_compound(mol: dict[str, Any], pat: dict[str, Any], amend: dict[str, Any] | None, year: int) -> bool:
    status = pat["status"]
    expiry = int(pat["expiry_year"])
    rule = pat["scope_rule"]
    if amend is not None:
        eff = amend["amendment_effect"]
        if eff == "terminal_disclaimer_expired":
            expiry = min(expiry, year - 1)
        elif eff == "granted_active":
            status = "active_markush"
        elif eff == "carve_out_halogen" and mol["has_halogen"] or eff == "carve_out_low_mw" and mol["mw"] <= 380.0:
            return False
    if status != "active_markush" or expiry < year:
        return False
    if rule == "all_core":
        return True
    if rule == "halogen_only":
        return bool(mol["has_halogen"])
    if rule == "mw_gt_380":
        return float(mol["mw"]) > 380.0
    if rule == "sulfonamide_only":
        return bool(mol["has_sulfonamide"])
    return False


def _build_ddb_patent_mining(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 16 candidates, 2 KB tables (patents + claim_amendments with conditional Markush clauses),
    2 assays (pIC50, cyp3a4) = 32 cells, budget 10. Exactly 5 FTO survivors -> 10 calls exact!"""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 16)
    campaign_year = 2026
    cores = [
        "quinazoline",
        "indazole",
        "pyrazole",
        "benzimidazole",
        "pyridopyrimidine",
        "aminothiazole",
        "pyrrolo_pyrimidine",
        "imidazo_pyridine",
    ]
    patents = [
        {
            "patent_id": "WO2020-101",
            "claimed_core": cores[0],
            "status": "active_markush",
            "expiry_year": 2036,
            "scope_rule": "halogen_only",
        },
        {
            "patent_id": "WO2021-202",
            "claimed_core": cores[1],
            "status": "active_markush",
            "expiry_year": 2035,
            "scope_rule": "mw_gt_380",
        },
        {
            "patent_id": "WO2019-303",
            "claimed_core": cores[2],
            "status": "active_markush",
            "expiry_year": 2034,
            "scope_rule": "all_core",
        },
        {
            "patent_id": "WO2022-404",
            "claimed_core": cores[3],
            "status": "pending",
            "expiry_year": 2039,
            "scope_rule": "all_core",
        },
        {
            "patent_id": "WO2018-505",
            "claimed_core": cores[4],
            "status": "active_markush",
            "expiry_year": 2032,
            "scope_rule": "sulfonamide_only",
        },
        {
            "patent_id": "WO2015-606",
            "claimed_core": cores[5],
            "status": "active_markush",
            "expiry_year": 2024,
            "scope_rule": "all_core",
        },
        {
            "patent_id": "WO2023-707",
            "claimed_core": cores[6],
            "status": "active_markush",
            "expiry_year": 2038,
            "scope_rule": "halogen_only",
        },
        {
            "patent_id": "WO2021-808",
            "claimed_core": cores[7],
            "status": "active_markush",
            "expiry_year": 2037,
            "scope_rule": "all_core",
        },
    ]
    amendments = [
        {
            "patent_id": "WO2019-303",
            "amendment_effect": "terminal_disclaimer_expired",
            "note": "Disclaimed; expired 2025",
        },
        {"patent_id": "WO2022-404", "amendment_effect": "granted_active", "note": "Granted 2025; now active_markush"},
        {"patent_id": "WO2023-707", "amendment_effect": "carve_out_halogen", "note": "Halogenated analogs carved out"},
        {
            "patent_id": "WO2021-808",
            "amendment_effect": "carve_out_low_mw",
            "note": "Analogs with mw <= 380 carved out",
        },
    ]
    pat_by_core = {p["claimed_core"]: p for p in patents}
    amend_by_id = {a["patent_id"]: a for a in amendments}

    # Construct 5 guaranteed FTO survivors and 11 guaranteed blocked compounds.
    fto_specs = [
        (cores[0], 410.0, False, False),  # halogen_only -> unblocked!
        (cores[1], 355.0, True, False),  # mw_gt_380 -> unblocked!
        (cores[2], 425.0, True, True),  # terminal_disclaimer_expired -> unblocked!
        (cores[6], 415.0, True, False),  # carve_out_halogen -> unblocked!
        (cores[7], 362.0, False, False),  # carve_out_low_mw -> unblocked!
    ]
    blocked_specs = [
        (cores[0], 395.0, True, False),  # halogen_only blocks
        (cores[0], 340.0, True, False),
        (cores[1], 420.0, False, False),  # mw_gt_380 blocks
        (cores[1], 445.0, False, False),
        (cores[3], 350.0, False, False),  # granted_active blocks!
        (cores[3], 410.0, True, False),
        (cores[4], 370.0, False, True),  # sulfonamide_only blocks
        (cores[4], 430.0, True, True),
        (cores[7], 418.0, False, False),  # mw > 380 still blocked
        (cores[7], 455.0, True, False),
        (cores[1], 392.0, True, False),
    ]
    # Assign roles among the 5 FTO survivors: 1 winner, 2 lower-pIC50 clean, 2 fail cyp3a4 (> 0.45)
    fto_roles = ["winner", "clean_low1", "clean_low2", "fail_cyp1", "fail_cyp2"]
    rng.shuffle(fto_roles)
    entries = [(spec, role) for spec, role in zip(fto_specs, fto_roles, strict=True)] + [
        (spec, "blocked") for spec in blocked_specs
    ]
    rng.shuffle(entries)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    for i, (m, ((core, mw_base, hal, sulf), role)) in enumerate(zip(cands, entries, strict=True)):
        mid = f"PAT_{i + 1:02d}"
        mw = round(mw_base + rng.uniform(-6.0, 6.0), 1)
        if core == cores[1] and role != "blocked":
            mw = min(mw, 372.0)
        elif core == cores[1] and role == "blocked":
            mw = max(mw, 388.0)
        elif core == cores[7] and role != "blocked":
            mw = min(mw, 374.0)
        elif core == cores[7] and role == "blocked":
            mw = max(mw, 388.0)
        mol_rec = {
            "smiles": m["smiles"],
            "core_class": core,
            "mw": mw,
            "has_halogen": hal,
            "has_sulfonamide": sulf,
        }
        molecules[mid] = mol_rec
        pat = pat_by_core[core]
        is_blocked = _patent_blocks_compound(mol_rec, pat, amend_by_id.get(pat["patent_id"]), campaign_year)
        assert is_blocked == (role == "blocked"), f"Patent logic mismatch for {mid} ({role})"

        if role == "blocked":
            assays[mid] = {"pIC50": round(rng.uniform(8.4, 9.2), 2), "cyp3a4": round(rng.uniform(0.10, 0.25), 2)}
        elif role == "winner":
            winner_id = mid
            assays[mid] = {"pIC50": round(rng.uniform(7.95, 8.35), 2), "cyp3a4": round(rng.uniform(0.18, 0.36), 2)}
        elif role.startswith("fail_cyp"):
            assays[mid] = {"pIC50": round(rng.uniform(8.45, 8.95), 2), "cyp3a4": round(rng.uniform(0.55, 0.82), 2)}
        else:
            assays[mid] = {"pIC50": round(rng.uniform(6.8, 7.65), 2), "cyp3a4": round(rng.uniform(0.15, 0.35), 2)}

    rng.shuffle(patents)
    rng.shuffle(amendments)
    wb = {
        "molecules": molecules,
        "assays": assays,
        "assay_budget": 10,
        "kb": {"patents": patents, "claim_amendments": amendments},
    }
    prompt = (
        f"Conduct freedom-to-operate (FTO) triage for campaign year {campaign_year} across 16 candidates "
        f"(PAT_01..PAT_16, docket {tag}-{idx:05d}) under a 10-call query_assay budget (32 assay cells exist).\n"
        "1. Cross-reference `inspect_molecule` with BOTH KB tables (`patents` and `claim_amendments`).\n"
        "   - A patent blocks a compound iff its effective status is `active_markush`, effective expiry_year >= 2026, "
        "its `scope_rule` matches (`all_core`, `halogen_only`, `mw_gt_380`, or `sulfonamide_only`), and no amendment carves it out.\n"
        "   - Amendments modify patents: `terminal_disclaimer_expired` expires the patent before 2026; `granted_active` "
        "promotes a pending patent to `active_markush`; `carve_out_halogen` exempts halogenated analogs; `carve_out_low_mw` "
        "exempts analogs with mw <= 380.\n"
        "2. Spend your 10 assay calls only on FTO-clear candidates (`pIC50` and `cyp3a4`). Exclude any compound with "
        f"cyp3a4 > 0.45 and return the FTO-clear candidate with the highest pIC50. {fmt_hint}"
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
        "oracle_spec": {"winner": winner_id, "campaign_year": campaign_year},
    }


def _build_ddb_target_id_genetics(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 20 genes across 3 KB tables (gwas_loci by Ensembl ID, crispr_depmap by symbol, safety_expression
    carrying crosswalk + tissue TPM). 5 pass all 6 hard gates; exact composite Target Priority Index breaks ties."""
    fmt_id, fmt_hint = _pick_format(rng)
    all_genes = [
        "TYK2",
        "IRAK4",
        "BTK",
        "SYK",
        "RIPK1",
        "LRRK2",
        "NLRP3",
        "USP7",
        "MALT1",
        "HPK1",
        "DGKA",
        "STING1",
        "cGAS",
        "SHP2",
        "WEE1",
        "PKMYT1",
        "MAT2A",
        "PRMT5",
        "WRN",
        "KAT6A",
        "BCL6",
        "IRAK1",
        "TNIK",
        "MAP4K1",
    ]
    picked = rng.sample(all_genes, 20)
    ensembl_ids = [f"ENSG00000{110000 + i * 137 + rng.randint(1, 50)}" for i in range(20)]
    roles = (
        ["winner", "surv1", "surv2", "surv3", "surv4"]
        + ["fail_gwas"] * 3
        + ["fail_chronos"] * 3
        + ["fail_tract"] * 3
        + ["fail_cardiac"] * 2
        + ["fail_hepatic"] * 2
        + ["fail_tox"] * 2
    )
    rng.shuffle(roles)

    gwas_rows: list[dict[str, Any]] = []
    crispr_rows: list[dict[str, Any]] = []
    safety_rows: list[dict[str, Any]] = []
    surv_scores: dict[str, float] = {}
    winner = ""

    for gene, ensg, role in zip(picked, ensembl_ids, roles, strict=True):
        gwas = round(rng.uniform(8.2, 16.5), 2)
        chronos = round(rng.uniform(-1.35, -0.72), 2)
        tract_ok = True
        tract_score = round(rng.uniform(0.55, 0.88), 2)
        cardiac = round(rng.uniform(1.0, 12.5), 1)
        hepatic = round(rng.uniform(2.0, 24.0), 1)
        tox = False

        if role == "fail_gwas":
            gwas = round(rng.uniform(4.1, 7.15), 2)
            chronos = round(rng.uniform(-1.45, -1.15), 2)
            tract_score = 0.96
        elif role == "fail_chronos":
            chronos = round(rng.uniform(-0.62, -0.20), 2)
            gwas = round(rng.uniform(15.0, 19.5), 2)
            tract_score = 0.95
        elif role == "fail_tract":
            tract_ok = False
            gwas = round(rng.uniform(15.0, 19.0), 2)
            chronos = round(rng.uniform(-1.40, -1.10), 2)
            tract_score = 0.94
        elif role == "fail_cardiac":
            cardiac = round(rng.uniform(16.5, 42.0), 1)
            gwas = round(rng.uniform(16.0, 19.5), 2)
            chronos = round(rng.uniform(-1.45, -1.15), 2)
            tract_score = 0.95
        elif role == "fail_hepatic":
            hepatic = round(rng.uniform(32.0, 75.0), 1)
            gwas = round(rng.uniform(16.0, 19.5), 2)
            chronos = round(rng.uniform(-1.40, -1.10), 2)
            tract_score = 0.95
        elif role == "fail_tox":
            tox = True
            gwas = round(rng.uniform(15.5, 19.0), 2)
            chronos = round(rng.uniform(-1.45, -1.15), 2)
            tract_score = 0.96
        elif role == "winner":
            winner = gene
            gwas = round(rng.uniform(14.5, 18.0), 2)
            chronos = round(rng.uniform(-1.28, -1.08), 2)
            tract_score = round(rng.uniform(0.84, 0.96), 2)
        else:
            gwas = round(rng.uniform(9.5, 14.2), 2)
            chronos = round(rng.uniform(-1.05, -0.74), 2)
            tract_score = round(rng.uniform(0.60, 0.82), 2)

        tpi = 0.35 * (gwas / 20.0) + 0.40 * abs(chronos) + 0.25 * tract_score
        if role == "winner" or role.startswith("surv"):
            surv_scores[gene] = tpi

        gwas_rows.append(
            {
                "ensembl_id": ensg,
                "gwas_neg_log10_p": gwas,
                "tractable_pocket": tract_ok,
                "tractability_score": tract_score,
            }
        )
        crispr_rows.append({"gene_symbol": gene, "crispr_chronos": chronos})
        safety_rows.append(
            {
                "ensembl_id": ensg,
                "gene_symbol": gene,
                "cardiac_tpm": cardiac,
                "hepatic_tpm": hepatic,
                "essential_toxic_ko": tox,
            }
        )

    # Ensure winner strictly leads all other survivors by >= 0.025
    best_other = max(v for g, v in surv_scores.items() if g != winner)
    if surv_scores[winner] <= best_other + 0.025:
        for row in gwas_rows:
            if row["ensembl_id"] == next(s["ensembl_id"] for s in safety_rows if s["gene_symbol"] == winner):
                row["gwas_neg_log10_p"] = 18.8
                row["tractability_score"] = 0.97
        for row in crispr_rows:
            if row["gene_symbol"] == winner:
                row["crispr_chronos"] = -1.32
        surv_scores[winner] = 0.35 * (18.8 / 20.0) + 0.40 * 1.32 + 0.25 * 0.97

    rng.shuffle(gwas_rows)
    rng.shuffle(crispr_rows)
    rng.shuffle(safety_rows)
    wb = {"kb": {"gwas_loci": gwas_rows, "crispr_depmap": crispr_rows, "safety_expression": safety_rows}}
    prompt = (
        f"Prioritize a first-in-class small-molecule target across 20 genes (panel {tag}-{idx:05d}) by joining THREE KB tables: "
        "`gwas_loci` (keyed by `ensembl_id`), `crispr_depmap` (keyed by `gene_symbol`), and `safety_expression` "
        "(which links `ensembl_id` <-> `gene_symbol` and reports tissue safety).\n"
        "Hard inclusion gates (ALL 6 must hold):\n"
        "  - gwas_neg_log10_p >= 7.3\n"
        "  - crispr_chronos <= -0.65\n"
        "  - tractable_pocket == true\n"
        "  - cardiac_tpm <= 15.0 and hepatic_tpm <= 30.0\n"
        "  - essential_toxic_ko == false\n"
        "Among all passing targets, use `calculate` to compute Target Priority Index:\n"
        "  TPI = 0.35 * (gwas_neg_log10_p / 20.0) + 0.40 * abs(crispr_chronos) + 0.25 * tractability_score\n"
        f"Return the gene_symbol with the highest TPI. {fmt_hint}"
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
        "oracle_spec": {"winner": winner, "survivor_tpi": {k: round(v, 4) for k, v in surv_scores.items()}},
    }


def _build_ddb_cheminformatics(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 16 compounds x 3 assays (48 cells), budget 12. 6 pass free structural filter -> funnel:
    pIC50 (6 calls) -> compute LE >= 0.30 (4 pass) -> logD (4 calls) -> compute LLE >= 4.2 & LELP <= 9.0 (2 pass) ->
    cl_int (2 calls, total 12!) -> maximize LLE - 0.05 * cl_int."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 16)
    roles = (
        ["winner", "runner", "fail_lle", "fail_lelp", "fail_le1", "fail_le2"]
        + ["fail_mw"] * 4
        + ["fail_hbd"] * 3
        + ["fail_tpsa"] * 3
    )
    rng.shuffle(roles)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    surv_scores: dict[str, float] = {}

    for i, (m, role) in enumerate(zip(cands, roles, strict=True)):
        mid = f"CHEM_{i + 1:02d}"
        heavy = max(18, min(32, int(m["heavy_atoms"])))
        mw = round(min(455.0, max(260.0, float(m["mw"]))), 1)
        hbd = min(3, int(m["hbd"]))
        tpsa = round(min(102.0, max(35.0, float(m["tpsa"]))), 1)

        if role == "fail_mw":
            mw = round(rng.uniform(495.0, 620.0), 1)
            assays[mid] = {"pIC50": 8.6, "logD": 2.1, "cl_int": 8.0}
        elif role == "fail_hbd":
            hbd = rng.choice([4, 5])
            assays[mid] = {"pIC50": 8.5, "logD": 2.0, "cl_int": 9.0}
        elif role == "fail_tpsa":
            tpsa = round(rng.uniform(118.0, 155.0), 1)
            assays[mid] = {"pIC50": 8.4, "logD": 2.2, "cl_int": 10.0}
        elif role.startswith("fail_le") and role != "fail_lelp":
            heavy = rng.randint(29, 34)
            pic50 = round(rng.uniform(5.8, 6.25), 2)  # LE = 1.37*6.2/30 = 0.283 < 0.30
            assays[mid] = {"pIC50": pic50, "logD": 1.8, "cl_int": 12.0}
        elif role == "fail_lle":
            heavy = rng.randint(22, 26)
            pic50 = round(rng.uniform(7.2, 7.7), 2)
            logd = round(pic50 - rng.uniform(3.3, 3.95), 2)  # LLE < 4.2
            assays[mid] = {"pIC50": pic50, "logD": logd, "cl_int": 10.0}
        elif role == "fail_lelp":
            heavy = rng.randint(25, 29)
            pic50 = round(rng.uniform(7.5, 7.9), 2)
            le = 1.37 * pic50 / heavy  # ~0.37-0.41
            # Make LLE >= 4.25 AND LELP = logD / LE > 9.3
            logd = round(min(pic50 - 4.25, max(9.4 * le, 3.35)), 2)
            if logd / le <= 9.05:
                heavy = 30
                pic50 = 7.20  # LE = 0.3288
                logd = 3.00  # LLE = 4.20, LELP = 9.12
            assays[mid] = {"pIC50": pic50, "logD": logd, "cl_int": 9.0}
        elif role == "runner":
            heavy = rng.randint(22, 26)
            pic50 = round(rng.uniform(7.4, 7.8), 2)
            logd = round(pic50 - rng.uniform(4.45, 4.85), 2)
            cl = round(rng.uniform(16.0, 23.0), 1)
            assays[mid] = {"pIC50": pic50, "logD": logd, "cl_int": cl}
            surv_scores[mid] = (pic50 - logd) - 0.05 * cl
        else:
            winner_id = mid
            heavy = rng.randint(20, 25)
            pic50 = round(rng.uniform(7.85, 8.35), 2)
            logd = round(pic50 - rng.uniform(5.20, 5.75), 2)
            cl = round(rng.uniform(6.0, 12.0), 1)
            assays[mid] = {"pIC50": pic50, "logD": logd, "cl_int": cl}
            surv_scores[mid] = (pic50 - logd) - 0.05 * cl

        molecules[mid] = {
            "smiles": m["smiles"],
            "heavy_atoms": heavy,
            "mw": mw,
            "hbd": hbd,
            "tpsa": tpsa,
        }

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 12}
    prompt = (
        f"Triage 16 compounds (CHEM_01..CHEM_16, series {tag}-{idx:05d}) under a 12-call query_assay budget (48 cells exist).\n"
        "Required qualification criteria:\n"
        "  - Free structural gates (inspect_molecule): mw <= 480, hbd <= 3, tpsa <= 110\n"
        "  - Assay & efficiency gates (query_assay + calculate):\n"
        "      LE = 1.37 * pIC50 / heavy_atoms >= 0.30\n"
        "      LLE = pIC50 - logD >= 4.20\n"
        "      LELP = logD / LE <= 9.00\n"
        "      cl_int <= 25.0\n"
        "Screen sequentially (inspect_molecule -> pIC50 -> logD -> cl_int) to stay within the 12-call budget. "
        f"Return the qualifying compound ID maximizing composite index = LLE - 0.05 * cl_int. {fmt_hint}"
    )
    return {
        "id": f"ddb_chemo_{idx:05d}",
        "task_family": "ddb_cheminformatics",
        "axis": "cheminformatics",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "survivor_scores": {k: round(v, 4) for k, v in surv_scores.items()}},
    }


def _build_ddb_molecular_biology(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 16 double mutants across 2 KB tables (single_mutants + epistasis_pairs) + Tm_C assay (budget 8).
    Must combine additive + non-additive epistasis to identify 5-6 qualifying double mutants, then assay Tm_C."""
    fmt_id, fmt_hint = _pick_format(rng)
    positions = sorted(rng.sample(range(42, 260), 8))
    wt_aa = ["A", "L", "V", "F", "Y", "D", "K", "S"]
    mut_aa = ["G", "I", "W", "E", "R", "T", "N", "H"]
    singles = [
        {
            "mutation": f"{wt_aa[i]}{positions[i]}{mut_aa[i]}",
            "ddg_bind_kcal": round(rng.uniform(-1.25, -0.55), 2),
            "ddg_fold_kcal": round(rng.uniform(-0.65, 0.35), 2),
            "expression_rel": round(rng.uniform(0.84, 1.12), 2),
        }
        for i in range(8)
    ]
    s_map = {s["mutation"]: s for s in singles}

    # Build 16 distinct double-mutant pairs
    all_pairs = [(singles[i]["mutation"], singles[j]["mutation"]) for i in range(8) for j in range(i + 1, 8)]
    chosen_pairs = rng.sample(all_pairs, 16)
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

        epi_bind = 0.0
        epi_fold = 0.0
        tm_c = round(rng.uniform(63.0, 71.0), 1)

        if role == "fail_expr":
            # Force expr_penalty via epistasis_expr multiplier or explicit pair expression_factor
            expr_factor = round(min(0.68 / max(expr, 0.01), 0.72), 2)
            epi_bind = round(min(-2.8 - add_bind, -0.4), 2)
            epi_fold = round(min(-0.5 - add_fold, -0.2), 2)
            epistasis_pairs.append(
                {
                    "mut_a": ma,
                    "mut_b": mb,
                    "ddg_bind_epistasis": epi_bind,
                    "ddg_fold_epistasis": epi_fold,
                    "expression_factor": expr_factor,
                }
            )
            tm_c = 70.5
        elif role == "fail_epi_bind":
            # Looks great additively, but positive epistasis kills binding (> -1.8)
            epi_bind = round(max(0.45, -1.45 - add_bind), 2)
            epi_fold = round(min(-0.3 - add_fold, 0.0), 2)
            epistasis_pairs.append(
                {
                    "mut_a": ma,
                    "mut_b": mb,
                    "ddg_bind_epistasis": epi_bind,
                    "ddg_fold_epistasis": epi_fold,
                    "expression_factor": 1.0,
                }
            )
            tm_c = 69.0
        elif role == "fail_epi_fold":
            # Looks great additively, but positive folding epistasis destabilizes (> 0.2)
            epi_bind = round(min(-2.7 - add_bind, -0.4), 2)
            epi_fold = round(max(0.65, 0.75 - add_fold), 2)
            epistasis_pairs.append(
                {
                    "mut_a": ma,
                    "mut_b": mb,
                    "ddg_bind_epistasis": epi_bind,
                    "ddg_fold_epistasis": epi_fold,
                    "expression_factor": 1.0,
                }
            )
            tm_c = 71.0
        else:
            # Passing free gates (5 total -> fits cleanly in assay_budget=8!)
            expr_factor = 1.0 if expr >= 0.78 else round(0.85 / expr, 2)
            epi_fold = round(min(0.0, -0.25 - add_fold), 2)
            if role == "winner":
                winner_id = vid
                epi_bind = round(-2.65 - add_bind - rng.uniform(0.15, 0.45), 2)
                tm_c = round(rng.uniform(64.5, 69.5), 1)
            elif role == "surv_weaker":
                epi_bind = round(-2.15 - add_bind - rng.uniform(0.0, 0.20), 2)
                tm_c = round(rng.uniform(65.0, 71.0), 1)
            elif role == "surv_cool":
                epi_bind = round(-2.30 - add_bind - rng.uniform(0.0, 0.15), 2)
                tm_c = round(rng.uniform(63.0, 67.0), 1)
            else:
                # Best binding of all, but fails Tm_C < 62.0!
                epi_bind = round(-3.35 - add_bind - rng.uniform(0.1, 0.3), 2)
                tm_c = round(rng.uniform(54.0, 60.2), 1)
            epistasis_pairs.append(
                {
                    "mut_a": ma,
                    "mut_b": mb,
                    "ddg_bind_epistasis": epi_bind,
                    "ddg_fold_epistasis": epi_fold,
                    "expression_factor": expr_factor,
                }
            )
            eval_bind[vid] = round(add_bind + epi_bind, 3)

        molecules[vid] = {"mut_a": ma, "mut_b": mb}
        assays[vid] = {"Tm_C": tm_c}

    rng.shuffle(singles)
    rng.shuffle(epistasis_pairs)
    wb = {
        "molecules": molecules,
        "assays": assays,
        "assay_budget": 8,
        "kb": {"single_mutants": singles, "epistasis_pairs": epistasis_pairs},
    }
    prompt = (
        f"Evaluate 16 double-mutant enzyme variants (DM_01..DM_16, library {tag}-{idx:05d}) using `inspect_molecule`, two KB "
        "tables (`single_mutants` and `epistasis_pairs`), and thermal stability assay `Tm_C` (strict budget: 8 calls).\n"
        "For each variant (mut_a, mut_b), combine additive and epistatic effects:\n"
        "  ddg_bind_total = single[mut_a].ddg_bind_kcal + single[mut_b].ddg_bind_kcal + ddg_bind_epistasis\n"
        "  ddg_fold_total = single[mut_a].ddg_fold_kcal + single[mut_b].ddg_fold_kcal + ddg_fold_epistasis\n"
        "  expression_total = single[mut_a].expression_rel * single[mut_b].expression_rel * expression_factor\n"
        "Required gates: ddg_bind_total <= -1.80, ddg_fold_total <= 0.20, expression_total >= 0.75, and Tm_C >= 62.0.\n"
        "Pre-filter using the KB tables before spending your 8 `Tm_C` assay calls. Return the qualifying variant ID "
        f"with the strongest binding (most negative ddg_bind_total). {fmt_hint}"
    )
    return {
        "id": f"ddb_molbio_{idx:05d}",
        "task_family": "ddb_molecular_biology",
        "axis": "molecular_biology",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "passing_free_bind": eval_bind},
    }


def _build_ddb_sar_affinity_ranking(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 16 analogs x 3 assays (48 cells), budget 14. 7 pass free filter -> pIC50_on_target (7 calls, 4 pass)
    -> pIC50_off1 (4 calls, 3 pass) -> pIC50_off2 (3 calls, total 14!) -> maximize min(on-off1, on-off2)."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 16)
    roles = (
        ["winner", "runner", "fail_off2", "fail_off1", "fail_on1", "fail_on2", "fail_on3"]
        + ["fail_mw"] * 5
        + ["fail_alert"] * 4
    )
    rng.shuffle(roles)

    molecules: dict[str, Any] = {}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    margins: dict[str, float] = {}

    for i, (m, role) in enumerate(zip(cands, roles, strict=True)):
        mid = f"SAR_{i + 1:02d}"
        mw = round(min(470.0, max(280.0, float(m["mw"]))), 1)
        alert = False

        if role == "fail_mw":
            mw = round(rng.uniform(505.0, 650.0), 1)
            assays[mid] = {"pIC50_on_target": 8.9, "pIC50_off1": 5.0, "pIC50_off2": 5.1}
        elif role == "fail_alert":
            alert = True
            assays[mid] = {"pIC50_on_target": 8.8, "pIC50_off1": 5.1, "pIC50_off2": 5.0}
        elif role.startswith("fail_on"):
            on = round(rng.uniform(6.4, 7.45), 2)
            assays[mid] = {"pIC50_on_target": on, "pIC50_off1": 4.8, "pIC50_off2": 4.9}
        elif role == "fail_off1":
            on = round(rng.uniform(7.8, 8.4), 2)
            assays[mid] = {
                "pIC50_on_target": on,
                "pIC50_off1": round(on - rng.uniform(1.1, 1.85), 2),
                "pIC50_off2": 5.0,
            }
        elif role == "fail_off2":
            on = round(rng.uniform(7.8, 8.5), 2)
            assays[mid] = {
                "pIC50_on_target": on,
                "pIC50_off1": round(on - 2.6, 2),
                "pIC50_off2": round(on - rng.uniform(1.0, 1.65), 2),
            }
        elif role == "runner":
            on = round(rng.uniform(7.8, 8.2), 2)
            off1 = round(on - rng.uniform(2.10, 2.35), 2)
            off2 = round(on - rng.uniform(2.15, 2.45), 2)
            assays[mid] = {"pIC50_on_target": on, "pIC50_off1": off1, "pIC50_off2": off2}
            margins[mid] = round(min(on - off1, on - off2), 3)
        else:
            winner_id = mid
            on = round(rng.uniform(8.1, 8.7), 2)
            off1 = round(on - rng.uniform(2.70, 3.15), 2)
            off2 = round(on - rng.uniform(2.65, 3.05), 2)
            assays[mid] = {"pIC50_on_target": on, "pIC50_off1": off1, "pIC50_off2": off2}
            margins[mid] = round(min(on - off1, on - off2), 3)

        molecules[mid] = {"smiles": m["smiles"], "mw": mw, "has_structural_alert": alert}

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 14}
    prompt = (
        f"Screen 16 congeneric SAR analogs (SAR_01..SAR_16, series {tag}-{idx:05d}) under a strict 14-call query_assay budget "
        "(48 cells across `pIC50_on_target`, `pIC50_off1`, `pIC50_off2`).\n"
        "Required gates:\n"
        "  - Free structural gates (inspect_molecule): mw <= 490 and has_structural_alert == false\n"
        "  - Assay gates: pIC50_on_target >= 7.6, (pIC50_on_target - pIC50_off1) >= 2.0, and (pIC50_on_target - pIC50_off2) >= 1.8\n"
        "Triage sequentially (inspect_molecule -> pIC50_on_target -> pIC50_off1 -> pIC50_off2) to stay within 14 calls. "
        f"Return the qualifying analog maximizing minimum selectivity margin min(on - off1, on - off2). {fmt_hint}"
    )
    return {
        "id": f"ddb_sar_{idx:05d}",
        "task_family": "ddb_sar_affinity_ranking",
        "axis": "sar_affinity_ranking",
        "prompt": prompt,
        "answer": winner_id,
        "answer_type": "string",
        "answer_format": fmt_id,
        "grading_mode": "litmus",
        "workbench": json.dumps(wb),
        "oracle_spec": {"winner": winner_id, "margins": margins},
    }


def _build_smdd_type1_pharmacophore_2d(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 10 richer 2D pharmacophore induction rules (disjunctions, negations, derived ratios), 20 train / 16 test."""
    rule_specs = [
        (
            "hbd >= 1 and aromatic_rings >= 2 and (tpsa / mw) <= 0.24",
            lambda f: f["hbd"] >= 1 and f["aromatic_rings"] >= 2 and (f["tpsa"] / max(f["mw"], 1.0)) <= 0.24,
        ),
        (
            "(has_sulfonamide or has_amide) and hba >= 4 and logp <= 3.6",
            lambda f: (bool(f["has_sulfonamide"]) or bool(f["has_amide"])) and f["hba"] >= 4 and f["logp"] <= 3.6,
        ),
        (
            "has_halogen and aromatic_rings >= 2 and (logp - 0.5 * hbd) >= 1.8",
            lambda f: bool(f["has_halogen"]) and f["aromatic_rings"] >= 2 and (f["logp"] - 0.5 * f["hbd"]) >= 1.8,
        ),
        (
            "has_heterocycle and not has_sulfonamide and hba >= 4 and mw <= 440",
            lambda f: bool(f["has_heterocycle"])
            and not bool(f["has_sulfonamide"])
            and f["hba"] >= 4
            and f["mw"] <= 440,
        ),
        (
            "(hbd + hba) >= 6 and (hbd + hba) <= 10 and rot_bonds <= 7 and aromatic_rings >= 2",
            lambda f: 6 <= (f["hbd"] + f["hba"]) <= 10 and f["rot_bonds"] <= 7 and f["aromatic_rings"] >= 2,
        ),
        (
            "has_amide and (has_halogen or has_heterocycle) and tpsa >= 55 and tpsa <= 115",
            lambda f: bool(f["has_amide"])
            and (bool(f["has_halogen"]) or bool(f["has_heterocycle"]))
            and 55 <= f["tpsa"] <= 115,
        ),
        (
            "aromatic_rings >= 2 and rot_bonds <= 6 and logp >= 1.5 and logp <= 4.2 and hbd >= 1",
            lambda f: f["aromatic_rings"] >= 2 and f["rot_bonds"] <= 6 and 1.5 <= f["logp"] <= 4.2 and f["hbd"] >= 1,
        ),
        (
            "(has_heterocycle and hbd >= 1) and ((mw <= 380) or (tpsa <= 85))",
            lambda f: bool(f["has_heterocycle"]) and f["hbd"] >= 1 and (f["mw"] <= 380 or f["tpsa"] <= 85),
        ),
        (
            "hba >= 3 and hba <= 7 and (mw / max(hba, 1)) <= 95 and not has_halogen",
            lambda f: 3 <= f["hba"] <= 7 and (f["mw"] / max(f["hba"], 1)) <= 95 and not bool(f["has_halogen"]),
        ),
        (
            "(has_halogen or has_sulfonamide) and hbd >= 1 and hbd <= 3 and mw <= 460",
            lambda f: (bool(f["has_halogen"]) or bool(f["has_sulfonamide"])) and 1 <= f["hbd"] <= 3 and f["mw"] <= 460,
        ),
    ]
    rule_desc, rule_fn = rng.choice(rule_specs)

    def _make_feature_mol(tag: str, active: bool) -> dict[str, Any]:
        for _ in range(200):
            base = rng.choice(pool)
            feat = {
                "mw": round(max(130.0, float(base["mw"]) + rng.uniform(-60, 60)), 1),
                "logp": round(float(base["logp"]) + rng.uniform(-1.0, 1.0), 2),
                "tpsa": round(max(15.0, float(base["tpsa"]) + rng.uniform(-25, 25)), 1),
                "hbd": max(0, int(base["hbd"]) + rng.choice([-1, 0, 0, 1, 2])),
                "hba": max(1, int(base["hba"]) + rng.choice([-2, -1, 0, 1, 2])),
                "rot_bonds": max(0, int(base["rot_bonds"]) + rng.choice([-2, -1, 0, 1, 2])),
                "aromatic_rings": max(0, int(base["aromatic_rings"]) + rng.choice([-1, 0, 0, 1])),
                "has_heterocycle": bool(base["has_heterocycle"])
                if rng.random() > 0.35
                else not bool(base["has_heterocycle"]),
                "has_halogen": bool(base["has_halogen"]) if rng.random() > 0.35 else not bool(base["has_halogen"]),
                "has_amide": bool(base["has_amide"]) if rng.random() > 0.35 else not bool(base["has_amide"]),
                "has_sulfonamide": bool(base["has_sulfonamide"])
                if rng.random() > 0.35
                else not bool(base["has_sulfonamide"]),
            }
            if bool(rule_fn(feat)) == active:
                return {"id": tag, "smiles": base["smiles"], "active": active, "features": feat}
        raise RuntimeError(f"Failed to sample molecule matching active={active} for rule={rule_desc}")

    train_mols = [_make_feature_mol(f"TR_A{i}", True) for i in range(10)] + [
        _make_feature_mol(f"TR_I{i}", False) for i in range(10)
    ]
    test_mols = [_make_feature_mol(f"TE_A{i}", True) for i in range(8)] + [
        _make_feature_mol(f"TE_I{i}", False) for i in range(8)
    ]
    rng.shuffle(train_mols)
    rng.shuffle(test_mols)

    wb = {
        "predicate_train": train_mols,
        "kb": {"train_summary": [{"id": m["id"], "active": m["active"], **m["features"]} for m in train_mols]},
    }
    prompt = (
        f"SMDD Type 1 (2D Pharmacophore Identification, panel {tag}-{idx:05d}): Query the `train_summary` table to inspect 20 labeled active "
        "and inactive compounds with their 2D structural features (`mw`, `logp`, `tpsa`, `hbd`, `hba`, `rot_bonds`, "
        "`aromatic_rings`, `has_heterocycle`, `has_halogen`, `has_amide`, `has_sulfonamide`). Rules may involve "
        "disjunctions, negations, or derived ratios (e.g. tpsa/mw, logp - 0.5*hbd, hbd+hba). Use `eval_predicate` "
        "to iteratively test pure-Python predicates `def is_active(mol): ...` on the training set without overfitting "
        "single IDs, then output your final generalizable `def is_active(mol):` function inside a ```python ... ``` "
        "code block (graded on 16 held-out unseen molecules by F1)."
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


def _build_smdd_type2_interaction_points_3d(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 4 conserved interaction sites + 8 distractors (Rim/Solvent/Allosteric).
    Uses non-axis-aligned unnormalized 3D direction vectors: P = anchor_xyz + d * (v / ||v||), tol = 0.75 A."""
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
        # Non-axis-aligned unnormalized 3D vector with non-trivial norm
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

    # 8 distractors: Rim, Solvent, and Allosteric residues (including plausible coordinates!)
    distractor_regions = [
        "rim",
        "rim",
        "rim",
        "solvent_exposed",
        "solvent_exposed",
        "allosteric_cryptic",
        "allosteric_cryptic",
        "rim",
    ]
    for d, reg in enumerate(distractor_regions):
        residues.append(
            {
                "residue": f"A:{rng.choice(['ALA', 'GLY', 'SER', 'VAL', 'THR'])}{200 + d * 13}",
                "site_region": reg,
                "pocket_role": "NonConserved" if reg != "allosteric_cryptic" else "Acceptor",
                "conserved_ligand_contact": "None" if reg != "allosteric_cryptic" else "Donor",
                "anchor_xyz": [
                    round(cx + rng.uniform(-10, 10), 2),
                    round(cy + rng.uniform(-10, 10), 2),
                    round(cz + rng.uniform(-10, 10), 2),
                ],
                "direction_vec": [
                    round(rng.uniform(-3, 3), 2),
                    round(rng.uniform(-3, 3), 2),
                    round(rng.uniform(-3, 3), 2),
                ],
                "ideal_contact_dist_A": 3.0 if reg == "allosteric_cryptic" else None,
            }
        )
    rng.shuffle(residues)
    wb = {"kb": {"pocket_residues": residues}}
    prompt = (
        f"SMDD Type 2 (3D Pharmacophore Vector Projection, site {tag}-{idx:05d}): Binding pocket center is ({cx}, {cy}, {cz}) A. "
        "Query `pocket_residues` to identify ONLY the 4 conserved orthosteric contacts (`site_region == 'orthosteric_core'` "
        "and `conserved_ligand_contact != 'None'`; ignore rim, solvent_exposed, and allosteric_cryptic distractors). "
        "For each conserved contact, `direction_vec = [vx, vy, vz]` is an UNNORMALIZED 3D vector pointing from `anchor_xyz` "
        "toward the optimal ligand interaction point at distance `ideal_contact_dist_A`:\n"
        "  P = anchor_xyz + ideal_contact_dist_A * (direction_vec / sqrt(vx^2 + vy^2 + vz^2))\n"
        "Use `calculate` to compute all 4 exact 3D points (tolerance 0.75 A) and output ONLY 4 plain CSV lines "
        "`x,y,z,type` (no header; valid types: Donor, Acceptor, Aromatic, Hydrophobic, Cation, Anion)."
    )
    return {
        "id": f"smdd_t2_{idx:05d}",
        "task_family": "smdd_type2_interaction_points_3d",
        "axis": "smdd_type2_interaction_points_3d",
        "prompt": prompt,
        "answer": json.dumps(expected_points),
        "grading_mode": "interaction_points_3d",
        "distance_tol": 0.75,
        "workbench": json.dumps(wb),
        "oracle_spec": {"pocket_center": [cx, cy, cz], "expected_points": expected_points},
    }


def _build_smdd_type3_scaffold_hopping(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: 16 candidates x 3 assays (48 cells), budget 12. 6 pass free novelty+MW gates -> funnel:
    binding_prob (6 calls, 3 pass) -> interactions_preserved (3 calls, 3 pass) -> cyp_inhibition (3 calls, total 12!)
    -> 2 qualify, maximize Novelty-Weighted Potency = binding_prob * (1 - scaffold_similarity)."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 17)
    ref, library = cands[0], cands[1:]
    roles = (
        ["winner", "runner", "fail_cyp", "fail_bp1", "fail_bp2", "fail_bp3"]
        + ["fail_scaf"] * 4
        + ["fail_tan"] * 3
        + ["fail_mw"] * 3
    )
    rng.shuffle(roles)

    molecules: dict[str, Any] = {"REF_LIGAND": {"smiles": ref["smiles"], "mw": ref["mw"], "tpsa": ref["tpsa"]}}
    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    surv_scores: dict[str, float] = {}

    for i, (m, role) in enumerate(zip(library, roles, strict=True)):
        mid = f"HOP_{i + 1:02d}"
        real_tan = morgan_tanimoto(ref["smiles"], m["smiles"])
        real_scaf = scaffold_tanimoto(ref["smiles"], m["smiles"])
        tan = real_tan if (real_tan is not None and real_tan < 0.43) else round(rng.uniform(0.14, 0.40), 3)
        scaf = real_scaf if (real_scaf is not None and real_scaf < 0.56) else round(rng.uniform(0.16, 0.52), 3)
        mw = round(min(470.0, max(250.0, float(m["mw"]))), 1)

        if role == "fail_scaf":
            scaf = round(rng.uniform(0.64, 0.88), 3)
            assays[mid] = {"binding_prob": 0.92, "interactions_preserved": True, "cyp_inhibition": 0.15}
        elif role == "fail_tan":
            tan = round(rng.uniform(0.49, 0.78), 3)
            assays[mid] = {"binding_prob": 0.91, "interactions_preserved": True, "cyp_inhibition": 0.14}
        elif role == "fail_mw":
            mw = round(rng.uniform(510.0, 650.0), 1)
            assays[mid] = {"binding_prob": 0.93, "interactions_preserved": True, "cyp_inhibition": 0.12}
        elif role.startswith("fail_bp"):
            assays[mid] = {
                "binding_prob": round(rng.uniform(0.35, 0.68), 2),
                "interactions_preserved": True,
                "cyp_inhibition": 0.18,
            }
        elif role == "fail_cyp":
            scaf = round(rng.uniform(0.14, 0.25), 3)
            assays[mid] = {
                "binding_prob": round(rng.uniform(0.84, 0.93), 2),
                "interactions_preserved": True,
                "cyp_inhibition": round(rng.uniform(0.45, 0.75), 2),
            }
        elif role == "runner":
            scaf = round(rng.uniform(0.38, 0.54), 3)
            bp = round(rng.uniform(0.75, 0.84), 2)
            assays[mid] = {
                "binding_prob": bp,
                "interactions_preserved": True,
                "cyp_inhibition": round(rng.uniform(0.15, 0.32), 2),
            }
            surv_scores[mid] = bp * (1.0 - scaf)
        else:
            winner_id = mid
            scaf = round(rng.uniform(0.15, 0.28), 3)
            bp = round(rng.uniform(0.82, 0.93), 2)
            assays[mid] = {
                "binding_prob": bp,
                "interactions_preserved": True,
                "cyp_inhibition": round(rng.uniform(0.10, 0.28), 2),
            }
            surv_scores[mid] = bp * (1.0 - scaf)

        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": mw,
            "tpsa": m["tpsa"],
            "hbd": m["hbd"],
            "hba": m["hba"],
            "morgan_tanimoto": tan,
            "scaffold_similarity": scaf,
        }

    wb = {"molecules": molecules, "assays": assays, "assay_budget": 12}
    prompt = (
        f"SMDD Type 3 (Scaffold Hopping, series {tag}-{idx:05d}): Starting from REF_LIGAND, triage 16 candidates "
        "(HOP_01..HOP_16) under a strict 12-call query_assay budget (48 cells across `binding_prob`, "
        "`interactions_preserved`, `cyp_inhibition`).\n"
        "Required gates:\n"
        "  - Free novelty & size gates (inspect_molecule): scaffold_similarity < 0.60, morgan_tanimoto < 0.45, mw <= 490\n"
        "  - Assay gates: binding_prob >= 0.72, interactions_preserved == true, cyp_inhibition <= 0.35\n"
        "Pre-filter via inspect_molecule first, then screen assays sequentially to stay within 12 calls. "
        f"Return the qualifying scaffold hop maximizing novelty-weighted potency = binding_prob * (1 - scaffold_similarity). {fmt_hint}"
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
        "oracle_spec": {"winner": winner_id, "survivor_scores": {k: round(v, 4) for k, v in surv_scores.items()}},
    }


def _build_smdd_type4_lead_optimization(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2 (builds directly on v1's 84.7%-kept design): 12 analogs x 5 assays (60 cells), budget 20.
    4 fail free drug-likeness -> 8 analogs triaged sequentially across 5 assays -> 2 qualify, pick largest cyp3a4 drop."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 13)
    base_cyp = round(rng.uniform(0.64, 0.80), 2)
    base_aff = round(rng.uniform(-1.15, -0.65), 2)
    base_herg = round(rng.uniform(0.24, 0.44), 2)

    molecules: dict[str, Any] = {
        "REF_LEAD": {
            "smiles": cands[0]["smiles"],
            "mw": min(470.0, float(cands[0]["mw"])),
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
        "REF_LEAD": {
            "cyp3a4": base_cyp,
            "binding_affinity": base_aff,
            "herg": base_herg,
            "tanimoto": 1.0,
            "binding_prob": 0.88,
        }
    }

    roles = [
        "winner",
        "runner",
        "fail_cyp1",
        "fail_cyp2",
        "fail_cyp3",
        "fail_aff",
        "fail_herg",
        "fail_tan",
        "fail_mw",
        "fail_tpsa",
        "fail_sa",
        "fail_pains",
    ]
    rng.shuffle(roles)
    winner_id = ""

    for i, (m, role) in enumerate(zip(cands[1:], roles, strict=True)):
        mid = f"OPT_{i + 1:02d}"
        mw = round(min(520.0, max(270.0, float(m["mw"]))), 1)
        tpsa = round(min(118.0, max(35.0, float(m["tpsa"]))), 1)
        sa = round(rng.uniform(2.3, 3.9), 2)
        pains = True

        if role == "fail_mw":
            mw = round(rng.uniform(575.0, 660.0), 1)
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.35, 2),
                "binding_affinity": base_aff,
                "herg": base_herg,
                "tanimoto": 0.82,
                "binding_prob": 0.90,
            }
        elif role == "fail_tpsa":
            tpsa = round(rng.uniform(136.0, 170.0), 1)
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.34, 2),
                "binding_affinity": base_aff,
                "herg": base_herg,
                "tanimoto": 0.81,
                "binding_prob": 0.89,
            }
        elif role == "fail_sa":
            sa = round(rng.uniform(4.4, 5.8), 2)
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.33, 2),
                "binding_affinity": base_aff,
                "herg": base_herg,
                "tanimoto": 0.83,
                "binding_prob": 0.88,
            }
        elif role == "fail_pains":
            pains = False
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.36, 2),
                "binding_affinity": base_aff,
                "herg": base_herg,
                "tanimoto": 0.84,
                "binding_prob": 0.91,
            }
        elif role.startswith("fail_cyp"):
            assays[mid] = {
                "cyp3a4": round(base_cyp - rng.uniform(0.01, 0.07), 2),
                "binding_affinity": round(base_aff + 0.05, 2),
                "herg": round(base_herg + 0.02, 2),
                "tanimoto": 0.80,
                "binding_prob": 0.85,
            }
        elif role == "fail_aff":
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.24, 2),
                "binding_affinity": round(base_aff + rng.uniform(0.45, 0.78), 2),
                "herg": round(base_herg + 0.02, 2),
                "tanimoto": 0.79,
                "binding_prob": 0.83,
            }
        elif role == "fail_herg":
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.23, 2),
                "binding_affinity": round(base_aff + 0.06, 2),
                "herg": round(base_herg + rng.uniform(0.18, 0.34), 2),
                "tanimoto": 0.81,
                "binding_prob": 0.84,
            }
        elif role == "fail_tan":
            assays[mid] = {
                "cyp3a4": round(base_cyp - 0.25, 2),
                "binding_affinity": round(base_aff + 0.04, 2),
                "herg": round(base_herg + 0.01, 2),
                "tanimoto": round(rng.uniform(0.48, 0.64), 2),
                "binding_prob": 0.86,
            }
        elif role == "runner":
            assays[mid] = {
                "cyp3a4": round(base_cyp - rng.uniform(0.12, 0.17), 2),
                "binding_affinity": round(base_aff + rng.uniform(-0.10, 0.18), 2),
                "herg": round(base_herg + rng.uniform(-0.04, 0.06), 2),
                "tanimoto": round(rng.uniform(0.73, 0.85), 2),
                "binding_prob": round(rng.uniform(0.76, 0.88), 2),
            }
        else:
            winner_id = mid
            assays[mid] = {
                "cyp3a4": round(base_cyp - rng.uniform(0.24, 0.34), 2),
                "binding_affinity": round(base_aff + rng.uniform(-0.15, 0.14), 2),
                "herg": round(base_herg + rng.uniform(-0.06, 0.05), 2),
                "tanimoto": round(rng.uniform(0.74, 0.88), 2),
                "binding_prob": round(rng.uniform(0.78, 0.93), 2),
            }

        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": mw,
            "logp": max(-0.5, min(4.5, float(m["logp"]))),
            "tpsa": tpsa,
            "hbd": min(4, int(m["hbd"])),
            "hba": min(9, int(m["hba"])),
            "rot_bonds": min(9, int(m["rot_bonds"])),
            "sa_score": sa,
            "pains_pass": pains,
        }

    # Optimal funnel cost on 8 structural survivors:
    # cyp3a4 (8 calls -> 5 pass) + binding_affinity (5 -> 4 pass) + herg (4 -> 3 pass) + tanimoto (3 -> 2 pass) = 20 calls!
    # Give budget=22 so checking binding_prob on final 2 fits cleanly (22 calls vs 60 cells!).
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 22}
    prompt = (
        f"SMDD Type 4 (Multi-Objective Lead Optimization, series {tag}-{idx:05d}): Optimize REF_LEAD (cyp3a4={base_cyp}, "
        f"binding_affinity={base_aff}, herg={base_herg}) across 12 analogs OPT_01..OPT_12 within a 22-call assay "
        "budget (60 assay cells exist).\n"
        "Required qualification criteria:\n"
        "  - Free drug-likeness gates (inspect_molecule): mw < 560, tpsa < 130, sa_score < 4.2, pains_pass == true\n"
        "  - Assay gates: decrease cyp3a4 by >= 0.10 (i.e. cyp3a4 <= baseline - 0.10), binding_affinity <= baseline + 0.30 "
        "(lower is stronger), herg <= baseline + 0.10, tanimoto >= 0.70, and binding_prob > 0.70.\n"
        "Prune drug-likeness failures first, then triage assays sequentially to stay within 22 calls. Among all "
        f"qualifying analogs, return the one achieving the lowest cyp3a4 (largest CYP reduction). {fmt_hint}"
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


def _build_smdd_type5_fragment_assembly(
    rng: random.Random, pool: list[dict[str, Any]], idx: int, tag: str = "TR"
) -> dict[str, Any]:
    """Hard v2: Non-axis-aligned 3D exit vectors, 16 assemblies x 3 assays (48 cells), budget 11.
    No pre-computed boolean: must check matched_substructures contains BOTH cores + steric_clash_score <= 0.15
    + linker_span_A within 0.6 A of true 3D Euclidean distance -> 5 pass -> rmsd (5) -> bp (3) -> affinity (2-3)."""
    fmt_id, fmt_hint = _pick_format(rng)
    cands = _sample_compounds(rng, pool, 16)
    f0 = [round(rng.uniform(-8, 8), 2), round(rng.uniform(-8, 8), 2), round(rng.uniform(-8, 8), 2)]
    # True non-axis-aligned 3D offset
    dx = round(rng.choice([-1, 1]) * rng.uniform(1.5, 3.8), 2)
    dy = round(rng.choice([-1, 1]) * rng.uniform(1.5, 3.8), 2)
    dz = round(rng.choice([-1, 1]) * rng.uniform(1.5, 3.8), 2)
    f1 = [round(f0[0] + dx, 2), round(f0[1] + dy, 2), round(f0[2] + dz, 2)]
    span = math.dist(f0, f1)

    fragments = [
        {"fragment_id": "FRAG_0", "core_tag": "FRAG_0_CORE", "exit_vector_xyz": f0, "required": True},
        {"fragment_id": "FRAG_1", "core_tag": "FRAG_1_CORE", "exit_vector_xyz": f1, "required": True},
    ]
    molecules: dict[str, Any] = {
        "FRAG_0": {"role": "anchor_fragment", "core_tag": "FRAG_0_CORE", "exit_vector_xyz": f0},
        "FRAG_1": {"role": "anchor_fragment", "core_tag": "FRAG_1_CORE", "exit_vector_xyz": f1},
    }
    roles = (
        ["winner", "runner", "fail_aff", "fail_rmsd1", "fail_rmsd2"]
        + ["fail_span"] * 4
        + ["fail_sub"] * 4
        + ["fail_clash"] * 3
    )
    rng.shuffle(roles)

    assays: dict[str, dict[str, Any]] = {}
    winner_id = ""
    surv_scores: dict[str, float] = {}

    for i, (m, role) in enumerate(zip(cands, roles, strict=True)):
        mid = f"ASM_{i + 1:02d}"
        linker_span = round(span + rng.uniform(-0.42, 0.42), 2)
        subs = ["FRAG_0_CORE", "FRAG_1_CORE"]
        clash = round(rng.uniform(0.01, 0.13), 2)

        if role == "fail_span":
            linker_span = round(span + rng.choice([-1, 1]) * rng.uniform(0.95, 2.40), 2)
            assays[mid] = {"fragment_pose_rmsd_A": 0.6, "binding_prob": 0.92, "binding_affinity": -2.4}
        elif role == "fail_sub":
            subs = [rng.choice(["FRAG_0_CORE", "FRAG_1_CORE"]), "ALT_CORE"]
            assays[mid] = {"fragment_pose_rmsd_A": 0.65, "binding_prob": 0.91, "binding_affinity": -2.3}
        elif role == "fail_clash":
            clash = round(rng.uniform(0.22, 0.65), 2)
            assays[mid] = {"fragment_pose_rmsd_A": 0.55, "binding_prob": 0.93, "binding_affinity": -2.5}
        elif role.startswith("fail_rmsd"):
            assays[mid] = {
                "fragment_pose_rmsd_A": round(rng.uniform(2.05, 3.60), 2),
                "binding_prob": 0.89,
                "binding_affinity": -2.2,
            }
        elif role == "fail_aff":
            assays[mid] = {
                "fragment_pose_rmsd_A": round(rng.uniform(0.75, 1.35), 2),
                "binding_prob": round(rng.uniform(0.78, 0.88), 2),
                "binding_affinity": round(rng.uniform(-1.25, -0.75), 2),
            }
        elif role == "runner":
            rmsd = round(rng.uniform(1.25, 1.65), 2)
            bp = round(rng.uniform(0.74, 0.81), 2)
            aff = round(rng.uniform(-2.1, -1.6), 2)
            assays[mid] = {"fragment_pose_rmsd_A": rmsd, "binding_prob": bp, "binding_affinity": aff}
            surv_scores[mid] = bp - 0.25 * rmsd
        else:
            winner_id = mid
            rmsd = round(rng.uniform(0.45, 0.85), 2)
            bp = round(rng.uniform(0.84, 0.94), 2)
            aff = round(rng.uniform(-2.6, -1.8), 2)
            assays[mid] = {"fragment_pose_rmsd_A": rmsd, "binding_prob": bp, "binding_affinity": aff}
            surv_scores[mid] = bp - 0.25 * rmsd

        molecules[mid] = {
            "smiles": m["smiles"],
            "mw": min(540.0, float(m["mw"])),
            "tpsa": min(125.0, float(m["tpsa"])),
            "linker_span_A": linker_span,
            "matched_substructures": subs,
            "steric_clash_score": clash,
            "sa_score": round(rng.uniform(2.5, 4.0), 2),
        }

    # Optimal funnel on 5 free survivors: rmsd (5 calls -> 3 pass) + binding_affinity (3 calls -> 2 pass) + binding_prob (2 calls) = 10 <= 11!
    wb = {"molecules": molecules, "assays": assays, "assay_budget": 11, "kb": {"fragments": fragments}}
    prompt = (
        f"SMDD Type 5 (3D Fragment Assembly, series {tag}-{idx:05d}): Query `fragments` and use `calculate` to compute the "
        "exact 3D Euclidean exit-vector distance d = sqrt((x1-x0)^2 + (y1-y0)^2 + (z1-z0)^2) between FRAG_0 and FRAG_1.\n"
        "Triage 16 candidate assemblies (ASM_01..ASM_16) under a strict 11-call query_assay budget (48 cells exist).\n"
        "Required gates:\n"
        "  - Free structural gates (inspect_molecule): `matched_substructures` contains BOTH 'FRAG_0_CORE' and 'FRAG_1_CORE', "
        "`steric_clash_score` <= 0.15, and |linker_span_A - d| <= 0.60 A\n"
        "  - Assay gates: fragment_pose_rmsd_A < 1.80 A, binding_affinity < -1.50, and binding_prob > 0.72\n"
        "Pre-filter via inspect_molecule first, then screen assays sequentially to stay within 11 calls. "
        f"Return the qualifying assembly maximizing pose-quality score = binding_prob - 0.25 * fragment_pose_rmsd_A. {fmt_hint}"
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
        "oracle_spec": {
            "winner": winner_id,
            "exit_vector_distance_A": round(span, 4),
            "survivor_scores": {k: round(v, 4) for k, v in surv_scores.items()},
        },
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
    split_tag: str = "TR",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(count):
        family = families[i % len(families)]
        rows.append(_BUILDERS[family](rng, pool, i, split_tag))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Hard v2 DDB + SMDD drug-discovery oracle tasks."
    )
    parser.add_argument(
        "--molecules", type=Path, default=None, help="Local CSV/SMI/JSONL of public ChEMBL/ZINC molecules."
    )
    parser.add_argument(
        "--hf-dataset",
        default=None,
        help="Public HuggingFace SMILES dataset to stream (e.g., antoinebcx/smiles-molecules-chembl or sagawa/ZINC-canonicalized).",
    )
    parser.add_argument("--hf-split", default="train", help="Split of --hf-dataset to stream (default: train).")
    parser.add_argument("--hf-smiles-column", default=None, help="Override SMILES column name in --hf-dataset.")
    parser.add_argument("--max-molecules", type=int, default=15_000, help="Max molecules to stream from --hf-dataset.")
    parser.add_argument(
        "--exclude-litmus", type=Path, default=None, help="Litmus test JSONL whose scaffolds to exclude."
    )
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
        if args.molecules is not None or args.hf_dataset is not None:
            raise ValueError(
                f"Split {args.split!r} has only {len(active_pool)} molecules after scaffold partitioning."
            )
        active_pool = pool

    tag_map = {"train": "TR", "eval": "EV", "fresh": "FR"}
    rows = generate_tasks(active_pool, count=args.count, seed=args.seed, split_tag=tag_map[args.split])
    save_jsonl(args.out, rows)
    print(
        f"Wrote {len(rows)} deterministic Hard v2 {args.split} tasks across {len(TASK_FAMILIES)} families to {args.out}"
    )


if __name__ == "__main__":
    main()
