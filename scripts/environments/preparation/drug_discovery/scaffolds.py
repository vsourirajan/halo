"""Scaffold-level deduplication and contamination audit (canonical SMILES, 14-char InChIKey connectivity block,
Bemis-Murcko scaffold, and normalized text n-grams) for drug-discovery train/eval/fresh splits."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:  # pragma: no cover — optional outside RDKit datagen env
    HAS_RDKIT = False

_WS_RE = re.compile(r"\s+")
_SMILES_EXTRACT_RE = re.compile(r"SMILES\s*[:=]\s*([A-Za-z0-9@+\-\[\]\(\)\\/#%=$.]{4,})")
_PAINS_CATALOG = None
_MORGAN_GEN = None


def morgan_tanimoto(smiles_a: str, smiles_b: str) -> float | None:
    """Exact Morgan radius-2 2048-bit Tanimoto similarity via RDKit; ``None`` if RDKit absent or invalid SMILES."""
    global _MORGAN_GEN
    if not HAS_RDKIT:
        return None
    mol_a, mol_b = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    if _MORGAN_GEN is None:
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_a = _MORGAN_GEN.GetFingerprint(mol_a)
    fp_b = _MORGAN_GEN.GetFingerprint(mol_b)
    return round(float(DataStructs.TanimotoSimilarity(fp_a, fp_b)), 4)


def _murcko_scaffold_smiles(mol) -> str:
    """Bemis-Murcko scaffold SMILES, with pure-RDKit-graph iterative terminal-atom pruning fallback when the
    installed RDKit C++ ``MurckoDecompose`` wheel raises ``RuntimeError``."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or Chem.MolToSmiles(mol, canonical=True)
    except RuntimeError:
        pass
    rw = Chem.RWMol(mol)
    while True:
        to_remove = [
            atom.GetIdx()
            for atom in rw.GetAtoms()
            if not atom.IsInRing() and atom.GetDegree() <= 1
        ]
        if not to_remove:
            break
        for idx in sorted(to_remove, reverse=True):
            rw.RemoveAtom(idx)
    if rw.GetNumAtoms() == 0:
        return Chem.MolToSmiles(mol, canonical=True)
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        pass
    return Chem.MolToSmiles(rw, canonical=True)


def scaffold_tanimoto(smiles_a: str, smiles_b: str) -> float | None:
    """Morgan Tanimoto similarity between Bemis-Murcko scaffolds of two molecules."""
    if not HAS_RDKIT:
        return None
    mol_a, mol_b = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    try:
        scaf_a = _murcko_scaffold_smiles(mol_a)
        scaf_b = _murcko_scaffold_smiles(mol_b)
    except Exception:
        return None
    return morgan_tanimoto(scaf_a, scaf_b)


@dataclass(frozen=True)
class MoleculeIdentity:
    raw_smiles: str
    canonical_smiles: str
    inchikey_14: str
    murcko_scaffold: str


def _pains_catalog():
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None and HAS_RDKIT:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
        _PAINS_CATALOG = FilterCatalog(params)
    return _PAINS_CATALOG


def molecule_identity(smiles: str, *, require_rdkit: bool = False) -> MoleculeIdentity | None:
    """Canonical SMILES, 14-char InChIKey connectivity block, and Bemis-Murcko scaffold. Returns ``None`` for invalid
    SMILES when RDKit is active."""
    cleaned = smiles.strip()
    if not cleaned:
        return None
    if not HAS_RDKIT:
        if require_rdkit:
            raise RuntimeError("RDKit is required for canonical SMILES / InChIKey / Murcko-scaffold deduplication.")
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:14].upper()
        return MoleculeIdentity(cleaned, cleaned, digest, f"RAW:{digest}")

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None or "." in cleaned:
        return None
    try:
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        inchikey_14 = MolToInchiKey(mol)[:14]
        scaffold = _murcko_scaffold_smiles(mol)
    except Exception:
        return None
    return MoleculeIdentity(cleaned, canonical, inchikey_14, scaffold)


def compute_rdkit_descriptors(smiles: str) -> dict[str, Any] | None:
    """Exact RDKit physicochemical descriptors + Lipinski/Veber/PAINS flags for ``smiles``."""
    if not HAS_RDKIT:
        raise RuntimeError("RDKit must be installed to compute molecular descriptors.")
    cleaned = smiles.strip()
    if not cleaned or "." in cleaned:
        return None
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return None
    try:
        mw = round(float(Descriptors.MolWt(mol)), 2)
        logp = round(float(Descriptors.MolLogP(mol)), 3)
        tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        aliph_rings = int(rdMolDescriptors.CalcNumAliphaticRings(mol))
        ring_count = int(rdMolDescriptors.CalcNumRings(mol))
        heavy_atoms = int(mol.GetNumHeavyAtoms())
        formal_charge = int(Chem.GetFormalCharge(mol))
        qed_val = round(float(QED.qed(mol)), 4)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        catalog = _pains_catalog()
        has_alert = bool(catalog.HasMatch(mol)) if catalog is not None else False
        canonical = Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None
    lipinski_violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    veber_pass = (rot_bonds <= 10) and (tpsa <= 140)
    return {
        "smiles": canonical,
        "formula": formula,
        "mw": mw,
        "logp": logp,
        "tpsa": tpsa,
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot_bonds,
        "aromatic_rings": arom_rings,
        "aliphatic_rings": aliph_rings,
        "ring_count": ring_count,
        "heavy_atoms": heavy_atoms,
        "formal_charge": formal_charge,
        "qed": qed_val,
        "lipinski_violations": lipinski_violations,
        "veber_pass": veber_pass,
        "has_structural_alert": has_alert,
        "has_sulfonamide": mol.HasSubstructMatch(Chem.MolFromSmarts("S(=O)(=O)N")),
        "has_amide": mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)N")),
        "has_carboxylic_acid": mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]")),
        "has_basic_amine": mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]")),
        "has_halogen": mol.HasSubstructMatch(Chem.MolFromSmarts("[F,Cl,Br,I]")),
        "has_heterocycle": any(
            mol.GetAtomWithIdx(i).GetAtomicNum() not in (6, 1) and mol.GetAtomWithIdx(i).IsInRing()
            for i in range(mol.GetNumAtoms())
        ),
    }


def partition_by_scaffold(
    records: list[dict[str, Any]],
    *,
    excluded_inchikeys: set[str] | None = None,
    excluded_scaffolds: set[str] | None = None,
    train_frac: float = 0.72,
    eval_frac: float = 0.14,
    seed: int = 42,
    require_rdkit: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic Bemis-Murcko scaffold split into strictly disjoint ``train``, ``eval``, and ``fresh`` pools,
    dropping any molecule sharing an InChIKey-14 or scaffold with ``excluded_*`` (e.g., Litmus test)."""
    excl_ik = excluded_inchikeys or set()
    excl_scaf = excluded_scaffolds or set()

    by_scaffold: dict[str, list[dict[str, Any]]] = {}
    seen_ik: set[str] = set()
    for rec in records:
        ident = molecule_identity(rec["smiles"], require_rdkit=require_rdkit)
        if ident is None:
            continue
        if ident.inchikey_14 in excl_ik or ident.murcko_scaffold in excl_scaf or ident.inchikey_14 in seen_ik:
            continue
        seen_ik.add(ident.inchikey_14)
        enriched = {
            **rec,
            "canonical_smiles": ident.canonical_smiles,
            "inchikey_14": ident.inchikey_14,
            "murcko_scaffold": ident.murcko_scaffold,
        }
        by_scaffold.setdefault(ident.murcko_scaffold, []).append(enriched)

    def _bucket_score(scaffold: str) -> float:
        h = hashlib.sha256(f"{seed}:{scaffold}".encode("utf-8")).digest()
        return int.from_bytes(h[:8], "big") / (1 << 64)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "eval": [], "fresh": []}
    for scaf in sorted(by_scaffold):
        u = _bucket_score(scaf)
        if u < train_frac:
            splits["train"].extend(by_scaffold[scaf])
        elif u < train_frac + eval_frac:
            splits["eval"].extend(by_scaffold[scaf])
        else:
            splits["fresh"].extend(by_scaffold[scaf])
    return splits


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    tokens = _normalize_text(text).split()
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_row_smiles(row: dict[str, Any]) -> list[str]:
    found: list[str] = []
    if isinstance(row.get("smiles"), str):
        found.append(row["smiles"])
    wb = row.get("workbench")
    if isinstance(wb, str) and wb:
        try:
            wb = json.loads(wb)
        except json.JSONDecodeError:
            wb = None
    if isinstance(wb, dict):
        for rec in (wb.get("molecules") or {}).values():
            if isinstance(rec, dict) and isinstance(rec.get("smiles"), str):
                found.append(rec["smiles"])
        for rec in wb.get("predicate_train") or []:
            if isinstance(rec, dict) and isinstance(rec.get("smiles"), str):
                found.append(rec["smiles"])
    if isinstance(row.get("prompt"), str):
        for match in _SMILES_EXTRACT_RE.findall(row["prompt"]):
            if any(ch in match for ch in ("=", "(", ")", "1", "c", "C", "N", "O")):
                found.append(match)
    return found


def audit_contamination(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    require_rdkit: bool = False,
) -> dict[str, Any]:
    """Check exact prompt, 8-gram overlap, canonical SMILES, InChIKey-14, and Bemis-Murcko scaffold overlap between
    ``train_rows`` and ``eval_rows``."""
    train_prompts = {_normalize_text(str(r.get("prompt", ""))) for r in train_rows}
    train_ngrams: set[tuple[str, ...]] = set()
    train_smiles: set[str] = set()
    train_ik: set[str] = set()
    train_scaffolds: set[str] = set()

    for row in train_rows:
        train_ngrams |= _word_ngrams(str(row.get("prompt", "")))
        for smi in _extract_row_smiles(row):
            ident = molecule_identity(smi, require_rdkit=require_rdkit)
            if ident is not None:
                train_smiles.add(ident.canonical_smiles)
                train_ik.add(ident.inchikey_14)
                train_scaffolds.add(ident.murcko_scaffold)

    exact_hits = ngram_hits = smiles_hits = ik_hits = scaffold_hits = 0
    for row in eval_rows:
        norm = _normalize_text(str(row.get("prompt", "")))
        if norm in train_prompts:
            exact_hits += 1
        row_ng = _word_ngrams(norm)
        if row_ng and (len(row_ng & train_ngrams) / len(row_ng)) >= 0.5:
            ngram_hits += 1
        row_smi = row_ik = row_scaf = False
        for smi in _extract_row_smiles(row):
            ident = molecule_identity(smi, require_rdkit=require_rdkit)
            if ident is None:
                continue
            row_smi = row_smi or (ident.canonical_smiles in train_smiles)
            row_ik = row_ik or (ident.inchikey_14 in train_ik)
            row_scaf = row_scaf or (ident.murcko_scaffold in train_scaffolds)
        smiles_hits += int(row_smi)
        ik_hits += int(row_ik)
        scaffold_hits += int(row_scaf)

    return {
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "exact_prompt_overlap": exact_hits,
        "high_ngram_overlap": ngram_hits,
        "canonical_smiles_overlap": smiles_hits,
        "inchikey_14_overlap": ik_hits,
        "murcko_scaffold_overlap": scaffold_hits,
        "clean": (exact_hits + smiles_hits + ik_hits + scaffold_hits) == 0,
    }


def measure_prompt_diversity(
    rows: list[dict[str, Any]],
    *,
    max_pairs_per_group: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Quantify prompt diversity via pairwise word 5-gram / 8-gram Jaccard overlap and distinct n-gram ratios,
    reported both overall and per ``task_family`` (lower Jaccard & higher distinct ratio = more diverse)."""
    import random as _random
    from collections import defaultdict as _defaultdict

    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [_normalize_text(str(r.get("prompt", ""))) for r in subset]
        n = len(texts)
        if n == 0:
            return {"count": 0}
        ng5_list = [_word_ngrams(t, 5) for t in texts]
        ng8_list = [_word_ngrams(t, 8) for t in texts]
        tot5 = sum(len(s) for s in ng5_list)
        tot8 = sum(len(s) for s in ng8_list)
        uniq5 = len(set().union(*ng5_list)) if ng5_list else 0
        uniq8 = len(set().union(*ng8_list)) if ng8_list else 0

        if n < 2:
            return {
                "count": n,
                "distinct_5gram_ratio": round(uniq5 / max(tot5, 1), 4),
                "distinct_8gram_ratio": round(uniq8 / max(tot8, 1), 4),
                "mean_pairwise_jaccard_5gram": 0.0,
                "max_pairwise_jaccard_5gram": 0.0,
                "mean_pairwise_jaccard_8gram": 0.0,
                "max_pairwise_jaccard_8gram": 0.0,
            }

        all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(all_pairs) > max_pairs_per_group:
            rng = _random.Random(seed)
            pairs = rng.sample(all_pairs, max_pairs_per_group)
        else:
            pairs = all_pairs

        j5_vals: list[float] = []
        j8_vals: list[float] = []
        for i, j in pairs:
            u5 = len(ng5_list[i] | ng5_list[j])
            j5_vals.append(len(ng5_list[i] & ng5_list[j]) / u5 if u5 else 0.0)
            u8 = len(ng8_list[i] | ng8_list[j])
            j8_vals.append(len(ng8_list[i] & ng8_list[j]) / u8 if u8 else 0.0)

        return {
            "count": n,
            "pairs_evaluated": len(pairs),
            "distinct_5gram_ratio": round(uniq5 / max(tot5, 1), 4),
            "distinct_8gram_ratio": round(uniq8 / max(tot8, 1), 4),
            "mean_pairwise_jaccard_5gram": round(sum(j5_vals) / len(j5_vals), 4),
            "max_pairwise_jaccard_5gram": round(max(j5_vals), 4),
            "mean_pairwise_jaccard_8gram": round(sum(j8_vals) / len(j8_vals), 4),
            "max_pairwise_jaccard_8gram": round(max(j8_vals), 4),
        }

    by_fam: dict[str, list[dict[str, Any]]] = _defaultdict(list)
    for r in rows:
        by_fam[str(r.get("task_family", "default"))].append(r)
    return {
        "overall": _stats(rows),
        "by_family": {fam: _stats(items) for fam, items in sorted(by_fam.items())},
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
