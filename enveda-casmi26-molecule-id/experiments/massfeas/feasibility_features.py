"""Candidate features for the feasibility-feature ranker (plan idea #2).

Shared by the local trainer and (copied into) the CASMI notebook cell. Features
are chemistry/mass-only so they transfer across the visible (enveda-180) and
hidden (natural-product-like) distributions:
  - candidate-relative peak coverage (arXiv:2611.28096 Eq. 6)
  - fraction/count of peaks explained by the candidate's fragment proposals
  - exact-mass error against the precursor-derived neutral mass
  - size/shape descriptors (heavy atoms, MW, logP, TPSA, rings, rotatable bonds)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

from .reranker import (
    ALL_ADDUCTS,
    KAPPA,
    adduct_params,
    exact_mass,
    feasibility_count,
    feasibility_mask,
    fragment_proposals,
)

POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+"}
MASS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+"}
FEATURE_COLS = [
    "cov", "cov_z", "cov_rank",
    "feas_frac_mean", "feas_frac_max", "feas_cnt_mean", "feas_cnt_max",
    "mass_ppm", "abs_mass_ppm",
    "n_heavy", "mol_wt", "logp", "tpsa", "rings", "rotb",
    "n_spec",
]


def top_peaks(mzs, ints, n=100):
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    if len(mzs) > n:
        order = np.argsort(-ints)[:n]
        mzs, ints = mzs[order], ints[order]
    return mzs, ints


def select_specs(rows):
    """Hybrid adduct selection, same as the notebook cell."""
    specs = []
    for row in rows:
        adduct = str(row.adduct)
        if adduct not in ALL_ADDUCTS:
            continue
        specs.append(
            (
                np.asarray(row.ms2_mzs, dtype=np.float64),
                np.asarray(row.ms2_normalized_intensities, dtype=np.float64),
                float(row.precursor_mz),
                adduct,
            )
        )
    pos = [s for s in specs if s[3] in POS_ADDUCTS]
    return pos if pos else [s for s in specs if s[3] not in POS_ADDUCTS]


def candidate_coverage(cands, masses, specs, cache):
    """Candidate-relative coverage; mirrors validate_reranker.compute_candidate_coverages."""
    frags = []
    for smi in cands:
        if smi not in cache:
            cache[smi] = fragment_proposals(smi)
        frags.append(cache[smi])
    scores = np.zeros(len(cands), dtype=np.float64)
    for mzs, ints, pmz, adduct in specs:
        mzs, ints = top_peaks(mzs, ints)
        w = np.sqrt(np.maximum(ints, 0.0))
        den = max(w.sum(), 1e-8)
        U = np.zeros((len(cands), len(mzs)), dtype=np.float64)
        for j, (fr, mass) in enumerate(zip(frags, masses)):
            if fr.size:
                U[j] = KAPPA * feasibility_mask(fr, mass, pmz, mzs, adduct).astype(np.float64)
        med = np.median(U, axis=0)
        for j in range(len(cands)):
            scores[j] += (w * np.maximum(U[j] - med, 0.0)).sum() / den
    if specs:
        scores /= len(specs)
    return scores, frags


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def neutral_mass_from_specs(specs):
    for mzs, ints, pmz, adduct in specs:
        if adduct in MASS_ADDUCTS:
            delta, _, _ = adduct_params(adduct)
            return (pmz - delta) * (1.0 - (-1.5) * 1e-6)
    return float("nan")


def descriptor_row(smiles, cache):
    if smiles in cache:
        return cache[smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        row = dict(n_heavy=np.nan, mol_wt=np.nan, logp=np.nan, tpsa=np.nan, rings=np.nan, rotb=np.nan)
    else:
        row = dict(
            n_heavy=float(mol.GetNumHeavyAtoms()),
            mol_wt=float(Descriptors.MolWt(mol)),
            logp=float(Descriptors.MolLogP(mol)),
            tpsa=float(Descriptors.TPSA(mol)),
            rings=float(Lipinski.RingCount(mol)),
            rotb=float(Lipinski.NumRotatableBonds(mol)),
        )
    cache[smiles] = row
    return row


def featurize_list(cands, specs, frag_cache, desc_cache):
    masses = [exact_mass(s) for s in cands]
    cov, frags = candidate_coverage(cands, masses, specs, frag_cache)
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    neutral = neutral_mass_from_specs(specs)
    rows = []
    for j, (smi, mass, fr) in enumerate(zip(cands, masses, frags)):
        frac, cnt = [], []
        if fr.size:
            for mzs, ints, pmz, adduct in specs:
                mzs, ints = top_peaks(mzs, ints)
                h = feasibility_mask(fr, mass, pmz, mzs, adduct)
                frac.append(float(h.mean()))
                cnt.append(float(feasibility_count(fr, mass, pmz, mzs, adduct).mean()))
        desc = descriptor_row(smi, desc_cache)
        mass_ppm = (
            (mass - neutral) / neutral * 1e6
            if np.isfinite(mass) and np.isfinite(neutral) and neutral > 0
            else np.nan
        )
        rows.append(
            {
                "smiles": smi,
                "cov": float(cov[j]),
                "feas_frac_mean": float(np.mean(frac)) if frac else np.nan,
                "feas_frac_max": float(np.max(frac)) if frac else np.nan,
                "feas_cnt_mean": float(np.mean(cnt)) if cnt else np.nan,
                "feas_cnt_max": float(np.max(cnt)) if cnt else np.nan,
                "mass_ppm": float(mass_ppm),
                "abs_mass_ppm": float(abs(mass_ppm)) if np.isfinite(mass_ppm) else np.nan,
                "n_spec": len(specs),
                **desc,
            }
        )
    out = pd.DataFrame(rows)
    out["cov_z"] = zscore(out["cov"].fillna(0.0))
    out["cov_rank"] = out["cov"].rank(ascending=False, method="first").astype(int)
    return out


def add_group_features(frame, base_ranks):
    frame = frame.copy()
    frame["base_rank"] = base_ranks
    frame["prior"] = 1.0 / base_ranks
    return frame


def training_frame(visible_path=None, n_np=300, seed=0):
    """Build NP-pool training data and optional visible-list validation data."""
    from .validate_reranker import (
        NP_LIBS,
        build_unique_structures,
        build_distractor_index,
        load_test_data,
        sample_distractors,
    )

    uniq = build_unique_structures()
    mass_arr, ik_arr, _ = build_distractor_index(uniq)
    uniq_by_ik = uniq.set_index("inchikey14")
    np_uniq = uniq[uniq["ingest_lib"].isin(NP_LIBS)]
    np_iks = np_uniq["inchikey14"].unique()
    rng = np.random.default_rng(seed + 1)
    sample = rng.choice(np_iks, size=min(n_np, len(np_iks)), replace=False)
    tr_np = pd.read_parquet(
        "data/train.parquet",
        columns=["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"],
        filters=[("ingest_lib", "in", list(NP_LIBS))],
    )
    tr_np = tr_np[tr_np["inchikey14"].isin(set(sample))]

    frag_cache, desc_cache, rows = {}, {}, []
    for true_ik in sample:
        row = uniq_by_ik.loc[true_ik]
        true_smi = row["normalized_smiles"]
        true_mass = float(row["neutral_mass"])
        true_formula = row["molecular_formula"]
        ssub = tr_np[tr_np["inchikey14"] == true_ik]
        specs = select_specs(list(ssub.itertuples(index=False)))[:3]
        dist = sample_distractors(true_ik, true_mass, true_formula, uniq, mass_arr, ik_arr, rng)
        pool_iks = [true_ik] + dist
        pool_smiles = [true_smi] + [uniq_by_ik.loc[ik]["normalized_smiles"] for ik in dist]
        base_rank = rng.permutation(len(pool_smiles)) + 1
        feats = featurize_list(pool_smiles, specs, frag_cache, desc_cache)
        feats["molecule_id"] = true_ik
        feats["label"] = [1] + [0] * (len(pool_smiles) - 1)
        feats["base_rank"] = base_rank
        rows.append(feats)
    np_frame = pd.concat(rows, ignore_index=True)

    vis_frame = None
    if visible_path:
        sub = pd.read_csv(visible_path)
        test, mol2ik = load_test_data()
        by_mol = {m: g for m, g in test.groupby("molecule_id")}
        rows = []
        for _, r in sub.iterrows():
            if ";" not in str(r.smiles):
                continue
            cands = [s for s in str(r.smiles).split(";") if s]
            true = mol2ik.get(r.molecule_id)
            if not true:
                continue
            specs = select_specs(list(by_mol.get(r.molecule_id, pd.DataFrame()).itertuples(index=False)))
            feats = featurize_list(cands, specs, frag_cache, desc_cache)
            feats["molecule_id"] = r.molecule_id
            # label by InChIKey14
            labels = []
            for smi in cands:
                mol = Chem.MolFromSmiles(smi)
                key = Chem.MolToInchiKey(mol)[:14] if mol is not None else None
                labels.append(int(key == true))
            feats["label"] = labels
            feats["base_rank"] = np.arange(1, len(cands) + 1)
            rows.append(feats)
        vis_frame = pd.concat(rows, ignore_index=True)
    return np_frame, vis_frame
