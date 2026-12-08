"""
Local validation protocol for the mass-feasibility + peak-coverage reranker.

Measures the reranker's discriminative power on:
  A) the 400 recovered visible-test molecules (enveda-180, drug-like), and
  B) a natural-product holdout built from GNPS/RIKEN/MassBank/pluskal train rows.

Candidate pool per molecule = {true structure} U {formula-matched isomers, then
+/-10 ppm mass-compatible distractors} capped at 25. This mimics the pipeline's
class-2/3 candidate lists (mass/formula-derived), i.e. the regime where the
answer is reachable but may sit in ranks 2-25.

Baseline order = fixed-seed shuffle (conservative floor). Reranked order =
sort by candidate-relative peak coverage (aggregated over the molecule's
[M+H]+ / [M+Na]+ spectra). Reports R@1, MRR@25, and the rank-2-25 -> rank-1
rescue rate.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from experiments.massfeas.reranker import (
    ALL_ADDUCTS,
    fragment_proposals,
    neutral_mass_from_smiles,
    feasibility_mask,
    KAPPA,
)

PPM_WINDOW = 10e-6
POOL_SIZE = 25
NP_LIBS = {"gnps", "riken", "massbank", "pluskal_ms2"}
POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+"}
NEG_ADDUCTS = set(ALL_ADDUCTS) - POS_ADDUCTS


def choose_specs(specs, mode):
    """Select scoreable spectra for the requested adduct mode."""
    pos = [s for s in specs if s[3] in POS_ADDUCTS]
    neg = [s for s in specs if s[3] in NEG_ADDUCTS]
    if mode == "all":
        return pos + neg
    if mode == "hybrid":
        return pos if pos else neg
    return pos

DATA = "data"
OUT = "outputs"


def build_unique_structures():
    """Return DataFrame of unique structures with neutral mass (cached)."""
    cache = f"{OUT}/unique_structures_mass.parquet"
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib"]
    tr = pd.read_parquet(f"{DATA}/train.parquet", columns=cols)
    uniq = tr.drop_duplicates(subset=["inchikey14"]).copy()
    del tr
    print(f"unique structures: {len(uniq)}")

    from concurrent.futures import ProcessPoolExecutor

    smiles = uniq["normalized_smiles"].tolist()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        masses = list(ex.map(neutral_mass_from_smiles, smiles, chunksize=2000))
    print(f"exact mass computed for {len(masses)} in {time.time()-t0:.1f}s")
    uniq["neutral_mass"] = masses
    uniq = uniq.dropna(subset=["neutral_mass"])
    uniq.to_parquet(cache, index=False)
    return uniq


def build_distractor_index(uniq):
    """Return sorted masses array + parallel inchikey14 array."""
    s = uniq.sort_values("neutral_mass")
    return s["neutral_mass"].to_numpy(), s["inchikey14"].to_numpy(), s


def sample_distractors(true_ik, true_mass, true_formula, uniq, mass_arr, ik_arr, rng):
    """Sample up to POOL_SIZE-1 distractors: isomers first, then +/-10 ppm mass."""
    # same-formula isomers (exclude true)
    iso = uniq[(uniq["molecular_formula"] == true_formula) & (uniq["inchikey14"] != true_ik)]
    iso_iks = iso["inchikey14"].unique().tolist()
    rng.shuffle(iso_iks)

    # near-mass
    lo = np.searchsorted(mass_arr, true_mass * (1 - PPM_WINDOW), side="left")
    hi = np.searchsorted(mass_arr, true_mass * (1 + PPM_WINDOW), side="right")
    near_iks = [ik for ik in ik_arr[lo:hi] if ik != true_ik]
    # remove isomers already counted
    iso_set = set(iso_iks)
    near_iks = [ik for ik in near_iks if ik not in iso_set]
    rng.shuffle(near_iks)

    chosen = iso_iks + near_iks
    return chosen[: POOL_SIZE - 1]


def load_test_data():
    test = pd.read_parquet(f"{DATA}/test.parquet")
    labels = pd.read_parquet(f"{OUT}/test_recovered_labels.parquet")
    # true inchikey14 per molecule
    mol2ik = labels.drop_duplicates("molecule_id").set_index("molecule_id")["inchikey14"].to_dict()
    return test, mol2ik


def _top_peaks(mzs, ints, n=100):
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    if len(mzs) > n:
        order = np.argsort(-ints)[:n]
        mzs = mzs[order]
        ints = ints[order]
    return mzs, ints


def compute_candidate_coverages(pool_smiles, pool_masses, specs_pos, proposal_cache):
    """Return per-candidate coverage score (mean over positive spectra)."""
    n = len(pool_smiles)
    # precompute fragment proposals
    frags = []
    for smi in pool_smiles:
        key = smi
        if key not in proposal_cache:
            proposal_cache[key] = fragment_proposals(smi)
        frags.append(proposal_cache[key])

    # for each positive spectrum, compute per-candidate support then candidate-relative c
    scores = np.zeros(n)
    for (mzs, ints, pmz, adduct) in specs_pos:
        mzs, ints = _top_peaks(mzs, ints)
        w = np.sqrt(np.maximum(ints, 0.0))
        Wden = max(w.sum(), 1e-8)
        U = np.zeros((n, len(mzs)))
        for j, (f, M) in enumerate(zip(frags, pool_masses)):
            if f.size == 0:
                continue
            h = feasibility_mask(f, M, pmz, mzs, adduct)
            U[j, :] = KAPPA * h.astype(np.float64)
        med = np.median(U, axis=0)
        for j in range(n):
            scores[j] += (w * np.maximum(U[j] - med, 0.0)).sum() / Wden
    if len(specs_pos) > 0:
        scores /= len(specs_pos)
    return scores, frags


def mrr_at_25(rank):  # rank is 0-indexed
    rank1 = rank + 1
    return 1.0 / rank1 if rank1 <= 25 else 0.0


def evaluate_pool(pool_smiles, pool_iks, pool_masses, specs_pos, proposal_cache, rng, true_ik):
    """Return dict of metrics for one molecule."""
    # baseline: fixed-seed shuffle
    idx = np.arange(len(pool_smiles))
    rng.shuffle(idx)
    base_order = idx
    base_rank = int(np.where(np.array([pool_iks[i] for i in base_order]) == true_ik)[0][0])

    cov, _ = compute_candidate_coverages(
        [pool_smiles[i] for i in range(len(pool_smiles))],
        [pool_masses[i] for i in range(len(pool_smiles))],
        specs_pos,
        proposal_cache,
    )
    cov_order = np.argsort(-cov, kind="stable")
    cov_rank = int(np.where(np.array([pool_iks[i] for i in cov_order]) == true_ik)[0][0])

    return {
        "base_rank1": base_rank + 1,
        "cov_rank1": cov_rank + 1,
        "base_mrr": mrr_at_25(base_rank),
        "cov_mrr": mrr_at_25(cov_rank),
        "cov_r1": float(cov_rank == 0),
        "n_pos_spec": len(specs_pos),
        "pool_size": len(pool_smiles),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-vis", type=int, default=400, help="visible molecules to evaluate")
    ap.add_argument("--n-np", type=int, default=300, help="NP holdout molecules to evaluate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adduct-mode", choices=("pos", "all", "hybrid"), default="pos",
                    help="pos: [M+H]/[M+Na]/[M+K]/[M+NH4]; all: add negative/water-loss; "
                         "hybrid: positive when present, else negative")
    ap.add_argument("--out", default=f"{OUT}/reranker_validation.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    uniq = build_unique_structures()
    mass_arr, ik_arr, uniq_sorted = build_distractor_index(uniq)
    uniq_by_ik = uniq.set_index("inchikey14")
    proposal_cache = {}
    print(f"setup done in {time.time()-t0:.1f}s")

    rows = []

    # ---------- A) visible test ----------
    test, mol2ik = load_test_data()
    vis_molecules = sorted(mol2ik.keys())[: args.n_vis]
    rng = np.random.default_rng(args.seed)

    for mi in vis_molecules:
        true_ik = mol2ik[mi]
        if true_ik not in uniq_by_ik.index:
            continue
        true_row = uniq_by_ik.loc[true_ik]
        true_smi = true_row["normalized_smiles"]
        true_mass = float(true_row["neutral_mass"])
        true_formula = true_row["molecular_formula"]

        specs = test[test["molecule_id"] == mi]
        all_specs = [
            (s["ms2_mzs"], s["ms2_normalized_intensities"], s["precursor_mz"], s["adduct"])
            for _, s in specs.iterrows()
            if s["adduct"] in ALL_ADDUCTS
        ]
        specs_pos = choose_specs(all_specs, args.adduct_mode)

        dist = sample_distractors(true_ik, true_mass, true_formula, uniq, mass_arr, ik_arr, rng)
        pool_iks = [true_ik] + dist
        pool_smiles = [true_smi] + [uniq_by_ik.loc[ik]["normalized_smiles"] for ik in dist]
        pool_masses = [true_mass] + [float(uniq_by_ik.loc[ik]["neutral_mass"]) for ik in dist]

        res = evaluate_pool(pool_smiles, pool_iks, pool_masses, specs_pos, proposal_cache, rng, true_ik)
        res.update({"split": "visible", "molecule_id": mi, "formula": true_formula, "adduct_mode": args.adduct_mode})
        rows.append(res)

    # ---------- B) natural-product holdout ----------
    np_uniq = uniq[uniq["ingest_lib"].isin(NP_LIBS)]
    np_iks = np_uniq["inchikey14"].unique()
    rng2 = np.random.default_rng(args.seed + 1)
    np_sample = rng2.choice(np_iks, size=min(args.n_np, len(np_iks)), replace=False)

    # load NP spectra (peaks) with a bounded read
    np_cols = ["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ingest_lib"]
    tr_np = pd.read_parquet(
        f"{DATA}/train.parquet",
        columns=np_cols,
        filters=[("ingest_lib", "in", list(NP_LIBS))],
    )
    tr_np = tr_np[tr_np["inchikey14"].isin(set(np_sample))]
    print(f"NP spectra loaded: {len(tr_np)} rows")

    for true_ik in np_sample:
        true_row = uniq_by_ik.loc[true_ik]
        true_smi = true_row["normalized_smiles"]
        true_mass = float(true_row["neutral_mass"])
        true_formula = true_row["molecular_formula"]

        ssub = tr_np[tr_np["inchikey14"] == true_ik]
        all_specs = [
            (s["ms2_mzs"], s["ms2_normalized_intensities"], s["precursor_mz"], s["adduct"])
            for _, s in ssub.iterrows()
            if s["adduct"] in ALL_ADDUCTS
        ]
        specs_pos = choose_specs(all_specs, args.adduct_mode)[:3]

        dist = sample_distractors(true_ik, true_mass, true_formula, uniq, mass_arr, ik_arr, rng)
        pool_iks = [true_ik] + dist
        pool_smiles = [true_smi] + [uniq_by_ik.loc[ik]["normalized_smiles"] for ik in dist]
        pool_masses = [true_mass] + [float(uniq_by_ik.loc[ik]["neutral_mass"]) for ik in dist]

        res = evaluate_pool(pool_smiles, pool_iks, pool_masses, specs_pos, proposal_cache, rng, true_ik)
        res.update({"split": "np_holdout", "molecule_id": true_ik, "formula": true_formula, "adduct_mode": args.adduct_mode})
        rows.append(res)

    df = pd.DataFrame(rows)
    df.to_json(args.out, orient="records", lines=True)

    # ---------- summary ----------
    # NOTE: coverage provides no signal for molecules with 0 positive-mode
    # spectra (all scores tie), so those are reported separately and excluded
    # from the coverage R@1 / MRR@25 headline.
    for split in ["visible", "np_holdout"]:
        sub = df[df["split"] == split]
        if len(sub) == 0:
            continue
        pos = sub[sub["n_pos_spec"] >= 1]
        neg = sub[sub["n_pos_spec"] == 0]
        print(f"\n=== {split} (n={len(sub)}) ===")
        print(f"  coverage R@1 (positive-mode only, n={len(pos)}): {pos['cov_r1'].mean():.3f}")
        print(f"  coverage MRR@25 (positive-mode only):            {pos['cov_mrr'].mean():.4f}")
        print(f"  coverage rank<=5 (positive-mode only):          {(pos['cov_rank1']<=5).mean():.3f}")
        print(f"  baseline MRR@25:       {sub['base_mrr'].mean():.4f}")
        r = pos[pos["base_rank1"] > 1]
        if len(r):
            print(f"  rescue (rank>1 -> rank1, positive-only): {(r['cov_rank1']==1).mean():.3f} (n={len(r)})")
        print(f"  negative-mode-only molecules (coverage no-op): {len(neg)} ({len(neg)/len(sub):.3f})")

    print(f"\nresults -> {args.out}; total {len(df)} molecules in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
