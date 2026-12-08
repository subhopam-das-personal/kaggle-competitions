"""Simulate the coverage blend and rank-1 gate on the NP holdout.

The NP pool validation gives an absolute coverage R@1, but the notebook applies
coverage to an existing pipeline order. This script draws a plausible base rank
for the true structure from a prior, keeps a random distractor as rank 1 when
the true is not first, and measures the MRR change from the ranks-2..N blend and
from a coverage rank-1 gate.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from experiments.massfeas.reranker import ALL_ADDUCTS, KAPPA
from experiments.massfeas.validate_reranker import (
    NP_LIBS,
    POOL_SIZE,
    build_distractor_index,
    build_unique_structures,
    choose_specs,
    compute_candidate_coverages,
    load_test_data,
    sample_distractors,
)

OUT = "outputs"


def geometric_tail(p1, p_absent, alpha=0.9):
    """Rank distribution over 1..25 plus absent (index 0)."""
    tail = np.array([alpha ** (k - 2) for k in range(2, 26)], dtype=np.float64)
    tail = tail / tail.sum()
    p = np.zeros(26)
    p[1] = p1
    p[2:] = (1.0 - p1 - p_absent) * tail
    p[0] = p_absent
    return p


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def blended_order(base_order, cov, w):
    """Rank 1 fixed; ranks 2..N by 1/rank + w*z(cov)."""
    order = list(base_order)
    if w <= 0 or len(order) <= 2:
        return order
    rest = order[1:]
    ranks = np.arange(2, len(rest) + 2, dtype=np.float64)
    score = 1.0 / ranks + w * zscore(cov[rest])
    rest = [rest[i] for i in np.argsort(-score, kind="stable")]
    return order[:1] + rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-np", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--out", default=f"{OUT}/blend_simulation.json")
    args = ap.parse_args()

    uniq = build_unique_structures()
    mass_arr, ik_arr, _ = build_distractor_index(uniq)
    uniq_by_ik = uniq.set_index("inchikey14")
    np_uniq = uniq[uniq["ingest_lib"].isin(NP_LIBS)]
    np_iks = np_uniq["inchikey14"].unique()
    rng = np.random.default_rng(args.seed + 1)
    sample = rng.choice(np_iks, size=min(args.n_np, len(np_iks)), replace=False)

    tr_np = pd.read_parquet(
        "data/train.parquet",
        columns=["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"],
        filters=[("ingest_lib", "in", list(NP_LIBS))],
    )
    tr_np = tr_np[tr_np["inchikey14"].isin(set(sample))]
    print("NP spectra", len(tr_np))

    cache, pools = {}, []
    for true_ik in sample:
        row = uniq_by_ik.loc[true_ik]
        true_smi = row["normalized_smiles"]
        true_mass = float(row["neutral_mass"])
        true_formula = row["molecular_formula"]
        ssub = tr_np[tr_np["inchikey14"] == true_ik]
        all_specs = [
            (s["ms2_mzs"], s["ms2_normalized_intensities"], s["precursor_mz"], s["adduct"])
            for _, s in ssub.iterrows()
            if s["adduct"] in ALL_ADDUCTS
        ]
        specs = choose_specs(all_specs, "hybrid")[:3]
        dist = sample_distractors(
            true_ik, true_mass, true_formula, uniq, mass_arr, ik_arr, rng
        )
        pool_iks = [true_ik] + dist
        pool_smiles = [true_smi] + [uniq_by_ik.loc[ik]["normalized_smiles"] for ik in dist]
        pool_masses = [true_mass] + [float(uniq_by_ik.loc[ik]["neutral_mass"]) for ik in dist]
        cov, _ = compute_candidate_coverages(pool_smiles, pool_masses, specs, cache)
        pools.append({"cov": np.nan_to_num(cov), "n": len(pool_smiles), "n_spec": len(specs)})
    print("pools", len(pools), "with specs", sum(p["n_spec"] > 0 for p in pools))

    priors = {
        "plan_H15": geometric_tail(0.53, 0.32),
        "mrr531_H36": geometric_tail(0.45, 0.19),
        "headroom_20": geometric_tail(0.50, 0.30),
        "headroom_40": geometric_tail(0.40, 0.20),
    }
    weights = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    margins = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    sim_rng = np.random.default_rng(args.seed + 7)
    results = {}
    for pname, p in priors.items():
        # sample base rank of the true for each pool/trial
        base_ranks = sim_rng.choice(26, size=(args.trials, len(pools)), p=p)
        mrr = {}
        for w in weights:
            vals = np.zeros((args.trials, len(pools)))
            for ti in range(args.trials):
                for pi, pool in enumerate(pools):
                    k = int(base_ranks[ti, pi])
                    n = pool["n"]
                    if k == 0 or k > n or n < 2:
                        vals[ti, pi] = 0.0
                        continue
                    if k == 1:
                        base_order = [0] + list(sim_rng.permutation(np.arange(1, n)))
                    else:
                        others = list(sim_rng.permutation(np.arange(1, n)))
                        base_order = [others[0]] + others[1:]
                        base_order.insert(k - 1, 0)
                        base_order = base_order[:n]
                    order = blended_order(base_order, pool["cov"], w)
                    new_rank = order.index(0) + 1
                    vals[ti, pi] = 1.0 / new_rank if new_rank <= 25 else 0.0
            mrr[w] = float(vals.mean())
        base = mrr[0.0]
        results[pname] = {
            "base": base,
            "delta": {str(w): round(mrr[w] - base, 6) for w in weights},
            "mrr": {str(w): round(mrr[w], 6) for w in weights},
        }
        print(f"\n{pname}: base {base:.4f}")
        for w in weights:
            print(f"  w={w:<4g} MRR={mrr[w]:.4f} delta={mrr[w]-base:+.4f}")

    # rank-1 gate on top of the safe blend: choose the best-coverage non-leader
    # challenger; fire only above a margin (and optionally a weak-leader cap).
    GATE_BLEND_W = 0.35
    leader_maxes = (1.0, 0.45)
    gate_results = {}
    for pname, p in priors.items():
        base_ranks = sim_rng.choice(26, size=(args.trials, len(pools)), p=p)
        gate = {}
        for lmax in leader_maxes:
            for m in margins:
                fixes = harms = fires = 0
                mrr_sum = 0.0
                mrr_base_sum = 0.0
                for ti in range(args.trials):
                    for pi, pool in enumerate(pools):
                        k = int(base_ranks[ti, pi])
                        cov = pool["cov"]
                        n = pool["n"]
                        if k == 0 or k > n or n < 2:
                            continue
                        if k == 1:
                            base_order = [0] + list(sim_rng.permutation(np.arange(1, n)))
                        else:
                            others = list(sim_rng.permutation(np.arange(1, n)))
                            base_order = [others[0]] + others[1:]
                            base_order.insert(k - 1, 0)
                            base_order = base_order[:n]
                        ob = blended_order(base_order, cov, GATE_BLEND_W)
                        rank_ob = ob.index(0) + 1
                        leader = ob[0]
                        chal = max(ob[1:], key=lambda j: cov[j])
                        fired = float(cov[chal] - cov[leader]) > m and float(cov[leader]) < lmax
                        if fired:
                            og = [chal, leader] + [j for j in ob if j not in (chal, leader)]
                        else:
                            og = ob
                        rank_og = og.index(0) + 1
                        mrr_sum += 1.0 / rank_og if rank_og <= 25 else 0.0
                        mrr_base_sum += 1.0 / rank_ob if rank_ob <= 25 else 0.0
                        if fired:
                            fires += 1
                            fixes += int(rank_og == 1 and rank_ob != 1)
                            harms += int(rank_ob == 1 and rank_og != 1)
                key = f"lmax{lmax:g}_m{m:g}"
                gate[key] = {
                    "fires": fires, "fixes": fixes, "harms": harms,
                    "mrr": round(mrr_sum / (args.trials * len(pools)), 6),
                    "mrr_no_gate": round(mrr_base_sum / (args.trials * len(pools)), 6),
                }
        gate_results[pname] = gate
        print(f"\ngate {pname} (blend w={GATE_BLEND_W:g}):")
        for lmax in leader_maxes:
            for m in margins:
                g = gate[f"lmax{lmax:g}_m{m:g}"]
                print(f"  lmax={lmax:g} margin={m:g}: fires={g['fires']:5d} fixes={g['fixes']:5d} "
                      f"harms={g['harms']:5d} MRR={g['mrr']:.4f} (no gate {g['mrr_no_gate']:.4f})")

    with open(args.out, "w") as handle:
        json.dump({"blend": results, "gate": gate_results}, handle, indent=1)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
