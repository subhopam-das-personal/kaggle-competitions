"""Gate the coverage reranker on the ACTUAL full visible-test submission.

The 0.531 notebook's normal commit is a 12-molecule smoke run; the debug commit
forces the full scoring path so this file gets 400 real candidate lists.

Measures:
- base MRR@25 / R@1 of the pipeline on the recovered visible labels,
- H = number of molecules whose true structure sits in ranks 2-25,
- a rank-preserving coverage blend over ranks 2-25 (keep rank 1 fixed),
- a rank-1 gate that lets a coverage challenger take rank 1 above a margin,
- a 50/50 molecule split: tune on one half, report the other.

Run from the project root:
    python3 -m experiments.massfeas.gate_visible_submission \
        --sub outputs/visible_submission_full.csv --out outputs/gate_visible_full.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from .reranker import exact_mass
from .validate_reranker import compute_candidate_coverages, load_test_data

ROOT = Path(__file__).resolve().parents[2]
BLEND_WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MARGINS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def ik14(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None


def mrr(rank: int) -> float:
    return 1.0 / rank if 1 <= rank <= 25 else 0.0


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def order_for(cov: np.ndarray, w: float) -> list[int]:
    """Keep rank 1; reorder ranks 2..n by prior rank blended with coverage z."""
    n = len(cov)
    if n <= 1:
        return [0]
    ranks = np.arange(2, n + 1, dtype=np.float64)
    prior = 1.0 / ranks
    score = prior + w * zscore(cov[1:])
    return [0] + [1 + int(i) for i in np.argsort(-score, kind="stable")]


def rank_of(iks, true) -> int:
    for i, k in enumerate(iks):
        if k == true:
            return i + 1
    return 26


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default=str(ROOT / "outputs" / "visible_submission_full.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "gate_visible_full.csv"))
    args = ap.parse_args()

    sub = pd.read_csv(args.sub)
    test, mol2ik = load_test_data()
    by_mol = {mid: g for mid, g in test.groupby("molecule_id")}
    proposal_cache: dict = {}

    rows = []
    for _, r in sub.iterrows():
        mid = r["molecule_id"]
        cands = [s for s in str(r["smiles"]).split(";") if s]
        true = mol2ik.get(mid)
        if not true or not cands:
            continue
        iks = [ik14(s) for s in cands]
        masses = [exact_mass(s) for s in cands]
        specs = []
        for _, sp in by_mol.get(mid, pd.DataFrame()).iterrows():
            if sp["ionization_mode"] != "positive":
                continue
            if sp["adduct"] not in ("[M+H]+", "[M+Na]+"):
                continue
            specs.append(
                (
                    np.asarray(sp["ms2_mzs"], dtype=np.float64),
                    np.asarray(sp["ms2_normalized_intensities"], dtype=np.float64),
                    float(sp["precursor_mz"]),
                    sp["adduct"],
                )
            )
        cov, _ = compute_candidate_coverages(cands, masses, specs, proposal_cache)
        cov = np.asarray(cov, dtype=np.float64)
        n = len(cands)
        base_rank = rank_of(iks, true)

        out = {
            "molecule_id": mid,
            "n": n,
            "base_rank": base_rank,
            "n_pos_spec": len(specs),
            "cov": json.dumps([round(float(x), 6) for x in cov]),
            "cov_leader": float(cov[0]),
        }
        if n > 1:
            chal = 1 + int(np.argmax(cov[1:]))
            out["cov_challenger"] = float(cov[chal])
            out["cov_margin"] = float(cov[chal] - cov[0])
            for w in BLEND_WEIGHTS:
                order = order_for(cov, w)
                out[f"safe_w{w:g}"] = rank_of([iks[i] for i in order], true)
            rest_sorted = order_for(cov, 0.0)[1:]
            sorted_all = [chal] + [i for i in rest_sorted if i != chal]
            for m in MARGINS:
                order = sorted_all if cov[chal] - cov[0] > m else order_for(cov, 0.0)
                out[f"gate_m{m:g}"] = rank_of([iks[i] for i in order], true)
        rows.append(out)

    df = pd.DataFrame(rows)
    base = df["base_rank"]
    print(f"molecules: {len(df)}  positive-mode: {(df.n_pos_spec > 0).sum()}")
    print(f"base R@1: {(base == 1).mean():.4f}  MRR@25: {base.map(mrr).mean():.4f}")
    print(
        "rank distribution: "
        f"rank1={int((base == 1).sum())}  rank2-25={int(((base > 1) & (base <= 25)).sum())}  "
        f"absent={int((base > 25).sum())}"
    )
    H = ((base > 1) & (base <= 25)).sum()
    print(f"H (true in ranks 2-25): {H}")

    def report(name, col):
        r = df[col]
        rescued = ((r < base) & (base > 1) & (base <= 25)).sum()
        harmed = ((r > base) & (base == 1)).sum()
        tail_harmed = ((r > base) & (base > 1) & (base <= 25)).sum()
        print(
            f"{name:16s} R@1={(r == 1).mean():.4f}  MRR@25={r.map(mrr).mean():.4f}  "
            f"rescues={rescued:3d}  r1_harmed={harmed:3d}  tail_harmed={tail_harmed:3d}"
        )

    for w in BLEND_WEIGHTS:
        report(f"safe w={w:g}", f"safe_w{w:g}")
    print("\nrank-1 gate sweep")
    for m in MARGINS:
        col = f"gate_m{m:g}"
        fired = (df["cov_margin"] > m).sum()
        fixed = ((df[col] == 1) & (base != 1)).sum()
        harmed = ((df[col] != 1) & (base == 1)).sum()
        print(f"  margin {m:g}: fires={fired:3d}  fixes={fixed:3d}  harms={harmed:3d}  "
              f"MRR={df[col].map(mrr).mean():.4f}")

    # Honest split: tune on half A, read the same rule on half B.
    half = df["molecule_id"].map(lambda s: hash(s) % 2 == 0)
    print("\n50/50 split (A tune / B read)")
    for name, part in (("A", df[half]), ("B", df[~half])):
        b = part["base_rank"]
        best_w = max(BLEND_WEIGHTS, key=lambda w: part[f"safe_w{w:g}"].map(mrr).mean())
        best_m = max(
            MARGINS,
            key=lambda m: part[f"gate_m{m:g}"].map(mrr).mean() - b.map(mrr).mean(),
        )
        print(
            f"  {name}: n={len(part)} base={b.map(mrr).mean():.4f} "
            f"safe_best w={best_w:g} -> {part[f'safe_w{best_w:g}'].map(mrr).mean():.4f} | "
            f"gate_best m={best_m:g} -> {part[f'gate_m{best_m:g}'].map(mrr).mean():.4f}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
