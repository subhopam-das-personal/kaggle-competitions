"""Train the feasibility-feature LightGBM ranker (plan idea #2) and validate it.

Training set: 300 natural-product pools (true structure + formula-isomer and
mass-decoy distractors) from train.parquet. Validation: held-out NP pools plus
the real visible pre-E180X candidate lists (rank 1 fixed).

Usage:
  python3 -m experiments.massfeas.train_feasibility_ranker \
      --visible outputs/visible_pre_e180x_smoke.csv --n-np 300 --out outputs/feas_ranker.txt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .feasibility_features import FEATURE_COLS, training_frame, zscore

try:
    import lightgbm as lgb
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"lightgbm unavailable: {exc}")


def group_sizes(frame):
    return frame.groupby("molecule_id", sort=False).size().to_numpy()


def fit_ranker(train, features, seed=0, n_estimators=250):
    train = train.sort_values("molecule_id", kind="stable").reset_index(drop=True)
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=n_estimators,
        learning_rate=0.04,
        num_leaves=7,
        max_depth=4,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=3.0,
        random_state=seed,
        n_jobs=4,
    )
    model.fit(
        train[features].astype(float).fillna(0.0).values,
        train["label"].astype(int).values,
        group=group_sizes(train),
    )
    return model


def rank_of(order, true_idx):
    return order.index(true_idx) + 1 if true_idx in order else 26


def mrr(rank):
    return 1.0 / rank if 1 <= rank <= 25 else 0.0


def evaluate_np(model, frame, features):
    """Absolute ranking on NP pools (no pipeline prior)."""
    out = []
    for mid, g in frame.groupby("molecule_id", sort=False):
        g = g.reset_index(drop=True)
        score = model.predict(g[features].astype(float).fillna(0.0).values)
        order = list(np.argsort(-score, kind="stable"))
        true_idx = int(np.flatnonzero(g["label"].values == 1)[0])
        out.append({"molecule_id": mid, "rank": rank_of(order, true_idx), "n": len(g)})
    df = pd.DataFrame(out)
    return df


def evaluate_visible(model, frame, features, alphas=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)):
    """Rank 1 fixed; blend prior 1/rank with z(model score) on ranks 2..N."""
    results = {}
    for alpha in alphas:
        ranks = []
        for mid, g in frame.groupby("molecule_id", sort=False):
            g = g.reset_index(drop=True)
            base_rank = g["base_rank"].astype(float).values
            score = model.predict(g[features].astype(float).fillna(0.0).values)
            if alpha > 0:
                blend = 1.0 / base_rank + alpha * zscore(score)
            else:
                blend = 1.0 / base_rank
            # rank 1 fixed
            rest = np.arange(1, len(g))
            rest = rest[np.argsort(-blend[rest], kind="stable")]
            order = [0] + list(rest)
            true_idx = int(np.flatnonzero(g["label"].values == 1)[0]) if (g["label"] == 1).any() else -1
            ranks.append(rank_of(order, true_idx))
        results[alpha] = {
            "mrr": float(np.mean([mrr(r) for r in ranks])),
            "r1": float(np.mean([r == 1 for r in ranks])),
            "rescues": int(sum(1 for a, b in zip(ranks, frame.groupby("molecule_id", sort=False)) if False)),
            "ranks": ranks,
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visible", default="outputs/visible_pre_e180x_smoke.csv")
    ap.add_argument("--n-np", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/feas_ranker.txt")
    args = ap.parse_args()

    t0 = time.time()
    np_frame, vis_frame = training_frame(args.visible, n_np=args.n_np, seed=args.seed)
    print(f"frames: NP {np_frame.shape}, visible {vis_frame.shape} in {time.time()-t0:.1f}s")
    print("NP label sum", int(np_frame.label.sum()), "groups", np_frame.molecule_id.nunique())

    features = [c for c in FEATURE_COLS if c in np_frame.columns and np_frame[c].notna().any()]
    # The NP pools have a random base rank; never train on it.
    print("features", features)

    # GroupKFold CV on the NP pools.
    from sklearn.model_selection import GroupKFold

    groups = np_frame["molecule_id"].values
    gkf = GroupKFold(n_splits=5)
    cv_ranks = []
    for fold, (tr, te) in enumerate(gkf.split(np_frame, groups=groups)):
        model = fit_ranker(np_frame.iloc[tr], features, seed=args.seed + fold)
        ev = evaluate_np(model, np_frame.iloc[te], features)
        cv_ranks.extend(ev["rank"].tolist())
        print(f"  fold {fold}: n={len(ev)} R@1={np.mean(ev['rank']==1):.3f} "
              f"MRR={np.mean([mrr(r) for r in ev['rank']]):.3f}")
    print(f"NP CV: R@1={np.mean(np.array(cv_ranks)==1):.3f} "
          f"MRR={np.mean([mrr(r) for r in cv_ranks]):.3f}")

    # Train on all NP pools.
    model = fit_ranker(np_frame, features, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(args.out)
    print("wrote", args.out, "size", Path(args.out).stat().st_size)

    # Transfer to the real visible lists.
    if vis_frame is not None and len(vis_frame):
        res = evaluate_visible(model, vis_frame, features)
        base = res[0.0]["mrr"]
        print(f"\nvisible transfer (n={vis_frame.molecule_id.nunique()}): base MRR={base:.4f}")
        for alpha, r in res.items():
            print(f"  alpha={alpha:<4g} MRR={r['mrr']:.4f} R@1={r['r1']:.4f}")
        with open(str(args.out) + ".visible.json", "w") as handle:
            json.dump({str(k): {"mrr": v["mrr"], "r1": v["r1"], "ranks": v["ranks"]} for k, v in res.items()}, handle)

    # Report the feature importance.
    booster = model.booster_
    imp = sorted(zip(features, booster.feature_importance(importance_type="gain")), key=lambda x: -x[1])
    print("\nfeature importance (gain):")
    for name, gain in imp:
        print(f"  {name:20s} {gain:.1f}")


if __name__ == "__main__":
    main()
