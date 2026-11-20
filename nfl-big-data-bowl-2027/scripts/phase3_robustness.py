#!/usr/bin/env python3
"""Phase 3 robustness checks for the DL turn-asymmetry -> get-off linkage.

Produces:
1. Bootstrap 95% CIs for the key Spearman correlations (raw and partial).
2. A permutation test for the partial correlation (turn asymmetry vs get-off,
   controlling forty).
3. A sensitivity analysis of the partial correlation to the minimum-snaps threshold.

Run:  python scripts/phase3_robustness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import combine_features, data_loader, linkage  # noqa: E402

N_BOOT = 2000
N_PERM = 2000
SEED = 0


def build_dl_data(min_snaps: int = 20) -> pd.DataFrame:
    players = data_loader.load_table("players")
    cr = data_loader.load_table("combine_results")
    ct = data_loader.load_table("combine_tracking")
    play = data_loader.load_table("player_play")

    attempt = combine_features.build_combine_features(ct)
    dl_feats = combine_features.drill_specific_features(attempt, ["SKILL_DRILLS_DL"], "dl")
    dl_ids = set(cr.loc[cr["combine_position"] == "DL", "nfl_id"])

    go = (
        play[play["nfl_id"].isin(dl_ids) & play["lined_up_position"].isin(["EDGE", "INTERIOR_LINE"])]
        .groupby("nfl_id")["player_get_off"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "get_off", "count": "n_snaps"})
    )
    go = go[go["n_snaps"] >= min_snaps].reset_index()

    data = (
        players[["nfl_id", "draft_overall_pick"]]
        .merge(cr[["nfl_id", "forty", "ten_yd_split"]], on="nfl_id")
        .merge(dl_feats, on="nfl_id")
        .merge(go, on="nfl_id")
    )
    data["get_off_fast"] = -data["get_off"]
    return data


def _masked(x, y, c=None):
    if c is None:
        m = x.notna() & y.notna()
        return x[m].to_numpy(), y[m].to_numpy()
    m = x.notna() & y.notna() & c.notna()
    return x[m].to_numpy(), y[m].to_numpy(), c[m].to_numpy()


def raw_spearman(x, y):
    a, b = _masked(x, y)
    return spearmanr(a, b).statistic


def partial_spearman_np(x, y, c):
    a, b, cc = _masked(x, y, c)
    from scipy.stats import rankdata
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(cc)
    X = np.column_stack([np.ones(len(ra)), rc])
    ra_r = ra - X @ np.linalg.lstsq(X, ra, rcond=None)[0]
    rb_r = rb - X @ np.linalg.lstsq(X, rb, rcond=None)[0]
    return float(np.corrcoef(ra_r, rb_r)[0, 1])


def bootstrap_ci(stat_fn, *args, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(args[0])
    idx = np.arange(n)
    stats = []
    for _ in range(n_boot):
        b = rng.choice(idx, size=n, replace=True)
        stats.append(stat_fn(*[a.iloc[b] if hasattr(a, "iloc") else a[b] for a in args]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi), np.array(stats)


def permutation_test(stat_fn, x, y, c, n_perm=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    obs = stat_fn(x, y, c)
    null = []
    x_vals = x.to_numpy()
    for _ in range(n_perm):
        xp = pd.Series(rng.permutation(x_vals), index=x.index)
        null.append(stat_fn(xp, y, c))
    null = np.array(null)
    p = float((np.abs(null) >= np.abs(obs)).mean())
    return obs, p, null


def main() -> int:
    data = build_dl_data(min_snaps=20)
    ta = data["dl_turn_asymmetry"]
    fast = data["get_off_fast"]
    forty = data["forty"]
    draft = linkage.draft_features(data)["draft_overall_pick"]

    print(f"n = {len(data)}")
    print("\n=== Observed statistics ===")
    r_raw = raw_spearman(ta, fast)
    r_pforty = partial_spearman_np(ta, fast, forty)
    r_pdraft = partial_spearman_np(ta, fast, draft)
    print(f"  raw spearman (turn_asymmetry, get_off_fast)     = {r_raw:+.3f}")
    print(f"  partial spearman | forty                        = {r_pforty:+.3f}")
    print(f"  partial spearman | draft                        = {r_pdraft:+.3f}")

    print(f"\n=== Bootstrap 95% CI (percentile, n_boot={N_BOOT}) ===")
    for name, fn, args in [
        ("raw spearman", raw_spearman, (ta, fast)),
        ("partial | forty", partial_spearman_np, (ta, fast, forty)),
        ("partial | draft", partial_spearman_np, (ta, fast, draft)),
    ]:
        lo, hi, _ = bootstrap_ci(fn, *args)
        print(f"  {name:18s} [{lo:+.3f}, {hi:+.3f}]")

    print("\n=== Permutation test (partial | forty, n_perm=%d) ===" % N_PERM)
    obs, p, null = permutation_test(partial_spearman_np, ta, fast, forty)
    print(f"  observed partial r = {obs:+.3f}, p = {p:.4f}  "
          f"(null |r| >= {abs(obs):.3f} in {(np.abs(null) >= abs(obs)).sum()}/{N_PERM} perms)")

    print("\n=== Sensitivity to minimum-snaps threshold ===")
    print(f"  {'min_snaps':>10} {'n':>4} {'partial|forty':>14} {'raw':>8}")
    for ms in [5, 10, 15, 20, 25, 30, 40]:
        d = build_dl_data(min_snaps=ms)
        if len(d) < 20:
            continue
        pf = partial_spearman_np(d["dl_turn_asymmetry"], d["get_off_fast"], d["forty"])
        rr = raw_spearman(d["dl_turn_asymmetry"], d["get_off_fast"])
        print(f"  {ms:>10} {len(d):>4} {pf:>+14.3f} {rr:>+8.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
