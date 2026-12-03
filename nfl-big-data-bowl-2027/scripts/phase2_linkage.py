#!/usr/bin/env python3
"""Phase 2: draft-controlled Combine-tracking -> in-game performance linkage.

Two position groups, two coach-usable stories:
- WR  : Combine deceleration / change-of-direction -> in-game separation at pass-forward.
- DL  : Combine first-step burst -> in-game pass-rush get-off (time to LOS).

For each group we report (a) draft-controlled partial Spearman correlations of Combine
traits vs performance and (b) a Ridge CV comparison of draft-only vs draft+Combine, so
the *marginal* (non-obvious) signal of Combine tracking is explicit.

Usage:
    python scripts/phase2_linkage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import combine_features, data_loader, linkage  # noqa: E402

MIN_SNAPS = 20  # minimum per-snap observations for a stable per-player target


def _target_mean(play: pd.DataFrame, nfl_ids, positions: list[str], col: str,
                 min_n: int = MIN_SNAPS) -> pd.DataFrame:
    sub = play[play["nfl_id"].isin(nfl_ids) & play["lined_up_position"].isin(positions)]
    agg = sub.groupby("nfl_id")[col].agg(["mean", "count"]).reset_index()
    agg.columns = ["nfl_id", f"{col}_mean", f"{col}_n"]
    return agg[agg[f"{col}_n"] >= min_n]


def main() -> int:
    print("Loading data ...")
    players = data_loader.load_table("players")
    combine_results = data_loader.load_table("combine_results")
    combine_tracking = data_loader.load_table("combine_tracking")
    play = data_loader.load_table("player_play")

    print("Building Combine motion features ...")
    attempt_feats = combine_features.build_combine_features(combine_tracking)
    wr_feats = combine_features.drill_specific_features(
        attempt_feats, ["SKILL_DRILLS_WR"], prefix="wr"
    )
    dl_feats = combine_features.drill_specific_features(
        attempt_feats, ["SKILL_DRILLS_DL"], prefix="dl"
    )

    static = combine_results[
        ["nfl_id", "forty", "vertical", "three_cone", "short_shuttle", "ten_yd_split"]
    ]
    base = players[["nfl_id", "draft_year", "draft_overall_pick", "nfl_position"]]

    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    results = {}

    # ---------------- WR: deceleration/COD -> separation ----------------
    wr_ids = set(combine_results.loc[combine_results["combine_position"] == "WR", "nfl_id"])
    sep = _target_mean(play, wr_ids, ["WR", "SLOT_WR"], "separation_at_pass_forward")
    wr_data = base.merge(static, on="nfl_id").merge(wr_feats, on="nfl_id").merge(sep, on="nfl_id")
    wr_data = wr_data[wr_data["nfl_id"].isin(wr_ids)]
    wr_combine_cols = [
        "wr_min_accel", "wr_decel_rate", "wr_decel_count", "wr_dir_change_rate",
        "wr_n_direction_changes", "wr_curvature", "wr_turn_asymmetry", "wr_max_speed",
        "wr_max_accel", "forty", "vertical", "three_cone", "short_shuttle",
    ]
    res_wr = linkage.analyze_position("WR", "separation_at_pass_forward_mean", wr_data, wr_combine_cols)
    linkage.print_analysis(res_wr)
    results["WR"] = res_wr

    # ---------------- DL: first-step burst -> get-off ----------------
    dl_ids = set(combine_results.loc[combine_results["combine_position"] == "DL", "nfl_id"])
    get_off = _target_mean(play, dl_ids, ["EDGE", "INTERIOR_LINE"], "player_get_off")
    dl_data = base.merge(static, on="nfl_id").merge(dl_feats, on="nfl_id").merge(get_off, on="nfl_id")
    dl_data = dl_data[dl_data["nfl_id"].isin(dl_ids)]
    # player_get_off: LOWER = faster first step = better. analyze_position flips it.
    dl_combine_cols = [
        "dl_max_accel", "dl_max_speed", "dl_min_accel", "dl_decel_rate", "dl_dir_change_rate",
        "dl_curvature", "ten_yd_split", "forty", "vertical", "short_shuttle",
    ]
    res_dl = linkage.analyze_position("DL", "player_get_off_mean", dl_data, dl_combine_cols,
                                      higher_is_better=False)
    linkage.print_analysis(res_dl)
    results["DL"] = res_dl

    # --- static vs tracking decomposition for DL (the non-obvious signal) ---
    dl_static = dl_data[["forty", "ten_yd_split", "vertical", "short_shuttle", "three_cone"]]
    dl_track = dl_data[[c for c in dl_data.columns if c.startswith("dl_")]]
    dl_target = -dl_data["player_get_off_mean"]  # faster get-off = larger
    dl_decomp = linkage.cv_feature_decomposition(
        linkage.draft_features(dl_data), dl_static, dl_track, dl_target,
        dl_data["draft_year"].astype(int),
    )
    print("\nDL CV decomposition (Ridge, GroupKFold by draft year):")
    for name, m in dl_decomp.items():
        print(f"  {name:22s} Spearman {m['spearman']:+.3f}  R2 {m['r2']:+.3f}  MAE {m['mae']:.3f}")
    pd.DataFrame(dl_decomp).T.reset_index().rename(columns={"index": "feature_set"}).to_csv(
        out_dir / "DL_cv_decomposition.csv", index=False
    )

    # ---------------- save ----------------
    for name, res in results.items():
        res["partial_corr"].to_csv(out_dir / f"{name}_partial_corr.csv", index=False)
        summary = pd.DataFrame(
            {
                "model": ["draft_only", "draft_plus_combine"],
                **{k: [res["draft_only"][k], res["draft_plus_combine"][k]]
                   for k in ["spearman", "r2", "mae"]},
                "n": [res["n"], res["n"]],
            }
        )
        summary.to_csv(out_dir / f"{name}_cv.csv", index=False)
    print(f"\nSaved partial correlations and CV to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
