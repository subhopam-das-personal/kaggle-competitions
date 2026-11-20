#!/usr/bin/env python3
"""End-to-end baseline: load data -> features -> Combine-to-NFL model -> CV report.

Usage (from the repo root):
    python scripts/run_baseline.py [--target career_snaps]

Targets (see src/baseline.TARGETS):
    career_snaps           (regression, log1p)  [default]
    career_games_started   (regression, log1p)
    is_pro_bowler          (binary classification)

Requires the 9 CSVs in data/ (run scripts/download_data.sh first).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `src` importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import baseline, combine_features, data_loader, game_features  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", default="career_snaps", choices=list(baseline.TARGETS),
    )
    args = parser.parse_args()

    print("Loading data ...")
    players = data_loader.load_table("players")
    combine_results = data_loader.load_table("combine_results")
    combine_tracking = data_loader.load_table("combine_tracking")
    career = data_loader.load_table("player_career_successes")
    play = data_loader.load_table("player_play")

    print("Engineering Combine motion features ...")
    attempt_feats = combine_features.build_combine_features(combine_tracking)
    combine_player_feats = combine_features.player_level_combine_features(attempt_feats)

    print("Engineering game-performance features ...")
    play_feats = game_features.player_play_features(play)

    # Enrich the modeling frame with per-snap game features (optional but informative).
    career = game_features.career_targets(career)
    if not play_feats.empty:
        career = career.merge(play_feats, on="nfl_id", how="left")

    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    # Feature-group ablation (draft capital vs. static tests vs. tracking motion).
    ablation = baseline.run_feature_ablation(
        players, combine_results, combine_player_feats, career, target=args.target
    )
    ablation.to_csv(out_dir / f"feature_ablation_{args.target}.csv", index=False)

    # Full-model feature importances.
    result = baseline.run_baseline(
        players, combine_results, combine_player_feats, career, target=args.target
    )
    result["feature_importance"].to_csv(
        out_dir / f"feature_importance_{args.target}.csv", index=False
    )
    print(f"\nSaved outputs to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
