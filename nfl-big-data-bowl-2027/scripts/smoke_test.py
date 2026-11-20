#!/usr/bin/env python3
"""Synthetic-data smoke test of the full Combine -> NFL pipeline.

Generates a small dataset with a *planted* relationship between Combine speed and
career snaps, then runs data_loader -> combine_features -> game_features -> baseline and
asserts the pipeline (a) runs end-to-end and (b) recovers the planted signal (r2 > 0.3).

This does NOT touch real data; it validates the code paths are wired correctly.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import baseline, combine_features, data_loader, game_features  # noqa: E402

rng = np.random.default_rng(0)


def _gen_frames(nfl_id, event_id, drill_type, drill_name, attempt, max_speed, n=40):
    """Generate a 10 Hz tracking attempt with a plausible acceleration ramp."""
    dt = 0.1
    t = np.arange(n) * dt
    s = max_speed * (1.0 - np.exp(-t / 0.6))
    a = np.gradient(s, dt)
    dis = s * dt
    x = np.cumsum(dis)
    y = np.full(n, 20.0 + 0.05 * np.sin(t))
    if drill_type == "THREE_CONE_DRILL":
        direction = 90.0 + 45.0 * np.sin(t)  # direction changes over time
    else:
        direction = np.full(n, 90.0)
    base = pd.Timestamp("2025-03-02T18:00:00")
    time = [
        ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        for ts in (base + pd.to_timedelta(t, unit="s"))
    ]
    return pd.DataFrame(
        {
            "draft_year": 2025,
            "event_id": event_id,
            "nfl_id": nfl_id,
            "entity_type": "PLAYER",
            "time": time,
            "drill_type": drill_type,
            "drill_name": drill_name,
            "attempt": attempt,
            "x": x,
            "y": y,
            "s": s,
            "a": a,
            "dis": dis,
            "dir": direction,
        }
    )


def make_synthetic(tmp: Path) -> None:
    n = 90
    draft_years = np.repeat([2023, 2024, 2025], n // 3)
    nfl_ids = np.arange(1, n + 1, dtype="int32")

    players = pd.DataFrame(
        {
            "nfl_id": nfl_ids,
            "display_name": [f"Player {i}" for i in nfl_ids],
            "draft_year": draft_years,
            "nfl_position": np.random.choice(["WR", "CB", "T", "DE", "RB"], n),
            "birth_date": "2001-01-01",
            "college_name": "Test U",
            "college_conference": "SEC",
            "draft_round": np.random.randint(1, 8, n),
            "draft_pick_within_round": np.random.randint(1, 40, n),
            "draft_overall_pick": np.arange(1, n + 1),
        }
    )

    forty = rng.uniform(4.3, 5.3, n)
    max_speed = 12.0 - 0.8 * (forty - 4.3) + rng.normal(0, 0.1, n)
    combine_results = pd.DataFrame(
        {
            "draft_year": draft_years,
            "nfl_id": nfl_ids,
            "combine_position": players["nfl_position"],
            "combine_height": rng.normal(74.0, 3.0, n),
            "combine_weight": rng.normal(240.0, 30.0, n).astype(int),
            "hand_size": rng.normal(9.5, 0.7, n),
            "arm_length": rng.normal(32.0, 1.5, n),
            "wing_span": rng.normal(77.0, 3.0, n),
            "ten_yd_split": forty - rng.uniform(1.0, 1.2, n),
            "forty": forty,
            "vertical": rng.normal(35.0, 4.0, n),
            "broad_jump": rng.normal(120.0, 8.0, n),
            "three_cone": rng.normal(7.1, 0.2, n),
            "short_shuttle": rng.normal(4.3, 0.2, n),
            "bench_reps": rng.normal(20.0, 5.0, n),
            "ngs_athleticism_score": rng.integers(40, 99, n),
            "ngs_college_production_score": rng.normal(70.0, 8.0, n),
            "ngs_final_score": rng.normal(70.0, 8.0, n),
        }
    )

    # Planted signal: faster forty + higher max speed => more career snaps.
    snaps = 1500.0 - 700.0 * (forty - 4.8) + 350.0 * (max_speed - 8.5) + rng.normal(0, 120, n)
    career = pd.DataFrame(
        {
            "nfl_id": nfl_ids,
            "career_offensive_snaps": np.maximum(0, snaps).astype(int),
            "career_defensive_snaps": np.maximum(0, snaps * 0.5 + rng.normal(0, 50, n)).astype(int),
            "career_special_teams_snaps": rng.integers(0, 200, n),
            "career_games_active": np.maximum(1, (snaps / 25)).astype(int),
            "career_games_started": np.maximum(0, (snaps / 40)).astype(int),
            "ap_all_pro_1st_team": rng.integers(0, 2, n),
            "ap_all_pro_2nd_team": rng.integers(0, 2, n),
            "pro_bowl_original_ballot": rng.integers(0, 2, n),
        }
    )

    tracking_frames = []
    for i in range(n):
        tracking_frames.append(
            _gen_frames(
                nfl_ids[i], f"EVT{i:05d}", "FORTY_YARD_DASH", "40_YARD_DASH", 1, max_speed[i]
            )
        )
        tracking_frames.append(
            _gen_frames(
                nfl_ids[i], f"EVT{i:05d}_B", "THREE_CONE_DRILL", "THREE_CONE", 1, max_speed[i] * 0.85
            )
        )
    combine_tracking = pd.concat(tracking_frames, ignore_index=True)

    play = pd.DataFrame(
        {
            "game_id": np.tile(np.arange(2023010100, 2023010100 + 9), 50),  # 450 rows
            "play_id": rng.integers(1, 200, n * 5),
            "nfl_id": np.tile(nfl_ids, 5),
            "expected_points_added": rng.normal(0, 0.5, n * 5),
            "yards_gained": rng.integers(-5, 30, n * 5),
            "target": rng.integers(0, 2, n * 5).astype(float),
            "rec_yards": rng.uniform(0, 20, n * 5),
            "rush_yards": rng.uniform(0, 10, n * 5),
            "yards_after_catch": rng.uniform(0, 10, n * 5),
            "separation_at_pass_forward": rng.uniform(0, 5, n * 5),
            "cushion": rng.uniform(3, 10, n * 5),
            "sack": rng.uniform(0, 1, n * 5),
            "tackle": rng.uniform(0, 1, n * 5),
            "assist": rng.uniform(0, 1, n * 5),
            "tackle_for_loss": rng.uniform(0, 1, n * 5),
            "caused_forced_fumble": rng.uniform(0, 1, n * 5),
            "player_get_off": rng.uniform(0.5, 1.5, n * 5),
            "time_to_pressure": rng.uniform(2, 4, n * 5),
            "pressure_allowed": rng.integers(0, 2, n * 5).astype(float),
            "sack_allowed": rng.uniform(0, 1, n * 5),
            "time_to_pressure_allowed": rng.uniform(2, 4, n * 5),
            "peak_pressure_probability_allowed": rng.uniform(0, 0.5, n * 5),
        }
    )

    tables = {
        "players": players,
        "combine_results": combine_results,
        "combine_tracking": combine_tracking,
        "player_career_successes": career,
        "player_play": play,
    }
    for name, df in tables.items():
        df.to_csv(tmp / f"{name}.csv", index=False)


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        make_synthetic(tmp)
        print(f"Wrote synthetic tables to {tmp}")

        players = data_loader.load_table("players", data_dir=tmp)
        combine_results = data_loader.load_table("combine_results", data_dir=tmp)
        combine_tracking = data_loader.load_table("combine_tracking", data_dir=tmp)
        career = data_loader.load_table("player_career_successes", data_dir=tmp)
        play = data_loader.load_table("player_play", data_dir=tmp)

        print("Loaded dtypes (players):", dict(players.dtypes.astype(str)))

        attempt_feats = combine_features.build_combine_features(combine_tracking)
        combine_player_feats = combine_features.player_level_combine_features(attempt_feats)
        print(f"\nCombine motion features: {combine_player_feats.shape}")

        play_feats = game_features.player_play_features(play)
        career = game_features.career_targets(career).merge(play_feats, on="nfl_id", how="left")
        print(f"Career targets: {career.shape}")

        result = baseline.run_baseline(
            players, combine_results, combine_player_feats, career, target="career_snaps"
        )

        m = result["metrics"]
        assert m["n"] > 0, "no samples in CV"
        assert np.isfinite(m["r2"]), f"r2 not finite: {m}"
        assert not result["feature_importance"].empty, "empty feature importance"
        assert result["oof"].notna().sum() > 0, "no OOF predictions"

        # The planted signal should be recoverable.
        if m["r2"] <= 0.3:
            raise AssertionError(f"Expected r2 > 0.3 on planted signal, got {m['r2']:.3f}")

        print(f"\nSMOKE TEST PASSED: r2 = {m['r2']:.3f} (planted signal recovered)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
