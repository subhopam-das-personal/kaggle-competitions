"""Regular-season NFL game performance -> per-player targets & features.

The competition's *outcome* side. ``player_career_successes.csv`` provides career
outcomes (snaps, starts, accolades); ``player_play.csv`` provides per-snap Next Gen
Stats we aggregate into position-aware performance features; ``game_tracking_*.csv``
provides in-game motion features analogous to the Combine side.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- targets
def career_targets(career: pd.DataFrame) -> pd.DataFrame:
    """Return career outcomes with convenience derived columns.

    Adds ``career_total_snaps`` (off + def + st) and a binary ``is_pro_bowler``.
    """
    out = career.copy()
    out["career_total_snaps"] = (
        out["career_offensive_snaps"].fillna(0)
        + out["career_defensive_snaps"].fillna(0)
        + out["career_special_teams_snaps"].fillna(0)
    )
    out["is_pro_bowler"] = (out["pro_bowl_original_ballot"].fillna(0) > 0).astype("int8")
    return out


# ------------------------------------------------------------------ per-play features
def player_play_features(play: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ``player_play.csv`` to one row per ``nfl_id``.

    Computes volume + efficiency aggregates across the player's snaps. Only applies a
    metric when it is defined for the player's lined-up position (metrics are sparse by
    position by construction).
    """
    if play.empty:
        return pd.DataFrame()

    g = play.groupby("nfl_id", dropna=False)

    agg_spec: dict[str, list[str]] = {
        # volume / opportunity
        "game_id": ["nunique"],
        "expected_points_added": ["sum", "mean", "count"],
        "yards_gained": ["sum", "mean"],
        # receiving / ball carrier
        "target": ["sum"],
        "rec_yards": ["sum"],
        "rush_yards": ["sum"],
        "yards_after_catch": ["sum"],
        "separation_at_pass_forward": ["mean"],
        "cushion": ["mean"],
        # pass rush / defense
        "sack": ["sum"],
        "tackle": ["sum"],
        "assist": ["sum"],
        "tackle_for_loss": ["sum"],
        "caused_forced_fumble": ["sum"],
        "player_get_off": ["mean"],
        "time_to_pressure": ["mean"],
        # pass protection
        "pressure_allowed": ["sum"],
        "sack_allowed": ["sum"],
        "time_to_pressure_allowed": ["mean"],
        "peak_pressure_probability_allowed": ["mean"],
    }
    # Restrict to columns actually present (robust to partial/synthetic inputs).
    agg_spec = {k: v for k, v in agg_spec.items() if k in play.columns}

    out = g.agg(**{f"{k}_{fn}": (k, fn) for k, fns in agg_spec.items() for fn in fns})
    out = out.reset_index()
    out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]

    # Per-snap EPA efficiency (better than raw EPA when snap counts differ).
    if "expected_points_added_count" in out.columns:
        out["epa_per_snap"] = out["expected_points_added_sum"] / out[
            "expected_points_added_count"
        ].replace(0, np.nan)

    out = out.rename(columns={"game_id_nunique": "n_games", "target_sum": "n_targets"})
    return out


def game_tracking_features(tracking: pd.DataFrame) -> pd.DataFrame:
    """Aggregate in-game tracking frames to per-player motion features.

    Computes speed/acceleration/distance profiles analogous to the Combine side, so the
    two can be compared directly. Accepts a concatenation of the three season files.
    """
    if tracking.empty:
        return pd.DataFrame()

    g = tracking.groupby("nfl_id", dropna=False)
    out = g.agg(
        n_frames=("nfl_id", "size"),
        max_speed_game=("s", "max"),
        mean_speed_game=("s", "mean"),
        p95_speed_game=("s", lambda x: x.quantile(0.95)),
        max_accel_game=("a", "max"),
        min_accel_game=("a", "min"),
        total_distance_game=("dis", "sum"),
    ).reset_index()

    # Direction changes (circular) computed per player.
    def _turns(d: pd.Series) -> float:
        d = d.dropna().to_numpy()
        if len(d) < 2:
            return float("nan")
        dd = (np.diff(d) + 180.0) % 360.0 - 180.0
        return float(np.sum(np.abs(dd) > 60.0))

    if "dir" in tracking.columns:
        turns = tracking.groupby("nfl_id", dropna=False)["dir"].apply(_turns).rename(
            "n_direction_changes_game"
        )
        out = out.merge(turns.reset_index(), on="nfl_id", how="left")

    return out


# ------------------------------------------------------------------------- dataset glue
def merge_player_tables(
    players: pd.DataFrame,
    combine_results: pd.DataFrame | None = None,
    career: pd.DataFrame | None = None,
    play_feats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-join the per-player tables on ``nfl_id`` into a single modeling frame."""
    df = players.copy()
    if combine_results is not None:
        df = df.merge(combine_results, on="nfl_id", how="left", suffixes=("", "_cr"))
    if career is not None:
        df = df.merge(career, on="nfl_id", how="left", suffixes=("", "_car"))
    if play_feats is not None:
        df = df.merge(play_feats, on="nfl_id", how="left", suffixes=("", "_pp"))
    return df
