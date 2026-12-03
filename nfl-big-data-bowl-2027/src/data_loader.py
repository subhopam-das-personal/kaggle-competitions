"""Memory-efficient loading of the 9 competition CSVs.

The raw data is ~2.2 GiB, dominated by the three `game_tracking_*.csv` files and
`combine_tracking.csv`. We (a) narrow integer/bool columns to the smallest safe dtype,
(b) narrow floating-point columns to float32 (sufficient for 10 Hz tracking and NGS
metrics), and (c) cache each table to Parquet so subsequent runs are fast.

Environment
-----------
- ``NFL_DATA_DIR`` overrides the default data directory (default: ``../data`` relative to
  this package, i.e. ``nfl-big-data-bowl-2027/data``).
- Parquet cache lives in ``<data_dir>/_parquet_cache/``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

TABLES = [
    "players",
    "combine_results",
    "combine_tracking",
    "player_career_successes",
    "player_play",
    "games",
    "game_tracking_2023",
    "game_tracking_2024",
    "game_tracking_2025",
]

# Per-table explicit dtypes for integer/boolean columns. Floats are narrowed generically.
# Nullable Int* dtypes are used where the official schema allows nulls.
_INT_DTYPES: dict[str, dict[str, str]] = {
    "players": {
        "nfl_id": "int32",
        "draft_year": "int16",
        "draft_round": "Int8",
        "draft_pick_within_round": "Int16",
        "draft_overall_pick": "Int16",
    },
    "combine_results": {
        "draft_year": "int16",
        "nfl_id": "int32",
        "combine_weight": "int16",
        "ngs_athleticism_score": "int16",
    },
    "combine_tracking": {
        "draft_year": "int16",
        "nfl_id": "Int32",
        "attempt": "int16",
    },
    "player_career_successes": {
        "nfl_id": "int32",
        "career_offensive_snaps": "int32",
        "career_defensive_snaps": "int32",
        "career_special_teams_snaps": "int32",
        "career_games_active": "int16",
        "career_games_started": "int16",
        "ap_all_pro_1st_team": "int8",
        "ap_all_pro_2nd_team": "int8",
        "pro_bowl_original_ballot": "int8",
    },
    "player_play": {
        "game_id": "int32",
        "play_id": "int32",
        "nfl_id": "int32",
        "quarter": "int8",
        "down": "int8",
        "yards_to_go": "int8",
        "yardline_number": "int8",
        "pre_snap_home_score": "int8",
        "pre_snap_visitor_score": "int8",
        "pre_penalty_yards_gained": "int32",
        "yards_gained": "int32",
    },
    "games": {
        "game_id": "int32",
        "game_key": "int32",
        "season": "int16",
        "week": "int8",
    },
}

# Boolean columns read as 'bool' (pandas maps to nullable boolean where NaNs exist).
_BOOL_COLS: dict[str, list[str]] = {
    "player_play": ["in_motion_at_ball_snap", "target", "pressure_allowed", "blitzing"],
}

# Float columns to narrow to float32 (tracking frames + NGS metrics).
_FLOAT32_COLS: dict[str, list[str]] = {
    "combine_results": [
        "combine_height", "hand_size", "arm_length", "wing_span", "ten_yd_split",
        "forty", "vertical", "broad_jump", "three_cone", "short_shuttle", "bench_reps",
        "ngs_college_production_score", "ngs_final_score",
    ],
    "combine_tracking": ["x", "y", "s", "a", "dis", "dir"],
    "player_play": [
        "pre_snap_home_team_win_probability", "pre_snap_visitor_team_win_probability",
        "home_team_win_probability_added", "visitor_team_win_probility_added",
        "expected_points_added", "expected_points", "pass_length", "penalty_yards",
        "rec_yards", "rush_yards", "yards_after_catch", "fumble", "fumble_lost",
        "separation_at_pass_forward", "cushion", "expected_yards_after_catch",
        "dropback_duration", "extended_sack_allowed", "pass_rushers_encountered",
        "peak_pressure_probability_allowed", "sack_allowed", "time_to_pressure_allowed",
        "player_get_off", "sack", "tackle", "assist", "caused_forced_fumble",
        "recovered_fumble", "tackle_for_loss", "time_to_pressure", "time_to_qb_hurry",
        "quick_pressure", "unblocked_pressure",
    ],
    "game_tracking_2023": ["x", "y", "s", "a", "dis", "o", "dir"],
    "game_tracking_2024": ["x", "y", "s", "a", "dis", "o", "dir"],
    "game_tracking_2025": ["x", "y", "s", "a", "dis", "o", "dir"],
}

# The huge tracking tables: read with the pyarrow engine for speed.
_PYARROW_ENGINE = {
    "combine_tracking", "game_tracking_2023", "game_tracking_2024", "game_tracking_2025",
}


def get_data_dir() -> Path:
    """Return the raw-data directory (override via ``NFL_DATA_DIR``)."""
    env = os.environ.get("NFL_DATA_DIR")
    if env:
        return Path(env)
    # <repo>/nfl-big-data-bowl-2027/data
    return Path(__file__).resolve().parent.parent / "data"


def get_cache_dir() -> Path:
    return get_data_dir() / "_parquet_cache"


def _read_dtypes(table: str) -> dict[str, str]:
    dtypes: dict[str, str] = {}
    dtypes.update(_INT_DTYPES.get(table, {}))
    for col in _FLOAT32_COLS.get(table, []):
        dtypes[col] = "float32"
    for col in _BOOL_COLS.get(table, []):
        dtypes[col] = "boolean"
    return dtypes


def load_table(table: str, data_dir: Path | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Load one table, narrowing dtypes and caching to Parquet.

    Parameters
    ----------
    table : one of ``TABLES``.
    data_dir : override the data directory (defaults to :func:`get_data_dir`).
    use_cache : read/write the Parquet cache.
    """
    if table not in TABLES:
        raise ValueError(f"Unknown table {table!r}. Expected one of {TABLES}")

    data_dir = data_dir or get_data_dir()
    cache_dir = data_dir / "_parquet_cache"
    parquet_path = cache_dir / f"{table}.parquet"
    csv_path = data_dir / f"{table}.csv"

    if use_cache and parquet_path.exists():
        return pd.read_parquet(parquet_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run scripts/download_data.sh first "
            "(requires ~/.kaggle/kaggle.json)."
        )

    engine = "pyarrow" if table in _PYARROW_ENGINE else None
    df = pd.read_csv(csv_path, dtype=_read_dtypes(table), engine=engine)

    df = _narrow(df)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)

    return df


def _narrow(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast any remaining float64/int64 columns that are safe to narrow."""
    for col in df.columns:
        if df[col].dtype == "float64":
            # float32 is sufficient for all tracking/NGS metrics in this dataset.
            df[col] = df[col].astype("float32")
        elif df[col].dtype == "int64":
            c_min, c_max = df[col].min(), df[col].max()
            if pd.notna(c_min) and pd.notna(c_max):
                if c_min >= -2_147_483_648 and c_max <= 2_147_483_647:
                    df[col] = df[col].astype("int32")
    return df


def available_tables(data_dir: Path | None = None) -> list[str]:
    """Return the tables whose CSV/Parquet is present on disk."""
    data_dir = data_dir or get_data_dir()
    return [
        t for t in TABLES
        if (data_dir / f"{t}.csv").exists() or (data_dir / "_parquet_cache" / f"{t}.parquet").exists()
    ]
