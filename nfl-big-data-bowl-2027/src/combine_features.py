"""Combine sensor tracking -> per-attempt & per-player motion features.

The competition's *novel* signal lives here: converting the 10 Hz Combine tracking
time series into physics-based motion traits (acceleration/deceleration, direction
changes, curvature) that go beyond the classic stopwatch numbers in
``combine_results.csv``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Direction-change threshold (degrees) for counting a "cut"/change of direction.
_CUT_THRESH_DEG = 60.0
# Acceleration thresholds (yd/s^2) for counting bursts / hard decelerations.
_ACCEL_THRESH = 2.5
_DECEL_THRESH = -2.5


def _wrap_deg_delta(d: np.ndarray) -> np.ndarray:
    """Signed circular difference in degrees, mapped to [-180, 180]."""
    return (d + 180.0) % 360.0 - 180.0


def motion_profile(
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    a: np.ndarray,
    dis: np.ndarray,
    direction: np.ndarray,
    t_elapsed: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute a scalar motion profile for a single drill attempt.

    Parameters
    ----------
    x, y : absolute field positions (yards).
    s, a, dis, direction : speed, accel, frame displacement, motion direction.
    t_elapsed : elapsed seconds from attempt start (optional; falls back to frame index
        at 10 Hz if not provided).

    Returns
    -------
    dict of scalar features (``np.float64`` / ``float``).

    Notes
    -----
    The raw ``a`` column in ``combine_tracking.csv`` is non-negative (it is a scalar
    speed-change magnitude, never signed), so *deceleration* is derived here as the
    negative derivative of the speed profile ``s`` rather than read from ``a``.
    """
    n = len(x)
    if n == 0:
        return {}

    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    s = np.asarray(s, dtype="float64")
    a = np.asarray(a, dtype="float64")
    dis = np.asarray(dis, dtype="float64")
    direction = np.asarray(direction, dtype="float64")

    if t_elapsed is not None and len(np.asarray(t_elapsed)) == n:
        t = np.asarray(t_elapsed, dtype="float64")
        duration = float(t.max() - t.min())
        # Signed acceleration from the speed time series (handles non-uniform spacing).
        a_signed = np.gradient(s, t)
    else:
        t = None
        duration = (n - 1) / 10.0  # assume 10 Hz
        a_signed = np.gradient(s, 0.1)

    ddir = _wrap_deg_delta(np.diff(direction))

    # Straight-line displacement from start position (yards).
    disp = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)
    path_length = float(np.nansum(dis)) if len(dis) else disp

    return {
        "duration_s": duration,
        "n_frames": n,
        "max_speed": float(np.max(s)),
        "mean_speed": float(np.mean(s)),
        "p95_speed": float(np.percentile(s, 95)),
        "max_accel": float(np.max(a_signed)),
        "mean_accel": float(np.mean(a_signed)),
        "min_accel": float(np.min(a_signed)),  # most negative = hardest deceleration
        "accel_bursts": float(np.sum(a_signed > _ACCEL_THRESH)),
        "decel_count": float(np.sum(a_signed < _DECEL_THRESH)),
        "a_scalar_max": float(np.max(a)),  # raw NGS scalar-accel peak (always >= 0)
        "total_turn_deg": float(np.sum(np.abs(ddir))),
        "net_turn_deg": float(np.sum(ddir)),  # signed: + = net right bias, - = net left
        "n_direction_changes": float(np.sum(np.abs(ddir) > _CUT_THRESH_DEG)),
        "path_length": path_length,
        "start_end_disp": float(disp),
    }


def time_to_40_yds(x: np.ndarray, t_elapsed: np.ndarray) -> float:
    """Time (s) from first movement until cumulative |dx| reaches 40 yards.

    Returns ``np.nan`` if 40 yards is never covered within the attempt.
    """
    x = np.asarray(x, dtype="float64")
    t = np.asarray(t_elapsed, dtype="float64")
    start = x[0]
    dx = np.abs(x - start)
    idx = np.where(dx >= 40.0)[0]
    if len(idx) == 0:
        return float("nan")
    return float(t[idx[0]] - t[0])


def build_combine_features(tracking: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the Combine tracking frames into per-attempt motion features.

    Input is ``combine_tracking.csv`` (via :func:`data_loader.load_table`). Rows with
    ``entity_type == 'BALL'`` are dropped (we model player motion only).

    Returns one row per (nfl_id, drill_type, drill_name, attempt, event_id) with the
    ``motion_profile`` columns plus a ``time_to_40_yds`` column for 40-yard-dash rows.
    """
    df = tracking[tracking["entity_type"] != "BALL"].copy()
    if df.empty:
        return pd.DataFrame()

    # Parse timestamps once; compute elapsed seconds within each event.
    df["_t"] = pd.to_datetime(df["time"], errors="coerce")
    df["_t_elapsed"] = df.groupby("event_id")["_t"].transform(
        lambda t: (t - t.min()).dt.total_seconds()
    )

    key_cols = ["nfl_id", "drill_type", "drill_name", "attempt", "event_id"]
    rows: list[dict] = []
    for key, grp in df.groupby(key_cols, sort=False, dropna=False):
        grp = grp.sort_values("_t_elapsed")
        feat = motion_profile(
            grp["x"].to_numpy(),
            grp["y"].to_numpy(),
            grp["s"].to_numpy(),
            grp["a"].to_numpy(),
            grp["dis"].to_numpy(),
            grp["dir"].to_numpy(),
            grp["_t_elapsed"].to_numpy(),
        )
        feat.update(dict(zip(key_cols, key)))
        if key[1] == "FORTY_YARD_DASH":
            feat["time_to_40_yds"] = time_to_40_yds(
                grp["x"].to_numpy(), grp["_t_elapsed"].to_numpy()
            )
        else:
            feat["time_to_40_yds"] = float("nan")
        rows.append(feat)

    out = pd.DataFrame(rows)
    # Re-order the identifier columns first for readability.
    first = [c for c in key_cols + ["duration_s", "time_to_40_yds"] if c in out.columns]
    rest = [c for c in out.columns if c not in first]
    return out[first + rest]


def player_level_combine_features(attempt_feats: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-attempt features to one row per ``nfl_id``.

    For each player we keep the best (fastest) 40 time, the max speed/accel across all
    drills, and the count of drill attempts.
    """
    if attempt_feats.empty:
        return pd.DataFrame()

    agg: dict[str, list] = {}
    base = {
        "duration_s": "mean",
        "max_speed": "max",
        "mean_speed": "mean",
        "p95_speed": "max",
        "max_accel": "max",
        "mean_accel": "mean",
        "min_accel": "min",
        "a_scalar_max": "max",
        "accel_bursts": "sum",
        "decel_count": "sum",
        "total_turn_deg": "sum",
        "n_direction_changes": "sum",
        "path_length": "sum",
        "start_end_disp": "max",
        "time_to_40_yds": "min",
        "attempt": "count",
    }
    for col, fn in base.items():
        if col in attempt_feats.columns:
            agg[col] = fn

    out = attempt_feats.groupby("nfl_id", dropna=False).agg(agg).reset_index()
    out = out.rename(columns={"attempt": "n_combine_attempts"})
    # Collapse multi-level column names if groupby produced them.
    out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]
    return out


def drill_specific_features(
    attempt_feats: pd.DataFrame, drill_types: list[str], prefix: str = ""
) -> pd.DataFrame:
    """Aggregate per-attempt motion features for *specific* drill types into per-player
    features, adding derived rate metrics.

    Derived features:
    - ``decel_rate``: deceleration events per second (control).
    - ``dir_change_rate``: direction changes per second (agility).
    - ``curvature``: total turn (deg) per yard of path.
    - ``turn_asymmetry``: |net turn| / total turn in [0,1]; 1 = always turns one way.

    Returns one row per ``nfl_id``. Columns (except ``nfl_id``) are prefixed with
    ``prefix`` when given.
    """
    sub = attempt_feats[attempt_feats["drill_type"].isin(drill_types)].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["decel_rate"] = sub["decel_count"] / sub["duration_s"].replace(0, np.nan)
    sub["dir_change_rate"] = sub["n_direction_changes"] / sub["duration_s"].replace(0, np.nan)
    sub["curvature"] = sub["total_turn_deg"] / sub["path_length"].replace(0, np.nan)
    sub["turn_asymmetry"] = sub["net_turn_deg"].abs() / sub["total_turn_deg"].replace(0, np.nan)

    agg = {
        "max_speed": "max",
        "p95_speed": "max",
        "max_accel": "max",
        "min_accel": "min",  # most negative = hardest deceleration
        "mean_accel": "mean",
        "a_scalar_max": "max",
        "decel_count": "sum",
        "decel_rate": "mean",
        "n_direction_changes": "sum",
        "dir_change_rate": "mean",
        "total_turn_deg": "sum",
        "curvature": "mean",
        "turn_asymmetry": "mean",
        "attempt": "count",
    }
    agg = {k: v for k, v in agg.items() if k in sub.columns}

    out = sub.groupby("nfl_id", dropna=False).agg(agg).reset_index()
    out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]
    out = out.rename(columns={"attempt": "n_drills"})
    if prefix:
        out = out.rename(columns={c: f"{prefix}_{c}" for c in out.columns if c != "nfl_id"})
    return out
