"""Baseline model linking Combine features to regular-season NFL performance.

This is a research competition (rubric-judged writeup), so there is no submission.csv
to emit. This module instead demonstrates the end-to-end *linkage*: Combine tracking +
anthropometrics in, a defensible NFL-performance target out, validated with group-aware
cross-validation (grouped by draft year to control leakage).

The local CV number it reports is a sanity number for the pipeline, not a leaderboard
score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr

# Static Combine-test features (from combine_results.csv) that are candidate predictors.
STATIC_FEATURES = [
    "combine_height", "combine_weight", "hand_size", "arm_length", "wing_span",
    "ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle",
    "bench_reps", "ngs_athleticism_score", "ngs_college_production_score",
    "ngs_final_score",
]

# Combine motion features (from combine_tracking.csv via combine_features).
MOTION_FEATURES = [
    "max_speed", "mean_speed", "p95_speed", "max_accel", "mean_accel", "min_accel",
    "a_scalar_max", "accel_bursts", "decel_count", "total_turn_deg",
    "n_direction_changes", "n_combine_attempts", "time_to_40_yds",
]

# Draft capital (a strong confounder: playing time is largely set by draft position).
DRAFT_FEATURES = ["draft_round", "draft_pick_within_round", "draft_overall_pick"]

# Named targets (regression vs classification).
TARGETS = {
    "career_snaps": {"kind": "regression", "col": "career_total_snaps", "log1p": True},
    "career_games_started": {"kind": "regression", "col": "career_games_started", "log1p": True},
    "is_pro_bowler": {"kind": "classification", "col": "is_pro_bowler", "log1p": False},
}


def build_dataset(
    players: pd.DataFrame,
    combine_results: pd.DataFrame,
    combine_player_feats: pd.DataFrame,
    career_targets_df: pd.DataFrame,
    target: str = "career_snaps",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Merge per-player tables and return (X, y, groups) for modeling.

    ``groups`` is ``draft_year`` (used for GroupKFold so the model never mixes draft
    classes between train and test).
    """
    cfg = TARGETS[target]

    df = players.merge(combine_results, on="nfl_id", how="inner", suffixes=("", "_cr"))
    df = df.merge(combine_player_feats, on="nfl_id", how="left")
    df = df.merge(career_targets_df, on="nfl_id", how="left")

    feat_cols = [
        c for c in DRAFT_FEATURES + STATIC_FEATURES + MOTION_FEATURES if c in df.columns
    ]
    # Add position as a categorical feature (LightGBM handles pandas category natively).
    if "combine_position" in df.columns:
        df["combine_position"] = df["combine_position"].astype("category")
        feat_cols = ["combine_position"] + feat_cols

    X = df[feat_cols].copy()
    y = df[cfg["col"]].copy()
    groups = df["draft_year"].astype(int)

    if cfg["log1p"]:
        y = np.log1p(y.fillna(0).clip(lower=0))

    return X, y, groups


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    target: str = "career_snaps",
    n_splits: int | None = None,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Group-aware cross-validation with LightGBM.

    Returns ``(metrics, feature_importance, oof)``.
    """
    cfg = TARGETS[target]
    kind = cfg["kind"]

    n_groups = groups.nunique()
    n_splits = n_splits or max(2, n_groups)
    n_splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=n_splits)

    oof = pd.Series(np.nan, index=y.index, dtype="float64")
    oof_proba = None
    importances = pd.DataFrame()

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        common = dict(random_state=seed + fold, n_jobs=-1, verbosity=-1)
        if kind == "regression":
            model = LGBMRegressor(n_estimators=500, learning_rate=0.05, **common)
            model.fit(X_tr, y_tr)
            oof.iloc[va_idx] = model.predict(X_va)
        else:
            model = LGBMClassifier(n_estimators=500, learning_rate=0.05, **common)
            model.fit(X_tr, y_tr)
            if oof_proba is None:
                oof_proba = pd.Series(np.nan, index=y.index, dtype="float64")
            oof_proba.iloc[va_idx] = model.predict_proba(X_va)[:, 1]

        imp = pd.DataFrame(
            {"feature": X.columns, "importance": model.feature_importances_, "fold": fold}
        )
        importances = pd.concat([importances, imp], ignore_index=True)

    if kind == "regression":
        if cfg["log1p"]:
            y_true = np.expm1(y)
            y_pred = np.expm1(oof)
        else:
            y_true, y_pred = y, oof
        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
            "spearman": float(spearmanr(y_true, y_pred).statistic),
            "n": int(y_true.notna().sum()),
        }
    else:
        y_true = y.astype(int)
        metrics = {
            "auc": float(roc_auc_score(y_true, oof_proba)) if y_true.nunique() > 1 else float("nan"),
            "n": int(y_true.notna().sum()),
        }
        oof = oof_proba  # type: ignore[assignment]

    feat_imp = (
        importances.groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    return metrics, feat_imp, oof


def run_baseline(
    players: pd.DataFrame,
    combine_results: pd.DataFrame,
    combine_player_feats: pd.DataFrame,
    career: pd.DataFrame,
    target: str = "career_snaps",
) -> dict:
    """Convenience end-to-end entry point; returns a results dict for reporting."""
    from .game_features import career_targets

    X, y, groups = build_dataset(
        players, combine_results, combine_player_feats, career_targets(career), target
    )
    metrics, feat_imp, oof = run_cv(X, y, groups, target=target)

    print(f"=== Baseline: {target} (n={metrics['n']}) ===")
    for k, v in metrics.items():
        if k != "n":
            print(f"  {k}: {v:.4f}")
    print("\nTop features:")
    print(feat_imp.head(15).to_string(index=False))

    return {"target": target, "metrics": metrics, "feature_importance": feat_imp, "oof": oof}


def run_feature_ablation(
    players: pd.DataFrame,
    combine_results: pd.DataFrame,
    combine_player_feats: pd.DataFrame,
    career: pd.DataFrame,
    target: str = "career_snaps",
) -> pd.DataFrame:
    """Compare CV performance across feature groups (draft capital vs. static tests vs.
    tracking motion vs. all). Returns one row per feature set.

    The interesting comparisons:
    - ``static`` vs ``static+motion``: does Combine *tracking* add signal over the
      classic stopwatch numbers?
    - ``draft`` vs ``all``: does Combine information add anything beyond draft capital?
    """
    from .game_features import career_targets

    X, y, groups = build_dataset(
        players, combine_results, combine_player_feats, career_targets(career), target
    )
    pos_col = ["combine_position"] if "combine_position" in X.columns else []

    def present(cols: list[str]) -> list[str]:
        return [c for c in cols if c in X.columns]

    subsets = {
        "draft_capital": pos_col + present(DRAFT_FEATURES),
        "static_tests": pos_col + present(STATIC_FEATURES),
        "tracking_motion": pos_col + present(MOTION_FEATURES),
        "static+motion": pos_col + present(STATIC_FEATURES) + present(MOTION_FEATURES),
        "all": list(X.columns),
    }

    rows = []
    for name, cols in subsets.items():
        metrics, _, _ = run_cv(X[cols], y, groups, target=target)
        metrics = {k: v for k, v in metrics.items() if k != "n"}
        rows.append({"feature_set": name, "n_features": len(cols), **metrics})

    result = pd.DataFrame(rows)
    print(f"\n=== Feature-set ablation: {target} (GroupKFold by draft year) ===")
    print(result.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return result

