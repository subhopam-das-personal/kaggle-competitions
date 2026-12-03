"""Position-group Combine -> NFL performance linkage, controlled for draft capital.

The competition rewards a *non-obvious* Combine-tracking -> in-game PERFORMANCE link.
Career snaps is an opportunity target (dominated by draft capital), so here we model
per-snap performance targets (e.g. WR separation, EDGE get-off) and always report the
**marginal** signal of Combine tracking beyond draft capital.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DRAFT_PICK_UDFA = 300  # imputed overall pick for undrafted free agents


def draft_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return draft-capital features (imputed) from a players-derived frame."""
    out = pd.DataFrame(index=df.index)
    out["draft_overall_pick"] = df["draft_overall_pick"].fillna(DRAFT_PICK_UDFA).astype(float)
    out["is_udfa"] = df["draft_overall_pick"].isna().astype(float)
    return out


def _residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """OLS residual of y on x (with intercept)."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    X = np.column_stack([np.ones(x.shape[0]), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_spearman(x: pd.Series, y: pd.Series, control: pd.Series) -> float:
    """Partial Spearman correlation of x and y given a single control variable.

    Rank-transforms all three, residualizes x and y on the control's ranks, then
    returns the Pearson correlation of the residuals (a standard rank-based partial
    correlation).
    """
    mask = x.notna() & y.notna() & control.notna()
    x, y, c = x[mask], y[mask], control[mask]
    if len(x) < 10:
        return float("nan")
    rx, ry, rc = x.rank(), y.rank(), c.rank()
    rx_r = _residualize(rx.to_numpy(), rc.to_numpy())
    ry_r = _residualize(ry.to_numpy(), rc.to_numpy())
    return float(np.corrcoef(rx_r, ry_r)[0, 1])


def cv_ridge(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 3,
             seed: int = 0) -> pd.Series:
    """GroupKFold Ridge CV returning out-of-fold predictions."""
    oof = pd.Series(np.nan, index=y.index, dtype="float64")
    gkf = GroupKFold(n_splits=n_splits)
    for tr, va in gkf.split(X, y, groups):
        model = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        model.fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[va] = model.predict(X.iloc[va])
    return oof


def cv_metrics(oof: pd.Series, y: pd.Series) -> dict[str, float]:
    mask = oof.notna() & y.notna()
    o, t = oof[mask], y[mask]
    r2 = 1 - float(np.sum((t - o) ** 2) / np.sum((t - t.mean()) ** 2))
    return {
        "spearman": float(spearmanr(o, t).statistic),
        "r2": r2,
        "mae": float(np.mean(np.abs(o - t))),
        "n": int(mask.sum()),
    }


def analyze_position(
    name: str,
    target_col: str,
    data: pd.DataFrame,
    combine_cols: list[str],
    group_col: str = "draft_year",
    higher_is_better: bool = True,
) -> dict:
    """Run the draft-controlled linkage analysis for one position group.

    ``data`` must contain ``target_col``, the draft columns, ``group_col``, and the
    ``combine_cols``. Returns partial-Spearman correlations and CV comparisons.
    """
    target = data[target_col]
    if not higher_is_better:
        # Make "better = larger" so higher correlation always means better performance.
        target = -target

    dft = draft_features(data)
    groups = data[group_col].astype(int)

    # --- partial (draft-controlled) correlations of each Combine trait ---
    partials = {}
    raws = {}
    for c in combine_cols:
        if c not in data.columns:
            continue
        raws[c] = float(spearmanr(data[c], target, nan_policy="omit").statistic)
        partials[c] = partial_spearman(data[c], target, dft["draft_overall_pick"])
    partial_df = pd.DataFrame(
        {"trait": list(partials), "raw_spearman": [raws[c] for c in partials],
         "partial_spearman": [partials[c] for c in partials]}
    ).sort_values("partial_spearman", key=lambda s: s.abs(), ascending=False)

    # --- CV: draft-only vs draft + Combine tracking ---
    draft_only = dft
    combine_only = data[[c for c in combine_cols if c in data.columns]]
    draft_plus_combine = pd.concat([draft_only, combine_only], axis=1)

    base_oof = cv_ridge(draft_only, target, groups)
    full_oof = cv_ridge(draft_plus_combine, target, groups)

    base_m = cv_metrics(base_oof, target)
    full_m = cv_metrics(full_oof, target)
    delta_spearman = full_m["spearman"] - base_m["spearman"]
    delta_r2 = full_m["r2"] - base_m["r2"]

    return {
        "name": name,
        "target": target_col,
        "n": int(target.notna().sum()),
        "partial_corr": partial_df,
        "draft_only": base_m,
        "draft_plus_combine": full_m,
        "delta_spearman": delta_spearman,
        "delta_r2": delta_r2,
    }


def cv_feature_decomposition(
    draft_X: pd.DataFrame,
    static_X: pd.DataFrame,
    track_X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> dict[str, dict[str, float]]:
    """CV metrics for draft-only, draft+static, and draft+static+tracking.

    The interesting quantity is ``draft+static+tracking`` vs ``draft+static`` — the
    marginal value of the Combine *tracking* signal beyond the standard stopwatch tests.
    """
    sets = {
        "draft": draft_X,
        "draft+static": pd.concat([draft_X, static_X], axis=1),
        "draft+static+tracking": pd.concat([draft_X, static_X, track_X], axis=1),
    }
    return {name: cv_metrics(cv_ridge(X, y, groups), y) for name, X in sets.items()}


def print_analysis(res: dict) -> None:
    print(f"\n{'='*70}\nPOSITION GROUP: {res['name']}  (target: {res['target']}, n={res['n']})")
    print("Draft-controlled (partial Spearman) Combine traits -> performance:")
    print(res["partial_corr"].round(3).to_string(index=False))
    print("\nCV (Ridge, GroupKFold by draft year):")
    print(f"  draft capital only : Spearman {res['draft_only']['spearman']:+.3f}  "
          f"R2 {res['draft_only']['r2']:+.3f}  MAE {res['draft_only']['mae']:.3f}")
    print(f"  draft + Combine    : Spearman {res['draft_plus_combine']['spearman']:+.3f}  "
          f"R2 {res['draft_plus_combine']['r2']:+.3f}  MAE {res['draft_plus_combine']['mae']:.3f}")
    print(f"  MARGINAL (Combine) : dSpearman {res['delta_spearman']:+.3f}  dR2 {res['delta_r2']:+.3f}")
