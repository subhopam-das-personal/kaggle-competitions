# %% [markdown]
# # NFL Big Data Bowl 2027 — EDA
#
# Profiles the 9 competition CSVs: shapes, dtypes, missingness, target definitions, and
# the **Combine-sensor → NFL game-performance** relationship.
#
# This file is a Jupyter-compatible notebook (open it in VS Code / Jupyter with the
# `# %%` cell markers) and is also runnable as a plain script:
#
#     python notebooks/01_eda.py
#
# Requires the data in `data/` (see `scripts/download_data.sh`). If the data is absent,
# it prints the list of expected files and exits cleanly.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-friendly
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

from src import combine_features, data_loader, game_features  # noqa: E402

sns.set_theme(style="whitegrid")
FIG_DIR = Path.cwd() / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# %%
# ---------------------------------------------------------------------------
# 1. Availability
# ---------------------------------------------------------------------------
avail = data_loader.available_tables()
print("Available tables:", avail)
print("Expected tables:", data_loader.TABLES)

if not avail:
    print(
        "\nNo data files found. Run `bash scripts/download_data.sh` first "
        "(requires ~/.kaggle/kaggle.json)."
    )
    sys.exit(0)

# %%
# ---------------------------------------------------------------------------
# 2. Shape / dtype / memory profile
# ---------------------------------------------------------------------------
profiles = []
for t in data_loader.TABLES:
    if t not in avail:
        continue
    df = data_loader.load_table(t)
    profiles.append(
        {
            "table": t,
            "rows": len(df),
            "cols": len(df.columns),
            "mem_mb": df.memory_usage(deep=True).sum() / 1e6,
        }
    )
    del df

prof_df = pd.DataFrame(profiles)
print("\n## Table profile\n")
print(prof_df.to_string(index=False))
prof_df.to_csv(Path.cwd() / "outputs" / "table_profile.csv", index=False)

# %%
# ---------------------------------------------------------------------------
# 3. players.csv — cohort composition
# ---------------------------------------------------------------------------
players = data_loader.load_table("players")
print("\n## players.csv — n =", len(players))
print(players["nfl_position"].value_counts().head(20).to_string())
print("\nDraft year:\n", players["draft_year"].value_counts().sort_index().to_string())
print(
    "\nDraft round (null = UDFA):\n",
    players["draft_round"].value_counts(dropna=False).sort_index().to_string(),
)

# %%
# ---------------------------------------------------------------------------
# 4. combine_results.csv — missingness (opt-outs) & distributions
# ---------------------------------------------------------------------------
if "combine_results" in avail:
    cr = data_loader.load_table("combine_results")
    miss = cr.isna().mean().sort_values(ascending=False)
    print("\n## combine_results missing rate\n", (miss[miss > 0] * 100).round(1).to_string())
    cr[["forty", "three_cone", "short_shuttle", "vertical", "broad_jump", "bench_reps"]].hist(
        bins=30, figsize=(12, 8)
    )
    plt.suptitle("Combine test distributions")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "combine_results_hist.png", dpi=100)
    plt.show()

# %%
# ---------------------------------------------------------------------------
# 5. combine_tracking.csv — drill coverage & a sample motion profile
# ---------------------------------------------------------------------------
if "combine_tracking" in avail:
    ct = data_loader.load_table("combine_tracking")
    print("\n## combine_tracking drill_type counts\n", ct["drill_type"].value_counts().to_string())
    print("\nFrames per attempt (sample):")
    print(ct.groupby("event_id").size().describe().round(1).to_string())

    # One example 40-yard-dash speed/accel profile.
    ex = ct[(ct["drill_type"] == "FORTY_YARD_DASH") & (ct["entity_type"] == "PLAYER")]
    if not ex.empty:
        ev = ex["event_id"].iloc[0]
        one = ex[ex["event_id"] == ev].sort_values("time")
        one["t"] = (pd.to_datetime(one["time"]) - pd.to_datetime(one["time"].iloc[0])).dt.total_seconds()
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(one["t"], one["s"])
        ax[0].set(title=f"40-yd dash speed profile ({ev})", xlabel="time (s)", ylabel="speed (yd/s)")
        ax[1].plot(one["t"], one["a"])
        ax[1].set(title="Acceleration", xlabel="time (s)", ylabel="accel (yd/s^2)")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "sample_40_profile.png", dpi=100)
        plt.show()

# %%
# ---------------------------------------------------------------------------
# 6. Combine motion features (physics-based) — the novel signal
# ---------------------------------------------------------------------------
if "combine_tracking" in avail:
    attempt_feats = combine_features.build_combine_features(ct)
    player_feats = combine_features.player_level_combine_features(attempt_feats)
    print("\n## Per-player Combine motion features\n", player_feats.describe().T.round(3).to_string())
    player_feats.to_csv(Path.cwd() / "outputs" / "combine_motion_features.csv", index=False)

# %%
# ---------------------------------------------------------------------------
# 7. player_career_successes.csv — outcome (target) distributions
# ---------------------------------------------------------------------------
if "player_career_successes" in avail:
    car = data_loader.load_table("player_career_successes")
    car = game_features.career_targets(car)
    print("\n## Career outcomes\n", car[["career_total_snaps", "career_games_active", "career_games_started", "pro_bowl_original_ballot"]].describe().round(1).to_string())
    car[["career_total_snaps", "career_games_started"]].hist(bins=30, figsize=(8, 4))
    plt.suptitle("Career outcome distributions")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "career_outcomes_hist.png", dpi=100)
    plt.show()

# %%
# ---------------------------------------------------------------------------
# 8. Combine → NFL linkage (the core question)
# ---------------------------------------------------------------------------
if {"combine_results", "combine_tracking", "player_career_successes"} <= set(avail):
    cr = data_loader.load_table("combine_results")
    car = game_features.career_targets(data_loader.load_table("player_career_successes"))
    merged = cr.merge(player_feats, on="nfl_id", how="left").merge(car, on="nfl_id", how="left")

    link_cols = [
        "forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump",
        "max_speed", "max_accel", "mean_accel", "decel_count", "total_turn_deg",
        "n_direction_changes",
    ]
    link_cols = [c for c in link_cols if c in merged.columns]
    corr = merged[link_cols + ["career_total_snaps", "career_games_started"]].corr(
        method="spearman"
    )
    link_corr = corr.loc[link_cols, ["career_total_snaps", "career_games_started"]]
    print("\n## Spearman correlation: Combine trait vs career outcome\n")
    print(link_corr.round(3).to_string())
    link_corr.to_csv(Path.cwd() / "outputs" / "combine_to_nfl_corr.csv")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr.loc[link_cols, ["career_total_snaps", "career_games_started"]], annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Combine trait vs career outcome (Spearman)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "combine_to_nfl_corr.png", dpi=100)
    plt.show()

print("\nEDA complete. Figures saved to outputs/figures/, tables to outputs/.")
