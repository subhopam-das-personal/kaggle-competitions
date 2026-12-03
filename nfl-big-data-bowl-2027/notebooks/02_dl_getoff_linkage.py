# %% [markdown]
# # Combine tracking → NFL pass-rush get-off: a draft-independent, tracking-only linkage
#
# **The question.** For defensive linemen, does Combine *sensor* movement predict
# regular-season *game* performance — and is there a signal that the classic stopwatch
# numbers miss?
#
# **The answer (short).** Yes. Combine first-step burst predicts how fast a defensive
# lineman gets off the line in the NFL (Spearman ≈ 0.7), and — critically — this has
# **nothing to do with where they were drafted** (Spearman ≈ −0.12). One *tracking-only*
# trait, **directional consistency** (how committed a player's Combine drill movement is
# to one direction), adds independent signal beyond the 40-yard dash.
#
# This notebook is the reproducible kernel behind the writeup.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

from src import combine_features, data_loader, game_features, linkage  # noqa: E402

FIG = Path.cwd() / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True})

# %%
# ---------------------------------------------------------------------------
# 1. Load and build the DL feature set
# ---------------------------------------------------------------------------
players = data_loader.load_table("players")
combine_results = data_loader.load_table("combine_results")
combine_tracking = data_loader.load_table("combine_tracking")
play = data_loader.load_table("player_play")

attempt_feats = combine_features.build_combine_features(combine_tracking)
dl_feats = combine_features.drill_specific_features(attempt_feats, ["SKILL_DRILLS_DL"], prefix="dl")

dl_ids = set(combine_results.loc[combine_results["combine_position"] == "DL", "nfl_id"])

# In-game target: mean time to cross the line of scrimmage (player_get_off), lower = faster.
get_off = (
    play[play["nfl_id"].isin(dl_ids) & play["lined_up_position"].isin(["EDGE", "INTERIOR_LINE"])]
    .groupby("nfl_id")["player_get_off"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "get_off", "count": "n_snaps"})
)
get_off = get_off[get_off["n_snaps"] >= 20].reset_index()

static = combine_results[
    ["nfl_id", "forty", "ten_yd_split", "vertical", "short_shuttle", "three_cone"]
]
data = (
    players[["nfl_id", "draft_year", "draft_overall_pick", "nfl_position"]]
    .merge(static, on="nfl_id")
    .merge(dl_feats, on="nfl_id")
    .merge(get_off, on="nfl_id")
)
data["get_off_fast"] = -data["get_off"]  # higher = faster = better

print(f"DL players with >=20 get-off snaps: {len(data)}")
print(data["get_off"].describe().round(3).to_string())

# %%
# ---------------------------------------------------------------------------
# 2. Draft capital predicts nothing for get-off (it's a pure athleticism trait)
# ---------------------------------------------------------------------------
dft = linkage.draft_features(data)
print("Draft capital vs get-off:")
print(f"  Spearman(draft_overall_pick, get_off) = "
      f"{spearmanr(dft['draft_overall_pick'], data['get_off_fast']).statistic:+.3f}")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(dft["draft_overall_pick"], data["get_off"], s=22, alpha=0.6, color="#4C78A8")
ax.axhline(data["get_off"].mean(), color="gray", ls="--", lw=1)
ax.set_xlabel("Draft overall pick (300 = UDFA)")
ax.set_ylabel("NFL get-off time (s, lower = faster)")
ax.set_title("Draft capital does NOT predict get-off")
plt.tight_layout()
plt.savefig(FIG / "dl_draft_vs_getoff.png")
plt.show()

# %%
# ---------------------------------------------------------------------------
# 3. Combine traits vs get-off (draft-controlled)
# ---------------------------------------------------------------------------
cols = [
    "ten_yd_split", "forty", "short_shuttle", "vertical",
    "dl_max_speed", "dl_curvature", "dl_turn_asymmetry", "dl_decel_rate", "dl_max_accel",
]
rows = []
for c in cols:
    rows.append({
        "trait": c,
        "raw": spearmanr(data[c], data["get_off_fast"], nan_policy="omit").statistic,
        "partial|draft": linkage.partial_spearman(data[c], data["get_off_fast"],
                                                   dft["draft_overall_pick"]),
        "partial|forty": linkage.partial_spearman(data[c], data["get_off_fast"], data["forty"]),
    })
link = pd.DataFrame(rows).set_index("trait")
print("\nCombine trait vs get-off (Spearman; higher = faster get-off):")
print(link.round(3).to_string())

# Figure 2: the obvious baseline — 40-yd dash vs get-off (for contrast with Fig 3).
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(data["forty"], data["get_off"], s=24, alpha=0.6, color="#4C78A8")
m = data["forty"].notna() & data["get_off"].notna()
z = np.polyfit(data.loc[m, "forty"], data.loc[m, "get_off"], 1)
xs = np.linspace(data.loc[m, "forty"].min(), data.loc[m, "forty"].max(), 20)
ax.plot(xs, np.polyval(z, xs), color="black", lw=1.5)
ax.set_xlabel("Combine 40-yard dash (s)")
ax.set_ylabel("NFL get-off time (s, lower = faster)")
ax.set_title("The obvious signal: a faster 40 predicts faster get-off")
plt.tight_layout()
plt.savefig(FIG / "dl_forty_vs_getoff.png")
plt.show()

# %%
# ---------------------------------------------------------------------------
# 4. The non-obvious signal: directional consistency (turn asymmetry)
# ---------------------------------------------------------------------------
ta = data["dl_turn_asymmetry"]
terc = pd.qcut(ta, 3, labels=["low", "mid", "high"])
print("\nMean get-off by turn-asymmetry tercile:")
print(data.groupby(terc)["get_off"].agg(["mean", "count"]).round(3).to_string())

fig, ax = plt.subplots(figsize=(5.5, 4))
colors = {"low": "#D95F02", "mid": "#999999", "high": "#1B9E77"}
for t in ["low", "mid", "high"]:
    m = terc == t
    ax.scatter(ta[m], data.loc[m, "get_off"], s=24, alpha=0.6,
               color=colors[t], label=t)
# trend line
z = np.polyfit(ta, data["get_off"], 1)
xs = np.linspace(ta.min(), ta.max(), 20)
ax.plot(xs, np.polyval(z, xs), color="black", lw=1.5)
ax.set_xlabel("Combine drill directional consistency (turn asymmetry, 0–1)")
ax.set_ylabel("NFL get-off time (s, lower = faster)")
ax.set_title("More directionally consistent → faster get-off")
ax.legend(title="tercile")
plt.tight_layout()
plt.savefig(FIG / "dl_turn_asymmetry_vs_getoff.png")
plt.show()

# %%
# ---------------------------------------------------------------------------
# 5. CV: draft-only vs +static tests vs +tracking (GroupKFold by draft year)
# ---------------------------------------------------------------------------
track_cols = [c for c in data.columns if c.startswith("dl_")]
static_cols = ["forty", "ten_yd_split", "vertical", "short_shuttle", "three_cone"]
decomp = linkage.cv_feature_decomposition(
    dft, data[static_cols], data[track_cols], data["get_off_fast"],
    data["draft_year"].astype(int),
)
print("\nRidge CV (GroupKFold by draft year):")
for name, m in decomp.items():
    print(f"  {name:22s} Spearman {m['spearman']:+.3f}  R2 {m['r2']:+.3f}  MAE {m['mae']:.3f}")

# %%
# ---------------------------------------------------------------------------
# 6. In-game transfer: Combine motion -> game motion
# ---------------------------------------------------------------------------
frames = pd.concat(
    [data_loader.load_table(f"game_tracking_{y}") for y in ["2023", "2024", "2025"]],
    ignore_index=True,
)
gt_dl = frames[frames["nfl_id"].isin(dl_ids)]
game = gt_dl.groupby("nfl_id").agg(
    game_max_speed=("s", "max"), game_max_accel=("a", "max")
).reset_index()
m = game.merge(dl_feats, on="nfl_id", how="inner")
r_transfer = spearmanr(m["dl_max_speed"], m["game_max_speed"]).statistic
print(f"\nCombine dl_max_speed -> in-game max speed: Spearman = {r_transfer:+.3f} (n={len(m)})")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(m["dl_max_speed"], m["game_max_speed"], s=22, alpha=0.6, color="#4C78A8")
z = np.polyfit(m["dl_max_speed"], m["game_max_speed"], 1)
xs = np.linspace(m["dl_max_speed"].min(), m["dl_max_speed"].max(), 20)
ax.plot(xs, np.polyval(z, xs), color="black", lw=1.5)
ax.set_xlabel("Combine DL-drill max speed (yd/s)")
ax.set_ylabel("In-game max speed (yd/s)")
ax.set_title(f"Combine → in-game motion transfer (r={r_transfer:+.2f})")
plt.tight_layout()
plt.savefig(FIG / "dl_combine_to_game_speed.png")
plt.show()

# %% [markdown]
# # Robustness of the turn-asymmetry signal (full procedure in `scripts/phase3_robustness.py`)
#
# - **Bootstrap 95% CI** (2,000 resamples): raw Spearman [+0.22, +0.55]; partial Spearman
#   given forty **[+0.05, +0.47]**; partial given draft [+0.22, +0.55]. All exclude zero.
# - **Permutation test** (2,000 shuffles of turn asymmetry, controlling forty): observed
#   partial r = +0.28, **p = 0.0125** (only 25/2,000 permuted values exceeded it).
# - **Sensitivity to the ≥20-snaps threshold**: the partial r is stable from 5 to 40 snaps
#   (range +0.28 → +0.30). Not a threshold or small-sample artifact.
#
# Conclusion: the signal is real but modest — its 95% CI lower bound sits near +0.05, so
# we report it as a *consistent, statistically-significant but moderate* effect, not a
# large one.

print("\nDone. Figures saved to outputs/figures/.")
