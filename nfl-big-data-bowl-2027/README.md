# NFL Big Data Bowl 2027 — Combine to NFL Performance

> **Uncover non-obvious linkages between Combine sensor tracking and regular-season NFL game performance.**

This is the foundation (Phase 1) scaffold for the [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) competition.

---

## 1. Competition at a glance

| Field | Value |
| :--- | :--- |
| Host | The National Football League |
| Category | Featured |
| Reward | $100,000 |
| Deadline | **2027-01-06 23:59 UTC** (final submission) |
| Judging | 2027-01-07 → 2027-01-25 |
| Teams | 661 (max team size 5) |
| Max submissions | 5 / day |
| License | CC BY-NC 4.0 |

Every spring the NFL Scouting Combine measures college prospects with standardized
physical tests (40-yard dash, short shuttle, 3-cone, vertical jump, …). This year's
competition additionally provides **10 Hz optical sensor tracking** of how athletes
*actually move* through each Combine drill, plus **10 Hz in-game tracking** and
**Next Gen Stats** from the 2023–2025 regular seasons. The goal is to find *non-obvious,
actionable* links between Combine movement and on-field NFL performance.

---

## 2. Evaluation — IMPORTANT: this is NOT a numeric-leaderboard competition

The NFL Big Data Bowl is a **research / writeup competition**. There is **no numeric
leaderboard metric** (no RMSE/AUC/MAE) and **no `sample_submission.csv`**. Entries are
human-judged against a rubric.

### Submission = a markdown Writeup + an attached Public Kaggle Notebook

Pass/fail requirements:

| Requirement | Passing standard |
| :--- | :--- |
| Combine-to-NFL Linkage | Writeup explicitly links Combine sensor tracking data to regular-season NFL game performance |
| Writeup completeness | Readable markdown, embedded visuals, and an attached **Public Kaggle Notebook** |

### Rubric (each component scored 0–10, weighted)

| Component | Weight | What judges ask |
| :--- | :---: | :--- |
| **Football Score** | 30% | Would NFL teams/league office use this week-to-week? Does it account for football complexity? Are the ideas unique? |
| **Data Science Score** | 30% | Is the work correct? Are claims data-backed? Are statistical models appropriate? Are applications innovative? |
| **Writeup Score** | 20% | Well-written, easy to follow, clearly defined motivation |
| **Data Visualization Score** | 20% | Are the charts/tables accessible, accurate, innovative? |

Hard constraints:

- ≤ **2,000 words**, fewer than **10 tables or figures** (overages penalized).
- Any writeup that does **not** use the player tracking data is **not scored**.
- Statistical code may be shown but should mostly live in an Appendix / linked notebook.

> **Implication for this repo:** there is no `submission.csv` to optimize. The "model"
> is the *analysis*. The baseline therefore demonstrates an end-to-end
> **Combine-tracking → NFL-performance** feature + modeling pipeline whose outputs
> (feature importances, effect sizes, visualizations) feed the writeup.

---

## 3. Data

9 CSV files, ~2.2 GiB, **158 columns** total, 510 rookie prospects (drafted/signed
2023–2025). Files live in `data/` (gitignored — never commit).

| # | File | Rows / scope | Description |
| :--- | :--- | :--- | :--- |
| 1 | `players.csv` | 510 | Demographic, collegiate, draft metadata; `nfl_id` is the primary key across all tables |
| 2 | `combine_results.csv` | 510 | Anthropometrics, standardized test results (40/vertical/3-cone/shuttle/bench), Next Gen Stats draft grades |
| 3 | `combine_tracking.csv` | 6,310 drill attempts | 10 Hz optical sensor tracking during Combine drills (40, 3-cone, shuttle, position-specific drills) |
| 4 | `player_career_successes.csv` | 510 | Career volume stats, snap counts, All-Pro / Pro Bowl accolades |
| 5 | `player_play.csv` | 316,338 player-plays | Granular Next Gen Stats play-by-play (EPA, sacks, pressures, separation, YAC, …) |
| 6 | `games.csv` | 1,002 games | Schedule/season/matchup metadata (2023–2025 REG + POST) |
| 7 | `game_tracking_2023.csv` | 10 Hz frames | In-game optical tracking for the rookie cohort, 2023 season |
| 8 | `game_tracking_2024.csv` | 10 Hz frames | In-game optical tracking, 2024 season |
| 9 | `game_tracking_2025.csv` | 10 Hz frames | In-game optical tracking, 2025 season |

### Key relationships

```
players.nfl_id ──< combine_results.nfl_id
players.nfl_id ──< combine_tracking.nfl_id   (event_id groups frames of one drill attempt)
players.nfl_id ──< player_career_successes.nfl_id
players.nfl_id ──< player_play.nfl_id        (game_id + play_id -> games.csv)
games.game_id  ──< game_tracking_*.game_id   (play_id + nfl_id join back to player_play)
```

### Column schema (abridged — full descriptions in `docs/data_dictionary.md`)

**`players.csv`** — `nfl_id`, `display_name`, `draft_year`, `nfl_position`, `birth_date`,
`college_name`, `college_conference`, `draft_round`, `draft_pick_within_round`, `draft_overall_pick`.

**`combine_results.csv`** — `draft_year`, `nfl_id`, `combine_position`, `combine_height`,
`combine_weight`, `hand_size`, `arm_length`, `wing_span`, `ten_yd_split`, `forty`,
`vertical`, `broad_jump`, `three_cone`, `short_shuttle`, `bench_reps`,
`ngs_athleticism_score`, `ngs_college_production_score`, `ngs_final_score`.

**`combine_tracking.csv`** — `draft_year`, `event_id`, `nfl_id`, `entity_type`
(`PLAYER`/`BALL`), `time` (10 Hz), `drill_type`, `drill_name`, `attempt`, `x`, `y`,
`s` (speed yd/s), `a` (accel yd/s²), `dis` (frame displacement yd), `dir` (deg).

**`player_career_successes.csv`** — `nfl_id`, `career_offensive_snaps`,
`career_defensive_snaps`, `career_special_teams_snaps`, `career_games_active`,
`career_games_started`, `ap_all_pro_1st_team`, `ap_all_pro_2nd_team`,
`pro_bowl_original_ballot`.

**`player_play.csv`** — 60+ columns grouped as: play context/IDs, win-probability & EPA,
schemes/formations/results, receiver & ball-carrier metrics, OL & pass-protection metrics,
defensive pass-rush & tackle metrics. (Full list in `docs/data_dictionary.md`.)

**`games.csv`** — `game_id`, `game_key`, `season`, `season_type`, `week`,
`home_team_abbr`, `visitor_team_abbr`.

**`game_tracking_*.csv`** — `game_id`, `play_id`, `nfl_id`, `time`, `x`, `y`, `s`, `a`,
`dis`, `o` (orientation deg), `dir` (deg), `event` (e.g. `ball_snap`, `pass_forward`,
`tackle`, …).

---

## 4. Repository layout

```
nfl-big-data-bowl-2027/
├── README.md                 # this file
├── docs/
│   └── data_dictionary.md    # full column-by-column schema
├── src/                      # reusable pipeline code
│   ├── data_loader.py        # dtype-narrowed CSV loading + parquet caching
│   ├── combine_features.py   # Combine tracking -> player-level motion features
│   ├── game_features.py      # game tracking/play -> per-player performance targets
│   ├── baseline.py           # Combine -> NFL linkage model (LightGBM, group CV)
│   └── __init__.py
├── notebooks/
│   └── 01_eda.py             # data profile (Jupyter # %% cells) — dtypes, missingness,
│                             #   Combine-sensor vs game-performance linkage
├── scripts/
│   ├── download_data.sh      # fetch the 9 CSVs (requires ~/.kaggle/kaggle.json)
│   ├── run_baseline.py       # end-to-end: load -> features -> model -> CV report
│   └── smoke_test.py         # synthetic-data smoke test of the full pipeline
├── outputs/                  # (gitignored) CV reports, feature importances, figures
├── data/                     # (gitignored) raw CSVs + parquet cache
└── submissions/              # (gitignored) writeup + notebook exports
```

---

## 5. Setup

### 5.1 Python environment

This workspace has no pre-installed ML stack; it is installed into the user site:

```bash
python3 -m pip install --user --break-system-packages \
    numpy pandas scipy scikit-learn lightgbm pyarrow matplotlib seaborn
```

(`--break-system-packages` is required because the system Python is externally-managed
per PEP 668.)

### 5.2 Kaggle credentials (RESOLVED)

The data is downloaded via the [`kagglehub`](https://github.com/Kaggle/kagglehub) Python
package, which reads the Kaggle OAuth access token at `~/.kaggle/access_token`
automatically (no `kaggle.json` / Kaggle CLI needed):

```bash
python3 -m pip install --user kagglehub
bash scripts/download_data.sh
```

> The 9 CSVs (~2.2 GiB) are already downloaded into `data/` (gitignored).

### 5.3 Run the baseline

```bash
cd nfl-big-data-bowl-2027
python scripts/run_baseline.py
python scripts/smoke_test.py   # synthetic-data end-to-end check (no real data needed)
```

---

## 6. Phase 1 status

- ✅ Repo structure, README, data dictionary.
- ✅ Evaluation metric + submission format **verified from the live Evaluation page**
  (rubric-judged writeup; no numeric metric, no `sample_submission.csv`).
- ✅ Python ML environment installed (`pip`, numpy, pandas, scikit-learn, lightgbm, pyarrow).
- ✅ Data downloaded (9 CSVs, ~2.2 GiB) via `kagglehub` + `~/.kaggle/access_token`.
- ✅ EDA run on real data (missingness, distributions, Combine→NFL correlation).
- ✅ Baseline run on real data (LightGBM, GroupKFold by draft year).

### Baseline findings (career-snaps target, n=510)

| Feature set | Spearman | R² |
| :--- | :---: | :---: |
| Draft capital only | 0.551 | −0.014 |
| Static Combine tests | 0.361 | −1.62 |
| Tracking motion only | −0.011 | −3.90 |
| All features | **0.563** | −0.123 |

**Takeaways:**

- **Draft capital dominates** — playing time (`career_snaps`) is largely set by where a
  player is drafted, so it is a heavily confounded target.
- Pooled across positions, Combine tracking adds little; but **within a position group
  the linkage is much stronger** (WR `vertical` r=+0.48, DL `forty` r=−0.35, CB `vertical`
  r=+0.32, OL `n_direction_changes` r=+0.24). This confirms the competition's premise and
  motivates position-specific modeling.
- The raw `a` column in `combine_tracking.csv` is **non-negative** (a scalar speed-change
  magnitude), so deceleration features must be derived from the speed profile (`ds/dt`).

---

## 7. Phase 2 recommendation

1. **Position-group modeling** — build separate models per position group (WR/CB, OL, DL,
   TE, LB); the pooled signal is diluted ~3× relative to within-group signal.
2. **Refine the target** — replace career *snaps* (opportunity, confounded by draft
   capital) with a per-snap *performance* target (per-snap EPA, pressures allowed,
   separation at pass-forward, sacks) and control for draft capital.
3. **Deeper Combine motion features** — deceleration counts / rate (from `ds/dt`),
   direction-change rate, curvature, left/right asymmetry, and per-drill 40-yd / 3-cone /
   shuttle profiles rather than cross-drill aggregates.
4. **Add the in-game tracking side** (`game_tracking_*.csv`) to build the symmetric
   game-motion profile and test Combine→in-game motion transfer directly.
5. **Writeup** — one focused, coach-usable story (≤2,000 words, <10 figures) backed by
   the public notebook.

---

*Last updated: 2026-11-20*
