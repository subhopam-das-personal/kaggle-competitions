# NFL Big Data Bowl 2027 — Data Dictionary

Transcribed from the official competition **Data Description** page (2026-11-20).
9 CSV files, ~2.2 GiB, 158 columns, 510 rookie prospects (drafted/signed 2023–2025).

Primary key across all tables: `nfl_id` (in `players.csv`).

---

## 1. `players.csv` — prospect demographics & draft metadata

| Column | Type | Description |
| :--- | :--- | :--- |
| `nfl_id` | int64 | Unique NFL player identifier (PK across all tables) |
| `display_name` | str | Player full legal name |
| `draft_year` | int64 | Draft year (2023/2024/2025) |
| `nfl_position` | str | Official roster position (WR, CB, T, G, C, DT, DE, OLB, TE, SS, FS, NT, DB, ILB, MLB, RB, FB) |
| `birth_date` | str | `YYYY-MM-DD` |
| `college_name` | str | College/university |
| `college_conference` | str | NCAA conference |
| `draft_round` | int64/null | Round selected (1–7); null for UDFA |
| `draft_pick_within_round` | int64/null | Pick within round; null for UDFA |
| `draft_overall_pick` | int64/null | Overall pick (1–259+); null for UDFA |

## 2. `combine_results.csv` — Combine measurements & Next Gen Stats grades

| Column | Type | Description |
| :--- | :--- | :--- |
| `draft_year` | int64 | Combine year |
| `nfl_id` | int64 | FK → `players` |
| `combine_position` | str | Position group at Combine |
| `combine_height` | float64 | Height in inches (77.875 = 6'5.875") |
| `combine_weight` | int64 | Weight in lbs |
| `hand_size` | float64 | Hand span (inches) |
| `arm_length` | float64 | Arm length (inches) |
| `wing_span` | float64 | Fingertip-to-fingertip (inches) |
| `ten_yd_split` | float64 | 10-yd split (seconds) |
| `forty` | float64 | 40-yd dash time (seconds) |
| `vertical` | float64 | Vertical jump (inches) |
| `broad_jump` | float64 | Broad jump (inches) |
| `three_cone` | float64 | 3-cone drill (seconds); null = opt-out |
| `short_shuttle` | float64 | 20-yd short shuttle (seconds); null = opt-out |
| `bench_reps` | float64 | 225-lb bench reps; null = opt-out |
| `ngs_athleticism_score` | int64 | NGS composite athleticism (0–100) |
| `ngs_college_production_score` | float64 | NGS college production score |
| `ngs_final_score` | float64 | NGS overall prospect score |

## 3. `combine_tracking.csv` — 10 Hz Combine drill tracking (6,310 attempts)

| Column | Type | Description |
| :--- | :--- | :--- |
| `draft_year` | int64 | Combine year |
| `event_id` | str | Groups all frames of one continuous drill attempt |
| `nfl_id` | int64/null | FK → `players` (for BALL rows: the player of that event) |
| `entity_type` | str | `PLAYER` or `BALL` |
| `time` | str | ISO-8601 timestamp (10 Hz) |
| `drill_type` | str | Category: `FORTY_YARD_DASH`, `THREE_CONE_DRILL`, `SHORT_SHUTTLE`, `SKILL_DRILLS_{WR,DB,OL,DL,TE}` |
| `drill_name` | str | e.g. `GAUNTLET_DRILL`, `RUN_THE_HOOP_DRILL`, `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION`, `SLOT_STRIKE_ROUTE_LEFT`, `PASS_PRO_MIRROR_DRILL` |
| `attempt` | int64 | Attempt index within drill |
| `x` | float64 | Position along field length, yards (0–120) |
| `y` | float64 | Position across field width, yards (0–53.33) |
| `s` | float64 | Instantaneous speed (yd/s) |
| `a` | float64 | Instantaneous acceleration (yd/s²) |
| `dis` | float64 | Distance from previous frame (yd) |
| `dir` | float64 | Direction of motion (deg, 0–360) |

## 4. `player_career_successes.csv` — career outcomes

| Column | Type | Description |
| :--- | :--- | :--- |
| `nfl_id` | int64 | FK → `players` |
| `career_offensive_snaps` | int64 | Cumulative offensive snaps (REG + POST) |
| `career_defensive_snaps` | int64 | Cumulative defensive snaps |
| `career_special_teams_snaps` | int64 | Cumulative special-teams snaps |
| `career_games_active` | int64 | Games on active roster |
| `career_games_started` | int64 | Games started |
| `ap_all_pro_1st_team` | int64 | AP 1st-team All-Pro selections |
| `ap_all_pro_2nd_team` | int64 | AP 2nd-team All-Pro selections |
| `pro_bowl_original_ballot` | int64 | Pro Bowl selections (original ballot) |

## 5. `player_play.csv` — per-snap Next Gen Stats (316,338 records)

### A. Play context & identifiers

| Column | Type | Description |
| :--- | :--- | :--- |
| `game_id` | int64 | FK → `games` |
| `play_id` | int64 | Play id within game |
| `team_abbr` | str | Player's team |
| `nfl_id` | int64 | FK → `players` |
| `lined_up_position` | str | Position aligned on this play |
| `play_description` | str | Play-by-play text |
| `quarter` | int64 | 1–5 (5 = OT) |
| `down` | int64 | 1–4 |
| `yards_to_go` | int64 | Yards to first down/TD |
| `possession_team` | str | Offensive team |
| `yardline_side` | str | Side of field for spot |
| `yardline_number` | int64 | Yards to goal (1–50) |
| `game_clock` | str | `MM:SS` remaining in quarter |
| `pre_snap_home_score` | int64 | Home score before snap |
| `pre_snap_visitor_score` | int64 | Visitor score before snap |
| `play_direction` | str | `left`/`right` |

### B. Win probability & expected points

| Column | Type | Description |
| :--- | :--- | :--- |
| `pre_snap_home_team_win_probability` | float64 | Home WP before snap |
| `pre_snap_visitor_team_win_probability` | float64 | Visitor WP before snap |
| `home_team_win_probability_added` | float64 | Δ home WP from play |
| `visitor_team_win_probility_added` | float64 | Δ visitor WP (note: official typo `probility`) |
| `expected_points_added` | float64 | Net EPA |
| `expected_points` | float64 | EP of drive state before snap |

### C. Schemes, formations & results

| Column | Type | Description |
| :--- | :--- | :--- |
| `offense_formation` | str | e.g. SHOTGUN, SINGLEBACK, EMPTY, I_FORM, PISTOL, JUMBO |
| `receiver_alignment` | str | e.g. 3x1, 2x2, 3x2, 1x1, 4x1 |
| `pass_result` | str | C / I / S / IN / R |
| `pass_length` | float64 | Air yards past LOS (neg = behind LOS) |
| `play_nullified_by_penalty` | str | `Y`/`N` |
| `penalty_yards` | float64 | Penalty yardage enforced |
| `pre_penalty_yards_gained` | int64 | Gross yards before penalty |
| `yards_gained` | int64 | Official net yards |
| `team_coverage_man_zone` | str | `MAN_COVERAGE` / `ZONE_COVERAGE` |
| `team_coverage_type` | str | COVER_1..COVER_6_ZONE, COVER_0, PREVENT |
| `in_motion_at_ball_snap` | bool | Was in pre-snap motion |

### D. Receiver & ball-carrier metrics

| Column | Type | Description |
| :--- | :--- | :--- |
| `target` | bool | Intended pass target |
| `rec_yards` | float64 | Receiving yards |
| `rush_yards` | float64 | Rushing yards |
| `yards_after_catch` | float64 | YAC |
| `fumble` | float64 | 1.0 if fumbled |
| `fumble_lost` | float64 | 1.0 if fumble lost |
| `route_ran` | str | GO, OUT, SLANT, CROSS, POST, CORNER, HITCH, SCREEN, FLAT, WHEEL |
| `separation_at_pass_forward` | float64 | Yards to nearest defender at throw |
| `cushion` | float64 | Pre-snap distance to primary coverage defender |
| `expected_yards_after_catch` | float64 | NGS xYAC at catch |

### E. Offensive line & pass protection

| Column | Type | Description |
| :--- | :--- | :--- |
| `dropback_duration` | float64 | Snap → release/sack/pressure (s) |
| `extended_sack_allowed` | float64 | Sacks allowed on 4s+ dropbacks |
| `pass_rushers_encountered` | float64 | Distinct rushers engaged |
| `peak_pressure_probability_allowed` | float64 | Peak pressure prob allowed |
| `pressure_allowed` | bool | Allowed a pressure |
| `sack_allowed` | float64 | Sacks charged (1.0 solo / 0.5 shared) |
| `time_to_pressure_allowed` | float64 | Snap → pressure allowed (s) |

### F. Defensive pass rush & tackle

| Column | Type | Description |
| :--- | :--- | :--- |
| `blitzing` | bool | Rushing on a blitz |
| `player_get_off` | float64 | Snap → rusher moves forward (s) |
| `sack` | float64 | 1.0 sack (0.5 shared) |
| `tackle` | float64 | 1.0 solo tackle |
| `assist` | float64 | 1.0 assisted tackle |
| `caused_forced_fumble` | float64 | 1.0 forced fumble |
| `recovered_fumble` | float64 | 1.0 recovered fumble |
| `tackle_for_loss` | float64 | 1.0 TFL |
| `time_to_pressure` | float64 | Snap → pressure (s) |
| `time_to_qb_hurry` | float64 | Snap → QB hurry (s) |
| `coverage_assignment` | str | Pre-snap coverage |
| `coverage_assignment_at_snap` | str | Coverage at snap |
| `quick_pressure` | float64 | 1.0 if pressure ≤2.5s |
| `unblocked_pressure` | float64 | 1.0 if unblocked pressure |

## 6. `games.csv` — schedule & matchup (1,002 games)

| Column | Type | Description |
| :--- | :--- | :--- |
| `game_id` | int64 | `YYYYMMDD##` (PK) |
| `game_key` | int64 | Historical NFL game key |
| `season` | int64 | 2023/2024/2025 |
| `season_type` | str | `REG`/`POST` |
| `week` | int64 | 1–18 |
| `home_team_abbr` | str | Home team |
| `visitor_team_abbr` | str | Visitor team |

## 7–9. `game_tracking_{2023,2024,2025}.csv` — 10 Hz in-game tracking

| Column | Type | Description |
| :--- | :--- | :--- |
| `game_id` | int64 | FK → `games` |
| `play_id` | int64 | FK → `player_play` |
| `nfl_id` | int64 | FK → `players` (rookie cohort only) |
| `time` | str | ISO-8601 (10 Hz) |
| `x` | float64 | Position along field length, yards (0–120) |
| `y` | float64 | Position across field width, yards (0–53.33) |
| `s` | float64 | Speed (yd/s) |
| `a` | float64 | Acceleration (yd/s²) |
| `dis` | float64 | Frame displacement (yd) |
| `o` | float64 | Body orientation (deg) |
| `dir` | float64 | Motion direction (deg) |
| `event` | str/null | e.g. `ball_snap`, `pass_forward`, `pass_arrived`, `tackle`, `touchdown`, `first_contact`, `out_of_bounds`, or null |

---

### Notes / gotchas

- `player_play.visitor_team_win_probility_added` is spelled with one `a` in the source
  ("probility"), matching the official data description. Code that references this column
  uses the official spelling.
- Combine and game tracking `dir` and `o` are in degrees (0–360) on the field coordinate
  system illustrated in the competition's Data Description figure.
- `game_tracking_*.csv` only tracks the 510 rookie-cohort `nfl_id`s; other players on the
  field are not present in those files.
