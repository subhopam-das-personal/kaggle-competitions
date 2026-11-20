# Writeup outline — "Directional consistency predicts NFL pass-rush get-off"

## The one-sentence story

> Defensive linemen who move with **greater directional consistency** in their Combine
> drills cross the line of scrimmage **faster in the NFL** — and this tracking-only signal
> is **independent of both the 40-yard dash and draft capital**.

## Why this story (and why it's the right one)

- **It's a *performance* link, not an opportunity link.** The target is `player_get_off`
  (time from snap to the rusher crossing the line of scrimmage), a per-snap *quality*
  metric from Next Gen Stats — not career snaps/starts, which are dominated by draft
  position.
- **Draft capital predicts get-off ≈ not at all** (Spearman −0.12), so the linkage is a
  clean athletic-trait → performance story, uncontaminated by opportunity bias.
- **The non-obvious signal is genuinely non-obvious.** Directional consistency (turn
  asymmetry of the Combine drill path) is a sensor-only trait a stopwatch cannot capture,
  and it predicts get-off **after controlling for the 40 time** (partial r = +0.28).

## Evidence summary (the numbers that carry the writeup)

| Claim | Evidence |
| :--- | :--- |
| Get-off is draft-independent | Spearman(draft pick, get-off) = −0.12 (n=110) |
| Combine speed → get-off (the obvious part) | ten-yd split r=−0.70, forty r=−0.71 (partial, draft-controlled) |
| **Directional consistency → get-off (the novel part)** | r=+0.40 raw, **+0.28 after controlling forty**; monotonic across terciles (1.08 s → 1.02 s → 0.99 s) |
| Tracking adds marginal CV value over stopwatch | Ridge CV Spearman: draft −0.12 → +static 0.59 → +tracking 0.65 |
| Combine motion transfers to game motion | Combine DL-drill max speed → in-game max speed r=+0.58 (n=111) |

Methodology: per-snap NGS target (≥20 snaps/player), Spearman correlations (rank-based,
outlier-robust), partial correlation for draft/forty control, GroupKFold CV by draft year
(no draft-class leakage).

## Section plan (≤ 2,000 words, < 10 figures)

| # | Section | Words | Figures |
| :--- | :--- | :---: | :---: |
| 1 | **The question & why it matters** — Combine stopwatches miss *how* linemen move; can sensors find a signal the 40 can't? | 180 | — |
| 2 | **Data** — Combine 10 Hz tracking (DL drills), NGS `player_get_off`, 510-prospect cohort. Define target and why get-off is draft-independent. | 220 | Fig 1 (draft vs get-off, flat) |
| 3 | **The obvious link, quantified** — Combine speed/burst → get-off (r≈0.70), as a sanity anchor. | 200 | Fig 2 (forty vs get-off) |
| 4 | **The novel signal: directional consistency** — define turn asymmetry, show it predicts get-off independent of forty. | 350 | Fig 3 (turn asymmetry vs get-off, terciles) |
| 5 | **Does it transfer to the field?** — Combine motion → in-game motion (r=0.58), and CV marginal value. | 250 | Fig 4 (Combine→game speed) |
| 6 | **What it means for coaches** — a repeatable, committed first step; train directional consistency. | 250 | — |
| 7 | **Limitations** — n=110, exploratory interpretation, modest marginal CV gain. | 200 | — |
| 8 | **Appendix** (not counted) — full methods, feature definitions, code → linked notebook. | — | — |
| | **Total** | **~1,650** | **4** |

## Caveats to state honestly (they *strengthen* the Data Science score)

1. Sample is **110 DL** with ≥20 get-off snaps — moderate; report rank correlations, not
   point estimates.
2. The tracking features are **largely collinear with the forty** (curvature ↔ forty
   r=0.75); the novel contribution is **turn asymmetry**, which is *not* (↔ forty r=−0.31).
3. The tracking's **marginal CV gain over stopwatch tests is modest** (+0.05 Spearman);
   the headline is the *independence and coach-interpretability* of the turn-asymmetry
   signal, not a large R² jump.
4. `player_get_off` is an NGS estimate; cross-checked against raw game tracking
   (Combine max speed → in-game max speed r=0.58).

## Notebook map (the public submission kernel)

- `notebooks/02_dl_getoff_linkage.py` — the full reproducible analysis (figures,
  partial correlations, CV decomposition, in-game transfer).
- Supporting code: `src/combine_features.py` (motion features incl. `turn_asymmetry`),
  `src/linkage.py` (draft-controlled partial correlation + Ridge CV).
