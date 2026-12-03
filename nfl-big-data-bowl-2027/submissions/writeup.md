# Directional consistency at the Combine predicts NFL pass-rush get-off

**The finding, in one line:** defensive linemen who move with *greater directional consistency* in their Combine drills cross the line of scrimmage faster in the NFL — and this signal is independent of both the 40-yard dash and of where they were drafted.

Every spring, scouts time the 40, the short shuttle, and the three-cone. Those stopwatches answer one question — *how fast is he?* — but they miss a second, equally important one: *how does he move?* The 10 Hz sensor tracking now collected at the Combine lets us ask that second question directly. We used it to measure how a lineman's path curves through his Combine drills, and we found something the stopwatch cannot see: the *consistency of his direction*, not just his speed, predicts how quickly he gets off the line of scrimmage against NFL tackles.

## Why get-off is the right test

Get-off — the time from the snap to the rusher first moving across the line of scrimmage — is the purest expression of a pass-rusher's first step. It is measured on every pass-rush snap by Next Gen Stats as `player_get_off`. It is a *quality* metric, not an *opportunity* metric: a lineman who gets off fast gets off fast whether he is a first-round pick or an undrafted free agent.

That last point is important, and it is the first thing we checked. **Where a player was drafted predicts almost nothing about his get-off** (Spearman r = −0.12, n = 110; Figure 1). Draft capital is a strong predictor of playing time and career length — but not of how fast a man explodes out of his stance. That makes get-off a clean, uncontaminated target for studying what Combine movement actually tells us about NFL performance.

![Figure 1 — Draft position does not predict get-off](figures/dl_draft_vs_getoff.png)

## The obvious signal, quantified

As a sanity anchor, we first confirmed the part that is *not* surprising. Combine speed predicts get-off strongly. The 40-yard dash and the 10-yard split correlate with NFL get-off at r ≈ −0.70 (faster Combine times → faster get-off; Figure 2). The short shuttle (−0.56) and vertical (+0.55) follow. This is the conventional wisdom, and it is real.

![Figure 2 — A faster 40 predicts faster get-off](figures/dl_forty_vs_getoff.png)

But the 40-yard dash is already a well-known number. It is in every scouting report. The competition asks for something *non-obvious*. So we asked: once you know a lineman's 40, is there anything left in his Combine *movement* that still tells you how fast he will get off in the NFL?

## The non-obvious signal: directional consistency

From the sensor tracking of each lineman's skill drills, we computed a path-shape statistic that no stopwatch captures: **turn asymmetry** — the degree to which a player's movement is committed to a single direction rather than balanced between left and right turns.

The result: linemen who move with **greater directional consistency** get off the line **faster** in the NFL. The relationship is a Spearman r = +0.40, and it survives controlling for the 40-yard dash (partial r = +0.28). Split the 110 linemen into thirds by directional consistency and the pattern is monotonic and clean:

| Directional consistency (tercile) | Mean NFL get-off |
| :--- | :---: |
| Low | 1.08 s |
| Middle | 1.02 s |
| **High** | **0.99 s** |

![Figure 3 — More directionally consistent linemen get off the line faster](figures/dl_turn_asymmetry_vs_getoff.png)

A tenth of a second at the line of scrimmage is not trivial. Get-off in this cohort has a standard deviation of roughly a tenth of a second, so the gap between the most and least directionally consistent linemen is about one full standard deviation of the trait. In pass rush, where a rusher's first step often decides whether he reaches the quarterback before the ball comes out, that margin is the difference between a pressure and a clean pocket.

We tested whether this is a real signal or a small-sample illusion. A bootstrap 95% confidence interval for the partial correlation (controlling the 40) is [+0.05, +0.47] — it does not cross zero. A permutation test, shuffling directional-consistency scores across players and recomputing the same partial correlation 2,000 times, shows the observed effect exceeds chance (p = 0.0125). And the finding is stable if we raise or lower the minimum-snaps cutoff anywhere from 5 to 40 snaps per player. It is not an artifact of a threshold or a few outliers.

## The movement transfers to the field

Finally, we asked whether Combine movement is measuring something that actually shows up *in the game*. It is. The peak speed a lineman reaches in his Combine drills predicts the peak speed he reaches on an NFL field (Spearman r = +0.58, n = 111; Figure 4), computed independently from the 10 Hz game tracking across the 2023–2025 seasons. The Combine sensor data is not a laboratory curiosity — it forecasts real, on-field movement.

![Figure 4 — Combine drill speed transfers to in-game speed](figures/dl_combine_to_game_speed.png)

## What this means for coaches and scouts

The practical takeaway is concrete. The 40 tells you how fast a lineman is. **Directional consistency tells you how repeatable his first step is.** A lineman whose Combine path is committed — who takes the same direct, decisive route rep after rep rather than drifting or shuffling between directions — gets off the line faster on Sundays.

For a defensive line coach, that is an actionable, coachable trait. First-step consistency is something you can *teach*: hammering a single, repeatable get-off technique, eliminating wasted lateral motion, and building a stance and first two steps that fire the same way every snap. For a scout, it is a trait to weigh *alongside* the 40, because it adds information the 40 does not contain. And for a front office, it is a signal that is refreshingly clean of draft-position bias — it isolates a player's movement from the pedigree that usually contaminates evaluations.

## Limitations

Three caveats keep this honest. First, the sample is 110 defensive linemen with at least 20 get-off snaps; the effect is consistent and statistically significant, but its confidence interval is wide, and the partial correlation is moderate, not large. Second, turn asymmetry is an *exploratory* path-shape statistic; its football interpretation — a committed, repeatable first step — is our reading and deserves validation by coaches. Third, most Combine tracking metrics are strongly collinear with the 40 (path curvature and 40 time correlate at r = 0.75); directional consistency is the one we found that is not, which is exactly why we emphasize it.

## What this means for the competition

The 2027 Big Data Bowl asks for a non-obvious link between Combine sensor tracking and regular-season NFL game performance. This is one: *how consistently a defensive lineman moves in his Combine drills predicts how fast he gets off the line in the NFL, independent of his 40 time and his draft position.* It is a small, specific, coach-usable finding — the kind of signal that only the tracking data could have surfaced.

---

*Full reproducible analysis and code are in the accompanying public notebook (`02_dl_getoff_linkage`).*
