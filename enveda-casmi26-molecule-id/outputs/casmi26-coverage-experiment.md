# Coverage reranker experiment — CASMI 2026 (0.531 → ?)

Date: 2026-12-08. Goal: improve the 0.531 neural rank-1-swap pipeline without
touching rank 1, using the deterministic mass-feasibility + candidate-relative
peak-coverage reranker from arXiv:2611.28096.

## What was measured

### 1. Real pipeline lists (visible smoke, 12 ranked molecules)

The 0.531 commit run ranks only the first 12 visible molecules; the output
contains 12 real candidate lists and 388 placeholders. Recovered labels are
exact train copies, so these 12 are honest class-1 labels.

- Before E180X: 10/12 true structures at rank 1, 2/12 at ranks 2-25.
- After E180X (the final 0.531 output): E180X deliberately sinks enveda-180
  synthetic candidates, so 7/12 true structures are removed and 4 are demoted
  to ranks 4, 4, 7, 11. This is expected: the visible test is all enveda-180,
  the hidden test is natural-product-like, and E180X is designed for hidden.
- Therefore the visible final MRR is **not** a target for the hidden test. The
  pre-E180X lists are the only class-1 check of the coverage signal.

### 2. Rank-1 gate is harmful on real lists

On the pre-E180X 12-molecule lists, a coverage gate that lets the strongest
coverage challenger replace the leader:

| margin | fires | fixes | harms |
| --- | --- | --- | --- |
| 0 | 10 | 1 | 8 |
| 0.02 | 8 | 1 | 6 |
| 0.05 | 6 | 1 | 4 |
| 0.1 | 3 | 1 | 1 |
| 0.2 | 0 | 0 | 0 |

Coverage often disagrees with a correct pipeline leader. A scale-free z-score
gate behaves the same way on the real lists: on the 12 pre-E180X lists
(base MRR 0.8778, safe-blend MRR 0.9028), every z-threshold that fires lowers
MRR (z>0.5 → 0.736; z>1 → 0.819; z>1.5 → 0.778; z>2 → 0.819; z>2.5 → 0.861);
only z>3, which never fires, keeps 0.9028. The rank-1 gate is **disabled** in
the submitted notebook. Rank 1 stays locked.

### 3. Safe ranks-2–25 blend rescues tail cases

The safe blend keeps rank 1, and reorders ranks 2–25 by
`1/rank + SAFE_W * z(coverage)`.

On the pre-E180X 12-molecule lists: at `SAFE_W=0.35`, one rank-2-25 true
structure was rescued, none harmed. At `SAFE_W>=0.5`, one tail case was harmed.
`SAFE_W=0.35` is the chosen setting.

### 4. Adduct coverage: hybrid is best on the NP holdout

The reranker now scores all ten test adducts. On the 300-molecule natural-product
holdout (GNPS/RIKEN/MassBank/pluskal train rows, formula-isomer + mass-decoy pools):

| mode | scoreable molecules | coverage R@1 |
| --- | --- | --- |
| positive only ([M+H]/[M+Na]/[M+K]/[M+NH4]) | 275 | 0.636 |
| all adducts | 298 | 0.634 |
| **hybrid** (positive when present, negative/water-loss otherwise) | **298** | **0.638** |

Hybrid is used in the notebook. Coverage is still only a candidate-ranking signal,
not a rank-1 replacement.

### 5. Simulation: blend weight is robust

NP-holdout coverage vectors, simulated base ranks from four plausible pipeline
priors (plan H=15, MRR-0.531 H=36, headroom 20%, headroom 40%):

- `SAFE_W=0.35` is at the plateau (+0.02 to +0.05 MRR in simulation).
- A rank-1 gate at margin 0.2 is net-positive in simulation but was **rejected**
  by the real-list harm test above.

### 6. Idea #2 (feasibility-feature LightGBM) overfits the NP pools

Trained a LambdaRank model on 300 NP pools with coverage + feasibility +
descriptor features (no base-rank, no library/neural features). Grouped 5-fold
NP CV: R@1 0.683, MRR 0.784 (coverage-only: 0.638 / 0.754). But on the 12 real
pre-E180X lists the model+prior reaches MRR 0.8958 at best, **below** the raw
coverage safe blend (0.9028). The learned combination does not transfer to the
pipeline's real lists as well as coverage alone; the model is not submitted
unless the full 400-list validation reverses this.

## Submitted variant

`notebooks/casmi26-lb-0-531-coverage.ipynb` — the 0.531 notebook plus one cell
after the C2 rank-1 swap:

- `SAFE_W=0.35`, `GATE_ON=False`;
- hybrid adducts, all ten test adducts;
- E180X tier guard: if E180X is enabled, only the contiguous **unflagged**
  prefix is reordered. Tier A/B candidates keep their E180X sink order. If the
  tier sets cannot be rebuilt, the cell does nothing;
- fail-safe: any error leaves `submission.csv` unchanged;
- 1500 s budget; audited to `coverage_reranker_audit.json`.

Expected hidden delta under the plan's model: **+0.004 … +0.012** (H=10–20
public molecules, p=0.2–0.35). This is the audit's recommended highest-EV cheap
move. It is **not** sufficient on its own to guarantee 0.55; the next lever
would be a feasibility-feature ranker (idea #2) or class-3 candidate generation.

## Commands

```bash
python3 -m experiments.massfeas.validate_reranker --adduct-mode hybrid \
  --out outputs/reranker_validation_hybrid.jsonl
python3 -m experiments.massfeas.gate_visible_submission \
  --sub outputs/visible_pre_e180x_smoke.csv \
  --out outputs/gate_pre_e180x_smoke.csv
python3 -m experiments.massfeas.simulate_blend --n-np 300 --trials 150
```
