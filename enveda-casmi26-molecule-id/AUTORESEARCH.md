# Autoresearch: improve CASMI 2026 from 0.531

## Goal

Find and validate the highest-expected-value, implementable improvements to our
0.531 public-LB CASMI 2026 pipeline, targeting 0.54–0.55+ before the 2026-12-14
deadline.

## Measurement model

- Public LB ≈ 132 of 400 hidden molecules; a rank-1 correction ≈ +0.0076; tail
  moves contribute less (rank 10→1 ≈ +0.0068, rank 3→1 ≈ +0.0051, rank 10→5
  ≈ +0.0013).
- We can submit 5/day, each ~7 h in the scoring queue. Offline Kaggle runtime is
  capped at 9 h and GPU T4×2 is available only on Kaggle.

## Candidate ideas (test in this order)

1. **Gated FRIGID candidate injection.** Official checkpoints are prize-eligible
   per the host. Use the public FRIGID notebook (`riochiang/casmi26-silver-0492-frigid`,
   Apache-2.0) and assets (`heliosli/casmi26-frigid-e1`,
   `gloriachen0816/frigidarm-runner-assets`, `tamerlanomralinov/casmi26-experiment-production-assets`).
   Only fire on molecules with a weak library match and uncertain rank-1; insert
   ranks 2–25; rank-1 gate only with a strong margin. Measure on a 250-NP panel
   and the visible test. Abort if dev MRR gain < 0.005.
2. **Mass-feasibility + peak-coverage reranker** for ranks 2–25 (features from
   arXiv:2611.28096: ppm/formula/adduct feasibility, candidate-relative peak
   coverage, pair scores). Preserve rank-1 unless the audit shows otherwise.
3. **MSAlign / DreaMS embedding score fusion** for candidate ranking (DreaMS
   open weights; MolDeBERTa gated).
4. **Rank fusion/ensemble** of the 0.531 lists with the 0.527/0.524 public
   variants, and a small sweep of `C2_ARM`/`C2_CAP`/`C2_LIB_GUARD`.

## Constraints and rules

- Offline Kaggle notebook, internet off, 9 h cap, T4×2.
- Competition data is Competition-Use-Only: do not export raw spectra or large
  extracts to external APIs. Work locally on derived features/aggregates and
  public code/weights.
- Local box has 8 CPU / 23 GB / no GPU: only small CPU experiments locally.
- Final submission must be made by 2026-12-13 to allow the ~7 h scoring queue.

## Deliverable

A ranked, implementable experiment plan with:
- expected LB delta and uncertainty,
- Kaggle runtime and memory estimate,
- integration risk and licensing status,
- exact changes to the 0.531 notebook,
- a local validation protocol on the recovered visible-test labels / 250-NP panel,
- recommendation on which one or two variants to submit.
