# CASMI 2026 — finding to audit

## Current result

- Competition: Enveda CASMI 2026, MS/MS spectrum → ranked SMILES per molecule, MRR@25.
- Our best public LB: **0.531, rank ~534 / ~6,700** (2026-12-07). Baseline was 0.520 (rank ~1876). Top is 0.575. Deadline 2026-12-14.
- Hidden test: ~400 molecules / ~1,500 spectra, natural-product-like, classes 1–3.
- Public LB covers ~132 of 400 hidden molecules; each rank-1 correction is worth ~+0.0076.

## Pipeline

- `notebooks/casmi26-lb-0-531-neural-rank-1-swap.ipynb` — fork of the Apache-2.0 public notebook by Saner Turhaner, itself built on the V66AG/0.527 lineage and ~25 public input datasets/models.
- Visible run: 49m 16s on GPU T4×2. Private scoring queue: ~7 h.
- Key stage: neural rank-1 swap on the 0.527 candidate lists. Knobs in cell 39: `C2_ARM='a'`, `C2_CAP=15`, `C2_LIB_GUARD=0.825`, `C2_START_MAX_H=8.80`.
- `notebooks/casmi26-0-517-from-peaks-to-structures.ipynb` — the prior 0.520 lineage.
- `notebooks/casmi-denovo-tutorial-notebook.ipynb` — official de novo tutorial.

## Claims to audit

1. **The 0.531 pipeline is near the public ceiling**; public notebooks are 0.524–0.531, top LB 0.575.
2. **FRIGID official checkpoints are prize-eligible** (host ruling, discussion 746430), but public evidence is mixed:
   - public FRIGID notebook `riochiang/casmi26-silver-0492-frigid` scores 0.492 (Apache-2.0, 2m44s, FRIGID arm reported 0 hits / 0 promoted);
   - an ablation package (`tamerlanomralinov/casmi26-experiment-production-assets`) reports FRIGID-base MRR@25 0.207 on a c3 panel; reactions+FRIGID 0.359; reactions+MS-GPT+FRIGID 0.435; marginal FRIGID effect not statistically established (ΔMRR −0.0088).
3. **GEMS is not released** (code/weights "upon publication"); **MSAlign/DreaMS** are usable (DreaMS MIT/CC BY, MolDeBERTa gated); **mass-feasibility + peak-coverage reranking** is a lower-risk improvement (MassSpecGym audit, arXiv:2611.28096).

## Audit questions

- Does the 0.531 notebook actually do what its markdown claims? Any leakage, hard-coding, or score-inflating candidate priors?
- Is the FRIGID eligibility/integration assessment correct? What are the real runtime, dependency, and licensing risks for an offline 9-h Kaggle notebook?
- Where is the real headroom: rank-1 vs ranks 2–25, class 1 vs 2 vs 3? Which stage drives the 0.531?
- Are there cheaper, higher-EV interventions than adding FRIGID?

## Local data and code

- `data/train.parquet` (2.54M spectra, 2.9 GB), `data/test.parquet` (1,213 visible spectra), `data/sample_submission.csv`.
- `outputs/test_recovered_labels.parquet` — labels for all 400 visible-test molecules, recovered by exact matching to train.
- `notebooks/*.ipynb` — 0.531, 0.517, tutorial.
- Public code/weights: `github.com/coleygroup/FRIGID` (Apache-2.0; checkpoints CC BY-NC 4.0, allowed by host), MSAlign repo `KrzakalaPaul/MSAlign-NeurIPS2026`, DreaMS `pluskal-lab/DreaMS`, MIST `coleygroup/MIST`.
- **Data-handling constraint:** competition data is Competition-Use-Only. Do not send raw spectra or large data extracts to external APIs; use local code execution, derived features, aggregates, and public data. Treat this as a hard rule.

## Constraints

- Offline Kaggle notebook, internet off at runtime, 9-hour cap, 5 submissions/day, ~7-hour scoring queue.
- Local machine: 8 CPU, 23 GB RAM, no NVIDIA GPU. Heavy FRIGID inference must run on Kaggle, not locally.
- Last safe submission: 2026-12-13 (to score before the Dec 14 deadline).
