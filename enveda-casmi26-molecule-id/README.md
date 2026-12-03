# Enveda CASMI 2026 — Molecule ID From Mass Spectra

Predict 2D chemical structures (SMILES) of small molecules from LC-MS/MS spectra.

| Field | Value |
|---|---|
| Competition | [enveda-CASMI26-molecule-id-mass-spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) |
| Host | Enveda |
| Deadline | **2026-12-14 23:59 UTC** (entry/team deadline 2026-12-07) |
| Metric | **MRR@25** per molecule (first correct SMILES in an up-to-25 ranked list) |
| Submission | Code competition: Kaggle notebook, `submission.csv`, internet off, GPU ≤ 9 h |
| Prize | $50,000 |
| Status | Active — baseline in progress |

## Task

- **Train:** 2.54M MS/MS spectra, ~275k unique structures (`train.parquet`, 2.9 GB).
- **Test:** ~1,500 spectra / ~400 molecules (visible `test.parquet` is sampled from train; the hidden test is swapped in at scoring time).
- Predictions are **per molecule**, not per spectrum: aggregate all spectra of a `molecule_id` into one ranked list of ≤25 SMILES.
- Correctness is **InChIKey14** after RDKit tautomer canonicalization (stereochemistry ignored).

Three hidden novelty classes:
1. In public spectral libraries → spectral-library retrieval can solve it.
2. Known structure with no public spectra → database retrieval by formula/neutral mass (PubChem/COCONUT).
3. Novel structure → de novo structure prediction.

## Approach

1. **Baseline:** fork of the top public Apache-2.0 pipeline (`ozertuu/casmi26-0-517-from-peaks-to-structures`), which scores ~0.51–0.52 LB. It provides a proven candidate-generation + neural-reranking + external-library overlay stack.
2. **Local benchmark:** hold out natural-product molecules from `train.parquet` and evaluate MRR@25 for candidate generation/ranking changes before spending submissions.
3. **Improvements:** better formula/adduct handling, virtual natural-product candidate coverage, within-test analog propagation, and reranking/ensembling.

## Layout

```
enveda-casmi26-molecule-id/
├── data/           # competition CSVs/parquet (gitignored)
├── notebooks/      # Kaggle-ready notebooks
├── scripts/        # local EDA / benchmark / submission builders
├── src/            # reusable pipeline code
└── submissions/    # local submission candidates (gitignored)
```

## Attribution

The baseline notebook is a fork of the public Apache-2.0 notebook by Ertuğrul Özer
(`ozertuu/casmi26-0-517-from-peaks-to-structures`), which itself builds on public
components from the CASMI 2026 community. Keep this attribution in derived work.
