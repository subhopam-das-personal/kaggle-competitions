# CASMI 2026 baseline

## Source

- **Public notebook:** [`ozertuu/casmi26-0-517-from-peaks-to-structures`](https://www.kaggle.com/code/ozertuu/casmi26-0-517-from-peaks-to-structures) (Apache-2.0), public LB ~0.51–0.52.
- **Our fork:** [`subhopamdas/casmi26-0-511-from-peaks-to-structures`](https://www.kaggle.com/code/subhopamdas/casmi26-0-511-from-peaks-to-structures).
- The fork preserves the original's 20+ attached public datasets/models (virtual natural-product tier, PubChem popularity prior, natural-product knowledge table, ICEBERG/GLACIER, FPNet checkpoints, external spectral libraries, RDKit wheel).

## Run settings

| Setting | Value |
|---|---|
| Accelerator | GPU T4 ×2 |
| Internet | off |
| Environment | pinned to 2026-10-22 |
| Version #1 (visible test) | successful, 17 min |
| Competition submission | notebook version re-run privately on the hidden test |

## Local benchmark

`scripts/recover_test_labels.py` matches the visible test spectra back to `train.parquet`
by (adduct, ionization mode, precursor m/z, num peaks) + exact peak comparison.
Result: **1,213 / 1,213 spectra and 400 / 400 molecules recovered**, all from `enveda-180`.

Artifact: `outputs/test_recovered_labels.parquet` (molecule_id, spectrum_id, inchikey14,
ingest_lib, precursor_mz, adduct).

Caveat: the visible test is entirely `enveda-180` (synthetic drug-like), while the hidden
test is natural-product-like (~400 molecules, classes 1–3). Use the recovered labels for
pipeline mechanics; build a natural-product holdout from GNPS/RIKEN/MassBank/COCONUT-like
train rows for distribution-relevant validation.

## Next

- Record the public LB score from the baseline submission.
- Build a natural-product holdout benchmark (MRR@25).
- Iterate on candidate generation/reranking and submit up to 5/day.
