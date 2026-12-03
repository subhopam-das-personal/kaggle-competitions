#!/usr/bin/env python3
"""Recover structure labels for the visible test set by exact-matching spectra to train.parquet.

The public test.parquet is sampled from train.parquet, so each test spectrum can be matched
back to its training row by (adduct, ionization mode, precursor m/z, num peaks) and verified
with an exact peak-array comparison. The recovered InChIKey14 labels give a local MRR@25
benchmark for the visible test.

The visible test is entirely `enveda-180` (synthetic drug-like chemistry); the hidden test is
natural-product-like. Use this for pipeline mechanics, and build a separate natural-product
holdout for distribution-relevant validation.

Run from the repo root: python enveda-casmi26-molecule-id/scripts/recover_test_labels.py
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data"
TRAIN = BASE / "train.parquet"
TEST = BASE / "test.parquet"
OUT = ROOT / "outputs" / "test_recovered_labels.parquet"


def main() -> None:
    test = pd.read_parquet(TEST)
    test["num_peaks"] = test["ms2_mzs"].map(len)
    test["pkey"] = test["precursor_mz"].round(4)
    print("test rows", len(test), "molecules", test["molecule_id"].nunique(), flush=True)

    pf = pq.ParquetFile(TRAIN)
    print("train row groups", pf.num_row_groups, flush=True)

    # Pass 1: scalar columns only, keep a compact lookup.
    frames = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(
            rg,
            columns=["ingest_lib", "inchikey14", "adduct", "ionization_mode", "precursor_mz", "num_peaks"],
        )
        df = t.to_pandas()
        df["rg"] = np.int16(rg)
        df["ri"] = np.arange(len(df), dtype=np.int32)
        df["pkey"] = df["precursor_mz"].round(4)
        frames.append(df)
    scal = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    print("scalars", scal.shape, flush=True)

    merged = test[["spectrum_id", "molecule_id", "adduct", "ionization_mode", "pkey", "num_peaks"]].merge(
        scal[["adduct", "ionization_mode", "pkey", "num_peaks", "rg", "ri", "inchikey14", "ingest_lib"]],
        on=["adduct", "ionization_mode", "pkey", "num_peaks"],
        how="inner",
    )
    print(
        "candidate pairs", len(merged),
        "test spectra with candidates", merged.spectrum_id.nunique(), flush=True,
    )
    del scal
    gc.collect()

    # Pass 2: for row groups with candidates, load peak arrays and compare exactly.
    sid2idx = {s: i for i, s in enumerate(test["spectrum_id"].tolist())}
    matches = []
    for rg, grp in merged.groupby("rg"):
        t = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
        mzs = t.column("ms2_mzs").to_pylist()
        ints = t.column("ms2_normalized_intensities").to_pylist()
        for _, row in grp.iterrows():
            ri = int(row["ri"])
            ti = sid2idx[row["spectrum_id"]]
            a = np.asarray(mzs[ri], dtype=np.float64)
            b = test.at[ti, "ms2_mzs"]
            if len(a) != len(b):
                continue
            if not np.allclose(a, np.asarray(b, dtype=np.float64), atol=1e-6, rtol=0):
                continue
            ai = np.asarray(ints[ri], dtype=np.float64)
            bi = test.at[ti, "ms2_normalized_intensities"]
            if not np.allclose(ai, np.asarray(bi, dtype=np.float64), atol=1e-6, rtol=0):
                continue
            matches.append(
                {
                    "spectrum_id": row["spectrum_id"],
                    "molecule_id": row["molecule_id"],
                    "inchikey14": row["inchikey14"],
                    "ingest_lib": row["ingest_lib"],
                    "precursor_mz": test.at[ti, "precursor_mz"],
                    "adduct": row["adduct"],
                }
            )
        del mzs, ints, t
        gc.collect()

    lab = pd.DataFrame(matches).drop_duplicates(["spectrum_id"])
    print("matched spectra", len(lab), "of", len(test), flush=True)
    print("matched molecules", lab["molecule_id"].nunique(), "of", test["molecule_id"].nunique(), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lab.to_parquet(OUT, index=False)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
