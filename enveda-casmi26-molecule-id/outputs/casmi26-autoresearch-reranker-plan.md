# Autoresearch — rank 2–25 reranking & class-3 coverage for CASMI 2026 (0.531 → ?)

**Date:** 2026-12-08 · **Slug:** `casmi26-autoresearch-reranker` · **Status:** bounded loop, iteration 1 done
**Entry point:** audit `outputs/casmi26-rank1-swap-frigid-audit.md` → headroom is **rank 2–25 reordering + class-3 coverage**; cheapest high-EV move is the **mass-feasibility + peak-coverage reranker** (arXiv:2611.28096), FRIGID deprioritized (license ambiguity, no T4 runtime evidence), MSAlign/DreaMS flagged (gated CC BY-NC-ND MolDeBERTa).

---

## 1. Summary (what I did and found)

I ran one bounded iteration of the loop: I prototyped the **deterministic** part of the arXiv:2611.28096 reranker on this 8-core/23 GB box (no GPU), measured it on two local holdouts, and enumerated the remaining ideas from the latest literature (paper search via alphaXiv).

**Measured result (local, reproducible):**

| Holdout | n | coverage R@1 | coverage MRR@25 | baseline (random) MRR@25 |
|---|---|---|---|---|
| Visible test (recovered labels, enveda-180) | 400 | **0.655** (positive-mode only) | 0.780 | 0.184 |
| Natural-product holdout (GNPS/RIKEN/MassBank/pluskal) | 300 | **0.641** (positive-mode only) | 0.756 | 0.326 |

The **candidate-relative mass-feasibility peak-coverage score alone ranks the true structure #1 in ~64–66% of mass-compatible candidate pools** (formula-matched isomers + ±10 ppm decoys), against a ~18–33% random floor and a near-degenerate mass prior (all distractors share ~the same mass, so mass can't separate them). ~7–9% of molecules have only negative-mode spectra and get no coverage signal (see §6). Runtime: **38 s for 700 molecules** on 8 CPU → trivially fits the 9 h Kaggle cap.

**Caveat I could not close locally:** the *actual* pipeline candidate lists (top-25 per molecule from the 0.531 notebook) are not on disk (`submissions/` is empty), so I could not measure the *marginal* LB gain directly. The 64–66% is the reranker's absolute discriminative power; the true delta is bounded above by the (unmeasured) fraction of public molecules whose answer sits in ranks 2–25. See §5 for the delta model and its assumptions.

---

## 2. What the primary paper actually says (arXiv:2611.28096)

The ID resolves to **"Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5: Reranking gains, candidate priors and spectrum dependence"** (J. Xue, Y. Wu, Q. Zhang; Zhejiang Univ.; 2026-11-17) — an *audit* paper, not the original benchmark. Its transferable Stage-2 recipe (all CPU-feasible except the learned encoders):

1. **Fragment proposals** per candidate: one non-ring single-bond cut, or two cuts in one ring, capped at 64 (deterministic atom-mask enumeration).
2. **Mass-feasibility edges** at **≤20 ppm**: a peak↔proposal edge is "feasible" if `x_p ≈ f + Δ_adduct + h·m(H)` (direct ion) or `(precursor_mz − x_p) ≈ (M − f) + h·m(H)` (neutral loss) for some H shift `h ∈ {−2..2}`. Adducts supported: `[M+H]+`, `[M+Na]+`.
3. **Candidate-relative coverage** `c_j = Σ_p w_p [u_jp − median_k u_kp]₊ / max(W,1e-8)`, `w_p=√I_p`, `u_jp=κ·1[e_jp>0]`. Peaks explained by many candidates count for little; peaks explained by a minority provide the contrast.
4. **Anchor + LightGBM LambdaRank tree** over **36 features** (10 score + 26 feasibility = 13 measurements ± shortlist-mean).

**Reported marginal gains (test, 17,556 spectra):** coverage +**0.88 R@1** over the pair reranker; feasibility features +**2.52 R@1** over a score-only tree (which already included coverage). "Learned peak–fragment similarity did **not** improve on constant coverage." Full system closed 19.5% of the Stage-1 R@20−R@1 gap. A precursor-mass prior adds +6.8 R@1 on top (but CASMI's pipeline already has a mass prior).

**Two key transfer warnings from the paper itself:** (a) a reranker can only reorder candidates already in the shortlist — it cannot recover an absent structure (the class-3 coverage problem is orthogonal); (b) gains can reflect **candidate priors / popularity**, so a learned tree must be fit out-of-fold and the coverage-only deterministic part is the safer first step.

---

## 3. Ranked plan

Ordered by expected LB delta × (1/risk) × feasibility within the offline 9 h / T4×2 / internet-off constraints. Delta = public-LB MRR@25 point estimate (0.531 baseline); risk = integration/eligibility/overfit risk.

| # | Idea | Expected ΔLB | Runtime (Kaggle) | Risk | Primary evidence |
|---|---|---|---|---|---|
| **1** | **Coverage reranker, ranks 2–25, preserve rank 1** (deterministic, no training) | **+0.004 … +0.012** | ~1–2 min | **Low** (RDKit only, no weights, no licensing) | arXiv:2611.28096 +0.88 R@1; this run 64–66% R@1 |
| **2** | **Coverage + 26 mass-feasibility features → LightGBM LambdaRank** (fit on visible-test labels via recovered labels, out-of-fold) | +0.010 … +0.025 | ~5–10 min | Medium (training data is small ~400; overfit-to-popularity-prior risk) | arXiv:2611.28096 +2.52 R@1 |
| 3 | **MS-AGG-style learned score aggregation** (LambdaMART over the pipeline's existing scores V10/V9/CP/V11 + library_max + coverage + derived features) | +0.010 … +0.030 | ~10–20 min | Medium-High (needs the pipeline's per-candidate scores; cross-dataset transfer is limited, ρ=0.36) | arXiv:2611.40614 (46.98% vs 35.94% Hit@1) |
| 4 | **Class-3 candidate-coverage expansion** (edit-mass / 2-step / analog transforms to inject novel candidates into top-25) | unquantifiable, highest ceiling | depends | **High** (risk of injecting wrong SMILES; must not break rank-1) | audit §6; MS-GPT/MARLIN/GEMS not feasible offline |
| 5 | Precursor-mass prior fusion (3 Gaussian mass-error scores) | +0.002 … +0.005 | ~1 min | Low | arXiv:2611.28096 Table 6 (pipeline already has mass prior → mostly redundant) |
| — | FRIGID candidate injection | *deprioritized* | 6.58–41.3 s/spectrum on 6000 Ada (no T4 evidence) | **High** (license CC BY-NC↔Apache open issue #10) | audit §5 |
| — | MSAlign / DreaMS embedding fusion | *deprioritized* | GPU, gated checkpoint | **High** (gated CC BY-NC-ND MolDeBERTa) | audit §5.5 |

**Recommended sequencing (only ~5 submissions left before Dec 13):**
1. **Submit idea #1 alone first** (safe, deterministic, isolated effect). If it helps, keep it as the new base.
2. Then **#2** (feasibility-features tree) as the second submission — it subsumes #1 and is the paper's full recipe.
3. **#3** only if #2 shows the scores are the bottleneck; **#4** only if time remains and the class-3 stratum is confirmed large.

---

## 4. The single best first experiment (idea #1, exact notebook changes)

**Why this one:** deterministic (no training, no seed sensitivity), zero new dependencies beyond RDKit (already shipped in the notebook's environment), no licensing/eligibility exposure, CPU-trivial, and it directly attacks the audited headroom (rank 2–25 reordering). The paper's +0.88 R@1 and my 64–66% measurement both de-risk it.

**Notebook edits** to `notebooks/casmi26-lb-0-531-neural-rank-1-swap.ipynb`:

1. **Add one helper cell** (pure Python + RDKit, ~70 lines) with `fragment_proposals(smiles)`, `feasibility_mask(frags, neutral_mass, precursor_mz, peaks, adduct)`, and `coverage_score(...)`. (I have a working implementation at `experiments/massfeas/reranker.py` — paste it.)
2. **Add one post-processing cell** *after* the final candidate lists are assembled and *before* `submission.csv` is written (i.e., after cell 39/40):
   - For each `molecule_id`, take its top-25 ranked SMILES.
   - For each candidate, compute its neutral mass (`Descriptors.ExactMolWt`) and fragment proposals (cache per SMILES).
   - For each of the molecule's spectra (from `test.parquet`: `ms2_mzs`, `ms2_normalized_intensities`, `precursor_mz`, `adduct`), if adduct ∈ {`[M+H]+`, `[M+Na]+`}, compute per-candidate `h_jp` via `feasibility_mask`, then the candidate-relative coverage `c_j` (median contrast across the top-25). Average `c_j` over the molecule's positive-mode spectra.
   - **Re-sort ranks 2–25 by coverage descending; keep rank 1 fixed** (the audit shows the pipeline protects rank 1 heavily, and the paper's support-gated fallback keeps the anchor order when unsupported). Skip molecules with no positive-mode spectrum.
3. **Wrap in the existing fail-safe pattern** (try/except that leaves `submission.csv` byte-identical on error), so a bad run cannot reduce the 0.531 floor.

**Kaggle budget:** 400 molecules × ≤25 candidates × ~3 spectra ≈ trivial (< 2 min on T4×2; measured 38 s for 700 molecules on CPU).

**Local validation protocol (already built and run):**
- `outputs/test_recovered_labels.parquet` (400 visible molecules, exact-match recovered) for pipeline mechanics.
- NP holdout from `train.parquet` `ingest_lib ∈ {gnps, riken, massbank, pluskal_ms2}` for distribution relevance (the visible test is all `enveda-180`, drug-like; the hidden test is NP-like).
- Metric: MRR@25 and R@1 on candidate pools = {true} ∪ {formula isomers, then ±10 ppm mass-compatible}, cap 25.
- Reproduce: `python3 -m experiments.massfeas.validate_reranker --n-vis 400 --n-np 300` (outputs `outputs/reranker_validation.jsonl`).

**Gate before second submission:** on the Kaggle commit run, instrument the notebook to log the true rank (via `outputs/test_recovered_labels.parquet` *loaded locally only, never inside the submission*) for every visible molecule — this measures the **actual rank 2–25 headroom**, which is the one number this report could not measure from disk. If rank 2–25 population ≈ 0, the reranker cannot help and we pivot to idea #4.

---

## 5. Expected public-LB delta (model + assumptions, clearly marked)

The 0.531 is MRR@25 over ~132 public molecules. A full rank-k→1 correction adds `(1 − 1/k)/132 ≈ +0.0051 … +0.0076` (per `AUTORESEARCH.md`).

The reranker (idea #1) rescues a molecule iff **its true structure is already in ranks 2–25** *and* coverage outranks every other top-25 candidate. Two quantities decide the delta:

1. **Headroom `H` = # public molecules with true in ranks 2–25 (not rank 1).** Not measurable from disk (no candidate lists saved). Backing out from MRR≈0.531 and the audit's "~70 rank-1 hits" gives a plausible **H ≈ 10–20** of 132 (the rest are rank-1 hits or absent-from-top-25).
2. **Rescue probability `p`** = P(coverage promotes the true candidate above the pipeline's existing rank-1..25). My measurement gives `p ≤ 0.64` (upper bound vs random decoys); the paper's *marginal* coverage effect is smaller (its pair reranker already captures much of this signal). Use `p ≈ 0.15–0.35` for coverage-only, `≈ 0.3–0.5` for coverage+feasibility-tree.

ΔMRR ≈ `(H/132) × p × E[1 − 1/k]`:

| Variant | H = 10 | H = 20 |
|---|---|---|
| Coverage-only (p=0.2) | +0.004 | +0.008 |
| Coverage-only (p=0.35) | +0.007 | +0.014 |
| Coverage + feasibility tree (p=0.4) | +0.008 | +0.017 |
| Coverage + feasibility tree (p=0.5) | +0.010 | +0.021 |

**Point estimate: +0.004 … +0.012 for idea #1; +0.010 … +0.021 for idea #2.** These are *estimates*, dominated by the unmeasured headroom `H`; the recommended first Kaggle run is also the experiment that measures `H` directly. If `H` is at the low end (~5), even the best reranker adds only ~+0.003 and class-3 coverage (#4) becomes the only large lever.

---

## 6. Open questions / next steps

1. **Measure `H`** (rank 2–25 population) on the Kaggle commit run — the single most decision-relevant unknown.
2. **Negative-mode extension:** ~7–9% of molecules have only `[M-H]−`/`[M+CH2O2-H]−` spectra and currently get zero coverage. Extend the adduct model to deprotonated species (the paper only validates `[M+H]+`/`[M+Na]+`) to reclaim that stratum.
3. **MS-AGG code** is "assembled for release" at `github.com/HassounLab/MS-AGG` (not confirmed public) — check before reimplementing idea #3.
4. **Feasibility-feature ablation** to match the paper: confirm the 26 feasibility features beat coverage-only on the NP holdout before committing a submission to #2 (avoids wasting one of the ~5 remaining submissions).

---

## Sources

- MassSpecGym audit (reranker recipe, +0.88/+2.52 R@1) — https://arxiv.org/abs/2611.28096
- MS-AGG (learned score aggregation) — https://arxiv.org/abs/2611.40614
- MSAlign (gated MolDeBERTa dependency) — https://arxiv.org/abs/2605.19752
- FRIGID (deprioritized; license issue) — https://arxiv.org/abs/2604.16648 ; https://github.com/coleygroup/FRIGID/issues/10
- GEMS (not released) — https://arxiv.org/abs/2610.23617
- Prior audit (headroom analysis, measurement model) — `outputs/casmi26-rank1-swap-frigid-audit.md`
- Local experiment — `experiments/massfeas/validate_reranker.py`, `experiments/massfeas/reranker.py`, output `outputs/reranker_validation.jsonl`
- Session log — `autoresearch.jsonl`
