# Audit — CASMI 2026 "0.531 neural rank-1 swap" pipeline and FRIGID eligibility

**Slug:** `casmi26-rank1-swap-frigid` · **Target:** `FINDING.md` · **Date:** 2026-12-08

## Verdict (TL;DR)

| Claim in `FINDING.md` | Status | One-line finding |
|---|---|---|
| 0.531 pipeline near public ceiling (0.524–0.531 public, top 0.575) | **Partially verifiable** | LB scores are user-reported and not independently re-checkable from here; the 0.531 result is *plausible* from the code but the notebook's own banner is stale at "0.526". |
| FRIGID checkpoints prize-eligible (host ruling, discussion 746430) | **Overstated / now stale** | Checkpoints were re-licensed CC BY-NC → Apache-2.0 (Oct 2026) with an **open, unanswered** ambiguity; the host ruling is a *general reproducibility rule*, **not** a FRIGID-specific blessing. |
| FRIGID public evidence "mixed" (0.492 notebook; ablation ΔMRR −0.0088) | **Half-verified** | riochiang 0.492 notebook exists; the cited ablation package (`tamerlanomralinov/...`) is **404 — its numbers are unverifiable**. |
| GEMS "not released, code/weights upon publication" | **Verified** | GEMS (arXiv:2610.23617) states code/weights will be released "upon publication"; no public repo today. |
| MSAlign / DreaMS "usable" | **Verified with a risk under-stated** | MIT + CC BY 4.0 weights, but both depend on the **gated, non-commercial (CC BY-NC-ND) MolDeBERTa** — a real prize-eligibility risk the finding downplays. |
| Mass-feasibility + peak-coverage reranking is lower-risk | **Verified (directionally)** | arXiv:2611.28096 substantiates it: +2.52 R@1 for feasibility features, +0.88 for coverage — but note it is an *audit* paper, not the benchmark. |
| **No leakage / hard-coding in the 0.531 notebook** | **Verified (audited)** | No hardcoded labels, no test-set-derived priors, no offline-label reads. Candidate priors are legitimate public signals. |

**Bottom line:** the 0.531 notebook is a legitimate, conservative, heavily-guarded pipeline whose *code matches its own cell-39 comment*, but its top-level markdown is stale and its internal version labels are inconsistent. The FRIGID integration claim is the weakest part of `FINDING.md`: licensing is now ambiguous, the host gave no FRIGID exception, the only stated runtime is on a 6000 Ada GPU (not T4), and the one ablation that quantified FRIGID's marginal effect no longer resolves.

---

## 1. Scope and method

`FINDING.md` is a finding doc, not a paper. I treated it as an audit target with (a) a **codebase** = the local notebooks, and (b) a **paper/repo layer** = FRIGID, GEMS, MSAlign, DreaMS, MIST, and the MassSpecGym audit (arXiv:2611.28096).

What I did:

- **Code audit (primary source, local):** decompressed the notebooks' obfuscated upstream cells (base64+zlib and base85+lzma, SHA-256-pinned) into `notes/audit_work/full_531.py`, `full_517.py`, `e160_decoded.py`, and read every "ours" cell (34–40) plus the e160 6-paradigm fusion cell.
- **Web/repo evidence (`researcher` subagent):** licenses, checkpoints, runtimes, Kaggle discussion 746430, public notebooks, arXiv identities.
- **Independent verification (`verifier` subagent):** re-checked the 8 highest-stakes claims against machine-readable sources (Zenodo/GitHub/arXiv/HF APIs and raw files).

Data-handling rule honored throughout: no raw spectra or large extracts were sent to external services.

---

## 2. What the 0.531 notebook actually does (code-level)

The notebook (`notebooks/casmi26-lb-0-531-neural-rank-1-swap.ipynb`, 41 cells) is a fork of the public V66AG / `ozertuu` 0.517 lineage with ~25 attached public datasets/models. Its stage chain:

```mermaid
flowchart TD
  A[0.465 baseline candidate lists<br/>spectral library + PubChem/COCONUT + de-novo engine + analog channel] --> B[Neural reciprocal-rank fusion<br/>V10/V9/CP/V11 scorers]
  B --> C[Stages 5-8: mass prior, N-1c network,<br/>ExtLib overlay, P5/FR tail, APRIOR/UNIQ/NPX/E180X]
  C --> D[e160 6-paradigm fusion<br/>ICEBERG+GLACIER+V10+V9+CP+V11<br/>FUSE_KEEP1=True: rank 1 LOCKED]
  D --> E[VT x analog agreement merge<br/>(cell 34, can move rank 1)]
  E --> F[STRAT: revert 'weak' stratum to snapshot<br/>(cell 38, can move rank 1)]
  F --> G[NEURAL RANK-1 SWAP<br/>(cell 39, 'ours')]  
  note[The e160 cell also runs a Spectral formula-consensus<br/>and an AN2 analog rank-2 insert BEFORE its fusion step;<br/>only the fusion step itself uses FUSE_KEEP1=True.]
  G --> H[submission.csv → MRR@25]
```

The **neural rank-1 swap** (cell 39) — the addition that defines this fork — is conservative by construction:

- `C2_ARM='a'` (ICE-blind lists only), `C2_CAP=15` molecules max, `C2_LIB_GUARD=0.825`, `C2_START_MAX_H=8.80`, `C2_ABORT_H=8.90`. These exactly match `FINDING.md`'s stated knobs.
- For each eligible list it finds a **same-molecular-formula** challenger in the top-25 that **all four** neural models (V10, V9, CP=CrossPhys V7, V11) score strictly above the leader, then swaps challenger→rank 1 and leader→rank 2 on the highest-margin ≤15 lists.
- **Fail-safe:** any error, missing e160 state, no-fire, or time-guard leaves `submission.csv` byte-identical. In the commit (visible-test) run it is a **dry run**; only the hidden scoring rerun actually writes the swap.

So: *the code does exactly what cell 39's own comment claims.* The top-level markdown, however, does **not** describe it (see §3).

---

## 3. Code-vs-markdown mismatches

These are documentation/versioning defects, not correctness bugs:

1. **Stale banner.** Cell 0's title is *"LB 0.526 · 6-Paradigm … Fusion"* and says "Version 2 only adds this documentation banner." The file is the **0.531** fork (per filename and `FINDING.md`), whose delta over 0.527 is precisely the rank-1 swap in cell 39 — which the banner never mentions. The markdown understates the artifact it ships.

2. **Internal version-label inconsistency.** Cell 36's outer label is `e160_0524_strat_k1_6p_h1n1` / "6P H1N1", but the decompressed body is `e143_specfc_5p_v10_h1n1` / "5-Paradigm H1N1" and ends with `_run_e143()`. Its own audit counter is `n_5p_reranked`. The fusion can weight either 5 member-score vectors (ICE *or* GL + 4 neural) or 6 (ICE *and* GL + 4 neural), so "5P vs 6P" is genuinely ambiguous and the cell self-labels both ways.

3. **0.517 → 0.520 vs 0.526 lineage murk.** `README.md`/`BASELINE.md` call the fork "0.517/0.52 baseline", the notebook banner says 0.526, and `FINDING.md` says baseline 0.520. These refer to different upstream snapshots; the lineage is 0.465 → 0.517/0.52 → 0.524 → 0.526 → 0.527 → **0.531**, and no single artifact records all transitions consistently.

These matter for an audit because the "what did this change" question cannot be answered from the notebook's own header; it requires diffing against upstream V66AG, which is stored **losslessly but obfuscated** (base85+lzma blobs with SHA-256 pins).

---

## 4. Leakage, hard-coding, and score-inflating priors

**Finding: none found.** I scanned the fully-expanded notebooks for:

- hardcoded `molecule_id` lists / InChIKey-14 labels / recovered-label reads — **none**;
- reads of any local `outputs/test_recovered_labels.parquet` or label file — **none** (that file is used only by the local `scripts/recover_test_labels.py` benchmark, never by the submission notebook);
- SMILES answer tables baked into the code — **none**.

The candidate priors the pipeline uses are all legitimate **public** signals:

- `library_max` — spectral-library match confidence of the *query spectrum* (a retrieval signal, not a label);
- PubChem popularity prior (`pop_map`), LOTUS reference counts, natural-product flags (`np_map`) — public database priors;
- `member_keys()` reads `train.parquet` `inchikey14` to flag which candidates are "already in training" — public train data, and it is used to **freeze/protect** those candidates, not to leak the test answer.

The visible `test.parquet` is used only for query features (`molecule_id`, `ionization_mode`, `precursor_mz`, peaks), as intended. No competition data leaves the notebook (it runs offline). This audit did not detect label leakage or a score-inflating prior.

---

## 5. Claim-by-claim verification

### 5.1 FRIGID licensing — **FINDING.md is now stale and overstates certainty**

`FINDING.md`: "FRIGID official checkpoints are prize-eligible (host ruling, discussion 746430)… checkpoints CC BY-NC 4.0, allowed by host."

Verified facts (Zenodo/GitHub APIs):

- Code: **Apache-2.0** (`LICENSE/license_code.txt`, README) — confirmed.
- Checkpoints: **two records, two licenses.** Original Zenodo `19685145` = **CC BY-NC 4.0**; updated Zenodo `23543494` (deposited 2026-10-21) = **Apache-2.0** (single 2.6 GB `frigid_pretrained_checkpoints.tar.gz`). GitHub issue `coleygroup/FRIGID#10` explicitly asks which governs and is **open, 0 comments**.
- Host ruling (discussion 746430): the operative rule — reconstructed from a participant's verbatim quote and the host's parallel statements — is *"third-party weights can be used unchanged if the training script and the permitted data are supplied"* (reproducibility), with **no FRIGID-specific exception** and **no per-file approval** ("We do not provide individual approval of Kaggle-shared datasets or weights").

Implication: the "prize-eligible / allowed by host" phrasing is **not** what the host said. The real risk is the unresolved CC BY-NC ↔ Apache-2.0 switch, plus the general reproducibility bar (weights must be regenerable from permitted data + provided training code). A competitor cannot simply assume the checkpoints clear the bar.

### 5.2 FRIGID runtime / integration risk — **under-documented, higher-risk than implied**

The only runtime the authors state is on **a single NVIDIA 6000 Ada GPU**: FRIGID-base **6.58 s/spectrum**, 10 refinement rounds **41.3 s/spectrum** (vs DiffMS 131.2 s). There is **no** T4 x2, VRAM, or offline statement. Setup is network `wget`-based. Third-party T4 x2 Kaggle notebooks exist (e.g. `adityaraj0612/...-frigid-apex`, ~40 min), but I could not confirm the *full* FRIGID + ICEBERG stack (247M-param decoder + 72.3M MIST encoder + ICEBERG) runs on T4 within the 9 h cap. This is an unquantified reproduction risk, not a confirmed blocker.

### 5.3 The "mixed public evidence" for FRIGID — **half of it doesn't resolve**

- `riochiang/casmi26-silver-0492-frigid` **exists** (T4 x2, ~2m44s, Apache-2.0, title "silver 0492"). Its "FRIGID arm 0 hits / 0 promoted" cell/output could **not** be retrieved (JS-rendered) — unverified.
- `tamerlanomralinov/casmi26-experiment-production-assets` → **404 on both /datasets/ and /code/**. The ablation numbers (FRIGID-base MRR@25 0.207; reactions+FRIGID 0.359; reactions+MS-GPT+FRIGID 0.435; marginal ΔMRR −0.0088 "not statistically established") are **unverifiable from the cited source**.

So the claim "public evidence is mixed" rests on one retrievable notebook and one dead link. The marginal-FRIGID-is-null conclusion cannot currently be supported from primary evidence.

### 5.4 GEMS — **verified (with the verifier's correction)**

GEMS = "Molecular Structure Elucidation as Learned Search over Isomer Graphs" (arXiv:2610.23617). The paper contains the release statement: *"Upon publication, we will publicly release our code, trained GEMS checkpoints, and supporting artifacts…"* No public repo is linked today. `FINDING.md`'s "not released / upon publication" is **correct** (the `researcher` initially missed the statement; the `verifier` located it — a cautionary example of double-checking).

### 5.5 MSAlign / DreaMS / MIST — **usable, but with a non-commercial dependency the finding under-states**

| Asset | Code | Weights/data | Notes |
|---|---|---|---|
| MSAlign (`KrzakalaPaul/MSAlign-NeurIPS2026`) | MIT | CC BY 4.0 (Zenodo 23372807) | Requires **CUDA GPU** + **gated MolDeBERTa** |
| DreaMS (`pluskal-lab/DreaMS`) | MIT | CC BY 4.0 (Zenodo 10997887); **GeMS data = MIT** (not CC BY) | depends on gated MolDeBERTa |
| MolDeBERTa (`SaeedLab/MolDeBERTa-base-123M-mtr`) | — | **gated + CC BY-NC-ND 4.0** | non-commercial, no redistribution, needs HF auth |
| MIST (`coleygroup/MIST`) | MIT | MIT (Zenodo 23303289) | FRIGID uses its encoders |

`FINDING.md`'s "DreaMS MIT/CC BY, MolDeBERTa gated" is **half-right**: it is gated, but it is also **CC BY-NC-ND (non-commercial, no redistribution)**. Because the competition forbids internet at scoring time and requires attaching datasets, a gated no-redistribution checkpoint is a genuine eligibility/reproducibility obstacle — this is a stronger constraint than the finding implies.

### 5.6 MassSpecGym audit (arXiv:2611.28096) — **identity clarified, content supports the idea**

The ID resolves, but to **"Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5"** — an *audit* paper (J. Xue, Y. Wu, Q. Zhang, Zhejiang Univ., 2026-11-17), **not** the original MassSpecGym benchmark. It substantiates the finding's "mass-feasibility + peak-coverage reranking is lower-risk":

- Mass-feasibility: peak↔fragment "feasible" edges at **≤20 ppm** (with adduct/hydrogen offsets); a LightGBM LambdaRank tree over 36 features (10 score + 26 feasibility).
- Peak-coverage: candidate-relative coverage score `c_j = Σ_p w_p [u_jp − median_k u_kp]₊`, blended as an anchor score.
- Numbers: **31.05% R@1 / 58.66% R@5 / 72.62% R@20 / 43.79% MRR**; feasibility features add **+2.52 R@1** over a score-only tree; coverage **+0.88 R@1**; and "learned peak–fragment similarity did **not** improve on constant coverage."

This is a *lower-risk, CPU-friendly* (tree-based) intervention than FRIGID — consistent with `FINDING.md` claim 3, once the citation is labeled correctly as the audit paper.

---

## 6. Where the real headroom is (analysis, clearly marked)

I could not run the pipeline locally (no GPU; the notebook is offline-Kaggle-only), so this section is **inference from the code structure + the audit paper + the finding's own measurement model**, not measured on this box.

- **Rank-1 is already near-saturated by construction.** The e160 cell's *fusion* step locks rank 1 (`FUSE_KEEP1=True`, fuses only ranks 2–25), but its earlier Spectral formula-consensus step re-locks rank 1 only if the new leader was ranked outside the top-3 — i.e. it *can* move rank 1. The library overlay and mass-prior protect rank 1 by default. The late stages that deliberately touch rank 1 are the agree merge (cell 34), the STRAT revert (cell 38), and the rank-1 swap (cell 39) — the latter only on ≤15 ICE-blind lists under 4-way neural agreement. Its ceiling is small: 15 × (1/132 ≈ 0.0076) ≈ **+0.11 MRR absolute ceiling**, and the observed 0.527→0.531 (+0.004) ≈ **0.5 rank-1 corrections** on the public slice — i.e., the swap is a high-precision, low-volume lever.

- **The bulk of the 0.531 comes from upstream candidate generation + neural fusion + library overlay**, not the late swaps. This is consistent with the notebook's own layer audit (cell 25), which — importantly — **only reports the 12 visible smoke molecules in commit mode** and says the hidden rerun "is not shown to anyone." So *per-stage attribution on the hidden test is not observable* from the public artifact; `FINDING.md`'s "which stage drives 0.531" is a question the notebook cannot answer externally.

- **Class structure (from `README.md` and the code's `member_keys`/`library_max` gating):**
  - **Class 1** (public-library match): solved by retrieval; high `library_max` → protected. Little headroom.
  - **Class 2** (known structure, no public spectra): solved by formula/neutral-mass DB retrieval (PubChem popularity, COCONUT/LOTUS, NP flags, v8 mass prior). Headroom in **rank 2–25 reordering** of an answer already in the list.
  - **Class 3** (novel): de novo + analog channel + VT virtual-NP tier. If the answer is **absent** from the top-25, *no reranker can fix it* — headroom is in **candidate generation/coverage**, not ranking.

- **Cheaper, higher-EV than FRIGID (ranked):**
  1. **Mass-feasibility + peak-coverage reranker** (MassSpecGym audit) on ranks 2–25 — tree-based, CPU-feasible, no 2.6 GB checkpoint, +2.52/+0.88 R@1 evidence on MassSpecGym. Fits the offline 9 h budget far better than FRIGID.
  2. **Rank fusion / ensemble** of 0.531 with 0.527/0.524 variants + a small `C2_ARM`/`C2_CAP`/`C2_LIB_GUARD` sweep (already in `AUTORESEARCH.md` idea #4).
  3. **Class-3 candidate-coverage expansion** (analog/edit-mass/2-step transforms) — highest ceiling, hardest to do safely.
  FRIGID/GEMS sit last: heavy GPU inference, unresolved checkpoint licensing, and (for GEMS) no released code.

---

## 7. Reproduction risks (notebook)

1. **Offline + GPU-only.** The notebook is written for Kaggle (T4×2, internet off). It cannot be reproduced locally on the 8-CPU/23 GB/no-GPU box; verification requires a Kaggle commit.
2. **Obfuscated upstream.** V66AG cells are base85+lzma blobs with SHA-256 pins. Lossless and integrity-checked, but not diffable/auditable at a glance.
3. **~25 external dataset/model dependencies.** Any gated/removed dataset silently breaks a stage (e.g. the V10/V9/CP/V11 scorers, ICEBERG/GLACIER packages). A rerun is not self-contained.
4. **Time-guard sensitivity.** Many stages have `*_SESSION_S ≈ 8.6–8.8 h` guards that silently *skip* a stage when the session is late. A slightly slower run changes the submission (graceful, but score-sensitive and non-deterministic across queue placement).
5. **No hidden-test stage attribution.** Only 12 visible molecules are audited in commit mode; the scored run's per-stage effect is unobservable.

---

## 8. Disagreements and gaps

- **Researcher vs verifier:** the researcher reported GEMS has "no release statement"; the verifier **refuted** that by locating the exact "Upon publication, we will publicly release our code…" sentence. The verifier is correct (checked against the arXiv HTML). Net: `FINDING.md`'s GEMS claim stands.
- **Gap 1:** the exact wording of the host's answer *inside* discussion 746430 is JS-rendered and could not be read directly — it is reconstructed from a participant's quote + host statements in adjacent threads. Treat the ruling wording as high-confidence but second-hand.
- **Gap 2:** the `tamerlanomralinov` ablation (the quantitative basis for "FRIGID marginal effect ≈ null") is a 404; that part of claim 2 is **unsupported** until a replacement source is found.
- **Gap 3:** riochiang's "FRIGID arm 0 hits / 0 promoted" is unverified (notebook outputs not retrievable).

---

## 9. Open questions

1. Which license *actually* governs the current FRIGID checkpoints (Apache-2.0 re-license vs original CC BY-NC)? → blocked on maintainers answering `FRIGID#10`.
2. Does the full FRIGID+ICEBERG stack fit T4×2 / 9 h / offline? → needs a Kaggle smoke commit; authors give only 6000-Ada numbers.
3. Does the rank-1 swap's 4-way-agreement gate have positive *net* precision on the hidden set (correct swaps − harmful swaps)? → unobservable from the public notebook; measure on the recovered-visible-labels / NP panel before another submission.
4. Is there an alternative FRIGID ablation that is actually retrievable (to replace the 404'd `tamerlanomralinov` asset)?
5. What is the top-LB 0.575 using? (Likely relevant to headroom, but not accessible without login.)

---

## 10. Next steps

- **Before any FRIGID work:** get a yes/no on the checkpoint license from the host via a discussion post (citing `FRIGID#10` + the two Zenodo records), and smoke-test FRIGID's *actual* T4 runtime/VRAM on Kaggle. Do not assume eligibility from "CC BY-NC is allowed" — that premise is now wrong/ambiguous.
- **Highest-EV cheap move:** implement the mass-feasibility (≤20 ppm) + peak-coverage reranker on ranks 2–25, preserving rank 1 (the audit paper shows the rank-1 lock is safe and the gains are real).
- **Local validation protocol:** score any new stage on `outputs/test_recovered_labels.parquet` (400 visible molecules) for pipeline mechanics, and a natural-product holdout (GNPS/RIKEN/MassBank/COCONUT rows) for distribution relevance — per `BASELINE.md`'s own caveat that the visible test is entirely `enveda-180` (drug-like), not NP-like.
- **Submit by 2026-12-13** to clear the ~7 h queue before the 2026-12-14 deadline.

---

## Sources

**Paper / repository sources (cited inline above):**

- FRIGID repo — https://github.com/coleygroup/FRIGID
- FRIGID updated checkpoints (Zenodo, Apache-2.0) — https://zenodo.org/records/23543494
- FRIGID original checkpoints (Zenodo, CC BY-NC 4.0) — https://zenodo.org/records/19685145
- FRIGID license-ambiguity issue #10 (open) — https://github.com/coleygroup/FRIGID/issues/10
- Kaggle discussion 746430 — https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/746430
- riochiang FRIGID notebook — https://www.kaggle.com/code/riochiang/casmi26-silver-0492-frigid
- GEMS paper — https://arxiv.org/abs/2610.23617
- MSAlign repo — https://github.com/KrzakalaPaul/MSAlign-NeurIPS2026 ; paper — https://arxiv.org/abs/2605.19752 ; weights (CC BY 4.0) — https://zenodo.org/records/23372807
- DreaMS repo — https://github.com/pluskal-lab/DreaMS ; weights (CC BY 4.0) — https://zenodo.org/records/10997887 ; GeMS data — https://huggingface.co/datasets/roman-bushuiev/GeMS
- MolDeBERTa (gated, CC BY-NC-ND) — https://huggingface.co/SaeedLab/MolDeBERTa-base-123M-mtr
- MIST repo — https://github.com/coleygroup/MIST ; checkpoints (MIT) — https://zenodo.org/records/23303289
- MassSpecGym audit paper — https://arxiv.org/abs/2611.28096

**Local artifacts audited:**

- `notebooks/casmi26-lb-0-531-neural-rank-1-swap.ipynb` (expanded to `notes/audit_work/full_531.py`, `e160_decoded.py`)
- `notebooks/casmi26-0-517-from-peaks-to-structures.ipynb` (expanded to `notes/audit_work/full_517.py`)
- `scripts/recover_test_labels.py`, `outputs/test_recovered_labels.parquet`, `data/sample_submission.csv`, `data/test.parquet`, `README.md`, `BASELINE.md`, `AUTORESEARCH.md`
