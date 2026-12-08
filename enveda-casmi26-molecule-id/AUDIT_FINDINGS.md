The audit is complete. Two artifacts are on disk:

- **Plan:** `outputs/.plans/casmi26-rank1-swap-frigid.md`
- **Audit:** `outputs/casmi26-rank1-swap-frigid-audit.md`

## What I did

1. **Code audit (primary source):** decompressed the notebook's obfuscated upstream (base64+zlib and base85+lzma, SHA-256-pinned) and read every "ours" cell plus the e160 6-paradigm fusion cell.
2. **Evidence gathering** via a `researcher` subagent (licenses, checkpoints, runtimes, Kaggle discussion 746430, arXiv identities).
3. **Independent verification** via a `verifier` subagent (re-checked the 8 highest-stakes claims against Zenodo/GitHub/arXiv/HF APIs) — which caught a researcher error I corrected.

## Headline findings

- **The 0.531 notebook is clean and conservative.** No leakage, no hard-coding, no test-label reads; the candidate priors (`library_max`, PubChem/LOTUS/NP) are legitimate public signals. Cell 39's code *does* match its own comment, and its knobs match `FINDING.md` exactly (`C2_ARM='a'`, `C2_CAP=15`, `C2_LIB_GUARD=0.825`, `C2_START_MAX_H=8.80`).
- **But the markdown is stale/inconsistent:** the banner says "LB 0.526" (the file is 0.531), and cell 36 self-labels `e160/6P` while its body is `e143/5P`.
- **The FRIGID claim is the weakest part of `FINDING.md`:** checkpoints were re-licensed CC BY-NC → Apache-2.0 with an **open, unanswered** ambiguity (`FRIGID#10`); the host gave a *general reproducibility rule*, **not** a FRIGID-specific exception; the only stated runtime is 6.58 s/spectrum on a **6000 Ada** GPU (no T4 statement).
- **One piece of "mixed evidence" is a dead link:** `tamerlanomralinov/casmi26-experiment-production-assets` → 404, so the "ΔMRR −0.0088 / not statistically established" ablation is **unverifiable**.
- **GEMS "upon publication" is verified** (the paper explicitly says it); **MSAlign/DreaMS are MIT + CC BY 4.0** but both depend on **gated, non-commercial (CC BY-NC-ND) MolDeBERTa** — an eligibility risk the finding understates.
- **Headroom is in rank 2–25 reordering + class-3 candidate coverage, not rank 1** — and the cheapest high-EV move is the MassSpecGym-audit mass-feasibility + peak-coverage reranker (arXiv:2611.28096, +2.52 R@1 for feasibility features), not FRIGID.

The artifact ends with a `Sources` section (paper + repo URLs) plus the local files audited.
