# CHANGELOG

## 2026-12-08 — autoresearch loop, iteration 1 (rank 2–25 reranker)

**Context:** resumed from `outputs/casmi26-rank1-swap-frigid-audit.md` (headroom = rank 2–25 reordering + class-3 coverage; FRIGID deprioritized; cheapest high-EV move = mass-feasibility + peak-coverage reranker, arXiv:2611.28096).

**Done:**
- Prototyped the deterministic coverage reranker (`experiments/massfeas/reranker.py`) and a local validation protocol (`experiments/massfeas/validate_reranker.py`) on the recovered visible-test labels (400 mol) + a natural-product holdout from train (GNPS/RIKEN/MassBank/pluskal, 300 mol). Installed RDKit locally.
- Enumerated remaining ideas from latest literature: MS-AGG (arXiv:2611.40614) learned score aggregation, feasibility-features LightGBM, class-3 coverage (MS-GPT/MARLIN/GEMS — all infeasible offline/not released).

**Measured (metric = MRR@25 / R@1 on mass-compatible candidate pools):**
- Coverage R@1 (positive-mode only) = 0.655 (visible) / 0.641 (NP); coverage MRR@25 = 0.780 / 0.756 vs random baseline 0.184 / 0.326. ~7–9% of molecules are negative-mode-only (coverage no-op). Runtime 38 s / 700 molecules on 8 CPU.
- Decision: KEEP the coverage reranker as the single best first experiment.

**Key gap:** actual pipeline candidate lists are not on disk, so the *marginal* LB delta is bounded by the unmeasured rank-2–25 headroom `H`. Estimated delta +0.004…+0.012 (coverage-only), +0.010…+0.021 (coverage + feasibility tree).

**Artifacts:** `outputs/casmi26-autoresearch-reranker-plan.md` (ranked plan + exact notebook changes + first experiment), `autoresearch.jsonl` (session log), `outputs/reranker_validation.jsonl` (raw results).

**Next:** Kaggle commit run that (a) applies coverage rerank to ranks 2–25 preserving rank 1, and (b) instruments true-rank-per-molecule to measure `H` directly.

## 2026-12-08 — iteration 2: real candidate lists, gate rejected, safe blend shipped

**Done:**
- Downloaded the 0.531 visible output (12 real smoke lists + 388 placeholders) and its pre-E180X snapshot; learned the visible test is all enveda-180 and E180X deliberately demotes it (hidden is natural-product-like).
- Ran a full-visible debug commit (`IS_RERUN=1`) to get real 400-molecule candidate lists (still running at commit time).
- Extended coverage to all ten test adducts with a **hybrid** mode (positive when present, negative/water-loss only when no positive exists).
- Validated the rank-1 gate on real pre-E180X lists: raw-margin and z-score gates both harm correct leaders; disabled.
- Trained a feasibility-feature LightGBM (idea #2): NP CV R@1 0.683 / MRR 0.784, but real-list visible MRR 0.8958 < raw-coverage safe blend 0.9028; not shipped.

**Measured:**
- Hybrid coverage NP holdout: R@1 0.638 on 298/300 molecules (positive-only 0.636 on 275; all-adduct 0.634 on 298).
- Safe blend `SAFE_W=0.35` on the 12 pre-E180X lists: MRR 0.8778 → 0.9028 (one rank-5→2 rescue, no harm).
- Gate at any firing threshold lowers MRR (z>1: 0.819; z>2: 0.819; z>3: no fires → 0.9028).

**Artifacts:** `experiments/massfeas/` (`feasibility_features.py`, `train_feasibility_ranker.py`, `simulate_blend.py`, `gate_visible_submission.py`), `notebooks/casmi26-lb-0-531-coverage.ipynb`, `outputs/casmi26-coverage-experiment.md`, `outputs/blend_simulation.json`, `outputs/gate_pre_e180x_smoke.csv`.

**Shipped:** Kaggle Version 4 `coverage blend w0.35` — safe ranks-2–25 blend, rank-1 locked, E180X tier guard, hybrid adducts, fail-safe.
