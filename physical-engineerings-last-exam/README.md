# Google — Agent Harness on Physical-Engineering's Last Exam (PLE)

Build an open-source agent harness that solves long-horizon structural, civil,
electrical, and mechanical engineering tasks, paired with a Google-sponsored
model.

| Field | Value |
|---|---|
| Competition | [physical-engineerings-last-exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam) |
| Host | Google |
| Deadline | **2027-01-05 23:59 UTC** |
| Prize | **$400,000** (1st $250k, 2nd $100k, 3rd $50k) |
| Stage 1 | Kaggle writeup (≤2,000 words) + GitHub repo + dev-set `artifacts/`; **top 100 advance** |
| Stage 2 | 56 hidden tasks × 3 runs; mean score + cost Pareto; minimum mean 0.138 |
| Benchmark | 85 tasks: Structural 10, Civil 18, Electrical 27, Mechanical 30; 29 public dev |
| Grading | Automated checks + LLM judge (Claude Opus 5.5) in Stage 2 |

## Approach

The entry is a **constraint-first planner/worker/verifier harness**:

1. The planner enumerates every deliverable path/format and every hard constraint.
2. The harness writes a checklist, seeds text deliverables early, and gives the
   worker `bash`, file I/O, a harness-side `local_python` with engineering
   libraries, and the task's MCP tools.
3. A programmatic audit checks every deliverable, then a read-only verifier
   recomputes the key numbers and checks hard constraints; gaps go back to the
   worker for up to two fix rounds.

This targets the PLE paper's largest failure modes: 23.2% zero-score runs, a
25.3% no-gradable-deliverable share, and a 91%→41.3% hard-constraint compliance
gap. See [`harness/README.md`](harness/README.md) and
[`harness/docs/DESIGN.md`](harness/docs/DESIGN.md).

## Layout

```
physical-engineerings-last-exam/
├── kit/                  # google-research/ple clone (reference; not part of the entry)
├── submission-template/  # official starter template (reference)
└── harness/              # our entry: serve.py, constraints.py, local_tools.py, mcp_tools.py
    ├── tests/mock_e2e.py # Docker-free end-to-end test (passes)
    └── docs/DESIGN.md
```

## Status and blockers

- ✅ Kit cloned, protocol/docs read, entry scaffolded on the `plan-verify` base.
- ✅ Docker-free end-to-end test passes: planner → checklist → worker →
  `local_python` bridge → audit → verifier → `done`.
- ⛔ Dev-set runs and `kit check` need **Docker** (not installed; sudo required).
- ⛔ The dev tasks are a **gated Hugging Face dataset**; need terms acceptance +
  `HF_TOKEN`.
- ⛔ Local dev needs a model endpoint/judge key (personal API key or the Vertex
  model proxy). The evaluator supplies keys only in Stage 2.
- The final submission also needs a **dedicated GitHub repository** for the
  entry (repo root with `submission.yaml`, `serve.py`, `harness.py`, `LICENSE`,
  `artifacts/`).

## Attribution

`harness/taskbridge.py` and the original plan-verify loop are Google LLC's
Apache-2.0 code from [`google-research/ple`](https://github.com/google-research/ple).
The harness additions are ours, under Apache-2.0.
