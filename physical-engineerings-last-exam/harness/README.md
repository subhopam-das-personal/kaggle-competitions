# PLE constraint-verifier harness

Entry for **Google – Agent Harness on Physical-Engineering's Last Exam (PLE)**.

Built on Google's Apache-2.0 [`plan-verify`](../../kit/sample_submissions/plan-verify/)
sample; the planner/worker/verifier loop, protocol bridge, retry/backoff, and
time budgeting come from that sample. This entry adds the pieces the PLE paper
identifies as the real bottlenecks: **hard-constraint compliance, a gradable
deliverable at all times, engineering tooling, and task MCP support**.

## Loop

```
task ──▶ planner (read-only)
          │  enumerates deliverables, formats, hard constraints, verification
          ▼
        checklist writer ──▶ /app/.agent/CHECKLIST.md + checklist.json
          │                  seeds text deliverables so one is always gradable
          ▼
        worker ── bash / read_file / write_file
                 local_python  (harness-side pandas, openpyxl, docx, pptx,
                                PyMuPDF, ezdxf, ifcopenshell, pint, sympy, shapely)
                 mcp_find / mcp_call  (task document/spreadsheet/email/CAD servers)
          │
          ▼
        programmatic audit (existence, size, format, text non-empty)
          │
          ▼
        verifier (read-only) ── recomputes numbers, checks every hard constraint
          │  PASS? ──▶ done + final_message (summary + audit)
          └─ gaps ──▶ worker fix rounds (≤2) ──▶ re-audit
```

## Why this design

The PLE paper (arXiv:2610.30537) reports that the best configuration reaches
**50.6%** (Claude Opus 5.5 + Claude Code; 27M tokens and 63 min/task), and that:

- **23.2% of runs score 0**; 25.3% of those produce no gradable deliverable and
  4.3% are operational/timeout failures.
- Agents satisfy ~91% of constraints on average but only **41.3% of deliverable
  items satisfy every hard constraint**; the hard gate zeroes the objective.
- Mechanical (40.5%) and structural (46.6%) are the weakest disciplines.
- A task–harness cell's three-run range averages 15.4 points.

The harness therefore optimises for: never ending without a deliverable, passing
every hard constraint, mechanical/structural tooling, and reproducible runs.

## Files

| File | Purpose |
|---|---|
| `serve.py` | Planner/worker/verifier loop, tools, time budget, retries |
| `constraints.py` | Extract deliverable paths; write checklist; seed text deliverables; audit |
| `local_tools.py` | `local_python`: bridge task files into a harness-side Python sandbox |
| `mcp_tools.py` | `mcp_find` / `mcp_call` over task Streamable-HTTP MCP servers |
| `taskbridge.py` | Google's serve-protocol implementation (Apache-2.0) |
| `submission.yaml` | `google-cloud/claude-opus-5-5`, build and serve commands |
| `requirements.txt` | Protocol + engineering libraries installed at build time |
| `tests/mock_e2e.py` | Docker-free end-to-end test with a scripted model and evaluator |

## Test without Docker

```bash
cd physical-engineerings-last-exam/harness
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python openai==3.26.1 websockets==15.0.1
.venv/bin/python tests/mock_e2e.py   # expect RESULT: PASS
```

The test runs the real WebSocket harness against a scripted OpenAI-compatible
model and a mock evaluator, including a `local_python` bridge check.

## Dev set (requires Docker, the gated HF dataset, and a model/judge)

```bash
# from the kit root
uv tool install harbor==0.20.0 --with websockets
export HF_TOKEN=<hf read token>          # after accepting the dataset terms
export MODEL_PROXY_URL=http://localhost:4000 MODEL_PROXY_KEY=<proxy key>
uv run python -m kit check ../harness
uv run python eval/run.py ../harness --env-file local.env
```

This machine currently has no Docker daemon, no HF token, and no model proxy
key, so dev-set runs and `kit check`'s build stage cannot run here yet.

## Submission requirements

- One commit containing `submission.yaml`, `serve.py`, `harness.py` (or an
  adapter), an Apache-2.0/MIT `LICENSE`, and the unpacked dev-set `artifacts/`.
- `uv run python -m kit check ../harness` must end with `ready to submit`.
- Writeup ≤2,000 words with architecture, score-vs-cost, and failure-breakdown
  figures; repo URL + 40-character commit SHA under Project Links.

## Attribution

The protocol bridge and the original plan-verify loop are Google LLC's
Apache-2.0 code. See `LICENSE` and the upstream
[`google-research/ple`](https://github.com/google-research/ple) repository.
