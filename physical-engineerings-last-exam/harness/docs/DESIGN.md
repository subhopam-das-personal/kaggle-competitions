# Design notes: from research to ablations

The goal is a measurable dev-set gain over the `plan-verify` baseline, not a
collection of citations. Each row below maps a research idea to a harness
component and to an ablation we can run on the 29 public dev tasks.

| Research | Borrowed idea | Component | Ablation |
|---|---|---|---|
| PLE paper (arXiv:2610.30537) | Hard constraints gate the objective; 23.2% zero runs; model choice dominates | Constraint-first loop, deliverable-first, model = Claude Opus 5.5 | Baseline vs. full harness |
| VeriHarness (arXiv:2610.00972) | Generator + disagreement resolver + consensus challenger; process-level verification beats final-answer judging | Programmatic audit + independent verifier + fix rounds | Verifier on/off |
| ReAct / CodeAct / SWE-agent | Structured agent-computer interface, code as action | Small typed tool set (`bash`, files, `local_python`, MCP) | ACI vs. free-form bash |
| Reflexion / Self-Refine / CoVe | Critique, targeted verification questions, revision | Verifier gaps fed back to the worker | 0 vs. 1 vs. 2 fix rounds |
| Plan-and-Act / Tree of Thoughts | Explicit plan, lookahead, backtracking | Planner writes deliverables + constraints + verification plan | Planner on/off |
| MemGPT / Memex(RL) / Self-Context | Hierarchical memory and context compaction | File-backed checklist/state, context truncation (inherited), sub-conversations per role | Context strategy |
| Voyager | Reusable skill library | `local_python` engineering functions; prompt encourages reusable scripts | Tool availability |
| EngiWorld / BIM-Edit / ifc-bench v2 | Artifact-level verifiers; agents produce plausible but invalid artifacts | Programmatic IFC/DXF/file checks before `done` | Geometry audit on/off |
| SGR-BIM / IFC-Agent | Schema-guided IFC reasoning, tool-augmented BIM | `local_python` with IfcOpenShell/ezdxf; MCP CAD tools | IFC tooling on/off |
| Test-time compute scaling (Snell et al.) | Spend compute where verification is cheap; select by verifier | Fix rounds + verifier, budget-aware | Score-vs-cost curve |

## Metrics we will report

- Mean dev score (29 tasks), by discipline and grading modality.
- Zero-deliverable rate and hard-constraint pass rate (our audit).
- Tokens, wall-clock, and model cost per task; score-vs-cost curve.
- Three-run variance on a fixed subset (stability).

## Risks

- **No Docker locally** → cannot run the dev set or `kit check`; needs a host
  with Docker (rootless/VM) or a cloud VM.
- **Gated HF dataset** → needs terms acceptance + `HF_TOKEN`.
- **Model/judge access** → dev runs need a personal API key or the Vertex proxy;
  Stage 2 supplies the key but not local development.
- **Task-container tooling** → `local_python` runs in the harness container, so
  large binaries must cross the 10 MB `read_file`/`write_file` cap; IFC/CAD
  files are usually small, but check.
- **Cost** → three Stage 2 runs × 56 tasks × Claude Opus is expensive; the
  Pareto frontier rewards cheaper configurations. Benchmark Gemini 4 variants
  and a cascade (cheap extraction, strong reasoning) on the dev set.
