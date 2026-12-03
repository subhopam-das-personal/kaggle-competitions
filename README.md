# Kaggle Competitions Repository

Competition entries, notebooks, and supporting code.

## Competitions

### Enveda CASMI 2026 — Molecule ID From Mass Spectra
- **Status:** Active — baseline submitted 2026-12-03
- **Deadline:** 2026-12-14 23:59 UTC
- **Metric:** MRR@25 (ranked SMILES per molecule)
- **Folder:** [`enveda-casmi26-molecule-id/`](enveda-casmi26-molecule-id/)
- **Branch:** `ao/casmi26/root`

### NFL Big Data Bowl 2027
- **Status:** Submitted 2026-12-03 to the Open Track; human-judged after the 2027-01-06 deadline
- **Entry:** writeup + public notebook
- **Branch:** `ao/nfl-kaggle/root` (pushed; see that branch for `nfl-big-data-bowl-2027/`)

### NVIDIA Nemotron Model Reasoning Challenge
- **Status:** Closed 2026-06-15 (research brief produced; no competition score recorded)
- **Folder:** [`nvidia-nemotron-reasoning/`](nvidia-nemotron-reasoning/)

## Repository Structure

```
.
├── enveda-casmi26-molecule-id/   # CASMI 2026: data, scripts, notebooks, benchmark
├── nvidia-nemotron-reasoning/    # Nemotron research brief, oracles, eval harness
└── README.md
```

## Notes

- Competition data and submission files are gitignored; each competition's README documents how to fetch them.
- Code borrowed from public Kaggle notebooks is attributed in the relevant competition README/notebook.

## License

MIT License - feel free to use this code for your own competitions.
