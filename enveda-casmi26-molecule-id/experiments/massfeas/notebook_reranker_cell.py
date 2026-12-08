"""Self-contained CASMI26 notebook cell: mass-feasibility + peak-coverage reranker.

Paste this cell after the C2 rank-1 swap cell (cell 39) and before the final
proof cell (cell 40). It only needs RDKit, numpy and pandas, all present in the
Kaggle image. Any failure leaves submission.csv untouched.

Design:
- hybrid adducts: score [M+H]/[M+Na]/[M+K]/[M+NH4] when present; use
  negative/water-loss/formate/chloride spectra only when no positive one exists
  (validated on the NP holdout: 0.638 R@1 over 298/300 molecules).
- E180X guard: if E180X is enabled, only the non-flagged (non enveda-180 /
  non-other-synthetic) prefix is reordered. The synthetic tail keeps its
  E180X sink order. If the tier sets cannot be rebuilt, do nothing.
- ranks 2..prefix_end are blended with coverage; rank 1 is preserved unless the
  optional gate fires.

Tunables:
- SAFE_W: coverage weight in the ranks-2..N blend (0 = keep the pipeline order)
- GATE_ON / GATE_MARGIN / GATE_LEADER_MAX / LIB_GUARD: optional rank-1 gate
- BUDGET_S: wall-clock budget; remaining molecules keep their lists
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdmolops

# ── tunables (set from the local NP holdout before submitting) ───────────────
SAFE_W = 0.35          # coverage blend weight for ranks 2..N; 0 disables
GATE_ON = False        # rank-1 gate; enable only if independently validated
GATE_MARGIN = 0.02     # challenger coverage - leader coverage must exceed this
GATE_LEADER_MAX = 0.45  # only challenge a leader with coverage below this
LIB_GUARD = 0.825      # skip the gate for library-matched leaders
BUDGET_S = 1500.0      # stop starting new molecules after this many seconds

PPM_TOL = 20e-6
MAX_PROPOSALS = 64
H_SHIFTS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
TAU_C = 0.1
KAPPA = TAU_C * np.log(1.0 + np.exp(1.0 / TAU_C))
M_H = 1.00782503207
M_E = 0.000548579909065
M_NA = 22.9897692809
M_K = 38.96370668
M_NH4 = 18.034374
M_H2O = 18.010564684
M_CH2O2 = 46.005479
M_CL = 34.96885268
ADDUCT_OFFSET = {
    "[M+H]+": M_H - M_E,
    "[M+Na]+": M_NA - M_E,
    "[M+K]+": M_K - M_E,
    "[M+NH4]+": M_NH4,
    "[M-H]-": -(M_H - M_E),
    "[M+CH2O2-H]-": -(M_H - M_E),
    "[M+Cl]-": -(M_H - M_E),
    "[M-H2O+H]+": M_H - M_E,
    "[M-2H2O+H]+": M_H - M_E,
}
ADDUCT_NLOSS = {
    "[M+H]+": 0.0,
    "[M+Na]+": 0.0,
    "[M+K]+": 0.0,
    "[M+NH4]+": 0.0,
    "[M-H]-": 0.0,
    "[M+CH2O2-H]-": M_CH2O2,
    "[M+Cl]-": M_CL,
    "[M-H2O+H]+": -M_H2O,
    "[M-2H2O+H]+": -2.0 * M_H2O,
}
ADDUCT_EXTRA_FRAGS = {
    "[M-H2O+H]+": (-M_H2O,),
    "[M-2H2O+H]+": (-M_H2O, -2.0 * M_H2O),
}
POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+"}
ATOM_MASSES = {
    "H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.9949146196,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
    "Si": 27.9769265325, "B": 11.0093054,
}


def exact_mass(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return float(Descriptors.ExactMolWt(mol)) if mol is not None else float("nan")


def atom_subset_mass(mol, idxs):
    total = 0.0
    for i in idxs:
        atom = mol.GetAtomWithIdx(int(i))
        total += ATOM_MASSES.get(atom.GetSymbol(), atom.GetMass()) + atom.GetTotalNumHs() * M_H
    return total


def fragment_proposals(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.array([], dtype=np.float64)
    try:
        Chem.Kekulize(mol)
    except Exception:
        pass
    masses = set()

    def add_cut(bond_idxs):
        try:
            cut = Chem.FragmentOnBonds(mol, list(bond_idxs), addDummies=False)
            for frag_idx in rdmolops.GetMolFrags(cut, asMols=False):
                masses.add(atom_subset_mass(mol, frag_idx))
        except Exception:
            pass

    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        add_cut([bond.GetIdx()])
    for ring in mol.GetRingInfo().BondRings():
        singles = [bi for bi in ring if mol.GetBondWithIdx(bi).GetBondType() == Chem.BondType.SINGLE]
        for i in range(len(singles)):
            for j in range(i + 1, len(singles)):
                add_cut([singles[i], singles[j]])
    arr = np.array(sorted(masses), dtype=np.float64)
    return arr[:MAX_PROPOSALS] if arr.size > MAX_PROPOSALS else arr


def feasibility_mask(frags, neutral_mass, precursor_mz, peaks, adduct):
    if adduct not in ADDUCT_OFFSET or frags.size == 0 or len(peaks) == 0:
        return np.zeros(len(peaks), dtype=bool)
    delta = ADDUCT_OFFSET[adduct]
    nloss_offset = ADDUCT_NLOSS.get(adduct, 0.0)
    peaks = np.asarray(peaks, dtype=np.float64)
    blocks = [frags[:, None] + delta]
    for extra in ADDUCT_EXTRA_FRAGS.get(adduct, ()):
        shifted = frags + extra
        shifted = shifted[shifted > 0.0]
        if shifted.size:
            blocks.append(shifted[:, None] + delta)
    direct = (np.concatenate(blocks, axis=0)[:, None] + H_SHIFTS[None, :] * M_H).ravel()
    d = np.abs(peaks[:, None] - direct[None, :]) / np.maximum(np.abs(direct[None, :]), 1e-12)
    direct_ok = (d < PPM_TOL).any(axis=1)
    nloss = ((neutral_mass - frags)[:, None] + nloss_offset + H_SHIFTS[None, :] * M_H).ravel()
    nl = np.abs((precursor_mz - peaks)[:, None] - nloss[None, :]) / np.maximum(np.abs(nloss[None, :]), 1e-12)
    return direct_ok | (nl < PPM_TOL).any(axis=1)


def top_peaks(mzs, ints, n=100):
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    if len(mzs) > n:
        order = np.argsort(-ints)[:n]
        mzs, ints = mzs[order], ints[order]
    return mzs, ints


def candidate_coverages(cands, masses, specs, cache):
    frags = []
    for smi in cands:
        if smi not in cache:
            cache[smi] = fragment_proposals(smi)
        frags.append(cache[smi])
    scores = np.zeros(len(cands), dtype=np.float64)
    for mzs, ints, pmz, adduct in specs:
        mzs, ints = top_peaks(mzs, ints)
        w = np.sqrt(np.maximum(ints, 0.0))
        den = max(w.sum(), 1e-8)
        U = np.zeros((len(cands), len(mzs)), dtype=np.float64)
        for j, (fr, mass) in enumerate(zip(frags, masses)):
            if fr.size:
                U[j] = KAPPA * feasibility_mask(fr, mass, pmz, mzs, adduct).astype(np.float64)
        med = np.median(U, axis=0)
        for j in range(len(cands)):
            scores[j] += (w * np.maximum(U[j] - med, 0.0)).sum() / den
    if specs:
        scores /= len(specs)
    return scores


def choose_specs(rows):
    """Hybrid: positive adducts when present, else negative/water-loss adducts."""
    specs = []
    for row in rows:
        adduct = str(row.adduct)
        if adduct in ADDUCT_OFFSET:
            specs.append((
                np.asarray(row.ms2_mzs, dtype=np.float64),
                np.asarray(row.ms2_normalized_intensities, dtype=np.float64),
                float(row.precursor_mz),
                adduct,
            ))
    pos = [s for s in specs if s[3] in POS_ADDUCTS]
    return pos if pos else [s for s in specs if s[3] not in POS_ADDUCTS]


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def safe_order(cov, w):
    n = len(cov)
    if n <= 1 or w <= 0:
        return list(range(n))
    prior = 1.0 / np.arange(2, n + 1, dtype=np.float64)
    score = prior + w * zscore(cov[1:])
    return [0] + [1 + int(i) for i in np.argsort(-score, kind="stable")]


def tier_setup(comp):
    """One-time E180X tier set + keyer. Returns (tier_or_None, keyer_or_None, status)."""
    if not globals().get("ENABLE_E180X", False):
        return None, None, "e180x_disabled"
    ex_sets = globals().get("ex_sets")
    ex_keyer = globals().get("ex_keyer")
    if not callable(ex_sets) or not callable(ex_keyer):
        return None, None, "e180x_functions_unavailable"
    inp = globals().get("INPUT", "/kaggle/input")
    tier_a, tier_b, _ = ex_sets(Path(comp) / "train.parquet", str(inp))
    return set(tier_a) | set(tier_b), ex_keyer(), "ok"


def apply(work=None, comp=None, log=print):
    work = Path(work or globals().get("ROOT", "/kaggle/working"))
    comp = Path(comp or globals().get("COMP", "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra"))
    sub_path = work / "submission.csv"
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    if list(sub.columns) != ["molecule_id", "smiles"] or not sub["molecule_id"].is_unique:
        raise RuntimeError("unexpected submission format")
    ids = sub["molecule_id"].astype(str).tolist()
    lists = [[s for s in x.split(";") if s] for x in sub["smiles"]]

    te = pd.read_parquet(comp / "test.parquet")
    te["molecule_id"] = te["molecule_id"].astype(str)
    by_mol = {m: g for m, g in te.groupby("molecule_id", sort=False)}

    libmax, c2_changed = {}, set()
    ev_path = work / "frozen_candidate_evidence.parquet"
    if ev_path.is_file():
        try:
            ev = pd.read_parquet(ev_path, columns=["molecule_id", "library_max"])
            libmax = ev.groupby(ev["molecule_id"].astype(str))["library_max"].max().to_dict()
        except Exception:
            pass
    pre_c2_path = work / "submission_pre_c2probe.csv"
    if pre_c2_path.is_file():
        try:
            pre = pd.read_csv(pre_c2_path, dtype=str, keep_default_na=False)
            pre_map = dict(zip(pre["molecule_id"].astype(str), pre["smiles"]))
            c2_changed = {
                m for m, x in zip(ids, lists)
                if pre_map.get(m) and [s for s in pre_map[m].split(";") if s][:1] != x[:1]
            }
        except Exception:
            pass

    t0 = time.time()
    cache = {}
    tier, keyer, tier_status = tier_setup(comp)
    audit = {"safe_w": SAFE_W, "gate_on": GATE_ON, "gate_margin": GATE_MARGIN,
             "gate_leader_max": GATE_LEADER_MAX, "lib_guard": LIB_GUARD,
             "molecules": len(ids), "budget_s": BUDGET_S, "tier_status": tier_status}
    out = [None] * len(ids)
    stats = {"processed": 0, "changed": 0, "rank1_changed": 0, "gate_fired": 0,
             "gate_skipped_lib": 0, "gate_skipped_c2": 0, "errors": 0,
             "skipped_no_specs": 0, "skipped_tier": 0, "skipped_budget": 0}
    for i, (mid, cands) in enumerate(zip(ids, lists)):
        if len(cands) < 2:
            out[i] = ";".join(cands)
            continue
        g = by_mol.get(mid)
        if g is None or len(g) == 0:
            stats["skipped_no_specs"] += 1
            out[i] = ";".join(cands)
            continue
        if time.time() - t0 > BUDGET_S:
            stats["skipped_budget"] = len(ids) - i
            out[i:] = [";".join(c) for c in lists[i:]]
            break
        try:
            if tier is None and tier_status != "e180x_disabled":
                stats["skipped_tier"] += 1
                out[i] = ";".join(cands)
                continue
            flags = [bool(keyer(s) in tier) for s in cands] if tier is not None else [False] * len(cands)
            # E180X puts every unflagged candidate first; only touch that prefix.
            n_prefix = 0
            while n_prefix < len(cands) and not flags[n_prefix]:
                n_prefix += 1
            if n_prefix < 3:
                stats["skipped_tier"] += 1
                out[i] = ";".join(cands)
                continue
            specs = choose_specs(list(g.itertuples(index=False)))
            if not specs:
                stats["skipped_no_specs"] += 1
                out[i] = ";".join(cands)
                continue
            masses = [exact_mass(s) for s in cands]
            cov = candidate_coverages(cands, masses, specs, cache)
            cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
            stats["processed"] += 1

            prefix = list(range(n_prefix))
            order = prefix[:1] + [prefix[j] for j in safe_order(cov[prefix], SAFE_W)[1:]]
            gate_fired = False
            if GATE_ON and n_prefix > 2:
                chal = 1 + int(np.argmax(cov[1:n_prefix]))
                margin = float(cov[chal] - cov[0])
                if libmax.get(mid, 0.0) >= LIB_GUARD:
                    stats["gate_skipped_lib"] += 1
                elif mid in c2_changed:
                    stats["gate_skipped_c2"] += 1
                elif margin > GATE_MARGIN and float(cov[0]) < GATE_LEADER_MAX:
                    rest = [j for j in order if j not in (chal, 0)]
                    order = [chal, 0] + rest
                    gate_fired = True
                    stats["gate_fired"] += 1
            order = order + list(range(n_prefix, len(cands)))
            new = [cands[j] for j in order]
            out[i] = ";".join(new)
            stats["changed"] += int(new != cands)
            stats["rank1_changed"] += int(new[0] != cands[0])
            audit.setdefault("rows", []).append(
                {"molecule_id": mid, "n": len(cands), "n_prefix": n_prefix,
                 "gate": gate_fired, "tier_status": tier_status,
                 "cov_leader": round(float(cov[0]), 6),
                 "cov_challenger": round(float(np.max(cov[1:n_prefix])), 6)}
            )
        except Exception:
            stats["errors"] += 1
            out[i] = ";".join(cands)

    res = pd.DataFrame({"molecule_id": ids, "smiles": out})
    if len(res) != len(sub) or res["molecule_id"].tolist() != ids:
        raise RuntimeError("reranker changed row identity")
    for old, new in zip(lists, out):
        if sorted(old) != sorted([s for s in new.split(";") if s]):
            raise RuntimeError("reranker changed candidate membership")
    audit.update(stats)
    audit["seconds"] = round(time.time() - t0, 1)
    sub.to_csv(work / "submission_pre_coverage.csv", index=False)
    tmp = work / "submission.csv.coverage_tmp"
    res.to_csv(tmp, index=False)
    os.replace(tmp, sub_path)
    (work / "coverage_reranker_audit.json").write_text(json.dumps(audit, indent=1, default=str))
    log("[coverage] " + json.dumps({k: v for k, v in audit.items() if k != "rows"}, default=str))
    return audit


if __name__ == "__main__":
    try:
        apply()
    except Exception:
        traceback.print_exc()
