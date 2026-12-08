"""
Mass-feasibility + candidate-relative peak-coverage reranker.

Faithful (CPU) implementation of the Stage-2 evidence described in
arXiv:2611.28096 ("Auditing two-stage MS/MS molecular retrieval on
MassSpecGym v1.5"), adapted to CASMI's per-molecule (multi-spectrum)
setting.

Only the deterministic, transferable parts are implemented here:
  - fragment proposals via bond cuts (1 non-ring single bond, or 2 cuts in
    one ring), capped at 64 per candidate;
  - <=20 ppm mass-feasibility edges ([M+H]+ / [M+Na]+ direct-ion and
    neutral-loss routes, H adjustments in {-2..2});
  - candidate-relative peak-coverage score c_j (Eq. 6 of the paper).

The learned pair reranker / SCCF / DreaMS components are NOT included: they
require the frozen encoders the CASMI pipeline does not use.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdmolops

M_H = 1.00782503207
M_E = 0.000548579909065
M_NA = 22.9897692809
M_K = 38.96370668
M_NH4 = 18.034374
M_H2O = 18.010564684
M_CH2O2 = 46.005479
M_CL = 34.96885268

# Direct-ion offset: observed fragment m/z = neutral fragment + offset (+/- H shifts).
_ADDUCT_OFFSET = {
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

# Neutral-loss offset: precursor - fragment ~= (M - f) + offset (+/- H shifts).
_ADDUCT_NLOSS = {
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

# Extra fragment masses to try in the direct-ion route (water-loss ions).
_ADDUCT_EXTRA_FRAGS = {
    "[M-H2O+H]+": (-M_H2O,),
    "[M-2H2O+H]+": (-M_H2O, -2.0 * M_H2O),
}

ALL_ADDUCTS = tuple(_ADDUCT_OFFSET)


def adduct_params(adduct):
    """(direct offset, neutral-loss offset, extra fragment offsets)."""
    return (
        _ADDUCT_OFFSET[adduct],
        _ADDUCT_NLOSS.get(adduct, 0.0),
        _ADDUCT_EXTRA_FRAGS.get(adduct, ()),
    )

PPM_TOL = 20e-6
MAX_PROPOSALS = 64
H_SHIFTS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

TAU_C = 0.1
KAPPA = TAU_C * np.log(1.0 + np.exp(1.0 / TAU_C))  # ~1.000045

_MASSES = {
    "H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.9949146196,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
    "Si": 27.9769265325, "B": 11.0093054,
}


def exact_mass(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return float("nan")
    return Descriptors.ExactMolWt(mol)


neutral_mass_from_smiles = exact_mass


def _atom_subset_mass(mol: Chem.Mol, idxs) -> float:
    total = 0.0
    for i in idxs:
        a = mol.GetAtomWithIdx(int(i))
        m = _MASSES.get(a.GetSymbol(), a.GetMass())
        total += m + a.GetTotalNumHs() * M_H
    return total


def fragment_proposals(smiles: str) -> np.ndarray:
    """Sorted unique fragment neutral masses for a SMILES (cap 64).

    Proposal family: one non-ring single-bond cut, or two cuts within the same
    ring. Deduplicated by mass, capped at MAX_PROPOSALS (lowest masses kept).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.array([], dtype=np.float64)
    try:
        Chem.Kekulize(mol)
    except Exception:
        pass
    ring_bonds = mol.GetRingInfo().BondRings()

    masses = set()

    def add_cut(bond_idxs):
        try:
            nm = Chem.FragmentOnBonds(mol, list(bond_idxs), addDummies=False)
            for frag_idx in rdmolops.GetMolFrags(nm, asMols=False):
                masses.add(_atom_subset_mass(mol, frag_idx))
        except Exception:
            pass

    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        add_cut([b.GetIdx()])

    for ring in ring_bonds:
        singles = [bi for bi in ring if mol.GetBondWithIdx(bi).GetBondType() == Chem.BondType.SINGLE]
        for i in range(len(singles)):
            for j in range(i + 1, len(singles)):
                add_cut([singles[i], singles[j]])

    arr = np.array(sorted(masses), dtype=np.float64)
    if arr.size > MAX_PROPOSALS:
        arr = arr[:MAX_PROPOSALS]
    return arr


def feasibility_mask(frags, neutral_mass, precursor_mz, peaks, adduct):
    """Vectorized per-peak feasibility indicator h_jp (peaks explained by >=1
    proposal via direct-ion or neutral-loss route, <=20 ppm, H shifts in {-2..2}).

    Handles positive, negative and water-loss adducts in ALL_ADDUCTS.
    Returns bool array of len(peaks).
    """
    if adduct not in _ADDUCT_OFFSET or frags.size == 0 or len(peaks) == 0:
        return np.zeros(len(peaks), dtype=bool)
    delta, nloss_offset, extra = adduct_params(adduct)
    peaks = np.asarray(peaks, dtype=np.float64)

    # direct-ion candidate masses: (f + extra) + delta + h*mH
    blocks = [frags[:, None] + delta]
    for extra_mass in extra:
        shifted = frags + extra_mass
        shifted = shifted[shifted > 0.0]
        if shifted.size:
            blocks.append(shifted[:, None] + delta)
    direct = (np.concatenate(blocks, axis=0)[:, None] + H_SHIFTS[None, :] * M_H).ravel()
    D = np.abs(peaks[:, None] - direct[None, :]) / np.maximum(np.abs(direct[None, :]), 1e-12)
    direct_ok = (D < PPM_TOL).any(axis=1)

    # neutral-loss masses: (M - f) + nloss_offset + h*mH
    nloss = ((neutral_mass - frags)[:, None] + nloss_offset + H_SHIFTS[None, :] * M_H).ravel()
    NL = np.abs((precursor_mz - peaks)[:, None] - nloss[None, :]) / np.maximum(np.abs(nloss[None, :]), 1e-12)
    nloss_ok = (NL < PPM_TOL).any(axis=1)

    return direct_ok | nloss_ok


def feasibility_count(frags, neutral_mass, precursor_mz, peaks, adduct):
    """Per-peak count of feasible original fragments (for the 13-feature tree).

    Water-loss adducts add shifted fragment variants; variants are mapped back to
    their original fragment index, and a fragment counts once per peak if any of
    its variants hits.
    """
    if adduct not in _ADDUCT_OFFSET or frags.size == 0 or len(peaks) == 0:
        return np.zeros(len(peaks), dtype=np.int64)
    delta, nloss_offset, extra = adduct_params(adduct)
    peaks = np.asarray(peaks, dtype=np.float64)
    n_peaks = len(peaks)
    F = frags.size
    feasible = np.zeros((n_peaks, F), dtype=bool)

    def ppm_hit(masses):
        mz = np.asarray(masses, dtype=np.float64)
        return (np.abs(peaks[:, None] - mz[None, :]) / np.maximum(np.abs(mz[None, :]), 1e-12)) < PPM_TOL

    def add_direct(vals, idx):
        for h in H_SHIFTS:
            mz = vals + delta + h * M_H
            feasible[:, idx] |= ppm_hit(mz)

    add_direct(frags, np.arange(F))
    for extra_mass in extra:
        shifted = frags + extra_mass
        idx = np.flatnonzero(shifted > 0.0)
        if idx.size:
            add_direct(shifted[idx], idx)

    nloss_base = (neutral_mass - frags) + nloss_offset  # (F,)
    for h in H_SHIFTS:
        nloss = nloss_base + h * M_H
        nloss_hit = (np.abs((precursor_mz - peaks)[:, None] - nloss[None, :])
                     / np.maximum(np.abs(nloss[None, :]), 1e-12)) < PPM_TOL
        feasible |= nloss_hit
    return feasible.sum(axis=1).astype(np.int64)
