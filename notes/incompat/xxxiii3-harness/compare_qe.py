"""The symmetrised wedge projection against projwfc.x (lsym = .true.) on the same wedge.

usage: compare_qe.py <stem> [noncollinear_gga]

A copy of I17-mag-harness/compare_qe.py for OPEN XXXIII item 3: the same quantities under a chosen
noncollinear_gga (the test file runs the default).
"""
import functools
import re
import sys
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat import Calculator
import defuqumat.projwfc.projections as P
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.pdos import lowdin_charges

print("defuqumat from", defuqumat.__file__, flush=True)
stem = sys.argv[1]
repo = Path(defuqumat.__file__).resolve().parents[1]
cases = repo / "tests" / "data" / "qe"


def read_filproj(path):
    lines = path.read_text().splitlines()
    index = 0
    while True:
        parts = lines[index].split()
        if len(parts) == 3 and all(p.lstrip("-").isdigit() for p in parts):
            natomwfc, nk, nbnd = map(int, parts)
            break
        index += 1
    index += 2
    labels, proj = [], np.zeros((natomwfc, nbnd, nk))
    for column in range(natomwfc):
        labels.append(lines[index].split())
        index += 1
        for _ in range(nk * nbnd):
            ik, ibnd, value = lines[index].split()
            proj[column, int(ibnd) - 1, int(ik) - 1] = float(value)
            index += 1
    return labels, proj


def read_pdos(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:]


labels, reference = read_filproj(cases / f"reference.{stem}.projwfc_up")
stdout = (cases / f"reference.projwfc.{stem}").read_text()
qe_k = np.array([[float(x) for x in m.groups()] for m in re.finditer(
    r"^ k =\s+(\S+)\s+(\S+)\s+(\S+)", stdout, re.M)])

gga = sys.argv[2] if len(sys.argv) > 2 else None
text = (cases / f"{stem}.in").read_text()
if gga:
    assert "noncolin = .true.," in text
    text = text.replace("noncolin = .true.,", f"noncolin = .true., noncollinear_gga = '{gga}',")
print("noncollinear_gga:", gga, flush=True)
calc = Calculator.from_text(text, pseudo_dir=repo / "tests/data/pseudo")
scf = calc.get_scf()
calculation = calc.calculation
print(f"E={scf.total_energy!r} m={scf.magnetization_vector} nk={calculation.system.kpoints.nk}")
ours_k = np.asarray(calculation.system.kpoints.coords)
print("k lists agree point by point:", qe_k.shape == ours_k.shape and np.abs(qe_k - ours_k).max())
# Match each projwfc.x point to the wedge point of the same star: the symmetrised
# projection is the same everywhere on a star, so the representative does not matter.
from defuqumat.system.symmetry import cartesian_rotations
cell = calculation.system.cell
sym = calculation.symmetries
rot = cartesian_rotations(cell, sym)
sign = np.where(sym.t_rev_array() == 1, -1.0, 1.0)


def crystal(k):
    return np.asarray(cell.k_to_crystal(np.asarray(k)))


order = []
for kq in qe_k:
    found = None
    for i, k in enumerate(ours_k):
        for r, s in zip(rot, sign):
            d = crystal(s * (r @ k) - kq)
            if np.abs(d - np.round(d)).max() < 1e-6:
                found = i
                break
        if found is not None:
            break
    assert found is not None, kq
    order.append(found)
assert sorted(order) == list(range(len(ours_k))), order
print("projwfc.x point -> wedge point:", order,
      "same representative:", sum(np.abs(qe_k[j] - ours_k[i]).max() < 1e-8 for j, i in enumerate(order)))
channels = P.calculation_channels(calculation)
for label, channel in zip(labels, channels):
    assert int(label[5]) == channel.l and abs(float(label[6]) - channel.j) < 1e-8 \
        and abs(float(label[7]) - channel.mj) < 1e-8, (label, channel)
states = np.asarray(scf.wavefunctions)
states = states.reshape((1,) + states.shape[-3:])
eig = np.asarray(scf.eigenvalues).reshape(states.shape[1], -1)
occ = np.asarray(scf.occupations).reshape(states.shape[1], -1)
per_band = np.abs(occ).max(axis=0)
occupied = int(np.count_nonzero(per_band > 1e-3 * per_band.max()))
print("occupied bands", occupied, "of", eig.shape[1])

# The two codes' eigenvalues at the matched points, the scale of the Hamiltonian
# difference that mixes nearly degenerate bands differently in each.
blocks = re.split(r"^ k =", stdout, flags=re.M)[1:]
qe_e = np.array([[float(x) for x in re.findall(r"==== e\(\s*\d+\) =\s*(\S+) eV", block)]
                 for block in blocks])
gap_e = max(np.abs(qe_e[jq, :occupied] - eig[ik, :occupied] * RY_TO_EV).max()
            for jq, ik in enumerate(order))
print(f"occupied eigenvalues against projwfc.x's print: max {gap_e:.2e} eV")

original = P.build_projection_symmetry
original_mapping = P.atom_mapping


def own_atom(cell, structure, symmetries):
    """The mutation: a time-reversed operation gathers from the column's own atom."""
    mapping = np.array(original_mapping(cell, structure, symmetries))
    mapping[np.asarray(symmetries.t_rev_array()) == 1] = np.arange(mapping.shape[1])
    return mapping


results = {}
for rule in ("flip", "unitary", "naive", "drop", "irt", "raw"):
    if rule == "raw":
        proj = np.asarray(P.atomic_projections(calculation, states, symmetrize=False))
    else:
        P.build_projection_symmetry = functools.partial(
            original, _time_reversed="flip" if rule == "irt" else rule)
        if rule == "irt":
            P.atom_mapping = own_atom
        try:
            proj = np.asarray(P.atomic_projections(calculation, states, symmetrize=True))
        finally:
            P.build_projection_symmetry = original
            P.atom_mapping = original_mapping
    ours = np.transpose(proj[0], (1, 2, 0))  # (nwfc, nbnd, nk)
    worst = full = weighted = 0.0
    where = None
    split = 0
    fill = occ / np.asarray(calculation.system.kpoints.weights)[:, None]
    for jq, ik in enumerate(order):
        start = 0
        for band in range(1, occupied + 1):
            if band == occupied or abs(eig[ik, band] - eig[ik, start]) > 1e-5:
                gap = np.abs(reference[:, start:band, jq].sum(1)
                             - ours[:, start:band, ik].sum(1)).max()
                if gap > worst:
                    worst, where = gap, (ik, start, band,
                                         float((eig[ik, start] - scf.fermi_energy) * RY_TO_EV),
                                         float(fill[ik, start]))
                if fill[ik, start:band].min() > 0.9:
                    full = max(full, gap)
                weighted = max(weighted, gap * fill[ik, start:band].mean())
                split += band - start == 1
                start = band
    results[rule] = worst
    print(f"  {rule:8s}: per-k multiplet sums against projwfc.x, max {worst:.3e} at "
          f"(k, bands, e - e_F eV, filling) {where}; filled groups {full:.3e}; "
          f"times filling {weighted:.3e}")
    if where is not None:
        ik, a = where[0], where[1]
        lo, hi = max(a - 1, 0), min(a + 2, eig.shape[1] - 1)
        print("      neighbour spacings (Ry):",
              " ".join(f"{eig[ik, b + 1] - eig[ik, b]:.2e}" for b in range(lo, hi)))
    # Groups closer than 1e-3 Ry taken together, where two codes' SCF floors can
    # mix a nearly degenerate pair, and the occupied sum at each k, blind to any
    # mixing among the occupied states.
    loose = 0.0
    for jq, ik in enumerate(order):
        start = 0
        for band in range(1, occupied + 1):
            if band == occupied or abs(eig[ik, band] - eig[ik, band - 1]) > 1e-3:
                loose = max(loose, np.abs(reference[:, start:band, jq].sum(1)
                                          - ours[:, start:band, ik].sum(1)).max())
                start = band
    per_k = max(np.abs((reference[:, :occupied, jq] - ours[:, :occupied, ik])
                       @ fill[ik, :occupied]).max()
                for jq, ik in enumerate(order))
    print(f"            groups within 1e-3 Ry: {loose:.3e}; filled sum per k: {per_k:.3e}")
print("  (single-band groups:", split, ")")

# Loewdin charges (per l, blind to the m_j rule on one atom)
charges = lowdin_charges(np.asarray(P.atomic_projections(calculation, states)),
                         occ[None], channels, calculation.system.structure.nat, calculation.nelec)
qe_l = {m.group(1): float(m.group(2)) for m in re.finditer(r", ([spdf]) =\s*([\d.]+)", stdout)}
total = float(re.search(r"total charge =\s*([\d.]+)", stdout).group(1))
spill = float(re.search(r"Spilling Parameter:\s*([\d.]+)", stdout).group(1))
ours_l = np.asarray(charges.charges)[0]
print("  Loewdin:", {k: (v, round(float(ours_l["spdf".index(k)]), 6)) for k, v in qe_l.items()},
      "total", total, round(float(ours_l.sum()), 6), "spilling", spill, round(float(charges.spilling), 6))

# PDOS curves, every column
files = sorted(cases.glob(f"reference.{stem}.pdos_atm*"))
energies, _ = read_pdos(files[0])
# projwfc.x reads the run's own broadening, "ngauss,degauss= -1 0.020000": cold
# (Marzari-Vanderbilt) smearing, which is what smearing = 'mv' is.
pdos = calc.get_pdos(scheme="cold", degauss=0.02, delta_e=0.05 / RY_TO_EV,
                     emin=energies[0] / RY_TO_EV, emax=energies[-1] / RY_TO_EV)
edge = eig[:, occupied:].min() * RY_TO_EV - 5 * 0.02 * RY_TO_EV
window = energies <= edge
n = energies.size
worst_col = worst_shell = peak = 0.0
for path in files:
    _, columns = read_pdos(path)
    letter, j = path.name.split("(")[-1].rstrip(")").split("_j")
    wfc = int(re.search(r"wfc#(\d+)", path.name).group(1))
    atom = int(re.search(r"atm#(\d+)", path.name).group(1)) - 1
    mine = [c for c in pdos.channels if c.l_label == letter and abs(c.j - float(j)) < 1e-6
            and c.wfc == wfc and c.atom == atom]
    mine.sort(key=lambda c: c.mj)
    ours = np.array([np.asarray(pdos.pdos[c.index])[:n] / RY_TO_EV for c in mine])
    theirs = columns[:, 1:].T
    assert ours.shape == theirs.shape, (path.name, ours.shape, theirs.shape)
    peak = max(peak, theirs[:, window].max())
    worst_col = max(worst_col, np.abs(ours - theirs)[:, window].max())
    print(f"    {path.name}: m_j columns {np.abs(ours - theirs)[:, window].max():.2e} "
          f"on a file peak {theirs[:, window].max():.3f}")
    worst_shell = max(worst_shell, np.abs(ours.sum(0) - columns[:, 0])[window].max())
print(f"  PDOS: {len(files)} files, window {window.sum()} of {n} points, peak {peak:.3f} states/eV; "
      f"worst m_j column {worst_col:.3e}, worst shell {worst_shell:.3e}")
