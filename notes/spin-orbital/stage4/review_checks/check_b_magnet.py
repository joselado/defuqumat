"""Review of Stage 4: the numbers behind the bounds of tests/unit/test_wannier_onsite.py.

The cell of the fixture `magnet` (silicon, moment 0.4, U = 2 eV on 3p, nosym, 3x3x3), one SCF
of about 10 s.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage4/review_checks/check_b_magnet.py
"""
import os
import warnings

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints
from defuqumat.units import RY_TO_EV
from defuqumat.wannier.interpolation import band_distance

np.set_printoptions(precision=6, suppress=True, linewidth=170)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PSEUDO = os.path.join(ROOT, "tests", "data", "pseudo")

calc = Calculator.from_keywords(
    lattice="fcc", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))], pseudo_dir=PSEUDO,
    ecut=163.3, kmesh=(3, 3, 3), spin="collinear", smearing=0.1, nbands=12,
    announce=False, hubbard={"U": {"Si-3p": 2.0}},
    qe={"system": {"nosym": True, "starting_magnetization(1)": 0.5, "tot_magnetization": 0.4}})
result = calc.get_scf(conv_thr=1e-10)
print("converged", result.converged, " nk", calc.system.kpoints.nk)
e_scf = np.asarray(result.eigenvalues_by_spin)          # (2, nk, 12) Ry
print("\n=== 1. is band 8 separated from band 9 on the mesh? (num_bands = 8 cuts there) ===")
for spin in (0, 1):
    gap = (e_scf[spin][:, 8] - e_scf[spin][:, 7]) * RY_TO_EV
    print(f"   spin {spin}: min over k of e9 - e8 = {gap.min():.2e} eV; k-points with e9 - e8 < 1e-6 eV: "
          f"{int((gap < 1e-6).sum())} of {len(gap)}")
    gap4 = (e_scf[spin][:, 4] - e_scf[spin][:, 3]) * RY_TO_EV
    print(f"            min over k of e5 - e4 = {gap4.min():.3f} eV")
print("   channel difference of the eigenvalues, bands 1 to 8: max",
      np.abs(e_scf[0][:, :8] - e_scf[1][:, :8]).max() * RY_TO_EV, "eV")


def scf_rows(w):
    b = np.asarray(calc.system.cell.k_to_cartesian(np.eye(3)))
    frac = np.asarray(calc.system.kpoints.coords) @ np.linalg.inv(b)
    rows = []
    for f in w.kpoints:
        d = frac - f
        rows.append(int(np.flatnonzero(np.abs(d - np.rint(d)).max(axis=1) < 1e-6)[0]))
    return rows


def polar(a):
    x = np.array(a, dtype=complex)
    for _ in range(100):
        new = 0.5 * (x + np.linalg.inv(x).conj().T)
        if np.abs(new - x).max() < 1e-15:
            return new
        x = new
    raise RuntimeError


print("\n=== 2. the states of the Wannier step, and the Loewdin identity ===")
sets = {}
for spin in (0, 1):
    w = calc.get_wannier(8, ["Si:sp3"], spin=spin, num_bands=8, engine_options=dict(num_iter=0))
    sets[spin] = w
    rows = scf_rows(w)
    own = np.abs(w.eigenvalues - e_scf[spin][rows][:, :8]).max()
    other = np.abs(w.eigenvalues - e_scf[1 - spin][rows][:, :8]).max()
    amn = np.transpose(w.amn, (2, 0, 1))
    smin = min(np.linalg.svd(a, compute_uv=False).min() for a in amn)
    h0 = sum(polar(a).conj().T @ np.diag(e) @ polar(a) for a, e in zip(amn, w.eigenvalues)) / len(amn)
    worst = 0.0
    for atom in (0, 1):
        block = w.onsite(atom)
        idx = list(block.indices)
        worst = max(worst, np.abs(block.matrix - h0[np.ix_(idx, idx)]).max())
        print(f"   spin {spin} atom {atom}: max |Im block| = {np.abs(block.matrix.imag).max():.1e} Ry, "
              f"|block - block^T| = {np.abs(block.matrix - block.matrix.T).max():.1e} Ry")
    print(f"   spin {spin}: |e_wannier - e_scf| own channel {own:.2e} Ry (bound 2e-5), other channel {other:.2e} Ry; "
          f"smallest singular value of A {smin:.1e}; |onsite - Loewdin| = {worst:.1e} Ry (bound 1e-12)")
d = sets[0].onsite(0).matrix_ev - sets[1].onsite(0).matrix_ev
print("   H_up - H_dn on atom 0 (eV), the object of Stage 5:\n", d.real)
print("   same trial list in both channels:",
      all((a.l, a.m, tuple(a.site_frac)) == (b.l, b.m, tuple(b.site_frac))
          for a, b in zip(sets[0].trial, sets[1].trial)))

print("\n=== 3. the split atom: what the comparison compares ===")
opts = dict(spin=0, num_bands=8, engine_options=dict(num_iter=0))
split = calc.get_wannier(8, ["f=0,0,0:s", "f=1,0,0:p", "f=0.25,0.25,0.25:sp3"], **opts)
together = calc.get_wannier(8, ["f=0,0,0:s;p", "f=0.25,0.25,0.25:sp3"], **opts)
bt, bs = together.onsite(0).matrix_ev, split.onsite(0).matrix_ev
print("   labels", together.onsite(0).labels, " |split - together| =", np.abs(bs - bt).max(), "eV (bound 1e-9)")
print("   the s-p elements of `together` (eV):", bt[0, 1:], " largest", np.abs(bt[0, 1:]).max())
print("   the s-s and p-p diagonal (eV):", bt.diagonal().real)
rv = split.rvectors
h = split.hoppings * RY_TO_EV


def at(r):
    return int(np.flatnonzero((rv == r).all(axis=1))[0])


print("   what a wrong lookup would have read for the s-p elements of `split` (eV):")
print("      right, H(-a1)[s, p]          :", np.abs(h[at([-1, 0, 0]), 0, 1:4]).max())
print("      wrong sign, H(+a1)[s, p]     :", np.abs(h[at([1, 0, 0]), 0, 1:4]).max())
print("      swapped pair, H(-a1)[p, s]   :", np.abs(h[at([-1, 0, 0]), 1:4, 0]).max())
print("      no shift, H(0)[s, p]         :", np.abs(h[at([0, 0, 0]), 0, 1:4]).max())
# a comparison that is not zero against zero: s on atom 0 at the origin, the sp3 of atom 1 one cell away,
# then the block of the two atoms' functions needs the intersite elements; onsite() does not give those.
# The nonzero onsite elements that a wrong R would move are those of sp3 hybrids on one atom in two cells:
split2 = calc.get_wannier(8, ["f=0,0,0:sp3-1", "f=1,0,0:sp3-2", "f=0,1,0:sp3-3", "f=0,0,1:sp3-4",
                              "f=0.25,0.25,0.25:sp3"], **opts)
plain = calc.get_wannier(8, ["Si:sp3"], **opts)
b2, bp = split2.onsite(0).matrix_ev, plain.onsite(0).matrix_ev
print("   four hybrids of atom 0 in four cells: cells", split2.function_cells[:4].tolist())
print("      |onsite - plain| =", np.abs(b2 - bp).max(), "eV; the off-diagonal elements of plain are",
      np.abs(bp - np.diag(bp.diagonal())).max(), "eV, so this comparison is not zero against zero")
h2, rv2 = split2.hoppings * RY_TO_EV, split2.rvectors
c = split2.function_cells
wrong_sign = np.array([[h2[int(np.flatnonzero((rv2 == (c[k] - c[m])).all(axis=1))[0]), m, k]
                        for k in range(4)] for m in range(4)])
no_shift = h2[int(np.flatnonzero((rv2 == 0).all(axis=1))[0])][:4, :4]
print("      with R = t_n - t_m instead: |.. - plain| =", np.abs(wrong_sign - bp).max(),
      "eV; with R = 0: ", np.abs(no_shift - bp).max(), "eV")

print("\n=== 4. the band distance, own channel and other channel ===")
BONDS = ["f=0.125,0.125,0.125:s", "f=0.125,0.125,-0.375:s", "f=0.125,-0.375,0.125:s",
         "f=-0.375,0.125,0.125:s"]
ef = float(result.fermi_energy) * RY_TO_EV if result.fermi_energy is not None else None
print("   fermi_energy:", ef, " up/down:", getattr(result, "fermi_energy_up", None), getattr(result, "fermi_energy_down", None))
points = np.random.default_rng(5).random((6, 3))
bands = calc.get_bands(KPoints.from_crystal(points, np.full(6, 1 / 6), calc.system.cell,
                                            precision=calc.system.kpoints.precision), nbnd=12, conv_thr=1e-10)
direct = np.asarray(bands.eigenvalues_by_spin) * RY_TO_EV
print("   direct bands, channel difference on the four valence bands off the mesh: max",
      np.abs(direct[0][:, :4] - direct[1][:, :4]).max(), "eV, rms",
      np.sqrt(np.mean((direct[0][:, :4] - direct[1][:, :4]) ** 2)), "eV")
for spin in (0, 1):
    w = calc.get_wannier(4, BONDS, spin=spin, engine_options=dict(num_iter=50))
    interp = w.bands_ev(points)
    eta, _ = band_distance(direct[spin][:, :4], interp, ef, nu=2.0)
    cross, _ = band_distance(direct[1 - spin][:, :4], interp, ef, nu=2.0)
    on_mesh = w.bands_ev(w.kpoints)
    rows = scf_rows(w)
    own = np.abs(on_mesh - e_scf[spin][rows][:, :4] * RY_TO_EV).max()
    other = np.abs(on_mesh - e_scf[1 - spin][rows][:, :4] * RY_TO_EV).max()
    print(f"   spin {spin}: eta = {eta:.4f} eV (bound < 0.25), cross = {cross:.4f} eV (bound > 0.3); "
          f"on the mesh: own {own:.1e} eV, other {other:.3f} eV; function_atoms {w.function_atoms}")
    try:
        b = w.onsite(-1)
        print(f"      onsite(-1) on the bond-centred set: symbol {b.symbol!r}, labels {b.labels}, indices {b.indices}")
    except Exception as error:
        print("      onsite(-1):", type(error).__name__, str(error)[:80])

print("\n=== 5. does the occupation matrix reach the solve? (the docstring's 0.28 Ry) ===")
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = calc.get_wannier(8, ["Si:sp3"], spin=0, num_bands=8, engine_options=dict(num_iter=0),
                             ns=np.zeros_like(np.asarray(result.ns)))
    print("   with ns = 0: |e_wannier - e_scf| =", np.abs(w.eigenvalues - e_scf[0][scf_rows(w)][:, :8]).max(), "Ry")
except Exception as error:
    print("   could not pass ns = 0:", type(error).__name__, str(error)[:120])
