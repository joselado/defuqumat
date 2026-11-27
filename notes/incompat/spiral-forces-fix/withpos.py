"""``Calculator.with_positions`` on a spin spiral, after ``_frozen_basis`` returns None for it.

Three checks, on the two-hydrogen norm-conserving chain (``h2-chain-spiral.in``)
and on the two-oxygen ultrasoft chain with ``U = 4`` eV ``ortho-atomic``
(``o2-chain-spiral-us.in``), the second atom moved by (0.05, -0.03, 0.04) bohr:

* ``basis``: the child's rebuilt sets against the **parent's** (no SCF): the
  dense and smooth grids and Miller sets, both wavefunction spheres (the
  ``2 nk`` rows of the shifted list) and the laboratory sphere ``|G - q| < G_rho``;
* ``unseeded``: the child of a parent with no SCF against a fresh calculator
  at the moved positions, energy and forces (the same path, so round-off);
* ``seeded``: the child of a converged parent, which starts from the parent's
  density, against the fresh one (agreement at the ``conv_thr`` level).

    PYTHONPATH=<worktree> py1.sh withpos.py <cell> <stages>
"""
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
print("defuqumat from", defuqumat.__file__, flush=True)
assert defuqumat.__file__.startswith(str(WORKTREE)), "not the worktree's defuqumat"

from defuqumat import Calculator  # noqa: E402

CELLS = {
    # Without U the hydrogen chain is not magnetic (transverse m 1.7e-6,
    # ``withpos-h2-noU.log``); with U = 4 eV it keeps its moment.
    "h2": ("h2-chain-spiral.in", "H", ""),
    "h2-u": ("h2-chain-spiral.in", "H", "HUBBARD {atomic}\nU H-1s 4.0\n"),
    "o2-u": ("o2-chain-spiral-us.in", "O", "HUBBARD {ortho-atomic}\nU O-2p 4.0\n"),
}
cell, stages = sys.argv[1], sys.argv[2].split(",")
name, label, card = CELLS[cell]
PSEUDO = WORKTREE / "tests" / "data" / "pseudo"
BASE = (WORKTREE / "tests" / "data" / "qe" / name).read_text() + card
STEP = np.array([0.05, -0.03, 0.04])


def at_positions(text, positions):
    start, end = text.index("ATOMIC_POSITIONS bohr"), text.index("K_POINTS")
    return (text[:start] + "ATOMIC_POSITIONS bohr\n"
            + "".join(f" {label} {x:.12f} {y:.12f} {z:.12f}\n" for x, y, z in positions)
            + text[end:])


def calculator(text):
    return Calculator.from_text(text, pseudo_dir=str(PSEUDO), announce=False)


t0 = time.time()
parent = calculator(BASE)
moved_positions = np.asarray(parent.system.structure.positions).copy()
moved_positions[1] += STEP
FRESH = at_positions(BASE, moved_positions)

if "basis" in stages:
    child = parent.with_positions(moved_positions)
    assert child._basis is None, "the child was handed a basis"
    p, c = parent.calculation, child.calculation
    assert c.spiral and p.spiral
    rows = []
    for what, a, b in (
            ("dense grid", p.basis.dense.grid, c.basis.dense.grid),
            ("smooth grid", p.basis.smooth.grid, c.basis.smooth.grid),
            ("dense Miller set", p.basis.dense.miller, c.basis.dense.miller),
            ("smooth Miller set", p.basis.smooth.miller, c.basis.smooth.miller),
            ("sphere rows (k + q/2, k - q/2) Miller",
             np.where(np.asarray(p.basis.planewaves.mask)[..., None],
                      np.asarray(p.basis.planewaves.miller(p.basis.smooth)), 0),
             np.where(np.asarray(c.basis.planewaves.mask)[..., None],
                      np.asarray(c.basis.planewaves.miller(c.basis.smooth)), 0)),
            ("sphere masks", p.basis.planewaves.mask, c.basis.planewaves.mask),
            ("shifted k-list (2pi/alat)", np.asarray(p.basis_kpoints.coords),
             np.asarray(c.basis_kpoints.coords)),
            # None on a norm-conserving single-grid spiral, which has no
            # displaced table and no separate smooth grid.
            ("laboratory sphere fft_index",
             None if p.spiral_dense is None else p.spiral_dense.fft_index,
             None if c.spiral_dense is None else c.spiral_dense.fft_index)):
        if a is None or b is None:
            same = a is None and b is None
            rows.append(same)
            print(f"[{cell}] {what}: parent {a}, child {b}, identical {same}", flush=True)
            continue
        a, b = np.asarray(a), np.asarray(b)
        same = a.shape == b.shape and np.array_equal(a, b)
        rows.append(same)
        print(f"[{cell}] {what}: parent {a.shape}, child {b.shape}, identical {same}", flush=True)
    print(f"[{cell}] basis rows {p.basis_kpoints.nk} (k-points {p.system.kpoints.nk}), "
          f"npwx {p.basis.planewaves.npwx}, ngm {p.basis.dense.ngm}, all identical {all(rows)}",
          flush=True)
    del child

if "unseeded" in stages:
    child = calculator(BASE).with_positions(moved_positions)
    fresh = calculator(FRESH)
    sc, sf = child.get_scf(), fresh.get_scf()
    fc, ff = np.asarray(child.get_forces().forces), np.asarray(fresh.get_forces().forces)
    print(f"[{cell}] unseeded: iterations child {sc.iterations}, fresh {sf.iterations}; "
          f"E child - fresh = {sc.total_energy - sf.total_energy:.3e} Ry; "
          f"max|F child - F fresh| = {np.abs(fc - ff).max():.3e} on max|F| "
          f"{np.abs(ff).max():.3e} Ry/bohr; transverse m {np.abs(np.asarray(sf.density)[1:3]).max():.3e}; "
          f"t={time.time() - t0:.0f}s", flush=True)
    print(f"[{cell}] fresh forces\n{ff}", flush=True)

if "seeded" in stages:
    parent = calculator(BASE)
    ps = parent.get_scf()
    child = parent.with_positions(moved_positions)
    assert child._seed is not None, "the converged parent did not seed the child"
    fresh = calculator(FRESH)
    sc, sf = child.get_scf(), fresh.get_scf()
    fc, ff = np.asarray(child.get_forces().forces), np.asarray(fresh.get_forces().forces)
    print(f"[{cell}] seeded: parent iterations {ps.iterations}; child (seeded) "
          f"{sc.iterations}, fresh {sf.iterations}; conv_thr {sc.conv_thr if hasattr(sc, 'conv_thr') else '?'}; "
          f"E child - fresh = {sc.total_energy - sf.total_energy:.3e} Ry; "
          f"max|F child - F fresh| = {np.abs(fc - ff).max():.3e} on max|F| "
          f"{np.abs(ff).max():.3e} Ry/bohr; t={time.time() - t0:.0f}s", flush=True)
print(f"[{cell}] done t={time.time() - t0:.0f}s", flush=True)
