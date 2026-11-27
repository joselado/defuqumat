"""The 4.2e-8 Ry Ewald gap of ``at_cell`` against a fresh calculation: which ``alpha`` each picks.

``at_cell`` calls ``build_ewald(new cell, ..., old dense set)``, and the old set
keeps its nominal ``ecut`` (200 Ry) while ``alat`` is static, so
``tpiba2 * gcut`` is still 200; the fresh calculation at the scaled cell has
``ecutrho = 200 / 1.02^2``. Both Ewald sums are then evaluated on the fresh
cell, with the same G set, once per ``alpha``. No SCF.

    PYTHONPATH=<worktree> py1.sh ewald.py
"""
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import defuqumat

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.basis.builder import build_basis  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.scf.ewald import EwaldSum, build_ewald, ewald_alpha  # noqa: E402
from defuqumat.system import build_system  # noqa: E402
from defuqumat.system.cell import lattice_translations, pair_separation_bound  # noqa: E402

SCALE = 1.02
for case, charge_per_atom in (("o2-chain-spiral-us", 6.0), ("h2-chain-spiral", 1.0)):
    text = (WORKTREE / "tests/data/qe" / f"{case}.in").read_text()
    base = build_system(parse_pw_input(text))
    ecut = float(base.ecutrho)
    wfc = float(base.ecutwfc)
    # The scaled input: alat times 1.02, both cutoffs over 1.02^2.
    import re

    celldm = float(re.search(r"celldm\(1\) = ([0-9.]+)", text).group(1))
    scaled = (text.replace(f"celldm(1) = {re.search(r'celldm[(]1[)] = ([0-9.]+)', text).group(1)}",
                           f"celldm(1) = {celldm * SCALE!r}")
              .replace(f"ecutwfc = {re.search(r'ecutwfc = ([0-9.]+)', text).group(1)}",
                       f"ecutwfc = {wfc / SCALE ** 2!r}")
              .replace(f"ecutrho = {re.search(r'ecutrho = ([0-9.]+)', text).group(1)}",
                       f"ecutrho = {ecut / SCALE ** 2!r}"))
    fresh = build_system(parse_pw_input(scaled))
    basis = build_basis(fresh)
    charges = np.array([charge_per_atom] * fresh.structure.nat)
    total = float(charges.sum())
    a_moved = ewald_alpha(total, ecut / fresh.cell.tpiba ** 2, fresh.cell.tpiba ** 2)
    a_fresh = ewald_alpha(total, float(fresh.ecutrho) / fresh.cell.tpiba ** 2,
                          fresh.cell.tpiba ** 2)
    reference = build_ewald(fresh.cell, fresh.structure, basis.dense, charges)
    energies = {}
    for alpha in sorted({a_moved, a_fresh, 0.5 * a_fresh}):
        rmax = 4.0 / np.sqrt(alpha)
        at = np.asarray(fresh.cell.at)
        radius = rmax + pair_separation_bound(at, np.asarray(fresh.structure.positions))
        ewald = EwaldSum(charges=jnp.asarray(charges), alpha=float(alpha), rmax=float(rmax),
                         translations=jnp.asarray(lattice_translations(at, radius)),
                         gamma_factor=1.0)
        energies[alpha] = float(ewald.energy(fresh.cell, fresh.structure.positions,
                                             basis.dense))
    print(f"{case}: total charge {total}, alpha picked at {ecut:.2f} Ry (at_cell) "
          f"{a_moved:.2f}, at {float(fresh.ecutrho):.4f} Ry (fresh) {a_fresh:.2f}, "
          f"the fresh build's own {reference.alpha:.2f}", flush=True)
    for alpha, energy in energies.items():
        print(f"   alpha {alpha:.3f}: E_ewald = {energy:.12f} Ry, minus the "
              f"fresh-alpha sum {energy - energies[a_fresh]:.3e}", flush=True)
