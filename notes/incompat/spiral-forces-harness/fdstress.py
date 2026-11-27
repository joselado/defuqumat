"""The spiral stress against a central difference of two converged SCF energies.

``fd.py``'s check for the strain: the cell stretched along the chain by
``1 +- h`` with ``at_cell``, which keeps every sphere on its Miller indices, so
the difference is of the same frozen basis the stress is the derivative in (no
Pulay term between them), each side converged from scratch. ``-(1/V) dE/d eps_zz``
against ``sigma_zz``. ``atomic``, which the supercell identity checks, is the
floor of the method.

    PYTHONPATH=<worktree> py1.sh fdstress.py <nc|us|paw> <kind> [h ...]
"""
import sys
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import defuqumat.forces.energy as fe  # noqa: E402
import defuqumat.stress.energy as se  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells  # noqa: E402

fe.reject_spinor_spiral = lambda calculation: None  # measurement before the guard
se.reject_spinor_spiral = lambda calculation: None
dataset, kind = sys.argv[1], sys.argv[2]
steps = [float(h) for h in sys.argv[3:]] or [0.002, 0.001]
SCF = dict(conv_thr=1e-13, mixing_beta=0.3, max_iterations=300)

text = cells.spiral(dataset, hubbard=kind != "none", kind=kind, conv_thr=SCF["conv_thr"])
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(cells.PSEUDO_DIR / s.pseudo_file) for s in system.structure.species)
calculation = Calculation(system, pseudos)
result = run_scf(system, pseudos, calculation=calculation, **SCF)
assert result.converged
sigma = np.asarray(compute_stress(calculation, result).tensor)
volume = float(system.cell.volume)
print(f"[{dataset}-{kind}] E = {result.total_energy:.12f}, sigma_zz = {sigma[2, 2]:.9e}",
      flush=True)
at0 = np.asarray(system.cell.at)
for h in steps:
    energies = []
    for sign in (+1, -1):
        deformation = np.diag([1.0, 1.0, 1.0 + sign * h])
        moved = calculation.at_cell(jnp.asarray(at0 @ deformation.T))
        energies.append(run_scf(moved.system, pseudos, calculation=moved, **SCF).total_energy)
    difference = -(energies[0] - energies[1]) / (2 * h) / volume
    print(f"[{dataset}-{kind}] h={h}: -(1/V) dE/deps_zz = {difference:.9e}, "
          f"sigma_zz = {sigma[2, 2]:.9e}, diff = {difference - sigma[2, 2]:.3e}", flush=True)
