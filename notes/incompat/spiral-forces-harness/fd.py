"""The spiral force against a central difference of two converged SCF energies.

For the regimes the supercell identity cannot check: ``norm-atomic`` Hubbard
projectors, whose normalisation is a property of the cell
(``norm_atomic_cell.py``), so the spiral is not its supercell even at the SCF.
The same difference on ``atomic``, which the identity does check, is the
floor of the method.

    PYTHONPATH=<worktree> py1.sh fd.py <nc|us|paw> <kind> [h ...]
"""
import sys
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import numpy as np  # noqa: E402

import defuqumat.forces.energy as fe  # noqa: E402
from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells  # noqa: E402

fe.reject_spinor_spiral = lambda calculation: None  # measurement before the guard
dataset, kind = sys.argv[1], sys.argv[2]
steps = [float(h) for h in sys.argv[3:]] or [0.01, 0.005]
SCF = dict(conv_thr=1e-13, mixing_beta=0.3, max_iterations=300)


def energy_and_result(atoms):
    text = cells.spiral(dataset, hubbard=kind != "none", kind=kind, atoms=atoms,
                        conv_thr=SCF["conv_thr"])
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(cells.PSEUDO_DIR / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calculation, **SCF)
    assert result.converged
    return result.total_energy, result, calculation


atoms = [list(a) for a in cells.ATOMS]
e0, result, calculation = energy_and_result(atoms)
force = np.asarray(compute_forces(calculation, result).forces)
print(f"[{dataset}-{kind}] E = {e0:.12f}, force\n{force}", flush=True)
for atom, axis in ((1, 0), (1, 2)):
    for h in steps:
        energies = []
        for sign in (+1, -1):
            moved = [list(a) for a in atoms]
            moved[atom][axis] += sign * h
            energies.append(energy_and_result(moved)[0])
        difference = -(energies[0] - energies[1]) / (2 * h)
        print(f"[{dataset}-{kind}] atom {atom} axis {axis} h={h}: -dE/dx = {difference:.9e}, "
              f"force = {force[atom, axis]:.9e}, diff = {difference - force[atom, axis]:.3e}",
              flush=True)
