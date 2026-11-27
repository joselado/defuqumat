"""P203 harness: the computation of the slow fat-band test of a spiral, run as a script.

Usage: fatbands.py <worktree>. It is
``tests/unit/test_spiral_projections.py::test_the_band_projections_of_a_spiral_along_a_path``
written out, so that its numbers are measured without running a slow test.
"""
import sys
import types
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
import jax.numpy as jnp  # noqa: E402

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.system.builder import build_system  # noqa: E402
from defuqumat.system.kpoints import KPoints  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_states  # noqa: E402
from defuqumat.workflows.pdos import project_states, run_band_projections  # noqa: E402

text = (root / "tests/data/qe/h2-chain-spiral.in").read_text()
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(root / "tests/data/pseudo" / s.pseudo_file) for s in system.structure.species)
spiral = Calculation(system, pseudos)
density = spiral.starting_density()
calc, _, eig, psi = fixed_density_states(system, pseudos, density, conv_thr=1e-8,
                                         calculation=spiral)
wg, levels = calc.occupations(jnp.asarray(eig))
ground = types.SimpleNamespace(density=density, wavefunctions=psi,
                               occupations=np.asarray(wg)[0],
                               fermi_energy=levels.get("fermi_energy"))
path = KPoints.from_crystal([[0, 0, 0], [0, 0, 0.125], [0, 0, 0.375]], [1.0, 1.0, 1.0],
                            system.cell)
fat = run_band_projections(system, pseudos, ground, path, conv_thr=1e-8, calculation=calc)
pdos = project_states(calc, psi, eig, wg, scheme="gaussian", degauss=0.02)
print("shape", fat.weights.shape, "axis", fat.spin_axis)
print("axes path - axes pdos", np.abs(fat.spin_axes - pdos.spin_axes).max(), fat.spin_axes.tolist())
total = fat.weights.sum(axis=(0, 2))
print("band totals: max", total.max(), "min", total.min())
along_z = run_band_projections(system, pseudos, ground, path, conv_thr=1e-8,
                               calculation=calc, spin_axis="z")
print("z against local, summed over spin", np.abs(along_z.weights.sum(axis=0) - fat.weights.sum(axis=0)).max(),
      "per spin", np.abs(along_z.weights - fat.weights).max())
