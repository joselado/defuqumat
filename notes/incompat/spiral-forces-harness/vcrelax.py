"""A variable-cell relaxation of an ultrasoft spin spiral, the chain period free.

The one-oxygen chain at ``q = b3/4`` (``o-chain-spiral-us.in``), where the force
is zero by symmetry and the stress along the chain is not: ``cell_dofree = 'z'``
lets only ``c`` move, every step is ``at_cell`` then ``at_positions`` on one
setup, and the final SCF is a fresh spiral calculation at the relaxed cell with
``spiral_q`` unchanged in lattice coordinates. What it shows is that the walk
runs and lands where the fresh calculation's stress is small; the identity of
``at_cell`` itself is ``atcell.py``.

    PYTHONPATH=<worktree> py1.sh vcrelax.py
"""
import time
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import numpy as np  # noqa: E402

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402
from defuqumat.units import RY_TO_KBAR  # noqa: E402
from defuqumat.workflows.vc_relax import run_vc_relax  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
text = (ROOT / "tests" / "data" / "qe" / "o-chain-spiral-us.in").read_text()
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(ROOT / "tests" / "data" / "pseudo" / s.pseudo_file)
                for s in system.structure.species)
t0 = time.time()
result = run_vc_relax(system, pseudos, cell_dofree="z", conv_thr=1e-9, mixing_beta=0.3,
                      press_conv_thr=0.2, nstep=20, verbose=False)
for index, step in enumerate(result.steps):
    print(f"step {index}: c = {np.asarray(step.cell)[2, 2]:.6f} bohr, "
          f"E = {step.total_energy:.10f} Ry, cell error = {step.cell_error * RY_TO_KBAR:.4f} kbar",
          flush=True)
stress = np.asarray(result.stress) * RY_TO_KBAR
print(f"converged = {result.converged}, steps = {len(result.steps)}, "
      f"c = {result.cell[2, 2]:.6f} bohr (from {np.asarray(system.cell.at)[2, 2]:.6f}), "
      f"spiral_q = {result.system.spiral_q}, final sigma_zz = {stress[2, 2]:.4f} kbar, "
      f"max |sigma| = {np.abs(stress).max():.4f} kbar, pulay_error = {result.pulay_error:.3e} Ry, "
      f"t = {time.time() - t0:.0f}s", flush=True)
