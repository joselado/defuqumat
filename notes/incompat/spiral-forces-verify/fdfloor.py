"""How far the analytic force and stress of the magnetic hydrogen cell move with the SCF stop.

The seeded finite differences on ``htri3`` leave constant offsets of about 6.5e-8
(force, on 2.4e-3) and 7.8e-10 (stress along D, on 3.5e-5), 2e-5 relative,
while the same differences on the two non-magnetic hydrogen cells leave 1e-11.
The reference SCF took 215 iterations to 1e-13, and a seeded rerun lowered its
energy by 3.3e-11 Ry, so the question is whether those offsets are the SCF's
incompleteness along a soft magnetic mode. The reference is continued from its
own state at ``conv_thr = 1e-16`` and the force and stress are taken again.

    PYTHONPATH=<worktree> VERIFY_GEOMETRY=htri3 VERIFY_DEGAUSS=0.05 py1.sh fdfloor.py
"""
import os
import sys
from pathlib import Path

import numpy as np

import defuqumat

HERE = Path(__file__).resolve().parent
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.forces import compute_forces  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.stress import compute_stress  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

sys.path.insert(0, str(HERE))
import vcells  # noqa: E402

NAME = os.environ.get("VERIFY_GEOMETRY", "htri3")
DEGAUSS = float(os.environ.get("VERIFY_DEGAUSS", "0.05"))
D = np.array([[0.3, 0.2, -0.1], [0.2, -0.4, 0.5], [-0.1, 0.5, 1.0]])
text = vcells.spiral("h", NAME, hubbard=True, kind="norm-atomic", conv_thr=1e-13,
                     degauss=DEGAUSS)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(vcells.PSEUDO_DIR / s.pseudo_file) for s in system.structure.species)
calculation = Calculation(system, pseudos)
loose = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-13, mixing_beta=0.3,
                max_iterations=300)
tight = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-16, mixing_beta=0.3,
                max_iterations=300, starting_density=loose.density, starting_ns=loose.ns)
print(f"1e-13: converged {loose.converged} in {loose.iterations}; continued to 1e-16: "
      f"converged {tight.converged} in {tight.iterations}; E(tight) - E(loose) = "
      f"{tight.total_energy - loose.total_energy:.3e} Ry", flush=True)
f0 = np.asarray(compute_forces(calculation, loose).forces)
f1 = np.asarray(compute_forces(calculation, tight).forces)
s0 = np.asarray(compute_stress(calculation, loose).tensor)
s1 = np.asarray(compute_stress(calculation, tight).tensor)
print(f"force on atom 1, x: {f0[1, 0]:.12e} -> {f1[1, 0]:.12e}, moved {f1[1, 0] - f0[1, 0]:.3e}; "
      f"z: moved {f1[1, 2] - f0[1, 2]:.3e}; largest move {np.abs(f1 - f0).max():.3e}", flush=True)
print(f"stress along D: {np.sum(s0 * D):.12e} -> {np.sum(s1 * D):.12e}, moved "
      f"{np.sum((s1 - s0) * D):.3e}; largest entry move {np.abs(s1 - s0).max():.3e}", flush=True)
