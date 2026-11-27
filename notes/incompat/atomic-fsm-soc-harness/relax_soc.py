"""relax_sublattice_angle (P187) with spin-orbit coupling, once.

The iron pair of ``notes/fe2s2-requests/relax.py`` (simple cubic, Fe at 0 and
(1/2, 1/2, 1/2), held at x and y, atom 1 turned about z), on the fully
relativistic ``Fe.rel-pbe-spn-rrkjus_psl.0.2.1`` with ``lspinorb`` at
``soc_scale`` (argv[1], default 1), the cell of ``harness.py``. Prints the
history and the trapezoid check of the first two points: the energy difference
against the mean torque times the step.

Usage: relax_soc.py [soc_scale] [max_steps]
"""
import sys
import time
import warnings

import numpy as np

import defuqumat
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.workflows.sublattice import relax_sublattice_angle

warnings.simplefilter("ignore")
print("defuqumat from", defuqumat.__file__, flush=True)
soc = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 8
from pathlib import Path  # noqa: E402

PSEUDO = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "pseudo"
TEXT = f"""
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 1, celldm(1) = 5.217, nat = 2, ntyp = 1,
    ecutwfc = 25.0, ecutrho = 200.0,
    occupations = 'smearing', smearing = 'marzari-vanderbilt', degauss = 0.05
    noncolin = .true.
    nosym = .true.
    noinv = .true.
    lspinorb = .true.
    soc_scale = {soc}
    starting_magnetization(1) = 0.5
    constrained_magnetization = 'atomic fsm direction'
    lambda = 0.02
 /
 &electrons
    conv_thr = 1.0d-9
 /
ATOMIC_SPECIES
 Fe 55.847 Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF
ATOMIC_POSITIONS (alat)
 Fe 0.00 0.00 0.00
 Fe 0.50 0.50 0.50
STARTING_MOMENTS
  2.0 0 0
  0 2.0 0
K_POINTS automatic
 2 2 2 1 1 1
"""
system = build_system(parse_pw_input(TEXT))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
t0 = time.time()
r = relax_sublattice_angle(system, pseudos, [1], axis=(0, 0, 1), step=np.radians(20),
                           torque_tol=1e-4, max_steps=max_steps, conv_thr=1e-9,
                           mixing_mode="adaptive", mixing_beta=0.05, max_iterations=400)
print(f"soc={soc} converged={r.converged} angle={np.degrees(r.angle):.4f} deg "
      f"torque={r.torque:.2e} E={r.energy:.10f} {time.time() - t0:.0f}s", flush=True)
for phi, energy, torque in r.history:
    print(f"  phi={np.degrees(phi):9.4f}  E={energy:.10f}  dE/dphi={torque:+.6f}")
(p0, e0, g0), (p1, e1, g1) = r.history[:2]
print(f"trapezoid: dE = {e1 - e0:.8f} Ry, mean torque x dphi = "
      f"{0.5 * (g0 + g1) * (p1 - p0):.8f} Ry")
m = np.asarray(r.result.site_moments)
print("final moments", np.round(m, 4).tolist(), "lengths",
      np.round(np.linalg.norm(m, axis=1), 4).tolist())
print("final fields", np.asarray(r.result.magnetic_field.atomic).tolist())
