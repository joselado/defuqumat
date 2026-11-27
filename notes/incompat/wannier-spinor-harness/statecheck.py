"""Does the fixed-density solve that run_wannier uses rebuild a magnetic spinor potential?

Solve at the SCF's own k-points with the same source as run_wannier (``_source``, the
converged density with its magnetization) and compare with ``result.eigenvalues``.

usage: statecheck.py ni     (Ni, lspinorb, moment along z: data/wannier/ni-soc/ni.scf)
       statecheck.py tilt   (Ni, no coupling, moment at theta = 60, phi = 30 degrees)
"""
import dataclasses
import sys
import time

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)
import numpy as np

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.topology import _source

PSEUDO = "/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a3ff38f5f500f8b16/tests/data/pseudo"
TILT = f"""&control
 calculation='scf'
/
&system
 ibrav=2, celldm(1)=6.65, nat=1, ntyp=1, ecutwfc=40.0,
 occupations='smearing', smearing='mv', degauss=0.02,
 noncolin=.true., starting_magnetization(1)=0.4, angle1(1)=60.0, angle2(1)=30.0
/
&electrons
 conv_thr=1.0d-12, mixing_beta=0.3
/
ATOMIC_SPECIES
 Ni 58.69 Ni.pbe-nc-sg15.UPF
ATOMIC_POSITIONS {{crystal}}
 Ni 0.0 0.0 0.0
K_POINTS {{automatic}}
 4 4 4 0 0 0
"""

case = sys.argv[1]
t0 = time.time()
if case == "ni":
    calc = Calculator.from_file(
        "/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad/wsp/data/wannier/ni-soc/ni.scf",
        pseudo_dir=PSEUDO)
else:
    calc = Calculator.from_text(TILT, pseudo_dir=PSEUDO)
res = calc.get_scf()
m = np.asarray(res.density)
print(f"SCF {time.time() - t0:.0f} s, E = {float(res.total_energy):.10f} Ry, density {m.shape}, "
      f"total m (cell mean x volume) = "
      f"{np.array2string(m[1:].mean(axis=(1, 2, 3)) * float(calc.system.cell.volume), precision=6)}")
scf_e = np.asarray(res.eigenvalues) * RY_TO_EV  # (nk, nbnd)
nb = scf_e.shape[1]
points = np.asarray(calc.system.kpoints.crystal(calc.system.cell))
src = dataclasses.replace(_source(calc.system, calc.pseudos, res.density, nb - 4, nb, 1e-12, None,
                                  calculation=calc.calculation), gap_tol=0.0)
fixed = np.asarray(src.states(points).energies) * RY_TO_EV
nc = nb - 4
d = np.abs(fixed[:, :nc] - scf_e[:, :nc])
print(f"{len(points)} k-points, bands 1..{nc}: max |fixed-density - SCF| = {d.max():.3e} eV, "
      f"mean {d.mean():.3e} eV; per band max: {np.array2string(d.max(axis=0), precision=1)}")
print(f"total {time.time() - t0:.0f} s")
