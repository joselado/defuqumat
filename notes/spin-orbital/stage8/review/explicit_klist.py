"""Review of Stage 8b: what k-set do the displaced runs get from an explicit k list?

Silicon of ``test-suite/pw_scf/scf.in`` (two special points, the wedge of the
lattice's group, 12 Ry). ``System.without_symmetry`` keeps an explicit list as
written, so the ``nosym`` twin sums the wedge with no completion. Part 1 counts
the points; part 2 runs the phonons by both routes on that input and on the
automatic grid whose wedge the two points are (2x2x2 shifted).
Usage: explicit_klist.py [count|run]
"""
import sys

import numpy as np

import defuqumat
from defuqumat import Calculator

print("defuqumat from", defuqumat.__file__, flush=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "count"
PSEUDO = sys.argv[2] if len(sys.argv) > 2 else "tests/data/pseudo"
A = 10.2 * 0.529177210903
INPUT = """ &control
    calculation = 'scf'
 /
 &system
    ibrav=2, celldm(1) =10.20, nat=2, ntyp=1, ecutwfc=12.0
 /
 &electrons
    conv_thr = 1e-12
 /
ATOMIC_SPECIES
 Si  28.086  Si.pz-vbc.UPF
ATOMIC_POSITIONS (alat)
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS
  2
   0.250000  0.250000  0.250000   1.00
   0.250000  0.250000  0.750000   3.00
"""


def silicon(explicit):
    if explicit:
        import tempfile, os
        path = os.path.join(tempfile.mkdtemp(), "si-list.in")
        open(path, "w").write(INPUT)
        return Calculator.from_file(path, pseudo_dir=PSEUDO)
    return Calculator.from_keywords(
        lattice="fcc", a=A, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
        pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir=PSEUDO, ecut=12.0 * 13.605693122994,
        kmesh=(2, 2, 2), kshift=(1, 1, 1), masses={"Si": 28.086},
        qe={"electrons": {"conv_thr": 1e-12}})


for explicit in (True, False):
    calc = silicon(explicit)
    name = "explicit list" if explicit else "automatic 2x2x2 shifted"
    whole = calc.system.without_symmetry()
    print(f"{name}: {calc.calculation.symmetries.nsym} operations, "
          f"{len(np.asarray(calc.system.kpoints.weights))} k-points with symmetry, "
          f"{len(np.asarray(whole.kpoints.weights))} from without_symmetry(), weights "
          f"{np.round(np.asarray(whole.kpoints.weights), 4).tolist()[:4]}", flush=True)
    if MODE != "run":
        continue
    calc.get_scf()
    linear = calc.get_phonons()
    finite = calc.get_phonons(method="finite")
    print(f"   linear   optical {np.round(linear.frequencies[3:], 3).tolist()} acoustic "
          f"{np.round(linear.frequencies[:3], 3).tolist()}", flush=True)
    print(f"   finite   optical {np.round(finite.frequencies[3:], 3).tolist()} acoustic "
          f"{np.round(finite.frequencies[:3], 3).tolist()}", flush=True)
    print(f"   max |Phi_finite - Phi_linear| {np.abs(finite.matrix - linear.matrix).max():.3e} "
          f"Ry/bohr^2, nks of the displaced runs {finite.nks}, max centre force "
          f"{np.abs(finite.centre_forces).max():.3e} Ry/bohr, asymmetry {finite.asymmetry:.2e}",
          flush=True)
