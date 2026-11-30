"""Review of Stage 8b: the two routes on silicon's usual grid, 4x4x4 shifted by (1, 1, 1).

The 64 points of the shifted grid are not mapped onto themselves by the 48
operations (their star has 256), so the ``nosym`` twin of the finite route sums
another set than the symmetric run does. 16 Ry, conv_thr 1e-12, as the slow test.
"""
import sys

import numpy as np

import defuqumat
from defuqumat import Calculator

print("defuqumat from", defuqumat.__file__, flush=True)
PSEUDO = sys.argv[1] if len(sys.argv) > 1 else "tests/data/pseudo"
for shift in ((1, 1, 1), (0, 0, 0)):
    calc = Calculator.from_keywords(
        lattice="fcc", a=5.43, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
        pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir=PSEUDO, ecut=16.0 * 13.605693122994,
        kmesh=(4, 4, 4), kshift=shift, qe={"electrons": {"conv_thr": 1e-12}})
    calc.get_scf()
    linear = calc.get_phonons()
    finite = calc.get_phonons(method="finite")
    print(f"4x4x4 shift {shift}: {len(np.asarray(calc.system.kpoints.weights))} k-points "
          f"with symmetry, displaced runs on {finite.nks}", flush=True)
    print(f"   linear optical {linear.frequencies[3:].mean():.4f}, finite "
          f"{finite.frequencies[3:].mean():.4f} cm^-1, max |dPhi| "
          f"{np.abs(finite.matrix - linear.matrix).max():.3e} Ry/bohr^2, max centre force "
          f"{np.abs(finite.centre_forces).max():.3e} Ry/bohr", flush=True)
