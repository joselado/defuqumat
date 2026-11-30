"""Finding 1 of REVIEW.md after the fix: silicon at 12 Ry, 2x2x2, unshifted and shifted.

The numbers behind tests/unit/test_finite_phonons.py's two silicon tests.
"""
import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

PSEUDO = defuqumat.__file__.rsplit("/defuqumat/", 1)[0] + "/tests/data/pseudo"
print("defuqumat from", defuqumat.__file__, flush=True)
for shift in ((0, 0, 0), (1, 1, 1)):
    calc = Calculator.from_keywords(
        lattice="fcc", a=10.20 * 0.529177210903,
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
        pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir=PSEUDO, ecut=12.0 * RY_TO_EV,
        kmesh=(2, 2, 2), kshift=shift, qe={"electrons": {"conv_thr": 1e-12}}, announce=False)
    calc.get_scf()
    finite = calc.get_phonons(method="finite")
    linear = calc.get_phonons()
    print(f"shift {shift}: nks {finite.nks}, centre |F| {np.abs(finite.centre_forces).max():.2e}, "
          f"optical {np.round(finite.frequencies[3:], 3).tolist()} against "
          f"{np.round(linear.frequencies[3:], 3).tolist()}, max|dPhi| "
          f"{np.abs(finite.matrix - linear.matrix).max():.2e}, sum over the force index "
          f"{np.abs(finite.matrix.sum(axis=2)).max():.2e}", flush=True)
