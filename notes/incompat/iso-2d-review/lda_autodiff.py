"""Autodiff and analytic final forces on the LDA variant, against pw.x (finding 3's bound).

Usage: python lda_autodiff.py <dir with rv-lda.in and the datasets> <pw-rv-lda.out>
"""
import sys
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator

d, out = Path(sys.argv[1]), Path(sys.argv[2])
calc = Calculator.from_file(d / "rv-lda.in", pseudo_dir=d)
calc.get_scf()
rows = out.read_text().split("Forces acting on atoms (cartesian axes, Ry/au):")[1].splitlines()[2:4]
pw = np.array([[float(x) for x in r.split("=")[1].split()] for r in rows])
for method in ("autodiff", "analytic"):
    f = np.asarray(calc.get_forces(method=method).forces)
    print(f"{method}: max |F - pw.x| = {np.abs(f - pw).max():.2e} Ry/bohr", flush=True)
