"""Review of Stage 8b, finding 4: what a fast test with real SCFs would read, in two arms.

Silicon at 12 Ry on the unshifted 2x2x2 grid, with symmetry (7 SCFs). Run once
on the branch and once on a scratch copy where the differences are taken of the
forces after ``sumfor``. The numbers a test could assert: the distance from the
linear response, and the sum of the matrix over the force index, which is zero
to round-off when the forces sum to zero by construction.
"""
import sys
import time

import numpy as np

import defuqumat
from defuqumat import Calculator

print("defuqumat from", "the branch" if "spin-orbital-lattice" in defuqumat.__file__
      else "the scratch copy with the mutation", flush=True)
PSEUDO = sys.argv[1]
calc = Calculator.from_keywords(
    lattice="fcc", a=10.2 * 0.529177210903,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir=PSEUDO, ecut=12.0 * 13.605693122994,
    kmesh=(2, 2, 2), masses={"Si": 28.086}, qe={"electrons": {"conv_thr": 1e-12}})
calc.get_scf()
linear = calc.get_phonons()
t = time.time()
finite = calc.get_phonons(method="finite")
wall = time.time() - t
print(f"finite route {wall:.0f} s, displaced atoms {finite.displaced_atoms}, nks {finite.nks}, "
      f"max centre force {np.abs(finite.centre_forces).max():.1e}", flush=True)
print(f"max |Phi - Phi_linear| {np.abs(finite.matrix - linear.matrix).max():.3e} Ry/bohr^2; "
      f"optical {finite.frequencies[3:].mean():.3f} against {linear.frequencies[3:].mean():.3f}; "
      f"acoustic {np.round(finite.frequencies[:3], 3).tolist()} against "
      f"{np.round(linear.frequencies[:3], 3).tolist()} cm^-1", flush=True)
print(f"max |sum_b Phi_(a i)(b j)| = {np.abs(finite.matrix.sum(axis=2)).max():.3e} Ry/bohr^2 "
      f"(linear response: {np.abs(linear.matrix.sum(axis=2)).max():.3e})", flush=True)
