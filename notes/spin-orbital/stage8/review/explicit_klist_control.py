"""Review of Stage 8b, the controls of ``explicit_klist.py``.

(c) silicon on the unshifted 2x2x2 grid, which the 48 operations map onto
itself: the ``nosym`` twin is then the same sum, and the two routes should meet.
(d) silicon under ``nosym`` on the 32 points that are the star of the two
special points (the set the symmetric run of the shifted 2x2x2 grid sums by
symmetrisation): the finite route on this set should meet the linear response
of the symmetric run, 525.76 cm^-1, where the 8-point twin read 527.55.
"""
import itertools
import os
import sys
import tempfile

import numpy as np

import defuqumat
from defuqumat import Calculator

print("defuqumat from", defuqumat.__file__, flush=True)
PSEUDO = sys.argv[1] if len(sys.argv) > 1 else "tests/data/pseudo"
A = 10.2 * 0.529177210903


def report(name, calc):
    calc.get_scf()
    linear = calc.get_phonons()
    finite = calc.get_phonons(method="finite")
    print(f"{name}: {calc.calculation.symmetries.nsym} operations, use_symmetry "
          f"{calc.calculation.use_symmetry}, {len(np.asarray(calc.system.kpoints.weights))} "
          f"k-points, displaced runs on {finite.nks}, atoms displaced {finite.displaced_atoms}",
          flush=True)
    print(f"   linear   optical {np.round(linear.frequencies[3:], 3).tolist()} acoustic "
          f"{np.round(linear.frequencies[:3], 3).tolist()}", flush=True)
    print(f"   finite   optical {np.round(finite.frequencies[3:], 3).tolist()} acoustic "
          f"{np.round(finite.frequencies[:3], 3).tolist()}", flush=True)
    print(f"   max |Phi_finite - Phi_linear| {np.abs(finite.matrix - linear.matrix).max():.3e} "
          f"Ry/bohr^2, max centre force {np.abs(finite.centre_forces).max():.3e} Ry/bohr",
          flush=True)


report("(c) automatic 2x2x2 unshifted", Calculator.from_keywords(
    lattice="fcc", a=A, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir=PSEUDO, ecut=12.0 * 13.605693122994,
    kmesh=(2, 2, 2), masses={"Si": 28.086}, qe={"electrons": {"conv_thr": 1e-12}}))

star = set()
for base in ((0.25, 0.25, 0.25), (0.25, 0.25, 0.75)):
    for perm in itertools.permutations(base):
        for signs in itertools.product((1, -1), repeat=3):
            star.add(tuple(s * c for s, c in zip(signs, perm)))
star = sorted(star)
assert len(star) == 32
rows = "\n".join(f"   {k[0]:9.6f} {k[1]:9.6f} {k[2]:9.6f}   1.0" for k in star)
text = f""" &control
    calculation = 'scf'
 /
 &system
    ibrav=2, celldm(1) =10.20, nat=2, ntyp=1, ecutwfc=12.0, nosym=.true., noinv=.true.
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
  32
{rows}
"""
path = os.path.join(tempfile.mkdtemp(), "si-star.in")
open(path, "w").write(text)
report("(d) nosym, the 32-point star of the two special points",
       Calculator.from_file(path, pseudo_dir=PSEUDO))
