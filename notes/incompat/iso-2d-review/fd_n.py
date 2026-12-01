"""Our energies of the four N z displacements, for the central difference of finding 1.

Usage: python fd_n.py <dir with rv-nz{p1,m1,p2,m2}.in and the datasets>
"""
import sys
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator

d = Path(sys.argv[1])
e = {}
for tag in ("p1", "m1", "p2", "m2"):
    r = Calculator.from_file(d / f"rv-nz{tag}.in", pseudo_dir=d).get_scf()
    e[tag] = float(r.total_energy)
    print(tag, f"{e[tag]:.12f}", r.converged, flush=True)
for h, (p, m) in ((0.01, ("p1", "m1")), (0.02, ("p2", "m2"))):
    print(f"h = {h}: -dE/dz(N) = {-(e[p] - e[m]) / (2 * h):.8f} Ry/bohr", flush=True)
