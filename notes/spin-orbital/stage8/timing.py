"""The timing pair of the finite route: the guide's silicon, the second call timed.

``get_phonons(method="finite")`` twice on one calculator; the first call pays
the compilation, the second is the measurement (PERFORMANCE.md's rule). The
linear response the same way. pw.x on the same twelve cells is pwx_timing.py.
"""
import time

import numpy as np

from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903
a = 10.20 * bohr
silicon = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, masses={"Si": 28.086},
    pseudo_dir="tests/data/pseudo", ecut=18.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"system": {"nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
silicon.get_scf()
for name, call in (("finite", lambda: silicon.get_phonons(method="finite")),
                   ("linear", lambda: silicon.get_phonons())):
    for attempt in (1, 2, 3):
        t = time.time()
        ph = call()
        print(f"{name} call {attempt}: {time.time() - t:.1f} s, optical "
              f"{np.round(ph.frequencies[3:], 3).tolist()}", flush=True)
    if name == "finite":
        print(f"   runs {len(ph.runs)}, SCF iterations {sum(r.iterations for r in ph.runs)}",
              flush=True)
