"""I131 second read: each Hubbard refusal of the force theorem fires, by name.

The clauses the fast tests do not reach (a J, Hubbard_alpha, Hubbard_beta, an
orbital constraint, a tensor-moment constraint) are set on the measured input
with ``dataclasses.replace`` and handed to the force theorem's own guard. No SCF.
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defuqumat
from check_guard import base, system_of  # noqa: E402
from defuqumat.workflows import anisotropy as A

system, pseudos = system_of(base)
hub = system.hubbard
name, n, l, u, j0, alpha, beta = hub.parameters[0]
cases = {
    "J (full)": dict(full=((name, 0.05, 0.0, 0.0, 0.0),)),
    "J0": dict(parameters=((name, n, l, u, 0.03, 0.0, 0.0),)),
    "Hubbard_alpha": dict(parameters=((name, n, l, u, 0.0, 0.02, 0.0),)),
    "Hubbard_beta": dict(parameters=((name, n, l, u, 0.0, 0.0, 0.02),)),
    "orbital constraint": dict(orbital_constraints=((0, 0, (1.0,), (0.0,), 0.1, 1.0, None, None),)),
    "tensor moment": dict(tensor_moments=((name, 3, 2, 0, 1, 1, 0, 0.1),)),
}
for label, change in cases.items():
    s = dataclasses.replace(system, hubbard=dataclasses.replace(hub, **change))
    try:
        A._refuse_system(s, pseudos, ns=np.zeros((4, 1, 5, 5), complex), carries_ns=True)
        print(f"{label:20s} PASSES the guard")
    except NotImplementedError as exc:
        print(f"{label:20s} refused: {str(exc)[:80]}")
