"""Review of Stage 8a: the numbers behind the bounds of ``test_relax_carries_ns.py``.

The AlAs cell of that test (U on As 4p, the As moved by 0.01), two ionic steps
from a seed: the ``ns`` distance of each step, which the test bounds by 0.02 for
the second step. Also the opt-out of the cached start, ``starting_ns=None``.
"""
import sys

import numpy as np

import defuqumat
import defuqumat.workflows.relax as relax_module
from defuqumat import Calculator

print("defuqumat from", defuqumat.__file__, flush=True)
PSEUDO = sys.argv[1] if len(sys.argv) > 1 else "tests/data/pseudo"


def alas():
    return Calculator.from_keywords(
        lattice="fcc", a=5.596, atoms=[("Al", (0, 0, 0)), ("As", (0.26, 0.25, 0.25))],
        pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"}, pseudo_dir=PSEUDO,
        ecut=136.0, kmesh=(2, 2, 2), hubbard={"U": {"As-4p": 3.0}},
        qe={"control": {"calculation": "relax"}, "system": {"nosym": True},
            "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.7}})


calc = alas()
seed = np.array(calc.calculation.starting_ns())
seed[:, 0] *= 0.9
relax = calc.get_relax(nstep=2, starting_ns=seed)
for index, step in enumerate(relax.steps, 1):
    print(f"step {index}: |dns| {step.ns_distance_from_start}", flush=True)

seen = []
real = relax_module.run_scf


def recording(*args, **kwargs):
    seen.append(kwargs.get("starting_ns"))
    return real(*args, **kwargs)


relax_module.run_scf = recording
calc = alas()
scf = calc.get_scf(starting_ns=seed)
calc.get_relax(nstep=1, starting_ns=None)
print("cached state, get_relax(starting_ns=None): step 1 started from",
      "init_ns (None)" if seen[0] is None else "an ns", flush=True)
seen.clear()
calc.get_relax(nstep=1)
print("cached state, get_relax(): step 1 started from the cached ns:",
      seen[0] is not None and bool(np.array_equal(np.asarray(seen[0]), np.asarray(scf.ns))),
      flush=True)
