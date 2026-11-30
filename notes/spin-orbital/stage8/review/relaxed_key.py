"""Review of Stage 8a, finding 5: does ``relaxed()`` see that the start of the relaxation changed?

The AlAs + U cell of ``test_relax_carries_ns.py``. ``relaxed()`` with no
cached ground state, then ``get_scf(starting_ns=seed)``, then ``relaxed()``
again: does the second call run a relaxation (which would start from the cached
``ns``), or return the first? And a ``starting_ns`` handed to the finite route.
"""
import sys

import numpy as np

import defuqumat
import defuqumat.workflows.relax as relax_module
from defuqumat import Calculator

print("defuqumat from", defuqumat.__file__, flush=True)
PSEUDO = sys.argv[1] if len(sys.argv) > 1 else "tests/data/pseudo"
calc = Calculator.from_keywords(
    lattice="fcc", a=5.596, atoms=[("Al", (0, 0, 0)), ("As", (0.26, 0.25, 0.25))],
    pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"}, pseudo_dir=PSEUDO,
    ecut=136.0, kmesh=(2, 2, 2), hubbard={"U": {"As-4p": 3.0}},
    qe={"control": {"calculation": "relax"}, "system": {"nosym": True},
        "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.7}})
starts = []
real = relax_module.run_scf


def recording(*args, **kwargs):
    starts.append(kwargs.get("starting_ns"))
    return real(*args, **kwargs)


relax_module.run_scf = recording
calc.relaxed()
print(f"relaxed() with no cached state: {len(starts)} SCFs of the relaxation, step 1 from "
      f"{'init_ns' if starts[0] is None else 'an ns'}", flush=True)
seed = np.array(calc.calculation.starting_ns())
seed[:, 0] *= 0.9
calc.get_scf(starting_ns=seed)
before = len(starts)
calc.relaxed()
print(f"get_scf(starting_ns=seed), then relaxed() again: {len(starts) - before} new SCFs of a "
      "relaxation (0 means the first relaxation was returned)", flush=True)
before = len(starts)
calc.get_relax()
print(f"get_relax() at the same point: step 1 from "
      f"{'init_ns' if starts[before] is None else 'the cached ns'}", flush=True)
try:
    calc.get_phonons(method="finite", starting_ns=seed)
    print("get_phonons(method='finite', starting_ns=seed): ran", flush=True)
except Exception as error:  # noqa: BLE001
    print(f"get_phonons(method='finite', starting_ns=seed): {type(error).__name__}: "
          f"{str(error)[:160]}", flush=True)
