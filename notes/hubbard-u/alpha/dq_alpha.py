"""defuqumat side of the ALPHA check on FeO: ground state, then restarts with ALPHA on Fe1.

Prints the total energy, the traces of the first iteration and the converged traces.
"""
import json
import os
import sys
import time

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.scf.driver import run_scf

here = os.path.dirname(os.path.abspath(__file__))
out = {}
t0 = time.time()
gs_calc = Calculator.from_file(os.path.join(here, "dq-gs.in"))
gs = gs_calc.get_scf(conv_thr=1e-11)
print("gs", gs.converged, gs.iterations, f"{gs.total_energy:.10f}", round(time.time() - t0, 1), "s", flush=True)
out["gs"] = {"energy": gs.total_energy, "traces": {str(k): list(v) for k, v in gs.hubbard_occupations.items()},
             "iterations": gs.iterations}
for tag in sys.argv[1:]:
    t0 = time.time()
    calc = Calculator.from_file(os.path.join(here, f"dq-{tag}.in"))
    res = run_scf(calc.system, calc.pseudos, calculation=calc.calculation, starting_from=gs,
                  conv_thr=1e-11, diago_thr_init=1e-10, mixing_mode="plain", mixing_beta=0.3,
                  max_iterations=200)
    first = res.history[0]["hubbard_traces"]
    print(tag, res.converged, res.iterations, f"{res.total_energy:.10f}", round(time.time() - t0, 1), "s")
    print("  first", first)
    print("  final", {k: v for k, v in res.hubbard_occupations.items()}, flush=True)
    out[tag] = {"energy": res.total_energy, "first": first,
                "final": {str(k): list(v) for k, v in res.hubbard_occupations.items()},
                "iterations": res.iterations, "eth": res.energy_terms.get("hubbard")}
json.dump(out, open(os.path.join(here, "dq_alpha.json"), "w"), indent=1, default=float)
