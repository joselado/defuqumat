"""Item 2: ``starting_from`` between two spirals, the transport against the old copy.

``python start_from.py <cell>`` with ``cell`` one of ``h_u``, ``o2_paw``, ``o2_paw_u``.

The state converged at q = 0.25 starts the run at q' = 0.31 in two ways:

* transport: ``starting_from=result`` as the code now does it
  (``continued_state`` carries density, ``becsum`` and ``ns``), wavefunctions off;
* copy: the same three objects as converged at q, which is what
  ``starting_from`` did before (``scf/continuation.py``, "with no phase").

Reported: the iterations, the final energy of each against a cold run at q',
and the first ``dr2``, which says how far each start is from self-consistent.
On a cell with two solutions the final energies also say which one each start
reached.
"""
import sys
import warnings

import numpy as np

import stage6
from defuqumat.scf.continuation import continued_state
from defuqumat.scf.driver import Calculation

CELL = sys.argv[1]
TEXT = getattr(stage6, CELL)
Q, QP = 0.25, 0.31
CONV = 1e-11 if CELL == "h_u" else 1e-10
OPTIONS = dict(conv_thr=CONV, mixing_beta=0.3, max_iterations=400)
# The oxygen chain with a U at mixing_beta = 0.3 did not converge in 400 iterations from either
# start (10 mRy above the converged state); the default mixing converged it in 122 (Stage 0).
if CELL == "o2_paw_u":
    OPTIONS.pop("mixing_beta")

if __name__ == "__main__":
    _, _, a, s = stage6.scf(TEXT(Q), **OPTIONS)
    print(f"{CELL}: SCF at q = {Q}: it={a.iterations} E={a.total_energy:.10f} {s:.0f}s", flush=True)
    _, _, cold, s = stage6.scf(TEXT(QP), **OPTIONS)
    print(f"cold at q' = {QP}: it={cold.iterations} E={cold.total_energy:.10f} {s:.0f}s", flush=True)
    system, pseudos = stage6.build(TEXT(QP))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = continued_state(a, Calculation(system, pseudos), wavefunctions=False)
    assert state.transport is not None
    arms = {"transport": dict(starting_from=state),
            "copy": {f"starting_{k}": v for k, v in stage6.copied(a).items()}}
    for name, start in arms.items():
        _, _, r, s = stage6.scf(TEXT(QP), **{k: v for k, v in start.items() if v is not None},
                                **OPTIONS)
        first = r.history[0]["accuracy"] if r.history else float("nan")
        print(f"   {name:9s} it={r.iterations:3d} converged={r.converged} "
              f"E - E_cold = {r.total_energy - cold.total_energy:+.3e} first dr2 = {first:.2e} "
              f"{s:.0f}s", flush=True)
