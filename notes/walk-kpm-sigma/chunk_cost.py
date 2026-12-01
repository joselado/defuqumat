"""Where a chunk of the walk spends its time, outside the recursion (P227).

Usage::

    PYTHONPATH=<checkout> python3 notes/walk-kpm-sigma/chunk_cost.py [chunk] [n]

The same cell as ``card_time.py`` (eight-atom silicon, 30 Ry, the whole ``n^3``
grid, three directions). For each chunk of ``chunk`` k-points, warm (a first
pass over every chunk is not timed): ``at_rows`` with ``restricted_hamiltonians``,
``velocity_tangents`` on the chunk, and ``atomic_orbitals`` of the chunk, each
closed with ``block_until_ready``. Prints the medians over the chunks and the
same three on the whole grid once, for the whole route's share.
"""

from __future__ import annotations

import statistics
import sys
import time
import warnings
from pathlib import Path


def main():
    chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    import jax
    import numpy as np

    import defuqumat
    from defuqumat import Calculator
    from defuqumat.batching import k_chunks
    from defuqumat.kpm.conductivity import velocity_tangents
    from defuqumat.kpm.traces import whole_grid_calculation
    from defuqumat.projwfc.projections import atomic_orbitals
    from defuqumat.units import RY_TO_EV
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    print("defuqumat", defuqumat.__file__, jax.devices(), flush=True)
    root = Path(defuqumat.__file__).parents[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_keywords(
            pseudo_dir=root / "tests" / "data" / "pseudo", announce=False,
            lattice="cubic", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
            atoms=[("Si", p) for p in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                       (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
                                       (.75, .75, .25)]],
            ecut=30.0 * RY_TO_EV, kmesh=(n, n, n), memory_mode="memory")
        whole = whole_grid_calculation(calc.calculation)
        hamiltonians = fixed_density_hamiltonians(whole, whole.starting_density())
    vectors = np.eye(3)
    ready = jax.block_until_ready

    def timed(f):
        start = time.perf_counter()
        out = ready(f())
        return out, time.perf_counter() - start

    for attempt in range(2):
        cost = {"rows": [], "tables": [], "orbitals": []}
        for rows, _ in k_chunks(whole.system.kpoints.nk, chunk):
            (sub, local), t = timed(lambda: (lambda s: (s, s.restricted_hamiltonians(
                hamiltonians)))(whole.at_rows(rows)))
            cost["rows"].append(t)
            _, t = timed(lambda: velocity_tangents(sub, local, vectors))
            cost["tables"].append(t)
            _, t = timed(lambda: atomic_orbitals(sub))
            cost["orbitals"].append(t)
        if attempt:
            nchunks = len(cost["rows"])
            print(f"chunk {chunk}: {nchunks} chunks; median per chunk " + ", ".join(
                f"{k} {statistics.median(v):.3f} s" for k, v in cost.items())
                + "; summed " + ", ".join(f"{k} {sum(v):.3f} s" for k, v in cost.items()),
                flush=True)
    for attempt in range(2):
        _, tables = timed(lambda: velocity_tangents(whole, hamiltonians, vectors))
        _, orbitals = timed(lambda: atomic_orbitals(whole))
    print(f"whole grid: tables {tables:.3f} s, orbitals {orbitals:.3f} s", flush=True)


if __name__ == "__main__":
    main()
