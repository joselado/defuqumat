"""One recursion call on a chunk against its share of the whole call (P227).

Usage::

    PYTHONPATH=<checkout> python3 notes/walk-kpm-sigma/call_cost.py [chunk] [n] [N]

The cell of ``card_time.py``, no variate. Times, warm and with
``block_until_ready``: ``conductivity_sums`` on the chunk's tables and the
restricted Hamiltonian (5 calls on the first chunk, median), and
``conductivity_sums`` on the whole grid at the same inner chunk (3 calls,
median), divided by the number of chunks. A per-call overhead shows as the first
above the second.
"""

from __future__ import annotations

import statistics
import sys
import time
import warnings
from pathlib import Path


def main():
    chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    n_moments = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    import jax
    import jax.numpy as jnp
    import numpy as np

    import defuqumat
    from defuqumat import Calculator
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.conductivity import conductivity_sums, moment_chunk, velocity_tangents
    from defuqumat.kpm.traces import whole_grid_calculation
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
    centre, half, _ = spectral_interval(hamiltonians)
    vectors = np.eye(3)
    key = jax.random.PRNGKey(0)
    nk = whole.system.kpoints.nk
    weights = np.asarray(whole.system.kpoints.weights)

    def median_time(f, repeats):
        jax.block_until_ready(f())
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(f())
            times.append(time.perf_counter() - start)
        return statistics.median(times)

    rows = np.arange(chunk)
    sub = whole.at_rows(rows)
    local = sub.restricted_hamiltonians(hamiltonians)
    moving, tangents = velocity_tangents(sub, local, vectors)
    inner = moment_chunk(chunk, chunk, 3, n_moments, 16)
    one = median_time(lambda: conductivity_sums(
        local[0], moving[0], tuple(t[0] for t in tangents), centre, half, key,
        jnp.asarray(weights[rows]), jnp.asarray(rows), n_moments, 2, k_batch=inner), 5)
    moving, tangents = velocity_tangents(whole, hamiltonians, vectors)
    every = median_time(lambda: conductivity_sums(
        hamiltonians[0], moving[0], tuple(t[0] for t in tangents), centre, half, key,
        jnp.asarray(weights), jnp.arange(nk), n_moments, 2,
        k_batch=chunk if chunk < nk else None), 3)
    print(f"chunk {chunk}: one chunk call {one:.4f} s, whole call {every:.4f} s = "
          f"{every * chunk / nk:.4f} s per chunk's share; ratio {one / (every * chunk / nk):.3f}",
          flush=True)


if __name__ == "__main__":
    main()
