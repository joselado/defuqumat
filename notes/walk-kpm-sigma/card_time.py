"""Warm time and device peak of one KPM conductivity at the card's own dials (D22, P227).

Usage::

    PYTHONPATH=<checkout> python3 notes/walk-kpm-sigma/card_time.py <label> <memory|speed|kbatch=N> [n] [repeats] [whole] [N]

Eight-atom cubic silicon at 30 Ry on the whole ``n x n x n`` grid (default 3, 27
k-points) at the starting density, three directions, N = 64, two random vectors,
the control variate on. ``memory`` and ``speed`` are the two memory modes at
their own dials (``'fit'`` and the whole axis); ``kbatch=N`` forces a k-chunk on
the memory mode; ``bandsplit[=B]`` sets ``band_batch = B`` (8), so the k dial is the
memory preset's, one k-point on a card, the default path of a cell whose band
block is split. A fifth argument ``whole`` passes ``walk_k=False`` (this
branch only), the whole route as the reference; a sixth sets N. On a CPU
(``JAX_PLATFORMS=cpu``) the same script times the two routes at the CPU's dial of
one k-point. One call pays the compile, then ``repeats`` (default 3) warm
calls are timed and their median printed, with every count that fixes the work
(the k-points, N, R, the directions) and the resolved dials, so two arms are
comparable only when those agree. The device peak is ``peak_bytes_in_use`` of
``memory_stats()`` after all calls, the compile's included. Runs on whichever
code ``PYTHONPATH`` points at: the master arm has no ``walk_k`` and no
``table_chunk``, so neither is read.
"""

from __future__ import annotations

import statistics
import sys
import time
import warnings
from pathlib import Path


def main():
    label, dial = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    whole_route = len(sys.argv) > 5 and sys.argv[5] == "whole"
    n_moments = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    import jax

    import defuqumat
    from defuqumat import Calculator
    from defuqumat.batching import resolve_k_batch
    from defuqumat.kpm import conductivity
    from defuqumat.kpm.traces import whole_grid_calculation
    from defuqumat.units import RY_TO_EV

    print("defuqumat", defuqumat.__file__, "devices", jax.devices(), flush=True)
    root = Path(defuqumat.__file__).parents[1]
    options = {}
    if dial == "speed":
        options["memory_mode"] = "speed"
    elif dial == "memory":
        options["memory_mode"] = "memory"
    elif dial.startswith("bandsplit"):
        # a band block split by hand: resolve_k_batch_for then gives the memory
        # preset's dial, one k-point on a card, the path a large cell takes
        options["memory_mode"] = "memory"
        options["band_batch"] = int(dial.split("=")[1]) if "=" in dial else 8
    else:
        options["memory_mode"] = "memory"
        options["k_batch"] = int(dial.split("=")[1])
    calc = Calculator.from_keywords(
        pseudo_dir=root / "tests" / "data" / "pseudo", announce=False,
        lattice="cubic", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
        atoms=[("Si", p) for p in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                   (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
                                   (.75, .75, .25)]],
        ecut=30.0 * RY_TO_EV, kmesh=(n, n, n), **options)
    calculation = calc.calculation
    density = calculation.starting_density()
    whole = whole_grid_calculation(calculation)
    batch = resolve_k_batch(whole.k_batch)
    chunk = (conductivity.table_chunk(whole, batch, not whole_route, ndir=3,
                                      n_moments=n_moments, variate=True)
             if hasattr(conductivity, "table_chunk") else "n/a (master)")
    print(f"label {label} dial {dial} memory_mode {whole.memory_mode} k_batch {whole.k_batch} "
          f"resolved {batch} table_chunk {chunk} projectors {whole.projector_storage} "
          f"nk {whole.system.kpoints.nk} npwx {whole.basis.planewaves.npwx} "
          f"nkb {whole.projectors.nkb}", flush=True)
    kwargs = dict(calculation=calculation, directions=("x", "y", "z"), n_moments=n_moments,
                  n_random=2, window=0.4, delta_e=0.01, fermi_energy=0.3)
    if whole_route:
        kwargs["walk_k"] = False
    times, sigma = [], None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(repeats + 1):
            start = time.perf_counter()
            result = conductivity.run_kpm_conductivity(calc.system, calc.pseudos, density,
                                                       **kwargs)
            elapsed = time.perf_counter() - start
            print(f"  call {i} {elapsed:.3f} s{' (compile, not counted)' if i == 0 else ''}",
                  flush=True)
            if i:
                times.append(elapsed)
            sigma = result.sigma
    stats = jax.devices()[0].memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    import numpy as np

    print(f"RESULT label={label} dial={dial} whole_route={whole_route} nk={whole.system.kpoints.nk} N={result.n_moments} "
          f"R={result.n_random} ndir=3 median={statistics.median(times):.3f}s "
          f"times={','.join(f'{t:.3f}' for t in times)} "
          f"peak_device_MiB={'n/a' if peak is None else f'{peak / 2**20:.1f}'} "
          f"sigma_xx_sum={float(np.sum(np.abs(sigma[:, 0, 0]))):.12e}", flush=True)


if __name__ == "__main__":
    main()
