"""Walked against whole, the two arms alternating in one process, warm (P227).

Usage::

    PYTHONPATH=<checkout> python3 notes/walk-kpm-sigma/cpu_pair.py [n] [ecut_ry] [N] [repeats]

Eight-atom cubic silicon on the whole ``n^3`` grid at the starting density, three
directions, two random vectors, the control variate on, at the run's own k dial
(one k-point on a CPU). One call of each arm pays the compile; then the arms
alternate ``repeats`` times, so both see the same cores and the same load (this
workstation has two kinds of core). Prints each time and the medians.
"""

from __future__ import annotations

import statistics
import sys
import time
import warnings
from pathlib import Path


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ecut_ry = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    n_moments = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    import numpy as np

    import defuqumat
    from defuqumat import Calculator
    from defuqumat.kpm.conductivity import run_kpm_conductivity
    from defuqumat.units import RY_TO_EV

    print("defuqumat", defuqumat.__file__, flush=True)
    root = Path(defuqumat.__file__).parents[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_keywords(
            pseudo_dir=root / "tests" / "data" / "pseudo", announce=False,
            lattice="cubic", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
            atoms=[("Si", p) for p in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                       (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
                                       (.75, .75, .25)]],
            ecut=ecut_ry * RY_TO_EV, kmesh=(n, n, n))
        density = calc.calculation.starting_density()
        print(f"k_batch {calc.calculation.k_batch} memory_mode {calc.calculation.memory_mode}",
              flush=True)
        times = {True: [], False: []}
        sigma = {}
        for i in range(repeats + 1):
            for walk in (True, False):
                start = time.perf_counter()
                result = run_kpm_conductivity(
                    calc.system, calc.pseudos, density, calculation=calc.calculation,
                    directions=("x", "y", "z"), n_moments=n_moments, n_random=2, window=0.4,
                    delta_e=0.01, fermi_energy=0.3, walk_k=walk, memory_check="off")
                elapsed = time.perf_counter() - start
                print(f"  {'walked' if walk else 'whole '} call {i} {elapsed:.3f} s"
                      + (" (compile, not counted)" if i == 0 else ""), flush=True)
                if i:
                    times[walk].append(elapsed)
                sigma[walk] = result.sigma
    walked, whole = statistics.median(times[True]), statistics.median(times[False])
    print(f"RESULT n={n} ecut={ecut_ry} N={n_moments} repeats={repeats} walked_median={walked:.3f}s "
          f"whole_median={whole:.3f}s ratio={walked / whole:.3f} "
          f"sigma_rel_diff={np.abs(sigma[True] - sigma[False]).max() / np.abs(sigma[False]).max():.2e}",
          flush=True)


if __name__ == "__main__":
    main()
