"""The time of each part of one conductivity, walked or whole, warm (P227).

Usage::

    PYTHONPATH=<checkout> python3 notes/walk-kpm-sigma/route_cost.py <walked|whole> [k_batch] [n] [N] [once|twice] [ecut_ry]

The cell of ``card_time.py``. Each part of the route is wrapped so that it ends
with ``block_until_ready`` and its time is summed: the setup before the moments
(``kpm_setup``, ``spectral_interval``), the tables (``velocity_tangents``), the
chunk's slices (``at_rows``), the recursion (``conductivity_sums`` or
``conductivity_moments``), the variate (``channel_variates`` or
``variate_corrections``; the whole route's ``variate_corrections`` calls
``channel_variates``, so its label counts the variate twice). One call is not
timed; the second is printed.
"""

from __future__ import annotations

import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path


def main():
    arm = sys.argv[1]
    k_batch = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    n_moments = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    twice = len(sys.argv) > 5 and sys.argv[5] == "twice"  # time a second call of each chunk
    ecut_ry = float(sys.argv[6]) if len(sys.argv) > 6 else 30.0
    import jax

    import defuqumat
    from defuqumat import Calculator
    from defuqumat.kpm import bounds, conductivity, dos
    from defuqumat.scf.driver import Calculation
    from defuqumat.units import RY_TO_EV

    print("defuqumat", defuqumat.__file__, jax.devices(), flush=True)
    root = Path(defuqumat.__file__).parents[1]
    spent = defaultdict(float)
    calls = defaultdict(list)

    def wrap(owner, name, label):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            if label == "recursion" and twice:
                jax.block_until_ready(original(*args, **kwargs))
            start = time.perf_counter()
            out = original(*args, **kwargs)
            jax.block_until_ready(out) if not isinstance(out, Calculation) else None
            spent[label] += time.perf_counter() - start
            calls[label].append(time.perf_counter() - start)
            return out

        setattr(owner, name, timed)

    wrap(conductivity, "velocity_tangents", "tables")
    wrap(conductivity, "conductivity_sums", "recursion")
    wrap(conductivity, "conductivity_moments", "recursion")
    wrap(conductivity, "channel_variates", "variate")
    wrap(conductivity, "variate_corrections", "variate")
    wrap(dos, "kpm_setup", "setup")
    wrap(bounds, "spectral_interval", "interval")
    wrap(Calculation, "at_rows", "at_rows")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_keywords(
            pseudo_dir=root / "tests" / "data" / "pseudo", announce=False,
            lattice="cubic", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
            atoms=[("Si", p) for p in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                                       (.25, .25, .25), (.25, .75, .75), (.75, .25, .75),
                                       (.75, .75, .25)]],
            ecut=ecut_ry * RY_TO_EV, kmesh=(n, n, n), memory_mode="memory", k_batch=k_batch)
        density = calc.calculation.starting_density()
        for attempt in range(2):
            spent.clear()
            calls.clear()
            start = time.perf_counter()
            conductivity.run_kpm_conductivity(
                calc.system, calc.pseudos, density, calculation=calc.calculation,
                directions=("x", "y", "z"), n_moments=n_moments, n_random=2, window=0.4,
                delta_e=0.01, fermi_energy=0.3, walk_k=(arm == "walked"), memory_check="off")
            total = time.perf_counter() - start
    print(f"{arm} k_batch={k_batch} total {total:.3f} s: " + ", ".join(
        f"{k} {v:.3f}" for k, v in spent.items()), flush=True)
    print("recursion calls " + " ".join(f"{t:.3f}" for t in calls["recursion"]), flush=True)
    print("table calls " + " ".join(f"{t:.3f}" for t in calls["tables"]), flush=True)


if __name__ == "__main__":
    main()
