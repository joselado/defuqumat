"""6a, a scan that walks: the hydrogen chain with a U, and the oxygen PAW chain for becsum.

``python walk.py h`` (the check) or ``python walk.py o2`` (iterations only).

The hydrogen chain with a U at q = 0.25 to 0.43, seven points:

1. the cold scan (``warm_start=False``), run twice, the first only to fill the
   compile cache, so that the second is a time;
2. the warm scan up and the warm scan down (``warm_start=True``): a second branch
   would show as a difference between the two walks;
3. the copy walk: each point started from the one before with density and ``ns``
   copied, the old ``starting_from`` between spirals, as the control of the transport;
4. a cold scan from a second seed (``starting_magnetization = 0.2``).

The check: the energies of every arm equal the cold scan's within the stop of
``conv_thr = 1e-11``, and the iterations of each arm, counted.

The oxygen PAW chain (two solutions at q = 0.25 and 0.31, TRANSPORT.md) at q =
0.25 to 0.37, five points: iterations of the cold, warm and copy walks, and the
energy of each point against the cold one, which says which branch it is on.
"""
import sys
import time
import warnings

import numpy as np

import stage6
from defuqumat.scf import run_scf
from defuqumat.workflows.spiral import run_spiral_scan

CELL = sys.argv[1] if len(sys.argv) > 1 else "h"
if CELL == "h":
    TEXT, QS, CONV = stage6.h_u, np.arange(0.25, 0.43 + 1e-9, 0.03), 1e-11
else:
    TEXT, QS, CONV = stage6.o2_paw, np.arange(0.25, 0.37 + 1e-9, 0.03), 1e-10
OPTIONS = dict(conv_thr=CONV, mixing_beta=0.3, max_iterations=300)
WAVEVECTORS = [(0.0, 0.0, float(q)) for q in QS]


def scan(text, wavevectors, **options):
    system, pseudos = stage6.build(text)
    start = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_spiral_scan(system, pseudos, wavevectors, **options, **OPTIONS)
    return out, time.time() - start


def copy_walk(text, wavevectors):
    """Each point from the one before, density, becsum and ns copied, no wavefunctions."""
    system, pseudos = stage6.build(text)
    from defuqumat.scf.driver import Calculation
    from defuqumat.workflows.spiral import scan_widths

    base = Calculation(system, pseudos)
    widths = scan_widths(base, wavevectors)
    energies, iterations = [], []
    previous = None
    start = time.time()
    for q in wavevectors:
        calc = base.at_spiral_q(q, widths=widths)
        given = {} if previous is None else {
            f"starting_{k}": v for k, v in stage6.copied(previous).items() if v is not None}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            previous = run_scf(calc.system, pseudos, calculation=calc, **given, **OPTIONS)
        energies.append(previous.total_energy)
        iterations.append(previous.iterations)
    return np.array(energies), tuple(iterations), time.time() - start


def show(name, energies, iterations, seconds, reference, distances=None):
    diff = np.asarray(energies) - reference
    print(f"{name:22s} it={iterations} total={sum(iterations):3d} {seconds:6.1f}s "
          f"max|E - E_cold|={np.max(np.abs(diff)):.2e}", flush=True)
    print(f"{'':22s} E - E_cold = {' '.join(f'{x:+.1e}' for x in diff)}")
    if distances is not None and any(d is not None for d in distances):
        print(f"{'':22s} ns moved = {' '.join('-' if d is None else f'{max(d.values()):.1e}' for d in distances)}")


if __name__ == "__main__":
    print(f"cell {CELL}, q = {', '.join(f'{q:.2f}' for q in QS)}, conv_thr = {CONV}", flush=True)
    if CELL == "h":
        scan(TEXT(QS[0]), WAVEVECTORS)            # compile cache
    cold, t_cold = scan(TEXT(QS[0]), WAVEVECTORS)
    print("cold energies (Ry):", " ".join(f"{e:.10f}" for e in cold.energies))
    print("moments |m| (mu_B):", " ".join(f"{np.linalg.norm(m):.3f}" for m in cold.moments))
    show("cold", cold.energies, cold.iterations, t_cold, cold.energies)
    warm, t_warm = scan(TEXT(QS[0]), WAVEVECTORS, warm_start=True)
    show("warm up (transport)", warm.energies, warm.iterations, t_warm, cold.energies,
         warm.ns_distances)
    energies, iterations, t_copy = copy_walk(TEXT(QS[0]), WAVEVECTORS)
    show("copy walk up", energies, iterations, t_copy, cold.energies)
    down, t_down = scan(TEXT(QS[0]), WAVEVECTORS[::-1], warm_start=True)
    show("warm down (transport)", down.energies[::-1], down.iterations[::-1], t_down,
         cold.energies, down.ns_distances[::-1])
    if CELL == "h":
        seed, t_seed = scan(stage6.h_u(QS[0], magnetization=0.2), WAVEVECTORS)
        show("cold, seed 0.2", seed.energies, seed.iterations, t_seed, cold.energies)
    print(f"timing: cold {t_cold:.1f} s, warm {t_warm:.1f} s, ratio {t_cold / t_warm:.2f}")
