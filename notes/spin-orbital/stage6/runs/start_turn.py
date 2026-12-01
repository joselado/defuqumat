"""The open point of TRANSPORT.md: the starting ns and becsum of a spiral are laid without the turn.

``python start_turn.py <cell>`` with ``cell`` one of ``o2_paw_u``, ``o2_paw``, ``h_u``.

``Calculation.starting_ns`` and ``starting_becsum`` lay the transverse part along
the input direction with no phase (``scf/driver.py`` ``starting_ns``,
``starting_becsum``), while the starting density lays it in the turning frame.
Since ``ns[1]`` and ``M_+`` are laboratory values at the atom, the start is
consistent only if they carry ``exp(-2 pi i q.x_a)``. Three arms, the start
passed explicitly so that the driver is not touched:

* default: the driver's own start;
* turned: ``ns[1]``, ``M_+`` times ``exp(-2 pi i q.x_a)``, ``ns[2]`` the conjugate;
* other sign: times ``exp(+2 pi i q.x_a)``.

Reported: iterations, the final energy (which says which solution of the cell
each start reached), the turning-frame angle of each atom's moment and the
angle between the atoms.
"""
import sys
import warnings

import numpy as np

import stage6
from defuqumat.scf import run_scf
from defuqumat.scf.driver import Calculation
from defuqumat.scf.spiral_transport import SpiralTransport, transport_becsum, transport_ns

CELL = sys.argv[1]
TEXT = getattr(stage6, CELL)
Q = 0.25
OPTIONS = dict(conv_thr=1e-11 if CELL == "h_u" else 1e-10, mixing_beta=0.3, max_iterations=400)
# The oxygen chain with a U at mixing_beta = 0.3 did not converge in 400 iterations from either
# start (10 mRy above the converged state); the default mixing converged it in 122 (Stage 0).
if CELL == "o2_paw_u":
    OPTIONS.pop("mixing_beta")

if __name__ == "__main__":
    system, pseudos = stage6.build(TEXT(Q))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculation(system, pseudos)
    density = calc.starting_density()
    becsum = calc.starting_becsum() if calc.is_ultrasoft else ()
    ns = calc.starting_ns() if calc.is_hubbard else None
    species = calc.augmentation.species_atoms if calc.is_ultrasoft else ()
    slots = calc.hubbard.atoms if calc.is_hubbard else ()
    lab = SpiralTransport.between(system, (0.0, 0.0, 0.0), (0.0, 0.0, Q))
    print(f"{CELL}: 2 pi q.x_a = {np.degrees(lab.angles)} deg", flush=True)
    other = SpiralTransport.between(system, (0.0, 0.0, Q), (0.0, 0.0, 0.0))
    arms = {
        "default": dict(),
        "turned": dict(starting_density=density,
                       starting_becsum=transport_becsum(becsum, species, lab) or None,
                       starting_ns=transport_ns(ns, slots, lab)),
        "other sign": dict(starting_density=density,
                           starting_becsum=transport_becsum(becsum, species, other) or None,
                           starting_ns=transport_ns(ns, slots, other)),
    }
    for name, start in arms.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import time
            t0 = time.time()
            r = run_scf(system, pseudos, **start, **OPTIONS)
            seconds = time.time() - t0
        m = np.asarray(r.site_moments, dtype=float)
        phi = np.degrees(np.arctan2(m[:, 1], m[:, 0]))
        between = ((phi[-1] - phi[0] + 180.0) % 360.0 - 180.0) if len(phi) > 1 else 0.0
        print(f"   {name:10s} it={r.iterations:3d} converged={r.converged} "
              f"E={r.total_energy:.10f} angles={np.round(phi, 3)} between={between:+.3f} "
              f"|m|={np.round(np.linalg.norm(m, axis=1), 4)} {seconds:.0f}s", flush=True)
