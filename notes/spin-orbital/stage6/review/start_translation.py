"""Second read of Stage 6, decision 1: does the solution a cold run reaches depend on the origin?

TRANSPORT.md (``check_o2_us.log``, part 3) found that the two-oxygen ultrasoft
chain, moved by a grid vector and converged from the atomic start, lands on the
other solution of the cell, 3.1 mRy lower. The driver's start lays ``becsum``
along the input direction with no turn, so it is off from the starting density by
2 pi q.x_a, an angle that changes with the origin. With the turned start the
starting state of the moved cell is the moved starting state of the home cell.

``python start_translation.py <cell>`` with ``cell`` one of ``o2_us``, ``o2_paw``:
four cold runs at q = 0.25, the home cell and the cell moved by the grid vector
t, each with the driver's start and with the turned start (passed explicitly).
If the turned start is what removes the dependence, the two turned runs agree to
the stop of ``conv_thr`` and the two default runs differ.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs"))
import stage6  # noqa: E402

from defuqumat.scf import run_scf  # noqa: E402
from defuqumat.scf.driver import Calculation  # noqa: E402
from defuqumat.scf.spiral_transport import SpiralTransport, transport_becsum  # noqa: E402

CELL = sys.argv[1]
TEXT = {"o2_us": lambda q: stage6._at(stage6.O2_US, q), "o2_paw": stage6.o2_paw}[CELL]
Q = 0.25
STEP = np.array([3, 0, 2])
OPTIONS = dict(conv_thr=1e-10, mixing_beta=0.3, max_iterations=400)


def moved_text(text, shift_bohr):
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("ATOMIC_POSITIONS"))
    assert "bohr" in lines[start]
    for i in range(start + 1, len(lines)):
        parts = lines[i].split()
        if len(parts) != 4:
            break
        xyz = np.array([float(x) for x in parts[1:]]) + shift_bohr
        lines[i] = " {} {:.10f} {:.10f} {:.10f}".format(parts[0], *xyz)
    return "\n".join(lines)


home_system, pseudos = stage6.build(TEXT(Q))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    grid = tuple(Calculation(home_system, pseudos).basis.dense.grid)
t = STEP / np.array(grid)
at = np.asarray(home_system.cell.at, dtype=float)
print(f"{CELL}: grid {grid}, t = {t} crystal, 2 pi q.t = {np.degrees(2 * np.pi * Q * t[2]):.2f} deg",
      flush=True)
energies = {}
for cell, text in (("home ", TEXT(Q)), ("moved", moved_text(TEXT(Q), t @ at))):
    system, pseudos = stage6.build(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculation(system, pseudos)
    lab = SpiralTransport.between(system, (0.0, 0.0, 0.0), (0.0, 0.0, Q))
    turned = transport_becsum(calc.starting_becsum(), calc.augmentation.species_atoms, lab)
    for start, options in (("default", {}),
                           ("turned ", dict(starting_density=calc.starting_density(),
                                            starting_becsum=turned))):
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = run_scf(system, pseudos, **options, **OPTIONS)
        m = np.asarray(r.site_moments, dtype=float)
        phi = np.degrees(np.arctan2(m[:, 1], m[:, 0]))
        between = (phi[-1] - phi[0] + 180.0) % 360.0 - 180.0
        energies[cell, start] = r.total_energy
        print(f"  {cell} {start} 2 pi q.x_a = {np.round(np.degrees(lab.angles), 2)}: it={r.iterations:3d} "
              f"converged={r.converged} E={r.total_energy:.10f} between={between:+.3f} deg "
              f"|m|={np.round(np.linalg.norm(m, axis=1), 4)} {time.time() - t0:.0f}s", flush=True)
for start in ("default", "turned "):
    print(f"  {start}: E_moved - E_home = {energies['moved', start] - energies['home ', start]:+.3e} Ry",
          flush=True)
