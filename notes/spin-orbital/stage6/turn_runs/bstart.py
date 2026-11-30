"""The start of cell B: the free spiral with the second atom's phase moved by 40 degrees.

Reads ``o2.npz``, writes ``o2start.npz``, and stops unless the relative phase of
the start (from the site moments of the turning frame) is 40 degrees from the
reference's.
"""
import numpy as np

from common import OUT, load_state, o2_system
from defuqumat.scf.driver import Calculation
from defuqumat.scf.site_turn import SiteTurn

system, pseudos = o2_system()
calculation = Calculation(system, pseudos)
rho, becsum, ns, energy = load_state("o2")
turn = SiteTurn(calculation, (0, 1))
omegas = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.radians(40.0)]])
rho2, becsum2, _ = turn.turn(rho, becsum, None, omegas)


def phase(r):
    m = np.asarray(calculation.site_moments(r)[1])
    p = np.degrees(np.arctan2(m[:, 1], m[:, 0]))
    return p, m


p0, m0 = phase(rho)
p1, m1 = phase(rho2)
relative0, relative1 = p0[1] - p0[0], p1[1] - p1[0]
shift = (relative1 - relative0 + 180.0) % 360.0 - 180.0
print("reference phases", p0.round(4).tolist(), "|m|", np.linalg.norm(m0, axis=1).round(5).tolist())
print("start phases", p1.round(4).tolist(), "|m|", np.linalg.norm(m1, axis=1).round(5).tolist())
print("relative phase moved by %.4f deg" % shift, flush=True)
if abs(shift - 40.0) > 1.0:
    raise SystemExit("the start is not 40 degrees from the reference")
arrays = {"density": np.asarray(rho2), "energy": np.array(energy)}
for i, b in enumerate(becsum2):
    if b is not None:
        arrays[f"becsum_{i}"] = np.asarray(b)
np.savez(OUT / "o2start.npz", **arrays)
