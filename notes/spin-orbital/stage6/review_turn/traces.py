"""Numbers of the review read off the arms' own traces (``turn_runs/results``).

No JAX. Three readings:

1. Cells A and B: the angle (A) or relative phase (B) of the outputs, ``dr2``, the
   energy above the reference and the turns, per iteration, for the plain and
   the turn arms; the iteration of the first turn, which bounds what a turn arm
   can count with the arms' start threshold.
2. ``T / sqrt(dr2)`` below ``dr2 = 1e-6``, and the iteration and ``dr2`` from
   which the projected torque stays below ``site_torque_conv_thr = 1e-6``.
3. Cell C: the first iteration at which each arm's energy reaches a level.

    python3 notes/spin-orbital/stage6/review_turn/traces.py
"""
import gzip
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "turn_runs" / "results"
REFERENCE = {"A": -111.1918049301, "B": -63.0586983785}


def trace(name):
    return json.load(gzip.open(RESULTS / f"{name}.json.gz"))["trace"]


def angle(m):
    m = np.asarray(m, float)
    c = m[0] @ m[1] / np.linalg.norm(m[0]) / np.linalg.norm(m[1])
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def phase(m):
    m = np.asarray(m, float)
    p = np.degrees(np.arctan2(m[:, 1], m[:, 0]))
    return float((p[1] - p[0]) % 360.0)


def count(t, reference, tol=1e-8):
    e = np.array([r["energy"] for r in t])
    outside = np.nonzero(np.abs(e - reference) >= tol)[0]
    return int(outside[-1] + 2) if len(outside) else 1


print("1. cells A and B (angles of the outputs; E - E_ref; * marks a turn)")
for name in ("A0", "A2", "B0", "B2"):
    t = trace(name)
    f = angle if name[0] == "A" else phase
    first_turn = next((r["iteration"] for r in t if "site_turn" in r), None)
    print(f"  {name}: count to 1e-8 = {count(t, REFERENCE[name[0]])}, first turn at "
          f"iteration {first_turn}")
    for r in t[:16]:
        print(f"    {r['iteration']:3d} {f(r['site_moments']):7.2f} deg  dr2 {r['accuracy']:.1e}  "
              f"E-Eref {r['energy'] - REFERENCE[name[0]]:+.1e} {'*' if 'site_turn' in r else ''}")

print("2. T / sqrt(dr2) where 1e-13 < dr2 < 1e-6, and where T stays below 1e-6")
for name in ("A2", "A4", "B2", "B4", "C2", "C3", "C5"):
    t = [r for r in trace(name) if "site_torque_max" in r]
    a = np.array([(r["accuracy"], r["site_torque_max"]) for r in t])
    sel = (a[:, 0] < 1e-6) & (a[:, 0] > 1e-13)
    q = a[sel, 1] / np.sqrt(a[sel, 0])
    below = a[:, 1] < 1e-6
    stays = next((i for i in range(len(a)) if below[i:].all()), None)
    where = ("never" if stays is None
             else f"from iteration {t[stays]['iteration']} at dr2 {a[stays, 0]:.1e}")
    ratio = (f"median {np.median(q):.3f}, range {q.min():.3f} to {q.max():.3f}" if len(q)
             else "no dr2 below 1e-6")
    print(f"  {name}: n = {sel.sum():3d}, {ratio}; T < 1e-6 {where}")

print("3. cell C: first iteration at which the energy reaches each level (Ry)")
levels = (-82.455, -82.460, -82.465, -82.4675, -82.468, -82.469, -82.470)
print("  arm         " + " ".join(f"{L:>9.4f}" for L in levels))
for label, name in (("C0", "C0"), ("C1 0.05", "C1"), ("C1 0.2", "C1_mixing_beta=0.2"),
                    ("C2", "C2"), ("C3", "C3"), ("C4", "C4"), ("C5", "C5")):
    e = np.array([r["energy"] for r in trace(name)])
    cells = []
    for level in levels:
        idx = np.nonzero(e < level)[0]
        cells.append(f"{idx[0] + 1:>9d}" if len(idx) else f"{'-':>9s}")
    print(f"  {label:10s}  " + " ".join(cells))
