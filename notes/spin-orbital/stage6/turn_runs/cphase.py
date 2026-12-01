"""Cell C without a reference: how fast each arm turns. ``python cphase.py``.

For every ``C*.json`` of ``SOTURN_OUT``: the first iteration at which the relative
phase (turning frame, ``phase_B - phase_A`` mod 360) passes 120, 150, 180 and 200
degrees, the energy and the phase at iterations 200, 400 and 800, the smallest
``dr2`` of the run, the number of turns and the Davidson steps.
"""
import json
import os
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("SOTURN_OUT", "."))
print("| arm | phase 120 at | 150 at | 180 at | 200 at | E(200) | phase(200) | E(400) | "
      "phase(400) | E(800) | phase(800) | lengths at 800 | smallest dr2 | turns | Davidson |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for path in sorted(OUT.glob("C*.json")):
    data = json.loads(path.read_text())
    trace = data["trace"]
    phase = []
    for row in trace:
        m = np.asarray(row["site_moments"], dtype=float)
        p = np.degrees(np.arctan2(m[:, 1], m[:, 0]))
        phase.append((p[1] - p[0]) % 360.0)
    phase = np.array(phase)
    energy = np.array([row["energy"] for row in trace])

    def first(level):
        hits = np.nonzero(phase >= level)[0]
        return int(hits[0] + 1) if len(hits) else "-"

    def at(i):
        i = min(i, len(trace)) - 1
        return f"{energy[i]:.6f}", f"{phase[i]:.1f}"

    last = np.linalg.norm(np.asarray(trace[-1]["site_moments"]), axis=1)
    cells = [first(x) for x in (120, 150, 180, 200)]
    cells += [*at(200), *at(400), *at(800)]
    print(f"| {data['summary']['label']} | " + " | ".join(str(c) for c in cells)
          + f" | {last[0]:.3f}, {last[1]:.3f} | {min(r['accuracy'] for r in trace):.1e} "
          f"| {data['summary']['turns']} | {data['summary']['davidson_total']:.0f} |")
