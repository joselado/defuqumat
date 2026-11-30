"""The table of the arms: ``python summary.py [C=<reference energy of cell C>]``.

Reads every ``<arm>.json`` of ``SOTURN_OUT``; cell C is counted here, against the
reference given on the command line, since its arms define it.
"""
import json
import os
import sys
from pathlib import Path

from common import count, first_below  # noqa: F401  (count is reused for cell C)

OUT = Path(os.environ.get("SOTURN_OUT", "."))
references = dict(arg.split("=") for arg in sys.argv[1:])
rows = []
for path in sorted(OUT.glob("[ABC][0-9]*.json")):
    data = json.loads(path.read_text())
    s, trace = data["summary"], data["trace"]
    label = s["label"]
    n = s["count_1e-8"]
    delta = s["final_minus_reference"]
    if label[0] in references:
        reference = float(references[label[0]])
        n = count(trace, reference)
        delta = s["final_energy"] - reference
    rows.append((label, n, s["first_dr2_below_conv_thr"], s["iterations"], s["turns"],
                 s["davidson_total"], s["wall_s"], s["final_energy"], delta,
                 s.get("relative_phase_deg"), s["angle_deg"], s["moment_lengths"]))
print("| arm | count to 1e-8 | dr2 below conv_thr | iterations | turns | Davidson steps "
      "| wall s | final E (Ry) | E - E_ref | relative phase | angle | lengths |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    delta = "" if r[8] is None else f"{r[8]:.1e}"
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]:.0f} | {r[6]:.0f} "
          f"| {r[7]:.10f} | {delta} | {r[9]:.2f} | {r[10]:.3f} "
          f"| {', '.join(f'{x:.4f}' for x in r[11])} |")
