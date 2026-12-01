"""pw.x's central difference of the energy in N's z coordinate, from the XML etot (Ha, full precision).

Numbers copied from /l/ladovj1/review/iso2d-rev/pw/tmp-nz*/nz*.xml on D22 (conv_thr 1e-13).
Our raw N z force is the sum of the analytic terms in logs/probe_cut.json (1e-13), pw.x's the
sum of its printed terms in logs/pw-tilt-ref.out.
"""
import json
from pathlib import Path

import numpy as np

HA = {"p025": -1.322793792990547E+001, "m025": -1.322763462564276E+001,
      "p05": -1.322808788258682E+001, "m05": -1.322748126792816E+001,
      "p1": -1.322838456176757E+001, "m1": -1.322717130196057E+001,
      "p2": -1.322896549686416E+001, "m2": -1.322653864268547E+001}
fd = {}
for h, tag in ((0.0025, "025"), (0.005, "05"), (0.01, "1"), (0.02, "2")):
    fd[h] = -2.0 * (HA["p" + tag] - HA["m" + tag]) / (2 * h)
    print(f"h = {h:6.4f} bohr: -dE/dz(N) = {fd[h]:.8f} Ry/bohr")
rec = json.loads((Path(__file__).resolve().parent / "logs" / "probe_cut.json").read_text())["1e-13"]
ours = sum(np.asarray(v) for v in rec["force_terms_raw"].values())[1, 2]
pw = 0.58773448 - 2.77577857 + 2.32315468 - 0.01370081 + 0.00000038
print(f"raw N z force: ours {ours:.8f}, pw.x {pw:.8f}")
print(f"ours - FD(0.0025) {ours - fd[0.0025]:+.2e}, pw.x - FD(0.0025) {pw - fd[0.0025]:+.2e}")
