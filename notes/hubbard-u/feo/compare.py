"""pw.x against this code, the same post-processing: python compare.py <tag>"""
import json, os, sys
import numpy as np
from defuqumat.workflows.hubbard_u import read_pw_outputs
here = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1]
pw = read_pw_outputs(os.path.join(here, f"pw-{tag}"))
dq = json.load(open(os.path.join(here, f"resp-{tag}.json")))
np.set_printoptions(precision=5, suppress=True, linewidth=150)
print("ground N  pw", pw.ground[:4], " dq", np.array(dq["ground"])[:4])
print("bare slopes pw\n", pw.bare_slopes, "\n dq\n", np.array(dq["bare_slopes"]))
print("screened slopes pw\n", pw.screened_slopes, "\n dq\n", np.array(dq["screened_slopes"]))
print("max |bare - bare|", np.max(np.abs(pw.bare - np.array(dq["bare"]))),
      " max |screened - screened|", np.max(np.abs(pw.screened - np.array(dq["screened"]))))
print("residuals pw", {k: v.tolist() for k, v in pw.residuals.items()}, " dq", dq["residuals"])
print("asymmetry pw", pw.asymmetry, " dq", dq["asymmetry"])
print("U neutral pw", pw.u("neutral"), " dq", dq["U_neutral"])
print("U no      pw", pw.u("no"), " dq", dq["U_no"])
print("energies pw - dq", (pw.energies - np.array(dq["energies"])).tolist(), "gs", pw.ground_energy - dq["ground_energy"])
d = pw.bare - np.array(dq["bare"])
print("bare pw - dq per point (perturbed, alpha, site):"); print(d)
print("screened pw - dq:"); print(pw.screened - np.array(dq["screened"]))
