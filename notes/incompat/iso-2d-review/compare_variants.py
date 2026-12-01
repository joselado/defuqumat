"""Core-correction force and stress of the variants against pw.x (logs/pw-rv-*.out).

rv-lda: input_dft = 'pz' on the PBE datasets; rv-ngrid: N moved to a z grid point (PBE);
rv-ldangrid: both. All with the cutoff, conv_thr = 1e-13 in both codes.
"""
import json
import re
from pathlib import Path

import numpy as np

from compare_terms import pw_terms

HERE = Path(__file__).resolve().parent / "logs"
for name in ("rv-lda", "rv-ngrid", "rv-ldangrid"):
    pw = pw_terms(HERE / f"pw-{name}.out")
    text = (HERE / f"pw-{name}.out").read_text()
    block = text.split("The core correction contribution to forces")[1].splitlines()[1:3]
    pw_core = np.array([[float(x) for x in l.split("=")[1].split()] for l in block])
    ours = json.loads((HERE / f"{name}_ours.json").read_text())
    core = np.asarray(ours["force_terms_raw"]["core"])
    ana = {k: np.asarray(v) for k, v in ours["analytic_terms_kbar"].items()}
    terms = {k: np.asarray(v) for k, v in ours["stress_terms_kbar"].items()}
    d_tot = np.asarray(ours["stress"]) - pw["total_ry"]
    print(f"== {name}")
    print("  core force, ours - pw.x (Ry/bohr):", np.array2string(core - pw_core, precision=8))
    print("  corecor stress, ours - pw.x (kbar): xx %+.3f zz %+.3f" % tuple((ana["core"] - pw["corecor"])[[0, 2], [0, 2]]))
    exc = ana["xc"] + ana.get("gradcorr", 0 * ana["xc"])
    print("  exc-cor stress, ours - pw.x (kbar): xx %+.3f zz %+.3f" % tuple((exc - pw["exc-cor"])[[0, 2], [0, 2]]))
    for t, p in (("local", "local"), ("hartree", "hartree"), ("ewald", "ewald"), ("kinetic", "kinetic"), ("nonlocal", "nonloc.")):
        d = terms[t] - pw[p]
        print(f"  {t:8s} ours - pw.x (kbar): xx {d[0,0]:+.3f} zz {d[2,2]:+.3f} xz {d[0,2]:+.3f}")
    print("  total stress, ours - pw.x (Ry/bohr^3): xx %+.2e zz %+.2e xz %+.2e" % (d_tot[0, 0], d_tot[2, 2], d_tot[0, 2]))
    print("  energy ours - pw.x (Ry): %+.2e" % (ours["total_energy"] - float(re.search(r"!\s+total energy\s+=\s+(\S+)", text).group(1))))
