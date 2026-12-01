"""Every raw force term of every run against pw.x's verbosity='high' terms (Ry/bohr).

ours 'ewald' is pw.x's 'ionic', 'scf_correction' its 'SCF correction'.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "logs"
PW = {"nonlocal": "The non-local contrib.  to forces", "ewald": "The ionic contribution  to forces",
      "local": "The local contribution  to forces", "core": "The core correction contribution to forces",
      "scf_correction": "The SCF correction term to forces"}


def pw_force_terms(path):
    text = path.read_text()
    out = {}
    for ours, label in PW.items():
        rows = text.split(label)[1].splitlines()[1:3]
        out[ours] = np.array([[float(x) for x in r.split("=")[1].split()] for r in rows])
    rows = text.split("Forces acting on atoms (cartesian axes, Ry/au):")[1].splitlines()[2:4]
    out["final"] = np.array([[float(x) for x in r.split("=")[1].split()] for r in rows])
    return out


runs = [("cut PBE", "probe_cut.json", "1e-13", "pw-tilt-ref.out"),
        ("3D PBE", "probe_3d.json", "1e-13", "pw-tilt3d-ref.out"),
        ("cut LDA", "rv-lda_ours.json", None, "pw-rv-lda.out"),
        ("cut PBE, N on a z grid point", "rv-ngrid_ours.json", None, "pw-rv-ngrid.out"),
        ("cut LDA, N on a z grid point", "rv-ldangrid_ours.json", None, "pw-rv-ldangrid.out")]
for name, js, key, ref in runs:
    rec = json.loads((HERE / js).read_text())
    rec = rec[key] if key else rec
    pw = pw_force_terms(HERE / ref)
    print(f"== {name}: max |ours - pw.x| per term, (B, N) x (x, y, z)")
    total = 0
    for t in PW:
        d = np.asarray(rec["force_terms_raw"][t]) - pw[t]
        total = total + np.asarray(rec["force_terms_raw"][t])
        print(f"  {t:15s} max {np.abs(d).max():.1e}  N z {d[1, 2]:+.2e}")
    raw = total - total.mean(axis=0)  # sumfor, two atoms
    d = raw - pw["final"]
    print(f"  final (analytic, net force removed) max {np.abs(d).max():.1e}")
