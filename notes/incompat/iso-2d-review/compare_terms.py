"""Compare the probe's stress and force terms with pw.x's verbosity='high' output.

Usage: python compare_terms.py   (reads logs/probe_{cut,3d}.json and logs/pw-tilt{,3d}-ref.out)
Stress terms in kbar; pw.x prints them to 0.01 kbar (6.8e-9 Ry/bohr^3 per 0.001 kbar).
Our autodiff 'xc' is pw.x's exc-cor + corecor.
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "logs"
NAMES = {"kinetic": "kinetic", "local": "local", "nonlocal": "nonloc.",
         "hartree": "hartree", "ewald": "ewald"}


def pw_terms(path):
    text = path.read_text().splitlines()
    out = {}
    for i, line in enumerate(text):
        m = re.match(r"\s+(\S+\.?)\s+stress \(kbar\)\s+(.*)", line)
        if m:
            rows = [m.group(2)] + [text[i + 1], text[i + 2]]
            out[m.group(1)] = np.array([[float(x) for x in r.split()] for r in rows])
        if "total   stress" in line:
            rows = [text[i + j].split() for j in (1, 2, 3)]
            out["total_ry"] = np.array([[float(x) for x in r[:3]] for r in rows])
    return out


def main():
    for arm, ref in (("cut", "pw-tilt-ref.out"), ("3d", "pw-tilt3d-ref.out")):
        pw = pw_terms(HERE / ref)
        ours = json.loads((HERE / f"probe_{arm}.json").read_text())
        for thr, rec in ours.items():
            print(f"=== {arm}, ours at conv_thr {thr} against pw.x at 1e-13")
            terms = {k: np.asarray(v) for k, v in rec["stress_terms_kbar"].items()}
            for ours_name, pw_name in NAMES.items():
                d = terms[ours_name] - pw[pw_name]
                print(f"  {ours_name:9s} diff kbar  xx {d[0,0]:+.3f} yy {d[1,1]:+.3f} zz {d[2,2]:+.3f}"
                      f"  xz {d[0,2]:+.3f} xy {d[0,1]:+.3f}")
            d = terms["xc"] - pw["exc-cor"] - pw["corecor"]
            print(f"  {'xc+core':9s} diff kbar  xx {d[0,0]:+.3f} yy {d[1,1]:+.3f} zz {d[2,2]:+.3f}"
                  f"  xz {d[0,2]:+.3f} xy {d[0,1]:+.3f}")
            ana = {k: np.asarray(v) for k, v in rec["analytic_terms_kbar"].items()}
            d = ana["core"] - pw["corecor"]
            print(f"  {'core(an)':9s} diff kbar  xx {d[0,0]:+.3f} yy {d[1,1]:+.3f} zz {d[2,2]:+.3f}")
            d = ana["xc"] + ana["gradcorr"] - pw["exc-cor"]
            print(f"  {'excor(an)':9s} diff kbar  xx {d[0,0]:+.3f} yy {d[1,1]:+.3f} zz {d[2,2]:+.3f}")
            total = np.asarray(rec["stress"])
            d = total - pw["total_ry"]
            print(f"  total diff Ry/bohr^3 xx {d[0,0]:+.2e} yy {d[1,1]:+.2e} zz {d[2,2]:+.2e} "
                  f"xz {d[0,2]:+.2e}  (= kbar xx {d[0,0]*147105.08:+.3f} zz {d[2,2]*147105.08:+.3f})")
            for name in ("hartree", "local", "ewald"):
                dd = terms[name] - ana[name]
                print(f"  autodiff-analytic {name:8s} max kbar {np.abs(0.5*(dd+dd.T)).max():.2e}")


if __name__ == "__main__":
    main()
