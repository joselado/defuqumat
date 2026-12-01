"""Both codes' responses through the current fit, from the stored runs (no SCF).

python refit.py   (from the repository root)
"""
import json
from pathlib import Path

import numpy as np

from defuqumat.workflows.hubbard_u import HubbardResponse, ResponsePlan, read_pw_outputs

root = Path(__file__).resolve().parents[3]
runs = root / "notes" / "hubbard-u" / "runs"
for tag, pwdir in (("111", root / "tests" / "data" / "hubbard_u" / "feo-111"), ("222", runs / "pw-222")):
    pw = read_pw_outputs(pwdir)
    d = json.loads((runs / f"resp-{tag}.json").read_text())
    here = HubbardResponse(plan=pw.plan, alphas=np.asarray(d["alphas"]), perturbed=pw.perturbed,
                           ground=np.asarray(d["ground"]), bare=np.asarray(d["bare"]),
                           screened=np.asarray(d["screened"]))
    for name, r in (("here", here), ("pw.x", pw)):
        j = [r.plan.sites.index(a) for a in r.perturbed]
        print(f"{tag} {name:5s} chi0_II {[round(r.bare_slopes[p, j[p]], 5) for p in range(2)]} "
              f"chi_II {[round(r.screened_slopes[p, j[p]], 5) for p in range(2)]} "
              f"U neutral {[round(v, 5) for v in r.u('neutral').values()]} "
              f"U no {[round(v, 5) for v in r.u('no').values()]} "
              f"residual bare {r.residuals['bare'].max():.1e} screened {r.residuals['screened'].max():.1e} "
              f"offset {r.bare_offset:.1e} asym {r.asymmetry['bare']:.1e} {r.asymmetry['screened']:.1e}")
