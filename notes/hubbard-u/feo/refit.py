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

# The sum rule of the tiling: shifting one iron in every image of the 2x2x2 cell is the
# 1x1x1 run, so the 2x2x2 row summed over each sublattice is the 1x1x1 slope.
def responses(tag, pwdir):
    pw = read_pw_outputs(pwdir)
    d = json.loads((runs / f"resp-{tag}.json").read_text())
    here = HubbardResponse(plan=pw.plan, alphas=np.asarray(d["alphas"]), perturbed=pw.perturbed,
                           ground=np.asarray(d["ground"]), bare=np.asarray(d["bare"]),
                           screened=np.asarray(d["screened"]))
    return {"here": (here, d["ground_energy"]), "pw.x": (pw, pw.ground_energy)}


small = responses("111", root / "tests" / "data" / "hubbard_u" / "feo-111")
large = responses("222", runs / "pw-222")
for code in ("here", "pw.x"):
    s, e1 = small[code]
    l, e8 = large[code]
    atom = np.asarray(l.plan.site_atom)
    for kind in ("bare", "screened"):
        sl, ss = getattr(l, f"{kind}_slopes"), getattr(s, f"{kind}_slopes")
        summed = np.array([[sl[p, atom == a].sum() for a in s.perturbed] for p in range(2)])
        print(f"{code:5s} {kind:8s} 2x2x2 summed {np.round(summed, 5).tolist()} 1x1x1 {np.round(ss, 5).tolist()}"
              f" difference {np.abs(summed - ss).max():.1e}")
    print(f"{code:5s} E(2x2x2) - 8 E(1x1x1) = {e8 - 8 * e1:.2e} Ry, spread of N over the 16 sites "
          f"{l.ground.max() - l.ground.min():.1e}")
