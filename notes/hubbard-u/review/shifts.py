"""The shifts, from the stored traces only (no SCF): python shifts.py from the repository root.

For symmetric shifts the even part of N(alpha) drops out of the odd secant
D(a) = [N(+a) - N(-a)] / 2a = chi + c a^2 + O(a^4), so two shifts give the linear limit
chi = (4 D(0.05) - D(0.1)) / 3 and the cubic coefficient c. Then:

1. the 1x1x1 bare chi0_II from the default shifts, extrapolated, against the author's run at
   0.01 and 0.02 eV (-1.15206, conv_thr = 1e-12);
2. the sum rule of the tiling (a 2x2x2 row summed over a sublattice is the 1x1x1 slope) with
   the extrapolated bare slopes in both cells, in both codes;
3. U at 1x1x1 with the extrapolated chi0 and the straight-line chi, against the author's 2.2368 eV
   (neutral) and 3.3401 eV (no background) at 0.01 and 0.02 eV;
4. the bias of the least-squares slope over +-x1, +-x2 for N = chi a + c a^3, which is
   c (x1^4 + x2^4) / (x1^2 + x2^2), for candidate default sets.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from defuqumat.workflows.hubbard_u import HubbardResponse, hubbard_matrix, read_pw_outputs

root = Path(__file__).resolve().parents[3]
runs = root / "notes" / "hubbard-u" / "runs"


def load(tag, pwdir):
    pw = read_pw_outputs(pwdir)
    d = json.loads((runs / f"resp-{tag}.json").read_text())
    here = HubbardResponse(plan=pw.plan, alphas=np.asarray(d["alphas"]), perturbed=pw.perturbed,
                           ground=np.asarray(d["ground"]), bare=np.asarray(d["bare"]),
                           screened=np.asarray(d["screened"]))
    return {"here": here, "pw.x": pw}


def secants(r, kind):
    """(D(0.05), D(0.1), extrapolated chi, c) per perturbed atom and site."""
    a = list(np.round(r.alphas, 6))
    y = getattr(r, kind)
    d = {x: (y[:, a.index(x)] - y[:, a.index(-x)]) / (2 * x) for x in (0.05, 0.1)}
    chi = (4 * d[0.05] - d[0.1]) / 3
    c = (d[0.1] - d[0.05]) / (0.1**2 - 0.05**2)
    return d[0.05], d[0.1], chi, c


small = load("111", root / "tests" / "data" / "hubbard_u" / "feo-111")
large = load("222", runs / "pw-222")

print("1. the 1x1x1 bare chi0_II (atom 3), 1/eV")
for code in ("here", "pw.x"):
    r = small[code]
    d1, d2, chi, c = secants(r, "bare")
    print(f"  {code:5s} D(0.05) {d1[0, 0]:+.5f} D(0.1) {d2[0, 0]:+.5f} least squares "
          f"{r.bare_slopes[0, 0]:+.5f} extrapolated {chi[0, 0]:+.5f} c {c[0, 0]:+.3f} 1/eV^3; "
          f"chi0_12 extrapolated {chi[0, 1]:+.5f} (lsq {r.bare_slopes[0, 1]:+.5f})")
    d1, d2, chis, cs = secants(r, "screened")
    print(f"  {code:5s} screened D(0.05) {d1[0, 0]:+.5f} D(0.1) {d2[0, 0]:+.5f} "
          f"extrapolated {chis[0, 0]:+.5f} c {cs[0, 0]:+.4f}")
print("  the author's run at 0.01 and 0.02 eV: -1.15206 (chi0_12 +0.96906), conv_thr 1e-12")
# the three logged least-squares slopes and the cubic model
logged = {(0.01, 0.02): -1.15206, (0.05, 0.1): -1.13073, (0.1, 0.2): -1.07305}
weight = {k: (k[0]**4 + k[1]**4) / (k[0]**2 + k[1]**2) for k in logged}
for pair in ((0.05, 0.1), (0.1, 0.2)):
    c = (logged[pair] - logged[(0.01, 0.02)]) / (weight[pair] - weight[(0.01, 0.02)])
    print(f"  cubic coefficient from the logged slopes at {pair} and (0.01, 0.02): {c:+.3f} 1/eV^3")

print("2. the sum rule of the tiling, bare, extrapolated slopes (1/eV)")
for code in ("here", "pw.x"):
    s, l = small[code], large[code]
    atom = np.asarray(l.plan.site_atom)
    for label, ss, sl in (("least squares", s.bare_slopes, l.bare_slopes),
                          ("extrapolated", secants(s, "bare")[2], secants(l, "bare")[2])):
        summed = np.array([[sl[p, atom == a].sum() for a in s.perturbed] for p in range(2)])
        print(f"  {code:5s} {label:13s} 2x2x2 summed {np.round(summed[0], 5).tolist()} "
              f"1x1x1 {np.round(ss[0], 5).tolist()} worst difference {np.abs(summed - ss).max():.1e}")

print("3. U at 1x1x1 with the extrapolated chi0 and the straight-line chi (eV)")
for code in ("here", "pw.x"):
    r = small[code]
    chi0 = r._matrix(secants(r, "bare")[2])[0]
    for background in ("neutral", "no"):
        u = np.diag(hubbard_matrix(chi0, r.chi, background))[:2]
        print(f"  {code:5s} {background:7s} extrapolated {np.round(u, 4).tolist()}  "
              f"least squares {np.round(list(r.u(background).values()), 4).tolist()}")
print("  the author's run at 0.01 and 0.02 eV: 2.2368 (neutral), 3.3401 (no)")

print("4. bias of the least-squares bare slope, c = 2.5 1/eV^3, chi0 = -1.153 1/eV")
for pair in ((0.01, 0.02), (0.02, 0.05), (0.025, 0.05), (0.05, 0.1)):
    w = (pair[0]**4 + pair[1]**4) / (pair[0]**2 + pair[1]**2)
    print(f"  +-{pair}: {2.5 * w:+.2e} 1/eV, {100 * 2.5 * w / 1.153:.2f} per cent")
