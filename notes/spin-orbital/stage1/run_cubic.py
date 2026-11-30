"""Stage 1.0: what the occupied minority orbital of each converged state is, in cubic
terms. Overlap of the top minority natural orbital of each Fe with the a1g-type
orbital of each body diagonal, (n1 n2 xy + n2 n3 yz + n3 n1 zx)/sqrt3, and with
xy, yz, zx. From the saved arrays only (numpy, no SCF). Also the ns distance of the
Newton run from seed (c) to the plain run (d)."""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(f"{HERE}/orbitals.npz")
coef = z["coef"]                       # Y_m = sum_p coef[m, p] P_p, P = xy, yz, zx, x2-y2, 3z2-r2
inv = np.linalg.inv(coef)              # P_p = sum_m inv[p, m] Y_m
poly = {n: inv[i] / np.linalg.norm(inv[i]) for i, n in enumerate(["xy", "yz", "zx", "x2-y2", "3z2-r2"])}
targets = {}
for n in ([1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]):
    v = n[0] * n[1] * poly["xy"] + n[1] * n[2] * poly["yz"] + n[2] * n[0] * poly["zx"]
    targets["a1g[%s]" % "".join("%+d" % x for x in n).replace("+", "")] = v / np.linalg.norm(v)
for name in ("xy", "yz", "zx"):
    targets[name] = poly[name]

files = sorted(glob.glob(f"{HERE}/four_k*_*.npz")) + sorted(glob.glob(f"{HERE}/hold_*.npz"))
print("overlap |<top minority orbital|target>| per Fe (Fe1; Fe2)")
print("file".ljust(22), "  ".join(t.ljust(14) for t in targets))
for path in files:
    ns = np.load(path)["ns"]
    row = []
    for slot in range(ns.shape[1]):
        m = 1 if np.trace(ns[0, slot]) >= np.trace(ns[1, slot]) else 0
        w, v = np.linalg.eigh(0.5 * (ns[m, slot, :5, :5] + ns[m, slot, :5, :5].T))
        row.append({t: abs(v[:, -1] @ vec) for t, vec in targets.items()})
    print(os.path.basename(path).ljust(22),
          "  ".join(f"{row[0][t]:.4f};{row[1][t]:.4f}".ljust(14) for t in targets))

newton_c = f"{HERE}/hold_c_newton.npz"
plain_d = f"{HERE}/four_k2_d.npz"
if os.path.exists(newton_c):
    a, b = np.load(newton_c), np.load(plain_d)
    d = [float(np.linalg.norm(a["ns"][:, s] - b["ns"][:, s])) for s in range(a["ns"].shape[1])]
    print(f"Newton from seed (c) against plain (d): |dns| per Fe = {np.round(d, 6).tolist()}, "
          f"dE = {float(a['energy']) - float(b['energy']):+.3e} Ry")
