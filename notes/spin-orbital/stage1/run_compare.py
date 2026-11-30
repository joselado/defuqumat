"""Stage 1.0: pairwise comparison of the converged runs, from the saved arrays only
(numpy, no SCF). Also run (a) against the guide's symmetric run."""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
k = sys.argv[1] if len(sys.argv) > 1 else "2"
runs = {}
for label in "abcd":
    path = f"{HERE}/four_k{k}_{label}.npz"
    if os.path.exists(path):
        runs[label] = np.load(path)
print("kmesh", k, "runs", list(runs))
for label, z in runs.items():
    print(f"  {label}: E = {float(z['energy']):.9f} Ry, nk = {z['eigenvalues'].shape[1]}, "
          f"k weights {np.round(z['kweights'] / z['kweights'].sum(), 4).tolist()}")
print("pairs: dE (Ry, mRy) and |ns_i - ns_j| per Fe slot")
for i, j in itertools.combinations(runs, 2):
    zi, zj = runs[i], runs[j]
    de = float(zi["energy"]) - float(zj["energy"])
    d = [float(np.linalg.norm(zi["ns"][:, s] - zj["ns"][:, s])) for s in range(zi["ns"].shape[1])]
    print(f"  {i}-{j}: dE = {de:+.6f} Ry = {de * 1e3:+.3f} mRy = {de * 13605.693:+.1f} meV, "
          f"|dns| = {np.round(d, 4).tolist()}")
guide = os.path.join(ROOT, "docs", "figures", "dft-plus-u_feo", "data.npz")
if "a" in runs and os.path.exists(guide) and k == "2":
    g = np.load(guide, allow_pickle=True)
    if "U_energy" in g.files:
        print(f"guide symmetric run (wedge): E = {float(g['U_energy']):.9f} Ry; "
              f"run a - guide = {float(runs['a']['energy']) - float(g['U_energy']):+.3e} Ry")
        if "U_occ" in g.files:
            print("guide ns eigenvalues:", np.round(np.sort(g["U_occ"]), 4).tolist())
