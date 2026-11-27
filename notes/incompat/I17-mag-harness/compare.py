"""Wedge against closed grid, column charges, for each rule. numpy only.

usage: compare.py <npzdir> <wedge stem> <closed stem>
"""
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
w = np.load(d / f"{sys.argv[2]}.npz")
c = np.load(d / f"{sys.argv[3]}.npz")


def charges(data, key):
    # occupations already carry the k weight
    return np.einsum("kcn,kn->c", data[key], data["occupations"])


print(f"{sys.argv[2]}: nsym={int(w['nsym'])} nk wedge={w['weights'].size} closed={c['weights'].size}")
print(f"  E wedge {float(w['energy'])!r} closed {float(c['energy'])!r} diff {float(w['energy'] - c['energy']):.3e} Ry")
print(f"  m wedge {w['magnetization']} closed {c['magnetization']}")
closed = charges(c, "proj_flip")
assert np.allclose(closed, charges(c, "proj_raw"))
labels = w["labels"]  # atom, wfc, l, j, mj, index
# the scale: m_j against -m_j on the closed grid
asym = 0.0
for i, row in enumerate(labels):
    for k, other in enumerate(labels):
        if (row[:4] == other[:4]).all() and abs(row[4] + other[4]) < 1e-8:
            asym = max(asym, abs(closed[i] - closed[k]))
print(f"  closed grid: total {closed.sum():.6f}, max |q(m_j) - q(-m_j)| = {asym:.3e}")
for key in ("proj_flip", "proj_unitary", "proj_naive", "proj_drop", "proj_irt", "proj_raw"):
    if key not in w:
        continue
    q = charges(w, key)
    print(f"  {key:13s} wedge - closed: max {np.abs(q - closed).max():.3e}  total {q.sum():.6f}")
# the per-shell sums, blind to the m_j rule
shells = {}
for i, row in enumerate(labels):
    shells.setdefault(tuple(row[:4]), []).append(i)
for key in ("proj_flip", "proj_unitary", "proj_raw"):
    q = charges(w, key)
    print(f"  {key:13s} shell sums: max {max(abs(q[ix].sum() - closed[ix].sum()) for ix in shells.values()):.3e}")
