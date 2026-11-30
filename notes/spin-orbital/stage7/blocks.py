"""The a1g-e_g' block of the minority channel from the saved spinor ns, numpy only.

Vectors of the cubic-reference basis of FeO (the guide's DFT+U page prints them):
e_g' a = (0, .408, .408, 0, .816), b = (0, .707, -.707, 0, 0), a1g = (0, .577, .577, 0, -.577)
in the code's harmonics. The minority block is (total - e.m)/2 with e the axis of Tr m,
total = uu + dd, m = (du + ud, i(ud - du), uu - dd) (spinor_ns_components)."""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
a = np.array([0, 1, 1, 0, 2]) / np.sqrt(6)
b = np.array([0, 1, -1, 0, 0]) / np.sqrt(2)
s = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)
for path in sorted(glob.glob(os.path.join(HERE, "runs", "k*_111_*.npz"))):
    ns = np.load(path)["ns"]
    uu, du, ud, dd = ns[0], ns[1], ns[2], ns[3]
    total, m = uu + dd, np.stack([du + ud, 1j * (ud - du), uu - dd])
    out = []
    for slot in range(ns.shape[1]):
        e = np.real(np.trace(m[:, slot], axis1=-2, axis2=-1))
        e = e / np.linalg.norm(e)
        n = 0.5 * (total[slot, :5, :5] - np.einsum("a,aij->ij", e, m[:, slot, :5, :5]))
        blk = np.array([s @ n @ a, s @ n @ b])
        out.append(f"|a1g-eg'| = {np.linalg.norm(blk):.4f} (a: {blk[0]:.4f}, b: {blk[1]:.4f})")
    print(os.path.basename(path)[:-4], " | ".join(out))
