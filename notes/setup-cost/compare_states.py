"""Old against new after the same iterations: energy, eigenvalues, density, ns.

    python compare_states.py <old.npz> <new.npz>
"""
import sys

import numpy as np

old, new = (np.load(p) for p in sys.argv[1:3])
for key in ("energy", "eigenvalues", "density", "ns"):
    a, b = old[key], new[key]
    if a.size == 0:
        continue
    d = np.abs(a - b).max()
    print(f"{key:12s} {str(a.shape):24s} identical {np.array_equal(a, b)!s:5s} "
          f"max |diff| {d:.3e}  relative {d / max(np.abs(a).max(), 1e-300):.3e}")
