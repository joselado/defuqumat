"""Is the gap between the two piezoelectric routes the (i, j) antisymmetric part?"""
import glob
import sys

import numpy as np

for path in sorted(glob.glob(sys.argv[1])):
    data = np.load(path)
    if "piezo" not in data:
        continue
    a = data["piezo"]
    scale = np.abs(a).max()
    anti = 0.5 * (a - a.transpose(0, 2, 1))
    sym = 0.5 * (a + a.transpose(0, 2, 1))
    print(path.split("/")[-1])
    print(f"  autodiff: max {scale:.6e}, antisymmetric part in (i, j) {np.abs(anti).max() / scale:.3e}")
    for other in ("piezoz", "piezos"):
        if other in data:
            b = data[other]
            print(f"  {other}: antisymmetric {np.abs(b - b.transpose(0, 2, 1)).max() / scale:.3e}; "
                  f"autodiff - {other} {np.abs(a - b).max() / scale:.3e}; "
                  f"symmetrised autodiff - {other} {np.abs(sym - b).max() / scale:.3e}")
    np.set_printoptions(precision=3, linewidth=150)
    print("  anti / scale:\n", anti / scale)
