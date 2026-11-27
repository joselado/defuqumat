"""Where the eigenvalue difference of the magnetic Ni case sits: per band, and how it splits."""
import sys

import numpy as np

from defuqumat.wannier import files

ours = np.load(sys.argv[1])
nb = ours["eig_ev"].shape[1]
nk = ours["eig_ev"].shape[0]
ref = files.read_eig(sys.argv[2], nb, nk).T  # (nk, nb)
d = ours["eig_ev"] - ref
print("max |d|", np.abs(d).max(), "mean d", d.mean())
for n in range(nb):
    print(f"band {n:2d}: mean {d[:, n].mean():+.3e}  min {d[:, n].min():+.3e}  max {d[:, n].max():+.3e}"
          f"  e range {ref[:, n].min():8.3f} {ref[:, n].max():8.3f}")
