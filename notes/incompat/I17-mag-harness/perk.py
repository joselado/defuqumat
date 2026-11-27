"""Per-k differences between the rules on the wedge, multiplet sums. numpy only."""
import sys
from pathlib import Path

import numpy as np

w = np.load(Path(sys.argv[1]) / f"{sys.argv[2]}.npz")
eig, occ = w["eigenvalues"], w["occupations"]
per_band = np.abs(occ).max(axis=0)
occupied = int(np.count_nonzero(per_band > 1e-3 * per_band.max()))


def groups(ik):
    start = 0
    for band in range(1, occupied + 1):
        if band == occupied or abs(eig[ik, band] - eig[ik, start]) > 1e-5:
            yield start, band
            start = band


flip = w["proj_flip"]
for rule in ("unitary", "naive", "drop", "raw"):
    other = w[f"proj_{rule}"]
    per_k = []
    for ik in range(eig.shape[0]):
        worst = 0.0
        for a, b in groups(ik):
            worst = max(worst, np.abs(flip[ik, :, a:b].sum(-1) - other[ik, :, a:b].sum(-1)).max())
        per_k.append(worst)
    print(f"{rule:8s} per-k max |rule - flip|: " + " ".join(f"{x:.1e}" for x in per_k))
print("weights", np.round(w["weights"] / w["weights"].min()).astype(int))
