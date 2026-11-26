"""Match the k-points of a spinor run with pw.x's before comparing eigenvalues."""
import sys
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io import read_qe_output
from defuqumat.units import RY_TO_EV

W = Path(defuqumat.__file__).resolve().parents[1]
case, out = sys.argv[1], Path(sys.argv[2])
ref = read_qe_output(out)
calc = Calculator.from_file(W / "tests" / "data" / "qe" / f"{case}.in",
                            pseudo_dir=W / "tests" / "data" / "pseudo", announce=False)
system = calc.system
ours_k = np.asarray(system.kpoints.coords)
print("ours nk", ours_k.shape, "pw.x nk", np.asarray(ref.kpoints).shape)
print("ours weights", np.round(np.asarray(system.kpoints.weights), 4))
print("pw.x weights", np.round(np.asarray(ref.weights), 4))
# Cartesian 2pi/alat for pw.x; ours?
print("ours first k", ours_k[:4])
print("pw.x first k", np.asarray(ref.kpoints)[:4])
scf = calc.get_scf(conv_thr=1e-11, max_iterations=200)
ours = np.asarray(scf.eigenvalues_by_spin) * RY_TO_EV
theirs = np.asarray(ref.eigenvalues)
print(ours.shape, theirs.shape)
print("ours k0", np.round(ours[0, 0, :8], 4))
print("pw.x k0", np.round(theirs[0, 0, :8], 4))
# match each pw.x k-point to ours by coordinates (both cartesian in 2pi/alat?)
cart = ours_k @ np.asarray(system.cell.bg) if ours_k.max() <= 1.0 else ours_k
for name, coords in (("as is", ours_k), ("crystal->cart", ours_k @ np.asarray(system.cell.bg))):
    worst = 0.0
    matched = 0
    for i, k in enumerate(np.asarray(ref.kpoints)):
        d = np.linalg.norm(coords - k, axis=1)
        j = int(np.argmin(d))
        if d[j] < 1e-6:
            matched += 1
            worst = max(worst, np.abs(ours[0, j] - theirs[0, i]).max())
    print(name, "matched", matched, "worst eig diff", worst)
low = 20
best = [min(np.abs(ours[0, j, :low] - theirs[0, i, :low]).max() for i in range(theirs.shape[1]))
        for j in range(ours.shape[1])]
print("each of our k against its best pw.x k, lowest", low, "bands: worst", max(best))
print("same multiset of weights",
      sorted(np.round(np.asarray(system.kpoints.weights), 6))
      == sorted(np.round(np.asarray(ref.weights), 6)))
for j in range(ours.shape[1]):
    d = np.linalg.norm(np.asarray(ref.kpoints) - ours_k[j], axis=1)
    if d.min() < 1e-6:
        i = int(np.argmin(d))
        print(j, "lowest 20", np.abs(ours[0, j, :low] - theirs[0, i, :low]).max(),
              "all", np.abs(ours[0, j] - theirs[0, i]).max())
