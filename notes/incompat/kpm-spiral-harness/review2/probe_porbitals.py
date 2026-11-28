"""Second read, probe 7: the local-axis PDOS on a spiral whose atoms carry p orbitals (3s 3p of
Si.pz-vbc on the conical two-species cell), against P203's route on the dense states. No test of
the branch, fast or slow, runs the axis route on l > 0."""
import sys
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__)
ROOT = Path(defuqumat.__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

fast.CELLS["c2-si"] = ("h2-chain-spiral-cone.in", (
    (" H1  1.008  H.pz-vbc.UPF", " Si1 28.086 Si.pz-vbc.UPF"),
    (" H2  1.008  H.pz-vbc.UPF", " Si2 28.086 Si.pz-vbc.UPF"),
    (" H1 0.0000000000", " Si1 0.0000000000"), (" H2 3.0000000000", " Si2 3.0000000000"),
    ("nbnd = 8", "nbnd = 12")))
calc, density, h, _ = fast._cell("c2-si")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    result = fast._kpm_pdos(calc, density, spin_axis="local", axes=fast.C2_AXES)
    print("channels:", [(c.atom, c.l, c.m) for c in result.channels])
    psi, cheb = fast._dense_states(calc, h, result.centre, result.half_width, result.n_moments)
    axes = result.spin_axes
    reference = fast._axis_reference(calc, psi, cheb, axes)
    print(f"local axes on 3s 3p: max |KPM - P203 on the dense states| = "
          f"{np.max(np.abs(result.moments - reference)):.3e}   (mu_0 = 1 per curve)")
    per_l = {}
    for j, c in enumerate(result.channels):
        per_l.setdefault(c.l, []).append(float(np.max(np.abs(result.moments[:, j] - reference[:, j]))))
    print("   per l:", {l: max(v) for l, v in per_l.items()})
    for rule in ("minus", "no-turn"):
        miss = np.abs(result.moments - fast._axis_reference(calc, psi, cheb, axes, rule))
        print(f"   arm {rule}: miss {miss.max():.3e}; on the p columns "
              f"{max(miss[:, j].max() for j, c in enumerate(result.channels) if c.l == 1):.3e}")
    miss = np.abs(result.moments - fast._axis_reference(calc, psi, cheb, axes, turn=False))
    print(f"   arm laboratory axes as turned: miss {miss.max():.3e}")
    # arm on the pairing: the p columns of the reference permuted in m
    perm = np.arange(len(result.channels))
    p = [j for j, c in enumerate(result.channels) if c.l == 1 and c.atom == 0]
    perm[p] = np.roll(p, 1)
    print(f"   arm, the m of atom 1's p shell rotated in the reference: miss "
          f"{np.max(np.abs(result.moments - reference[:, perm])):.3e}")
    # the test V7 helper (paired doubling on h.apply), which does not use atomic_projections
    expected = fast._paired_expected(calc, h, result)
    print(f"   against the paired doubling on h.apply: {np.max(np.abs(result.moments - expected)):.3e}")
    ld = fast._ldos_check(calc, density, h)
    print(f"LDOS at a point with projectors: |got - reference| {np.max(np.abs(ld[0] - ld[1])):.3e},"
          f" arm (down from the up row) {np.max(np.abs(ld[0] - ld[2])):.3e}")
