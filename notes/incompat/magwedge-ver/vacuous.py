"""Verifier, no SCF: is the SHG half of the explicit-sum fast test able to fail?

test_wedge_refusals.py::test_the_magnetic_completions_are_their_explicit_sums_and_leave_a_
plain_group_alone checks shg._completed on random arrays against the explicit sum, on
nickel's group (4/mm'm'). That group holds inversion, and a polar rank-3 tensor averaged
over a group with inversion is zero, so both sides are zero whatever the anti-unitary image.
Here: the size of each side on nickel's group, and on AlAs in a field (-4 2'm', no
inversion), with the correct image and with the image of the shg-sign mutation (A + iB on
the anti-unitary half too).
"""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.response import shg
from defuqumat.system.builder import build_system
from defuqumat.system.wedge import wedge_group

CASES = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "qe"
cells = {
    "nickel, moment along z": (CASES / "ni-soc-nosym.in").read_text().replace(
        " nosym = .true.,", ""),
    "AlAs, B along z": (CASES / "alas-magnetoelectric.in").read_text().replace(
        "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", " 4 4 4 0 0 0"),
}
rng = np.random.default_rng(3)
parts = rng.normal(size=(2, 3, 2, 3, 3, 3)) + 1j * rng.normal(size=(2, 3, 2, 3, 3, 3))
for name, text in cells.items():
    group = wedge_group(build_system(parse_pw_input(text)), quantity="probe", magnetic=True)

    def explicit(sign):
        total = np.zeros(parts.shape[1:], complex)
        for rotation, anti in zip(group.rotations, group.antiunitary):
            term = parts[0] + (sign if anti else 1.0) * 1j * parts[1]
            total += np.einsum("ai,bj,ck,pwijk->pwabc", rotation, rotation, rotation, term)
        return total / group.order

    right, mutated = explicit(-1.0), explicit(+1.0)
    code = shg._completed(parts, group)
    print(f"{name}: order {group.order}, anti {int(group.antiunitary.sum())}, "
          f"inversion in the group {bool(np.any(np.all(np.isclose(group.rotations, -np.eye(3)), axis=(1, 2))))}")
    print(f"   max|explicit, right image| {np.max(np.abs(right)):.3e}, max|explicit, mutated "
          f"image| {np.max(np.abs(mutated)):.3e}, max|code - right| {np.max(np.abs(code - right)):.3e}, "
          f"max|code - mutated| {np.max(np.abs(code - mutated)):.3e}")
