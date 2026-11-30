"""H: a kept set carried into another spin regime, and a kept set that is not a group."""
import sys, os, warnings
import numpy as np
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import cartesian_rotations
from defuqumat.hubbard.orbitals import _operation_keys, _require_closed
WT = sys.argv[1]
FEO = open(os.path.join(WT, "docs/figures/dft-plus-u_feo/feo.in")).read()
feo = build_system(parse_pw_input(FEO))
parent = feo.symmetry_group(parent=True)
keys = _operation_keys(parent)
R = np.asarray(cartesian_rotations(feo.cell, parent))
# the four operations that keep a seed in d_z2: E, i, the twofold axis [1 -1 0] and its mirror
n = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
c2 = 2 * np.outer(n, n) - np.eye(3)
four = [k for k, r in zip(keys, R) if any(np.abs(r - m).max() < 1e-8 for m in (np.eye(3), -np.eye(3), c2, -c2))]
child = feo.with_kept_operations(four)
print("collinear: parent", parent.nsym, "kept", child.symmetry_group().nsym, "nk", child.kpoints.nk)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    spinor = child.with_spin(4)
print("spinor child: kept_operations carried:", len(spinor.kept_operations),
      " parent group of the spinor system:", spinor.symmetry_group(parent=True).nsym,
      "with t_rev:", int(spinor.symmetry_group(parent=True).t_rev_array().sum()),
      " group in force:", spinor.symmetry_group().nsym, " nk", spinor.kpoints.nk,
      " warnings:", len(caught))
plain = feo.with_spin(4)
print("spinor without a kept set: group", plain.symmetry_group().nsym, "nk", plain.kpoints.nk)
# a set that is not a group, handed to the System directly
identity = next(k for k, r in zip(keys, R) if np.abs(r - np.eye(3)).max() < 1e-8)
threefold = next(k for k, r in zip(keys, R) if np.linalg.det(r) > 0 and abs(np.trace(r)) < 1e-8)
try:
    _require_closed([identity, threefold]); closed = True
except ValueError:
    closed = False
bad = feo.with_kept_operations([identity, threefold])
print("E and one threefold rotation: closed", closed, "-> with_kept_operations accepts it: nsym",
      bad.symmetry_group().nsym, "nk", bad.kpoints.nk, " (the cyclic group of order 3 gives nk",
      feo.with_kept_operations([k for k, r in zip(keys, R) if np.linalg.det(r) > 0 and (abs(np.trace(r)) < 1e-8 or abs(np.trace(r) - 3) < 1e-8)]).kpoints.nk, ")")
