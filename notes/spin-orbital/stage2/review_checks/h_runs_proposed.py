"""Review check H: are the runs proposed in REVIEW.md F2 what they are said to be? No SCF.

1. FeO, target 0 on both irons with a length row, under the group of four that keeps the
   target: the guard passes, the mirror acts on the doublet, and the k-set is a wedge.
   The same for the group {E, i} of the 30 degree seed: the average is the identity on ns.
2. hcp Co of tests/data/qe/co-hcp-anisotropy-sr.in (two like Co atoms): which operations
   exchange the atoms, and whether a subgroup that exchanges them keeps a target that is
   not on a mirror, so that the average mixes the two atoms under an active penalty.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/h_runs_proposed.py
"""
import itertools
import os
from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.ftm import build_constraints, require_kept_targets
from defuqumat.hubbard.occupations import build_ns_symmetry
from defuqumat.hubbard.orbitals import OrbitalBasis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import (atom_mapping, cartesian_rotations, operation_keys,
                                       subgroup)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])
rng = np.random.default_rng(1)


def entries_for(basis, atoms, spins, thetas, doublet=0, length=None):
    return tuple((atom, spin, tuple(float(x) for x in basis.doublet_vectors(atom, doublet)[:, 0]),
                  tuple(float(x) for x in basis.doublet_vectors(atom, doublet)[:, 1]),
                  float(np.radians(t)), 1.0, length)
                 for atom, spin, t in zip(atoms, spins, thetas))


def passes(constraint, symmetry):
    try:
        require_kept_targets(constraint, symmetry)
        return True
    except ValueError:
        return False


print("=== 1. FeO ===")
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group = feo.symmetry_group(parent=True)
FE1, FE2 = 2, 3
basis = OrbitalBasis.build(feo, {FE1: 2, FE2: 2}, {FE1: CUBIC, FE2: CUBIC})
setup = SimpleNamespace(types=[1, 2], atoms=[FE1, FE2], noncolin=False, nslot=2, ldmx=W,
                        ldims=(W, W), species=[None, SimpleNamespace(l=2), SimpleNamespace(l=2)])
ns = rng.normal(size=(2, 2, W, W)); ns = 0.5 * (ns + np.swapaxes(ns, -1, -2))
for label, members, thetas, length in (("group of four, target 0, length 0.8", (0, 1, 10, 11), (0.0, 0.0), 0.8),
                                       ("{E, i}, target 30", (0, 11), (30.0, 30.0), None)):
    sub = subgroup(group, members)
    symmetry = build_ns_symmetry(setup, feo.cell, feo.structure, sub)
    c = build_constraints(setup, (), 1.0, [], orbital=entries_for(basis, (FE1, FE2), (1, 0), thetas, length=length),
                          nspin=2)
    averaged = np.asarray(symmetry.apply(jnp.asarray(ns)))
    kept = feo.with_kept_operations(tuple(operation_keys(group)[m] for m in members))
    print(f"  {label}: guard passes {passes(c, symmetry)}; |apply(ns) - ns| on a random symmetric ns "
          f"{np.abs(averaged - ns).max():.2e}; k-points {len(kept.kpoints.weights)} "
          f"(nosym grid {int(np.prod(feo.kpoints.grid)) if feo.kpoints.grid is not None else '?'})")

print("\n=== 2. hcp Co ===")
text = open(os.path.join(ROOT, "tests/data/qe/co-hcp-anisotropy-sr.in")).read()
co = build_system(parse_pw_input(text))
cgroup = co.symmetry_group(parent=True)
mapping = np.asarray(atom_mapping(co.cell, co.structure, cgroup))
rot = np.asarray(cartesian_rotations(co.cell, cgroup))
exchange = [s for s in range(cgroup.nsym) if mapping[s, 0] == 1]
print("  operations", cgroup.nsym, "; those that exchange the two Co:", exchange)
cbasis = OrbitalBasis.build(co, {0: 2, 1: 2}, None)
doublets = cbasis.doublets(0)
print("  multiplets of Co 0:", [(m.name, m.dimension) for m in cbasis.multiplets[0]], "doublets", doublets)
csetup = SimpleNamespace(types=[0, 0], atoms=[0, 1], noncolin=False, nslot=2, ldmx=W, ldims=(W, W),
                         species=[SimpleNamespace(l=2)])


def closure(gens):
    n = cgroup.nsym

    def index(m):
        return next(i for i in range(n) if np.abs(rot[i] - m).max() < 1e-8)

    members = {index(np.eye(3)), *gens}
    while True:
        new = {index(rot[i] @ rot[j]) for i in members for j in members} | members
        if new == members:
            return tuple(sorted(members))
        members = new


subs = sorted({closure(g) for size in (1, 2) for g in itertools.combinations(range(cgroup.nsym), size)},
              key=lambda g: (len(g), g))
cns = rng.normal(size=(2, 2, W, W)); cns = 0.5 * (cns + np.swapaxes(cns, -1, -2))
for d in doublets:
    for thetas in ((30.0, 30.0), (30.0, -30.0), (30.0, 150.0)):
        c = build_constraints(csetup, (), 1.0, [], orbital=entries_for(cbasis, (0, 1), (1, 1), thetas, doublet=d),
                              nspin=2)
        found = []
        for members in subs:
            if len(members) == 1 or not any(m in exchange for m in members):
                continue
            symmetry = build_ns_symmetry(csetup, co.cell, co.structure, subgroup(cgroup, members))
            if passes(c, symmetry):
                moved = np.abs(np.asarray(symmetry.apply(jnp.asarray(cns))) - cns).max()
                dets = sorted({cbasis.turn(m, 0, d)[0] for m in members if m in exchange})
                found.append((members, dets, round(float(moved), 2)))
        print(f"  doublet {d}, targets {thetas}: subgroups that exchange the atoms and keep the targets: "
              f"{[(m, dets) for m, dets, _ in found][:4]}{' ...' if len(found) > 4 else ''} ({len(found)} in all)")

print("\n=== 3. hcp Co: can the system be cut to such a subgroup? ===")
keys = operation_keys(cgroup)
for members in ((4, 19), (16, 19), (4, 5, 18, 19)):
    try:
        kept = co.with_kept_operations(tuple(keys[m] for m in members))
        print(f"  operations {members}: kept, k-points {len(kept.kpoints.weights)} "
              f"(grid {tuple(int(x) for x in co.kpoints.grid)})")
    except Exception as error:
        print(f"  operations {members}: {type(error).__name__}: {str(error)[:120]}")
