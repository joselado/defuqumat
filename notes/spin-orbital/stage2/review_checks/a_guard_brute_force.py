"""Review check A: require_kept_targets against the group average, by brute force.

No SCF and no pseudopotential. Every subgroup of the 12 operations of FeO, a grid of
targets (equal and unequal on the two irons), and the cell "pair" under use_spinflip.
Ground truth: the average ``NsSymmetry.apply`` of a state built on the target must keep
its tau. The guard may refuse more than that (it may not refuse less).

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/a_guard_brute_force.py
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
from defuqumat.system.symmetry import cartesian_rotations, collinear_symmetries, subgroup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])


def subgroups(rot):
    """All subgroups, as sorted index tuples, from the Cartesian matrices."""
    n = len(rot)

    def index(m):
        return next(i for i in range(n) if np.abs(rot[i] - m).max() < 1e-8)

    table = np.array([[index(rot[i] @ rot[j]) for j in range(n)] for i in range(n)])
    identity = index(np.eye(3))
    found = set()
    for size in (1, 2, 3):
        for gens in itertools.combinations(range(n), size):
            members = {identity, *gens}
            while True:
                new = {int(table[i, j]) for i in members for j in members} | members
                if new == members:
                    break
                members = new
            found.add(tuple(sorted(members)))
    return sorted(found, key=lambda g: (len(g), g))


def state(basis, atoms, spins, thetas, kind):
    """A collinear ns with the minority orbital of each atom built on its target angle.

    kind 'rim': the doublet orbital; 'sheet+' / 'sheet-': 64 degrees from a1g on the sheet
    chi = theta/2 or theta/2 + 180.
    """
    ns = np.zeros((2, len(atoms), W, W))
    for slot, (atom, spin, theta) in enumerate(zip(atoms, spins, thetas)):
        a, b = basis.doublet_vectors(atom, 0).T
        u = basis.vectors[atom][2][:, 0]
        chi = theta / 2 + (np.pi if kind == "sheet-" else 0.0)
        beta = np.pi / 2 if kind == "rim" else np.radians(64.0)
        v = np.cos(beta) * u + np.sin(beta) * (np.cos(chi) * a + np.sin(chi) * b)
        ns[spin, slot] = np.outer(v, v)
        ns[1 - spin, slot] = np.eye(W)
    return ns


def tau(basis, atoms, spins, ns):
    out = []
    for slot, (atom, spin) in enumerate(zip(atoms, spins)):
        a, b = basis.doublet_vectors(atom, 0).T
        n = ns[spin, slot]
        out.append((a @ n @ a - b @ n @ b, 2 * a @ n @ b))
    return np.array(out)


def sweep(label, system, group, setup, basis, atoms, spins, targets, lams=(1.0, 1.0)):
    rot = np.asarray(cartesian_rotations(system.cell, group))
    subs = subgroups(rot)
    print(f"\n=== {label}: {group.nsym} operations, {len(subs)} subgroups, {len(targets)} target sets ===")
    passes = refused_kept = wrong = total = 0
    tau_kept_m_lost = 0
    for members in subs:
        if len(members) == 1:
            continue
        sub = subgroup(group, members)
        symmetry = build_ns_symmetry(setup, system.cell, system.structure, sub)
        for thetas in targets:
            entries = tuple((atom, spin, tuple(basis.doublet_vectors(atom, 0)[:, 0]),
                             tuple(basis.doublet_vectors(atom, 0)[:, 1]), float(t), lam, None)
                            for atom, spin, t, lam in zip(atoms, spins, thetas, lams))
            constraint = build_constraints(setup, (), 1.0, [], orbital=entries, nspin=2)
            try:
                require_kept_targets(constraint, symmetry)
                passed = True
            except ValueError:
                passed = False
            kept_tau, kept_all = True, True
            for kind in ("rim", "sheet+", "sheet-"):
                ns = state(basis, atoms, spins, thetas, kind)
                averaged = np.asarray(symmetry.apply(jnp.asarray(ns)))
                if np.abs(tau(basis, atoms, spins, averaged) - tau(basis, atoms, spins, ns)).max() > 1e-9:
                    kept_tau = False
                if np.abs(averaged - ns).max() > 1e-9:
                    kept_all = False
            total += 1
            passes += passed
            if passed and not kept_tau:
                wrong += 1
                print("  HOLE: guard passes, the average moves tau:", members, np.degrees(thetas))
            if not passed and kept_tau:
                refused_kept += 1
            if passed and kept_tau and not kept_all:
                tau_kept_m_lost += 1
    print(f"  cases {total}; guard passes {passes}; passes with tau moved by the average (holes) {wrong}; "
          f"refused although tau of all three states is kept {refused_kept}; "
          f"passes where tau is kept but the a1g-doublet block of a sheet state is averaged {tau_kept_m_lost}")


# ---------------------------------------------------------------- FeO
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group = feo.symmetry_group(parent=True)
FE1, FE2 = 2, 3
basis = OrbitalBasis.build(feo, {FE1: 2, FE2: 2}, {FE1: CUBIC, FE2: CUBIC})
setup = SimpleNamespace(types=[1, 2], atoms=[FE1, FE2], noncolin=False, nslot=2, ldmx=W,
                        ldims=(W, W), species=[None, SimpleNamespace(l=2), SimpleNamespace(l=2)])
grid = np.radians(np.arange(0, 360, 15))
targets = [(t, t) for t in grid] + [(t1, t2) for t1 in grid[::2] for t2 in grid[::2]]
sweep("FeO, minority channels (1, 0)", feo, group, setup, basis, (FE1, FE2), (1, 0), targets)
sweep("FeO, unequal penalties (1, 2) Ry", feo, group, setup, basis, (FE1, FE2), (1, 0),
      [(t, t) for t in grid], lams=(1.0, 2.0))

# the residuals of the row of the unit test that "a guard on the penalty alone would pass"
print("\n=== the test row (30 degrees, operations (0, 5, 6, 11)): which of D, L, Q moves ===")
for theta0, members in ((30.0, (0, 5, 6, 11)), (0.0, (0, 5, 6, 11)), (30.0, tuple(range(12)))):
    sub = subgroup(group, members)
    symmetry = build_ns_symmetry(setup, feo.cell, feo.structure, sub)
    entries = tuple((atom, spin, tuple(basis.doublet_vectors(atom, 0)[:, 0]),
                     tuple(basis.doublet_vectors(atom, 0)[:, 1]), np.radians(theta0), 1.0, None)
                    for atom, spin in ((FE1, 1), (FE2, 0)))
    c = build_constraints(setup, (), 1.0, [], orbital=entries, nspin=2)
    rows = np.zeros((len(c.slot), 2, 2, W, W))
    for i, slot in enumerate(c.slot):
        rows[i, :, slot] = c.gamma[i]
    flat = rows.reshape(len(rows), -1)
    q = np.einsum("ci,cj->ij", flat, flat)
    d_res = q_res = 0.0
    dim = np.asarray(symmetry.images(c.direction))
    rim = np.stack([np.asarray(symmetry.images(r)) for r in rows], axis=1)
    for s in range(sub.nsym):
        d_res = max(d_res, np.abs(dim[s] - c.direction).max())
        moved = rim[s].reshape(len(rows), -1)
        q_res = max(q_res, np.abs(np.einsum("ci,cj->ij", moved, moved) - q).max())
    print(f"  theta0 = {theta0:5.1f}, operations {members}: residual of D {d_res:.3e}, of Q {q_res:.3e} (L is zero)")

# ---------------------------------------------------------------- the pair with spin flips
PAIR = """&control
 calculation = 'scf'
/
&system
 ibrav = 0, celldm(1) = 8.19, nat = 2, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
CELL_PARAMETERS {alat}
0.50 0.50 1.00
0.50 1.00 0.50
1.00 0.50 0.50
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe -0.21 -0.21 -0.21
K_POINTS automatic
 2 2 2 0 0 0
"""
pair = build_system(parse_pw_input(PAIR))
full = pair.symmetry_group(parent=True)
moments = np.array([[0, 0, 1.0], [0, 0, -1.0]])
flip = collinear_symmetries(pair.cell, pair.structure, full, moments, spin_flip=True)
print("\npair: full group", full.nsym, "; with use_spinflip", flip.nsym, "flipped",
      np.asarray(flip.spin_flip_array()).tolist())
try:
    pbasis = OrbitalBasis.build(pair, {0: 2, 1: 2}, {0: CUBIC, 1: CUBIC})
    psetup = SimpleNamespace(types=[0, 0], atoms=[0, 1], noncolin=False, nslot=2, ldmx=W,
                             ldims=(W, W), species=[SimpleNamespace(l=2)])
    grid = np.radians(np.arange(0, 360, 30))
    targets = [(t1, t2) for t1 in grid for t2 in grid]
    # atom 0 majority up (minority channel 1), atom 1 majority down (minority channel 0)
    sweep("pair, use_spinflip, minority channels (1, 0)", pair, flip, psetup, pbasis, (0, 1), (1, 0), targets)
    # the wrong channel on atom 1 (both in channel 1): the guard must refuse whatever a flip maps
    sweep("pair, use_spinflip, channel 1 on both atoms", pair, flip, psetup, pbasis, (0, 1), (1, 1), targets)
except Exception as error:  # report, the cell is the design's open item
    print("pair: could not build:", type(error).__name__, error)
