"""Review check I: six small numbers behind sentences of REVIEW.md. No SCF.

1. Would check 6 notice a free run that collapsed to a1g[111]? E(b) - E(c) of the Stage 1
   record against the window ABOVE_FREE.
2. A (0,1,1)_0 card row with a nonzero target on the cell "pair" under use_spinflip.
3. Does equinox warn on a numpy integer in a static field?
4. The lambda identity for the pair 0.25 to 4 Ry: does the residual grow with the step?
5. Which targets pass the guard while the average removes the a1g-doublet block of a sheet
   state (the guard keeps the direction, not the sheet).
6. Check 9 at common angles: (30, 0) and (30, -30) moved to the angles of (30, 30) with the
   measured slopes.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/i_followups.py
"""
import itertools
import json
import os
import warnings
from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.ftm import CollinearConstraint, build_constraints, require_kept_targets
from defuqumat.hubbard.occupations import build_ns_symmetry
from defuqumat.hubbard.orbitals import OrbitalBasis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import cartesian_rotations, collinear_symmetries, subgroup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RUNS = os.path.join(HERE, "..", "runs")
STAGE1 = os.path.join(ROOT, "notes", "spin-orbital", "stage1")
W = 5
CUBIC = np.diag([1.0, 0, 0, 1.0, 0])


def load(name):
    return json.load(open(os.path.join(RUNS, name + ".json")))


print("=== 1. a collapsed free run against ABOVE_FREE ===")
e_b = json.load(open(os.path.join(STAGE1, "four_k2_b.json")))["energy_Ry"]
e_c = json.load(open(os.path.join(STAGE1, "four_k2_c.json")))["energy_Ry"]
held = load("k2_held30_l1")["energy_Ry"]
print(f"  E(b) - E(c) = {1e3 * (e_b - e_c):+.3f} mRy; held(30) - E(b) = {1e3 * (held - e_b):+.3f} mRy, "
      f"held(30) - E(c) = {1e3 * (held - e_c):+.3f} mRy; the window is 1.5 to 2.5 mRy")

print("\n=== 2. (0,1,1)_0 on the pair under use_spinflip ===")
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
flip = collinear_symmetries(pair.cell, pair.structure, pair.symmetry_group(parent=True),
                            np.array([[0, 0, 1.0], [0, 0, -1.0]]), spin_flip=True)
psetup = SimpleNamespace(types=[0, 0], atoms=[0, 1], noncolin=False, nslot=2, ldmx=W, ldims=(W, W),
                         species=[SimpleNamespace(l=2, n=3)])
psym = build_ns_symmetry(psetup, pair.cell, pair.structure, flip)
for label, value in (((0, 1, 1, 0), 0.5), ((0, 1, 1, 0), 0.0), ((0, 0, 0, 0), 0.5)):
    k, p, r, t = label
    c = build_constraints(psetup, [("Fe", 3, 2, k, p, r, t, value)], 1.0, ["Fe"], nspin=2)
    try:
        require_kept_targets(c, psym)
        verdict = "passes"
    except ValueError as error:
        verdict = "refused: " + str(error)[:70]
    print(f"  {label} at {value} on both Fe, 12 operations (6 flipped): {verdict}")

print("\n=== 3. a numpy integer in a static field ===")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    CollinearConstraint(gamma=np.zeros((1, 2, W, W)), target=np.zeros(1), penalty=np.ones(1),
                        scale=np.ones(1), direction=np.zeros((2, 1, W, W)), slot=(0,),
                        labels=((0, "direction", np.int64(1)),), orbital=())
    print("  labels holding np.int64:", [str(w.message)[:60] for w in caught] or "no warning")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    CollinearConstraint(gamma=np.zeros((1, 2, W, W)), target=np.zeros(1), penalty=np.ones(1),
                        scale=np.ones(1), direction=np.zeros((2, 1, W, W)), slot=(0,),
                        labels=((0, "direction", 1),), orbital=((0, 1, (np.float64(1.0),), (0.0,), 0.1, 1.0, None),))
    print("  orbital holding np.float64:", [str(w.message)[:60] for w in caught] or "no warning")

print("\n=== 4. the lambda identity against the step ===")


def by_atom(run):
    return {int(r["atom"]): r for r in run["constraints"]}


def pair_of(r1, r2):
    d_e = r2["energy_Ry"] - r1["energy_Ry"]
    c1, c2 = by_atom(r1), by_atom(r2)
    first, step = 0.0, 0.0
    for atom in c1:
        dtau = np.array(c2[atom]["tau"]) - np.array(c1[atom]["tau"])
        first += 0.5 * (np.array(c1[atom]["gradient"]) + np.array(c2[atom]["gradient"])) @ dtau
        step = max(step, float(np.linalg.norm(dtau)))
    return d_e, first, step


lams = {name: load(f"k2_held30_{name}") for name in ("l025", "l1", "l4")}
for a, b in (("l025", "l1"), ("l1", "l4"), ("l025", "l4")):
    d_e, first, step = pair_of(lams[a], lams[b])
    print(f"  {a} to {b}: dE {d_e:+.4e} Ry, sum - dE {first - d_e:+.2e} Ry ({first / d_e - 1:+.2e} relative), "
          f"|dtau| {step:.4f}; the residual as an error of g: {abs(first - d_e) / step / 2:.1e} Ry per iron")
for name, run in lams.items():
    c = run["constraints"]
    print(f"  {name}: lambda tau_perp of the two irons {c[0]['penalty'] * c[0]['tau_perp']:+.7f} "
          f"{c[1]['penalty'] * c[1]['tau_perp']:+.7f} (difference {abs(c[0]['penalty'] * c[0]['tau_perp'] - c[1]['penalty'] * c[1]['tau_perp']):.1e})")

print("\n=== 5. the guard keeps the direction, not the sheet ===")
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group = feo.symmetry_group(parent=True)
FE1, FE2 = 2, 3
basis = OrbitalBasis.build(feo, {FE1: 2, FE2: 2}, {FE1: CUBIC, FE2: CUBIC})
setup = SimpleNamespace(types=[1, 2], atoms=[FE1, FE2], noncolin=False, nslot=2, ldmx=W,
                        ldims=(W, W), species=[None, SimpleNamespace(l=2), SimpleNamespace(l=2)])
rot = np.asarray(cartesian_rotations(feo.cell, group))


def index(m):
    return next(i for i in range(len(rot)) if np.abs(rot[i] - m).max() < 1e-8)


def closure(gens):
    members = {index(np.eye(3)), *gens}
    while True:
        new = {index(rot[i] @ rot[j]) for i in members for j in members} | members
        if new == members:
            return tuple(sorted(members))
        members = new


subs = sorted({closure(g) for size in (1, 2, 3) for g in itertools.combinations(range(len(rot)), size)},
              key=lambda g: (len(g), g))
a, b = basis.doublet_vectors(FE1, 0).T
u = basis.vectors[FE1][2][:, 0]
lost = {}
for members in subs:
    if len(members) == 1:
        continue
    symmetry = build_ns_symmetry(setup, feo.cell, feo.structure, subgroup(group, members))
    for deg in range(0, 360, 15):
        theta = np.radians(deg)
        entries = tuple((atom, spin, tuple(float(x) for x in a), tuple(float(x) for x in b), float(theta), 1.0, None)
                        for atom, spin in ((FE1, 1), (FE2, 0)))
        c = build_constraints(setup, (), 1.0, [], orbital=entries, nspin=2)
        try:
            require_kept_targets(c, symmetry)
        except ValueError:
            continue
        beta, chi = np.radians(64.0), theta / 2
        v = np.cos(beta) * u + np.sin(beta) * (np.cos(chi) * a + np.sin(chi) * b)
        ns = np.zeros((2, 2, W, W))
        ns[1, 0] = ns[0, 1] = np.outer(v, v)
        ns[0, 0] = ns[1, 1] = np.eye(W)
        averaged = np.asarray(symmetry.apply(jnp.asarray(ns)))
        m_before = np.hypot(u @ ns[1, 0] @ a, u @ ns[1, 0] @ b)
        m_after = np.hypot(u @ averaged[1, 0] @ a, u @ averaged[1, 0] @ b)
        if abs(m_after - m_before) > 1e-9:
            lost.setdefault(deg, []).append((members, round(float(m_after), 6)))
print("  equal targets on both irons that pass the guard and lose |m| of a sheet state (was "
      f"{m_before:.3f}):")
for deg in sorted(lost):
    print(f"    theta0 = {deg:3d}: {len(lost[deg])} subgroups, for example {lost[deg][0][0]} -> |m| = {lost[deg][0][1]}")

print("\n=== 6. check 9 at common angles ===")
base, r0, rm = load("k2_held30_l025"), load("k2_held30_0_l025"), load("k2_held30_m30_l025")
cb = by_atom(base)
for label, run, wanted in (("(30, 0)", r0, {2: cb[2]["theta"], 3: 0.0}),
                           ("(30, -30)", rm, {2: cb[2]["theta"], 3: -cb[3]["theta"]})):
    c = by_atom(run)
    shift = sum(c[atom]["slope_theta"] * (wanted[atom] - c[atom]["theta"]) for atom in c)
    d_e = run["energy_Ry"] - base["energy_Ry"]
    print(f"  {label} - (30, 30): {1e3 * d_e:+.4f} mRy as run; moved to the angles of (30, 30) with its own "
          f"slopes: {1e3 * (d_e + shift):+.4f} mRy (shift {1e3 * shift:+.4f})")
