"""Two site groups the FeO check does not reach: a tetragonal site (one doublet, xz and yz),
and a site with a threefold axis and no mirror (the fallback for the first vector).

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/conventions_checks/check3_other_site_groups.py
"""
import os
import sys

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from defuqumat.io.pwin import parse_pw_input
from defuqumat.projwfc.angular_momentum import orbital_matrices
from defuqumat.system.builder import build_system

import orbital_rules as R

np.set_printoptions(precision=5, suppress=True, linewidth=160)
L = orbital_matrices(2)

print("\n=== E. one atom in a simple tetragonal cell: site group D4h, Eg = (xz, yz) ===")
TETRA = """&control
 calculation = 'scf'
/
&system
 ibrav = 6, celldm(1) = 7.0, celldm(3) = 1.3, nat = 1, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe 0.0 0.0 0.0
K_POINTS automatic
 2 2 2 0 0 0
"""
tet = build_system(parse_pw_input(TETRA))
group, rot, D, mapping = R.group_tables(tet)


def chi_d4h(rotation):
    n, phi = R.axis_angle(rotation)
    if phi < 1e-6:
        return 2.0
    if abs(phi - np.pi) < 1e-6:
        return -2.0 if abs(abs(n[2]) - 1) < 1e-6 else 0.0
    return 0.0


print("nsym =", group.nsym)
bases, sigma, turn = R.basis(D, rot, np.zeros((5, 5)), "spec", chi=chi_d4h)
B = bases[0][1]
n_s, phi_s = R.axis_angle(rot[sigma]); n_t, phi_t = R.axis_angle(rot[turn])
print(f"named reflection: op {sigma}, det {np.linalg.det(rot[sigma]):+.0f}, axis {np.round(n_s, 3)}, angle {np.degrees(phi_s):.0f}")
print(f"named turn: op {turn}, det {np.linalg.det(rot[turn]):+.0f}, axis {np.round(n_t, 3)}, angle {np.degrees(phi_t):.0f}")
print("a =", np.round(B[:, 0], 5), " b =", np.round(B[:, 1], 5), " (code order z2, -xz, -yz, x2-y2, xy)")
L_n = np.einsum("i,iab->ab", n_t, L)
print("<L.n> per tau^y:", round(float(-np.imag(B[:, 0] @ L_n @ B[:, 1])), 6))
state = (B[:, 0] + 1j * B[:, 1]) / np.sqrt(2)
ns = np.outer(state.conj(), state)
print("state (a + i b)/sqrt2: tau =", np.round(R.tau_from_ns(B.T @ ns @ B), 6),
      " <L> =", np.round([np.real(state.conj() @ L[i] @ state) for i in range(3)], 6))
bases_p, sigma_p, _ = R.basis(D, rot, np.zeros((5, 5)), "plan", chi=chi_d4h)
Bp = bases_p[0][1]
print("rule of the plan with the first reflection of the list (op", sigma_p, "axis",
      np.round(R.axis_angle(rot[sigma_p])[0], 3), "): a =", np.round(Bp[:, 0], 5), " b =", np.round(Bp[:, 1], 5),
      " <L.n> per tau^y:", round(float(-np.imag(Bp[:, 0] @ L_n @ Bp[:, 1])), 6))
for i in R.reflections(D, [bases[0][1] @ bases[0][1].T]):
    bb, _, _ = R.basis(D, rot, np.zeros((5, 5)), "plan", sigma=i, chi=chi_d4h)
    Bq = bb[0][1]
    print(f"   plan rule on reflection op {i:2d} (det {np.linalg.det(rot[i]):+.0f}, axis {np.round(R.axis_angle(rot[i])[0], 3)},"
          f" angle {np.degrees(R.axis_angle(rot[i])[1]):.0f}): a = {np.round(Bq[:, 0], 3)} b = {np.round(Bq[:, 1], 3)}"
          f"  <L_z> per tau^y = {float(-np.imag(Bq[:, 0] @ L[2] @ Bq[:, 1])):+.3f}")

print("\n=== F. the threefold subgroup of the FeO site: a site with no mirror ===")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group, rot, D, mapping = R.group_tables(feo)
keep = [s for s in range(group.nsym) if np.linalg.det(rot[s]) > 0 and abs(R.axis_angle(rot[s])[1] - np.pi) > 1e-6]
print("operations kept:", keep, [round(float(np.degrees(R.axis_angle(rot[s])[1])), 1) for s in keep])
Ds, Rs = D[keep], rot[keep]
X = np.diag([1.0, 0, 0, 1.0, 0])
copies = R.doublets(Ds, Rs, X)
print("reflections on the doublets:", R.reflections(Ds, [p for _, p in copies]))
bases, sigma, turn = R.basis(Ds, Rs, X, "spec")
for (value, B), label in zip(bases, ("t2g-derived", "eg-derived")):
    o = B.T @ Ds[turn] @ B
    print(f"   {label:12s} a = {np.round(B[:, 0], 5)}  b = {np.round(B[:, 1], 5)}  O(named turn): det {R.turn_of_theta(o)[0]:+d}, alpha {R.doublet_angle(o):+.1f}"
          f"  |B^T B - 1| = {np.abs(B.T @ B - np.eye(2)).max():.1e}")
