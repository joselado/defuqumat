"""Checks (ii) and (iii): the D matrices, the pairing with the atom map, the doublet rules,
O_g and the law of tau. No SCF: only cells, groups and matrices.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/conventions_checks/check2_symmetry_doublets.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from defuqumat.hubbard.occupations import build_ns_symmetry, spinor_ns_components
from defuqumat.io.pwin import parse_pw_input
from defuqumat.projwfc.angular_momentum import orbital_matrices
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import collinear_symmetries, magnetic_symmetries

import orbital_rules as R

np.set_printoptions(precision=5, suppress=True, linewidth=160)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
W = 5
rng = np.random.default_rng(11)
NAMES = ["z2", "-xz", "-yz", "x2-y2", "xy"]


def hermitian(n=W):
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return x + x.conj().T


def describe(rotation):
    n, phi = R.axis_angle(rotation)
    kind = "proper" if np.linalg.det(rotation) > 0 else "improper"
    return f"{kind:8s} axis {np.round(n, 3)} angle {np.degrees(phi):6.1f}"


# =====================================================================================
print("\n=== A. FeO of the guide ===")
feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group, rot, D, mapping = R.group_tables(feo)
print("nsym =", group.nsym, " t_rev:", np.asarray(group.t_rev_array()).tolist(), " spin_flip:", group.spin_flip)
print("atom map is the identity on every atom of:", [int(a) for a in range(mapping.shape[1])
                                                    if np.all(mapping[:, a] == a)], " full map rows (unique):",
      np.unique(mapping, axis=0).tolist())
print("|D D^T - 1| max:", max(np.abs(d @ d.T - np.eye(W)).max() for d in D))
for s in range(group.nsym):
    print(f"   op {s:2d}: {describe(rot[s])}")

# --- the lobe test: is D_g the matrix of the active operation (P_g f)(r) = f(R^-1 r)?
pts = rng.normal(size=(400, 3)); pts /= np.linalg.norm(pts, axis=1)[:, None]
Ypts = R.harmonics(pts)
def lobe(u):
    return np.linalg.lstsq(Ypts, 3 * (pts @ u) ** 2 - 1, rcond=None)[0]
u = np.array([0.3, -0.5, 0.81]); u /= np.linalg.norm(u)
c3 = next(s for s in range(group.nsym) if abs(R.axis_angle(rot[s])[1] - 2 * np.pi / 3) < 1e-6
          and np.linalg.det(rot[s]) > 0)
print(f"lobe test with op {c3} ({describe(rot[c3])}):")
print("   |D c(u) - c(R u)|   =", np.abs(D[c3] @ lobe(u) - lobe(rot[c3] @ u)).max())
print("   |D c(u) - c(R^T u)| =", np.abs(D[c3] @ lobe(u) - lobe(rot[c3].T @ u)).max())
print("   |D^T c(u) - c(R u)| =", np.abs(D[c3].T @ lobe(u) - lobe(rot[c3] @ u)).max())

# --- site group of Fe1 (atom 2), irreps by characters
fe1 = 2
ops = [s for s in range(group.nsym) if mapping[s, fe1] == fe1]
Ds, Rs = D[ops], rot[ops]
chars = np.array([np.trace(d) for d in Ds])
n_a1 = chars.sum() / len(ops)
n_e = sum(R.chi_e(r) * c for r, c in zip(Rs, chars)) / len(ops)
chi_a2 = np.array([1.0 if R.chi_e(r) != 0 else -1.0 for r in Rs])
n_a2 = (chi_a2 * chars).sum() / len(ops)
print(f"site group of Fe1: {len(ops)} operations; d shell = {n_a1:.3f} A1g + {n_a2:.3f} A2g + {n_e:.3f} Eg")
p_a1 = sum(Ds) / len(ops)
a1 = R.projector_range(p_a1)[:, 0]
a1 = a1 if a1[np.argmax(np.abs(a1))] > 0 else -a1
print("a1g vector (code order", NAMES, "):", a1)

X_cubic = np.diag([1.0, 0, 0, 1.0, 0])          # projector on the cubic eg pair
print("|[X_cubic, D_g]| max over the site group:", max(np.abs(X_cubic @ d - d @ X_cubic).max() for d in Ds))
# trigonal operator: matrix of P2(n.r) in the shell, n = [111]
idx = np.arange(40000) + 0.5
zz = 1 - 2 * idx / 40000; rr = np.sqrt(1 - zz * zz); ph = np.pi * (1 + 5 ** 0.5) * idx
sphere = np.stack([rr * np.cos(ph), rr * np.sin(ph), zz], 1)
Ys = R.harmonics(sphere)
n111 = np.ones(3) / np.sqrt(3)
T_trig = 4 * np.pi * np.einsum("d,da,db->ab", 0.5 * (3 * (sphere @ n111) ** 2 - 1), Ys, Ys) / len(sphere)
print("|[T_trig, D_g]| max before the group average (quadrature error):",
      max(np.abs(T_trig @ d - d @ T_trig).max() for d in Ds))
T_trig = sum(d @ T_trig @ d.T for d in Ds) / len(Ds)
print("|[T_trig, D_g]| max:", max(np.abs(T_trig @ d - d @ T_trig).max() for d in Ds),
      "  |[T_trig, X_cubic]|:", np.abs(T_trig @ X_cubic - X_cubic @ T_trig).max())

L = orbital_matrices(2)
copies = R.doublets(Ds, Rs, X_cubic)
projectors = [p for _, p in copies]
print("reference eigenvalues of the two copies (0 = t2g-derived, 1 = eg-derived):", [v for v, _ in copies])
refl = R.reflections(Ds, projectors)
trn = R.turns(Ds, projectors)
print("reflections on the doublets (site index -> op):", [(i, ops[i]) for i in refl])
for i in refl:
    print(f"      op {ops[i]:2d}: {describe(Rs[i])}")
print("turns on the doublets:", [(ops[i], describe(Rs[i])) for i in trn])
g0 = R.named_turn(Ds, Rs, projectors)
sig0 = R.named_reflection(Ds, Rs, projectors)
print(f"named turn of the specification: op {ops[g0]} ({describe(Rs[g0])})")
print(f"named reflection of the specification: op {ops[sig0]} ({describe(Rs[sig0])})")
n_axis = R.axis_angle(Rs[g0])[0]
L_n = np.einsum("i,iab->ab", n_axis, L)

def report(tag, bases):
    for (value, B), label in zip(bases, ("t2g-derived", "eg-derived")):
        o = B.T @ Ds[g0] @ B
        det, alpha = R.turn_of_theta(o)[0], R.doublet_angle(o)
        g_l = -np.imag(B[:, 0] @ L_n @ B[:, 1])
        print(f"   [{tag}] {label:12s} a = {np.round(B[:, 0], 5)}  b = {np.round(B[:, 1], 5)}")
        print(f"        O of the named turn: det {det:+d}, doublet angle alpha = {alpha:+7.1f} deg;"
              f"  <L.n> = {g_l:+.4f} tau^y;  largest-component margin of a: "
              f"{np.sort(np.abs(B[:, 0]))[-1] - np.sort(np.abs(B[:, 0]))[-2]:.3f}")

print("\n-- the rule of the plan, for each of the three mirrors (same reference, lambda = 0)")
seen_axes = []
for i in refl:
    n, _ = R.axis_angle(Rs[i]); n = R.sign_normalised(n)
    if any(np.abs(n - m).max() < 1e-6 for m in seen_axes):
        continue
    seen_axes.append(n)
    bases, _, _ = R.basis(Ds, Rs, X_cubic, "plan", sigma=i)
    report(f"plan, mirror axis {np.round(n, 3)}", bases)
print("-- the rule of the specification")
bases_spec, _, _ = R.basis(Ds, Rs, X_cubic, "spec")
report("spec", bases_spec)
for i in refl:
    n, _ = R.axis_angle(Rs[i]); n = R.sign_normalised(n)
    bases, _, _ = R.basis(Ds, Rs, X_cubic, "spec", sigma=i)
    print(f"   spec rule forced on mirror axis {np.round(n, 3)} (op {ops[i]}): angles of the named turn",
          [R.doublet_angle(B.T @ Ds[g0] @ B) for _, B in bases],
          " theta shift of copy 1 against the named mirror:",
          round(R.turn_of_theta(bases_spec[1][1].T @ bases[1][1])[1], 1))

print("\n-- mixing of the two copies: X = X_cubic + lambda T_trig; a fixed state read in the upper copy")
state = np.zeros(W, complex); state[0] = np.cos(0.4); state[3] = np.sin(0.4) * np.exp(0.9j)
ns_state = np.outer(state.conj(), state)                         # the code's layout
for lam in (-0.3, -0.01, -1e-5, 0.0, 1e-5, 0.01, 0.3):
    X = X_cubic + lam * T_trig
    line = f"   lambda {lam:+8.5f}:"
    for rule in ("plan", "spec"):
        bases, sg, _ = R.basis(Ds, Rs, X, rule, sigma=sig0)
        B = bases[1][1]
        tau = R.tau_from_ns(B.T @ ns_state @ B)
        angles = [R.doublet_angle(Bc.T @ Ds[g0] @ Bc) for _, Bc in bases]
        line += f"  {rule}: b = {np.round(B[:, 1], 3)} tau(x,y,z) = {np.round(tau, 3)} turn {angles}"
    print(line)

print("-- the same sweep, margin of the largest component of a (tie check), both copies")
for lam in np.linspace(-3, 3, 13):
    bases, _, _ = R.basis(Ds, Rs, X_cubic + lam * T_trig, "spec", sigma=sig0, gap=1e-6)
    print(f"   lambda {lam:+5.2f}: eigenvalues {[round(v, 3) for v, _ in bases]} margins",
          [round(float(np.sort(np.abs(B[:, 0]))[-1] - np.sort(np.abs(B[:, 0]))[-2]), 3) for _, B in bases],
          " a vectors", [np.round(B[:, 0], 3) for _, B in bases])
try:
    R.doublets(Ds, Rs, 0 * X_cubic + 1e-5 * T_trig, gap=1e-3)
    print("   gap guard: NOT fired")
except ValueError as error:
    print("   gap guard fired:", error)

# law of tau on the single site, all operations, random Hermitian block
worst = 0.0
for rule, bases in (("spec", bases_spec),):
    for _, B in bases:
        ns = hermitian()
        for d in Ds:
            o = B.T @ d @ B
            tau0 = R.tau_from_ns(B.T @ ns @ B)
            tau1 = R.tau_from_ns(B.T @ (d @ ns @ d.T) @ B)
            worst = max(worst, np.abs(tau1 - R.tau_law(o) @ tau0).max(),
                        np.abs(o @ o.T - np.eye(2)).max())
print("FeO: |tau(D ns D^T) - law(O_g) tau(ns)| and |O O^T - 1|, worst over the site group:", worst)
dets = [int(round(np.linalg.det(bases_spec[0][1].T @ d @ bases_spec[0][1]))) for d in Ds]
print("   det O_g over the site group:", dets, " equal for the two copies:",
      all(np.abs(bases_spec[0][1].T @ d @ bases_spec[0][1] - bases_spec[1][1].T @ d @ bases_spec[1][1]).max() < 1e-10 for d in Ds))


# =====================================================================================
print("\n=== B. kagome: the pairing of D_s with the atom map (a three-fold orbit) ===")
KAGOME = """&control
 calculation = 'scf'
/
&system
 ibrav = 4, celldm(1) = 10.0, celldm(3) = 1.6, nat = 3, ntyp = 1,
 ecutwfc = 20, occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS crystal
 Fe 0.5 0.0 0.0
 Fe 0.0 0.5 0.0
 Fe 0.5 0.5 0.0
K_POINTS automatic
 2 2 2 0 0 0
"""
kag = build_system(parse_pw_input(KAGOME))
group, rot, D, mapping = R.group_tables(kag)
cycles = sum(not np.array_equal(m[m], np.arange(3)) for m in mapping)
print("nsym =", group.nsym, " operations whose permutation is a 3-cycle:", cycles)
M = np.array([R.neighbour_tensor(kag, a) for a in range(3)])
right = max(np.abs(M[mapping[s, a]] - D[s] @ M[a] @ D[s].T).max() for s in range(group.nsym) for a in range(3))
inverse = np.argsort(mapping, axis=1)
wrong = max(np.abs(M[inverse[s, a]] - D[s] @ M[a] @ D[s].T).max() for s in range(group.nsym) for a in range(3))
wrong_t = max(np.abs(M[mapping[s, a]] - D[s].T @ M[a] @ D[s]).max() for s in range(group.nsym) for a in range(3))
print("geometric tensor: |M[g(i)] - D_g M[i] D_g^T| =", right, "  with the inverse map:", wrong,
      "  with D^T:", wrong_t, "  scale:", np.abs(M).max())
setup = SimpleNamespace(types=[0, 0, 0], atoms=[0, 1, 2], noncolin=False,
                        species=[SimpleNamespace(l=2)], nslot=3, ldmx=W)
average = build_ns_symmetry(setup, kag.cell, kag.structure, group)
ns = rng.normal(size=(2, 3, W, W)); ns = ns + np.swapaxes(ns, -1, -2)
got = np.asarray(average.apply(jnp.asarray(ns)))
explicit = np.zeros_like(ns); other = np.zeros_like(ns)
for s in range(group.nsym):
    for a in range(3):
        explicit[:, mapping[s, a]] += np.einsum("ik,zkl,jl->zij", D[s], ns[:, a], D[s]) / group.nsym
        other[:, a] += np.einsum("ik,zkl,jl->zij", D[s], ns[:, mapping[s, a]], D[s]) / group.nsym
print("NsSymmetry.apply against sum_s D_s ns[i] D_s^T put at g(i):", np.abs(got - explicit).max(),
      "  against the same put at g^-1(i):", np.abs(got - other).max())
law = max(np.abs(got[:, mapping[s, a]] - np.einsum("ik,zkl,jl->zij", D[s], got[:, a], D[s])).max()
          for s in range(group.nsym) for a in range(3))
print("the averaged ns obeys ns[g(i)] = D_g ns[i] D_g^T to", law)


# =====================================================================================
def site_bases(system, group, rot, D, mapping, atoms, rule, reference):
    out = {}
    for atom in atoms:
        ops = [s for s in range(group.nsym) if mapping[s, atom] == atom]
        bases, sigma, turn = R.basis(D[ops], rot[ops], reference[atom], rule)
        out[atom] = (bases, ops[sigma], ops[turn])
    return out


def o_matrices(D, mapping, bases, copy):
    """O[s, i] = B_{g(i)}^T D_g B_i."""
    return {(s, i): bases[int(mapping[s, i])][0][copy][1].T @ D[s] @ bases[i][0][copy][1]
            for s in range(len(D)) for i in bases}


print("\n=== C. two like atoms at +-(u,u,u) in the rhombohedral cell: sites related by inversion ===")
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
group, rot, D, mapping = R.group_tables(pair)
print("nsym =", group.nsym, " site group order:", int(np.sum(mapping[:, 0] == 0)))
Mref = {a: R.neighbour_tensor(pair, a) for a in (0, 1)}
print("reference covariance |M[g(i)] - D M[i] D^T|:",
      max(np.abs(Mref[int(mapping[s, a])] - D[s] @ Mref[a] @ D[s].T).max() for s in range(group.nsym) for a in (0, 1)))
inv = next(s for s in range(group.nsym) if np.abs(rot[s] + np.eye(3)).max() < 1e-8)
c2 = next(s for s in range(group.nsym) if mapping[s, 0] == 1 and np.linalg.det(rot[s]) > 0)
for rule in ("plan", "spec"):
    bases = site_bases(pair, group, rot, D, mapping, (0, 1), rule, Mref)
    print(f" rule {rule}: reflection ops {[(a, bases[a][1], describe(rot[bases[a][1]])) for a in (0, 1)]}")
    print(f"            turn ops {[(a, bases[a][2], describe(rot[bases[a][2]])) for a in (0, 1)]}")
    for copy in (0, 1):
        O = o_matrices(D, mapping, bases, copy)
        print(f"   copy {copy} (reference eigenvalue {bases[0][0][copy][0]:.4f}): |B_0 - B_1| = "
              f"{np.abs(bases[0][0][copy][1] - bases[1][0][copy][1]).max():.2e};"
              f"  O(inversion, 0->1) = {np.round(O[(inv, 0)], 4).tolist()};"
              f"  O(C2 op {c2}, 0->1): det, 2alpha = {R.turn_of_theta(O[(c2, 0)])}")
    # the law of tau across the two sites, all operations
    worst = 0.0
    for copy in (0, 1):
        O = o_matrices(D, mapping, bases, copy)
        ns = hermitian()
        for s in range(group.nsym):
            for i in (0, 1):
                j = int(mapping[s, i])
                Bi, Bj = bases[i][0][copy][1], bases[j][0][copy][1]
                worst = max(worst, np.abs(R.tau_from_ns(Bj.T @ (D[s] @ ns @ D[s].T) @ Bj)
                                          - R.tau_law(O[(s, i)]) @ R.tau_from_ns(Bi.T @ ns @ Bi)).max())
    print(f"   law of tau over all (g, i): {worst:.2e};  det O over (g, site 0), copy 0:",
          [int(round(np.linalg.det(o_matrices(D, mapping, bases, 0)[(s, 0)]))) for s in range(group.nsym)])
bases_pair = site_bases(pair, group, rot, D, mapping, (0, 1), "spec", Mref)

# --- collinear spin flip on this pair: moments +-z
moments = np.array([[0, 0, 1.0], [0, 0, -1.0]])
flip_group = collinear_symmetries(pair.cell, pair.structure, group, moments, spin_flip=True)
fg, frot, fD, fmap = R.group_tables(pair, flip_group)
flags = np.asarray(flip_group.spin_flip_array())
print(" collinear antiferromagnet with use_spinflip: nsym =", flip_group.nsym, " flipped:", flags.tolist(),
      " atom images of site 0:", fmap[:, 0].tolist())
setup = SimpleNamespace(types=[0, 0], atoms=[0, 1], noncolin=False, species=[SimpleNamespace(l=2)], nslot=2, ldmx=W)
average = build_ns_symmetry(setup, pair.cell, pair.structure, flip_group)
ns = rng.normal(size=(2, 2, W, W)); ns = ns + np.swapaxes(ns, -1, -2)
sym = np.asarray(average.apply(jnp.asarray(ns)))
swap = max(np.abs(sym[(z if not flags[s] else 1 - z), fmap[s, i]] - fD[s] @ sym[z, i] @ fD[s].T).max()
           for s in range(fg.nsym) for i in (0, 1) for z in (0, 1))
noswap = max(np.abs(sym[z, fmap[s, i]] - fD[s] @ sym[z, i] @ fD[s].T).max()
             for s in range(fg.nsym) for i in (0, 1) for z in (0, 1))
print("   averaged ns: |ns[s', g(i)] - D ns[s, i] D^T| with s' = 1 - s on a flipped operation:", swap,
      "  with s' = s always:", noswap)
B0, B1 = bases_pair[0][0][1][1], bases_pair[1][0][1][1]
print("   tau (x,y,z) of copy 1: site 0 up", np.round(R.tau_from_ns(B0.T @ sym[0, 0] @ B0), 4),
      " site 1 down", np.round(R.tau_from_ns(B1.T @ sym[1, 1] @ B1), 4),
      " site 1 up", np.round(R.tau_from_ns(B1.T @ sym[0, 1] @ B1), 4))

# --- spinor antiferromagnet on this pair: moments +-[111], operations with t_rev
axis = np.ones(3) / np.sqrt(3)
mag_group = magnetic_symmetries(pair.cell, pair.structure, group, np.array([axis, -axis]))
mg, mrot, mD, mmap = R.group_tables(pair, mag_group)
trev = np.asarray(mag_group.t_rev_array())
print(" spinor antiferromagnet along +-[111]: nsym =", mag_group.nsym, " t_rev:", trev.tolist(),
      " images of site 0:", mmap[:, 0].tolist())
setup = SimpleNamespace(types=[0, 0], atoms=[0, 1], noncolin=True, species=[SimpleNamespace(l=2)], nslot=2, ldmx=W)
average = build_ns_symmetry(setup, pair.cell, pair.structure, mag_group)
x = rng.normal(size=(2, 2, 2, W, W)) + 1j * rng.normal(size=(2, 2, 2, W, W))
x = x + np.conj(np.einsum("stnab->tsnba", x))
sym = average.apply(jnp.asarray(x.reshape(4, 2, W, W)))
total, m = (np.asarray(v) for v in spinor_ns_components(sym))
own = {0: axis, 1: -axis}
channel = {(i, c): 0.5 * (total[i] + sign * np.einsum("a,aij->ij", own[i], m[:, i]))
           for i in (0, 1) for c, sign in (("maj", 1.0), ("min", -1.0))}
print("   trace moment of the averaged ns, site 0 and 1:",
      np.round(np.real(np.trace(m[:, 0], axis1=-2, axis2=-1)), 4), np.round(np.real(np.trace(m[:, 1], axis1=-2, axis2=-1)), 4))
for copy in (0, 1):
    O = {(s, i): bases_pair[int(mmap[s, i])][0][copy][1].T @ mD[s] @ bases_pair[i][0][copy][1]
         for s in range(mg.nsym) for i in (0, 1)}
    errs = {"det * (-1)^t_rev": 0.0, "det only": 0.0, "flip if det=-1 or t_rev": 0.0}
    for s in range(mg.nsym):
        for i in (0, 1):
            j = int(mmap[s, i])
            for c in ("maj", "min"):
                Bi, Bj = bases_pair[i][0][copy][1], bases_pair[j][0][copy][1]
                t0 = R.tau_from_ns(Bi.T @ channel[(i, c)] @ Bi)
                t1 = R.tau_from_ns(Bj.T @ channel[(j, c)] @ Bj)
                det = np.linalg.det(O[(s, i)])
                for name, sign in (("det * (-1)^t_rev", det * (-1) ** trev[s]), ("det only", det),
                                   ("flip if det=-1 or t_rev", -1.0 if (det < 0 or trev[s]) else 1.0)):
                    law = R.tau_law(O[(s, i)]); law[1, 1] = sign
                    errs[name] = max(errs[name], np.abs(t1 - law @ t0).max())
    B0 = bases_pair[0][0][copy][1]
    print(f"   copy {copy}: tau(maj, site 0) = {np.round(R.tau_from_ns(B0.T @ channel[(0, 'maj')] @ B0), 4)};"
          f" errors of the three candidate laws: { {k: float(np.round(v, 12)) for k, v in errs.items()} }")
print("   (det, t_rev) of the operations that keep site 0, copy 1:",
      [(int(round(np.linalg.det(bases_pair[0][0][1][1].T @ mD[s] @ bases_pair[0][0][1][1]))), int(trev[s]))
       for s in range(mg.nsym) if mmap[s, 0] == 0])


# =====================================================================================
print("\n=== D. four like atoms on four <111> axes of a simple cubic cell: sites related by a threefold axis ===")
FOUR = """&control
 calculation = 'scf'
/
&system
 ibrav = 1, celldm(1) = 10.0, nat = 4, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe  0.21 -0.21 -0.21
 Fe -0.21  0.21 -0.21
 Fe -0.21 -0.21  0.21
K_POINTS automatic
 2 2 2 0 0 0
"""
four = build_system(parse_pw_input(FOUR))
group, rot, D, mapping = R.group_tables(four)
print("nsym =", group.nsym, " site group order:", int(np.sum(mapping[:, 0] == 0)))
Mref = {a: R.neighbour_tensor(four, a) for a in range(4)}
print("reference covariance:", max(np.abs(Mref[int(mapping[s, a])] - D[s] @ Mref[a] @ D[s].T).max()
                                   for s in range(group.nsym) for a in range(4)))
c3 = next(s for s in range(group.nsym) if np.linalg.det(rot[s]) > 0
          and np.abs(R.axis_angle(rot[s])[0] - np.ones(3) / np.sqrt(3)).max() < 1e-6
          and abs(R.axis_angle(rot[s])[1] - 2 * np.pi / 3) < 1e-6)
print(f"threefold axis: op {c3} ({describe(rot[c3])}), atom map {mapping[c3].tolist()}")
for rule in ("plan", "spec"):
    bases = site_bases(four, group, rot, D, mapping, range(4), rule, Mref)
    print(f" rule {rule}:")
    for a in range(4):
        print(f"   site {a}: reflection op {bases[a][1]:2d} ({describe(rot[bases[a][1]])});"
              f" turn op {bases[a][2]:2d} ({describe(rot[bases[a][2]])})")
        for copy in (0, 1):
            B = bases[a][0][copy][1]
            print(f"      copy {copy}: a = {np.round(B[:, 0], 4)}  b = {np.round(B[:, 1], 4)}")
    for copy in (0, 1):
        O = o_matrices(D, mapping, bases, copy)
        print(f"   copy {copy}: (det, 2 alpha) of O(C3) for i = 0..3 -> g(i) = {mapping[c3].tolist()}:",
              [R.turn_of_theta(O[(c3, i)]) for i in range(4)])
    worst = 0.0
    for copy in (0, 1):
        O = o_matrices(D, mapping, bases, copy)
        ns = hermitian()
        for s in range(group.nsym):
            for i in range(4):
                j = int(mapping[s, i])
                Bi, Bj = bases[i][0][copy][1], bases[j][0][copy][1]
                worst = max(worst, np.abs(R.tau_from_ns(Bj.T @ (D[s] @ ns @ D[s].T) @ Bj)
                                          - R.tau_law(O[(s, i)]) @ R.tau_from_ns(Bi.T @ ns @ Bi)).max(),
                            np.abs(O[(s, i)] @ O[(s, i)].T - np.eye(2)).max())
    same = all(np.abs(o_matrices(D, mapping, bases, 0)[k] @ np.linalg.inv(o_matrices(D, mapping, bases, 1)[k])
                      - np.eye(2) * np.sign((o_matrices(D, mapping, bases, 0)[k] @ o_matrices(D, mapping, bases, 1)[k].T)[0, 0])).max() < 1e-9
               for k in [(s, i) for s in range(group.nsym) for i in range(4)])
    print(f"   law of tau and orthogonality of O over all (g, i): {worst:.2e};"
          f"  O of copy 0 equals O of copy 1 up to an overall sign for every (g, i): {same}")
    # the wrong object: B_i^T D^T B_g(i) is the inverse; B_g(i)^T D^T B_i is not orthogonal in general
    O = o_matrices(D, mapping, bases, 0)
    alt = max(np.abs(bases[i][0][0][1].T @ D[s].T @ bases[int(mapping[s, i])][0][0][1] - O[(s, i)].T).max()
              for s in range(group.nsym) for i in range(4))
    bad = max(np.abs((bases[int(mapping[s, i])][0][0][1].T @ D[s].T @ bases[i][0][0][1])
                     @ (bases[int(mapping[s, i])][0][0][1].T @ D[s].T @ bases[i][0][0][1]).T - np.eye(2)).max()
              for s in range(group.nsym) for i in range(4))
    print(f"   |B_i^T D^T B_g(i) - O^T| = {alt:.2e};  B_g(i)^T D^T B_i is off orthogonal by {bad:.2e}")
