"""Stage 2 design, check 1: the penalty on the pseudospin in the code's indices, on FeO.

No SCF and no pseudopotential. The cell, the group and the D matrices come from the
package; the occupation matrices are those of the Stage 1.0 record (four_k2_*.npz).

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/design_checks/check1_functional_feo.py
"""
import os
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.occupations import build_ns_symmetry, ns_block_from_orbitals
from defuqumat.hubbard.orbitals import OrbitalBasis, doublet_seed, orbital_order
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import cartesian_rotations

np.set_printoptions(precision=5, suppress=True, linewidth=170)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
STAGE1 = os.path.join(ROOT, "notes", "spin-orbital", "stage1")
W = 5
rng = np.random.default_rng(7)

feo = build_system(parse_pw_input(open(os.path.join(ROOT, "docs/figures/dft-plus-u_feo/feo.in")).read()))
group = feo.symmetry_group(parent=True)
FE1, FE2 = 2, 3
X = np.diag([1.0, 0, 0, 1.0, 0])                       # the cubic eg projector
basis = OrbitalBasis.build(feo, {FE1: 2, FE2: 2}, {FE1: X, FE2: X})
setup = SimpleNamespace(types=[1, 2], atoms=[FE1, FE2], noncolin=False, nslot=2, ldmx=W,
                        ldims=(W, W), species=[None, SimpleNamespace(l=2), SimpleNamespace(l=2)])

print("\n=== A. the basis ===")
for k, m in enumerate(basis.multiplets[FE1]):
    print(f"  multiplet {k}: {m.name:28s} reference {m.reference:+.3f}  vectors:\n{basis.vectors[FE1][k].T}")
doublets = basis.doublets(FE1)
K = next(k for k in doublets if abs(basis.multiplets[FE1][k].reference) < 0.5)      # the t2g-derived pair
KA = next(k for k, m in enumerate(basis.multiplets[FE1]) if m.dimension == 1)
print("  the t2g-derived doublet is multiplet", K, " the singlet a1g is multiplet", KA)
print("  vectors of Fe1 and Fe2 equal:", all(np.abs(basis.vectors[FE1][k] - basis.vectors[FE2][k]).max() < 1e-12
                                              for k in range(len(basis.vectors[FE1]))))
frame = basis.frames[FE1]
print("  reflection axis", np.round(frame.reflection_axis, 4), " turn axis", np.round(frame.turn_axis, 4),
      " turn angle", np.degrees(frame.turn_angle))


def gammas(atom, k):
    """(Gamma_z, Gamma_x) of doublet k: tau_z = sum(Gamma_z * n), tau_x = sum(Gamma_x * n)."""
    a, b = basis.doublet_vectors(atom, k).T
    return np.outer(a, a) - np.outer(b, b), np.outer(a, b) + np.outer(b, a)


def gamma_pair(atom, k, theta0):
    gz, gx = gammas(atom, k)
    return (np.cos(theta0) * gz + np.sin(theta0) * gx,          # parallel
            -np.sin(theta0) * gz + np.cos(theta0) * gx)         # perpendicular


print("\n=== B. the states of the Stage 1.0 record: channel, slot, tau ===")
for run in "bcd":
    ns = np.load(os.path.join(STAGE1, f"four_k2_{run}.npz"))["ns"]
    print(f" run ({run}): ns shape {ns.shape}; |ns - ns^T| max {np.abs(ns - np.swapaxes(ns, -1, -2)).max():.1e}")
    order = orbital_order(ns, setup, basis)
    for slot, atom in enumerate(setup.atoms):
        traces = [float(np.trace(ns[s, slot])) for s in (0, 1)]
        minority = int(np.argmin(traces))
        gz, gx = gammas(atom, K)
        tz, tx = float(np.sum(gz * ns[minority, slot])), float(np.sum(gx * ns[minority, slot]))
        o = order[atom]["minority"]
        print(f"   atom {atom} slot {slot}: Tr ns[0], Tr ns[1] = {traces[0]:.3f}, {traces[1]:.3f} -> minority is "
              f"ns[{minority}]; tau_z, tau_x from Gamma = {tz:+.4f}, {tx:+.4f}; orbital_order: tau = "
              f"{np.round(o.tau[K], 4)}, theta = {o.theta[K]}; a1g-eg' block = {np.round(o.blocks[(min(KA, K), max(KA, K))], 4).ravel()}"
              f"; fillings {np.round(o.fillings, 3)}")

print("\n=== C. w = Tr(Gamma_perp n) on a doublet seed ===")
theta0 = np.radians(25.0)
gpar, gperp = gamma_pair(FE1, K, theta0)
print("  Gamma_perp symmetric:", np.abs(gperp - gperp.T).max(), " real dtype:", gperp.dtype,
      " eigenvalues:", np.round(np.linalg.eigvalsh(gperp), 6))
worst = 0.0
for theta in np.radians([0, 25, 40, 115, 205, 300]):
    v = np.real(doublet_seed(basis, FE1, K, theta))
    block = np.real(ns_block_from_orbitals(v, [1.0]))
    w_perp, w_par = np.sum(gperp * block), np.sum(gpar * block)
    worst = max(worst, abs(w_perp - np.sin(theta - theta0)), abs(w_par - np.cos(theta - theta0)))
print("  max |tau_perp - sin(theta - theta0)|, |tau_par - cos(theta - theta0)| over six seeds:", worst)

print("\n=== D. the gradient: jax.grad against lambda w Gamma, and the factor of two ===")
lam = 0.7
slot, spin = 1, 0                                    # Fe2, whose majority is down: minority is ns[0]
gam = np.zeros((1, 2, W, W)); gam[0, spin] = gamma_pair(FE2, K, theta0)[1]
slots = np.array([slot]); target = np.array([0.0])


def penalty(ns):
    blocks = ns[:, slots]                                             # (2, nfix, W, W)
    w = jnp.einsum("isab,siab->i", jnp.asarray(gam), blocks)
    return 0.5 * lam * jnp.sum((w - target) ** 2)


ns = rng.normal(size=(2, 2, W, W)); ns = 0.5 * (ns + np.swapaxes(ns, -1, -2))
v = np.asarray(jax.grad(penalty)(jnp.asarray(ns)))
w = float(np.sum(gam[0, spin] * ns[spin, slot]))
formula = np.zeros_like(ns); formula[spin, slot] = lam * w * gam[0, spin]
print("  |grad - lambda w Gamma| max:", np.abs(v - formula).max(), "  |grad - grad^T| max:",
      np.abs(v - np.swapaxes(v, -1, -2)).max(), " dtype", v.dtype)
print("  the potential is zero in the other channel and on the other atom:",
      np.abs(v[1 - spin]).max(), np.abs(v[spin, 1 - slot]).max())
# finite difference along a symmetric direction d: dP = sum(V * d)
d = rng.normal(size=ns.shape); d = 0.5 * (d + np.swapaxes(d, -1, -2)); eps = 1e-5
fd = (float(penalty(jnp.asarray(ns + eps * d))) - float(penalty(jnp.asarray(ns - eps * d)))) / (2 * eps)
print("  finite difference along a symmetric direction:", fd, " sum(V d):", float(np.sum(v * d)))
# the naive form tau_x = 2 N01 and what its gradient is
a, b = basis.doublet_vectors(FE2, K).T


def naive(block):
    n = jnp.asarray(basis.doublet_vectors(FE2, K)).T @ block @ jnp.asarray(basis.doublet_vectors(FE2, K))
    return 2.0 * n[0, 1]


g_naive = np.asarray(jax.grad(naive)(jnp.asarray(ns[spin, slot])))
gz, gx = gammas(FE2, K)
print("  d(2 N01)/dn = 2 a b^T: |g - 2 a b^T| =", np.abs(g_naive - 2 * np.outer(a, b)).max(),
      "; antisymmetric part norm", np.linalg.norm(0.5 * (g_naive - g_naive.T)),
      "; its symmetric part equals Gamma_x = a b^T + b a^T:", np.abs(0.5 * (g_naive + g_naive.T) - gx).max())
print("  on a symmetric n both forms give the same tau_x:", float(naive(jnp.asarray(ns[spin, slot]))),
      float(np.sum(gx * ns[spin, slot])))

print("\n=== E. which operations keep a target ===")
rot = np.asarray(cartesian_rotations(feo.cell, group))
symmetry = build_ns_symmetry(setup, feo.cell, feo.structure, group)


def describe(s):
    from defuqumat.hubbard.orbitals import axis_angle
    n, phi = axis_angle(rot[s])
    return f"{'proper  ' if np.linalg.det(rot[s]) > 0 else 'improper'} axis {np.round(n, 3)} angle {np.degrees(phi):5.1f}"


def kept(theta_fe1, theta_fe2):
    """Operations that keep the target direction (Gamma_par) and those that keep only the penalty."""
    t = np.zeros((2, 2, W, W)); q = []
    for sl, (atom, th, sp) in enumerate(((FE1, theta_fe1, 1), (FE2, theta_fe2, 0))):
        par, perp = gamma_pair(atom, K, th)
        t[sp, sl] = par
        g = np.zeros((2, 2, W, W)); g[sp, sl] = perp
        q.append(g)
    images_t = np.asarray(symmetry.images(jnp.asarray(t)))
    images_q = [np.asarray(symmetry.images(jnp.asarray(g))) for g in q]
    big = sum(np.outer(g.ravel(), g.ravel()) for g in q)
    direction, functional = [], []
    for s in range(group.nsym):
        if np.abs(images_t[s] - t).max() < 1e-8:
            direction.append(s)
        moved = sum(np.outer(im[s].ravel(), im[s].ravel()) for im in images_q)
        if np.abs(moved - big).max() < 1e-8:
            functional.append(s)
    return direction, functional


for s in range(group.nsym):
    det, alpha = basis.turn(s, FE1, K)
    print(f"   op {s:2d}: {describe(s)}  on the doublet: det {det:+d}, 2 alpha = {np.degrees(2 * alpha) % 360:6.1f}")
for label, th1, th2 in (("theta0 = 0 on both", 0.0, 0.0), ("theta0 = 120 on both", 120.0, 120.0),
                        ("theta0 = 30 on both", 30.0, 30.0), ("theta0 = 90 on both", 90.0, 90.0),
                        ("theta0 = 180 on both", 180.0, 180.0), ("theta0 = 0 and 120", 0.0, 120.0),
                        ("theta0 = 30 and -30", 30.0, -30.0)):
    direction, functional = kept(np.radians(th1), np.radians(th2))
    print(f"  {label:22s}: the direction is kept by {len(direction):2d} operations {direction}; "
          f"the penalty alone by {len(functional):2d} {functional}")

print("\n=== F. the group average of a state on a line that the group keeps only as a line ===")
theta = np.radians(30.0)
v = np.real(doublet_seed(basis, FE1, K, theta))
state = np.zeros((2, 2, W, W)); state[1, 0] = ns_block_from_orbitals(v, [1.0]); state[0, 1] = state[1, 0]
direction, functional = kept(theta, theta)
images = np.asarray(symmetry.images(jnp.asarray(state)))
avg = sum(images[s] for s in functional) / len(functional)
gz, gx = gammas(FE1, K)
par, perp = gamma_pair(FE1, K, theta)
tz, tx = float(np.sum(gz * avg[1, 0])), float(np.sum(gx * avg[1, 0]))
print("  seed at theta = 30 on both atoms: tau_z, tau_x =", float(np.sum(gz * state[1, 0])), float(np.sum(gx * state[1, 0])))
print("  the penalty of the target 30 is kept by the operations", functional, "and the direction by", direction)
print("  after the average over those", len(functional), "operations: tau_z, tau_x =", tz, tx,
      " theta =", np.degrees(np.arctan2(tx, tz)), " tau_par, tau_perp against the target:",
      float(np.sum(par * avg[1, 0])), float(np.sum(perp * avg[1, 0])))

print("\n=== G. the two sheets: the block between a1g and the doublet, and a seed on a named sheet ===")
ua = basis.vectors[FE1][KA][:, 0]
a_vec, b_vec = basis.doublet_vectors(FE1, K).T
for run in "cd":
    ns = np.load(os.path.join(STAGE1, f"four_k2_{run}.npz"))["ns"]
    block = ns[1, 0]                                              # Fe1, minority
    m = np.array([ua @ block @ a_vec, ua @ block @ b_vec])
    values, vectors = np.linalg.eigh(block)
    top = vectors[:, -1]
    coeff = np.array([ua @ top, a_vec @ top, b_vec @ top])
    coeff = coeff * np.sign(coeff[1])
    print(f"  run ({run}): m = (<a1g|n|a>, <a1g|n|b>) = {np.round(m, 4)}, half angle of m = "
          f"{np.degrees(np.arctan2(m[1], m[0])):.2f} deg; top minority orbital (eigenvalue {values[-1]:.3f}) on "
          f"(a1g, a, b) = {np.round(coeff, 4)}, beta = atan2(doublet, a1g) = "
          f"{np.degrees(np.arctan2(np.hypot(coeff[1], coeff[2]), coeff[0])):.2f} deg")


def sheet_seed(theta, beta, chi=None):
    """cos(beta) a1g + sin(beta) (cos(chi) a + sin(chi) b), chi = theta/2 unless given."""
    chi = theta / 2 if chi is None else chi
    return np.cos(beta) * ua + np.sin(beta) * (np.cos(chi) * a_vec + np.sin(chi) * b_vec)


ns_c = np.load(os.path.join(STAGE1, "four_k2_c.npz"))["ns"]
top_c = np.linalg.eigh(ns_c[1, 0])[1][:, -1]
for beta in (64.0, 70.53):
    print(f"  overlap of the seed (theta 0, beta {beta}) with the top orbital of (c): "
          f"{abs(sheet_seed(0.0, np.radians(beta)) @ top_c):.4f}")
diag = {"[11-1]": (1, 1, -1), "[1-11]": (1, -1, 1), "[-111]": (-1, 1, 1), "[111]": (1, 1, 1)}
# Cartesian (xy, yz, zx) -> code order (z2, -xz, -yz, x2-y2, xy)
def a1g_of(n):
    n1, n2, n3 = n
    xy, yz, zx = n1 * n2, n2 * n3, n3 * n1
    return np.array([0.0, -zx, -yz, 0.0, xy]) / np.sqrt(3.0)
for name, n in diag.items():
    v = a1g_of(n)
    block = np.outer(v, v)
    tz, tx = float(np.sum(gz * block)), float(np.sum(gx * block))
    m = np.array([ua @ block @ a_vec, ua @ block @ b_vec])
    print(f"  a1g{name}: tau_z, tau_x = {tz:+.4f}, {tx:+.4f}, |tau| = {np.hypot(tz, tx):.4f}, theta = "
          f"{np.degrees(np.arctan2(tx, tz)) % 360 if np.hypot(tz, tx) > 1e-9 else float('nan'):.2f}, half angle of m = "
          f"{np.degrees(np.arctan2(m[1], m[0])) % 360 if np.linalg.norm(m) > 1e-9 else float('nan'):.2f}")
for name, v in (("xy", np.array([0, 0, 0, 0, 1.0])), ("yz", np.array([0, 0, -1.0, 0, 0])), ("zx", np.array([0, -1.0, 0, 0, 0]))):
    block = np.outer(v, v)
    tz, tx = float(np.sum(gz * block)), float(np.sum(gx * block))
    m = np.array([ua @ block @ a_vec, ua @ block @ b_vec])
    print(f"  {name}: tau_z, tau_x = {tz:+.4f}, {tx:+.4f}, |tau| = {np.hypot(tz, tx):.4f}, theta = "
          f"{np.degrees(np.arctan2(tx, tz)) % 360:.2f}, half angle of m = {np.degrees(np.arctan2(m[1], m[0])) % 360:.2f}")
for name, chi in (("(zx - yz)/sqrt2, the vector b", 90.0), ("its image at chi = 30", 30.0), ("and at chi = 150", 150.0)):
    v = sheet_seed(0.0, np.pi / 2, np.radians(chi))
    cart = {"xy": v[4], "yz": -v[2], "zx": -v[1]}
    block = np.outer(v, v)
    tz, tx = float(np.sum(gz * block)), float(np.sum(gx * block))
    print(f"  the point of the rim at chi = {chi:5.1f} ({name}): (xy, yz, zx) = "
          f"({cart['xy']:+.4f}, {cart['yz']:+.4f}, {cart['zx']:+.4f}), theta = {np.degrees(np.arctan2(tx, tz)) % 360:.2f}")
# the cubic quartic f = x^4 + y^4 + z^4 on (yz, zx, xy), as a model of the single-ion landscape only
def quartic(v):
    return float(v[4] ** 4 + v[2] ** 4 + v[1] ** 4)
print("  model f = xy^4 + yz^4 + zx^4 (1/3 on a diagonal, 1 on an axis): along the meridian of each theta,")
for deg in (0.0, 15.0, 30.0, 45.0, 60.0):
    betas = np.radians(np.linspace(1.0, 179.0, 3561))
    f = np.array([quartic(sheet_seed(np.radians(deg), bt)) for bt in betas])
    inner = [i for i in range(1, len(f) - 1) if f[i] < f[i - 1] and f[i] < f[i + 1]]
    tops = [i for i in range(1, len(f) - 1) if f[i] > f[i - 1] and f[i] > f[i + 1]]
    print(f"    theta = {deg:4.1f}: minima at beta = {[round(float(np.degrees(betas[i])), 2) for i in inner]} "
          f"with f = {[round(float(f[i]), 4) for i in inner]} and |tau| = {[round(float(np.sin(betas[i]) ** 2), 3) for i in inner]}; "
          f"maxima at beta = {[round(float(np.degrees(betas[i])), 2) for i in tops]} with f = {[round(float(f[i]), 4) for i in tops]}")

print("\n=== H. the seed rule on the other sheet, and the C3 image of a seed ===")
DIAGONALS = np.radians([0.0, 240.0, 120.0])          # chi_m of a1g[11-1], a1g[1-11], a1g[-111]


def rule_chi(theta):
    """The one of theta/2, theta/2 + pi that is nearest to the chi_m of a diagonal."""
    def distance(chi):
        return min(abs((chi - d + np.pi) % (2 * np.pi) - np.pi) for d in DIAGONALS)
    return min((theta / 2, theta / 2 + np.pi), key=distance)


def seed_state(theta, beta=np.radians(64.0)):
    """A whole ns: majority full, the minority electron in the sheet seed, on both atoms."""
    v = sheet_seed(theta, beta, rule_chi(theta))
    ns = np.zeros((2, 2, W, W))
    for sl, minority in ((0, 1), (1, 0)):
        ns[1 - minority, sl] = np.eye(W)
        ns[minority, sl] = np.outer(v, v)
    return ns


for deg in (0.0, 30.0, 59.0, 61.0, 100.0, 150.0, 200.0, 270.0, 330.0):
    print(f"  theta = {deg:5.1f}: chi of the rule = {np.degrees(rule_chi(np.radians(deg))) % 360:6.1f}")
s30 = seed_state(np.radians(30.0))
tz, tx = float(np.sum(gz * s30[1, 0])), float(np.sum(gx * s30[1, 0]))
print(f"  the seed at 30: theta = {np.degrees(np.arctan2(tx, tz)):.4f}, |tau| = {np.hypot(tz, tx):.4f} (sin^2 64 = {np.sin(np.radians(64.0)) ** 2:.4f})")
images = np.asarray(symmetry.images(jnp.asarray(s30)))
for s in range(group.nsym):
    det, alpha = basis.turn(s, FE1, K)
    if det != 1 or abs(np.degrees(2 * alpha) % 360 - 120.0) > 1e-6:
        continue
    tz, tx = float(np.sum(gz * images[s][1, 0])), float(np.sum(gx * images[s][1, 0]))
    print(f"  op {s:2d} ({describe(s)}, alpha = {np.degrees(alpha) % 360:.1f}): image of the 30 degree seed has theta = "
          f"{np.degrees(np.arctan2(tx, tz)) % 360:.4f}; |image - seed of the rule at 150| = "
          f"{np.abs(images[s] - seed_state(np.radians(150.0))).max():.1e}; against the other sheet at 150: "
          f"{np.abs(images[s][1, 0] - np.outer(sheet_seed(0, np.radians(64.0), np.radians(75.0)), sheet_seed(0, np.radians(64.0), np.radians(75.0)))).max():.3f}")
keep = [s for s in range(group.nsym) if np.abs(images[s] - s30).max() < 1e-8]
print("  operations that keep the 30 degree sheet seed:", keep)
s0 = seed_state(0.0)
images0 = np.asarray(symmetry.images(jnp.asarray(s0)))
print("  operations that keep the 0 degree sheet seed:", [s for s in range(group.nsym) if np.abs(images0[s] - s0).max() < 1e-8])
