"""I131 second read: the turn of ns against the turn of the states, independently.

No SCF. Random spinor projections p[b, s, m] stand in for <phi_m s|psi_b>; ns is
built with the einsum of ``hubbard/occupations.py`` (conj on the first index),
the spin density with the formula of ``scf/density.py`` (2 Re, 2 Im of
conj(up) down). The states are turned by ``spinor_rotation(w)`` and both are
rebuilt; ``rotate_ns`` and ``rotation_matrix`` have to agree with the rebuild.
Then ``_turned_ns`` is checked against the rotation that takes the density's
axis to n, and a real-valued ns is passed to see what the cast does.
"""
import warnings

import numpy as np

import defuqumat
from defuqumat.scf.orientation import rotate_ns, rotation_matrix, spinor_rotation
from defuqumat.workflows import anisotropy as A

print("defuqumat from", defuqumat.__file__)
rng = np.random.default_rng(7)
nb, ldim, nslot = 9, 5, 1
p = rng.normal(size=(nb, 2, ldim)) + 1j * rng.normal(size=(nb, 2, ldim))
f = rng.random(nb)


def ns_of(p):
    # occupations.py: "kb,kbnsa,kbntc->stnac" with conj on the first factor.
    n = np.einsum("b,bsa,btc->stac", f, np.conj(p), p)
    return n.reshape((4, nslot, ldim, ldim)) if nslot == 1 else n


def moment_of_ns(ns):
    # Tr over orbitals; rho_ts = N^{st}, so m = sum_st N^{st} sigma_{st}.
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    blocks = ns.reshape((2, 2, nslot, ldim, ldim))
    tr = np.einsum("stnaa->st", blocks)
    return np.real(np.einsum("st,ist->i", tr, sig))


def moment_of_states(p):
    # scf/density.py: m = (2 Re conj(u) d, 2 Im conj(u) d, |u|^2 - |d|^2)
    u, d = p[:, 0], p[:, 1]
    cross = np.sum(f[:, None] * np.conj(u) * d)
    return np.array([2 * cross.real, 2 * cross.imag,
                     np.sum(f[:, None] * (abs(u) ** 2 - abs(d) ** 2))])


ns = ns_of(p)
worst_ns = worst_m = worst_mns = 0.0
for _ in range(20):
    w = rng.normal(size=3) * 1.3
    U = spinor_rotation(w)
    p2 = np.einsum("su,bum->bsm", U, p)
    R = rotation_matrix(w)
    worst_ns = max(worst_ns, np.max(np.abs(rotate_ns(ns, w) - ns_of(p2))))
    worst_m = max(worst_m, np.max(np.abs(moment_of_states(p2) - R @ moment_of_states(p))))
    worst_mns = max(worst_mns, np.max(np.abs(moment_of_ns(rotate_ns(ns, w)) - R @ moment_of_ns(ns))))
print(f"rotate_ns(ns, w) - ns(U psi)             {worst_ns:.2e}")
print(f"m(U psi) - R m(psi), density formula     {worst_m:.2e}")
print(f"m(rotate_ns) - R m(ns)                   {worst_mns:.2e}")
print("moment of ns and of the states agree in sense:",
      np.allclose(moment_of_ns(ns), moment_of_states(p)))

# _turned_ns on a collinear ns along a, density along a, onto n.
def collinear_along(a, rng):
    A_ = rng.normal(size=(ldim, ldim)); A_ = A_ + A_.T
    B_ = rng.normal(size=(ldim, ldim)); B_ = B_ + B_.T
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    sa = np.einsum("i,ist->st", a, sig)
    out = np.zeros((2, 2, ldim, ldim), complex)
    for s in range(2):
        for t in range(2):
            out[s, t] = 0.5 * (A_ + B_) * (s == t) + 0.5 * (A_ - B_) * sa[t, s]
    return out.reshape((4, 1, ldim, ldim)), A_, B_


def density_along(a, shape=(3, 3, 3)):
    charge = 1.0 + rng.random(shape)
    m = 0.4 * rng.random(shape) + 0.05
    return np.concatenate([charge[None], np.asarray(a)[:, None, None, None] * m[None]])


worst = 0.0
for _ in range(10):
    a = rng.normal(size=3); a /= np.linalg.norm(a)
    n = rng.normal(size=3); n /= np.linalg.norm(n)
    nsa, A_, B_ = collinear_along(a, rng)
    target, _, _ = collinear_along(n, np.random.default_rng(0))
    # rebuild target with the same A_, B_
    sig = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    sn = np.einsum("i,ist->st", n, sig)
    tgt = np.zeros((2, 2, ldim, ldim), complex)
    for s in range(2):
        for t in range(2):
            tgt[s, t] = 0.5 * (A_ + B_) * (s == t) + 0.5 * (A_ - B_) * sn[t, s]
    tgt = tgt.reshape((4, 1, ldim, ldim))
    got = A._turned_ns(nsa, density_along(a), n)
    worst = max(worst, np.max(np.abs(got - tgt)))
print(f"_turned_ns, density and ns along random a, onto random n: {worst:.2e}")

# The antiparallel case n = -a for a generic a.
a = np.array([0.2, -0.7, 0.5]); a /= np.linalg.norm(a)
nsa, A_, B_ = collinear_along(a, rng)
got = A._turned_ns(nsa, density_along(a), -a)
print("n = -a: moment of the turned ns / moment of ns along a:",
      np.round(moment_of_ns(got) @ (-a) / (moment_of_ns(nsa) @ a), 12))

# A real-valued ns (every entry real: collinear along z) handed in as float.
nsz, A_, B_ = collinear_along(np.array([0.0, 0.0, 1.0]), rng)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    real_turn = A._turned_ns(nsz.real.copy(), density_along((0, 0, 1)), (0, 1, 0))
cplx_turn = A._turned_ns(nsz, density_along((0, 0, 1)), (0, 1, 0))
print("real-dtype ns onto y: max |real - complex| =",
      f"{np.max(np.abs(real_turn - cplx_turn)):.3e}",
      "dtype", real_turn.dtype, "warnings:", [str(c.category.__name__) for c in caught])
print("  moment of the real-dtype turn:", np.round(moment_of_ns(real_turn), 6),
      " of the complex one:", np.round(moment_of_ns(cplx_turn), 6))

# An ns that is not collinear with the density's axis (a first leg with the
# coupling on, or a wrong ns): two rotations that both take a = z to n = x
# (the shortest one, about y, and the same followed by a quarter turn about x)
# turn the density identically and ns differently. _turned_ns picks the first
# without saying so; nothing measures how collinear the handed ns is.
nsz, A_, B_ = collinear_along(np.array([0.0, 0.0, 1.0]), rng)
blocks = nsz.reshape((2, 2, 1, ldim, ldim)).copy()
C_ = rng.normal(size=(ldim, ldim)); C_ = 0.05 * (C_ + C_.T)
blocks[0, 1] += C_; blocks[1, 0] += C_   # a small transverse part along x
ns_t = blocks.reshape(nsz.shape)
w1 = np.array([0.0, np.pi / 2, 0.0])                       # z -> x about y
R2 = rotation_matrix([np.pi / 2, 0, 0]) @ rotation_matrix(w1)   # z -> x, then about x
from scipy.spatial.transform import Rotation
w2 = Rotation.from_matrix(R2).as_rotvec()
print("both rotations take z to x:", np.round(rotation_matrix(w1) @ [0, 0, 1], 12),
      np.round(rotation_matrix(w2) @ [0, 0, 1], 12))
print("collinear ns, the two turns differ by",
      f"{np.max(np.abs(rotate_ns(nsz, w1) - rotate_ns(nsz, w2))):.1e}")
print("ns with a transverse part (5 per cent), the two turns differ by",
      f"{np.max(np.abs(rotate_ns(ns_t, w1) - rotate_ns(ns_t, w2))):.1e}")

# The packing: N^{du}_{ac} = conj(N^{ud}_{ca}), the conjugate transpose in the
# orbital indices, on the generic complex ns built from the projections.
b = ns.reshape((2, 2, nslot, ldim, ldim))
print("N^{du} - conj(N^{ud})^T over orbitals:",
      f"{np.max(np.abs(b[1, 0] - np.conj(np.swapaxes(b[0, 1], -1, -2)))):.1e}",
      " N^{du} - conj(N^{ud}) without the transpose:",
      f"{np.max(np.abs(b[1, 0] - np.conj(b[0, 1]))):.1e}")

# A transverse part with zero trace over the orbitals, which a test on the
# traced moment would not see, still makes the two turns differ.
C0 = C_ - np.trace(C_) / ldim * np.eye(ldim)
blocks = nsz.reshape((2, 2, 1, ldim, ldim)).copy()
blocks[0, 1] += C0; blocks[1, 0] += C0
ns_0 = blocks.reshape(nsz.shape)
print("traceless transverse part: traced moment", np.round(moment_of_ns(ns_0) - moment_of_ns(nsz), 12),
      " two turns differ by", f"{np.max(np.abs(rotate_ns(ns_0, w1) - rotate_ns(ns_0, w2))):.1e}")
