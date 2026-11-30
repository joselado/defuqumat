"""Checks (i), (iv) and the tensor-moment part of (v). No SCF.

Run from the worktree root with PYTHONPATH set to it:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/conventions_checks/check1_packing_L_moments.py
"""
import numpy as np
import jax.numpy as jnp

import defuqumat
print("defuqumat from", defuqumat.__file__)

from defuqumat.hubbard.occupations import (
    occupation_matrix, spinor_ns_components, spinor_ns_from_components, NsSymmetry)
from defuqumat.hubbard.tensormoments import decompose, moment_labels, moment_matrices
from defuqumat.projwfc.angular_momentum import orbital_matrices, PAULI
from defuqumat.pseudo.harmonics import real_spherical_harmonics

np.set_printoptions(precision=6, suppress=True, linewidth=150)
W = 5
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- harmonics
def quadrature(n=20000):
    idx = np.arange(n) + 0.5
    z = 1 - 2 * idx / n
    r = np.sqrt(1 - z * z)
    phi = np.pi * (1 + 5 ** 0.5) * idx
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


pts = quadrature()
Y = np.asarray(real_spherical_harmonics(jnp.asarray(pts), 2))[:, 4:9]
x, y, z = pts.T
cart = {
    "3z2-r2": (3 * z * z - 1) * np.sqrt(5 / (16 * np.pi)),
    "xz": x * z * np.sqrt(15 / (4 * np.pi)),
    "yz": y * z * np.sqrt(15 / (4 * np.pi)),
    "x2-y2": (x * x - y * y) * np.sqrt(15 / (16 * np.pi)),
    "xy": x * y * np.sqrt(15 / (4 * np.pi)),
}
print("\n[harmonics] overlap <Y_m | cartesian d function>, rows = code order m=0..4")
names = list(cart)
ov = np.array([[4 * np.pi * np.mean(Y[:, m] * cart[n]) for n in names] for m in range(5)])
print(names)
print(ov.round(4))
SIGN = np.sign(np.diag(ov))          # sign of code harmonic against the cartesian function
print("sign of the code's harmonic against (3z2-r2, xz, yz, x2-y2, xy):", SIGN)


# ---------------------------------------------------------------- (i) packing
def collinear_ns(states, weights=None):
    """occupation_matrix for nspin=2, one k, states[spin, band, m] on the m basis."""
    states = np.asarray(states)
    nspin, nb, w = states.shape
    weights = np.ones((nspin, 1, nb)) if weights is None else weights
    return np.asarray(occupation_matrix(
        jnp.eye(w, dtype=complex)[None], jnp.asarray(states)[:, None],
        jnp.asarray(weights), jnp.arange(w).reshape(1, 1, w),
        jnp.ones((1, w), dtype=bool)))


def spinor_ns(states):
    """occupation_matrix on spinor states[band, 2*W] on the flat (spin, m) basis."""
    states = np.asarray(states)
    nb = states.shape[0]
    return np.asarray(occupation_matrix(
        jnp.eye(2 * W, dtype=states.dtype)[None], jnp.asarray(states)[None, None],
        jnp.ones((1, 1, nb)), jnp.arange(2 * W).reshape(1, 2, W),
        jnp.ones((1, W), dtype=bool)))


# seed (|xz> + i |yz>)/sqrt2 in cartesian functions -> coefficients on the code's harmonics
c = np.zeros(W, complex)
c[1] = SIGN[1] * 1 / np.sqrt(2)
c[2] = SIGN[2] * 1j / np.sqrt(2)
rho = np.outer(c, c.conj())                      # rho[m1, m2] = <m1|rho|m2>

ns_col = collinear_ns(np.stack([c[None], c[None]]))
print("\n[(i) collinear] dtype of ns:", ns_col.dtype,
      " max|ns - Re rho|:", np.abs(ns_col[0, 0] - rho.real).max(),
      " max|Im|:", np.abs(np.imag(ns_col)).max())
print("   so a collinear ns of a complex orbital has tau^y = 0; it keeps only Re rho")

psi_up = np.concatenate([c, np.zeros(W)])
ns_sp = spinor_ns(psi_up[None])[:, 0]            # (4, W, W)
print("[(i) spinor] max|ns[uu] - rho^T|:", np.abs(ns_sp[0] - rho.T).max(),
      "  max|ns[uu] - rho|:", np.abs(ns_sp[0] - rho).max())
a, b = 1, 2
print("   rho_ab = <xz|rho|yz> =", rho[a, b] * SIGN[a] * SIGN[b], " ns[uu][a,b] =", ns_sp[0][a, b])
print("   tau^y = -2 Im rho_ab =", -2 * rho[a, b].imag, "   +2 Im ns_ab =", 2 * ns_sp[0][a, b].imag)

# general spinor state, random: ns[2 s1 + s2, m1, m2] against rho[(s2, m2), (s1, m1)]
psi = rng.normal(size=(3, 2 * W)) + 1j * rng.normal(size=(3, 2 * W))
ns_r = spinor_ns(psi)[:, 0].reshape(2, 2, W, W)
rho_full = np.einsum("bi,bj->ij", psi, psi.conj()).reshape(2, W, 2, W)   # rho[(s,m),(s',m')]
err_T = np.abs(ns_r - np.einsum("tcsa->stac", rho_full)).max()
err_same = np.abs(ns_r - np.einsum("satc->stac", rho_full)).max()
print("[(i) spinor, random] |ns[s,t,a,c] - rho[(t,c),(s,a)]| =", err_T,
      "   |ns[s,t,a,c] - rho[(s,a),(t,c)]| =", err_same)

# spin projection along a tilted axis e: orbital matrix of the channel, in the ns layout
total, m = (np.asarray(v) for v in spinor_ns_components(jnp.asarray(ns_r.reshape(4, 1, W, W))))
total, m = total[0], m[:, 0]
e = np.array([0.3, -0.5, 0.8]); e /= np.linalg.norm(e)
proj = 0.5 * (np.eye(2) + np.einsum("i,ist->st", e, PAULI))             # |e+><e+|
rho_plus = np.einsum("ts,satc->ac", proj, rho_full)                     # Tr_spin(P rho), operator order
ns_plus = 0.5 * (total + np.einsum("i,iac->ac", e, m))
print("[(i) spinor, channel along e] |(total + e.m)/2 - (Tr_spin P_e rho)^T| =",
      np.abs(ns_plus - rho_plus.T).max(), "  against the untransposed:", np.abs(ns_plus - rho_plus).max())
print("   total is Tr_spin(rho)^T:", np.abs(total - np.einsum("sasc->ac", rho_full).T).max())

# ---------------------------------------------------------------- (iv) L and the seed
L = orbital_matrices(2)
print("\n[(iv)] L real-harmonic matrices: max|Re L| =", np.abs(L.real).max(),
      " max|L + L^T| =", np.abs(L + np.swapaxes(L, 1, 2)).max(),
      " |[Lx,Ly] - i Lz| =", np.abs(L[0] @ L[1] - L[1] @ L[0] - 1j * L[2]).max())
# independent L_z: quadrature of Y_m (-i d/dphi) Y_m' by finite rotation about z
eps = 1e-5
rot = np.array([[np.cos(eps), -np.sin(eps), 0], [np.sin(eps), np.cos(eps), 0], [0, 0, 1]])
Yp = np.asarray(real_spherical_harmonics(jnp.asarray(pts @ rot.T), 2))[:, 4:9]     # Y(R r), phi -> phi+eps
Ym = np.asarray(real_spherical_harmonics(jnp.asarray(pts @ rot), 2))[:, 4:9]
dY = (Yp - Ym) / (2 * eps)                                                         # d/dphi Y
Lz_quad = -1j * 4 * np.pi * (Y.T @ dY) / len(pts)                                  # <m|Lz|m'>
print("   |L_z(orbital_matrices) - L_z(quadrature of -i d/dphi)| =", np.abs(L[2] - Lz_quad).max())
print("   <xz|L_z|yz> (code harmonics 1,2) =", L[2][1, 2], "  <x2-y2|L_z|xy> =", L[2][3, 4])
Lexp = [np.real(c.conj() @ L[i] @ c) for i in range(3)]
print("   seed (xz + i yz)/sqrt2: <L> = c^dag L c =", np.round(Lexp, 12),
      "  Tr(L rho) =", np.round([np.trace(L[i] @ rho).real for i in range(3)], 12),
      "  wrong order Tr(L ns) =", np.round([np.trace(L[i] @ ns_sp[0]).real for i in range(3)], 12))
print("   L_z restricted to (a,b) = (code m=1, m=2):\n", L[2][np.ix_([1, 2], [1, 2])])

# ---------------------------------------------------------------- tensor moments
labels = moment_labels(2)
basis = moment_matrices(2)
flat = basis.reshape(len(labels), -1)
gram = np.einsum("ni,mi->nm", flat.conj(), flat)
print("\n[moments] number of labels:", len(labels), " |Gram - 1| =", np.abs(gram - np.eye(len(labels))).max())
w_seed = decompose(ns_sp, 2)
print("[(iv)] nonzero w of the seed in spin up (|w| > 1e-10):")
for lab, val in zip(labels, w_seed):
    if abs(val) > 1e-10 and lab[0] <= 1:
        print("    ", tuple(lab), round(float(val), 8))
i101 = [i for i, lab in enumerate(labels) if lab[:3] == (1, 0, 1)]
i011 = [i for i, lab in enumerate(labels) if lab[:3] == (0, 1, 1)]
i000 = [i for i, lab in enumerate(labels) if lab[:3] == (0, 0, 0)]
# linear map from (<Lx>,<Ly>,<Lz>) to w(101, t): fit on random Hermitian rho
rows_L, rows_S, rows_w, rows_ws, rows_n, rows_w0 = [], [], [], [], [], []
for _ in range(40):
    psi = rng.normal(size=(4, 2 * W)) + 1j * rng.normal(size=(4, 2 * W))
    nsx = spinor_ns(psi)[:, 0]
    rf = np.einsum("bi,bj->ij", psi, psi.conj()).reshape(2, W, 2, W)
    rows_L.append([np.einsum("ab,sbsa->", L[i], rf).real for i in range(3)])
    rows_S.append([np.einsum("st,tasa->", PAULI[i], rf).real for i in range(3)])
    rows_n.append(np.einsum("sasa->", rf).real)
    w = decompose(nsx, 2)
    rows_w.append(w[i101]); rows_ws.append(w[i011]); rows_w0.append(w[i000])
A, res, *_ = np.linalg.lstsq(np.array(rows_L), np.array(rows_w), rcond=None)
print("   w(1 0 1; t=-1,0,1) = <L> @ M, M rows = Lx, Ly, Lz:\n", A, "\n   fit residual:", res)
A2, res2, *_ = np.linalg.lstsq(np.array(rows_S), np.array(rows_ws), rcond=None)
print("   w(0 1 1; t=-1,0,1) = <sigma> @ M, M rows = x, y, z:\n", A2, "\n   fit residual:", res2)
print("   w(0 0 0)/N =", np.mean(np.array(rows_w0)[:, 0] / np.array(rows_n)),
      " 1/sqrt(10) =", 1 / np.sqrt(10), " sqrt(1/(2*10)) =", np.sqrt(1 / 20))
print("   norms: sqrt(Tr(Lz^2) * 2) =", np.sqrt(2 * np.trace(L[2] @ L[2]).real),
      " 1/that =", 1 / np.sqrt(2 * np.trace(L[2] @ L[2]).real))

# ---------------------------------------------------------------- (v) collinear moments
sym = lambda mat: 0.5 * (mat + mat.T)
n_up, n_dn = sym(rng.normal(size=(W, W))), sym(rng.normal(size=(W, W)))
ns_c = np.stack([n_up, np.zeros((W, W)), np.zeros((W, W)), n_dn]).astype(complex)
w_c = decompose(ns_c, 2)
print("\n[(v)] collinear matrix (uu != dd, real symmetric, ud = du = 0): (k,p,r) with a nonzero w, max|w|")
seen = {}
for lab, val in zip(labels, w_c):
    seen[lab[:3]] = max(seen.get(lab[:3], 0.0), abs(float(val)))
for key, val in seen.items():
    print("    ", key, "%.3e" % val, "" if val > 1e-12 else "(zero)")
print("   nonzero t per (k,1,r):",
      {lab[:3]: [l2[3] for l2, v in zip(labels, w_c) if l2[:3] == lab[:3] and abs(v) > 1e-12]
       for lab in labels if lab[1] == 1})
# same with equal channels: only p = 0
w_e = decompose(np.stack([n_up, 0 * n_up, 0 * n_up, n_up]).astype(complex), 2)
print("   with uu = dd: max|w| over p = 1:", max(abs(v) for lab, v in zip(labels, w_e) if lab[1] == 1))

# ---------------------------------------------------------------- doublet seed, tau
def tau_from_rho(rho2):
    return np.array([2 * rho2[0, 1].real, -2 * rho2[0, 1].imag, (rho2[0, 0] - rho2[1, 1]).real])

def tau_from_ns(ns2):
    return np.array([2 * ns2[0, 1].real, 2 * ns2[0, 1].imag, (ns2[0, 0] - ns2[1, 1]).real])

th, ph = 0.7, 1.9
B = np.zeros((W, 2)); B[1, 0] = 1; B[2, 1] = 1          # doublet (a, b) = (code m=1, code m=2)
v = B @ np.array([np.cos(th / 2), np.exp(1j * ph) * np.sin(th / 2)])
ns_v = spinor_ns(np.concatenate([v, np.zeros(W)])[None])[0, 0]      # uu block
print("\n[seed] theta, phi =", th, ph)
print("   (sin th cos ph, sin th sin ph, cos th) =", np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]))
print("   tau from rho = v v^dag          :", tau_from_rho(B.T @ np.outer(v, v.conj()) @ B))
print("   tau from the code's ns (B^T ns B):", tau_from_ns(B.T @ ns_v @ B))
print("   seed block in the ns layout is conj(v) v^T:", np.abs(ns_v - np.outer(v.conj(), v)).max())

# Kramers image / time reversal on the seed: tau^y flips, tau^z, tau^x stay
img = np.asarray(NsSymmetry.kramers_image(jnp.asarray(spinor_ns(np.concatenate([v, np.zeros(W)])[None]))))[:, 0]
print("   time-reversed image: block dd carries the orbital, tau =", tau_from_ns(B.T @ img[3] @ B),
      " uu block max:", np.abs(img[0]).max())
