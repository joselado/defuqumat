"""Four conventions of DESIGN.md, each against something that could have read otherwise.

A. H(R) of the code. `wannier_hamiltonian` (defuqumat/wannier/interpolation.py) is called on a
   random unitary v(k) and random energies. The supercell matrix built from its H(R) with
   element [(R1, m), (R2, n)] = H_mn(R2 - R1) must have the eigenvector
   psi[(R, n)] = exp(+2 pi i k.R) conj(v[k, b, n]) with the eigenvalue e[k, b]. With the
   transposed reading, H_nm(R2 - R1), the spectrum is the same and the eigenvector is not.

B. Trial sites in other cells. A model whose function m sits on its atom in the cell t_m has
   H_raw_mn(R) = H_home_mn(R + t_n - t_m). The diagonal phase D(k) = diag(exp(2 pi i k.t_m))
   takes H_raw(k) to H_home(k) = D^+ H_raw D, the onsite block is H_raw_mn(t_m - t_n), and the
   exchange of the raw model after the phase is that of the home model.

C. J_ab(q) and the spiral. Every magnetic atom of the supercell is turned by a small polar
   angle t_a with the azimuth 2 pi q.R + phi_a. The second-order energy per cell must be
   (1/2) sum_ab t_a t_b [ -delta_ab M_a - Re( exp(i (phi_b - phi_a)) J_ab(q) ) ],
   J_ab(q) = sum_R exp(+2 pi i q.R) J_ab(R) with the R = 0, a = b value of the formula kept,
   M_a = (1/2) Tr[Delta_a (rho_up - rho_dn)_aa].

D. The closure identity of the model (exact, no truncation): with every block of H_up - H_dn
   in place of Delta_b, the q = 0 sum is -M_a. And the orbital-resolved contractions sum to J.
"""
import numpy as np

import defuqumat
from defuqumat.wannier.interpolation import wannier_hamiltonian
from model import (bloch, exchange_q, exchange_r, fermi_level, free_energy, mesh_points,
                   occupation, pair_kernel, random_model, supercell, turned)

print("defuqumat from", defuqumat.__file__)
rng = np.random.default_rng(5)

# ---------------------------------------------------------------- A
div = (3, 2, 2)
kpts, grid = mesh_points(div)
nk, nw = len(kpts), 4
v = np.array([np.linalg.qr(rng.normal(size=(nw, nw)) + 1j * rng.normal(size=(nw, nw)))[0]
              for _ in range(nk)])                               # (nk, nb, nw), unitary
e = rng.normal(size=(nk, nw))
lattice = np.array([[1.0, 0.1, 0.0], [0.0, 1.3, 0.2], [0.1, 0.0, 1.7]])
irvec, ndegen, hr = wannier_hamiltonian(v, e, kpts, div, lattice)
index = {tuple(g): i for i, g in enumerate(grid)}
dv = np.array(div)
hsc = np.zeros((nk * nw, nk * nw), dtype=complex)
hsc_t = np.zeros_like(hsc)
for r, deg, m in zip(irvec, ndegen, hr):
    for i1, g1 in enumerate(grid):
        i2 = index[tuple((g1 + r) % dv)]
        hsc[i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m / deg
        hsc_t[i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m.T / deg
worst = worst_t = 0.0
for ik in range(nk):
    for b in range(nw):
        psi = (np.exp(2j * np.pi * (grid @ kpts[ik]))[:, None] * v[ik, b].conj()[None, :]).ravel()
        worst = max(worst, np.abs(hsc @ psi - e[ik, b] * psi).max())
        worst_t = max(worst_t, np.abs(hsc_t @ psi - e[ik, b] * psi).max())
print(f"A. residual of H psi = e psi, H_mn(R) = <w_m 0|H|w_n R>: {worst:.2e};"
      f" with the transposed reading: {worst_t:.2e}")
print(f"   spectrum of the transposed supercell against the right one: "
      f"{np.abs(np.linalg.eigvalsh(hsc) - np.linalg.eigvalsh(hsc_t)).max():.2e} (blind)")

# ---------------------------------------------------------------- B
atoms = [3, 2, 2]
h, slices = random_model(rng, atoms, div, split=[3.0, 2.5, 0.2])
nw = sum(atoms)
cells = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, -1, 1], [0, -1, 1], [-1, 1, 0], [0, 0, 0]])
raw = [{}, {}]
for s in range(2):
    for r, m in h[s].items():
        for i in range(nw):
            for j in range(nw):
                rr = tuple(np.array(r) - cells[j] + cells[i])     # R' = R - t_n + t_m
                raw[s].setdefault(rr, np.zeros((nw, nw), dtype=complex))[i, j] = m[i, j]
hk_home = bloch(h, kpts)
hk_raw = bloch(raw, kpts)
phase = np.exp(2j * np.pi * (kpts @ cells.T))                     # (nk, nw): D(k)
back = phase.conj()[None, :, :, None] * hk_raw * phase[None, :, None, :]
print(f"B. |D^+ H_raw(k) D - H_home(k)| {np.abs(back - hk_home).max():.2e}; "
      f"without the phase {np.abs(hk_raw - hk_home).max():.2e}")
onsite = np.array([[raw[0][tuple(cells[i] - cells[j])][i, j] for j in range(3)] for i in range(3)])
print(f"   onsite block of atom 0 read at R = t_m - t_n against the home block: "
      f"{np.abs(onsite - h[0][(0, 0, 0)][:3, :3]).max():.2e}")

# ---------------------------------------------------------------- C and D, a real model
h, slices = random_model(rng, atoms, div, split=[3.0, 2.5, 0.2], real=True)
nelec, sigma, ngauss = 3.5, 0.15, -1
hk = bloch(h, kpts)
eu, cu = np.linalg.eigh(hk[0])
ed, cd = np.linalg.eigh(hk[1])
mu = fermi_level(np.concatenate([eu.ravel(), ed.ravel()]), nelec * nk, sigma, ngauss)
x, _, _ = exchange_q(h, div, slices[:2], mu, sigma, ngauss)
j = exchange_r(x, kpts, grid)
print(f"C. real model: max |Im J(R)| {np.abs(j.imag).max():.2e}, "
      f"max |X(q) - conj X(-q)| "
      f"{max(np.abs(x[i] - x[index[tuple((-g) % dv)]].conj()).max() for i, g in enumerate(grid)):.2e}")
# the two channels exchanged: the block-angle coupling X_ab(q) becomes conj(X_ab(-q)), which
# is X_ab(q) for a real model, and the moments change sign together, so J is the same
x_swap, _, _ = exchange_q([h[1], h[0]], div, slices[:2], mu, sigma, ngauss)
print(f"   channels exchanged: max |X_swapped(q) - conj X(-q)| "
      f"{max(np.abs(x_swap[i] - x[index[tuple((-g) % dv)]].conj()).max() for i, g in enumerate(grid)):.2e}, "
      f"max |J_swapped(R) - J(R)| {np.abs(exchange_r(x_swap, kpts, grid) - j).max():.2e}")
hc, slc = random_model(np.random.default_rng(11), atoms, div, split=[3.0, 2.5, 0.2])
kc = bloch(hc, kpts)
muc = fermi_level(np.concatenate([np.linalg.eigvalsh(kc[0]).ravel(),
                                  np.linalg.eigvalsh(kc[1]).ravel()]), nelec * nk, sigma, ngauss)
xc, _, _ = exchange_q(hc, div, slc[:2], muc, sigma, ngauss)
xc_swap, _, _ = exchange_q([hc[1], hc[0]], div, slc[:2], muc, sigma, ngauss)
print(f"   the same on a complex model: max |X_swapped(q) - conj X(-q)| "
      f"{max(np.abs(xc_swap[i] - xc[index[tuple((-g) % dv)]].conj()).max() for i, g in enumerate(grid)):.2e}, "
      f"max |Re J_swapped(R) - Re J(R)| "
      f"{np.abs(exchange_r(xc_swap, kpts, grid).real - exchange_r(xc, kpts, grid).real).max():.2e}")
origin = (0, 0, 0)
delta = h[0][origin] - h[1][origin]
fu, fd = occupation(eu, mu, sigma, ngauss), occupation(ed, mu, sigma, ngauss)
rho = [np.einsum("kin,kn,kjn->ij", c, f, c.conj()) / nk for c, f in ((cu, fu), (cd, fd))]
moment = [0.5 * np.trace(delta[sl, sl] @ (rho[0] - rho[1])[sl, sl]).real for sl in slices[:2]]
hsc2, _ = supercell(h, div)


def energy(levels):
    return free_energy(levels, nelec * nk, sigma, ngauss)


e0 = energy(np.linalg.eigvalsh(turned(hsc2, [], [])))
for iq in (0, 1, 5, 7):
    q = kpts[iq]
    jq = np.einsum("r,rab->ab", np.exp(2j * np.pi * (grid @ q)), j.real)
    assert np.abs(jq - x[iq]).max() < 1e-12                       # J_ab(q) is X_ab(q)
    phi = np.array([0.3, 1.9])
    amp = np.array([1.0, -0.6])
    sites, azimuths, polar = [], [], []
    for ic, g in enumerate(grid):
        for a in range(2):
            sites.append(ic * nw + np.arange(slices[a].start, slices[a].stop))
            azimuths.append(2 * np.pi * (g @ q) + phi[a])
            polar.append(amp[a])
    predicted = 0.5 * sum(amp[a] * amp[b] * (-(a == b) * moment[a]
                                             - (np.exp(1j * (phi[b] - phi[a])) * jq[a, b]).real)
                          for a in range(2) for b in range(2))
    wrong = 0.5 * sum(amp[a] * amp[b] * (-(a == b) * moment[a]
                                         - (np.exp(-1j * (phi[b] - phi[a])) * jq[a, b]).real)
                      for a in range(2) for b in range(2))
    row = []
    for t in (0.04, 0.02, 0.01):
        de = energy(np.linalg.eigvalsh(turned(hsc2, sites, t * np.array(polar), azimuths))) - e0
        row.append(de / (nk * t ** 2))
    print(f"   q = {q}: second-order energy per cell {row[0]:+.8f} {row[1]:+.8f} {row[2]:+.8f}; "
          f"predicted {predicted:+.8f}; with exp(-2 pi i q.R) {wrong:+.8f}")

# D: the closure identity, with every block of H_up - H_dn (all R) as the second vertex
full = hk[0] - hk[1]                                              # (nk, nw, nw)
for a, sl in enumerate(slices[:2]):
    da = np.zeros_like(delta)
    da[sl, sl] = delta[sl, sl]
    total = 0.0
    for ik in range(nk):
        f = pair_kernel(eu[ik], ed[ik], mu, sigma, ngauss)
        ta = cu[ik].conj().T @ da @ cd[ik]
        tb = cu[ik].conj().T @ full[ik] @ cd[ik]
        total += -0.5 / nk * np.einsum("nm,nm,nm->", f, ta, tb.conj()).real
    metal = sum(x[0][a, b].real for b in range(2))
    print(f"D. atom {a}: sum over every block at q = 0 {total:+.10f}, -M_a {-moment[a]:+.10f}, "
          f"difference {total + moment[a]:+.1e}; the two magnetic blocks alone {metal:+.10f} "
          f"({100 * metal / total:.1f} per cent of the total)")

# the orbital-resolved contractions, pair (0, 1) at R = (1, 1, 0)
r = np.array([1, 1, 0])
ir = index[tuple(r % dv)]
na, nb = atoms[0], atoms[1]
up = np.zeros((na, nb))
dn = np.zeros((na, nb))
d0 = delta[slices[0], slices[0]]
d1 = delta[slices[1], slices[1]]
for iq, gq in enumerate(grid):
    w = np.exp(-2j * np.pi * (kpts[iq] @ r)) / nk
    for ik, gk in enumerate(grid):
        ikq = index[tuple((gk + gq) % dv)]
        f = pair_kernel(eu[ik], ed[ikq], mu, sigma, ngauss)
        cua, cub = cu[ik][slices[0]], cu[ik][slices[1]]           # (orbital, band)
        cda, cdb = cd[ikq][slices[0]], cd[ikq][slices[1]]
        # T^a = sum_{mu nu} conj(cu[mu, n]) d0[mu, nu] cd[nu, m]; conj(T^b) the same on b
        ta_open_up = np.einsum("pn,pv,vm->pnm", cua.conj(), d0, cda)     # mu of the up state open
        tb_open_up = np.einsum("pn,pv,vm->pnm", cub.conj(), d1, cdb)
        ta_open_dn = np.einsum("pn,pv,vm->vnm", cua.conj(), d0, cda)     # nu of the down state open
        tb_open_dn = np.einsum("pn,pv,vm->vnm", cub.conj(), d1, cdb)
        up += (-0.5 / nk * w * np.einsum("nm,pnm,qnm->pq", f, ta_open_up, tb_open_up.conj())).real
        dn += (-0.5 / nk * w * np.einsum("nm,pnm,qnm->pq", f, ta_open_dn, tb_open_dn.conj())).real
print(f"   orbital-resolved J_01{tuple(r)}: total {j[ir, 0, 1].real:+.10f}, sum of the 'up' "
      f"contraction {up.sum():+.10f}, of the 'down' one {dn.sum():+.10f}, "
      f"largest difference between the two tables {np.abs(up - dn).max():.2e}")
