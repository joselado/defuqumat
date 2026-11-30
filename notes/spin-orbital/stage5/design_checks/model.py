"""Shared pieces of the Stage 5 design checks: a random two-channel tight-binding model, the
k-space formula of DESIGN.md, and the Born-von Karman supercell with turned onsite blocks.

The formula (`exchange_q`, `exchange_r`) and the supercell (`supercell`, `free_energy`) share
only the arrays `h[spin][R]` of the model and the smearing functions of the code. Nothing of
the supercell route goes through k space.

Conventions, as in DESIGN.md point 1:
  H^s_mn(R) = <w_m 0|H^s|w_n R>,  H^s(k) = sum_R exp(+2 pi i k.R) H^s(R),  k and R in crystal units;
  J_ab(R) is the coupling of atom a in the home cell to atom b in the cell R, for
  E = - sum_pairs J e_i.e_j with each pair once;  J_ab(q) = sum_R exp(+2 pi i q.R) J_ab(R).

What `exchange_q` returns is X_ab, minus the second derivative of the energy in the angles by
which the two onsite blocks turn. It is J when both moments point up. For moments of signs
s_a and s_b, J_ab = s_a s_b X_ab. The supercell difference carries the same factor, so these
checks compare X with X; `check_two_site.py` is the check of the factor itself.
"""
import itertools

import numpy as np

import defuqumat  # noqa: F401  (x64 is set at import)
from defuqumat.scf.occupations import w0gauss, w1gauss, wgauss

DEGENERACY_TOL = 1.0e-8


def mesh_points(divisions):
    grid = np.array(list(itertools.product(*[range(n) for n in divisions])))
    return grid / np.asarray(divisions, dtype=float), grid


def random_model(rng, atoms, divisions, split, hop=0.35, offsite_split=0.03, reach=1,
                 real=False):
    """`h[s]` is a dict R -> (nw, nw) with H(R)^+ = H(-R).

    `atoms` is a list of orbital counts, `split` the size of the onsite exchange block of
    each atom (0 for a ligand). The onsite blocks of H_up - H_dn are random Hermitian
    matrices, not multiples of the identity, and H(R) is complex unless `real`.
    """
    nw = sum(atoms)
    offsets = np.cumsum([0] + list(atoms))
    slices = [slice(offsets[i], offsets[i + 1]) for i in range(len(atoms))]

    def rand(n, m):
        a = rng.normal(size=(n, m))
        return a if real else a + 1j * rng.normal(size=(n, m))

    vectors = [r for r in itertools.product(range(-reach, reach + 1), repeat=3)
               if all(abs(r[i]) < max(divisions[i], 1) and (divisions[i] > 1 or r[i] == 0)
                      for i in range(3))]
    h0, b = {}, {}
    for r in vectors:
        minus = tuple(-x for x in r)
        if minus in h0:
            h0[r] = h0[minus].conj().T
            b[r] = b[minus].conj().T
            continue
        scale = 1.0 if r == (0, 0, 0) else hop
        m = scale * rand(nw, nw)
        mb = offsite_split * rand(nw, nw)
        if r == (0, 0, 0):
            m = 0.5 * (m + m.conj().T)
            mb = 0.5 * (mb + mb.conj().T)
            for a, sl in enumerate(slices):
                d = rand(atoms[a], atoms[a])
                d = 0.25 * (d + d.conj().T) / max(atoms[a], 1)
                # the up channel is lower on an atom with split > 0
                mb[sl, sl] = -0.5 * split[a] * (np.eye(atoms[a]) + d)
        h0[r], b[r] = m, mb
    h = [{r: h0[r] + b[r] for r in h0}, {r: h0[r] - b[r] for r in h0}]
    return h, slices


def bloch(h, kpoints):
    """(2, nk, nw, nw): H^s(k) = sum_R exp(+2 pi i k.R) H^s(R)."""
    out = []
    for hs in h:
        hk = 0.0
        for r, m in hs.items():
            hk = hk + np.exp(2j * np.pi * (kpoints @ np.array(r)))[:, None, None] * m[None]
        out.append(hk)
    return np.array(out)


def occupation(e, mu, sigma, ngauss):
    if sigma is None:
        return (e < mu).astype(float)
    return np.asarray(wgauss((mu - e) / sigma, ngauss))


def slope(e, mu, sigma, ngauss):
    """df/de at e, the weight of a degenerate pair."""
    if sigma is None:
        return np.zeros_like(e)
    return -np.asarray(w0gauss((mu - e) / sigma, ngauss)) / sigma


def fermi_level(e, nelec, sigma, ngauss):
    e = np.sort(np.ravel(e))
    if sigma is None:
        n = int(round(nelec))
        return 0.5 * (e[n - 1] + e[n])
    lo, hi = e[0] - 30 * sigma, e[-1] + 30 * sigma
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if occupation(e, mid, sigma, ngauss).sum() > nelec:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def free_energy(e, nelec, sigma, ngauss, mu=None, kind="free"):
    """Band energy plus the smearing term at fixed electron number (`mu=None`), or the grand
    potential at a fixed `mu`. `kind='internal'` leaves the smearing term out."""
    e = np.ravel(e)
    fixed_mu = mu is not None
    if mu is None:
        mu = fermi_level(e, nelec, sigma, ngauss)
    f = occupation(e, mu, sigma, ngauss)
    energy = float(np.sum(f * e))
    if sigma is not None and kind == "free":
        energy += sigma * float(np.sum(np.asarray(w1gauss((mu - e) / sigma, ngauss))))
    if fixed_mu:
        energy -= mu * float(np.sum(f))
    return energy


def pair_kernel(eu, ed, mu, sigma, ngauss, degenerate=True):
    """F[n, m] = (f_n - f_m)/(e_n - e_m), with df/de at the mean energy when the two are equal."""
    fu, fd = occupation(eu, mu, sigma, ngauss), occupation(ed, mu, sigma, ngauss)
    de = eu[:, None] - ed[None, :]
    same = np.abs(de) < DEGENERACY_TOL
    ratio = (fu[:, None] - fd[None, :]) / np.where(same, 1.0, de)
    limit = slope(0.5 * (eu[:, None] + ed[None, :]), mu, sigma, ngauss) if degenerate else 0.0
    return np.where(same, limit, ratio)


def exchange_q(h, divisions, blocks, mu, sigma, ngauss, degenerate=True):
    """X_ab(q) on the mesh, (nq, nsite, nsite), and the mesh.

    X_ab(q) = -(1/(2 N_k)) sum_k sum_nm F(e_up_nk, e_dn_m,k+q) T^a_nm conj(T^b_nm),
    T^a_nm = c_up_nk^+ Delta_a c_dn_m,k+q,  Delta_a the onsite block of H_up - H_dn on atom a.
    """
    kpts, grid = mesh_points(divisions)
    nk = len(kpts)
    hk = bloch(h, kpts)
    eu, cu = np.linalg.eigh(hk[0])
    ed, cd = np.linalg.eigh(hk[1])
    origin = (0, 0, 0)
    delta = []
    for sl in blocks:
        d = np.zeros_like(h[0][origin])
        d[sl, sl] = (h[0][origin] - h[1][origin])[sl, sl]
        delta.append(d)
    index = {tuple(g): i for i, g in enumerate(grid)}
    div = np.asarray(divisions)
    x = np.zeros((nk, len(blocks), len(blocks)), dtype=complex)
    for iq, gq in enumerate(grid):
        for ik, gk in enumerate(grid):
            ikq = index[tuple((gk + gq) % div)]
            f = pair_kernel(eu[ik], ed[ikq], mu, sigma, ngauss, degenerate)
            t = np.array([cu[ik].conj().T @ d @ cd[ikq] for d in delta])
            x[iq] += -0.5 / nk * np.einsum("nm,anm,bnm->ab", f, t, t.conj())
    return x, kpts, grid


def exchange_r(x, kpts, grid):
    """J_ab(R) on the cells of the Born-von Karman supercell, complex: its real part is the
    coupling, its imaginary part must vanish for a real model (it is the antisymmetric term)."""
    phase = np.exp(-2j * np.pi * (kpts @ grid.T))          # (nq, nR)
    return np.einsum("qr,qab->rab", phase, x) / len(kpts)


def supercell(h, divisions):
    """(2, N nw, N nw): the real-space Hamiltonian of each channel on the supercell.
    The element between function m of cell R1 and function n of cell R2 is the sum of
    H_mn(R) over the R equal to R2 - R1 modulo the supercell."""
    _, grid = mesh_points(divisions)
    div = np.asarray(divisions)
    index = {tuple(g): i for i, g in enumerate(grid)}
    nw = h[0][(0, 0, 0)].shape[0]
    ncell = len(grid)
    out = np.zeros((2, ncell * nw, ncell * nw), dtype=complex)
    for s in range(2):
        for r, m in h[s].items():
            for i1, g1 in enumerate(grid):
                i2 = index[tuple((g1 + np.array(r)) % div)]
                out[s, i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m
    return out, grid


def turned(hsc, sites, angles, azimuths=None):
    """The spinor supercell Hamiltonian with the onsite exchange blocks of `sites` turned.

    `sites` is a list of index arrays (the functions of one atom in one cell). The block
    B = (H_up - H_dn)/2 on those functions goes from B sigma_z to
    B (cos t sigma_z + sin t (cos p sigma_x + sin p sigma_y)); everything else stays.
    """
    n = hsc.shape[1]
    full = np.zeros((2 * n, 2 * n), dtype=complex)
    full[:n, :n], full[n:, n:] = hsc[0], hsc[1]
    azimuths = np.zeros(len(sites)) if azimuths is None else azimuths
    for idx, t, p in zip(sites, angles, azimuths):
        ix = np.ix_(idx, idx)
        b = 0.5 * (hsc[0][ix] - hsc[1][ix])
        up, dn = np.ix_(idx, idx), np.ix_(n + idx, n + idx)
        full[up] += (np.cos(t) - 1.0) * b
        full[dn] -= (np.cos(t) - 1.0) * b
        # sigma_x cos p + sigma_y sin p has exp(-i p) in its up-down element
        full[np.ix_(idx, n + idx)] += np.sin(t) * np.exp(-1j * p) * b
        full[np.ix_(n + idx, idx)] += np.sin(t) * np.exp(+1j * p) * b
    return full


def mixed_second_difference(hsc, site1, site2, theta, energy):
    """[E(t,t) - E(t,-t) - E(-t,t) + E(-t,-t)] / (4 t^2), which tends to d2E/dt1 dt2."""
    def e(t1, t2):
        return energy(np.linalg.eigvalsh(turned(hsc, [site1, site2], [t1, t2])))
    return (e(theta, theta) - e(theta, -theta) - e(-theta, theta) + e(-theta, -theta)) / (4 * theta ** 2)
