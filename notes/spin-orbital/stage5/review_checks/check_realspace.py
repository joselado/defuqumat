"""The exchange sum against second-order perturbation theory in real space, every pair.

The review's own reference (2026-11-30). It shares with ``defuqumat/wannier/exchange.py`` only
``wgauss`` and ``w0gauss``. The model is a random complex tight-binding model with two sites
(3 and 2 orbitals), one ligand (2 orbitals), trial sites in other cells, on a 3x2x2 mesh. The
Born-von Karman supercell is built from the raw ``H(R)``; the vertex of atom ``(a, R)`` is
built there element by element; and

    X_ij = -(1/2) sum_nm F_nm <n up|V_i|m dn> conj(<n up|V_j|m dn>)

is compared with ``real_space(exchange_sum(...).x)`` for every ``(a, b, R)``, for both
vertices. Also: ``M_a``, the three closure parts, the ligand share, the curvature of one block
turned alone against ``-M_a - X_aa(0)`` (a finite difference of the free energy), and the
invariance of the bonds under a permutation of the k-points.

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_checks/check_realspace.py
"""

import itertools

import numpy as np

import defuqumat
from defuqumat.scf.occupations import w0gauss, w1gauss, wgauss
from defuqumat.wannier.exchange import exchange_sum, home_gauge, real_space
from defuqumat.workflows.exchange import exchange_result

print("defuqumat from", defuqumat.__file__)
DIV = np.array([3, 2, 2])
GRID = np.array(list(itertools.product(*[range(n) for n in DIV])))
NK = len(GRID)
KPTS = GRID / DIV
ATOMS = [3, 2, 2]                      # two sites, one ligand
NW = sum(ATOMS)
OFF = np.cumsum([0] + ATOMS)
BLOCK = [np.arange(OFF[i], OFF[i + 1]) for i in range(3)]
CELLS = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, -1, 1], [0, -1, 1], [2, 0, 0], [0, 1, 0]])
# functions of one atom may sit in different cells (as two trial sites of one atom would not,
# but the module takes t_m per function): atom 0 has cells (0,0,0), (1,0,0), (0,0,0).
SIGMA = 0.15
NELEC = 3.5


def model(rng):
    """Home-gauge H~^s(R), R in {-1,0,1}^3 reduced to the mesh, H(R)^+ = H(-R)."""
    def rand(scale):
        return scale * (rng.normal(size=(NW, NW)) + 1j * rng.normal(size=(NW, NW)))
    out = [{}, {}]
    for r in itertools.product((-1, 0, 1), repeat=3):
        minus = tuple(-x for x in r)
        if minus in out[0]:
            for s in range(2):
                out[s][r] = out[s][minus].conj().T
            continue
        h0, b = rand(0.3), rand(0.04)
        if r == (0, 0, 0):
            h0, b = rand(1.0), rand(0.04)
            h0, b = 0.5 * (h0 + h0.conj().T), 0.5 * (b + b.conj().T)
            for a, split in enumerate((3.0, -2.5, 0.3)):   # antiparallel sites, a split ligand
                d = rand(0.1)[:ATOMS[a], :ATOMS[a]]
                b[np.ix_(BLOCK[a], BLOCK[a])] = -0.5 * split * np.eye(ATOMS[a]) + 0.5 * (d + d.conj().T)
        out[0][r], out[1][r] = h0 + b, h0 - b
    return out


def raw_supercell(home):
    """(2, N nw, N nw) in the raw indices: function m of the raw cell R sits on its atom in
    the cell R + t_m, so H_raw_mn(R) = H~_mn(R + t_n - t_m)."""
    index = {tuple(g): i for i, g in enumerate(GRID)}
    out = np.zeros((2, NK * NW, NK * NW), dtype=complex)
    for s in range(2):
        for r, mat in home[s].items():
            for m in range(NW):
                for n in range(NW):
                    raw = np.array(r) - CELLS[n] + CELLS[m]     # R_raw = R~ - t_n + t_m
                    for i1, g1 in enumerate(GRID):
                        i2 = index[tuple((g1 + raw) % DIV)]
                        out[s, i1 * NW + m, i2 * NW + n] += mat[m, n]
    return out, index


def raw_bloch(home, kpts):
    """H(k) = sum_R exp(+2 pi i k.R) H_raw(R), from the same raw rule, with no supercell."""
    out = np.zeros((2, len(kpts), NW, NW), dtype=complex)
    for s in range(2):
        for r, mat in home[s].items():
            for m in range(NW):
                for n in range(NW):
                    raw = np.array(r) - CELLS[n] + CELLS[m]
                    out[s, :, m, n] += np.exp(2j * np.pi * (kpts @ raw)) * mat[m, n]
    return out


def level(e, count):
    lo, hi = e.min() - 5.0, e.max() + 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if np.asarray(wgauss((mid - e) / SIGMA, 0)).sum() > count else (mid, hi)
    return 0.5 * (lo + hi)


def free_energy(e, count):
    mu = level(e, count)
    x = (mu - e) / SIGMA
    return float(np.sum(np.asarray(wgauss(x, 0)) * e) + SIGMA * np.sum(np.asarray(w1gauss(x, 0))))


def main():
    rng = np.random.default_rng(424242)
    home = model(rng)
    hsc, index = raw_supercell(home)
    assert np.abs(hsc - hsc.conj().transpose(0, 2, 1)).max() < 1e-13
    n = NK * NW
    eu, cu = np.linalg.eigh(hsc[0])
    ed, cd = np.linalg.eigh(hsc[1])
    mu = level(np.concatenate([eu, ed]), NELEC * NK)
    fu = np.asarray(wgauss((mu - eu) / SIGMA, 0))
    fd = np.asarray(wgauss((mu - ed) / SIGMA, 0))
    de = eu[:, None] - ed[None, :]
    same = np.abs(de) < 1e-8
    kern = np.where(same, -np.asarray(w0gauss((mu - 0.5 * (eu[:, None] + ed[None, :])) / SIGMA, 0)) / SIGMA,
                    (fu[:, None] - fd[None, :]) / np.where(same, 1.0, de))
    split = hsc[0] - hsc[1]
    rho = (cu * fu) @ cu.conj().T - (cd * fd) @ cd.conj().T

    def site(a, cell):
        return np.array([index[tuple((np.asarray(cell) - CELLS[m]) % DIV)] * NW + m for m in BLOCK[a]])

    is_site = np.zeros(n, dtype=bool)
    for a in (0, 1):
        for g in GRID:
            is_site[site(a, g)] = True
    lig_onsite = np.zeros((n, n), dtype=bool)
    for g in GRID:
        idx = site(2, g)
        lig_onsite[np.ix_(idx, idx)] = True

    def vertex(a, cell, kind):
        idx = site(a, cell)
        v = np.zeros_like(split)
        if kind == "onsite":
            v[np.ix_(idx, idx)] = split[np.ix_(idx, idx)]
            return v
        w = np.where(is_site, 0.5, 1.0)
        v[idx, :] += split[idx, :] * w[None, :]
        v[:, idx] += w[:, None] * split[:, idx]
        return v

    def element(v):
        return cu.conj().T @ v @ cd

    kh = raw_bloch(home, KPTS)
    hk = [home_gauge(kh[s], KPTS, CELLS) for s in range(2)]
    e_mesh = np.concatenate([np.linalg.eigvalsh(kh[0]).ravel(), np.linalg.eigvalsh(kh[1]).ravel()])
    print("supercell spectrum against the mesh:",
          np.abs(np.sort(e_mesh) - np.sort(np.concatenate([eu, ed]))).max())

    for kind in ("onsite", "bond"):
        res = exchange_sum(hk[0], hk[1], KPTS, tuple(DIV), BLOCK[:2], mu, SIGMA, 0,
                           ligands=[BLOCK[2]], vertex=kind)
        xr = real_space(res.x, res.qgrid, res.divisions)
        t0 = [element(vertex(a, (0, 0, 0), kind)) for a in (0, 1)]
        worst = 0.0
        for ir, g in enumerate(res.qgrid):
            for b in (0, 1):
                tb = element(vertex(b, g, kind))
                for a in (0, 1):
                    ref = -0.5 * np.sum(kern * t0[a] * tb.conj())
                    worst = max(worst, abs(ref - xr[ir, a, b]))
        print(f"\n[{kind}] max |X_ab(R) - real-space sum| over all a, b, R: {worst:.2e}"
              f"   (max |X| {np.abs(xr).max():.4f}, max |Im X(R)| {np.abs(xr.imag).max():.2e})")
        m_ref = np.array([0.5 * np.trace(vertex(a, (0, 0, 0), kind) @ rho).real for a in (0, 1)])
        print(f"[{kind}] M_a module {res.site_energy}, real space {m_ref}, "
              f"diff {np.abs(res.site_energy - m_ref).max():.2e}")
        mom = np.array([np.trace(rho[np.ix_(site(a, (0, 0, 0)), site(a, (0, 0, 0)))]).real for a in (0, 1)])
        print(f"[{kind}] moments module {res.moments}, real space {mom}")
        # the closure parts, in real space
        turned = np.zeros_like(split)
        if kind == "onsite":
            for a in (0, 1):
                for g in GRID:
                    idx = site(a, g)
                    turned[np.ix_(idx, idx)] = split[np.ix_(idx, idx)]
        else:
            turned = split * ~(~is_site[:, None] & ~is_site[None, :])
        lig = split * lig_onsite
        rest = split - turned - lig
        share = split * (is_site[:, None] ^ is_site[None, :])
        parts = np.array([[-0.5 * np.sum(kern * t0[a] * element(p).conj()).real for p in (turned, lig, rest)]
                          for a in (0, 1)])
        print(f"[{kind}] closure parts: max diff {np.abs(parts - res.closure).max():.2e}; "
              f"sum + M_a {np.abs(parts.sum(axis=1) + m_ref).max():.2e}")
        sh = np.array([-0.5 * np.sum(kern * t0[a] * element(share).conj()).real for a in (0, 1)])
        print(f"[{kind}] ligand share: max diff {np.abs(sh - res.ligand_share).max():.2e}")

        # one block turned alone: d2F/dtheta2 against -M_a - X_aa(R = 0)
        origin = int(np.flatnonzero(~np.any(res.qgrid, axis=1))[0])
        for a in (0, 1):
            v = 0.5 * vertex(a, (0, 0, 0), kind)

            def energy(t):
                full = np.zeros((2 * n, 2 * n), dtype=complex)
                full[:n, :n] = hsc[0] + (np.cos(t) - 1.0) * v
                full[n:, n:] = hsc[1] - (np.cos(t) - 1.0) * v
                full[:n, n:] = np.sin(t) * v
                full[n:, :n] = np.sin(t) * v
                return free_energy(np.linalg.eigvalsh(full), NELEC * NK)

            e0 = energy(0.0)
            d = [(energy(t) + energy(-t) - 2 * e0) / t ** 2 for t in (0.04, 0.02)]
            rich = (4 * d[1] - d[0]) / 3
            pred = -res.site_energy[a] - xr[origin, a, a].real
            print(f"[{kind}] one block, site {a}: finite difference {rich:+.8f}, "
                  f"-M_a - X_aa(0) {pred:+.8f}, diff {rich - pred:+.1e}")

        # a permutation of the k-points must not move the bonds
        perm = np.random.default_rng(5).permutation(NK)
        res_p = exchange_sum(hk[0][perm], hk[1][perm], KPTS[perm], tuple(DIV), BLOCK[:2], mu, SIGMA, 0,
                             ligands=[BLOCK[2]], vertex=kind)
        pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.2, 0.45]])
        lat = np.array([[1.0, 0.1, 0.0], [0.0, 1.3, 0.2], [0.1, 0.0, 1.7]])
        ra = exchange_result(res, (0, 1), pos, lat)
        rb = exchange_result(res_p, (0, 1), pos, lat)
        rows_a = {(r[0], r[1], r[2]): r[5] for r in ra.bonds()}
        rows_b = {(r[0], r[1], r[2]): r[5] for r in rb.bonds()}
        print(f"[{kind}] k-points permuted: bonds differ by "
              f"{max(abs(rows_a[k] - rows_b[k]) for k in rows_a):.2e}, closure by "
              f"{np.abs(res.closure - res_p.closure).max():.2e}, "
              f"torque balance by {np.abs(ra.torque_balance()['bonds'] - rb.torque_balance()['bonds']).max():.2e}; "
              f"max |Im J(R)| {ra.imaginary:.2e} (a complex model)")
        tb = ra.torque_balance()
        print(f"[{kind}] one_block - bonds - remainder: "
              f"{np.abs(tb['one_block'] - tb['bonds'] - tb['remainder']).max():.2e}; "
              f"signs {ra.signs}")


if __name__ == "__main__":
    main()
