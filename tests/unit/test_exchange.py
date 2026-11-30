"""The exchange sum of the magnetic force theorem on arrays (``defuqumat/wannier/exchange.py``).

Each check is built to fail on one of the four ways the formula can be wrong: the sign of
the moments (``s_a s_b``), the prefactor and the overall sign, the index order of a
transposed pair, and the free against the internal energy under a smearing. The reference of
the supercell checks is written here: the real-space Hamiltonian of the Born-von Karman
supercell, the onsite blocks of two atoms turned, ``numpy.linalg.eigvalsh``, a bisection for
the level, and the mixed second difference of the free energy. It shares only ``wgauss`` and
``w1gauss`` with the module, and one case writes Fermi-Dirac out by hand. **The moment signs
of that reference come from the supercell's own density matrix**, so the check decides
``s_a s_b`` and the sign together (notes/spin-orbital/stage5/RECORD.md). Most checks apply
the signs to the raw ``X`` themselves; the place where the library applies them, the result
object, is checked against the same supercell on the antiparallel model (the second read,
finding 1).

The numbers are those of notes/spin-orbital/stage5/DESIGN.md, sections 2 to 4.
"""

import itertools

import numpy as np
import pytest

import defuqumat  # noqa: F401  (x64)
from defuqumat.scf.occupations import w1gauss, wgauss
from defuqumat.wannier.exchange import exchange_sum, home_gauge, orbital_table, real_space
from defuqumat.wannier.interpolation import hamiltonian_at, wannier_hamiltonian

# ---------------------------------------------------------------------------------------
# the two-site model


def _two_site(h_up, h_dn, mu):
    return exchange_sum(h_up[None], h_dn[None], np.zeros((1, 3)), (1, 1, 1), [[0], [1]],
                        mu, 0.0, 0)


def _exact_curvature(delta, t, gamma):
    a = delta ** 2 / 4 + t ** 2

    def energy(g):
        c = delta * t * np.cos(g / 2)
        return -np.sqrt(a + c) - np.sqrt(a - c)

    h = 1.0e-3
    return (-energy(gamma + 2 * h) + 16 * energy(gamma + h) - 30 * energy(gamma)
            + 16 * energy(gamma - h) - energy(gamma - 2 * h)) / (12 * h * h)


def test_the_two_site_model_at_both_references():
    """``-0.0574162679`` at the ferromagnetic reference and ``-0.0481112833`` at the
    antiferromagnetic one, each the curvature of the exact ``E(gamma)``, for ``E = -J
    cos(gamma)``; without ``s_a s_b`` the second has the wrong sign."""
    delta, t = 3.0, 0.4
    fm = _two_site(np.array([[-delta / 2, -t], [-t, -delta / 2]]),
                   np.array([[delta / 2, -t], [-t, delta / 2]]), 0.0)
    s = fm.signs
    j_fm = s[0] * s[1] * real_space(fm.x, fm.qgrid, fm.divisions)[0, 0, 1].real
    assert tuple(s) == (1.0, 1.0)
    assert j_fm == pytest.approx(-delta * t ** 2 / (delta ** 2 - 4 * t ** 2), abs=1e-12)
    assert j_fm == pytest.approx(-0.0574162679, abs=1e-10)
    assert j_fm == pytest.approx(_exact_curvature(delta, t, 0.0), abs=1e-7)

    af = _two_site(np.array([[-delta / 2, -t], [-t, delta / 2]]),
                   np.array([[delta / 2, -t], [-t, -delta / 2]]), 0.0)
    s = af.signs
    x = real_space(af.x, af.qgrid, af.divisions)[0, 0, 1].real
    assert tuple(s) == (1.0, -1.0)
    assert s[0] * s[1] * x == pytest.approx(-0.0481112833, abs=1e-10)
    # E = -J cos(gamma) has d2E/dgamma2 = -J at gamma = pi
    assert s[0] * s[1] * x == pytest.approx(-_exact_curvature(delta, t, np.pi), abs=1e-7)
    # the guard: the block-angle coupling alone has the opposite sign
    assert x == pytest.approx(+0.0481112833, abs=1e-10)


# ---------------------------------------------------------------------------------------
# random models and the Born-von Karman supercell

DIV = (3, 2, 2)


def _mesh(divisions):
    grid = np.array(list(itertools.product(*[range(n) for n in divisions])))
    return grid / np.asarray(divisions, dtype=float), grid


def _random_model(rng, atoms, split, hop=0.35, offsite_split=0.03, real=False):
    """``h[s]``: dict R -> (nw, nw), H(R)^+ = H(-R), in the home gauge."""
    nw = sum(atoms)
    offsets = np.cumsum([0] + list(atoms))
    slices = [np.arange(offsets[i], offsets[i + 1]) for i in range(len(atoms))]

    def rand(n, m):
        a = rng.normal(size=(n, m))
        return a if real else a + 1j * rng.normal(size=(n, m))

    vectors = [r for r in itertools.product((-1, 0, 1), repeat=3)
               if all(abs(r[i]) < DIV[i] for i in range(3))]
    h0, b = {}, {}
    for r in vectors:
        minus = tuple(-x for x in r)
        if minus in h0:
            h0[r], b[r] = h0[minus].conj().T, b[minus].conj().T
            continue
        m = (1.0 if r == (0, 0, 0) else hop) * rand(nw, nw)
        mb = offsite_split * rand(nw, nw)
        if r == (0, 0, 0):
            m, mb = 0.5 * (m + m.conj().T), 0.5 * (mb + mb.conj().T)
            for a, sl in enumerate(slices):
                d = rand(atoms[a], atoms[a])
                d = 0.25 * (d + d.conj().T) / atoms[a]
                mb[np.ix_(sl, sl)] = -0.5 * split[a] * (np.eye(atoms[a]) + d)
        h0[r], b[r] = m, mb
    return [{r: h0[r] + b[r] for r in h0}, {r: h0[r] - b[r] for r in h0}], slices


def _raw(h, cells):
    """The model with function ``m`` moved to the cell ``t_m``: ``H_mn(R) =
    H~_mn(R - t_m + t_n)``, which is what a trial site in another cell gives."""
    out = []
    for hs in h:
        raw = {}
        nw = next(iter(hs.values())).shape[0]
        for r, m in hs.items():
            for i in range(nw):
                for j in range(nw):
                    key = tuple(np.array(r) + cells[i] - cells[j])
                    raw.setdefault(key, np.zeros((nw, nw), dtype=complex))[i, j] += m[i, j]
        out.append(raw)
    return out


def _bloch(h, kpoints):
    return np.array([sum(np.exp(2j * np.pi * (kpoints @ np.array(r)))[:, None, None] * m[None]
                         for r, m in hs.items()) for hs in h])


def _supercell(h):
    """``(2, N nw, N nw)``: function m of cell R1 against n of cell R2 is the sum of
    ``H_mn(R)`` over ``R = R2 - R1`` modulo the supercell, from the arrays of ``h`` only."""
    _, grid = _mesh(DIV)
    div = np.asarray(DIV)
    index = {tuple(g): i for i, g in enumerate(grid)}
    nw = next(iter(h[0].values())).shape[0]
    out = np.zeros((2, len(grid) * nw, len(grid) * nw), dtype=complex)
    for s in range(2):
        for r, m in h[s].items():
            for i1, g1 in enumerate(grid):
                i2 = index[tuple((g1 + np.array(r)) % div)]
                out[s, i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m
    return out, index, nw


def _site(index, nw, functions, cell, cells):
    """Atom in the cell ``R``: the functions ``m`` of the atom in the cell ``R - t_m``."""
    div = np.asarray(DIV)
    return np.array([index[tuple((np.array(cell) - cells[m]) % div)] * nw + m for m in functions])


def _turned_part(hsc, idx, sitemask):
    """The part of B = (H_up - H_dn)/2 that the site ``idx`` turns, as an (n, n) matrix:
    its onsite block (``sitemask is None``), or, for the bond vertex, every element with
    one index on the site, whole towards a ligand and half towards a site (``sitemask``
    marks the functions of every site in every cell)."""
    b = 0.5 * (hsc[0] - hsc[1])
    v = np.zeros_like(b)
    if sitemask is None:
        v[np.ix_(idx, idx)] = b[np.ix_(idx, idx)]
        return v
    w = np.where(sitemask, 0.5, 1.0)
    v[idx, :] += b[idx, :] * w[None, :]
    v[:, idx] += w[:, None] * b[:, idx]
    return v


def _turned(hsc, sites, angles, sitemask=None, azimuths=None):
    n = hsc.shape[1]
    full = np.zeros((2 * n, 2 * n), dtype=complex)
    full[:n, :n], full[n:, n:] = hsc[0], hsc[1]
    azimuths = np.zeros(len(sites)) if azimuths is None else azimuths
    for idx, t, p in zip(sites, angles, azimuths):
        v = _turned_part(hsc, idx, sitemask)
        full[:n, :n] += (np.cos(t) - 1.0) * v
        full[n:, n:] -= (np.cos(t) - 1.0) * v
        full[:n, n:] += np.sin(t) * np.exp(-1j * p) * v
        full[n:, :n] += np.sin(t) * np.exp(1j * p) * v
    return full


def _fermi_dirac(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _fermi_dirac_w1(x):
    # f ln f + (1 - f) ln(1 - f), minus the entropy, so that sigma w1 is -T S
    f = np.clip(_fermi_dirac(x), 1e-300, 1.0)
    g = np.clip(1.0 - _fermi_dirac(x), 1e-300, 1.0)
    return f * np.log(f) + g * np.log(g)


def _occ(e, mu, sigma, ngauss):
    if sigma is None:
        return (e < mu).astype(float)
    if ngauss == "fd":
        return _fermi_dirac((mu - e) / sigma)
    return np.asarray(wgauss((mu - e) / sigma, ngauss))


def _energy(e, count, sigma, ngauss, kind="free"):
    """Band energy plus the smearing term at fixed electron number, the level by bisection."""
    e = np.sort(np.ravel(e))
    if sigma is None:
        return float(e[:int(round(count))].sum())
    lo, hi = e[0] - 30 * sigma, e[-1] + 30 * sigma
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if _occ(e, mid, sigma, ngauss).sum() > count else (mid, hi)
    mu = 0.5 * (lo + hi)
    f = _occ(e, mu, sigma, ngauss)
    energy = float(np.sum(f * e))
    if kind == "free":
        x = (mu - e) / sigma
        w1 = _fermi_dirac_w1(x) if ngauss == "fd" else np.asarray(w1gauss(x, ngauss))
        energy += sigma * float(np.sum(w1))
    return energy


def _level(e, count, sigma, ngauss):
    e = np.sort(np.ravel(e))
    if sigma is None:
        n = int(round(count))
        return 0.5 * (e[n - 1] + e[n])
    lo, hi = e[0] - 30 * sigma, e[-1] + 30 * sigma
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if _occ(e, mid, sigma, ngauss).sum() > count else (mid, hi)
    return 0.5 * (lo + hi)


def _supercell_sign(hsc, site, count, sigma, ngauss):
    """The sign of ``Tr (rho_up - rho_dn)`` on the site, from the unturned supercell."""
    eu, cu = np.linalg.eigh(hsc[0])
    ed, cd = np.linalg.eigh(hsc[1])
    mu = _level(np.concatenate([eu, ed]), count, sigma, ngauss)
    fu, fd = _occ(eu, mu, sigma, ngauss), _occ(ed, mu, sigma, ngauss)
    m = (np.einsum("in,n,in->", cu[site].conj(), fu, cu[site])
         - np.einsum("in,n,in->", cd[site].conj(), fd, cd[site])).real
    return np.sign(m)


def _check(h, cells, slices, nelec, sigma, ngauss, pairs, kind="free", vertex="onsite"):
    """For each pair: the module's signed J against -s_a s_b times the Richardson value of
    the mixed second difference, with the sign from the supercell; returns the rows."""
    kpoints, grid = _mesh(DIV)
    nk = len(kpoints)
    raw = _raw(h, cells)
    hk = _bloch(raw, kpoints)
    home = [home_gauge(hk[s], kpoints, cells) for s in range(2)]
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    smear = 0.0 if sigma is None else sigma
    ng = -99 if ngauss == "fd" else ngauss
    mu = _level(e_all, nelec * nk, sigma, ngauss)
    result = exchange_sum(home[0], home[1], kpoints, DIV, slices[:2], mu, smear, ng,
                          vertex=vertex)
    x = real_space(result.x, result.qgrid, result.divisions)
    hsc, index, nw = _supercell(raw)
    sitemask = None
    if vertex == "bond":
        functions = np.zeros(nw, dtype=bool)
        functions[np.concatenate(slices[:2])] = True
        sitemask = np.tile(functions, len(grid))
    rows = []
    for a, b, r in pairs:
        ir = index[tuple(np.array(r) % np.asarray(DIV))]
        site1 = _site(index, nw, slices[a], (0, 0, 0), cells)
        site2 = _site(index, nw, slices[b], r, cells)
        s1 = _supercell_sign(hsc, site1, nelec * nk, sigma, ngauss)
        s2 = _supercell_sign(hsc, site2, nelec * nk, sigma, ngauss)
        j_module = result.signs[a] * result.signs[b] * x[ir, a, b].real

        def diff(theta):
            def e(t1, t2):
                return _energy(np.linalg.eigvalsh(_turned(hsc, [site1, site2], [t1, t2],
                                                          sitemask)),
                               nelec * nk, sigma, ngauss, kind)
            return (e(theta, theta) - e(theta, -theta) - e(-theta, theta)
                    + e(-theta, -theta)) / (4 * theta ** 2)

        d = [diff(t) for t in (0.08, 0.04, 0.02)]
        j_cell = [-s1 * s2 * v for v in d]
        richardson = (4 * j_cell[2] - j_cell[1]) / 3
        errors = [v - j_module for v in j_cell]
        rows.append((j_module, richardson, errors, s1 * s2, result))
    return rows


_RNG = np.random.default_rng(20261130)
_MODEL, _SLICES = _random_model(_RNG, [3, 2, 2], split=[3.0, 2.5, 0.2])
_CELLS = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 1, 0], [0, 0, 1], [0, 0, 0]])
_PAIRS = [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 1, (1, 1, 0)), (1, 0, (2, 1, 1))]
_AF_ATOMS = [2, 2, 2]
_AF_UP, _AF_SLICES = _random_model(np.random.default_rng(7), _AF_ATOMS, split=[3.0, -3.0, 0.0],
                                   offsite_split=0.0)
_PERM = np.array([2, 3, 0, 1, 4, 5])
_AF_MODEL = [_AF_UP[0], {r: m[np.ix_(_PERM, _PERM)] for r, m in _AF_UP[0].items()}]
_AF_CELLS = np.zeros((6, 3), dtype=int)

_CASES = {
    "insulator, steps": (_MODEL, _CELLS, _SLICES, 5, None, 0),
    "insulator, Gaussian": (_MODEL, _CELLS, _SLICES, 5, 0.05, 0),
    "metal, Gaussian": (_MODEL, _CELLS, _SLICES, 3.5, 0.15, 0),
    "metal, Methfessel-Paxton": (_MODEL, _CELLS, _SLICES, 3.5, 0.15, 1),
    "metal, cold": (_MODEL, _CELLS, _SLICES, 3.5, 0.15, -1),
    "metal, Fermi-Dirac by hand": (_MODEL, _CELLS, _SLICES, 3.5, 0.15, "fd"),
    "equal channels, Gaussian": (_AF_MODEL, _AF_CELLS, _AF_SLICES, 2.5, 0.2, 0),
    "equal channels, cold": (_AF_MODEL, _AF_CELLS, _AF_SLICES, 2.5, 0.2, -1),
}


@pytest.mark.parametrize("vertex", ["onsite", "bond"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_formula_is_the_curvature_of_the_supercell(case, vertex):
    """The error falls as the angle squared (ratios within 0.1 of 4), and the Richardson
    value is the module's to 1e-7, for the signed J: the supercell decides the sign of each
    moment itself, so a missing ``s_a s_b`` fails the antiparallel pairs. For the bond
    vertex the supercell turns each site's onsite block, its elements to the ligand whole and
    its elements to every site (its own images included) half, in real space; the module
    places ``S(k+q)`` on the side of the down state, and the pairs with ``R != 0`` see it."""
    h, cells, slices, nelec, sigma, ngauss = _CASES[case]
    pairs = _PAIRS if h is _MODEL else [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 1, (1, 1, 0))]
    rows = _check(h, cells, slices, nelec, sigma, ngauss, pairs, vertex=vertex)
    for j_module, richardson, errors, sign, _ in rows:
        assert abs(richardson - j_module) < 1e-7, (case, j_module, richardson)
        # the ratios mean something only where the angle-squared term is not itself small:
        # under the bond vertex J_00(1,0,0) of the metals has errors of 1e-5 of J and less
        if abs(errors[2]) > 2e-5 * abs(j_module):
            assert errors[0] / errors[1] == pytest.approx(4.0, abs=0.1)
            assert errors[1] / errors[2] == pytest.approx(4.0, abs=0.1)
    if h is _AF_MODEL:
        # the pair across the two sublattices is antiparallel, so s_a s_b decides its sign
        assert rows[0][3] == -1.0
        assert rows[0][4].signs[0] * rows[0][4].signs[1] == -1.0


def test_the_degenerate_branch_and_the_free_energy_are_needed():
    """Without ``df/de`` at equal energies the equal-channel model has the wrong sign; the
    internal energy in place of the free energy misses the Gaussian metal by far more than
    the free energy does."""
    kpoints, _ = _mesh(DIV)
    nk = len(kpoints)
    hk = _bloch(_AF_MODEL, kpoints)
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    mu = _level(e_all, 2.5 * nk, 0.2, 0)
    without = exchange_sum(hk[0], hk[1], kpoints, DIV, _AF_SLICES[:2], mu, 0.2, 0,
                           degenerate=False, vertex="onsite")
    xn = real_space(without.x, without.qgrid, DIV)
    pairs = [(0, 0, (1, 0, 0)), (0, 1, (0, 0, 0))]
    rows = _check(_AF_MODEL, _AF_CELLS, _AF_SLICES, 2.5, 0.2, 0, pairs)
    grid = [tuple(g) for g in without.qgrid]
    for (a, b, r), (j_module, richardson, _, _, _) in zip(pairs, rows):
        j_without = without.signs[a] * without.signs[b] * xn[grid.index(r), a, b].real
        assert abs(richardson - j_module) < 1e-7
        assert abs(richardson - j_without) > 1e-3, (a, b, r, j_without, richardson)

    free = _check(_MODEL, _CELLS, _SLICES, 3.5, 0.15, 0, [(0, 1, (0, 0, 0))])[0]
    internal = _check(_MODEL, _CELLS, _SLICES, 3.5, 0.15, 0, [(0, 1, (0, 0, 0))], kind="internal")[0]
    miss_free = abs(free[1] - free[0])
    miss_internal = abs(internal[1] - internal[0])
    assert miss_free < 1e-7
    assert miss_internal > 1e-3
    assert miss_internal > 1e4 * miss_free


def test_the_hamiltonian_convention_by_an_eigenvector():
    """``H_mn(R) = <w_m 0|H|w_n R>``: the supercell built from ``wannier_hamiltonian``'s
    ``H(R)`` has the eigenvector ``exp(2 pi i k.R) conj(v[k, b, n])``; with the transposed
    reading the residual is of order one. ``hamiltonian_at`` gives ``v^+ e v`` on the mesh."""
    rng = np.random.default_rng(3)
    nw = 4
    kpoints, grid = _mesh(DIV)
    nk = len(kpoints)
    q, _ = np.linalg.qr(rng.normal(size=(nk, nw, nw)) + 1j * rng.normal(size=(nk, nw, nw)))
    energies = np.sort(rng.normal(size=(nk, nw)), axis=1)
    lattice = np.diag([1.0, 1.1, 1.3])
    irvec, ndegen, hr = wannier_hamiltonian(q, energies, kpoints, DIV, lattice)
    hk = hamiltonian_at(kpoints, irvec, ndegen, hr)
    direct = np.einsum("kbm,kb,kbn->kmn", q.conj(), energies, q)
    assert np.abs(hk - direct).max() < 1e-12

    div = np.asarray(DIV)
    index = {tuple(g): i for i, g in enumerate(grid)}

    def supercell(transposed):
        out = np.zeros((nk * nw, nk * nw), dtype=complex)
        for r, d, m in zip(irvec, ndegen, hr):
            m = m.T if transposed else m
            for i1, g1 in enumerate(grid):
                i2 = index[tuple((g1 + r) % div)]
                out[i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m / d
        return out

    k, band = 5, 2
    vector = np.concatenate([np.exp(2j * np.pi * kpoints[k] @ g) * q[k, band].conj() for g in grid])
    for transposed, bound in ((False, 1e-12), (True, None)):
        h = supercell(transposed)
        residual = np.abs(h @ vector - energies[k, band] * vector).max()
        if bound is None:
            assert residual > 0.1
        else:
            assert residual < bound


@pytest.mark.parametrize("vertex", ["onsite", "bond"])
def test_the_closure_and_the_imaginary_part(vertex):
    """``sum over every block of X_a,beta(0) = -M_a`` to 1e-10 (a guard on the
    implementation: the prefactor is on both sides), on a model with ligand and intersite
    splittings; and a real model has ``max |Im X(R)|`` below 1e-12. Under the bond vertex
    the part no site turns is the ligand-ligand part only, and it is smaller."""
    kpoints, _ = _mesh(DIV)
    nk = len(kpoints)
    raw = _raw(_MODEL, _CELLS)
    hk = _bloch(raw, kpoints)
    home = [home_gauge(hk[s], kpoints, _CELLS) for s in range(2)]
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    mu = _level(e_all, 3.5 * nk, 0.15, 0)
    result = exchange_sum(home[0], home[1], kpoints, DIV, _SLICES[:2], mu, 0.15, 0,
                          ligands=[_SLICES[2]], vertex=vertex)
    other = exchange_sum(home[0], home[1], kpoints, DIV, _SLICES[:2], mu, 0.15, 0,
                         ligands=[_SLICES[2]], vertex="onsite" if vertex == "bond" else "bond")
    total = result.closure.sum(axis=1)
    assert np.abs(total + result.site_energy).max() < 1e-10 * np.abs(result.site_energy).max()
    assert np.allclose(result.closure[:, 0],
                       result.x[0].sum(axis=1).real, atol=1e-12)
    # the ligand block and the splitting between atoms take a part of the torque
    assert np.abs(result.closure[:, 1:]).max() > 1e-4
    if vertex == "bond":
        assert np.abs(result.closure[:, 2]).max() < np.abs(other.closure[:, 2]).max()
    # the elements between a site and the ligand carry a part of the torque
    assert np.abs(result.ligand_share).max() > 1e-4

    real, slices = _random_model(np.random.default_rng(11), [3, 2, 2], split=[3.0, 2.5, 0.2],
                                 real=True)
    hk = _bloch(real, kpoints)
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    mu = _level(e_all, 3.5 * nk, 0.15, 0)
    r = exchange_sum(hk[0], hk[1], kpoints, DIV, slices[:2], mu, 0.15, 0, vertex=vertex)
    x = real_space(r.x, r.qgrid, DIV)
    assert np.abs(x.imag).max() < 1e-12
    # the channels exchanged: every moment changes sign, J does not
    swapped = exchange_sum(hk[1], hk[0], kpoints, DIV, slices[:2], mu, 0.15, 0, vertex=vertex)
    xs = real_space(swapped.x, swapped.qgrid, DIV)
    j = np.einsum("a,b,rab->rab", r.signs, r.signs, x.real)
    js = np.einsum("a,b,rab->rab", swapped.signs, swapped.signs, xs.real)
    assert tuple(swapped.signs) == tuple(-r.signs)
    assert np.abs(j - js).max() < 1e-12


def test_the_orbital_tables_sum_to_the_coupling():
    """``"up"``, ``"down"`` and ``"symmetric"`` each sum to ``X_ab(R)``; they differ entry by
    entry in the functions as they are and agree in the eigenbasis of ``Delta``."""
    kpoints, _ = _mesh(DIV)
    nk = len(kpoints)
    hk = _bloch(_MODEL, kpoints)
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    mu = _level(e_all, 3.5 * nk, 0.15, 0)
    r = exchange_sum(hk[0], hk[1], kpoints, DIV, _SLICES[:2], mu, 0.15, 0, vertex="onsite")
    x = real_space(r.x, r.qgrid, DIV)
    R = (1, 1, 0)
    ir = [tuple(g) for g in r.qgrid].index(R)
    tables = {c: orbital_table(r, 0, 1, R, c) for c in ("up", "down", "symmetric")}
    for table in tables.values():
        assert table.shape == (3, 2)
        assert abs(table.sum() - x[ir, 0, 1]) < 1e-12
    assert np.abs(tables["up"] - tables["down"]).max() > 1e-4
    rotations = (np.linalg.eigh(r.deltas[0])[1], np.linalg.eigh(r.deltas[1])[1])
    rotated = {c: orbital_table(r, 0, 1, R, c, rotations) for c in ("up", "down")}
    assert np.abs(rotated["up"] - rotated["down"]).max() < 1e-12
    assert abs(rotated["up"].sum() - x[ir, 0, 1]) < 1e-12

    # the bond vertex: every term has one index on the atom, and the table is labelled by it
    rb = exchange_sum(hk[0], hk[1], kpoints, DIV, _SLICES[:2], mu, 0.15, 0, vertex="bond")
    xb = real_space(rb.x, rb.qgrid, DIV)
    for rot in (None, rotations):
        table = orbital_table(rb, 0, 1, R, "site", rot)
        assert table.shape == (3, 2)
        assert abs(table.sum() - xb[ir, 0, 1]) < 1e-12
    with pytest.raises(ValueError, match="contraction 'site'"):
        orbital_table(rb, 0, 1, R, "up")


# ---------------------------------------------------------------------------------------
# the result object

_REAL, _REAL_SLICES = _random_model(np.random.default_rng(11), [3, 2, 2], split=[3.0, 2.5, 0.2],
                                    real=True)
_REAL_AF_UP, _ = _random_model(np.random.default_rng(13), _AF_ATOMS, split=[3.0, -3.0, 0.0],
                               offsite_split=0.0, real=True)
_REAL_AF = [_REAL_AF_UP[0], {r: m[np.ix_(_PERM, _PERM)] for r, m in _REAL_AF_UP[0].items()}]


def _turned_with_azimuth(hsc, sites, angles, azimuths, sitemask=None):
    """The parts of ``sites`` turned by a polar angle with an azimuth: ``B sigma_z`` goes to
    ``B (cos t sigma_z + sin t (cos p sigma_x + sin p sigma_y))``."""
    return _turned(hsc, sites, angles, sitemask, azimuths)


def _result(h, slices, nelec, sigma, ngauss, cells=None, sites=(0, 1), vertex="onsite"):
    from defuqumat.workflows.exchange import exchange_result

    kpoints, _ = _mesh(DIV)
    nk = len(kpoints)
    cells = np.zeros((sum(len(s) for s in slices), 3), dtype=int) if cells is None else cells
    raw = _raw(h, cells)
    hk = _bloch(raw, kpoints)
    home = [home_gauge(hk[s], kpoints, cells) for s in range(2)]
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    mu = _level(e_all, nelec * nk, sigma, ngauss)
    model = exchange_sum(home[0], home[1], kpoints, DIV, [slices[s] for s in sites], mu, sigma,
                         ngauss, vertex=vertex)
    positions = np.array([[0.0, 0.0, 0.0], [0.3, 0.2, 0.45]])
    lattice = np.array([[1.0, 0.1, 0.0], [0.0, 1.3, 0.2], [0.1, 0.0, 1.7]])
    return exchange_result(model, sites, positions, lattice), raw, mu


@pytest.mark.parametrize("vertex", ["onsite", "bond"])
def test_the_spiral_energy_fixes_the_phase_of_jq(vertex):
    """A spiral of small polar angles on the supercell, every site turned with the azimuth
    ``2 pi q.R + phi_a``: its second-order energy per cell is ``(1/2) sum_ab t_a t_b
    [-delta_ab M_a - Re(exp(i (phi_b - phi_a)) X_ab(q))]`` with ``X = S (J' + self) S``
    from :meth:`jq`, at a generic ``q`` with ``a != b``; the conjugate phase misses. Under
    the bond vertex the spiral sees where ``S(k+q)`` sits in the vertex."""
    result, raw, mu = _result(_REAL, _REAL_SLICES, 3.5, 0.15, 0, vertex=vertex)
    assert result.imaginary < 1e-14
    kpoints, grid = _mesh(DIV)
    nk = len(kpoints)
    hsc, index, nw = _supercell(raw)
    sitemask = None
    if vertex == "bond":
        functions = np.zeros(nw, dtype=bool)
        functions[np.concatenate(_REAL_SLICES[:2])] = True
        sitemask = np.tile(functions, len(grid))
    e0 = _energy(np.linalg.eigvalsh(_turned_with_azimuth(hsc, [], [], [])), 3.5 * nk, 0.15, 0)
    s = result.signs
    m = result.site_energy
    for q in (np.array([1 / 3, 0.0, 0.5]), np.array([1 / 3, 0.5, 0.5])):
        iq = [tuple(g) for g in result.qpoints.round(6)].index(tuple(q.round(6)))
        assert np.abs(result.jq(q)[0] - result.jq_mesh[iq]).max() < 1e-12
        jq = result.jq(q)[0] + np.diag(result.self_term)
        x = np.einsum("a,b,ab->ab", s, s, jq)
        phi = np.array([0.3, 1.9])
        amp = np.array([1.0, -0.6])
        sites, azimuths, polar = [], [], []
        for g in grid:
            for a in range(2):
                sites.append(index[tuple(g)] * nw + _REAL_SLICES[a])
                azimuths.append(2 * np.pi * (g @ q) + phi[a])
                polar.append(amp[a])

        def predicted(sign):
            return 0.5 * sum(amp[a] * amp[b] * (-(a == b) * m[a]
                                                - (np.exp(sign * 1j * (phi[b] - phi[a])) * x[a, b]).real)
                             for a in range(2) for b in range(2))

        values = []
        for t in (0.02, 0.01):
            levels = np.linalg.eigvalsh(_turned_with_azimuth(hsc, sites, t * np.array(polar),
                                                             azimuths, sitemask))
            values.append((_energy(levels, 3.5 * nk, 0.15, 0) - e0) / (nk * t * t))
        richardson = (4 * values[1] - values[0]) / 3
        assert abs(richardson - predicted(+1)) < 2e-6, (q, richardson, predicted(+1))
        assert abs(richardson - predicted(-1)) > 1e-3


def test_the_bonds_are_canonical_and_rebuild_jq(tmp_path):
    """Each pair once, as ``sublattice_exchange`` writes it; ``J_ab(R) = J_ba(-R)``; the
    bonds give ``J'(q)`` back on the mesh; the result's ``J`` is the signed one; the table
    names the vertex and gives the torque balance of each site."""
    result, _, _ = _result(_REAL_AF, _AF_SLICES, 2.5, 0.2, 0, vertex="bond")
    result.write(tmp_path / "bonds.txt")
    text = (tmp_path / "bonds.txt").read_text()
    assert "# vertex: bond" in text and text.count("remainder") == 2
    assert result.imaginary < 1e-14
    keys = [(a, b, r) for a, b, r, *_ in result.bonds()]
    assert len(keys) == len(set(keys))
    for a, b, r in keys:
        assert (a, b, r) <= (b, a, tuple(-x for x in r))
    assert np.abs(result.jq(result.qpoints) - result.jq_mesh).max() < 1e-12
    for g in result.grid:
        ir = [tuple(x) for x in result.grid].index(tuple(g))
        jr = [tuple(x) for x in result.grid].index(tuple((-g) % np.asarray(DIV)))
        assert np.abs(result.couplings[ir] - result.couplings[jr].T).max() < 1e-12
    assert tuple(result.signs) == (1.0, -1.0)
    shells = result.shells()
    assert sum(len(rows) for *_, rows in shells) == len(keys)
    assert np.all(np.diff([length for length, *_ in shells]) > 0)


def _synthetic(xq, divisions, signs, positions, lattice):
    """An ExchangeSum holding a given X(q) (for the closed forms), no model behind it."""
    from defuqumat.wannier.exchange import ExchangeSum, mesh_grid
    from defuqumat.workflows.exchange import exchange_result
    from defuqumat.workflows.wannier import uniform_mesh

    q = uniform_mesh(divisions)
    grid = mesh_grid(q, divisions)
    x = np.array([xq(k) for k in q])
    ns = len(signs)
    model = ExchangeSum(divisions=tuple(divisions), qgrid=grid, x=x,
                        moments=np.asarray(signs, dtype=float), site_energy=np.ones(ns),
                        closure=np.zeros((ns, 3)), nelec=0.0, fermi_energy=0.0, degauss=0.0,
                        ngauss=0, blocks=(), deltas=(), kgrid=grid, eigenvalues=None,
                        eigenvectors=None, occupations=None)
    return exchange_result(model, tuple(range(ns)), positions, lattice)


def test_a_nearest_neighbour_lattice_and_luttinger_tisza():
    """A simple cubic lattice with a first-neighbour ``J``: ``J'(q) = 2 J sum cos(2 pi q_i)``
    between the mesh points too, six bonds of one shell, and the Luttinger-Tisza wavevector
    at Gamma (J > 0) or at R (J < 0), exact for one sublattice."""
    for j in (0.002, -0.003):
        r = _synthetic(lambda q: np.array([[0.5 + 2 * j * np.cos(2 * np.pi * q).sum()]]),
                       (4, 4, 4), [1.0], np.zeros((1, 3)), np.eye(3) * 5.0)
        assert r.self_term[0] == pytest.approx(0.5, abs=1e-14)
        shells = r.shells()
        assert len(shells[0][3]) == 3            # three canonical pairs, six neighbours
        assert shells[0][1] == pytest.approx(j, abs=1e-14)
        off = np.array([[0.13, 0.31, 0.07], [0.4, 0.1, 0.27]])
        assert np.abs(r.jq(off)[:, 0, 0] - 2 * j * np.cos(2 * np.pi * off).sum(axis=1)).max() < 1e-14
        lt = r.luttinger_tisza()
        assert lt.is_exact
        assert lt.value == pytest.approx(6 * abs(j), abs=1e-14)
        expected = np.zeros(3) if j > 0 else np.full(3, 0.5)
        assert np.allclose(lt.q, expected)


def test_two_sublattices_with_unequal_weights_are_a_bound():
    """Two sublattices whose largest eigenvector has unequal moduli: ``is_exact`` is False."""
    def x(q):
        c = np.cos(2 * np.pi * q).sum()
        return np.array([[0.004 * c, 0.001], [0.001, -0.002 * c]])

    r = _synthetic(x, (2, 2, 2), [1.0, 1.0], np.array([[0, 0, 0], [0.5, 0.5, 0.5]]), np.eye(3))
    lt = r.luttinger_tisza()
    assert not lt.is_exact
    assert lt.bound == pytest.approx(-lt.value, abs=1e-15)


# ---------------------------------------------------------------------------------------
# the toy ring of notes/spin-orbital/stage5/DECISION.md, whose exact answer is known

def _ring(ncell, eps, ep=-3.0, t=1.2, delta=8.0, shift=0.0):
    """Fe-O-Fe-O..., one d per Fe and one p per O, antiferromagnetic, the splitting onsite on
    the d in an orthonormal "atomic" basis; the "Wannier" basis mixes each d with its two
    p by ``eps``. Returns the two channels in both bases, the rotation and the kinds."""
    from scipy.linalg import expm

    n = 4 * ncell
    kind = np.array(["d", "p"] * (2 * ncell))
    h0 = np.zeros((n, n))
    gen = np.zeros((n, n))
    for i in range(n):
        h0[i, i] = 0.0 if kind[i] == "d" else ep
        j = (i + 1) % n
        sign = 1.0 if kind[i] == "d" else -1.0
        h0[i, j] = h0[j, i] = sign * t
        if kind[i] == "d":
            gen[i, j] += sign
            gen[j, i] -= sign
        else:
            gen[j, i] += sign
            gen[i, j] -= sign
    h0[np.arange(3, n, 4), np.arange(3, n, 4)] -= shift
    fe = np.arange(0, n, 2)
    s = np.where((fe // 2) % 2 == 0, 1.0, -1.0)
    split = np.zeros((n, n))
    split[fe, fe] = -delta * s
    r = expm(eps * gen)
    return r.T @ (h0 + 0.5 * split) @ r, r.T @ (h0 - 0.5 * split) @ r, r, split, kind, fe


def _ring_reference(hu, hd, r, split, kind, fe, rule, nocc):
    """The real-space sum over the ring for the vertex ``rule``: X between Fe 0 and every Fe."""
    eu, cu = np.linalg.eigh(hu)
    ed, cd = np.linalg.eigh(hd)
    f = np.zeros((len(eu), len(ed)))
    f[:nocc, nocc:] = 1.0 / (eu[:nocc, None] - ed[None, nocc:])
    f[nocc:, :nocc] = -1.0 / (eu[nocc:, None] - ed[None, :nocc])
    sw = hu - hd
    out = []
    for a in fe:
        v = np.zeros_like(sw)
        if rule == "exact":
            p = np.zeros_like(sw)
            p[a, a] = split[a, a]
            v = r.T @ p @ r
        else:
            v[a, a] = sw[a, a]
            if rule == "bond":
                for j in range(len(kind)):
                    if j != a:
                        w = 0.5 if kind[j] == "d" else 1.0
                        v[a, j] = w * sw[a, j]
                        v[j, a] = w * sw[j, a]
        out.append(v)
    ta = cu.T @ out[0] @ cd
    return np.array([-0.5 * np.sum(f * ta * (cu.T @ vb @ cd)) for vb in out])


def _ring_module(hu, hd, ncell, vertex, nocc_per_cell=3):
    """The same ring in Bloch form through exchange_sum: (X(R) of Fe1 to every Fe, signs)."""
    def bloch(h):
        k = np.arange(ncell) / ncell
        out = np.zeros((ncell, 4, 4), complex)
        for cell in range(ncell):
            rr = cell if cell <= ncell // 2 else cell - ncell
            out += np.exp(2j * np.pi * k * rr)[:, None, None] * h[0:4, 4 * cell:4 * cell + 4][None]
        return out
    kpoints = np.stack([np.arange(ncell) / ncell, np.zeros(ncell), np.zeros(ncell)], axis=1)
    hku, hkd = bloch(hu), bloch(hd)
    e = np.sort(np.concatenate([np.linalg.eigvalsh(hku).ravel(), np.linalg.eigvalsh(hkd).ravel()]))
    mu = 0.5 * (e[2 * nocc_per_cell * ncell - 1] + e[2 * nocc_per_cell * ncell])
    r = exchange_sum(hku, hkd, kpoints, (ncell, 1, 1), [[0], [2]], mu, 0.0, 0,
                     ligands=[[1], [3]], vertex=vertex)
    return real_space(r.x, r.qgrid, r.divisions).real, r


@pytest.mark.parametrize("eps", [-0.04, 0.04])
def test_the_toy_ring_of_the_decision(eps):
    """``exchange_sum`` on the ring in Bloch form gives the real-space sums of the ring, for
    the onsite and the bond vertex, bond by bond, with the two O made different so that the
    two first Fe-Fe bonds differ (``S(k+q)`` on the wrong side misses them by more than their
    size). The numbers of DECISION.md: ``J'_12(0)`` exact -17.390, onsite -22.113 and bond
    -17.927 (``eps = -0.04``); onsite -11.029 and bond -18.477 (``eps = +0.04``), in 1e-3."""
    ncell = 24
    hu, hd, r, split, kind, fe = _ring(ncell, eps)
    nocc = 3 * ncell
    reference = {rule: _ring_reference(hu, hd, r, split, kind, fe, rule, nocc)
                 for rule in ("exact", "onsite", "bond")}
    s = np.where((fe // 2) % 2 == 0, 1.0, -1.0)
    jp12 = {rule: float(np.sum((s[0] * s * x)[s != s[0]])) for rule, x in reference.items()}
    expected = {-0.04: (-17.390, -22.113, -17.927), 0.04: (-17.390, -11.029, -18.477)}[eps]
    for rule, value in zip(("exact", "onsite", "bond"), expected):
        assert jp12[rule] * 1e3 == pytest.approx(value, abs=2e-3)
    # the bond vertex is within 7.8 per cent of the exact value, the onsite one is not
    assert abs(jp12["bond"] / jp12["exact"] - 1) < 0.078
    assert abs(jp12["onsite"] / jp12["exact"] - 1) > 0.25
    for vertex in ("onsite", "bond"):
        xr, model = _ring_module(hu, hd, ncell, vertex)
        signs = model.signs
        # cell R holds Fe1 (orbital 0, site 0) and Fe2 (orbital 2, site 1); Fe index 2R, 2R+1
        for cell in range(ncell):
            assert xr[cell, 0, 0] == pytest.approx(reference[vertex][2 * cell], abs=1e-12) \
                or cell == 0
            assert xr[cell, 0, 1] == pytest.approx(reference[vertex][2 * cell + 1], abs=1e-12)
        assert tuple(signs) == (1.0, -1.0)

    # the two O different: the two first Fe-Fe bonds differ, and the placement is seen
    hu, hd, r, split, kind, fe = _ring(12, eps, shift=0.6)
    ref = _ring_reference(hu, hd, r, split, kind, fe, "bond", 36)
    xr, _ = _ring_module(hu, hd, 12, "bond")
    assert abs(ref[1] - ref[-1]) > 1e-4
    assert xr[0, 0, 1] == pytest.approx(ref[1], abs=1e-12)        # Fe2 of the home cell
    assert xr[11, 0, 1] == pytest.approx(ref[-1], abs=1e-12)      # Fe2 of the cell -1
    assert xr[1, 0, 0] == pytest.approx(ref[2], abs=1e-12)        # Fe1 of the cell +1


@pytest.mark.parametrize("vertex", ["onsite", "bond"])
def test_the_ligand_share_warns(vertex):
    """A model whose site-ligand elements carry a tenth of ``sum_j J s s`` or more warns and
    names the ligand share; the same model with those elements removed does not. The 0.1 is
    not measured: silicon and nickel have none, FeO has 1.8 under the bond vertex."""
    from defuqumat.workflows.exchange import _warn_ligand_share

    result, _, _ = _result(_REAL, _REAL_SLICES, 3.5, 0.15, 0, vertex=vertex)
    share = result.model.ligand_share
    bonds = result.torque_balance()["bonds"]
    assert np.abs(share / bonds).max() > 0.1
    with pytest.warns(UserWarning, match="ligand share"):
        _warn_ligand_share(result)
    lig = _REAL_SLICES[2]
    sites = np.concatenate(_REAL_SLICES[:2])
    quiet = [_REAL[0], {r: m.copy() for r, m in _REAL[1].items()}]
    for r, m in quiet[1].items():
        for i, j in ((sites, lig), (lig, sites)):
            m[np.ix_(i, j)] = _REAL[0][r][np.ix_(i, j)]
    calm, _, _ = _result(quiet, _REAL_SLICES, 3.5, 0.15, 0, vertex=vertex)
    assert np.abs(calm.model.ligand_share).max() < 1e-14
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_ligand_share(calm)


# ---------------------------------------------------------------------------------------
# where the library applies s_a s_b (the second read, finding 1)


@pytest.mark.parametrize("vertex", ["onsite", "bond"])
def test_the_result_object_carries_the_signs_of_an_antiparallel_pair(vertex):
    """``ExchangeResult.couplings`` against the supercell's Richardson value, on the
    equal-channel model whose two sites are antiparallel. The supercell reads the signs of
    the moments from its own density matrix, and here the library's ``exchange_result``
    applies ``s_a s_b``, not the test: without the factor ``J_01(0)`` reads +0.0247 for
    -0.0247 (onsite) and +0.2735 for -0.2735 (bond). ``J'_01(q)`` averaged over the mesh is
    ``J_01(R = 0)``, and :meth:`orbital_resolved` sums to ``couplings``."""
    from defuqumat.workflows.exchange import exchange_result

    pairs = [(0, 1, (0, 0, 0)), (0, 1, (1, 1, 0)), (0, 0, (1, 0, 0))]
    rows = _check(_AF_MODEL, _AF_CELLS, _AF_SLICES, 2.5, 0.2, 0, pairs, vertex=vertex)
    result = exchange_result(rows[0][4], (0, 1), np.array([[0.0, 0.0, 0.0], [0.3, 0.2, 0.45]]),
                             np.array([[1.0, 0.1, 0.0], [0.0, 1.3, 0.2], [0.1, 0.0, 1.7]]))
    assert rows[0][3] == -1.0 and rows[1][3] == -1.0      # antiparallel, from the supercell
    grid = [tuple(g) for g in result.grid]
    for (a, b, r), (_, richardson, _, _, _) in zip(pairs, rows):
        ir = grid.index(r)
        # measured: 2e-9 to 6e-9 (sign_pin.log of the review)
        assert abs(result.couplings[ir, a, b] - richardson) < 1e-7, (vertex, a, b, r)
        table = result.orbital_resolved(a, b, r)
        assert abs(table.sum() - result.couplings[ir, a, b]) < 1e-12
    assert abs(result.jq_mesh[:, 0, 1].mean().real - result.couplings[grid.index((0, 0, 0)), 0, 1]) \
        < 1e-12


# ---------------------------------------------------------------------------------------
# the contraction of the chi0 route (defuqumat/tddft/siteexchange.py, finding 3)


def test_the_chi0_contraction_is_the_pair_sum():
    """``exchange_from_response`` on an ``X_0`` built from random matrix elements by the
    formula of :mod:`defuqumat.tddft.spinchi0` at ``omega = 0``,
    ``X_0(G, G') = (2/Omega) N_k^-1 sum F conj(M_G) M_G'``, against the pair sum of the
    Wannier route written here: ``X_ab = -(1/2N_k) sum F T^a conj(T^b)`` with the vertex
    ``T^a = <n up|2 B_a|m dn> = 2 sum_G beta_a(G) M_G`` (``H_up - H_dn = 2 B``). Complex
    elements and a generic ``Omega``, so that the conjugation and the factor ``-Omega``
    are both seen: without the conjugation the result is the complex conjugate, which
    misses by the size of ``X``."""
    from types import SimpleNamespace

    from defuqumat.tddft.siteexchange import exchange_from_response

    rng = np.random.default_rng(42)
    nk, npairs, ng, ns, volume = 5, 40, 9, 3, 7.3
    m = rng.normal(size=(npairs, ng)) + 1j * rng.normal(size=(npairs, ng))
    f = -np.abs(rng.normal(size=npairs))
    beta = rng.normal(size=(ns, ng)) + 1j * rng.normal(size=(ns, ng))
    x0 = (2.0 / volume) / nk * np.einsum("p,pg,ph->gh", f, np.conj(m), m)
    chi = SimpleNamespace(x=np.stack([np.zeros_like(x0), x0]))
    t = 2.0 * np.einsum("ag,pg->ap", beta, m)
    pair_sum = -0.5 / nk * np.einsum("p,ap,bp->ab", f, t, np.conj(t))
    x = exchange_from_response(chi, beta, volume, index=1)
    assert np.abs(pair_sum.imag).max() > 0.1 * np.abs(pair_sum).max()
    assert np.abs(x - pair_sum).max() < 1e-12 * np.abs(pair_sum).max()
    plain = exchange_from_response(chi, beta, volume, index=1, conjugate=False)
    assert np.abs(plain - pair_sum).max() > 0.1 * np.abs(pair_sum).max()


def test_a_smearing_whose_count_reaches_the_electrons_twice_warns():
    """The second read, finding 8: two levels 0.3 Ry apart in each channel under
    Methfessel-Paxton at 0.1 Ry. The count overshoots to 2.044 and dips to 1.956 between
    them, so it reaches 2 electrons at three levels, and the bisection takes one: it warns.
    A Gaussian on the same levels has one level and is quiet."""
    import warnings

    from defuqumat.wannier.exchange import fermi_level_for_count

    energies = np.array([[[0.0, 0.3]], [[0.0, 0.3]]])
    with pytest.warns(UserWarning, match="at 3 levels"):
        fermi_level_for_count(energies, 2.0, 0.1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        level = fermi_level_for_count(energies, 2.0, 0.1, 0)
    assert level == pytest.approx(0.15, abs=1e-12)


def test_the_level_of_an_insulator_under_overshooting_smearings():
    """Findings 3 and 4 of the read of the fixes. An insulator, four bands in [0, 0.4] and
    four in [0.9, 1.3] Ry per channel on 64 points, eight electrons, width 0.02 Ry. Cold
    occupations reach the count at one level (flat in the gap, which the scan does not
    count) and are quiet. Methfessel-Paxton reaches it at three and warns, and the level is
    the one the SCF's search finds, in the gap with no negative occupation; a bisection on
    the Methfessel-Paxton count kept 0.8913, below the conduction edge with an occupation
    of -0.0355."""
    import warnings

    from defuqumat.wannier.exchange import fermi_level_for_count, occupations

    rng = np.random.default_rng(3)
    energies = np.sort(np.concatenate([rng.uniform(0.0, 0.4, size=(2, 64, 4)),
                                       rng.uniform(0.9, 1.3, size=(2, 64, 4))], axis=2), axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cold = fermi_level_for_count(energies, 8.0, 0.02, -1)
    with pytest.warns(UserWarning, match="at 3 levels"):
        mp = fermi_level_for_count(energies, 8.0, 0.02, 1)
    for level, ngauss in ((cold, -1), (mp, 1)):
        f = occupations(energies, level, 0.02, ngauss)
        assert energies[..., :4].max() < level < energies[..., 4:].min()
        assert f.min() > -1e-9 and abs(f.sum() / 64 - 8.0) < 1e-9
