"""The exchange of FeO by the force theorem (Stage 5), runs A and D of the design.

FeO of the guide in its a1g state (the ground state of ``notes/spin-orbital/stage1``), U =
4.3 eV, 4x4x4, the SCF under the seed's group, the Wannier recipe of Stage 4 (Fe s and d, O p,
the sites as given, ``guiding_centres=True``, projection only, frozen to E_F + 2 eV). The
numbers are those of ``notes/spin-orbital/stage5/runs/exchange_b_af_k4_recipe.json``
(``run_exchange_feo.py b af --supercell --identity``, D22, one core, 255 s) for the onsite
vertex, and of ``runs/bond_b_af_recipe.json`` (``run_bond.py b af --supercell``) for the bond
vertex, the default; both are recorded in ``notes/spin-orbital/stage5/RECORD.md``. On FeO
both warn about the ligand share.

Slow: one SCF, two Wannier runs and a band solve at 12 points through the facade, twice (one
per vertex), two more Wannier runs, and the diagonalisations of the 2304-state supercell for
two bonds and two vertices. The one-bond form took about 8 minutes on one D22 core and 1.5 GB;
the second bond doubles the supercell part, so about 11 minutes is an estimate, not a
measurement.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.units import RY_TO_EV

pytestmark = [pytest.mark.slow, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
STAGE1 = ROOT / "notes" / "spin-orbital" / "stage1"
PROJECTIONS = ["Fe1:s;d", "Fe2:s;d", "O:p"]
ENGINE = dict(num_iter=0, dis_num_iter=0, guiding_centres=True)
MEV = RY_TO_EV * 1e3


@pytest.fixture(scope="module")
def feo_a1g():
    sys.path.insert(0, str(STAGE1))
    from feo_common import feo, load_orbitals, seed_ns

    base = feo(kmesh=(4, 4, 4), nosym=False)
    seed = seed_ns(base, load_orbitals()["a1g"])
    calc = base.with_seed_group(seed, 1e-6)
    result = calc.get_scf(starting_ns=seed, max_iterations=100)
    assert result.converged
    ef = float(result.fermi_energy) * RY_TO_EV
    options = dict(num_bands=24, dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                   engine_options=ENGINE)
    return calc, result, options


@pytest.fixture(scope="module")
def exchange(feo_a1g):
    calc, _, options = feo_a1g
    with pytest.warns(UserWarning, match="ligand share"):
        return calc.get_exchange(18, PROJECTIONS, band_check_points=12, vertex="onsite",
                                 **options)


@pytest.fixture(scope="module")
def bond(feo_a1g):
    calc, _, options = feo_a1g
    with pytest.warns(UserWarning, match="ligand share"):
        return calc.get_exchange(18, PROJECTIONS, band_check_points=12, **options)


def test_the_bond_vertex(bond):
    """The default vertex: J'_12(0) = -86.04 meV, |X_12(0,0,1/4)| = 15.43 meV (outside the
    6.3 to 13.3 of the chi0 route, the failed check of RECORD.md "The vertex"), J2 = -15.447,
    the first shell +1.035 on one sublattice and +1.407 across, and one block 89.117 = the
    bonds 84.137 + the remainder 4.980 meV."""
    r = bond
    assert r.vertex == "bond"
    assert r.jq_mesh[0, 0, 1].real * MEV == pytest.approx(-86.04, abs=0.1)
    iq = [tuple(np.round(q, 6)) for q in r.qpoints].index((0.0, 0.0, 0.25))
    assert abs(r.jq_mesh[iq, 0, 1]) * MEV == pytest.approx(15.43, abs=0.05)
    first, second = r.shells()[0], r.shells()[1]
    assert second[1] * MEV == pytest.approx(-15.447, abs=0.05)
    same = [row[5] * MEV for row in first[3] if row[0] == row[1]]
    across = [row[5] * MEV for row in first[3] if row[0] != row[1]]
    assert np.allclose(same, 1.035, atol=0.02) and np.allclose(across, 1.407, atol=0.02)
    balance = r.torque_balance()
    assert np.allclose(balance["one_block"] * MEV, 89.117, atol=0.05)
    assert np.allclose(balance["remainder"] * MEV, 4.980, atol=0.05)
    assert np.abs(balance["one_block"] - balance["bonds"] - balance["remainder"]).max() \
        < 1e-8 * np.abs(balance["one_block"]).max()
    assert np.allclose(r.model.ligand_share * MEV, -151.0, atol=0.2)


def test_the_basis_is_accepted_with_the_measured_numbers(exchange):
    """eta_2 0.0135 eV, the occupied states to 8.5e-15 Ry, d_S 0.0049, n_off 0.062, the
    closure 1.0136 on the sites and -0.0136 between atoms, the O block zero by symmetry."""
    r = exchange
    assert max(r.band_distance) < 0.02
    assert r.occupied_mismatch < 1e-10
    assert np.all(r.overlap_distance < 0.01)
    assert r.offsite_splitting["total"] < 0.1
    assert r.offsite_splitting["ligands"] < 1e-5
    assert np.abs(r.closure.sum(axis=1) - 1.0).max() < 1e-8
    assert np.allclose(r.closure[:, 0], 1.0136, atol=0.002)
    assert tuple(r.sites) == (2, 3) and tuple(r.signs) == (1.0, -1.0)
    assert r.imaginary < 1e-9 * np.abs(r.couplings).max()


def test_the_shells_of_the_a1g_state(exchange):
    """J2 = -17.981 meV on all six bonds; the first shell +0.306 meV on the same sublattice
    and -0.549 meV across; Luttinger-Tisza at the reference, exact."""
    shells = exchange.shells()
    first, second = shells[0], shells[1]
    assert second[0] * 0.529177210903 == pytest.approx(4.334, abs=1e-3)
    assert second[1] * MEV == pytest.approx(-17.981, abs=0.05)
    assert second[2] * MEV < 1e-6
    same = [row[5] * MEV for row in first[3] if row[0] == row[1]]
    across = [row[5] * MEV for row in first[3] if row[0] != row[1]]
    assert len(same) == 6 and len(across) == 6
    assert np.allclose(same, 0.306, atol=0.02)
    assert np.allclose(across, -0.549, atol=0.02)
    lt = exchange.luttinger_tisza()
    assert lt.is_exact and np.allclose(lt.q, 0.0)
    assert lt.value == pytest.approx(lt.reference, rel=1e-8)


def test_the_supercell_of_the_real_hoppings(feo_a1g, exchange, bond):
    """The mixed second difference of the Born-von Karman supercell built from the two
    channels' hoppings, the moment signs read from the supercell, on the second-shell bond
    ``J_23(2,0,0)``: Richardson -17.98061 against the module's -17.98060 meV for the onsite
    turn, and -15.446990 against -15.446989 for the bond turn (each Fe turns its onsite
    block, its Fe-O elements whole and its Fe-Fe elements half); and on the first-shell bond
    ``J_22(3,0,1)`` of one sublattice. The bound is that of check 5 of DECISION.md, 1e-4 meV.
    Measured at the same angles (0.04, 0.02): the bond turn 1.0e-6 meV on the second shell
    and 4.7e-6 meV on the first (RECORD.md, check 5), the onsite turn about 1e-5 meV on the
    second shell (-17.98061 against -17.98060). The onsite turn on the first-shell bond was
    never measured, so its pass under 1e-4 meV is not known in advance. The functions of an atom are read in the
    cell ``R - t_m`` of ``function_cells``, as in the unit file, so that the check holds for
    sites given in another cell (zero on this recipe)."""
    from defuqumat.scf.occupations import w1gauss, wgauss

    calc, _, options = feo_a1g
    up, down = (calc.get_wannier(18, PROJECTIONS, spin=s, **options) for s in (0, 1))
    nk, nw = len(up.kpoints), 18
    div = np.asarray(up.divisions)
    grid = np.rint(up.kpoints * div).astype(int) % div
    index = {tuple(g): i for i, g in enumerate(grid)}
    n = nk * nw
    hsc = np.zeros((2, n, n), dtype=complex)
    for s, w in enumerate((up, down)):
        for rv, deg, m in zip(w.rvectors, w.degeneracy, w.hoppings):
            for i1, g1 in enumerate(grid):
                i2 = index[tuple((g1 + rv) % div)]
                hsc[s, i1 * nw:(i1 + 1) * nw, i2 * nw:(i2 + 1) * nw] += m / deg
    atoms = np.asarray(up.function_atoms)
    cells = np.asarray(up.function_cells)
    sigma, count = exchange.degauss, exchange.nelec * nk

    def level(e):
        lo, hi = e.min() - 30 * sigma, e.max() + 30 * sigma
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if np.asarray(wgauss((mid - e) / sigma, 0)).sum() > count else (mid, hi)
        return 0.5 * (lo + hi)

    def energy(e):
        mu = level(e)
        x = (mu - e) / sigma
        return float(np.sum(np.asarray(wgauss(x, 0)) * e) + sigma * np.sum(np.asarray(w1gauss(x, 0))))

    def site(atom, cell):
        """The atom in the cell ``R``: function ``m`` of it in the cell ``R - t_m``."""
        return np.array([index[tuple((np.asarray(cell) - cells[m]) % div)] * nw + m
                         for m in np.flatnonzero(atoms == atom)])

    weight = np.where(np.tile(np.isin(atoms, (2, 3)), nk), 0.5, 1.0)
    bmat = 0.5 * (hsc[0] - hsc[1])

    def turned(sites, angles, vertex):
        full = np.zeros((2 * n, 2 * n), dtype=complex)
        full[:n, :n], full[n:, n:] = hsc[0], hsc[1]
        for idx, t in zip(sites, angles):
            v = np.zeros_like(bmat)
            if vertex == "onsite":
                v[np.ix_(idx, idx)] = bmat[np.ix_(idx, idx)]
            else:
                v[idx, :] += bmat[idx, :] * weight[None, :]
                v[:, idx] += weight[:, None] * bmat[:, idx]
            full[:n, :n] += (np.cos(t) - 1.0) * v
            full[n:, n:] -= (np.cos(t) - 1.0) * v
            full[:n, n:] += np.sin(t) * v
            full[n:, :n] += np.sin(t) * v
        return full

    eu, cu = np.linalg.eigh(hsc[0])
    ed, cd = np.linalg.eigh(hsc[1])
    mu = level(np.concatenate([eu, ed]))
    fu, fd = np.asarray(wgauss((mu - eu) / sigma, 0)), np.asarray(wgauss((mu - ed) / sigma, 0))

    def sign(idx):
        return np.sign((np.einsum("in,n,in->", cu[idx].conj(), fu, cu[idx])
                        - np.einsum("in,n,in->", cd[idx].conj(), fd, cd[idx])).real)

    # Fe1 to Fe2 across O, the second shell; Fe1 to Fe1, the first shell of one sublattice
    for a, b, cell, signs in ((2, 3, (2, 0, 0), (1.0, -1.0)), (2, 2, (3, 0, 1), (1.0, 1.0))):
        s1, s2 = sign(site(a, (0, 0, 0))), sign(site(b, cell))
        assert (s1, s2) == signs
        for vertex, result in (("onsite", exchange), ("bond", bond)):
            values = []
            for theta in (0.04, 0.02):
                e = {(p, q): energy(np.linalg.eigvalsh(
                    turned([site(a, (0, 0, 0)), site(b, cell)], [p * theta, q * theta], vertex)))
                    for p in (1, -1) for q in (1, -1)}
                values.append(-s1 * s2 * (e[1, 1] - e[1, -1] - e[-1, 1] + e[-1, -1])
                              / (4 * theta ** 2))
            richardson = (4 * values[1] - values[0]) / 3
            ir = [tuple(g) for g in result.grid].index(cell)
            module = result.couplings[ir, result.sites.index(a), result.sites.index(b)]
            assert abs(richardson - module) * MEV < 1e-4, (vertex, a, b, cell)
