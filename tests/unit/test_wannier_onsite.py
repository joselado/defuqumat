"""The onsite block of a Wannier model, its rotation to local axes, ``_hr.dat``, and a
collinear magnet with a Hubbard U (Stage 4 of ``plans/spin-orbital-model.md``).

The numbers of each check are in ``notes/spin-orbital/stage4/RECORD.md``.
"""

from pathlib import Path

import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.units import RY_TO_EV
from defuqumat.wannier import files
from defuqumat.wannier.onsite import OnsiteBlock, angular_expansion
from defuqumat.wannier.projections import ParsedProjection

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parents[1] / "data" / "wannier"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


# --- the rotation, against a quadrature of explicit polynomials -------------------------

def _w90_polynomials(v: np.ndarray) -> dict:
    """Wannier90's real angular functions (user guide Table 3.1) at unit vectors ``v``,
    written out here as polynomials, independent of ``trial.py`` and of the harmonics."""
    x, y, z = v.T
    fpi = 4.0 * np.pi
    s = np.full_like(x, 1.0 / np.sqrt(fpi))
    p = np.sqrt(3.0 / fpi)
    out = {(0, 1): s, (1, 1): p * z, (1, 2): p * x, (1, 3): p * y,
           (2, 1): np.sqrt(5.0 / (4 * fpi)) * (3 * z * z - 1),
           (2, 2): np.sqrt(15.0 / fpi) * x * z, (2, 3): np.sqrt(15.0 / fpi) * y * z,
           (2, 4): np.sqrt(15.0 / (4 * fpi)) * (x * x - y * y),
           (2, 5): np.sqrt(15.0 / fpi) * x * y}
    signs = {1: (1, 1, 1), 2: (1, -1, -1), 3: (-1, 1, -1), 4: (-1, -1, 1)}
    for mr, (a, b, c) in signs.items():
        out[(-3, mr)] = 0.5 * (out[(0, 1)] + a * out[(1, 2)] + b * out[(1, 3)]
                               + c * out[(1, 1)])
    return out


def _sphere():
    """Gauss-Legendre in cos(theta) times a uniform phi: exact for the products here."""
    t, wt = np.polynomial.legendre.leggauss(16)
    phi = np.arange(32) * 2 * np.pi / 32
    ct, ph = np.meshgrid(t, phi, indexing="ij")
    st = np.sqrt(1 - ct ** 2)
    v = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    w = (wt[:, None] * np.full(32, 2 * np.pi / 32)[None, :]).reshape(-1)
    return v, w


def _frame(z, x):
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x, float) / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def _euler(a, b, c):
    def rz(t):
        return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])

    def ry(t):
        return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return rz(a) @ ry(b) @ rz(c)


def _projection(l, mr, z=(0, 0, 1), x=(1, 0, 0)):
    return ParsedProjection(site_frac=np.zeros(3), l=l, m=mr, z_axis=np.asarray(z, float),
                            x_axis=np.asarray(x, float), radial=1, zona=1.0)


def _block(trial, matrix):
    return OnsiteBlock(atom=0, symbol="X", spin=None, indices=tuple(range(len(trial))),
                       labels=tuple(str(i) for i in range(len(trial))), matrix=matrix,
                       angular=angular_expansion(trial),
                       radial=tuple((1.0, 1) for _ in trial))


def _expected(trial, shells, frame, matrix):
    """``M H M^T`` with ``M[j, n] = int B_j(r) A_n(r)``, ``B_j(r) = Y_j(F r)``,
    ``A_n(r) = Y_n(T_n r)``, by quadrature."""
    v, w = _sphere()
    a = np.array([_w90_polynomials(v @ _frame(p.z_axis, p.x_axis).T)[(p.l, p.m)] for p in trial])
    turned = _w90_polynomials(v @ np.asarray(frame).T)
    b = np.array([turned[(l, mr)] for l in shells for mr in range(1, 2 * l + 2)])
    m = (b * w) @ a.T
    return m @ matrix @ m.T


@pytest.fixture
def hermitian():
    rng = np.random.default_rng(3)

    def make(n):
        h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        return h + h.conj().T
    return make


@pytest.mark.parametrize("axes", [((0, 0, 1), (1, 0, 0)), ((1, 1, 1), (1, -1, 0))])
def test_a_d_shell_turned_is_the_quadrature(hermitian, axes):
    """A generic rotation (not about z, not a multiple of 90 degrees), on d functions in
    the cartesian frame and in a trigonal one: a transpose of ``D`` or a sign of the
    code's ``m = 1`` pair would show at order one."""
    trial = [_projection(2, mr, *axes) for mr in range(1, 6)]
    h = hermitian(5)
    frame = _euler(0.3, 1.1, -0.7)
    got = _block(trial, h).rotated(frame)
    assert got.labels == ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
    assert np.abs(got.matrix - _expected(trial, [2], frame, h)).max() < 1e-12
    # the transposed rotation is a different block, so the check above can fail
    assert np.abs(got.matrix - _expected(trial, [2], frame.T, h)).max() > 0.1


def test_sp3_hybrids_turned_are_the_quadrature(hermitian):
    """Hybrids span s and p, and the result is on (s, pz, px, py) in the local axes."""
    trial = [_projection(-3, mr) for mr in range(1, 5)]
    h = hermitian(4)
    frame = _euler(-1.2, 0.4, 2.0)
    got = _block(trial, h).rotated(frame)
    assert got.labels == ("s", "pz", "px", "py")
    assert np.abs(got.matrix - _expected(trial, [0, 1], frame, h)).max() < 1e-12


def test_the_identity_frame_gives_the_block_back(hermitian):
    trial = [_projection(2, mr) for mr in range(1, 6)]
    h = hermitian(5)
    assert np.abs(_block(trial, h).rotated(np.eye(3)).matrix - h).max() < 1e-13


def test_a_part_of_a_shell_and_a_left_handed_frame_are_refused(hermitian):
    t2g = [_projection(2, mr) for mr in (2, 3, 5)]
    with pytest.raises(ValueError, match="whole shells"):
        _block(t2g, hermitian(3)).rotated(_euler(0.3, 1.1, -0.7))
    d = _block([_projection(2, mr) for mr in range(1, 6)], hermitian(5))
    with pytest.raises(ValueError, match="left-handed"):
        d.rotated(np.diag([1.0, 1.0, -1.0]))


# --- _hr.dat ------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def silicon_hr():
    """The engine on ``pw2wannier90.x``'s silicon matrices (``test_wannier.py``)."""
    from defuqumat.wannier.engine import EngineOptions, absolute_u_opt
    from defuqumat.units import BOHR_TO_ANGSTROM
    from defuqumat.wannier.engine import kmesh_get, run_engine
    from defuqumat.wannier.interpolation import wannier_hamiltonian

    text = (DATA / "si" / "si.win").read_text().lower()
    rows = [line for line in text.split("begin unit_cell_cart")[1].split("end unit_cell_cart")[0]
            .split("\n") if line.strip() and line.strip() != "bohr"]
    at = np.array([[float(x) for x in line.split()] for line in rows])
    lines = text.split("begin kpoints")[1].split("end kpoints")[0].split("\n")
    kpt = np.array([[float(x) for x in line.split()[:3]] for line in lines if line.strip()])
    kmesh = kmesh_get(kpt.T, 2.0 * np.pi * np.linalg.inv(at * BOHR_TO_ANGSTROM).T)
    mmn = files.read_mmn(DATA / "si" / "si.mmn.gz", 12, 64, kmesh.nnlist, kmesh.nncell)
    amn = files.read_amn(DATA / "si" / "si.amn.gz", 12, 64, 8)
    r = run_engine(mmn, amn, files.read_eig(DATA / "si" / "si.eig", 12, 64), kmesh, 8,
                   EngineOptions(dis_win_max=17.0, dis_froz_max=6.4, num_iter=200, conv_window=3))
    eig = files.read_eig(DATA / "si" / "si.eig", 12, 64)
    v = np.einsum("bwk,wnk->kbn", absolute_u_opt(r), r.u_matrix)
    return wannier_hamiltonian(v, eig.T, kpt, (4, 4, 4), at)


def test_hr_is_wannier90s_file(silicon_hr, tmp_path):
    """``wannier90.x`` 3.1.0 with ``write_hr = true`` on the same matrices
    (``tests/data/wannier/si/si_hr.dat.gz``). The R-vectors, the degeneracy line and
    the index columns are identical line by line. The values agree to 7.0e-6 eV
    (measured), the distance between the two minimisations (spreads 1.3e-7 A^2 apart),
    above the printed 1e-6; the bound is 3e-5. The most asymmetric element,
    ``H_28(-1, 1, 0) = -2.224 eV`` against ``H_82 = 0.096 eV``, pins the index order."""
    irvec, ndegen, hr = silicon_hr
    path = tmp_path / "si_hr.dat"
    files.write_hr(path, irvec, ndegen, hr)
    ours = path.read_text().splitlines()
    import gzip
    theirs = gzip.open(DATA / "si" / "si_hr.dat.gz", "rt").read().splitlines()
    assert len(ours) == len(theirs)
    assert [x.split() for x in ours[1:10]] == [x.split() for x in theirs[1:10]]
    assert all(x.split()[:5] == y.split()[:5] for x, y in zip(ours[10:], theirs[10:]))
    ia, na, ha = files.read_hr(path)
    ib, nb, hb = files.read_hr(DATA / "si" / "si_hr.dat.gz")
    assert (ia == ib).all() and (na == nb).all()
    assert np.abs(ha - hb).max() < 3e-5
    r = np.flatnonzero((ib == [-1, 1, 0]).all(axis=1))[0]
    assert abs(hb[r, 1, 7] - (-2.224463)) < 1e-6 and abs(ha[r, 1, 7] - hb[r, 1, 7]) < 3e-5
    assert np.abs(ha - np.swapaxes(hb, 1, 2)).max() > 1.0


def test_hr_reads_back_to_its_printed_precision(silicon_hr, tmp_path):
    irvec, ndegen, hr = silicon_hr
    files.write_hr(tmp_path / "x_hr.dat", irvec, ndegen, hr)
    i, n, h = files.read_hr(tmp_path / "x_hr.dat")
    assert (i == irvec).all() and (n == ndegen).all()
    # F12.6: half the last digit, on the real and the imaginary part each
    assert np.abs(h.real - hr.real).max() <= 5.0e-7 + 1e-12
    assert np.abs(h.imag - hr.imag).max() <= 5.0e-7 + 1e-12


# --- a collinear magnet with a U ------------------------------------------------------

@pytest.fixture(scope="module")
def magnet():
    """Silicon held at a moment of 0.4 by ``tot_magnetization``, a U of 2 eV on 3p,
    ``nosym``: the two channels differ by the exchange and by the Hubbard potential."""
    from defuqumat import Calculator

    calc = Calculator.from_keywords(
        lattice="fcc", a=5.398, pseudos={"Si": "Si.pz-vbc.UPF"},
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))], pseudo_dir=PSEUDO,
        ecut=163.3, kmesh=(3, 3, 3), spin="collinear", smearing=0.1, nbands=12,
        announce=False, hubbard={"U": {"Si-3p": 2.0}},
        qe={"system": {"nosym": True, "starting_magnetization(1)": 0.5,
                       "tot_magnetization": 0.4}})
    result = calc.get_scf(conv_thr=1e-10)
    assert result.converged
    return calc, result


def _scf_eigenvalues_on(w, calc, result, spin):
    """The SCF eigenvalues of ``spin`` at the Wannier mesh points, matched by coordinates."""
    system = calc.system
    b = np.asarray(system.cell.k_to_cartesian(np.eye(3)))
    frac = np.asarray(system.kpoints.coords) @ np.linalg.inv(b)
    e = np.asarray(result.eigenvalues_by_spin)[spin]
    rows = []
    for f in w.kpoints:
        d = frac - f
        rows.append(int(np.flatnonzero(np.abs(d - np.rint(d)).max(axis=1) < 1e-6)[0]))
    return e[rows]


def _polar(a: np.ndarray) -> np.ndarray:
    """The unitary polar factor ``A (A^H A)^(-1/2)`` by Newton's iteration
    ``X <- (X + X^-H)/2``: stable at the condition numbers met here (``A`` has a singular
    value of 7.8e-6 at a band crossing), where forming ``A^H A`` loses eps times its square,
    and not the SVD the engine uses."""
    x = np.array(a, dtype=complex)
    for _ in range(100):
        new = 0.5 * (x + np.linalg.inv(x).conj().T)
        if np.abs(new - x).max() < 1e-15:
            return new
        x = new
    raise RuntimeError("the polar iteration did not converge")


def test_a_magnet_with_a_u_per_channel(magnet, tmp_path):
    """``get_wannier`` at ``nspin = 2`` with a U, both channels.

    * The states of the Wannier step are the SCF's, channel by channel, to 3.1e-6 Ry
      (measured; bound 2e-5 Ry, the SCF's own diagonalisation threshold at the end), while
      the two channels differ by 0.25 eV: the occupation matrix of the run reaches the
      fixed-density solve. Given a zero ``ns`` instead, the same check reads 0.28 Ry
      (measured once, ``notes/spin-orbital/stage4/RECORD.md``).
    * The onsite block of a projection-only isolated set (``num_bands = num_wann``,
      ``num_iter = 0``) equals the Loewdin projection built here from ``A`` and the
      eigenvalues, ``(1/N_k) sum_k O^H diag(e) O``, ``O = A (A^H A)^(-1/2)`` (by
      :func:`_polar`), to 1e-12 Ry.
    * The band distance ``eta_2`` off the mesh against a fixed-density solve of the same
      channel, on the four valence bands (an isolated set) with bond-centred s functions:
      0.191 and 0.190 eV measured (bound 0.25). That is the Fourier cut of the 3x3x3 mesh,
      not a defect: on the mesh the interpolation is exact to 8e-14 eV, and the same cell at
      4x4x4 gives 0.077 eV (50 s, too slow here). Against the *other* channel's bands the
      distance must be larger (bound 0.3 eV), since the exchange and the U split the two
      channels by 0.34 eV at the bottom of the valence band: a set built on the wrong
      channel's states fails there.
    """
    from defuqumat.system.kpoints import KPoints
    from defuqumat.wannier.interpolation import band_distance

    calc, result = magnet
    blocks = []
    for spin in (0, 1):
        w = calc.get_wannier(8, ["Si:sp3"], spin=spin, num_bands=8,
                             engine_options=dict(num_iter=0))
        assert w.function_atoms == (0, 0, 0, 0, 1, 1, 1, 1)
        assert np.abs(w.eigenvalues - _scf_eigenvalues_on(w, calc, result, spin)[:, :8]).max() < 2e-5
        amn = np.transpose(w.amn, (2, 0, 1))
        h0 = 0
        for a, e in zip(amn, w.eigenvalues):
            o = _polar(a)
            h0 = h0 + o.conj().T @ np.diag(e) @ o
        h0 = h0 / len(amn)
        for atom in (0, 1):
            block = w.onsite(atom)
            assert block.spin == spin and block.labels == ("sp3-1", "sp3-2", "sp3-3", "sp3-4")
            idx = list(block.indices)
            assert np.abs(block.matrix - h0[np.ix_(idx, idx)]).max() < 1e-12
        blocks.append(w.onsite(0).matrix_ev)
    assert np.abs(blocks[0] - blocks[1]).max() > 0.1
    # the method writes the channel's H(R) in eV
    w.write_hr(tmp_path / "magnet_hr.dat")
    irvec, ndegen, hr = files.read_hr(tmp_path / "magnet_hr.dat")
    assert (irvec == w.rvectors).all() and (ndegen == w.degeneracy).all()
    assert np.abs(hr.real - (w.hoppings * RY_TO_EV).real).max() <= 5.0e-7 + 1e-12

    ef = float(result.fermi_energy) * RY_TO_EV
    rng = np.random.default_rng(5)
    points = rng.random((6, 3))
    bands = calc.get_bands(KPoints.from_crystal(points, np.full(6, 1 / 6), calc.system.cell,
                                                precision=calc.system.kpoints.precision),
                           nbnd=12, conv_thr=1e-10)
    direct = np.asarray(bands.eigenvalues_by_spin) * RY_TO_EV
    for spin in (0, 1):
        w = calc.get_wannier(4, BONDS, spin=spin, engine_options=dict(num_iter=50))
        interpolated = w.bands_ev(points)
        eta, _ = band_distance(direct[spin][:, :4], interpolated, ef, nu=2.0)
        cross, _ = band_distance(direct[1 - spin][:, :4], interpolated, ef, nu=2.0)
        assert eta < ETA_BOUND, (spin, eta)
        assert cross > CROSS_BOUND, (spin, cross)


#: The four bond centres of the cell, in crystal coordinates.
BONDS = ["f=0.125,0.125,0.125:s", "f=0.125,0.125,-0.375:s", "f=0.125,-0.375,0.125:s",
         "f=-0.375,0.125,0.125:s"]
#: Set from the measured eta_2 (0.191, 0.190 eV) and the channel splitting; see the docstring.
ETA_BOUND = 0.25
CROSS_BOUND = 0.3


def test_a_site_given_in_another_cell_is_its_atom(magnet):
    """The second atom's functions given at ``f=-0.75,0.25,0.25`` (its image one cell
    away) belong to atom 1 with the cell (-1, 0, 0), and give the same block as
    ``Si:sp3`` (1.0e-12 eV measured). An atom with no function is refused by name. With
    the s of atom 0 at the origin and its p one cell away, the block is the one of
    ``s;p`` together, through ``H(R = t_m - t_n)`` for the s-p elements."""
    calc, _ = magnet
    moved = calc.get_wannier(8, ["f=0,0,0:sp3", "f=-0.75,0.25,0.25:sp3"], spin=0, num_bands=8,
                             engine_options=dict(num_iter=0))
    assert moved.function_atoms == (0, 0, 0, 0, 1, 1, 1, 1)
    assert moved.function_cells[4:].tolist() == [[-1, 0, 0]] * 4
    plain = calc.get_wannier(8, ["Si:sp3"], spin=0, num_bands=8, engine_options=dict(num_iter=0))
    assert np.abs(moved.onsite(1).matrix_ev - plain.onsite(1).matrix_ev).max() < 1e-9
    with pytest.raises(ValueError, match="no Wannier function has its trial orbital on atom 5"):
        moved.onsite(5)
    # two functions of one atom in different cells: the s at the origin, the p one cell
    # away, so the s-p elements are H(R = t_s - t_p) = H(-a1)
    split = calc.get_wannier(8, ["f=0,0,0:s", "f=1,0,0:p", "f=0.25,0.25,0.25:sp3"], spin=0,
                             num_bands=8, engine_options=dict(num_iter=0))
    together = calc.get_wannier(8, ["f=0,0,0:s;p", "f=0.25,0.25,0.25:sp3"], spin=0,
                                num_bands=8, engine_options=dict(num_iter=0))
    assert split.function_cells[:4].tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
    assert np.abs(split.onsite(0).matrix_ev - together.onsite(0).matrix_ev).max() < 1e-9
