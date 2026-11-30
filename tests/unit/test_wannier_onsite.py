"""The onsite block of a Wannier model, its rotation to local axes, ``_hr.dat``, and a
collinear magnet with a Hubbard U (Stage 4 of ``plans/spin-orbital-model.md``).

The numbers of each check are in ``notes/spin-orbital/stage4/RECORD.md``.
"""

import dataclasses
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


def test_the_shells_keep_their_order_in_the_input(hermitian):
    """``d`` listed before ``s`` (two lines, ``"X:d"`` then ``"X:s"``): the identity frame
    gives the block back in that order, and the labels follow the rows. Before the review
    the rows were sorted by ``l`` and the block moved by 5.2 under the same labels."""
    trial = [_projection(2, mr) for mr in range(1, 6)] + [_projection(0, 1)]
    h = hermitian(6)
    got = _block(trial, h).rotated(np.eye(3))
    assert got.labels == ("dz2", "dxz", "dyz", "dx2-y2", "dxy", "s")
    assert np.abs(got.matrix - h).max() < 1e-13
    assert got.indices == tuple(range(6))


def _code_d_polynomials(v):
    """The code's d harmonics as polynomials, (z2, -xz, -yz, x2-y2, xy) with the two minus
    signs written here (``notes/spin-orbital/stage1/CONVENTIONS.md``)."""
    x, y, z = v.T
    fpi = 4.0 * np.pi
    return np.array([np.sqrt(5.0 / (4 * fpi)) * (3 * z * z - 1), -np.sqrt(15.0 / fpi) * x * z,
                     -np.sqrt(15.0 / fpi) * y * z, np.sqrt(15.0 / (4 * fpi)) * (x * x - y * y),
                     np.sqrt(15.0 / fpi) * x * y])


def test_angular_puts_a_trigonal_block_on_the_code_harmonics(hermitian):
    """On d functions in a trigonal frame (z along [111]) ``angular`` is not diagonal, so
    the side of the formula shows: ``c.T @ h @ c`` equals the block on the code's harmonics
    built by quadrature, and ``c @ h @ c.T`` does not (by more than 0.1). The block on the
    code's harmonics is the same before and after ``rotated``, which reads ``angular`` of a
    rotated block."""
    trial = [_projection(2, mr, (1, 1, 1), (1, -1, 0)) for mr in range(1, 6)]
    h = hermitian(5)
    block = _block(trial, h)
    v, w = _sphere()
    a = np.array([_w90_polynomials(v @ _frame((1, 1, 1), (1, -1, 0)).T)[(2, mr)]
                  for mr in range(1, 6)])
    q = (a * w) @ _code_d_polynomials(v).T                 # q[n, mu] = int A_n Y_mu
    expected = q.T @ h @ q
    c = block.angular[:, 4:9]
    assert np.abs(c.T @ h @ c - expected).max() < 1e-12
    assert np.abs(c @ h @ c.T - expected).max() > 0.1
    turned = block.rotated(_euler(0.3, 1.1, -0.7))
    ct = turned.angular[:, 4:9]
    assert np.abs(ct.T @ turned.matrix @ ct - expected).max() < 1e-12


def test_a_part_of_a_shell_and_a_left_handed_frame_are_refused(hermitian):
    t2g = [_projection(2, mr) for mr in (2, 3, 5)]
    with pytest.raises(ValueError, match="whole shells"):
        _block(t2g, hermitian(3)).rotated(_euler(0.3, 1.1, -0.7))
    d = _block([_projection(2, mr) for mr in range(1, 6)], hermitian(5))
    with pytest.raises(ValueError, match="left-handed"):
        d.rotated(np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError, match="not orthonormal"):
        d.rotated(np.diag([1.0, 1.0, 1.1]))
    with pytest.raises(ValueError, match="3 x 3"):
        d.rotated(np.eye(3)[:2])


def test_five_d_functions_that_are_not_a_shell_are_refused(hermitian):
    """Five d functions with ``dz2`` taken twice (along z and along x): the right count
    for a shell, but not its span (``|M M^T - 1| = 0.30``)."""
    trial = [_projection(2, mr) for mr in range(1, 5)] + [_projection(2, 1, (1, 0, 0), (0, 1, 0))]
    with pytest.raises(ValueError, match="not a whole shell"):
        _block(trial, hermitian(5)).rotated(np.eye(3))


def test_a_spinor_block_is_not_turned(hermitian):
    import dataclasses
    d = _block([_projection(2, mr) for mr in range(1, 6)], hermitian(5))
    with pytest.raises(NotImplementedError, match="spinor onsite block"):
        dataclasses.replace(d, spinors=True).rotated(np.eye(3))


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


def test_wannier90s_hr_file_written_back_is_the_same_text(tmp_path):
    """Wannier90's own file read by ``read_hr`` and written by ``write_hr`` is the same
    text from the second line on, all 5962 lines: the column widths are pinned too."""
    import gzip
    irvec, ndegen, hr = files.read_hr(DATA / "si" / "si_hr.dat.gz")
    files.write_hr(tmp_path / "back_hr.dat", irvec, ndegen, hr)
    theirs = gzip.open(DATA / "si" / "si_hr.dat.gz", "rt").read().splitlines()
    assert (tmp_path / "back_hr.dat").read_text().splitlines()[1:] == theirs[1:]


def test_a_value_that_does_not_fit_f12_6_is_refused(tmp_path):
    with pytest.raises(ValueError, match="F12.6"):
        files.write_hr(tmp_path / "x_hr.dat", np.zeros((1, 3)), np.ones(1),
                       np.full((1, 1, 1), -12345.678901 + 0j))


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
    ``X <- (X + X^-H)/2``: stable at the condition numbers met here, where forming
    ``A^H A`` loses eps times its square, and not the SVD the engine uses. ``A`` of the
    eight lowest bands has a singular value of 7.8e-6 at k = (0, 2/3, 1/3), and one below
    1e-3 at 12 of the 27 points: there the eight bands taken by index do not carry one
    combination of the hybrids (bands 8 and 9 are 0.33 eV apart at that point, so it is not
    a crossing at a mesh point). Measured by the second read,
    ``notes/spin-orbital/stage4/REVIEW.md``, finding 7."""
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
      :func:`_polar`): 1.1e-13 and 9.3e-14 Ry measured. Two algorithms for one polar
      factor agree to about eps / sigma_min = 2.8e-11 at the worst point (sigma_min =
      7.8e-6) and to about 5e-13 Ry after the mean, so the bound is 1e-10 Ry, 1000 times
      the measured number, where a wrong lookup or a wrong atom reads 0.1 Ry or more.
      The two channels hold the same functions (``same_functions_as``).
    * The band distance ``eta_2`` off the mesh against a fixed-density solve of the same
      channel, on the four valence bands (an isolated set) with bond-centred s functions:
      0.191 and 0.190 eV measured, bound 0.25 eV (30 per cent above). That is the Fourier
      cut of the 3x3x3 mesh, not a defect: on the mesh the interpolation is exact to 8e-14
      eV, and the same cell at 4x4x4 gives 0.077 eV (50 s, too slow here). Against the
      *other* channel's bands it is 0.362 and 0.346 eV, bound above 0.27 eV (22 per cent
      below): the margin is thin, because the Fourier error (0.19 eV) is of the order of
      the splitting of the channels (0.30 eV rms). The sharp form of the same check is on
      the mesh: the interpolated bands are 2.8e-5 and 4.3e-5 eV from the SCF of their own
      channel (bound 1e-3 eV) and 0.35 eV from the other one (bound above 0.1 eV).
    """
    from defuqumat.system.kpoints import KPoints
    from defuqumat.wannier.interpolation import band_distance

    calc, result = magnet
    blocks, sets = [], []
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
            assert np.abs(block.matrix - h0[np.ix_(idx, idx)]).max() < 1e-10
        blocks.append(w.onsite(0).matrix_ev)
        sets.append(w)
    assert np.abs(blocks[0] - blocks[1]).max() > 0.1
    assert sets[0].same_functions_as(sets[1])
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
        on_mesh = w.bands_ev(w.kpoints)
        own = _scf_eigenvalues_on(w, calc, result, spin)[:, :4] * RY_TO_EV
        other = _scf_eigenvalues_on(w, calc, result, 1 - spin)[:, :4] * RY_TO_EV
        assert np.abs(on_mesh - own).max() < 1e-3
        assert np.abs(on_mesh - other).max() > 0.1


#: The four bond centres of the cell, in crystal coordinates.
BONDS = ["f=0.125,0.125,0.125:s", "f=0.125,0.125,-0.375:s", "f=0.125,-0.375,0.125:s",
         "f=-0.375,0.125,0.125:s"]
#: Set from the measured eta_2 (0.191, 0.190 eV against the own channel, 0.362 and 0.346 eV
#: against the other one); see the docstring.
ETA_BOUND = 0.25
CROSS_BOUND = 0.27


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
    with pytest.raises(ValueError, match="atom = 5 is not an atom of the cell"):
        moved.onsite(5)
    with pytest.raises(ValueError, match="atom = -1 is not an atom of the cell"):
        moved.onsite(-1)
    with pytest.raises(ValueError, match="SCDM functions have none"):
        dataclasses.replace(moved, trial=()).onsite(0)
    with pytest.raises(ValueError, match="function 4 differs"):
        moved.same_functions_as(plain)
    bonds = calc.get_wannier(4, BONDS, spin=0, engine_options=dict(num_iter=0))
    assert bonds.function_atoms == (-1, -1, -1, -1)
    with pytest.raises(ValueError, match="no Wannier function has its trial orbital on atom 0"):
        bonds.onsite(0)
    # two functions of one atom in different cells: the s at the origin, the p one cell
    # away, so the s-p elements are H(R = t_s - t_p) = H(-a1)
    split = calc.get_wannier(8, ["f=0,0,0:s", "f=1,0,0:p", "f=0.25,0.25,0.25:sp3"], spin=0,
                             num_bands=8, engine_options=dict(num_iter=0))
    together = calc.get_wannier(8, ["f=0,0,0:s;p", "f=0.25,0.25,0.25:sp3"], spin=0,
                                num_bands=8, engine_options=dict(num_iter=0))
    assert split.function_cells[:4].tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
    assert np.abs(split.onsite(0).matrix_ev - together.onsite(0).matrix_ev).max() < 1e-9
    # two cells away on a mesh of 3: R = -2 a1 is not a Wigner-Seitz vector, its image
    # R = a1 is, and the transform holds the same number there
    with pytest.warns(UserWarning, match="far from the origin"):
        far = calc.get_wannier(8, ["f=0,0,0:s", "f=2,0,0:p", "f=0.25,0.25,0.25:sp3"], spin=0,
                               num_bands=8, engine_options=dict(num_iter=0))
    assert not np.all(far.rvectors == [-2, 0, 0], axis=1).any()
    assert np.abs(far.onsite(0).matrix_ev - together.onsite(0).matrix_ev).max() < 1e-9


def test_a_site_far_from_the_origin_warns_and_guiding_centres_cures_it(magnet):
    """The second atom given at ``f=1.25,1.25,1.25``: ``|b . tau|`` passes pi, the spreads
    of its hybrids read 22.7 A^2 against 2.8 A^2 at its own site, and the run warns. With
    ``guiding_centres=True`` it does not warn and the spreads are those of the own site.
    The onsite block is the same in the three runs (a projection-only set)."""
    import warnings

    calc, _ = magnet
    options = dict(num_iter=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        near = calc.get_wannier(8, ["Si:sp3"], spin=0, num_bands=8, engine_options=options)
    with pytest.warns(UserWarning, match="far from the origin"):
        far = calc.get_wannier(8, ["f=0,0,0:sp3", "f=1.25,1.25,1.25:sp3"], spin=0, num_bands=8,
                               engine_options=options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        guided = calc.get_wannier(8, ["f=0,0,0:sp3", "f=1.25,1.25,1.25:sp3"], spin=0,
                                  num_bands=8, engine_options=dict(options, guiding_centres=True))
    assert max(far.spreads_angstrom2[4:]) > 10.0
    assert np.abs(guided.spreads_angstrom2 - near.spreads_angstrom2).max() < 1e-6
    for w in (far, guided):
        assert np.abs(w.onsite(1).matrix_ev - near.onsite(1).matrix_ev).max() < 1e-9


def test_automatic_projections_at_nspin_2(magnet):
    """``projections="auto"`` on both channels: the same pseudo-atomic orbitals (no
    semicore shell, so no cut and no warning), labelled with their shell, and the shell
    prefix kept by ``rotated``."""
    calc, _ = magnet
    up, down = (calc.get_wannier(spin=s, engine_options=dict(num_iter=0)) for s in (0, 1))
    assert up.same_functions_as(down)
    block = up.onsite(0)
    assert block.labels == ("3S:s", "3P:pz", "3P:px", "3P:py")
    turned = block.rotated(np.eye(3))
    assert turned.labels == block.labels
    assert np.abs(turned.matrix - block.matrix).max() < 1e-13
