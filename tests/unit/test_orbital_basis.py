"""The local orbitals of a site, the pseudospin of a doublet, and the group of a seed.

Stage 1 of ``plans/spin-orbital-model.md`` (pieces 1a to 1e), with the
conventions of ``notes/spin-orbital/stage1/CONVENTIONS.md`` ("The
specification", S1 to S9). Each check below could fail, and each says what it
shares with the code it checks:

* the sign of ``tau^y`` passes a complex orbital through ``occupation_matrix``,
  so the read-out cannot undo a transpose the seed made, and compares with
  ``<L_z>`` of ``orbital_matrices``;
* ``tau^z`` and ``tau^x`` are compared with the Cartesian quadrupole of the
  shell from a quadrature of the real harmonics, which shares no ``D`` matrix;
* the law of ``tau`` under an operation is checked on the images that
  ``NsSymmetry`` itself makes, for every operation and site of FeO, of hcp Co
  (a hexagonal site), of a cell with ``t_rev`` operations and of a cell with
  spin flips, and the two wrong laws of CONVENTIONS.md (ii) fail there by more
  than 1.

No SCF here except short ones on the AlAs cell of ``test_hubbard_seed.py``
(the distance of a warm start, the warning of ``run_scf``). The SCF-level
checks of seeded FeO runs are ``tests/regression/test_orbital_seed_scf.py``.
The file builds about eight cells, so the compiled code is dropped after each
test (``jax.clear_caches``); it runs under the 4 GB cap of ``tools/local/py1.sh``.
The findings of the second read (``notes/spin-orbital/stage1/REVIEW-CODE.md``,
F1 to F9) each have a test here that fails without the fix.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.hubbard.occupations import (
    build_ns_symmetry,
    ns_block_from_orbitals,
    occupation_matrix,
    seed_occupations,
    spinor_ns_components,
)
from defuqumat.hubbard.orbitals import (
    OrbitalBasis,
    complete_orbitals,
    doublet_seed,
    ns_distances,
    orbital_order,
    seed_operations,
    seed_residual,
)
from defuqumat.hubbard.tensormoments import (
    MomentLabel,
    decompose,
    moment_labels,
    tensor_moments,
)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.paw.symmetry import harmonic_rotations
from defuqumat.projwfc.angular_momentum import orbital_matrices
from defuqumat.pseudo.harmonics import real_spherical_harmonics
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import (
    Calculation,
    _real_collinear_ns,
    _warn_if_the_ns_seed_is_not_symmetric,
)
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import (
    collinear_symmetries,
    magnetic_symmetries,
    operation_key,
    operation_keys,
    require_group,
    subgroup,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
FEO = (ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in").read_text()
HCP = (ROOT / "tests" / "data" / "qe" / "co-hcp-anisotropy-sr.in").read_text()
TETRAGONAL = (ROOT / "tests" / "data" / "qe" / "co-tetragonal-anisotropy-sr.in").read_text()
SE = (ROOT / "tests" / "data" / "qe" / "se-trigonal.in").read_text()
NI = (ROOT / "tests" / "data" / "qe" / "ni-ldau-noncol.in").read_text()
RECORD = ROOT / "notes" / "spin-orbital" / "stage1"
W = 5
CUBIC = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])     # the projector on (z2, x2-y2)
FE = (2, 3)

# Four like atoms on four <111> axes of a simple cubic cell (CONVENTIONS.md,
# cell "four"): each site has C3v about its own axis, and the threefold axis
# along [111] permutes three of them, so an atom map is a three-cycle.
FOUR = """&control
 calculation = 'scf'
/
&system
 ibrav = 1, celldm(1) = 10.0, nat = 4, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe  0.21 -0.21 -0.21
 Fe -0.21  0.21 -0.21
 Fe -0.21 -0.21  0.21
K_POINTS automatic
 2 2 2 0 0 0
"""

# Two like atoms at +-(u, u, u) in the rhombohedral cell of FeO: the sites are
# related by inversion and each has C3v (CONVENTIONS.md, cell "pair").
PAIR = """&control
 calculation = 'scf'
/
&system
 ibrav = 0, celldm(1) = 8.19, nat = 2, ntyp = 1, ecutwfc = 20,
 occupations = 'smearing', degauss = 0.02
/
&electrons
/
CELL_PARAMETERS {alat}
0.50 0.50 1.00
0.50 1.00 0.50
1.00 0.50 0.50
ATOMIC_SPECIES
 Fe 55.8 Fe.upf
ATOMIC_POSITIONS {crystal}
 Fe  0.21  0.21  0.21
 Fe -0.21 -0.21 -0.21
K_POINTS automatic
 2 2 2 0 0 0
"""


# ----------------------------------------------------------------------------
# helpers


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


def _system(text):
    return build_system(parse_pw_input(text))


def _calculation(text):
    system = _system(text)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


@pytest.fixture(scope="module")
def feo_calculation():
    return _calculation(FEO)


@pytest.fixture(scope="module")
def feo_basis():
    return OrbitalBasis.build(_system(FEO), {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})


def _spinor_ns(states):
    """``occupation_matrix`` of spinor states ``[band, 2 W]`` on the flat (spin, m) basis."""
    states = np.asarray(states, dtype=complex)
    nb = states.shape[0]
    return np.asarray(occupation_matrix(
        jnp.eye(2 * W, dtype=complex)[None], jnp.asarray(states)[None, None],
        jnp.ones((1, 1, nb)), jnp.arange(2 * W).reshape(1, 2, W),
        jnp.ones((1, W), dtype=bool)))


def _collinear_ns(states):
    """``occupation_matrix`` at ``nspin = 2`` of ``states[spin, band, m]``."""
    states = np.asarray(states, dtype=complex)
    nspin, nb, _ = states.shape
    return np.asarray(occupation_matrix(
        jnp.eye(W, dtype=complex)[None], jnp.asarray(states)[:, None],
        jnp.ones((nspin, 1, nb)), jnp.arange(W).reshape(1, 1, W),
        jnp.ones((1, W), dtype=bool)))


def _sphere(nz=24, nphi=48):
    """Gauss-Legendre in ``z`` times a uniform ``phi``: exact for these polynomials."""
    z, wz = np.polynomial.legendre.leggauss(nz)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    r = np.sqrt(1 - zz ** 2)
    points = np.stack([r * np.cos(pp), r * np.sin(pp), zz], axis=-1).reshape(-1, 3)
    weights = (wz[:, None] * np.full(nphi, 2 * np.pi / nphi)[None]).reshape(-1)
    return points, weights


def _harmonics(points, l=2):
    return np.asarray(real_spherical_harmonics(jnp.asarray(points), l))[:, l * l:(l + 1) ** 2]


def _trigonal():
    """``<Y_a|P2(n . r)|Y_b>`` for ``n = [111]``: invariant, and it mixes the two Eg copies."""
    points, weights = _sphere()
    y = _harmonics(points)
    cosine = points @ (np.ones(3) / np.sqrt(3))
    return np.einsum("p,pa,pb->ab", weights * 0.5 * (3 * cosine ** 2 - 1), y, y)


def _setup(atoms, noncolin, types=None):
    types = [0] * len(atoms) if types is None else types
    return SimpleNamespace(types=list(types), atoms=list(atoms), noncolin=noncolin,
                           species=[SimpleNamespace(l=2)] * (max(types) + 1),
                           nslot=len(atoms), ldmx=W, ldims=[W] * len(atoms))


def _random_collinear(rng, nslot):
    x = rng.normal(size=(2, nslot, W, W))
    return x + np.swapaxes(x, -1, -2)


def _random_spinor(rng, nslot):
    x = rng.normal(size=(2, 2, nslot, W, W)) + 1j * rng.normal(size=(2, 2, nslot, W, W))
    x = x + np.conj(np.einsum("stnab->tsnba", x))
    return x.reshape(4, nslot, W, W)


def _law_errors(basis, setup, ns, images, group_trev, atoms):
    """Worst error of S7 and of the two wrong laws of (ii), over every op, site, channel, doublet."""
    worst = {"det (-1)^t": 0.0, "det only": 0.0, "flip if det<0 or t": 0.0}
    nsym = images.shape[0]
    for s in range(nsym):
        for slot, atom in enumerate(atoms):
            image = int(basis.mapping[s, atom])
            target = atoms.index(image)
            source = orbital_order(ns, setup, basis)[atom]
            moved = orbital_order(images[s], setup, basis)[image]
            for channel in source:
                for k in basis.doublets(atom):
                    t0 = np.array(source[channel].tau[k])
                    t1 = np.array(moved[channel].tau[k])
                    law = basis.transform_tau(t0, s, atom, k)
                    det = basis.turn(s, atom, k)[0]
                    t = int(group_trev[s])
                    for name, sign in (("det (-1)^t", det * (-1) ** t),
                                       ("det only", det),
                                       ("flip if det<0 or t", -1 if (det < 0 or t) else 1)):
                        guess = law.copy()
                        guess[1] = sign * t0[1]
                        worst[name] = max(worst[name], float(np.abs(t1 - guess).max()))
    return worst


# ----------------------------------------------------------------------------
# 1a: the multiplets and the vectors


def test_the_feo_site_is_a1g_and_two_eg_with_the_vectors_of_the_specification(feo_basis):
    """CONVENTIONS.md (iii) and S9: the four vectors, alpha = +120 degrees, g_L = (-1, 0)."""
    basis = feo_basis
    for atom in FE:
        kinds = [(m.dimension, m.copies, m.copy) for m in basis.multiplets[atom]]
        assert sorted(kinds) == [(1, 1, 0), (2, 2, 0), (2, 2, 1)]
        t2g, eg = basis.doublets(atom)
        # Lowest reference eigenvalue first: the t2g-derived copy (0), then eg (1).
        assert basis.multiplets[atom][t2g].reference == pytest.approx(0.0, abs=1e-12)
        assert basis.multiplets[atom][eg].reference == pytest.approx(1.0, abs=1e-12)
        s6, s3 = 1 / np.sqrt(6), 1 / np.sqrt(3)
        np.testing.assert_allclose(basis.vectors[atom][t2g].T,
                                   [[0, s6, s6, 0, 2 * s6],
                                    [0, 1 / np.sqrt(2), -1 / np.sqrt(2), 0, 0]], atol=1e-12)
        np.testing.assert_allclose(basis.vectors[atom][eg].T,
                                   [[1, 0, 0, 0, 0], [0, 0, 0, 1, 0]], atol=1e-12)
        singlet = next(v for v, m in zip(basis.vectors[atom], basis.multiplets[atom])
                       if m.dimension == 1)
        np.testing.assert_allclose(singlet[:, 0], [0, s3, s3, 0, -s3], atol=1e-12)
        frame = basis.frames[atom]
        np.testing.assert_allclose(frame.reflection_axis, np.array([1, -1, 0]) / np.sqrt(2),
                                   atol=1e-12)
        np.testing.assert_allclose(frame.turn_axis, np.ones(3) / np.sqrt(3), atol=1e-12)
        assert np.degrees(frame.turn_angle) == pytest.approx(120.0, abs=1e-9)
        for k in (t2g, eg):
            det, alpha = basis.turn(frame.turn, atom, k)
            assert det == 1 and np.degrees(alpha) == pytest.approx(120.0, abs=1e-9)
            assert basis.has_circle(atom, k)
        np.testing.assert_allclose(basis.g_l[atom], (-1.0, 0.0), atol=1e-12)
        # det O over the 12 operations: +1 on E, i and the four threefold
        # operations, -1 on the six reflections (twofold axes and mirrors).
        dets = [basis.turn(s, atom, t2g)[0] for s in range(12)]
        proper_angles = [np.linalg.det(r) * r for r in basis.rotations]
        threefold = [abs(np.trace(p) - 0.0) < 1e-6 for p in proper_angles]
        identity_like = [abs(np.trace(p) - 3.0) < 1e-6 for p in proper_angles]
        for s in range(12):
            assert dets[s] == (1 if (threefold[s] or identity_like[s]) else -1)
        assert dets.count(-1) == 6


def test_the_sense_of_a_doublet_does_not_move_with_a_mixing_of_the_reference():
    """S9: with X_cubic +- 1e-5 T, b of the upper copy moves by less than 1e-4.

    The rule of the first plan flipped the sign of b, and so of tau^x and
    tau^y, between the two signs of the mixing (CONVENTIONS.md (iii)).
    """
    system = _system(FEO)
    t = _trigonal()
    bases = [OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC + x * t, 3: CUBIC + x * t})
             for x in (-1e-5, 1e-5)]
    upper = [b.vectors[2][b.doublets(2)[1]] for b in bases]
    assert np.abs(upper[0] - upper[1]).max() < 1e-4
    rng = np.random.default_rng(3)
    state = rng.normal(size=W)
    block = np.outer(state, state) / (state @ state)
    taus = [b.pseudospin(block, 2, b.doublets(2)[1]) for b in bases]
    assert np.abs(taus[0] - taus[1]).max() < 1e-4
    assert abs(taus[0][0]) > 1e-2, "a state with a tau^x that a flipped sense would show"


def test_a_tetragonal_site_names_xz_and_yz_and_has_no_circle():
    """S9: (a, b) = (code index 1, code index 2); the fourfold axis turns theta by 180 degrees."""
    basis = OrbitalBasis.build(_system(TETRAGONAL), {0: 2}, None)
    (pair,) = basis.doublets(0)
    np.testing.assert_allclose(basis.vectors[0][pair].T,
                               [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], atol=1e-12)
    assert basis.g_l[0] == pytest.approx((1.0,), abs=1e-12)
    assert not basis.has_circle(0, pair)
    assert [m.dimension for m in basis.multiplets[0]].count(1) == 3


def test_a_hexagonal_site_has_two_doublets_and_a_circle_on_each():
    """hcp Co, site D3h: E'' = (xz, yz) and E' = (x2-y2, xy), named by S3 about z."""
    basis = OrbitalBasis.build(_system(HCP), {0: 2, 1: 2}, None)
    for atom in (0, 1):
        doublets = basis.doublets(atom)
        assert len(doublets) == 2
        assert all(basis.has_circle(atom, k) for k in doublets)
        np.testing.assert_allclose(basis.frames[atom].turn_axis, (0, 0, 1), atol=1e-12)
        np.testing.assert_allclose(sorted(basis.g_l[atom]), (1.0, 2.0), atol=1e-12)


# ----------------------------------------------------------------------------
# 1b, 1c: the sign of tau^y, the seed, the quadrupole


def test_a_complex_orbital_has_tau_y_plus_one_and_l_z_plus_one():
    """S9: (|xz> + i|yz>)/sqrt2 through the spinor occupation_matrix, in spin up.

    In the code order the orbital is -(Y1 + i Y2)/sqrt2. tau^y comes from the
    packed ns, <L_z> from orbital_matrices, and the tensor moment has the sign
    CONVENTIONS.md (iv) found: w(1 0 1)_0 = -<L_z>/sqrt(20).
    """
    basis = OrbitalBasis.build(_system(TETRAGONAL), {0: 2}, None)
    (pair,) = basis.doublets(0)
    c = np.zeros(W, complex)
    c[1], c[2] = -1 / np.sqrt(2), -1j / np.sqrt(2)
    ns = _spinor_ns(np.concatenate([c, np.zeros(W)])[None])     # (4, 1, W, W)
    tau = basis.pseudospin(ns[0, 0], 0, pair)
    np.testing.assert_allclose(tau, (0.0, 1.0, 0.0), atol=1e-12)
    lz = orbital_matrices(2)[2]
    assert np.real(c.conj() @ lz @ c) == pytest.approx(1.0, abs=1e-12)
    w = decompose(ns[:, 0], 2)
    index = moment_labels(2).index(MomentLabel((1, 0, 1, 0)))
    assert w[index] == pytest.approx(-1 / np.sqrt(20), abs=1e-12)
    setup = _setup([0], noncolin=True)
    order = orbital_order(ns, setup, basis)[0]
    assert order["majority"].tau[pair] == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)
    assert tensor_moments(ns, setup)[0][MomentLabel((1, 0, 1, 0))] == pytest.approx(
        -1 / np.sqrt(20), abs=1e-12)


def test_the_same_orbital_in_a_collinear_run_has_a_real_ns_and_no_tau_y():
    basis = OrbitalBasis.build(_system(TETRAGONAL), {0: 2}, None)
    (pair,) = basis.doublets(0)
    c = np.zeros(W, complex)
    c[1], c[2] = -1 / np.sqrt(2), -1j / np.sqrt(2)
    ns = _collinear_ns(np.stack([c[None], np.zeros((1, W))]))
    assert not np.iscomplexobj(ns)
    order = orbital_order(ns, _setup([0], noncolin=False), basis)[0]
    tau = order["majority"].tau[pair]
    assert np.abs(tau).max() < 1e-14
    assert order["majority"].theta[pair] is None, "no angle at a forced zero"


@pytest.mark.parametrize("theta, phi", [(0.7, 1.9), (2.3, -0.4)])
def test_a_doublet_seed_has_the_pseudospin_of_its_angles(feo_basis, theta, phi):
    """S8: through the spinor occupation_matrix, tau = (sin cos, sin sin, cos)."""
    t2g = feo_basis.doublets(2)[0]
    v = doublet_seed(feo_basis, 2, t2g, theta, phi)
    ns = _spinor_ns(np.concatenate([v, np.zeros(W)])[None])
    tau = feo_basis.pseudospin(ns[0, 0], 2, t2g)
    expected = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    np.testing.assert_allclose(tau, expected, atol=1e-12)
    # The one place the transpose is written gives the same block.
    np.testing.assert_allclose(ns_block_from_orbitals(v, [1.0]), ns[0, 0], atol=1e-15)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(ns_block_from_orbitals(v.conj(), [1.0]), ns[0, 0],
                                   atol=1e-6)


def test_tau_z_and_tau_x_are_the_quadrupole_of_the_shell(feo_basis):
    """The eg-derived doublet of FeO, against a quadrature that shares no D matrix.

    For psi(theta) = cos(theta/2) a + sin(theta/2) b with a = d_z2 and
    b = d_x2-y2, the charge quadrupole of |psi|^2 on the sphere has
    q1 = <3 z^2 - 1> and q2 = sqrt(3) <x^2 - y^2>, and the point (q1, -q2) turns
    on a circle with theta. So tau^z = +1 is the orbital elongated along z, and
    tau^x = +1 the one with more weight along y than along x. tau is read from
    the collinear occupation_matrix of the same state.
    """
    eg = feo_basis.doublets(2)[1]
    points, weights = _sphere()
    y = _harmonics(points)
    x2, y2, z2 = (points ** 2).T
    radius = []
    for theta in np.linspace(0.1, 2 * np.pi - 0.1, 9):
        v = np.real(doublet_seed(feo_basis, 2, eg, theta))
        density = (y @ v) ** 2
        q1 = np.sum(weights * density * (3 * z2 - 1))
        q2 = np.sqrt(3) * np.sum(weights * density * (x2 - y2))
        ns = _collinear_ns(np.stack([v[None], np.zeros((1, W))]))
        tau = feo_basis.pseudospin(ns[0, 0], 2, eg)
        planar = np.hypot(q1, q2)
        np.testing.assert_allclose(np.array([q1, -q2]) / planar, [tau[2], tau[0]],
                                   atol=1e-10)
        radius.append(planar)
    assert np.ptp(radius) < 1e-12, "a circle, not an ellipse"


# ----------------------------------------------------------------------------
# the law of tau under the operations (S5, S7)


def test_the_turn_of_tau_is_the_turn_of_the_orbital_in_space(feo_basis):
    """O_g against psi(R^-1 r) projected on the harmonics by quadrature.

    The image of an orbital under an operation is ``psi(R^-1 r)``; its
    coefficients are found here by a quadrature over the sphere, with no D
    matrix, and its tau is compared with ``transform_tau`` for all 12
    operations of FeO and both doublets, on a complex orbital so that tau^y is
    tested too.
    """
    points, weights = _sphere()
    y = _harmonics(points)
    rng = np.random.default_rng(23)
    c = rng.normal(size=W) + 1j * rng.normal(size=W)
    c /= np.linalg.norm(c)
    for s, rotation in enumerate(feo_basis.rotations):
        psi = _harmonics(points @ np.linalg.inv(rotation).T) @ c        # psi(R^-1 r)
        image = np.einsum("p,pm,p->m", weights, y, psi)
        assert np.linalg.norm(image) == pytest.approx(1.0, abs=1e-12)
        for k in feo_basis.doublets(2):
            tau = feo_basis.pseudospin(ns_block_from_orbitals(c, [1.0]), 2, k)
            moved = feo_basis.pseudospin(ns_block_from_orbitals(image, [1.0]), 2, k)
            np.testing.assert_allclose(moved, feo_basis.transform_tau(tau, s, 2, k),
                                       atol=1e-12)


def test_the_images_average_to_the_group_average(feo_calculation):
    calc = feo_calculation
    group = calc.system.symmetry_group(parent=True)
    symmetry = build_ns_symmetry(calc.hubbard, calc.system.cell, calc.system.structure, group)
    rng = np.random.default_rng(5)
    ns = _random_collinear(rng, calc.hubbard.nslot)
    images = np.asarray(symmetry.images(ns))
    np.testing.assert_allclose(images.mean(axis=0), np.asarray(symmetry.apply(ns)), atol=1e-13)


def test_the_law_of_tau_holds_for_every_operation_of_feo(feo_calculation, feo_basis):
    calc = feo_calculation
    group = calc.system.symmetry_group(parent=True)
    symmetry = build_ns_symmetry(calc.hubbard, calc.system.cell, calc.system.structure, group)
    rng = np.random.default_rng(11)
    ns = _random_collinear(rng, calc.hubbard.nslot)
    images = np.asarray(symmetry.images(ns))
    errors = _law_errors(feo_basis, calc.hubbard, ns, images, group.t_rev_array(),
                         list(calc.hubbard.atoms))
    assert errors["det (-1)^t"] < 1e-12


def test_the_law_of_tau_holds_on_a_hexagonal_site():
    system = _system(HCP)
    group = system.symmetry_group(parent=True)
    basis = OrbitalBasis.build(system, {0: 2, 1: 2}, None)
    setup = _setup([0, 1], noncolin=False)
    symmetry = build_ns_symmetry(setup, system.cell, system.structure, group)
    rng = np.random.default_rng(13)
    ns = _random_collinear(rng, 2)
    images = np.asarray(symmetry.images(ns))
    errors = _law_errors(basis, setup, ns, images, group.t_rev_array(), [0, 1])
    assert errors["det (-1)^t"] < 1e-12


def test_the_law_of_tau_with_time_reversal_and_its_two_wrong_forms():
    """S9: moments along +-[111] on the pair, a spinor group with t_rev operations.

    det(O) (-1)^t_rev holds to round-off; det alone and "flip if det = -1 or
    t_rev" fail by more than 1 (CONVENTIONS.md (ii), 4.26 there).
    """
    pair = _system(PAIR)
    axis = np.ones(3) / np.sqrt(3)
    group = magnetic_symmetries(pair.cell, pair.structure, pair.symmetry_group(parent=True),
                                np.array([axis, -axis]))
    assert np.any(group.t_rev_array())
    basis = OrbitalBasis.build(pair, {0: 2, 1: 2}, {0: CUBIC, 1: CUBIC}, group=group)
    setup = _setup([0, 1], noncolin=True)
    symmetry = build_ns_symmetry(setup, pair.cell, pair.structure, group)
    rng = np.random.default_rng(17)
    ns = _random_spinor(rng, 2)          # not averaged, so each image is another matrix
    images = np.asarray(symmetry.images(ns))
    assert np.abs(images - ns[None]).max() > 1.0
    errors = _law_errors(basis, setup, ns, images, group.t_rev_array(), [0, 1])
    assert errors["det (-1)^t"] < 1e-12
    assert errors["det only"] > 1.0
    assert errors["flip if det<0 or t"] > 1.0


def test_the_law_of_tau_with_a_collinear_spin_flip():
    """use_spinflip on the pair, moments +-z: the image is in the other channel.

    In the labels majority and minority of each atom the swap is invisible, so
    the law of S7 holds with t = 0 (CONVENTIONS.md (ii), "A collinear spin flip").
    """
    pair = _system(PAIR)
    group = collinear_symmetries(pair.cell, pair.structure, pair.symmetry_group(parent=True),
                                 np.array([[0, 0, 1.0], [0, 0, -1.0]]), spin_flip=True)
    assert np.any(group.spin_flip_array())
    basis = OrbitalBasis.build(pair, {0: 2, 1: 2}, {0: CUBIC, 1: CUBIC}, group=group)
    setup = _setup([0, 1], noncolin=False)
    symmetry = build_ns_symmetry(setup, pair.cell, pair.structure, group)
    rng = np.random.default_rng(19)
    ns = _random_collinear(rng, 2)
    # A majority in each atom's own channel: up on atom 0, down on atom 1.
    ns[0, 0] += 4 * np.eye(W)
    ns[1, 1] += 4 * np.eye(W)
    images = np.asarray(symmetry.images(ns))
    errors = _law_errors(basis, setup, ns, images, group.t_rev_array(), [0, 1])
    assert errors["det (-1)^t"] < 1e-12


# ----------------------------------------------------------------------------
# the guards


def test_two_copies_closer_than_the_gap_are_refused():
    system = _system(FEO)
    with pytest.raises(ValueError, match="closer than the gap"):
        OrbitalBasis.build(system, {2: 2, 3: 2}, {2: 1e-4 * CUBIC, 3: 1e-4 * CUBIC})
    with pytest.raises(ValueError, match="a reference is needed"):
        OrbitalBasis.build(system, {2: 2, 3: 2}, None)
    OrbitalBasis.build(system, {2: 2, 3: 2}, {2: 1e-4 * CUBIC, 3: 1e-4 * CUBIC}, gap=1e-5)


def test_a_pseudospin_of_a_multiplet_that_is_not_a_doublet_is_refused(feo_basis):
    singlet = next(k for k, m in enumerate(feo_basis.multiplets[2]) if m.dimension == 1)
    with pytest.raises(ValueError, match="defined only on a doublet"):
        feo_basis.pseudospin(np.eye(W), 2, singlet)
    with pytest.raises(ValueError, match="defined only on a doublet"):
        doublet_seed(feo_basis, 2, singlet, 0.3)


def test_a_complex_seed_in_a_collinear_run_is_refused_at_both_doors(feo_calculation, feo_basis):
    calc = feo_calculation
    t2g = feo_basis.doublets(2)[0]
    complex_orbital = doublet_seed(feo_basis, 2, t2g, np.pi / 2, np.pi / 2)
    orbitals = complete_orbitals(complex_orbital)
    seed = {2: ([1.0] * 5, [1.0, 0, 0, 0, 0], orbitals)}
    with pytest.raises(ValueError, match="complex orbital in a collinear run"):
        seed_occupations(calc, seed)
    # A real orbital written as a complex array, and a global phase, both pass.
    real_orbital = doublet_seed(feo_basis, 2, t2g, np.pi / 3, 0.0)
    assert np.iscomplexobj(real_orbital)
    ns = seed_occupations(calc, {2: ([1.0] * 5, [1.0, 0, 0, 0, 0],
                                     complete_orbitals(1j * real_orbital))})
    assert not np.iscomplexobj(np.asarray(ns))
    # The door of run_scf: a complex starting_ns of a collinear run.
    bad = np.asarray(ns).astype(complex)
    bad[0, 0, 1, 2] += 0.1j
    bad[0, 0, 2, 1] -= 0.1j
    with pytest.raises(ValueError, match="complex orbital in a collinear run"):
        _real_collinear_ns(bad)
    assert not np.iscomplexobj(_real_collinear_ns(np.asarray(ns).astype(complex)))
    from defuqumat.scf.driver import run_scf

    with pytest.raises(ValueError, match="complex orbital in a collinear run"):
        run_scf(calc.system, calc.pseudos, calculation=calc, starting_ns=bad,
                max_iterations=1)


def test_a_seed_that_the_group_does_not_keep_warns_and_its_group_keeps_it(
        feo_calculation, feo_basis):
    """1d: the minority electron in d_z2 on both irons, which the threefold axis moves.

    Under the 12 operations of FeO the average removes most of the order and
    the run warns before iteration 1. The operations that keep it are four (E,
    i, the twofold axis [1 -1 0] and its mirror), the k-set is rebuilt with
    them, and under them the residual is zero and nothing warns.
    """
    from defuqumat import Calculator

    calc = feo_calculation
    eg = feo_basis.doublets(2)[1]
    v = np.real(doublet_seed(feo_basis, 2, eg, 0.0))          # a = d_z2
    orbitals = complete_orbitals(v)
    seed = {atom: ([1.0] * 5, [1.0, 0, 0, 0, 0], orbitals) for atom in FE}
    ns = np.asarray(seed_occupations(calc, seed))
    assert seed_residual(calc, ns) > 0.1
    with pytest.warns(RuntimeWarning, match="with_seed_group"):
        _warn_if_the_ns_seed_is_not_symmetric(calc, ns)

    keys = seed_operations(calc, ns)
    assert len(keys) == 4
    parent = Calculator.from_text(FEO, PSEUDO, announce=False)
    child = parent.with_seed_group(ns)
    assert child.calculation.symmetries.nsym == 4
    assert child.system.symmetry_group(parent=True).nsym == 12
    assert child.system.kpoints.nk > parent.system.kpoints.nk
    seeded = np.asarray(seed_occupations(child.calculation, seed))
    np.testing.assert_allclose(seeded, ns, atol=1e-15)
    assert seed_residual(child.calculation, seeded) < 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_the_ns_seed_is_not_symmetric(child.calculation, seeded)
    # The basis of the child is built from the parent group, so it is the same.
    again = OrbitalBasis.build(child.system, {2: 2, 3: 2}, {2: CUBIC, 3: CUBIC})
    for atom in FE:
        for a, b in zip(again.vectors[atom], feo_basis.vectors[atom]):
            np.testing.assert_allclose(a, b, atol=1e-14)
    # Under the kept group the doublets have no circle: no operation of it
    # turns them by an angle other than 0 or 180 degrees.
    kept = child.system.symmetry_group()
    assert not any(feo_basis.has_circle(2, k, group=kept) for k in feo_basis.doublets(2))
    with pytest.raises(ValueError, match="nosym"):
        _system(FEO.replace("nspin=2,", "nspin=2, nosym=.true.,")).with_kept_operations(keys)


def test_a_kept_set_that_is_not_a_group_is_refused(feo_basis):
    """The identity and one threefold rotation without its inverse are not a group."""
    keys = operation_keys(_system(FEO).symmetry_group(parent=True))
    require_group(keys)
    identity = next(k for k, r in zip(keys, feo_basis.rotations)
                    if np.allclose(r, np.eye(3)))
    threefold = next(k for k, r in zip(keys, feo_basis.rotations)
                     if np.linalg.det(r) > 0 and abs(np.trace(r)) < 1e-8)
    with pytest.raises(ValueError, match="not a group"):
        require_group([identity, threefold])
    with pytest.raises(ValueError, match="not a group"):
        _system(FEO).with_kept_operations([identity, threefold])


@pytest.mark.parametrize("text", [HCP, SE], ids=["hcp Co", "trigonal Se"])
def test_a_nonsymmorphic_group_with_thirds_is_a_group(text):
    """REVIEW-CODE.md F1: translations of a third summed from rounded keys missed.

    The full group of hcp Co (24 operations) and of trigonal Se (6, a screw
    axis of a third) must pass the closure test, with the translations matched
    modulo 1 to 1e-5.
    """
    group = _system(text).symmetry_group(parent=True)
    assert not group.symmorphic
    require_group(operation_keys(group))


def test_the_group_of_a_seed_on_hcp_co_is_the_whole_group_or_a_true_subgroup():
    """F1, F3 end to end: hcp Co with a U, its own start and an orbital seed."""
    from defuqumat import Calculator

    calc = Calculator.from_text(HCP + "HUBBARD atomic\nU Co-3d 3.0\n", PSEUDO,
                                announce=False)
    start = np.asarray(calc.calculation.starting_ns())
    assert len(seed_operations(calc.calculation, start)) == 24
    xy = np.zeros(W)
    xy[4] = 1.0
    seed = np.asarray(seed_occupations(
        calc.calculation,
        {atom: ([1.0] * 5, [1.0, 0, 0, 0, 0], complete_orbitals(xy)) for atom in (0, 1)}))
    keys = seed_operations(calc.calculation, seed)
    assert 1 < len(keys) < 24
    require_group(keys)
    child = calc.with_seed_group(seed)
    assert child.calculation.symmetries.nsym == len(keys)
    assert seed_residual(child.calculation, seed) < 1e-12


def test_the_basis_from_a_calculation_and_the_order_of_its_copies(feo_calculation, feo_basis):
    """``from_calculation`` takes the spin sum of a stated ns as the reference.

    The copies are ordered by the reference, lowest first, so with an ns as the
    reference the order follows the occupation: the eg'+ seed fills the
    t2g-derived copy, which then comes second, while with the cubic reference
    (the projector on eg) it comes first. A diagonal Hund's-rule ns does not
    split the copies, and no ns at all is refused.
    """
    calc = feo_calculation
    t2g, eg = feo_basis.doublets(2)
    v = np.real(doublet_seed(feo_basis, 2, t2g, 0.0))
    seed = {atom: ([1.0] * 5, [1.0, 0, 0, 0, 0], complete_orbitals(v)) for atom in FE}
    ns = np.asarray(seed_occupations(calc, seed))
    with pytest.warns(RuntimeWarning, match="the reference is not invariant"):
        basis = OrbitalBasis.from_calculation(calc, ns=ns)
    first, second = basis.doublets(2)
    np.testing.assert_allclose(basis.vectors[2][first], feo_basis.vectors[2][eg], atol=1e-12)
    np.testing.assert_allclose(basis.vectors[2][second], feo_basis.vectors[2][t2g], atol=1e-12)
    assert basis.multiplets[2][second].reference - basis.multiplets[2][first].reference \
        == pytest.approx(0.5, abs=1e-12)
    with pytest.raises(ValueError, match="closer than the gap"):
        OrbitalBasis.from_calculation(calc, ns=calc.starting_ns())
    with pytest.raises(ValueError, match="a reference is needed"):
        OrbitalBasis.from_calculation(calc)


# ----------------------------------------------------------------------------
# 1b: the read-out of a whole ns


def test_the_order_of_the_recorded_feo_states(feo_calculation, feo_basis):
    """The converged ns of the Stage 1.0 record at 2x2x2, read in the cubic basis.

    The ordered states (c) and (d) have the same tau of the t2g-derived doublet
    and differ in the sign of the element between a1g and its first vector,
    +0.342 against -0.396 in this basis (the a1g vector here is -(xy+yz+zx)/sqrt3,
    the opposite sign of the record's). The shared state (a) has 0.170 between
    the two Eg copies. The same element on the two irons carries over by
    ``transform_block`` (both are kept by every operation of FeO).
    """
    setup = feo_calculation.hubbard
    t2g, eg = feo_basis.doublets(2)
    a1g = next(k for k, m in enumerate(feo_basis.multiplets[2]) if m.dimension == 1)
    read = {}
    for state in "acd":
        ns = np.load(RECORD / f"four_k2_{state}.npz")["ns"]
        read[state] = orbital_order(ns, setup, feo_basis)
    for atom in FE:
        c, d, a = (read[x][atom]["minority"] for x in "cda")
        assert c.tau[t2g] == pytest.approx((0.0, 0.0, 0.7057), abs=2e-4)
        assert d.tau[t2g] == pytest.approx((0.0, 0.0, 0.6873), abs=2e-4)
        assert c.blocks[(t2g, a1g)][0, 0] == pytest.approx(0.3421, abs=2e-4)
        assert d.blocks[(t2g, a1g)][0, 0] == pytest.approx(-0.3957, abs=2e-4)
        assert c.between_copies[(t2g, eg)] == pytest.approx(0.0312, abs=2e-4)
        assert a.between_copies[(t2g, eg)] == pytest.approx(0.1703, abs=2e-4)
        assert sum(c.fillings) == pytest.approx(np.trace(
            np.load(RECORD / "four_k2_c.npz")["ns"][1 if atom == 2 else 0, FE.index(atom)]),
            abs=1e-10)
    moments = tensor_moments(np.load(RECORD / "four_k2_c.npz")["ns"], setup)
    odd = [w for label, w in moments[2].items() if label.k % 2]
    assert max(abs(w) for w in odd) < 1e-14, "a collinear shell carries no odd k"
    quadrupole = [w for label, w in moments[2].items() if label[:3] == (2, 1, 2)]
    assert max(abs(w) for w in quadrupole) > 1e-3, "it carries k = 2 with p = 1"


def test_the_block_between_a_singlet_and_a_doublet_carries_the_character():
    """F5 and F7: the cell "four", whose atom maps include three-cycles.

    On a random ns, for every operation and site, the block between the a1
    singlet and each doublet of the image is ``M1 N M2^T`` with the +-1 of the
    singlet; without that sign the law fails by more than 1. The law of tau holds
    on the same cell, where ``mapping[s, i]`` and its inverse differ.
    """
    four = _system(FOUR)
    group = four.symmetry_group(parent=True)
    atoms = [0, 1, 2, 3]
    rng = np.random.default_rng(29)
    reference = {atom: _random_collinear(rng, 1)[0, 0] for atom in atoms}
    with pytest.warns(RuntimeWarning, match="the reference is not invariant"):
        basis = OrbitalBasis.build(four, {a: 2 for a in atoms}, reference)
    mapping = basis.mapping
    assert any(int(mapping[s, mapping[s, 0]]) != 0 for s in range(group.nsym)), \
        "an operation whose permutation is not its own inverse"
    setup = _setup(atoms, noncolin=False)
    symmetry = build_ns_symmetry(setup, four.cell, four.structure, group)
    ns = _random_collinear(rng, 4)
    images = np.asarray(symmetry.images(ns))
    singlet = next(k for k, m in enumerate(basis.multiplets[0]) if m.dimension == 1)
    signs = [basis.character(s, i, singlet) for s in range(group.nsym) for i in atoms]
    assert signs.count(-1) > 0 and signs.count(1) > 0
    law, wrong = 0.0, 0.0
    for s in range(group.nsym):
        for i in atoms:
            j = int(mapping[s, i])
            for k in basis.doublets(i):
                n_i = basis.vectors[i][singlet].T @ ns[0, i] @ basis.vectors[i][k]
                n_j = basis.vectors[j][singlet].T @ images[s][0, j] @ basis.vectors[j][k]
                law = max(law, float(np.abs(
                    n_j - basis.transform_block(n_i, s, i, singlet, k)).max()))
                wrong = max(wrong, float(np.abs(
                    n_j - n_i @ basis.operation(s, i, k).T).max()))
    assert law < 1e-12
    assert wrong > 1.0
    errors = _law_errors(basis, setup, ns, images, group.t_rev_array(), atoms)
    assert errors["det (-1)^t"] < 1e-12


def test_the_first_vector_of_a_site_with_no_mirror_does_not_move_with_the_mixing(feo_basis):
    """F6: FeO under its subgroup of order 6 with no reflection (E, i, C3, S6).

    With X_cubic + lambda T, lambda from 1e-8 to 1e-4, the first vector of both
    doublets stays put. The rule it replaced, "the first harmonic whose column
    is above 1e-6", jumps by a threefold turn there (a step of 0.816).
    """
    system = _system(FEO)
    group = system.symmetry_group(parent=True)
    proper = [np.linalg.det(r) * r for r in feo_basis.rotations]
    keep = [s for s, r in enumerate(proper) if abs(np.trace(r) - 3) < 1e-8
            or abs(np.trace(r)) < 1e-8]
    small = subgroup(group, keep)
    assert small.nsym == 6
    t = _trigonal()
    firsts, old = [], []
    for x in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        basis = OrbitalBasis.build(system, {2: 2, 3: 2}, {2: CUBIC + x * t, 3: CUBIC + x * t},
                                   group=small)
        assert basis.frames[2].reflection is None
        firsts.append([basis.vectors[2][k][:, 0] for k in basis.doublets(2)])
        projector = [basis.vectors[2][k] @ basis.vectors[2][k].T for k in basis.doublets(2)]
        old.append([p[:, int(np.flatnonzero(np.linalg.norm(p, axis=0) > 1e-6)[0])] for p in projector])
    steps = [np.abs(a - b).max() for row in firsts[1:] for a, b in zip(row, firsts[0])]
    assert max(steps) < 1e-3
    olds = [np.abs(a / np.linalg.norm(a) - b / np.linalg.norm(b)).max()
            for row in old[1:] for a, b in zip(row, old[0])]
    assert max(olds) > 0.5, "the old rule would have jumped here"


def test_a_complex_seed_that_the_kramers_average_removes_is_refused():
    """F2: nonmagnetic spinor Ni with (xz + i yz)/sqrt2 in both spin channels.

    The run averages ns with its Kramers partner, which no subgroup removes, so
    ``seed_operations`` and ``with_seed_group`` refuse by name, and the warning
    of ``run_scf`` names the average. A real orbital in both channels is kept.
    """
    from defuqumat import Calculator

    calc = Calculator.from_text(
        NI.replace("starting_magnetization(1) = 0.5", "starting_magnetization(1) = 0.0"),
        PSEUDO, announce=False)
    assert calc.calculation.hubbard_symmetry.kramers
    c = np.zeros(W, complex)
    c[1], c[2] = -1 / np.sqrt(2), -1j / np.sqrt(2)
    seed = np.asarray(seed_occupations(
        calc.calculation, {0: ([1.0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0], complete_orbitals(c))}))
    with pytest.raises(ValueError, match="Kramers partner"):
        seed_operations(calc.calculation, seed)
    with pytest.raises(ValueError, match="Kramers partner"):
        calc.with_seed_group(seed)
    with pytest.warns(RuntimeWarning, match="Kramers partner"):
        _warn_if_the_ns_seed_is_not_symmetric(calc.calculation, seed)
    real = np.asarray(seed_occupations(
        calc.calculation,
        {0: ([1.0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0], complete_orbitals(np.sqrt(2) * np.real(c)))}))
    assert len(seed_operations(calc.calculation, real)) > 1


def test_a_spinor_vector_seed_is_the_occupation_matrix_of_its_states():
    """F7: the spinor door of a complex seed, against occupation_matrix of explicit states.

    Magnetic Ni along z: the five majority orbitals in spin up and the complex
    orbital (xz + i yz)/sqrt2 in spin down. The conjugate orbital is another
    matrix, so the order of the transpose is seen.
    """
    from defuqumat import Calculator

    calc = Calculator.from_text(NI, PSEUDO, announce=False)
    c = np.zeros(W, complex)
    c[1], c[2] = -1 / np.sqrt(2), -1j / np.sqrt(2)
    ns = np.asarray(seed_occupations(
        calc.calculation, {0: ([1.0] * 5, [1.0, 0, 0, 0, 0], complete_orbitals(c))}))
    states = [np.concatenate([np.eye(W)[m], np.zeros(W)]) for m in range(W)]
    explicit = _spinor_ns(np.array(states + [np.concatenate([np.zeros(W), c])]))
    conjugate = _spinor_ns(np.array(states + [np.concatenate([np.zeros(W), c.conj()])]))
    assert np.abs(ns[:, :1, :W, :W] - explicit).max() < 1e-14
    assert np.abs(ns[:, :1, :W, :W] - conjugate).max() > 0.5


def test_each_guard_of_the_new_names_fires(feo_calculation, feo_basis):
    """F8: every refusal of the new code, shown once."""
    calc = feo_calculation
    feo = _system(FEO)
    # with_kept_operations: an operation that is not in the group
    stranger = operation_key(np.eye(3, dtype=int), (0.5, 0.0, 0.0))
    with pytest.raises(ValueError, match="not operations of this system's group"):
        feo.with_kept_operations([stranger])
    # no U
    with pytest.raises(ValueError, match="needs a run with a Hubbard U"):
        seed_operations(SimpleNamespace(system=feo, hubbard=None), np.zeros((2, 2, W, W)))
    with pytest.raises(ValueError, match="needs a run with a Hubbard U"):
        OrbitalBasis.from_calculation(SimpleNamespace(system=feo, hubbard=None))
    # seed_occupations
    with pytest.raises(ValueError, match="a seed is"):
        seed_occupations(calc, {2: ([1.0] * 5,)})
    with pytest.raises(ValueError, match="not orthonormal"):
        seed_occupations(calc, {2: ([1.0], [0.0], 2 * np.eye(W)[:, :1])})
    with pytest.raises(ValueError, match="columns of length 5"):
        seed_occupations(calc, {2: ([1.0], [0.0], np.eye(4)[:, :1])})
    with pytest.raises(ValueError, match="not orthonormal"):
        complete_orbitals(np.ones(W))
    # OrbitalBasis.build
    hcp = _system(HCP)
    with pytest.raises(ValueError, match="is carried onto"):
        OrbitalBasis.build(hcp, {0: 2}, None)
    with pytest.raises(ValueError, match="another l"):
        OrbitalBasis.build(hcp, {0: 2, 1: 1}, None)
    with pytest.raises(ValueError, match="no matrix for atoms"):
        OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC})
    with pytest.raises(ValueError, match="must be"):
        OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: CUBIC, 3: np.eye(3)})
    with pytest.raises(ValueError, match="not a singlet"):
        feo_basis.character(0, 2, feo_basis.doublets(2)[0])


def test_a_kept_set_that_the_group_of_a_later_regime_lacks_is_said(feo_calculation, feo_basis):
    """F9: four operations kept for a seed in d_z2, then the run becomes a spinor."""
    eg = feo_basis.doublets(2)[1]
    v = np.real(doublet_seed(feo_basis, 2, eg, 0.0))
    seed = np.asarray(seed_occupations(
        feo_calculation, {atom: ([1.0] * 5, [1.0, 0, 0, 0, 0], complete_orbitals(v))
                          for atom in FE}))
    keys = seed_operations(feo_calculation, seed)
    kept = _system(FEO).with_kept_operations(keys)
    assert kept.symmetry_group().nsym == 4
    with pytest.warns(RuntimeWarning, match="not operations of this run's group"):
        kept.with_spin(4).symmetry_group()


def test_the_charge_quadrupole_is_named_by_its_own_label():
    """The key (2, 0, 0) of MomentLabel.NAMES named no label; the quadrupole is (2, 0, 2)."""
    labels = moment_labels(2)
    assert not any(label[:3] == (2, 0, 0) for label in labels)
    x = np.diag([2.0, -1.0, -1.0, 0.0, 0.0])          # traceless, in the z2 and xz, yz
    w = decompose(np.stack([x, 0 * x, 0 * x, x]).astype(complex), 2)
    named = {labels[i][:3] for i in np.flatnonzero(np.abs(w) > 1e-12)}
    assert named <= {(2, 0, 2), (4, 0, 4)}
    assert MomentLabel((2, 0, 2, 0)).name == "charge quadrupole"


# ----------------------------------------------------------------------------
# 1e: the distance of a warm start


def test_ns_distances_is_the_norm_of_the_difference_per_atom():
    setup = _setup([4, 7], noncolin=False)
    a = np.zeros((2, 2, W, W))
    b = a.copy()
    b[1, 1, 0, 0] = 0.3
    b[0, 1, 2, 3] = 0.4
    assert ns_distances(a, b, setup) == {4: 0.0, 7: pytest.approx(0.5, abs=1e-15)}


def test_a_warm_start_carries_its_distance_and_a_cold_start_does_not():
    """AlAs with a U on the As 4p shell, nspin = 1, the cell of test_hubbard_seed.py."""
    from defuqumat.scf.driver import run_scf

    text = (ROOT / "tests" / "data" / "qe" / "alas-ldau.in").read_text().replace(
        "    nosym = .true.\n    noinv = .true.\n", "")
    system = _system(text)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    cold = run_scf(system, pseudos, conv_thr=1e-8)
    assert cold.ns_distance_from_start is None
    # The front doors of 1a and 1b on a result: nspin = 1 and a p shell, which
    # is one triplet at the Td site, so there is no doublet and no reference.
    basis = OrbitalBasis.from_calculation(cold)
    assert [m.dimension for m in basis.multiplets[1]] == [3]
    order = cold.orbital_order(basis)[1]
    assert set(order) == {"each"}
    assert order["each"].fillings[0] == pytest.approx(cold.hubbard_occupations[1][0], abs=1e-12)
    moments = cold.tensor_moments[1]
    assert moments[MomentLabel((0, 0, 0, 0))] > 0
    assert max(abs(w) for label, w in moments.items() if label.p == 1) < 1e-14
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warm = run_scf(system, pseudos, conv_thr=1e-8, starting_ns=cold.ns)
    assert not [w for w in caught if "with_seed_group" in str(w.message)]
    assert set(warm.ns_distance_from_start) == {1}
    assert warm.ns_distance_from_start[1] < 1e-4      # measured 2.0e-5
    # One p orbital pushed: the cubic group does not keep it, and run_scf says so
    # before iteration 1 (REVIEW-CODE.md F7: the wiring, not only the helper).
    lopsided = np.asarray(cold.ns).copy()
    lopsided[0, 0, 0, 0] += 0.2
    with pytest.warns(RuntimeWarning, match="with_seed_group"):
        run_scf(system, pseudos, conv_thr=1e-8, starting_ns=lopsided, max_iterations=1)
    moved = np.asarray(cold.ns).copy()
    moved[0, 0, :3, :3] += 0.05 * np.eye(3)     # kept by the cubic group, so no warning
    pushed = run_scf(system, pseudos, conv_thr=1e-8, starting_ns=moved)
    assert pushed.ns_distance_from_start[1] > warm.ns_distance_from_start[1]
    assert pushed.ns_distance_from_start[1] == pytest.approx(
        float(np.linalg.norm(np.asarray(pushed.ns)[:, 0] - moved[:, 0])), abs=1e-12)
