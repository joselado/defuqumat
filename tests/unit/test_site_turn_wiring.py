"""The driver's half of the per-atom turn, without an SCF (Stage 6d, the gate).

Ported from ``notes/spin-orbital/stage6/review_turn/wiring.py`` of the second read:
``SiteTurn`` and ``_turn_sites`` are called on synthetic fields over two real
``Calculation`` setups, the iron pair (ultrasoft ``becsum``) and the hydrogen
spiral with a U (a spinor ``ns``), each a module fixture of a few seconds and no
diagonalisation. What they hold, each against a route that shares no code with it:

* the history under the default ``rho_ddot`` fit, built by ``_mix`` itself: a zero
  step keeps every entry and recomputes each fit vector equal to the one ``_mix``
  stored (the unpacking against the packing); equal steps of every atom turn every
  block of every stored input and residual, ``becsum`` and ``ns`` included, by the
  global rotation; ``'drop'`` empties it; Elk's mixer keeps its steps;
* the projection: a one-atom turn leaves nothing outside the dense list;
* the PAW share of ``SiteTurn.torques`` on the aluminium PAW pair (only its
  ``becsum`` layout and ``_paw_deband`` are used, with four synthetic channels),
  against a central difference of ``deband`` of the ``becsum`` that
  ``SiteTurn.turn`` turns, every atom and axis, and with one turned atom;
* the Hubbard share of ``SiteTurn.torques`` against a central difference of the
  pairing of the ``ns`` that ``SiteTurn.turn`` itself turns, every atom and axis,
  and with one turned atom, the other then a ligand whose share must land on it.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.basis.fft import g_to_r
from defuqumat.forces.torque import rotate_texture
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from functools import partial

from defuqumat.scf.driver import (
    Calculation,
    _mix,
    _ns_dtypes,
    _pack_ns,
    _paw_deband,
    _rho_ddot_metric,
    _turn_sites,
)
from defuqumat.scf.mixing import AdaptiveMixer, AndersonMixer
from defuqumat.scf.orientation import rotate_ns, rotation_matrix
from defuqumat.scf.site_turn import SiteTurn
from defuqumat.system import build_system

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parents[1] / "data"


def _calculation(name, extra=""):
    system = build_system(parse_pw_input((DATA / "qe" / name).read_text() + extra))
    pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    return Calculation(system, pseudos)


@pytest.fixture(scope="module")
def iron():
    return _calculation("fe2-canted-nosoc.in")


@pytest.fixture(scope="module")
def paw_pair():
    """The cheapest PAW cell with two atoms; the share needs only its layout."""
    return _calculation("al2-metal-paw.in")


@pytest.fixture(scope="module")
def spiral_u():
    return _calculation("h2-chain-spiral.in", extra="HUBBARD {atomic}\nU H-1s 4.0\n")


def _smooth(calculation, rng, scale=1.0):
    """A real four-channel field with every coefficient on the dense list."""
    dense = calculation.basis.dense
    grid = tuple(int(n) for n in dense.grid)
    n = len(np.asarray(dense.fft_index))
    c = (rng.normal(size=(4, n)) + 1j * rng.normal(size=(4, n))) / np.sqrt(n)
    field = np.array(np.real(np.asarray(
        g_to_r(jnp.asarray(c), jnp.asarray(dense.fft_index), grid))))
    field[0] += 1.0
    return scale * field


def _becsum(calculation, rng):
    out = []
    for channels in calculation.species_channels:
        if channels is None:
            out.append(None)
            continue
        nat_t, nh = np.shape(channels)
        b = rng.normal(size=(4, nat_t, nh, nh))
        out.append(b + np.swapaxes(b, -1, -2))
    return tuple(out)


def _blocks(vector, rho_shape, becsum_shapes):
    head = int(np.prod(rho_shape))
    blocks = [vector[:head].reshape(rho_shape)]
    offset = head
    for shape in becsum_shapes:
        if shape is None:
            continue
        size = int(np.prod(shape))
        blocks.append(vector[offset:offset + size].reshape(shape))
        offset += size
    return blocks, offset


def _iron_history(iron, rng):
    mixer = AndersonMixer(beta=0.3, history=8)
    mixer.metric = _rho_ddot_metric(iron)
    rho = _smooth(iron, rng)
    becsum = _becsum(iron, rng)
    for _ in range(8):
        rho_out = rho + 0.02 * _smooth(iron, rng)
        becsum_out = tuple(None if b is None else b + 0.05 * rng.normal(size=b.shape)
                           for b in becsum)
        mixed = _mix(mixer, jnp.asarray(rho), jnp.asarray(rho_out), becsum, becsum_out)
        rho = np.asarray(mixed[0])
        becsum = tuple(None if b is None else np.asarray(b) for b in mixed[1])
    return mixer, rho, becsum


def test_a_zero_step_refits_the_history_to_the_vectors_mix_stored(iron):
    mixer, rho, becsum = _iron_history(iron, np.random.default_rng(1))
    fits = [f.copy() for f in mixer._fits]
    densities = [d.copy() for d in mixer._densities]
    _turn_sites(SiteTurn(iron, (0, 1)), np.zeros((2, 3)), mixer, jnp.asarray(rho),
                becsum, None, "rotate")
    assert len(mixer._fits) == len(fits) == len(mixer._residuals) == 8
    for a, b in zip(mixer._fits, fits):
        assert np.abs(a - b).max() <= 1e-12 * np.abs(b).max()
    for a, b in zip(mixer._densities, densities):
        assert np.abs(a - b).max() < 1e-13
    assert mixer._gram is None


def test_equal_steps_turn_every_block_of_the_history_by_the_global_rotation(iron):
    mixer, rho, becsum = _iron_history(iron, np.random.default_rng(2))
    rho_shape = rho.shape
    becsum_shapes = [None if b is None else b.shape for b in becsum]
    before = [v.copy() for v in mixer._densities + mixer._residuals]
    omega = np.array([0.2, -0.1, 0.25])
    turned, becsum_turned, _ = _turn_sites(
        SiteTurn(iron, (0, 1)), np.stack([omega, omega]), mixer, jnp.asarray(rho),
        becsum, None, "rotate")
    rotation = rotation_matrix(omega)
    for new, old in zip(mixer._densities + mixer._residuals, before):
        for a, b in zip(_blocks(new, rho_shape, becsum_shapes)[0],
                        _blocks(old, rho_shape, becsum_shapes)[0]):
            expect = np.asarray(rotate_texture(b, rotation))
            assert np.abs(a - expect).max() <= 1e-12 * np.abs(expect).max()
    np.testing.assert_allclose(np.asarray(turned),
                               np.asarray(rotate_texture(rho, rotation)), atol=1e-12)
    for a, b in zip(becsum_turned, becsum):
        if b is not None:
            np.testing.assert_allclose(np.asarray(a),
                                       np.asarray(rotate_texture(b, rotation)), atol=1e-12)
    for fit, residual in zip(mixer._fits, mixer._residuals):
        expect = np.asarray(mixer.metric(
            jnp.asarray(_blocks(residual, rho_shape, becsum_shapes)[0][0]), None, None))
        assert np.abs(fit - expect).max() <= 1e-12 * np.abs(expect).max()


def test_drop_empties_the_history_and_elk_keeps_its_steps(iron):
    rng = np.random.default_rng(3)
    mixer, rho, becsum = _iron_history(iron, rng)
    turn = SiteTurn(iron, (0, 1))
    step = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])
    _turn_sites(turn, step, mixer, jnp.asarray(rho), becsum, None, "drop")
    assert not mixer._residuals and not mixer._fits
    elk = AdaptiveMixer(beta=0.05)
    for _ in range(3):
        _mix(elk, jnp.asarray(rho), jnp.asarray(rho + 0.02 * _smooth(iron, rng)),
             becsum, becsum)
    betas, previous = elk._betas.copy(), elk._previous.copy()
    omega = np.array([0.2, -0.1, 0.25])
    _turn_sites(turn, np.stack([omega, omega]), elk, jnp.asarray(rho), becsum, None,
                "rotate")
    np.testing.assert_array_equal(elk._betas, betas)
    becsum_shapes = [None if b is None else b.shape for b in becsum]
    for a, b in zip(_blocks(elk._previous, rho.shape, becsum_shapes)[0],
                    _blocks(previous, rho.shape, becsum_shapes)[0]):
        np.testing.assert_allclose(
            a, np.asarray(rotate_texture(b, rotation_matrix(omega))), atol=1e-12)


def test_a_one_atom_turn_leaves_nothing_outside_the_dense_list(iron):
    rho = _smooth(iron, np.random.default_rng(4))
    turn = SiteTurn(iron, (0, 1))
    one = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3]])
    change = np.asarray(turn.turn_grid(jnp.asarray(rho), one)) - rho
    box = np.fft.fftn(change[1:], axes=(-3, -2, -1)).reshape(3, -1)
    outside = np.ones(box.shape[1], dtype=bool)
    outside[np.asarray(iron.basis.dense.fft_index)] = False
    assert np.abs(box[:, ~outside]).max() > 1e-3
    assert np.abs(box[:, outside]).max() <= 1e-12 * np.abs(box[:, ~outside]).max()


def _hubbard_share(calculation, atoms, rng):
    """``(torque, central difference)`` of the Hubbard share through ``SiteTurn``."""
    turn = SiteTurn(calculation, atoms)
    rho, v = _smooth(calculation, rng), _smooth(calculation, rng)
    shape = np.shape(calculation.starting_ns())
    n_in = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    n_out = n_in + rng.normal(size=shape) + 1j * rng.normal(size=shape)
    v_ns = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    torque = turn.torques(rho, rho, v, ns_in=jnp.asarray(n_in), ns_out=jnp.asarray(n_out),
                          v_ns=jnp.asarray(v_ns))
    delta = jnp.asarray(n_out - n_in)

    def energy(omegas):
        turned = np.asarray(turn.turn(rho, (), delta, omegas)[2])
        return float(np.real(np.sum(turned * v_ns)))

    h = 1e-4
    difference = np.zeros((len(atoms), 3))
    for a in range(len(atoms)):
        for c in range(3):
            plus = np.zeros((len(atoms), 3))
            plus[a, c] = h
            difference[a, c] = (energy(plus) - energy(-plus)) / (2 * h)
    return np.asarray(torque), difference


def test_the_hubbard_share_is_the_derivative_of_its_turned_pairing(spiral_u):
    """Every atom and axis; the grid part is zero since ``rho_out = rho_in``."""
    torque, difference = _hubbard_share(spiral_u, (0, 1), np.random.default_rng(5))
    assert np.abs(difference).max() > 1e-2
    # Measured 2026-12-01 in the second read: 1.7e-9 relative, the truncation at h = 1e-4.
    assert np.abs(torque - difference).max() <= 1e-6 * np.abs(difference).max()


def test_a_ligand_s_hubbard_share_lands_on_the_turned_atom(spiral_u):
    """One turned atom: the other is a ligand with ``w_0(tau_1) = 1``."""
    torque, difference = _hubbard_share(spiral_u, (0,), np.random.default_rng(6))
    assert torque.shape == (1, 3)
    assert np.abs(torque - difference).max() <= 1e-6 * np.abs(difference).max()


def test_equal_phase_steps_turn_the_spinor_ns_of_the_history(spiral_u):
    """The spiral's layout with a complex ``ns``: every ``ns`` block is ``rotate_ns``."""
    rng = np.random.default_rng(7)
    turn = SiteTurn(spiral_u, (0, 1))
    mixer = AndersonMixer(beta=0.3, history=8)
    mixer.metric = _rho_ddot_metric(spiral_u)
    rho = np.asarray(turn.project(jnp.asarray(_smooth(spiral_u, rng))))
    shape = np.shape(spiral_u.starting_ns())
    ns = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    for _ in range(5):
        rho_out = rho + 0.02 * np.asarray(turn.project(jnp.asarray(_smooth(spiral_u, rng))))
        ns_out = ns + 0.05 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        mixed = _mix(mixer, jnp.asarray(rho), jnp.asarray(rho_out), (), (),
                     jnp.asarray(ns), jnp.asarray(ns_out))
        rho, ns = np.asarray(mixed[0]), np.asarray(mixed[2])
    fits = [f.copy() for f in mixer._fits]
    _turn_sites(turn, np.zeros((2, 3)), mixer, jnp.asarray(rho), (), jnp.asarray(ns),
                "rotate")
    for a, b in zip(mixer._fits, fits):
        assert np.abs(a - b).max() <= 1e-12 * np.abs(b).max()
    before = [v.copy() for v in mixer._densities + mixer._residuals]
    omega = np.array([0.0, 0.0, 0.4])
    _, _, ns_turned = _turn_sites(turn, np.stack([omega, omega]), mixer,
                                  jnp.asarray(rho), (), jnp.asarray(ns), "rotate")
    dtype, real = _ns_dtypes(ns)
    head = int(np.prod(rho.shape))
    for new, old in zip(mixer._densities + mixer._residuals, before):
        old_ns = np.ascontiguousarray(old[head:], dtype=real).view(dtype).reshape(shape)
        expect = _pack_ns(rotate_ns(old_ns, omega), dtype, real)
        assert np.abs(new[head:] - expect).max() <= 1e-12 * np.abs(expect).max()
        expect_rho = np.asarray(rotate_texture(old[:head].reshape(rho.shape),
                                               rotation_matrix(omega)))
        assert np.abs(new[:head].reshape(rho.shape) - expect_rho).max() <= 1e-12 * np.abs(
            expect_rho).max()
    np.testing.assert_allclose(np.asarray(ns_turned), rotate_ns(ns, omega), atol=1e-12)


def _paw_share(calculation, atoms, rng):
    """``(torque, central difference)`` of the PAW share through ``SiteTurn``."""
    turn = SiteTurn(calculation, atoms)
    rho, v = _smooth(calculation, rng), _smooth(calculation, rng)
    augmentation = calculation.augmentation
    nkb = max(augmentation.channel_offsets) + max(
        np.shape(c)[-1] for c in calculation.species_channels if c is not None)
    ddd = rng.normal(size=(4, nkb, nkb))
    deband = partial(_paw_deband, jnp.asarray(ddd + np.swapaxes(ddd, -1, -2)), augmentation)
    b_in = _becsum(calculation, rng)
    b_out = tuple(None if b is None else b + rng.normal(size=b.shape) for b in b_in)
    torque = turn.torques(rho, rho, v, becsum_in=b_in, becsum_out=b_out, deband=deband)
    delta = tuple(None if a is None else b - a for a, b in zip(b_in, b_out))

    def energy(omegas):
        return float(deband(tuple(turn.turn(rho, delta, None, omegas)[1])))

    h = 1e-4
    difference = np.zeros((len(atoms), 3))
    for a in range(len(atoms)):
        for c in range(3):
            plus = np.zeros((len(atoms), 3))
            plus[a, c] = h
            difference[a, c] = (energy(plus) - energy(-plus)) / (2 * h)
    return np.asarray(torque), difference


def test_the_paw_share_is_the_derivative_of_its_turned_pairing(paw_pair):
    torque, difference = _paw_share(paw_pair, (0, 1), np.random.default_rng(8))
    assert np.abs(difference).max() > 1e-2
    # Measured 2026-12-01 in the second read on the PAW oxygen chain: 1.7e-9 relative.
    assert np.abs(torque - difference).max() <= 1e-6 * np.abs(difference).max()


def test_a_ligand_s_paw_share_lands_on_the_turned_atom(paw_pair):
    torque, difference = _paw_share(paw_pair, (0,), np.random.default_rng(9))
    assert np.abs(torque - difference).max() <= 1e-6 * np.abs(difference).max()
