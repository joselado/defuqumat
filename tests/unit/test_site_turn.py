"""The per-atom turn of Stage 6d, before any SCF (``scf/site_turn.py``).

``notes/spin-orbital/stage6/TURN-DESIGN.md``, "Tests", the part without an SCF:
the partition, the pointwise turn, each block of the torque as the derivative of
its pairing under the operation itself, the zero of the residual torque where the
plan's integral is not zero, the joint stepper on ``-J cos(phi_1 - phi_2)``, the
mixers' history, and every refusal by name.
"""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.forces.torque import rotate_texture
from defuqumat.scf import site_turn
from defuqumat.scf.mixing import AdaptiveMixer, AndersonMixer
from defuqumat.scf.orientation import rotate_ns, rotation_matrix
from defuqumat.scf.site_turn import (
    SiteStepper,
    atom_pairing_torques,
    build_site_weights,
    refuse_turning_sites,
    rotation_field,
    site_frozen_rows,
    site_torques,
    turn_becsum,
    turn_density,
    turn_ns,
    turned_ns_first_order,
    update_mask,
)

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parents[1] / "data" / "qe"


def _system(name):
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.system.builder import build_system

    return build_system(parse_pw_input((DATA / name).read_text()))


@pytest.fixture(scope="module")
def iron():
    system = _system("fe2-canted-nosoc.in")
    grid = (12, 12, 12)
    return system, grid, build_site_weights(system.cell, system.structure, grid, (0, 1))


def _smooth(rng, shape, grid):
    """A random real field with a few low Fourier components, ``shape + grid``."""
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in grid], indexing="ij"))
    field = np.zeros(tuple(shape) + tuple(grid))
    for _ in range(4):
        k = rng.integers(-2, 3, size=3)
        phase = 2 * np.pi * np.tensordot(k, x, axes=1)
        amp = rng.normal(size=tuple(shape) + (1, 1, 1))
        field = field + amp * np.cos(phase + rng.uniform(0, 2 * np.pi))
    return field


# -- the partition --------------------------------------------------------------

def test_the_weights_are_a_periodic_partition_peaked_on_each_atom(iron):
    """Sum one to 1e-12, ``w_a(tau_a) > 1 - 1e-6``, and the same at an image."""
    system, grid, weights = iron
    w = np.asarray(weights.weights)
    np.testing.assert_allclose(w.sum(axis=0), 1.0, atol=1e-12)
    at = np.asarray(weights.at_atoms)
    np.testing.assert_allclose(at.sum(axis=0), 1.0, atol=1e-12)
    assert at[0, 0] > 1 - 1e-6 and at[1, 1] > 1 - 1e-6
    # Atom 0 sits at the origin: the grid point (0,0,0) and its periodic image,
    # the last point of the box plus one, see the same weight; the corner points
    # are all one step from the origin's image.
    assert w[0, 0, 0, 0] > 1 - 1e-6
    np.testing.assert_allclose(w[0, -1, 0, 0], w[0, 1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(w[0, -1, -1, -1], w[0, 1, 1, 1], atol=1e-12)


# -- the turn -------------------------------------------------------------------

def test_the_turn_keeps_n_and_the_length_of_m_and_the_blend_does_not(iron):
    system, grid, weights = iron
    rng = np.random.default_rng(3)
    rho = _smooth(rng, (4,), grid)
    omegas = np.array([[0.0, 0.0, np.pi], [0.0, 0.0, -0.4]])
    turned = np.asarray(turn_density(rho, rotation_field(weights.weights, omegas)))
    np.testing.assert_allclose(turned[0], rho[0], atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(turned[1:], axis=0),
                               np.linalg.norm(rho[1:], axis=0), atol=1e-13)
    # The control: m + w (R - 1) m shortens m in the taper, to zero at w = 1/2
    # and a turn of 180 degrees.
    m = np.array([1.0, 0.0, 0.0])
    blend = m + 0.5 * (rotation_matrix([0.0, 0.0, np.pi]) - np.eye(3)) @ m
    assert np.linalg.norm(blend) < 1e-12


def test_equal_turns_of_every_atom_are_the_global_rotation(iron):
    system, grid, weights = iron
    rng = np.random.default_rng(4)
    rho = _smooth(rng, (4,), grid)
    omega = np.array([0.3, -0.7, 1.1])
    turned = turn_density(rho, rotation_field(weights.weights, np.stack([omega, omega])))
    np.testing.assert_allclose(np.asarray(turned),
                               np.asarray(rotate_texture(rho, rotation_matrix(omega))),
                               atol=1e-13)


def test_becsum_and_ns_turn_rigidly_at_their_atoms_own_vector():
    rng = np.random.default_rng(5)
    becsum = (rng.normal(size=(4, 2, 3, 3)), None)
    omega_at = np.array([[0.2, 0.1, -0.3], [-0.5, 0.4, 0.2]])
    turned = turn_becsum(becsum, ((1, 0), ()), omega_at)
    assert turned[1] is None
    for n, atom in enumerate((1, 0)):
        np.testing.assert_allclose(
            np.asarray(turned[0][:, n]),
            np.asarray(rotate_texture(becsum[0][:, n], rotation_matrix(omega_at[atom]))),
            atol=1e-13)
    ns = rng.normal(size=(4, 2, 3, 3)) + 1j * rng.normal(size=(4, 2, 3, 3))
    out = turn_ns(ns, (1, 0), omega_at)
    np.testing.assert_allclose(out[:, :1], rotate_ns(ns[:, :1], omega_at[1]), atol=1e-14)
    np.testing.assert_allclose(out[:, 1:], rotate_ns(ns[:, 1:], omega_at[0]), atol=1e-14)


# -- the torque -----------------------------------------------------------------

def test_the_grid_torque_is_the_derivative_of_its_pairing_under_the_turn(iron):
    """``site_torques`` against ``jax.jvp`` of ``<B, turn_density(dm)>``, to 1e-12.

    Fails on a wrong sign (twice the value) and on another atom's weight.
    """
    system, grid, weights = iron
    rng = np.random.default_rng(6)
    rho_in, rho_out, v = (_smooth(rng, (4,), grid) for _ in range(3))
    volume = float(system.cell.volume)
    torque = np.asarray(site_torques(weights.weights, rho_in, rho_out, v, volume))
    delta = rho_out - rho_in

    def pairing(omegas):
        turned = turn_density(delta, rotation_field(weights.weights, omegas))
        return volume / delta[0].size * jnp.sum(v[1:4] * turned[1:4])

    direct = np.asarray(jax.jacfwd(pairing)(jnp.zeros((2, 3))))
    assert np.abs(direct).max() > 1e-3
    np.testing.assert_allclose(torque, direct, atol=1e-12 * np.abs(direct).max())


def test_the_becsum_and_ns_torques_split_a_ligand_by_its_weights():
    """The atom blocks through ``at_atoms``: a ligand's share is split, not given away."""
    rng = np.random.default_rng(7)
    nat = 3
    delta = (rng.normal(size=(4, 3, 2, 2)),)
    species_atoms = ((0, 1, 2),)
    blocks = rng.normal(size=(4, 3, 2, 2))

    def deband(becsum):
        return jnp.sum(blocks * becsum[0])

    def pairing(omega_at):
        return deband(turn_becsum(delta, species_atoms, omega_at))

    tau = np.asarray(atom_pairing_torques(pairing, nat, jnp.zeros(()).dtype))
    # Per atom: the derivative of sum D . R(w) db at w = 0 is sum db x D.
    for b in range(nat):
        expect = np.cross(delta[0][1:4, b].reshape(3, -1).T,
                          blocks[1:4, b].reshape(3, -1).T).sum(axis=0)
        np.testing.assert_allclose(tau[b], expect, atol=1e-12)
    at_atoms = np.array([[1.0, 0.0, 0.3], [0.0, 1.0, 0.7]])
    total = at_atoms @ tau
    np.testing.assert_allclose(total[0], tau[0] + 0.3 * tau[2], atol=1e-12)
    # ns: the first-order turn per slot is the exact one to first order.
    ns = rng.normal(size=(4, 2, 3, 3)) + 1j * rng.normal(size=(4, 2, 3, 3))
    omega_at = 1e-6 * rng.normal(size=(nat, 3))
    first = np.asarray(turned_ns_first_order(ns, (2, 0), omega_at))
    exact = turn_ns(ns, (2, 0), omega_at)
    assert np.abs(first - exact).max() < 1e-11


def test_the_residual_torque_is_zero_at_a_fixed_point_and_the_plans_form_is_not(iron):
    """For a field not parallel to m: ``T_a`` of ``m_out = m_in`` is exactly zero."""
    system, grid, weights = iron
    rng = np.random.default_rng(8)
    rho, v = (_smooth(rng, (4,), grid) for _ in range(2))
    volume = float(system.cell.volume)
    zero = np.asarray(site_torques(weights.weights, rho, rho, v, volume))
    assert np.abs(zero).max() == 0.0
    plan = np.asarray(site_torques(weights.weights, 0.0 * rho, rho, v, volume))
    assert np.abs(plan).max() > 1e-2


# -- the step -------------------------------------------------------------------

def _pair_run(start_degrees, stepper, steps=20, j=1.0):
    """Two moments in the xy plane, ``E = -J m1 . m2``; returns the angles."""
    m = np.array([[1.0, 0.0, 0.0],
                  [np.cos(np.radians(start_degrees)), np.sin(np.radians(start_degrees)), 0]])
    angles = []
    for _ in range(steps):
        gradient = np.stack([-j * np.cross(m[0], m[1]), -j * np.cross(m[1], m[0])])
        active = np.array([True, True])
        frozen = site_frozen_rows(m, active)
        step = stepper.propose(gradient, 0.0, frozen, active)
        if step is not None:
            m = np.stack([rotation_matrix(step[a]) @ m[a] for a in range(2)])
        angles.append(np.degrees(np.arccos(np.clip(m[0] @ m[1], -1, 1))))
    return np.array(angles)


@pytest.mark.parametrize("start", [60.0, 120.0, 170.0, 179.0])
def test_the_joint_stepper_closes_a_cosine_from_any_start_within_twenty(start):
    angles = _pair_run(start, SiteStepper(2, trust=0.3))
    assert angles[-1] < 1e-3


def test_the_global_rule_halve_when_the_torque_did_not_fall_stalls_past_90():
    """The control of the overshoot rule: from 170 degrees it has not arrived."""
    stepper = SiteStepper(2, trust=0.3)
    stepper._halve_on = "no-fall"
    angles = _pair_run(170.0, stepper)
    assert angles[-1] > 1.0


def test_the_step_is_bounded_per_atom_and_halves_after_a_sign_change():
    stepper = SiteStepper(3, trust=0.3, first_step=0.05)
    active = np.ones(3, dtype=bool)
    moments = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    frozen = np.zeros((0, 9))
    g = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    first = stepper.propose(g, 0.0, frozen, active)
    assert np.isclose(np.linalg.norm(first, axis=1).max(), 0.05)
    last = np.linalg.norm(first, axis=1).max()
    # The gradient changed sign along the step: the next is at most half of it.
    second = stepper.propose(-3.0 * g, 0.0, frozen, active)
    assert np.linalg.norm(second, axis=1).max() <= 0.5 * last + 1e-15
    for _ in range(20):
        step = stepper.propose(g * 1e3, 0.0, frozen, active)
        assert np.linalg.norm(step, axis=1).max() <= 0.3 + 1e-15
    del moments


def test_a_masked_atom_and_the_frozen_modes_are_never_stepped_along():
    stepper = SiteStepper(3)
    moments = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.05]])
    active = update_mask(np.linalg.norm(moments, axis=1), None, 0.1)
    assert list(active) == [True, True, False]
    frozen = site_frozen_rows(moments, active)
    gradient = np.array([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.4], [9.0, 9.0, 9.0]])
    step = stepper.propose(gradient, 0.0, frozen, active)
    assert np.abs(step[2]).max() == 0.0
    # No turn about an atom's own moment, and no common rotation.
    assert abs(step[0] @ moments[0]) < 1e-15 and abs(step[1] @ moments[1]) < 1e-15
    np.testing.assert_allclose(step[0] + step[1], 0.0, atol=1e-15)
    # The mask dropped, the third atom moves.
    everyone = np.ones(3, dtype=bool)
    step = SiteStepper(3).propose(gradient, 0.0, site_frozen_rows(moments, everyone),
                                  everyone)
    assert np.abs(step[2]).max() > 0.0
    # Hysteresis: back above 1.25 times the threshold only.
    assert not update_mask([1.0, 1.0, 0.11], active, 0.1)[2]
    assert update_mask([1.0, 1.0, 0.13], active, 0.1)[2]


def test_a_spiral_moves_only_the_relative_phases():
    moments = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    active = np.array([True, True])
    frozen = site_frozen_rows(moments, active, phase_only=True)
    step = SiteStepper(2).propose(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, -1.0]]),
                                  0.0, frozen, active)
    np.testing.assert_allclose(step[:, :2], 0.0, atol=1e-15)
    assert abs(step[0, 2] + step[1, 2]) < 1e-15 and abs(step[0, 2]) > 0


def test_no_step_below_the_start_and_none_for_a_zero_gradient():
    stepper = SiteStepper(2, start=1e-3)
    frozen = np.zeros((0, 6))
    assert stepper.propose(np.ones((2, 3)), 1e-2, frozen) is None
    assert stepper.propose(np.zeros((2, 3)), 1e-5, frozen) is None


def test_a_change_of_the_active_set_forgets_the_curvature():
    stepper = SiteStepper(3)
    frozen = np.zeros((0, 9))
    g = np.ones((3, 3))
    stepper.propose(g, 0.0, frozen, np.array([True, True, True]))
    stepper.propose(0.5 * g, 0.0, frozen, np.array([True, True, True]))
    assert stepper.inverse_hessian is not None
    stepper.propose(0.4 * g, 0.0, frozen, np.array([True, True, False]))
    assert stepper.inverse_hessian is None and stepper.radius == stepper.trust


# -- the mixers -----------------------------------------------------------------

def test_anderson_refits_a_turned_history_and_rebuilds_its_gram_matrix():
    rng = np.random.default_rng(9)
    mixer = AndersonMixer(beta=0.3, history=4)
    weights = np.linspace(1.0, 2.0, 12)

    def metric(vector):
        return weights * np.asarray(vector)

    for _ in range(3):
        x, y = rng.normal(size=12), rng.normal(size=12)
        mixer.mix(x, y, fit=metric(y - x))
    turn = rng.normal(size=(12, 12))

    def transform(vector):
        return turn @ np.asarray(vector)

    mixer.rotate_history(transform, refit=metric, isometry=False)
    assert len(mixer._residuals) == 3 and len(mixer._fits) == 3
    for r, f in zip(mixer._residuals, mixer._fits):
        np.testing.assert_allclose(f, metric(r), atol=1e-14)
    assert mixer._gram is None
    x, y = rng.normal(size=12), rng.normal(size=12)
    mixer.mix(x, y, fit=metric(y - x))
    fits = np.array(mixer._fits)
    np.testing.assert_allclose(mixer._gram, fits @ fits.T, atol=1e-12)
    # Without refit, a history holding fit vectors is dropped as before.
    mixer.rotate_history(transform)
    assert not mixer._residuals and not mixer._fits


def test_the_flat_fit_drops_its_gram_matrix_for_a_turn_that_is_not_an_isometry():
    rng = np.random.default_rng(10)
    mixer = AndersonMixer(beta=0.3, history=4)
    for _ in range(3):
        mixer.mix(rng.normal(size=6), rng.normal(size=6))
    assert mixer._gram is not None
    mixer.rotate_history(lambda v: 2.0 * np.asarray(v), isometry=False)
    assert mixer._gram is None and len(mixer._residuals) == 3


def test_elk_s_mixer_keeps_its_steps_and_turns_its_last_residual_on_request():
    rng = np.random.default_rng(11)
    mixer = AdaptiveMixer(beta=0.05)
    for _ in range(3):
        mixer.mix(rng.normal(size=6), rng.normal(size=6))
    betas, previous = mixer._betas.copy(), mixer._previous.copy()
    mixer.rotate_history(lambda v: -np.asarray(v), keep_steps=True)
    np.testing.assert_array_equal(mixer._betas, betas)
    np.testing.assert_array_equal(mixer._previous, -previous)
    # The global turn's call resets, as it always has.
    mixer.rotate_history(lambda v: -np.asarray(v))
    assert mixer._betas is None


# -- the refusals ---------------------------------------------------------------

def _calc(**over):
    from defuqumat.xc.functional import get_functional

    system = SimpleNamespace(
        structure=SimpleNamespace(nat=2), nosym=True, lspinorb=False, soc_scale=1.0,
        nosource=False, spiral=False,
        local_moments=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    for key in ("nosym", "lspinorb", "nosource", "local_moments"):
        if key in over:
            setattr(system, key, over.pop(key))
    calc = SimpleNamespace(
        system=system, noncolin=True, nspin_mag=4, magnetic_field=None,
        is_hubbard=False, hubbard=None, is_paw=False,
        functional=get_functional(over.pop("functional", "pz")),
        noncollinear_gga="kubler", quantization_axis=None, berry_field=None)
    for key, value in over.items():
        setattr(calc, key, value)
    return calc


def _refuse(calc, **over):
    options = dict(mixing_mode="anderson", scf_solver="mixing", mixing_space=None,
                   rotate_moments=False, pools=None, atoms=True)
    options.update(over)
    return refuse_turning_sites(calc, **options)


def test_the_plain_case_is_admitted_and_names_its_atoms():
    assert _refuse(_calc()) == (0, 1)
    assert _refuse(_calc(), atoms=[1, 0]) == (0, 1)


@pytest.mark.parametrize("calc,over,error,match", [
    (dict(noncolin=False), {}, ValueError, "noncollinear"),
    (dict(nspin_mag=2), {}, ValueError, "noncollinear"),
    (dict(local_moments=np.array([[1.0, 0, 0], [0, 0, 0]])), {}, ValueError,
     "at least two"),
    ({}, dict(atoms=[0]), ValueError, "at least two"),
    ({}, dict(atoms=[0, 5]), ValueError, "the cell has 2"),
    ({}, dict(rotate_moments=True), ValueError, "two steppers"),
    (dict(lspinorb=True), {}, NotImplementedError, "spin-orbit"),
    (dict(magnetic_field=object()), {}, NotImplementedError, "magnetic field"),
    (dict(is_hubbard=True, hubbard=SimpleNamespace(constraints=object())), {},
     NotImplementedError, "constraint on ns"),
    (dict(nosource=True), {}, NotImplementedError, "nosource"),
    (dict(functional="tb09"), {}, NotImplementedError, "meta-GGA"),
    (dict(functional="pbe", quantization_axis=(0.0, 0.0, 1.0)), {},
     NotImplementedError, "signed axis"),
    (dict(nosym=False), {}, ValueError, "nosym"),
    (dict(berry_field=object()), {}, NotImplementedError, "lelfield"),
    ({}, dict(mixing_mode="robust"), NotImplementedError, "robust"),
    ({}, dict(scf_solver="newton-krylov"), NotImplementedError, "residual solver"),
    ({}, dict(mixing_space="g"), NotImplementedError, "mixing_space"),
    ({}, dict(pools=SimpleNamespace(size=2)), NotImplementedError, "pools"),
    ({}, dict(history="keep"), ValueError, "site_turn_history"),
])
def test_every_refusal_fires_by_name(calc, over, error, match):
    with pytest.raises(error, match=match):
        _refuse(_calc(**calc), **over)


def test_a_parallel_start_under_lsda_and_grad_m_are_admitted():
    """The axis guard tests the functional and the branch, not the axis alone."""
    _refuse(_calc(quantization_axis=(0.0, 0.0, 1.0)))
    _refuse(_calc(functional="pbe", noncollinear_gga="grad_m",
                  quantization_axis=(0.0, 0.0, 1.0)))


def test_the_sign_constant_is_one():
    assert site_turn.TURN_SIGN == 1.0


def test_the_options_reach_run_scf_through_the_calculator():
    """``SHARED_OPTIONS`` and ``SCF_ONLY_OPTIONS`` name them, and ``run_scf`` takes them."""
    import inspect

    from defuqumat.calculator import SCF_ONLY_OPTIONS, SHARED_OPTIONS
    from defuqumat.scf.driver import run_scf

    names = {"turn_sites", "site_torque_conv_thr", "site_turn_trust", "site_turn_start",
             "site_moment_min", "site_turn_width", "site_turn_history"}
    parameters = inspect.signature(run_scf).parameters
    assert names <= SHARED_OPTIONS and names <= SCF_ONLY_OPTIONS
    assert names <= set(parameters)
    assert parameters["turn_sites"].default is False


# -- what the driver steps on: the projected gradient ------------------------

def test_the_projected_gradient_is_minus_the_torque_and_its_step_closes_the_pair():
    """The driver's sign: ``dE/dw = -T``, and the step along it lowers ``-J m1 . m2``.

    The torque is the one the code computes, ``T_a = (m_out - m_in) x B`` for an
    exchange field ``B = -J m_other`` on atom ``a`` with the output along the
    field; the stepper's first step must turn the pair towards parallel.
    """
    from defuqumat.scf.site_turn import projected_gradient

    m = np.array([[1.0, 0.0, 0.0],
                  [np.cos(np.radians(70.0)), np.sin(np.radians(70.0)), 0.0]])
    j = 0.05
    fields = np.stack([-j * m[1], -j * m[0]])
    outputs = np.stack([m[0] + 0.1 * (-fields[0] / j - m[0]),
                        m[1] + 0.1 * (-fields[1] / j - m[1])])
    torques = np.cross(outputs - m, fields)
    gradient, frozen, active, largest = projected_gradient(torques, m, None, 0.1)
    assert active.all() and largest > 0.0
    np.testing.assert_allclose(gradient[:, 2], -torques[:, 2], atol=1e-15)
    step = SiteStepper(2).propose(gradient, 0.0, frozen, active)
    turned = np.stack([rotation_matrix(step[a]) @ m[a] for a in range(2)])
    assert -j * turned[0] @ turned[1] < -j * m[0] @ m[1]


def test_the_projected_gradient_masks_a_small_moment():
    from defuqumat.scf.site_turn import projected_gradient

    m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.03, 0.0]])
    torques = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -0.5], [5.0, 0.0, 5.0]])
    gradient, frozen, active, largest = projected_gradient(torques, m, None, 0.1)
    assert list(active) == [True, True, False]
    assert np.abs(gradient[2]).max() == 0.0
    assert largest < 1.0
    _, _, none, _ = projected_gradient(torques, m, None, 10.0)
    assert not none.any()


def test_run_scf_reaches_the_guard_before_the_loop():
    """The wiring: ``run_scf(turn_sites=True)`` on one hydrogen atom refuses by name.

    The cheapest noncollinear cell, with one atom; nothing is diagonalised.
    """
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import run_scf

    system = _system("h-atom-noncolin.in")
    pseudos = tuple(read_upf(DATA.parent / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    with pytest.raises(ValueError, match="at least two turned atoms"):
        run_scf(system, pseudos, turn_sites=True, max_iterations=1)


# -- the second read: the bound, the settings, the stop ----------------------

def test_the_bound_is_per_atom_and_reaches_the_trust_on_unequal_atoms():
    """Grown to the radius, the largest per-atom step equals the trust exactly.

    A bound on the norm of the whole vector would leave every atom of three
    unequal ones below it, which the old test (``<= trust``) could not see.
    """
    stepper = SiteStepper(3, trust=0.3, first_step=0.05)
    g = np.array([[0.0, 0.0, 3.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
    frozen = np.zeros((0, 9))
    for _ in range(8):
        step = stepper.propose(g, 0.0, frozen)
    norms = np.linalg.norm(step, axis=1)
    assert abs(norms.max() - 0.3) < 1e-15
    assert np.linalg.norm(step) > 0.3


def test_the_width_and_the_trust_must_be_positive(iron):
    system, grid, _ = iron
    with pytest.raises(ValueError, match="site_turn_width"):
        build_site_weights(system.cell, system.structure, grid, (0, 1), width=0.0)
    with pytest.raises(ValueError, match="site_turn_trust"):
        SiteStepper(2, trust=0.0)


def test_the_default_torque_stop_follows_conv_thr():
    from defuqumat.scf.site_turn import resolve_site_torque_conv_thr

    assert resolve_site_torque_conv_thr(None, 1e-10) == pytest.approx(1e-5)
    assert resolve_site_torque_conv_thr(2e-7, 1e-10) == 2e-7
    with pytest.raises(ValueError, match="positive"):
        resolve_site_torque_conv_thr(0.0, 1e-10)


def test_a_low_own_weight_in_a_paw_sphere_warns(monkeypatch):
    from defuqumat.scf.site_turn import SiteTurn

    turn = SiteTurn.__new__(SiteTurn)
    monkeypatch.setattr(SiteTurn, "paw_sphere_weights", lambda self: {0: 0.5, 1: 0.99})
    with pytest.warns(RuntimeWarning, match="atom\\(s\\) \\[0\\]"):
        assert turn.warn_on_paw_spheres() == {0: 0.5, 1: 0.99}


def test_the_history_turn_refuses_a_mixer_layout_in_g():
    """The backstop behind the guard of ``mixing_space = 'g'``."""
    from defuqumat.scf.driver import _turn_sites

    mixer = AndersonMixer(beta=0.3)
    mixer.layout = object()
    stub = SimpleNamespace(turn=lambda rho, b, ns, step: (rho, b, ns), slot_atoms=())
    with pytest.raises(NotImplementedError, match="mixing_space"):
        _turn_sites(stub, np.zeros((2, 3)), mixer, np.zeros((4, 2, 2, 2)), (), None,
                    "rotate")


def _hydrogen_spiral():
    from defuqumat.pseudo import read_upf

    system = _system("h2-chain-spiral.in")
    return system, tuple(read_upf(DATA.parent / "pseudo" / s.pseudo_file)
                         for s in system.structure.species)


def test_the_torque_stop_holds_and_releases_a_run():
    """The stop of the driver reads the torque against its threshold.

    One hydrogen spiral from atoms, ``conv_thr`` so loose that ``dr2`` meets it at
    the first iteration: with a threshold of 1e3 Ry/rad the run stops there, with
    1e-12 it does not, and the default ``sqrt(conv_thr)`` = 10 stops it.
    """
    from defuqumat.scf.driver import run_scf

    system, pseudos = _hydrogen_spiral()
    common = dict(turn_sites=True, conv_thr=1e2, max_iterations=2, site_turn_start=0.0)
    loose = run_scf(system, pseudos, site_torque_conv_thr=1e3, **common)
    assert loose.converged and len(loose.history) == 1
    assert loose.history[0]["site_torque_max"] > 1e-12
    with pytest.warns(RuntimeWarning, match="without converging"):
        tight = run_scf(system, pseudos, site_torque_conv_thr=1e-12, **common)
    assert not tight.converged and len(tight.history) == 2
    default = run_scf(system, pseudos, **common)
    assert default.converged and len(default.history) == 1
