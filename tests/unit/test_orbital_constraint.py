"""Holding an orbital order in a collinear DFT+U run: the penalty, its potential, the guards.

Stage 2 of ``plans/spin-orbital-model.md``, with the design of
``notes/spin-orbital/stage2/DESIGN.md`` (unit checks 1 to 5). No SCF here: the
cell is FeO of the guide (ultrasoft, rhombohedral antiferromagnet, U on Fe 3d),
built as a ``Calculation`` and never run, and the occupation matrices are those
of the Stage 1.0 record (``notes/spin-orbital/stage1/four_k2_{b,c}.npz``). Each
check could fail:

* the potential is compared with ``lambda w Gamma`` written by hand and with a
  finite difference of the penalty, and an ``ns`` off the target is used, since
  on the target the right potential is zero;
* the read-out is compared with ``sin`` and ``cos`` of the angle of a doublet
  seed, which shares no code with the rows;
* every refusal is matched on a text only the new guard has, beside the
  neighbouring case that passes.

The SCF-level checks are ``tests/regression/test_feo_held_orbital.py``. The file
builds four FeO calculations and the spinor cell of ``test_sibling_refusals.py``, so the compiled code is
dropped after each test.
"""

from __future__ import annotations

import copy
import dataclasses
import warnings
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.hubbard.energy import coefficients_from_setup, hubbard_energy, hubbard_potential
from defuqumat.hubbard.ftm import (
    CollinearConstraint,
    build_constraints,
    collinear_constraint_energy,
    measured_moments,
    orbital_constraint_entries,
    orbital_constraint_records,
    require_kept_targets,
)
from defuqumat.hubbard.occupations import build_ns_symmetry, ns_block_from_orbitals
from defuqumat.hubbard.orbitals import OrbitalBasis, doublet_seed
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import Calculation, _refuse_robust
from defuqumat.system.builder import build_system
from defuqumat.system.symmetry import subgroup

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
FEO = (ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in").read_text()
FEO_NOSYM = FEO.replace("nspin=2,", "nspin=2, nosym=.true.,")
RECORD = ROOT / "notes" / "spin-orbital" / "stage1"
CUBIC = np.diag([1.0, 0.0, 0.0, 1.0, 0.0])
FE1, FE2 = 2, 3
T2G = 0            # the t2g-derived doublet of the cubic reference (multiplet 0)
NAMES = ["O", "Fe1", "Fe2"]


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


def _calculation(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


@pytest.fixture(scope="module")
def feo():
    """FeO under ``nosym``, no constraint."""
    return _calculation(FEO_NOSYM)


@pytest.fixture(scope="module")
def basis():
    return OrbitalBasis.build(build_system(parse_pw_input(FEO)), {FE1: 2, FE2: 2},
                              {FE1: CUBIC, FE2: CUBIC})


@pytest.fixture(scope="module")
def held(feo, basis):
    """FeO under ``nosym`` holding the doublet at 25 degrees on both irons, lambda 0.7 Ry."""
    entries = orbital_constraint_entries(
        feo, basis, {FE1: (T2G, np.radians(25.0)), FE2: (T2G, np.radians(25.0))},
        penalty=0.7)
    system = feo.system.with_orbital_constraints(entries)
    return Calculation(system, feo.pseudos)


def _random_ns(rng, nslot=2, width=5):
    ns = rng.normal(size=(2, nslot, width, width))
    return 0.5 * (ns + np.swapaxes(ns, -1, -2))


def _record(name):
    return np.load(RECORD / f"four_k2_{name}.npz")["ns"]


# ----------------------------------------------------------------------------
# 1 to 3: the potential, the gradient, the channel


def test_the_channel_is_the_minority_of_each_atom(held):
    entries = held.system.hubbard.orbital_constraints
    spins = {int(entry[0]): entry[1] for entry in entries}
    # Fe1 starts with its majority up and Fe2 down (starting_magnetization +-0.5)
    assert spins == {FE1: 1, FE2: 0}
    constraint = held.hubbard.constraints
    assert isinstance(constraint, CollinearConstraint)
    assert constraint.slot == (0, 1)


def test_the_collinear_potential_is_not_zero_and_is_lambda_w_gamma(feo, held):
    """``hubbard_potential`` with and without the constraint, on an ``ns`` off the target."""
    rng = np.random.default_rng(3)
    ns = jnp.asarray(_random_ns(rng))
    constraint = held.hubbard.constraints
    free = coefficients_from_setup(feo.hubbard)
    coefficients = coefficients_from_setup(held.hubbard)
    difference = np.asarray(hubbard_potential(ns, coefficients) - hubbard_potential(ns, free))
    expected = np.zeros_like(difference)
    for c, slot in enumerate(constraint.slot):
        w = float(np.sum(constraint.gamma[c] * np.asarray(ns)[:, slot]))
        assert abs(w) > 0.1                                   # off the target
        expected[:, slot] += 0.7 * w * constraint.gamma[c]
        spin = 1 - slot                                       # Fe1 minority 1, Fe2 minority 0
        block = difference[spin, slot]
        np.testing.assert_allclose(np.linalg.norm(block), np.sqrt(2.0) * 0.7 * abs(w),
                                   rtol=1e-13)
        assert np.abs(difference[1 - spin, slot]).max() == 0.0
    np.testing.assert_allclose(difference, expected, atol=1e-14)
    assert np.abs(difference).max() > 0.05

    # through the Calculation: eth unchanged, v_ns and HubbardTerm.vns moved
    eth_free, v_free, terms_free = feo.hubbard_terms(ns)
    eth_held, v_held, terms_held = held.hubbard_terms(ns)
    assert float(eth_held) == float(eth_free)
    np.testing.assert_allclose(np.asarray(v_held - v_free), expected, atol=1e-14)
    moved = max(float(jnp.abs(a.vns - b.vns).max()) for a, b in zip(terms_held, terms_free))
    assert moved > 0.05
    for term in terms_held:
        vns = np.asarray(term.vns)
        assert not np.iscomplexobj(vns)
        np.testing.assert_allclose(vns, vns.T, atol=1e-14)

    # on the target the potential is zero, which is right
    on_target = np.zeros((2, 2, 5, 5))
    for atom, spin, a, b, theta, lam, length in held.system.hubbard.orbital_constraints:
        slot = [FE1, FE2].index(int(atom))
        v = np.cos(theta / 2) * np.asarray(a) + np.sin(theta / 2) * np.asarray(b)
        on_target[spin, slot] = np.outer(v, v)
    zero = hubbard_potential(jnp.asarray(on_target), coefficients) - hubbard_potential(
        jnp.asarray(on_target), free)
    assert float(jnp.abs(zero).max()) < 1e-14


def test_the_potential_crosses_jit(held):
    """The constraint is a pytree beside the closed-over coefficients, so it compiles."""
    coefficients = coefficients_from_setup(held.hubbard)
    ns = jnp.asarray(_random_ns(np.random.default_rng(4)))
    eager = hubbard_potential(ns, coefficients)
    compiled = jax.jit(lambda x: hubbard_potential(x, coefficients))(ns)
    np.testing.assert_allclose(np.asarray(compiled), np.asarray(eager), atol=1e-14)
    traced = jax.jit(collinear_constraint_energy)(ns, held.hubbard.constraints)
    assert abs(float(traced) - float(collinear_constraint_energy(ns, held.hubbard.constraints))) < 1e-14


def test_the_gradient_is_symmetric_and_a_finite_difference(held, basis):
    constraint = held.hubbard.constraints
    rng = np.random.default_rng(7)
    ns = _random_ns(rng)
    grad = np.asarray(jax.grad(collinear_constraint_energy)(jnp.asarray(ns), constraint))
    assert grad.dtype == np.float64
    np.testing.assert_allclose(grad, np.swapaxes(grad, -1, -2), atol=1e-14)
    d = _random_ns(rng)
    eps = 1e-5
    plus = float(collinear_constraint_energy(jnp.asarray(ns + eps * d), constraint))
    minus = float(collinear_constraint_energy(jnp.asarray(ns - eps * d), constraint))
    np.testing.assert_allclose((plus - minus) / (2 * eps), float(np.sum(grad * d)), rtol=1e-8)

    # The record of why Gamma_x is written out: 2 N01 gives the same tau^x on a
    # symmetric block, and a gradient 2 a b^T whose antisymmetric part has norm sqrt 2.
    b2 = basis.doublet_vectors(FE2, T2G)
    a, b = b2.T

    def naive(block):
        n = jnp.asarray(b2).T @ block @ jnp.asarray(b2)
        return 2.0 * n[0, 1]

    g = np.asarray(jax.grad(naive)(jnp.asarray(ns[0, 1])))
    np.testing.assert_allclose(np.linalg.norm(0.5 * (g - g.T)), np.sqrt(2.0), rtol=1e-13)
    gamma_x = np.outer(a, b) + np.outer(b, a)
    np.testing.assert_allclose(float(naive(jnp.asarray(ns[0, 1]))),
                               float(np.sum(gamma_x * ns[0, 1])), atol=1e-14)


# ----------------------------------------------------------------------------
# 4: the values and the verdict


@pytest.mark.parametrize("theta0", [0.0, 25.0, 170.0])
def test_tau_perp_and_tau_par_are_sin_and_cos_on_doublet_seeds(feo, basis, theta0):
    entries = orbital_constraint_entries(
        feo, basis, {FE1: (T2G, np.radians(theta0))}, penalty=0.5, length=0.8)
    constraint = build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=entries, nspin=2)
    for theta in (0.0, 25.0, 115.0, 205.0, 300.0):
        v = np.real(doublet_seed(basis, FE1, T2G, np.radians(theta)))
        ns = np.zeros((2, 2, 5, 5))
        ns[1, 0] = np.real(ns_block_from_orbitals(v, [1.0]))
        ns[0, 0] = np.eye(5)
        (record,) = orbital_constraint_records(ns, constraint)
        delta = np.radians(theta - theta0)
        np.testing.assert_allclose(record.tau_perp, np.sin(delta), atol=1e-14)
        np.testing.assert_allclose(record.tau_par, np.cos(delta), atol=1e-14)
        np.testing.assert_allclose(record.length, 1.0, atol=1e-14)
        lam = 0.5
        energy = 0.5 * lam * np.sin(delta) ** 2 + 0.5 * lam * (np.cos(delta) - 0.8) ** 2
        np.testing.assert_allclose(record.penalty_energy, energy, atol=1e-14)
        np.testing.assert_allclose(
            float(collinear_constraint_energy(jnp.asarray(ns), constraint)), energy, atol=1e-14)
        # the slope at fixed length and the gradient in the plane
        g = np.array(record.gradient)
        e_perp = np.array([-np.sin(np.radians(theta0)), np.cos(np.radians(theta0))])
        e_par = np.array([np.cos(np.radians(theta0)), np.sin(np.radians(theta0))])
        np.testing.assert_allclose(
            g, -lam * np.sin(delta) * e_perp - lam * (np.cos(delta) - 0.8) * e_par, atol=1e-14)
        assert record.is_minority is True
    np.testing.assert_allclose(measured_moments(ns, constraint),
                               [record.tau_perp, record.tau_par], atol=1e-14)


def test_the_read_out_of_the_stored_states(feo, basis):
    """State (c) of the record holds the target 0 and reverses 180; state (b) is collapsed."""
    ns_c, ns_b = _record("c"), _record("b")
    targets = {FE1: (T2G, 0.0), FE2: (T2G, 0.0)}
    entries = orbital_constraint_entries(feo, basis, targets, penalty=1.0)
    held_c = orbital_constraint_records(
        ns_c, build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=entries, nspin=2))
    for record in held_c:
        np.testing.assert_allclose(record.tau, (0.7057, 0.0), atol=1e-4)
        assert record.verdict == "held" and record.is_minority
        # (c) sits 2e-5 rad off the axis, so the slope is small and exactly -lambda tau_perp tau_par
        np.testing.assert_allclose(record.slope_theta, -record.tau_perp * record.tau_par,
                                   atol=1e-15)
        assert abs(record.slope_theta) < 1e-4
        np.testing.assert_allclose(record.slope_length, -record.tau_perp ** 2 / record.length,
                                   atol=1e-14)
    reversed_ = orbital_constraint_entries(
        feo, basis, {FE1: (T2G, np.pi), FE2: (T2G, np.pi)}, penalty=1.0)
    opposite = orbital_constraint_records(
        ns_c, build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=reversed_, nspin=2))
    assert [r.verdict for r in opposite] == ["opposite ray", "opposite ray"]
    collapsed = orbital_constraint_records(
        ns_b, build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=entries, nspin=2))
    for record in collapsed:
        assert record.verdict == "collapsed"
        assert record.theta is None and record.slope_theta is None
        assert record.penalty_energy < 1e-8


def test_a_second_call_adds_atoms_and_a_repeated_doublet_replaces_its_target(feo, basis):
    first = orbital_constraint_entries(feo, basis, {FE1: (T2G, 0.1)})
    second = orbital_constraint_entries(feo, basis, {FE2: (T2G, 0.2)}, existing=first)
    third = orbital_constraint_entries(feo, basis, {FE1: (T2G, 0.3)}, existing=second)
    assert [(int(e[0]), e[4]) for e in third] == [(FE2, 0.2), (FE1, 0.3)]
    majority = orbital_constraint_entries(feo, basis, {FE1: (T2G, 0.1)}, channel="majority")
    assert majority[0][1] == 0
    summed = orbital_constraint_entries(feo, basis, {FE1: (T2G, 0.1)}, channel="sum")
    constraint = build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=summed, nspin=2)
    np.testing.assert_allclose(constraint.gamma[0, 0], constraint.gamma[0, 1])


# ----------------------------------------------------------------------------
# 5: the guards, each shown to fire beside the case that passes


def test_the_card_labels_a_collinear_run_holds(feo):
    zero = [("Fe1", 3, 2, 1, 0, 1, 0, 0.1)]
    with pytest.raises(ValueError, match="identically zero on a collinear"):
        build_constraints(feo.hubbard, zero, 1.0, NAMES, nspin=2)
    flip = [("Fe1", 3, 2, 2, 1, 2, 0, 0.1)]
    with pytest.raises(NotImplementedError, match="has spin-flip blocks, and a collinear"):
        build_constraints(feo.hubbard, flip, 1.0, NAMES, nspin=2)
    quadrupole = build_constraints(feo.hubbard, [("Fe1", 3, 2, 2, 0, 2, 0, 0.1)], 1.0,
                                   NAMES, nspin=2)
    np.testing.assert_allclose(quadrupole.gamma[0, 0], quadrupole.gamma[0, 1])
    spin = build_constraints(feo.hubbard, [("Fe2", 3, 2, 0, 1, 1, 0, -0.5)], 1.0,
                             NAMES, nspin=2)
    np.testing.assert_allclose(spin.gamma[0, 0], -spin.gamma[0, 1])
    assert spin.slot == (1,)


def test_nspin_1_a_spinor_and_a_repeated_doublet_are_refused(feo, basis):
    entries = orbital_constraint_entries(feo, basis, {FE1: (T2G, 0.0)})
    with pytest.raises(NotImplementedError, match="not implemented at nspin = 1"):
        build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=entries, nspin=1)
    spinor = SimpleNamespace(noncolin=True)
    with pytest.raises(NotImplementedError, match="and this run is a spinor"):
        build_constraints(spinor, (), 1.0, NAMES, orbital=entries, nspin=4)
    twice = entries + entries
    with pytest.raises(ValueError, match="hold the same doublet"):
        build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=twice, nspin=2)
    build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=entries, nspin=2)


def test_a_multiplet_that_is_not_a_doublet_and_an_atom_with_no_u(feo, basis):
    with pytest.raises(ValueError, match="pseudospin is defined only on a doublet"):
        orbital_constraint_entries(feo, basis, {FE1: (2, 0.0)})
    with pytest.raises(ValueError, match="has no Hubbard manifold"):
        orbital_constraint_entries(feo, basis, {0: (T2G, 0.0)})


@pytest.mark.parametrize("theta0, operations, kept", [
    (30.0, None, False),             # the full group of 12
    (30.0, (0, 5, 6, 11), False),    # keeps the penalty and reverses the direction
    (30.0, (0, 11), True),           # E and i
    (0.0, (0, 1, 10, 11), True),     # the group of four that keeps the target 0
    (0.0, (0, 5, 6, 11), False),
])
def test_the_group_must_keep_the_target_direction(feo, basis, theta0, operations, kept):
    """DESIGN.md point 3: a guard on the penalty alone would pass the second row."""
    system = build_system(parse_pw_input(FEO))
    group = system.symmetry_group(parent=True)
    if operations is not None:
        group = subgroup(group, operations)
    symmetry = build_ns_symmetry(feo.hubbard, system.cell, system.structure, group)
    entries = orbital_constraint_entries(
        feo, basis, {FE1: (T2G, np.radians(theta0)), FE2: (T2G, np.radians(theta0))})
    constraint = build_constraints(feo.hubbard, (), 1.0, NAMES, orbital=entries, nspin=2)
    if kept:
        require_kept_targets(constraint, symmetry)
    else:
        with pytest.raises(ValueError, match="does not keep the targets of the orbital"):
            require_kept_targets(constraint, symmetry)
    require_kept_targets(constraint, None)


def test_the_kept_target_guard_fires_when_the_calculation_is_built(feo, basis):
    system = build_system(parse_pw_input(FEO))
    entries = orbital_constraint_entries(
        feo, basis, {FE1: (T2G, np.radians(30.0)), FE2: (T2G, np.radians(30.0))})
    with pytest.raises(ValueError, match="does not keep the targets of the orbital"):
        Calculation(system.with_orbital_constraints(entries), feo.pseudos)


def test_newton_robust_forces_stress_and_real_time_refuse_a_held_state(held, feo):
    from defuqumat.forces import compute_forces
    from defuqumat.forces.energy import FrozenState
    from defuqumat.realtime.hubbard import HubbardMotion
    from defuqumat.scf.residual import make_residual
    from defuqumat.stress.energy import require_a_differentiable_cell

    with pytest.raises(NotImplementedError, match="has no measured residual form here: the Newton"):
        make_residual(held, nbnd=20, ethr=1e-6)
    with pytest.raises(NotImplementedError, match="a constraint on ns"):
        _refuse_robust(held, scf_solver="mixing", rotate_moments=False, mixing_beta_mag=None)
    _refuse_robust(feo, scf_solver="mixing", rotate_moments=False, mixing_beta_mag=None)
    empty = FrozenState(jnp.zeros((1, 1, 1, 1)), jnp.zeros((1, 1, 1)), jnp.zeros((1, 1, 1)))
    for method in ("autodiff", "analytic"):
        with pytest.raises(NotImplementedError, match="or an orbital constraint") as raised:
            compute_forces(held, empty, method=method)
        assert "the forces" in str(raised.value)
    with pytest.raises(NotImplementedError, match="or an orbital constraint") as raised:
        require_a_differentiable_cell(held)
    assert "the stress" in str(raised.value)
    ns = jnp.asarray(_record("c"))
    with pytest.raises(NotImplementedError, match="held by a constraint on the occupation"):
        HubbardMotion.build(held, ns, 10.0)


def _sibling_spinor_dft_u():
    """The spinor DFT+U cell with a ``TENSOR_MOMENTS`` card of ``test_sibling_refusals.py``."""
    from tests.conftest import GENERATED

    text = (GENERATED / "bn-ldau-noncol.in").read_text().replace(
        "ecutwfc = 35", "ecutwfc = 20").replace("ecutrho = 350.0", "ecutrho = 160.0").replace(
        "3 3 1 0 0 0", "1 1 1 0 0 0").replace(
        " &system", " &system\n    tensor_moment_penalty = 20.0") + (
        "TENSOR_MOMENTS\n N-2p 1 1 0 0 -0.40\n")
    return _calculation(text)


def test_newton_refuses_the_spinor_card_too():
    """The guard the TENSOR_MOMENTS card lacked; the same cell without it passes the guard."""
    from defuqumat.scf.residual import make_residual

    constrained = _sibling_spinor_dft_u()
    assert constrained.noncolin and constrained.hubbard.constraints is not None
    with pytest.raises(NotImplementedError, match="has no measured residual form here: the Newton"):
        make_residual(constrained, nbnd=8, ethr=1e-6)
    with pytest.raises(NotImplementedError, match="a constraint on ns"):
        _refuse_robust(constrained, scf_solver="mixing", rotate_moments=False,
                       mixing_beta_mag=None)
    free = copy.copy(constrained)
    free.hubbard = dataclasses.replace(constrained.hubbard, constraints=None)
    try:
        make_residual(free, nbnd=8, ethr=1e-6)
    except NotImplementedError as error:
        assert "Newton solve of the penalised" not in str(error)


def test_the_release_is_said_and_a_walk_is_not(held, feo):
    from defuqumat.scf.continuation import _check_orbital_release

    with pytest.warns(RuntimeWarning, match="held the orbital order of atoms"):
        _check_orbital_release(SimpleNamespace(system=held.system), feo)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_orbital_release(SimpleNamespace(system=held.system), held)
        _check_orbital_release(SimpleNamespace(system=feo.system), held)


def test_the_result_reports_the_penalty_beside_the_total(held):
    from defuqumat.scf.driver import SCFResult

    ns = jnp.asarray(_random_ns(np.random.default_rng(9)))
    fields = {f.name: None for f in dataclasses.fields(SCFResult)
              if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    result = SCFResult(**fields)
    result = dataclasses.replace(result, ns=ns, hubbard_setup=held.hubbard)
    expected = float(collinear_constraint_energy(ns, held.hubbard.constraints))
    assert result.ns_penalty_energy == expected > 0.0
    assert len(result.orbital_constraints) == 2
    np.testing.assert_allclose(sum(r.penalty_energy for r in result.orbital_constraints),
                               expected, rtol=1e-13)
    bare = dataclasses.replace(result, hubbard_setup=dataclasses.replace(
        held.hubbard, constraints=None))
    assert bare.ns_penalty_energy is None and bare.orbital_constraints == ()
    assert float(hubbard_energy(ns, coefficients_from_setup(held.hubbard))) == float(
        hubbard_energy(ns, coefficients_from_setup(bare.hubbard_setup)))


def test_a_start_named_at_the_call_wins_over_the_inherited_seed(feo):
    """``Calculator._seeded``: the parent's state crosses unless the call names a start.

    ``run_scf`` refuses ``starting_from`` beside ``starting_ns``, so before Stage 2 a held
    calculator derived from a converged parent raised on ``get_scf(starting_ns=...)``.
    """
    from defuqumat import Calculator

    calc = Calculator(feo.system, feo.pseudos)
    parent_state = object()
    calc._seed, calc._seed_magnetization = parent_state, "auto"
    inherited = calc._seeded({"conv_thr": 1e-9})
    assert inherited["starting_from"] is parent_state
    assert inherited["magnetization"] == "auto"
    named = calc._seeded({"conv_thr": 1e-9, "starting_ns": np.zeros((2, 2, 5, 5))})
    assert "starting_from" not in named and "magnetization" not in named
    for name in ("starting_density", "starting_becsum", "starting_wavefunctions"):
        assert "starting_from" not in calc._seeded({name: np.zeros(1)})
    assert calc._seeded({"starting_ns": None})["starting_from"] is parent_state


def test_the_ultracell_and_the_transverse_susceptibility_refuse_a_held_state(held, feo):
    """The two guards that only had their text extended, shown to fire on the held FeO."""
    from defuqumat.tddft.spinchi0 import require_a_transverse_regime
    from defuqumat.ultracell.driver import require_an_ultracell_regime

    with pytest.raises(NotImplementedError, match="an orbital constraint on the occupation matrix"):
        require_an_ultracell_regime(held.system, held.pseudos, held.basis)
    with pytest.raises(NotImplementedError) as raised:
        require_an_ultracell_regime(feo.system, feo.pseudos, feo.basis)
    assert "orbital constraint" not in str(raised.value)
    with pytest.raises(NotImplementedError, match="under a TENSOR_MOMENTS or an orbital constraint"):
        require_a_transverse_regime(held)
    require_a_transverse_regime(feo)
