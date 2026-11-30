"""FeO held on its e_g' doublet: the constraint moves the state, and the slope is the energy.

Stage 2 of ``plans/spin-orbital-model.md``, checks 6 to 11 of
``notes/spin-orbital/stage2/DESIGN.md``. The runs and the numbers are
``held_orbital_checks.py``; the bounds below were measured on D22 at commit 6bb6dc04 by
``notes/spin-orbital/stage2/feo_held.py``, which writes the same records
(``notes/spin-orbital/stage2/RECORD.md``). 19 FeO SCFs at 2x2x2, under ``nosym`` except two
under the group of their seed, 32 to 103 s each on one D22 core, so this file is
slow. Each run is a new ``Calculation``, so the compiled code is dropped after each test
and the records (not the states) are cached for the module.

* Check 6: the free run from the 30 degree seed goes back to the diagonal at 0 (state
  (c) of the Stage 1.0 record); the run held at 30 degrees stays there, on its sheet,
  above it in energy, and leaves when the constraint is released.
* Checks 7 to 9: between two held states, ``E2 - E1`` is the sum over the irons of
  ``(g1 + g2)/2 . (tau2 - tau1)`` with the measured ``tau``, with the record's gradient
  and with one rebuilt from tau, theta_0 and lambda. A third estimate, the slope at fixed
  length times the step of the measured angle, takes its sign from tau_perp alone, so a
  potential that pushed the wrong way would read negative. The same slope times the
  target step is a control on the size of the miss, outside the bound today.
* Check 10: the frozen energy of the free calculation at the held states is the reported
  total, so no penalty is in it.
* Check 11: the threefold image of the target (150 degrees, on the sheet of a1g[1-11])
  gives the energy of 30. The group of the 30 degree seed (E and i) is checked to start
  and converge, and nothing more: both irons sit on inversion centres, so it averages
  nothing (REVIEW.md F2). The group that does work is the one of a length row at the
  target 0 (four operations, a mirror acting on the doublet, 6 k-points of 8), against
  nosym. Two runs of one held state differ at first order in tau_perp, whose noise is
  4e-7 to 1e-6 at conv_thr = 1e-11, so the energies are compared after g . dtau.
* After the second read: a row of the collinear TENSOR_MOMENTS card moves its moment to
  its target, and a held calculator derived from a converged one, given starting_ns,
  warns and lands on the run from a fresh calculator.
"""

from __future__ import annotations

import functools

import jax
import numpy as np
import pytest

from tests.regression import held_orbital_checks as checks

pytestmark = [pytest.mark.regression, pytest.mark.slow]

# Measured on D22 at 6bb6dc04 (RECORD.md, "The protocol at 2x2x2"). The bound is beside
# its number. A floor (an energy that should agree) is ten times the measured value; a
# ratio bound sits between the measured ratio and the control it must reject.
THETA_FREE = 3e-3            # deg; measured 3.1e-4 (the free run is back at the diagonal 0)
MISS_HELD = 1.0              # deg; measured 0.433 at lambda = 1 Ry
ABOVE_FREE = (1.5e-3, 2.5e-3)  # Ry; measured 2.058e-3, the held state is above the free one
RELEASE_DISTANCE = 0.1       # measured 0.286 per iron; two converged copies of one state 1e-4 to 9e-4
RELEASE_THETA = 1e-2         # deg; measured 1.5e-3
RELEASE_ENERGY = 6e-11       # Ry; measured 5.8e-12 against the free run
RATIO = 0.01                 # |ratio - 1|; measured 0.0026 to 0.0031 over steps of 5 degrees
CONTROL = 0.03               # the target step is off by 0.040 to 0.055 today. A control on the size of
                             # the miss, not on the code: remove it if the miss shrinks
ANGULAR = 0.02               # |angular ratio - 1|; measured 0.0005 to 0.0045 (a wrong sign reads -1)
LAMBDA_TAU = 0.05            # spread of lambda tau_perp over lambda = 0.25, 1, 4; measured 0.038
LAMBDA_RATIO = 0.01          # |ratio - 1| between lambdas; measured 1.4e-4 and 2.3e-3
FROZEN = 1e-11               # Ry; measured 1.2e-12 (held), 1.7e-13 and 4.0e-13 (free); a leak is 2e-4
GROUP = 5e-8                 # Ry; dE measured 4.75e-9 (group of the seed) and 7.6e-9 (150 degrees)
GROUP_FIRST = 2e-10          # Ry; dE - sum g . dtau, measured 2.2e-11 and 1.9e-11
TURN = 1e-3                  # deg; theta(150) - theta(30) - 120, measured 1.6e-5 (Fe1), 8.5e-5 (Fe2)
TWO_RATIO = 0.015            # |ratio - 1|; measured 0.0026 for (30, 25) and 0.0071 for (35, 25),
                             # whose dE is 3.0e-5 Ry, the difference of two terms of 3e-4
TWO_CONTROL = 0.03           # the target step of (30, 25) is off by 0.051; for (35, 25) the two
                             # irons' errors cancel (0.018) and no control is asserted
LENGTH_GROUP = 2e-7          # Ry; the length row under its group of four against nosym, dE 1.9e-8
LENGTH_FIRST = 5e-11         # Ry; the same after g . dtau, measured 4.4e-12
LENGTH_ACTIVE = 0.005        # |tau| - 0.8 is -0.0071, so the length penalty is pulling
CARD_SHIFT = 0.05            # card units; a shift of 0.3, which flips the sign of the quadrupole,
                             # left the branch of (c) and did not converge in 300 iterations
CARD_MOVED = 0.9             # fraction of the card shift reached, measured 0.994 at 20 Ry
CARD_ENERGY = 5e-5           # Ry above the free run; measured 1.58e-5 (the shift of 0.3 cost 0.123)


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    yield
    jax.clear_caches()


@functools.lru_cache(maxsize=None)
def _run(targets, lam=None, group=False, release=False, length=None):
    """One record per run, kept for the module; ``lam=None`` is the free run.

    Every run carries its frozen energy (about 1 s), so that one key names one run.
    """
    return checks.run(targets=targets, lam=lam if lam is not None else 1.0,
                      free=lam is None, group=group, frozen=True, release=release,
                      length=length)


def _held30():
    return _run((30.0, 30.0), 1.0, release=True)


def test_the_constraint_holds_a_state_the_free_run_leaves():
    """Check 6. Plain mixing holds state (c) from its own seed, so the target is 30, not 0."""
    numbers = checks.check_moves(_run((30.0, 30.0), None), _held30())
    assert numbers["theta_free_deg"] < THETA_FREE
    assert numbers["miss_held_deg"] < MISS_HELD
    assert numbers["verdicts"] == ["held", "held"]
    assert numbers["same_sheet"]
    assert numbers["penalty"] > 0.0
    assert ABOVE_FREE[0] < numbers["above_free_Ry"] < ABOVE_FREE[1]
    assert numbers["release_distance"] > RELEASE_DISTANCE
    assert numbers["release_theta_deg"] < RELEASE_THETA
    assert abs(numbers["release_minus_free_Ry"]) < RELEASE_ENERGY


def test_the_slope_at_the_measured_tau_is_the_energy_difference():
    """Check 7: targets 20 to 40 degrees at 0.25 Ry; the target step and the sign fail."""
    chain = [_run((t, t), 0.25) for t in (20.0, 25.0, 30.0, 35.0, 40.0)]
    for numbers in checks.check_chain(chain):
        assert abs(numbers["ratio"] - 1.0) < RATIO
        assert abs(numbers["independent_ratio"] - 1.0) < RATIO
        assert abs(numbers["angular_ratio"] - 1.0) < ANGULAR
        assert abs(numbers["target_ratio"] - 1.0) > CONTROL


def test_the_miss_falls_as_one_over_lambda_and_the_identity_holds_across_lambda():
    """Check 8: lambda = 0.25, 1, 4 Ry at 30 degrees, plain mixing at beta 0.3."""
    runs = [_run((30.0, 30.0), 0.25), _held30(), _run((30.0, 30.0), 4.0)]
    numbers = checks.check_lambda(runs)
    values = np.array([n["lam_tau_perp"] for n in numbers]).ravel()
    assert np.ptp(values) / abs(values.mean()) < LAMBDA_TAU
    misses = np.array([np.mean(n["miss_deg"]) * n["lam"] for n in numbers])
    assert np.ptp(misses) / abs(misses.mean()) < LAMBDA_TAU
    for pair in checks.check_chain(runs):
        assert abs(pair["ratio"] - 1.0) < LAMBDA_RATIO


def test_two_irons_with_two_gradients():
    """Check 9: one iron moved by 5 degrees, then the two in opposite senses."""
    base = _run((30.0, 30.0), 0.25)
    for other in ((30.0, 25.0), (35.0, 25.0)):
        (numbers,) = checks.check_chain([base, _run(other, 0.25)])
        assert abs(numbers["ratio"] - 1.0) < TWO_RATIO
        assert abs(numbers["independent_ratio"] - 1.0) < TWO_RATIO
        assert abs(numbers["angular_ratio"] - 1.0) < ANGULAR
        if other == (30.0, 25.0):
            assert abs(numbers["target_ratio"] - 1.0) > TWO_CONTROL


def test_the_total_carries_no_penalty():
    """Check 10: frozen_energy of the free calculation at the held states is the total."""
    held = _run((30.0, 30.0), 0.25)
    assert held["ns_penalty_energy"] > 1e-5
    assert abs(held["frozen_minus_total_Ry"]) < FROZEN
    assert abs(_held30()["frozen_minus_total_Ry"]) < FROZEN
    assert abs(_run((30.0, 30.0), None)["frozen_minus_total_Ry"]) < FROZEN


def test_the_group_of_the_seed_and_the_threefold_image():
    """Check 11: 150 degrees is the image of 30; the group E, i only starts and converges."""
    nosym = _held30()
    group = _run((30.0, 30.0), 1.0, group=True)
    assert group["nsym"] == 2
    image = _run((150.0, 150.0), 1.0)
    for other, turn in ((group, 0.0), (image, 120.0)):
        d_e, residual = checks.check_same_state(nosym, other, turn)
        assert abs(d_e) < GROUP
        assert abs(residual) < GROUP_FIRST
    for r30, r150 in zip(nosym["constraints"], image["constraints"]):
        assert r150["verdict"] == "held"
        assert abs(np.degrees(r150["theta"] - r30["theta"]) - 120.0) < TURN


def test_a_length_row_under_the_group_that_keeps_it():
    """F2 of the second read: a group that acts on the doublet while a penalty is active.

    The target 0 with |tau| held at 0.8 under the group of the seed at 0 (four operations,
    the mirror C2'[1-10] turning theta into -theta, a k-set of 6 points of 8) against
    the same under nosym.
    """
    group = _run((0.0, 0.0), 1.0, group=True, length=0.8)
    nosym = _run((0.0, 0.0), 1.0, length=0.8)
    assert group["nsym"] == 4 and group["nk"] < nosym["nk"]
    for record in group["constraints"] + nosym["constraints"]:
        assert record["verdict"] == "held"
        assert record["tau_par"] - 0.8 < -LENGTH_ACTIVE
    d_e, residual = checks.check_same_state(nosym, group)
    assert abs(d_e) < LENGTH_GROUP
    assert abs(residual) < LENGTH_FIRST


def test_a_collinear_card_row_moves_its_moment():
    """F3: the quadrupole (2, 0, 2)_0 of Fe1, held at its free value plus a shift."""
    free = _run((0.0, 0.0), None)
    record = checks.run_card(reference=np.asarray(free["ns"]), shift=CARD_SHIFT)
    assert record["converged"]
    moved = (record["held_value"] - record["free_value"]) / (record["target"] - record["free_value"])
    assert moved > CARD_MOVED
    assert 0.0 < record["energy_Ry"] - free["energy_Ry"] < CARD_ENERGY


def test_a_named_start_on_a_derived_calculator_warns_and_lands_on_the_fresh_run():
    """F6: the branch of Calculator._seeded where a named start drops the parent's state."""
    record = checks.run_named_start()
    assert record["warned"]
    d_e, residual = checks.check_same_state(_held30(), record)
    assert abs(d_e) < GROUP
    assert abs(residual) < GROUP_FIRST
