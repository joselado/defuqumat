"""Seeded FeO runs: two seeds related by a site operation, and the group of a seed.

Stage 1 of ``plans/spin-orbital-model.md`` (1c, 1d), the checks that need an
SCF. The runs and the comparison are ``orbital_seed_checks.py``; the numbers
below were measured on D22 at commit c285f398 with the same functions
(``notes/spin-orbital/stage1/CODE.md``, "The SCF-level checks"). Three FeO runs at
2x2x2, 34 + 58 + 40 s on one D22 core with a warm kernel cache, so this file is
slow. Each bound is ten to twenty-five times the measured number, given beside it.

* The ordered state (c) of the Stage 1.0 record and its image under the
  threefold rotation about [111], both ``nosym``, have the same energy, and
  their t2g pseudospins differ by the turn that ``O_g`` gives (theta 0 against
  240 degrees). The image is built by permuting the Cartesian d functions, with
  no D matrix.
* The seed of (c) on the calculator whose group keeps it (four operations)
  converges to the ``nosym`` state, and the ``nosym`` state keeps that group
  (the residual is below 1e-3); the threefold image of it does not, and the
  report says so.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.regression import orbital_seed_checks as checks

pytestmark = [pytest.mark.regression, pytest.mark.slow]

BOUND_RECORD = 1e-8        # measured 4.2e-10 Ry against -174.533636707 of the record
BOUND_DE_C3 = 1e-8         # measured 4.1e-10 Ry, conv_thr = 1e-9
BOUND_LAW = 1e-3           # measured 7.8e-5, the largest tau component over both channels
BOUND_NS_IMAGE = 1e-3      # measured 9.7e-5, max |ns(c3) - images[C3](ns(c))|
BOUND_THETA = 1e-3         # measured 2.4e-5 rad for (c), and 240 degrees to 4.8e-6 rad for (c3)
BOUND_DE_KEPT = 1e-8       # measured 1.6e-10 Ry
BOUND_NS_KEPT = 1e-3       # measured 9.5e-5


@pytest.fixture(scope="module")
def numbers(tmp_path_factory):
    folder = tmp_path_factory.mktemp("seed-scf")
    runs = {kind: checks.run(kind, folder / f"{kind}.npz") for kind in ("c", "c3", "kept")}
    return checks.compare(runs["c"], runs["c3"], runs["kept"])


def test_the_ordered_state_is_the_one_of_the_record(numbers):
    assert all(numbers["converged"])
    assert numbers["record_gap"] < BOUND_RECORD


def test_two_seeds_related_by_the_threefold_axis_give_one_energy_and_the_turn_of_o_g(numbers):
    assert numbers["turn"][0] == 1
    assert numbers["turn"][1] == pytest.approx(120.0, abs=1e-9)
    assert numbers["dE_c3"] < BOUND_DE_C3
    assert numbers["law"] < BOUND_LAW
    assert numbers["ns_image"] < BOUND_NS_IMAGE
    for before, after in numbers["theta"]:
        assert abs(before) < BOUND_THETA
        assert np.degrees(after) % 360 == pytest.approx(240.0, abs=np.degrees(BOUND_THETA))


def test_the_group_of_the_seed_reaches_the_nosym_state_and_the_report_fires(numbers):
    assert numbers["nsym_kept"] == 4
    assert abs(numbers["dE_kept"]) < BOUND_DE_KEPT
    assert numbers["ns_kept"] < BOUND_NS_KEPT
    assert numbers["residual_nosym_under_kept"] < 1e-3
    assert numbers["verdict"] == "the state keeps the group of its seed"
    assert numbers["synthetic_residual"] > 0.1
    assert numbers["synthetic_verdict"] == "the state broke more symmetry than its seed"
