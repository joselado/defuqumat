"""The total of an SCF iteration that did not converge is second order in its residual.

``OPEN.md`` Part XXXIII item 4, ``PLAN.md`` P200. An iteration that does not
converge has its Hartree, exchange-correlation, one-centre and Hubbard energies
at the *input* density, and ``eband + deband`` at the output. Their sum is first
order in ``rho_out - rho_in``: 1.7e-3 Ry at ``dr2`` = 7e-9 on a nickel chain
with a Hubbard U, which is how it was seen, and 2.3e-3 Ry at 4.8e-6 on the
silicon cell below. The loop now adds ``-int (rho_in - rho_out) v_in`` with its
``becsum`` and ``ns`` analogues (``energy_terms['harris_correction']``), which
makes the total the Harris-Weinert-Foulkes functional of the input density,
``pw.x``'s ``hwf_energy`` and its "Harris-Foulkes estimate" line.

Four checks, and each has the old number beside it as the control, since a
bound the old total also met would pin nothing:

* against ``pw.x``: the totals of the first four iterations of the canonical
  silicon run against the benchmark's "Harris-Foulkes estimate" lines;
* against the definition: the total of one iteration from a given density is
  ``eband - int rho_in v_in + E_H[rho_in] + E_xc[rho_in] + E_ewald``, formed
  here from the result's eigenvalues and the input's potential;
* the order: from ``rho* + s (rho_atomic - rho*)`` the error of the total falls
  as ``s^2`` and the old one as ``s``;
* the two parts the silicon cell does not have, the Hubbard ``ns`` (with its
  doubling at one spin channel) and PAW's ``becsum``: every iteration's total
  within three times its own ``accuracy`` of the converged one.

What is **not** changed, and is asserted: the converged total and its terms
carry no such term. The states, the iteration counts, ``accuracy``, ``ethr``
and the robust mode's merit were compared bit for bit on nine runs when the
term was added (P200); that comparison is in the record and not repeated here.
"""

from pathlib import Path

import numpy as np
import pytest

from defuqumat.calculator import Calculator

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]

#: ``test-suite/pw_scf/scf.in``, the canonical first target.
SILICON = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav=2, celldm(1) =10.20, nat=2, ntyp=1,
    ecutwfc=12.0
 /
 &electrons
 /
ATOMIC_SPECIES
 Si  28.086  Si.pz-vbc.UPF
ATOMIC_POSITIONS (alat)
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS
  2
   0.250000  0.250000  0.250000   1.00
   0.250000  0.250000  0.750000   3.00
"""

#: ``test-suite/pw_scf/benchmark.out.git.inp=scf.in``, iterations 1 to 4: the
#: "Harris-Foulkes estimate" lines and, as the control, the "total energy" lines
#: of the same iterations, which expand around the mixed density.
PWX_HARRIS_FOULKES = (-15.81238857, -15.79441848, -15.79450063, -15.79449679)
PWX_TOTAL = (-15.79102865, -15.79409215, -15.79447814, -15.79449510)


def _old_total(entry):
    """What the loop reported before the term: the total without it."""
    return entry["total_energy"] - entry.get("harris_correction", 0.0)


@pytest.fixture(scope="module")
def silicon(pseudo_dir):
    calculator = Calculator.from_text(SILICON, pseudo_dir, announce=False)
    default = calculator.get_scf()
    tight = calculator.get_scf(conv_thr=1e-13)
    return calculator, default, tight


def _one_iteration(calculator, density):
    with pytest.warns(RuntimeWarning, match="stopped without converging"):
        return calculator.get_scf(starting_density=density, max_iterations=1, conv_thr=1e-30,
                                  diago_thr_init=1e-13, diago_full_acc=True)


def test_the_iteration_totals_are_pwx_harris_foulkes_estimates(silicon):
    _, default, _ = silicon
    assert default.converged and default.iterations == 5
    history = default.history
    # Measured 9.5e-6, 6.0e-6, 4.1e-7 and 1.8e-7 Ry. The first is the one number
    # that depends on no mixer, only on the atomic density and on two
    # eigensolvers at ethr = 7.94e-4, and it moves by 1.03e-4 Ry when this
    # code's eigensolver is run to 1e-13 instead. The bounds are therefore the
    # eigensolver's, not the 1e-5 to 1e-7 measured on one machine.
    for entry, reference, bound in zip(history, PWX_HARRIS_FOULKES,
                                       (2e-4, 2e-4, 1e-5, 1e-5)):
        assert abs(entry["total_energy"] - reference) < bound, entry["iteration"]
    # The control: the old totals are 2.2e-1, 2.1e-2, 7.4e-3 and 2.3e-3 Ry from
    # those lines, and from pw.x's "total energy" lines as well.
    for entry, reference, other in zip(history, PWX_HARRIS_FOULKES, PWX_TOTAL):
        assert abs(_old_total(entry) - reference) > 2e-3, entry["iteration"]
        assert abs(_old_total(entry) - other) > 2e-3, entry["iteration"]
    # It is the Harris-Foulkes line and not pw.x's own total of the iteration:
    # those two are 2.1e-2 and 3.3e-4 Ry apart at iterations 1 and 2, and at
    # the first that is a hundred times the bound above.
    assert abs(history[0]["total_energy"] - PWX_TOTAL[0]) > 1e-2
    assert abs(history[1]["total_energy"] - PWX_TOTAL[1]) > 2e-4


def test_a_converged_total_carries_no_correction(silicon):
    _, default, _ = silicon
    assert "harris_correction" not in default.energy_terms
    assert set(default.energy_terms) == {"one-electron", "hartree", "xc", "ewald"}
    assert "harris_correction" not in default.history[-1]
    assert all("harris_correction" in entry for entry in default.history[:-1])
    assert default.total_energy == sum(default.energy_terms.values())


def test_one_iteration_reports_the_harris_foulkes_functional_of_its_input(silicon):
    calculator, default, tight = silicon
    calculation = calculator.calculation
    # The default run stopped at accuracy 3.8e-8, so its density is a state
    # with a residual, and one more iteration from it does not converge.
    density = np.asarray(default.density)
    one = _one_iteration(calculator, density)
    assert not one.converged
    terms = one.energy_terms
    assert one.total_energy == sum(terms.values())
    # By hand: the eigenvalues of H[rho_in], and everything else at rho_in.
    potential = calculation.potential(density)
    volume = float(calculation.system.cell.volume)
    by_hand = (
        float(np.sum(np.asarray(one.occupations) * np.asarray(one.eigenvalues)))
        - volume / density[0].size * float(np.sum(density * np.asarray(potential.v_scf)))
        + float(potential.ehart) + float(potential.etxc) + terms["ewald"]
    )
    # Measured equal to the last bit.
    assert one.total_energy == pytest.approx(by_hand, abs=1e-11)
    # Second order: 1.4e-9 Ry from the converged total, measured, at an
    # accuracy of 3.4e-9 for this iteration. The control: the old total of the
    # same iteration is 7.4e-5 Ry away.
    assert abs(one.total_energy - tight.total_energy) < 10.0 * one.accuracy
    old = one.total_energy - terms["harris_correction"]
    assert abs(old - tight.total_energy) > 1000.0 * one.accuracy


@pytest.mark.parametrize("corrected", [True, False], ids=["corrected", "control"])
def test_the_error_is_second_order_in_the_input(silicon, corrected):
    calculator, _, tight = silicon
    converged = np.asarray(tight.density)
    direction = np.asarray(calculator.calculation.starting_density()) - converged
    errors = []
    for step in (0.2, 0.1):
        one = _one_iteration(calculator, converged + step * direction)
        total = one.total_energy
        if not corrected:
            total -= one.energy_terms["harris_correction"]
        errors.append(abs(total - tight.total_energy))
    ratio = errors[0] / errors[1]
    if corrected:
        # s^2, so 4: 7.53e-4 and 1.884e-4 Ry measured, a ratio of 4.00 (and
        # 3.98 and 4.00 for the pairs on either side, s = 0.4 and 0.05).
        assert 3.9 < ratio < 4.1, errors
        assert errors[0] < 2e-3
    else:
        # The old total: s, so 2. 5.13e-2 and 2.58e-2 Ry measured, 1.98.
        assert 1.9 < ratio < 2.1, errors
        assert errors[1] > 5e-3


@pytest.mark.parametrize("path", ["tests/data/qe/alas-ldau.in", "benchmarks/si2-paw-1k.in"],
                         ids=["hubbard", "paw"])
def test_the_ns_and_becsum_parts(path, pseudo_dir):
    """A missing part leaves a first-order residue, 1e-4 to 1e-6 Ry here."""
    result = Calculator.from_file(REPO / path, pseudo_dir=pseudo_dir, announce=False).get_scf()
    assert result.converged
    key = "hubbard" if "ldau" in path else "one_center_paw"
    assert key in result.energy_terms and "harris_correction" not in result.energy_terms
    tightest = 0
    for entry in result.history[1:-1]:
        error = abs(entry["total_energy"] - result.total_energy)
        # The floor is the eigensolver's: the last iterations run at 1e-12.
        assert error < max(3.0 * entry["accuracy"], 1e-10), entry["iteration"]
        if entry["accuracy"] < 1e-6:
            # The control: the old total is first order, three orders away.
            assert abs(_old_total(entry) - result.total_energy) > 100.0 * entry["accuracy"]
            tightest += 1
    assert tightest >= 2
