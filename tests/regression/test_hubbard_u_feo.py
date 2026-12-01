"""The linear-response U of FeO in its two-iron cell against ``pw.x`` 7.5 (``PLAN.md`` P219).

The guide's cell (``docs/figures/dft-plus-u_feo/feo.in``), the shells of both irons marked
with ``U = 1e-8`` eV, shifts of -0.1, -0.05, 0.05 and 0.1 eV. The reference numbers are
``pw.x``'s, run on the inputs ``write_pw_inputs`` writes (each run restarted from the ground
state with ``ALPHA`` on the card) and read through the same fit and inversion
(``read_pw_outputs``), on D22 on 2026-12-01 (``notes/hubbard-u/feo/``). ``pw.x`` prints
five decimals, so its slopes carry about 1e-4 per eV.

About 80 s on one core, so slow; not run when it was written.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]

#: ``pw.x`` 7.5, the two perturbed irons (atoms 3 and 4), 1/eV and eV.
#: The bare slopes are the cubic fit's, ``(4 D(0.05) - D(0.1)) / 3`` (the second read).
PW = {"chi0": (-1.15265, -1.15278), "chi": (-0.17004, -0.17006),
      "chi0_12": (0.96968, 0.9698), "chi_12": (0.04418, 0.0442),
      "u_neutral": (2.23611, 2.23597), "u_no": (3.33851, 3.33811)}


def test_feo_u_against_pw():
    from defuqumat import Calculator

    calc = Calculator.from_file(ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in",
                                pseudo_dir=ROOT / "tests" / "data" / "pseudo")
    response = calc.get_hubbard_u(supercell=(1, 1, 1))
    j = {2: 0, 3: 1}
    for p, atom in enumerate(response.perturbed):
        assert response.bare_slopes[p, j[atom]] == pytest.approx(PW["chi0"][p], abs=2e-4)
        assert response.screened_slopes[p, j[atom]] == pytest.approx(PW["chi"][p], abs=1e-4)
        assert response.bare_slopes[p, 1 - j[atom]] == pytest.approx(PW["chi0_12"][p], abs=2e-4)
        assert response.screened_slopes[p, 1 - j[atom]] == pytest.approx(PW["chi_12"][p], abs=1e-4)
    for k, atom in enumerate((2, 3)):
        assert response.u("neutral")[atom] == pytest.approx(PW["u_neutral"][k], abs=2e-3)
        assert response.u("no")[atom] == pytest.approx(PW["u_no"][k], abs=3e-3)
    # the screened line is straight to 1e-5; the bare slope, extrapolated by the
    # cubic, is the one of shifts of 0.01 and 0.02 eV (-1.15206 at conv_thr = 1e-12)
    assert max(response.residuals["screened"]) < 2e-5
    assert response.bare_slopes[0, 0] == pytest.approx(-1.15206, abs=1.5e-3)
