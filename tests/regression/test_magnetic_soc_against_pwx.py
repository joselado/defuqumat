"""A magnetic spin-orbit ground state against pw.x, under pw.x's own noncollinear GGA.

``OPEN.md`` Part XXXIII item 3: fcc Ni with the coupling and the moment along z
(``tests/data/qe/ni-soc-z-kubler.in``, norm-conserving, 45 Ry, 6x6x6 with the magnetic
group) differed from pw.x by 3.9e-4 eV in its eigenvalues, and hcp Co by 1.4e-2
eV. Both comparisons ran this code's default ``noncollinear_gga = 'grad_m'``,
while pw.x evaluates the gradient correction in the Kubler form. The two are the
same functional only for a collinear texture, and spin-orbit coupling always
turns the magnetization a little in space. Under ``'kubler'`` the nickel state
meets pw.x to 1.8e-6 eV at the k-points the two wedges share and the moment to
2e-7 mu_B (measured on D22 2026-11-27, ``notes/incompat/xxxiii3.md``).

The reference is pw.x 7.5 at ``conv_thr = 1e-13``, read from its XML at full
precision (``reference.ni-soc-z-kubler.json``). The wedges of the two codes hold
different members of some stars, related by a point operation, so the
comparison is made at the points whose coordinates agree (19 of 30); the other
11, mapped onto this code's wedge, agree to 1.7e-6 eV as well and would add
nothing.

The ``'grad_m'`` arm is the control, in the slow set: it shows that the bound
below would have failed for the other functional (3.9e-4 eV, 3.5e-5 mu_B).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import run_scf
from defuqumat.system import build_system
from tests.conftest import GENERATED

pytestmark = [pytest.mark.regression]

RY_TO_EV = 13.605693122994

#: The largest eigenvalue difference at the shared points, in eV. Measured
#: 1.6e-5 at this code's ``conv_thr = 1e-12`` and 1.8e-6 at 1e-13; ``'grad_m'``
#: reads 3.9e-4.
EIGENVALUE_BOUND_EV = 5e-5

#: The moment along z, in mu_B per cell. Measured 2e-7 (kubler) and 3.5e-5 (grad_m).
MOMENT_BOUND = 2e-6


@lru_cache(maxsize=2)
def _converged(noncollinear_gga: str, pseudo_dir: Path):
    text = (GENERATED / "ni-soc-z-kubler.in").read_text().replace(
        "noncolin = .true.,", f"noncolin = .true., noncollinear_gga = '{noncollinear_gga}',")
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    result = run_scf(system, pseudos, conv_thr=1e-12, mixing_beta=0.3, max_iterations=100)
    return system, result


def _differences(noncollinear_gga, pseudo_dir):
    reference = json.loads((GENERATED / "reference.ni-soc-z-kubler.json").read_text())
    system, result = _converged(noncollinear_gga, pseudo_dir)
    assert result.converged
    ours_k = np.asarray(system.kpoints.coords)
    ours_e = np.asarray(result.eigenvalues)
    bands = min(ours_e.shape[1], len(reference["eigenvalues_ry"][0])) - 4
    gaps = []
    for k, e in zip(reference["k_2pi_over_alat"], reference["eigenvalues_ry"]):
        same = np.flatnonzero(np.linalg.norm(ours_k - np.asarray(k), axis=1) < 1e-8)
        if len(same):
            gaps.append(np.abs(ours_e[same[0], :bands] - np.asarray(e[:bands])) * RY_TO_EV)
    moment = float(np.asarray(result.magnetization_vector, dtype=float)[2])
    return reference, result, np.asarray(gaps), abs(moment - reference["magnetization"][2])


def test_kubler_meets_pwx_on_magnetic_nickel_with_spin_orbit(pseudo_dir):
    """Under pw.x's Kubler form the state is pw.x's: eigenvalues, moment and total."""
    reference, result, gaps, moment_gap = _differences("kubler", pseudo_dir)
    assert len(gaps) >= 15, f"only {len(gaps)} k-points shared with pw.x's wedge"
    assert gaps.max() < EIGENVALUE_BOUND_EV, gaps.max()
    assert moment_gap < MOMENT_BOUND, moment_gap
    assert abs(result.total_energy - reference["total_energy_ry"]) < 1e-7


@pytest.mark.slow
def test_the_default_grad_m_is_another_functional_here(pseudo_dir):
    """The control: the default ``'grad_m'`` fails the same bounds by a factor of four or more."""
    _, _, gaps, moment_gap = _differences("grad_m", pseudo_dir)
    assert gaps.max() > 4 * EIGENVALUE_BOUND_EV, gaps.max()
    assert moment_gap > 4 * MOMENT_BOUND, moment_gap
