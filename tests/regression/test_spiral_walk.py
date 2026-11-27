"""The force and the stress of a spin spiral walked a k-chunk at a time, against the single pass.

``Calculation.at_rows`` pairs each state row ``ik`` of a spiral with its two
basis rows, ``ik`` (``k + q/2``, the up component) and ``nk + ik`` (``k - q/2``,
the down one), so the k-chunked walk of a streamed store or a k-point pool
(``forces/chunked.py:chunked_gradient``) gives the force and the stress of the
single pass on one tape. The state is frozen after a few SCF iterations; both
routes read the same numbers, so they agree to round-off whatever the SCF did.

Measured on this workstation, 2026-11-27 (``notes/incompat/spiral-at-rows.md``):
on the ultrasoft oxygen chain with ``U = 4`` eV the walk at chunks of 1, 2 and 3
k-points equals the single pass to 1.6e-15 to 3.8e-15 Ry/bohr on forces of 9.3e-3
(smallest component 1.9e-3) and to 1.3e-16 to 2.1e-16 Ry/bohr^3 on stresses of
7.0e-4; the ``up-for-down`` pairing (the ``k + q/2`` rows for both components)
misses by 4.27 Ry/bohr on the plain ultrasoft chain. About two and a half minutes.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.forces.autodiff import autodiff_forces
from defuqumat.forces.chunked import chunked_gradient, wants_chunks
from defuqumat.forces.energy import FrozenState, state_from_result
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.scf import driver
from defuqumat.stress.autodiff import autodiff_stress
from defuqumat.system import build_system

pytestmark = [pytest.mark.regression, pytest.mark.slow]

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"


def _walked(calculation, host, batch):
    volume = float(calculation.system.cell.volume)
    positions = calculation.system.structure.positions
    force = -np.asarray(chunked_gradient(calculation, host, "positions", positions,
                                         k_batch=batch)[1])
    stress = -np.asarray(chunked_gradient(calculation, host, "strain",
                                          jnp.zeros((3, 3)), k_batch=batch)[1]) / volume
    return force, stress


@pytest.mark.slow
def test_the_walked_force_and_stress_of_an_ultrasoft_spiral_with_u_are_the_single_pass(
        pseudo_dir, monkeypatch):
    text = (CASES / "o2-chain-spiral-us.in").read_text() + "HUBBARD {atomic}\nU O-2p 4.0\n"
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    assert calculation.spiral and calculation.is_ultrasoft and calculation.is_hubbard
    result = run_scf(system, pseudos, calculation=calculation, max_iterations=6,
                     conv_thr=1e-9)
    state = state_from_result(result)
    host = FrozenState(wavefunctions=np.asarray(state.wavefunctions), weights=state.weights,
                       eigenvalues=state.eigenvalues, entropy=state.entropy)
    assert wants_chunks(calculation, host) and not wants_chunks(calculation, state)

    force = np.asarray(autodiff_forces(calculation, state))
    stress = np.asarray(autodiff_stress(calculation, state))
    # Every component away from zero, so no agreement is about a residue.
    assert np.abs(force).min() > 1e-3 and abs(stress[0, 2]) > 1e-5
    for batch in (1, 2, 3):
        walked_force, walked_stress = _walked(calculation, host, batch)
        np.testing.assert_allclose(walked_force, force, rtol=0, atol=1e-13)
        np.testing.assert_allclose(walked_stress, stress, rtol=0, atol=1e-14)

    # The control: the up rows taken for both components must break it.
    original_at_rows = driver.Calculation.at_rows
    original_basis_rows = driver.Calculation.basis_rows

    def up_for_down(self, rows):
        rows = np.asarray(rows)
        return np.concatenate([rows, rows])

    def at_rows(self, rows):
        monkeypatch.setattr(driver.Calculation, "basis_rows", up_for_down)
        try:
            return original_at_rows(self, rows)
        finally:
            monkeypatch.setattr(driver.Calculation, "basis_rows", original_basis_rows)

    monkeypatch.setattr(driver.Calculation, "at_rows", at_rows)
    wrong_force, wrong_stress = _walked(calculation, host, 2)
    assert np.abs(wrong_force - force).max() > 1e-3
    assert np.abs(wrong_stress - stress).max() > 1e-5
