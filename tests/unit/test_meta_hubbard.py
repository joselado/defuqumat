"""A potential-only meta-GGA with a Hubbard U (I124, ``PLAN.md`` P186).

The Hubbard operator does not touch ``tau``, so the two terms add up in the
Hamiltonian. There is no ``pw.x`` reference: its ``tb09`` is libxc's with
``c = 1``, a zero Laplacian and TPSS correlation, a different potential, and the
local ``pw.x`` has no libxc. The checks are identities. With U = 0 the run is the
meta run exactly, with the Hubbard machinery present. A band calculation on the
converged density, ``tau`` and ``ns`` gives back the SCF eigenvalues, and the same
calculation with ``ns`` zeroed does not, so the check sees the Hubbard term. The
mixing loop against the residual solver, and the PAW cell, are the slow test.

The cell is AlAs (``alas-ldau.in``, U = 3 eV on the As 4p shell, the valence top)
with ``input_dft = 'tb09'``, reduced by symmetry: 8 k-points, about 10 s a run.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import Calculation, run_scf
from defuqumat.system.builder import build_system

pytestmark = pytest.mark.filterwarnings("ignore:input_dft asks for TB09")

QE = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"
RY_TO_EV = 13.605693122994

ALAS = (QE / "alas-ldau.in").read_text().replace(
    "    nosym = .true.\n    noinv = .true.\n", "    input_dft = 'tb09'\n    nbnd = 8\n")

_PAW_SILICON = """&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
  ecutwfc = 15.0, ecutrho = 120.0, nbnd = 8
  input_dft = 'tb09'
/
&electrons
  conv_thr = 1e-12
/
ATOMIC_SPECIES
 Si 28.086 Si.pbe-n-kjpaw_psl.0.1.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 4 4 4 0 0 0
HUBBARD {atomic}
U Si-3p 3.0
"""


def _system(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


@lru_cache(maxsize=4)
def _scf(text, solver="mixing"):
    system, pseudos = _system(text)
    return system, pseudos, run_scf(system, pseudos, conv_thr=1e-12, scf_solver=solver)


def _gap(result):
    e = np.asarray(result.eigenvalues) * RY_TO_EV
    return e[..., 4].min() - e[..., 3].max()


def test_with_u_zero_the_run_is_the_meta_run_exactly():
    system, _, zero = _scf(ALAS.replace("U As-4p 3.0", "U As-4p 0.0"))
    assert system.hubbard  # the Hubbard machinery runs, with nothing to add
    _, _, plain = _scf(ALAS.split("HUBBARD")[0])
    assert zero.total_energy == plain.total_energy
    assert np.array_equal(np.asarray(zero.eigenvalues), np.asarray(plain.eigenvalues))
    _, _, with_u = _scf(ALAS)
    # U on the valence top opens the gap: 2.028 eV under tb09, 2.750 with U.
    assert _gap(plain) == pytest.approx(2.028, abs=2e-3)
    assert _gap(with_u) == pytest.approx(2.750, abs=2e-3)


def test_bands_on_the_converged_state_need_both_tau_and_ns():
    from defuqumat.workflows.nscf import run_nscf

    system, pseudos, scf = _scf(ALAS)
    occupied = np.asarray(scf.eigenvalues)[..., :4]
    bands = run_nscf(system, pseudos, scf.density, system.kpoints,
                     ns=scf.ns, tau=scf.tau, conv_thr=1e-10)
    without = run_nscf(system, pseudos, scf.density, system.kpoints,
                       ns=0 * scf.ns, tau=scf.tau, conv_thr=1e-10)
    assert np.abs(np.asarray(bands.eigenvalues)[..., :4] - occupied).max() < 1e-7
    assert np.abs(np.asarray(without.eigenvalues)[..., :4] - occupied).max() > 0.1


@pytest.mark.parametrize("change, match", [
    (("    nbnd = 8\n", "    nbnd = 16\n    noncolin = .true.\n"), "spinor"),
    (("input_dft = 'tb09'", "input_dft = 'lmbj'"), "local mBJ"),
])
def test_a_spinor_run_and_the_local_mbj_with_a_u_are_refused(change, match):
    system, pseudos = _system(ALAS.replace(*change))
    with pytest.raises(NotImplementedError, match=match):
        Calculation(system, pseudos)


@pytest.mark.slow
@pytest.mark.parametrize("text", [ALAS, _PAW_SILICON], ids=["alas", "paw-silicon"])
def test_the_mixing_loop_and_the_residual_solver_land_on_one_state(text):
    """Measured 2026-11-26: AlAs 4.9e-8 Ry in the energy and 3.4e-8 in the
    occupied eigenvalues (tb09 alone 1.7e-7 and 5.2e-8); PAW silicon 3.3e-7 and
    1.8e-7 (tb09 alone 6.0e-7 and 1.2e-7). The energy of tb09 is not variational,
    so it is first order in the error of the state, and the bounds are the spread
    without U, not conv_thr."""
    _, _, mixed = _scf(text)
    _, _, solved = _scf(text, "newton-krylov")
    assert abs(mixed.total_energy - solved.total_energy) < 2e-6
    assert np.abs(np.asarray(mixed.eigenvalues)[..., :4]
                  - np.asarray(solved.eigenvalues)[..., :4]).max() < 1e-6
    assert np.abs(np.asarray(mixed.ns) - np.asarray(solved.ns)).max() < 1e-6
