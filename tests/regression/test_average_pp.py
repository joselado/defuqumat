"""A fully-relativistic dataset in a run without spin-orbit coupling, against ``pw.x``.

``pw.x`` runs a ``rel-`` dataset without ``lspinorb`` as its ``j``-averaged form
(``average_pp``, called from ``setup.f90`` and again from ``read_file_new.f90``
for ``projwfc.x``), and so does this code since I123
(:mod:`defuqumat.pseudo.average`). Both datasets used here are ONCVPSP files
with ten projectors, which ``pw.x`` lists as **6 beta functions**: that line is
how the reference shows it took the averaged path, and the first test reads it.

Measured with the local ``pw.x`` 7.5 (serial) on 2026-11-26:

    case                       quantity             defuqumat - pw.x
    se-rel-nosoc-tiny          total energy         2.9e-9 Ry
    (Se3, 15 Ry, Gamma,        eigenvalues          4.1e-5 eV (printed to 1e-4)
     conv_thr 1e-12)           forces               7.8e-7 Ry/bohr (|F| 6.9e-2)
                               stress               5.4e-9 Ry/bohr^3
    se-rel-nosoc               total energy         1.0e-9 Ry
    (Se3, 25 Ry, 3x3x2,        eigenvalues          5.0e-5 eV
     conv_thr 1e-11)           forces               9.2e-7 Ry/bohr (|F| 1.2e-2)
                               stress               2.1e-9 Ry/bohr^3
    ni-rel-lsda                total energy         1.5e-8 Ry
    (Ni, 45 Ry, 4x4x4+1,       eigenvalues          6.2e-5 eV
     nspin = 2)                Fermi energy         2e-5 eV
                               stress               1.8e-7 Ry/bohr^3 (|s| 0.13)
    ni-rel-noncolin            total energy         1.5e-8 Ry, and pw.x's own
    (spinors, no lspinorb,                          equals its LSDA to 1e-8
     moment along x)           eigenvalues          5.4e-5 eV (lowest 20 bands)

**The control.** The unaveraged dataset -- the file's ten ``j``-resolved
projectors used as though they were ``l``-resolved, which is what this code did
before the refusal that I123 replaced -- converges on ``se-rel-nosoc`` to a total
energy **3.36 Ry** above ``pw.x``'s, with eigenvalues 3.9 eV off and forces off
by 0.20 Ry/bohr. A mutation close to the answer, the ``(l+1)`` and ``l`` weights
of the merge exchanged, moves the energy by **0.109 Ry**, the eigenvalues by
0.14 eV and the forces by 4.5e-3 Ry/bohr, so every quantity above can tell the
right weights from wrong ones.

The projected density of states needed no code of its own: ``projwfc.x`` reads
the averaged dataset, so the columns are the averaged orbitals on real
harmonics (``atomic_wfc_nc`` up and down copies in a spinor run), which is what
:attr:`Calculation.pseudos` gives the projection. ``ni-rel-lsda`` is in
``test_pdos.py``'s table; the spinor branch is here. ``average_pp`` does not
move the orbitals' labels, so QE calls the 3d shell ``3P`` and the 4s ``3D``
in ``filproj``; the columns are compared by ``wfc``, ``l``, ``m`` and ``s_z``.
"""

from functools import lru_cache
from pathlib import Path

import jax
import numpy as np
import pytest

from defuqumat import Calculator
from defuqumat.io import read_qe_output
from defuqumat.units import RY_TO_EV

pytestmark = pytest.mark.regression

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: The measured figures above with a margin of three to ten, not the suite's
#: generic bounds: ``FORCE_RY_BOHR`` is 1e-4, which the swapped-weight mutation
#: (4.5e-3) passes only by a factor of 45 and the eigenvalue bound of 2e-3 eV by
#: less than two orders.
ENERGY_RY = 2.0e-8
EIGENVALUE_EV = 2.0e-4
FORCE_RY_BOHR = 5.0e-6
STRESS_RY_BOHR3 = 5.0e-8
NICKEL_STRESS_RY_BOHR3 = 1.0e-6

#: The SCF thresholds the references were converged to.
CONV_THR = {
    "se-rel-nosoc-tiny": 1e-12,
    "se-rel-nosoc": 1e-11,
    "ni-rel-lsda": 1e-11,
    "ni-rel-noncolin": 1e-11,
    "ni-rel-noncolin-nosym": 1e-11,
}


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """Four cells, an SCF and a strain gradient each; the results stay cached."""
    yield
    jax.clear_caches()


@lru_cache(maxsize=2)
def _calculator(case: str) -> Calculator:
    return Calculator.from_file(CASES / f"{case}.in", PSEUDO, announce=False)


@lru_cache(maxsize=2)
def _scf(case: str):
    return _calculator(case).get_scf(conv_thr=CONV_THR[case], max_iterations=200)


def _reference(case: str):
    path = CASES / f"reference.out.{case}"
    if not path.is_file():
        pytest.skip(f"no pw.x reference for {case}")
    return read_qe_output(path)


def _eigenvalue_error(case: str, scf, reference, bands: int | None = None) -> float:
    ours = np.asarray(scf.eigenvalues_by_spin) * RY_TO_EV
    theirs = np.asarray(reference.eigenvalues)
    assert ours.shape == theirs.shape
    return float(np.abs(ours - theirs)[..., :bands].max())


# --------------------------------------------------------------------------
# The gate: one cell, every quantity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["se-rel-nosoc-tiny", "ni-rel-lsda"])
def test_pw_x_and_this_code_both_run_the_averaged_projectors(case):
    """``6 beta functions`` in the output, six projectors and their channels here."""
    reference = (CASES / f"reference.out.{case}").read_text()
    assert "6 beta functions" in reference
    pseudo = _calculator(case).pseudos[0]
    assert pseudo.averaged_from is not None and pseudo.averaged_from.nbeta == 10
    assert [p.l for p in pseudo.projectors] == [0, 0, 1, 1, 2, 2]


def test_selenium_at_gamma_matches_pw_x():
    """Energy, eigenvalues, forces and stress of the tiny cell."""
    case = "se-rel-nosoc-tiny"
    reference = _reference(case)
    scf = _scf(case)
    assert scf.converged
    assert scf.total_energy == pytest.approx(reference.total_energy, abs=ENERGY_RY)
    assert _eigenvalue_error(case, scf, reference) < EIGENVALUE_EV
    forces = np.asarray(_calculator(case).get_forces().forces)
    assert np.abs(forces - reference.forces).max() < FORCE_RY_BOHR
    stress = np.asarray(_calculator(case).get_stress().tensor)
    assert np.abs(stress - reference.stress).max() < STRESS_RY_BOHR3


# --------------------------------------------------------------------------
# The slow set: the converged cells, the magnet and the control
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_selenium_matches_pw_x():
    """The same comparison on 3x3x2 and 25 Ry, with three empty bands."""
    case = "se-rel-nosoc"
    reference = _reference(case)
    scf = _scf(case)
    assert scf.total_energy == pytest.approx(reference.total_energy, abs=ENERGY_RY)
    assert _eigenvalue_error(case, scf, reference) < EIGENVALUE_EV
    assert scf.homo * RY_TO_EV == pytest.approx(reference.homo, abs=EIGENVALUE_EV)
    assert scf.lumo * RY_TO_EV == pytest.approx(reference.lumo, abs=EIGENVALUE_EV)
    forces = np.asarray(_calculator(case).get_forces().forces)
    assert np.abs(forces - reference.forces).max() < FORCE_RY_BOHR
    stress = np.asarray(_calculator(case).get_stress().tensor)
    assert np.abs(stress - reference.stress).max() < STRESS_RY_BOHR3


@pytest.mark.slow
def test_nickel_lsda_matches_pw_x():
    """A magnet, and the averaged orbitals in the starting wavefunctions.

    The stress is 0.13 Ry/bohr^3 (-19675 kbar) because 45 Ry is half of what the
    dataset asks for; it is a derivative of the same energy in both codes all the
    same, which is what is compared.
    """
    case = "ni-rel-lsda"
    reference = _reference(case)
    scf = _scf(case)
    assert scf.total_energy == pytest.approx(reference.total_energy, abs=ENERGY_RY)
    assert _eigenvalue_error(case, scf, reference) < EIGENVALUE_EV
    assert scf.fermi_energy * RY_TO_EV == pytest.approx(
        reference.fermi_energy, abs=EIGENVALUE_EV)
    assert float(np.asarray(scf.magnetization)) == pytest.approx(
        reference.magnetization, abs=5e-3)
    stress = np.asarray(_calculator(case).get_stress().tensor)
    assert np.abs(stress - reference.stress).max() < NICKEL_STRESS_RY_BOHR3


@pytest.mark.slow
def test_nickel_spinors_without_spin_orbit_coupling_match_pw_x_and_the_lsda():
    """``noncolin`` without ``lspinorb`` averages as well, and the moment's axis is free.

    Without spin-orbit coupling a moment along ``x`` costs what one along ``z``
    does, so the total is the collinear run's in both codes. The two codes
    reduce the 4x4x4 mesh to different representatives of ten of its twenty
    stars (the multiset of weights is the same), so each of this run's k-points
    is compared with the ``pw.x`` k-point whose spectrum it matches.
    """
    case = "ni-rel-noncolin"
    reference = _reference(case)
    collinear = _reference("ni-rel-lsda")
    assert reference.total_energy == pytest.approx(collinear.total_energy, abs=1e-8)
    scf = _scf(case)
    assert scf.total_energy == pytest.approx(reference.total_energy, abs=ENERGY_RY)
    ours = np.asarray(scf.eigenvalues_by_spin)[0] * RY_TO_EV
    theirs = np.asarray(reference.eigenvalues)[0]
    low = ours.shape[-1] - 6  # the top six of 26 are empty and carried along
    best = [min(np.abs(ours[k, :low] - theirs[q, :low]).max() for q in range(len(theirs)))
            for k in range(len(ours))]
    assert max(best) < EIGENVALUE_EV
    assert sorted(np.round(np.asarray(_calculator(case).system.kpoints.weights), 8)) == (
        sorted(np.round(np.asarray(reference.weights), 8)))


def _read_filproj(path: Path):
    """``projwfc.x``'s ``filproj``: ``(labels, proj[nwfc, nbnd, nk])``."""
    lines = path.read_text().splitlines()
    index = 0
    while True:
        parts = lines[index].split()
        if len(parts) == 3 and all(p.lstrip("-").isdigit() for p in parts):
            natomwfc, nk, nbnd = map(int, parts)
            break
        index += 1
    index += 2
    labels, proj = [], np.zeros((natomwfc, nbnd, nk))
    for column in range(natomwfc):
        labels.append(lines[index].split())
        index += 1
        for _ in range(nk * nbnd):
            ik, ibnd, value = lines[index].split()
            proj[column, int(ibnd) - 1, int(ik) - 1] = float(value)
            index += 1
    return labels, proj


@pytest.mark.slow
def test_the_spinor_projection_is_projwfc_x_s():
    """``atomic_wfc_nc`` on the averaged orbitals: the branch the old refusal sat on.

    Measured: the twenty columns agree in ``(wfc, l, m, s_z)``; summed over each
    degenerate group of occupied bands (rule D4), the projections agree to
    4.0e-5 with ``filproj``'s ten decimals, where band by band they differ by up
    to 0.49 inside a multiplet; the Loewdin total is 17.76376 against 17.7638.
    With the weights of the ``chi`` merge exchanged the sums are 6.6e-4 apart,
    so the bound of 2e-4 sees the orbitals' weights and not only their number.
    """
    from defuqumat.projwfc.projections import atomic_projections, calculation_channels

    path = CASES / "reference.ni-rel-noncolin.projwfc_up"
    if not path.is_file():
        pytest.skip("no projwfc.x reference for ni-rel-noncolin")
    labels, reference = _read_filproj(path)
    calculator = _calculator("ni-rel-noncolin-nosym")
    scf = calculator.get_scf(conv_thr=CONV_THR["ni-rel-noncolin-nosym"],
                             diago_full_acc=True, max_iterations=200)
    calculation = calculator.calculation
    states = np.asarray(scf.wavefunctions)
    states = states.reshape((1,) + states.shape[-3:])
    projections = np.asarray(atomic_projections(calculation, states, symmetrize=False))
    ours = np.transpose(projections[0], (1, 2, 0))  # (nwfc, nbnd, nk)
    channels = calculation_channels(calculation)

    assert len(channels) == len(labels) == 20
    for label, channel in zip(labels, channels):
        assert (int(label[4]), int(label[5]), int(label[6]), float(label[7])) == (
            channel.wfc, channel.l, channel.m + 1, channel.s_z)

    occupations = np.asarray(scf.occupations)
    occupations = occupations.reshape(occupations.shape[-2:])
    per_band = np.abs(occupations).max(axis=0)
    occupied = int(np.count_nonzero(per_band > 1e-3 * per_band.max()))
    eigenvalues = np.asarray(scf.eigenvalues).reshape(-1, ours.shape[1])
    worst = 0.0
    for k in range(ours.shape[2]):
        start = 0
        for band in range(1, occupied + 1):
            if band == occupied or eigenvalues[k, band] - eigenvalues[k, band - 1] > 1e-5:
                worst = max(worst, np.abs(ours[:, start:band, k].sum(1)
                                          - reference[:, start:band, k].sum(1)).max())
                start = band
    assert worst < 2e-4


@pytest.mark.slow
def test_the_unaveraged_dataset_is_far_from_pw_x(monkeypatch):
    """The control: the file's ``j`` channels used as ``l`` channels, forced.

    Measured 3.55 Ry on the tiny cell (3.36 on ``se-rel-nosoc``), with 10
    projectors and 102 channels where the averaged run has 6 and 54; asserted
    at 1 Ry.
    """
    import defuqumat.calculator as calculator_module
    import defuqumat.scf.driver as driver_module

    def unaveraged(system, pseudos, **_):
        return tuple(getattr(p, "averaged_from", None) or p for p in pseudos)

    monkeypatch.setattr(calculator_module, "datasets_for_run", unaveraged)
    monkeypatch.setattr(driver_module, "datasets_for_run", unaveraged)
    case = "se-rel-nosoc-tiny"
    reference = _reference(case)
    calculator = Calculator.from_file(CASES / f"{case}.in", PSEUDO, announce=False)
    assert calculator.pseudos[0].nbeta == 10
    scf = calculator.get_scf(conv_thr=1e-8, max_iterations=200)
    assert abs(scf.total_energy - reference.total_energy) > 1.0
