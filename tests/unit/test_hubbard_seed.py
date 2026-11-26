"""Seeding an orbital order, and reading the natural-orbital occupations back.

``seed_occupations`` puts chosen orbital occupations on chosen atoms, along each
atom's own spin axis, and ``occupation_eigenvalues`` (``SCFResult.
hubbard_eigenvalues``) gives the eigenvalues ``write_ns`` and ``write_ns_nc``
print. Both were asked for by the Fe2S2 spiral project, which seeded its spinor
runs with a builder of its own and could read only the spin traces back.

No SCF here: the FeO cell of the guide only builds its ``Calculation``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from defuqumat.hubbard import occupation_eigenvalues, seed_occupations
from defuqumat.hubbard.occupations import spinor_ns_components
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system.builder import build_system

ROOT = Path(__file__).resolve().parents[2]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
FEO = (ROOT / "docs" / "figures" / "dft-plus-u_feo" / "feo.in").read_text()

MAJORITY = [1.0] * 5
ONE_MINORITY = [0.0, 1.0, 0.0, 0.0, 0.0]          # the electron in xz alone


def _calculation(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def _spinor(angles):
    """FeO as a spinor run, the two irons along the directions ``angles`` give."""
    (t1, p1), (t2, p2) = angles
    return FEO.replace("    nspin=2,\n", (
        "    noncolin = .true.,\n"
        f"    angle1(2) = {t1}, angle2(2) = {p1}, angle1(3) = {t2}, angle2(3) = {p2},\n"))


def test_a_collinear_seed_fills_each_atoms_own_majority_channel():
    calculation = _calculation(FEO)
    ns = np.asarray(seed_occupations(calculation, {2: (MAJORITY, ONE_MINORITY),
                                                   3: (MAJORITY, ONE_MINORITY)}))
    # Fe1 has +0.5 and Fe2 -0.5: the majority is up on one and down on the other.
    slot1, slot2 = calculation.hubbard.atoms.index(2), calculation.hubbard.atoms.index(3)
    assert np.allclose(np.diag(ns[0, slot1, :5, :5]), MAJORITY)
    assert np.allclose(np.diag(ns[1, slot1, :5, :5]), ONE_MINORITY)
    assert np.allclose(np.diag(ns[1, slot2, :5, :5]), MAJORITY)
    assert np.allclose(np.diag(ns[0, slot2, :5, :5]), ONE_MINORITY)
    values = occupation_eigenvalues(ns, calculation.hubbard)
    assert np.allclose(values[2], [[1.0] * 5, [0.0] * 4 + [1.0]])


@pytest.mark.parametrize("angles", [((90, 0), (90, 180)), ((90, 90), (30, 200))],
                         ids=["x and -x", "y and a generic axis"])
def test_a_spinor_seed_keeps_each_axis_and_its_eigenvalues_are_the_seed(angles):
    calculation = _calculation(_spinor(angles))
    base = calculation.starting_ns()
    ns = seed_occupations(calculation, {2: (MAJORITY, ONE_MINORITY),
                                        3: (MAJORITY, ONE_MINORITY)}, base=base)
    _, before = spinor_ns_components(base)
    _, after = spinor_ns_components(ns)
    for atom in (2, 3):
        slot = calculation.hubbard.atoms.index(atom)
        axis_before = np.real(np.trace(np.asarray(before)[:, slot], axis1=-2, axis2=-1))
        axis_after = np.real(np.trace(np.asarray(after)[:, slot], axis1=-2, axis2=-1))
        assert np.allclose(axis_after / np.linalg.norm(axis_after),
                           axis_before / np.linalg.norm(axis_before), atol=1e-12)
        # five up along the axis and one down: a moment of 4 along it
        assert np.linalg.norm(axis_after) == pytest.approx(4.0, abs=1e-12)
    values = occupation_eigenvalues(ns, calculation.hubbard)
    assert np.allclose(values[2], [0.0] * 4 + [1.0] * 6, atol=1e-12)


def test_the_spinor_eigenvalues_are_the_density_matrix_ones():
    """The convention check that an orbital-diagonal seed cannot make.

    One electron in ``(|m0 up> + i |m1 down>) / sqrt 2``, an entangled spin and
    orbital state. Its density matrix has the eigenvalues 0, ..., 0, 1. The same
    matrix with only the spin labels transposed has a negative eigenvalue, -1/2,
    so an assembly that took the packed order the wrong way round in one label
    reads differently. The packed entry is ``ns[2 s1 + s2, m1, m2] =
    rho[(s2, m2), (s1, m1)]`` (:func:`spinor_ns_components`).
    """
    calculation = _calculation(_spinor(((90, 0), (90, 180))))
    setup = calculation.hubbard
    ldim, ldmx = 5, setup.ldmx
    psi = np.zeros((2, ldim), dtype=complex)
    psi[0, 0], psi[1, 1] = 1 / np.sqrt(2), 1j / np.sqrt(2)
    rho = np.einsum("am,bn->ambn", psi, psi.conj())            # rho[(a, m), (b, n)]
    ns = np.zeros((4, setup.nslot, ldmx, ldmx), dtype=complex)
    for s1 in range(2):
        for s2 in range(2):
            ns[2 * s1 + s2, 0, :ldim, :ldim] = rho[s2, :, s1, :].T
    values = occupation_eigenvalues(ns, setup)[setup.atoms[0]]
    assert np.allclose(values, [0.0] * 9 + [1.0], atol=1e-12)
    partial = rho.transpose(2, 1, 0, 3).reshape(2 * ldim, 2 * ldim)  # spin labels swapped
    assert np.linalg.eigvalsh(partial).min() == pytest.approx(-0.5, abs=1e-12)


def test_a_seed_is_refused_where_it_means_nothing():
    calculation = _calculation(FEO)
    with pytest.raises(ValueError, match="no Hubbard U"):
        seed_occupations(calculation, {0: (MAJORITY, ONE_MINORITY)})
    with pytest.raises(ValueError, match="5 majority"):
        seed_occupations(calculation, {2: ([1.0] * 3, ONE_MINORITY)})
    with pytest.raises(ValueError, match="between 0 and 1"):
        seed_occupations(calculation, {2: ([2.0] * 5, ONE_MINORITY)})


def test_the_result_carries_the_eigenvalues_beside_the_traces():
    from defuqumat.scf.driver import run_scf

    text = (ROOT / "tests" / "data" / "qe" / "alas-ldau.in").read_text().replace(
        "    nosym = .true.\n    noinv = .true.\n", "")
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    scf = run_scf(system, pseudos, conv_thr=1e-8)
    values = scf.hubbard_eigenvalues
    traces = scf.hubbard_occupations
    assert set(values) == set(traces) == {1}
    assert values[1].shape == (1, 3)          # nspin = 1, the As 4p shell
    assert np.all((values[1] > 0.0) & (values[1] < 1.0))
    assert values[1].sum() == pytest.approx(traces[1][0], abs=1e-12)
