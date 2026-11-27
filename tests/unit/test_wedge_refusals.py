"""The wedge refusals that stand after the wedge unit, each fired by name.

No SCF here: every guard reads the calculation alone. The transverse spin
susceptibility had no test firing its wedge refusal at all; it is the first one
below.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import parse_pw_input, read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation
from defuqumat.system import build_system

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


def _calculation(text: str) -> Calculation:
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def test_a_magnon_on_a_symmetry_reduced_k_set_is_refused():
    """``ni-fcc-magnon.in`` with its ``nosym``/``noinv`` taken out.

    ``X_0(G, G')`` at ``q`` needs the states at ``k + q`` from the same set,
    which a wedge does not hold, and a magnetic group besides; the committed
    cell, which carries ``nosym``, passes the same guard.
    """
    from defuqumat.tddft.spinchi0 import require_a_transverse_regime

    text = (CASES / "ni-fcc-magnon.in").read_text()
    reduced = _calculation(text.replace("nosym = .true., noinv = .true.", ""))
    assert reduced.system.kpoints.nk < 64
    with pytest.raises(NotImplementedError, match="full k-grid"):
        require_a_transverse_regime(reduced)
    require_a_transverse_regime(_calculation(text))


SILICON = (CASES / "si-epsilon-unshifted.in").read_text()


@pytest.mark.parametrize("quantity", ["chi_0", "a tunnelling spectrum"])
def test_a_shifted_wedge_is_refused_and_the_unshifted_one_is_not(quantity):
    """A shifted grid's wedge unfolds uniformly, but onto its star closure.

    ``4 4 4 1 1 1`` on fcc silicon: 10 points, which the 96 operations unfold
    onto 256 uniformly weighted points, not the grid's 64. The completion is
    then exact for the closure and not for the grid (D22: chi_0 4.2e-6 and STS
    2.6e-8 against the explicit closure, 0.41 and 0.14 off the shifted grid),
    so the set is refused; the unshifted wedge, which unfolds onto its own 64,
    passes the same guard.
    """
    from defuqumat.system.wedge import wedge_group
    from defuqumat.tddft.chi0 import require_a_sum_over_states_regime
    from defuqumat.workflows.stm import _refuse_a_reduced_k_set

    shifted = _calculation(SILICON.replace(" 4 4 4 0 0 0", " 4 4 4 1 1 1"))
    unshifted = _calculation(SILICON)
    assert shifted.system.kpoints.nk == 10
    if quantity == "chi_0":
        with pytest.raises(NotImplementedError, match="star closure"):
            require_a_sum_over_states_regime(shifted)
        require_a_sum_over_states_regime(unshifted)
    else:
        with pytest.raises(NotImplementedError, match="star closure"):
            _refuse_a_reduced_k_set(shifted.system)
        assert _refuse_a_reduced_k_set(unshifted.system).order == 96
    assert wedge_group(unshifted.system, quantity=quantity).order == 96


def test_a_two_channel_wedge_is_refused_for_chi_0_and_completed_for_the_spectrum():
    """Collinear ``nspin = 2``: ``chi_0`` refuses it, the spectrum completes it.

    Its group carries no ``t_rev``, so :func:`wedge_group` does not see it as
    magnetic. ``chi_0`` refuses it itself, with no number behind it; the
    tunnelling spectrum takes it since its two channels were measured on a
    polarized hydrogen chain (``notes/incompat/magwedge.md``).
    """
    from defuqumat.tddft.chi0 import require_a_sum_over_states_regime
    from defuqumat.workflows.stm import _refuse_a_reduced_k_set

    text = SILICON.replace(
        "ecutwfc = 18.0", "ecutwfc = 18.0, nspin = 2, starting_magnetization(1) = 0.0,\n    tot_magnetization = 0")
    polarized = _calculation(text)
    assert polarized.system.nspin == 2 and polarized.system.kpoints.nk == 8
    with pytest.raises(NotImplementedError, match="nspin = 1 run only"):
        require_a_sum_over_states_regime(polarized)
    assert _refuse_a_reduced_k_set(polarized.system).order == 96


def test_a_spinor_wedge_without_a_moment_is_completed_for_the_spectrum_on_norm_conserving_datasets_only():
    """The spectrum's guard on a spinor wedge without a moment, both sides.

    Measured on norm-conserving datasets against the whole grid (bcc Nb 1.1e-9,
    trigonal Se 3.2e-8, ``notes/incompat/magwedge.md``, "Verification"), so a
    norm-conserving spinor wedge passes; an ultrasoft one (``pt-soc.in``) is
    still refused, and so is any spinor wedge without a moment when the datasets
    are not passed, since the guard cannot then tell which kind they are. The
    magnetic spinor wedge (nickel) passes with or without them.
    """
    from defuqumat.workflows.stm import _refuse_a_reduced_k_set

    selenium = _calculation((CASES / "se-trigonal-soc.in").read_text().replace(
        "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", " 3 3 3 0 0 0"))
    system = selenium.system
    assert system.noncolin and system.nspin_mag == 1 and system.kpoints.nk == 7
    assert _refuse_a_reduced_k_set(system, selenium.pseudos).order == 12
    for missing in ((), None):
        with pytest.raises(NotImplementedError, match="no datasets given to tell"):
            _refuse_a_reduced_k_set(system, missing)

    platinum = _calculation((CASES / "pt-soc.in").read_text())
    spinor = platinum.system
    assert spinor.noncolin and spinor.nspin_mag == 1 and spinor.kpoints.nk < 8
    assert platinum.pseudos[0].augmentation is not None
    with pytest.raises(NotImplementedError, match="non-magnetic spinor wedge on an ultrasoft or PAW"):
        _refuse_a_reduced_k_set(spinor, platinum.pseudos)
    with pytest.raises(NotImplementedError, match="non-magnetic spinor wedge"):
        _refuse_a_reduced_k_set(spinor)

    magnet = build_system(parse_pw_input(MAGNETIC))
    assert _refuse_a_reduced_k_set(magnet).order == 16


#: fcc nickel with spin-orbit coupling and the moment along z, ``nosym`` taken
#: out: 13 of the 64 points, cut by the 16 operations of ``4/mm'm'``, 8 of them
#: carrying time reversal. The cell of ``notes/incompat/magwedge.md``.
MAGNETIC = (CASES / "ni-soc-nosym.in").read_text().replace(" nosym = .true.,", "")


def test_a_magnetic_wedge_is_completed_for_the_consumers_measured_on_one():
    """The five lifted consumers take the magnetic group, ``t_rev`` and all.

    The optical conductivity, the quantum metric, the shift current,
    second-harmonic generation and the tunnelling spectrum each opt in with
    ``magnetic=True`` after a
    number against the whole grid (``notes/incompat/magwedge.md``); here only
    the guards are read, so no SCF runs.
    """
    from defuqumat.response.conductivity import _wedge, require_a_conductivity_regime
    from defuqumat.response.photocurrent import wedge
    from defuqumat.workflows.stm import _refuse_a_reduced_k_set

    calculation = _calculation(MAGNETIC)
    assert calculation.system.kpoints.nk == 13
    group = _wedge(calculation)
    assert group.order == 16 and int(np.sum(group.antiunitary)) == 8
    require_a_conductivity_regime(calculation)
    assert wedge(calculation, "second-harmonic generation", magnetic=True).order == 16
    assert wedge(calculation, "the shift current", magnetic=True).order == 16
    from defuqumat.response.photocurrent import require_a_shift_current_regime

    # past the wedge, the shift current refuses nickel for being a metal
    with pytest.raises(NotImplementedError, match="of a metal"):
        require_a_shift_current_regime(calculation)
    assert _refuse_a_reduced_k_set(calculation.system).order == 16


@pytest.mark.parametrize("consumer", ["chi_0", "transport", "unlifted caller"])
def test_a_magnetic_wedge_is_refused_by_every_consumer_not_measured_on_one(consumer):
    """What still refuses a magnetic wedge, each by name.

    ``chi_0`` refuses a spinor with a moment before the k-set is read; a
    vertical transmission map completes over the unitary half alone, which is
    the whole spatial group only without a moment; and any caller that does not
    pass ``magnetic=True`` is refused by :func:`wedge_group` itself.
    """
    from defuqumat.system.wedge import wedge_group

    calculation = _calculation(MAGNETIC)
    if consumer == "chi_0":
        from defuqumat.tddft.chi0 import require_a_sum_over_states_regime

        with pytest.raises(NotImplementedError, match="textured spinor"):
            require_a_sum_over_states_regime(calculation)
    elif consumer == "transport":
        from defuqumat.workflows.transport import _vertical_wedge

        text = (CASES / "co-slab-forcetheorem-per.in").read_text()
        for old, new in (("nosym = .true.", ""), ("lforcet = .true.", ""),
                         ("calculation='nscf'", "calculation='scf'"),
                         ("4 4 1 1 1 0", "4 4 1 0 0 0")):
            text = text.replace(old, new)
        slab = build_system(parse_pw_input(text))
        assert slab.kpoints.nk < 16
        with pytest.raises(NotImplementedError,
                           match="vertical transmission map on a symmetry-reduced k-set of a magnetic run"):
            _vertical_wedge(slab, 2, None, None)
    else:
        with pytest.raises(NotImplementedError, match="magnetic run"):
            wedge_group(calculation.system, quantity="a quantity")
        assert wedge_group(calculation.system, quantity="a quantity", scalar=True).order == 16


#: Zincblende AlAs in ``B_field(3) = 0.05`` Ry, ``nosym``/``noinv`` taken out:
#: ``-4 2'm'``, 8 operations of which 4 carry time reversal, and no inversion,
#: so a polar rank-3 tensor survives its average. The cell of the SHG number in
#: ``notes/incompat/magwedge.md``; only its group is built here, with no SCF.
ALAS_IN_A_FIELD = (CASES / "alas-magnetoelectric.in").read_text().replace(
    "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", " 4 4 4 0 0 0")


def test_the_magnetic_completions_are_their_explicit_sums_and_leave_a_plain_group_alone():
    """The two code changes of the magnetic wedge, on random arrays, no SCF.

    On silicon's group (``Oh`` twice over, the second copy time reversal) the
    tip orbit is still the unitary half and SHG still takes the real part per
    k-point. On a magnetic group SHG completes ``A + i B`` over the unitary half
    and ``A - i B`` over the anti-unitary one, checked on AlAs in a field
    (``-4 2'm'``): the group must not hold inversion, since a polar rank-3
    tensor averaged over one that does is zero whatever the anti-unitary image,
    and this check then could not fail (it was on nickel's ``4/mm'm'`` until the
    verification of 2026-11-26). On nickel's group all 16 spatial operations are
    kept by the tip orbit, and the spin channels read at ``g(r)`` are turned
    back by ``det(R) (-1)^t_rev R^T``.
    """
    from defuqumat.response import shg
    from defuqumat.system.wedge import wedge_group
    from defuqumat.workflows.stm import _spatial_operations, _turned_back

    plain = wedge_group(_calculation(SILICON).system, quantity="probe")
    assert np.array_equal(_spatial_operations(plain), np.flatnonzero(~plain.antiunitary))
    assert not shg._magnetic(plain)

    polar = wedge_group(build_system(parse_pw_input(ALAS_IN_A_FIELD)), quantity="probe",
                        magnetic=True)
    assert polar.order == 8 and int(np.sum(polar.antiunitary)) == 4 and shg._magnetic(polar)
    assert not np.any(np.all(np.isclose(polar.rotations, -np.eye(3)), axis=(1, 2)))

    rng = np.random.default_rng(3)
    parts = rng.normal(size=(2, 3, 2, 3, 3, 3)) + 1j * rng.normal(size=(2, 3, 2, 3, 3, 3))

    def explicit(sign):
        """The average with ``A + sign i B`` on the anti-unitary half."""
        total = np.zeros(parts.shape[1:], complex)
        for rotation, anti in zip(polar.rotations, polar.antiunitary):
            term = parts[0] + (sign if anti else 1.0) * 1j * parts[1]
            total += np.einsum("ai,bj,ck,pwijk->pwabc", rotation, rotation, rotation, term)
        return total / polar.order

    right, wrong = explicit(-1.0), explicit(+1.0)
    # the anti-unitary image is visible on this group: 1.64 of max|right| 2.03
    assert np.max(np.abs(wrong - right)) > 0.3 * np.max(np.abs(right)) > 0.1
    assert np.allclose(shg._completed(parts, polar), right, rtol=0, atol=1e-13)

    group = wedge_group(_calculation(MAGNETIC).system, quantity="probe", magnetic=True)
    assert shg._magnetic(group) and len(_spatial_operations(group)) == 16

    channels = rng.normal(size=(4, 2, 16, 5))
    turned = _turned_back(group, channels)
    for s, (rotation, anti) in enumerate(zip(group.rotations, group.antiunitary)):
        sign = np.sign(np.linalg.det(rotation)) * (-1.0 if anti else 1.0)
        assert np.allclose(turned[1:, :, s], sign * np.einsum("ji,jep->iep", rotation,
                                                              channels[1:, :, s]))
    assert np.array_equal(turned[0], channels[0])


def test_time_reversal_with_a_translation_takes_the_plain_branches():
    """An antiferromagnet whose time reversal comes with a half translation.

    Its anti-unitary operations have the rotations of the unitary half, so SHG
    takes the real part per k-point (the partner of ``k`` is ``-k``, whose
    coefficients are the conjugates, the translation dropping out of every
    closed product), and the tip orbit keeps both copies, which are different
    points. Built by hand, since no committed cell has such a group; it is
    admitted and not measured (``notes/incompat/magwedge.md``).

    **The case is unreachable today**: :func:`~defuqumat.system.symmetry.
    find_symmetries` does not return a pure ``T{E|t}``. On bcc iron in its
    conventional cell with opposite moments at the corner and the centre, the
    antiferromagnet that operation belongs to, the cell is a supercell and the
    magnetic group comes out with 16 operations, 8 anti-unitary, every one with
    its own rotation and no translation, so SHG takes the magnetic branch there
    (``notes/incompat/magwedge-ver/reach.py``). So this pins the branch choice
    for the day such a group is built, not a path any input takes now.
    """
    from defuqumat.response import shg
    from defuqumat.system.wedge import WedgeGroup
    from defuqumat.workflows.stm import _spatial_operations

    c2z = np.diag([-1.0, -1.0, 1.0])
    rotations = np.array([np.eye(3), c2z, np.eye(3), c2z])
    half = np.array([0.5, 0.5, 0.5])
    group = WedgeGroup(rotations=rotations,
                       antiunitary=np.array([False, False, True, True]),
                       crystal=rotations.copy(),
                       translations=np.array([np.zeros(3), np.zeros(3), half, half]))
    assert not shg._magnetic(group)
    assert len(_spatial_operations(group)) == 4
