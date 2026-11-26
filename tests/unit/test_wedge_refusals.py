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


def test_a_two_channel_wedge_is_refused_for_chi_0_and_the_spectrum():
    """Collinear ``nspin = 2`` reaches the completion with no number behind it.

    Its group carries no ``t_rev``, so :func:`wedge_group` does not see it as
    magnetic; the two consumers refuse it themselves.
    """
    from defuqumat.tddft.chi0 import require_a_sum_over_states_regime
    from defuqumat.workflows.stm import _refuse_a_reduced_k_set

    text = SILICON.replace(
        "ecutwfc = 18.0", "ecutwfc = 18.0, nspin = 2, starting_magnetization(1) = 0.0,\n    tot_magnetization = 0")
    polarized = _calculation(text)
    assert polarized.system.nspin == 2 and polarized.system.kpoints.nk == 8
    with pytest.raises(NotImplementedError, match="nspin = 1 run only"):
        require_a_sum_over_states_regime(polarized)
    with pytest.raises(NotImplementedError, match="a collinear nspin = 2 or a non-magnetic"):
        _refuse_a_reduced_k_set(polarized.system)


#: fcc nickel with spin-orbit coupling and the moment along z, ``nosym`` taken
#: out: 13 of the 64 points, cut by the 16 operations of ``4/mm'm'``, 8 of them
#: carrying time reversal. The cell of ``notes/incompat/magwedge.md``.
MAGNETIC = (CASES / "ni-soc-nosym.in").read_text().replace(" nosym = .true.,", "")


def test_a_magnetic_wedge_is_completed_for_the_consumers_measured_on_one():
    """The four lifted consumers take the magnetic group, ``t_rev`` and all.

    The optical conductivity, the quantum metric, second-harmonic generation
    and the tunnelling spectrum each opt in with ``magnetic=True`` after a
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
    assert _refuse_a_reduced_k_set(calculation.system).order == 16


@pytest.mark.parametrize("consumer", ["shift current", "chi_0", "transport",
                                      "unlifted caller"])
def test_a_magnetic_wedge_is_refused_by_every_consumer_not_measured_on_one(consumer):
    """What still refuses a magnetic wedge, each by name.

    The shift current has no norm-conserving magnetic insulator to be measured
    on; ``chi_0`` refuses a spinor with a moment before the k-set is read; a
    vertical transmission map completes over the unitary half alone, which is
    the whole spatial group only without a moment; and any caller that does not
    pass ``magnetic=True`` is refused by :func:`wedge_group` itself.
    """
    from defuqumat.system.wedge import wedge_group

    calculation = _calculation(MAGNETIC)
    if consumer == "shift current":
        from defuqumat.response.photocurrent import require_a_shift_current_regime

        with pytest.raises(NotImplementedError,
                           match="the shift current on a symmetry-reduced k-set of a magnetic run"):
            require_a_shift_current_regime(calculation)
    elif consumer == "chi_0":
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
