"""What the spinor force and stress still refuse, checked in the fast gate.

P46 narrowed :func:`defuqumat.forces.energy.reject_spinors` rather than deleting
it, and four things stayed refused, each for its own missing term. Those four
assertions used to live in ``tests/regression/test_spinor_forces.py``, which is
marked ``slow`` in its entirety and takes a quarter of an hour -- so a refusal
lifted by accident would not have been caught until someone ran the slow set,
which by ``PLAN.md`` P38's account is where three phases' claims had already
drifted unnoticed.

They are here instead, and they are **not** slow, because a refusal fires on the
*calculation* and not on a converged state: three of the four need no SCF at all
and the other two need one iteration, which is enough to have a
:class:`~defuqumat.forces.energy.FrozenState` to hand in. That is the whole
reason this file is cheap -- the expensive part of the sibling file is the
physics, and a refusal has none.

``notes/GAPS.md`` §4 is the argument for the file existing: almost every gap that
sweep found was *the same guard missing from a sibling entry point*, and the
general answer it asks for is to enumerate the paths that reach a refusal and
assert it fires on each. This is that, for the one phase that lifted a refusal
half-way.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from defuqumat.forces import compute_forces
from defuqumat.forces.energy import energy_at, reject_spinor_spiral, state_from_result
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.system import build_system

pytestmark = [pytest.mark.unit]

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"


@lru_cache(maxsize=2)
def _calculation(case: str, pseudo_dir: Path):
    """The calculation alone -- which is all a refusal is a function of."""
    system = build_system(read_pw_input(CASES / f"{case}.in"))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


@lru_cache(maxsize=1)
def _one_iteration(case: str, pseudo_dir: Path):
    """A state to hand in, and deliberately not a converged one.

    The two refusals below fire before anything reads a number out of it, so
    paying for convergence would buy nothing at all -- and this file's whole
    point is that it costs seconds.
    """
    calculation = _calculation(case, pseudo_dir)
    result = run_scf(calculation.system, calculation.pseudos, calculation=calculation,
                     max_iterations=1, conv_thr=1.0)
    return calculation, result


@pytest.mark.slow
def test_the_analytic_expressions_still_refuse_a_spinor(pseudo_dir):
    """``force_us``/``stres_knl`` are a transcription with no spinor form.

    The functional does spinors; the six hand-derived expressions beside it do
    not, and a refusal that lived only inside the functional would not have
    reached them -- which is the shape of defect the whole refusal sweep is
    about.
    """
    from defuqumat.stress.analytic import analytic_terms

    calculation, result = _one_iteration("h4-noncolin-force", pseudo_dir)
    with pytest.raises(NotImplementedError, match="noncollinear|spinor"):
        compute_forces(calculation, result, method="analytic")
    with pytest.raises(NotImplementedError, match="noncollinear|spinor"):
        analytic_terms(calculation, state_from_result(result))


@pytest.mark.slow
def test_energy_at_refuses_a_spinor_unless_asked(pseudo_dir):
    """The default is still a refusal, and that is what guards the consumers.

    :mod:`defuqumat.response.elastic` calls ``energy_at`` directly and never
    reaches the Sternheimer solver's own ``noncolin`` guard, so the opt-in is
    what keeps a third derivative from inheriting a spinor path its first-order
    wavefunctions do not have.
    """
    calculation, result = _one_iteration("h4-noncolin-force", pseudo_dir)
    with pytest.raises(NotImplementedError, match="noncollinear"):
        energy_at(calculation, state_from_result(result))


def test_the_sternheimer_refusal_still_stands(pseudo_dir):
    """Phonons and the dielectric response are a different missing term.

    ``incdrhoscf_nc``/``set_int3_nc`` are a second implementation rather than a
    spin axis on this one, and that guard is not P46's to lift.
    """
    from defuqumat.response.sternheimer import require_a_sternheimer_regime

    with pytest.raises(NotImplementedError, match="noncollinear"):
        require_a_sternheimer_regime(_calculation("h4-noncolin-force", pseudo_dir))


def _with_hubbard(case: str, kind: str, label: str, pseudo_dir: Path):
    from defuqumat.io.pwin import parse_pw_input

    text = (CASES / f"{case}.in").read_text() + f"HUBBARD {{{kind}}}\nU {label} 4.0\n"
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def test_the_spiral_force_refuses_only_augmented_norm_atomic_projectors(pseudo_dir):
    """What the spiral force and stress cover, and the one thing they refuse.

    The force and the stress of a spiral are checked against the commensurate
    supercell at one density: norm-conserving (I20, I21), ultrasoft and PAW,
    and DFT+U with ``atomic`` and ``ortho-atomic`` projectors
    (``notes/incompat/spiral-forces.md``). ``norm-atomic`` is a property of the
    cell, so the supercell cannot check it; on a norm-conserving spiral it is
    checked against finite differences instead. All of those must pass the
    guard. ``norm-atomic`` on an ultrasoft or PAW spiral must not, at the force's
    gate and at the stress's.
    """
    for case in ("h-chain-spiral", "o-chain-spiral-us", "o-chain-spiral-paw"):
        calculation = _calculation(case, pseudo_dir)
        assert calculation.spiral
        reject_spinor_spiral(calculation)
    for kind in ("atomic", "ortho-atomic", "norm-atomic"):
        reject_spinor_spiral(_with_hubbard("h-chain-spiral", kind, "H-1s", pseudo_dir))
    for kind in ("atomic", "ortho-atomic"):
        reject_spinor_spiral(_with_hubbard("o-chain-spiral-us", kind, "O-2p", pseudo_dir))
    refused = _with_hubbard("o-chain-spiral-us", "norm-atomic", "O-2p", pseudo_dir)
    with pytest.raises(NotImplementedError, match="spin spiral with 'norm-atomic'"):
        reject_spinor_spiral(refused)
    from defuqumat.stress.energy import require_a_differentiable_cell

    with pytest.raises(NotImplementedError, match="spin spiral with 'norm-atomic'"):
        require_a_differentiable_cell(refused)


def test_the_spiral_force_refuses_a_fully_relativistic_paw_dataset():
    """Checked on a fully-relativistic ultrasoft spiral at ``soc_scale = 0``, not PAW.

    A stand-in carrying only what the guard reads, because the tree's
    fully-relativistic PAW datasets are heavy elements and the refusal is a
    function of four flags. The ultrasoft twin must pass.
    """
    import types

    paw = types.SimpleNamespace(spiral=True, hubbard=None, is_ultrasoft=True,
                                is_paw=True, lspinorb=True)
    with pytest.raises(NotImplementedError, match="fully-relativistic PAW"):
        reject_spinor_spiral(paw)
    reject_spinor_spiral(types.SimpleNamespace(spiral=True, hubbard=None, is_ultrasoft=True,
                                               is_paw=False, lspinorb=True))
