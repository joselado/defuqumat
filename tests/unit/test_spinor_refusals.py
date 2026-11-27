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


def test_a_paw_spiral_with_norm_atomic_projectors_is_refused(pseudo_dir):
    """The ``norm-atomic`` refusal on the PAW twin, not only the ultrasoft one.

    The guard reads ``is_ultrasoft``, which a PAW calculation also reports; a
    guard rewritten on ``is_paw`` or on the pseudopotential type would drop one
    of the two, so both are fired.
    """
    from defuqumat.stress.energy import require_a_differentiable_cell

    refused = _with_hubbard("o-chain-spiral-paw", "norm-atomic", "O-2p", pseudo_dir)
    assert refused.spiral and refused.is_paw
    with pytest.raises(NotImplementedError, match="spin spiral with 'norm-atomic'"):
        reject_spinor_spiral(refused)
    with pytest.raises(NotImplementedError, match="spin spiral with 'norm-atomic'"):
        require_a_differentiable_cell(refused)
    for kind in ("atomic", "ortho-atomic"):
        reject_spinor_spiral(_with_hubbard("o-chain-spiral-paw", kind, "O-2p", pseudo_dir))


_IODINE_SPIRAL = """ &control
    calculation = 'scf'
 /
 &system
    ibrav = 1, celldm(1) = 8.0, nat = 1, ntyp = 1,
    ecutwfc = 12.0, ecutrho = 48.0,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.05
    noncolin = .true., lspinorb = .true., soc_scale = 0.0
    nosym = .true.
    starting_magnetization(1) = 0.5
    angle1(1) = 90.0
    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25
 /
 &electrons
 /
ATOMIC_SPECIES
 I  126.904  I.rel-pbe-n-kjpaw_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
 I 0.0 0.0 0.0
K_POINTS {automatic}
 1 1 4 0 0 0
"""


def test_a_fully_relativistic_paw_spiral_is_refused_on_a_real_calculation(pseudo_dir):
    """The fully-relativistic PAW refusal on a ``Calculation``, at every entry point.

    The test above hands the guard a stand-in, which would pass on its own if
    ``Calculation`` stopped carrying ``lspinorb`` or ``is_paw`` under those
    names (the guard reads them with ``getattr(..., False)``). Here the
    iodine dataset at ``soc_scale = 0`` builds a spiral, and the refusal is
    fired at the guard, at the stress's door and at the frozen energy the
    force differentiates, each before any state is read.
    """
    from defuqumat.forces.energy import frozen_energy
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.stress import compute_stress

    system = build_system(parse_pw_input(_IODINE_SPIRAL))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    assert calculation.spiral and calculation.is_paw and calculation.lspinorb
    with pytest.raises(NotImplementedError, match="fully-relativistic PAW"):
        reject_spinor_spiral(calculation)
    with pytest.raises(NotImplementedError, match="fully-relativistic PAW"):
        compute_stress(calculation, None)
    with pytest.raises(NotImplementedError, match="fully-relativistic PAW"):
        frozen_energy(calculation, system.structure.positions, None, spinors=True)


def test_the_k_chunked_stress_on_a_spiral_is_the_single_pass(pseudo_dir):
    """A host store sends the force down the k-chunked walk, which a spiral now takes.

    What a streamed SCF on a card or a k-point pool hands back. The walk slices
    the per-k tables with ``at_rows``, which pairs each state row of a spiral
    with its two basis rows (``k + q/2``, ``k - q/2``); this used to be refused
    by name. On the one-atom hydrogen chain the force is zero by translation,
    so the number here is the stress, the walked route against the single pass
    on the device store of the same state; the force goes through the walk to
    show it runs. The cells with every force component away from zero, the
    augmented and Hubbard ones and the wrong pairings that must fail are
    ``notes/incompat/spiral-at-rows.md``.
    """
    import numpy as np

    from defuqumat.forces.chunked import wants_chunks
    from defuqumat.forces.energy import FrozenState
    from defuqumat.stress import compute_stress

    calculation, result = _one_iteration("h-chain-spiral", pseudo_dir)
    state = state_from_result(result)
    host = FrozenState(wavefunctions=np.asarray(state.wavefunctions), weights=state.weights,
                       eigenvalues=state.eigenvalues, entropy=state.entropy)
    assert wants_chunks(calculation, host) and not wants_chunks(calculation, state)
    walked = np.asarray(compute_stress(calculation, host).tensor)
    single = np.asarray(compute_stress(calculation, state).tensor)
    assert np.abs(single).max() > 1e-3, "a stress worth comparing"
    np.testing.assert_allclose(walked, single, rtol=0.0, atol=1e-10 * np.abs(single).max())
    assert np.isfinite(np.asarray(compute_forces(calculation, host).forces)).all()


#: The four regimes the guard admitted with no measured row until the fix round
#: (2026-11-27), each as a swap of ``o2-chain-spiral-us.in``: dataset, ``&system``
#: lines and the HUBBARD card.
_FIX_ROUND_REGIMES = {
    "fully-relativistic ultrasoft + U": (
        ("O.pz-rrkjus.UPF", "O.rel-pbe-n-rrkjus_psl.1.0.0.UPF"),
        "    lspinorb = .true., soc_scale = 0.0\n", "HUBBARD {atomic}\nU O-2p 4.0\n"),
    "PAW + U and J": (
        ("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"), "",
        "HUBBARD {atomic}\nU O-2p 4.0\nJ O-2p 1.0\n"),
    "ultrasoft ortho-atomic + U and J": (
        None, "", "HUBBARD {ortho-atomic}\nU O-2p 4.0\nJ O-2p 1.0\n"),
    "PBE ultrasoft under 'kubler'": (
        ("O.pz-rrkjus.UPF", "O.pbe-rrkjus.UPF"), "    noncollinear_gga = 'kubler'\n", ""),
}


@pytest.mark.slow
def test_the_four_regimes_measured_in_the_fix_round_pass_the_guard(pseudo_dir):
    """Measured against the supercell in the fix round, so both doors must admit them.

    On the triclinic three-oxygen cell at ``q = b3/3`` (``notes/incompat/spiral-forces.md``,
    fix round, item 2): the force to 8e-9 to 1.5e-8 Ry/bohr and the stress to 4e-10
    Ry/bohr^3 for the fully-relativistic ultrasoft dataset with U, PAW with U and J,
    ultrasoft ``ortho-atomic`` with U and J, and PBE ultrasoft under an explicit
    ``noncollinear_gga = 'kubler'`` (against a supercell started along the
    texture). Each is built here with no SCF, checked to resolve to the regime
    that was measured, and handed to the force's guard and the stress's door. A
    guard narrowed past them fails here; the ultrasoft ``norm-atomic`` twin must
    still fire, so a guard deleted outright fails too.
    """
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.stress.energy import require_a_differentiable_cell

    base = (CASES / "o2-chain-spiral-us.in").read_text()
    built = {}
    for name, (swap, extra, card) in _FIX_ROUND_REGIMES.items():
        text = base if swap is None else base.replace(*swap)
        assert swap is None or swap[1] in text
        text = text.replace("    noncolin = .true.\n", "    noncolin = .true.\n" + extra, 1)
        system = build_system(parse_pw_input(text + card))
        pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file) for s in system.structure.species)
        calculation = Calculation(system, pseudos)
        assert calculation.spiral and calculation.is_ultrasoft, name
        reject_spinor_spiral(calculation)
        require_a_differentiable_cell(calculation)
        built[name] = calculation
    rel = built["fully-relativistic ultrasoft + U"]
    assert rel.lspinorb and float(rel.system.soc_scale) == 0.0 and rel.hubbard is not None
    paw = built["PAW + U and J"]
    assert paw.is_paw and paw.hubbard.kind == 1 and paw.hubbard.projectors == "atomic"
    ortho = built["ultrasoft ortho-atomic + U and J"]
    assert ortho.hubbard.kind == 1 and ortho.hubbard.projectors == "ortho-atomic"
    kubler = built["PBE ultrasoft under 'kubler'"]
    assert kubler.noncollinear_gga == "kubler" and kubler.functional.is_gradient

    refused = _with_hubbard("o2-chain-spiral-us", "norm-atomic", "O-2p", pseudo_dir)
    with pytest.raises(NotImplementedError, match="spin spiral with 'norm-atomic'"):
        reject_spinor_spiral(refused)
