"""The strain response and the elastic constants at ``nspin = 2`` and for a spinor.

``notes/INCOMPATIBILITIES.md`` I10 and I11. Both regimes were refused by
:mod:`defuqumat.response.strain` on the grounds that its assembly had never been
run with a spin axis, and the axis was already there on every array; what was
missing for the spinor was one call, the spinor branch of the strained density
(:func:`~defuqumat.response.strain._smooth_density`). The checks are the two
identities that share the whole machinery with the ``nspin = 1`` route and none
of its bookkeeping:

* **silicon at ``nspin = 2`` with no magnetization is silicon at ``nspin = 1``
  written twice**, so the response density summed over the two channels, the
  induced potential of each channel, each channel's eigenvalue response and the
  elastic constants must all be the unpolarized ones. A factor of two in the spin
  sum or in the screening is what this catches;
* **silicon as a spinor without spin-orbit coupling is silicon at
  ``nspin = 1``**, with every band a Kramers pair, so the same four quantities
  must again be the unpolarized ones, the eigenvalue response doubled.

What neither identity can see is a term proportional to the magnetization or to
spin-orbit coupling, so two more checks stand beside them, each against a
self-consistent strained cell: the response density of triplet O2 against a
central difference (which found the one term that was missing, the empty
minority bands in the occupied block of ``S'``), and an elastic constant of
trigonal Se with spin-orbit coupling against a five-point difference of the
energy. A GGA at ``nspin = 2``, a noncollinear magnetization and an augmented
spinor stay refused, and so does a smeared metal with a spin axis, since the
metal (``notes/incompat/I88.md``) is measured at ``nspin = 1`` only.

Re-landed on master on 2026-11-26 (``notes/incompat/I11.md``): the identities
name their route, since memory mode walks the k axis by default on a CPU now,
and the ``nspin = 2`` identity is also run on ultrasoft and PAW silicon, whose
``C_ijkl`` (I87) master admits.
"""

from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.response.elastic import elastic_constants
from defuqumat.response.electrostriction import refined_states
from defuqumat.response.strain import (
    require_a_measured_spin_regime,
    strain_response,
)
from defuqumat.scf import Calculation, run_scf
from defuqumat.system import build_system

pytestmark = [pytest.mark.regression]

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: The convergence the identities in ``test_electrostriction.py`` are measured at.
IDENTITY = {"tr2": 1.0e-24, "threshold": 1.0e-12}

#: ``nspin = 2`` with two identical channels: ``nspin``, a zero moment, and the
#: integer ``tot_magnetization`` fixed occupations need at ``nspin = 2``.
UNPOLARIZED = {"nspin": 2, "tot_magnetization": 0.0,
               "starting_magnetization": {(1,): 0.0}}

#: Measured on D22 (``notes/incompat/I10.md``, ``I11.md``), relative to each
#: quantity's largest element: at ``nspin = 2`` 3.6e-13 on ``drho`` (summed over
#: the channels), 1.0e-13 on ``dvscf``, 1.0e-14 on ``deigenvalues``, 1.8e-13 on
#: ``C_ijkl``; as a spinor 2.2e-13, 1.2e-13, 1.0e-14 and 1.6e-13. Re-landed on
#: master (2026-11-26, the workstation) the largest of either route is 5.1e-13 on
#: ``drho`` and 1.7e-13 on ``C_ijkl``. A factor of two in a spin sum is 0.5 on
#: the same scale, and halving the spinor's strained density reads 0.31 on
#: ``drho`` and 0.14 on ``C_ijkl``.
TOLERANCE = 1e-11


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """Three cells, each compiling the SCF and the response afresh (``CLAUDE.md``)."""
    yield
    jax.clear_caches()


def _input(**overrides):
    return _input_of("si-electrostriction", **overrides)


def _input_of(case, **overrides):
    parsed = read_pw_input(CASES / f"{case}.in")
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


#: The two routes, named rather than left to the platform default: memory mode
#: is the default on a CPU since 2026-10-21 and walks the k axis one point at a
#: time, where every number of the 2026-10-16 records was taken with the whole
#: axis in flight. Both are measured (``notes/incompat/I11.md``).
ROUTES = {"whole": {"memory_mode": "speed"},
          "walk": {"memory_mode": "memory", "k_batch": 1}}


@lru_cache(maxsize=None)
def _arm(regime: str, route: str = "whole"):
    """``(response, elastic constants)`` of one regime of the same cell, on ``route``.

    Unbounded beside the clearing fixture: three arms on each route, each
    compared with the first, so ``maxsize=2`` would rerun the ``nspin = 1`` arm.
    The route is asserted, since a default that moved would otherwise change
    what the test measures without failing it.
    """
    from defuqumat.response.efield import _streams

    overrides = {"one": {}, "two": UNPOLARIZED, "spinor": {"noncolin": True}}[regime]
    system, pseudos = _input(**overrides)
    calculation = Calculation(system, pseudos, **ROUTES[route])
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=100)
    assert result.converged
    eigenvalues, psi = refined_states(calculation, result)
    assert _streams(calculation, psi, False) == (route == "walk")
    response = strain_response(calculation, psi, eigenvalues,
                               jnp.asarray(result.density), result.becsum, **IDENTITY)
    assert response.converged
    constants = elastic_constants(calculation, psi, eigenvalues, result.density, response)
    return response, constants


def _relative(ours, reference):
    ours, reference = np.asarray(ours), np.asarray(reference)
    return float(np.abs(ours - reference).max() / np.abs(reference).max())


@pytest.mark.slow
@pytest.mark.parametrize("route", ["whole", "walk"])
def test_an_unpolarized_cell_at_nspin_two_gives_the_nspin_one_strain_response(route):
    """I10: two identical channels give the unpolarized response and ``C_ijkl``."""
    one, c_one = _arm("one", route)
    two, c_two = _arm("two", route)
    assert two.drho.shape[2] == 2
    assert _relative(np.asarray(two.drho).sum(axis=2), np.asarray(one.drho)[:, :, 0]) < TOLERANCE
    for spin in range(2):
        assert _relative(np.asarray(two.dvscf)[:, :, spin],
                         np.asarray(one.dvscf)[:, :, 0]) < TOLERANCE
        assert _relative(np.asarray(two.deigenvalues)[:, :, spin],
                         np.asarray(one.deigenvalues)[:, :, 0]) < TOLERANCE
    assert _relative(c_two.tensor, c_one.tensor) < TOLERANCE


@pytest.mark.slow
@pytest.mark.parametrize("route", ["whole", "walk"])
def test_a_spinor_without_spin_orbit_gives_the_nspin_one_strain_response(route):
    """I11: every band a Kramers pair, every response the unpolarized one."""
    one, c_one = _arm("one", route)
    spinor, c_spinor = _arm("spinor", route)
    assert spinor.drho.shape[2] == 1
    assert _relative(np.asarray(spinor.drho)[:, :, 0], np.asarray(one.drho)[:, :, 0]) < TOLERANCE
    assert _relative(np.asarray(spinor.dvscf)[:, :, 0], np.asarray(one.dvscf)[:, :, 0]) < TOLERANCE
    doubled = np.sort(np.repeat(np.asarray(one.deigenvalues)[:, :, 0], 2, axis=-1), axis=-1)
    assert _relative(np.sort(np.asarray(spinor.deigenvalues)[:, :, 0], axis=-1),
                     doubled) < TOLERANCE
    assert _relative(c_spinor.tensor, c_one.tensor) < TOLERANCE


#: The augmented identity at ``nspin = 2``, measured on the workstation
#: (``notes/incompat/I10.md``). At ``tr2 = 1e-24`` ultrasoft read 2.2e-13 on
#: ``drho``, 1.5e-13 on ``dvscf`` and 8.4e-14 on ``C_ijkl``, and PAW 1.0e-10,
#: 1.3e-9 and 6.9e-11: the two PAW arms stopped after 13 and 12 passes, and each
#: was 3.3e-10 and 1.6e-9 from its own ``tr2 = 1e-28`` answer (15 passes each),
#: where the identity reads 1.4e-13, 2.4e-13 and 1.4e-13. So each case runs at
#: the ``tr2`` it was measured at, PAW's loop at 1e-28. A factor of two in a spin
#: sum is 0.5 on the same scale.
AUGMENTED_IDENTITY = {"si-us-nosym": {"tr2": 1.0e-24, "threshold": 1.0e-12},
                      "si-paw-nosym": {"tr2": 1.0e-28, "threshold": 1.0e-12}}
AUGMENTED_TOLERANCE = 1e-11


@pytest.mark.slow
@pytest.mark.parametrize("case", ["si-us-nosym", "si-paw-nosym"])
def test_an_augmented_cell_at_nspin_two_gives_the_nspin_one_elastic_constants(case):
    """I87's augmented ``C_ijkl`` (``ort`` and the multipliers' tangent) and the
    PAW one-centre response, run with two identical channels, on the whole-k
    route an augmented ``C_ijkl`` takes."""
    arms = {}
    for regime, overrides in (("one", {}), ("two", UNPOLARIZED)):
        system, pseudos = _input_of(case, **overrides)
        calculation = Calculation(system, pseudos, **ROUTES["whole"])
        result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                         max_iterations=100)
        assert result.converged
        eigenvalues, psi = refined_states(calculation, result)
        response = strain_response(calculation, psi, eigenvalues,
                                   jnp.asarray(result.density), result.becsum,
                                   walk=False, **AUGMENTED_IDENTITY[case])
        assert response.converged and response.multipliers is not None
        arms[regime] = (response, elastic_constants(
            calculation, psi, eigenvalues, result.density, response))
    (one, c_one), (two, c_two) = arms["one"], arms["two"]
    bound = AUGMENTED_TOLERANCE
    assert _relative(np.asarray(two.drho).sum(axis=2),
                     np.asarray(one.drho)[:, :, 0]) < bound
    for spin in range(2):
        assert _relative(np.asarray(two.dvscf)[:, :, spin],
                         np.asarray(one.dvscf)[:, :, 0]) < bound
    assert _relative(c_two.tensor, c_one.tensor) < bound


# -- a magnet and spin-orbit coupling, against the self-consistent cell -------

#: The central difference's step and its measured floor on silicon: 1.9e-4 on the
#: ``(0, 0)`` strain (``test_electrostriction.py``); the same 5e-4 tolerance.
STRAIN_DENSITY_TOLERANCE = 5e-4


def _reconverged(system, pseudos, result, strain):
    moved = Calculation(system, pseudos, **ROUTES["whole"]).at_strain(strain)
    again = run_scf(system, pseudos, calculation=moved, conv_thr=1e-12,
                    max_iterations=200, starting_density=result.density,
                    starting_wavefunctions=result.wavefunctions)
    assert again.converged
    return again


@pytest.mark.slow
@pytest.mark.parametrize("component", [(0, 2), (2, 2)])
def test_a_magnet_strain_response_matches_a_central_difference(component):
    """I10 on a magnet: triplet O2 (ultrasoft, LDA, ``tot_magnetization = 2``).

    The identity above cannot see a term proportional to the magnetization, and
    this is the check that can. The xz shear couples the occupied sigma_g to the
    empty minority pi*, which sits inside the solver's padded seven-band block
    in the minority channel; before :func:`~defuqumat.response.strain.
    occupied_block` the minority ``drho`` was 10.7 % from this difference (the
    same at h = 1e-3, 3e-3 and 1e-2, so not the step), where the axial strain,
    which has no such coupling, read 4.4e-5.
    """
    from defuqumat.response.strain import strain_tangent

    system, pseudos = _input_of("o2-fixed-lsda", nosym=True, noinv=True)
    calculation = Calculation(system, pseudos, **ROUTES["whole"])
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=100)
    eigenvalues, psi = refined_states(calculation, result)
    response = strain_response(calculation, psi, eigenvalues,
                               jnp.asarray(result.density), result.becsum, **IDENTITY)
    assert response.converged
    step = 3e-3
    tangent = strain_tangent(*component)
    plus = np.asarray(_reconverged(system, pseudos, result, step * tangent).density)
    minus = np.asarray(_reconverged(system, pseudos, result, -step * tangent).density)
    difference = (plus - minus) / (2 * step)
    ours = np.asarray(response.drho[component])
    for spin in range(2):
        assert _relative(ours[spin], difference[spin]) < STRAIN_DENSITY_TOLERANCE


@pytest.mark.slow
def test_the_walked_strain_response_of_a_magnet_is_the_whole_k_one():
    """The walked route masks ``S'`` in its own call (``chunked_strain.prepare``).

    The central-difference test above takes the whole-k route, so the walked
    route's :func:`~defuqumat.response.strain.occupied_block` had no test. On
    triplet O2 under the xz shear the walked ``drho`` is the whole-k one to
    5.5e-15 (``notes/incompat/I10.md``, ``logs/o2walk.log``), and with the walked
    mask made the identity it is 5.6e-3 / 1.07e-1 from the central difference,
    so this comparison sees it. One k-point never walks in memory mode, so
    ``walk=True`` asks for the walked route by hand. Written by the verifier on
    2026-11-26 and not run here (the user's rule on slow tests).
    """
    system, pseudos = _input_of("o2-fixed-lsda", nosym=True, noinv=True)
    calculation = Calculation(system, pseudos, **ROUTES["whole"])
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=100)
    eigenvalues, psi = refined_states(calculation, result)
    routes = {}
    for walk in (False, True):
        response = strain_response(calculation, psi, eigenvalues,
                                   jnp.asarray(result.density), result.becsum,
                                   walk=walk, **IDENTITY)
        assert response.converged
        routes[walk] = np.asarray(response.drho[0, 2])
    for spin in range(2):
        assert _relative(routes[True][spin], routes[False][spin]) < TOLERANCE


@pytest.mark.slow
def test_a_spin_orbit_elastic_constant_matches_a_five_point_difference():
    """I11 with spin-orbit coupling: trigonal Se, fully relativistic, ``nosym``.

    ``C_1111`` from one ``jvp`` of the spinor stress against a five-point second
    difference of the self-consistent energy at the same frozen sphere, the
    reference ``test_electrostriction.py`` uses for silicon. Measured 4.4e-9 on
    D22 at the branch's base (and 5.5e-8 on ``C_1212``, 1.8e-8 on ``C_3333``),
    and 2.0e-8 on the workstation when re-landed on master (2026-11-26), 4.8e-9
    with the SCF at ``conv_thr = 1e-14``: the ``jvp`` is first order in the
    ground state's error, so the SCF's stop sets the agreement; at
    ``soc_scale = 0`` the ``jvp`` moves by 2.9e-3 (``notes/incompat/I11.md``).
    """
    from defuqumat.response.strain import strain_tangent

    system, pseudos = _input_of("se-trigonal-soc")
    calculation = Calculation(system, pseudos, **ROUTES["whole"])
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=100)
    eigenvalues, psi = refined_states(calculation, result)
    response = strain_response(calculation, psi, eigenvalues,
                               jnp.asarray(result.density), result.becsum, **IDENTITY)
    constants = elastic_constants(calculation, psi, eigenvalues, result.density, response)
    step = 4e-3
    tangent = strain_tangent(0, 0)
    energies = {0: result.total_energy}
    for offset in (-2, -1, 1, 2):
        energies[offset] = _reconverged(system, pseudos, result,
                                        offset * step * tangent).total_energy
    second = (-energies[2] + 16 * energies[1] - 30 * energies[0]
              + 16 * energies[-1] - energies[-2]) / (12 * step**2)
    reference = second / calculation.system.cell.volume
    assert abs(constants.tensor[0, 0, 0, 0] - reference) / abs(reference) < 1e-6


# -- what stays refused, asked of the input -----------------------------------


def _calculation(case="si-electrostriction", **overrides):
    parsed = read_pw_input(CASES / f"{case}.in")
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


def _through_the_entry_point(calculation):
    """The guard as :func:`strain_response` reaches it, before any state is read."""
    nk = calculation.system.kpoints.nk
    strain_response(calculation, None, np.zeros((1, nk, 8)), None)


def test_a_gradient_corrected_functional_at_nspin_two_is_refused():
    calculation = _calculation(input_dft="pbe", **UNPOLARIZED)
    with pytest.raises(NotImplementedError, match="gradient-corrected"):
        require_a_measured_spin_regime(calculation)
    with pytest.raises(NotImplementedError, match="gradient-corrected"):
        _through_the_entry_point(calculation)


def test_a_noncollinear_magnetization_is_refused():
    calculation = _calculation(noncolin=True, starting_magnetization={(1,): 0.5})
    assert calculation.nspin_mag == 4
    with pytest.raises(NotImplementedError, match="noncollinear magnetization"):
        _through_the_entry_point(calculation)


def test_an_augmented_spinor_is_refused():
    calculation = _calculation("si-us-nosym", noncolin=True)
    assert calculation.nspin_mag == 1 and calculation.is_ultrasoft
    with pytest.raises(NotImplementedError, match="ultrasoft or PAW spinor"):
        _through_the_entry_point(calculation)


def test_the_regimes_the_guard_lets_through_are_the_measured_ones():
    """The guard must not fire on the two identities' own cells."""
    require_a_measured_spin_regime(_calculation(**UNPOLARIZED))
    require_a_measured_spin_regime(_calculation(noncolin=True))


def test_the_elastic_constants_of_a_magnet_are_refused():
    """``tot_magnetization = 2``: the response runs, ``C_ijkl`` is not measured."""
    from defuqumat.response.elastic import elastic_constants as constants

    calculation = _calculation(nspin=2, tot_magnetization=2.0,
                               starting_magnetization={(1,): 0.5})
    require_a_measured_spin_regime(calculation)
    with pytest.raises(NotImplementedError, match="elastic constants of a magnet"):
        constants(calculation, None, np.zeros((2, 8, 8)), None, None)


def test_the_elastic_constants_of_an_antiferromagnet_are_refused():
    """``tot_magnetization = 0`` with a magnetization density: still a magnet.

    The guard reads the converged density, so an antiferromagnet, whose total
    moment is zero, is refused as a ferromagnet is, while two equal channels
    (the measured identity) pass. A synthetic density stands in for the SCF.

    **The tolerance is the SCF's noise** (fix round, 2026-11-27):
    ``max(1e-8, sqrt(conv_thr))`` with ``conv_thr`` the stop of the state, since
    a nonmagnetic insulator started with a moment keeps at most about 0.3
    ``sqrt(conv_thr)`` of it (silicon, 0.08 to 0.28 on 2x2x2 over eight
    decades). Each regime is pinned at 0.99 and 1.01 of its
    bound, so a floor of 1e-3 or of 0, or a rule without the square root, fails
    here (``notes/incompat/I11.md``, the mutation table of the fix round).
    """
    from defuqumat.response.elastic import (
        MAGNETIZATION_TOLERANCE, _require_a_measured_spin_state, magnetization_tolerance)

    calculation = _calculation(**UNPOLARIZED)
    rng = np.random.default_rng(0)
    half = rng.random((4, 4, 4)) + 1.0
    scale = float(np.abs(2 * half).max())

    def channels(ratio):
        """Two channels whose ``max|n_up - n_down| / max n`` is exactly ``ratio``."""
        bump = np.zeros_like(half)
        bump[1, 2, 3] = 0.5 * ratio * scale
        return np.stack([half + bump, half - bump])

    # Two equal channels pass at any stop, a real moment at none, even a loose one.
    staggered = 0.1 * np.sign(rng.standard_normal((4, 4, 4)))
    staggered -= staggered.mean()
    for stop in (None, 1e-12, 1e-6, 1e-4):
        _require_a_measured_spin_state(calculation, np.stack([half, half]), stop)
        with pytest.raises(NotImplementedError, match="antiferromagnet"):
            _require_a_measured_spin_state(
                calculation, np.stack([half + staggered, half - staggered]), stop)
    # The floor, alone when the stop is not known and below sqrt(conv_thr) = 1e-9.
    assert magnetization_tolerance(None) == MAGNETIZATION_TOLERANCE
    for stop in (None, 1e-18):
        _require_a_measured_spin_state(calculation, channels(0.99e-8), stop)
        with pytest.raises(NotImplementedError, match="the floor 1e-08"):
            _require_a_measured_spin_state(calculation, channels(1.01e-8), stop)
    # The square root: the residue of an SCF stopped at 1e-12 and at 1e-6.
    for stop, bound in ((1e-12, 1e-6), (1e-6, 1e-3)):
        assert magnetization_tolerance(stop) == pytest.approx(bound, rel=1e-12)
        _require_a_measured_spin_state(calculation, channels(0.99 * bound), stop)
        with pytest.raises(NotImplementedError, match="above sqrt\\(conv_thr\\) = "):
            _require_a_measured_spin_state(calculation, channels(1.01 * bound), stop)


def test_the_elastic_constants_at_nspin_two_need_the_density():
    """Without the density the antiferromagnet guard has nothing to read.

    ``density=None`` skipped it until the fix round (2026-11-27), so a magnet
    with ``tot_magnetization = 0`` reached ``C_ijkl`` unread; a density without
    its two channels did the same. Both are refused by name, through the entry
    point and at the guard.
    """
    import types

    from defuqumat.response.elastic import (
        _require_a_measured_spin_state, elastic_constants as constants)

    calculation = _calculation(**UNPOLARIZED)
    response = types.SimpleNamespace(converged=True, history=[])
    with pytest.raises(ValueError, match="need the converged density"):
        constants(calculation, None, np.zeros((2, 8, 8)), None, response)
    with pytest.raises(ValueError, match="shape \\(1, 4, 4, 4\\)"):
        _require_a_measured_spin_state(calculation, np.ones((1, 4, 4, 4)), 1e-12)
    # At nspin = 1 there is nothing to read, and nothing is asked for.
    _require_a_measured_spin_state(_calculation(), None)


# -- what is admitted, through the front door, on one k-point -----------------


def _at_gamma(case="si-electrostriction", **overrides):
    """``case`` on a 1x1x1 mesh: the smallest cell that reaches the code, in seconds."""
    from defuqumat.io.pwin import Card

    parsed = read_pw_input(CASES / f"{case}.in")
    parsed.namelists["system"].update(overrides)
    card = parsed.cards["K_POINTS"]
    parsed.cards["K_POINTS"] = Card(card.name, card.option, (" 1 1 1 0 0 0",))
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def _ratio(density):
    """``max|n_up - n_down| / max n``, what the antiferromagnet guard reads."""
    d = np.asarray(density)
    return float(np.abs(d[0] - d[1]).max() / np.abs(d[0] + d[1]).max())


class _Admitted(Exception):
    """Raised at the first step past the guards: the entry point let the regime in."""


def _stop_past_the_guards(monkeypatch):
    """The strain response stops at ``overlap_derivatives`` and ``C_ijkl`` at its columns.

    Both are the first heavy step of the whole-k route after every guard of the
    entry point (``SternheimerSolver``'s gap at the cut included), so reaching
    them is admission, at the cost of an SCF on one k-point.
    """
    from defuqumat.response import elastic, strain

    def stop(*args, **kwargs):
        raise _Admitted

    monkeypatch.setattr(strain, "overlap_derivatives", stop)
    monkeypatch.setattr(elastic, "_shared_primal_columns", stop)


def _stub_response(calculation, scf):
    """A strain response of the right shapes, all ``C_ijkl`` reads before its columns."""
    import types

    from defuqumat.scf.occupations import occupied_counts

    psi = np.asarray(scf.wavefunctions)
    psi = psi if psi.ndim == 4 else psi[None]
    nocc = max(occupied_counts(calculation))
    dpsi = np.empty((3, 3), object)
    for k in range(3):
        for l in range(3):
            dpsi[k, l] = np.zeros(psi.shape[:2] + (nocc,) + psi.shape[3:], psi.dtype)
    return types.SimpleNamespace(converged=True, history=[], dpsi=dpsi, ort=None,
                                 multipliers=None)


def test_the_entry_points_admit_an_insulator_started_with_a_moment(monkeypatch):
    """The front door admits an ``nspin = 2`` LDA insulator, its SCF residue included.

    No fast test asked the entry points to *admit* this regime (verifier,
    2026-11-26). Silicon at ``nspin = 2`` started at 0.5 and stopped at
    ``conv_thr = 1e-6`` keeps a moment far above the 1e-8 floor and below
    ``sqrt(conv_thr)``, so ``C_ijkl`` lets it in only if the state's own stop
    (``SCFResult.conv_thr``) reaches the guard through
    :meth:`~defuqumat.calculator.Calculator.get_elastic_constants`; the same
    state without it is refused by the floor. Each entry point is stopped past
    its guards (:func:`_stop_past_the_guards`); the whole run, with its tensor
    against ``nspin = 1``, is the slow test below.
    """
    from defuqumat import Calculator
    from defuqumat.response.elastic import MAGNETIZATION_TOLERANCE, elastic_constants

    system, pseudos = _at_gamma(**{**UNPOLARIZED, "starting_magnetization": {(1,): 0.5}})
    calc = Calculator(system, pseudos, announce=False, memory_mode="speed")
    scf = calc.get_scf(conv_thr=1e-6)
    assert scf.conv_thr == 1e-6
    assert 10 * MAGNETIZATION_TOLERANCE < _ratio(scf.density) < 1e-3
    _stop_past_the_guards(monkeypatch)
    with pytest.raises(_Admitted):
        calc.get_strain_response()
    response = _stub_response(calc.calculation, scf)
    monkeypatch.setattr(calc, "get_strain_response", lambda **options: response)
    with pytest.raises(_Admitted):
        calc.get_elastic_constants()
    with pytest.raises(NotImplementedError, match="the floor 1e-08"):
        elastic_constants(calc.calculation, scf.wavefunctions, scf.eigenvalues,
                          scf.density, response)


def test_the_entry_points_admit_a_spinor(monkeypatch):
    """The front door admits a nonmagnetic spinor, at both entry points.

    The smoke test no fast test had (verifier, 2026-11-26), stopped past the
    guards; the whole run is the slow test below.
    """
    from defuqumat import Calculator

    calc = Calculator(*_at_gamma(noncolin=True), announce=False, memory_mode="speed")
    scf = calc.get_scf(conv_thr=1e-6)
    _stop_past_the_guards(monkeypatch)
    with pytest.raises(_Admitted):
        calc.get_strain_response()
    response = _stub_response(calc.calculation, scf)
    monkeypatch.setattr(calc, "get_strain_response", lambda **options: response)
    with pytest.raises(_Admitted):
        calc.get_elastic_constants()


@pytest.mark.slow
def test_an_insulator_started_with_a_moment_is_admitted_at_nspin_two():
    """The whole run of the admission above: finite, and the ``nspin = 1`` tensor.

    Silicon at ``nspin = 2`` on one k-point, started at 0.5 and stopped at
    ``conv_thr = 1e-6``, through :meth:`~defuqumat.calculator.Calculator.
    get_elastic_constants`, against the same cell at ``nspin = 1``. Ran once
    under the fast marker at ``60142c76`` (61.5 s; 40 s with a warm kernel
    cache), so it is slow by the gate's five-second rule.
    """
    from defuqumat import Calculator
    from defuqumat.response.elastic import MAGNETIZATION_TOLERANCE

    system, pseudos = _at_gamma(**{**UNPOLARIZED, "starting_magnetization": {(1,): 0.5}})
    calc = Calculator(system, pseudos, announce=False)
    scf = calc.get_scf(conv_thr=1e-6)
    assert scf.conv_thr == 1e-6
    assert 10 * MAGNETIZATION_TOLERANCE < _ratio(scf.density) < 1e-3
    two = calc.get_elastic_constants().voigt
    reference = Calculator(*_at_gamma(), announce=False)
    reference.get_scf(conv_thr=1e-6)
    one = reference.get_elastic_constants().voigt
    assert np.all(np.isfinite(two)) and two[0, 0] > 0
    assert _relative(two, one) < 1e-3


@pytest.mark.slow
def test_a_spinor_is_admitted():
    """The whole run of the spinor's admission: a finite, symmetric tensor.

    Ran once under the fast marker at ``60142c76`` (32.5 s; 20 s with a warm
    kernel cache), so it is slow by the gate's five-second rule.
    """
    from defuqumat import Calculator

    calc = Calculator(*_at_gamma(noncolin=True), announce=False)
    calc.get_scf(conv_thr=1e-8)
    voigt = calc.get_elastic_constants().voigt
    assert np.all(np.isfinite(voigt)) and voigt[0, 0] > 0
    np.testing.assert_allclose(voigt, voigt.T, atol=1e-6 * np.abs(voigt).max())


#: A smeared copy of the identity's cell: the metal I88 measured at ``nspin = 1``.
SMEARED = {"occupations": "smearing", "smearing": "gaussian", "degauss": 0.02}


@pytest.mark.parametrize("spin", [
    {"nspin": 2, "starting_magnetization": {(1,): 0.5}},
    {"noncolin": True},
], ids=["nspin-two", "spinor"])
def test_a_metal_with_a_spin_axis_is_refused(spin):
    """I88 measured the metal at ``nspin = 1``; I10 and I11 measured insulators.

    Master admitted a smeared metal after the spin lift was written, so the two
    met only when the lift was re-landed: the Fermi-level shift and the
    ``wg``/``wk`` split of ``C_ijkl`` have never been run with a second channel
    or a spinor. Both entry points refuse, each by name.
    """
    import types

    from defuqumat.response.elastic import elastic_constants as constants

    calculation = _calculation(**SMEARED, **spin)
    assert calculation.system.occupations == "smearing"
    with pytest.raises(NotImplementedError,
                       match="strain response of a metal is measured"):
        _through_the_entry_point(calculation)
    response = types.SimpleNamespace(converged=True, history=[])
    with pytest.raises(NotImplementedError,
                       match="elastic constants of a metal are measured"):
        constants(calculation, None, np.zeros((1, 8, 8)), None, response)


def test_electrostriction_and_piezo_still_refuse_two_spin_channels():
    """Their bare Sternheimer guard is their only barrier at ``nspin = 2``.

    Before the lift the strain response refused ``nspin = 2`` as well, so the
    electrostriction's refusal was double. Now it is single, and each entry
    point is asked directly, with no state: the electrostriction, and the
    piezoelectric tensor through its input-only guard. **A spinor without a
    magnetization is no longer refused by either** (``PLAN.md`` P202): its
    doors, and what they still refuse, are ``test_spinor_third.py``'s.
    """
    from defuqumat.response.electrostriction import electrostriction
    from defuqumat.response.piezo import require_a_piezoelectric_tensor

    system, pseudos = _input(**UNPOLARIZED)
    calculation = Calculation(system, pseudos)
    with pytest.raises(NotImplementedError, match="nspin = 2"):
        electrostriction(calculation, None)
    with pytest.raises(NotImplementedError, match="nspin = 2"):
        require_a_piezoelectric_tensor(system, pseudos=pseudos)
    # The spinor of the same cell passes the piezoelectric tensor's guard.
    spinor, _ = _input(noncolin=True)
    require_a_piezoelectric_tensor(spinor, pseudos=pseudos)
