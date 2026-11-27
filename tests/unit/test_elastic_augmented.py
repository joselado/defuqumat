"""I87: the elastic constants of an ultrasoft or PAW dataset, and what still refuses.

``require_a_measured_elastic_regime`` reads the calculation, the route and the
strain response, so a real :class:`~defuqumat.scf.Calculation` on
``si-us-nosym.in`` (a basis and a projector table, no SCF) is enough to see each
of its refusals fire. The number that lifted the whole-k route is a slow test,
``tests/regression/test_electrostriction.py::
test_the_elastic_constants_match_a_second_difference_of_the_energy``.
"""

import types
from pathlib import Path

import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation
from defuqumat.system import build_system

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


def _calculation(case):
    system = build_system(read_pw_input(CASES / f"{case}.in"))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


@pytest.mark.parametrize("case", ["si-us-nosym", "si-paw-nosym"])
def test_the_whole_k_route_is_not_refused(case):
    from defuqumat.response.elastic import require_a_measured_elastic_regime

    calculation = _calculation(case)
    require_a_measured_elastic_regime(calculation)
    complete = types.SimpleNamespace(ort=np.empty((3, 3), object),
                                     multipliers=np.empty((3, 3), object))
    require_a_measured_elastic_regime(calculation, response=complete)


@pytest.mark.parametrize("case", ["si-us-nosym", "si-paw-nosym"])
def test_the_walked_route_still_refuses_an_augmented_dataset(case):
    from defuqumat.response.elastic import require_a_measured_elastic_regime

    with pytest.raises(NotImplementedError, match="walked route"):
        require_a_measured_elastic_regime(_calculation(case), streamed=True)


def test_a_host_store_takes_the_whole_k_route_with_a_warning():
    """A host store is what makes :func:`elastic_constants` walk. An augmented
    dataset's ``C_ijkl`` is not written on the walk, so the route is the
    whole-k one, and the warning says the states go on the device whole."""
    from defuqumat.response.efield import _streams
    from defuqumat.response.elastic import _walk_lacks

    calculation = _calculation("si-us-nosym")
    nk = calculation.system.kpoints.nk
    store = np.zeros((1, nk, 4, 8), complex)
    assert _streams(calculation, store, False)
    with pytest.warns(RuntimeWarning, match="multipliers"):
        assert not _streams(calculation, store, False,
                            whole_k=_walk_lacks(calculation))


@pytest.mark.parametrize("missing", ["ort", "multipliers", "both"])
def test_a_response_without_the_two_tangents_is_refused(missing):
    from defuqumat.response.elastic import require_a_measured_elastic_regime

    fields = {"ort": np.empty((3, 3), object), "multipliers": np.empty((3, 3), object)}
    for name in (("ort", "multipliers") if missing == "both" else (missing,)):
        fields[name] = None
    with pytest.raises(NotImplementedError, match="StrainResponse.multipliers"):
        require_a_measured_elastic_regime(
            _calculation("si-us-nosym"), response=types.SimpleNamespace(**fields))


def test_a_norm_conserving_dataset_is_never_refused_by_it():
    from defuqumat.response.elastic import require_a_measured_elastic_regime

    calculation = _calculation("si-electrostriction")
    assert not calculation.is_ultrasoft
    require_a_measured_elastic_regime(
        calculation, streamed=True,
        response=types.SimpleNamespace(ort=None, multipliers=None))


def test_the_multipliers_tangent_reaches_the_elastic_constants(monkeypatch):
    """I87's ``dLambda`` reaches the functional ``C_ijkl`` differentiates.

    Passing ``multipliers=None`` to the functional (mutant M13 of
    ``notes/incompat/I11-ver/``) moves ultrasoft silicon's ``C_1212`` by
    6.2e-3 (``notes/incompat/I87.md``) and survived every fast test, since the
    number that measures it is slow (``test_electrostriction.py::
    test_the_elastic_constants_match_a_second_difference_of_the_energy``). The
    number cannot be had in seconds: on one k-point the strain response alone
    took 19 s with a warm kernel cache. So this checks the wiring, on a real
    ultrasoft ``Calculation`` with the functional replaced by
    ``V(eps) Re sum(Lambda)``: the multipliers must reach it, and their tangent
    must move the tensor (the same response with ``multipliers`` zero must give
    another one). The physics of the term is the slow test's.
    """
    import jax.numpy as jnp

    from defuqumat.io.pwin import Card
    from defuqumat.response import elastic

    parsed = read_pw_input(CASES / "si-us-nosym.in")
    card = parsed.cards["K_POINTS"]
    parsed.cards["K_POINTS"] = Card(card.name, card.option, (" 1 1 1 0 0 0",))
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos, memory_mode="speed")
    assert calculation.is_ultrasoft
    nk, npwx = calculation.projectors.vkb.shape[:2]
    nbnd, nocc = calculation.band_count(), 4
    seen = []

    def functional(moved, state, multipliers=None, spinors=False):
        seen.append(multipliers is not None)
        volume = moved.system.cell.volume
        if multipliers is None:
            return 0.0 * volume
        return volume * jnp.real(jnp.sum(multipliers))

    monkeypatch.setattr(elastic, "energy_at", functional)
    # A device array: a numpy one is a host store, which would take the walk.
    psi = jnp.zeros((1, nk, nbnd, npwx), complex)
    eigenvalues = np.arange(nbnd, dtype=float)[None, None, :] * np.ones((1, nk, 1))

    def response(tangent):
        blocks = {name: np.empty((3, 3), object) for name in ("dpsi", "ort", "multipliers")}
        for k in range(3):
            for l in range(3):
                blocks["dpsi"][k, l] = np.zeros((1, nk, nocc, npwx), complex)
                blocks["ort"][k, l] = np.zeros((1, nk, nocc, npwx), complex)
                blocks["multipliers"][k, l] = np.full((1, nk, nocc, nocc), tangent, complex)
        return types.SimpleNamespace(converged=True, history=[], **blocks)

    with_tangent = elastic.elastic_constants(calculation, psi, eigenvalues, None, response(1.0))
    assert seen and all(seen)
    without = elastic.elastic_constants(calculation, psi, eigenvalues, None, response(0.0))
    moved = np.abs(with_tangent.tensor - without.tensor).max()
    assert moved > 1e-6 * np.abs(with_tangent.tensor).max()


def test_electrostriction_checks_the_walked_route_before_the_responses():
    """The refusal moved below the route decision and has to stay above the
    two self-consistent responses, which is what makes it cost nothing."""
    import importlib
    import inspect

    module = importlib.import_module("defuqumat.response.electrostriction")
    body = inspect.getsource(module.electrostriction)
    guard = body.index("require_a_measured_elastic_regime(calculation, streamed=walked)")
    assert body.index("walked = _streams(") < guard < body.index("dielectric_tensor(")
