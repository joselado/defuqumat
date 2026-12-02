"""Which spinors walk the k axis for the Raman tensors and the ``Gamma`` phonon.

``PLAN.md`` P229, ``plans/spinor-raman-walk.md`` step 3. A spinor without a
magnetization walks wherever the walked Raman tensors and dynamical matrix were
put against the whole-k ones on one ground state: norm-conserving with and
without spin-orbit coupling, ultrasoft scalar and fully relativistic, PAW
scalar, and with one row each on a card, for an ``atoms=`` subset and from a
device store. :func:`~defuqumat.response.phonon._walk_lacks` names every other
spinor regime (a fully relativistic PAW dataset, a metal), and :func:`~defuqumat.response.efield._streams` then takes the whole-k
route for it (the second read of the plan, finding 1). The Raman tensors ask the
same function (``nonlinear.raman_tensors``), so the two cannot disagree.

These tests read the route with no SCF: each named regime is shown to be named
**and** to change the route (``_streams`` is ``False`` with the name and would
walk without it), so a line that is returned and never read would fail here.
The numbers of the walk are the slow identities of
``tests/regression/test_streamed_third.py`` and ``test_streamed_phonons.py``.
"""

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.response import phonon
from defuqumat.response.efield import _streams
from defuqumat.scf import Calculation
from defuqumat.system import build_system

ROOT = Path(__file__).resolve().parents[1]


def _calculation(case, **overrides):
    parsed = read_pw_input(ROOT / "data/qe" / f"{case}.in")
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(ROOT / "data/pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculation(system, pseudos)


def _device_states(calculation):
    return jnp.zeros((1, calculation.system.kpoints.nk, 2, 4))


@pytest.mark.parametrize("case, overrides", [
    ("alas-epsilon-us-soc", {}),
    ("si-us-nosym", {"noncolin": True}),
    ("si-paw-nosym", {"noncolin": True}),
    ("se-trigonal-soc", {}),
], ids=["us-relativistic", "us", "paw", "nc-spin-orbit"])
def test_a_measured_spinor_walks(case, overrides):
    calculation = _calculation(case, **overrides)
    assert calculation.noncolin and calculation.nspin_mag == 1
    assert calculation.memory_mode == "memory"
    assert calculation.system.kpoints.nk > calculation.k_batch
    assert phonon._walk_lacks(calculation, None) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _streams(calculation, _device_states(calculation), False,
                        whole_k=phonon._walk_lacks(calculation, None))


@pytest.mark.parametrize("case, overrides, atoms, name", [
    ("pt-soc-paw", {"occupations": "fixed", "ecutwfc": 15.0, "ecutrho": 120.0},
     None, "fully relativistic PAW"),
    # Norm-conserving, so that the overlap metal's own line cannot answer.
    ("se-trigonal-soc", {"occupations": "smearing", "degauss": 0.01}, None,
     "spinor metal"),
], ids=["relativistic-paw", "metal"])
def test_a_spinor_without_an_identity_row_takes_the_whole_k_route(
        case, overrides, atoms, name):
    calculation = _calculation(case, **overrides)
    assert calculation.noncolin and calculation.nspin_mag == 1
    assert calculation.memory_mode == "memory"
    lacks = phonon._walk_lacks(calculation, atoms)
    assert lacks is not None and name in lacks
    states = _device_states(calculation)
    assert _streams(calculation, states, False)   # the rule alone would walk
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not _streams(calculation, states, False, whole_k=lacks)
    with pytest.warns(RuntimeWarning, match="whole-k route"):
        assert not _streams(calculation, np.asarray(states), False, whole_k=lacks)


def test_the_two_named_spinor_datasets_are_the_raman_door_s():
    """The fully relativistic PAW line reads the Raman door's own predicate."""
    from defuqumat.response.electrostriction import fully_relativistic_paw

    paw = _calculation("pt-soc-paw", occupations="fixed", ecutwfc=15.0,
                       ecutrho=120.0)
    assert fully_relativistic_paw(paw)
    assert not fully_relativistic_paw(_calculation("alas-epsilon-us-soc"))
    assert not fully_relativistic_paw(_calculation("si-paw-nosym", noncolin=True))


def test_a_spinor_on_a_card_walks(monkeypatch):
    """Memory mode on a card always walks, and a spinor now does too.

    One row: the fully relativistic ultrasoft AlAs pair walked on D22's RTX
    A2000 against the CPU's whole-k arm, 1.0e-13 on the Raman tensors and
    7.9e-13 on the matrix (``PLAN.md`` P229).
    """
    from defuqumat import batching

    spinor = _calculation("alas-epsilon-us-soc")
    monkeypatch.setattr(batching, "_backend", lambda: "gpu")
    assert phonon._walk_lacks(spinor, None) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _streams(spinor, _device_states(spinor), False, whole_k=None)


def test_a_subset_of_a_nosym_spinor_walks():
    """``atoms=`` on a ``nosym`` spinor walks through I54's row map (1.2e-15 and
    4.7e-15 against whole-k, ``PLAN.md`` P229); with symmetry the closed
    subset keeps its own line, for every regime."""
    plain = _calculation("alas-epsilon-us-unshifted-nosym", noncolin=True)
    assert plain.noncolin and not plain.use_symmetry
    assert phonon._walk_lacks(plain, (0,)) is None
    wedge = _calculation("alas-epsilon-us-soc")
    assert wedge.use_symmetry
    assert "closed subset" in phonon._walk_lacks(wedge, (0,))


class _Walked:
    """A stand-in for :class:`~defuqumat.response.chunked_phonon.StreamedDisplacements`."""

    def __init__(self, nat):
        self.atoms = tuple(range(nat))
        self.calls = 0

    def force_constants(self, drho, extras, on_row=None, atoms=None):
        self.calls += 1
        rows = len(self.atoms) if atoms is None else len(atoms)
        return np.zeros((rows, 3, len(self.atoms), 3))


def _response(nat, walked):
    dpsi = np.empty((nat, 3), dtype=object)
    drho = np.zeros((nat, 3, 1, 2))
    return phonon.DisplacementResponse(
        dpsi=dpsi, drho=drho, history=[], converged=True,
        bare=np.zeros((nat, 3, 1, 5)),
        extras={"dvscf": drho.copy(), "onecentre": None, "dbecsum": None},
        walked=walked)


class _Asked(Exception):
    """Raised where the dynamical matrix asks for its route."""


def test_a_walked_spinor_response_is_assembled_on_the_walk(monkeypatch):
    """The Raman tensors' kept response of a spinor is assembled from its stores.

    It used to be dropped and solved again whole-k (``phonon.py``'s
    ``walked is not None and lacks is not None``), which is today's peak again
    for ``vibrational_spectrum``. A regime the walk lacks still drops it: the
    route question is then asked again, which the sentinel catches.
    """
    monkeypatch.setattr(phonon, "_streams", lambda *a, **k: (_ for _ in ()).throw(_Asked))
    spinor = _calculation("alas-epsilon-us-soc")
    nk = spinor.system.kpoints.nk
    walked = _Walked(2)
    phonons = phonon.dynamical_matrix(spinor, None, jnp.zeros((nk, 8)), None,
                                      response=_response(2, walked))
    assert walked.calls == 1
    assert phonons.matrix.shape == (2, 3, 2, 3)

    paw = _calculation("pt-soc-paw", occupations="fixed", ecutwfc=15.0,
                       ecutrho=120.0)
    dropped = _Walked(1)
    with pytest.raises(_Asked):
        phonon.dynamical_matrix(paw, None, jnp.zeros((paw.system.kpoints.nk, 16)),
                                None, response=_response(1, dropped))
    assert dropped.calls == 0


def test_the_cells_of_the_slow_spinor_identities_are_the_regimes_they_name():
    """The slow identities' cells (``tests/regression/spinor_walk_cells.py``), built
    with no SCF, since the slow tests are never run here."""
    from tests.regression.spinor_walk_cells import CELLS, spinor_case

    for cell, (_, _, _, wedge) in CELLS.items():
        system, pseudos = spinor_case(cell)
        # Read off the System, so that no Calculation is built per cell.
        assert system.noncolin and system.nspin_mag == 1, cell
        assert system.kpoints.nk > 1, cell
        assert bool(system.nosym) == (not wedge), cell
        assert len(pseudos) == len(system.structure.species), cell


def test_a_walked_response_of_a_magnetized_spinor_stops(monkeypatch):
    """The backstop sits on the branch that assembles a walked response as well.

    Nothing reaches it today: ``_require_no_spinor`` refuses a magnetized spinor
    first, and so does the Raman door, so no walked response of one exists. With
    that guard bypassed, a stand-in walked response of the antiferromagnetic
    chain as a spinor stops by name instead of being assembled.
    """
    monkeypatch.setattr(phonon, "_require_no_spinor", lambda calculation: None)
    textured = _calculation("h-chain-afm", noncolin=True, nbnd=24, nspin=1)
    assert textured.noncolin and textured.nspin_mag == 4
    walked = _Walked(2)
    with pytest.raises(NotImplementedError, match="with a magnetization"):
        phonon.dynamical_matrix(textured, None,
                                jnp.zeros((textured.system.kpoints.nk, 24)), None,
                                response=_response(2, walked))
    assert walked.calls == 0
