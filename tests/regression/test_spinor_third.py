"""The third derivatives of a spinor without a magnetization (``PLAN.md`` P202).

The Raman tensors, the electrostriction and the piezoelectric tensor each
refused every ``noncolin`` run through the bare Sternheimer guard. What a
spinor with ``nspin_mag = 1`` needed was two calls: the spinor density and
``becsum`` inside the second-order energy both third derivatives differentiate
(:func:`~defuqumat.response.electrostriction._second_order_energy_at`), and
``spinors=True`` in the piezoelectric tensor's frozen energies. The checks are
of two kinds (``notes/incompat/spinor-third.md`` has every number):

* **the identity**, on one ground state. A spinor without spin-orbit coupling
  is the ``nspin = 1`` run with every band a Kramers pair, so the scalar ground
  state written as a spinor (:func:`_as_spinor`, each pair turned by its own
  random U(2)) must give the scalar tensors. It is taken on one ground state
  because two SCFs of the two regimes stop at densities 2.6e-7 apart at
  ``conv_thr = 1e-12``, and a third derivative is first order in that: on
  their own SCFs the two regimes read 6e-7 to 2e-6 apart, where the embedded
  state reads 6e-11. A factor of two in a spin sum reads 0.4;
* **with spin-orbit coupling**, a finite difference that shares no assembly
  with the third derivative: the spinor dielectric tensor at displaced and at
  strained cells, and for the piezoelectric tensor the occupied projector of
  strained cells against the field's bare perturbation.

Still refused, each with a fast test here: a magnetization (``nspin_mag = 4``),
a fully relativistic PAW dataset, the electrostriction of an ultrasoft or PAW
spinor, ``nspin = 2`` and a spinor metal.

The slow identities ran one cell at a time: the norm-conserving cell under this
workstation's 5 GB cap, the ultrasoft and PAW ones in a 6 GB slot on D22. The
Raman tensor of the PAW AlAs cell as a spinor did not fit 6 GB (whole-k, exit
137) and is not among them.
"""

import dataclasses
import types
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.response.efield import dielectric_tensor
from defuqumat.response.electrostriction import (
    refined_states,
    require_a_measured_spinor_third_derivative,
)
from defuqumat.response.piezo import (
    piezoelectric_tensor,
    require_a_piezoelectric_tensor,
)
from defuqumat.response.strain import (
    _smooth_density,
    mixed_becsum,
    overlap_derivatives,
    strain_tangent,
)
from defuqumat.scf import Calculation, run_scf
from defuqumat.system import build_system

import importlib

# The package exports each entry point under its module's name, so by path.
es_module = importlib.import_module("defuqumat.response.electrostriction")
nl_module = importlib.import_module("defuqumat.response.nonlinear")

pytestmark = [pytest.mark.regression]

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: The convergence the identities of the scalar tests are measured at.
IDENTITY = {"tr2": 1.0e-24, "threshold": 1.0e-12}

#: The embedded spinor against ``nspin = 1``, relative to the largest element.
#: Measured (``notes/incompat/spinor-third.md``) at the scalar SCF's
#: ``conv_thr = 1e-12``: 6.2e-11 to 3.8e-10 on the norm-conserving cell for the
#: three tensors on either route, 2.2e-14 and 4.9e-11 for the Raman tensor of
#: ultrasoft and PAW silicon, 4.7e-11 for the PAW piezoelectric tensor; a
#: spinor with its occupations halved reads 0.29 to 0.45. **The ultrasoft AlAs
#: cell is first order in the SCF's stop**: its piezoelectric tensor reads
#: 3e-9 to 6e-9 at 1e-12 and 6.1e-11 to 7.5e-11 at 1e-16, so its two piezo
#: cases converge the scalar SCF to 1e-16, and its Raman tensor, 1.3e-9 at
#: 1e-12, has the looser bound :data:`LOOSE`.
TOLERANCE = 1e-8
LOOSE = 1e-7

ROUTES = {"whole": {"memory_mode": "speed"},
          "walk": {"memory_mode": "memory", "k_batch": 1}}


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """Several cells, each compiling the SCF and the responses afresh."""
    yield
    jax.clear_caches()


def _input_of(case, kmesh=None, **overrides):
    """A committed case with keywords overridden; ``kmesh`` an unshifted ``n n n``."""
    path = CASES / f"{case}.in"
    if kmesh is not None:
        import re
        import tempfile

        text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n",
                      rf"\g<1> {kmesh} {kmesh} {kmesh} 0 0 0\n", path.read_text())
        with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
            handle.write(text)
        path = handle.name
    parsed = read_pw_input(path)
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


def _relative(ours, reference):
    ours, reference = np.asarray(ours), np.asarray(reference)
    return float(np.abs(ours - reference).max() / np.abs(reference).max())


def _turns(nk, nbnd):
    """One random U(2) per Kramers pair and k-point, fixed seed (rule D4)."""
    rng = np.random.default_rng(20261127)
    raw = rng.normal(size=(nk, nbnd, 2, 2)) + 1j * rng.normal(size=(nk, nbnd, 2, 2))
    return np.linalg.qr(raw)[0]


def _embed(block, turns):
    """``(..., nk, nbnd, npwx)`` scalar bands as ``(..., nk, 2 nbnd, 2 npwx)`` spinors.

    Band ``j`` of pair ``n`` is ``(turns[0, j] x_n, turns[1, j] x_n)``. Applied
    with the same ``turns`` to the states, to the field's ``b`` and to its
    ``u``, it is a unitary change of basis inside each pair.
    """
    block = np.asarray(block)
    npwx = block.shape[-1]
    out = np.zeros(block.shape[:-2] + (2 * block.shape[-2], 2 * npwx),
                   dtype=block.dtype)
    out[..., 0::2, :npwx] = turns[:, :, 0, 0, None] * block
    out[..., 0::2, npwx:] = turns[:, :, 1, 0, None] * block
    out[..., 1::2, :npwx] = turns[:, :, 0, 1, None] * block
    out[..., 1::2, npwx:] = turns[:, :, 1, 1, None] * block
    return out


def _as_spinor(result_one, result_spinor):
    """The ``nspin = 1`` ground state written as a spinor ``SCFResult``.

    The density and ``becsum`` are the scalar run's, the eigenvalues doubled,
    and each Kramers pair is turned by its own U(2), so no state is pure up or
    pure down and no single spin frame undoes the turn.
    """
    psi = np.asarray(result_one.wavefunctions)
    psi = psi[None] if psi.ndim == 3 else psi
    _, nk, nbnd, _ = psi.shape
    like = np.asarray(result_spinor.eigenvalues)
    assert like.shape[-1] == 2 * nbnd
    double = lambda values: np.repeat(  # noqa: E731
        np.asarray(values).reshape(nk, nbnd), 2, axis=-1)
    return dataclasses.replace(
        result_spinor,
        wavefunctions=_embed(psi, _turns(nk, nbnd)),
        eigenvalues=double(result_one.eigenvalues).reshape(like.shape),
        occupations=(double(result_one.occupations) / 2.0).reshape(
            np.asarray(result_spinor.occupations).shape),
        density=jnp.asarray(result_one.density),
        becsum=result_one.becsum,
    )


# -- the doors: what passes and what is refused, with no SCF -----------------


class _PastTheGuards(Exception):
    """Raised by the first step of an entry point after its refusals."""


def _host_result(calculation):
    """A stand-in result whose store is in host memory, so the route rule can walk."""
    nk = calculation.system.kpoints.nk
    return types.SimpleNamespace(wavefunctions=np.zeros((1, nk, 1, 1), dtype=complex))


@pytest.fixture
def sentinel(monkeypatch):
    """``refined_states`` is the first step after the refusals of both entry points."""
    seen = {}

    def reached(calculation, result, *args, stream=False, **keywords):
        seen["stream"] = stream
        raise _PastTheGuards

    monkeypatch.setattr(es_module, "refined_states", reached)
    monkeypatch.setattr(nl_module, "refined_states", reached)
    return seen


@pytest.mark.parametrize("case, overrides", [
    ("si-electrostriction", {"noncolin": True}),
    ("se-trigonal-soc", {}),
], ids=["no-spin-orbit", "spin-orbit"])
def test_a_nonmagnetic_spinor_passes_every_door(sentinel, case, overrides):
    """The lift: a norm-conserving spinor reaches the first step of all three.

    The same calls on a magnetized spinor stop at their refusal
    (:func:`test_a_magnetized_spinor_is_refused_at_every_door`), so the sentinel
    cannot pass for guards that never ran. From a host store in memory mode the
    Raman tensor walks (``PLAN.md`` P229: the walked displacement response
    carries a spinor, and is the whole-k one to 1e-15 to 1.5e-13 on one ground
    state), and the electrostriction takes the whole-k route, because its walked
    third derivative is 4.5e-7 from the whole-k one with spin-orbit coupling
    (``OPEN.md`` Part XXXIV).
    """
    system, pseudos = _input_of(case, **overrides)
    calculation = Calculation(system, pseudos, **ROUTES["walk"])
    assert calculation.noncolin and calculation.nspin_mag == 1
    result = _host_result(calculation)
    with pytest.raises(_PastTheGuards):
        nl_module.raman_tensors(calculation, result)
    assert sentinel["stream"] is True
    sentinel.clear()
    with pytest.raises(_PastTheGuards):
        es_module.electrostriction(calculation, result, elastic=False)
    assert sentinel["stream"] is False
    require_a_piezoelectric_tensor(system, pseudos=pseudos)
    require_a_piezoelectric_tensor(calculation)


def test_a_scalar_run_still_walks_both(sentinel):
    """The spinor's route rules moved nothing for ``nspin = 1``."""
    system, pseudos = _input_of("si-electrostriction")
    calculation = Calculation(system, pseudos, **ROUTES["walk"])
    with pytest.raises(_PastTheGuards):
        nl_module.raman_tensors(calculation, _host_result(calculation))
    assert sentinel["stream"] is True
    sentinel.clear()
    with pytest.raises(_PastTheGuards):
        es_module.electrostriction(calculation, _host_result(calculation),
                                   elastic=False)
    assert sentinel["stream"] is True


def test_the_raman_route_reads_the_phonon_s_rule(sentinel, monkeypatch):
    """``raman_tensors`` takes its whole-k reason from ``phonon._walk_lacks``.

    No regime reaches that line with a name today (every one is refused at the
    door above it), so the rule is shown to be read by naming a reason for a run
    that walks: the same call then takes the whole-k route.
    """
    from defuqumat.response import phonon

    system, pseudos = _input_of("si-electrostriction", noncolin=True)
    calculation = Calculation(system, pseudos, **ROUTES["walk"])
    with pytest.raises(_PastTheGuards):
        nl_module.raman_tensors(calculation, _host_result(calculation))
    assert sentinel["stream"] is True
    sentinel.clear()
    monkeypatch.setattr(phonon, "_walk_lacks", lambda calculation, chosen: "a name")
    with pytest.warns(RuntimeWarning, match="a name"):
        with pytest.raises(_PastTheGuards):
            nl_module.raman_tensors(calculation, _host_result(calculation))
    assert sentinel["stream"] is False


def test_an_ultrasoft_spinor_has_the_raman_and_piezoelectric_doors_only(sentinel):
    """An augmented spinor: Raman and piezo pass, the electrostriction refuses.

    The Raman tensor walks from a host store in memory mode (``PLAN.md``
    P229), the default here. The electrostriction is handed ``None`` for its
    result, so the refusal fires before any state is read and before the field
    response is paid for.
    """
    system, pseudos = _input_of("si-us-nosym", noncolin=True)
    calculation = Calculation(system, pseudos)
    assert calculation.is_ultrasoft and calculation.nspin_mag == 1
    assert calculation.memory_mode == "memory"
    with pytest.raises(_PastTheGuards):
        nl_module.raman_tensors(calculation, _host_result(calculation))
    assert sentinel["stream"] is True
    require_a_piezoelectric_tensor(system, pseudos=pseudos)
    with pytest.raises(NotImplementedError, match="ultrasoft or PAW spinor"):
        es_module.electrostriction(calculation, None)
    with pytest.raises(NotImplementedError, match="ultrasoft or PAW spinor"):
        es_module.electrostriction(calculation, None, elastic=False)


def test_a_magnetized_spinor_is_refused_at_every_door():
    system, pseudos = _input_of(
        "si-electrostriction", noncolin=True, starting_magnetization={(1,): 0.5})
    calculation = Calculation(system, pseudos)
    assert calculation.nspin_mag == 4
    message = "spinor with a magnetization"
    with pytest.raises(NotImplementedError, match=message):
        nl_module.raman_tensors(calculation, None)
    with pytest.raises(NotImplementedError, match=message):
        es_module.electrostriction(calculation, None)
    with pytest.raises(NotImplementedError, match=message):
        require_a_piezoelectric_tensor(calculation)
    # The input-only form, which reads ``nspin_mag`` off the ``System``.
    with pytest.raises(NotImplementedError, match=message):
        require_a_piezoelectric_tensor(system, pseudos=pseudos)
    with pytest.raises(NotImplementedError, match=message):
        piezoelectric_tensor(calculation, None)


def test_a_fully_relativistic_paw_spinor_is_refused():
    """``lspinorb`` with PAW: the identity cannot see ``fcoef`` in the one-centre terms."""
    regime = types.SimpleNamespace(
        noncolin=True, nspin_mag=1, is_ultrasoft=True, is_paw=True,
        system=types.SimpleNamespace(lspinorb=True))
    for strain in (False, True):
        with pytest.raises(NotImplementedError, match="fully relativistic PAW"):
            require_a_measured_spinor_third_derivative(regime, "x", strain=strain)
    # The same dataset kind without the coupling, and an ultrasoft one with it,
    # are not refused for the Raman and piezoelectric tensors.
    regime.system.lspinorb = False
    require_a_measured_spinor_third_derivative(regime, "x")
    regime.system.lspinorb, regime.is_paw = True, False
    require_a_measured_spinor_third_derivative(regime, "x")
    with pytest.raises(NotImplementedError, match="ultrasoft or PAW spinor"):
        require_a_measured_spinor_third_derivative(regime, "x", strain=True)
    # A scalar run is not this guard's.
    regime.noncolin = False
    require_a_measured_spinor_third_derivative(regime, "x", strain=True)


@pytest.mark.parametrize("overrides, message", [
    ({"nspin": 2, "tot_magnetization": 0.0,
      "starting_magnetization": {(1,): 0.0}}, "nspin = 2"),
    ({"noncolin": True, "occupations": "smearing", "smearing": "gaussian",
      "degauss": 0.02}, "refused for a metal"),
], ids=["nspin-two", "spinor-metal"])
def test_what_the_sternheimer_guard_refuses_is_still_refused(overrides, message):
    """The lift passes ``noncollinear=True`` and nothing else to the shared guard."""
    system, pseudos = _input_of("si-electrostriction", **overrides)
    calculation = Calculation(system, pseudos)
    with pytest.raises(NotImplementedError, match=message):
        nl_module.raman_tensors(calculation, None)
    with pytest.raises(NotImplementedError, match=message):
        es_module.electrostriction(calculation, None)
    with pytest.raises(NotImplementedError, match=message):
        require_a_piezoelectric_tensor(system, pseudos=pseudos)


def test_the_differentiated_piezoelectric_tensor_of_a_spinor_is_symmetric_in_the_strain():
    """The rotation of the lattice against the spin frame is taken out, for a spinor only.

    With spin-orbit coupling the gradient in the antisymmetric part of the
    deformation is not zero at frozen spinors (6.3e-4 of the largest element on
    trigonal Se), and :func:`~defuqumat.response.piezo.to_voigt` reads one
    ordering of each pair. A scalar run is handed back untouched, the same
    object.
    """
    from defuqumat.response.piezo import _symmetric_in_the_strain

    rng = np.random.default_rng(3)
    tensor = rng.normal(size=(3, 3, 3))
    scalar = types.SimpleNamespace(noncolin=False)
    assert _symmetric_in_the_strain(scalar, tensor) is tensor
    spinor = types.SimpleNamespace(noncolin=True)
    out = _symmetric_in_the_strain(spinor, tensor)
    assert np.abs(out - out.transpose(0, 2, 1)).max() == 0.0
    assert np.abs(out - 0.5 * (tensor + tensor.transpose(0, 2, 1))).max() < 1e-15


@pytest.mark.parametrize("case, message", [
    ("h-chain-spiral-fixed", "spin spiral"),
    ("bn-ldau-noncol", "Hubbard U"),
    ("alas-magnetoelectric-nosoc", "magnetic field or a constrained moment"),
])
def test_the_spinor_regimes_behind_the_lifted_line_are_still_refused(case, message):
    """A spiral, a spinor with a Hubbard U and a spinor under a field.

    Each used to stop at the ``noncolin`` line of the Sternheimer guard, which
    the three doors no longer meet, so each now rests on its own line further
    down. Asked of the input alone, through the piezoelectric tensor's guard,
    and of the shared guard as the Raman and electrostriction doors call it.
    """
    from defuqumat.response.piezo import _Regime
    from defuqumat.response.sternheimer import require_a_sternheimer_regime

    system, pseudos = _input_of(case)
    assert system.noncolin
    with pytest.raises(NotImplementedError, match=message):
        require_a_piezoelectric_tensor(system, pseudos=pseudos)
    with pytest.raises(NotImplementedError, match=message):
        require_a_sternheimer_regime(_Regime.of(system, pseudos), noncollinear=True)


def test_a_spiral_is_refused_at_the_raman_and_electrostriction_doors():
    """The same, through the two entry points that build a calculation."""
    system, pseudos = _input_of("h-chain-spiral-fixed")
    calculation = Calculation(system, pseudos)
    assert calculation.spiral
    for door in (nl_module.raman_tensors, es_module.electrostriction):
        with pytest.raises(NotImplementedError):
            door(calculation, None)


# -- the two calls, on random states and with no SCF --------------------------


@lru_cache(maxsize=1)
def _random_pair(case):
    """A scalar and a spinor calculation of one cell, and random bands of both."""
    system, pseudos = _input_of(case)
    one = Calculation(system, pseudos, **ROUTES["whole"])
    spin_system, _ = _input_of(case, noncolin=True)
    spinor = Calculation(spin_system, pseudos, **ROUTES["whole"])
    nk, nbnd = system.kpoints.nk, 2
    npwx = one.kinetic.shape[-1]
    rng = np.random.default_rng(7)
    mask = np.asarray(one.basis.planewaves.mask)[None, :, None, :]
    psi = (rng.normal(size=(1, nk, nbnd, npwx))
           + 1j * rng.normal(size=(1, nk, nbnd, npwx))) * mask
    turns = _turns(nk, nbnd)
    weights = np.full((1, nk, nbnd), 2.0 / nk)
    return (one, spinor, jnp.asarray(psi), jnp.asarray(_embed(psi, turns)),
            jnp.asarray(weights), jnp.asarray(np.repeat(weights, 2, axis=-1) / 2.0))


def test_the_spinor_density_and_becsum_of_the_functional_are_the_scalar_ones():
    """The two builders of ``F`` on a spinor, against the scalar ones (ultrasoft Si).

    Random bands, the same written as Kramers pairs with each pair turned: the
    smooth density and ``becsum`` are sums over a pair of a unitary-invariant
    form, so they are the scalar ones to round-off. With the spinor branch of
    :func:`mixed_becsum` removed this fails to broadcast, and a spin factor in
    either reads 0.5 or 2.
    """
    one, spinor, psi, spinors, weights, half = _random_pair("si-us-nosym")
    scalar = mixed_becsum(one, psi, weights)
    paired = mixed_becsum(spinor, spinors, half)
    assert len(scalar) == len(paired) and any(b is not None for b in scalar)
    for a, b in zip(paired, scalar):
        assert (a is None) == (b is None)
        if a is not None:
            assert np.shape(a) == np.shape(b)
            assert _relative(a, b) < 1e-12
    assert _relative(_smooth_density(spinor, spinors, half),
                     _smooth_density(one, psi, weights)) < 1e-12


def test_the_spinor_overlap_derivative_is_the_scalar_one_in_each_pair():
    """``S'`` of a spinor (``qq_so``) against the scalar ``S'`` (ultrasoft Si).

    With the pairs unturned, ``S'[2m + a, 2n + b] = delta_ab S'[m, n]``. It is
    the one term the transcribed piezoelectric route reads from the strain
    module on an ultrasoft spinor.
    """
    one, spinor, psi, _, _, _ = _random_pair("si-us-nosym")
    nk, nbnd = psi.shape[1], psi.shape[2]
    identity = np.broadcast_to(np.eye(2), (nk, nbnd, 2, 2))
    plain = jnp.asarray(_embed(np.asarray(psi), identity))
    mask = lambda block: jnp.ones(block.shape[:-1], dtype=bool)  # noqa: E731
    scalar = overlap_derivatives(
        one, types.SimpleNamespace(psi=psi, projector_mask=mask(psi)))
    paired = overlap_derivatives(
        spinor, types.SimpleNamespace(psi=plain, projector_mask=mask(plain)))
    for a, b in ((0, 0), (1, 2)):
        ours, reference = np.asarray(paired[a, b]), np.asarray(scalar[a, b])
        scale = np.abs(reference).max()
        assert scale > 1e-3
        assert np.abs(ours[..., 0::2, 0::2] - reference).max() < 1e-12 * scale
        assert np.abs(ours[..., 1::2, 1::2] - reference).max() < 1e-12 * scale
        assert np.abs(ours[..., 0::2, 1::2]).max() < 1e-12 * scale


def test_the_embedding_helpers_do_what_the_slow_identities_assume():
    """``_input_of(kmesh=)`` and ``_as_spinor``, which only the slow tests reach."""
    system, _ = _input_of("alas-raman", kmesh=2)
    assert system.kpoints.nk == 8

    @dataclasses.dataclass
    class Result:
        wavefunctions: object
        eigenvalues: object
        occupations: object
        density: object
        becsum: object

    rng = np.random.default_rng(5)
    nk, nbnd, npwx = 3, 2, 5
    psi = rng.normal(size=(1, nk, nbnd, npwx)) + 1j * rng.normal(size=(1, nk, nbnd, npwx))
    one = Result(psi, rng.normal(size=(nk, nbnd)), np.full((nk, nbnd), 2.0),
                 np.ones((1, 2, 2, 2)), ())
    like = Result(None, np.zeros((nk, 2 * nbnd)), np.zeros((nk, 2 * nbnd)), None, None)
    out = _as_spinor(one, like)
    assert out.wavefunctions.shape == (1, nk, 2 * nbnd, 2 * npwx)
    assert np.allclose(out.eigenvalues[:, 0::2], one.eigenvalues)
    assert np.allclose(out.eigenvalues[:, 1::2], one.eigenvalues)
    assert np.allclose(out.occupations, 1.0)
    # Each pair is a unitary turn of ``(psi_n, 0), (0, psi_n)``: its own 2x2
    # Gram matrix is ``<psi_n|psi_n>`` times the identity, and no member is
    # pure up or pure down.
    spinors = out.wavefunctions[0]
    norms = np.einsum("kng,kng->kn", psi[0].conj(), psi[0]).real
    for n in range(nbnd):
        pair = spinors[:, 2 * n:2 * n + 2]
        gram = np.einsum("kag,kbg->kab", pair.conj(), pair)
        assert np.allclose(gram, norms[:, n, None, None] * np.eye(2))
        up = np.einsum("kag,kag->ka", pair[..., :npwx].conj(), pair[..., :npwx]).real
        assert (up > 1e-3 * norms[:, n, None]).all()
        assert (up < (1 - 1e-3) * norms[:, n, None]).all()


# -- the identity, on one ground state ---------------------------------------


@lru_cache(maxsize=None)
def _ground_states(case, route, kmesh=None, conv_thr=1e-12):
    """``(scalar calculation, its result, spinor calculation, the embedded result)``.

    Unbounded beside the clearing fixture: one case and route per test.
    """
    system, pseudos = _input_of(case, kmesh=kmesh)
    one = Calculation(system, pseudos, **ROUTES[route])
    result = run_scf(system, pseudos, calculation=one, conv_thr=conv_thr,
                     max_iterations=200)
    assert result.converged
    spin_system, _ = _input_of(case, kmesh=kmesh, noncolin=True)
    spinor = Calculation(spin_system, pseudos, **ROUTES[route])
    # Any result of the spinor calculation gives the dataclass; its states are
    # replaced, so it is stopped early.
    like = run_scf(spin_system, pseudos, calculation=spinor, conv_thr=1e-6,
                   max_iterations=100)
    return one, result, spinor, _as_spinor(result, like)


def _raman(calculation, result):
    return nl_module.raman_tensors(calculation, result, **IDENTITY).raman


def _depsilon(calculation, result):
    return es_module.electrostriction(
        calculation, result, elastic=False, **IDENTITY).depsilon_dstrain


def _piezo(calculation, result):
    return piezoelectric_tensor(calculation, result, kmesh_warning=False,
                                **IDENTITY).e


def _piezo_transcribed(calculation, result):
    return piezoelectric_tensor(calculation, result, kmesh_warning=False,
                                method="zstar_eu", **IDENTITY).e


@pytest.mark.slow
@pytest.mark.parametrize("quantity, route", [
    (_raman, "whole"), (_depsilon, "whole"), (_depsilon, "walk"),
    (_piezo, "whole"), (_piezo, "walk"), (_piezo_transcribed, "whole"),
], ids=["raman", "electrostriction-whole", "electrostriction-walk",
        "piezo-whole", "piezo-walk", "piezo-transcribed"])
def test_a_spinor_without_spin_orbit_gives_the_nspin_one_tensor(quantity, route):
    """Norm-conserving AlAs on ``2 2 2``: zincblende, so all three are nonzero.

    ``walk`` is memory mode with one k-point a chunk: the scalar run walks, the
    spinor's piezoelectric tensor walks, and its electrostriction takes the
    whole-k route by rule, so that case compares the two routes as well.
    """
    one, result, spinor, embedded = _ground_states("alas-raman", route, kmesh=2)
    reference = np.asarray(quantity(one, result))
    assert np.abs(reference).max() > 1e-3
    assert _relative(quantity(spinor, embedded), reference) < TOLERANCE


@pytest.mark.slow
def test_the_electrostriction_tensors_of_a_spinor_are_the_nspin_one_ones():
    """``elastic=True``: ``C_ijkl`` and the strain per field squared ``M`` too."""
    one, result, spinor, embedded = _ground_states("alas-raman", "whole", kmesh=2)
    reference = es_module.electrostriction(one, result, **IDENTITY)
    ours = es_module.electrostriction(spinor, embedded, **IDENTITY)
    assert _relative(ours.depsilon_dstrain, reference.depsilon_dstrain) < TOLERANCE
    assert _relative(ours.elastic.tensor, reference.elastic.tensor) < TOLERANCE
    assert _relative(ours.M, reference.M) < TOLERANCE


@pytest.mark.slow
@pytest.mark.parametrize("case, quantity, route, conv_thr, tolerance", [
    ("si-us-nosym", _raman, "whole", 1e-12, TOLERANCE),
    ("si-paw-nosym", _raman, "whole", 1e-12, TOLERANCE),
    ("alas-piezo-tiny", _raman, "whole", 1e-12, LOOSE),
    ("alas-piezo-tiny", _piezo, "walk", 1e-16, TOLERANCE),
    ("alas-piezo-tiny", _piezo_transcribed, "whole", 1e-16, TOLERANCE),
    ("alas-piezo-tiny-paw", _piezo, "walk", 1e-12, TOLERANCE),
], ids=["raman-us", "raman-paw", "raman-us-alas", "piezo-us", "piezo-us-transcribed",
        "piezo-paw"])
def test_an_augmented_spinor_gives_the_nspin_one_tensor(case, quantity, route,
                                                        conv_thr, tolerance):
    """Ultrasoft and PAW, without spin-orbit coupling.

    The whole-k differentiated piezoelectric route of an ultrasoft cell holds a
    tape of 10 GiB at ``nspin = 1`` (``piezo.py``), so it is taken walked, and
    the transcribed route is the whole-k one. Each case runs the scalar SCF at
    the ``conv_thr`` its bound was measured at (:data:`TOLERANCE`).
    """
    one, result, spinor, embedded = _ground_states(case, route, conv_thr=conv_thr)
    reference = np.asarray(quantity(one, result))
    assert np.abs(reference).max() > 1e-3
    assert _relative(quantity(spinor, embedded), reference) < tolerance


@pytest.mark.slow
def test_the_vibrational_spectrum_of_a_spinor_is_the_nspin_one_one():
    """The Raman tensors with ``keep_internals``, then the dynamical matrix."""
    from defuqumat.response.spectra import vibrational_spectrum

    one, result, spinor, embedded = _ground_states("alas-raman", "whole", kmesh=2)
    reference = vibrational_spectrum(one, result, **IDENTITY)
    ours = vibrational_spectrum(spinor, embedded, **IDENTITY)
    assert np.abs(np.sort(ours.frequencies) - np.sort(reference.frequencies)).max() < 1e-5
    assert _relative(np.sort(ours.raman_activity),
                     np.sort(reference.raman_activity)) < 1e-7


# -- with spin-orbit coupling, against finite differences --------------------


@lru_cache(maxsize=1)
def _selenium():
    system, pseudos = _input_of("se-trigonal-soc")
    calculation = Calculation(system, pseudos, **ROUTES["whole"])
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-13,
                     max_iterations=200)
    assert result.converged
    return system, pseudos, calculation, result


def _field_of(calculation, result):
    eigenvalues, psi = refined_states(calculation, result)
    field = dielectric_tensor(
        calculation, psi, eigenvalues, jnp.asarray(result.density), result.becsum,
        born_charges=False, keep_internals=True, **IDENTITY)
    assert field.converged
    return field


def _moved(mover):
    """The SCF and the field response of selenium at a moved geometry."""
    system, pseudos, _, result = _selenium()
    calculation = mover(Calculation(system, pseudos, **ROUTES["whole"]))
    moved = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-13,
                    max_iterations=200, starting_density=result.density)
    assert moved.converged
    return calculation, _field_of(calculation, moved)


def _richardson(difference, step):
    """A central difference at ``step`` and ``step / 2``, extrapolated."""
    return (4.0 * difference(step / 2) - difference(step)) / 3.0


#: The spin-orbit finite differences, relative to the largest element of the
#: column. Measured on D22 (``notes/incompat/spinor-third.md``), extrapolated:
#: 1.7e-5 and 5.7e-6 for the Raman columns, which fall as ``h^2``; 4.3e-5 and
#: 1.07e-4 for ``d(eps)/dx`` and 6.7e-5 and 5.5e-5 for the piezoelectric
#: columns, which sit on a floor of about 5e-5 and do not. The same analytic
#: columns at ``soc_scale = 0`` are 3e-3 to 2e-2 away.
SOC_RAMAN_TOLERANCE = 1e-4
SOC_STRAIN_TOLERANCE = 5e-4


@pytest.mark.slow
@pytest.mark.parametrize("cart", [0, 2])
def test_the_spin_orbit_raman_tensor_matches_a_finite_difference(cart):
    """``d(eps)/d(tau)`` of trigonal Se against the spinor dielectric tensor displaced."""
    system, _, calculation, result = _selenium()
    ours = _raman(calculation, result)[0, cart]

    def difference(step):
        def at(sign):
            def mover(fresh):
                positions = np.asarray(system.structure.positions).copy()
                positions[0, cart] += sign * step
                return fresh.at_positions(jnp.asarray(positions))
            return np.asarray(_moved(mover)[1].epsilon)
        return (at(+1) - at(-1)) / (2 * step)

    reference = _richardson(difference, 0.02)
    assert (np.abs(ours - reference).max()
            < SOC_RAMAN_TOLERANCE * np.abs(reference).max())


@pytest.mark.slow
@pytest.mark.parametrize("component", [(0, 0), (1, 2)])
def test_the_spin_orbit_strain_derivatives_match_finite_differences(component):
    """``d(eps)/dx`` and the piezoelectric column of trigonal Se, one strain each.

    Both from the same pair of strained cells on the frozen sphere. The
    dielectric tensor is the spinor one at the strained cell. The
    piezoelectric column is ``-(2/Omega) sum w Re <b_k| P_occ(h) |psi>``
    differenced, with ``P_occ(h)`` the projector on the strained cell's
    occupied states and ``b`` the field's bare perturbation at the unstrained
    one: gauge invariant, and it shares only ``b`` with the tensor under test.
    """
    _, _, calculation, result = _selenium()
    a, b = component
    tangent = strain_tangent(a, b)
    ours_eps = _depsilon(calculation, result)[:, :, a, b]
    ours_piezo = np.asarray(_piezo(calculation, result))[:, a, b]
    field = _field_of(calculation, result)
    solver = field.internals["solver"]
    psi = np.asarray(solver.psi)
    bare = np.asarray(jnp.stack(field.internals["bare"]))
    bare = bare - np.einsum("skmg,askmn->askng", psi,
                            np.einsum("skmg,askng->askmn", psi.conj(), bare))
    weights = np.asarray(solver.weights)
    volume = float(calculation.system.cell.volume)
    nocc = psi.shape[2]

    def both(step):
        out = []
        for sign in (+1, -1):
            _, moved = _moved(lambda fresh, s=sign: fresh.at_strain(s * step * tangent))
            states = np.asarray(moved.internals["solver"].psi)[:, :, :nocc]
            left = np.einsum("askng,skmg->askmn", bare.conj(), states)
            right = np.einsum("skmg,skng->skmn", states.conj(), psi)
            contraction = np.einsum("skn,askmn,skmn->a", weights, left, right).real
            out.append((np.asarray(moved.epsilon), contraction))
        (eps_p, con_p), (eps_m, con_m) = out
        return ((eps_p - eps_m) / (2 * step),
                -2.0 * (con_p - con_m) / (2 * step) / volume)

    coarse, fine = both(4e-3), both(2e-3)
    reference_eps = (4.0 * fine[0] - coarse[0]) / 3.0
    reference_piezo = (4.0 * fine[1] - coarse[1]) / 3.0
    assert (np.abs(ours_eps - reference_eps).max()
            < SOC_STRAIN_TOLERANCE * np.abs(reference_eps).max())
    assert np.abs(ours_piezo).max() > 1e-4
    # The transcribed route, which differentiates along symmetric strains only.
    # Without the symmetrisation of the differentiated one in its strain pair
    # the two are 6.3e-4 apart here; with it, 6.9e-14.
    whole = np.asarray(_piezo(calculation, result))
    assert _relative(whole, _piezo_transcribed(calculation, result)) < 1e-9
    assert (np.abs(ours_piezo - reference_piezo).max()
            < SOC_STRAIN_TOLERANCE * np.abs(ours_piezo).max())
