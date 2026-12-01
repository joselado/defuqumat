"""The transport of a spin-spiral state from ``q`` to ``q'`` (``scf/spiral_transport.py``).

The convention is ``notes/spin-orbital/stage6/TRANSPORT.md``. Two groups:

* **No SCF.** The maps of the code (``species_atoms`` for ``becsum``,
  ``hubbard.atoms`` for ``ns``), the stored position, the sign, and the
  properties of the factor ``F`` (periodic, moves with the atoms, ``|F| <= 1``,
  the plane wave of the atom near an isolated atom). Each test has the arm that
  would read differently under the other convention.
* **The hydrogen chain with a U** (``h-chain-spiral-offset.in`` plus ``U H-1s
  3.0``, one atom at crystal (0.1, 0.05, 0.3), an SCF of about 3 s). It has a
  moment of 0.91 to 1.00 mu_B at every q and an ``ns``, so the site phase is
  seen. Two identities: the transported state is closer to the converged one at
  ``q'`` than the copy and the conjugate (TRANSPORT.md, ``check_h_chain.log``:
  ``ns[1]`` 2.7e-3 against 5.5e-2 and 1.1e-1), and the one-iteration energy at
  ``q'`` from the transported state does not change under a common translation
  of the atoms, where the copied ``ns`` moves it.

The tests that run an SCF are marked slow (each above the five seconds of the
gate rule, and each an identity rather than a reference number); what stays in
the gate is the synthetic part and ``continued_state`` on a stand-in result, which
kill the same mutants except the translation identity. The slow ones converge
one state and run a few single iterations, at the peak of one SCF of this cell,
0.6 GB (``transport_checks/probe_cost.log``).
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import run_scf
from defuqumat.scf.driver import Calculation
from defuqumat.scf.spiral_transport import (
    SpiralTransport, site_angles, transport_becsum, transport_density,
    transport_factor, transport_ns)
from defuqumat.system.builder import build_system

DATA = Path(__file__).resolve().parents[1] / "data"
QE = DATA / "qe"
PSEUDO = DATA / "pseudo"
TWO_PI = 2.0 * np.pi


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


# --- no SCF ----------------------------------------------------------------


def _transport(positions, dq, lattice=None, width=1.0):
    lattice = np.diag([12.0, 12.0, 5.0]) if lattice is None else np.asarray(lattice)
    return SpiralTransport(dq=tuple(float(x) for x in dq),
                           positions=np.asarray(positions, dtype=float).reshape(-1, 3),
                           lattice=lattice, width=width)


def test_becsum_follows_the_species_map_and_the_stored_position():
    """Two species interleaved (atoms 0, 2 of one, 1, 3 of the other), atom 3 stored a lattice vector away.

    The expected ``M_+`` of each row is computed by hand from the atom the row
    belongs to. Each of the four mutants -- the atom order instead of the map,
    the folded position, the conjugate phase, the copy -- misses it by at least
    the smallest site angle.
    """
    positions = np.array([[0.1, 0.0, 0.3], [0.5, 0.2, 0.1],
                          [0.0, 0.4, 0.7], [0.3, 0.3, 1.45]])
    dq = (0.0, 0.0, 0.06)
    transport = _transport(positions, dq)
    species_atoms = ((0, 2), (1, 3))
    rng = np.random.default_rng(3)
    becsum = tuple(rng.normal(size=(4, 2, 3, 3)) for _ in species_atoms)
    out = transport_becsum(becsum, species_atoms, transport)
    theta = site_angles(positions, dq)

    def expected(map_, angles):
        rows = []
        for block, atoms in zip(becsum, map_):
            plus = (block[1] + 1j * block[2]) * np.exp(-1j * angles[list(atoms)])[:, None, None]
            rows.append(plus)
        return rows

    for got, block, want in zip(out, becsum, expected(species_atoms, theta)):
        np.testing.assert_allclose(got[1] + 1j * got[2], want, atol=1e-14)
        np.testing.assert_array_equal(got[0], block[0])
        np.testing.assert_array_equal(got[3], block[3])

    folded = site_angles(positions - np.floor(positions), dq)
    mutants = {
        "atom order": expected(((0, 1), (2, 3)), theta),
        "folded position": expected(species_atoms, folded),
        "conjugate": expected(species_atoms, -theta),
        "copy": expected(species_atoms, 0.0 * theta),
    }
    smallest = np.min(np.abs(np.sin(theta / 2.0)))
    for name, rows in mutants.items():
        miss = max(float(np.max(np.abs(g[1] + 1j * g[2] - w))) for g, w in zip(out, rows))
        assert miss > 0.1 * smallest, name


def test_ns_takes_the_phase_on_the_correlated_atoms_and_stays_hermitian():
    """A U on atoms 1 and 3 of four: slot ``s`` is atom ``hubbard.atoms[s]``.

    ``ns[2] = ns[1]^dagger`` before and after, since the two factors are
    conjugate; the conjugate phase and the slot index read as the atom index
    are the mutants.
    """
    positions = np.array([[0.1, 0.0, 0.3], [0.5, 0.2, 0.1],
                          [0.0, 0.4, 0.7], [0.3, 0.3, 0.45]])
    dq = (0.0, 0.0, 0.08)
    transport = _transport(positions, dq)
    slot_atoms = (1, 3)
    rng = np.random.default_rng(7)
    up_dn = rng.normal(size=(2, 3, 3)) + 1j * rng.normal(size=(2, 3, 3))
    diag = rng.normal(size=(2, 2, 3, 3)) + 0j
    ns = np.stack([diag[0], up_dn, np.conj(np.swapaxes(up_dn, -1, -2)), diag[1]])
    out = transport_ns(ns, slot_atoms, transport)
    theta = site_angles(positions, dq)

    np.testing.assert_allclose(
        out[1], ns[1] * np.exp(-1j * theta[list(slot_atoms)])[:, None, None], atol=1e-14)
    np.testing.assert_allclose(out[2], np.conj(np.swapaxes(out[1], -1, -2)), atol=1e-14)
    np.testing.assert_array_equal(out[0], ns[0])
    np.testing.assert_array_equal(out[3], ns[3])
    for name, angles in (("conjugate", -theta[list(slot_atoms)]),
                         ("slot as atom", theta[[0, 1]]),
                         ("copy", 0.0 * theta[[0, 1]])):
        wrong = ns[1] * np.exp(-1j * angles)[:, None, None]
        assert float(np.max(np.abs(out[1] - wrong))) > 1e-2, name


def test_zero_dq_is_the_identity_bit_for_bit():
    """The checkpoint resume crosses at the same q: nothing is touched."""
    transport = _transport([[0.1, 0.05, 0.3]], (0.0, 0.0, 0.0))
    density = np.random.default_rng(0).normal(size=(4, 6, 6, 5))
    becsum = (np.ones((4, 1, 2, 2)),)
    ns = np.ones((4, 1, 1, 1), complex)
    assert transport_density(density, transport) is density
    assert transport_becsum(becsum, ((0,),), transport) == becsum
    assert transport_ns(ns, (0,), transport) is ns


def test_the_factor_is_periodic_moves_with_the_atoms_and_is_bounded():
    """TRANSPORT.md, "The factor F through atomic weights", on the hydrogen chain's cell.

    Moving the atom by a lattice vector leaves ``F``; a common translation by a
    grid vector rolls it; ``|F| <= 1``. The plane wave measured from the atom on
    ``[0, 1)^3`` fails the first two, which is the arm.
    """
    shape = (24, 24, 10)
    at = np.diag([12.0, 12.0, 5.0])
    tau = np.array([[0.1, 0.05, 0.3]])
    dq = (0.0, 0.0, 0.06)
    f = transport_factor(shape, _transport(tau, dq, at))
    assert float(np.max(np.abs(f))) <= 1.0 + 1e-14
    stored_away = transport_factor(shape, _transport(tau + [0.0, 0.0, 1.0], dq, at))
    assert float(np.max(np.abs(stored_away - f))) < 1e-13
    step = np.array([3, 0, 4])
    moved = transport_factor(shape, _transport(tau + step / np.array(shape), dq, at))
    assert float(np.max(np.abs(moved - np.roll(f, tuple(step), axis=(0, 1, 2))))) < 1e-13

    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), axis=-1)
    plane = np.exp(TWO_PI * 1j * ((x - tau[0]) @ np.asarray(dq)))
    plane_moved = np.exp(TWO_PI * 1j * ((x - tau[0] - step / np.array(shape)) @ np.asarray(dq)))
    assert float(np.max(np.abs(plane_moved - np.roll(plane, tuple(step), axis=(0, 1, 2))))) > 0.1


def test_the_factor_is_the_plane_wave_of_an_isolated_atom():
    """One atom in a 16 bohr box: near it ``F = exp(+i dq.(r - tau))``, and not its conjugate.

    Within 2 bohr the images weigh ``exp(-(14/1)^2)`` against one, so the
    factor is the atom's own plane wave to round-off. The conjugate misses by
    ``2 sin(2 pi dq.d)``, 0.3 at the edge of that sphere.
    """
    shape = (32, 32, 32)
    at = 16.0 * np.eye(3)
    tau = np.array([0.3, 0.4, 0.45])
    dq = np.array([0.0, 0.0, 0.25])
    f = transport_factor(shape, _transport([tau], dq, at))
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), axis=-1)
    d = x - tau
    near = np.sum((d @ at) ** 2, axis=-1) < 2.0**2
    plane = np.exp(TWO_PI * 1j * (d @ dq))
    assert float(np.max(np.abs(f - plane)[near])) < 1e-12
    assert float(np.max(np.abs(f - np.conj(plane))[near])) > 0.1
    conjugate = transport_factor(shape, _transport([tau], dq, at), sign=-1.0)
    assert float(np.max(np.abs(conjugate - np.conj(plane))[near])) < 1e-12


# --- the hydrogen chain with a U -------------------------------------------

HUBBARD = "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"
TAU = np.array([0.1, 0.05, 0.3])
Q, QP = 0.25, 0.31
OPTIONS = dict(conv_thr=1e-12, mixing_beta=0.3, max_iterations=200)


def _text(q3, tau=TAU):
    text = (QE / "h-chain-spiral-offset.in").read_text()
    assert "spiral_q(3) = 0.25" in text and " H 0.1 0.05 0.3" in text
    text = text.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    text = text.replace(" H 0.1 0.05 0.3", " H {:.12f} {:.12f} {:.12f}".format(*tau))
    return text + HUBBARD


def _build(text):
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def _quiet(function, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **options)


@functools.lru_cache(maxsize=2)
def _converged(q3):
    system, pseudos = _build(_text(q3))
    result = _quiet(run_scf, system, pseudos, **OPTIONS)
    assert result.converged
    return result


def _pair(density):
    density = np.asarray(density)
    return density[1] + 1j * density[2]


def _shape_distance(x, y):
    """``min_c ||x - c y|| / ||y||``: the length change of the moment scaled out."""
    overlap = np.sum(np.conj(y) * x)
    yy = np.sum(np.abs(y) ** 2)
    rest = np.sum(np.abs(x) ** 2) - np.abs(overlap) ** 2 / yy
    return float(np.sqrt(max(rest, 0.0) / yy))


@pytest.mark.slow
def test_starting_from_another_spiral_transports_the_state():
    """``continued_state`` between q = 0.25 and 0.31 against the converged state at 0.31.

    Measured with the scripts of TRANSPORT.md: the transported ``m'_+`` is
    8.4e-3 of its norm from the converged one with the length scaled out, the
    copy 4.3e-2 and the conjugate 8.6e-2; ``ns[1]`` in the gauge of the
    transported density 2.7e-3, the copy 5.5e-2 and the conjugate 1.1e-1. The
    bounds sit between the transport and the nearest mutant.
    """
    from defuqumat.scf.continuation import continued_state

    source, target = _converged(Q), _converged(QP)
    system, pseudos = _build(_text(QP))
    calculation = _quiet(Calculation, system, pseudos)
    state = continued_state(source, calculation, magnetization="carry", wavefunctions=False)
    assert state.transport is not None
    np.testing.assert_allclose(state.transport.dq, (0.0, 0.0, QP - Q), atol=1e-15)

    reference = _pair(target.density)
    carried = _pair(state.density)
    copied = _pair(source.density)
    f = transport_factor(carried.shape, state.transport, sign=-1.0)
    conjugate = copied * f
    transported = _shape_distance(carried, reference)
    assert transported < 2.0e-2
    assert _shape_distance(copied, reference) > 2.0 * transported
    assert _shape_distance(conjugate, reference) > 2.0 * transported
    np.testing.assert_array_equal(np.asarray(state.density)[0], np.asarray(source.density)[0])

    # ns[1] in the gauge of the transported density: one global angle alpha.
    alpha = np.angle(np.sum(np.conj(reference) * carried))
    target_ns = np.asarray(target.ns)[1] * np.exp(1j * alpha)
    theta = TWO_PI * (QP - Q) * TAU[2]
    arms = {"transport": np.asarray(state.ns)[1],
            "copy": np.asarray(source.ns)[1],
            "conjugate": np.asarray(source.ns)[1] * np.exp(+1j * theta)}
    miss = {name: float(np.max(np.abs(value - target_ns))) for name, value in arms.items()}
    assert miss["transport"] < 1.0e-2, miss
    assert miss["copy"] > 3.0 * miss["transport"], miss
    assert miss["conjugate"] > 3.0 * miss["transport"], miss
    np.testing.assert_allclose(np.asarray(state.ns)[2],
                               np.conj(np.swapaxes(np.asarray(state.ns)[1], -1, -2)), atol=1e-15)


def _one_iteration(text, density, ns):
    system, pseudos = _build(text)
    result = _quiet(run_scf, system, pseudos, conv_thr=1e-30, mixing_beta=0.3,
                    max_iterations=1, starting_density=density, starting_ns=ns,
                    diago_thr_init=1e-11)
    assert "harris_correction" in result.energy_terms
    return result.total_energy


@pytest.mark.slow
def test_the_frozen_energy_does_not_move_with_a_common_translation():
    """TRANSPORT.md, "The common translation", with ``ns`` on one atom.

    The state of q is moved by the grid vector t (density rolled, ``ns[1]``
    times ``exp(-2 pi i q.t)``), then carried to q' in the home and the moved
    cell. Transported, the two one-iteration energies agree to round-off; with
    ``ns`` copied the moved cell has a relative angle ``2 pi dq.t`` between the
    density and ``ns`` and the energy moves, with the other sign twice that angle.
    """
    source = _converged(Q)
    system, _ = _build(_text(Q))
    density = np.asarray(source.density)
    shape = density.shape[1:]
    step = np.array([2, 1, 3])
    t = step / np.array(shape)
    moved_tau = TAU + t
    rolled = np.roll(density, tuple(step), axis=(1, 2, 3))
    ns = np.asarray(source.ns)
    moved_ns = transport_ns(ns, (0,), _transport([t], (0.0, 0.0, Q)))

    home = SpiralTransport.between(system, (0, 0, Q), (0, 0, QP))
    moved_system, _ = _build(_text(Q, moved_tau))
    moved = SpiralTransport.between(moved_system, (0, 0, Q), (0, 0, QP))
    assert abs(TWO_PI * (QP - Q) * t[2]) > 0.02

    d_home = transport_density(density, home)
    d_moved = transport_density(rolled, moved)
    energies = {}
    for name, (n_home, n_moved) in {
            "transport": (transport_ns(ns, (0,), home), transport_ns(moved_ns, (0,), moved)),
            "copy": (ns, moved_ns)}.items():
        energies[name] = (_one_iteration(_text(QP), d_home, n_home),
                          _one_iteration(_text(QP, moved_tau), d_moved, n_moved))
    shift = {name: abs(b - a) for name, (a, b) in energies.items()}
    assert shift["transport"] < 1e-9, shift
    assert shift["copy"] > 100.0 * max(shift["transport"], 1e-11), shift


# --- the walking scan and the frozen landscape ------------------------------


@pytest.mark.slow
def test_a_warm_scan_walks_to_the_same_energies_in_fewer_iterations():
    """6a on two points of the hydrogen chain with a U (one solution in 0.25 to 0.43, RECORD.md).

    The warm point is the cold one's energy within the stop of ``conv_thr =
    1e-12`` (measured 1e-13 here), it starts from the carried ``ns`` and says how
    far that moved, and it takes fewer iterations (measured 6 against 11).
    """
    from defuqumat.workflows.spiral import run_spiral_scan

    system, pseudos = _build(_text(Q))
    qs = [(0.0, 0.0, Q), (0.0, 0.0, QP)]
    cold = _quiet(run_spiral_scan, system, pseudos, qs, **OPTIONS)
    warm = _quiet(run_spiral_scan, system, pseudos, qs, warm_start=True, **OPTIONS)
    assert all(cold.converged) and all(warm.converged)
    np.testing.assert_allclose(warm.energies, cold.energies, atol=1e-9)
    assert cold.ns_distances == (None, None)
    assert warm.ns_distances[0] is None and set(warm.ns_distances[1]) == {0}
    assert warm.ns_distances[1][0] < 1e-2
    assert warm.iterations[1] < cold.iterations[1]


@pytest.mark.slow
def test_the_frozen_landscape_at_q_is_the_converged_energy():
    """6b's entry point: at q' = q the one Harris iteration returns the converged energy."""
    from defuqumat.workflows.spiral import frozen_spiral_landscape

    source = _converged(Q)
    system, pseudos = _build(_text(Q))
    frozen = _quiet(frozen_spiral_landscape, system, pseudos, source,
                    [(0.0, 0.0, Q), (0.0, 0.0, QP)])
    assert abs(frozen.energies[0] - source.total_energy) < 1e-9
    assert frozen.accuracies[1] > 1e3 * frozen.accuracies[0]


def test_the_frozen_landscape_refuses_a_held_state_and_the_robust_modes():
    """The guards fire before any state is read, so a stand-in result is enough.

    A run under a field leaves the field's energy out of its total, so its
    one-iteration total is first order (``SCFResult.total_energy``); the
    ``'robust'`` modes add no Harris term on their bottom rung. The control: the
    same call on the unheld system gets past both guards to the first read of
    the result.
    """
    from types import SimpleNamespace

    from defuqumat.workflows.spiral import frozen_spiral_landscape

    system, pseudos = _build(_text(Q))
    stand_in = SimpleNamespace(system=system)
    with pytest.raises(NotImplementedError, match="robust"):
        frozen_spiral_landscape(system, pseudos, stand_in, [(0.0, 0.0, QP)],
                                mixing_mode="robust")
    held, _ = _build(_text(Q).replace("nosym = .true.",
                                      "nosym = .true.\n    B_field(1) = 0.001"))
    with pytest.raises(NotImplementedError, match="B_field"):
        frozen_spiral_landscape(held, pseudos, SimpleNamespace(system=held),
                                [(0.0, 0.0, QP)])
    meta, _ = _quiet(_build, _text(Q).replace(
        "nosym = .true.", "nosym = .true.\n    input_dft = 'tb09'\n    noncollinear_gga = 'kubler'"))
    with pytest.raises(NotImplementedError, match="potential"):
        frozen_spiral_landscape(meta, pseudos, SimpleNamespace(system=meta), [(0.0, 0.0, QP)])
    with pytest.raises(AttributeError):
        frozen_spiral_landscape(system, pseudos, stand_in, [(0.0, 0.0, QP)])


def test_continued_state_carries_a_spiral_to_another_q_without_an_scf():
    """``starting_from`` between two spirals applies the transport, on a stand-in result.

    The source is the starting state of the chain with a U at q = 0.25 (a
    moment, an ``ns``), handed to the calculation at q' = 0.31. The carried
    ``ns[1]`` is the source's times ``exp(-2 pi i dq.x_a)`` and the transverse
    density the source's times ``F``; the copy, which ``continued_state`` did
    before, and the conjugate miss both. At the same q nothing changes, bit for
    bit (the checkpoint resume), and the wavefunction span is not carried across
    a transport.
    """
    from types import SimpleNamespace

    from defuqumat.scf.continuation import continued_state

    source_system, pseudos = _build(_text(Q))
    source_calc = _quiet(Calculation, source_system, pseudos)
    density = np.asarray(source_calc.starting_density())
    ns = np.asarray(source_calc.starting_ns())
    ns = ns.copy()
    ns[1] = ns[1] + 0.3j * np.eye(ns.shape[-1])         # a phase that the copy keeps
    ns[2] = np.conj(np.swapaxes(ns[1], -1, -2))
    result = SimpleNamespace(density=density, ns=ns, becsum=(), system=source_system,
                             wavefunctions=None, nspin=4, nspin_mag=4)
    target_system, _ = _build(_text(QP))
    target = _quiet(Calculation, target_system, pseudos)
    state = continued_state(result, target, magnetization="carry", wavefunctions=False)
    assert state.transport is not None

    theta = TWO_PI * (QP - Q) * TAU[2]
    carried = np.asarray(state.ns)[1]
    np.testing.assert_allclose(carried, ns[1] * np.exp(-1j * theta), atol=1e-14)
    for name, wrong in (("copy", ns[1]), ("conjugate", ns[1] * np.exp(+1j * theta))):
        assert float(np.max(np.abs(carried - wrong))) > 0.05 * np.max(np.abs(ns[1])), name
    f = transport_factor(density.shape[1:], state.transport)
    np.testing.assert_allclose(_pair(state.density), _pair(density) * f, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(state.density)[[0, 3]], density[[0, 3]])

    same = continued_state(result, source_calc, magnetization="carry", wavefunctions=False)
    assert same.transport is None
    np.testing.assert_array_equal(np.asarray(same.ns), ns)
    np.testing.assert_array_equal(np.asarray(same.density), density)



# --- the wiring, without an SCF (the second read, finding 1) ----------------


def _direct_factor(shape, lattice, positions, dq, width, images=4):
    """``F`` as the plain sum over every atom and image of ``exp(-|d|^2/w^2)``."""
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), axis=-1)
    numerator = np.zeros(shape, complex)
    denominator = np.zeros(shape)
    span = range(-images, images + 1)
    for tau in np.asarray(positions, float):
        for shift in ([i, j, k] for i in span for j in span for k in span):
            d = x - tau - np.asarray(shift, float)
            weight = np.exp(-np.sum((d @ lattice) ** 2, axis=-1) / width**2)
            numerator += weight * np.exp(2j * np.pi * (d @ np.asarray(dq)))
            denominator += weight
    return numerator / denominator


def test_the_factor_of_two_atoms_is_the_direct_sum_of_their_images():
    """``F`` of a chain with two atoms against the plain sum, and its value on the mid plane.

    The cell is short along q (5 bohr), so an atom and its image share the mid
    plane and a point 2 bohr from an atom still feels the image 3 bohr away
    (weight 7e-3 of the atom's). The direct sum with width 1 bohr is the reference,
    to 1e-12, through ``SpiralTransport.between`` and its default width. Halfway
    between an atom and its image ``|F| = cos(pi dq.a)`` with equal weights, on a grid
    that holds the plane (z = 0.3 + 0.5 = 0.8, grid point 8 of 10). The mutants it
    kills: ``F / |F|``, another width, a reach of two widths, one atom only.
    """
    from types import SimpleNamespace

    lattice = np.diag([12.0, 12.0, 5.0])
    positions = np.array([[0.1, 0.05, 0.3], [0.6, 0.55, 0.75]])
    system = SimpleNamespace(
        structure=SimpleNamespace(positions_crystal=lambda cell: positions),
        cell=SimpleNamespace(at=lattice))
    dq = (0.0, 0.0, 0.25)
    transport = SpiralTransport.between(system, (0.0, 0.0, 0.25), (0.0, 0.0, 0.5))
    shape = (24, 24, 10)
    f = transport_factor(shape, transport)
    reference = _direct_factor(shape, lattice, positions, dq, 1.0)
    assert float(np.max(np.abs(f - reference))) < 1e-12
    # On the axis of the first atom, at the mid plane between it and its image.
    mid = f[np.rint(0.1 * 24).astype(int) % 24, np.rint(0.05 * 24).astype(int) % 24, 8]
    assert abs(abs(mid) - np.cos(np.pi * 0.25)) < 1e-6

    # A small cubic cell, where images farther than the nearest one by a few
    # widths still weigh 1e-7 at the corners: the reach of the image sum shows.
    small = 3.0 * np.eye(3)
    one = np.array([[0.2, 0.3, 0.1]])
    cube = SimpleNamespace(structure=SimpleNamespace(positions_crystal=lambda cell: one),
                           cell=SimpleNamespace(at=small))
    f = transport_factor((12, 12, 12), SpiralTransport.between(cube, (0, 0, 0), (0, 0, 0.2)))
    reference = _direct_factor((12, 12, 12), small, one, (0.0, 0.0, 0.2), 1.0, images=5)
    assert float(np.max(np.abs(f - reference))) < 1e-12


def test_between_keeps_the_stored_position_and_the_source_geometry():
    """``SpiralTransport.between`` reads the positions as stored, not folded."""
    system, _ = _build(_text(Q, tau=np.array([0.1, 0.05, 1.3])))
    transport = SpiralTransport.between(system, (0.0, 0.0, Q), (0.0, 0.0, QP))
    np.testing.assert_allclose(transport.positions[0], [0.1, 0.05, 1.3], atol=1e-12)
    np.testing.assert_allclose(transport.angles, [TWO_PI * (QP - Q) * 1.3], atol=1e-12)
    assert SpiralTransport.between(system, (0.0, 0.0, 0.31), (0.0, 0.0, 0.25 + 0.06)).is_identity


O2_TWO_SPECIES = (
    ("ntyp = 1", "ntyp = 2"),
    ("ecutwfc = 25.0, ecutrho = 200.0", "ecutwfc = 6.0, ecutrho = 48.0"),
    (" 1 1 4 0 0 0", " 1 1 2 0 0 0"),
    ("starting_magnetization(1) = 0.6\n    angle1(1) = 90.0",
     "starting_magnetization(1) = 0.6\n    angle1(1) = 90.0\n"
     "    starting_magnetization(2) = 0.6\n    angle1(2) = 90.0"),
    (" O  16.0  O.pz-rrkjus.UPF", " O1 16.0 O.pz-kjpaw.UPF\n O2 16.0 O.pz-kjpaw.UPF"),
    (" O 0.0000000000 0.0000000000 0.7000000000", " O1 0.0000000000 0.0000000000 0.7000000000"),
)


def _o2_text(q3, b_z):
    """The PAW oxygen chain as two species, a U on the second only, atom B at ``z = b_z`` bohr."""
    text = (QE / "o2-chain-spiral-us.in").read_text()
    for old, new in O2_TWO_SPECIES:
        assert old in text, old
        text = text.replace(old, new)
    old = " O 3.0000000000 1.0000000000 2.9000000000"
    assert old in text
    text = text.replace(old, f" O2 3.0000000000 1.0000000000 {b_z:.10f}")
    text = text.replace("spiral_q(3) = 0.25", f"spiral_q(3) = {q3!r}")
    return text + "HUBBARD {ortho-atomic}\nU O2-2p 4.0\n"


def test_continued_state_takes_ns_by_slot_and_becsum_by_species_on_two_atoms():
    """The wiring of ``continued_state`` on a PAW chain with a U on one of two atoms.

    Atom B (the only correlated one, slot 0, atom 1) is stored one lattice vector
    up in the source and at home in the target, so the source's stored position
    sets the site phase. ``becsum`` of each species, ``ns`` of the slot, the span
    and ``tau`` across a transport, and a seeded magnetization (no transport) are
    each checked against their rule. A stand-in result built from the starting
    state, so no SCF. The mutants it kills: ``becsum`` not transported, the slot
    read as the atom, folded positions, the target's geometry, the span or ``tau``
    crossing, and the transport of a seeded magnetization.
    """
    from types import SimpleNamespace

    from defuqumat.scf.continuation import carried_tau, continued_state

    c = 5.2
    source_system, pseudos = _quiet(_build, _o2_text(Q, 2.9 + c))
    target_system, _ = _quiet(_build, _o2_text(QP, 2.9))
    target = _quiet(Calculation, target_system, pseudos)
    assert tuple(target.hubbard.atoms) == (1,)
    # The arrays only need the right shapes, so the target's own start serves.
    density = np.asarray(target.starting_density())
    becsum = tuple(np.array(b, dtype=float) for b in target.starting_becsum())
    for b in becsum:                       # a transverse part with both components
        b[2] = 0.5 * b[1] + 0.1
    ns = np.array(target.starting_ns())
    ns[1] = ns[1] + 0.2j * np.eye(ns.shape[-1])
    ns[2] = np.conj(np.swapaxes(ns[1], -1, -2))
    nk, npwx = target.system.kpoints.nk, target.basis.npwx
    span = np.zeros((1, nk, 4, 2 * npwx), dtype=complex)
    result = SimpleNamespace(density=density, ns=ns, becsum=becsum, system=source_system,
                             wavefunctions=span, nspin=4, nspin_mag=4)
    state = _quiet(continued_state, result, target, magnetization="carry", wavefunctions=True)

    x = np.asarray(source_system.structure.positions_crystal(source_system.cell), float)
    assert abs(x[1, 2] - (2.9 + c) / c) < 1e-12          # stored, not folded
    theta = TWO_PI * (QP - Q) * x[:, 2]
    np.testing.assert_allclose(np.asarray(state.ns)[1], ns[1] * np.exp(-1j * theta[1]),
                               atol=1e-14)
    for t, atoms in enumerate(target.augmentation.species_atoms):
        plus = becsum[t][1] + 1j * becsum[t][2]
        got = np.asarray(state.becsum[t])
        np.testing.assert_allclose(got[1] + 1j * got[2],
                                   plus * np.exp(-1j * theta[list(atoms)])[:, None, None],
                                   atol=1e-14)
    assert state.wavefunctions is None
    assert carried_tau(state, np.ones_like(density), density.shape) is None

    seeded = _quiet(continued_state, result, target, magnetization="seed", wavefunctions=False)
    assert seeded.transport is None
    np.testing.assert_allclose(np.asarray(seeded.density)[1:3],
                               np.asarray(target.starting_density())[1:3], atol=1e-14)


def test_the_frozen_landscape_reads_each_side_and_runs_one_harris_iteration(monkeypatch):
    """The guards on each side, ``checkpoint_dir``, and what the one iteration is asked for.

    ``run_scf`` and ``continued_state`` are stand-ins, so no SCF runs: the call must
    ask for one iteration at an unreachable ``conv_thr`` and ``diago_thr_init =
    1e-10``, and a total without its Harris term is refused.
    """
    from types import SimpleNamespace

    import defuqumat.scf.continuation as continuation
    import defuqumat.workflows.spiral as spiral

    system, pseudos = _build(_text(Q))
    held, _ = _quiet(_build, _text(Q).replace("nosym = .true.",
                                              "nosym = .true.\n    B_field(1) = 0.001"))
    with pytest.raises(NotImplementedError, match="B_field"):
        spiral.frozen_spiral_landscape(system, pseudos, SimpleNamespace(system=held),
                                       [(0.0, 0.0, QP)])
    with pytest.raises(NotImplementedError, match="B_field"):
        spiral.frozen_spiral_landscape(held, pseudos, SimpleNamespace(system=system),
                                       [(0.0, 0.0, QP)])
    with pytest.raises(ValueError, match="checkpoint_dir"):
        spiral.frozen_spiral_landscape(system, pseudos, SimpleNamespace(system=system),
                                       [(0.0, 0.0, QP)], checkpoint_dir="anywhere")

    asked = []

    def one(*args, **options):
        asked.append(options)
        return SimpleNamespace(total_energy=-1.0, accuracy=1e-6, energy_terms={},
                               history=[{"davidson_unconverged": 0}])

    monkeypatch.setattr(spiral, "run_scf", one)
    monkeypatch.setattr(continuation, "continued_state", lambda *a, **k: None)
    source = SimpleNamespace(system=system, total_energy=-1.0)
    with pytest.raises(RuntimeError, match="Harris"):
        spiral.frozen_spiral_landscape(system, pseudos, source, [(0.0, 0.0, QP)])
    assert asked[0]["max_iterations"] == 1
    assert asked[0]["conv_thr"] < 1e-100
    assert asked[0]["diago_thr_init"] <= 1e-10


def test_a_warm_scan_hands_each_point_the_state_before_it(monkeypatch):
    """6a's wiring with stand-ins: the second point gets ``starting_from``, the first does not.

    And a starting state passed beside ``warm_start`` is refused before any SCF.
    """
    from types import SimpleNamespace

    import defuqumat.scf.continuation as continuation
    import defuqumat.workflows.spiral as spiral

    system, pseudos = _build(_text(Q))
    qs = [(0.0, 0.0, Q), (0.0, 0.0, QP)]
    with pytest.raises(ValueError, match="warm_start hands each point"):
        spiral.run_spiral_scan(system, pseudos, qs, warm_start=True,
                               starting_ns=np.zeros((4, 1, 1, 1), complex))
    asked = []

    @dataclasses.dataclass
    class Point:
        total_energy: float = -1.0
        magnetization_vector: tuple = (0.0, 0.0, 0.0)
        converged: bool = True
        iterations: int = 3
        ns_distance_from_start: object = None
        wavefunctions: object = None

    def fake_result(*args, **options):
        asked.append(options)
        return Point()

    monkeypatch.setattr(spiral, "run_scf", fake_result)
    monkeypatch.setattr(continuation, "continued_state", lambda *a, **k: "carried")
    spiral.run_spiral_scan(system, pseudos, qs, warm_start=True)
    assert "starting_from" not in asked[0]
    assert asked[1]["starting_from"] == "carried"


def test_a_checkpoint_records_its_wavevector_and_another_one_is_a_seed(tmp_path):
    """``save_state`` writes ``spiral_q``; a file of another q is not a resume (review decision 2).

    A stand-in result is enough to write a file. The same q, a file of a run that
    is not a spiral, and a file without the key (written before it existed) are
    all resumes; another q is a seed, which ``run_scf`` carries by the transport
    with no loop state.
    """
    import json
    from types import SimpleNamespace

    from defuqumat.scf.checkpoint import checkpoint_spiral_q, save_state, written_at_another_q

    def stand_in(spiral_q):
        system = SimpleNamespace(spiral_q=spiral_q,
                                 structure=SimpleNamespace(types=(0,)))
        return SimpleNamespace(density=np.zeros((4, 2, 2, 2)), wavefunctions=None, nspin=4,
                               nspin_mag=4, becsum=(), system=system)

    spiral = save_state(stand_in((0.0, 0.0, 0.25)), tmp_path / "spiral.npz")
    plain = save_state(stand_in(None), tmp_path / "plain.npz")
    assert checkpoint_spiral_q(spiral) == (0.0, 0.0, 0.25)
    assert checkpoint_spiral_q(plain) is None
    here = SimpleNamespace(spiral_q=(0.0, 0.0, 0.25))
    there = SimpleNamespace(spiral_q=(0.0, 0.0, 0.31))
    assert written_at_another_q(spiral, here) is None
    assert written_at_another_q(spiral, SimpleNamespace(spiral_q=(0.0, 0.0, 0.25 + 1e-14))) is None
    assert written_at_another_q(spiral, there) == (0.0, 0.0, 0.25)
    assert written_at_another_q(plain, there) is None

    # A file written before the key existed: the same file with the key removed.
    with np.load(spiral) as handle:
        arrays = {name: handle[name] for name in handle.files}
    meta = json.loads(bytes(arrays["__meta__"]).decode("utf-8"))
    del meta["spiral_q"]
    arrays["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez(tmp_path / "old.npz", **arrays)
    assert written_at_another_q(tmp_path / "old.npz", there) is None
