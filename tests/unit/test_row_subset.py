"""A calculation restricted to a subset of its k-points, nothing rebuilt.

``Calculation.at_rows`` slices every array with a k index and shares every
other one, so that a consumer which needs a *Calculation* for one chunk of
k-points -- a velocity operator's ``jvp``, a Sternheimer solve -- gets exactly
what the whole set would give at those points (``notes/GPU-MEMORY-NEXT.md`` items 2
and 6). The standard is bit-identity where the arithmetic is the same
expression on the same numbers, and round-off where a ``jvp`` over a shorter
axis regroups a sum.

A spin spiral takes two index sets: a state row ``ik`` reads the basis rows
``ik`` and ``nk + ik`` (``k + q/2``, ``k - q/2``), and ``wfcU`` is one row per
state. The tests of that need no SCF; the force and the stress walked over it
against the single pass are ``notes/incompat/spiral-at-rows.md``.
"""

from __future__ import annotations

import re
import warnings
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.calculator import Calculator
from defuqumat.response.velocity import VelocityOperator
from tests.backend import assert_same

pytestmark = pytest.mark.unit

PSEUDO = "tests/data/pseudo"
ROWS = np.array([2, 5, 7])


def _calculation(path):
    text = open(path).read()
    text = re.sub(r"K_POINTS.*", "K_POINTS automatic\n 3 3 1 0 0 0", text,
                  flags=re.S)
    text = text.replace("&system", "&system\n    nosym = .true.,", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculator.from_text(text, PSEUDO, announce=False).calculation


def test_a_row_subset_is_the_whole_set_at_those_k_points():
    """Ultrasoft silicon on nine k-points, three of them taken."""
    whole = _calculation("tests/data/qe/si2-us.in")
    part = whole.at_rows(ROWS)
    assert part.system.kpoints.nk == len(ROWS)
    assert part.basis.planewaves.npwx == whole.basis.planewaves.npwx
    np.testing.assert_array_equal(np.asarray(part.system.kpoints.weights),
                                  np.asarray(whole.system.kpoints.weights)[ROWS])

    potential = whole.potential(whole.starting_density())
    hamiltonians = whole.hamiltonian(potential.v_scf)
    energies, psi = whole.diagonalize(hamiltonians, 6, None, 1e-11)
    part_energies, _ = part.diagonalize(part.hamiltonian(potential.v_scf), 6,
                                        None, 1e-11)
    assert_same(part_energies, np.asarray(energies)[:, ROWS], atol=1e-13)

    part_hamiltonian = part.hamiltonian(potential.v_scf)[0]
    # The whole set's Hamiltonian with its k-indexed fields sliced, which is
    # what a response walked a chunk at a time uses so that ``newd`` is not
    # redone per chunk: the same operator, bit for bit.
    restricted = part.restricted_hamiltonians(hamiltonians)[0]
    for position, ik in enumerate(ROWS):
        assert_same(part_hamiltonian.apply(psi[0, ik], position),
                    hamiltonians[0].apply(psi[0, ik], ik), atol=1e-13)
        assert_same(restricted.apply(psi[0, ik], position),
                    hamiltonians[0].apply(psi[0, ik], ik), atol=1e-13)
        assert_same(restricted.apply_s(psi[0, ik], position),
                    hamiltonians[0].apply_s(psi[0, ik], ik), atol=1e-13)

    weights = jnp.ones((1, len(ROWS), 6))
    chunk = psi[:, ROWS]
    for a, b in zip(whole.becsum(chunk, weights, rows=ROWS, symmetrize=False),
                    part.becsum(chunk, weights, symmetrize=False)):
        assert_same(a, b, atol=1e-13)

    # The velocity operator is a jvp of at_kcart over the k axis: the same
    # operator at each point, over a shorter axis.
    direction = np.array([1.0, 0.3, -0.2])
    dh, ds = VelocityOperator(whole, potential.v_scf).both(psi, direction)
    part_dh, part_ds = VelocityOperator(part, potential.v_scf).both(chunk, direction)
    np.testing.assert_allclose(np.asarray(part_dh), np.asarray(dh)[:, ROWS],
                               atol=1e-14)
    np.testing.assert_allclose(np.asarray(part_ds), np.asarray(ds)[:, ROWS],
                               atol=1e-14)


@lru_cache(maxsize=4)
def _spiral(path, card=""):
    """A spiral calculation with no SCF; nothing below mutates it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Calculator.from_text(open(path).read() + card, PSEUDO,
                                    announce=False).calculation


#: Unsorted state rows of the four-point chain, and the basis rows they read:
#: the up block (``k + q/2``) first, then the down block (``k - q/2``).
SPIRAL_ROWS = np.array([3, 1])
SPIRAL_BASIS = np.array([3, 1, 7, 5])


def test_a_spiral_row_subset_takes_both_spheres_of_each_k_point():
    """The ultrasoft oxygen chain at ``q = b3/4``, rows ``[3, 1]``, no SCF.

    A state row of a spiral reads two basis rows, ``ik`` and ``nk + ik``, and
    the subset keeps them in the whole list's block order, so the subset's own
    ``basis_rows`` and the spinor Hamiltonian, which split at the subset's
    ``nk``, pair each component with its own sphere. Two rows out of order,
    so that neither a sorted selection nor an interleaved one would pass.
    """
    whole = _spiral("tests/data/qe/o2-chain-spiral-us.in")
    assert whole.spiral and whole.is_ultrasoft and whole.system.kpoints.nk == 4
    np.testing.assert_array_equal(whole.basis_rows(SPIRAL_ROWS), SPIRAL_BASIS)
    part = whole.at_rows(SPIRAL_ROWS)
    assert part.system.kpoints.nk == 2
    assert part.basis.planewaves.npwx == whole.basis.planewaves.npwx
    np.testing.assert_array_equal(np.asarray(part.system.kpoints.coords),
                                  np.asarray(whole.system.kpoints.coords)[SPIRAL_ROWS])
    np.testing.assert_array_equal(np.asarray(part.basis_kpoints.coords),
                                  np.asarray(whole.basis_kpoints.coords)[SPIRAL_BASIS])
    for name in ("kinetic", "fft_index"):
        np.testing.assert_array_equal(np.asarray(getattr(part, name)),
                                      np.asarray(getattr(whole, name))[SPIRAL_BASIS])
    np.testing.assert_array_equal(np.asarray(part.basis.planewaves.indices),
                                  np.asarray(whole.basis.planewaves.indices)[SPIRAL_BASIS])
    assert_same(part.projectors_at(np.arange(2)), whole.projectors_at(SPIRAL_ROWS),
                atol=0.0)

    potential = whole.potential(whole.starting_density())
    hamiltonians = whole.hamiltonian(potential.v_scf)
    own = part.hamiltonian(potential.v_scf)[0]
    restricted = part.restricted_hamiltonians(hamiltonians)[0]
    rng = np.random.default_rng(7)
    ndim = 2 * whole.basis.planewaves.npwx
    psi = rng.normal(size=(1, 4, 3, ndim)) + 1j * rng.normal(size=(1, 4, 3, ndim))
    psi = jnp.asarray(psi * np.asarray(hamiltonians[0].state_mask)[None, :, None, :],
                      dtype=hamiltonians[0].dtype)
    for position, ik in enumerate(SPIRAL_ROWS):
        reference = hamiltonians[0].apply(psi[0, ik], ik)
        assert_same(own.apply(psi[0, ik], position), reference, atol=1e-12)
        assert_same(restricted.apply(psi[0, ik], position), reference, atol=1e-12)
        assert_same(restricted.apply_s(psi[0, ik], position),
                    hamiltonians[0].apply_s(psi[0, ik], ik), atol=1e-12)

    weights = jnp.ones((1, 2, 3))
    chunk = psi[:, SPIRAL_ROWS]
    for a, b in zip(whole.becsum(chunk, weights, rows=SPIRAL_ROWS, symmetrize=False),
                    part.becsum(chunk, weights, symmetrize=False)):
        assert_same(a, b, atol=1e-12)
    assert_same(whole.smooth_density(chunk, weights, rows=SPIRAL_ROWS),
                part.smooth_density(chunk, weights), atol=1e-12)

    # A strained subset doubles its own k-points with ``q`` in lattice units:
    # ``|k+G|^2`` is the whole set's strained table at the same basis rows.
    strain = jnp.array([[0.01, 0.002, 0.0], [0.002, -0.004, 0.003], [0.0, 0.003, 0.006]])
    assert_same(part.at_strain(strain).kinetic,
                whole.at_strain(strain).kinetic[SPIRAL_BASIS], atol=1e-12)


def test_a_spiral_row_subset_takes_wfcU_by_state_row():
    """The hydrogen chain with ``U``: ``wfcU`` is spliced to one row per state.

    So the subset takes it at the state rows, and a subset that moves its
    atoms rebuilds it from its own doubled list exactly as the whole set does.
    """
    whole = _spiral("tests/data/qe/h2-chain-spiral.in", "HUBBARD {atomic}\nU H-1s 4.0\n")
    assert whole.spiral and whole.is_hubbard and whole.wfcU.shape[0] == 4
    part = whole.at_rows(SPIRAL_ROWS)
    assert_same(part.wfcU, whole.wfcU[SPIRAL_ROWS], atol=0.0)
    moved = np.asarray(whole.system.structure.positions) + np.array([[0.0, 0.0, 0.0],
                                                                    [0.05, -0.03, 0.02]])
    assert_same(part.at_positions(jnp.asarray(moved)).wfcU,
                whole.at_positions(jnp.asarray(moved)).wfcU[SPIRAL_ROWS], atol=1e-13)


def test_only_the_force_and_stress_walk_a_spiral():
    """Every other k-chunked walk refuses a spiral by name at ``row_leaves``.

    ``at_rows`` itself is admitted; the walks built on it opt in one by one,
    and only the force's and the stress's were measured on a spiral.
    """
    from defuqumat.forces.chunked import ROW_FIELDS, row_leaves

    spiral = _spiral("tests/data/qe/h2-chain-spiral.in")
    with pytest.raises(NotImplementedError, match="k-chunked walk of a spin spiral"):
        row_leaves(spiral, SPIRAL_ROWS)
    assert len(row_leaves(spiral, SPIRAL_ROWS, spiral=True)) == len(ROW_FIELDS)


#: The doors of the consumers of ``at_rows`` and ``row_leaves`` other than the
#: force and the stress, each with its own refusal of a spiral, which held
#: before ``at_rows`` refused it too and must still hold now that it does not.
#: Each is matched on its own phrase, so an earlier refusal that merely lists
#: spirals among others does not pass for it.
_SPIRAL_DOORS = {
    "real-time": ("defuqumat.realtime.propagate", "require_a_realtime_regime", {},
                  "real-time propagation of a spin spiral"),
    "Sternheimer": ("defuqumat.response.sternheimer", "require_a_sternheimer_regime",
                    {"metals": True, "noncollinear": True},
                    "Sternheimer response of a spin spiral"),
    "conductivity": ("defuqumat.response.conductivity", "require_a_conductivity_regime",
                     {}, "optical conductivity of a spin spiral"),
    "quantum metric": ("defuqumat.response.geometry", "_require_a_regime", {},
                       "quantum metric of a spin spiral"),
    "velocity sums": ("defuqumat.response.photocurrent", "require_a_velocity_sum_regime",
                      {}, "shift current of a spin spiral"),
    "chi_0": ("defuqumat.tddft.chi0", "require_a_sum_over_states_regime", {},
              "chi_0 on a spin spiral"),
    "transverse chi_0": ("defuqumat.tddft.spinchi0", "require_a_transverse_regime", {},
                         "transverse spin susceptibility on a spin spiral"),
}


@pytest.mark.parametrize("door", sorted(_SPIRAL_DOORS))
def test_every_other_consumer_of_a_row_subset_refuses_a_spiral_at_its_door(door):
    import importlib

    module, name, options, phrase = _SPIRAL_DOORS[door]
    guard = getattr(importlib.import_module(module), name)
    spiral = _spiral("tests/data/qe/h2-chain-spiral.in")
    with pytest.raises(NotImplementedError, match=phrase):
        guard(spiral, **options)


def test_the_force_with_lelfield_on_a_streamed_spiral_is_refused_by_name():
    """A host store of a ``lelfield`` spiral would walk; that walk is not measured."""
    from defuqumat.forces.chunked import walks_chunks

    spiral = _spiral("tests/data/qe/h-chain-spiral-lelfield.in")
    assert spiral.spiral and spiral.berry_field is not None
    nk = spiral.system.kpoints.nk
    host = np.zeros((1, nk, 1, 2 * spiral.basis.planewaves.npwx), dtype=complex)
    with pytest.raises(NotImplementedError, match="lelfield on a spin spiral"):
        walks_chunks(spiral, host)
    assert not walks_chunks(spiral, jnp.asarray(host))
