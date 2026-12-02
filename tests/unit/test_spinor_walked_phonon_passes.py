"""The two spinor passes of the walked displacement response, run on random bands.

``plans/spinor-raman-walk.md`` steps 1 and 2. Two passes of
:mod:`defuqumat.response.chunked_phonon` contracted the collinear ``qq`` and
were given the spinor form: ``mixed``, whose ``S'_mn = <psi_m|dS/du|psi_n>`` now
contracts ``qq_so`` on a ``2 npwx`` band, and ``pull_us``, whose frozen energy is
now :func:`~defuqumat.response.chunked.frozen_separable`, the one the walked Born
charges use. Each test **executes the compiled pass itself** on every chunk of a
mesh whose last chunk pads, with no SCF, and puts the sum over chunks against
the whole-k code that is measured (I3, P202): :func:`~defuqumat.response.phonon.
overlap_derivatives` for ``S'``, and a ``jvp`` of ``jax.grad`` of
:func:`~defuqumat.forces.energy.energy_at` (``spinors=True``, the ground
multipliers) for the frozen Hessian column of ``pull_us``.

**What each can see** (the second read of the plan, findings 2 and 3). The cell is
the fully relativistic ultrasoft AlAs pair, the one committed cell where
``qq_so`` has a spin off-diagonal block (on a scalar-relativistic dataset
``qq_so`` is exactly ``1 x qq`` and no spin convention can be read). A control
on the reference side shows that the wrong rule would read differently here:
``1 x qq`` and the spin pair of ``qq_so`` (or ``dvan_so``) transposed. The
pass reads ``qq_so`` from the calculation itself, so the control cannot be put
on the pass; what it pins is that the pass agrees with the measured whole-k
convention and not with the transposed one. Reverting either pass to its
collinear form fails here by a shape error, and transposing its spin pair
fails by a number (``PLAN.md`` P229 has the mutations).

The cutoff is lowered to 8/32 Ry and the mesh to ``2 2 1`` (4 k-points, chunks of
3 and of 1 plus two padded rows) for the cost; the bands are random, so nothing
needs converging.
"""

import copy
import os
import re
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.batching import k_chunks
from defuqumat.forces.chunked import _rows_of, row_leaves
from defuqumat.forces.energy import FrozenState, energy_at, hoisted
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.response import chunked_phonon
from defuqumat.response.phonon import _ground_state_multipliers, overlap_derivatives
from defuqumat.scf import Calculation
from defuqumat.system import build_system

ROOT = Path(__file__).resolve().parents[1]
NBND = 4
CHUNK = 3


@pytest.fixture(scope="module")
def cell():
    """The relativistic ultrasoft AlAs spinor, random bands, the walked passes."""
    text = (ROOT / "data/qe/alas-epsilon-us-soc.in").read_text()
    text = re.sub(r"(K_POINTS[^\n]*\n)[^\n]*\n", r"\g<1> 2 2 1 0 0 0\n", text)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as handle:
        handle.write(text)
    try:
        parsed = read_pw_input(handle.name)
    finally:
        os.unlink(handle.name)
    parsed.namelists["system"].update(
        {"nosym": True, "noinv": True, "ecutwfc": 8.0, "ecutrho": 32.0})
    system = build_system(parsed)
    pseudos = tuple(read_upf(ROOT / "data/pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    calculation = Calculation(system, pseudos, memory_mode="memory", k_batch=CHUNK)
    assert calculation.noncolin and calculation.is_ultrasoft
    assert calculation.nspin_mag == 1 and system.lspinorb
    qq_so = np.asarray(calculation.qq_so)
    # The convention is readable on this cell only if the spin blocks differ.
    assert np.abs(qq_so[0, 1]).max() > 1e-2 * np.abs(qq_so).max()

    nk = system.kpoints.nk
    npwx = calculation.kinetic.shape[-1]
    rng = np.random.default_rng(20261202)
    mask = np.asarray(calculation.basis.planewaves.mask)
    mask = np.concatenate([mask, mask], axis=-1)[None, :, None, :]
    psi = (rng.normal(size=(1, nk, NBND, 2 * npwx))
           + 1j * rng.normal(size=(1, nk, NBND, 2 * npwx))) * mask
    psi = psi / np.linalg.norm(psi, axis=-1, keepdims=True)
    weights = rng.uniform(0.5, 1.0, size=(1, nk, NBND)) / nk
    eigenvalues = rng.normal(size=(1, nk, NBND))
    chunks = list(k_chunks(nk, CHUNK))
    assert chunks[-1][1] < CHUNK, "the last chunk must pad"
    passes = chunked_phonon._phonon_passes(calculation, (NBND, (NBND,), None))
    return {"calculation": calculation, "psi": psi, "weights": weights,
            "eigenvalues": eigenvalues, "chunks": chunks, "passes": passes,
            "big": hoisted(calculation),
            "positions": jnp.asarray(system.structure.positions)}


def _tangent(positions, atom, cart):
    tangent = np.zeros(positions.shape)
    tangent[atom, cart] = 1.0
    return jnp.asarray(tangent, dtype=positions.dtype)


def _chunk_weights(weights, rows, live):
    out = np.array(weights[:, rows])
    out[:, live:] = 0.0
    return jnp.asarray(out)


def _relative(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max()
                 / np.abs(np.asarray(b)).max())


def test_the_walked_overlap_derivative_of_a_spinor_is_the_whole_k_one(cell):
    """``S'`` from the ``mixed`` pass on each chunk against ``overlap_derivatives``.

    Two modes, an Al and an As displacement along different axes. The controls
    are the reference's own contraction redone with ``1 x qq`` and with the spin
    pair of ``qq_so`` transposed: each must move ``S'`` far above the bound, or
    the agreement would not distinguish the convention.
    """
    import types

    calculation, positions = cell["calculation"], cell["positions"]
    psi = cell["psi"]
    solver = types.SimpleNamespace(psi=jnp.asarray(psi), occupied_counts=(NBND,),
                                   smearing=None)
    whole = overlap_derivatives(calculation, solver, positions)

    def by_hand(qq, atom, cart):
        """The whole-k contraction with the metric ``qq``, for the controls."""
        def matrix(position):
            vkb = calculation.at_positions(position).projectors.vkb
            pair = jnp.asarray(psi).reshape(psi.shape[:-1] + (2, vkb.shape[1]))
            becp = jnp.einsum("kgc,sknag->sknac", vkb.conj(), pair)
            return jnp.einsum("skmai,abij,sknbj->skmn", becp.conj(), qq, becp)
        return jax.jvp(matrix, (positions,), (_tangent(positions, atom, cart),))[1]

    qq_so = jnp.asarray(calculation.qq_so).astype(psi.dtype)
    scalar = (jnp.eye(2)[:, :, None, None]
              * jnp.asarray(calculation.projectors.qq)[None, None]).astype(psi.dtype)
    worst = 0.0
    for atom, cart in ((0, 0), (1, 2)):
        reference = np.asarray(whole[atom, cart])
        assert _relative(by_hand(qq_so, atom, cart), reference) < 1e-12
        assert _relative(by_hand(jnp.swapaxes(qq_so, 0, 1), atom, cart),
                         reference) > 1e-4
        assert _relative(by_hand(scalar, atom, cart), reference) > 0.1
        tangent = _tangent(positions, atom, cart)
        for rows, live in cell["chunks"]:
            overlap, _, _ = cell["passes"]["mixed"](
                cell["big"], row_leaves(calculation, rows), positions, tangent,
                _rows_of(psi, rows), _chunk_weights(cell["weights"], rows, live))
            difference = np.abs(np.asarray(overlap)[:, :live]
                                - reference[:, rows[:live]]).max()
            worst = max(worst, float(difference) / np.abs(reference).max())
    assert worst < 1e-12


def _reference_column(calculation, state, ground, positions, tangent):
    """The frozen Hessian column of ``kinetic + nonlocal - Tr[Lambda (S - 1)]``."""
    def three(x):
        terms = energy_at(calculation.at_positions(x), state, terms=True,
                          multipliers=ground, spinors=True)
        return terms["kinetic"] + terms["nonlocal"] + terms["constraint"]

    column = jax.jit(lambda x, dx: jax.jvp(jax.grad(three), (x,), (dx,))[1])
    return np.asarray(column(positions, tangent))


def test_the_walked_frozen_hessian_of_a_spinor_is_the_functional_s(cell):
    """``pull_us`` summed over chunks, every other tangent zero, against the functional.

    With ``dpsi``, ``S'``, ``dLambda`` and the four ``g`` zero, one chunk's
    pass is the ``jvp`` along ``e_p`` of ``grad_x`` of its frozen energy at the
    ground multipliers, and the coupled term ``g . sums`` is zero with its
    tangent. The sum over chunks is then the frozen Hessian column of the
    whole k-set's ``kinetic + nonlocal - Tr[Lambda (S - 1)]``, which
    ``energy_at(spinors=True)`` writes on its own. The padded rows carry zero
    weight and zero multipliers. The controls are the reference with the spin
    pair of ``qq_so``, then of ``dvan_so``, transposed.
    """
    calculation, positions = cell["calculation"], cell["positions"]
    psi, weights, eigenvalues = cell["psi"], cell["weights"], cell["eigenvalues"]
    state = FrozenState(wavefunctions=jnp.asarray(psi), weights=jnp.asarray(weights),
                        eigenvalues=jnp.asarray(eigenvalues))
    ground = _ground_state_multipliers(jnp.asarray(weights), jnp.asarray(eigenvalues),
                                       psi.dtype)
    tangent = _tangent(positions, 1, 2)
    reference = _reference_column(calculation, state, ground, positions, tangent)

    walked = np.zeros(positions.shape)
    for rows, live in cell["chunks"]:
        leaves = row_leaves(calculation, rows)
        chunk_psi = _rows_of(psi, rows)
        chunk_weights = _chunk_weights(weights, rows, live)
        chunk_eigenvalues = jnp.asarray(eigenvalues[:, rows])
        sums = cell["passes"]["sums"](cell["big"], leaves, positions, chunk_psi,
                                      chunk_weights)
        g_b, g_rho = jax.tree_util.tree_map(jnp.zeros_like, sums)
        nspin, nkc = chunk_psi.shape[:2]
        walked = walked + np.asarray(cell["passes"]["pull_us"](
            cell["big"], leaves, positions, tangent, chunk_psi, chunk_weights,
            chunk_eigenvalues, g_b, g_rho,
            jnp.zeros_like(chunk_psi),
            jnp.zeros((nspin, nkc, NBND, NBND), dtype=psi.dtype),
            jnp.zeros((nspin, nkc, NBND, NBND), dtype=psi.dtype), g_b, g_rho))
    assert np.abs(reference).max() > 1e-3
    assert _relative(walked, reference) < 1e-12

    for field in ("qq_so", "dvan_so"):
        swapped = copy.copy(calculation)
        setattr(swapped, field, jnp.swapaxes(getattr(calculation, field), 0, 1))
        control = _reference_column(swapped, state, ground, positions, tangent)
        assert _relative(control, reference) > 1e-4, field
