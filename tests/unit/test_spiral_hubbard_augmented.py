"""DFT+U on an ultrasoft or PAW spin spiral: the projectors and the chunked ``ns``.

An augmented spiral's ``wfcU`` is ``O^{-1/2} S phi`` with each spinor component
built at its own sphere, ``k + q/2`` for the up half and ``k - q/2`` for the
down half, and ``S`` taken with the projectors of that sphere. The SCF and the
quarter-turn identity against the four-cell supercell are measured in
``PLAN.md`` P184; what is checked here needs no SCF, on the oxygen chain of
``test_spin_spirals_augmented.py`` with a U on O-2p:

* the traced build of ``at_spiral_q`` at the calculation's own ``q`` gives the
  setup's ``wfcU``, and a moved ``q`` moves it;
* one chunk of ``dE/dq``'s chunked route measures the same raw ``ns`` as the
  calculation does on the same rows. Before P184 the chunk applied the
  calculation's own ``S`` by the chunk-local row index, which is a different
  k-point, and at the frozen ``q`` rather than the traced one; on a
  norm-conserving dataset ``S = 1`` and nothing could see it.

The states are random: ``ns`` is a sum over bands of ``|<wfcU|psi>|^2`` terms,
and the identity holds for any ``psi``.
"""

from functools import lru_cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.forces.spiral import q_dependent_energy
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation
from defuqumat.system import build_system
from tests.conftest import GENERATED

PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


def _text(dataset: str, kind: str) -> str:
    return ((GENERATED / f"o-chain-spiral-{dataset}.in").read_text()
            + f"HUBBARD {{{kind}}}\nU O-2p 4.0\n")


@lru_cache(maxsize=2)
def _calculation(dataset: str, kind: str):
    system = build_system(parse_pw_input(_text(dataset, kind)))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return Calculation(system, pseudos)


@pytest.mark.unit
@pytest.mark.parametrize("dataset", ["us", "paw"])
def test_the_traced_build_is_the_setup_build_at_its_own_q(dataset):
    calculation = _calculation(dataset, "ortho-atomic")
    assert calculation.spiral and calculation.is_ultrasoft and calculation.is_hubbard
    q = np.asarray(calculation.system.spiral_q, dtype=float)
    same = calculation.at_spiral_q(jnp.asarray(q), rebuild_basis=False)
    assert float(jnp.max(jnp.abs(same.wfcU - calculation.wfcU))) < 1e-12
    q[2] += 0.05
    turned = calculation.at_spiral_q(jnp.asarray(q), rebuild_basis=False)
    assert float(jnp.max(jnp.abs(turned.wfcU - calculation.wfcU))) > 1e-3


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["atomic", "ortho-atomic"])
def test_a_chunk_measures_the_calculations_ns(kind):
    """One k-point's chunk, not the first, against the calculation's own ``ns``.

    The chunk is k-point 1 of 4, so its rows on the doubled list are 1 and
    ``nk + 1`` while its local indices are 0 and 1: an overlap read by the
    local index takes ``S`` at two wrong spheres.
    """
    calculation = _calculation("paw", kind)
    nk = calculation.system.kpoints.nk
    npwx = calculation.basis.planewaves.npwx
    nbnd = 4
    rng = np.random.default_rng(7)
    mask = np.asarray(calculation.basis.planewaves.mask)
    psi = (rng.standard_normal((1, nk, nbnd, 2 * npwx))
           + 1j * rng.standard_normal((1, nk, nbnd, 2 * npwx)))
    # Up component on the ``k + q/2`` sphere, down on ``k - q/2``.
    psi[..., :npwx] *= mask[None, :nk, None, :]
    psi[..., npwx:] *= mask[None, nk:, None, :]
    psi /= np.linalg.norm(psi, axis=-1, keepdims=True)
    psi = jnp.asarray(psi)
    weights = jnp.full((1, nk, nbnd), 0.25)

    k = 1
    whole = calculation.occupation_matrix(psi[:, k:k + 1], weights[:, k:k + 1],
                                          rows=np.array([k]), symmetrize=False)
    q = jnp.asarray(calculation.system.spiral_q, dtype=float)
    _, chunk = q_dependent_energy(
        calculation, q, psi[:, k:k + 1], weights[:, k:k + 1],
        jnp.zeros((1, 1, nbnd)), jnp.asarray([k, nk + k]), with_ns=True)
    assert float(jnp.max(jnp.abs(whole))) > 1e-3
    assert float(jnp.max(jnp.abs(chunk - whole))) < 1e-12


@pytest.mark.unit
@pytest.mark.parametrize("dataset", ["us", "paw"])
def test_a_moved_spiral_rebuilds_its_hubbard_projectors(dataset):
    """The rebuilding branch of ``at_spiral_q``, which the scan and the relaxation take.

    ``S`` inside ``wfcU`` reads the moved calculation's projectors, so they
    have to be rebuilt at the new ``q`` before ``wfcU`` is. ``q = 0.3`` changes
    the padded width of the spheres, so a stale ``wfcU`` cannot even match in
    shape.
    """
    calculation = _calculation(dataset, "ortho-atomic")
    moved = calculation.at_spiral_q((0.0, 0.0, 0.3))
    system = build_system(parse_pw_input(_text(dataset, "ortho-atomic").replace(
        "spiral_q(3) = 0.25", "spiral_q(3) = 0.3")))
    fresh = Calculation(system, calculation.pseudos)
    assert moved.wfcU.shape == fresh.wfcU.shape
    assert float(jnp.max(jnp.abs(moved.wfcU - fresh.wfcU))) < 1e-12


@pytest.mark.unit
def test_an_overlap_with_a_spin_off_diagonal_block_is_refused():
    """The splice needs ``S`` diagonal in spin, and nothing an input reaches breaks it.

    A spiral refuses ``lspinorb`` except at ``soc_scale = 0``, where ``qq_so``'s
    off-diagonal block is exactly zero (checked on ``Co.rel-pbe-nd-rrkjus`` and
    ``Ni.rel-pbe-spn-kjpaw_psl``, P184). So the guard is exercised by hand.
    """
    import copy

    calculation = copy.copy(_calculation("us", "atomic"))
    qq = np.array(calculation.qq_so)
    qq[0, 1] = qq[0, 0]
    calculation.qq_so = jnp.asarray(qq)
    with pytest.raises(NotImplementedError, match="diagonal in spin"):
        calculation._setup_hubbard(False)


@lru_cache(maxsize=1)
def _converged():
    from defuqumat.scf import run_scf

    calculation = _calculation("us", "atomic")
    result = run_scf(calculation.system, calculation.pseudos, calculation=calculation,
                     conv_thr=1e-11, mixing_beta=0.3, max_iterations=300)
    assert result.converged
    return calculation, result


@pytest.mark.unit
def test_the_augmented_chunked_route_holds_the_hubbard_energy():
    """The frozen energy of both routes is the SCF total, ``E_U`` included.

    An augmented spiral's chunked ``dE/dq`` (the CPU default) goes through
    ``_split_energy_and_gradient``, which had no Hubbard term before P184: its
    total was the SCF's minus ``E_U`` (0.102 Ry here) and its gradient lacked
    ``dE_U/dq``. Measured: both totals to 1.5e-14 Ry, the two gradients to
    6e-17.
    """
    from defuqumat.forces.spiral import compute_spiral_gradient

    calculation, result = _converged()
    assert abs(result.energy_terms["hubbard"]) > 1e-2
    whole = compute_spiral_gradient(calculation, result, k_batch=None)
    chunked = compute_spiral_gradient(calculation, result, k_batch=1)
    assert whole.total_energy == pytest.approx(result.total_energy, abs=1e-10)
    assert chunked.total_energy == pytest.approx(result.total_energy, abs=1e-10)
    np.testing.assert_allclose(chunked.gradient, whole.gradient, rtol=0, atol=1e-12)
