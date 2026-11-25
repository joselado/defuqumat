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
