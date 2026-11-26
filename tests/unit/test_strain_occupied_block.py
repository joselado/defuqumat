"""The occupied block of ``S'`` at ``nspin = 2``, without an SCF (I10).

:func:`~defuqumat.response.strain.occupied_block` is the one term the triplet O2
check found missing: the minority channel's empty bands, padded into the
solver's block, entered ``ort`` through ``S'`` and put 10.7 % into the minority
``drho`` under the xz shear. The identities of ``test_strain_spin.py`` cannot
see it, since their mask is all true, and the O2 check is slow. These two tests
fire it in a few seconds: the function on a synthetic mask, and its call in
:func:`~defuqumat.response.strain.overlap_derivatives` on a real ultrasoft
calculation with a stub solver whose second channel is deficient.
"""

import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation
from defuqumat.system import build_system

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"


def _deficient_mask(nk, nocc, counts):
    bands = np.arange(nocc)
    return np.broadcast_to((bands[None, :] < np.asarray(counts)[:, None])[:, None, :],
                           (len(counts), nk, nocc))


def test_the_occupied_block_zeroes_the_padded_bands_and_nothing_else():
    from defuqumat.response.strain import occupied_block

    rng = np.random.default_rng(0)
    overlap = rng.standard_normal((2, 3, 4, 4)) + 1j * rng.standard_normal((2, 3, 4, 4))
    mask = _deficient_mask(3, 4, (4, 2))
    out = np.asarray(occupied_block(overlap, mask))
    np.testing.assert_array_equal(out[0], overlap[0])
    np.testing.assert_array_equal(out[1, :, :2, :2], overlap[1, :, :2, :2])
    assert not np.any(out[1, :, 2:, :]) and not np.any(out[1, :, :, 2:])
    full = np.ones_like(mask)
    np.testing.assert_array_equal(np.asarray(occupied_block(overlap, full)), overlap)


def test_the_overlap_derivatives_mask_the_deficient_channel():
    """``overlap_derivatives`` hands ``ort`` the masked block, on every strain."""
    from defuqumat.response.strain import overlap_derivatives

    parsed = read_pw_input(CASES / "si-us-nosym.in")
    parsed.namelists["system"].update(
        {"nspin": 2, "tot_magnetization": 2.0, "starting_magnetization": {(1,): 0.5}})
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    nk, npwx = calculation.projectors.vkb.shape[:2]
    nocc, counts = 5, (5, 3)
    rng = np.random.default_rng(1)
    psi = (rng.standard_normal((2, nk, nocc, npwx))
           + 1j * rng.standard_normal((2, nk, nocc, npwx)))
    # Device arrays, as the solver holds them: ``overlap_matrix`` indexes the
    # states with a traced k index.
    solver = types.SimpleNamespace(
        psi=jnp.asarray(psi), projector_mask=jnp.asarray(_deficient_mask(nk, nocc, counts)))
    derivatives = overlap_derivatives(calculation, solver)
    for a in range(3):
        for b in range(a, 3):
            block = np.asarray(derivatives[a, b])
            assert not np.any(block[1, :, 3:, :]) and not np.any(block[1, :, :, 3:])
            assert np.abs(block[1, :, :3, :3]).max() > 0
            assert np.abs(block[0, :, 3:, 3:]).max() > 0
