"""A pytest plugin that applies one P204 mutant, chosen by P204_MUTANT, before any test runs.

  raised  the start S^(1/2) chi of P171 to P203 (the deleted raised_vectors)
  plain   the start S^0 chi (chi itself)
  no-s    atomic_orbitals built with S = 1 (phi_L orthonormal in the plain product, no S applied)

Run: PYTHONPATH=<worktree>:<this folder> P204_MUTANT=<name> py1.sh -m pytest -p p204_mutant ...
"""
import os

import jax.numpy as jnp

import defuqumat.kpm.overlap as overlap
import defuqumat.projwfc.projections as projections

MUTANT = os.environ["P204_MUTANT"]


def _raised(wrapped, vectors, k_batch=None):
    if not isinstance(wrapped, overlap.SymmetrizedHamiltonian):
        return vectors
    eye = jnp.eye(wrapped.shifted.shape[-1], dtype=wrapped.dtype)
    up = jnp.linalg.inv(eye[None] + wrapped.shifted) - eye[None]
    return overlap._half_inverse_block(wrapped.basis, up, jnp.asarray(vectors).astype(wrapped.dtype),
                                       wrapped.mask, k_batch=k_batch)


def _plain(wrapped, vectors, k_batch=None):
    return vectors


_build = projections.build_atomic_projectors


def _no_s(*args, **kwargs):
    args = list(args)
    args[6] = lambda phi, ik: phi
    return _build(*args, **kwargs)


if MUTANT == "raised":
    overlap.half_inverse_vectors = _raised
elif MUTANT == "plain":
    overlap.half_inverse_vectors = _plain
elif MUTANT == "no-s":
    projections.build_atomic_projectors = _no_s
else:
    raise ValueError(MUTANT)
print(f"[p204_mutant] applied {MUTANT!r}", flush=True)
