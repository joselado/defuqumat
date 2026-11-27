"""The symmetrised Hamiltonian ``S^(-1/2) H S^(-1/2)`` of an ultrasoft or PAW run.

With an augmented dataset the states solve ``H x = e S x``, with
``S = 1 + B Q B^dagger`` at each k-point: ``B`` the ``(npw, nkb)`` projector
table and ``Q`` the ``qq`` matrix (``PW/src/s_psi.f90``). The kernel polynomial
method wants a Hermitian operator in the plain inner product whose spectrum is
the generalised one, and

    H^ = S^(-1/2) H S^(-1/2)

is that: it is similar to ``S^-1 H``, so it has the same eigenvalues, and its
eigenvectors are ``S^(1/2) x``. Then the doubling trick, the Lanczos interval,
the guard ``|mu_n| <= mu_0`` and the random-phase trace of
:mod:`defuqumat.kpm.moments` hold as they are.

**``S^(-1/2)`` is the identity plus a term in the span of ``B``.** With a thin
QR factorisation ``B = U R`` (``U`` orthonormal columns), ``S`` acts on the span
of ``U`` as ``M = 1 + R Q R^dagger``, Hermitian and positive definite because
``S`` is (``M = U^dagger S U``), and as the identity off it. So

    S^p = 1 + U [M^p - 1] U^dagger

for any power ``p``, with every small matrix ``nkb x nkb``. The QR form is the
well-conditioned one: the form through ``G = B^dagger B``,
``G^(-1/2) [(1 + G^(1/2) Q G^(1/2))^(-1/2) - 1] G^(-1/2)``, is the same matrix but
loses ``cond(G)`` in precision, and dropping the small eigenvalues of ``G`` is
not exact (a fable review measured ``S^(-1/2) S^(-1/2) S v - v`` at 1e-7 for
``cond(G) = 4e10`` with a cut at 1e-10, against 1.6e-15 for the QR form at
``cond(G) = 4e14``). A rank-deficient ``B`` is no problem: ``U`` is orthonormal
whatever ``R`` is.

**The fold (P174).** Write ``H = A + B D B^dagger``, with ``A = K + V_loc``
Hermitian and ``D`` the channel's ``deeq``, and ``W = M^(-1/2) - 1``. Since
``S^(-1/2) U = U M^(-1/2)``, the nonlocal term of ``H^`` is
``U D' U^dagger`` with ``D' = M^(-1/2) R D R^dagger M^(-1/2)``, and the local
term needs ``U^dagger A psi``, which is ``(A U)^dagger psi``. With
``c = U^dagger psi`` and ``a = (A U)^dagger psi``, exactly

    H^ psi = A psi + (A U)(W c) + U [F c + W a],    F = D' + W G W,  G = U^dagger A U.

That is four products of size ``npwx x nkb`` and one FFT pair per vector,
against six products and one FFT pair for the unfolded
``S^(-1/2) H S^(-1/2)``, whose two ``U^dagger psi`` products also take a
conjugated copy of ``U`` each. It is exact for ``H = A + B D B^dagger``, so it
is built only when the Hamiltonian has no other term (no DFT+U, no
``lelfield``) and stores the whole sphere (no ``gamma_only``); the unfolded
form, :meth:`SymmetrizedHamiltonian.apply_unfolded`, takes every other case.

**A spinor (P205).** On the ``2 npwx`` vector of a noncollinear run that is
not a spin spiral, ``S = 1 + sum |beta_i, a> qq_so[a, b, i, j] <beta_j, b|``
(``s_psi_nc``), the two components on one sphere and one table ``B``. The
table of the spinor is ``diag(B, B)``, whose thin QR is ``diag(U, U) diag(R, R)``
with the collinear ``B = U R``, so

    S^p = 1 + U2 [M^p - 1] U2^dagger,   U2 = diag(U, U),
    M   = 1 + R2 Q R2^dagger,           R2 = diag(R, R),  Q[(a,i),(b,j)] = qq_so[a,b,i,j],

one QR per k-point and a small matrix of side ``2 nkb``, spin outer and channel
inner. ``M`` is built from the spinor's own ``qq`` (``qq_so``), never from
``projectors.qq``: a fully relativistic dataset dresses ``qq`` with ``fcoef``
and spin-orbit coupling puts it in the off-diagonal spin blocks, which is what
tells the two ``j`` of a shell apart in the metric (on fcc platinum the moments
without them miss ``eigh(H, S)`` by 1e-2 of ``mu_0``). Without spin-orbit
coupling ``M = diag(M_s, M_s)``. The spinor form is always unfolded (the fold's
``A U2`` has four spin blocks on a magnetic run, one more table, not built). A
spin spiral, whose components sit on two spheres, is refused by
:func:`symmetrized`.

**Cost and memory.** ``U`` is stored for every k-point, ``nk npwx nkb`` complex
numbers, one stored projector table, even when the calculation keeps a lazy set
(rebuilding it inside the recursion would cost a QR per application). It
depends on the projectors and ``qq`` alone, so the two channels of an
``nspin = 2`` run share one ``U`` and one ``M^(-1/2) - 1``. **The fold is a
deviation in memory**: one more ``(nk, npwx, nkb)`` table per channel, ``A U``,
and ``F`` (``nk nkb^2``), so ``(1 + nspin) nk npwx nkb`` complex numbers in all;
``fold=False`` gives the unfolded form and its single table back. Building
``A U`` costs ``nkb`` FFT pairs per k-point and channel, about one random
vector's worth of the recursion's transforms when ``N`` is near ``2 nkb``.
A spinor holds the same ``U`` and ``M^(-1/2) - 1`` of side ``2 nkb``:
``nk (npwx nkb + 4 nkb^2)`` complex numbers (1.3 MB for platinum at 30 Ry,
``npwx = 286``, ``nkb = 26``, 8 k-points), and its unfolded apply adds to
``H``'s own two ``S^(-1/2)``, each two products of size ``npwx x nkb`` per
component.
"""

from __future__ import annotations

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.batching import map_k
from defuqumat.hamiltonian.operator import conjugated_contraction

#: Whether :func:`symmetrized` folds ``S^(-1/2)`` into the projector products
#: when the Hamiltonian allows it (``fold=None``).
FOLD_DEFAULT = True


def _overlap_factors(table, qq, exponent: float, smallest: bool = False):
    """``(U, R, M^p - 1)`` of ``B = table = U R``, ``M = 1 + R Q R^dagger``.

    ``smallest`` appends the smallest eigenvalue of ``M``, for :func:`require_a_metric`.
    """
    basis, upper = jnp.linalg.qr(table, mode="reduced")
    inside = jnp.eye(upper.shape[0], dtype=upper.dtype) + upper @ qq.astype(upper.dtype) @ jnp.conj(upper).T
    inside = 0.5 * (inside + jnp.conj(inside).T)
    values, vectors = jnp.linalg.eigh(inside)
    shifted = (vectors * (values ** exponent - 1.0)[None, :]) @ jnp.conj(vectors).T
    if smallest:
        return basis, upper, shifted, values[0]
    return basis, upper, shifted


def overlap_power(table, qq, exponent: float):
    """``(U, M^p - 1)`` with ``S^p = 1 + U (M^p - 1) U^dagger`` for one k-point's ``B = table``."""
    basis, _, shifted = _overlap_factors(table, qq, exponent)
    return basis, shifted


def _require_collinear(hamiltonian):
    """Refuse a spinor in the collinear setup, at trace time: its ``projectors.qq`` is not its metric."""
    if hasattr(hamiltonian, "_as_state"):
        raise TypeError(
            "the collinear overlap powers read projectors.qq on an npwx vector; a spinor's "
            "S is qq_so on the 2 npwx vector: use spinor_overlap_powers or symmetrized")


def _masked_table(hamiltonian, ik):
    return jnp.where(hamiltonian.mask[ik][:, None], hamiltonian.projectors.at_k(ik), 0.0)


@functools.partial(jax.jit, static_argnames=("exponent", "k_batch"))
def overlap_powers(hamiltonian, exponent: float = -0.5, k_batch=None):
    """``(U, M^p - 1)`` at every k-point: ``(nk, npwx, nkb)`` and ``(nk, nkb, nkb)``.

    Collinear only: a spinor's metric is its ``qq_so`` on the ``2 npwx`` vector
    (:func:`spinor_overlap_powers`).
    """
    _require_collinear(hamiltonian)
    qq = hamiltonian.projectors.qq

    def one_k(ik):
        return overlap_power(_masked_table(hamiltonian, ik), qq, exponent)

    return map_k(one_k, jnp.arange(hamiltonian.mask.shape[0]), batch=k_batch)


@functools.partial(jax.jit, static_argnames=("k_batch",))
def _overlap_setup(hamiltonian, k_batch=None):
    """``(U, R, M^(-1/2) - 1, smallest eigenvalue of M)`` at every k-point."""
    _require_collinear(hamiltonian)
    qq = hamiltonian.projectors.qq

    def one_k(ik):
        return _overlap_factors(_masked_table(hamiltonian, ik), qq, -0.5, smallest=True)

    return map_k(one_k, jnp.arange(hamiltonian.mask.shape[0]), batch=k_batch)


def spinor_q(qq_so, dtype):
    """``Q[(a, i), (b, j)] = qq_so[a, b, i, j]``, ``(2 nkb, 2 nkb)``: spin outer, channel inner.

    The layout of :meth:`~defuqumat.hamiltonian.noncollinear.SpinorHamiltonian.apply_s`,
    ``becq[a, i] = sum_{b, j} qq_so[a, b, i, j] becp[b, j]``, with ``becp`` of
    the two components laid out one after the other.
    """
    nkb = qq_so.shape[-1]
    return qq_so.astype(dtype).transpose(0, 2, 1, 3).reshape(2 * nkb, 2 * nkb)


def _spinor_overlap_factors(table, qq_so, exponent: float):
    """``(U, R, M^p - 1, smallest eigenvalue of M)`` for the spinor table ``diag(B, B)``.

    ``B = table = U R`` is one component's ``(npwx, nkb)`` table, shared by the
    two components, and ``M = 1 + R2 Q R2^dagger`` with ``R2 = diag(R, R)`` and
    ``Q`` from :func:`spinor_q`, ``(2 nkb, 2 nkb)``.
    """
    basis, upper = jnp.linalg.qr(table, mode="reduced")
    zero = jnp.zeros_like(upper)
    doubled = jnp.concatenate([jnp.concatenate([upper, zero], axis=1),
                               jnp.concatenate([zero, upper], axis=1)], axis=0)  # R2
    inside = (jnp.eye(doubled.shape[0], dtype=doubled.dtype)
              + doubled @ spinor_q(qq_so, doubled.dtype) @ jnp.conj(doubled).T)
    inside = 0.5 * (inside + jnp.conj(inside).T)
    values, vectors = jnp.linalg.eigh(inside)
    shifted = (vectors * (values ** exponent - 1.0)[None, :]) @ jnp.conj(vectors).T
    return basis, upper, shifted, values[0]


@functools.partial(jax.jit, static_argnames=("exponent", "k_batch"))
def _spinor_powers(hamiltonian, exponent: float = -0.5, k_batch=None):
    """``(U, M^p - 1, smallest eigenvalue of M)`` of a spinor at every k-point."""
    qq_so = hamiltonian.qq

    def one_k(ik):
        basis, _, shifted, smallest = _spinor_overlap_factors(
            _masked_table(hamiltonian, ik), qq_so, exponent)
        return basis, shifted, smallest

    return map_k(one_k, jnp.arange(hamiltonian.mask.shape[0]), batch=k_batch)


def spinor_overlap_powers(hamiltonian, exponent: float = -0.5, k_batch=None):
    """``(U, M^p - 1)`` of a spinor at every k-point: ``(nk, npwx, nkb)`` and ``(nk, 2 nkb, 2 nkb)``.

    ``S^p = 1 + U2 (M^p - 1) U2^dagger`` with ``U2 = diag(U, U)``. ``M`` is built
    from the spinor's own ``qq`` (``qq_so``), never from ``projectors.qq``, the
    undressed scalar matrix, which is not the metric of a fully relativistic
    dataset. A spin spiral and an ``S`` that is not positive definite are
    refused, as in :func:`symmetrized`.
    """
    if getattr(hamiltonian, "spiral", False):
        raise NotImplementedError(SPIRAL_OVERLAP_REFUSED)
    basis, shifted, smallest = _spinor_powers(hamiltonian, exponent, k_batch=k_batch)
    require_a_metric(smallest, "qq_so")
    return basis, shifted


@functools.partial(jax.jit, static_argnames=("k_batch",))
def _spinor_overlap_setup(hamiltonian, k_batch=None):
    """``(U, M^(-1/2) - 1, smallest eigenvalue of M)`` of a spinor at every k-point."""
    qq_so = hamiltonian.qq

    def one_k(ik):
        basis, _, shifted, smallest = _spinor_overlap_factors(
            _masked_table(hamiltonian, ik), qq_so, -0.5)
        return basis, shifted, smallest

    return map_k(one_k, jnp.arange(hamiltonian.mask.shape[0]), batch=k_batch)


def require_a_metric(smallest, matrix: str) -> None:
    """Refuse an overlap ``S`` that is not positive definite, naming the k-point and ``M``.

    ``M = U^dagger S U``, so ``S`` is positive definite exactly when every
    ``M`` is. Without this check ``M^(-1/2)`` is NaN and the first message is the
    guard's "the interval misses part of the spectrum", which names the wrong
    cause. Host-side, after the setup, on the ``(nk,)`` smallest eigenvalues.
    """
    try:
        values = np.asarray(smallest)
    except jax.errors.TracerArrayConversionError:  # inside a trace: nothing to read
        return
    bad = np.flatnonzero(~(values > 0.0))
    if bad.size:
        ik = int(bad[0])
        raise ValueError(
            f"the overlap S of this run is not positive definite at k-point {ik} "
            f"(smallest eigenvalue of M = U^dagger S U: {values[ik]:.3e}): the "
            f"augmentation matrix {matrix} is not a metric, so S^(-1/2) does not exist")


@functools.partial(jax.jit, static_argnames=("k_batch",))
def _fold(hamiltonian, basis, upper, shifted, k_batch=None):
    """``(A U, D' + W G W)`` at every k-point for one channel, the fold of the module docstring."""
    coefficients = hamiltonian.coefficients.astype(hamiltonian.dtype)

    def one_k(args):
        ik, u, r, w = args
        mask = hamiltonian.mask[ik]
        u = jnp.where(mask[:, None], u, 0.0)
        applied = hamiltonian.kinetic[ik][:, None] * u + hamiltonian._local(u.T, ik).T
        applied = jnp.where(mask[:, None], applied, 0.0)  # (npwx, nkb): A U
        gram = jnp.conj(u).T @ applied  # U^dagger A U
        gram = 0.5 * (gram + jnp.conj(gram).T)
        half = jnp.eye(w.shape[0], dtype=w.dtype) + w  # M^(-1/2)
        inner = r @ coefficients @ jnp.conj(r).T  # R D R^dagger
        folded = half @ inner @ half + w @ gram @ w
        return applied, 0.5 * (folded + jnp.conj(folded).T)

    nk = hamiltonian.mask.shape[0]
    return map_k(one_k, (jnp.arange(nk), basis, upper, shifted), batch=k_batch)


def apply_power(basis, shifted, psi, mask):
    """``S^p psi = psi + U (M^p - 1) U^dagger psi`` for ``psi`` of shape ``(..., npwx)``."""
    coefficients = jnp.einsum("gk,...g->...k", jnp.conj(basis), psi)
    out = psi + jnp.einsum("gk,...k->...g", basis, coefficients @ shifted.T)
    return jnp.where(mask, out, 0.0)


def apply_spinor_power(basis, shifted, psi, mask):
    """``S^p psi = psi + U2 (M^p - 1) U2^dagger psi`` for spinors ``psi`` of shape ``(..., 2 npwx)``.

    ``U2 = diag(U, U)``: each component is projected on the one ``U``, the two
    ``nkb`` coefficient blocks are laid out spin outer, as :func:`spinor_q`
    lays out ``Q``, and ``mask`` is one component's ``(npwx,)`` mask.
    """
    npwx, nkb = basis.shape
    lead = psi.shape[:-1]
    components = jnp.where(mask, psi.reshape(lead + (2, npwx)), 0.0)
    coefficients = conjugated_contraction(basis, components, "gk,...ag->...ak")
    coefficients = coefficients.reshape(lead + (2 * nkb,)) @ shifted.T
    out = components + jnp.einsum("gk,...ak->...ag", basis,
                                  coefficients.reshape(lead + (2, nkb)))
    return jnp.where(mask, out, 0.0).reshape(psi.shape)


class SymmetrizedHamiltonian(eqx.Module):
    """``S^(-1/2) H S^(-1/2)`` of a collinear augmented Hamiltonian, as a Hamiltonian.

    It offers what the KPM engine reads from a Hamiltonian: :meth:`apply`,
    ``mask``, ``dtype``, ``has_overlap`` (``False``: the generalised problem is
    folded in) and ``gamma_only``. ``table`` and ``folded`` are the fold of the
    module docstring, or ``None`` for the unfolded form.
    """

    hamiltonian: object
    basis: jnp.ndarray  # (nk, npwx, nkb): U of B = U R
    shifted: jnp.ndarray  # (nk, nkb, nkb): M^(-1/2) - 1
    table: jnp.ndarray | None = None  # (nk, npwx, nkb): A U, this channel's
    folded: jnp.ndarray | None = None  # (nk, nkb, nkb): D' + W G W, this channel's

    @property
    def mask(self):
        return self.hamiltonian.mask

    @property
    def dtype(self):
        return self.hamiltonian.dtype

    @property
    def has_overlap(self) -> bool:
        return False

    @property
    def gamma_only(self) -> bool:
        return self.hamiltonian.gamma_only

    @property
    def kinetic(self):
        return self.hamiltonian.kinetic

    @property
    def is_folded(self) -> bool:
        return self.table is not None

    def half_inverse(self, psi, ik):
        """``S^(-1/2) psi`` at k-point ``ik``, for ``psi`` of shape ``(..., npwx)``."""
        return apply_power(self.basis[ik], self.shifted[ik], psi, self.mask[ik])

    def apply_unfolded(self, psi, ik):
        """``S^(-1/2) H S^(-1/2) psi``, ``S^(-1/2)`` on each side of ``H``'s own apply."""
        return self.half_inverse(self.hamiltonian.apply(self.half_inverse(psi, ik), ik), ik)

    def apply(self, psi, ik):
        """``S^(-1/2) H S^(-1/2) psi``, folded when :attr:`table` is set."""
        if self.table is None:
            return self.apply_unfolded(psi, ik)
        hamiltonian = self.hamiltonian
        mask = hamiltonian.mask[ik]
        psi = jnp.where(mask, psi, 0.0)
        basis, table, shifted = self.basis[ik], self.table[ik], self.shifted[ik]
        c = conjugated_contraction(basis, psi, "gk,...g->...k")  # U^dagger psi
        a = conjugated_contraction(table, psi, "gk,...g->...k")  # (A U)^dagger psi
        out = hamiltonian.kinetic[ik] * psi + hamiltonian._local(psi, ik)
        out = out + jnp.einsum("gk,...k->...g", table, c @ shifted.T)
        out = out + jnp.einsum("gk,...k->...g", basis, c @ self.folded[ik].T + a @ shifted.T)
        return jnp.where(mask, out, 0.0)


@functools.partial(jax.jit, static_argnames=("k_batch",))
def _half_inverse_block(basis, shifted, vectors, mask, k_batch=None):
    """``S^(-1/2) v`` at every k-point from the stored ``U`` and ``W = M^(-1/2) - 1``."""

    def one_k(args):
        u, w, v, m = args
        return apply_power(u, w, v, m[None, :])

    return map_k(one_k, (basis, shifted, vectors, mask), batch=k_batch)


class SymmetrizedSpinorHamiltonian(SymmetrizedHamiltonian):
    """``S^(-1/2) H S^(-1/2)`` of a two-component spinor on an ultrasoft or PAW dataset.

    ``S = 1 + U2 (M - 1) U2^dagger`` with ``U2 = diag(U, U)``, ``U`` the collinear
    one (one QR per k-point, shared by the two components, which sit on one
    sphere), and ``M = 1 + R2 Q R2^dagger`` of side ``2 nkb`` with ``Q`` the
    spinor's ``qq_so`` in :func:`spinor_q`'s layout; spin-orbit coupling puts it
    in the off-diagonal spin blocks of ``Q``. ``basis`` is ``(nk, npwx, nkb)``
    and ``shifted`` ``(nk, 2 nkb, 2 nkb)``. Always unfolded: ``table`` and
    ``folded`` are ``None``.

    It reads as a spinor to the KPM engine: ``_as_state``, ``state_mask``,
    ``state_kinetic``, ``ndim`` and ``npol`` are the wrapped operator's, so
    :func:`~defuqumat.kpm.moments.live_mask` draws on ``2 npwx`` live components,
    while ``mask`` stays one component's ``(nk, npwx)``, as on
    :class:`~defuqumat.hamiltonian.noncollinear.SpinorHamiltonian`.
    """

    def _as_state(self, array):
        return self.hamiltonian._as_state(array)

    @property
    def state_mask(self):
        return self.hamiltonian.state_mask

    @property
    def state_kinetic(self):
        return self.hamiltonian.state_kinetic

    @property
    def ndim(self) -> int:
        return self.hamiltonian.ndim

    @property
    def npol(self) -> int:
        return self.hamiltonian.npol

    @property
    def npwx(self) -> int:
        return self.hamiltonian.npwx

    @property
    def is_folded(self) -> bool:
        return False

    def half_inverse(self, psi, ik):
        """``S^(-1/2) psi`` at k-point ``ik``, for spinors of shape ``(..., 2 npwx)``."""
        return apply_spinor_power(self.basis[ik], self.shifted[ik], psi, self.mask[ik])

    def apply(self, psi, ik):
        """``S^(-1/2) H S^(-1/2) psi``, ``S^(-1/2)`` on each side of ``H``'s own apply."""
        return self.apply_unfolded(psi, ik)


@functools.partial(jax.jit, static_argnames=("k_batch",))
def _half_inverse_spinor_block(basis, shifted, vectors, mask, k_batch=None):
    """``S^(-1/2) v`` of spinors at every k-point from the stored ``U`` and ``M^(-1/2) - 1``."""

    def one_k(args):
        u, w, v, m = args
        return apply_spinor_power(u, w, v, m)

    return map_k(one_k, (basis, shifted, vectors, mask), batch=k_batch)


def half_inverse_vectors(wrapped, vectors, k_batch=None):
    """``(nk, r, ndim)``: ``S^(-1/2) v`` at every k-point, the start vectors of ``H^`` for given ``v``.

    The atomic orbitals of :func:`~defuqumat.projwfc.projections.atomic_orbitals`
    are ``chi = S phi`` (QE's ``wfcU``), and a projection of a generalised
    eigenvector ``x`` is ``<chi|x> = <phi|S|x>``. The eigenvector of ``H^`` is
    ``x^ = S^(1/2) x``, so ``<chi|x> = <S^(-1/2) chi|x^>``: the projected density of
    states of ``(H, S)`` on ``chi`` is the one of ``H^`` on ``S^(-1/2) chi =
    S^(1/2) phi``, and its ``mu_0`` is ``<chi|S^-1|chi> = <phi|S|phi>``, one for a
    Loewdin orbital. ``U`` and ``M^(-1/2) - 1`` are the wrapped operator's own, so
    no second QR is taken and no inverse is formed. A Hamiltonian that is not
    wrapped (``S = 1``) passes ``vectors`` through unchanged. A spinor's
    ``S^(-1/2)`` is the one of ``qq_so`` on the ``2 npwx`` vector
    (:class:`SymmetrizedSpinorHamiltonian`, P205), with the same rule.

    P171 to P203 started from ``S^(1/2) chi = S^(3/2) phi`` here, which is
    ``<chi|S|x>``, a projection with one ``S`` too many: 6 to 10 per cent low on
    an ultrasoft or PAW dataset (P204).
    """
    if not isinstance(wrapped, SymmetrizedHamiltonian):
        return vectors
    block = (_half_inverse_spinor_block if isinstance(wrapped, SymmetrizedSpinorHamiltonian)
             else _half_inverse_block)
    return block(wrapped.basis, wrapped.shifted, jnp.asarray(vectors).astype(wrapped.dtype),
                 wrapped.mask, k_batch=k_batch)


def _foldable(hamiltonian) -> bool:
    """Whether ``H = K + V_loc + B D B^dagger`` and nothing else, on the whole sphere."""
    return (getattr(hamiltonian, "hubbard", None) is None
            and getattr(hamiltonian, "berry", None) is None
            and not hamiltonian.gamma_only)


SPIRAL_OVERLAP_REFUSED = (
    "the KPM overlap of a spin spiral is not implemented: its two spinor components have "
    "their projector tables on two spheres, k + q/2 and k - q/2, and S^(-1/2) is built "
    "here from one table per k-point")


def symmetrized(hamiltonians, k_batch=None, fold=None) -> tuple:
    """Each augmented Hamiltonian wrapped as ``S^(-1/2) H S^(-1/2)``.

    A collinear one becomes a :class:`SymmetrizedHamiltonian`: ``U`` and
    ``M^(-1/2) - 1`` are built once and shared by the channels that hold the
    same projectors and the same sphere (the two of an ``nspin = 2`` run), since
    ``S`` does not depend on spin. ``fold`` (``None`` reads
    :data:`FOLD_DEFAULT`) builds the folded apply where the Hamiltonian allows it.
    A two-component spinor becomes a :class:`SymmetrizedSpinorHamiltonian`, its
    ``M`` from ``qq_so`` and always unfolded; a spin spiral is refused, since
    its components sit on two spheres. An ``S`` that is not positive definite
    is refused by name (:func:`require_a_metric`).
    """
    fold = FOLD_DEFAULT if fold is None else bool(fold)
    out = []
    shared = None  # (hamiltonian, U, R, M^(-1/2) - 1) of the first augmented channel
    for hamiltonian in hamiltonians:
        if not hamiltonian.has_overlap:
            out.append(hamiltonian)
            continue
        if hasattr(hamiltonian, "_as_state"):
            if getattr(hamiltonian, "spiral", False):
                raise NotImplementedError(SPIRAL_OVERLAP_REFUSED)
            basis, shifted, smallest = _spinor_overlap_setup(hamiltonian, k_batch=k_batch)
            require_a_metric(smallest, "qq_so")
            out.append(SymmetrizedSpinorHamiltonian(hamiltonian, basis, shifted))
            continue
        if (shared is not None and hamiltonian.projectors is shared[0].projectors
                and hamiltonian.mask is shared[0].mask):
            basis, upper, shifted = shared[1:]
        else:
            basis, upper, shifted, smallest = _overlap_setup(hamiltonian, k_batch=k_batch)
            require_a_metric(smallest, "qq")
            if shared is None:
                shared = (hamiltonian, basis, upper, shifted)
        if fold and _foldable(hamiltonian):
            table, folded = _fold(hamiltonian, basis, upper, shifted, k_batch=k_batch)
            out.append(SymmetrizedHamiltonian(hamiltonian, basis, shifted, table, folded))
        else:
            out.append(SymmetrizedHamiltonian(hamiltonian, basis, shifted))
    return tuple(out)
