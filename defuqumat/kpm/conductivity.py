"""The optical conductivity by a two-index Chebyshev expansion, with no bands computed.

The Kubo-Greenwood formula for the absorptive part of the conductivity,

    sigma'_ab(w) = (pi / (Omega w)) sum_k w_k int dE [f(E) - f(E + w)]
                   Tr[v_b delta(E - H) v_a delta(E + w - H)],

has no band index in it: the transition from ``E`` to ``E + w`` is weighted by
the velocity matrix elements between whatever states sit there. **The order of
``a`` and ``b`` is the band sum's**: the trace is ``sum <c|v_b|o><o|v_a|c>`` over
occupied ``o`` at ``E`` and empty ``c`` at ``E + w``, which is ``z_ab = <o|v_a|c>
<c|v_b|o>`` of :mod:`defuqumat.response.conductivity`, so the Hermitian tensor
here is the absorptive part of that one and an absorptive Hall part has its
sign. With ``a`` and ``b`` the other way round the diagonal is the same and the
antisymmetric part changes sign. Expanding both
deltas in Chebyshev polynomials of ``H' = (H - centre) / half``,

    delta(E - H) = sum_n g_n (2 - delta_n0) T_n(x) T_n(H') / (pi half sqrt(1 - x^2)),

turns the trace into the two-index moments

    mu^ab_nm = Tr[v_a T_n(H') v_b T_m(H')] = <T_n(H') v_a r | v_b T_m(H') r>,

averaged over random vectors ``r`` (or summed over the unit vectors of the
basis for the exact trace). For one ``r`` they are the matrix of inner products
between two families of vectors: the Chebyshev vectors started from ``v_a r``,
one recursion per direction, and the velocity applied to the Chebyshev vectors
of ``r`` itself. The cost per random vector and k-point is
``(1 + ndir) N`` applications of ``H``, ``ndir N`` of the velocity and a Gram
product of ``ndir^2 N^2 ndim`` flops, not ``N^2`` applications. Weisse et al.,
Rev. Mod. Phys. 78, 275 (2006), arXiv:cond-mat/0504627, section IV.A, is the
method; pyqula's ``kpmtk/kpm2d.py`` is where the two-index form was taken from.

**The velocity is the derivative of the Hamiltonian, not ``p``.** ``v_a = dH/dk_a``
at a frozen sphere, which carries ``[r, V_NL]`` and the Hubbard term, as in
:mod:`defuqumat.response.velocity`. Only three parts of ``H(k)`` move with ``k``:
``|k+G|^2``, the projectors and the Hubbard orbitals. Their tangents along each
direction are built once on the host by one ``jvp`` of
:meth:`~defuqumat.scf.driver.Calculation.at_kcart`
(:func:`velocity_tangents`), and inside the recursion ``v_a psi`` is the ``jvp``
of ``H psi`` in those parts alone (:func:`apply_velocity`). The local potential
is not an argument of that ``jvp``, so its FFTs have a zero tangent and the
primal ``H psi`` the ``jvp`` also returns is never used, which XLA removes. One
direction's tangent is one more projector table, ``npwx nkb`` complex
numbers per k-point, and the three are held at once for the k-points of one
chunk (below).

**Memory.** Per k-point in flight, ``(ndir + 2) N ndim`` complex numbers: the
``ndir`` left families, the right family and its image under one velocity; the
random vectors are taken one at a time by a ``lax.scan``. The moments are summed
over k inside the walk, so the result is ``ndir^2 N^2`` complex numbers however
many k-points there are, but each k-point in flight also holds its own block
of that size, two or three times over (the scan carry, the step's block, the
chunk's stacked output), so the chunk is capped by :data:`MOMENT_BUDGET`
(:func:`moment_chunk`). At ``N = 1000`` and ``ndim = 3000`` in double
precision that is 240 MB of families per k-point in flight with three
directions (and a transient copy of one family when it is assembled), and
144 MB of moments per block.

**A norm-conserving spin spiral** (P206) takes the velocity on its doubled
basis list, ``k + q/2`` for the up component and ``k - q/2`` for the down
(:func:`velocity_kcart`), both moved by the same ``dk``. Its tangents are then
``2 nk npwx nkb`` complex numbers per direction, twice a plain spinor's at the
same ``nk``. It runs under ``nosym`` only (a reduced spiral k-set is refused by
name), and with DFT+U it is refused as for every regime.

**The broadening of a transition is that of two deltas.** With the Lorentz
kernel each delta is close to a Lorentzian of half width
``1.19 lambda half sqrt(1 - x^2) / N`` (:data:`~defuqumat.kpm.kernels.LORENTZ_HWHM`),
and two Lorentzians convolve to one of the summed widths. The Jackson kernel
gives a Gaussian per delta, and two give a Gaussian ``sqrt(2)`` times as wide.
:attr:`KPMConductivity.transition_broadening` is that, at the Fermi level.

**It is not the band sum at that broadening, and the difference is physics.**
The Kubo-Greenwood integral occupies by energy, ``f(E) - f(E + w)``, after the
deltas are broadened, while the band sum
:func:`~defuqumat.response.conductivity.optical_conductivity` occupies by band
and then broadens the transition. So the tails of a broadened state that cross
the Fermi level are cut here and kept there, and the factor is ``1/w`` here and
``1/e_mn`` there. The two agree as the broadening goes to zero (``PLAN.md``
P169 measures by how much at finite broadening); what is checked to round-off
is the pair sum over the eigenpairs in this form.

**The velocity tables are walked over k** (P227, Phase 4 of
``plans/memory-management.md``). The primal of the moving parts is taken from
``at_kcart``, which stores them even when the calculation rebuilds its
projectors per k-point, so the velocity holds ``(1 + ndir)`` projector tables.
They are built for one chunk of the run's k dial at a time
(:func:`walked_moments`): one k-point on a CPU, the ``'fit'`` chunk or the whole
axis on a card. The whole route, every k-point of the whole grid at once, stays
as ``walk_k=False`` and is what a dial of the whole axis gives; on NbSe2's 144
points it is 4.88 GB of tables (``notes/memory-inventory.md``). Measured on
eight-atom silicon at 30 Ry, the step's cgroup peak is 465 and 459 MiB at 27
and 125 k-points walked, against 533 and 1709 MiB whole.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from defuqumat.batching import sum_k
from defuqumat.kpm.control import FILTER_DEGREE
from defuqumat.kpm.kernels import get_kernel
from defuqumat.kpm.moments import live_mask, random_phases, unit_vectors

#: Cartesian axes by name.
AXES = {"x": 0, "y": 1, "z": 2}


# -- the velocity --------------------------------------------------------------

def _moving(hamiltonian):
    """The parts of ``H(k)`` that carry ``k``: ``(kinetic, projectors, hubbard)``."""
    return hamiltonian.kinetic, hamiltonian.projectors, hamiltonian.hubbard


def _inexact(tree):
    return eqx.partition(tree, eqx.is_inexact_array)


def require_a_velocity(calculation, hamiltonians) -> None:
    """Refuse the regimes whose velocity the recursion does not carry."""
    from defuqumat.kpm.dos import carries_a_berry_field

    # read from the calculation: no fixed-density Hamiltonian carries ``h.berry``,
    # so the test on the Hamiltonians alone never fired (the Fable read of P206)
    from defuqumat.kpm.dos import FIELD_CONDUCTIVITY_REFUSED

    if carries_a_berry_field(calculation, hamiltonians):
        raise NotImplementedError(FIELD_CONDUCTIVITY_REFUSED)
    if calculation.is_hubbard:
        # The tangent of the Hubbard orbitals is built (``hubbard_terms`` at the
        # moved k), but no test has compared it with the band sum's.
        raise NotImplementedError(
            "the KPM conductivity with a Hubbard U is not checked: the Hubbard orbitals "
            "live at k+G and carry a velocity of their own, and nothing has compared "
            "that term with get_optical_conductivity's. Use get_optical_conductivity")


def velocity_kcart(calculation) -> jnp.ndarray:
    """The k-points the moving parts are at, 1/bohr, as the velocity operator reads them.

    A strained calculation keeps its own (``_kcart``). **A spin spiral's basis
    list is the doubled one** (P206), ``k + q/2`` for the up component then
    ``k - q/2`` for the down, ``2 nk`` rows (:func:`~defuqumat.system.spiral.spiral_kcart`),
    the rule of :class:`~defuqumat.response.velocity.VelocityOperator`; the
    tangent is broadcast over every row, so both spheres move by the same
    ``dk`` and ``q`` does not move.
    """
    kcart = getattr(calculation, "_kcart", None)
    if kcart is None and calculation.spiral:
        from defuqumat.system.spiral import spiral_kcart

        kcart = spiral_kcart(calculation.system.kpoints, calculation.system.spiral_q,
                             calculation.system.cell)
    if kcart is None:
        kcart = calculation.system.kpoints.cartesian(calculation.system.cell)
    kcart = jnp.asarray(kcart)
    if calculation.spiral and kcart.shape[0] != 2 * calculation.system.kpoints.nk:
        raise ValueError(
            "a spin spiral's velocity differentiates its doubled basis list, k + q/2 then "
            f"k - q/2: kcart must have 2 nk rows, got {kcart.shape[0]} for "
            f"nk = {calculation.system.kpoints.nk}")
    return kcart


def velocity_tangents(calculation, hamiltonians, directions, ns=None) -> tuple:
    """``(moving, tangents)``: the moving parts of each channel's ``H(k)`` and their tangents.

    ``directions`` is a sequence of cartesian 3-vectors (1/bohr). ``moving`` is a
    tuple over channels of ``(kinetic, projectors, hubbard)`` as
    :meth:`~defuqumat.scf.driver.Calculation.at_kcart` builds them, with the
    projector table stored even when the calculation keeps a lazy set (whose
    pytree a tangent of the stored one does not fit); ``tangents`` is a tuple
    over directions of tuples over channels of the inexact leaves of their
    tangent. Both go to :func:`apply_velocity`. ``ns`` is the converged Hubbard
    occupation matrix, whose orbitals move with ``k`` like the projectors do.
    """
    require_a_velocity(calculation, hamiltonians)
    return _table_parts(calculation, velocity_kcart(calculation), directions,
                        len(hamiltonians), hamiltonians[0].kinetic.dtype, ns)


def _table_parts(calculation, kcart, directions, nchannels: int, real, ns):
    """:func:`velocity_tangents` after its checks: the moving parts at ``kcart`` and their tangents."""
    ns = None if ns is None else jnp.asarray(ns)

    def parts(kc):
        moved = calculation.at_kcart(kc)
        hubbard = None if ns is None else moved.hubbard_terms(ns)[2]
        return tuple((moved.kinetic.astype(real), moved.projectors,
                      None if hubbard is None else hubbard[channel])
                     for channel in range(nchannels))

    moving = parts(kcart)

    def inexact_parts(kc):
        return tuple(_inexact(m)[0] for m in parts(kc))

    tangents = []
    for direction in directions:
        step = jnp.broadcast_to(jnp.asarray(direction, dtype=kcart.dtype), kcart.shape)
        _, tangent = jax.jvp(inexact_parts, (kcart,), (step,))
        tangents.append(tangent)
    return moving, tuple(tangents)


def chunk_tables(owner, calculation, sub, rows, hamiltonians, directions, ns=None):
    """:func:`velocity_tangents` of the chunk ``sub = calculation.at_rows(rows)``, compiled.

    Built eagerly, the tables of one k-point cost about 90 ms of dispatch on
    eight-atom silicon at 12 Ry on this workstation's CPU, 2.4 s over 27 chunks
    against 1.1 s for the whole grid at once, which made the walk 1.18 times the
    whole route. Here the build is one ``jax.jit`` whose arguments are the
    chunk's k-indexed attributes (:func:`~defuqumat.forces.chunked.row_leaves`'
    set, :func:`~defuqumat.forces.chunked.leaves_of`, put on ``owner`` by
    :func:`~defuqumat.forces.chunked.with_rows`), the
    chunk's k-points and the directions, so every chunk of one shape runs the
    same executable. It is cached on ``owner``, the calculation the caller
    passed, keyed on its identity (as :mod:`defuqumat.response.chunked` keys
    its passes), so a second conductivity on the same calculation compiles
    nothing. ``owner`` and ``calculation`` (the whole grid it was moved to)
    share every k-independent attribute, which is all ``owner`` contributes.

    Under ``jit`` the k-points are traced, so the radial transforms run on every
    ``|k + G|`` rather than once per distinct value
    (:func:`~defuqumat.pseudo.formfactors.on_distinct`), which the eager route's
    primal does; the two agree to the last bits of the radial sum.

    A spin spiral is taken here, where :func:`~defuqumat.forces.chunked.row_leaves`
    refuses one unless asked: its chunk carries the basis rows ``rows`` and
    ``nk + rows`` (``at_rows``), and this walk is measured on that layout
    (``test_kpm_spiral.py``, the conductivity walked to the whole route).
    """
    from defuqumat.forces.chunked import leaves_of, with_rows

    real = hamiltonians[0].kinetic.dtype
    key = (len(hamiltonians), jnp.dtype(real).name, len(directions), ns is None)
    cached = owner.__dict__.get("_kpm_chunk_tables")
    if cached is None or cached[0] is not owner:
        cached = (owner, {})
        owner._kpm_chunk_tables = cached
    build = cached[1].get(key)
    if build is None:
        nchannels = len(hamiltonians)

        def tables(rowset, kcart, directions, ns):
            here = with_rows(owner, rowset)
            return _table_parts(here, kcart, tuple(directions), nchannels, real, ns)

        build = cached[1][key] = jax.jit(tables)
    # the chunk's k-indexed attributes, with the host-side ``npw`` dropped so
    # that a chunk's own sphere sizes do not compile the build per chunk; from
    # ``sub``, so ``at_rows`` runs once a chunk (``row_leaves`` would run it again)
    rowset = leaves_of(sub)
    kcart = velocity_kcart(calculation)[jnp.asarray(calculation.basis_rows(np.asarray(rows)))]
    return build(rowset, kcart, jnp.asarray(directions),
                 None if ns is None else jnp.asarray(ns))


def apply_velocity(hamiltonian, moving, tangent, psi, ik):
    """``v psi = dH/dk psi`` at k-point ``ik``, for ``psi`` of shape ``(..., ndim)``.

    The ``jvp`` of ``H psi`` in the moving parts alone, with ``moving`` and
    ``tangent`` one channel's entries of :func:`velocity_tangents`.
    """
    primal, static = _inexact(moving)
    psi = jnp.where(live_mask(hamiltonian)[ik], psi, 0.0)

    def applied(leaves):
        kinetic, projectors, hubbard = eqx.combine(leaves, static)
        moved = eqx.tree_at(lambda h: (h.kinetic, h.projectors), hamiltonian,
                            (kinetic, projectors))
        if hubbard is not None:
            moved = eqx.tree_at(lambda h: h.hubbard, moved, hubbard)
        return moved.apply(psi, ik)

    return jax.jvp(applied, (primal,), (tangent,))[1]


# -- the moments ---------------------------------------------------------------

def _family(apply, start, n_moments: int):
    """``(N, ...)``: the Chebyshev vectors ``T_n(H') start`` for ``n < N``."""
    first = apply(start)

    def step(carry, _):
        previous, current = carry
        following = 2.0 * apply(current) - previous
        return (current, following), following

    _, rest = lax.scan(step, (start, first), None, length=n_moments - 2)
    return jnp.concatenate([start[None], first[None], rest], axis=0)


#: The bytes the ``(chunk, ndir, ndir, N, N)`` moment blocks of one k-chunk may
#: take, counted three times (the scan carry, the step's block and the chunk's
#: stacked output before its sum), in :func:`moment_chunk`.
MOMENT_BUDGET = 2 ** 30


def moment_chunk(k_batch, nk: int, ndir: int, n_moments: int, itemsize: int):
    """The k-chunk of :func:`conductivity_moments`: the run's, capped by the moment blocks.

    The run's dial is sized for the SCF's wedge and has no ``N^2`` term, and
    ``None`` (the whole axis, which a card's memory mode chooses whenever the
    wedge fits) followed the calculation to the whole grid: every k-point of an
    8x8x8 mesh in one ``vmap`` is about 60 GB of blocks for silicon at
    ``N = 636`` (audit 2026-11-15, ``opt-memory`` F1). On a CPU the dial is one
    k-point and this changes nothing.
    """
    block = 3 * ndir * ndir * n_moments * n_moments * int(itemsize)
    cap = max(1, MOMENT_BUDGET // max(block, 1))
    chunk = nk if k_batch is None else int(k_batch)
    chunk = min(chunk, cap)
    return None if chunk >= nk else chunk


def _moment_sums(hamiltonian, moving, tangents, centre, half, key, weights, rows,
                 n_moments: int, n_random: int, kind: str, k_batch):
    """``(mu, norms, dos, norm0)``: the k-weighted sums of :func:`conductivity_moments`, unnormalised.

    ``rows`` is the index each k-point's random vectors are folded from, the
    k-point's own index on the whole grid; ``None`` is ``0 .. nk - 1``. A walk
    over k-chunks (:func:`walked_moments`) passes the chunk's global rows, so
    every k-point draws the vectors it draws on the whole route, and sums the
    four pieces over chunks before ``norms / norm0`` is taken once.
    """
    mask = live_mask(hamiltonian)
    dtype = hamiltonian.dtype
    ndir = len(tangents)

    def one_k(args):
        ik, row, weight = args
        live = mask[ik]
        count = jnp.sum(live).astype(weight.dtype)

        def apply(v):
            out = (hamiltonian.apply(v, ik) - centre * v) / half
            return jnp.where(live, out, 0.0)

        def velocity(a, v):
            return apply_velocity(hamiltonian, moving, tangents[a], v, ik)

        if kind == "stochastic":
            starts = random_phases(jax.random.fold_in(key, row), live, n_random, dtype)
            scale = weight * count
        else:
            starts = unit_vectors(live, dtype)
            scale = weight

        def one_vector(carry, r):
            mu, norms, dos = carry
            right = _family(apply, r, n_moments)  # (N, ndim): T_m r
            lefts = [_family(apply, velocity(a, r), n_moments) for a in range(ndir)]
            columns = []
            for b in range(ndir):
                image = velocity(b, right)  # v_b T_m r
                columns.append(jnp.stack([jnp.conj(left) @ image.T for left in lefts]))
            block = jnp.stack(columns, axis=1)  # (a, b, n, m)
            norms = norms + jnp.real(jnp.sum(jnp.conj(right) * right, axis=-1))
            dos = dos + jnp.real(right @ jnp.conj(r))
            return (mu + block, norms, dos), None

        real = jnp.zeros((), dtype).real.dtype
        zero = (jnp.zeros((ndir, ndir, n_moments, n_moments), dtype),
                jnp.zeros((n_moments,), real), jnp.zeros((n_moments,), real))
        (mu, norms, dos), _ = lax.scan(one_vector, zero, starts)
        if kind == "stochastic":
            mu, norms, dos = mu / n_random, norms / n_random, dos / n_random
        norm0 = jnp.real(jnp.sum(jnp.conj(starts) * starts)) / (
            n_random if kind == "stochastic" else 1)
        return scale * mu, weight * norms, scale * dos, weight * norm0

    indices = jnp.arange(mask.shape[0])
    rows = indices if rows is None else rows
    return sum_k(one_k, (indices, rows, weights), batch=k_batch)


@functools.partial(jax.jit, static_argnames=("n_moments", "n_random", "kind", "k_batch"))
def conductivity_moments(hamiltonian, moving, tangents, centre, half, key, weights,
                         n_moments: int, n_random: int, kind: str = "stochastic",
                         k_batch=None):
    """The k-weighted two-index moments of one channel, and their guard.

    ``moving`` and ``tangents`` are this channel's entries of
    :func:`velocity_tangents`. Returns ``(mu, norms, dos)``: ``mu`` is ``(ndir, ndir, N, N)`` complex,
    ``sum_k weights_k Tr[v_a T_n(H') v_b T_m(H')]`` estimated by the start
    vectors; ``norms`` is ``(N,)``, ``sum_k weights_k sum_r <T_n r|T_n r>``
    over ``sum_k weights_k sum_r <r|r>``, which a spectrum inside the interval
    keeps at or below one; ``dos`` is ``(N,)``, the trace moments
    ``sum_k weights_k Tr T_n(H')`` of the same start vectors.

    ``kind`` is ``"stochastic"`` (``n_random`` random phases per k-point,
    each sample scaled by the number of live components so that it estimates
    the trace) or ``"exact"`` (every unit vector of the live sphere). A
    module-level ``jit`` closing over nothing, so a second call on another
    potential compiles nothing; the key is folded with the k index.
    """
    mu, norms, dos, norm0 = _moment_sums(hamiltonian, moving, tangents, centre, half, key,
                                         weights, None, n_moments, n_random, kind, k_batch)
    return mu, norms / norm0, dos


@functools.partial(jax.jit, static_argnames=("n_moments", "n_random", "kind", "k_batch"))
def conductivity_sums(hamiltonian, moving, tangents, centre, half, key, weights, rows,
                      n_moments: int, n_random: int, kind: str = "stochastic", k_batch=None):
    """:func:`_moment_sums` of one k-chunk, compiled once per chunk shape.

    The walk's step: ``hamiltonian``, ``moving`` and ``tangents`` are the
    chunk's (:meth:`~defuqumat.scf.driver.Calculation.restricted_hamiltonians`,
    :func:`velocity_tangents` on :meth:`~defuqumat.scf.driver.Calculation.at_rows`),
    ``weights`` the chunk's with the padded rows at zero, and ``rows`` its
    global indices. A module-level ``jit``: every chunk of one shape reuses the
    executable.
    """
    return _moment_sums(hamiltonian, moving, tangents, centre, half, key, weights, rows,
                        n_moments, n_random, kind, k_batch)


# -- the control variate -------------------------------------------------------

#: Degree of the low-pass filter for the conductivity's variate: the DOS's, 16
#: (:data:`~defuqumat.kpm.control.FILTER_DEGREE`). The conduction states of the
#: window need Ritz values well inside a delta width, which degree 8 misses by
#: 0.0035 Ry (median) on si16; the error of ``sigma_xx`` falls from 0.037 to 0.012
#: at R = 1 for 1.6 times the time.
FILTER_DEGREE_SIGMA = FILTER_DEGREE

@functools.partial(jax.jit, static_argnames=("n_moments", "n_random"))
def variate_block(hamiltonian, moving, tangents, ik, key, theta, vectors, centre, half,
                  n_moments: int, n_random: int, row=None):
    """``((ndir, ndir, N, N), (N,))``: the control variate's corrections at one k-point.

    The first is the two-index moments'; the second is P170's correction of the
    trace moments ``<r|T_n r>`` of the same random vectors, kept on the result
    as :attr:`KPMConductivity.dos_moments`.

    With the Ritz pairs ``(theta_j, y_j)`` of :func:`~defuqumat.kpm.control.ritz_pairs`,
    ``P = sum_j |y_j><y_j|`` and ``V^a_jl = <y_j|v_a|y_l>``, the model sample of a
    random vector ``r`` is ``n_live <r|v_a P T_n(H_P) P v_b P T_m(H_P) P|r>``,
    ``n_live sum_jl <r|v_a|y_j> T_n(theta_j) V^b_jl T_m(theta_l) c_l`` with
    ``c = <y|r>``, and its expectation is ``sum_jl V^a_lj T_n(theta_j) V^b_jl
    T_m(theta_l)`` exactly, since ``E[n_live <r|A|y_j> <y_l|r>] = <y_l|A|y_j>`` for
    random phases on the live sphere. The correction is the expectation minus
    the mean of the model samples over the same random vectors
    :func:`conductivity_moments` draws at ``ik``, so it is unbiased whatever the
    pairs are. Not weighted by ``w_k``.

    **The left leg is ``<r|v_a|y_j>``, not ``<r|P v_a|y_j>``.** The true sample is
    ``sum <r|v_a|o><o|v_b|c><c|r>`` over the states at ``E`` and ``E + w``; when
    ``P`` holds them all, the model with ``v_a r`` itself equals it and the
    difference has no noise left, while the model with ``P v_a P`` misses the
    part of ``r`` outside ``P`` that ``v_a`` carries onto the valence states, and
    that part is most of the noise: on si16 that form gained 1.3x at every filter
    degree, with the window's Ritz values exact to 1e-8 Ry at degree 24
    (``PLAN.md`` P169). It costs one velocity application per vector and
    direction.
    """
    live = live_mask(hamiltonian)[ik]
    dtype = hamiltonian.dtype
    ndir = len(tangents)
    vectors = jnp.where(live, vectors, 0.0)
    elements = [jnp.conj(vectors) @ apply_velocity(hamiltonian, moving, tangents[a],
                                                    vectors, ik).T for a in range(ndir)]
    x = jnp.clip((theta - centre) / half, -1.0, 1.0)
    n = jnp.arange(n_moments, dtype=x.dtype)
    cheb = jnp.cos(n[:, None] * jnp.arccos(x)[None, :]).astype(dtype)  # (N, M)
    # the whole grid's index of this k-point (``row``, from a walk over chunks),
    # so the vectors are those :func:`conductivity_moments` draws there
    starts = random_phases(jax.random.fold_in(key, ik if row is None else row), live,
                           n_random, dtype)
    c = jnp.conj(vectors) @ starts.T  # (M, R): <y_j|r>
    # <r|v_a|y_j> = conj(<y_j|v_a r>), with v_a r itself rather than P v_a P r
    legs = [jnp.conj(jnp.conj(vectors) @ apply_velocity(hamiltonian, moving, tangents[a],
                                                        starts, ik).T) for a in range(ndir)]
    count = jnp.sum(live).astype(x.dtype)
    blocks = []
    for a in range(ndir):
        entries = []
        for b in range(ndir):
            exact = cheb @ (elements[a].T * elements[b]) @ cheb.T
            left = cheb[:, :, None] * legs[a][None]  # (N, M, R): T_n(theta_j) <r|v_a|y_j>
            right = jnp.einsum("mp,pr,lp->mlr", cheb, c, elements[b])
            model = count * jnp.einsum("nlr,mlr->nm", left, right) / n_random
            entries.append(exact - model)
        blocks.append(jnp.stack(entries))
    # P170's variate of the trace moments <r|T_n r> of the same vectors, for the level
    norms = jnp.sum(jnp.abs(vectors) ** 2, axis=1).astype(cheb.dtype)
    weight = jnp.mean(jnp.abs(c) ** 2, axis=1).astype(cheb.dtype)  # (M,)
    trace = jnp.real(cheb @ norms - count * (cheb @ weight))
    return jnp.stack(blocks), trace


def variate_corrections(calculation, hamiltonians, moving, tangents, weights, centre, half,
                        n_moments, n_random, seed, cut, degree):
    """``((nspin, ndir, ndir, N, N), (nspin, N), ritz)``: the k-weighted corrections of every channel.

    The second is the correction of the trace moments, scaled as
    :func:`conductivity_moments` scales them (``w_k n_live``); ``ritz`` is the
    sorted Ritz values of every k-point and channel, for :func:`ritz_gap_level`.
    """
    out, traces, values = channel_variates(calculation, hamiltonians, moving, tangents,
                                           weights, centre, half, n_moments, n_random, seed,
                                           cut, degree)
    return np.stack(out), np.stack(traces), [v for channel in values for v in channel]


def channel_variates(calculation, hamiltonians, moving, tangents, weights, centre, half,
                     n_moments, n_random, seed, cut, degree, rows=None):
    """:func:`variate_corrections` per channel: ``(blocks, traces, ritz)``, each a list over channels.

    ``ritz[channel]`` is the list of that channel's sorted Ritz values, one entry
    per k-point of nonzero weight in order. ``rows`` is the whole grid's index of
    each k-point of ``calculation`` (a chunk's, from
    :meth:`~defuqumat.scf.driver.Calculation.at_rows`), which the random vectors
    are folded from; ``None`` is ``0 .. nk - 1``. A walk over chunks sums the
    blocks and the traces over chunks and joins the Ritz lists channel by
    channel, which is the order the whole route gives.
    """
    from defuqumat.kpm.control import ritz_pairs
    from defuqumat.projwfc.projections import atomic_orbitals

    orbitals = jnp.swapaxes(atomic_orbitals(calculation), 1, 2)  # (nk, natw, ndim)
    top = centre + half
    cut_centre, cut_half = 0.5 * (top + cut), 0.5 * (top - cut)
    key = jax.random.PRNGKey(seed)
    weights = np.asarray(weights)
    rows = np.arange(orbitals.shape[0]) if rows is None else np.asarray(rows)
    out, traces, values = [], [], []
    for channel, hamiltonian in enumerate(hamiltonians):
        tangent = tuple(t[channel] for t in tangents)
        channel_key = jax.random.fold_in(key, channel)
        total, trace, ladder = 0.0, 0.0, []
        for ik in range(orbitals.shape[0]):
            if weights[ik] == 0.0:
                continue
            theta, vectors = ritz_pairs(hamiltonian, ik, orbitals[ik], cut_centre, cut_half,
                                        degree)
            ladder.append(np.sort(np.asarray(theta)))
            block, moments = variate_block(
                hamiltonian, moving[channel], tangent, ik, channel_key, theta, vectors,
                centre, half, n_moments, n_random, row=jnp.asarray(rows[ik]))
            total = total + weights[ik] * np.asarray(block)
            trace = trace + weights[ik] * np.asarray(moments)
        out.append(total)
        traces.append(trace)
        values.append(ladder)
    return out, traces, values


# -- from the moments to a spectrum -------------------------------------------

def delta_table(factors, centre: float, half: float, energies):
    """``(N, nE)``: ``g_n (2 - delta_n0) T_n(x) / (pi half sqrt(1 - x^2))`` on ``energies``.

    Contracted with the moments of an operator ``A`` over ``n`` it gives
    ``Tr[A delta(E - H)]`` per Ry, and zero outside the interval.
    """
    factors = jnp.asarray(factors)
    x = (jnp.asarray(energies) - centre) / half
    inside = jnp.abs(x) < 1.0
    xc = jnp.where(inside, x, 0.0)
    theta = jnp.arccos(xc)
    n = jnp.arange(factors.shape[0], dtype=theta.dtype)
    weights = jnp.where(n > 0, 2.0, 1.0) * factors
    table = weights[:, None] * jnp.cos(n[:, None] * theta[None, :])
    table = table / (math.pi * half * jnp.sqrt(1.0 - xc**2))[None, :]
    return jnp.where(inside[None, :], table, 0.0)


def fermi_function(energies, fermi_energy: float, temperature: float):
    """Occupation at ``energies``: a step (one half at the level) at zero temperature."""
    energies = jnp.asarray(energies)
    if temperature <= 0.0:
        return jnp.where(energies < fermi_energy, 1.0,
                         jnp.where(energies > fermi_energy, 0.0, 0.5))
    return 0.5 * (1.0 - jnp.tanh(0.5 * (energies - fermi_energy) / temperature))


def kubo_greenwood(moments, factors, centre: float, half: float, volume: float,
                   fermi_energy: float, temperature: float, emin: float, delta_e: float,
                   n_frequencies: int):
    """``(nw, ndir, ndir)`` complex: ``sigma'_ab(w_j)`` at ``w_j = j delta_e``.

    The energy grid is uniform from ``emin`` in steps of ``delta_e``, so
    ``E_i + w_j`` is on it. ``Gamma_ab(E, E') = Tr[v_a delta(E - H) v_b
    delta(E' - H)]`` is ``A^T mu A`` with ``A`` the :func:`delta_table`, and
    ``sigma'_ab`` is built from ``Gamma_ba`` (the band sum's order, see the module
    docstring); the
    ``w = 0`` entry is the limit ``(pi / Omega) int dE (-f'(E)) Gamma(E, E)``,
    the Kubo-Greenwood DC conductivity, which is zero for an insulator. In
    Hartree atomic units when the energies are in Ry and the velocity in
    Ry bohr, the same homogeneity as the band sum
    (:mod:`defuqumat.response.conductivity`).
    """
    top = fermi_energy + 12.0 * max(temperature, 0.0)
    n_low = int(math.floor((top - emin) / delta_e)) + 2
    energies = emin + delta_e * jnp.arange(n_low + n_frequencies)
    table = delta_table(factors, centre, half, energies)
    gamma = jnp.einsum("ni,abnm,mj->abij", table[:, :n_low], jnp.asarray(moments), table)
    occupation = fermi_function(energies, fermi_energy, temperature)
    rows = jnp.arange(n_low)
    shifts = jnp.arange(1, n_frequencies)
    columns = rows[:, None] + shifts[None, :]  # (nlow, nw - 1): E_i + w_j
    weight = occupation[rows][:, None] - occupation[columns]
    sigma = delta_e * jnp.einsum("ij,abij->jba", weight, gamma[:, :, rows[:, None], columns])
    w = delta_e * np.arange(1, n_frequencies)
    sigma = math.pi / volume * sigma / jnp.asarray(w)[:, None, None]
    # w -> 0: [f(E) - f(E + w)] / w -> -f'(E)
    if temperature > 0.0:
        slope = occupation * (1.0 - occupation) / temperature
        dc = delta_e * jnp.einsum("i,abi->ba", slope[:n_low],
                                  gamma[:, :, rows, rows])
    else:
        x = (fermi_energy - centre) / half
        if abs(x) >= 1.0:
            dc = jnp.zeros(gamma.shape[:2], gamma.dtype)
        else:
            at_level = delta_table(factors, centre, half, jnp.asarray([fermi_energy]))[:, 0]
            dc = jnp.einsum("n,abnm,m->ba", at_level, jnp.asarray(moments), at_level)
    dc = math.pi / volume * dc
    return jnp.concatenate([dc[None], sigma], axis=0)


def channel_levels(fermi_energy, nspin: int) -> np.ndarray:
    """``(nspin,)``: one Fermi level per channel from a number or a pair."""
    levels = np.asarray(fermi_energy, dtype=float).reshape(-1)
    if levels.size not in (1, nspin):
        raise ValueError(f"fermi_energy must be one level or one per spin channel ({nspin}), "
                         f"got {levels.size}")
    return np.broadcast_to(levels, (nspin,)).copy()


def channel_sum(moments, factors, centre, half, volume, levels, temperature, emin, delta_e,
                n_frequencies):
    """:func:`kubo_greenwood` of ``(nspin, ...)`` moments, each channel at its own level."""
    if np.all(levels == levels[0]):
        return np.asarray(kubo_greenwood(np.asarray(moments).sum(axis=0), factors, centre, half,
                                         volume, float(levels[0]), temperature, emin, delta_e,
                                         n_frequencies))
    return sum(np.asarray(kubo_greenwood(np.asarray(m), factors, centre, half, volume,
                                         float(level), temperature, emin, delta_e,
                                         n_frequencies))
               for m, level in zip(moments, levels))


def ritz_gap_level(ritz, nelec: float, nspin: int, noncolin: bool):
    """Mid-gap between the highest occupied and the lowest empty Ritz value, or ``None``.

    The Ritz values of the filtered orbitals are the band energies to about 1e-6 Ry
    in the valence band and 1e-4 Ry just above it (filter degree 16), so when the
    band holding the last electron stays below the next one at every k-point the
    gap is read off them. ``ritz`` is :func:`variate_corrections`' list, channel
    first and then k-point. At ``nspin = 2`` with one level for both channels the
    two channels' values at each k-point are one ladder of singly occupied states;
    a constrained moment, with a level per channel, does not come here. ``None``
    for an odd filling, too few pairs, or no gap.
    """
    if not ritz or nspin not in (1, 2):
        return None
    if nspin == 1:
        per_state = 1.0 if noncolin else 2.0
        ladders = [np.sort(np.asarray(v, dtype=float)) for v in ritz]
    else:
        if len(ritz) % 2:
            return None
        nk = len(ritz) // 2
        per_state = 1.0
        ladders = [np.sort(np.concatenate([np.asarray(ritz[ik], dtype=float),
                                           np.asarray(ritz[nk + ik], dtype=float)]))
                   for ik in range(nk)]
    occupied = nelec / per_state
    if abs(occupied - round(occupied)) > 1e-8:
        return None
    occupied = int(round(occupied))
    if occupied < 1 or any(len(v) <= occupied for v in ladders):
        return None
    homo = max(float(v[occupied - 1]) for v in ladders)
    lumo = min(float(v[occupied]) for v in ladders)
    if lumo <= homo:
        return None
    return 0.5 * (homo + lumo)


# -- the result and the entry point -------------------------------------------

@dataclass(frozen=True)
class KPMConductivity:
    """The absorptive optical conductivity by the kernel polynomial method.

    Attributes:
        frequencies: ``(nw,)`` photon energies in Ry, ``j delta_e`` from zero.
        sigma: ``(nw, ndir, ndir)`` complex, Hartree atomic units: the
            absorptive (Hermitian) part of ``sigma_ab(w)``. Its diagonal is
            ``Re sigma_aa``; the antisymmetric imaginary part of an off-diagonal
            entry is the absorptive Hall part, with the sign of
            :func:`~defuqumat.response.conductivity.optical_conductivity`'s.
            Entry ``0`` is the DC conductivity
            ``(pi / Omega) int dE (-f'(E)) Tr[v_b delta v_a delta]``.
        directions: the cartesian unit vectors of the rows, ``(ndir, 3)``.
        moments: ``(nspin, ndir, ndir, N, N)`` complex, summed over k with the
            k weights, so another kernel, Fermi level or temperature is
            :meth:`reconstructed` with no recursion.
        dos_moments: ``(nspin, N)``, ``sum_k w_k Tr T_n(H')`` from the same start
            vectors, with P170's correction when the variate is on.
        centre, half_width: the interval, Ry.
        kernel, n_moments: the kernel and the moment count.
        broadening: half width at half maximum of one delta at the Fermi level
            (the mean of a pair), Ry, with the ``N`` the run used; it is the
            ``broadening`` asked for where that level is the reference energy
            ``N`` was chosen at.
        transition_broadening: of a transition, two deltas convolved: ``2``
            times the above for the Lorentz kernel, ``sqrt(2)`` times for a
            Gaussian (Jackson), at the Fermi level, so it is
            :meth:`broadening_for` of the run's kernel.
        fermi_energy, temperature: of the occupations, Ry; a pair, one per
            channel, for a run with a constrained moment.
        volume: bohr^3.
        trace, n_random, seed: how the trace was taken.
    """

    frequencies: np.ndarray
    sigma: np.ndarray
    directions: np.ndarray
    moments: np.ndarray
    dos_moments: np.ndarray
    centre: float
    half_width: float
    kernel: str
    n_moments: int
    broadening: float
    transition_broadening: float
    fermi_energy: float | tuple
    temperature: float
    volume: float
    delta_e: float
    emin: float
    trace: str
    n_random: int
    seed: int

    @property
    def frequencies_ev(self) -> np.ndarray:
        from defuqumat.units import RY_TO_EV

        return np.asarray(self.frequencies) * RY_TO_EV

    @property
    def sigma_s_per_cm(self) -> np.ndarray:
        """``sigma`` in S/cm."""
        from defuqumat.units import AU_TO_S_PER_CM

        return np.asarray(self.sigma) * AU_TO_S_PER_CM

    @property
    def epsilon_imaginary(self) -> np.ndarray:
        """``Im eps_ab(w) = 4 pi sigma'_ab / w`` (Hartree units), ``nan`` at ``w = 0``."""
        w = 0.5 * np.asarray(self.frequencies)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = 4.0 * math.pi * np.asarray(self.sigma) / w[:, None, None]
        out[0] = np.nan
        return out

    def broadening_for(self, kernel: str) -> float:
        """The half width of a transition (Ry) with ``kernel`` at this ``N``, at the Fermi level.

        What :meth:`reconstructed` with that kernel gives, so a band sum can be
        handed the same width.
        """
        chosen = get_kernel(kernel)
        if chosen.width_at is None:
            return math.nan
        x = (float(np.mean(self.fermi_energy)) - self.centre) / self.half_width
        one = float(self.half_width * chosen.width_at(self.n_moments, x))
        return (2.0 if chosen.name == "lorentz" else math.sqrt(2.0)) * one

    def reconstructed(self, *, kernel: str | None = None, n_moments: int | None = None,
                      fermi_energy: float | None = None, temperature: float | None = None,
                      n_frequencies: int | None = None) -> np.ndarray:
        """``sigma`` again from the stored moments, with another kernel, ``N``, level or temperature."""
        kernel = self.kernel if kernel is None else kernel
        n = self.n_moments if n_moments is None else int(n_moments)
        factors = get_kernel(kernel).factors(n)
        moments = np.asarray(self.moments)[..., :n, :n]
        levels = channel_levels(self.fermi_energy if fermi_energy is None else fermi_energy,
                                moments.shape[0])
        temp = self.temperature if temperature is None else float(temperature)
        nw = len(self.frequencies) if n_frequencies is None else int(n_frequencies)
        return channel_sum(moments, factors, self.centre, self.half_width, self.volume, levels,
                           temp, self.emin, self.delta_e, nw)


def _directions(directions):
    out = []
    for d in directions:
        if isinstance(d, str):
            if d not in AXES:
                raise ValueError(f"a direction is 'x', 'y', 'z' or a 3-vector, not {d!r}")
            vector = np.zeros(3)
            vector[AXES[d]] = 1.0
        else:
            vector = np.asarray(d, dtype=float)
            if vector.shape != (3,) or not np.linalg.norm(vector) > 0:
                raise ValueError(f"a direction must be a non-zero 3-vector, got {d!r}")
            vector = vector / np.linalg.norm(vector)
        out.append(vector)
    return np.stack(out)


# -- the walk over k -----------------------------------------------------------

def balanced_chunk(nk: int, chunk: int):
    """``chunk``, lowered to the size that walks ``nk`` k-points in as many calls with the least padding.

    :func:`~defuqumat.batching.k_chunks` pads the last chunk with repeats whose
    recursions run and are discarded: seven of eight k-points a call is two calls
    and 14 recursions for 8, four is two calls and 8. The answer is
    ``ceil(nk / ceil(nk / chunk))``, the rule :func:`~defuqumat.sizing.choose_k_batch`
    applies; ``None`` when one chunk holds every k-point.
    """
    chunk = max(1, int(chunk))
    if chunk >= nk:
        return None
    calls = -(-nk // chunk)
    return -(-nk // calls)


def table_chunk(calculation, batch, walk_k: bool = True, *, ndir: int = 3,
                n_moments: int = 2, variate: bool = False, available=None):
    """The k-chunk the velocity tables are built for, or ``None`` for the whole route.

    ``None`` -- ``walk_k=False``, or a calculation carrying a moved k-list
    (``_kcart``, a strained cell, which
    :meth:`~defuqumat.scf.driver.Calculation.at_rows` drops) -- is the whole
    route, one table of the whole grid and its tangents, which stays the
    reference. Otherwise the chunk depends on the platform:

    * **On a CPU, the run's own k dial** (``batch``, resolved), one k-point in
      both modes, so the walk is QE's ``k_loop``.
    * **On a card, the card's memory**, not the k dial. The whole route when
      its estimate (:func:`~defuqumat.memory.kpm_conductivity_estimate`, at the
      recursion's own chunk ``moment_chunk(batch, nk)``) fits
      :data:`~defuqumat.sizing.SPEED_HEADROOM` of what the allocator has left;
      otherwise the largest walked chunk whose estimate fits, one k-point when
      none does. The k dial is the SCF's answer to the SCF's working set: it is
      one k-point on a card whenever the band block had to be split
      (:func:`~defuqumat.scf.driver.resolve_k_batch_for`), and a walk at one
      k-point launches one recursion program per k-point, measured 1.37 times
      the whole route on an RTX A2000 (si8 at 30 Ry, 27 k-points, N = 64)
      where the whole tables took 360 MiB of a 10 GiB pool. ``available``
      replaces the device query, for a test.

    A chunk is balanced (:func:`balanced_chunk`), so a padded tail costs at
    most one recursion fewer than a chunk.
    """
    from defuqumat import batching

    nk = calculation.system.kpoints.nk
    if not walk_k or getattr(calculation, "_kcart", None) is not None:
        return None
    if batching._backend() == "cpu" and available is None:
        return None if batch is None else balanced_chunk(nk, batch)
    from defuqumat.memory import kpm_conductivity_estimate
    from defuqumat.sizing import SPEED_HEADROOM

    if available is None:
        stats = jax.local_devices()[0].memory_stats()
        if not stats:
            return None if batch is None else balanced_chunk(nk, batch)
        available = int(stats["bytes_limit"]) - int(stats["bytes_in_use"])
    budget = SPEED_HEADROOM * available

    def size(chunk):
        return kpm_conductivity_estimate(calculation, ndir=ndir, n_moments=n_moments,
                                         chunk=chunk, variate=variate, batch=batch)[0]

    if size(None) <= budget:
        return None
    low, high = 1, max(1, nk - 1)
    if size(1) > budget:
        return 1
    while low < high:  # the walked estimate grows with the chunk
        middle = (low + high + 1) // 2
        if size(middle) <= budget:
            low = middle
        else:
            high = middle - 1
    return balanced_chunk(nk, low)


def _add(total, part):
    return part if total is None else jax.tree_util.tree_map(jnp.add, total, part)


def walked_moments(calculation, hamiltonians, vectors, ns, centre, half, seed, n_moments,
                   n_random, trace, chunk, variate=None, owner=None):
    """The moments of every channel, the k axis walked ``chunk`` k-points at a time.

    Returns ``(mu, norms, dos, corrections)``: ``mu`` a list over channels of
    ``(ndir, ndir, N, N)``, ``norms`` and ``dos`` of ``(N,)``, the values
    :func:`conductivity_moments` gives on the whole grid; ``corrections`` is
    ``None``, or with ``variate = (cut, degree)`` the triple
    :func:`variate_corrections` gives.

    **Why the walk is linear.** Every piece is a weighted sum over k of a
    per-k trace on the whole grid (the conductivity moves a wedge to the
    whole grid before it gets here, :func:`~defuqumat.kpm.traces.whole_grid_calculation`),
    so a sum over chunks is the whole sum reordered, and only ``norms /
    norm0`` is not, which is why the chunks return the raw sums
    (:func:`conductivity_sums`) and the ratio is taken once at the end.

    **What a chunk holds.** Per chunk, :meth:`~defuqumat.scf.driver.Calculation.at_rows`
    slices the k-indexed arrays, :meth:`~defuqumat.scf.driver.Calculation.restricted_hamiltonians`
    puts them on the whole set's Hamiltonians (``deeq`` shared), and
    :func:`chunk_tables` builds the moving projectors and one tangent per
    direction for those k-points only, one compiled build cached on ``owner``
    (the caller's calculation; ``calculation`` itself by default): ``(1 + ndir) chunk npwx nkb`` complex
    numbers (twice ``chunk`` rows on a spin spiral) where the whole route held
    ``(1 + ndir) nk npwx nkb``. The variate's atomic orbitals are the chunk's
    too. The chunk is dropped before the next is built.

    **Why a loop of** :func:`~defuqumat.batching.k_chunks` **and not a** ``sum_k``
    **around everything.** The table build needs the chunk's rows on the host:
    which plane waves are in each sphere is a host decision, and ``at_rows``
    selects by numpy index. So the chunks are walked in Python, as
    :mod:`defuqumat.response.chunked` walks its Sternheimer chunks, each padded
    to one shape (the padded rows at zero weight), and inside a chunk the
    k-points are summed by ``sum_k`` at :func:`moment_chunk`'s cap, so the
    jitted step compiles once. The random vectors are folded from the global
    row, so each k-point draws what it draws on the whole route.
    """
    from defuqumat.batching import k_chunks

    owner = calculation if owner is None else owner
    require_a_velocity(calculation, hamiltonians)
    nk = calculation.system.kpoints.nk
    all_weights = np.asarray(calculation.system.kpoints.weights)
    key = jax.random.PRNGKey(seed)
    nspin = len(hamiltonians)
    ndir = len(vectors)
    itemsize = jnp.dtype(hamiltonians[0].dtype).itemsize
    sums = [None] * nspin
    blocks, traces = [None] * nspin, [None] * nspin
    ladders = [[] for _ in range(nspin)]
    for rows, live in k_chunks(nk, chunk):
        sub = calculation.at_rows(rows)
        local = sub.restricted_hamiltonians(hamiltonians)
        moving, tangents = chunk_tables(owner, calculation, sub, rows, local, vectors, ns=ns)
        weights = all_weights[rows].copy()
        weights[live:] = 0.0
        inner = moment_chunk(len(rows), len(rows), ndir, n_moments, itemsize)
        for channel, hamiltonian in enumerate(local):
            part = conductivity_sums(
                hamiltonian, moving[channel], tuple(t[channel] for t in tangents), centre,
                half, jax.random.fold_in(key, channel), jnp.asarray(weights),
                jnp.asarray(rows), n_moments, n_random, kind=trace, k_batch=inner)
            sums[channel] = _add(sums[channel], part)
        if variate is not None:
            cut, degree = variate
            out, moments, values = channel_variates(
                sub, local, moving, tangents, weights, centre, half, n_moments, n_random,
                seed, cut, degree, rows=rows)
            for channel in range(nspin):
                if values[channel]:  # a chunk of zero weights adds nothing
                    blocks[channel] = (out[channel] if blocks[channel] is None
                                       else blocks[channel] + out[channel])
                    traces[channel] = (moments[channel] if traces[channel] is None
                                       else traces[channel] + moments[channel])
                ladders[channel].extend(values[channel])
        del sub, local, moving, tangents
    mu = [np.asarray(s[0]) for s in sums]
    norms = [np.asarray(s[1]) / np.asarray(s[3]) for s in sums]
    dos = [np.asarray(s[2]) for s in sums]
    corrections = None
    if variate is not None:
        corrections = (np.stack(blocks), np.stack(traces),
                       [v for channel in ladders for v in channel])
    return mu, norms, dos, corrections


def run_kpm_conductivity(system, pseudos, density, *, fermi_energy: float | None = None,
                         directions=("x", "y", "z"), window: float = 1.5,
                         broadening: float = 0.02, n_moments: int | None = None,
                         kernel: str = "jackson", trace: str = "stochastic",
                         n_random: int = 4, seed: int = 0, temperature: float = 0.0,
                         delta_e: float | None = None, control_variate: bool | str = "auto",
                         filter_degree: int | None = None, filter_cut: float | None = None,
                         lanczos_steps: int | None = None,
                         edge_margin: float | None = None, k_batch="default", ns=None,
                         tau=None, becsum: tuple = (), field=None, field_scale=None,
                         calculation=None,
                         reference_energy: float | None = None, walk_k: bool = True,
                         memory_check: str | None = None) -> KPMConductivity:
    """``sigma'_ab(w)`` of a converged density by two-index Chebyshev moments.

    Args:
        system, pseudos, density: the converged run.
        fermi_energy: Ry, where the occupation steps (smeared by
            ``temperature``): the SCF's level for a metal, any energy in the
            gap for an insulator. A pair, one level per spin channel, for a
            run with a constrained moment, where a single number raises. If
            not given, ``reference_energy`` must be, and the level is put
            mid-gap from the variate's Ritz values (:func:`ritz_gap_level`);
            that raises with the variate off or with no gap in the Ritz
            values, since the count of a few random vectors does not place a
            level. A level at the top of the valence band would cut the
            broadened top states in half.
        reference_energy: Ry, where ``broadening`` holds and where the filter
            cut is measured from when ``fermi_energy`` is not given, as for
            :func:`~defuqumat.kpm.dos.run_kpm_dos`; an energy near the gap,
            such as the highest occupied level, which
            :meth:`~defuqumat.calculator.Calculator.get_kpm_conductivity`
            passes for fixed occupations. Ignored when ``fermi_energy`` is
            given, whose mean is then the reference.
        directions: the cartesian axes of the tensor, names or 3-vectors; each
            costs one more recursion and multiplies the Gram product.
        window: the largest photon energy, Ry.
        broadening: half width at half maximum of one delta at the reference
            energy, Ry; it sets the number of moments, and the result reports
            the width at the level it found with that number. A transition is
            broader (:attr:`KPMConductivity.transition_broadening`).
        n_moments: overrides ``broadening``.
        kernel: ``"jackson"`` (default, Gaussian deltas) or ``"lorentz"``
            (close to Lorentzian ones, the line shape of the band sum).
        trace: ``"stochastic"`` or ``"exact"`` (one recursion per plane wave,
            for small cells).
        n_random, seed: the random vectors per k-point.
        temperature: of the Fermi function, Ry; zero is a step.
        delta_e: the energy and frequency step, Ry; a fifth of the broadening
            at the Fermi level if not given.
        control_variate: subtract from each random sample the same trace in the
            span of the low-pass-filtered atomic orbitals and add back its exact
            value (:func:`variate_block`): unbiased, with the noise of the
            transitions inside that span removed. ``"auto"`` (default) uses it for
            random vectors when the datasets carry orbitals
            (:func:`~defuqumat.kpm.control.resolve_variate`); ``True`` raises with
            the exact trace.
        filter_degree, filter_cut: the low-pass filter, degree 16
            (:data:`FILTER_DEGREE_SIGMA`) and a cut at ``E_F + max(1, window + 0.4)``
            Ry when not given (the higher level of a pair, or
            ``reference_energy`` when no level is given).
        lanczos_steps, edge_margin: the interval (:func:`~defuqumat.kpm.bounds.spectral_interval`).
        ns, tau, becsum, field, field_scale: the rest of the converged state.
        calculation: the SCF's own.
        k_batch: the k dial, read only when no ``calculation`` is given; with
            one (the facade always passes the SCF's) the calculation's own dial
            is used. The velocity tables (the moving projectors and one tangent
            per direction) are built a chunk of that many k-points at a time
            (:func:`walked_moments`): one on a CPU, the ``'fit'`` chunk or the
            whole axis on a card. ``None`` is the whole grid at once.
        walk_k: ``False`` builds the tables of the whole grid at once whatever
            the dial says, the route before the walk, kept as its reference.
        memory_check: ``'warn'``, ``'off'`` or ``'refuse'``, the check of the
            step's working set before it starts (:mod:`defuqumat.memory`,
            :func:`~defuqumat.memory.kpm_conductivity_estimate`).
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_kpm_conductivity")
    from defuqumat.kpm.bounds import EDGE_MARGIN, LANCZOS_STEPS
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.dos import kpm_setup
    from defuqumat.kpm.kernels import moment_count
    from defuqumat.kpm.guard import SpectralIntervalError
    from defuqumat.kpm.traces import whole_grid_calculation
    from defuqumat.memory import check_step, kpm_conductivity_estimate
    from defuqumat.workflows.nscf import threaded_calculation

    if trace not in ("stochastic", "exact"):
        raise ValueError(f"trace must be 'stochastic' or 'exact', got {trace!r}")
    vectors = _directions(directions)
    calculation, system, _, k_batch = threaded_calculation(calculation, system, None, k_batch)
    if calculation is None:
        from defuqumat.scf.driver import Calculation

        calculation = Calculation(system, pseudos, k_batch=k_batch)
    from defuqumat.kpm.dos import FIELD_CONDUCTIVITY_REFUSED, field_is_active

    # at the door, before the move to a whole grid and the KPM setup, which would
    # ask a field run for result= or for the whole grid (P207)
    if field_is_active(calculation):
        raise NotImplementedError(FIELD_CONDUCTIVITY_REFUSED)
    # a velocity tensor on a wedge is not completed by its weights alone; the
    # caller's calculation keeps the compiled table build of the walk
    owner = calculation
    calculation = whole_grid_calculation(calculation)
    calculation, hamiltonians, batch = kpm_setup(
        system, pseudos, density, k_batch=k_batch, calculation=calculation, ns=ns, tau=tau,
        becsum=becsum, field=field, field_scale=field_scale, trace="conductivity")
    if getattr(calculation, "gamma_only", False):
        raise NotImplementedError("the KPM conductivity does not run on gamma_only storage")
    require_a_velocity(calculation, hamiltonians)
    from defuqumat.kpm.control import resolve_variate

    # The level, or the energy it will be found near, is decided before the
    # recursion: N is chosen there and the filter cut is measured from it. A
    # level read off the count of the random vectors afterwards is what this
    # replaces (PLAN.md P172): it put Al 0.06 Ry above its SCF level and an
    # insulator without the variate inside its valence band for half the seeds.
    nspin = len(hamiltonians)
    use_variate = resolve_variate(control_variate, trace, calculation)
    if use_variate and trace != "stochastic":
        raise ValueError("control_variate reduces the noise of random vectors; the exact "
                         "trace has none")
    if fermi_energy is not None:
        if calculation.two_fermi_energies and np.size(fermi_energy) != 2:
            raise ValueError(
                "a run with a constrained moment has one level per spin channel, pass the pair "
                "(scf_result.fermi_energy_up, scf_result.fermi_energy_down)")
        channel_levels(fermi_energy, nspin)
        reference = float(np.mean(fermi_energy))
    elif calculation.two_fermi_energies:
        raise ValueError(
            "a run with a constrained moment has one Fermi level per spin channel: pass "
            "fermi_energy as the pair (scf_result.fermi_energy_up, scf_result.fermi_energy_down) "
            "for a smeared run, or one energy in the gap of each channel for fixed occupations")
    elif reference_energy is None:
        raise ValueError(
            "the conductivity needs its Fermi level before the recursion: pass fermi_energy "
            "(scf_result.fermi_energy for a smeared run, (homo + lumo) / 2 or any energy in "
            "the gap for an insulator), or reference_energy (an energy near the top of the "
            "valence band, such as scf_result.homo) to have the level put mid-gap from the "
            "Ritz values of the atomic orbitals")
    elif not use_variate:
        raise ValueError(
            "the exact trace has no Ritz values to put the level in the gap: pass fermi_energy"
            if trace == "exact" else
            "with no control variate the count of random vectors puts the level inside the "
            "valence band for about half the seeds (measured on Si2: 6 of 12 seeds at R = 2); "
            "pass fermi_energy")
    else:
        reference = float(reference_energy)
    centre, half, bottom = spectral_interval(
        hamiltonians, seed=seed, steps=LANCZOS_STEPS if lanczos_steps is None else lanczos_steps,
        margin=EDGE_MARGIN if edge_margin is None else edge_margin, k_batch=batch)
    emin = bottom - 10.0 * broadening
    chosen = get_kernel(kernel)
    if n_moments is None:
        n_moments = moment_count(chosen, broadening, half, (reference - centre) / half)
    variate = None
    if use_variate:
        base = (float(np.max(fermi_energy)) if fermi_energy is not None else reference)
        cut = base + (max(1.0, window + 0.4) if filter_cut is None else float(filter_cut))
        variate = (cut, FILTER_DEGREE_SIGMA if filter_degree is None else int(filter_degree))
    # The velocity tables a k-chunk at a time at the run's own k dial, or the
    # whole route (Phase 4 of plans/memory-management.md, walked_moments)
    chunk = table_chunk(calculation, batch, walk_k, ndir=len(vectors), n_moments=n_moments,
                        variate=use_variate)
    check_step(
        calculation,
        f"the KPM conductivity on {calculation.system.kpoints.nk} k-points "
        f"({len(vectors)} directions, N = {n_moments})",
        estimator=functools.partial(
            kpm_conductivity_estimate, ndir=len(vectors), n_moments=n_moments,
            chunk=chunk, variate=use_variate, batch=batch),
        hint=("Fewer moments (a larger broadening) or directions lower it"
              + (", and walk_k=True (the default) walks the velocity tables a chunk "
                 "at a time" if not walk_k else "") + "."),
        memory_check=memory_check)

    def guard(norms):
        norms = np.asarray(norms)
        if not np.all(norms <= 1.0 + 1e-6):
            raise SpectralIntervalError(
                f"the Chebyshev vectors grew (largest norm^2 {norms.max():.3g} of 1): the "
                f"spectrum leaves the interval [{centre - half:.4f}, {centre + half:.4f}] "
                "Ry. Pass a larger edge_margin")

    if chunk is not None:
        mu, norms, trace_moments, corrected = walked_moments(
            calculation, hamiltonians, vectors, ns, centre, half, seed, n_moments, n_random,
            trace, chunk, variate=variate, owner=owner)
        for one in norms:
            guard(one)
        moments, dos = np.stack(mu), np.stack(trace_moments)
        if variate is not None:
            corrections, dos_corrections, ritz = corrected
            moments = moments + corrections
            dos = dos + dos_corrections
    else:
        moving, tangents = velocity_tangents(calculation, hamiltonians, vectors, ns=ns)
        weights = jnp.asarray(calculation.system.kpoints.weights)
        key = jax.random.PRNGKey(seed)
        moments, dos = [], []
        for channel, hamiltonian in enumerate(hamiltonians):
            tangent = tuple(t[channel] for t in tangents)
            mu, norms, trace_moments = conductivity_moments(
                hamiltonian, moving[channel], tangent, centre, half,
                jax.random.fold_in(key, channel), weights,
                n_moments, n_random, kind=trace,
                k_batch=moment_chunk(batch, int(weights.shape[0]), len(tangent), n_moments,
                                     jnp.dtype(hamiltonian.dtype).itemsize))
            guard(norms)
            moments.append(np.asarray(mu))
            dos.append(np.asarray(trace_moments))
        moments = np.stack(moments)
        dos = np.stack(dos)
        if variate is not None:
            corrections, dos_corrections, ritz = variate_corrections(
                calculation, hamiltonians, moving, tangents, np.asarray(weights), centre,
                half, n_moments, n_random, seed, *variate)
            moments = moments + corrections
            dos = dos + dos_corrections
        del moving, tangents
    factors = chosen.factors(n_moments)
    if fermi_energy is None:
        # mid-gap from the Ritz values, deterministic and 1e-4 Ry accurate at the gap
        fermi_energy = ritz_gap_level(ritz, float(calculation.nelec), nspin,
                                      calculation.noncolin)
        if fermi_energy is None:
            raise ValueError(
                "the Ritz values show no gap (or the filling is not a whole number of "
                "bands): a metal needs the Fermi level of its SCF, pass fermi_energy")
    levels = channel_levels(fermi_energy, nspin)
    # the width is reported at the level the occupations step at, with the N used,
    # which is what broadening_for gives on the result
    x_level = (float(np.mean(levels)) - centre) / half
    width = (float(half * chosen.width_at(n_moments, x_level))
             if chosen.width_at is not None else math.nan)
    if delta_e is None:
        delta_e = width / 5.0 if math.isfinite(width) else 0.002
    n_frequencies = int(round(window / delta_e)) + 1
    sigma = channel_sum(moments, factors, centre, half, float(calculation.system.cell.volume),
                        levels, temperature, emin, delta_e, n_frequencies)
    factor = 2.0 if chosen.name == "lorentz" else math.sqrt(2.0)
    return KPMConductivity(
        frequencies=delta_e * np.arange(n_frequencies), sigma=sigma, directions=vectors,
        moments=moments, dos_moments=dos, centre=centre, half_width=half,
        kernel=kernel, n_moments=n_moments, broadening=width,
        transition_broadening=factor * width,
        fermi_energy=float(levels[0]) if levels.size == 1 or np.all(levels == levels[0])
        else tuple(float(level) for level in levels),
        temperature=float(temperature), volume=float(calculation.system.cell.volume),
        delta_e=float(delta_e), emin=float(emin), trace=trace,
        n_random=n_random if trace == "stochastic" else 0, seed=seed)
