"""The Hubbard occupation matrix ``ns``, and where it comes from.

``PW/src/new_ns.f90``:

    ns^{I s}_{m1 m2} = sum_{k,v} f_{kv} <phi^I_{m1}|psi_{kvs}> <psi_{kvs}|phi^I_{m2}>

with ``phi`` the projectors of :mod:`defuqumat.hubbard.projectors`. Three things
about that expression are not obvious from it:

* **``ns`` is per spin channel.** With ``nspin = 1`` the band sum runs over
  doubly-occupied states, so QE halves the result: ``ns`` then means the
  occupation of *one* of the two identical channels, and the energy is doubled
  instead (:mod:`defuqumat.hubbard.energy`).
* **It has to be symmetrised**, and for the same reason ``becsum`` does
  (:mod:`defuqumat.paw.symmetry`): the band sum runs over the irreducible wedge,
  so what comes out has the symmetry of the wedge rather than of the crystal.
  The average is over the group with each index rotated by the matrices that
  mix real spherical harmonics of the manifold's ``l`` -- the same
  :func:`~defuqumat.paw.symmetry.harmonic_rotations` PAW uses, deliberately, so
  that one convention is validated once.
* **It is real and symmetric.** ``Re(p_{m2} conj(p_{m1}))`` is symmetric in
  ``m1, m2`` by construction, so the matrix built directly needs none of the
  hermiticity repair ``new_ns`` performs on its half-filled array.

The layout is ``(nspin, nslot, ldmx, ldmx)``: spin leading (rule R6), one slot
per correlated atom rather than per atom, and manifolds of different ``l``
padded with zeros up to the largest. QE carries ``ns(ldmx,ldmx,nspin,nat)`` --
same content, reversed index order, and every atom present.

``init_ns`` and ``ns_adj`` are here too: the starting occupation from Hund's
rule (``PW/src/init_ns.f90``) and the adjustment of its *eigenvalues* to what
``starting_ns_eigenvalue`` asks for (``PW/src/ns_adj.f90``). The second is not a
convenience -- an antiferromagnet has more than one self-consistent ``ns``, and
it is how a run is steered to the one that is wanted.

**Which starting ``ns`` is chosen decides which solution is found, and
``starting_magnetization`` does not control it.** ``init_ns`` fills the majority
channel first by Hund's rule, so on a magnetic species the starting matrix is
strongly spin-polarised however small the starting magnetization is -- on fcc
nickel it is 1.0 in every majority orbital against 0.8 in every minority one,
whether ``starting_magnetization`` is 0.7 or 0.05. A run meant to begin near the
*unpolarised* solution therefore cannot get there by turning
``starting_magnetization`` down; it has to be handed a different matrix.
:func:`uniform_ns` and :func:`spin_averaged_ns` build the usual ones, and
``run_scf(starting_ns=...)`` takes any array of the right shape.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from defuqumat.basis.fft import put_unique
from defuqumat.batching import map_k
from defuqumat.eager import compiled

__all__ = [
    "NsSymmetry",
    "adjust_ns",
    "build_ns_symmetry",
    "initial_ns",
    "initial_ns_noncollinear",
    "ns_block_from_orbitals",
    "ns_components",
    "ns_shape",
    "occupation_matrix",
    "projections",
    "spin_averaged_ns",
    "spinor_ns_components",
    "spinor_ns_from_components",
    "uniform_ns",
]


def projections(wfcU: jnp.ndarray, psi: jnp.ndarray, k_batch=1) -> jnp.ndarray:
    """``<wfcU|psi>``: ``(nk, nbnd, nwfcU)`` from ``(nk, nbnd, npwx)`` states.

    ``run_scf`` reaches this once an iteration and once per spin channel, outside
    any ``jit``, and with more than one k-point and one k-point a step (a CPU's
    default) ``map_k`` is an eager ``lax.map`` over a closure built here, which
    JAX compiled again at every call: two programs an iteration at ``nspin = 2``
    on ``tests/data/qe/ni-ldau-ortho.in``. Through :func:`defuqumat.eager.compiled`
    the loop is compiled once per shape; under a trace (the forces'
    ``jax.grad``) that is the plain call, so those paths are unchanged.
    """
    def one(arrays):
        columns, states = arrays
        return jnp.einsum("gi,bg->bi", jnp.conj(columns), states)

    return compiled(lambda columns, states: map_k(one, (columns, states), batch=k_batch),
                    wfcU, psi)


def occupation_matrix(
    wfcU: jnp.ndarray,
    wavefunctions: jnp.ndarray,
    weights: jnp.ndarray,
    columns: jnp.ndarray,
    mask: jnp.ndarray,
    k_batch=1,
) -> jnp.ndarray:
    """``nr``: the unsymmetrised occupation matrix, ``(nspin, nslot, ldmx, ldmx)``.

    ``columns[slot, spin, m]`` is the position of orbital ``m`` of that slot in
    ``wfcU`` (``spin`` has one entry unless the states are spinors), and
    ``mask[slot, m]`` says whether it is a real orbital or padding -- the two
    together are what let manifolds of different ``l`` share one rectangular
    array. ``weights`` are QE's ``wg``, the k-point weight times the occupation.

    For a spinor the result is ``(4, nslot, ldmx, ldmx)`` **complex**, the four
    entries being the spin pairs ``(uu, ud, du, dd)``; for a collinear run it is
    ``(nspin, nslot, ldmx, ldmx)`` real, as before.
    """
    nspin = wavefunctions.shape[0]
    npol = columns.shape[1]
    if npol == 2:
        # ``new_ns_nc``: one projection per spinor band onto ``2 (2l+1)``
        # columns, and the occupation matrix keeps the two spin indices rather
        # than tracing over them. ``nr(m1, m2, is1, is2)`` becomes four
        # ``(ldmx, ldmx)`` blocks packed as ``2 is1 + is2``, which is QE's own
        # ``ns_nc`` layout and the order :meth:`HubbardSetup.block_indices`
        # scatters back from.
        proj = projections(wfcU, wavefunctions[0], k_batch)  # (nk, nbnd, nwfcU)
        block = jnp.where(mask[:, None, :], proj[..., columns], 0.0)
        ns = jnp.einsum(
            "kb,kbnsa,kbntc->stnac", weights[0], jnp.conj(block), block
        )
        return ns.reshape((4,) + ns.shape[2:])

    blocks = []
    for spin in range(nspin):
        proj = projections(wfcU, wavefunctions[spin], k_batch)  # (nk, nbnd, nwfcU)
        block = proj[..., columns[:, 0]]  # (nk, nbnd, nslot, ldmx)
        block = jnp.where(mask, block, 0.0)
        blocks.append(
            jnp.einsum("kb,kbna,kbnc->nac", weights[spin], jnp.conj(block), block).real
        )
    ns = jnp.stack(blocks)
    # ``IF (nspin == 1) nr = 0.5d0 * nr``: with one channel the band sum already
    # counted both spins.
    return 0.5 * ns if nspin == 1 else ns


class NsSymmetry:
    """The group average over ``ns``, precomputed per species.

    Structurally :class:`defuqumat.paw.symmetry.BecsumSymmetry` restricted to a
    single ``(n, l)`` block: for each operation, a rank-four tensor rotating the
    two ``m`` indices and a permutation saying which atom the operation's image
    comes from.

    **The rule the whole class is, written once.** Operation ``s`` carries the
    orbital ``|a, m, sigma>`` to ``|s(a), m', sigma'>`` with the amplitudes
    ``D_s`` on the harmonics and ``S_s`` on the spinor, so a density matrix
    built from those orbitals transforms as

        ns_sym[b] = (1/N) sum_s conj(D_s x S_s) ns[s^-1(b)] (D_s x S_s)^T,

    ``ns`` carrying the conjugated projection on its first index (it is rho^T;
    for rho itself the law would be ``U rho U^dagger``, and applying that one to
    ``ns`` was the defect P180 found; ``D_s`` is real, so only the spin factor
    sees the difference). That is why the atom index is gathered through the
    **inverse** permutation
    while the rotation carries ``s`` itself. For a collinear run ``S_s`` is
    absent, the spin axis is a spectator, and what is left is the expression
    ``new_ns.f90`` writes, ``d(m0,m1) nr(m0,m00) d(m00,m2)`` = ``D^T ns D`` at
    ``irt(isym, na)``, re-indexed by ``s -> s^-1``. A spinor run uses the same
    pairing with the spin factor added.

    **That is not the pairing ``new_ns_nc`` writes.** Its orbital factor is
    ``d(m1,m3) nr(m3,m4) d(m2,m4)`` = ``D ns D^T`` at the same
    ``irt(isym, na)``, so it pairs ``D_s`` with ``irt(s)`` where this code
    (and ``new_ns``, and ``PAW_symmetrize``) pairs ``D_s`` with ``irt(s^-1)``.
    The two sums are the same only when every orbit permutation is its own
    inverse. That holds on hcp Pt, the cell this branch was checked on against
    ``pw.x`` (``OPEN.md`` Part XXXI, a 2-cycle), and fails on any three-fold
    orbit (kagome, a C3 or a 3_1 screw). There the average written here is
    still a projector, and the ``new_ns_nc`` pairing built from the same tables
    is not (``tests/unit/test_hubbard_spinor.py``, 8 of 24 operations
    3-cycles); no ``pw.x`` run on such a cell has been compared, so a
    disagreement there is not by itself evidence against this code.

    **A nonmagnetic spinor run also gets the Kramers partner** (``kramers``,
    audit 2026-11-20 #14, the user's decision). Its k-set was reduced with
    time reversal, ``k`` and ``-k`` merged, while the operations above are the
    spatial ones only: in a nonmagnetic group no operation carries ``t_rev``.
    With inversion in the group that is harmless, since inversion also maps
    ``k`` to ``-k``. Without it (wurtzite, zincblende, any polar or chiral
    crystal) the time-reversal-odd part of ``ns`` that the spatial group
    allows survived, and its value depended on which member of each ``k, -k``
    pair the reduction kept. So after the spatial average ``ns`` is averaged
    with its time-reversed image, ``conj(S) ns^T S^T`` with ``S = i sigma_y``
    and the transpose joint in ``m`` and spin, the law of
    :meth:`_time_reverse` with the spin factor of time reversal itself. **This
    is a departure from ``pw.x``**: ``new_ns_nc`` declares ``time_reversal``
    and ``sigmay2`` (``new_ns.f90:335``, ``:352``) and uses neither, so on such
    a crystal a wedge run of ``pw.x`` keeps the odd part this code removes. A
    magnetic run (a magnetization, ``t_rev`` operations), ``noinv``, a fixed
    tensor moment and a k-set that was not reduced keep the spatial average
    alone. An explicit ``K_POINTS`` list counts as reduced unless it is a whole
    grid (:func:`~defuqumat.system.kpoints.covers_a_whole_grid`), since
    ``irreducible_BZ`` takes such a list with time reversal on; the flag of an
    automatic grid alone missed a wedge written out as a list (audit
    2026-11-20b #10).
    """

    __slots__ = (
        "operators", "sources", "slots", "ldims", "nsym", "shape", "spin",
        "time_reversed", "kramers", "spin_flipped",
    )

    def __init__(
        self, operators, sources, slots, ldims, nsym, shape, spin=None,
        time_reversed=None, kramers=False, spin_flipped=None,
    ):
        self.operators = operators
        self.sources = sources
        self.slots = slots
        self.ldims = ldims
        self.nsym = nsym
        self.shape = shape
        self.spin = spin
        self.time_reversed = time_reversed
        self.kramers = bool(kramers)
        #: ``(nsym,)`` booleans, ``True`` on an operation that swaps the two
        #: collinear channels (``use_spinflip``), or ``None`` when none does.
        self.spin_flipped = spin_flipped

    def apply(self, ns: jnp.ndarray) -> jnp.ndarray:
        """The symmetrised occupation matrix, same shape as the input."""
        if self.nsym > 1:
            ns = self._spatial_average(ns)
        if self.kramers:
            ns = 0.5 * (ns + self.kramers_image(ns))
        return ns

    @classmethod
    def kramers_image(cls, ns: jnp.ndarray) -> jnp.ndarray:
        """``ns`` of the time-reversed states: ``conj(S) ns^T S^T``, ``S = i sigma_y``.

        Time reversal is ``i sigma_y K``, and ``K`` leaves the real-harmonic
        orbitals alone, so on rho it is ``S rho^* S^dagger``. On ``ns`` = rho^T
        that is the joint transpose of :meth:`_time_reverse` followed by
        ``conj(S) x S`` on the packed pair. ``S = [[0, 1], [-1, 0]]`` is real,
        so the factor is a signed swap: ``uu <- dd``, ``ud <- -du``,
        ``du <- -ud``, ``dd <- uu`` of the transposed blocks. The orbital
        matrix of the charge comes back transposed, and the trace of every
        component of the spin moment reverses.
        """
        transposed = jnp.take(
            ns, jnp.asarray(cls._SPIN_TRANSPOSE), axis=0).swapaxes(-1, -2)
        return jnp.stack([transposed[3], -transposed[2], -transposed[1],
                          transposed[0]])

    def _gathered(self, ns, sources, slots, ldim):
        """``(ncomp, nsym, ngroup, ldim, ldim)``: the source block of every image.

        The gather of the atom index through the inverse permutation, with the
        channel swap of a spin flip and the joint transpose of ``t_rev`` -- the
        part of the law that :meth:`_spatial_average` and :meth:`images` share.
        """
        block = ns[:, slots, :ldim, :ldim]  # (ncomp, ngroup, ldim, ldim)
        gathered = block[:, sources]  # (ncomp, nsym, ngroup, ldim, ldim)
        if self.spin is None:
            if self.spin_flipped is not None:
                # ``new_ns.f90:168``: ``is2 = 3 - is`` on an operation
                # with ``t_rev = 1`` under ``colin_mag = 2``, the other
                # channel's matrix on the image atom.
                mask = self.spin_flipped.reshape(1, -1, 1, 1, 1)
                gathered = jnp.where(mask, gathered[::-1], gathered)
            return gathered
        return self._time_reverse(gathered)

    def images(self, ns: jnp.ndarray) -> jnp.ndarray:
        """``(nsym,) + ns.shape``: the whole ``ns`` carried by each operation alone.

        The law of :meth:`_spatial_average` with the sum over the group left
        out: ``images[s]`` is ``ns'[z', s(i)] = D_s ns[z, i] D_s^T`` on every
        correlated atom, with ``z' = 1 - z`` on a spin-flipped operation, and
        for a spinor the spin factor and the ``t_rev`` transpose. Its mean over
        the group is :meth:`_spatial_average`. What it is for: the operations of
        a group that keep a seed (:func:`defuqumat.hubbard.orbitals.seed_operations`,
        CONVENTIONS.md S7). The Kramers average is not an operation of the
        group and is not applied.
        """
        ns = jnp.asarray(ns)
        out = jnp.zeros((self.nsym,) + ns.shape, dtype=ns.dtype)
        for operator, sources, slots, ldim in zip(
            self.operators, self.sources, self.slots, self.ldims
        ):
            gathered = self._gathered(ns, sources, slots, ldim)
            if self.spin is None:
                each = jnp.einsum("sikjl,zsnkl->sznij", operator, gathered)
            else:
                each = jnp.einsum(
                    "szw,sikjl,wsnkl->sznij",
                    self.spin.astype(gathered.dtype), operator, gathered)
            out = out.at[:, :, slots, :ldim, :ldim].set(each.astype(out.dtype))
        return out

    def _spatial_average(self, ns: jnp.ndarray) -> jnp.ndarray:
        """The average over the spatial operations, with their ``t_rev``."""
        out = jnp.zeros_like(ns)
        for operator, sources, slots, ldim in zip(
            self.operators, self.sources, self.slots, self.ldims
        ):
            gathered = self._gathered(ns, sources, slots, ldim)
            if self.spin is None:
                averaged = jnp.einsum(
                    "sikjl,zsnkl->znij", operator, gathered
                ) / self.nsym
            else:
                # The leading axis is the spin pair ``(s1, s2)`` packed as
                # ``2 s1 + s2``, and ``spin[s]`` is ``conj(S_s) x S_s`` on it --
                # the two indices of a density matrix, the first of which is
                # conjugated (see :func:`build_ns_symmetry`).
                averaged = jnp.einsum(
                    "szw,sikjl,wsnkl->znij",
                    self.spin.astype(gathered.dtype), operator, gathered,
                ) / self.nsym
            # Into zeros, the groups' slots being disjoint: a complex
            # scatter-set is a loop on a card (:func:`~defuqumat.basis.fft.put_unique`).
            out = put_unique(out, (slice(None), slots, slice(None, ldim),
                                   slice(None, ldim)), averaged)
        return out

    #: Swapping the two spin indices of the packed pair ``2 s1 + s2``.
    _SPIN_TRANSPOSE = (0, 2, 1, 3)

    def _time_reverse(self, gathered: jnp.ndarray) -> jnp.ndarray:
        """Transpose the block of every operation that needs time reversal.

        ``new_ns_nc`` reads ``nr(m4, m3, is4, is3, nb)`` rather than
        ``nr(m3, m4, is3, is4, nb)`` when ``t_rev(isym) == 1`` -- the transpose
        in the ``m`` indices and the spin indices **jointly**, which for a
        Hermitian block is its complex conjugate. It is not decoration: time
        reversal is antiunitary, so the unitary matrix
        :func:`~defuqumat.system.symmetry.spin_rotations` returns carries only
        half of the operation and the conjugation is the other half.

        Measured, on the 48 operations of the simple cubic group with a random
        moment: ``U rho U^dagger`` reverses the moment by **5.1** against the
        axial law, and ``U rho^T U^dagger`` reproduces it to **8.9e-16**. So
        leaving this out is not a small error in a rare branch -- it is the
        wrong sign on the magnetization of every time-reversed operation, which
        is most of the group of an antiferromagnet.
        """
        if self.time_reversed is None:
            return gathered
        # axes are (spin pair, operation, atom, m, m)
        transposed = jnp.take(
            gathered, jnp.asarray(self._SPIN_TRANSPOSE), axis=0
        ).swapaxes(-1, -2)
        mask = self.time_reversed.reshape(1, -1, 1, 1, 1)
        return jnp.where(mask, transposed, gathered)


def build_ns_symmetry(setup, cell, structure, symmetries,
                      kramers: bool = False) -> NsSymmetry | None:
    """Precompute the average. ``None`` when the group is trivial and ``kramers`` is off.

    ``kramers`` adds the time-reversed image of a nonmagnetic spinor ``ns``
    (:class:`NsSymmetry`); the caller decides it, since it needs the k-set and
    the magnetization. With ``symmetries`` ``None`` or trivial it is the only
    average.

    **A spinor setup gains the spin factor**, which is
    :func:`~defuqumat.system.symmetry.spin_rotations` -- ``d_spin_ldau``. The spin
    axis of a spinor ``ns`` is the pair ``(s1, s2)`` packed as ``2 s1 + s2``, so
    the operator on it is ``conj(S) x S``: one index of a density matrix is
    conjugated, and an overall sign of ``S`` therefore cancels, which is why the
    two-valuedness of the spin representation never has to be resolved. **Which
    index is the conjugated one decides the law**: :func:`occupation_matrix`
    puts ``conj(p)`` on the first, so ``ns`` is rho^T and turns as
    ``conj(U) ns U^T``, ``new_ns_nc``'s ``CONJG(d_spin_ldau(is1,is3)) ...
    d_spin_ldau(is2,is4)``. It was ``S x conj(S)`` until P180 (2026-11-18),
    which is rho's law, and that is only visible when ``ns`` has spin-flip
    blocks with an orbital structure, which spin-orbit coupling gives it.

    **Collinear time reversal is the channel swap** of ``new_ns``
    (``colin_mag == 2``, ``t_rev(isym) == 1``: ``is2 = 3 - is``), taken on the
    operations :attr:`~defuqumat.system.symmetry.Symmetries.spin_flipped`
    marks, which a collinear group carries only under ``use_spinflip``. Without
    it the collinear filter drops those operations (``colin_mag = 1``), so the
    branch is never needed there. **The spinor branch
    has no such hole**: ``spin_rotations`` carries the ``i sigma_y D*`` twist a
    time-reversed operation needs, because a spinor ``ns`` keeps both spin
    indices and the twist acts on them rather than permuting two channels.
    """
    from defuqumat.paw.symmetry import harmonic_rotations
    from defuqumat.system.symmetry import atom_mapping, spin_rotations

    if setup is None:
        return None
    kramers = bool(kramers and setup.noncolin)
    if symmetries is None or symmetries.nsym <= 1:
        if not kramers:
            return None
        return NsSymmetry(operators=(), sources=(), slots=(), ldims=(), nsym=1,
                          shape=(setup.nslot, setup.ldmx), kramers=True)

    lmax = max(setup.species[t].l for t in setup.types)
    rotations = harmonic_rotations(cell, symmetries, lmax)
    mapping = atom_mapping(cell, structure, symmetries)
    slot_of_atom = {atom: slot for slot, atom in enumerate(setup.atoms)}

    operators, sources, groups, ldims = [], [], [], []
    for t in sorted(set(setup.types)):
        slots = [slot for slot, kind in enumerate(setup.types) if kind == t]
        l = setup.species[t].l
        ldim = 2 * l + 1
        # ``D[s, i, k]`` here has ``d_matrix.f90``'s own index order -- it is
        # built the same way and comes out the same matrix -- so the contraction
        # below is ``D ns D^T`` where ``new_ns.f90`` writes ``d(m0,m1) *
        # nr(m0,m00) * d(m00,m2)``, which is ``D^T ns D``. The two agree once
        # the atom is taken from the *inverse* permutation: ``D`` is orthogonal,
        # so ``D_s^T = D_{s^-1}``, and summing over the group with ``irt(s^-1,
        # na)`` beside ``D_s`` is QE's sum re-indexed by ``s -> s^-1``.
        d = np.asarray(rotations[l])
        operators.append(jnp.asarray(np.einsum("sik,sjl->sikjl", d, d)))
        position = {slot: n for n, slot in enumerate(slots)}
        inverse = np.zeros((symmetries.nsym, len(slots)), dtype=int)
        for s in range(symmetries.nsym):
            for n, slot in enumerate(slots):
                image = position[slot_of_atom[int(mapping[s, setup.atoms[slot]])]]
                inverse[s, image] = n
        sources.append(jnp.asarray(inverse))
        groups.append(jnp.asarray(slots))
        ldims.append(ldim)

    spin = time_reversed = None
    if setup.noncolin:
        matrices = spin_rotations(cell, symmetries)  # (nsym, 2, 2)
        # conj(S) on the first index and S on the second, as ``new_ns_nc``
        # writes ``CONJG(d_spin_ldau(is1,is3)) * nr(..,is3,is4,..) *
        # d_spin_ldau(is2,is4)``: ``nr`` carries the conjugated projection on
        # its first index, so it is rho^T and turns as ``conj(U) nr U^T``.
        # ``S x conj(S)`` is rho's own law, and on rho^T it averages with the
        # conjugate spin representation: on spin-orbit Pt 5d that halved every
        # spin-orbit element of ``ns`` and moved the DFT+U energy 4.8e-3 Ry
        # from pw.x (P180, OPEN.md Part XXXI), invisible wherever ``ns`` is
        # diagonal in spin (the moment along z without spin-orbit coupling).
        spin = jnp.asarray(
            np.einsum("sac,sbd->sabcd", matrices.conj(), matrices)
            .reshape(symmetries.nsym, 4, 4)
        )
        time_reversed = jnp.asarray(
            np.asarray(symmetries.t_rev_array()) == 1
        )
    spin_flipped = None
    if not setup.noncolin and symmetries.spin_flip:
        spin_flipped = jnp.asarray(symmetries.spin_flip_array() == 1)

    return NsSymmetry(
        operators=tuple(operators),
        sources=tuple(sources),
        slots=tuple(groups),
        ldims=tuple(ldims),
        nsym=symmetries.nsym,
        shape=(setup.nslot, setup.ldmx),
        spin=spin,
        time_reversed=time_reversed,
        kramers=kramers,
        spin_flipped=spin_flipped,
    )


def ns_components(setup, nspin: int) -> int:
    """The size of ``ns``'s leading axis: 4 for a spinor, ``nspin`` otherwise.

    Not the same number as ``nspin_mag``, and deliberately not derived from it:
    a spinor DFT+U run measures all four spin components of the occupation
    matrix whether or not the *density* carries a magnetization, because the
    correction acts on the shell rather than on the density.
    """
    return 4 if setup.noncolin else nspin


def ns_shape(setup, nspin: int) -> tuple[int, int, int, int]:
    """``(nspin, nslot, ldmx, ldmx)`` -- what a ``starting_ns`` has to be.

    One slot per *correlated* atom, not per atom, and manifolds of different
    ``l`` zero-padded to the largest, so the shape is not something to guess
    from the structure. :attr:`~defuqumat.scf.Calculation.hubbard` carries the
    slot-to-atom map.
    """
    return (ns_components(setup, nspin), setup.nslot, setup.ldmx, setup.ldmx)


def uniform_ns(setup, nspin: int, occupation=None) -> jnp.ndarray:
    """A diagonal starting ``ns`` with every orbital of every channel equal.

    This is the *orbitally and spin unpolarised* start: the reference occupation
    of each manifold spread evenly over its ``2l+1`` orbitals and its channels.
    It is what ``init_ns`` already produces for a species with no starting
    magnetization, made available for one that has one -- which is the case that
    cannot be reached any other way, since ``init_ns`` reads Hund's rule off the
    magnetization rather than off a request.

    The value written is ``occupation / 2 / (2l+1)`` per orbital *per channel*
    for either ``nspin``, which is ``init_ns``'s own unpolarised branch.

    ``occupation`` overrides the reference occupation, as a scalar for every
    manifold or one value per slot. It is *not* clamped to ``[0, 2l+1]``: a
    deliberately over- or under-filled start is a legitimate way to look for
    another solution, and silently correcting it would hide the request.
    """
    shape = ns_shape(setup, nspin)
    ns = np.zeros(shape)
    values = None if occupation is None else np.atleast_1d(np.asarray(occupation, dtype=float))
    for slot, t in enumerate(setup.types):
        item = setup.species[t]
        total = item.occupation if values is None else float(
            values[slot] if values.size > 1 else values[0]
        )
        for spin in range(nspin):
            for m in range(item.ldim):
                # ``/ 2`` and not ``/ nspin``: ``ns`` is *per spin channel* even
                # when there is one of them -- ``new_ns`` halves it for
                # ``nspin = 1`` and the energy carries the factor of two instead
                # (P20's third trap). ``init_ns`` writes the same ``total / 2``
                # here, and dividing by ``nspin`` would silently double the
                # unpolarized start.
                ns[spin, slot, m, m] = total / 2.0 / item.ldim
    return jnp.asarray(ns)


def spin_averaged_ns(ns) -> jnp.ndarray:
    """The same occupation matrix in both channels, preserving the total.

    The spin-symmetric neighbour of a given ``ns``: it keeps whatever *orbital*
    structure the input has and removes only the *spin* polarisation, which is
    what a run aimed at the non-magnetic solution of a magnetic system wants as
    a start. For ``nspin = 1`` it is the identity.
    """
    ns = jnp.asarray(ns)
    if ns.shape[0] == 1:
        return ns
    return jnp.broadcast_to(jnp.mean(ns, axis=0, keepdims=True), ns.shape)


def spinor_ns_components(ns):
    """``(total, m)`` of a packed spinor ``ns`` -- charge and the Pauli vector.

    The occupation matrix's counterpart of
    :func:`~defuqumat.scf.continuation.spin_components`, one axis out: a density
    at ``nspin_mag = 4`` is already stored on the Pauli basis, while ``ns`` is
    stored as the four *spin pairs* of the matrix itself, so the decomposition
    has to be done rather than read off.

    ``total`` is ``Tr_spin rho = n_uu + n_dd`` and ``m`` is
    ``(3, nslot, ldmx, ldmx)`` with ``m_a = Tr_spin(sigma_a rho)``, both of them
    orbital matrices. **The packed pair is not the density matrix's index
    order** -- ``ns[2 s1 + s2]`` is ``rho[s2, s1]``, which is the trap
    :func:`initial_ns_noncollinear` documents at length -- so ``m_y`` is
    ``i (ns[2] - ns[1])`` and not the other sign. This function and
    :func:`spinor_ns_from_components` are the only two places that rule is
    written, which is the point of having them.
    """
    ns = jnp.asarray(ns)
    if ns.shape[0] != 4:
        raise ValueError(
            f"a spinor ns has 4 spin components and this one has {ns.shape[0]}")
    # rho[0, 0], rho[1, 0], rho[0, 1], rho[1, 1]
    uu, du, ud, dd = ns[0], ns[1], ns[2], ns[3]
    return uu + dd, jnp.stack([du + ud, 1j * (ud - du), uu - dd])


def spinor_ns_from_components(total, magnetization):
    """The inverse of :func:`spinor_ns_components`: ``(n/2) I + (m/2) sigma``.

    ``magnetization`` broadcasts against ``total``, so a single axis times a
    scalar field is as good an argument as a full ``(3, ...)`` one.
    """
    total = jnp.asarray(total)
    moment = jnp.broadcast_to(jnp.asarray(magnetization),
                              (3,) + jnp.shape(total))
    dtype = jnp.result_type(total, moment, 1j)
    half = 0.5 * total.astype(dtype)
    along = 0.5 * moment.astype(dtype)
    # **Written out rather than conjugated.** ``m_x`` and ``m_y`` are themselves
    # *orbital* matrices, Hermitian rather than real, so ``conj(m_x + i m_y)``
    # is the transpose of the block that is wanted and not the block.
    # ``ns[2 s1 + s2] = rho[s2, s1]``: index 1 is rho[1, 0], index 2 is rho[0, 1].
    return jnp.stack([half + along[2], along[0] + 1j * along[1],
                      along[0] - 1j * along[1], half - along[2]])


def initial_ns_noncollinear(
    setup, starting_magnetization, angle1, angle2, per_atom=None
) -> jnp.ndarray:
    """``init_ns``'s spinor form: Hund's rule, along the species' own direction.

    The collinear routine fills the majority channel first and spreads the rest
    over the minority one. Here the same two numbers are the eigenvalues of a
    2x2 matrix whose axis is the direction ``angle1``/``angle2`` name, so the
    starting occupation matrix has off-diagonal spin blocks from the first
    iteration. **That matters more than in a collinear run**: nothing in the SCF
    turns a moment, so a spinor DFT+U run started with a moment along ``z`` on a
    species whose ``angle1`` points elsewhere converges with the shell polarised
    along the wrong axis and reports success.

    ``per_atom`` is the ``(nat, 3)`` ``STARTING_MOMENTS`` field in Bohr
    magnetons, and when it is given **the axis is taken per slot** rather than
    per species. Without it a texture on one species -- a helix, a cycloid, a
    two-sublattice antiferromagnet written with one label -- started every
    correlated site of that species pointing the *same* way, while the charge
    density carried the texture: iteration 1 then contradicted itself, and the
    U term is the strongest thing in the first Hamiltonian for exactly the
    transition-metal magnets that need one. Noncollinear DFT+U is forced to
    ``nosym``, so the starting matrix is the only steering there is.

    The sign is carried by the axis and not by a swap of the two fillings. A
    moment of ``-m`` along ``z`` is ``+m`` along ``-z``, which is the same
    state; doing both would undo it.
    """
    # Plural, because ``total`` and ``moment`` are this loop's own per-species
    # scalars: these are the whole field, one entry per slot and orbital.
    charges = np.zeros((setup.nslot, setup.ldmx, setup.ldmx))
    moments = np.zeros((3, setup.nslot, setup.ldmx, setup.ldmx))
    magnetization = np.asarray(starting_magnetization, dtype=float)
    theta = np.deg2rad(np.asarray(angle1, dtype=float))
    phi = np.deg2rad(np.asarray(angle2, dtype=float))
    textured = None if per_atom is None else np.asarray(per_atom, dtype=float)
    for slot, t in enumerate(setup.types):
        item = setup.species[t]
        ldim, total = item.ldim, item.occupation
        if textured is None:
            moment = magnetization[t] if t < len(magnetization) else 0.0
            vector = None
        else:
            vector = textured[setup.atoms[slot]]
            moment = float(np.linalg.norm(vector))
        if total > ldim:
            major, minor = 1.0, (total - ldim) / ldim
        else:
            major, minor = total / ldim, 0.0
        if moment == 0.0:
            major = minor = total / 2.0 / ldim
        elif vector is None and moment < 0.0:
            # Per species there is no axis to carry the sign, so the two
            # fillings swap. With a per-atom vector the axis carries it.
            major, minor = minor, major
        if vector is not None and moment > 0.0:
            axis = vector / moment
        else:
            axis = np.array([
                np.sin(theta[t]) * np.cos(phi[t]),
                np.sin(theta[t]) * np.sin(phi[t]),
                np.cos(theta[t]),
            ]) if t < len(theta) else np.array([0.0, 0.0, 1.0])
        # The two fillings are the eigenvalues of ``(n/2) I + (m/2) sigma . n``,
        # so what this loop writes is that charge and that moment; the block
        # itself, and the packed-pair order it goes into, are
        # :func:`spinor_ns_from_components`'s. **That order is the trap**: the
        # entry at ``2 s1 + s2`` is ``rho[s2, s1]`` and not ``rho[s1, s2]``,
        # because ``new_ns_nc`` accumulates
        # ``conj(proj(m1, is1)) proj(m2, is2)``, which is
        # ``<phi_{is2}| rho |phi_{is1}>`` -- the first label is the *ket*.
        # Transposing a Hermitian block conjugates it, so getting it backwards
        # leaves the charge, ``m_x`` and ``m_z`` untouched and seeds ``m_y``
        # with the **opposite sign**, a starting texture that is a mirror image
        # of the one asked for in one component only. It is written once, in
        # that function, so this routine and the promotion in
        # :mod:`defuqumat.scf.continuation` cannot disagree about it.
        for m in range(ldim):
            charges[slot, m, m] = major + minor
            moments[:, slot, m, m] = (major - minor) * axis
    return spinor_ns_from_components(charges, moments)


def initial_ns(setup, nspin: int, starting_magnetization, per_atom=None) -> jnp.ndarray:
    """``init_ns``: the starting occupation matrix, diagonal, from Hund's rule.

    Majority-spin levels are filled first and the remainder is spread equally
    over the minority ones; a species with no starting magnetization gets half
    the reference occupation in each channel. The result is what the first
    Hubbard potential is built from, and for a magnetic insulator it is what
    decides which of several self-consistent solutions the run finds.

    ``per_atom`` is the ``(nat,)`` z-moment of a ``STARTING_MOMENTS`` card, and
    when it is given **only its sign per slot is used** -- the same Hund's-rule
    filling, majority in whichever channel the card points at. Without it a
    one-species antiferromagnet, which is now expressible and now converges,
    would start every correlated site polarised the *same* way while the charge
    carried the staggered moment.
    """
    ns = np.zeros((nspin, setup.nslot, setup.ldmx, setup.ldmx))
    magnetization = np.asarray(starting_magnetization, dtype=float)
    textured = None if per_atom is None else np.asarray(per_atom, dtype=float)
    for slot, t in enumerate(setup.types):
        item = setup.species[t]
        ldim, total = item.ldim, item.occupation
        if textured is None:
            moment = magnetization[t] if t < len(magnetization) else 0.0
        else:
            moment = float(textured[setup.atoms[slot]])
        if nspin == 2 and moment != 0.0:
            major, minor = (0, 1) if moment > 0.0 else (1, 0)
            if total > ldim:
                for m in range(ldim):
                    ns[major, slot, m, m] = 1.0
                    ns[minor, slot, m, m] = (total - ldim) / ldim
            else:
                for m in range(ldim):
                    ns[major, slot, m, m] = total / ldim
        else:
            for spin in range(nspin):
                for m in range(ldim):
                    ns[spin, slot, m, m] = total / 2.0 / ldim
    return jnp.asarray(ns)


def adjust_ns(ns: jnp.ndarray, setup) -> jnp.ndarray:
    """``ns_adj``: replace the eigenvalues of ``ns`` by the ones asked for.

    ``starting_ns_eigenvalue(m, ispin, ityp)`` names one eigenvalue of one
    channel of one species. The matrix is diagonalised, the named eigenvalues
    are overwritten, and it is rebuilt from the *original* eigenvectors -- so
    the orbital that the level belongs to is whatever the starting matrix says
    it is, which for the diagonal starting matrix of :func:`initial_ns` is one
    of the ``m`` states in the file's order.

    Inside a degenerate block of ``ns`` (the diagonal starting matrix has one
    per shell), ``eigh`` orders the block's eigenvectors as LAPACK happens to,
    so ``m`` names a member of the block the solver chose rather than a
    definite orbital. This is a starting guess and not a result, so it costs
    SCF iterations at worst and cannot be wrong, and ``pw.x``'s ``ns_adj``
    does the same (``notes/DEGENERACY-NEXT.md`` item 5).

    **A spinor ``ns`` is one matrix, not four channels.** ``ns_adj``'s
    noncollinear branch assembles the ``2 ldim`` matrix ``f`` from the four
    packed blocks, ``f(s1 ldim + m1, s2 ldim + m2) = ns[2 s1 + s2, m1, m2]``
    (the packed index is ``ns_nc``'s own, so there is no transpose), diagonalises
    it whole and sets eigenvalue ``j = ispin ldim + m`` of its ascending
    spectrum, so ``ispin`` names the lower or the upper half of the spectrum
    and not a spin block. All four blocks are written back from the rebuilt
    matrix. Looping over the packed axis instead diagonalised the off-diagonal
    ``ud`` block as if it were a channel, and left ``ns`` non-Hermitian
    (audit 2026-11-20c #7).
    """
    if not setup.starting_ns:
        return ns
    values = np.array(ns)
    if getattr(setup, "noncolin", False):
        return jnp.asarray(_adjust_spinor_ns(values, setup))
    for slot, t in enumerate(setup.types):
        ldim = setup.ldims[slot]
        for spin in range(values.shape[0]):
            requested = {
                m: value for (kind, ispin, m), value in setup.starting_ns.items()
                if kind == t and ispin == spin and m < ldim
            }
            if not requested:
                continue
            block = values[spin, slot, :ldim, :ldim]
            eigenvalues, vectors = np.linalg.eigh(block)
            for m, value in requested.items():
                if value >= 0.0:
                    eigenvalues[m] = value
            values[spin, slot, :ldim, :ldim] = (
                vectors * eigenvalues
            ) @ vectors.conj().T
    return jnp.asarray(values)


def _adjust_spinor_ns(values: np.ndarray, setup) -> np.ndarray:
    """``ns_adj``'s noncollinear branch on a packed ``(4, nslot, ldmx, ldmx)`` ``ns``."""
    # The off-diagonal spin blocks are complex whatever the input's dtype says.
    values = values.astype(np.result_type(values.dtype, 1j), copy=False)
    for slot, t in enumerate(setup.types):
        ldim = setup.ldims[slot]
        requested = {
            ispin * ldim + m: value
            for (kind, ispin, m), value in setup.starting_ns.items()
            if kind == t and ispin < 2 and m < ldim
        }
        if not requested:
            continue
        # ``f(m1, m2) = ns_nc(m1, m2, 1)``, ``f(m1, ldim + m2) = ns_nc(.., 2)``,
        # ``f(ldim + m1, m2) = ns_nc(.., 3)``, ``f(ldim + m1, ldim + m2) =
        # ns_nc(.., 4)``.
        full = np.block([
            [values[2 * s1 + s2, slot, :ldim, :ldim] for s2 in range(2)]
            for s1 in range(2)
        ])
        eigenvalues, vectors = np.linalg.eigh(full)
        for j, value in requested.items():
            if value >= 0.0:
                eigenvalues[j] = value
        # ``temp = sum_i vet(m1, i) lambda(i) conjg(vet(m2, i))``.
        full = (vectors * eigenvalues) @ vectors.conj().T
        for s1 in range(2):
            for s2 in range(2):
                values[2 * s1 + s2, slot, :ldim, :ldim] = full[
                    s1 * ldim:(s1 + 1) * ldim, s2 * ldim:(s2 + 1) * ldim]
    return values


def occupation_eigenvalues(ns, setup) -> dict:
    """``{atom: eigenvalues}`` of each occupation matrix, ascending.

    The occupations of the natural orbitals of each shell, what ``write_ns``
    and ``write_ns_nc`` print under "eigenvalues". Collinear: ``(nspin, ldim)``,
    one row per spin channel. Spinor: ``(2 ldim,)``, the eigenvalues of the
    whole ``2 ldim x 2 ldim`` matrix, assembled as ``write_ns_nc`` assembles it
    (``write_ns.f90:241-244``, ``f[s1 ldim + m1, s2 ldim + m2] = ns[2 s1 + s2,
    m1, m2]``). The packed ``ns`` is the transpose of the density matrix in both
    labels (:func:`spinor_ns_components`), and a transpose keeps the spectrum,
    so these are the density matrix's eigenvalues. The spin traces alone
    (``SCFResult.hubbard_occupations``) cannot tell one electron spread over a
    degenerate pair from one electron in one orbital; these can.
    """
    ns = np.asarray(ns)
    out = {}
    for slot, atom in enumerate(setup.atoms):
        ldim = setup.ldims[slot]
        if ns.shape[0] == 4:
            block = np.zeros((2 * ldim, 2 * ldim), dtype=np.result_type(ns.dtype, np.complex64))
            for s1 in range(2):
                for s2 in range(2):
                    block[s1 * ldim:(s1 + 1) * ldim, s2 * ldim:(s2 + 1) * ldim] = (
                        ns[2 * s1 + s2, slot, :ldim, :ldim])
            out[atom] = np.linalg.eigvalsh(0.5 * (block + block.conj().T))
        else:
            out[atom] = np.stack([
                np.linalg.eigvalsh(0.5 * (ns[s, slot, :ldim, :ldim]
                                          + ns[s, slot, :ldim, :ldim].T))
                for s in range(ns.shape[0])])
    return out


def ns_block_from_orbitals(vectors, fillings) -> np.ndarray:
    """``sum_k f_k conj(v_k) v_k^T``: the ``ns`` block of filled orbitals.

    **The one place the orbital transpose of a seed is written.** ``vectors``
    is ``(ldim, norb)``, column ``k`` holding ``v_m = <Y_m|psi_k>`` on the
    code's real harmonics, and ``fillings`` is ``(norb,)``. The density matrix
    of the orbitals is ``rho = sum f v v^dagger``, and :func:`occupation_matrix`
    stores ``rho^T`` (it puts the conjugated projection on the first index), so
    the block is ``conj(v) v^T``. For a real ``v`` the two are the same; for a
    complex orbital the other order seeds ``tau^y`` and ``<L>`` with the
    opposite sign (CONVENTIONS.md (iv), S8).
    """
    v = np.asarray(vectors)
    f = np.asarray(fillings, dtype=float)
    if v.ndim == 1:
        v = v[:, None]
    return np.einsum("k,ak,bk->ab", f, np.conj(v), v)


def _orthonormal_orbitals(vectors, ldim, atom) -> np.ndarray:
    """``vectors`` as ``(ldim, norb)`` columns, refused unless orthonormal."""
    v = np.asarray(vectors)
    if v.ndim == 1:
        v = v[:, None]
    if v.shape[0] != ldim or v.shape[1] > ldim:
        raise ValueError(
            f"atom {atom}: the orbitals are columns of length {ldim}, one "
            f"coefficient per real harmonic of its l = {(ldim - 1) // 2} shell; "
            f"got {np.shape(vectors)}")
    gram = np.conj(v).T @ v
    if np.abs(gram - np.eye(v.shape[1])).max() > 1e-10:
        raise ValueError(f"atom {atom}: the seed orbitals are not orthonormal")
    return v


def seed_occupations(calculation, seeds, base=None) -> jnp.ndarray:
    """A starting ``ns`` with chosen orbital occupations on chosen atoms.

    ``seeds`` maps an atom index (from 0, the keys of
    ``SCFResult.hubbard_occupations``) to ``(majority, minority)`` or to
    ``(majority, minority, vectors)``.

    * **Two entries**: two sequences of ``ldim`` occupations between 0 and 1,
      in the order of the real harmonics of the manifold. For ``d`` that is
      ``(z2, -xz, -yz, x2-y2, xy)`` against the Cartesian functions: the two
      members of the ``m = 1`` pair carry a minus sign (CONVENTIONS.md (i)),
      which a diagonal seed does not see. The matrix of that atom becomes
      diagonal in that basis.
    * **Three entries**: ``vectors`` is an orthonormal set of orbitals, an
      ``(ldim, norb)`` array whose column ``k`` holds the coefficients
      ``<Y_m|psi_k>`` on the code's harmonics, and ``majority``/``minority`` are
      ``norb`` fillings, one per orbital. The block is
      :func:`ns_block_from_orbitals` of each channel. The orbitals may be complex
      (:func:`~defuqumat.hubbard.orbitals.doublet_seed`, a complex orbital along
      ``tau^y``), and **a complex orbital in a collinear run is refused by
      name**: the collinear occupation matrix is real (``new_ns`` keeps
      ``DBLE``), so its imaginary part would be dropped and the seed would be
      another state. The test is on the block, whose imaginary part is above
      1e-12, so a global phase on a real orbital passes.
      :func:`~defuqumat.hubbard.orbitals.complete_orbitals` completes a set to
      the whole shell.

    The majority occupations go on the atom's spin axis and the minority ones
    against it. Every other atom keeps ``base``, which defaults to
    ``calculation.starting_ns()``. Pass the result as ``starting_ns`` to
    ``run_scf`` or ``Calculator.get_scf``.

    **The axis is the atom's own, read from ``base``**: collinear, the channel
    with the larger trace is the majority one (up on a tie); spinor, the
    direction of the trace of the Pauli vector of the block, so a texture keeps
    its directions and only the orbital filling changes (the seed of a spiral
    project: five majority orbitals and one chosen minority orbital).
    An atom whose block carries no moment takes ``z``.

    This is the matrix the first Hubbard potential is built from, so it decides
    which of several DFT+U solutions the run finds: on FeO-like cells the
    symmetric start shares the minority electron over a degenerate pair, and a
    seed with it in one orbital finds an ordered state lower in energy. **The
    group of the run is not the seed's**: a seed that the group does not keep is
    averaged at the first iteration, and ``run_scf`` warns about it
    (:func:`~defuqumat.hubbard.orbitals.seed_residual`).
    ``Calculator.with_seed_group`` gives the calculator whose group keeps it.
    """
    setup = calculation.hubbard
    if setup is None:
        raise ValueError("seed_occupations needs a run with a Hubbard U")
    base = calculation.starting_ns() if base is None else base
    ns = np.array(base)
    if ns.shape[0] == 1:
        raise ValueError(
            "seed_occupations needs nspin = 2 or a spinor run: a majority and a "
            "minority filling mean nothing without a spin axis")
    unknown = set(seeds) - set(setup.atoms)
    if unknown:
        raise ValueError(
            f"atoms {sorted(unknown)} carry no Hubbard U; the atoms with one are "
            f"{list(setup.atoms)}")
    spinor = ns.shape[0] == 4
    if spinor:
        total, moment = (np.array(x) for x in spinor_ns_components(ns))
    for atom, seed in seeds.items():
        slot = setup.atoms.index(atom)
        ldim = setup.ldims[slot]
        if len(seed) == 3:
            majority, minority, vectors = seed
            vectors = _orthonormal_orbitals(vectors, ldim, atom)
            norb = vectors.shape[1]
        elif len(seed) == 2:
            majority, minority = seed
            vectors, norb = np.eye(ldim), ldim
        else:
            raise ValueError(
                f"atom {atom}: a seed is (majority, minority) or (majority, "
                "minority, vectors)")
        majority = np.asarray(majority, dtype=float)
        minority = np.asarray(minority, dtype=float)
        if majority.shape != (norb,) or minority.shape != (norb,):
            what = (f"one per orbital of its l = {(ldim - 1) // 2} shell"
                    if len(seed) == 2 else "one per seed orbital")
            raise ValueError(
                f"atom {atom}: give {norb} majority and {norb} minority "
                f"occupations, {what}")
        if np.any((majority < 0) | (majority > 1) | (minority < 0) | (minority > 1)):
            raise ValueError(f"atom {atom}: occupations must lie between 0 and 1")
        major = ns_block_from_orbitals(vectors, majority)
        minor = ns_block_from_orbitals(vectors, minority)
        if spinor:
            axis_trace = np.real(np.trace(moment[:, slot], axis1=-2, axis2=-1))
            length = np.linalg.norm(axis_trace)
            axis = axis_trace / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])
            if not np.iscomplexobj(total):
                total = total.astype(complex)
                moment = moment.astype(complex)
            total[slot] = 0.0
            moment[:, slot] = 0.0
            total[slot, :ldim, :ldim] = major + minor
            moment[:, slot, :ldim, :ldim] = axis[:, None, None] * (major - minor)
        else:
            imaginary = max(float(np.abs(np.imag(major)).max()),
                            float(np.abs(np.imag(minor)).max()))
            if imaginary > 1e-12:
                raise ValueError(
                    f"atom {atom}: a complex orbital in a collinear run (the "
                    f"imaginary part of its block is {imaginary:.3e}). The "
                    "collinear occupation matrix is real, so its imaginary part, "
                    "tau^y and the orbital moment, would be dropped and the run "
                    "would start from another state. Use a spinor run "
                    "(noncolin = .true.) for a complex orbital")
            up = np.trace(ns[0, slot]).real >= np.trace(ns[1, slot]).real
            ns[:, slot] = 0.0
            ns[0 if up else 1, slot, :ldim, :ldim] = np.real(major)
            ns[1 if up else 0, slot, :ldim, :ldim] = np.real(minor)
    if spinor:
        return spinor_ns_from_components(total, moment)
    return jnp.asarray(ns)
