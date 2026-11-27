"""``<phi_i|S|psi_nk>``: the Kohn-Sham states on the pseudo-atomic basis.

``PP/src/projwfc.f90``'s ``projwave``. Everything a projected density of states
or a Löwdin charge is made of is this one matrix,

    proj0[i, n] = <phi_i| S |psi_n>,   proj[i, n] = |proj0[i, n]|^2

with ``phi`` the Löwdin-orthogonalised pseudo-atomic orbitals of the crystal.
The construction of ``phi`` is not repeated here -- it is
:func:`defuqumat.hubbard.projectors.build_atomic_projectors`, the same function
DFT+U's ``wfcU`` comes out of, because ``orthoUwfc`` and ``projwave`` build the
same object and having two of them is how they come to disagree.

**``S`` is applied even for** ``atomic`` **projectors.** ``projwave`` calls
``s_psi`` on ``wfcatom`` unconditionally, before it does anything else with it;
so does ``orthoUwfc``. This is the same silent trap P20 records, and it has the
same tell: with a norm-conserving dataset ``S`` is the identity and nothing
distinguishes the two, so a test on silicon cannot find it.

**The default projector set is** ``ortho-atomic``, because that is the *only*
one ``projwfc.x`` has -- it diagonalises ``O_ij = <phi_i|S|phi_j>`` over all
``natomwfc`` orbitals and projects onto ``O^{-1/2} S phi``. ``atomic`` and
``norm-atomic`` are offered here as well (they are ``pw.x``'s
``Hubbard_projectors`` choices), and they are a *different* decomposition: they
do not sum to one over a complete shell and their "spilling" is not
Sanchez-Portal's.

**Symmetrisation.** ``lsym = .true.`` is ``projwfc.x``'s default and it is not
cosmetic on a reduced k-set: what it averages is

    proj[i] = 1/nsym sum_S | sum_m' D^l_S[m', m] proj0[S(a), n, l, m'] |^2

(``sym_proj_k``), which is the group average of the *squared* projection, atom
index following ``irt`` and the ``m`` mixing given by the matrices that rotate
real spherical harmonics -- :func:`defuqumat.paw.symmetry.harmonic_rotations`,
which is this project's ``d_matrix``. Without it silicon's three ``p`` channels
come out unequal at a single k-point, exactly as ``becsum`` does (P12), and the
per-``m`` Löwdin charges are wrong while their sum is right.

Memory: the projector functions are ``(nk, npwx, natomwfc)`` complex, the same
shape and the same argument as DFT+U's ``wfcU``; the projections themselves are
``(nspin, nk, natomwfc, nbnd)`` real, which is negligible beside the
wavefunctions they are made from.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


from defuqumat.batching import k_chunks, map_k
from defuqumat.eager import compiled
from defuqumat.hubbard.projectors import build_atomic_projectors
from defuqumat.paw.symmetry import harmonic_rotations
from defuqumat.projwfc.channels import (
    AtomicChannel, averaged_spinor_channels, projection_channels,
)
from defuqumat.scf.streaming import is_host_store
from defuqumat.scf.whole_sphere import unfold_gamma_states
from defuqumat.system.kpoints import covers_a_whole_grid, is_reduced
from defuqumat.system.symmetry import atom_mapping, spin_rotations

#: How much of the atomic projector set memory mode builds at once, bytes: a
#: block of k-points whose ``npol npwx natomwfc`` columns come to about this,
#: rounded to the calculation's own k chunk. The build's transients are a few
#: times it.
PROJECTOR_BLOCK_BYTES = 16 * 2**20

__all__ = [
    "ProjectionSymmetry",
    "build_projection_symmetry",
    "atomic_projections",
    "calculation_channels",
    "spin_columns",
    "PROJECTION_KINDS",
]


def calculation_channels(calculation) -> tuple[AtomicChannel, ...]:
    """The projection's label table for whichever spin regime this run is in.

    One function rather than the two lines repeated, because the labels and the
    *orbitals* have to agree column for column and they are built in different
    modules: a second copy of the regime test is how they come to disagree.
    """
    system = calculation.system
    if getattr(calculation, "spiral", None) and getattr(system, "lspinorb", False):
        # A spiral is projected on the j-averaged up/down set whatever
        # ``lspinorb`` says (:func:`atomic_orbitals`), so its labels are that
        # set's, read off the same walk.
        return averaged_spinor_channels(calculation.pseudos, system.structure)
    return projection_channels(
        calculation.pseudos,
        system.structure,
        bool(system.noncolin),
        bool(getattr(system, "lspinorb", False)),
    )

#: The projector sets a projection can be made onto. ``projwfc.x`` has only the
#: first; the other two are ``pw.x``'s ``Hubbard_projectors`` spellings and
#: reach the same code path.
PROJECTION_KINDS = ("ortho-atomic", "atomic", "norm-atomic")


class ProjectionSymmetry(eqx.Module):
    """``sym_proj_k``, precomputed as a gather and a set of coefficients.

    ``indices[s, c, j]`` is the projection column that operation ``s`` draws on
    for output column ``c``, and ``coefficients[s, c, j]`` is ``D^l_s[m', m]``.
    Columns of a shell shorter than ``2 lmax + 1`` are padded with a zero
    coefficient, so every ``l`` runs through the same contraction and no shape
    depends on which shells a crystal happens to have (rule R7).
    """

    indices: jnp.ndarray  # (nsym, natomwfc, mmax), int
    coefficients: jnp.ndarray  # (nsym, natomwfc, mmax): real, or complex
    # on a spinor run, where the coefficient is ``D^l x conj(U)`` and ``mmax``
    # covers both spin halves of a shell, or, on a spin-orbit run, that
    # operator in the ``|j m_j>`` basis (``D^j``, ``2j+1`` columns).
    nsym: int = eqx.field(static=True)
    #: ``(natomwfc,)``: the column holding each column's Kramers partner
    #: (``m_j -> -m_j`` in the same ``j`` shell), or ``None``. Set on a
    #: nonmagnetic spin-orbit run only, where ``sym_proj_so`` averages the group
    #: and its product with time reversal; see :func:`build_projection_symmetry`.
    #: A magnetic run has ``None`` here and carries time reversal in the
    #: coefficients instead, as the ``-m_j`` row of each time-reversed operation.
    partner: jnp.ndarray | None = None

    def images(self, proj0: jnp.ndarray) -> jnp.ndarray:
        """``(nsym, natomwfc, nbnd)`` complex: the amplitudes under each operation.

        What :meth:`apply` squares and averages, returned, so that a bilinear
        other than ``|.|^2`` -- the spin components of a spinor column pair
        (``atomic_projections(components="spin")``) -- is formed from the
        rotated amplitudes before the average, as the trap on wedge sums asks.
        """
        # The sum over ``m'`` is walked rather than gathered in one go: the
        # gathered array would be (nsym, natomwfc, mmax, nbnd) complex, and
        # ``mmax`` steps of (nsym, natomwfc, nbnd) is the same arithmetic with
        # ``mmax`` times less of it resident.
        work = jnp.zeros(
            (self.nsym,) + proj0.shape, dtype=proj0.dtype
        )
        for j in range(self.indices.shape[-1]):
            work = work + (
                self.coefficients[:, :, j, None] * proj0[self.indices[:, :, j]]
            )
        return work

    def apply(self, proj0: jnp.ndarray) -> jnp.ndarray:
        """``(natomwfc, nbnd)`` complex in, ``(natomwfc, nbnd)`` real out."""
        out = jnp.sum(jnp.abs(self.images(proj0)) ** 2, axis=0) / self.nsym
        if self.partner is None:
            return out
        return 0.5 * (out + out[self.partner])


def build_projection_symmetry(
    channels: tuple[AtomicChannel, ...], cell, structure, symmetries,
    domag: bool = False, kramers: bool = False,
    _time_reversed: str = "flip", spin_rule: str = "rotate",
) -> ProjectionSymmetry | None:
    """The tables :class:`ProjectionSymmetry` contracts through.

    ``None`` when the group is trivial, in which case the symmetrisation is the
    identity and is skipped rather than multiplied out -- **unless**
    ``kramers`` asks for the Kramers average of a nonmagnetic spin-orbit run
    on a k-set halved by time reversal. ``sym_proj_so`` makes that average
    under ``lsym`` alone, for the identity as for any group, and on a P1
    crystal time reversal is what halved the grid, so the ``-k`` states it
    left out are the Kramers partners of the kept ones (audit 2026-11-20c
    #22). The tables are then the identity's, with the partner table.

    **The spinor branch is the same contraction on a longer index.** A
    noncollinear column without spin-orbit coupling is ``|l m> x |sigma>``, and
    the operator ``sym_proj_nc`` averages over is the tensor product
    ``D^l x U`` -- the harmonic rotation this function already builds, times the
    2x2 spinor rotation :func:`~defuqumat.system.symmetry.spin_rotations`
    validated in P82. So the shell's block grows from ``2l+1`` columns to
    ``2 (2l+1)``, in the order the orbitals are built (every ``m`` up, then
    every ``m`` down), the coefficients become complex, and nothing else about
    the contraction changes.

    **The spin factor is taken from** ``spin_rotations`` **rather than from**
    ``d_matrix_nc``, for the reason P82 gives about ``d_spin_ldau``, and here
    there is a second reason: ``d_matrix_nc`` is not consistent with itself.
    Its ``l = 0`` block is ``conjg(s_spin(n1, m1))`` where every ``l > 0`` block
    is ``s_spin(m1, n1)``, so the two differ by a conjugation of the spinor
    matrix, and a cell with only ``s`` channels cannot tell them apart. What
    pins the convention here is a property instead: on a closed grid the
    projection at ``S k`` must equal the rotated projection at ``k``, multiplet
    by multiplet (``tests/unit/test_spinor_projection_symmetry.py``).

    **Time reversal needs no index relabelling.** ``sym_proj_nc`` swaps the
    output column between the two spin halves by hand
    (``ind = 2 m - ind0 + 2 l + 1``); here that swap is already inside
    ``spin_rotations``, which carries ``i sigma_y D*`` for an operation that is
    a symmetry only with time reversal, and the conjugation the antiunitary
    half asks for is applied to the matrix rather than to the projection, which
    is the same thing under ``|.|^2``.

    **A spin-orbit column is the same operator in another basis** (``sym_proj_so``).
    The columns of a fully-relativistic shell are the spin-angle functions
    ``|l j m_j> = sum_{m sigma} M_j[m_j, (sigma, m)] |l m> |sigma>``, with
    ``M_j`` the ``(2j+1, 2 (2l+1))`` map :func:`~defuqumat.pseudo.atomic.
    _spin_angle_matrix` builds the orbitals with. A rotation acts on the product
    space as the ``D^l x conj(U)`` above, ``A_s[(sigma, m), (sigma1, m1)]``
    (output, input), and since it commutes with ``J^2`` the ``j`` subspace is
    invariant, so ``d_matrix_so``'s ``D^j`` is

        coefficients_s[m_j, m_j'] = ( conj(M_j) A_s M_j^T )[m_j, m_j']

    which is the representation ``d_matrix_so.f90`` builds too: it fits the
    ``l`` rotation of the complex harmonics from random points on a sphere,
    multiplies it by ``conj(find_u)`` and changes basis with its Clebsch-Gordan
    matrices ``Ul*C``; here the ``l`` rotation is the real-harmonic one already
    in hand and the basis change is ``M_j``. The block
    between the two ``j`` of one ``l``, ``conj(M_j) A_s M_j'^T``, has to vanish,
    and it vanishes only if the SU(2) convention of
    :func:`~defuqumat.system.symmetry.spin_rotations` and the complex-harmonic
    convention of ``rot_ylm`` and ``spinor`` agree; that is the test
    (``tests/unit/test_projwfc.py``), and it needs no ground state.

    **A nonmagnetic spin-orbit run also averages over time reversal**
    (``domag = False``, ``sym_proj_so``'s second pass): each column is averaged
    with its Kramers partner ``m_j -> -m_j``, which is what
    :attr:`ProjectionSymmetry.partner` carries. **A magnetic one does not**
    (``domag``): time reversal alone is not a symmetry, and an operation that is
    one only together with it contracts the row of ``-m_j`` of the unitary
    ``D^j`` instead (:func:`_spin_orbit_symmetry`). Measured on fcc nickel
    along z, (1,1,1) and (1,2,0) and on hcp cobalt along c, the wedge against
    the closed grid and against ``projwfc.x`` (``notes/incompat/I17-mag.md``).

    **``spin_rule = "scalar"`` is the spin space group of a spiral** (P203). An
    operation ``{S|f}`` with ``S q = q`` is a symmetry together with a
    laboratory spin rotation about ``z`` by ``q . f``, and on the amplitudes of
    the two spheres that rotation and the Bloch phase of the lattice vector to
    the image are phases of modulus one on each component. So the spin index
    is not acted on at all: the coefficient is ``D^l`` on each spin half and
    zero between the halves, the identity in place of ``conj(U)``. The
    diagonal blocks ``|c_up|^2``, ``|c_dn|^2`` complete with it as they stand;
    the cross block completes in the frame turned by ``q . tau`` at each atom,
    whose phase the caller puts on the amplitudes before the table
    (:func:`atomic_projections`), so the table itself carries no ``q``. The
    group of a spiral has no operation with ``t_rev`` and its columns no ``j``;
    either is refused here.
    """
    if spin_rule not in ("rotate", "scalar"):
        raise ValueError(f"unknown spin rule {spin_rule!r}; expected 'rotate' or 'scalar'")
    relativistic = any(channel.j is not None for channel in channels)
    if spin_rule == "scalar":
        if relativistic:
            raise ValueError("the scalar spin rule is for up/down columns, not |l j m_j>")
        if symmetries is not None and np.any(np.asarray(symmetries.t_rev_array()) != 0):
            raise ValueError(
                "the scalar spin rule is a spiral's spin space group, which has no "
                "operation with time reversal")
    trivial = symmetries is None or symmetries.nsym <= 1
    if not channels or (trivial and not (kramers and relativistic and not domag)):
        return None
    if symmetries is None:
        # ``setup.f90``'s ``nsym = 1``: the identity alone.
        from defuqumat.system.symmetry import Symmetries

        symmetries = Symmetries(rotations=(((1, 0, 0), (0, 1, 0), (0, 0, 1)),),
                                translations=((0.0, 0.0, 0.0),))

    spinor = any(channel.spinor for channel in channels)
    if relativistic and not all(channel.j is not None for channel in channels):
        raise ValueError("a projection mixes j-resolved and other columns")
    lmax = max(channel.l for channel in channels)
    rotations = harmonic_rotations(cell, symmetries, lmax)
    mapping = atom_mapping(cell, structure, symmetries)
    nsym = symmetries.nsym
    npol = 2 if spinor else 1
    mmax = npol * (2 * lmax + 1)
    spins = (spin_rotations(cell, symmetries)
             if spinor and spin_rule == "rotate" else None)

    # Where each (atom, wfc, l) shell starts among the columns, so that the
    # image shell can be found by its key rather than by ``sym_proj_k``'s linear
    # search for "the same atom, n and l with m = 1".
    # On a fully-relativistic dataset the two ``j`` of one ``l`` share ``wfc``
    # (``fill_nlmchi``'s ``n``), so ``j`` is part of the key.
    def key(channel, atom):
        return (atom, channel.wfc, channel.l, channel.j)

    first = {}
    for channel in channels:
        first.setdefault(key(channel, channel.atom), channel.index)

    if relativistic:
        return _spin_orbit_symmetry(
            channels, cell, symmetries, rotations, mapping, spins, first, key,
            mmax, domag, time_reversed=_time_reversed,
        )

    indices = np.zeros((nsym, len(channels), mmax), dtype=int)
    coefficients = np.zeros(
        (nsym, len(channels), mmax), dtype=complex if spinor else float
    )
    for channel in channels:
        block = rotations[channel.l]  # (nsym, 2l+1, 2l+1)
        width = 2 * channel.l + 1
        # ``s_z`` is +1/2 on the first half of a shell's columns and -1/2 on the
        # second, which is the order the orbitals themselves are built in.
        sigma = 0 if (channel.s_z is None or channel.s_z > 0.0) else 1
        for s in range(nsym):
            image = first[key(channel, int(mapping[s, channel.atom]))]
            for sigma1 in range(npol):
                # ``conj(U)`` rather than ``U``, and it is not a taste: the
                # harmonic factor is contracted on its *first* index, so what
                # multiplies the projection is ``D^T = D^{-1}`` -- the inverse
                # operation -- and the spin factor has to be the inverse of the
                # same operation, which for a unitary ``U`` contracted the same
                # way is ``conj(U)``, since ``conj(U)^T = U^dagger``. Measured,
                # not derived and hoped for: on nickel with its moment along a
                # three-fold axis the other three arrangements are wrong by
                # 2.1e-2 to 3.9e-2 electrons where this one is 1.1e-5.
                if spins is not None:
                    weight = np.conj(spins[s, sigma1, sigma])
                else:
                    # A scalar channel, or the spin space group of a spiral,
                    # where the spin index is not acted on.
                    weight = 1.0 if sigma1 == sigma else 0.0
                for m1 in range(width):
                    column = m1 + width * sigma1
                    indices[s, channel.index, column] = image + column
                    coefficients[s, channel.index, column] = (
                        block[s, m1, channel.m] * weight
                    )
            # The padding columns gather from the shell's own first index with a
            # zero weight: a valid index keeps the gather in bounds and the zero
            # keeps it out of the answer.
            indices[s, channel.index, npol * width :] = image

    return ProjectionSymmetry(
        indices=jnp.asarray(indices),
        coefficients=jnp.asarray(
            coefficients,
            dtype=cell.precision.complex if spinor else cell.precision.real,
        ),
        nsym=nsym,
    )


def _spin_orbit_symmetry(channels, cell, symmetries, rotations, mapping, spins,
                         first, key, mmax, domag,
                         time_reversed: str = "flip") -> ProjectionSymmetry:
    """The ``|j m_j>`` branch of :func:`build_projection_symmetry`.

    ``coefficients[s, c, j]`` multiplies ``proj0[image + j]`` for output column
    ``c``, as on the other branches: here it is ``conj(M_j) A_s M_j^T`` at
    ``[m_j(c), j]``, with ``A_s`` the noncollinear branch's ``D^l x conj(U)``.

    **An operation that is a symmetry only with time reversal** (``t_rev = 1``,
    a magnetic run) is ``sym_proj_so``'s other branch: the same ``D^j`` of the
    spatial operation, ``d_matrix_so``'s, which reads ``sr`` alone and so is
    unitary for every operation, contracted at the output column of the
    partner, ``ind = 2 jj + 2 - ind0`` (``m_j -> -m_j``), with no conjugation
    of the projection and no phase. The reason is ``T |j m_j> = eta |j, -m_j>``
    and ``T`` commuting with every rotation, so ``(R T)^{-1}`` sends the
    column to ``eta R^{-1} |j, -m_j>``, and ``|eta| = 1`` drops out of the
    modulus. The spin matrix is therefore the *unitary* ``U`` of the rotation
    here, not :func:`~defuqumat.system.symmetry.spin_rotations`'s
    ``i sigma_y U*``: pushed through ``conj(M_j) A M_j^T``, which conjugates one
    of the two ``M_j`` factors where an antiunitary operation needs the same
    conjugation on both, that matrix gives neither QE's operator nor a unitary
    one. ``time_reversed`` is a switch for the measured controls only
    (``"flip"`` is QE's rule; ``"unitary"`` treats the operation as unitary,
    ``"naive"`` puts ``i sigma_y U*`` through the unitary formula, ``"drop"``
    leaves the operation out of the average), never a user option.
    """
    # The imports are local: ``_spin_angle_matrix`` is the orbital builder's own
    # map, reused so that the columns and their rotation cannot disagree.
    from defuqumat.pseudo.atomic import _spin_angle_matrix
    from defuqumat.system.symmetry import Symmetries, spin_rotations

    t_rev = np.asarray(symmetries.t_rev_array()) == 1
    if time_reversed not in ("flip", "unitary", "naive", "drop"):
        raise ValueError(f"unknown time_reversed rule {time_reversed!r}")
    if np.any(t_rev) and not domag:
        # A group with time-reversed operations is a magnetic run's
        # (``magnetic_symmetries`` is built only under ``domag``), and the
        # Kramers average of the nonmagnetic branch on top of the ``-m_j`` row
        # would be a silently wrong projection, so a caller that left ``domag``
        # at its default is stopped here rather than given both.
        raise ValueError(
            "the group has operations that need time reversal, which only a "
            "magnetic run has: pass domag=True"
        )
    if np.any(t_rev) and time_reversed != "naive":
        # ``d_matrix_so``'s ``find_u(sr)``: the SU(2) of the spatial operation,
        # whether or not it needs time reversal to be a symmetry.
        spins = spin_rotations(cell, Symmetries(
            rotations=symmetries.rotations,
            translations=symmetries.translations,
        ))
    nsym = symmetries.nsym
    kept = np.arange(nsym)
    if time_reversed == "drop":
        kept = np.flatnonzero(~t_rev)
    indices = np.zeros((nsym, len(channels), mmax), dtype=int)
    coefficients = np.zeros((nsym, len(channels), mmax), dtype=complex)
    partner = np.arange(len(channels))
    cache = {}
    for channel in channels:
        l, j = channel.l, channel.j
        if (l, j) not in cache:
            matrix = _spin_angle_matrix(l, j)  # (2j+1, 2, 2l+1)
            width = 2 * l + 1
            flat = matrix.reshape(matrix.shape[0], 2 * width)  # sigma-major
            # A_s[(sigma, m), (sigma1, m1)] = D^l_s[m1, m] conj(U_s[sigma1, sigma])
            a = np.einsum("sqp,snm->spmqn", np.conj(spins), rotations[l])
            a = a.reshape(nsym, 2 * width, 2 * width)
            cache[(l, j)] = np.einsum(
                "ca,sab,db->scd", np.conj(flat), a, flat
            )  # (nsym, 2j+1, 2j+1): (output m_j, input m_j)
        block = cache[(l, j)]
        size = block.shape[-1]
        if not 0 <= channel.m < size:
            raise ValueError(f"column {channel} is outside its j = {j} shell")
        start = first[key(channel, channel.atom)]
        # Columns are built in increasing m_j, so the partner of the ``ind``-th
        # is the ``(2j - ind)``-th: QE's ``ind = 2 jj + 2 - ind0``, 1-based.
        partner[channel.index] = start + size - 1 - channel.m
        for s in range(nsym):
            image = first[key(channel, int(mapping[s, channel.atom]))]
            indices[s, channel.index, :size] = image + np.arange(size)
            indices[s, channel.index, size:] = image
            row = channel.m
            if t_rev[s] and time_reversed == "flip":
                # ``sym_proj_so``: ``IF (t_rev(isym) == 1) ind = 2*jj + 2 - ind0``.
                row = size - 1 - channel.m
            coefficients[s, channel.index, :size] = block[s, row]
    if len(kept) < nsym:
        indices, coefficients = indices[kept], coefficients[kept]
    return ProjectionSymmetry(
        indices=jnp.asarray(indices),
        coefficients=jnp.asarray(coefficients, dtype=cell.precision.complex),
        nsym=len(kept),
        partner=None if domag else jnp.asarray(partner),
    )


def atomic_orbitals(calc, kind: str = "ortho-atomic") -> jnp.ndarray:
    """``(nk, npol npwx, natomwfc)``: the atomic orbitals of ``calc`` at its k-points.

    Orthonormalised as ``kind`` says (``"ortho-atomic"`` is Loewdin's), with the
    overlap ``S`` of the run. What :func:`atomic_projections` projects on, kept
    as a function so that a consumer which wants the orbitals themselves (the
    kernel polynomial PDOS, :mod:`defuqumat.kpm.traces`) uses the same ones.

    **The columns are ``chi = S phi``, not ``phi``** (QE's ``wfcU``, ``swfcatom``
    of ``projwfc.x``): ``phi`` the orbitals orthonormalised in the ``S`` metric,
    ``phi^dagger S phi = 1`` for ``"ortho-atomic"``, and ``chi`` holds the
    ``S`` already. So a projection is the plain product ``<chi|psi> =
    <phi|S|psi>`` with no further ``S``, which is what :func:`atomic_projections`
    takes, and the Gram matrix of the columns is ``chi^dagger S^-1 chi = 1``
    (``chi^dagger chi`` is not one on an ultrasoft or PAW dataset). A consumer
    that needs ``phi`` itself, or ``S^(1/2) phi``, applies ``S^-1`` or
    ``S^(-1/2)`` to these columns (:func:`~defuqumat.kpm.overlap.half_inverse_vectors`,
    P204). With a norm-conserving dataset ``S = 1`` and the two are the same.

    **A spin spiral's set is spliced from its two spheres** (P203). The orbitals
    are built on the doubled list, row ``ik`` at ``k + q/2`` and row ``nk + ik``
    at ``k - q/2``, each a whole up/down spinor set, and the up half of row
    ``ik`` is laid beside the down half of row ``nk + ik``: the up component of
    a spiral state lives on the first sphere and the down one on the second.
    It is :meth:`~defuqumat.scf.driver.Calculation._build_hubbard_projectors`'
    splice for ``wfcU``, so the result has the shape of a state, ``(nk, 2 npwx,
    natomwfc)``. The Löwdin overlap of an up/down set is block diagonal in
    spin, so each half is orthonormalised on its own sphere, with ``S`` there
    on an ultrasoft or PAW dataset; that needs ``S`` diagonal in spin, checked
    by :meth:`~defuqumat.scf.driver.Calculation.require_spin_diagonal_overlap`.
    A fully relativistic dataset (``soc_scale = 0``) is built on the
    j-averaged up/down set, never on ``|l j m_j>``, whose columns mix the two
    components that sit on two spheres. The build holds ``2 nk`` rows before the
    splice, twice the spliced set.
    """
    system = calc.system
    noncolin = bool(system.noncolin)
    lspinorb = bool(getattr(system, "lspinorb", False))
    spiral = bool(getattr(calc, "spiral", None))
    if spiral:
        calc.require_spin_diagonal_overlap("a projection on atomic orbitals")
        lspinorb = False  # the j-averaged up/down set, whatever the run says
    orbitals = build_atomic_projectors(
        calc.pseudos,
        system.structure,
        system.cell,
        calc.basis.smooth,
        calc.basis.planewaves,
        calc.basis_kpoints,
        # ``s_psi`` written against the projectors alone, exactly as the
        # Hubbard projectors reach it -- there is no Hamiltonian in a
        # projection. The spinor branch is a **different operator** and not
        # the same one on a longer vector: ``_spinor_overlap`` carries
        # ``qq_so``, whose off-diagonal spin blocks are exactly what tells
        # the two ``j`` channels apart, so contracting each component
        # against the scalar ``qq`` would give the j-averaged overlap.
        # ``Calculation._build_hubbard_projectors`` picks between them the
        # same way, on ``self.noncolin``.
        calc._spinor_overlap if noncolin else calc._overlap,
        kind=kind,
        noncolin=noncolin,
        # ``atomic_wfc_nc_proj``'s ``starting_spin_angle = .TRUE.``: the
        # projection is onto the spin-angle functions themselves, where the
        # SCF and DFT+U start from the j-averaged up/down set. Without
        # spin-orbit coupling the two coincide -- there is no j to average.
        spinor_basis="jmj" if lspinorb else "updown",
    )  # (nk, npol npwx, natomwfc); (2 nk, 2 npwx, natomwfc) for a spiral
    labels = len(calculation_channels(calc))
    if orbitals.shape[-1] != labels:
        # The labels and the orbitals come from two walks over the datasets
        # (``calculation_channels`` and the builder), which must agree column
        # for column; a spiral on a fully relativistic dataset is where they
        # could part, the builder told ``lspinorb = False`` above.
        raise AssertionError(
            f"{orbitals.shape[-1]} atomic orbitals for {labels} channel labels")
    if not spiral:
        return orbitals
    nk = calc.system.kpoints.nk
    npwx = calc.basis.planewaves.npwx
    if orbitals.shape[0] != 2 * nk:
        raise AssertionError(
            f"a spiral's orbitals have {orbitals.shape[0]} rows for {nk} "
            "k-points; the doubled list has 2 nk")
    return jnp.concatenate([orbitals[:nk, :npwx], orbitals[nk:, npwx:]], axis=1)


def atomic_projections(
    calculation,
    wavefunctions: jnp.ndarray,
    kind: str = "ortho-atomic",
    symmetrize: bool = True,
    components: str = "weights",
    _wrong_rule: str | None = None,
) -> np.ndarray:
    """``(nspin, nk, natomwfc, nbnd)``: ``|<phi|S|psi>|^2``, symmetrised.

    ``components = "spin"`` returns ``(4, nk, nproj, nbnd)`` real instead, the
    four components ``(n, s_x, s_y, s_z)`` of each spatial orbital of a
    noncollinear run without spin-orbit coupling, ``nproj = natomwfc / 2``,
    the columns in the order of the up labels (:func:`spin_columns`). With
    ``c_up``, ``c_dn`` the amplitudes on the up and down column of the orbital,
    ``n = |c_up|^2 + |c_dn|^2``, ``s_z = |c_up|^2 - |c_dn|^2`` and
    ``s_x + i s_y = 2 conj(c_up) c_dn``, so a pure spinor has ``|s| = n``.
    **On a spin spiral the transverse pair is the one in the frame turned by**
    ``q . tau`` **at the atom**, ``tau`` its stored position: the cross block of
    the home cell times ``exp(+2 pi i q . tau)`` (``q``, ``tau`` crystal), which
    is the same in every cell of the spiral, where the laboratory cross block
    turns by ``exp(-2 pi i q . R)`` from the home cell to the cell at ``R``. It
    is the per-orbital form of the ``m'_+ = m_+ exp(i q . r)`` the SCF holds.
    The phase goes on the amplitudes, ``exp(-i sigma pi q . tau)`` on a column
    of spin ``sigma = +-1``, before the group average, so the wedge of the
    spin space group completes with the scalar table
    (:func:`build_projection_symmetry`'s ``spin_rule = "scalar"``).

    ``_wrong_rule`` is a switch for the measured controls of P203 only, never a
    user option: ``"rotate"`` (the spiral's wedge completed with ``D^l x
    conj(U)``), ``"no-turn"`` (no phase), ``"minus"`` (the phase with the other
    sign) and ``"unit-D"`` (``D^l`` replaced by the identity).

    ``wavefunctions`` is ``(nspin, nk, nbnd, npwx)`` -- an
    :class:`~defuqumat.scf.driver.SCFResult`'s or an NSCF run's, on the k-points
    ``calculation`` was built with. Nothing is diagonalised here: ``projwfc.x``
    reads the states a ``pw.x`` run left behind and so does this.

    ``symmetrize`` asks for ``sym_proj_k``'s average over the point group, and
    it is **and**-ed with :attr:`~defuqumat.scf.driver.Calculation.use_symmetry`:
    a run that set ``nosym`` did not use those operations, so averaging over
    them here averages a quantity the states do not share. ``projwfc.x`` gets
    this for free -- it reaches ``sym_proj_k`` through ``nsym``, which
    ``setup.f90`` has already collapsed to 1 -- and this code has the group
    whole beside a switch, so it has to make the test. It is the shape of the
    ``dielectric_tensor``-symmetrising-a-``nosym``-run defect ``PLAN.md`` P28b
    found, in a second place; the failure is silent both times, because an
    average over the wrong group is still a smooth, normalised, plausible
    projection.

    **The one average the switch does not remove** is the Kramers average of a
    nonmagnetic spin-orbit run on a k-set halved by time reversal, which
    ``sym_proj_so`` makes for the identity as for any group. Time reversal is a
    symmetry of every nonmagnetic run, ``nosym`` or not, and it is what halved
    the grid of a P1 crystal. Measured on three iodine atoms in a P1 cell at
    3x3x3 (14 of 27 points): the wedge's ``m_j`` Loewdin charges differed from
    their ``-m_j`` partners by 1.6e-2 and from the whole grid by 7.9e-3; with
    the average, by 4.1e-9 from the whole grid (audit 2026-11-20c #22).
    """
    if kind not in PROJECTION_KINDS:
        raise ValueError(
            f"unknown projector set {kind!r}; expected one of {PROJECTION_KINDS}"
        )
    # ``<phi|S|psi>`` below is a plain sum over the k + G list, which on a
    # half sphere puts a Loewdin charge at roughly a quarter of its value; the
    # states and the projectors are therefore put on the whole sphere first,
    # where that sum is the ``2 Re(sum) - G0`` one by construction
    # (:mod:`defuqumat.scf.whole_sphere`).
    calculation, wavefunctions = unfold_gamma_states(calculation, wavefunctions)
    system = calculation.system
    noncolin = bool(system.noncolin)
    lspinorb = bool(getattr(system, "lspinorb", False))
    domag = bool(getattr(system, "domag", False))
    # A magnetic spin-orbit run is symmetrised too: ``sym_proj_so``'s ``domag``
    # branch, no Kramers average and the ``m_j -> -m_j`` row under an operation
    # that needs time reversal (:func:`_spin_orbit_symmetry`). Measured on fcc
    # nickel with the moment along z, (1,1,1) and (1,2,0) and on hcp cobalt
    # along c (time-reversed operations that exchange the two atoms), the wedge
    # against the closed grid and against ``projwfc.x``'s own symmetrised wedge
    # (norm-conserving, ultrasoft and PAW), ``notes/incompat/I17-mag.md``. It
    # was refused here until 2026-11-27.
    flips = getattr(calculation.symmetries, "spin_flip", False)
    if calculation.use_symmetry and flips and system.nspin == 2:
        # Refused whatever ``symmetrize`` says (P185): the wedge weights already
        # count the flipped images, whose up channel is the down channel of the
        # point kept, so a per-spin sum on the wedge is wrong before any group
        # average. Measured through ``run_pdos`` on the rutile toy: the per-spin
        # PDOS of the flipped run differed from the unflipped run by 11.1 of a
        # largest 20.3 states/Ry. The facade refuses ``get_pdos`` on such a run
        # (``SPIN_FLIP_AWARE``); this is the same refusal for a direct call.
        raise NotImplementedError(
            "atomic projections are not implemented on a collinear group whose "
            "operations swap the spins (use_spinflip = .true.): the per-spin "
            "sum on the reduced k-set would need the two channels swapped at "
            "the flipped images. Run with use_spinflip = .false., which loses "
            "only k-points"
        )
    if components not in ("weights", "spin"):
        raise ValueError(
            f"unknown components {components!r}; expected 'weights' or 'spin'")
    channels = calculation_channels(calculation)
    if not channels:
        raise ValueError(
            "none of the pseudopotentials carries an atomic orbital to project "
            "on -- projwave refuses the same way ('Cannot project on zero "
            "atomic wavefunctions')"
        )
    spiral = bool(calculation.spiral)
    grouped = bool(symmetrize and calculation.use_symmetry)
    if components == "spin":
        up, down = spin_columns(channels)
        if not spiral and (grouped or is_reduced(system.kpoints)):
            # Stage 3b of P203 with symmetry: the operations of an ordinary
            # magnetic group that need time reversal act on the cross block
            # through ``spin_rotations``' ``i sigma_y U*``, and the
            # conjugation that goes with them on a bilinear is not checked.
            # Refused where a group average is taken or the k-set is a wedge
            # (whose sum is incomplete without one); the components of each
            # state, unsymmetrised on a set that is not reduced (a band path),
            # are exact whatever the group.
            raise NotImplementedError(
                "the spin components of the projections of a noncollinear run "
                "that is not a spin spiral are not completed on a reduced k-set: "
                "the group average of the transverse spin under a magnetic group "
                "with time-reversed operations is not checked. They run on the "
                "whole k-mesh (nosym = .true.) and, unsymmetrised, on a k-set "
                "that is not reduced (a band path). The PDOS along z "
                "(spin_axis='z') runs on the wedge"
            )

    def build(calc):
        return atomic_orbitals(calc, kind)

    # The Kramers average of a nonmagnetic spin-orbit run whose group is not
    # used -- the identity alone, or ``nosym`` -- on a k-set time reversal
    # halved: ``sym_proj_so`` makes it under ``lsym`` for any group, and the
    # ``-k`` states the wedge left out are the partners of the kept ones
    # (audit 2026-11-20c #22). The k-set test is the driver's for the Kramers
    # average of ``ns`` (audit 2026-11-20 #14, 2026-11-20b #10): the
    # recorded flag, or an explicit list that is not a whole grid. Not under
    # ``noinv``, where time reversal reduces nothing, and not on a band path,
    # whose projections are read point by point. With the group in use this
    # is already in the group average (``partner``).
    kset = system.kpoints
    kramers = bool(
        symmetrize and lspinorb and not domag and not calculation.use_symmetry
        and not calculation.spiral and not system.noinv and kset.path_length is None
        and (is_reduced(kset) or (
            kset.grid is None and not covers_a_whole_grid(kset, system.cell)))
    )
    symmetry = (
        build_projection_symmetry(
            channels, system.cell, system.structure, calculation.symmetries,
            domag=domag,
            # The spin space group of a spiral (P155): the spin index is not
            # acted on, see :func:`build_projection_symmetry`.
            spin_rule=("rotate" if _wrong_rule == "rotate" else "scalar")
            if spiral else "rotate",
        ) if grouped
        else build_projection_symmetry(
            channels, system.cell, system.structure, None, kramers=True,
        ) if kramers else None
    )
    if _wrong_rule not in (None, "rotate", "no-turn", "minus", "unit-D"):
        raise ValueError(f"unknown wrong rule {_wrong_rule!r}")
    if _wrong_rule == "unit-D" and symmetry is not None:
        # The atoms permuted and ``D^l`` replaced by the identity: the column
        # of the same ``m`` and spin on the image atom.
        target = np.array([c.m + (2 * c.l + 1) * (0 if c.s_z is None or c.s_z > 0 else 1)
                           for c in channels])
        unit = (np.arange(symmetry.indices.shape[-1])[None, :] == target[:, None])
        symmetry = eqx.tree_at(lambda t: t.coefficients, symmetry, jnp.asarray(
            np.broadcast_to(unit, symmetry.coefficients.shape),
            dtype=symmetry.coefficients.dtype))
    phase = None
    if components == "spin" and spiral and _wrong_rule != "no-turn":
        # ``exp(-i sigma pi q . tau)`` per column, ``tau`` the stored position
        # and not folded into the cell: a folded one puts ``exp(i q . R)`` on
        # the turned cross block. Built once on the host.
        q = np.asarray(system.spiral_q, dtype=float)
        tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
        sigma = np.array([1.0 if c.s_z > 0.0 else -1.0 for c in channels])
        atoms = np.array([c.atom for c in channels])
        sense = 1.0 if _wrong_rule == "minus" else -1.0
        phase = jnp.asarray(np.exp(sense * 1j * np.pi * sigma * (tau[atoms] @ q)),
                            dtype=system.cell.precision.complex)
    if components == "spin":
        up_index, down_index = jnp.asarray(up), jnp.asarray(down)

    def one_kpoint(state):
        phi, psi = state
        proj0 = jnp.einsum("gi,bg->ib", jnp.conj(phi), psi)
        if components == "spin":
            if phase is not None:
                proj0 = phase[:, None] * proj0
            work = proj0[None] if symmetry is None else symmetry.images(proj0)
            u, d = work[:, up_index], work[:, down_index]
            cross = 2.0 * jnp.conj(u) * d
            n_up, n_down = jnp.abs(u) ** 2, jnp.abs(d) ** 2
            return jnp.stack([
                jnp.mean(n_up + n_down, axis=0),
                jnp.mean(jnp.real(cross), axis=0),
                jnp.mean(jnp.imag(cross), axis=0),
                jnp.mean(n_up - n_down, axis=0),
            ])
        if symmetry is None:
            return jnp.abs(proj0) ** 2
        return symmetry.apply(proj0)

    # **In memory mode the projectors are built a block of k-points at a time**,
    # on the block's own row-subset calculation, and the block's states are
    # projected before the next is built. Whole, they are ``nk npol npwx
    # natomwfc`` complex with the orthonormalisation's copies beside them: on
    # eight-atom Si at 20 Ry and 216 k-points that took the card from the SCF's
    # 59.0 MB to 645.6 MB, for an 86 MB store. Each k-point's set is its own
    # arithmetic -- ``orthoUwfc`` orthonormalises per k -- so the blocks are the
    # whole build to round-off. Speed mode keeps the one-shot build.
    wavefunctions = (wavefunctions if is_host_store(wavefunctions)
                     else jnp.asarray(wavefunctions))
    nspin, nk = wavefunctions.shape[:2]
    if calculation.memory_mode == "memory":
        per_k = int(np.prod(wavefunctions.shape[3:])) * max(1, len(channels)) * 16
        if calculation.spiral:
            # The build of a spiral's block holds ``2 nk_block`` rows of
            # ``2 npwx`` before the splice (:func:`atomic_orbitals`), twice
            # the spliced set this size counts.
            per_k *= 2
        batch = max(1, calculation.k_batch or 1)
        block = batch * max(1, PROJECTOR_BLOCK_BYTES // max(1, per_k * batch))
        blocks = k_chunks(nk, block)
    else:
        blocks = [(np.arange(nk), nk)]

    def upload(states, rows, whole):
        if is_host_store(wavefunctions):
            return jax.device_put(np.ascontiguousarray(states[rows]))
        return states if whole else states[jnp.asarray(rows)]

    out = None
    for rows, live in blocks:
        whole = live == nk and len(rows) == nk
        projectors = build(calculation if whole else calculation.at_rows(rows))
        for spin, states in enumerate(wavefunctions):
            # The k axis walked by the calculation's own batching dial inside
            # the block -- the same shape ``sum_band`` has (rule R6).
            # Outside any trace, with a new closure at every call, so compiled
            # by its structure (:mod:`defuqumat.eager`).
            chunk = np.asarray(compiled(
                lambda xs: map_k(one_kpoint, xs, batch=calculation.k_batch),
                (projectors, upload(states, rows, whole))))
            if out is None:
                out = np.empty((nspin, nk) + chunk.shape[1:], chunk.dtype)
            out[spin, rows[:live]] = chunk[:live]
        del projectors
    if components == "spin":
        # (1, nk, 4, nproj, nbnd) -> (4, nk, nproj, nbnd)
        return np.moveaxis(out[0], 1, 0)
    return out


def spin_columns(channels) -> tuple[np.ndarray, np.ndarray]:
    """The up and the down column of each spatial orbital, in the up labels' order.

    ``fill_nlmchi``'s noncollinear branch, and the averaged set of a spiral
    (:func:`~defuqumat.projwfc.channels.averaged_spinor_channels`), emit every
    ``m`` of a shell up and then every ``m`` down; the order is checked, as
    :func:`~defuqumat.workflows.pdos.split_spin_columns` checks it, rather than
    assumed. A table without up/down labels (collinear, or ``|l j m_j>``) has
    no spin components and is refused.
    """
    if not channels or not all(c.s_z is not None for c in channels):
        raise ValueError(
            "spin components need the up/down columns of a noncollinear run "
            "without spin-orbit coupling; a |l j m_j> column has no spin axis")
    up = [c for c in channels if c.s_z > 0.0]
    down = [c for c in channels if c.s_z < 0.0]
    if len(up) != len(down) or any(
            (a.atom, a.wfc, a.l, a.m) != (b.atom, b.wfc, b.l, b.m)
            for a, b in zip(up, down)):
        raise ValueError("the up and down columns are not in the same order")
    return (np.array([c.index for c in up], dtype=int),
            np.array([c.index for c in down], dtype=int))
