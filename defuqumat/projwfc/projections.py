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
from defuqumat.projwfc.channels import AtomicChannel, projection_channels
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
    "PROJECTION_KINDS",
]


def calculation_channels(calculation) -> tuple[AtomicChannel, ...]:
    """The projection's label table for whichever spin regime this run is in.

    One function rather than the two lines repeated, because the labels and the
    *orbitals* have to agree column for column and they are built in different
    modules: a second copy of the regime test is how they come to disagree.
    """
    system = calculation.system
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

    def apply(self, proj0: jnp.ndarray) -> jnp.ndarray:
        """``(natomwfc, nbnd)`` complex in, ``(natomwfc, nbnd)`` real out."""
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
        out = jnp.sum(jnp.abs(work) ** 2, axis=0) / self.nsym
        if self.partner is None:
            return out
        return 0.5 * (out + out[self.partner])


def build_projection_symmetry(
    channels: tuple[AtomicChannel, ...], cell, structure, symmetries,
    domag: bool = False, kramers: bool = False,
    _time_reversed: str = "flip",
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
    """
    relativistic = any(channel.j is not None for channel in channels)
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
    spins = spin_rotations(cell, symmetries) if spinor else None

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
                weight = 1.0 if spins is None else np.conj(spins[s, sigma1, sigma])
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
    """
    system = calc.system
    noncolin = bool(system.noncolin)
    lspinorb = bool(getattr(system, "lspinorb", False))
    return build_atomic_projectors(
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
    )  # (nk, npol npwx, natomwfc)


def atomic_projections(
    calculation,
    wavefunctions: jnp.ndarray,
    kind: str = "ortho-atomic",
    symmetrize: bool = True,
) -> np.ndarray:
    """``(nspin, nk, natomwfc, nbnd)``: ``|<phi|S|psi>|^2``, symmetrised.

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
    if calculation.spiral:
        # Refused whatever ``symmetrize`` says. The orbitals are built on
        # ``basis_kpoints``, which for a spiral is the doubled list (k + q/2,
        # then k - q/2), so they have 2 nk rows against nk rows of states, and
        # each spinor component would have to be projected on the orbitals of
        # its own sphere, as ``angular_momentum.py`` splices them. The earlier
        # refusal fired only with symmetry on and sent the user to nosym,
        # which is the input that reached the mismatch (audit 2026-11-15,
        # ``hubbard-projwfc`` F2). The symmetrised form is a second missing
        # piece: the group average turns a spinor with the spatial rotation,
        # where a spin-space operation turns it about the spiral axis by q . f.
        raise NotImplementedError(
            "the atomic projections of a spin spiral are not implemented: the "
            "two spinor components live on the spheres of k + q/2 and k - q/2, "
            "and the projection on the orbitals of each sphere is not written. "
            "The site moments of a spiral are get_angular_momenta under nosym; "
            "a PDOS needs the commensurate supercell"
        )
    channels = calculation_channels(calculation)
    if not channels:
        raise ValueError(
            "none of the pseudopotentials carries an atomic orbital to project "
            "on -- projwave refuses the same way ('Cannot project on zero "
            "atomic wavefunctions')"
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
        and not system.noinv and kset.path_length is None
        and (is_reduced(kset) or (
            kset.grid is None and not covers_a_whole_grid(kset, system.cell)))
    )
    symmetry = (
        build_projection_symmetry(
            channels, system.cell, system.structure, calculation.symmetries,
            domag=domag,
        ) if symmetrize and calculation.use_symmetry
        else build_projection_symmetry(
            channels, system.cell, system.structure, None, kramers=True,
        ) if kramers else None
    )

    def one_kpoint(state):
        phi, psi = state
        proj0 = jnp.einsum("gi,bg->ib", jnp.conj(phi), psi)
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
    if calculation.memory_mode == "memory" and not calculation.spiral:
        per_k = int(np.prod(wavefunctions.shape[3:])) * max(1, len(channels)) * 16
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
    return out
