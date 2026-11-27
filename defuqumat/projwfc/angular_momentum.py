"""``<L>``, ``<S>`` and ``<J>`` per atom: where the orbital moment actually sits.

Elk's tasks 15 and 16 (``writelsj.f90``, ``dmatls.f90``, ``gendmat.f90``).
``pw.x`` has the *cell's* orbital magnetization by the modern theory
(``PW/src/orbm_kubo.f90``, reached by ``lorbm``) and nothing resolved by atom,
so this is the site decomposition rather than a second route to the same number.

The construction is one site density matrix per atom and per shell,

    rho^a_{(m s),(m' s')} = sum_{n k} wg_{nk} c^a_{m s,nk} conj(c^a_{m' s',nk}),
    c^a_{m s,nk} = <phi^a_m | S | psi_{nk}>^s,

and then the two expectation values ``dmatls`` takes of it,

    <L_i> = sum_s Tr_m ( L_i rho_{ss} ),      <S_i> = (1/2) sum_m Tr_s ( sigma_i rho_{mm} ),

with ``J = L + S``. Everything before the traces already existed: the orbitals
are :func:`defuqumat.hubbard.projectors.build_atomic_projectors`'s -- the same
Löwdin-orthogonalised set ``projwfc.x`` projects on and DFT+U measures its
occupations with -- and ``S`` is the calculation's own overlap operator.

**``L`` has to be written in the basis the code actually uses, and that is the
real one.** ``L_z`` is diagonal on ``Y_lm`` and is not diagonal on the real
harmonics ``ylmr2`` builds, so the matrices come from conjugating the complex
ones with ``rot_ylm`` -- the unitary
:mod:`defuqumat.pseudo.spinorbit` already builds for ``fcoef``:

    L^real = A^T L^complex conj(A),   A = rot_ylm restricted to the shell.

The result is purely imaginary and antisymmetric, which is not a convention but
a consequence -- ``L`` is Hermitian and the real harmonics are real -- and is
therefore the cheapest test that the transform is right. ``[L_x, L_y] = i L_z``
is the other one.

**What the three spin regimes contribute.** ``nspin = 1`` has no spin structure
in the wavefunction at all, so ``<S>`` is identically zero and the weights carry
the factor of two; ``nspin = 2`` fills the two diagonal spin blocks from the two
channels and has no cross terms, so ``<S>`` is ``(n_up - n_down)/2`` along the
quantisation axis; ``nspin = 4`` fills the whole ``2 x 2``, which is the only
regime where ``<S>`` can point anywhere. **``<L>`` is quenched to zero without
spin-orbit coupling** -- there is nothing in a scalar-relativistic Hamiltonian
to lock the orbital moment to the lattice, and the states can be chosen real --
so a vanishing ``<L>`` on a collinear magnet is the headline check here, in the
"vanishes pointwise" style of P47's silicon curvature, rather than a tolerance
someone chose.

**A projector expectation value is not a muffin-tin one, and the difference is
definitional.** Elk integrates over a sphere of a stated radius; this projects
onto an orbital set. They are the same kind of quantity in the sense Löwdin and
muffin-tin charges are the same kind of quantity, and they do not agree
digit for digit for the same reason. Trends, sum rules and the analytic limits
are what this is validated on; a comparison against Elk's number is a comparison
of two decompositions.

**A symmetry-reduced k-set is completed rather than refused** (P82), and the
rule depends on the regime: on a magnetic ``nspin = 4`` run ``<L>`` and
``<S>`` are axial vectors averaged over the magnetic group, and on a
nonmagnetic one a wedge cut with ``k -> -k`` is completed to the exact zero
Kramers pairing gives both; at ``nspin = 1, 2`` ``<S_z>`` is a site scalar the
group permutes, and ``<L>`` on a wedge cut with ``k -> -k`` is completed to
the exact zero time reversal in each channel gives it (:func:`_symmetrise_axial`
has the argument).

**A fully-relativistic ultrasoft or PAW dataset is decomposed on the
spin-angle functions** ``|l j m_j>`` (:func:`_spin_angle_projectors`), the set
``projwfc.x`` projects on (``atomic_wfc_nc_proj``), orthonormalised against the
*spinor* overlap ``_spinor_overlap``, whose off-diagonal spin blocks are
``qq_so``. Applying the scalar ``S`` to each component, which is what the
``(m, spin)`` route above does, gives the ``j``-averaged metric and is wrong
there; doubling the scalar set into up and down spinors against the right
metric is wrong too, because such a file carries the two ``j`` of a shell as two
``PP_CHI`` entries and the doubling has ``4(2l+1)`` columns where the shell has
``2(2l+1)`` states (22 against 12 on ``Pt.rel-pz-n-rrkjus``). So the basis is
kept and the **operators are transformed**: with ``M`` the spin-angle matrix
(:func:`defuqumat.pseudo.atomic._spin_angle_matrix`) that writes each column
as ``sum_{s m} M[c, s, m] |Y_m> |s>``,

    L_i^{jmj} = M^* (L_i x 1) M^T,     S_i^{jmj} = M^* (1 x sigma_i / 2) M^T,

over the two ``j`` shells of one ``(atom, l)`` pair together, and
``<O> = Tr(O^{jmj} rho)``. The site charge is then ``Tr rho``, which is
``projwfc.x``'s Löwdin charge column for column. **One approximation is made,
and it is the cross-``j`` block**: ``L`` and ``S`` separately connect
``j = l - 1/2`` to ``j = l + 1/2`` at equal ``m_j``, and the matrix element
carries the overlap of the two shells' radial functions, which differ on a
fully-relativistic file and are taken as one here (``J = L + S`` is diagonal in
``j`` and does not need it). The fully-relativistic **norm-conserving** route
keeps the ``(m, spin)`` set it was validated on (nickel's 0.0365).

Memory: the orbitals are ``(nk, npwx, natomwfc)`` complex, the same array a
projected density of states or a Hubbard ``U`` already holds, and in memory mode
they are built a block of k-points at a time on the block's own rows, as the
projected density of states builds them (:func:`_projection_blocks`); the
coefficients ``<phi|S|psi>`` are ``(nk, nbnd, natomwfc)`` on the host and the
site matrices ``(natom, nshell, 2l+1, 2, 2l+1, 2)``, which is nothing. On the
spin-angle route the set is ``(nk, 2 npwx, natomwfc)`` with the spinor
``natomwfc = sum (2j+1)``, which is what the ``j``-resolved projected density
of states holds, and the site matrix ``(natomwfc, natomwfc)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from defuqumat.pseudo.spinorbit import LMAXX, rot_ylm
from defuqumat.scf.streaming import is_host_store
from defuqumat.scf.whole_sphere import unfold_gamma_states

__all__ = [
    "SiteAngularMomentum",
    "AtomicMoments",
    "angular_momenta",
    "orbital_matrices",
    "spin_angle_operators",
    "PAULI",
]

#: ``sigma_x``, ``sigma_y``, ``sigma_z``, in the order the vectors are reported.
PAULI = np.array([
    [[0.0, 1.0], [1.0, 0.0]],
    [[0.0, -1.0j], [1.0j, 0.0]],
    [[1.0, 0.0], [0.0, -1.0]],
], dtype=complex)


def orbital_matrices(l: int) -> np.ndarray:
    """``(3, 2l+1, 2l+1)``: ``L_x``, ``L_y``, ``L_z`` on QE's real harmonics.

    In units of ``hbar``. Built by conjugating the complex-basis matrices with
    :func:`defuqumat.pseudo.spinorbit.rot_ylm`, so the ordering of the ``m``
    index is ``ylmr2``'s -- ``m = 0`` first, then the cosine and sine of each
    ``|m|`` -- which is the ordering
    :func:`defuqumat.projwfc.channels.projection_channels` labels.
    """
    if l < 0 or l > LMAXX:
        raise ValueError(f"l must be in 0..{LMAXX}, got {l}")
    size = 2 * l + 1
    if l == 0:
        return np.zeros((3, 1, 1), dtype=complex)

    m = np.arange(-l, l + 1)
    lz = np.diag(m.astype(float)).astype(complex)
    # ``L_+ |l,m> = sqrt(l(l+1) - m(m+1)) |l,m+1>`` -- the raised state sits one
    # row up, so the coefficient goes on the sub-diagonal of the column it came
    # from.
    plus = np.zeros((size, size), dtype=complex)
    minus = np.zeros((size, size), dtype=complex)
    for index, mm in enumerate(m):
        if index + 1 < size:
            plus[index + 1, index] = np.sqrt(l * (l + 1) - mm * (mm + 1))
        if index - 1 >= 0:
            minus[index - 1, index] = np.sqrt(l * (l + 1) - mm * (mm - 1))
    complex_basis = np.stack([
        0.5 * (plus + minus),
        (plus - minus) / (2.0j),
        lz,
    ])

    # ``rot_ylm`` is built once at ``LMAXX`` and indexed relative to its centre
    # row, which is what lets one matrix serve every shell.
    u = rot_ylm(LMAXX)
    a = u[LMAXX - l:LMAXX + l + 1, :size]
    return np.stack([a.T @ matrix @ a.conj() for matrix in complex_basis])


@dataclass(frozen=True)
class AtomicMoments:
    """``<L>``, ``<S>`` and ``<J>`` on one atom, in units of ``hbar``."""

    atom: int  # 0-based
    species: str
    #: ``(3,)`` cartesian, summed over every shell the pseudopotential carries.
    l: np.ndarray
    s: np.ndarray
    #: ``(natomwfc_of_this_atom,)``: the Löwdin occupation of each column, whose
    #: sum is the atom's charge on this projector set. Reported because it is
    #: what says whether the projection captured the electron it is decomposing.
    charge: float

    @property
    def j(self) -> np.ndarray:
        return self.l + self.s

    def __str__(self) -> str:
        return (
            f"{self.species}{self.atom + 1}  "
            f"L = ({self.l[0]: .5f},{self.l[1]: .5f},{self.l[2]: .5f})  "
            f"S = ({self.s[0]: .5f},{self.s[1]: .5f},{self.s[2]: .5f})  "
            f"J = ({self.j[0]: .5f},{self.j[1]: .5f},{self.j[2]: .5f})"
        )


@dataclass
class SiteAngularMomentum:
    """What ``writelsj`` writes, per atom, plus the cell totals."""

    atoms: tuple[AtomicMoments, ...]
    #: ``(natom, 3)`` stacked, for arithmetic.
    orbital: np.ndarray
    spin: np.ndarray
    #: The projector set the decomposition is against.
    kind: str
    nspin: int = 1

    @property
    def total_orbital(self) -> np.ndarray:
        """``sum_a <L>_a``: the cell's orbital moment on this projector set."""
        return self.orbital.sum(axis=0)

    @property
    def total_spin(self) -> np.ndarray:
        return self.spin.sum(axis=0)

    @property
    def total(self) -> np.ndarray:
        return self.total_orbital + self.total_spin

    def table(self) -> str:
        """``LSJ.OUT``'s block, which is what this is for."""
        lines = [
            f"Angular momenta on the {self.kind} projectors (units of hbar)",
            "",
        ]
        lines += [f"  {atom}" for atom in self.atoms]
        lines += [
            "",
            f"  total L = ({self.total_orbital[0]: .5f},"
            f"{self.total_orbital[1]: .5f},{self.total_orbital[2]: .5f})",
            f"  total S = ({self.total_spin[0]: .5f},"
            f"{self.total_spin[1]: .5f},{self.total_spin[2]: .5f})",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------


def angular_momenta(
    calculation,
    result,
    kind: str = "ortho-atomic",
) -> SiteAngularMomentum:
    """``<L>``, ``<S>`` and ``<J>`` on every atom, from a converged run.

    Args:
        calculation: the :class:`~defuqumat.scf.driver.Calculation` the states
            belong to.
        result: the converged :class:`~defuqumat.scf.driver.SCFResult`; its
            wavefunctions and its ``wg`` occupations are what is contracted.
        kind: the projector set, one of
            :data:`defuqumat.projwfc.projections.PROJECTION_KINDS`. The default
            is Löwdin-orthogonalised, which is ``projwfc.x``'s only choice and
            the one a charge decomposition is defined against.

    Returns:
        :class:`SiteAngularMomentum`.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(getattr(calculation, "system", None), "angular_momenta")
    from defuqumat.projwfc.channels import projection_channels
    from defuqumat.projwfc.projections import PROJECTION_KINDS

    if kind not in PROJECTION_KINDS:
        raise ValueError(
            f"unknown projector set {kind!r}; expected one of {PROJECTION_KINDS}"
        )
    _refuse_what_is_not_written(calculation)

    system = calculation.system
    channels = projection_channels(
        calculation.pseudos, system.structure,
        lspinorb=bool(getattr(system, "lspinorb", False)),
    )
    if not channels:
        raise ValueError(
            "none of the pseudopotentials carries an atomic orbital to project "
            "on, so there is no site to resolve an angular momentum onto"
        )

    calculation, states = unfold_gamma_states(calculation, result.wavefunctions)
    if states is not result.wavefunctions:
        result = _StatesAndWeights(states, result.occupations)

    if _on_spin_angle_functions(calculation):
        from defuqumat.projwfc.projections import calculation_channels

        channels = calculation_channels(calculation)
        density = _site_density_matrix(calculation, result, None, channels,
                                       kind=kind, spin_angle=True)
        return _contract_spin_angle(density, channels, system, kind, calculation)

    density = _site_density_matrix(calculation, result, None, channels, kind=kind)
    return _contract(
        density, channels, system, calculation.nspin, kind, calculation
    )


def _on_spin_angle_functions(calculation) -> bool:
    """Whether the site matrices are built on ``|l j m_j>``: a fully-relativistic
    ultrasoft or PAW dataset, where the spinor metric carries ``qq_so``."""
    relativistic = any(
        getattr(pseudo, "has_so", False) for pseudo in calculation.pseudos
    )
    return bool(relativistic and calculation.noncolin
                and getattr(calculation.system, "lspinorb", False)
                and calculation.projectors.qq is not None)


class _StatesAndWeights(NamedTuple):
    """What :func:`_site_density_matrix` reads off a result, with the states replaced."""

    wavefunctions: object
    occupations: object


def _refuse_what_is_not_written(calculation) -> None:
    # Gamma-only storage is not refused: ``angular_momenta`` puts the states on
    # the whole sphere first (:mod:`defuqumat.scf.whole_sphere`), because
    # ``<phi|S|psi>`` below is a plain sum over the k + G list and on a half
    # sphere <L>, <S> and <J> come back small, smooth and wrong.
    relativistic = any(
        getattr(pseudo, "has_so", False) for pseudo in calculation.pseudos
    )
    if getattr(calculation, "spiral", None) and getattr(
        calculation, "is_ultrasoft", False
    ):
        # Each component is projected on the orbitals of its own sphere, with
        # the scalar ``S`` built from the projectors of that sphere
        # (:func:`_atomic_projectors` on the doubled list), which is the ``S``
        # the component meets in the Hamiltonian while ``S`` is diagonal in
        # spin (P203, against the supercell on ultrasoft and PAW chains). A
        # fully relativistic augmented dataset would be put on the spin-angle
        # functions below, whose columns mix the two components that sit on
        # two spheres.
        if relativistic:
            raise NotImplementedError(
                "site angular momenta of a spin spiral on a fully relativistic "
                "ultrasoft or PAW dataset are not implemented: the projection on "
                "the spin-angle functions mixes the two spinor components, which "
                "live on the spheres of k + q/2 and k - q/2, and the j-averaged "
                "up/down set of DFT+U has no check against the supercell for "
                "such a dataset"
            )
        calculation.require_spin_diagonal_overlap("site angular momenta")
    if (relativistic and calculation.projectors.qq is not None
            and not _on_spin_angle_functions(calculation)):
        # Only reachable without ``lspinorb``, which the projection's own
        # builder refuses for a relativistic dataset anyway; kept so that the
        # scalar ``S`` is never applied to a qq_so metric by a new route.
        raise NotImplementedError(
            "site angular momenta with a fully-relativistic ultrasoft or PAW "
            "dataset are implemented on the spin-angle functions, which need "
            "noncolin and lspinorb: the spinor overlap's off-diagonal spin "
            "blocks are qq_so (transform_qq_so), and applying the scalar S to "
            "each component would give the j-averaged metric"
        )


def _atomic_projectors(calculation, kind: str):
    """``(nk, npwx, natomwfc)``: the projector set on ``calculation``'s own k-points."""
    from defuqumat.hubbard.projectors import build_atomic_projectors

    system = calculation.system
    return build_atomic_projectors(
        calculation.pseudos, system.structure, system.cell,
        calculation.basis.smooth, calculation.basis.planewaves,
        calculation.basis_kpoints, calculation._overlap, kind=kind,
    )


def _spin_angle_projectors(calculation, kind: str):
    """``(nk, 2 npwx, natomwfc)``: the ``|l j m_j>`` set against the spinor ``S``.

    The call :func:`defuqumat.projwfc.projections.atomic_projections` makes for
    a spin-orbit run, whose Löwdin charges are ``projwfc.x``'s to 5e-5 on
    platinum's ultrasoft and PAW datasets
    (``tests/regression/test_spinor_pdos.py``).
    """
    from defuqumat.hubbard.projectors import build_atomic_projectors

    system = calculation.system
    return build_atomic_projectors(
        calculation.pseudos, system.structure, system.cell,
        calculation.basis.smooth, calculation.basis.planewaves,
        calculation.basis_kpoints, calculation._spinor_overlap, kind=kind,
        noncolin=True, spinor_basis="jmj",
    )


def _projection_blocks(calculation, psi, channels, built: bool, width: int | None = None):
    """The ``(rows, live)`` blocks the projectors are built and applied on.

    **In memory mode the projectors are built a block of k-points at a time**,
    on the block's own row-subset calculation, and the block's states are
    projected before the next is built, which is what the projected density of
    states does (:func:`~defuqumat.projwfc.projections.atomic_projections`).
    Whole, they are ``nk npwx natomwfc`` complex with the orthonormalisation's
    copies beside them. Each k-point's set is its own arithmetic --
    ``orthoUwfc`` orthonormalises per k -- so the blocks are the whole build to
    round-off. A streamed store is walked the same way in either mode, so that
    it never crosses whole; speed mode on a device store keeps the one-shot
    build, and so does a caller that hands the whole set's projectors in
    (``built``) with a device store.
    """
    from defuqumat.batching import k_chunks
    from defuqumat.projwfc.projections import PROJECTOR_BLOCK_BYTES

    nk = int(np.shape(psi)[1])
    walked = is_host_store(psi) or (
        not built and calculation.memory_mode == "memory")
    if not walked:
        return [(np.arange(nk), nk)]
    # ``channels`` is ``None`` only when the whole set's projectors are handed
    # in, and then ``width`` is their column count.
    count = len(channels) if channels is not None else (width or 1)
    per_k = int(np.shape(psi)[-1]) * max(1, count) * 16
    batch = max(1, calculation.k_batch or 1)
    block = batch * max(1, PROJECTOR_BLOCK_BYTES // max(1, per_k * batch))
    return list(k_chunks(nk, block))


def _site_density_matrix(calculation, result, projectors, channels,
                         kind: str = "ortho-atomic", spin_angle: bool = False):
    """``(natomwfc, 2, natomwfc, 2)``: ``sum_nk wg c c*``, over the whole basis.

    The spin axis is always two wide, whatever the regime, so that the traces
    below have one form. ``nspin = 1`` splits its (already spin-degenerate)
    weight equally between the two diagonal blocks, which is what makes ``<S>``
    come out as the zero it is rather than as an artefact of the layout.

    ``projectors`` is the whole set's ``(nk, npwx, natomwfc)``, or ``None`` to
    build the ``kind`` set here, a block of k-points at a time where
    :func:`_projection_blocks` says so. The coefficients are written into host
    arrays block by block and contracted once at the end, so the order of the
    k sum is the whole build's.

    ``spin_angle`` builds the ``|l j m_j>`` set (:func:`_spin_angle_projectors`)
    and projects the whole spinor on each column, so the matrix is
    ``(natomwfc, natomwfc)`` with no spin axis: the spin is inside the columns.
    """
    from defuqumat.scf.streaming import rows_to_device

    psi = result.wavefunctions                        # (nspin, nk, nbnd, ndim)
    weights = np.asarray(result.occupations)          # wg, k-weights folded in
    if weights.ndim == 2:
        weights = weights[None]
    nspin = calculation.nspin
    nk = int(np.shape(psi)[1])
    host = is_host_store(psi)

    # ``(channel of the store, columns of a state)`` for each spin component
    # the density matrix is built from. At ``nspin = 1`` both components are
    # the one channel there is, so it is projected once and the same array
    # fills both diagonal blocks rather than the same product being computed a
    # second time.
    if spin_angle:
        wanted = [(0, slice(None))]
    elif nspin == 4:
        npwx = calculation.basis.planewaves.npwx
        wanted = [(0, slice(component * npwx, (component + 1) * npwx))
                  for component in range(2)]
    elif nspin == 1:
        wanted = [(0, slice(None))]
    else:
        wanted = [(0, slice(None)), (1, slice(None))]

    def states_of(channel, rows, whole):
        """One block's states of one channel on the device, ``(rows, nbnd, ndim)``."""
        if host:
            # A streamed store crosses a block at a time rather than whole
            # (``notes/GPU-MEMORY-NEXT.md`` item 4).
            return rows_to_device(psi, rows, channel)
        states = jnp.asarray(psi)[channel]
        return states if whole else states[jnp.asarray(rows)]

    # **A spin spiral's basis list is doubled**, ``k + q/2`` for the up
    # component and ``k - q/2`` for the down, so its orbitals are built on
    # ``2 nk`` rows and each component is projected on its own half. The pair
    # ``<phi(k + q/2)|psi_up>``, ``<phi(k - q/2)|psi_dn>`` is the projection of
    # the laboratory spinor ``(U_up e^{i(k+q/2).r}, U_dn e^{i(k-q/2).r})`` on
    # the orbitals of the atom in the home cell, so the site matrix below is
    # the laboratory one there, and the cross block is not in a rotating frame.
    # A block of a spiral is built on ``calculation.at_rows(rows)``, whose
    # basis list is ``rows`` then ``nk + rows``, so the block's own row count
    # splits it (P203). A whole set handed in is ``2 nk`` rows, split at ``nk``.
    spiral = bool(getattr(calculation, "spiral", False))
    blocks = _projection_blocks(
        calculation, psi, channels, projectors is not None,
        width=None if projectors is None else int(np.shape(projectors)[-1]))
    computed = [None] * len(wanted)
    for rows, live in blocks:
        whole = live == nk and len(rows) == nk
        if projectors is not None:
            take = calculation.basis_rows(rows) if spiral else rows
            block = jnp.asarray(projectors if whole else np.asarray(projectors)[take])
        else:
            build = _spin_angle_projectors if spin_angle else _atomic_projectors
            block = build(
                calculation if whole else calculation.at_rows(rows), kind)
        conjugate = jnp.conj(block)
        uploaded = {}
        for slot, (channel, columns) in enumerate(wanted):
            if channel not in uploaded:
                uploaded[channel] = states_of(channel, rows, whole)
            orbitals = conjugate
            if spiral:
                count = len(rows)
                orbitals = conjugate[:count] if slot == 0 else conjugate[count:]
            part = np.asarray(jnp.einsum(
                "kgi,kbg->kbi", orbitals, uploaded[channel][..., columns]))
            if computed[slot] is None:
                computed[slot] = np.empty((nk,) + part.shape[1:], part.dtype)
            computed[slot][rows[:live]] = part[:live]
        del block, conjugate, uploaded
    natomwfc = computed[0].shape[-1]

    if spin_angle:
        # One signed weight per band (the comment below says why it is signed).
        return np.einsum("kb,kbi,kbj->ij", np.asarray(weights[0]),
                         computed[0], computed[0].conj())

    if nspin == 4:
        coefficients = computed
        band_weights = [np.asarray(weights[0]), np.asarray(weights[0])]
    elif nspin == 1:
        coefficients = [computed[0], computed[0]]
        # ``wg`` already carries ``degspin = 2``; half of it belongs to each
        # component, and the two are the same state.
        band_weights = [0.5 * np.asarray(weights[0])] * 2
    else:
        coefficients = computed
        band_weights = [np.asarray(weights[0]), np.asarray(weights[1])]

    density = np.zeros((natomwfc, 2, natomwfc, 2), dtype=complex)
    for a in range(2):
        for b in range(2):
            if nspin != 4 and a != b:
                # Two independent collinear channels have no coherence between
                # them; a spinor is the only regime that does.
                continue
            # **One weight, not the geometric mean of two.** ``wg`` is a
            # property of the band and not of the spin component, and the two
            # arrays are the same object wherever ``a != b`` contributes at all
            # (a spinor's two components are one state). Writing it as
            # ``sqrt(w_a w_b)`` gives ``|w|``, which is the same number until a
            # smearing makes an occupation **negative** -- Methfessel-Paxton
            # routinely does and Marzari-Vanderbilt can -- and then that band
            # enters rho with the wrong sign. Silent, small, and invisible to a
            # rotation check, because it is systematic across orientations.
            density[:, a, :, b] = np.einsum(
                "kb,kbi,kbj->ij",
                band_weights[a], coefficients[a], coefficients[b].conj(),
            )
    return density


def _symmetrise_axial(orbital, spin, charge, calculation):
    """Complete a wedge sum for ``<L>``, ``<S>`` and the site charge.

    A reduced k-set sums a wedge, and a wedge sum is only the answer for a
    quantity that is *invariant* under the group. The site charge is; ``<L>``
    and ``<S>`` are not, and what they are depends on the spin regime.

    **``nspin = 4``: both are axial vectors**, so the missing part of the zone
    is put back by averaging over the group with ``det(R)`` and the
    time-reversal sign beside the rotation, which is what
    :func:`~defuqumat.system.symmetry.symmetrize_atom_cartesian_tensor`'s
    ``axial`` does. Averaging them as polar vectors instead is the trap that
    route exists for, and it is silent: on a centrosymmetric crystal the polar
    average of any vector is exactly zero, so ``<L>`` would come back as a
    clean, plausible zero on every such cell.

    **``nspin = 1, 2``: the spin is not coupled to the lattice, so ``<S>`` is a
    scalar per site.** Without spin-orbit coupling a spatial operation moves the
    orbitals and leaves the spin label alone -- which is why
    :func:`~defuqumat.system.symmetry.collinear_symmetries` keeps an operation
    when it *permutes* the signed ``m_z`` pattern, never rotating it. Rotating
    ``(0, 0, S_z)`` as an axial vector under that group instead averages the
    moment against every ``C2`` about an in-plane axis and every mirror
    containing ``z``, which flip it: on bcc iron's 48 operations
    ``S = (0, 0, 1.1)`` came back ``(0, 0, 0)``. So ``S_z`` is averaged over
    the atoms each operation maps onto one another, exactly as the charge is,
    with ``(-1)^t_rev`` and no ``det(R)``. The sign is defensive: the collinear
    filter discards time-reversed operations (QE's ``colin_mag = 1``), so on
    every group this code builds today it is ``+1``. ``S_x`` and ``S_y`` are
    zero by construction, since two collinear channels carry no off-diagonal
    spin block.

    **``<L>`` at ``nspin = 1, 2`` is exactly zero on the whole zone, and a wedge
    that used ``k -> -k`` is completed to that zero.** ``L`` is built from the
    orbitals alone, so under a spatial operation it is a genuine axial vector
    whatever the spin regime. But each channel is a spinless problem with a
    real Hamiltonian, so ``psi_{-k} = conj(psi_k)``, the site coefficients go
    to their conjugates, and with ``L`` purely imaginary on the real harmonics
    ``<L>_{-k} = -<L>_k``: the pair cancels point by point. ``KPoints.automatic``
    reduces an ``nspin = 1, 2`` grid with that time reversal unless ``noinv``
    (``setup.f90``'s ``time_reversal = .NOT. noinv .AND. .NOT. magnetic_sym``),
    and a wedge that kept ``k`` and dropped ``-k`` holds the uncancelled half,
    which no spatial average removes on a group without enough rotations to
    kill a vector -- and the ``nsym = 1`` wedge that time reversal alone halves
    never reached the spatial average at all. So on such a wedge ``<L>`` is set
    to the zero the missing half returns it to. The quenching is still a
    measured check on the whole grid, where nothing is completed and the
    silicon test reads ``1.7e-16``; under ``noinv`` the spatial ops alone
    reduced the set, and the axial average is what completes it.

    **``nspin = 4`` with no magnetization (``domag = .false.``): ``<L>`` and
    ``<S>`` are both exactly zero on the whole zone, by Kramers, and a wedge
    cut with ``k -> -k`` is completed to that zero.** A spin-orbit Hamiltonian
    is not real, so the argument above does not carry over as it stands; what
    carries over is time reversal itself, ``T = i sigma_y K``, which commutes
    with ``H`` when the density is a scalar (``nspin_mag = 1``) and nothing in
    the potential is odd under it. ``T psi_nk`` is then the Kramers partner at
    ``-k``, at the same energy and so with the same ``wg``. The orbitals are
    real and their Löwdin set at ``-k`` is the conjugate of the set at ``k``,
    so the partner's site coefficients are ``i sigma_y`` acting on the
    conjugates of ``psi``'s, its site density matrix is the time-reversed one,
    and ``L`` (purely imaginary on the real harmonics) and ``sigma`` both
    change sign under it: ``<L>_{-k} = -<L>_k`` and ``<S>_{-k} = -<S>_k``, band
    by band. What differs from the collinear case is only that ``S`` is odd
    here too, where ``S_z`` of a collinear channel is even under ``k -> -k``,
    so both vectors are zeroed where there only ``<L>`` was; the charge is even
    in both regimes and is left alone. ``KPoints.automatic`` reduces such a
    grid with ``k -> -k`` unless ``noinv``, because ``setup.f90``'s
    ``magnetic_sym = noncolin .AND. domag`` is false, and the axial average
    cannot put the missing half back: the nonmagnetic group carries no
    time-reversed operation (``t_rev`` is zero throughout), so no term of the
    average carries the sign the Kramers partner does. On a centrosymmetric cell that is
    harmless, since inversion times time reversal pairs each state with a
    partner at the *same* ``k`` on the inversion-image site and the average
    over the pair returns the zero anyway; on a noncentrosymmetric cell whose
    site group admits an axial vector the uncancelled half survives it, and at
    ``nsym = 1`` (a P1 cell, whose wedge time reversal alone halves) the
    function used to return before averaging at all. So both are set to zero
    *before* the spatial average, whose average of zero is zero.

    The rule is the one the k-set was reduced with and not a second one:
    ``is_magnetic`` at the regime the calculation is in, which is ``domag``
    for a spinor run and false for a collinear one, so that
    ``time_reversal = .NOT. noinv .AND. .NOT. magnetic_sym`` reads here exactly
    as ``build_system`` applied it. Under ``noinv`` a nonmagnetic spinor wedge
    was cut by the rotations alone, the axial average completes it, and the
    value stays a measured near-zero; on the full grid, which is what
    ``nosym`` gives here (a departure from ``pw.x``, whose ``nosym`` still
    halves with ``k -> -k``), nothing is completed and the value is the
    measured cancellation between each state and its Kramers partner at
    ``-k``, to the eigensolver's convergence. A **magnetic** spinor run is
    untouched: its grid was reduced without ``k -> -k``, its group carries the
    ``t_rev`` sign, and the axial average above is the whole completion.
    """
    from defuqumat.system.builder import is_magnetic
    from defuqumat.system.kpoints import is_reduced
    from defuqumat.system.symmetry import (
        atom_mapping, symmetrize_atom_cartesian_tensor,
    )

    system = calculation.system
    symmetries = calculation.symmetries
    grouped = not (
        symmetries is None or symmetries.nsym <= 1
        or not calculation.use_symmetry
    )
    collinear = calculation.nspin != 4

    # ``setup.f90``'s ``time_reversal = .NOT. noinv .AND. .NOT. magnetic_sym``,
    # with ``magnetic_sym`` false at ``nspin = 1, 2`` by construction.
    magnetic_sym = is_magnetic(
        calculation.nspin, system.local_moments,
        system.atomic_b_field, system.b_field,
    )
    time_reversal = not bool(getattr(system, "noinv", False)) and not magnetic_sym
    if time_reversal and is_reduced(system.kpoints):
        orbital = np.zeros_like(np.asarray(orbital, dtype=float))
        if not collinear:
            # Kramers: ``S`` is odd under ``T`` as well, where a collinear
            # channel's ``S_z`` is not.
            spin = np.zeros_like(np.asarray(spin, dtype=float))

    if not grouped:
        return orbital, spin, charge

    mapping = atom_mapping(system.cell, system.structure, symmetries)
    orbital = symmetrize_atom_cartesian_tensor(
        orbital, system.cell, symmetries, mapping, axial=True
    )
    if getattr(calculation, "spiral", None):
        # **The spin space group of a spiral permutes four scalars** (P155):
        # an operation ``{S|f}`` with ``S q = q`` keeps ``n``, ``m'_x``,
        # ``m'_y`` and ``m_z`` in the frame turned by ``q . tau`` at each atom
        # and only moves the atom. So the laboratory spin of the home cell is
        # turned to that frame (about ``z`` by ``+2 pi q . tau``, ``tau`` the
        # stored position), averaged over the atoms each operation maps onto
        # one another with no rotation and no sign, and turned back. The
        # lattice vector to an image drops out in the turned frame. The
        # group has no time-reversed operation. ``<L>`` is an axial vector of
        # the spatial operation, as above.
        q = np.asarray(system.spiral_q, dtype=float)
        tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
        angle = 2.0 * np.pi * (tau @ q)
        spin = np.array(spin, dtype=float)
        turned = spin.copy()
        turned[:, 0] = np.cos(angle) * spin[:, 0] - np.sin(angle) * spin[:, 1]
        turned[:, 1] = np.sin(angle) * spin[:, 0] + np.cos(angle) * spin[:, 1]
        turned = turned[mapping].mean(axis=0)
        spin = turned.copy()
        spin[:, 0] = np.cos(angle) * turned[:, 0] + np.sin(angle) * turned[:, 1]
        spin[:, 1] = -np.sin(angle) * turned[:, 0] + np.cos(angle) * turned[:, 1]
    elif collinear:
        # A site scalar: only the permutation acts, and time reversal flips it.
        flips = np.where(symmetries.t_rev_array() == 1, -1.0, 1.0)
        spin = np.array(spin, dtype=float)
        spin[:, 2] = (flips[:, None] * spin[mapping, 2]).mean(axis=0)
    else:
        spin = symmetrize_atom_cartesian_tensor(
            spin, system.cell, symmetries, mapping, axial=True
        )
    # The charge is a scalar on the atom, so only the permutation acts.
    charge = np.asarray(charge, dtype=float)[mapping].mean(axis=0)
    return orbital, spin, charge


def _contract(density, channels, system, nspin, kind, calculation=None):
    """``dmatls``: ``Tr(L rho)`` per atom, and ``(1/2) Tr(sigma rho)`` beside it."""
    natom = len(system.structure.positions)
    orbital = np.zeros((natom, 3))
    spin = np.zeros((natom, 3))
    charge = np.zeros(natom)

    for indices, l in _shells(channels):
        block = density[np.ix_(indices, [0, 1], indices, [0, 1])]
        atom = channels[indices[0]].atom
        matrices = orbital_matrices(l)
        for axis in range(3):
            # ``<L_i> = sum_s Tr_m (L_i rho_ss)`` -- L is diagonal in spin.
            orbital[atom, axis] += float(np.real(np.einsum(
                "mn,nsms->", matrices[axis], block
            )))
            # ``<S_i> = (1/2) sum_m Tr_s (sigma_i rho_mm)``.
            spin[atom, axis] += 0.5 * float(np.real(np.einsum(
                "st,mtms->", PAULI[axis], block
            )))
        charge[atom] += float(np.real(np.einsum("msms->", block)))

    if calculation is not None:
        orbital, spin, charge = _symmetrise_axial(
            orbital, spin, charge, calculation
        )

    atoms = tuple(
        AtomicMoments(
            atom=index,
            species=system.structure.species[system.structure.types[index]].name,
            l=orbital[index],
            s=spin[index],
            charge=charge[index],
        )
        for index in range(natom)
    )
    return SiteAngularMomentum(
        atoms=atoms, orbital=orbital, spin=spin, kind=kind, nspin=nspin,
    )


def spin_angle_operators(l: int, js) -> tuple[np.ndarray, np.ndarray]:
    """``L`` and ``S`` on the spin-angle functions of the ``j`` shells ``js`` of one ``l``.

    ``(3, n, n)`` each, ``n = sum (2j + 1)``, the columns in the order
    :func:`~defuqumat.pseudo.atomic.spinor_orbital_blocks` builds them (one
    ``j`` shell after another, ``m_j`` rising). With both ``j = l -+ 1/2``
    present ``M`` is unitary and the pair is the ``(m, spin)`` operators
    written in another basis; with one of them it is their restriction to that
    shell, which drops the cross-``j`` block.
    """
    from defuqumat.pseudo.atomic import _spin_angle_matrix

    m = np.concatenate([_spin_angle_matrix(l, j) for j in js])  # (n, 2, 2l+1)
    orbital = np.einsum("csw,iwv,dsv->icd", m.conj(), orbital_matrices(l), m)
    spin = 0.5 * np.einsum("csw,ist,dtw->icd", m.conj(), PAULI, m)
    return orbital, spin


def _spin_angle_shells(channels):
    """Group the ``|l j m_j>`` columns into ``(indices, l, js)`` per ``(atom, l, shell)``.

    The two ``j`` of one shell are two ``PP_CHI`` entries, so two ``wfc``
    numbers, and a file lists them next to each other. They are paired on
    that: **adjacent, same atom, same ``l``, the other ``j``**. Not on the
    ``els`` label, because a file without one (the dojo convention, no ``els``
    in ``PP_RELWFC``) gets per-``l`` counter labels from ``fill_nlmchi``'s
    rule, ``3D`` and ``4D`` for one 3d pair, and pairing on those would
    decompose each ``j`` alone and drop the cross-``j`` block silently. A
    ``j`` that repeats starts a new shell.
    """
    groups: list[list] = []
    last_key = None
    for channel in channels:
        shell_key = (channel.atom, channel.wfc, channel.j)
        if groups and shell_key == last_key:
            groups[-1][0].append(channel.index)
            continue
        last_key = shell_key
        open_group = groups[-1] if groups else None
        if (open_group is not None
                and open_group[3] == (channel.atom, channel.l)
                and len(open_group[2]) == 1
                and channel.j not in open_group[2]):
            open_group[0].append(channel.index)
            open_group[2].append(channel.j)
            continue
        groups.append([[channel.index], channel.l, [channel.j],
                       (channel.atom, channel.l)])
    return [(indices, l, tuple(js)) for indices, l, js, _ in groups]


def _contract_spin_angle(density, channels, system, kind, calculation=None):
    """:func:`_contract` on ``|l j m_j>``: ``Tr(O rho)`` with the operators transformed."""
    natom = len(system.structure.positions)
    orbital = np.zeros((natom, 3))
    spin = np.zeros((natom, 3))
    charge = np.zeros(natom)
    for indices, l, js in _spin_angle_shells(channels):
        block = density[np.ix_(indices, indices)]
        atom = channels[indices[0]].atom
        l_ops, s_ops = spin_angle_operators(l, js)
        # ``<O> = sum_cd O_cd rho_dc``, with ``rho_dc = sum w a_d conj(a_c)``.
        orbital[atom] += np.real(np.einsum("icd,dc->i", l_ops, block))
        spin[atom] += np.real(np.einsum("icd,dc->i", s_ops, block))
        charge[atom] += float(np.real(np.trace(block)))

    if calculation is not None:
        orbital, spin, charge = _symmetrise_axial(orbital, spin, charge, calculation)

    atoms = tuple(
        AtomicMoments(
            atom=index,
            species=system.structure.species[system.structure.types[index]].name,
            l=orbital[index], s=spin[index], charge=charge[index],
        )
        for index in range(natom)
    )
    return SiteAngularMomentum(atoms=atoms, orbital=orbital, spin=spin,
                               kind=kind, nspin=4)


def _shells(channels):
    """Group the projection columns into ``(indices, l)`` per ``(atom, shell)``.

    ``L`` connects neither two ``l`` nor two radial shells of the same ``l`` --
    on an orthonormal projector set the radial overlap is a Kronecker delta --
    so the block structure is exactly one shell, and an atom's moment is the sum
    over its shells.
    """
    groups, current, key = [], [], None
    for channel in channels:
        this = (channel.atom, channel.wfc, channel.l)
        if this != key:
            if current:
                groups.append((current, key[2]))
            current, key = [], this
        current.append(channel.index)
    if current:
        groups.append((current, key[2]))
    return groups
