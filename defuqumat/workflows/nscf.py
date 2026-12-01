"""Non-self-consistent diagonalisation at a fixed density.

``PW/src/non_scf.f90``. The density comes from a converged SCF run, the
potential built from it is frozen, and the Hamiltonian is diagonalised wherever
the caller asks -- which is the same operation whether those k-points form a
band path (:mod:`defuqumat.workflows.bands`) or a denser uniform grid for a
density of states (:mod:`defuqumat.workflows.dos`). This module is that shared
core; the two workflows differ only in what they do with the eigenvalues
afterwards.

A denser grid is the whole reason a DOS is an NSCF run rather than a by-product
of the SCF: the density converges on a coarse grid, but a density of states
resolved to a few tens of meV needs an order of magnitude more k-points, and
paying for those inside the SCF loop would be waste.
"""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import warnings

import numpy as np

from defuqumat.batching import resolve_k_batch, resolve_wfc_store
from defuqumat.parallel import current_pools
from defuqumat.pseudo.upf import Pseudopotential
from defuqumat.scf.driver import Calculation
from defuqumat.solvers.davidson import DAVID_NDIM, ETHR_MIN, MAX_ITERATIONS
from defuqumat.system.builder import System
from defuqumat.system.cell import Cell
from defuqumat.system.kpoints import KPoints, for_spin as kpoints_for_spin
from defuqumat.units import RY_TO_EV

__all__ = [
    "NSCFResult",
    "fixed_density_bands",
    "fixed_density_states",
    "run_nscf",
    "denser_grid",
    "grid_symmetry",
]


@dataclass
class NSCFResult:
    """Eigenvalues on a fixed density, with whatever occupation statistic applies.

    ``eigenvalues`` and ``occupations`` are ``(nk, nbnd)`` for an unpolarized run
    and ``(2, nk, nbnd)`` for LSDA -- the spin axis is squeezed away when there
    is only one channel, the same convention
    :class:`~defuqumat.scf.driver.SCFResult` uses, so that everything written
    against the unpolarized shape keeps working and a polarized result cannot be
    mistaken for one. :attr:`eigenvalues_by_spin` always has the axis.
    """

    kpoints: KPoints
    eigenvalues: np.ndarray  # (nk, nbnd) or (2, nk, nbnd), Ry
    occupations: np.ndarray | None = None  # same shape, QE's wg
    fermi_energy: float | None = None  # Ry
    homo: float | None = None  # Ry
    lumo: float | None = None  # Ry
    nspin: int = 1
    #: Only when ``tot_magnetization`` constrained the channels separately.
    fermi_energy_up: float | None = None
    fermi_energy_down: float | None = None
    #: The scalar threshold every band was converged to, in Ry
    #: (:func:`fixed_density_ethr`); what a degeneracy tolerance read on these
    #: eigenvalues is resolved against.
    ethr: float | None = None

    @property
    def eigenvalues_ev(self) -> np.ndarray:
        return self.eigenvalues * RY_TO_EV

    @property
    def eigenvalues_by_spin(self) -> np.ndarray:
        """``(nspin, nk, nbnd)`` whatever ``nspin`` is."""
        return self.eigenvalues if self.nspin == 2 else self.eigenvalues[None]

    @property
    def occupations_by_spin(self) -> np.ndarray:
        return self.occupations if self.nspin == 2 else self.occupations[None]


def fixed_density_ethr(conv_thr: float, nelec: float) -> float:
    """The scalar ``ethr`` every band of a fixed-density solve is held to.

    ``setup.f90``'s rule, ``max(ETHR_MIN, 0.1 min(1e-2, conv_thr / nelec))``:
    with no SCF to tighten the threshold over it is picked once from the
    accuracy of the density the bands are computed in, and a scalar holds
    every band to it, the empty ones included (``diago_full_acc`` is an SCF
    notion). It is the promise a consumer of these states reads a degeneracy
    tolerance against (:func:`~defuqumat.solvers.davidson.resolve_degeneracy_tol`),
    which is why it is one function rather than the same line in two places.
    """
    return max(ETHR_MIN, 0.1 * min(1.0e-2, float(conv_thr) / max(1.0, float(nelec))))


def fixed_density_states(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    density: jnp.ndarray,
    kpoints: KPoints | None = None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    ns: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    becsum: tuple = (),
    field=None,
    field_scale: float | None = None,
    david: int | None = None,
    kcart: np.ndarray | None = None,
    calculation: Calculation | None = None,
    keep_states: bool = True,
    wfc_store: str | None = "default",
    memory_check: str | None = None,
):
    """Diagonalise once at every k-point of ``system`` with ``density`` fixed.

    Returns ``(calculation, system, eigenvalues, wavefunctions)``: the caller
    usually needs the :class:`~defuqumat.scf.driver.Calculation` too, because the
    electron count and the symmetry group live on it and both are needed to turn
    eigenvalues into occupations. :func:`fixed_density_bands` is this without the
    wavefunctions, which is all a band structure or a density of states wants;
    a projection onto atomic orbitals is what needs them kept.

    The potential is built once from the given density and never updated -- that
    is the whole content of "non self-consistent".

    ``ns`` is the converged Hubbard occupation matrix (``SCFResult.ns``), needed
    for the same reason PAW's ``becsum`` is below: it is a property of the
    *wavefunctions*, so it cannot be rebuilt from the density this is handed,
    and the Hubbard potential is built from it.

    ``david`` is ``diago_david_ndim``, the Davidson subspace multiple
    ``nvecx/nbnd``. It is forwarded because ``nvecx`` is not capped against the
    size of the space: a run asking for many empty bands -- an ultracell basis
    (``PLAN.md`` P88) is the case that found this -- can reach
    ``4 nbnd > npw``, where the subspace is larger than the space it lives in.

    ``kcart`` moves the k-points *after* the plane-wave spheres have been built,
    ``(nk, 3)`` in 1/bohr, through
    :meth:`~defuqumat.scf.driver.Calculation.at_kcart`. It is how a caller asks
    for **one basis shared by the whole k-set** rather than one sphere per
    k-point: build at ``kpoints`` and diagonalise at ``kcart``. Which plane
    waves satisfy ``|k+G|^2 <= ecutwfc`` is a step function of ``k``, so two
    k-points a stencil apart can hold different numbers of them and their
    eigenvalues then carry different basis-set offsets; a difference over such a
    set inherits that step divided by the step size. The effective mass's
    eigenvalue route is the caller (:mod:`defuqumat.response.effmass`), and the
    eigenvalues that come back are those of the frozen basis, which is the
    variational statement the difference needs rather than the best energy at
    each point separately. **The calculation that comes back then has a
    ``system.kpoints`` that is not where its arrays are**, exactly as
    :meth:`~defuqumat.scf.driver.Calculation.at_kcart` warns: occupying from those
    weights, or reading those coordinates, gives the k-points the basis was
    *built* at rather than the ones it was diagonalised at. Where the arrays are
    is ``calculation._kcart``.

    ``field`` and ``field_scale`` are the pair ``SCFResult.magnetic_field`` and
    ``SCFResult.field_scale``, and they are state rather than input for the same
    reason. A fresh :class:`~defuqumat.scf.driver.Calculation` rebuilds the field
    from the *input*'s ``B_field`` / ``constrained_magnetization``, and two
    schemes make that the wrong field: Elk's ``reducebf`` (manual 5.104) exists
    so a symmetry-breaking field can drive the SCF off the unpolarized solution
    and then be multiplied down towards zero -- after ~25 iterations at 0.9 it
    is 7% of its input value and the converged state is very nearly a field-free
    one -- and the fixed-spin-moment scheme drives its field from the moment's
    error, so its converged value is not in any input at all. Re-applying the
    input field to a band structure or a DOS afterwards shifts every eigenvalue
    by a Zeeman term the ground state does not have. **This has no ``pw.x``
    counterpart**: ``reducebf`` is Elk's, and QE's ``i_cons = 3`` field is
    likewise a converged quantity rather than a namelist variable.

    ``calculation`` is a :class:`~defuqumat.scf.driver.Calculation` the caller
    has already built from exactly this ``system`` and ``pseudos``, used in
    place of the one this function would otherwise build. It exists for the
    sum-over-states workflows (``OPEN.md`` Part III, H3), which built one to
    check their refusals *before* paying for the empty states and then threw
    it away while this built the same object again: the whole
    constructor a second time, both G sets, both FFT grids, the symmetry
    search, the local potential and the projector core. One constructor is
    1.53 s, 87 per cent of the call, on P69's one-atom Pt PAW cell. The
    object threaded through is the one this function would have built, so
    nothing downstream of it moves. Because it is already built, the three
    arguments that shape a build have nothing left to decide, and a
    disagreement with it is refused rather than settled one way in silence:
    ``kpoints`` at all (it would move ``system`` to another k-set than the
    calculation's arrays are on), a ``david`` other than the calculation's
    own, and a ``k_batch`` that resolves to a different chunk size from the
    calculation's.

    ``keep_states = False`` says the caller wants the eigenvalues only, and the
    fourth element comes back ``None`` when that lets the solve stream: where
    ``wfc_store`` resolves to ``stream`` through the calculation's memory mode
    (a card in memory mode), each chunk of k-points is solved from scratch and
    its states dropped, so the set is never stacked on the device.
    :func:`fixed_density_bands` passes it.

    ``memory_check`` is :func:`~defuqumat.scf.driver.run_scf`'s: the solve's
    working set is compared with what this process has left before the first
    eigensolver call (:func:`defuqumat.memory.check_step`), warned about by
    default and refused under ``'refuse'``. On a CPU the stacked
    ``(nspin, nk, nbnd, npwx)`` set is the line that decides it, and it is held
    by every route that does not stream, whether or not the caller keeps it.
    """
    if calculation is not None:
        _require_a_matching_calculation(calculation, kpoints, k_batch, david)
    if kpoints is not None:
        # **``for_spin`` at the boundary, and this is the one that gets missed.**
        # Every ``KPoints`` constructor applies the unpolarized spin degeneracy
        # unconditionally, because a k-set can be built long before it is known
        # which regime will use it; a spinor band holds *one* electron rather
        # than two. So a mesh a caller built with ``KPoints.automatic`` and
        # handed in here carries weights summing to 2 where a ``nspin = 2`` or
        # ``nspin = 4`` run needs 1, and nothing about that looks like an error
        # -- the electron count is still met and the Fermi level simply lands
        # somewhere else. ``denser_grid`` below has always done this for the
        # density of states; doing it here covers every caller that builds its
        # own set (:mod:`defuqumat.response.conductivity`,
        # :func:`~defuqumat.response.velocity.band_velocities`,
        # :mod:`defuqumat.response.effmass`). It is idempotent, so a set that
        # has already been normalised passes through untouched.
        system = eqx.tree_at(
            lambda s: s.kpoints, system, kpoints_for_spin(kpoints, system.nspin)
        )

    if calculation is None:
        calculation = Calculation(system, pseudos, k_batch=k_batch, david=david)
    _warn_if_the_sign_axis_cuts_the_texture(calculation, density)
    if kcart is not None:
        calculation = calculation.at_kcart(jnp.asarray(kcart))
    nbnd = calculation.band_count(nbnd)
    # The dials were sized for the SCF's band count; a solve at more bands is
    # re-checked against the card, and whatever it resolves to is the
    # calculation handed back, so the consumer of the states runs at it too.
    calculation = calculation.for_bands(nbnd)

    # **The memory check, before the potential and the solve** (Phase 2 of
    # ``plans/memory-management.md``), at the route the branches below take: the
    # pooled walk and the stream keep one chunk in flight, the stack holds the
    # whole set whether or not it is kept.
    pools = current_pools()
    pooled = (pools.size > 1 and not keep_states and kcart is None
              and calculation.system.kpoints.nk >= pools.size)
    store = ("stream" if pooled
             else resolve_wfc_store(wfc_store, calculation.memory_mode))
    from defuqumat.memory import check_step

    check_step(
        calculation,
        f"a fixed-density solve of {nbnd} bands on "
        f"{calculation.system.kpoints.nk} k-points"
        + (" keeping the states" if keep_states else ""),
        nbnd=nbnd, wfc_store=store, keep_states=keep_states,
        hint=("Fewer bands (nbnd) or k-points lower it"
              + (", and keep_states=False if the states are not needed"
                 if keep_states else "")
              + (", and wfc_store='stream' (DEFUQUMAT_WFC_STORE=stream) walks "
                 "the k-points one chunk at a time"
                 if store != "stream" else "") + "."),
        memory_check=memory_check, pools=pools if pools.size > 1 else None)

    hamiltonians = fixed_density_hamiltonians(
        calculation, density, ns=ns, tau=tau, becsum=becsum, field=field,
        field_scale=field_scale)

    # There is no SCF here to tighten the threshold over, so ``setup.f90`` picks
    # one up front from the accuracy of the density the bands are computed in.
    ethr = fixed_density_ethr(conv_thr, calculation.nelec)
    # **A caller that wants only the energies, where the store streams, never
    # stacks the states** (``notes/GPU-MEMORY-NEXT.md`` item 1): each chunk's solve is
    # discarded as it returns, which is ``c_bands_nscf``, so the device peak
    # stops following the length of the path or the mesh. ``wfc_store`` is
    # resolved through the calculation's memory mode, as the SCF resolves it;
    # on a CPU that is ``device`` and nothing here changes.
    #
    # **A caller that keeps the states gets them in host memory** on the same
    # route: each chunk's states go into a numpy store as its solve returns, the
    # store a streamed SCF keeps, and the consumers walk it a chunk at a time
    # (``Calculation.density``, the projections) rather than stacking it.
    if pooled:
        # **k-point pools, ``c_bands_nscf`` under ``-nk``**: each pool solves its
        # own rows of the whole set (the layout ``run_scf`` uses, longest
        # first) and the eigenvalues are gathered, so every pool returns the
        # whole set and occupies it alike. Nothing is reduced: a fixed-density
        # solve is independent per k-point, and each row is addressed by its
        # global index on the whole set's tables, so the starting vectors, the
        # sphere and the Davidson cap are the one-pool run's. What is not split
        # -- a caller keeping the states, ``kcart`` (the effective mass's frozen
        # basis), a set with fewer k-points than pools -- is solved whole by
        # every pool: the same answer at the one-pool cost, never one pool's
        # share read as the whole.
        from defuqumat.scf.driver import _k_costs
        from defuqumat.scf.streaming import stream_eigenvalues

        nk = calculation.system.kpoints.nk
        layout = pools.layout(nk, costs=_k_costs(calculation))
        local, steps, notcnv = stream_eigenvalues(
            calculation, hamiltonians, nbnd, ethr, rows=layout[pools.rank])
        # gloo makes its context at the first collective, and a pool that
        # arrives late makes it fail (``Pools.barrier``).
        pools.barrier("fixed_density_states")
        eigenvalues, steps, notcnv = pools.gather_k(
            (local, steps, notcnv), nk, axis=1, layout=layout)
        _say_what_did_not_converge(steps, notcnv, ethr, conv_thr, nbnd)
        return calculation, system, np.asarray(eigenvalues), None
    if resolve_wfc_store(wfc_store, calculation.memory_mode) == "stream":
        from defuqumat.scf.streaming import stream_eigenvalues, stream_states

        if keep_states:
            eigenvalues, wavefunctions, steps, notcnv = stream_states(
                calculation, hamiltonians, nbnd, ethr)
        else:
            eigenvalues, steps, notcnv = stream_eigenvalues(
                calculation, hamiltonians, nbnd, ethr)
            wavefunctions = None
    else:
        eigenvalues, wavefunctions, steps, notcnv = calculation.diagonalize(
            hamiltonians, nbnd, None, ethr, return_steps=True)
    _say_what_did_not_converge(steps, notcnv, ethr, conv_thr, nbnd)
    return calculation, system, np.asarray(eigenvalues), wavefunctions


#: When the signed projection of a gradient-corrected noncollinear run is a jump
#: rather than a node: a moment larger than ``SIGN_CUT_MOMENT`` of the density's
#: largest, pointing within ``SIGN_CUT_ANGLE`` (as ``|m . ux| / |m|``) of
#: perpendicular to the fixed axis.
SIGN_CUT_MOMENT, SIGN_CUT_ANGLE = 0.1, 0.1


def fixed_density_hamiltonians(calculation, density, *, ns=None, tau=None,
                               becsum: tuple = (), field=None,
                               field_scale: float | None = None) -> tuple:
    """The Kohn-Sham Hamiltonians of ``calculation`` at a fixed ``density``.

    One per spin channel, as :meth:`~defuqumat.scf.driver.Calculation.hamiltonian`
    returns them. This is the step of :func:`fixed_density_states` before the
    diagonalisation, with its refusals, kept as a function of its own so that a
    consumer which never diagonalises (the kernel polynomial method,
    :mod:`defuqumat.kpm`) builds exactly the operator an NSCF solves.
    """
    if calculation.is_paw and not becsum:
        # A PAW Hamiltonian's nonlocal coefficients are D^(0) + int V Q + ddd_paw,
        # and only the first two can be rebuilt from the density: ddd_paw comes
        # from ``becsum``, which is a property of the *wavefunctions* and is not
        # recoverable from the density this function is handed. Building the
        # Hamiltonian without it converges perfectly well and gives eigenvalues
        # that are wrong by tenths of an eV -- the failure mode this codebase
        # refuses rather than risks. ``SCFResult.becsum`` carries it, so passing
        # it is the fix, and the refusal now only catches *not* passing it.
        raise NotImplementedError(
            "a fixed-density run with a PAW pseudopotential needs the converged "
            "becsum as well as the density: pass becsum = scf_result.becsum. It "
            "cannot be rebuilt from the density, and leaving it out is wrong by "
            "tenths of an eV"
        )

    hubbard_terms = None
    if calculation.is_hubbard:
        if ns is None:
            raise ValueError(
                "a fixed-density run with a Hubbard U needs the converged "
                "occupation matrix as well as the density: pass ns = "
                "scf_result.ns. It cannot be rebuilt from the density, and "
                "leaving the term out gives eigenvalues that look plausible "
                "and are wrong by the whole Hubbard shift"
            )
        _, _, hubbard_terms = calculation.hubbard_terms(jnp.asarray(ns))

    if calculation.functional.is_meta and tau is None:
        # The same argument the PAW branch above makes, for the same kind of
        # quantity. ``tau`` is a property of the *occupied states over the whole
        # Brillouin zone* and this function is handed a k-set that is usually a
        # different one -- a band path has no occupations at all. It cannot be
        # rebuilt here and leaving it out is not an approximation but a
        # different functional.
        raise NotImplementedError(
            f"a fixed-density run under {calculation.functional.name} needs the "
            "converged kinetic energy density as well as the density: pass "
            "tau = scf_result.tau. It is a property of the occupied states over "
            "the whole zone and cannot be rebuilt from a band path"
        )
    if calculation.magnetic_field is not None and field is None:
        # The same argument as ``becsum`` and ``ns``, one field along: what the
        # run converged under is not what the input asked for. It is refused
        # rather than approximated because the difference is a rigid Zeeman
        # shift of every eigenvalue, which looks exactly like a band structure.
        raise ValueError(
            "a fixed-density run of a calculation with a magnetic field or a "
            "constrained moment needs the field the SCF ended with: pass "
            "field = scf_result.magnetic_field and field_scale = "
            "scf_result.field_scale. Rebuilding it from the input re-applies a "
            "field that reducebf or the fixed-spin-moment scheme had already "
            "changed, which shifts every eigenvalue and still looks like a band "
            "structure"
        )
    potential = calculation.potential(
        density,
        1.0 if field_scale is None else float(field_scale),
        field,
        tau=tau,
    )
    _, ddd_paw = (
        calculation.onecenter(becsum, None if tau is None else potential.meta_c)
        if becsum else (None, None)
    )
    hamiltonians = calculation.hamiltonian(potential.v_scf, ddd_paw, hubbard_terms)
    return hamiltonians


def _warn_if_the_sign_axis_cuts_the_texture(calculation, density) -> None:
    """A fixed gradient axis, and a density whose moment turns through it.

    With every starting moment parallel, a gradient-corrected noncollinear run
    resolves the density as ``(n +- s |m|)/2`` with ``s`` the sign of ``m`` along
    that axis (``compute_ux``, :func:`~defuqumat.scf.potential.fixed_quantization_axis`),
    which keeps up as up across the node of a collinear magnet. The same rule on
    a texture that turns -- a commensurate spiral unfolded onto a supercell, a
    rotated helix -- flips ``s`` wherever the moment passes perpendicular to the
    axis while ``|m|`` is large, and the resolved spin density jumps there. The
    run converges and the gradient correction is simply another one: on the
    nickel-iodine chain of ``PLAN.md`` P123 it put the supercell's potential
    0.83 Ry from the spiral's at the same density, and its first-order
    spin-orbit energy a factor of 33 away. Starting the moments along the
    texture removes the axis, and the run takes ``|m|`` as the spiral does.
    Warned rather than refused because it is ``pw.x``'s own rule and a start
    that is parallel and a density that is not can be what was meant.
    """
    axis = getattr(calculation, "quantization_axis", None)
    if axis is None or not calculation.functional.is_gradient:
        return
    density = np.asarray(density)
    if density.ndim != 4 or density.shape[0] != 4:
        return
    moment = density[1:]
    size = np.sqrt(np.sum(moment**2, axis=0))
    largest = float(np.max(size))
    if largest <= 0.0:
        return
    along = np.abs(np.tensordot(np.asarray(axis, dtype=float), moment, axes=(0, 0)))
    cut = (size > SIGN_CUT_MOMENT * largest) & (along < SIGN_CUT_ANGLE * size)
    if np.any(cut):
        warnings.warn(
            "this gradient-corrected noncollinear run takes the sign of the "
            f"magnetization along a fixed axis {tuple(np.round(axis, 6))} "
            "(every starting moment is parallel, pw.x's lsign), and the density "
            f"it is handed turns through perpendicular to that axis at "
            f"{int(np.sum(cut))} grid points where the moment is over "
            f"{SIGN_CUT_MOMENT:g} of its largest: the resolved spin density jumps "
            "there, so the gradient correction is not the one this texture has. "
            "Start the moments along the texture (angle1/angle2 per species, or "
            "a STARTING_MOMENTS card) and the run takes |m| instead",
            stacklevel=3,
        )


def _require_a_matching_calculation(calculation, kpoints, k_batch, david) -> None:
    """Refuse a threaded ``calculation`` that the other arguments contradict.

    Each of the three would have shaped the build this replaces, so each is
    either redundant with the calculation or in conflict with it, and a
    conflict has no right answer to pick silently. ``kpoints`` is refused
    outright rather than compared: the calculation's plane-wave spheres,
    ``|k+G|^2`` and ``vkb(k)`` are already on its own k-set, and moving it is
    :meth:`~defuqumat.scf.driver.Calculation.at_kpoints`'s job, which the caller
    can do before handing it over.
    """
    if kpoints is not None:
        raise ValueError(
            "fixed_density_states was given both a calculation and kpoints: the "
            "calculation's plane-wave spheres and projectors are already built "
            "on its own k-set. Build it on the k-set wanted, or move it there "
            "with Calculation.at_kpoints, and pass kpoints = None"
        )
    # Compared as the eigensolver will read them, so that ``david = 4`` beside a
    # calculation built at ``None`` -- which *is* 4 -- is agreement.
    built_at = DAVID_NDIM if calculation.david is None else int(calculation.david)
    if david is not None and int(david) != built_at:
        raise ValueError(
            f"fixed_density_states was given david = {david} with a calculation "
            f"built at david = {built_at}: the Davidson subspace is "
            "fixed when the calculation is built, so pass david = None or build "
            "the calculation with the value wanted"
        )
    # ``"default"`` defers to the calculation: it says nothing about the chunk,
    # and resolving it through the platform's preset would refuse a speed-mode
    # calculation on a card (built at ``None``) handed over by its own caller.
    explicit = not (isinstance(k_batch, str) and k_batch == "default")
    if explicit and resolve_k_batch(k_batch) != calculation.k_batch:
        raise ValueError(
            f"fixed_density_states was given k_batch = {k_batch!r} with a "
            f"calculation built at k_batch = {calculation.k_batch!r}: the chunk "
            "size is fixed when the calculation is built, so pass the same "
            "k_batch to both"
        )


def _say_what_did_not_converge(steps, notcnv, ethr, conv_thr, nbnd, *,
                               stacklevel: int = 3) -> None:
    """Warn when the eigensolver ran out of iterations. Nothing used to.

    **The solver has always counted this and nothing has ever read it.** A
    fixed-density solve has no schedule behind it -- unlike an SCF, where an
    early iteration is *meant* to be loose and ``ethr`` tightens as the density
    settles -- so a k-point that exhausts its budget here is simply not solved,
    and its wavefunctions go into whatever asked for them.

    That is the quiet kind of wrong. Measured on a 1H-NbSe2 monolayer at the
    ``ethr = 4e-9`` that ``conv_thr = 1e-6`` produces: **seven of ten k-points
    hit the 100-step budget** with one to six bands unsettled, one of them
    degraded until its overlap lost positivity, and the tunnelling weight built
    on top of them looked entirely plausible. Loosening ``ethr`` by two decades
    converged every k-point in 15 to 35 steps and was 3.7x faster.

    So the message names the number of k-points, the worst band count, and the
    two knobs -- because the useful response is almost always to loosen
    ``conv_thr`` rather than to raise the iteration budget.

    The topology sources' fixed-density solve reports through here too
    (audit 2026-11-20b #23), with ``stacklevel`` pointing past its own frame.
    """
    unsettled = np.asarray(notcnv)
    if not unsettled.size or not (unsettled > 0).any():
        return
    stalled = int((unsettled > 0).sum())
    total = int(unsettled.size)
    worst = int(unsettled.max())
    taken = np.asarray(steps)
    warnings.warn(
        f"the fixed-density solve did not converge at {stalled} of {total} "
        f"k-points ({_unsettled_points(unsettled)}): up to {worst} of {nbnd} "
        f"bands are unsettled and the worst k-point took {int(taken.max())} "
        f"Davidson steps (the default budget is {MAX_ITERATIONS}), at ethr = "
        f"{ethr:.1e} (from conv_thr = {conv_thr:.1e}). There is no later iteration to fix "
        "this -- the density is fixed -- so these wavefunctions are what every "
        "quantity built on them will use. Loosen conv_thr (ethr is "
        "0.1 x conv_thr / nelec, QE's setup.f90 rule) before raising the "
        "iteration budget: a threshold the solve cannot reach costs the whole "
        "budget at every k-point and is where an overlap loses positivity",
        stacklevel=stacklevel,
    )


def _unsettled_points(unsettled: np.ndarray) -> str:
    """The k-points a solve left bands unsettled at, for a warning.

    ``unsettled`` is the solver's ``notcnv``, ``(nspin, nk)`` or ``(nk,)``; the
    k index is its last axis, and the first eight are named.
    """
    named = np.unique(np.argwhere(np.asarray(unsettled) > 0)[:, -1]).tolist()
    more = " ..." if len(named) > 8 else ""
    return f"k-point indices {named[:8]}{more}"


#: How much of a derived k-set's per-k tables memory mode builds at once,
#: bytes: a band path longer than this is walked a block at a time
#: (:func:`kset_blocks`).
KSET_BLOCK_BYTES = 64 * 2**20


def _per_k_table_bytes(calculation) -> float:
    """What ``calculation`` keeps on the device per k-point, bytes.

    The arrays with a k index that ``at_kpoints`` rebuilds for a new k-set: the
    sphere and its box and stick indices, ``|k+G|^2``, the projector core, and
    where they exist the gamma trick's ``-(k+G)`` index, a meta-GGA's ``k+G``
    and DFT+U's ``wfcU``.
    """
    arrays = [
        calculation.basis.planewaves.indices, calculation.basis.planewaves.mask,
        calculation.kinetic, calculation.fft_index,
        None if calculation.sticks is None else calculation.sticks.columns,
        None if calculation.sticks is None else calculation.sticks.index,
        calculation.projector_core.columns, calculation.projector_core.kg,
        calculation.fft_index_minus, calculation.kplusg,
        getattr(calculation, "wfcU", None) if calculation.is_hubbard else None,
    ]
    total = sum(int(np.prod(a.shape)) * a.dtype.itemsize
                for a in arrays if a is not None)
    return total / max(1, calculation.system.kpoints.nk)


def kset_blocks(calculation, kpoints):
    """``(blocks, widths)`` to walk a derived k-set a block at a time, or ``None``.

    **A long derived k-set is built a block at a time in memory mode**
    (``notes/GPU-MEMORY-NEXT.md`` item 6). A band path moved onto with ``at_kpoints``
    holds every point's per-k tables on the device while its solve walks the
    points in chunks: 1.65 MB per point on the NbSe2 monolayer, 1.4 GB on an
    800-point path. Where the store streams and the tables would pass
    :data:`KSET_BLOCK_BYTES`, the set is cut into blocks of
    :func:`~defuqumat.batching.k_chunks` (the last padded with repeats), each is
    its own ``at_kpoints``, and ``widths`` -- ``(npwx, nsticks, npw_min)`` over
    the whole set -- gives every block one shape, so they share one compilation.
    ``None`` walks the set whole: on a CPU, in speed mode, for a spiral (which
    ``at_kpoints`` refuses) and for a set that fits.
    """
    from defuqumat.basis.planewaves import sphere_widths
    from defuqumat.batching import k_chunks

    if calculation is None or kpoints is None or calculation.spiral:
        return None
    if resolve_wfc_store("default", calculation.memory_mode) != "stream":
        return None
    batch = max(1, calculation.k_batch or 1)
    per_k = max(1.0, _per_k_table_bytes(calculation))
    block = batch * max(1, int(KSET_BLOCK_BYTES // (per_k * batch)))
    if block >= kpoints.nk:
        return None
    system = calculation.system
    widths = sphere_widths(calculation.basis.smooth, kpoints, system.cell,
                           system.ecutwfc)
    return list(k_chunks(kpoints.nk, block)), widths


def threaded_calculation(calculation, system, kpoints, k_batch):
    """``(calculation, system, kpoints, k_batch)`` for a workflow handed a calculation.

    A workflow that is given the caller's own :class:`~defuqumat.scf.driver.
    Calculation` moves it to the k-set it needs with ``at_kpoints`` -- which
    shares every k-independent array, the augmentation table and the PAW
    tables among them, and follows the caller's memory mode -- instead of
    building a second one beside it (``notes/GPU-MEMORY-NEXT.md`` item 20). What
    comes back is ready for :func:`fixed_density_states`: ``kpoints = None``,
    the moved calculation's own system and chunk size. A spin spiral cannot be
    moved to another k-set that way, and a calculation of ``None`` is left to
    be built as before; both come back unthreaded.
    """
    if calculation is None:
        return None, system, kpoints, k_batch
    if kpoints is not None:
        if calculation.spiral:
            return None, system, kpoints, k_batch
        calculation = calculation.at_kpoints(kpoints_for_spin(kpoints, system.nspin))
    return calculation, calculation.system, None, calculation.k_batch


def spiral_path_calculation(calculation, system, pseudos, kpoints, k_batch, density):
    """The :class:`~defuqumat.scf.driver.Calculation` of a symmetrised spiral on a band path.

    A spin spiral run with symmetry refuses an explicit k-list, since the list
    cannot be checked to be the wedge of the spin space group
    (``_require_a_spiral_wedge``), and a spiral cannot be moved to another
    k-set with ``at_kpoints``. A band path is never reduced and nothing on it
    is group-averaged (the density, ``ns`` and ``becsum`` are the SCF's, held
    fixed), so the path is solved under ``nosym``, where the Hamiltonian at
    the SCF's density is the same operator. The one thing ``nosym`` moves is
    the FFT box: the group's fractional translations set its divisibility
    (``basis/builder.py:_fft_factors``), so a box that changes is refused by
    name, since the SCF's density does not live on it.

    Returns ``None`` where this does not apply: no ``kpoints``, a run that is
    not a spiral or is already ``nosym``, a spiral whose spin space group is
    the identity (nothing is refused there), or an automatic grid (which the
    wedge check reads as it is). With neither ``kpoints`` nor ``calculation``
    an explicit list on ``system`` is the path, which is what a
    ``calculation = 'bands'`` input carries. ``calculation`` is the SCF's, if
    given, and its two boxes are the reference; otherwise the density's shape
    is, for the dense box alone.
    """
    import dataclasses

    if kpoints is None and calculation is None and system.kpoints.grid is None:
        kpoints = system.kpoints
    if (kpoints is None or kpoints.grid is not None or not system.spiral
            or system.nosym):
        return None
    # Only where the spin space group is in use, which is where the wedge check
    # refuses the list: a spiral whose group is the identity is built on the
    # path as it is, with the crystal's box, and ``nosym`` would move a box
    # that the fractional translations of the crystal's own group sized.
    in_use = (calculation.use_symmetry if calculation is not None
              else system.symmetry_group().nsym > 1)
    if not in_use:
        return None
    path = dataclasses.replace(system, nosym=True)
    path = eqx.tree_at(lambda s: s.kpoints, path,
                       kpoints_for_spin(kpoints, system.nspin))
    built = Calculation(path, pseudos, k_batch=k_batch)
    if calculation is not None:
        what = "FFT boxes (dense, smooth)"
        grids = (tuple(built.basis.dense.grid), tuple(built.basis.smooth.grid))
        wanted = (tuple(calculation.basis.dense.grid),
                  tuple(calculation.basis.smooth.grid))
    else:
        what = "dense FFT box"
        grids = tuple(built.basis.dense.grid)
        wanted = tuple(np.shape(density)[-3:])
    if grids != wanted:
        raise NotImplementedError(
            "a band path of a spin spiral run with symmetry is solved under "
            f"nosym, and nosym gives this cell the {what} {grids} against "
            f"the SCF's {wanted}: the fractional translations of the group set "
            "the divisibility of the box, and the SCF's density is not on the "
            "new one. Run the SCF with nosym = .true."
        )
    return built


def fixed_density_bands(*args, **kwargs):
    """:func:`fixed_density_states` without the wavefunctions.

    The wavefunctions are ``(nspin, nk, nbnd, npwx)`` complex -- the largest
    array a run holds -- so the caller that does not need them says so by
    calling this, and the buffer is free as soon as this returns.
    """
    kwargs.setdefault("keep_states", False)
    calculation, system, eigenvalues, _ = fixed_density_states(*args, **kwargs)
    return calculation, system, eigenvalues


def run_nscf(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    density: jnp.ndarray,
    kpoints: KPoints | None = None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    ns: jnp.ndarray | None = None,
    tau: jnp.ndarray | None = None,
    becsum: tuple = (),
    field=None,
    field_scale: float | None = None,
    calculation: Calculation | None = None,
    memory_check: str | None = None,
) -> NSCFResult:
    """A full NSCF run: diagonalise, then occupy by the system's own scheme.

    ``system.occupations`` decides how -- fixed, smeared or tetrahedron -- so an
    input asking for ``occupations='tetrahedra'`` gets a tetrahedron Fermi level
    here exactly as it would from an SCF run, which is what makes the DOS of a
    metal consistent with the calculation that produced its density.

    ``calculation`` is the SCF's own, moved to ``kpoints`` rather than a second
    one built beside it (:func:`threaded_calculation`). ``memory_check`` is
    :func:`fixed_density_states`'.
    """
    calculation, system, kpoints, k_batch = threaded_calculation(
        calculation, system, kpoints, k_batch)
    calculation, system, eigenvalues = fixed_density_bands(
        system, pseudos, density, kpoints, nbnd, conv_thr, k_batch, ns, tau,
        becsum, field, field_scale, calculation=calculation,
        memory_check=memory_check,
    )
    wg, levels = calculation.occupations(jnp.asarray(eigenvalues))
    nspin = calculation.nspin
    return NSCFResult(
        kpoints=system.kpoints,
        eigenvalues=eigenvalues if nspin == 2 else eigenvalues[0],
        occupations=np.asarray(wg if nspin == 2 else wg[0]),
        fermi_energy=levels.get("fermi_energy"),
        homo=levels.get("homo"),
        lumo=levels.get("lumo"),
        nspin=nspin,
        fermi_energy_up=levels.get("fermi_energy_up"),
        fermi_energy_down=levels.get("fermi_energy_down"),
        ethr=fixed_density_ethr(conv_thr, calculation.nelec),
    )


def denser_grid(
    system: System,
    grid: tuple[int, int, int],
    shift: tuple[int, int, int] | None = None,
    cell: Cell | None = None,
    rotations: np.ndarray | None = None,
) -> KPoints:
    """The same crystal's irreducible wedge on a finer Monkhorst-Pack grid.

    Convenience for "SCF on the input's grid, DOS on a denser one": the symmetry
    used to reduce it must be the crystal's, so it is taken from the system
    rather than rediscovered, and the shift defaults to the input's own.

    The weights go through :func:`defuqumat.system.kpoints.for_spin`, because
    every constructor applies the spin degeneracy unconditionally and an LSDA
    run wants it halved. Skipping that step counts every electron twice on the
    denser grid, which does not fail -- it moves the Fermi level and integrates
    to the right electron count at the wrong energy.

    **The symmetry is the run's, not the crystal's**, and that is a different
    thing three ways. This used to call ``find_symmetries`` and reduce with
    whatever the lattice and the basis allow, which reduces a grid the SCF ran
    unreduced:

    * ``nosym`` means ``nsym = 1`` (``setup.f90``), and a **spin spiral
      reduces with its spin space group** (P155), not with the crystal's
      operations, which are not the spiral's: reducing with them would fold
      k-points the run deliberately kept apart;
    * a **magnetic** noncollinear run has the smaller group
      ``magnetic_symmetries`` returns, the magnetization being an axial vector,
      and has no ``-k = k``: ``time_reversal`` is off (``magnetic_sym`` in
      ``setup.f90``);
    * ``noinv`` turns time reversal off on its own.

    These are the four lines of :meth:`defuqumat.system.builder.System.
    _recelled_kpoints`, and they are duplicated rather than shared because that
    method rebuilds *this* system's grid where this builds a denser one. An
    explicit ``rotations`` keeps its own meaning: the caller owns it, and it is
    used as given.
    """
    cell = cell if cell is not None else system.cell
    own_rotations, time_reversal, t_rev = grid_symmetry(system)
    if rotations is None:
        rotations = own_rotations
    else:
        # An explicit ``rotations`` keeps its own meaning: the caller owns it,
        # and it carries no ``t_rev`` of its own.
        t_rev = None
    if shift is None:
        shift = system.kpoints.shift or (0, 0, 0)
    return kpoints_for_spin(
        KPoints.automatic(
            tuple(int(n) for n in grid),
            tuple(int(s) for s in shift),
            cell,
            precision=system.kpoints.precision,
            rotations=rotations,
            time_reversal=time_reversal,
            t_rev=t_rev,
        ),
        system.nspin,
    )


def grid_symmetry(system: System):
    """``(rotations, time_reversal, t_rev)`` a denser grid of *this run* is reduced with.

    The four lines above, factored out for the one caller that needs them
    twice: :func:`~defuqumat.workflows.nesting.run_nesting` reduces a grid with
    :func:`denser_grid` and then has to **unfold** it again with
    :func:`~defuqumat.system.kpoints.grid_equivalence`, which walks the same
    orbits. If the two disagree about the group, every point of the complete
    grid is mapped to the wrong representative and nothing raises -- the
    eigenvalues are simply somebody else's. That is the P28a family of bug and
    the reason this is one function rather than two copies.

    ``rotations`` is ``None`` for a ``nosym`` run, which is what ``KPoints.
    automatic`` reads as "return the complete grid".

    The rule itself is :meth:`~defuqumat.system.builder.System.grid_symmetry`,
    because the *tetrahedra* need the same triple and are built from
    :class:`~defuqumat.scf.driver.Calculation` as well as from here, which cannot
    import a workflow.
    """
    return system.grid_symmetry()
