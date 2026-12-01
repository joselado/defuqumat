"""The self-consistent field loop.

Following ``PW/src/electrons.f90``: from a starting density, build the
potential, diagonalise the Hamiltonian, rebuild the density from the occupied
states, and mix -- until the density stops changing.

The loop itself stays in Python because its termination test depends on the
values being computed (rule: data-dependent control flow does not belong inside
``jit``). The work inside one iteration is what gets compiled.

The total energy is assembled exactly as QE prints it, term by term, because
comparing the decomposition rather than only the total is what localises an
error to one physical contribution:

    E = (eband + deband) + E_Hartree + E_xc + E_Ewald [+ smearing (-TS)]

``eband`` is the sum of occupied eigenvalues, which double-counts the Hartree
and exchange-correlation energies; ``deband = -int rho v_scf`` removes exactly
that double counting, so their sum is the kinetic plus external-potential
energy that QE labels "one-electron contribution".

**Spin.** With ``nspin = 2`` the density, the potential, ``becsum``, ``D_ij``,
the eigenvalues and the wavefunctions all grow a leading channel axis, and one
SCF iteration diagonalises a *different Hamiltonian per channel* -- same kinetic
term and same local pseudopotential, different self-consistent potential and
different ``D_ij``. QE arranges this by storing both channels in a single
k-point list of length ``2 nks`` with ``isk(ik)`` saying which; here the channel
is an explicit axis and the loop over it is a Python loop, since ``nspin`` is
static and two Hamiltonians are two compiled kernels either way. What must not
change is that ``k`` stays the leading *independent* axis inside each channel,
because that is the axis the batching and the eventual sharding use.

**Noncollinear.** With ``nspin = 4`` there is again *one* Hamiltonian, not two:
the spin channels are not separate problems but the two components of a single
spinor, and the loop below therefore runs once. What grows is the state itself
-- ``2 npwx`` numbers instead of ``npwx``
(:class:`~defuqumat.hamiltonian.noncollinear.SpinorHamiltonian`) -- and, when the
calculation carries a magnetization, the density and the potential, which become
``(n, m_x, m_y, m_z)``. The spin-channel axis of every array is kept at length
one so that occupations, mixing and the result objects need no third case; it is
``npol`` and ``nspin_mag`` that carry the noncollinear shapes, not ``nspin``.
"""

from __future__ import annotations

import copy
import dataclasses
import time
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import equinox as eqx
import os

import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.basis.builder import Basis, build_basis, widen_for_displaced_sphere
from defuqumat.config import band_precision_is_mixed, resolve_band_precision
from defuqumat.basis.planewaves import build_plane_wave_basis
from defuqumat.basis.interpolate import pair_to_dense, pair_to_smooth, to_dense, to_smooth
from defuqumat.basis.gvectors import displaced_gvectors
from defuqumat.basis.sticks import Sticks, build_sticks
from defuqumat.basis.fft import g_to_r, r_to_g
from defuqumat.hamiltonian.noncollinear import SpinorHamiltonian
from defuqumat.hamiltonian.operator import Hamiltonian
from defuqumat.pseudo.atomic import (
    atomic_wavefunctions,
    spinor_atomic_wavefunctions,
)
from defuqumat.paw.onecenter import build_paw
from defuqumat.hubbard.energy import (
    coefficients_from_setup,
    hubbard_energy,
    hubbard_potential,
    ns_ddot,
)
from defuqumat.hubbard.ftm import require_kept_targets
from defuqumat.hubbard.manifold import build_hubbard_setup
from defuqumat.hubbard.occupations import (
    adjust_ns,
    build_ns_symmetry,
    initial_ns,
    initial_ns_noncollinear,
    ns_shape,
    occupation_matrix,
)
from defuqumat.hubbard.operator import HubbardTerm, block_potential
from defuqumat.hubbard.projectors import build_hubbard_projectors
from defuqumat.hubbard.orbitals import ns_distances
from defuqumat.paw.symmetry import build_becsum_symmetry
from defuqumat.pseudo.average import datasets_for_run
from defuqumat.pseudo.augmentation import TabulatedAugmentation, build_augmentation
from defuqumat.pseudo.potentials import (
    combine_species,
    species_atomic_charge,
    species_core_charge,
    species_local_potential,
    starting_charge,
)
from defuqumat.pseudo.projectors import build_projector_core, projector_channels
from defuqumat.pseudo.upf import Pseudopotential
from defuqumat.pseudo.spinorbit import (
    becsum_transform,
    build_spin_orbit,
    spin_traced_sandwich,
)
from defuqumat.batching import (
    fetch_wavefunctions, k_chunks, map_k, park_wavefunctions, resolve_band_batch,
    resolve_ethr_floor, resolve_fft_layout, resolve_k_batch, resolve_memory_mode,
    resolve_plane_chunk, resolve_projectors, resolve_scf_wfc_store, resolve_wfc_store,
)
from defuqumat.eager import compiled
from defuqumat.scf.continuation import (
    ContinuedState, carried_tau, continued_state, depolarize_tau,
)
from defuqumat.parallel import PoolStore, current_pools, poll_stop
from defuqumat.scf.streaming import (
    is_host_store, stream_becsum, stream_densities, stream_diagonalize,
    stream_start,
)
from defuqumat.scf.density import (
    becsum,
    kinetic_energy_density,
    spinor_becsum,
    spinor_kinetic_energy_density,
    spinor_sum_band,
    sum_band,
)
from defuqumat.scf.cutoff2d import refuse_cutoff_2d, require_a_2d_cell
from defuqumat.scf.ewald import build_ewald
import defuqumat.scf.mixing as mixing_module
from defuqumat.scf.mixing import (
    DENSITY_DEPENDENT,
    LDOS_DEPENDENT,
    PRECONDITIONED,
    AndersonMixer,
    SphereLayout,
    SpiralSphereLayout,
    get_mixer,
    kerker_preconditioner,
    kerker_preconditioner_g,
    local_tf_preconditioner,
    local_tf_preconditioner_g,
    ldos_preconditioner,
    ldos_preconditioner_g,
    resolve_mixing_space,
)
from defuqumat.scf.residual import (PooledScfResidual, make_residual,
                                    refuse_residual_occupations)
from defuqumat.scf.robust import (CONDITION_LIMIT, CONDITION_LIMIT_RESTART,
                                  ROBUST_MODES, HamiltonianDamping, Supervisor,
                                  vacuum_fraction)
from defuqumat.scf.solvers import get_scf_solver
from defuqumat.scf.occupations import smearing_order
from defuqumat.scf.occupations import (
    _nint,
    cut_gaps,
    fixed_occupations,
    input_occupations,
    occupied_counts,
    smeared_occupations,
    smearing_entropy,
    spin_electron_counts,
    tetrahedra_for,
    tetrahedron_occupations_spin,
)
from defuqumat.scf.sawtooth import build_sawtooth, sawtooth_potential
from defuqumat.scf.berryfield import BerryFieldSetup, require_a_berry_field_regime
from defuqumat.scf.fields import (ATOM_RESOLVED, DRIVEN_LEAVES, FADED_FIELD, FEEDBACK,
                                FEEDBACK_ATOMIC, FSM_ANGLE_TOLERANCE,
                                FSM_TOLERANCE, VANISHING_MOMENT, MagneticField,
                                constraint_targets)
from defuqumat.scf.locals import build_local_regions, get_locals
from defuqumat.scf.sourcefree import refuse_source_free
from defuqumat.scf.potential import (
    Potential,
    as_potential_components,
    fixed_quantization_axis,
    resolve_noncollinear_gga,
    spiral_box_frequencies,
    scf_accuracy,
    scf_accuracy_split,
    tau_accuracy,
    rho_ddot_vector,
    tau_ddot_vector,
    ns_ddot_vector,
    v_of_rho,
    warn_about_the_vacuum_hold,
)
from defuqumat.scf.residual_split import becsum_residual, residual_bins
from defuqumat.xc.mgga import thomas_fermi_tau
from defuqumat.xc.functional import functional_of, resolve_functional
from defuqumat.solvers import get_eigensolver
from defuqumat.solvers.davidson import (
    ETHR_MIN,
    MAX_ITERATIONS,
    empty_band_threshold,
    starting_vectors,
    degeneracy_tolerance,
)
from defuqumat.solvers.subspace import rayleigh_ritz
from defuqumat.system.builder import System
from defuqumat.system.cell import fold_radius, pair_separation_bound
from defuqumat.system.kpoints import KPoints, covers_a_whole_grid, is_reduced
from defuqumat.system.spiral import spiral_cartesian, spiral_kcart, spiral_kpoints
from defuqumat.system.symmetry import (
    apply_symmetry_maps,
    atom_mapping,
    cartesian_rotations,
    magnetization_signs,
    subset_atom_mapping,
    symmetry_maps,
    symmetrize_atom_displacement_density,
    symmetrize_atom_displacement_spin_density,
    symmetrize_tensor_density,
    symmetrize_magnetization,
    symmetrize_spin_vector_density,
    symmetrize_vector_density,
)
from defuqumat.units import RY_TO_EV
from defuqumat.vdw.registry import build_vdw_correction, vdw_options

__all__ = ["SCFResult", "Calculation", "run_scf", "default_nbnd",
           "band_thresholds", "EMPTY_BAND_OCCUPATION"]


# The iteration body is compiled in three units rather than one, because the
# occupation weights that separate them are decided on the host: the Fermi level
# is a bisection whose bracket is data. Everything on either side of that
# decision is one compiled kernel each, so a whole SCF iteration costs three
# dispatches instead of the hundreds the eager version issued.

@jax.jit
def _field_potential(field, rho_r, cell, scale):
    """``add_bfield``: the potential of the external fields and the constraint."""
    return field.potential(rho_r, cell, scale)


class LocalTerms(NamedTuple):
    """What a Hamiltonian takes from the frozen potential, none of it k-dependent.

    Built by :meth:`Calculation.local_terms` and consumed by
    :meth:`Calculation.hamiltonian_from`. ``potentials`` holds one smooth-grid
    potential per Hamiltonian -- one per channel of a collinear run, or the one
    ``(nspin_mag, ...)`` stack of a spinor run -- and ``waves`` the same fields
    with their ``xy`` plane contiguous. ``deeq`` is ``newd``'s ``D_ij``, or
    ``None`` on a norm-conserving scalar run.
    """

    potentials: tuple
    waves: tuple
    deeq: object


#: The :class:`System` fields a rigid turn of the magnetic texture changes, and
#: the only ones :meth:`Calculation.with_texture` lets differ.
_TEXTURE_FIELDS = ("angle1", "angle2", "starting_moments")


def _same_value(first, second) -> bool:
    """Whether two values are the same pytree with bitwise-equal leaves.

    Static fields are in the tree structure and are compared there; array
    leaves are compared exactly, shape and dtype included.
    """
    if first is second:
        return True
    leaves, structure = jax.tree_util.tree_flatten(first)
    others, other_structure = jax.tree_util.tree_flatten(second)
    if structure != other_structure or len(leaves) != len(others):
        return False
    for a, b in zip(leaves, others):
        if isinstance(a, (np.ndarray, jax.Array)) or isinstance(b, (np.ndarray, jax.Array)):
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
                return False
        elif a != b:
            return False
    return True


#: ``source_free`` is Elk's ``nosource`` and is an input flag, so it is static;
#: so is ``noncollinear_gga``, which picks a branch of the functional.
#: ``quantization_axis`` is **not**, although it cannot change during one SCF:
#: :meth:`Calculation.with_texture` turns it with the texture, and as a static
#: argument it made every orientation of a scan or a relaxation a new executable
#: here and, since the torque's derivative traces this function, a new kept
#: program there (``OPEN.md`` Part XXIII item 14). It is passed as an array
#: (:meth:`Calculation._axis_argument`), or as ``None`` when there is no fixed
#: axis, and that difference is in the pytree's structure, so the branch it
#: selects is still taken at trace time.
_potential_of_rho = jax.jit(v_of_rho, static_argnums=(8, 9, 11))
_accuracy = jax.jit(scf_accuracy)
_accuracy_split = jax.jit(scf_accuracy_split)
#: ``tauk_ddot``, added to ``accuracy`` the way ``ns_ddot`` is rather than fused
#: into ``scf_accuracy_split``: it is a different array and needs its own
#: transform whatever happens, so fusing saves no FFT, and leaving that function
#: untouched is what guarantees a non-meta run does not move by an ulp.
_tau_accuracy = jax.jit(tau_accuracy)
#: ``rho_ddot``'s terms as vectors, for the Anderson fit (:func:`_rho_ddot_metric`).
_rho_ddot_vector = jax.jit(rho_ddot_vector)
_tau_ddot_vector = jax.jit(tau_ddot_vector)
_ns_ddot_vector = jax.jit(ns_ddot_vector)


#: Where ``ethr`` starts, from ``PW/src/setup.f90``: the starting potential is a
#: superposition of atomic charges and is nowhere near self-consistent, so there
#: is nothing to be gained by diagonalising against it accurately.
ETHR_INIT = 1.0e-2


#: ``startingwfc`` values :meth:`Calculation.starting_wavefunctions` builds.
#: ``'atomic+random'`` is ``pw.x``'s default (``read_namelists.f90:2322``) and
#: this code's since 2026-11-27; ``'atomic'`` is the start without the factor,
#: which is what every run here was before that date. ``pw.x``'s ``'random'``
#: and ``'file'`` are not built and are refused by name.
STARTINGWFC = ("atomic+random", "atomic")

#: ``0.05_DP`` in ``init_wfc``'s ``atomic+random`` (``wfcinit.f90:356``):
#: each coefficient of an atomic orbital is multiplied by
#: ``1 + 0.05 rr1 exp(2 pi i rr2)``, ``rr1`` and ``rr2`` uniform in [0, 1).
#: Shared with the factor a relaxation puts on its carried states
#: (:data:`~defuqumat.workflows.relax.CARRIED_NOISE`).
ATOMIC_RANDOM_NOISE = 0.05

#: The key :func:`atomic_random_factor` draws from. Any fixed value: what
#: matters is that a run draws the same numbers at every k-point and in every
#: chunk. It is not ``starting_vectors``' ``PRNGKey(0)``, although the two never
#: draw in the same start (the factor is applied only when there is no random
#: top-up).
ATOMIC_RANDOM_SEED = 1


def atomic_random_factor(count: int, npol: int, width: int, padded: int, dtype):
    """``init_wfc``'s ``atomic+random`` factor, ``(count, npol * padded)``.

    ``1 + 0.05 rr1 exp(2 pi i rr2)`` for each of ``count`` vectors, each of
    their ``npol`` components and each of the ``width`` plane waves of the
    sphere (``wfcinit.f90:324-356``). **One draw for every k-point**, where
    ``pw.x`` draws again at each one from ``randy``'s running sequence: the
    factor then has no k axis, so a streamed chunk, a k-point pool and the
    whole set multiply their rows by the same numbers, and the factor adds no
    chunk dependence of its own. It is drawn at the sphere's own ``width`` and
    padded with ones to ``padded`` per component, for the reason
    :func:`~defuqumat.solvers.davidson.starting_vectors` draws at it: a padded
    basis (a spiral scan's common shape) then perturbs its plane waves with
    the unpadded run's numbers. ``dtype`` is the complex type of the vectors
    it multiplies; the draw is made in its real type.
    """
    first, second = jax.random.split(jax.random.PRNGKey(ATOMIC_RANDOM_SEED))
    real = jnp.finfo(dtype).dtype
    size = jax.random.uniform(first, (count, npol, width), dtype=real)
    angle = (2.0 * jnp.pi) * jax.random.uniform(second, (count, npol, width), dtype=real)
    factor = 1.0 + ATOMIC_RANDOM_NOISE * size * jax.lax.complex(jnp.cos(angle), jnp.sin(angle))
    if width != padded:
        factor = jnp.pad(factor, ((0, 0), (0, 0), (0, padded - width)),
                         constant_values=1.0)
    return factor.reshape(count, npol * padded)


def require_known_startingwfc(startingwfc: str) -> None:
    """Refuse a ``startingwfc`` this code does not build, by name."""
    if startingwfc in STARTINGWFC:
        return
    if startingwfc in ("random", "file"):
        raise NotImplementedError(
            f"startingwfc = {startingwfc!r} is a pw.x value this code does not "
            f"build; the first SCF starts from {STARTINGWFC[0]!r} (the default) "
            f"or {STARTINGWFC[1]!r}. A start from given states is run_scf's "
            "starting_wavefunctions or starting_from")
    raise ValueError(
        f"unknown startingwfc {startingwfc!r}; use one of {list(STARTINGWFC)}")


#: Above this relative residual, the density a run is starting from is not
#: invariant under the group the run will symmetrise with, and the first
#: iteration will average part of it away
#: (:meth:`Calculation.symmetry_residual`).
#:
#: **1e-3 is a threshold on a quantity that is round-off or order one**, not a
#: tolerance with physics in it. A seed built from the input file's own cards is
#: invariant by construction -- the magnetic filter cut the group down to the
#: operations that leave the stated texture alone -- so the measured figure
#: there is 1e-16-ish; a seed handed in by hand under a group that does not
#: belong to it loses a finite fraction of its magnetization, which is what
#: P75's cycloid did. Nothing lands in between, and the value is set where
#: ``FSM_TOLERANCE`` is for that reason: far above any round-off and far below
#: any real loss.
SYMMETRY_SEED_RESIDUAL = 1.0e-3


#: Below this fractional occupation a band is "empty" for the purposes of the
#: eigensolver, and is converged to ``empty_ethr`` instead of ``ethr``
#: (``PW/src/sum_band.f90:125``: ``WHERE( wg(:,ik) / wk(ik) < 0.01D0 )``).
#:
#: **The test is on the fractional occupation and not on ``wg``.** QE's k-point
#: weight already carries the spin degeneracy -- ``wk`` sums to 2 per channel
#: unpolarized and to 1 when there are two channels -- so dividing by it is what
#: makes 0.01 mean the same thing at ``nspin = 1``, at ``nspin = 2`` and for a
#: spinor band. This code's ``KPoints.weights`` follows the same convention
#: (``for_spin`` divides by ``DEGSPIN``), and every occupation routine here
#: builds ``wg`` as ``weights * f`` with ``f`` in [0, 1], so the ratio is the
#: fractional occupation directly and the literal is transcribed unscaled.
EMPTY_BAND_OCCUPATION = 0.01


def band_thresholds(ethr, wg=None, weights=None, *, shape=None,
                    diago_full_acc: bool = False):
    """QE's per-band diagonalisation threshold, ``(nspin, nk, nbnd)`` in Ry.

    ``sum_band.f90:118-128`` and ``cegterg.f90:129`` between them:

    * every band starts at full accuracy (``btype = 1``, ``init_run.f90:149``);
    * unless ``diago_full_acc``, a band whose fractional occupation
      ``wg / wk`` is below :data:`EMPTY_BAND_OCCUPATION` becomes ``btype = 0``;
    * a ``btype = 0`` band is converged to ``max(5 ethr, 1e-5)`` instead
      (:func:`~defuqumat.solvers.davidson.empty_band_threshold`).

    ``wg = None`` -- the **first** SCF iteration, which has no occupations yet --
    gives every band ``ethr``, which is exactly what ``pw.x`` does: ``btype`` is
    all ones out of ``init_run`` and ``sum_band`` only overwrites it after the
    first diagonalisation. It is also why the first iteration is the control
    experiment for this feature: it must be identical with the switch either
    way.

    A **zero-weight** k-point keeps full accuracy for all its bands, which is
    ``sum_band``'s ``FORALL( ik = 1:nks, wk(ik) > 0.D0 )`` and matters for the
    ``nscf``-with-extra-k-points case (``non_scf.f90:107-110``). It is masked
    explicitly rather than left to a ``0/0`` comparing false.

    Args:
        ethr: the scheduled scalar threshold for the occupied bands, in Ry.
        wg: ``(nchannel, nk, nbnd)`` occupation weights from the previous
            diagonalisation, or ``None``.
        weights: ``(nk,)`` k-point weights, the ``wk`` above.
        shape: the ``(nchannel, nk, nbnd)`` to return when ``wg`` is ``None``.
        diago_full_acc: ``pw.x``'s switch. ``True`` leaves ``btype`` all ones,
            so every band is held to ``ethr`` and this returns a constant --
            the behaviour this package had before the vector existed.

    **One deviation from ``pw.x``, stated rather than left implicit:** QE never
    resets ``btype`` between SCFs in one process (it is written in exactly two
    places, ``init_run.f90:149`` and ``sum_band.f90:122-126``), so the second
    ionic step of a relaxation diagonalises its first iteration with the
    previous geometry's flags. Every :func:`run_scf` here starts from
    ``wg = None`` instead, which is full accuracy for every band, and a
    continuation through ``starting_from`` does not carry ``wg`` either: the
    seed can cross a change of spin regime or of band count, so its occupations
    are not this run's, and the run it seeds starts at ``ETHR_INIT`` in any
    case, where full accuracy costs one iteration of the conservative
    direction.

    **A resume from a checkpoint is the exception, and used to be the same
    case.** It comes back with ``ethr`` restored *converged*, so a flat
    threshold at that value holds every empty band to a tolerance a
    steady-state iteration never asks of them -- 5.5 Davidson steps against
    1.0 on two-atom silicon at ``nbnd = 40``, and the whole 100-step budget on
    a 45-atom slab at ``nbnd = 403``. The checkpoint carries ``occupations``,
    so ``run_scf`` feeds them back as ``wg`` and the resumed iteration gets the
    thresholds the uninterrupted one had (``OPEN.md`` Part VIII item 3).

    The result is wrapped in ``stop_gradient``: ``wg`` is a differentiable
    function of the eigenvalues through ``smeared_occupations``, and a tangent
    that vanishes silently at a comparison is the trap this project has hit
    five times elsewhere. Better said than implied.
    """
    if wg is None and shape is None:
        raise ValueError("band_thresholds needs either wg or an explicit shape")
    target = tuple(shape) if wg is None else tuple(np.shape(wg))
    full = jnp.full(target, float(ethr))
    if diago_full_acc or wg is None:
        return jax.lax.stop_gradient(full)

    wg = jnp.asarray(wg)
    weights = jnp.asarray(weights)[None, :, None]
    positive = weights > 0.0
    # ``jnp.where`` on the *divisor* rather than on the result: the masked
    # k-points must not go through a division by zero at all, since a NaN that
    # happens to compare false is not what the Fortran says.
    occupancy = wg / jnp.where(positive, weights, 1.0)
    empty = positive & (occupancy < EMPTY_BAND_OCCUPATION)
    return jax.lax.stop_gradient(
        jnp.where(empty, empty_band_threshold(ethr), full)
    )


@partial(jax.jit, static_argnames=("grid",))
def _symmetrize(rho_r, fft_index, grid, maps):
    """Impose the crystal symmetry on a real-space density, in one kernel.

    Per channel: a collinear symmetry operation acts on positions and leaves
    the spin alone, so it symmetrises the two densities independently. (QE
    symmetrises in the ``(up, down)`` representation too -- ``sym_rho`` runs
    before ``rhoz_or_updw`` converts.)
    """
    permutations, phases = maps

    def channel(rho):
        rho_g = apply_symmetry_maps(r_to_g(rho, fft_index), permutations, phases)
        return jnp.real(g_to_r(rho_g, fft_index, grid))

    return jax.vmap(channel)(rho_r)


def require_a_spin_flip_regime(system) -> None:
    """Refuse a collinear run whose group swaps the spins, where nothing swaps.

    ``use_spinflip`` (QE's ``colin_mag = 2``) keeps operations that carry an
    up state at ``k`` onto a down state at ``S k``. On the k-set they reduce, a
    sum over the wedge of one channel alone is not that channel's zone sum, and
    a per-atom object of one channel has to be averaged with the other
    channel's on the image atom. The density is (:func:`_symmetrize_spin_flip`),
    and so are ``becsum`` (:class:`~defuqumat.paw.symmetry.BecsumSymmetry`) and
    the Hubbard occupations (:class:`~defuqumat.hubbard.occupations.NsSymmetry`);
    what is refused here is everything that would read a channel on its own
    without the swap, each by name.
    """
    reasons = []
    if system.two_fermi_energies:
        reasons.append(
            "tot_magnetization (two Fermi levels, each fixed by one channel's "
            "count on the wedge, which is not that channel's zone count when "
            "an operation swaps the spins)")
    if system.constrained_magnetization != "none":
        reasons.append(
            f"constrained_magnetization = '{system.constrained_magnetization}' "
            "(a constrained moment is odd under the spin flip)")
    if str(getattr(system, "occupations", "")).startswith("tetrahedra"):
        reasons.append(
            f"occupations = '{system.occupations}' (a tetrahedron corner mapped "
            "by an operation that swaps the spins needs the other channel's "
            "eigenvalues)")
    if reasons:
        raise NotImplementedError(
            "use_spinflip = .true. is not implemented with "
            + "; ".join(reasons)
            + ". Run with use_spinflip = .false., which drops the operations "
            "that swap the spins and loses only k-points")


@partial(jax.jit, static_argnames=("grid",))
def _symmetrize_spin_flip(rho_r, fft_index, grid, maps, signs):
    """:func:`_symmetrize` for a collinear group whose operations may swap spins.

    ``sym_rho`` under ``colin_mag = 2`` (``symme.f90:960-1030``) adds
    ``rho_down`` to the ``up`` sum, and the other way round, for an operation
    with ``t_rev = 1``. The same average written on the charge and the
    magnetization is one sign per operation: the charge ``up + down`` is
    symmetrised exactly as before, and the magnetization ``up - down`` with the
    phases multiplied by ``signs`` (``-1`` on a flipped operation). Nothing is
    rotated, because a collinear moment is a scalar here, not an axial vector.
    """
    permutations, phases = maps

    def averaged(field, weights):
        rho_g = apply_symmetry_maps(r_to_g(field, fft_index), permutations, weights)
        return jnp.real(g_to_r(rho_g, fft_index, grid))

    charge = averaged(rho_r[0] + rho_r[1], phases)
    flipped = phases * jnp.asarray(signs, dtype=rho_r.dtype)[:, None]
    magnetization = averaged(rho_r[0] - rho_r[1], flipped)
    return jnp.stack([0.5 * (charge + magnetization), 0.5 * (charge - magnetization)])


def _require_a_spiral_wedge(system, symmetries, augmented: bool) -> None:
    """Refuse a symmetrised spiral the spin space group was not written for.

    Three regimes, each by name: an augmented dataset, whose ``becsum`` is
    symmetrised as an axial vector (:mod:`defuqumat.paw.symmetry`) where a
    spiral's is a scalar per component; DFT+U, whose occupation matrices are
    turned the same way; and a k-set that is not the wedge of *this* group --
    an explicit list, or a grid reduced with another group, which is what a
    ``System`` built by ``dataclasses.replace`` from a non-spiral one carries.
    The k-set is compared with the wedge the group gives on the same grid,
    point by point and weight by weight, so a k-set that happens to equal it is
    accepted, being exactly the one a reader-built spiral would have.
    """
    if augmented:
        raise NotImplementedError(
            "a spin spiral with an ultrasoft or PAW dataset needs nosym = .true.: "
            "becsum is symmetrised as an axial vector, and a spiral's "
            "rotated-frame becsum is permuted without turning"
        )
    if system.hubbard is not None:
        raise NotImplementedError(
            "a spin spiral with DFT+U needs nosym = .true.: the occupation "
            "matrices are symmetrised with the spin turned with the lattice, "
            "which the spin space group does not do"
        )
    if getattr(system, "lspinorb", False):
        # The reader refuses this pair (``_spiral_q``); a ``System`` built
        # without it reaches here at ``soc_scale = 0``, and the one use of such
        # a spiral is ``spiral_spin_orbit_energy``, a wedge sum of a term that
        # breaks the group.
        raise NotImplementedError(
            "a spin spiral with lspinorb = .true. needs nosym = .true.: the "
            "spin space group the k-set is reduced with is not a symmetry of "
            "the spin-orbit coupling that spiral_spin_orbit_energy adds on top"
        )
    kpoints = system.kpoints
    if kpoints.grid is None:
        raise NotImplementedError(
            "a spin spiral with symmetry needs an automatic k-grid, or nosym = "
            ".true.: an explicit list cannot be checked to be the wedge of the "
            "spin space group"
        )
    wedge = KPoints.automatic(
        kpoints.grid, kpoints.shift or (0, 0, 0), system.cell,
        precision=kpoints.precision,
        rotations=symmetries.rotation_array(), time_reversal=False,
    )
    ours = np.asarray(kpoints.crystal(system.cell))
    theirs = np.asarray(wedge.crystal(system.cell))
    same = ours.shape == theirs.shape and bool(
        np.allclose(ours, theirs, atol=1.0e-8)
        and np.allclose(np.asarray(kpoints.weights) / np.sum(kpoints.weights),
                        np.asarray(wedge.weights) / np.sum(wedge.weights),
                        atol=1.0e-12)
    )
    if not same:
        raise NotImplementedError(
            f"a spin spiral needs nosym = .true. or the k-set reduced with its "
            f"spin space group: this one has {len(ours)} points where the "
            f"{symmetries.nsym} operations that fix q = {tuple(system.spiral_q)} "
            f"give {len(theirs)} -- built from a system that was not a spiral, "
            f"or at another q -- and a k-set reduced with another group is "
            f"the wrong wedge"
        )


@partial(jax.jit, static_argnames=("grid",))
def _symmetrize_noncollinear(rho_r, fft_index, grid, maps, rotations):
    """``sym_rho``'s ``nspin = 4`` branch: a scalar and an axial vector field.

    The charge is symmetrised exactly as it is in any other regime; the three
    magnetization components are *not* three scalars -- a symmetry operation
    rotates them into each other, with a sign for the axial character and
    another for time reversal. Doing them independently is not a worse average
    but a different, wrong, symmetry: on bcc iron with the moment along ``x`` it
    keeps only the component the operations happen to leave alone.
    """
    permutations, phases = maps
    charge_g = apply_symmetry_maps(r_to_g(rho_r[0], fft_index), permutations, phases)
    magnetization_g = jnp.stack([r_to_g(rho_r[i], fft_index) for i in (1, 2, 3)])
    magnetization_g = symmetrize_magnetization(
        magnetization_g, permutations, phases, rotations
    )
    stacked = jnp.concatenate([charge_g[None], magnetization_g], axis=0)
    return jax.vmap(lambda rho_g: jnp.real(g_to_r(rho_g, fft_index, grid)))(stacked)


@partial(jax.jit, static_argnames=("grid", "k_batch", "band_batch", "plane_chunk"))
def _density_of_bands(psi, fft_index, grid, weights, cell, k_batch,
                      fft_index_minus=None, band_batch="default", sticks=None,
                      plane_chunk=None):
    """``sum_band`` on the smooth grid, in one kernel.

    The symmetrisation used to be fused in here. It cannot be any more: it acts
    on the dense grid, and with a double grid the density has to be lifted there
    first.
    """
    return sum_band(psi, fft_index, grid, weights, cell, k_batch,
                    fft_index_minus=fft_index_minus, band_batch=band_batch,
                    sticks=sticks, plane_chunk=plane_chunk)


@partial(jax.jit, static_argnames=("grid", "k_batch", "gamma_only", "band_batch"))
def _kinetic_of_bands(psi, fft_index, grid, weights, cell, kplusg, k_batch,
                      gamma_only=False, band_batch="default"):
    """``sum_band``'s meta-GGA branch on the smooth grid, in one kernel."""
    return kinetic_energy_density(psi, fft_index, grid, weights, cell, kplusg,
                                  k_batch, gamma_only, band_batch)


@partial(jax.jit, static_argnames=("grid", "nspin_mag", "k_batch", "band_batch"))
def _spinor_kinetic_of_bands(psi, fft_index, grid, weights, cell, kplusg,
                             nspin_mag, k_batch, band_batch="default"):
    """The same for spinors: ``tau`` on the Pauli basis."""
    return spinor_kinetic_energy_density(
        psi, fft_index, grid, weights, cell, kplusg, nspin_mag, k_batch,
        band_batch,
    )


@jax.jit
def _paw_deband(ddd_paw, augmentation, becsum_):
    """``sum_s sum_a sum_ij ddd_paw^a_ij becsum^a_ij``, out of the block matrix.

    Reading the blocks back out of the assembled ``(nspin, nkb, nkb)`` matrix
    rather than keeping them separately is deliberate: it is the *same* array
    the Hamiltonian used, so the two cannot drift apart.
    """
    total = jnp.asarray(0.0)
    nspin = ddd_paw.shape[0]
    for values, atoms in zip(becsum_, augmentation.species_atoms):
        if values is None or not atoms:
            continue
        nh = values.shape[-1]
        for n, atom in enumerate(atoms):
            start = augmentation.channel_offsets[atom]
            block = jax.lax.dynamic_slice(
                ddd_paw, (0, start, start), (nspin, nh, nh)
            )
            total = total + jnp.sum(block * values[:, n])
    return total


def _ns_dtypes(ns):
    """``(ns's dtype, the real type its parts are in)``.

    ``complex128 -> float64``, ``complex64 -> float32``, and a real ``ns``
    gives its own type twice. Read off the array rather than written down, for
    the reason :mod:`defuqumat.config` gives: single precision has to stay viable,
    and a hardcoded ``complex128`` is how it stops being.
    """
    dtype = np.asarray(ns).dtype
    return dtype, np.empty(0, dtype).real.dtype


def _pack_ns(ns, dtype, real):
    """``ns`` as a flat real vector the mixer can carry."""
    packed = np.ascontiguousarray(ns, dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        packed = packed.view(real)
    return packed.ravel()


def _turn_packed_ns(vector, offset, shape, dtype, omega):
    """Turn the ``ns`` block of a packed mixer vector in its spin indices (I112).

    The block starts at ``offset`` and is :func:`_pack_ns` of an ``ns`` of
    ``shape`` and ``dtype``, as :func:`_mix` packs it after ``becsum``; it is
    unpacked, turned by :func:`~defuqumat.scf.orientation.rotate_ns` and packed
    back in place, and the rest of ``vector`` is left alone. Host-side, as the
    history it acts on is.
    """
    from defuqumat.scf.orientation import rotate_ns

    real = np.empty(0, dtype).real.dtype
    vector = np.array(vector, copy=True)
    size = _pack_ns(np.zeros(shape, dtype), dtype, real).size
    packed = np.ascontiguousarray(vector[offset:offset + size], dtype=real)
    if np.issubdtype(dtype, np.complexfloating):
        packed = packed.view(dtype)
    vector[offset:offset + size] = _pack_ns(
        rotate_ns(packed.reshape(shape), omega), dtype, real)
    return vector


#: Put ``becsum`` back into the Anderson fit, which is what this code did before
#: ``PLAN.md`` P107. Kept only so that the A/B behind that phase can be re-run;
#: ``pw.x`` never fits on it. It acts only on the flat fit, which runs when
#: :data:`RHO_DDOT_FIT` is off: ``rho_ddot`` has no ``becsum`` term to put back.
FIT_BECSUM = False

#: Fit the Anderson coefficients in ``rho_ddot``'s inner product, as ``pw.x``
#: does (``PLAN.md`` P113, P146). **On by default since 2026-10-13** (P146, fable's
#: decision on the user's delegation). The flat fit does not converge on metal
#: films: the Co(0001) film at every vacuum in 150 iterations, and ``pw.x``'s own
#: test-suite slab ``pw_dipole/dipole.in``, where this fit takes 27 against
#: ``pw.x``'s 26 (``notes/VACUUM-MIXING-NEXT.md``). Its cost is 132 iterations
#: against 128 over P107's nine bulk cells, tracking ``pw.x``'s 131 cell by
#: cell, and a mixer history of three dense-grid arrays per entry where the flat
#: fit keeps two. The nickel DFT+U cell that kept it off in P113 has four minima,
#: and the flat fit's faster 79 iterations land 4.8e-4 Ry above ``pw.x``'s state.
#: A negative Hubbard U makes ``ns_ddot`` indefinite; that run fits flat, with a
#: warning (:func:`_rho_ddot_metric`). ``False`` restores the flat fit.
RHO_DDOT_FIT = True


#: ``run_scf``'s ``mixing_fit``, to whether the Anderson fit is ``rho_ddot``'s.
MIXING_FITS = {"rho_ddot": True, "flat": False}


def resolve_mixing_fit(fit) -> bool:
    """``True`` to fit in ``rho_ddot``'s inner product, from ``run_scf``'s ``mixing_fit``.

    ``None`` is :data:`RHO_DDOT_FIT`, read at call time so the module default
    stays the one switch.
    """
    if fit is None:
        return RHO_DDOT_FIT
    try:
        return MIXING_FITS[str(fit).lower()]
    except KeyError as error:
        raise ValueError(
            f"mixing_fit = {fit!r} is not an inner product the mixer fits in; it "
            f"takes 'rho_ddot' (pw.x's, the metric conv_thr is measured in) or "
            f"'flat' (the plain Euclidean one of the packed density)"
        ) from error


def _rho_ddot_metric(calculation, layout=None):
    """``(drho, dns, dtau) -> F`` whose dot products are ``rho_ddot``, for :attr:`Mixer.metric`.

    The same three terms, in the same order, as the residual solver's
    ``accuracy_of`` and the loop's ``accuracy``: the density's Hartree and
    magnetization halves over the dense set, ``ns_ddot`` under a Hubbard term
    and ``tauk_ddot`` under a meta-GGA. ``F(r) . F(r)`` is that ``accuracy`` to
    round-off, which ``tests/unit/test_rho_ddot_fit.py`` holds for each vector
    and for this assembly (``test_the_assembled_metric_is_the_loops_accuracy``).

    With a :class:`~defuqumat.scf.mixing.SphereLayout`, ``drho`` is the stored
    residual and its part is :meth:`~defuqumat.scf.mixing.SphereLayout.rho_ddot_vector`,
    over the smooth sphere alone as ``mix_rho``'s ``rho_ddot(..., ngm0)`` is,
    so it is no longer the loop's ``accuracy`` (which stays over the dense set)
    by the shell's ``1/G^2``-weighted share. ``tau`` keeps its dense-set vector,
    being packed in real space.
    """
    gvectors, cell = calculation.basis.dense, calculation.system.cell
    u_metric = None
    if calculation.is_hubbard:
        u_metric = jnp.asarray(calculation.hubbard_coefficients["u_metric"])
        if bool(jnp.any(u_metric < 0)):
            # Not a refusal: the fit is a choice of path, not of answer, so the
            # run falls back to the flat fit and says so.
            warnings.warn(
                "a negative Hubbard U makes ns_ddot indefinite, so it is not an "
                "inner product the Anderson fit can use; this run fits the mixer "
                "coefficients in the flat inner product instead",
                RuntimeWarning, stacklevel=3,
            )
            return None

    def metric(drho, dns, dtau):
        if layout is not None:
            parts = [layout.rho_ddot_vector(drho)]
            if dns is not None:
                parts.append(np.asarray(_ns_ddot_vector(dns, u_metric)))
            if dtau is not None:
                parts.append(np.asarray(_tau_ddot_vector(dtau, gvectors, cell)))
            return np.concatenate(parts)
        return np.asarray(device(drho, dns, dtau))

    def device(drho, dns, dtau):
        """The same vector left on the device, so the caller can batch its read."""
        parts = [_rho_ddot_vector(drho, gvectors, cell)]
        if dns is not None:
            parts.append(_ns_ddot_vector(dns, u_metric))
        if dtau is not None:
            parts.append(_tau_ddot_vector(dtau, gvectors, cell))
        return jnp.concatenate(parts)

    if layout is None:
        metric.device = device
    return metric


def _augmentation_of(calculation):
    """``(base, becsum) -> sym_rho(addusdens(base, becsum))``, for :attr:`SphereLayout.augmentation`.

    The two operators :meth:`Calculation.finish_density` applies after the lift
    to the dense grid, in the same order and through the same kernels, so the
    shell this rebuilds from a ``becsum`` is the one an output density built
    from that ``becsum`` has, to round-off: the spiral's displaced table and the
    axial-vector symmetrisation of a noncollinear magnetization come with them.
    """
    def augmentation(base, becsum_):
        return calculation.symmetrize(calculation.augmented(base, becsum_))

    return augmentation



def _spiral_pair_index(calculation):
    """``(pair_index, npair_smooth)``: where :class:`SpiralSphereLayout` keeps ``m'_+``.

    The displaced dense list, its smooth prefix first, where the run built one
    (:attr:`Calculation.spiral_dense`); otherwise the whole box in its own
    order, every coefficient of it kept, since there the density's transverse
    pair is not cut in G anywhere and may fill the box.
    """
    if calculation.spiral_dense is not None:
        index = np.asarray(calculation.spiral_dense.fft_index)
        return index, int(calculation.spiral_smooth.ngm)
    points = int(np.prod(calculation.basis.dense.grid))
    return np.arange(points), points


def _mix(mixer, rho, rho_out, becsum_in, becsum_out, ns_in=None, ns_out=None,
         tau_in=None, tau_out=None):
    """One mixing step over the density and, for PAW, DFT+U and a meta-GGA, its companions.

    All of them are packed into a single vector so that the extrapolation
    coefficients Anderson computes from the density residual are applied to
    every part -- they are views of one fixed point, and mixing them with
    different histories makes the iteration inconsistent rather than merely
    slower. ``mix_rho.f90`` says the same thing about ``becsum``, and QE's
    ``mix_type`` carries ``ns`` in the same structure for the same reason: the
    Hubbard potential is built from ``ns``, so an unmixed ``ns`` would drive the
    Hamiltonian from the *output* of the previous step while the density came
    from the mixed one.

    ``tau`` joins them under a potential-only meta-GGA, which is what
    ``mix_type``'s ``kin_g`` is: ``assign_scf_to_mix_type`` copies it in,
    ``mix_type_AXPY`` scales it and ``assign_mix_to_scf_type`` rebuilds
    ``kin_r`` from the mixed copy, all under
    ``IF (xclib_dft_is('meta') .OR. lxdm)`` (``scf_mod.f90:320-326``,
    ``:443-447``, ``:368-375``). It was replaced rather than mixed here until
    2026-09-20, on a justification read off ``mix_rho.f90``, which contains no
    ``kin`` string because it works on ``mix_type`` objects through those
    helpers. The residual-solver route has always packed it
    (:class:`~defuqumat.scf.residual.Residual`), so the two routes now agree with
    each other as well as with ``pw.x``.

    **The inner product is QE's by default.** ``mix_rho.f90:409-413`` builds
    Broyden's ``betamix`` from ``rho_ddot``, so ``pw.x`` fits in the same
    weighted metric it converges in; with :data:`RHO_DDOT_FIT` set (the default
    since P146) this function evaluates
    :attr:`~defuqumat.scf.mixing.Mixer.metric` on the structured residual and
    hands it to the mixer. Without it the mixer fits a plain Gram matrix on the
    packed real-space vector, with ``becsum`` left out since P107, which is
    3 per cent faster on bulk cells and does not converge on metal films.

    Two costs to state. The history doubles for a meta run, one dense-grid array
    per entry becoming two (``notes/MEMORY-AUDIT.md`` D3, where the Anderson history
    is already unmodelled), and the checkpointed mixer doubles with it. And
    ``tau`` makes one more host round trip per iteration, which this function
    already pays for the density.

    **Where the density sits in the packed vector is the mixer's layout**
    (:attr:`~defuqumat.scf.mixing.Mixer.layout`). Without one it is the whole
    dense box in real space, which is what a bare mixer gets and what
    ``run_scf`` installs by default. Under ``mixing_space = 'g'`` it installs a
    :class:`~defuqumat.scf.mixing.SphereLayout`, and then the density block is
    ``pw.x``'s ``mix_type``: the smooth sphere in G, fitted and kept, with the
    shell between ``ngms`` and ``ngm`` never handed to the mixer. ``run_scf``
    gives such a layout the augmentation charge, and the mixed density's shell
    is then rebuilt from the mixed ``becsum``, which is the Anderson step on the
    shell exactly because the shell of every output density is that charge; a
    bare layout mixes the shell linearly at ``beta`` (``high_frequency_mixing``).
    Each density is transformed once on the way in and the mixed one once on
    the way out, per channel, and the rebuilt shell costs one more forward
    transform beside the augmentation charge itself; ``becsum``, ``ns`` and
    ``tau`` are packed as before.
    """
    layout = getattr(mixer, "layout", None)
    shell_mixed = None
    metric = getattr(mixer, "metric", None)
    prefit = None
    if layout is None:
        device_metric = getattr(metric, "device", None)
        if device_metric is not None:
            # The fit vector dispatched before the two densities are read, and
            # all three read in one ``device_get``: the metric is the default
            # since P146, and read on its own it was one more host block per
            # iteration (``test_scf_host_reads``).
            pending = device_metric(
                jnp.asarray(rho_out) - jnp.asarray(rho),
                None if ns_in is None else jnp.asarray(ns_out) - jnp.asarray(ns_in),
                None if tau_in is None else jnp.asarray(tau_out) - jnp.asarray(tau_in),
            )
            rho, rho_out, prefit = jax.device_get((rho, rho_out, pending))
            prefit = np.asarray(prefit)
        flat = [np.asarray(rho).ravel()]
        flat_out = [np.asarray(rho_out).ravel()]
        head_size = int(np.size(rho))
    else:
        # Both transforms are dispatched before either is read, and read in one
        # ``device_get``: the copy is the half dense sphere, not the box.
        coefficients_in, coefficients_out = jax.device_get(
            (layout.forward(rho), layout.forward(rho_out)))
        head_in, shell_in = layout.pack(coefficients_in)
        head_out, shell_out = layout.pack(coefficients_out)
        if layout.augmentation is None:
            # ``high_frequency_mixing``; with the augmentation charge installed
            # the shell is rebuilt below from the mixed ``becsum`` instead.
            shell_mixed = shell_in + layout.shell_step(
                shell_out - shell_in, mixer.beta, getattr(mixer, "beta_mag", None))
        flat = [head_in.ravel()]
        flat_out = [head_out.ravel()]
        head_size = int(head_in.size)
    for old, new in zip(becsum_in, becsum_out):
        if old is None:
            continue
        flat.append(np.asarray(old).ravel())
        flat_out.append(np.asarray(new).ravel())
    if ns_in is not None:
        # A spinor ``ns`` is complex, and the mixer's state is one real vector.
        # Viewing it as its **own** real part type interleaves the real and
        # imaginary parts in place, which is a relabelling rather than a
        # transformation: Anderson's coefficients are real and act on each part
        # identically, so mixing the viewed array is mixing the complex one.
        #
        # **The dtype comes from ``ns`` and is not a literal**, which is the
        # standing convention and here is also the correctness argument. An
        # unconditional ``.view(float)`` is float64 by name: on a *real*
        # float32 ``ns`` it reinterprets pairs of numbers as one, and on a
        # complex64 one it halves the length -- silently garbage rather than an
        # error, and invisible while only the x64 path is exercised.
        ns_dtype, ns_real = _ns_dtypes(ns_in)
        flat.append(_pack_ns(ns_in, ns_dtype, ns_real))
        flat_out.append(_pack_ns(ns_out, ns_dtype, ns_real))
    if tau_in is not None:
        # Real and grid-shaped, so no view and no reinterpretation: the only
        # care needed is on the way back out, where the dtype must be ``tau``'s
        # own and not the concatenation's.
        flat.append(np.asarray(tau_in).ravel())
        flat_out.append(np.asarray(tau_out).ravel())

    # ``becsum`` is mixed with the density's coefficients and kept out of the
    # fit that chooses them, which is ``rho_ddot``'s rule (see
    # :meth:`~defuqumat.scf.mixing.AndersonMixer.mix` for the measurement).
    # ``np.size`` reads the shape; ``np.asarray(b).size`` converted the array
    # first, a second host read of a block already packed above.
    becsum_size = sum(np.size(b) for b in becsum_in if b is not None)
    exclude = (slice(head_size, head_size + becsum_size)
               if becsum_size and not FIT_BECSUM else None)
    fit = prefit
    if metric is not None and fit is None:
        # The residual in ``rho_ddot``'s inner product, from its structured
        # parts rather than off the packed vector, so no offset can disagree
        # with the packing above. ``becsum`` has no term in it, which is what
        # ``exclude`` was approximating, so ``FIT_BECSUM`` does nothing here.
        # Under a layout the density's part is the stored smooth sphere, which
        # is what ``pw.x`` fits on (:func:`_rho_ddot_metric`).
        fit = metric(
            jnp.asarray(rho_out) - jnp.asarray(rho) if layout is None
            else head_out - head_in,
            None if ns_in is None else jnp.asarray(ns_out) - jnp.asarray(ns_in),
            None if tau_in is None else jnp.asarray(tau_out) - jnp.asarray(tau_in),
        )
    mixed = mixer.mix(np.concatenate(flat), np.concatenate(flat_out), exclude=exclude,
                      fit=fit)

    offset = head_size
    becsum_mixed = []
    for old in becsum_in:
        if old is None:
            becsum_mixed.append(None)
            continue
        becsum_mixed.append(jnp.asarray(mixed[offset : offset + old.size].reshape(old.shape)))
        offset += old.size
    if layout is None:
        rho_mixed = jnp.asarray(mixed[:head_size].reshape(rho.shape))
    else:
        if layout.augmentation is not None:
            # The shell of the mixed density is the augmentation charge of the
            # mixed ``becsum``, symmetrised as ``rho_out``'s is: the Anderson
            # combination of every history entry's shell, which is pure
            # augmentation charge, at the step ``becsum`` takes
            # (:class:`~defuqumat.scf.mixing.SphereLayout`).
            shell_mixed = layout.rebuilt_shell(becsum_mixed, rho.dtype)
        # The density's own dtype, as ``tau``'s below: the combination promotes.
        rho_mixed = layout.field(mixed[:head_size], shell_mixed).astype(rho.dtype)
    ns_mixed = None
    if ns_in is not None:
        ns_dtype, ns_real = _ns_dtypes(ns_in)
        complex_ns = np.issubdtype(ns_dtype, np.complexfloating)
        size = 2 * ns_in.size if complex_ns else ns_in.size
        # ``mixed`` is whatever the concatenation promoted to (float64, since
        # the density is), so the cast back to ``ns``'s own real type has to be
        # explicit before the view -- a float64 buffer viewed as complex64 is
        # the same reinterpretation bug the other way round.
        block = np.ascontiguousarray(mixed[offset : offset + size], dtype=ns_real)
        if complex_ns:
            block = block.view(ns_dtype)
        ns_mixed = jnp.asarray(block.reshape(ns_in.shape))
        offset += size
    tau_mixed = None
    if tau_in is not None:
        # ``tau``'s own dtype, not the packed vector's: the concatenation
        # promotes to whatever the widest block is, and taking that back
        # unchanged is how a float32 run silently acquires a float64 ``tau``.
        tau_mixed = jnp.asarray(np.ascontiguousarray(
            mixed[offset : offset + tau_in.size],
            dtype=np.asarray(tau_in).dtype,
        ).reshape(tau_in.shape))
    return rho_mixed, tuple(becsum_mixed), ns_mixed, tau_mixed


@partial(jax.jit, static_argnames=("noncollinear_gga",))
def _paw_onecenter(paw, becsum_, meta_c=None, axis=None, noncollinear_gga="kubler"):
    """``PAW_potential``: the one-centre energy and its ``ddd``, in one kernel."""
    return paw.energy_and_coefficients(becsum_, meta_c, axis, noncollinear_gga)


@jax.jit
def _newd(potential, fft_index, dij, augmentation):
    """``D^(0)_ij + int V_eff Q_ij``, as the block matrix the Hamiltonian takes.

    One block matrix per spin channel: ``newq_acc`` integrates ``v%of_r(:,is)``
    against the same ``Q_ij`` for each ``is``, so the augmentation charge is
    shared and only the potential differs.
    """
    blocks = [
        augmentation.block_matrix(augmentation.integrals(r_to_g(channel, fft_index)))
        for channel in potential
    ]
    return dij[None] + jnp.stack(blocks)


@jax.jit
def _newd_noncollinear_integrals(potential_g, augmentation, transverse_g=None,
                                 cross_augmentation=None):
    """``int V_c Q_ij`` for each component of a spinor potential, as block matrices.

    The first of ``newd_us``'s three steps (see
    :meth:`Calculation._noncollinear_coefficients`), in one kernel: the
    per-component, per-species contraction and the scatter of each atom's
    ``(nh, nh)`` block into ``(nkb, nkb)``, which run eagerly were ``nspin_mag``
    times ``ntyp`` kernels and ``nat`` scatters apiece.

    ``potential_g`` holds one dense-sphere vector per component, and ``None``
    for the two a spin spiral carries in ``transverse_g`` instead: that pair is
    integrated against the displaced table ``cross_augmentation`` as the one
    complex field ``W = V_x + i V_y``, and its two real rows are left zero here.
    With ``W`` the ``up, down`` block is
    ``D^{up,down}_ij = conj(Omega sum_G conj(q~_ij(G)) W(G))``, the adjoint of
    what :func:`_addusdens_spiral` builds, as it has to be, because the
    augmentation energy is a single bilinear ``sum_c int V_c n_c^aug`` that both
    of them are halves of. Returns ``(components, cross)``, ``cross`` being
    ``None`` without a spiral.

    **The transforms and everything after the scatter stay with the caller**,
    so that nothing here is arithmetic that ran outside a kernel before: the
    contractions are the per-species kernels the eager path already called, and
    the rest is placement. Inside a trace ``r_to_g``'s ``1/(n1 n2 n3)`` becomes
    a compile-time constant, and a fused ``+ ddd_paw`` can contract with the
    kernels' ``volume *`` into one multiply-add, so either one moved in here is
    free to round differently from the eager loop this replaced -- which is
    also why this is not :func:`_newd`'s shape.
    """
    nkb = augmentation.nkb
    components = jnp.stack([
        jnp.zeros((nkb, nkb))
        if channel_g is None
        else augmentation.block_matrix(augmentation.integrals(channel_g))
        for channel_g in potential_g
    ])
    if cross_augmentation is None:
        return components, None
    cross = jnp.conj(
        cross_augmentation.block_matrix(
            cross_augmentation.cross_integrals(transverse_g)
        )
    )
    return components, cross


@partial(jax.jit, static_argnames=("nspin_mag",))
def _paw_block_matrices(augmentation, blocks, nspin_mag: int):
    """``ddd_paw`` per density component, as the ``(nkb, nkb)`` matrices ``H`` takes.

    Placement only -- each atom's block into a matrix of zeros -- so the
    numbers are the ones :func:`_paw_onecenter` returned, placed in one
    dispatch rather than ``nspin_mag x nat`` of them. Kept apart from that
    kernel so its compiled radial terms are exactly what they were.
    """
    return jnp.stack([
        augmentation.block_matrix(
            tuple(None if b is None else b[spin] for b in blocks)
        )
        for spin in range(nspin_mag)
    ])


@partial(jax.jit, static_argnames=("grid",))
def _addusdens(rho_r, fft_index, grid, augmentation, becsum_):
    """The augmentation charge, added to the density on the dense grid.

    Per channel, from that channel's ``becsum``: ``addusdens`` is called on
    ``rho%of_g(:,:)`` while the density is still in the ``(up, down)``
    representation, so each channel gets its own augmentation charge.
    """
    charge = jnp.stack([
        augmentation.charge(
            tuple(None if b is None else b[spin] for b in becsum_)
        )
        for spin in range(rho_r.shape[0])
    ])
    return rho_r + jnp.real(g_to_r(charge, fft_index, grid))


def _spiral_gvectors(basis, cell, qcart, needed: bool):
    """``(spiral_dense, spiral_smooth)``: a spin spiral's transverse G sets, or ``(None, None)``.

    The laboratory spheres ``{G : |G - q| < G_rho}`` and ``{G : |G - q| < G_s}``
    (:func:`~defuqumat.basis.gvectors.displaced_gvectors` with ``shift = -q``,
    the shift the displaced table takes), on the resident boxes, the smooth
    one the prefix of the dense one. Built only where something reads them --
    an augmented spiral, or one with a separate smooth grid -- since a
    norm-conserving spiral at dual 4 has no G-space cut of its transverse pair
    at all, and so it is never refused for a box that would not hold them.
    A function of its own so a control arm can hand back the resident sets,
    which is the code before the laboratory sphere.
    """
    if not needed:
        return None, None
    return displaced_gvectors(cell, basis.dense, -np.asarray(qcart, dtype=float),
                              smooth=basis.smooth)


def _addusdens_spiral(rho_r, fft_index, grid, augmentation, cross, becsum_,
                      cross_index=None):
    """``addusdens`` for a spin spiral, in the rotated frame.

    The charge and ``m_z`` pair projectors at the *same* k-point in both
    components, so they take the resident ``Q_ij(G)`` exactly as an ordinary
    noncollinear run does. The transverse pair does not: it pairs ``k + q/2``
    with ``k - q/2``, and its augmentation charge is the displaced table
    ``Q_ij(G - q) e^{-i (G - q).tau_a}`` that ``cross`` carries.

    **The transverse pair has to be augmented as one complex field rather than
    as two real ones.** ``Q_ij(r)`` is real, so the resident table obeys
    ``Q_ij(-G) = conj(Q_ij(G))`` and each of ``m_x`` and ``m_y`` comes back
    real on its own; the displaced table obeys no such relation -- ``-G - q``
    is not ``-(G - q)`` -- and the real-space function it represents is
    genuinely complex. So the two components are recombined into
    ``m_x + i m_y`` before the contraction and taken apart again after the
    transform, which is the same object the smooth density already builds as
    ``2 conj(U_up) U_dn``.

    Nothing is lost in that recombination even though ``becsum`` is stored as
    ``nspin_mag`` **real** components: ``Q_ij`` is symmetric in its channel
    pair, so only the symmetric part of the cross block ever reaches the
    contraction, and the two stored components are exactly its real and
    imaginary halves. Mixing, symmetrisation and the PAW one-centre terms
    therefore go on consuming the real form untouched.

    **The transverse pair lives on its own G set**, ``cross_index``: the
    laboratory sphere ``{G : |G - q| < G_rho}`` the displaced table was built
    on (:attr:`Calculation.spiral_dense`), which is the sphere the unfolded
    supercell keeps its augmentation charge on. On the resident sphere instead
    the two discretise the transverse charge on spheres displaced by ``q``,
    and the shell between them was 99.5 per cent of the supercell identity's
    defect on cobalt at 160 Ry (``OPEN.md`` Part XXI item 1). So it takes its
    own transform; ``None`` is the resident set.

    At ``q = 0`` the displaced table *is* the resident one and this reduces to
    :func:`_addusdens` term by term, which is what
    ``test_a_zero_spiral_is_an_ordinary_noncollinear_run`` measures.
    """
    def component(spin):
        return augmentation.charge(
            tuple(None if b is None else b[spin] for b in becsum_)
        )

    if rho_r.shape[0] == 1:
        # A spiral with no magnetization: there is no transverse block to
        # displace, and nothing here differs from the ordinary path.
        return rho_r + jnp.real(
            g_to_r(component(0)[None], fft_index, grid)
        )

    transverse = cross.charge(
        tuple(None if b is None else jax.lax.complex(b[1], b[2]) for b in becsum_)
    )
    fields = g_to_r(jnp.stack([component(0), component(3)]), fft_index, grid)
    charge, magnetization = fields[0], fields[1]
    cross_r = g_to_r(transverse, fft_index if cross_index is None else cross_index,
                     grid)
    return rho_r + jnp.stack([
        jnp.real(charge),
        jnp.real(cross_r),
        jnp.imag(cross_r),
        jnp.real(magnetization),
    ])


@partial(jax.jit, static_argnames=("nbnd", "k_batch"))
def _rotate_all(hamiltonian, vectors, nbnd: int, k_batch, indices=None):
    """Rayleigh-Ritz at ``k_batch`` k-points at a time.

    ``wfcinit`` does this inside its own ``DO ik`` loop, and the working set is
    the same one the eigensolver has: the atomic orbitals of every k-point, plus
    ``H`` applied to them. ``indices`` restricts it to one streamed chunk, with
    ``vectors`` holding only those k-points' span.
    """
    if indices is None:
        indices = jnp.arange(hamiltonian.nk)
    return map_k(
        lambda pair: rayleigh_ritz(hamiltonian, pair[0], pair[1], nbnd),
        (indices, vectors),
        batch=resolve_k_batch(k_batch),
    )


@eqx.filter_jit
def _projector_rows(projectors, rows):
    """``vkb`` at the basis rows ``rows``, ``(len(rows), npwx, nkb)``.

    Formed from the core one row at a time on a lazy set -- ``init_us_2``
    inside ``k_loop`` -- and gathered from the stored array otherwise.
    """
    if projectors.is_lazy:
        return jax.vmap(projectors.at_k)(rows)
    if projectors.row_map is not None:
        # A k-point pool's set: its own rows gathered from the store when every
        # row asked for is held and the rows are known here, otherwise each one
        # through ``at_k``, which rebuilds any row the pool does not hold.
        if not isinstance(rows, jax.core.Tracer) and not isinstance(
                projectors.row_map, jax.core.Tracer):
            local = np.asarray(projectors.row_map)[np.asarray(rows)]
            if np.all(local >= 0):
                return projectors.stored[jnp.asarray(local)]
        return jax.vmap(projectors.at_k)(rows)
    return projectors.stored[rows]


def _planewaves_rows(planewaves, rows):
    """The plane-wave spheres of the basis rows ``rows``, in the same order.

    **Selected, not rebuilt**: which plane waves are in each sphere and in which
    order is what every coefficient is written against, so a chunk reads the
    whole set's own rows -- the rule
    :func:`~defuqumat.forces.spiral.q_dependent_energy` states for its chunks.
    """
    rows = np.asarray(rows)
    return type(planewaves)(
        indices=planewaves.indices[rows], mask=planewaves.mask[rows],
        npw=tuple(planewaves.npw[i] for i in rows) if planewaves.npw else (),
        ecutwfc=planewaves.ecutwfc, gamma_only=planewaves.gamma_only,
    )


#: What one chunk of a chunked projector-core build may hold, in bytes of the
#: core it produces; the build's transient is about three times that.
CORE_CHUNK_BYTES = 8 * 1024**2


def _projector_core(pseudos, structure, cell, smooth, planewaves, kpoints,
                    origin_tangent, chunked, kcart=None):
    """:func:`build_projector_core`, in k-chunks when ``chunked``.

    ``kcart`` is :func:`build_projector_core`'s, the k-points in 1/bohr at this
    cell, and is sliced with each chunk: :meth:`Calculation.at_cell` passes it,
    because a moved cell's ``kpoints`` still hold the starting cell's cartesian
    coordinates.

    **The one-shot build is the setup's peak in memory mode**: every
    intermediate -- ``k + G``, its modulus, the harmonics, the radial table,
    the gathered factors -- is live for the whole k-set at once, and on
    eight-atom silicon at 20 Ry and 216 k-points that took the device from
    12.1 to 71.1 MB to leave a 19.7 MB core behind; no stage of the SCF comes
    back up to it (``notes/GPU-MEMORY-NEXT.md`` item 6). Chunked, each piece is
    built on the device and parked on the host, and the assembled columns go
    to the device once, so the device holds the core plus one chunk's
    transient. Only for a host-side build: a strain, a ``kcart`` or a spiral
    wavevector differentiated through the core rebuilds it whole, inside the
    trace. Each k-point's columns are its own arithmetic, so the pieces are
    the one-shot core to round-off (the radial transforms walk ``|k+G|`` in
    blocks that start at different rows).
    """
    if not chunked:
        return build_projector_core(pseudos, structure, cell, smooth, planewaves,
                                    kpoints, kcart, origin_tangent=origin_tangent)
    nk = planewaves.nk
    ncs = sum(len(projector_channels(p)) for p in pseudos) or 1
    per_k = planewaves.npwx * (ncs + 3) * 8
    batch = max(1, CORE_CHUNK_BYTES // max(1, per_k))
    if batch >= nk:
        return build_projector_core(pseudos, structure, cell, smooth, planewaves,
                                    kpoints, kcart, origin_tangent=origin_tangent)
    columns = kg = None
    piece = None
    for rows, live in k_chunks(nk, batch):
        piece = build_projector_core(
            pseudos, structure, cell, smooth, _planewaves_rows(planewaves, rows),
            _kpoints_rows(kpoints, rows),
            None if kcart is None else jnp.asarray(kcart)[np.asarray(rows)],
            origin_tangent=origin_tangent,
        )
        block_columns = np.asarray(piece.columns)[:live]
        block_kg = np.asarray(piece.kg)[:live]
        piece.columns.delete()
        piece.kg.delete()
        if columns is None:
            columns = np.empty((nk,) + block_columns.shape[1:], block_columns.dtype)
            kg = np.empty((nk,) + block_kg.shape[1:], block_kg.dtype)
        columns[rows[:live]] = block_columns
        kg[rows[:live]] = block_kg
    # ``device_put``, not ``jnp.asarray``: on a card the latter holds the host
    # array twice on the device while it crosses (measured: 512 MB of peak for
    # a 256 MB array, against 256 MB through ``device_put``).
    return eqx.tree_at(
        lambda core: (core.columns, core.kg, core.mask),
        piece, (jax.device_put(columns), jax.device_put(kg), planewaves.mask),
    )


def _padded_translations(neighbours, count: int, cell, structure):
    """``neighbours`` (an Ewald or dispersion sum) with its translation list padded to ``count`` rows.

    **What a variable-cell step needs and the starting cell does not.** The
    compiled force and stress take the list as an argument, so its length is a
    shape, and :meth:`Calculation.at_cell` rebuilds it at every step: an image
    count that changes from one step to the next would compile both gradients
    again. Padding to the count of the calculation ``at_cell`` was called on --
    the starting one, throughout :func:`~defuqumat.workflows.vc_relax.run_vc_relax`
    -- removes that wherever the count fell. Where it grew, the list is longer
    and that one shape compiles once.

    The rows added are one lattice vector, a multiple of the longest lattice
    vector at least twice ``cutoff + separation`` long, so every pair it forms
    lies past the kernels' ``rmax`` or ``rcut`` mask and adds an exact zero --
    and, being a lattice vector, it deforms under a strain as the real rows
    do. They go at the end, after the real rows in their own order, so what
    changes is only the length the kernel reduces over, which moves its sum at
    round-off when the sum has live pairs at all: on QE's ``vc-relax4`` cell
    with ``alpha`` lowered to 0.1, so that it does, 4.4e-16 Ry on 2.2 Ry, 7.8e-17
    in the position derivative and 7.7e-16 in the strain derivative. At the
    ``alpha`` a run takes, that cell and two-atom silicon have no pair inside
    ``rmax`` and the padding changes nothing.
    """
    translations = getattr(neighbours, "translations", None)
    if translations is None or translations.shape[0] >= count:
        return neighbours
    at = np.asarray(cell.at)
    tau = np.asarray(structure.positions)
    cutoff = float(getattr(neighbours, "rmax", None) or getattr(neighbours, "rcut"))
    separation = max(pair_separation_bound(at, tau), fold_radius(at))
    longest = at[int(np.argmax(np.linalg.norm(at, axis=1)))]
    multiple = int(np.ceil(2.0 * (cutoff + separation) / np.linalg.norm(longest))) + 1
    filler = jnp.asarray(multiple * longest, dtype=translations.dtype)
    padded = jnp.concatenate([
        translations,
        jnp.broadcast_to(filler, (count - translations.shape[0], 3)),
    ])
    return eqx.tree_at(lambda n: n.translations, neighbours, padded)


def _kpoints_rows(kpoints, rows):
    """The k-point list restricted to ``rows``, every per-k leaf sliced."""
    rows = np.asarray(rows)
    pick = [lambda k: k.coords, lambda k: k.weights]
    if kpoints.path_length is not None:
        pick.append(lambda k: k.path_length)
    return eqx.tree_at(
        lambda k: tuple(get(k) for get in pick), kpoints,
        tuple(get(kpoints)[rows] for get in pick),
    )


@partial(jax.jit, static_argnames=("grid", "nspin_mag", "k_batch", "band_batch",
                                   "plane_chunk"))
def _spinor_density_of_bands(psi, fft_index, grid, weights, cell, nspin_mag, k_batch,
                             band_batch="default", sticks=None, plane_chunk=None):
    """``sum_band`` for spinors, in one kernel."""
    return spinor_sum_band(psi, fft_index, grid, weights, cell, nspin_mag, k_batch,
                           band_batch, sticks=sticks, plane_chunk=plane_chunk)


@partial(jax.jit, static_argnums=(3,))
def _newd_noncollinear(deeq_components, dvan_so, fcoef, soc_scale: float = 1.0,
                       cross=None):
    """``newd_so``/``newd_nc``: the scalar integrals as a 2x2 spin matrix.

    ``deeq_components`` is ``(nspin_mag, nkb, nkb)`` -- one integral of the
    augmentation charge against each component of the potential -- and the
    recombination is the same one the local potential undergoes:
    ``sum_a d_a sigma^a``, then sandwiched between the spin-orbit coefficients.

    ``fcoef`` is block diagonal over atoms, so the full ``nkb x nkb`` matrix
    products below never mix two atoms and the sandwich is the per-species one
    of ``newd_so_acc`` written once. For a scalar-relativistic species ``fcoef``
    is the identity on each diagonal spin block, and the sandwich collapses to
    the plain recombination of ``newd_nc_acc``.
    """
    nspin_mag = deeq_components.shape[0]
    charge = deeq_components[0]
    zero = jnp.zeros_like(charge)
    if nspin_mag == 1:
        blocks = jnp.stack([jnp.stack([charge, zero]), jnp.stack([zero, charge])])
    else:
        mx, my, mz = deeq_components[1], deeq_components[2], deeq_components[3]
        # ``cross`` is the ``up, down`` block ready-made, which a spin spiral
        # needs because its two projectors sit at different k-points and the
        # block is then not ``D_x - i D_y`` of any pair of real components.
        # Its partner is the conjugate **transpose**, which is what Hermiticity
        # of ``D`` asks for and what ``mx + 1j my`` already was: both matrices
        # are symmetric in the channel pair, so the two spellings agree, and
        # only one of them stays right once the block is complex.
        updown = (mx - 1j * my) if cross is None else cross
        blocks = jnp.stack([
            jnp.stack([charge + mz, updown]),
            jnp.stack([jnp.conj(jnp.swapaxes(updown, -1, -2)), charge - mz]),
        ])
    blocks = blocks.astype(fcoef.dtype)
    dressed = jnp.einsum("asij,stjk,tbkl->abil", fcoef, blocks, fcoef, optimize=True)
    if soc_scale != 1.0:
        # ``soc_scale = 0`` takes the spin trace of the sandwich **one Pauli
        # component at a time**, :func:`~defuqumat.pseudo.spinorbit.
        # spin_traced_sandwich`. Spin-tracing the whole of ``dressed`` would
        # switch off the magnet, since ``blocks`` carries ``m . sigma``, the
        # exchange field; mapping each component leaves the exchange field
        # and removes only what ``fcoef`` couples to the orbital index.
        #
        # **Two other choices are silent, and both were here.** Leaving the
        # sandwich unscaled keeps the coupling in the potential while
        # ``dvan_so`` loses it: -6.7 meV of anisotropy on the cobalt slab,
        # where the answer is zero. Collapsing it to ``blocks`` (``fcoef =
        # identity``) gives every channel pair of a shell the full integral,
        # both ``j`` shells of ``l = 2`` included, where the spin-traced
        # overlap and density weight them by 0.4 and 0.6 and couple no pair
        # across ``j``: the Hamiltonian was then not the derivative of the
        # energy it reported, and on one-atom tetragonal cobalt it put 8.97 of
        # 9 electrons on the atom and the total at -125.70 Ry against -74.28
        # for the scalar-relativistic partner (`PLAN.md` P115). This map and
        # :func:`~defuqumat.pseudo.spinorbit.becsum_transform`'s are transposes
        # of each other, which is what makes the pair variational.
        reduced = spin_traced_sandwich(fcoef, blocks)
        dressed = reduced + soc_scale * (dressed - reduced)
    return dvan_so + dressed


def _as_tuple(values):
    """``None`` through, anything else as a tuple of floats for the result."""
    return None if values is None else tuple(float(v) for v in np.asarray(values))


def _warn_if_the_field_did_not_fade(field, field_scale, converged, e_field) -> None:
    """``reducebf`` asked the field to leave, and it may not have.

    The decay is applied **after** the convergence test (``field_scale *=
    field.reducebf`` sits below the ``break``), so nothing requires the field to
    be small before the run stops. What is then reported is the ground state of
    a functional carrying a Zeeman term whose energy is excluded from the total
    by QE's and Elk's shared convention -- so the total is not wrong by that
    energy, it is wrong by a *second-order* amount that nothing on the result
    object states. See :data:`~defuqumat.scf.fields.FADED_FIELD` for the table
    this threshold comes from.

    Only for ``reducebf < 1``. A field held at full strength is a deliberate
    calculation, and ``field_energy`` and ``magnetic_field`` already say so.
    """
    if field is None or field.reducebf >= 1.0 or not converged:
        return
    residual = field.residual(field_scale)
    if residual <= FADED_FIELD:
        return
    warnings.warn(
        f"this run converged with the symmetry-breaking field still on: "
        f"reducebf = {field.reducebf} left field_scale = {field_scale:.3e}, so "
        f"the largest component still applied is {residual:.3e} Ry and its "
        f"energy is {e_field:+.3e} Ry. That energy is NOT in total_energy (QE's "
        f"and Elk's convention), so the total is not wrong by it -- it is wrong "
        f"by a second-order amount instead, about 8e-7 Ry at a 1e-2 Ry residual "
        f"on the reference hydrogen case. The reported state is the ground state "
        f"of a functional that includes the field. Lower reducebf, or raise "
        f"electron_maxstep so the decay has iterations to work in; "
        f"SCFResult.field_scale and .field_energy are what this density belongs "
        f"to; the Sternheimer response refuses such a state by name, and the "
        f"real-time entry points take the pair",
        RuntimeWarning,
        stacklevel=2,
    )


def _relative_residual(a, b) -> float:
    """``||a - b|| / ||b||``, **on the host** -- see below for why not on device.

    A zero ``||b||`` returns 0 rather than a NaN: a channel that is identically
    zero is invariant, and reporting that as "not a number" would make an
    unpolarised cell look like a failure.

    **This is deliberately NumPy and must stay NumPy, and its caller must hand
    it host arrays.** It is a once-per-run diagnostic on two arrays already in
    hand, so a compiled kernel buys nothing -- and it cost something real.
    Dispatching *any* small op here, right after the jitted symmetrisation above
    it, is where a JAX thread-pool deadlock parks: the fast gate has hung on it
    six times, with every worker thread idle and no CPU at all, and
    ``faulthandler`` put the stack on this function twice (``OPEN.md`` Part IV
    item 1). The intermediate version that computed both ratios in one jitted
    kernel -- fewer host syncs, which was the point -- deadlocked just the same.

    **Arithmetic on the host is not the same thing as no dispatch, and reading
    it that way is what let the sixth hang through.** ``np.asarray`` on a
    ``jax.Array`` is the same blocking device-to-host wait that ``float()`` is,
    so while the ratios moved to NumPy the *transfer* only moved one line, and
    the pairs above it were still being built out of eager slices and sums. The
    caller now transfers each array once, before any arithmetic, which is what
    the claim in this docstring was always supposed to mean; the ``np.asarray``
    below is then a no-op on an array already here.
    """
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.linalg.norm(b))
    if scale == 0.0:
        return 0.0
    return float(np.linalg.norm(a - b) / scale)


#: Above this per-atom norm (electrons) the starting occupation matrix is not
#: kept by the group in force, and :func:`_warn_if_the_ns_seed_is_not_symmetric`
#: says so (``plans/spin-orbital-model.md`` 1d).
NS_SEED_RESIDUAL = 1e-3


def _real_collinear_ns(starting_ns):
    """A collinear ``starting_ns``, real; a complex one is refused by name.

    The collinear occupation matrix is real (``occupation_matrix`` and
    ``new_ns`` keep its real part), so the imaginary part of a seed would be
    dropped, and with it ``tau^y`` and the orbital moment of a complex orbital:
    the run would start from another state and report nothing. Before this
    door ``run_scf`` read the dtype off the array and took a complex
    ``starting_ns`` of a collinear run as it came. A complex array whose
    imaginary part is below 1e-12 is taken as real.
    """
    values = np.asarray(starting_ns)
    if not np.iscomplexobj(values):
        return starting_ns
    imaginary = float(np.abs(values.imag).max()) if values.size else 0.0
    if imaginary > 1e-12:
        raise ValueError(
            f"a complex orbital in a collinear run: starting_ns has an imaginary "
            f"part of {imaginary:.3e}, and the collinear occupation matrix is "
            "real, so tau^y and the orbital moment of the seed would be dropped "
            "and the run would start from another state. Use a spinor run "
            "(noncolin = .true.) for a complex orbital")
    return values.real


def _warn_if_the_ns_seed_is_not_symmetric(calculation, ns) -> None:
    """The starting occupation matrix is not invariant under the run's group.

    The ``ns`` counterpart of :func:`_warn_if_the_seed_is_not_symmetric`, checked
    once before iteration 1 on a handed-in ``ns``. The group is fixed when the
    ``System`` is built, before any seed exists, so a seed with an orbital order
    that the group does not keep is averaged at the first iteration and the run
    converges cleanly to whatever is left
    (:func:`~defuqumat.hubbard.orbitals.seed_residual`, the largest per-atom
    norm that ``finish_occupation_matrix`` removes). The fix is
    ``Calculator.with_seed_group(ns)``, whose group keeps the seed, or
    ``nosym``. Costs one symmetrisation of ``ns`` and changes nothing the run
    computes.
    """
    from defuqumat.hubbard.orbitals import seed_residual

    residual = seed_residual(calculation, ns)
    if residual <= NS_SEED_RESIDUAL:
        return
    count = calculation.symmetries.nsym if calculation.use_symmetry else 1
    kramers = bool(getattr(calculation.hubbard_symmetry, "kramers", False))
    extra = (
        " This nonmagnetic spinor run also averages ns with its Kramers partner, "
        "which no subgroup removes: a complex orbital (tau^y) needs a "
        "magnetization, noinv = .true. or nosym = .true." if kramers else "")
    warnings.warn(
        f"the occupation matrix this run is starting from is not invariant under "
        f"the average the run applies ({count} symmetry operations"
        f"{', and the Kramers partner' if kramers else ''}): the average removes "
        f"{residual:.2e} electrons (Frobenius norm, the largest atom). The first "
        f"iteration averages that part away, so an orbital order seeded here is "
        f"lost. Build the calculator whose group keeps the seed with "
        f"Calculator.with_seed_group(ns), or run with nosym = .true.{extra}",
        RuntimeWarning,
        stacklevel=3,
    )


def _warn_if_the_seed_is_not_symmetric(calculation, rho, from_a_card: bool) -> None:
    """The density a run starts from is not invariant under the run's own group.

    :meth:`Calculation.symmetry_residual`, checked once before iteration 1. Why
    here and not inside the loop: the group is fixed for the run, so a seed the
    group does not leave alone is a seed whose non-invariant part iteration 1
    averages away -- and the output densities that follow are *wedge sums*,
    where the same residual is large whenever ``sym_rho`` is doing its job and
    therefore says nothing (a check whose positive result cannot be told from
    correct operation).

    **This is P75's failure, caught before the run rather than after it.** A
    four-atom cycloid handed in as a starting density under a group built for a
    ferromagnet converged cleanly to the collinear state 23 iterations later,
    and the only surviving evidence was the site moments. A seed built from the
    input file's own cards cannot do that -- the magnetic filter cut the group
    to the operations that preserve the stated texture -- which is why the two
    cases get different messages: from a card, a nonzero residual is a defect in
    the filter and is worth saying so; handed in, it is the caller's group that
    does not match the caller's density, and ``nosym`` is the fix.

    Costs one symmetrisation of the seed, once per run, and changes nothing the
    run computes.
    """
    if not calculation.use_symmetry:
        return
    charge, moment = calculation.symmetry_residual(rho)
    worst = charge if moment is None else max(charge, moment)
    if worst <= SYMMETRY_SEED_RESIDUAL:
        return
    where = (
        "This seed came from the input file's own cards, so the magnetic "
        "symmetry filter (sgam_at_mag / sgam_at_collin) should already have cut "
        "the group down to the operations that preserve it -- a residual this "
        "large means it did not, which is a defect rather than a usage error."
        if from_a_card else
        "This seed was handed in (starting_density=, or starting_from= a "
        "result), and nothing checked it against this run's symmetry: the group "
        "belongs to what the *input file* states, which for a texture handed in "
        "by hand is usually a larger group than the texture has. Re-run with "
        "nosym = .true., or state the texture in the input (STARTING_MOMENTS, "
        "or angle1/angle2 per species) so the filter can see it."
    )
    moment_text = "n/a" if moment is None else f"{moment:.2e}"
    warnings.warn(
        f"the density this run is starting from is not invariant under the "
        f"{calculation.symmetries.nsym} symmetry operations the run will use: "
        f"||rho - sym(rho)|| / ||rho|| is {charge:.2e} for the charge and "
        f"{moment_text} for the magnetization. The first iteration will average "
        f"that part away and the run will then converge cleanly to whatever is "
        f"left, so nothing later in the run says this happened -- "
        f"SCFResult.site_moments and history[*]['site_moments'] are what show "
        f"it, per site and per iteration. {where}",
        RuntimeWarning,
        stacklevel=3,
    )


def _report_mag(system, regions, charges, moments) -> None:
    """``report_mag.f90``'s per-atom block, in QE's own layout.

    QE prints the relative position, the charge in the sphere, the
    magnetization and its ratio to the charge; the noncollinear form prints
    three components and the collinear one. The angles are added here and are
    not QE's -- ``theta`` from the z axis and ``phi`` in the xy plane are how a
    texture is read, and reconstructing them by hand from three components for
    every atom is the step that made the one production failure invisible.

    Printed once, at the end. The per-iteration line carries the two-number
    summary and ``history`` carries the whole array, because a texture that
    unwinds does it in the first few iterations and the converged value is
    exactly the one that cannot show it.
    """
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    labels = [system.structure.species[t].name for t in system.structure.types]
    radii = np.asarray(regions.radii)[np.asarray(system.structure.types, dtype=int)]
    noncollinear = moments.shape[1] == 3
    print("\n     Magnetic moment per site"
          "  (integrated on atomic sphere of radius R)")
    for atom, (label, position, radius) in enumerate(zip(labels, positions, radii)):
        moment = moments[atom]
        print(f"     atom {atom + 1:4d} {label:<3s} (R = {radius:.4f} bohr) "
              f"relative position : {position[0]:9.4f}{position[1]:9.4f}"
              f"{position[2]:9.4f}")
        print(f"       charge        : {charges[atom]:11.6f}")
        if noncollinear:
            length = float(np.linalg.norm(moment))
            theta = float(np.degrees(np.arccos(np.clip(
                moment[2] / length, -1.0, 1.0)))) if length > 0.0 else 0.0
            phi = float(np.degrees(np.arctan2(moment[1], moment[0])))
            print(f"       magnetization : {moment[0]:11.6f}{moment[1]:11.6f}"
                  f"{moment[2]:11.6f}   |m| = {length:.6f} mu_B")
            print(f"       direction     : theta = {theta:8.3f} deg"
                  f"   phi = {phi:8.3f} deg")
        else:
            print(f"       magnetization : {moment[0]:11.6f} mu_B")
    total = moments.sum(axis=0)
    lengths = np.linalg.norm(moments, axis=1)
    # **The two sums that are not the same number.** The vector sum is zero for
    # every compensated state; the sum of the lengths is not, and the pair is
    # what says "antiferromagnet" rather than "nonmagnetic". Both are sums over
    # the spheres and so are smaller than the cell integrals above, which
    # include the interstitial.
    print(f"     sum over sites: m = ({', '.join(f'{c:.6f}' for c in total)})"
          f"   sum |m| = {lengths.sum():.6f} mu_B")


@jax.jit
def _noncollinear_magnetization(rho_r, volume):
    """``(m_x, m_y, m_z, |m|)`` integrated over the cell, in Bohr magnetons.

    ``report_mag`` prints the three components of the total moment and, as in
    the collinear case, the integral of the modulus. The two say different
    things: an antiferromagnet or a spiral integrates to zero and still has a
    large absolute moment, and with spin-orbit coupling the *direction* of the
    total moment is a result rather than an input, which is why all three
    components are worth printing.
    """
    magnetization = rho_r[1:]
    scale = volume / magnetization[0].size
    modulus = jnp.sqrt(jnp.sum(magnetization**2, axis=0))
    return jnp.concatenate([
        scale * jnp.sum(magnetization, axis=(1, 2, 3)),
        jnp.asarray([scale * jnp.sum(modulus)]),
    ])


@jax.jit
def _magnetization(rho_r, volume):
    """``(total, absolute)`` magnetization in Bohr magnetons per cell.

    ``report_mag``/``electrons.f90`` print both: the integral of ``rho_up -
    rho_dw`` and the integral of its absolute value. They differ whenever the
    magnetization changes sign inside the cell -- an antiferromagnet has zero
    total and a large absolute moment -- so printing only the first would hide
    exactly the states LSDA exists to describe.
    """
    magnetization = rho_r[0] - rho_r[1]
    scale = volume / magnetization.size
    return jnp.stack([
        scale * jnp.sum(magnetization),
        scale * jnp.sum(jnp.abs(magnetization)),
    ])


@jax.jit
def _iteration_scalars(eigenvalues, weights, rho_in, rho_out, v_scf, volume):
    """``(eband, deband, residual)`` as one array, so the loop syncs once.

    Each ``float()`` on a device array is a host round trip; computing the three
    together and transferring them in one go is the difference between one
    synchronisation per iteration and one per printed number.

    ``deband`` integrates the **output** density against the **input**
    potential, which is where ``delta_e()`` sits in ``electrons.f90``'s
    ordering -- see the note in :func:`run_scf`.
    """
    eband = jnp.sum(weights * eigenvalues)
    # ``delta_e``: one integral per channel of that channel's own density
    # against its own potential. QE writes the same number in the (total,
    # magnetization) representation as ``0.5[(v_up + v_dw) rho + (v_up - v_dw)
    # m]``, which is the same contraction rearranged.
    deband = -volume / rho_out[0].size * jnp.sum(rho_out * v_scf)
    residual = jnp.max(jnp.abs(rho_out - rho_in))
    return jnp.stack([eband, deband, residual])


@jax.jit
def _harris_correction(rho_in, rho_out, v_scf, volume):
    """``-int (rho_in - rho_out) v_in``: ``deband`` at the input minus ``deband``.

    The grid part of what an unconverged iteration adds to its total (the note
    in :func:`run_scf`, where the energy terms are assembled). With it,
    ``eband + deband`` becomes ``eband - int rho_in v_in``, ``pw.x``'s
    ``eband + deband_hwf`` (``electrons.f90``, ``deband_hwf = delta_e()`` taken
    *before* ``sum_band``), and the total its ``hwf_energy``.

    **Its own kernel, and written on the difference.** Fused into
    :func:`_iteration_scalars` it could reassociate ``eband`` or ``deband`` by
    an ulp, and those are the converged total's; and the difference of the two
    integrals, each of the size of ``int rho v``, would carry their round-off
    where this carries the residual's.
    """
    return -volume / rho_out[0].size * jnp.sum((rho_in - rho_out) * v_scf)


def gamma_storage_is_consumable(system: System, pseudos) -> bool:
    """Whether this run can actually *use* the half-sphere storage.

    ``K_POINTS gamma`` halves every plane-wave-sized array -- the
    wavefunctions, ``vkb``, the Davidson subspace -- which on a large cell is
    the difference between a calculation that fits on a card and one that does
    not. It is consumed for a **norm-conserving** run with **no symmetry**, no
    Hubbard term, and neither a spinor nor a spiral, and substituted away (with a
    warning) otherwise. Each restriction is real:

    * **Ultrasoft and PAW.** ``addusdens`` and ``newd`` need their own
      ``fact = 2`` over the augmentation charge, and ``Q_ij(G)`` is tabulated
      on the dense set, which is a half sphere here too. Nothing in
      :mod:`defuqumat.pseudo.augmentation` has been written or checked for that.
    * **Symmetry.** :func:`~defuqumat.system.symmetry.symmetry_maps` permutes the
      G list under each rotation, and a rotation carries a stored ``G`` onto an
      unstored ``-G'`` -- the map would have to carry a conjugation with it.
      As it stands that raises rather than being silently wrong, which is the
      right failure but not a good message.

    * **DFT+U.** ``hubbard/occupations.py``'s ``projections`` is a plain
      ``<wfcU|psi>`` over the stored ``k + G`` list, with none of the
      ``2 Re(sum) - G0`` rule on it, and ``ns`` is built from it *inside* the
      SCF -- so the Hubbard potential and energy follow a set of occupations
      that is roughly a quarter of the true one and the run converges silently
      to the wrong ground state. It is the only one of these that is wrong
      before the run finishes rather than after, which is why it is a
      substitution rather than something left to a consumer to notice.
    * **A spinor or a spiral.** The two components of a spinor are not related
      by ``c(-G) = conj(c(G))`` unless the state can be chosen real, which
      spin-orbit coupling stops, and a spiral's components live on two
      different spheres.

    A run wanting the storage on a symmetric crystal sets ``nosym = .true.``,
    which is what the gain is traded against and is usually worth it: the
    saving is a factor of two on the largest arrays in the run.
    """
    if not system.kpoints.gamma_only:
        return False
    if any(getattr(p, "is_ultrasoft", False) for p in pseudos):
        return False
    if getattr(system, "hubbard", None) is not None:
        return False
    if system.nspin == 4 or system.spiral_q is not None:
        # A spinor's two components are not related by ``c(-G) = conj(c(G))``
        # unless the state can be chosen real, and spin-orbit coupling is what
        # stops it; a spiral's components live on two different spheres.
        return False
    return bool(system.nosym)


def _without_gamma_storage(system: System) -> System:
    """Turn ``K_POINTS gamma`` into an explicit single k-point at the origin.

    ``ggen`` keeps only half the G sphere when the calculation is at k = 0,
    because a real wavefunction has ``c(-G) = conj(c(G))``. Since P68 that
    storage is consumed where :func:`gamma_storage_is_consumable` allows it, a
    norm-conserving run with ``nosym``, no Hubbard term and neither a spinor nor
    a spiral. Everywhere else the pieces it would need do not exist:
    ``addusdens``/``newd`` their ``fact = 2`` doubling, the Hubbard projections
    the ``2 Re(sum) - G0`` rule, a spinor a real state, a spiral one sphere, and
    the symmetry maps a way to follow a rotation that leaves the stored half. So
    such a run takes this substitution instead of being silently wrong (or
    failing in ``symmetry_maps``).

    The substitution below is exact rather than approximate: the same cell at
    the same cutoffs has the same FFT dimensions and the same physics, and the
    full sphere is what every routine here already expects. What it costs is
    the factor of two in storage and transforms that the trick exists to save,
    which is a performance matter and not a correctness one.

    The k-point weights are carried over rather than rebuilt, because
    :meth:`KPoints.from_cartesian` renormalises and reapplies ``DEGSPIN`` --
    which would undo the halving an ``nspin = 2`` run has already applied.
    """
    kpoints = system.kpoints
    if not kpoints.gamma_only:
        return system
    warnings.warn(
        "K_POINTS gamma asks for the half-sphere storage of the gamma-point "
        "trick, which this run cannot consume -- it is implemented for a "
        "norm-conserving calculation with no Hubbard U, no spinor or spiral "
        "and nosym = .true., and this one is ultrasoft/PAW, carries a U, is a "
        "spinor or a spiral, or uses symmetry (see "
        "gamma_storage_is_consumable). "
        "Running at an explicit k = 0 with the full G sphere instead: the "
        "result is the same and the cost is twice the plane waves",
        stacklevel=3,
    )
    # ``replace`` rather than a fresh ``KPoints``, because listing the fields
    # here means forgetting one: this rebuilt five of nine and dropped
    # ``spin_normalized``, the flag :func:`~defuqumat.system.kpoints.for_spin`
    # keys its idempotence on -- on the one set whose weights have *already*
    # been divided by ``degspin``. The set leaves the run on
    # ``SCFResult.system``, so a caller handing it back through a boundary that
    # normalises (``Calculator.with_kpoints``, ``run_nscf(kpoints=...)``) halved
    # them a second time, and nothing fails: the electron count is still met and
    # the Fermi level simply lands somewhere else.
    replacement = dataclasses.replace(kpoints, gamma_only=False)
    return eqx.tree_at(lambda s: s.kpoints, system, replacement)


def _meta_c(potential, is_meta: bool = True):
    """The Tran-Blaha ``c`` a potential was built with, or ``None``.

    ``Potential.meta_c`` is ``0`` for every functional that is not a meta-GGA,
    and the PAW one-centre terms want ``None`` there rather than a coefficient
    that means nothing.

    ``is_meta`` is the functional's own flag, and ``False`` answers ``None``
    without reading ``c``: ``v_of_rho`` sets it to exactly ``0.0`` outside its
    meta branch, so the answer is the same, and the read it saves is a blocking
    fetch of a device scalar at the top of every SCF iteration, which waited for
    the whole potential before the Hamiltonian could be dispatched. The
    one-centre call sites pass ``is_meta and is_paw``, since only the PAW
    spheres use ``c`` and every TB09, BJ06 or local mBJ run without PAW paid
    the same wait for nothing (audit 2026-11-20 #24).
    """
    if not is_meta:
        return None
    c = potential.meta_c
    return None if np.ndim(c) == 0 and float(c) == 0.0 else c


def _starting_tau(rho, calculation) -> jnp.ndarray:
    """``potinit.f90``'s Thomas-Fermi ``rho%kin_r``, per spin channel, Ry.

    ``(3/5)(3 pi^2)^(2/3) rho^(5/3)`` for one channel, and the spin-scaled form
    for two. The density and ``tau`` are in the *same* layout here -- the total
    when unpolarized, ``(up, down)`` when not -- so no conversion happens, which
    is worth stating because QE's do not: ``potinit.f90`` carries a comment
    saying "for LSDA rho is (tot,magn), rho_kin is (up,down)" and converts
    between them at this exact point. This package stores ``(up, down)`` for
    both (:func:`defuqumat.scf.potential.with_core`), so the conversion would be
    a bug rather than a transcription.
    """
    rho = jnp.real(jnp.asarray(rho))
    # ``nspin_mag`` and not ``nspin``: the spin scaling belongs to how many
    # channels the *density* has, and a nonmagnetic spin-orbit run has one of
    # them while its ``nspin`` is 4. Keying off ``nspin`` applied the two-channel
    # form ``|2 rho|^(5/3) / 2`` to a total density and started such a run from a
    # guess too large by ``2^(2/3)``.
    return thomas_fermi_tau(rho, 1 if calculation.nspin_mag == 1 else 2)


def next_ethr(ethr: float, accuracy: float, nelec: float, iteration: int,
              floor: float = ETHR_MIN) -> float:
    """QE's diagonalisation-threshold schedule (``PW/src/electrons.f90``).

    The eigenvalues never need to be more accurate than the density they are
    computed from. ``ethr`` therefore tracks ``dr2``, the estimated error in the
    density, and only tightens -- 1e-2 while the density is still wrong in the
    second decimal, 1e-13 by the time it is converged.

    Three details are QE's and matter: the threshold is *reset* to 1e-2 at the
    second iteration rather than carried over from the first, it can only ever
    decrease (``MIN``), and it is floored at 1e-13 because an iterative
    diagonalisation asked for more than that becomes unstable rather than more
    accurate. ``DEFUQUMAT_ETHR_MIN`` moves it
    (:func:`~defuqumat.batching.resolve_ethr_floor`), and ``floor`` is the
    calculation's own (:attr:`Calculation.ethr_floor`), raised from QE's for a
    band side in single precision.
    """
    if iteration <= 1:
        return ethr
    if iteration == 2:
        ethr = ETHR_INIT
    return max(min(ethr, 0.1 * accuracy / max(1.0, nelec)),
               resolve_ethr_floor(floor))


def default_nbnd(
    nelec: float, occupations: str, nelup=None, neldw=None, noncolin: bool = False
) -> int:
    """QE's default band count (``PW/src/setup.f90``).

    An insulator needs exactly the occupied bands; a smeared calculation needs
    20% more so there are empty states for the Fermi level to sit among.

    ``IF (noncolin) nbnd = 2 * nbnd``, applied last and to whichever count the
    lines above arrived at: a spinor band holds one electron rather than two, so
    a noncollinear run of the same crystal needs twice as many. QE says why in a
    comment -- "bands are NOT twofold degenerate" -- and the doubling is not
    optional even when spin-orbit coupling leaves them degenerate anyway.

    The count is ``MAX(NINT(nelec/degspin), NINT(nelup), NINT(neldw))`` with
    ``degspin = 2`` in every regime (a ``PARAMETER`` in ``constants.f90``), so
    with two channels what decides it is the *fuller* one: eight electrons
    split 5/3 need five bands, not four. Without a constraint ``nelup`` is
    ``INT(nelec + 1)/2``, which is what gives an odd count its extra band. Getting this wrong is
    immediately visible -- QE prints "number of Kohn-Sham states" -- but only if
    it is looked at, and a run with too few bands converges to a wrong energy
    rather than failing.
    """
    # Line for line ``setup.f90:367-390``. Two things the earlier form had
    # wrong (audit 2026-11-15, ``driver-a`` F1 and N1): Python's ``round`` is
    # half to even where ``NINT`` rounds half away from zero, and
    # ``set_nelup_neldw`` runs in **every** regime, its unconstrained split
    # ``nelup = INT(nelec + 1)/2`` repairing the half at an odd count, so
    # ``nelec = 9`` gave a spinor 16 bands where ``pw.x`` takes 18 and a fixed
    # spinor filling of 5, 9 or 13 electrons one band short of its electrons.
    from defuqumat.scf.occupations import _nint

    if nelup is None:
        if abs(nelec - round(nelec)) < 1.0e-8:
            nelup = float(int(nelec + 1) // 2)
            neldw = nelec - nelup
        else:
            nelup = neldw = 0.5 * nelec
    nbnd = max(_nint(nelec / 2.0), _nint(nelup), _nint(neldw), 1)
    if occupations != "fixed":
        nbnd = max(_nint(1.2 * nelec / 2.0), _nint(1.2 * nelup), _nint(1.2 * neldw),
                   nbnd + 4)
    return 2 * nbnd if noncolin else nbnd


def warn_about_a_cut_shell(cut_gap, ethr, counts, nbnd: int,
                           degeneracy_tol: float | None = None) -> None:
    """Say so, once, when a fixed filling ends inside a degenerate multiplet.

    ``cut_gap`` is :attr:`SCFResult.cut_gap`, the per-channel gap across the
    filling cut; the unit it is read in is the eigensolver's promise on the band
    *above* the cut, ``empty_band_threshold(ethr)`` -- ``band_thresholds``
    converges an empty band only that far, so a pair closer than that is
    degenerate as far as this run can tell. A channel whose gap is NaN had no
    band above its cut (``nbnd`` equal to its count, the default at fixed
    occupations) and is passed over in silence: there is nothing to measure.

    **Why a warning and not a refusal, and why it fires with symmetry on.**
    Measured on the oxygen atom of ``o-atom-fixed-lsda.in``, whose minority
    channel fills one member of an exactly degenerate 2p triplet (gap 4.9e-12
    Ry): with the point group on, two runs returning different rotations of the
    triplet agree on the total energy to 1.2e-13 Ry and on the density to
    6.2e-12, because ``sym_rho`` averages ``|p_x|^2`` over the cubic group into
    the spherical shell, which is the projector onto the multiplet and not a
    member of it; ``pw.x`` converges the same cell to -31.40468356 Ry with the
    same 48 operations and makes no check at all (``iweights.f90`` fills the
    lowest bands in index order). So the converged energy and the symmetrised
    density are single-valued and a refusal here would refuse a validated
    number. What is *not* single-valued is everything band-resolved -- the
    wavefunctions, a projected DOS, a Berry phase of the occupied set -- and
    everything that perturbs the cell, where the perturbation breaks the
    symmetry the symmetrisation relied on: the Sternheimer response is out by
    100 per cent on that atom (``response/sternheimer.py``, ``DEGENERATE_CUT_RY``).
    The Newton-Krylov solver's finite-difference Jacobian diverged on it too
    (7e33 at the first step) while the ultrasoft ``becsum`` in its state vector
    was raw; since P148 that ``becsum`` carries the group average and both
    Jacobians converge on this atom in four and five undamped steps. The response
    refuses by name; this says why it will, while the number in hand is still
    good. Without symmetry the same atom does not cut the shell but breaks it,
    one orbital 23 mRy below the other two with a real 2.3e-2 Ry gap at the cut,
    and lands on an arbitrary orientation of that orbital (two runs 3.3e-7 Ry
    and 1e-3 of the density apart): a gap check cannot see that case, and its
    signature is the lifted degeneracy and the iteration count.

    A smearing is the cure in both cases (every pair of runs agrees to 1e-12
    and the shell stays spherical even without symmetry), at the price of the
    ``-TS`` term, 7.7 mRy at ``degauss = 0.01`` on that atom and linear in the
    width. The plan and the measurements are ``notes/DEGENERACY-NEXT.md``.
    """
    if cut_gap is None:
        return
    # ``None`` is the solver's promise on the band above the cut; a number is
    # the caller's ``degeneracy_tol`` (``PLAN.md`` P149).
    tolerance = degeneracy_tolerance(
        degeneracy_tol, empty_band_threshold(ethr), ethr=ethr,
        empty_floor=True, site="the filling cut")
    gaps = np.asarray(cut_gap, dtype=float)
    cut = [c for c, g in enumerate(gaps) if np.isfinite(g) and g < tolerance]
    if not cut:
        return
    where = "; ".join(
        f"channel {c} fills {int(counts[c])} of {nbnd} bands and the gap to the "
        f"first empty one is {gaps[c]:.2e} Ry" for c in cut
    )
    warnings.warn(
        f"occupations = 'fixed' cuts a degenerate multiplet: {where}, below the "
        f"{tolerance:.1e} Ry the eigensolver converged the empty band to. Which "
        "members of the multiplet carry the weight is whatever rotation the "
        "eigensolver returned. The total energy and the symmetrised density do "
        "not depend on it where the point group averages the shell, so the "
        "numbers in this result stand, but the wavefunctions, anything "
        "band-resolved built from them, and every response on this state do "
        "depend on it (the response refuses by name). "
        "Use a smearing (occupations = 'smearing' with a small degauss, keeping "
        "tot_magnetization), or a tot_magnetization that fills the shell",
        RuntimeWarning,
        stacklevel=3,
    )


@dataclass
class SCFResult:
    """Everything an SCF produces, with the energy split QE's way."""

    converged: bool
    iterations: int
    #: Ry. Of a converged run, every term at the output density, as ``pw.x``
    #: prints it. Of a run that **stopped without converging**, the
    #: Harris-Weinert-Foulkes functional of the last iteration's *input*
    #: density, ``pw.x``'s "Harris-Foulkes estimate": the Hartree,
    #: exchange-correlation, one-centre and Hubbard terms are the input's, and
    #: ``energy_terms['harris_correction']`` is the first-order term
    #: ``-int (rho_in - rho_out) v_in`` (with its ``becsum`` and ``ns``
    #: analogues) that makes their sum second order in ``rho_out - rho_in``.
    #: The key is absent from a converged result. ``history[i]['total_energy']``
    #: is the same number per iteration, with ``history[i]['harris_correction']``
    #: beside it. Two exceptions, both first order: under a magnetic field the
    #: total leaves the field's energy out, so it is ``total_energy +
    #: field_energy`` of one history entry that is second order (measured; a
    #: penalty constraint should be the same with ``constraint_energy`` added,
    #: not measured); and on the robust mode's bottom rung, which mixes the
    #: Hamiltonian, no term is added and ``history[i]['merit']`` is the energy
    #: to read (``PLAN.md`` P200).
    total_energy: float
    energy_terms: dict
    #: ``(nk, nbnd)`` for an unpolarized run and ``(2, nk, nbnd)`` for LSDA, in
    #: Ry. The spin axis is *squeezed away* when there is only one channel, so
    #: that everything written against the unpolarized shape keeps working and
    #: a polarized result cannot be mistaken for one. Use
    #: :attr:`eigenvalues_by_spin` where the axis must always be there.
    eigenvalues: np.ndarray
    occupations: np.ndarray  # same shape as eigenvalues -- the weights wg
    wavefunctions: jnp.ndarray  # (nspin, nk, nbnd, npwx)
    density: jnp.ndarray  # (nspin, n1, n2, n3), electrons/bohr^3
    potential: jnp.ndarray  # (nspin, n1, n2, n3), Ry -- the total local potential
    #: ``V[rho_out] - V[rho_in]`` at the last iteration -- QE's ``vnew``, the
    #: self-consistency the run did not reach. Zero to the extent that it
    #: converged, and the only input to ``force_corr``.
    potential_change: jnp.ndarray | None = None
    fermi_energy: float | None = None
    homo: float | None = None
    lumo: float | None = None
    #: ``occupations = 'fixed'`` only: the gap across the filling cut, one
    #: entry per spin channel in Ry, ``min_k (e[nocc] - e[nocc - 1])``
    #: (:func:`~defuqumat.scf.occupations.cut_gaps`). NaN in a channel with no
    #: band above its cut -- the default ``nbnd`` at fixed occupations is the
    #: occupied count exactly, so an input that does not raise ``nbnd`` records
    #: NaN here and measures nothing; ``nbnd = nocc + 1`` buys the check. Below
    #: ``empty_band_threshold(ethr)`` the cut falls inside a degenerate
    #: multiplet and the run warned by name (:func:`warn_about_a_cut_shell`).
    #: ``None`` for every other occupation scheme, which has no sharp cut.
    cut_gap: tuple | None = None
    #: QE's estimated scf accuracy at the last iteration, in Ry.
    accuracy: float | None = None
    #: The ``conv_thr`` this run stopped at, in Ry: the bound on ``accuracy`` it
    #: was asked for, recorded so that a consumer reading something at the SCF's
    #: own noise can scale with the state it was handed rather than with an
    #: option of whoever hands it on. The elastic constants at ``nspin = 2`` do:
    #: a nonmagnetic insulator started with a moment keeps at most about 0.3
    #: ``sqrt(conv_thr)`` of it on the silicon cells measured
    #: (:func:`~defuqumat.response.elastic.magnetization_tolerance`). It is the
    #: stop and not ``accuracy`` because that is what the residue was measured
    #: against; ``accuracy`` sits 1.2 to 5.5 times below it on the same runs.
    #: ``None`` for a state restored from a
    #: checkpoint written before it was recorded.
    conv_thr: float | None = None
    #: The diagonalisation threshold the run ended at. Reported because it is
    #: **loop state**: ``next_ethr`` is indexed on the iteration number, resets
    #: to ``ETHR_INIT`` at iteration 2 and only ever decreases, so a restart that
    #: does not carry it re-enters on a different schedule than the one it left.
    #: ``save_in_electrons.f90`` writes ``iter, dr2, ethr`` for the same reason.
    ethr: float | None = None
    nspin: int = 1
    #: ``int (rho_up - rho_dw)`` and ``int |rho_up - rho_dw|``, in Bohr
    #: magnetons per cell -- the two numbers QE prints. ``None`` unpolarized.
    magnetization: float | None = None
    absolute_magnetization: float | None = None
    #: Only when ``tot_magnetization`` constrained the two channels separately.
    fermi_energy_up: float | None = None
    fermi_energy_down: float | None = None
    #: ``int m(r)`` as a cartesian vector, in Bohr magnetons per cell. Only a
    #: noncollinear run has one -- a collinear one has :attr:`magnetization`,
    #: which is the same quantity when the axis is fixed by construction.
    magnetization_vector: tuple | None = None
    #: ``report_mag``'s per-atom block at the converged density: the charge
    #: ``(nat,)`` in electrons and the moment ``(nat, 1)`` collinear or
    #: ``(nat, 3)`` noncollinear, in Bohr magnetons, integrated in the spheres
    #: :class:`~defuqumat.scf.locals.LocalRegions` defines. ``None`` for a run
    #: with no magnetization.
    #:
    #: **These are the only numbers a run reports that distinguish a
    #: compensated magnet from the nonmagnetic state it may have collapsed
    #: to.** Both totals above are zero for an antiferromagnet, for a spiral,
    #: for a cycloid and for the collinear state a symmetriser can average one
    #: into; the site moments are not. They are recorded per iteration in
    #: :attr:`history` as well, because a texture that unwinds does it early --
    #: the NiBr2 cycloid went between iterations 3 and 6 and then converged
    #: cleanly to the wrong state.
    site_charges: tuple | None = None
    site_moments: tuple | None = None
    #: ``integral of B[rho_in] x m_out`` at the last iteration, in Ry per
    #: radian: the torque on a rigid rotation of the whole texture, which is
    #: ``-dE/dw`` of the Harris-Foulkes energy and, near self-consistency, of the
    #: total (``notes/ORIENTATION-NEXT.md`` Route C). **A run with spin-orbit coupling
    #: can reach ``conv_thr`` with it far from zero**, because the orientation is
    #: a soft mode ``dr2`` does not see; it is recorded per iteration in
    #: :attr:`history` too. Zero by rotation invariance without the coupling, to
    #: the eigensolver's noise. On PAW the one-centre field's share is added,
    #: and on PAW it is computed only when something reads it: with
    #: ``rotate_moments``, or with ``verbose`` and the coupling on, where the
    #: iteration line prints ``|tau|``; otherwise ``None`` here and absent from
    #: :attr:`history` (``OPEN.md`` Part XXII item 1). ``None`` unless the run
    #: is noncollinear and magnetic, and on a spiral, whose transverse
    #: magnetization is in the frame that turns with ``q``.
    orientation_torque: tuple | None = None
    #: ``turn_sites``: the residual torque ``T_a`` on each turned atom at the
    #: last iteration, ``(N_t, 3)`` in Ry per radian (``scf/site_turn.py``), and
    #: per iteration in :attr:`history` as ``site_torques``, with
    #: ``site_torque_max`` (the projected one the stop reads) and ``site_turn``
    #: (the rotation vectors taken, where a step was taken). ``None`` without it.
    site_torques: tuple | None = None
    #: ``-int B . m`` and the constraint penalty at the converged density, in
    #: Ry. **Neither is part of** :attr:`total_energy` -- QE prints ``etcon``
    #: and never adds it, and Elk excludes its external field's energy by the
    #: same convention. ``None`` when the run had no field.
    field_energy: float | None = None
    #: ``etotefield``: the saw-tooth field's energy (``tefield``), electrons and
    #: ions together, in Ry, and **included** in :attr:`total_energy`. Without
    #: ``dipfield`` ``pw.x`` prints only the ions' part as "electric field
    #: correction" and keeps the electrons' part in the one-electron term; the
    #: total is the same (:mod:`defuqumat.scf.sawtooth`). ``None`` without
    #: ``tefield``.
    efield_energy: float | None = None
    #: The cell's dipole along ``edir`` that ``add_efield`` prints as "Dipole",
    #: in Ry atomic units, ``D Omega/(4 pi)``: ions minus electrons. ``None``
    #: without ``tefield``.
    efield_dipole: float | None = None
    #: ``lelfield``: ``(el_pol, ion_pol, acc)`` in Ry a.u. as ``c_phase_field``
    #: prints them ("Electronic/Ionic Dipole per cell"), and the ``2 pi`` jumps
    #: ``calc_pol`` accumulated during the run. :attr:`efield_energy` is then
    #: ``en_el = -E (el + ion + acc)``, part of :attr:`total_energy`. ``None``
    #: without ``lelfield``.
    berry_dipoles: tuple | None = None
    constraint_energy: float | None = None
    #: ``(nat,)``: how far each atom ended from its own constraint target --
    #: **degrees** for the two direction schemes, Bohr magnetons for
    #: ``'atomic'``. ``None`` unless the constraint is atom-resolved.
    #:
    #: :attr:`constraint_energy` is one scalar over every site, so under
    #: ``'atomic texture'`` a single flipped site out of fifteen reads as a
    #: small number indistinguishable from partial convergence everywhere. This
    #: is the same comparison site by site, which is the only form of it that
    #: can tell those two apart.
    site_residuals: tuple | None = None
    #: ``m - m_target`` as a 3-vector, in Bohr magnetons, for a **cell-wide**
    #: constraint -- ``constrained_magnetization = 'total'`` or ``'fsm'``.
    #: ``None`` otherwise, including for ``'total direction'``, whose target is
    #: an angle rather than a moment.
    #:
    #: **It is the only number an ``fsm`` run has.** A penalty's miss shows in
    #: :attr:`constraint_energy`, which is part of the energy; ``fsm`` drives a
    #: *feedback field* instead, so its ``constraint_energy`` is 0 by
    #: construction and until this field existed nothing said how far the run
    #: ended from what it was asked for -- ``MagneticField.satisfied`` computed
    #: exactly this, tested it and threw it away. Signed and per component,
    #: because a moment that has crossed to the *other side* of its target is a
    #: different failure from one that has not reached it (``PLAN.md`` P80).
    constraint_residual: tuple | None = None
    #: The field the run ended with, which is not the one it started with when
    #: ``reducebf`` or the fixed-spin-moment scheme was in use.
    magnetic_field: object | None = None
    #: The accumulated ``reducebf`` factor the field was applied with at the
    #: last iteration. **It is not on the field object**: ``reducebf`` multiplies
    #: a loop variable and leaves the field itself alone, so the converged
    #: potential is reproducible only from the pair. Elk's field exists to break
    #: a symmetry and then be scaled away -- after ~25 iterations at 0.9 it is
    #: 7% of its input value -- so a fixed-density run afterwards that rebuilt
    #: the field from the *input* would apply a field the SCF had almost
    #: switched off.
    field_scale: float = 1.0
    #: 1, 2 or 4: how many components :attr:`density` and :attr:`potential`
    #: have. It is 1 for a *nonmagnetic* spin-orbit run, where ``nspin`` is 4.
    nspin_mag: int = 1
    #: The converged Hubbard occupation matrix, ``(nspin, nslot, ldmx, ldmx)``
    #: with one slot per correlated atom, or ``None`` for a run without a U.
    #: **The spin axis is kept even for** ``nspin = 1``, as the density's is,
    #: because ``ns`` is per channel by construction there (it is halved in
    #: ``new_ns``) and squeezing it would hide the factor of two that the energy
    #: carries. :attr:`hubbard_setup` says which atom each slot is.
    ns: jnp.ndarray | None = None
    hubbard_setup: object | None = None
    #: ``{atom: ||ns_end - ns_start||_F}`` of a run whose occupation matrix was
    #: handed in (``starting_ns=``, ``starting_from=``, a point of a scan that
    #: continues the one before, a checkpoint resume), over the packed blocks of
    #: each correlated atom (:func:`~defuqumat.hubbard.orbitals.ns_distances`).
    #: It says whether a **continuation from a converged state** stayed in its
    #: solution: a warm restart of the AlAs cell of the tests moves its ``ns`` by
    #: less than 1e-4, and a run that left its solution moves it by a fraction of
    #: an electron. **From a raw seed it is no such test**, since a seed of
    #: fillings 0 and 1 is far from any converged matrix: on FeO at 2x2x2 (the
    #: Stage 1.0 record) the seeds that stayed moved by 0.44 (a1g) and 0.73
    #: (the ordered state c) per iron, the run without a seed by 0.57, and the
    #: seed in 3z2-r2 that left its orbital by 1.25. Read the orbital order of
    #: the result there (``orbital_order``). The start is the ``ns`` the first
    #: iteration was built from, so on a checkpoint resume it is the
    #: checkpoint's, and the distance covers the resumed span only, **except**
    #: when the line also names a ``starting_ns``: that seed is in the run
    #: fingerprint, so the resume is of the run that started from it, and the
    #: distance is measured from the named matrix. A run with
    #: ``rotate_moments`` turns ``ns`` with the moments, so its distance holds
    #: that turn as well as any change of the orbital state. ``None`` for
    #: a cold start from ``init_ns`` and for a run without a U.
    ns_distance_from_start: dict | None = None
    #: The note this run wrote into its checkpoint (``run_scf(checkpoint_note=
    #: ...)``), with the ``origin`` made at its fresh start or kept from the
    #: file it resumed; ``None`` without a note. A warm walk hands the next
    #: point this ``origin`` from memory, so a point whose writes failed is
    #: still told apart from the state its folder holds.
    checkpoint_note: dict | None = None
    #: The converged projector occupations, one real ``(nspin_mag, nat_t, nh,
    #: nh)`` array per ultrasoft/PAW species and ``()`` for a norm-conserving
    #: run. It is here because it is **part of the mixed state**, not a function
    #: of the density (``mix_rho.f90`` mixes "rho in g-space ... and becsum (for
    #: paw)"): a run continued from this one has to be given all of ``(rho,
    #: becsum, ns)`` or it starts from two different states at once.
    becsum: tuple = ()
    #: The :class:`~defuqumat.system.builder.System` this was computed for. What
    #: makes the result self-describing enough to continue from -- a
    #: continuation has to check that the k-points and the electron count of the
    #: two runs match before carrying anything over
    #: (:mod:`defuqumat.scf.continuation`).
    system: object | None = None
    #: The kinetic energy density, ``(nspin, n1, n2, n3)`` in Ry and per spin
    #: *channel*, or ``None`` when the functional is not a meta-GGA. Carried on
    #: the result because it is part of the converged state: an NSCF run or a
    #: band-structure path under a meta-GGA rebuilds the potential from the
    #: density *and* this, and a fixed density alone does not determine it.
    tau: jnp.ndarray | None = None
    #: The Tran-Blaha coefficient the converged potential used, or ``None``.
    #: The headline number of a TB09 run after the gap itself -- it is a
    #: property of the material and the published values (Si ~1.1, wide-gap
    #: insulators ~1.3-1.6) are what a new implementation is checked against.
    meta_c: float | None = None
    #: The local mBJ's ``c(r)`` on the dense grid, ``(n1, n2, n3)``, and ``None``
    #: for every other functional; ``meta_c`` is then its cell mean. A slab's
    #: profile is ``meta_c_field.mean(axis=(0, 1))`` along the third axis: the
    #: material's value inside and 1 in the vacuum.
    meta_c_field: np.ndarray | None = None
    #: The stress tensor (:class:`~defuqumat.stress.Stress`) when the run was
    #: asked for one, and ``None`` otherwise -- QE's ``tstress``, which is the
    #: same switch: ``stress()`` is called from ``run_pwscf`` after the SCF, not
    #: inside it, and it costs a strain gradient whether or not anyone reads it.
    #: The forces are deliberately *not* here, and the asymmetry is QE's too: a
    #: relaxation calls ``forces()`` itself every ionic step, so they belong to
    #: the loop that moves the atoms (:mod:`defuqumat.workflows.relax`) rather
    #: than to one SCF's result.
    stress: object | None = None
    #: What a residual solver cost, when one was used
    #: (:class:`~defuqumat.scf.solvers.NewtonKrylovResult`). ``None`` for a
    #: mixing run. Its ``steps`` is the currency to compare against
    #: :attr:`iterations`: both count diagonalisations.
    solver: object | None = None
    history: list = field(default_factory=list)
    #: The precision the band side ended in (``'single'`` or ``'double'``;
    #: ``'mixed'`` has switched to double by the end). A continuation reads it
    #: to choose its electron-count tolerance, so it is state and a checkpoint
    #: carries it; it used to be read off ``history``, which a checkpoint drops,
    #: so a reloaded single-precision source was held to the double tolerance
    #: (audit 2026-11-15, ``scf-small`` F2). ``None`` on a result from before.
    band_precision: str | None = None

    def require_converged(self, quantity: str) -> "SCFResult":
        """Raise unless this ground state converged; return it if it did.

        **A density is an array and carries no flag**, so the moment a caller
        writes ``scf.density`` the information that it converged is gone, and
        every check downstream is then about the arithmetic of an answer to a
        question nobody established. That is not hypothetical: it is how four of
        ``test_magnons.py``'s eight tests came to report a Goldstone residual of
        0.40 against a tolerance of 0.02 -- a number that looks exactly like a
        defect in the susceptibility and was an unconverged ``h-fcc-magnon.in``
        underneath it (``OPEN.md`` Part V). The ``Calculator`` route refused the
        same physics correctly; the functional route, reached with the bare
        density, had nothing to refuse with.

        So this is the one implementation of that refusal, callable by anything
        holding a result: :meth:`~defuqumat.calculator.Calculator._ground_state`
        is now a wrapper around it, and a test or script that takes
        ``scf.density`` to a functional entry point should call it first. It
        returns ``self`` so it can be written inline.
        """
        if not self.converged:
            raise ValueError(
                f"{quantity} needs a converged ground state and the SCF stopped "
                f"at an accuracy of {self.accuracy:g} Ry after "
                f"{self.iterations} iterations. Rerun the SCF with a looser "
                "conv_thr, more max_iterations or a different mixing before "
                "reading a derived quantity off it"
            )
        return self

    @property
    def hubbard_occupations(self) -> dict:
        """``{atom: (Tr n_up, Tr n_down, total)}`` -- what ``write_ns`` prints.

        For a spinor there is no global up and down, and what the two entries
        hold instead are the traces of the two *diagonal* spin blocks, whose
        difference is the ``z`` component of the shell's moment rather than its
        magnitude. Read them together with :attr:`ns`, whose off-diagonal blocks
        carry the rest of the direction.
        """
        if self.ns is None:
            return {}
        traces = np.asarray(jnp.einsum("snmm->sn", self.ns))
        if traces.shape[0] == 4:
            traces = np.real(traces[[0, 3]])
        if traces.shape[0] == 1:
            traces = np.concatenate([traces, traces])
        return {
            atom: (float(traces[0, slot]), float(traces[1, slot]),
                   float(traces[0, slot] + traces[1, slot]))
            for slot, atom in enumerate(self.hubbard_setup.atoms)
        }

    @property
    def hubbard_eigenvalues(self) -> dict:
        """``{atom: eigenvalues}`` of each occupation matrix, ascending.

        The occupations of the natural orbitals of each shell, as ``pw.x``
        prints them: ``(nspin, ldim)`` collinear, and ``(2 ldim,)`` for a spinor,
        the eigenvalues of the whole spin-orbital matrix
        (:func:`~defuqumat.hubbard.occupations.occupation_eigenvalues`). This is
        what tells an electron spread over a degenerate pair (two eigenvalues
        near 0.5) from one in a single orbital (one near 1), which the traces of
        :attr:`hubbard_occupations` cannot.
        """
        if self.ns is None:
            return {}
        from defuqumat.hubbard.occupations import occupation_eigenvalues

        return occupation_eigenvalues(self.ns, self.hubbard_setup)

    @property
    def tensor_moments(self) -> dict:
        """``{atom: {MomentLabel: w}}``: the multipoles of every correlated shell.

        :func:`~defuqumat.hubbard.tensormoments.tensor_moments`, for collinear
        and spinor runs. A collinear shell carries the ``p = 0`` and ``p = 1``
        moments of even ``k`` and no odd ``k``; the signs are those of the
        module docstring (a moment along ``+z`` gives ``w(0 1 1)_0 < 0``, and
        ``<L_z> = -sqrt(20) w(1 0 1)_0`` for ``l = 2``).
        """
        if self.ns is None:
            return {}
        from defuqumat.hubbard.tensormoments import tensor_moments

        return tensor_moments(self.ns, self.hubbard_setup)

    def orbital_order(self, basis) -> dict:
        """``{atom: {channel: ChannelOrder}}``: the order read in an ``OrbitalBasis``.

        For each correlated atom and each spin channel along the atom's own
        axis, the filling of each multiplet, ``(tau^x, tau^y, tau^z)`` of each
        doublet and the norm of the block between two copies of one
        representation (:func:`~defuqumat.hubbard.orbitals.orbital_order`). A
        read-out of :attr:`ns` with no operation applied.
        """
        if self.ns is None:
            return {}
        from defuqumat.hubbard.orbitals import orbital_order

        return orbital_order(self.ns, self.hubbard_setup, basis)

    @property
    def ns_penalty_energy(self) -> float | None:
        """The penalty of a constraint on ``ns`` at the final ``ns``, in Ry, or ``None``.

        ``sum_c (lambda_c / 2) (w_c - t_c)^2`` of the orbital constraint of a
        collinear run (``Calculator.with_orbital_constraint``) or of the
        ``TENSOR_MOMENTS`` card of a spinor one. **It is not in**
        :attr:`total_energy`: the one ``v_ns`` carries the penalty's potential and
        ``deband`` removes it whole, so the total is ``E`` and the functional
        the state is stationary for is ``total_energy + ns_penalty_energy``.
        Not :attr:`constraint_energy`, which is the magnetic constraint's.

        It is read against :attr:`hubbard_setup`, and a result read back with
        ``load_state`` takes that setup from the calculation it is loaded
        against: a held state reloaded on a free calculation reports ``None``,
        and on another target the other target's penalty.
        """
        constraint = getattr(self.hubbard_setup, "constraints", None)
        if self.ns is None or constraint is None:
            return None
        from defuqumat.hubbard.ftm import constraint_energy

        return float(constraint_energy(jnp.asarray(self.ns), constraint))

    @property
    def orbital_constraints(self) -> tuple:
        """One record per held doublet: the measured ``tau``, the slope and the verdict.

        :class:`~defuqumat.hubbard.ftm.OrbitalConstraintRecord`, read on the
        final :attr:`ns` (``notes/spin-orbital/stage2/DESIGN.md`` point 2). The
        gradient ``(dE/dtau^z, dE/dtau^x) = -lambda tau_perp e_perp`` is the slope
        of :attr:`total_energy` at the **measured** ``tau``, and ``verdict``
        tells a held state from one on the opposite ray, off its target, in the
        other channel, or at ``tau = 0`` (``'collapsed'``), which pays no penalty
        for any target. ``()`` without an orbital constraint. Like
        :attr:`ns_penalty_energy` it is read against :attr:`hubbard_setup`, which
        a state reloaded with ``load_state`` takes from the loading calculation.
        """
        constraint = getattr(self.hubbard_setup, "constraints", None)
        if self.ns is None or constraint is None:
            return ()
        from defuqumat.hubbard.ftm import orbital_constraint_records

        return orbital_constraint_records(self.ns, constraint)

    @property
    def eigenvalues_ev(self) -> np.ndarray:
        return self.eigenvalues * RY_TO_EV

    @property
    def eigenvalues_by_spin(self) -> np.ndarray:
        """``(nspin, nk, nbnd)`` whatever ``nspin`` is."""
        return self.eigenvalues if self.nspin == 2 else self.eigenvalues[None]

    @property
    def total_density(self) -> jnp.ndarray:
        """``(n1, n2, n3)``: the charge density.

        The two channels summed when they are ``(up, down)``, and the first
        component alone when they are ``(n, m_x, m_y, m_z)``.
        """
        from defuqumat.scf.potential import total_charge

        return total_charge(self.density)

    def __repr__(self) -> str:
        """What the object is, rather than every array it holds.

        The generated dataclass ``__repr__`` prints the wavefunctions, the
        density and the potential in full, which in a REPL is several screens
        of numbers in place of the four facts anyone wants. ``@dataclass`` does
        not overwrite a ``__repr__`` defined in the body, so this one stands.
        """
        state = (f"converged in {self.iterations} iterations"
                 if self.converged else
                 f"NOT converged after {self.iterations} iterations")
        parts = [state, f"E = {self.total_energy:.8f} Ry"]
        if self.accuracy is not None:
            parts.append(f"accuracy = {self.accuracy:.2g} Ry")
        if self.fermi_energy is not None:
            parts.append(f"E_F = {self.fermi_energy * RY_TO_EV:.4f} eV")
        elif self.homo is not None:
            parts.append(f"HOMO = {self.homo * RY_TO_EV:.4f} eV")
        if self.magnetization is not None:
            parts.append(f"M = {self.magnetization:.4f} mu_B")
        elif self.magnetization_vector is not None:
            parts.append("M = ({:.4f}, {:.4f}, {:.4f}) mu_B".format(
                *self.magnetization_vector))
        if self.nspin != 1:
            parts.append(f"nspin = {self.nspin}")
        return f"<SCFResult: {', '.join(parts)}>"


    def save(self, path):
        """Write this state to ``path`` so another process can continue from it.

        :mod:`defuqumat.scf.checkpoint`. The wavefunctions dominate the file, so
        this is a scratch-directory operation.
        """
        from defuqumat.scf.checkpoint import save_state

        return save_state(self, path)

    @staticmethod
    def load(path, system=None, calculation=None, strict: bool = True):
        """Read a state back, for ``run_scf(starting_from=...)``.

        ``system`` is supplied rather than stored -- a resume already has the
        input file -- and is checked against the file's fingerprint.
        """
        from defuqumat.scf.checkpoint import load_state

        return load_state(path, system=system, calculation=calculation,
                          strict=strict)


def spinor_s_psi(psi, vkb, mask, qq_so) -> jnp.ndarray:
    """``S|psi>`` for ``(..., 2 npwx)`` spinors at one k-point (``s_psi_nc``).

    ``vkb`` is that k-point's ``(npwx, nkb)`` projectors and ``mask`` its
    sphere. Written as a function of them rather than of a row index so that
    a caller holding projectors of its own -- the chunked ``dE/dq`` of a
    spiral, whose ``vkb`` is rebuilt at a traced ``q`` on a chunk of rows
    (:mod:`defuqumat.forces.spiral`) -- applies the same operator.
    """
    npwx = vkb.shape[0]
    components = jnp.where(
        mask, psi.reshape(psi.shape[:-1] + (2, npwx)), 0.0
    )
    becp = jnp.einsum("gk,...ag->...ak", vkb.conj(), components)
    becq = jnp.einsum("abij,...bj->...ai", qq_so.astype(vkb.dtype), becp)
    result = components + jnp.einsum("gk,...ak->...ag", vkb, becq)
    return jnp.where(mask, result, 0.0).reshape(psi.shape)


def _spin_block_diagonal(per_atom) -> np.ndarray:
    """Per-atom ``(nh, nh, 2, 2)`` blocks -> one ``(2, 2, nkb, nkb)`` matrix.

    The same block-diagonal assembly ``build_projectors`` does for ``D_ij``,
    with a spin pair in front. Laying the spin indices outermost is what lets
    the sandwich in :func:`_newd_noncollinear` be four ordinary ``nkb x nkb``
    matrix products: the block structure keeps the atoms from mixing, so nothing
    downstream has to loop over them.
    """
    sizes = [block.shape[0] for block in per_atom]
    nkb = sum(sizes)
    out = np.zeros((2, 2, nkb, nkb), dtype=complex)
    offset = 0
    for block, nh in zip(per_atom, sizes):
        out[:, :, offset : offset + nh, offset : offset + nh] = np.transpose(
            block, (2, 3, 0, 1)
        )
        offset += nh
    return out


def _is_traced(x) -> bool:
    """Is this array a JAX tracer rather than a value the host can read?"""
    return isinstance(x, jax.core.Tracer)


def _adopt_rebuilt_sphere(moved, source, planewaves, smooth, kpoints, cell) -> None:
    """Take the three fields that describe a *sphere* off a rebuilt one.

    ``copy.copy`` carries ``gamma_only``, ``fft_index_minus`` and ``kplusg``
    over, and all three describe the plane-wave set rather than the system --
    so a method that rebuilds the set has to re-derive them, exactly as
    ``Calculation.__init__`` does. Leaving them stale made the Hamiltonian
    claim half-sphere storage over a whole-sphere basis: a gamma SCF followed
    by any :mod:`defuqumat.workflows.topology` invariant reached
    ``scatter_to_box_gamma`` with an ``fft_index`` of ``(3, 180)`` beside an
    ``fft_index_minus`` of ``(1, 85)`` and raised ``Incompatible types for
    broadcasting``, naming neither gamma storage nor the method that dropped
    it. For ``ik >= 1`` the gather on that length-1 axis was additionally out
    of bounds, which JAX clamps in silence.

    ``build_plane_wave_basis`` is called without ``gamma_only`` at both sites,
    so the rebuilt set is the whole sphere and all three come back to their
    full-sphere values -- which is the honest outcome rather than a
    substitution: a k-list that is not a single ``Gamma`` has no ``(G, -G)``
    pairing to store one half of. The memory the trick bought is given back
    for the sub-run that asked for other k-points, and only for it.
    """
    moved.gamma_only = bool(planewaves.gamma_only)
    moved.fft_index_minus = (
        planewaves.fft_index_minus(smooth) if planewaves.gamma_only else None
    )
    # As in the constructor: ``k + G`` itself is carried only where a meta-GGA
    # reads it, and it is a function of the k-list, so it moves with the set.
    moved.kplusg = (
        planewaves.kplusg(smooth, kpoints, cell)
        if source.functional.is_meta else None
    )


def _resolve_memory_mode_for(memory_mode, system, pseudos, k_batch, projectors,
                             david, purpose: str = "", nbnd=None) -> str:
    """The memory mode a :class:`Calculation` runs in, ``speed`` checked first.

    ``speed`` is taken as asked on a CPU, where there is no card to overflow,
    and wherever the caller has set the dials that decide the peak -- a
    ``k_batch`` or ``projectors`` of their own, or ``DEFUQUMAT_K_BATCH`` -- since
    then the preset is not what runs and an estimate of it would describe
    another calculation. Otherwise :func:`~defuqumat.sizing.speed_mode_fits`
    sizes the whole k-set in flight against the device, and a run that would
    not fit falls back to ``memory``: the same physics, the same numbers to
    round-off, one k-point's working set on the card. ``nbnd`` sizes a solve
    at another band count than the system's, and ``purpose`` names it in the
    warning (:meth:`Calculation.for_bands`).
    """
    from defuqumat import batching

    mode = resolve_memory_mode(memory_mode)
    if mode != "speed" or batching._backend() == "cpu":
        return mode
    dials_set = (
        k_batch != "default" or projectors not in (None, "default")
        or batching._from_environment("DEFUQUMAT_K_BATCH") is not batching._UNSET
        or batching.k_batch_fit_requested(k_batch)
    )
    if dials_set:
        return mode
    from defuqumat.sizing import speed_mode_fits

    check = speed_mode_fits(system, pseudos, nbnd=nbnd or system.nbnd,
                            davidson_basis=david)
    if check.fits:
        return mode
    warnings.warn(
        f"memory_mode='speed' does not fit this device"
        f"{' for ' + purpose if purpose else ''} ({check.describe()}); "
        "running in memory_mode='memory' instead -- the largest k-chunk that "
        "fits, projectors rebuilt per k-point, and the wavefunctions streamed "
        "from host memory when the chunk is smaller than the mesh. Same physics "
        "and the same numbers to round-off; pass an explicit k_batch to override",
        RuntimeWarning, stacklevel=3,
    )
    return "memory"


def resolve_band_batch_for(band_batch, mode, system, pseudos, k_batch="default",
                           projectors="default", david=None, nbnd=None, *,
                           verdicts: list | None = None):
    """The band batch a :class:`Calculation` runs at: one resolution for every caller.

    In order: an explicit ``band_batch``; then ``DEFUQUMAT_BAND_BATCH``; then, in
    ``memory`` mode on an accelerator, the largest batch whose estimated peak
    fits the card (:func:`~defuqumat.sizing.choose_band_batch`); then the
    platform's default -- one band on a CPU, the whole block on a card. The
    cluster runs that set ``DEFUQUMAT_BAND_BATCH`` by hand keep what they set.

    **The choice is the whole block wherever that fits**, so nothing that ran
    before changes. Where it does not, the run warns, because the answer is the
    same to the last bit (``map_bands``) and the price is time.
    :meth:`~defuqumat.calculator.Calculator.estimate` resolves through here too,
    so a size report describes the run that will happen.

    ``verdicts``, a list, receives ``("band batch", choice)`` whenever the card
    was asked (:class:`~defuqumat.sizing.BandBatchChoice`), so that the step
    check of :mod:`defuqumat.memory` can warn or refuse where ``fits`` is
    ``False``. It changes nothing about the choice.
    """
    from defuqumat import batching

    if band_batch != "default":
        return batching.resolve_band_batch(band_batch)
    setting = batching._from_environment("DEFUQUMAT_BAND_BATCH")
    if setting is not batching._UNSET:
        return setting
    if mode != "memory" or batching._backend() == "cpu":
        return batching._platform_default()
    from defuqumat.sizing import choose_band_batch

    choice = choose_band_batch(
        system, pseudos, nbnd=nbnd or system.nbnd, davidson_basis=david,
        # a k-chunk to be fitted is grown from one k-point after this, and only
        # if the whole block fits there (:func:`resolve_k_batch_for`)
        k_batch=(1 if batching.k_batch_fit_requested(k_batch)
                 else resolve_k_batch(k_batch, mode)),
        projectors=resolve_projectors(projectors, mode),
        wfc_store=resolve_wfc_store("default", mode),
    )
    if verdicts is not None:
        verdicts.append(("band batch", choice))
    if choice.band_batch is not None:
        what = ("does not fit even one band at a time"
                if not choice.fits else
                f"transforming {choice.band_batch} bands at a time instead")
        warnings.warn(
            f"memory_mode='memory': the whole band block does not fit this "
            f"device; {what} ({choice.describe()}). Same numbers to the last "
            "bit, more time; pass band_batch or set DEFUQUMAT_BAND_BATCH to "
            "override",
            RuntimeWarning, stacklevel=3,
        )
    return choice.band_batch


def resolve_k_batch_for(k_batch, mode, system, pseudos, projectors="default",
                        david=None, band_batch=None, nbnd=None, *,
                        verdicts: list | None = None):
    """The k-chunk a :class:`Calculation` runs at: ``'fit'`` sized from the card, else as asked.

    An explicit chunk, ``None``, or ``DEFUQUMAT_K_BATCH`` set to one is
    :func:`~defuqumat.batching.resolve_k_batch`'s. ``'fit'`` (the argument, or
    ``DEFUQUMAT_K_BATCH=fit``) is the largest chunk whose estimated peak fits the
    card at the mode's other dials (:func:`~defuqumat.sizing.choose_k_batch`), the
    whole mesh when it fits; on a CPU, which has no card to fill and where a
    batch over k was measured slower, it is the platform's default. It is grown
    only from a whole band block: ``band_batch`` is the one already resolved
    for this run at one k-point, and a run whose block had to be split stays at
    one k-point a call. The answer is the same to round-off at any chunk.

    **``"default"`` in memory mode on a card is ``'fit'``** (the user's decision
    of 2026-10-02): one k-point a call took 184.8 ms an iteration on a 27-point
    mesh of eight-atom silicon on an H100 where ``'fit'`` took 31.4, and 372
    against 167 on the RTX A2000, the same steps (``PERFORMANCE.md``, "The
    stall check on a data-centre card", "A k-chunk sized to the card"). A
    speed-mode run that does not fit falls back to memory mode and so to the
    largest chunk that does.

    ``verdicts``, a list, receives ``("k chunk", choice)`` whenever the card
    was asked (:class:`~defuqumat.sizing.KBatchChoice`); a ``fits = False``
    there was read by nothing before the step check of :mod:`defuqumat.memory`.
    The chunk chosen is the same either way.
    """
    from defuqumat import batching

    by_default = (k_batch == "default" and mode == "memory"
                  and batching._backend() != "cpu"
                  and batching._from_environment("DEFUQUMAT_K_BATCH") is batching._UNSET)
    if not (by_default or batching.k_batch_fit_requested(k_batch)):
        return resolve_k_batch(k_batch, mode)
    if batching._backend() == "cpu" or band_batch is not None:
        return resolve_k_batch("default", mode)
    from defuqumat.sizing import choose_k_batch

    choice = choose_k_batch(
        system, pseudos, nbnd=nbnd or system.nbnd, davidson_basis=david,
        band_batch=None, projectors=resolve_projectors(projectors, mode),
        wfc_store=resolve_wfc_store("default", mode),
    )
    if verdicts is not None:
        verdicts.append(("k chunk", choice))
    return choice.k_batch


class Calculation:
    """Everything that stays fixed while the density changes.

    Separating this from the loop keeps the setup work (rule R2: host-side,
    dynamic shapes, done once) out of the iteration, and makes a band-structure
    run reuse exactly the same objects with a different k-point set.
    """

    def __init__(
        self,
        system: System,
        pseudos: tuple[Pseudopotential, ...],
        basis: Basis | None = None,
        diagonalization: str | None = None,
        k_batch: int | None | str = "default",
        david: int | None = None,
        projectors: str | None = "default",
        origin_tangent: bool = True,
        memory_mode: str | None = "default",
        band_batch: int | None | str = "default",
        band_precision: str | None = "default",
    ):
        # ``setup.f90``'s ``average_pp`` step, before anything reads a dataset:
        # without ``lspinorb`` a fully-relativistic one runs as its ``j``-averaged
        # scalar-relativistic form, and with it an averaged one handed in is
        # replaced by the file's. Refused, by name, where ``pw.x`` refuses
        # (ultrasoft and PAW, and any DFT+U run). See
        # :mod:`defuqumat.pseudo.average`, which also has the 20 Ry the
        # unaveraged dataset was wrong by.
        pseudos = datasets_for_run(system, pseudos)
        #: The precision of the band side -- ``H|psi>``, the Davidson work
        #: arrays, the wavefunction store -- as a :class:`~defuqumat.config.
        #: Precision` (:func:`~defuqumat.config.resolve_band_precision`). The grid
        #: side stays in the cell's precision whatever this is. Single is a
        #: performance mode and no correctness claim is made in it; what it
        #: supports and refuses is :meth:`_require_band_precision_supported`.
        self.band_precision = resolve_band_precision(band_precision)
        #: The precision the SCF switches the band side to when single can no
        #: longer deliver its threshold, for ``band_precision = 'mixed'``;
        #: ``None`` otherwise (:meth:`at_band_precision`, :func:`run_scf`).
        self.switch_precision = (system.cell.precision
                                 if band_precision_is_mixed(band_precision) else None)
        #: ``"memory"`` or ``"speed"`` -- the preset the ``"default"`` dials
        #: below resolve from (:data:`~defuqumat.batching.MEMORY_MODES`). Decided
        #: before anything is allocated, because ``speed`` on an accelerator is
        #: *checked* first: when its estimated peak would not fit the card the
        #: calculation falls back to ``memory`` and says so, rather than dying
        #: in its first Davidson call.
        self.memory_mode = _resolve_memory_mode_for(
            memory_mode, system, pseudos, k_batch, projectors, david)
        # **The substitution is conditional now.** Half-sphere storage is
        # consumed where it can be and substituted away where it cannot, so
        # that a run which *can* use it is not silently paying twice.
        self.gamma_only = gamma_storage_is_consumable(system, pseudos)
        #: Whether the input asked for ``K_POINTS gamma``, kept because the
        #: substitution below erases it from ``system``: a file written for the
        #: ``pw.x`` run of the same input needs ``pw.x``'s flag, the half
        #: sphere, whatever this run stores (:func:`defuqumat.io.qe_density.write_qe_save`).
        self.kpoints_gamma = bool(system.kpoints.gamma_only)
        if not self.gamma_only:
            system = _without_gamma_storage(system)
        self.system = system
        self.eigensolver = get_eigensolver(diagonalization)
        #: ``diago_david_ndim``: the Davidson subspace multiple ``nvecx/nbnd``.
        #:
        #: **It is the one memory dial the eigensolver has**, and on a large
        #: cell it is the largest array in the run rather than a detail:
        #: ``psi`` and ``hpsi`` are ``(nvecx, ndim)`` each, so 4 against 2 is
        #: 46 GB against 23 GB per k-point in flight on a 157-atom slab at
        #: ``ecutwfc = 60`` (:mod:`defuqumat.sizing` reports it). QE exposes it
        #: for exactly that reason and so does this.
        #:
        #: ``None`` takes :data:`~defuqumat.solvers.davidson.DAVID_NDIM`, which
        #: is **4** -- QE's *code* default (``input_parameters.f90:926``,
        #: assigned straight through by ``input.f90:960``). ``INPUT_PW.txt``
        #: says 2 and is stale; the number QE runs is 4.
        self.david = david
        # How many k-points are in flight at once, everywhere this calculation
        # touches the k axis. One -- QE's ``k_loop`` -- unless asked otherwise;
        # ``None`` is a single ``vmap`` over all of them. See
        # :mod:`defuqumat.batching`.
        #: How many bands go through the grid at once in ``h_psi`` and in the
        #: density -- :func:`~defuqumat.batching.map_bands`'s dial, resolved once
        #: here and carried by every :class:`Hamiltonian` this calculation
        #: builds (:func:`resolve_band_batch_for`). In memory mode on a card it
        #: is chosen from the card, because on a large cell it is the largest
        #: per-k-point term left once the k axis streams.
        verdicts: list = []
        self.band_batch = resolve_band_batch_for(
            band_batch, self.memory_mode, system, pseudos, k_batch,
            projectors, david, verdicts=verdicts,
        )
        # ... and the k-chunk after it, since ``k_batch = 'fit'`` grows the chunk
        # only from a whole band block (:func:`resolve_k_batch_for`).
        self.k_batch = resolve_k_batch_for(
            k_batch, self.memory_mode, system, pseudos, projectors, david,
            self.band_batch, verdicts=verdicts,
        )
        #: What the card said when the two dials above were sized from it,
        #: ``(what, choice)`` pairs, empty on a CPU and wherever a dial was set
        #: by hand. :func:`defuqumat.memory.check_step` reads it before a step:
        #: a ``fits = False`` here is warned about, or refused, there.
        self.card_fits = tuple(verdicts)
        # What was asked for, before resolution: :meth:`for_bands` re-resolves
        # the same requests at another band count.
        self._dial_requests = (memory_mode, k_batch, projectors, band_batch)
        # ... and the k-set they were resolved on, which :meth:`at_kpoints`
        # compares a new list with (audit 2026-11-15, ``opt-memory`` N1).
        self._dial_nk = int(system.kpoints.nk)
        #: Carry the ``l = 1`` tangent of ``<k+G|beta>`` at ``k + G = 0``.
        #:
        #: The default is the derivative the operator actually has. ``False``
        #: is **Quantum ESPRESSO's convention**, which zeroes that one row
        #: (``commutator_Hx_psi.f90:113-118`` and ``dylmr2.f90:88-92``), and is
        #: what a ``ph.x`` comparison on a Gamma-containing mesh is held to --
        #: the row exists only where ``k + G = 0``, so a shifted mesh never
        #: reaches it and the flag is inert there. See
        #: :func:`~defuqumat.pseudo.projectors.build_projector_core` for the
        #: numbers it is worth.
        self.origin_tangent = bool(origin_tangent)
        self.pseudos = tuple(pseudos)
        self.basis = basis if basis is not None else build_basis(system)
        if self.basis.planewaves.gamma_only and not self.gamma_only:
            raise NotImplementedError(
                "a gamma-only basis was passed for a run that cannot consume it "
                "(see gamma_storage_is_consumable: norm-conserving and "
                "nosym = .true. are what it takes); pass a basis built with "
                "gamma_only=False"
            )

        # Which exchange-correlation functional this run uses is decided once,
        # here, from the pseudopotentials and the input -- not defaulted to
        # anywhere downstream. Every consumer takes it as an argument, so a PBE
        # dataset cannot end up running under LDA by omission.
        self.functional = functional_of(system, self.pseudos)

        # QE's three spin numbers, kept apart (``set_spin_vars``): how many
        # regimes there are, how many components a *state* has, and how many a
        # *density* has. See :class:`defuqumat.system.builder.System`.
        self.nspin = int(system.nspin)
        self.npol = int(system.npol)
        self.nspin_mag = int(system.nspin_mag)
        self.noncolin = bool(system.noncolin)
        self.lspinorb = bool(system.lspinorb)
        if self.nspin == 2 or self.nspin_mag == 4:
            # Refused here rather than where it would first divide by something:
            # a functional whose correlation has no polarized parameterisation
            # would otherwise run with the unpolarized one and converge to a
            # number that is wrong and looks right. A noncollinear magnetization
            # needs it for the same reason -- the functional is evaluated along
            # the local spin axis, which is the polarized one.
            self.functional.require_spin()
        if self.functional.is_meta:
            self._require_meta_supported(system)
        if self.lspinorb and not any(p.has_so for p in self.pseudos):
            raise ValueError(
                "lspinorb = .true. but no pseudopotential is fully relativistic; "
                "a spin-orbit run needs a rel- dataset with a PP_SPIN_ORB section"
            )
        self.nelec = sum(self.pseudos[t].z_valence for t in system.structure.types)
        # ``set_nelup_neldw``. Only used when the magnetization is constrained,
        # but computed always because ``default_nbnd`` needs both counts.
        self.nelup, self.neldw = spin_electron_counts(
            self.nelec, system.tot_magnetization
        )
        self.charges = np.array([self.pseudos[t].z_valence for t in system.structure.types])
        #: The 2D Coulomb cutoff's half-height ``lz`` in bohr (``assume_isolated
        #: = '2D'``, :mod:`defuqumat.scf.cutoff2d`), or ``None`` for the 3D
        #: kernel. A Python float fixed here from the starting cell, and carried
        #: unchanged by :meth:`at_positions` and :meth:`at_strain`: the stress is
        #: the derivative at fixed ``lz``, which is ``pw.x``'s convention.
        self.cutoff_lz = None
        if getattr(system, "assume_isolated", "none") == "2d":
            self.cutoff_lz = require_a_2d_cell(
                system.cell, self.pseudos, system.cutoff_2d_lz)

        # Two grids, and which quantity lives on which is QE's split: the
        # wavefunctions and everything built from them are on the *smooth* grid,
        # the density and the potential on the *dense* one. They are the same
        # object unless the input asks for a dual above 4.
        dense, smooth = self.basis.dense, self.basis.smooth
        # A **spin spiral** (P19) puts the two spinor components on different
        # spheres, ``k + q/2`` and ``k - q/2``, so everything carrying a k index
        # is built for a list of ``2 nk`` points -- the up component's first.
        # One call rather than two is what gives both halves a common ``npwx``,
        # which is what rule R7's padding, the vmap over k and the stick layout
        # all rest on.
        self.spiral = bool(system.spiral)
        #: The spiral wavevector in **1/bohr**, which is the unit the G set and
        #: every radial table are in -- ``spiral_cartesian`` returns units of
        #: ``2 pi / alat``, as Elk's ``vqlss`` is written, and ``tpiba`` is the
        #: factor between them. Zero when there is no spiral.
        self.spiral_qcart = (
            np.asarray(spiral_cartesian(system.spiral_q, system.cell))
            * float(system.cell.tpiba)
            if self.spiral else np.zeros(3)
        )
        #: The same wavevector in lattice coordinates, the one ``q`` a
        #: ``'grad_m'`` potential reads (:meth:`_spiral_q_argument`). Kept apart
        #: from :attr:`spiral_qcart` because ``at_spiral_q`` at a frozen basis
        #: moves this one, traced, and leaves that one where the basis is.
        self.spiral_q_crystal = (
            np.asarray(system.spiral_q, dtype=float) if self.spiral else np.zeros(3)
        )
        #: The cell the ``'grad_m'`` laboratory sphere is selected on, kept as
        #: built: :meth:`at_strain` traces :attr:`system`'s cell, and the
        #: selection is a step function frozen with the basis.
        self._grad_m_reference_cell = system.cell
        self.basis_kpoints = (
            spiral_kpoints(system.kpoints, system.spiral_q, system.cell)
            if self.spiral else system.kpoints
        )
        if self.spiral:
            if basis is not None:
                raise ValueError(
                    "a spin spiral builds its own plane-wave basis on the "
                    "shifted k-points; pass basis = None"
                )
            # The transverse pair's laboratory sphere ``|G - q| < G_cut`` can
            # span one Miller index more than the resident box holds (I122):
            # where it is built (an augmented dataset or a separate smooth
            # grid, as ``_spiral_gvectors`` asks), the boxes are widened along
            # that axis before anything is sampled on them. A box that already
            # holds it is left exactly as it was.
            if self.basis.doublegrid or any(p.is_ultrasoft for p in self.pseudos):
                self.basis = widen_for_displaced_sphere(
                    system, self.basis, -self.spiral_qcart)
                dense, smooth = self.basis.dense, self.basis.smooth
            self.basis = Basis(
                dense=dense,
                smooth=smooth,
                planewaves=build_plane_wave_basis(
                    smooth, self.basis_kpoints, system.cell, system.ecutwfc
                ),
            )
        planewaves = self.basis.planewaves
        self.kinetic = planewaves.kinetic(smooth, self.basis_kpoints, system.cell)
        self.fft_index = planewaves.fft_index(smooth)
        #: ``(nk, npwx)`` indices of ``-(k+G)`` -- QE's ``nlm`` -- for a
        #: gamma-only run, and ``None`` otherwise. Its presence is what switches
        #: the half-sphere path on, here and in every operator built below.
        self.fft_index_minus = (
            planewaves.fft_index_minus(smooth) if planewaves.gamma_only else None
        )
        # ``k + G`` itself, and only where a meta-GGA needs it: it is
        # ``(nk, npwx, 3)`` doubles, three times the size of ``kinetic``, and
        # every other consumer wants the modulus. ``None`` otherwise, so that
        # the allocation is not paid for by runs that cannot use it.
        self.kplusg = (
            planewaves.kplusg(smooth, self.basis_kpoints, system.cell)
            if self.functional.is_meta else None
        )

        #: ``'sticks'``, QE's layout for the wavefunction transforms
        #: (basis/sticks.py), or ``'box'``, one fused 3D transform of the whole
        #: box (:func:`~defuqumat.batching.resolve_fft_layout`). The box layout is
        #: ``sticks = None`` everywhere downstream, which every Hamiltonian and
        #: the density already read as the whole-box route.
        self.fft_layout = resolve_fft_layout()
        self.sticks = self._build_sticks(self.fft_index, planewaves.mask, smooth.grid)
        #: How many ``z`` planes of that layout ``h_psi``'s local term takes
        #: through its transforms at once, or ``None`` for the whole box
        #: (:func:`~defuqumat.batching.resolve_plane_chunk`): a plane budget on a
        #: CPU, the whole box on an accelerator. Carried by every Hamiltonian.
        self.plane_chunk = resolve_plane_chunk(
            smooth.grid, jnp.dtype(self.band_precision.complex).itemsize,
            fields=system.npol, potentials=self.nspin_mag if self.noncolin else 1)

        # The projectors are built in two halves -- the species-dependent
        # columns once, the structure factor per geometry -- so that moving the
        # atoms costs one exponential per atom and so that ``grad`` with respect
        # to the positions never reaches the radial integrals. See
        # :class:`defuqumat.pseudo.projectors.ProjectorCore` and
        # :meth:`at_positions`.
        self.projector_core = _projector_core(
            self.pseudos, system.structure, system.cell, smooth, planewaves,
            self.basis_kpoints, self.origin_tangent,
            chunked=self.memory_mode == "memory",
        )
        # **The core is where the band side takes its dtype from**: every
        # ``vkb`` it forms is cast to ``complex_dtype``, ``Hamiltonian.dtype`` is
        # that, and :meth:`hamiltonian` casts the potential and ``|k+G|^2`` to
        # its real counterpart. The core's own arrays stay in the cell's
        # precision, because the structure-factor phase ``(k+G).tau`` reaches
        # about 100 rad and in single precision would be wrong in its fifth
        # digit. What each mover does with it (audit 2026-11-15, ``driver-b``
        # N1): ``at_positions`` keeps this core, so it stays in the band
        # precision; ``at_strain`` and ``at_spiral_q`` rebuild it and cast it
        # back to the band precision; ``at_kpoints``, a band path or a denser
        # mesh, rebuilds it in the cell's precision, so a moved k-set runs in
        # double.
        if self.band_precision.complex != self.projector_core.complex_dtype:
            self.projector_core = dataclasses.replace(
                self.projector_core, complex_dtype=self.band_precision.complex)
        # ``rebuild`` keeps the *core* and forms each k-point's ``(npwx, nkb)``
        # on demand, which is ``init_us_2`` inside ``c_bands.f90``'s ``k_loop``.
        # It is a **resident**-set dial, so unlike ``k_batch`` it sits under
        # every stage rather than inside one. See :mod:`defuqumat.batching`.
        self.projector_storage = resolve_projectors(projectors, self.memory_mode)
        #: The basis rows whose projectors this process stores, or ``None`` for
        #: all of them. Under k-point pools in ``store`` mode it is the pool's
        #: own rows -- the same longest-first share ``run_scf`` walks
        #: (:func:`_k_costs`) -- and any other row is rebuilt when it is asked
        #: for (:attr:`~defuqumat.pseudo.projectors.Projectors.row_map`).
        self.projector_rows = None
        pools = current_pools()
        if pools.size > 1 and self.projector_storage == "store":
            self.projector_rows = np.asarray(self.basis_rows(
                pools.rows(system.kpoints.nk, costs=_k_costs(self))))
        self.projectors = self.projector_core.at_positions(
            system.structure.positions,
            lazy=self.projector_storage == "rebuild", rows=self.projector_rows,
        )

        # The augmentation charge lives on the *dense* grid: it is sharply
        # peaked, and holding it is what the second grid is for. Everything
        # ultrasoft hangs off this object being non-None.
        self.augmentation = build_augmentation(
            self.pseudos, system.structure, system.cell, dense
        )
        self.species_channels = ()
        self.paw = None
        if self.augmentation is not None:
            self.projectors = eqx.tree_at(
                lambda p: p.qq,
                self.projectors,
                self._per_atom(self.augmentation.qq),
                is_leaf=lambda x: x is None,
            )
            self.species_channels = self._species_channels()

        # A spin spiral's transverse augmentation charge, displaced by ``-q``.
        #
        # The cross-spin block of ``becsum`` pairs projectors at two *different*
        # k-points -- ``vkb(k + q/2)`` against ``vkb(k - q/2)`` -- so the atom's
        # augmentation charge reaches it as the lattice sum
        # ``sum_R e^{-i q.R} Q_ij(r - tau_a - R)`` rather than the ordinary
        # periodic one. That sum is ``e^{-i q.r}`` times a lattice-periodic
        # function, which is the generalized Bloch theorem again: the same
        # ``e^{-i q.r}`` the smooth transverse density carries, so in the
        # rotated frame the two add, and the periodic factor is the transform
        # of ``Q_ij(G - q) e^{-i (G - q).tau_a}``.
        #
        # Using the resident ``Q_ij(G)`` instead leaves a density that is
        # plausible, normalised and wrong, which is why this was refused rather
        # than approximated until the displaced table existed. There is no
        # separate phase to apply on top: the ``e^{-i q.tau_a}`` Elk carries as
        # ``zqss`` is already inside this table's own structure factor.
        #
        # **On the laboratory sphere.** The table is built on
        # :attr:`spiral_dense`, ``{G : |G - q| < G_rho}``, and not on the
        # resident ``|G| < G_rho``: the unfolded supercell keeps its augmentation
        # charge on ``|G'| < G_rho`` and ``G' = G - q``, so on the resident
        # sphere the spiral discretises the transverse charge on another sphere
        # than its own supercell and the two disagree by the shell between them
        # (7.27e-5 Ry in the eigenvalues on cobalt at 160 Ry, ``OPEN.md`` Part
        # XXI item 1, the user's decision of 2026-10-10).
        self.spiral_dense, self.spiral_smooth = _spiral_gvectors(
            self.basis, system.cell, self.spiral_qcart,
            self.spiral and (self.augmentation is not None or self.basis.doublegrid),
        )
        self.cross_augmentation = None
        if self.spiral and self.augmentation is not None:
            self.cross_augmentation = build_augmentation(
                self.pseudos, system.structure, system.cell, self.spiral_dense,
                shift=-self.spiral_qcart,
            )

        # ``soc_scale`` strictly between 0 and 1 blends the four ``fcoef``
        # sandwiches (``dvan_so``, ``qq_so``, ``newd_so``, ``becsum``) linearly
        # and consistently, so on a norm-conserving or ultrasoft dataset the run
        # at ``s`` is variational and its overlap a metric
        # (:class:`~defuqumat.pseudo.spinorbit.SpinOrbitCoupling`; measured on
        # ultrasoft cobalt, ``notes/incompat/I114.md``). A **fully-relativistic
        # PAW** dataset is still refused: its one-centre small component is
        # scaled as a strength, not blended, and no intermediate PAW scale is
        # measured. A scalar-relativistic PAW species has nothing the scale
        # reaches, so it is admitted. Checked for the whole calculation here,
        # where the datasets are known, and again per species in
        # ``SpinOrbitCoupling``.
        soc_scale = float(system.soc_scale)
        if 0.0 < soc_scale < 1.0 and any(p.is_paw and p.has_so for p in self.pseudos):
            raise ValueError(
                f"soc_scale = {soc_scale} with a fully-relativistic PAW dataset: "
                "between 0 and 1 the scale is admitted on norm-conserving and "
                "ultrasoft datasets, where it blends dvan_so, qq_so, newd_so and "
                "becsum linearly and consistently (measured on ultrasoft cobalt: "
                "the anisotropy follows the second-order law in soc_scale). On a "
                "fully-relativistic PAW dataset the one-centre energy also "
                "carries the Dirac small component's magnetization, scaled "
                "linearly as a strength rather than blended, and an intermediate "
                "PAW scale is neither defined by a decision nor measured. Run at "
                "0 or 1, or with the ultrasoft dataset of the same element"
            )

        # PAW adds the one-centre corrections on top of everything ultrasoft
        # does. They depend on ``becsum`` and on nothing else that changes, so
        # like ``newd`` they are rebuilt once per SCF iteration.
        self.paw = build_paw(
            self.pseudos, system.structure, self.functional,
            soc_scale=system.soc_scale,
        )

        # The spin-orbit coefficients: ``fcoef`` per species and, assembled over
        # the atoms, the two block matrices the spinor Hamiltonian takes --
        # ``dvan_so`` (which *is* the nonlocal potential for a norm-conserving
        # run) and ``qq_so``. Built once: they depend on the pseudopotentials
        # and on nothing that changes during the SCF.
        self.spin_orbit = ()
        self.dvan_so = None
        self.fcoef_matrix = None
        self.qq_so = None
        if self.noncolin:
            self.spin_orbit = build_spin_orbit(self.pseudos, system.soc_scale)
            types = system.structure.types
            self.dvan_so = jnp.asarray(_spin_block_diagonal(
                [self.spin_orbit[t].dvan_so for t in types]
            ))
            self.fcoef_matrix = jnp.asarray(_spin_block_diagonal(
                [self.spin_orbit[t].fcoef for t in types]
            ))
            if self.augmentation is not None:
                # ``qq`` is empty for a norm-conserving species even inside an
                # ultrasoft calculation, while its projector block is not: the
                # atom has projectors and no augmentation charge. Padding it to
                # ``nh`` here is what ``block_matrix`` does implicitly by
                # writing nothing, and what keeps the assembled matrix square.
                def species_qq(t: int) -> np.ndarray:
                    nh = self.pseudos[t].nh
                    values = np.asarray(self.augmentation.qq[t])
                    return values if values.shape == (nh, nh) else np.zeros((nh, nh))

                self.qq_so = jnp.asarray(_spin_block_diagonal(
                    [self.spin_orbit[t].qq_so(species_qq(t)) for t in types]
                ))

        # Per-species radial transforms, which the structure factor multiplies:
        # cached so a moved geometry re-contracts them instead of re-integrating
        # them (``setlocal``/``set_rhoc`` are called afresh by QE each ionic
        # step, but their ``vloc``/``rhoc`` tables are not rebuilt either).
        self.vloc_species = species_local_potential(
            self.pseudos, system.cell, dense, self.cutoff_lz)
        self.rho_core_species = species_core_charge(self.pseudos, system.cell, dense)
        # The atomic charge, on the same footing: it is what the SCF starts from
        # and what ``force_corr`` pairs with the potential the last iteration
        # did not apply. QE tabulates it once (``init_tab_rhoat``) for the same
        # reason -- the radial integration does not depend on the geometry.
        self.rho_atomic_species = species_atomic_charge(self.pseudos, system.cell, dense)

        vloc_g = combine_species(self.vloc_species, system.structure, system.cell, dense)
        self.vltot = jnp.real(g_to_r(vloc_g, dense.fft_index, dense.grid))

        # The nonlinear core correction, on the dense grid (``set_rhoc``). It is
        # ``None`` when no species has a PP_NLCC section, and ``None`` is an
        # empty pytree, so the two cases compile separately with no runtime
        # branch in the potential.
        rho_core_g = (
            None if self.rho_core_species is None
            else combine_species(
                self.rho_core_species, system.structure, system.cell, dense
            )
        )
        self.rho_core = (
            None if rho_core_g is None
            else jnp.real(g_to_r(rho_core_g, dense.fft_index, dense.grid))
        )
        # Kept as well as its transform: a gradient-corrected functional needs
        # the core charge's gradient, which is taken in G space alongside the
        # valence density's (``gradcorr`` adds ``rhog_core`` to ``rhogaux``).
        self.rho_core_g = rho_core_g

        # ``alpha`` and the neighbour list are fixed here and the sum is then a
        # differentiable function of the positions -- which is what makes the
        # ionic part of the force ``grad`` of it rather than a second expression.
        # **The k-points in crystal coordinates, which is the invariant.**
        # ``KPoints.coords`` are cartesian in units of ``2 pi / alat``, so they
        # describe a k-set only together with the cell they were built for.
        # Every mover that deforms the cell at a frozen sphere -- ``at_strain``,
        # and ``at_cell`` on top of it -- leaves ``k`` fixed *here* and moves
        # the cartesian ones, so this is what those must rebuild from.
        # ``at_strain`` used to recompute it as
        # ``system.kpoints.crystal(system.cell)`` at the point of use, which is
        # the same number only while the two are consistent: after one cell
        # move they are not, and a *second* ``at_strain`` -- which is what a
        # stress on a moved cell is -- differentiated at k-points 0.031 (in
        # crystal units) away from the ones the SCF had just run at. The energy
        # was right and its derivative was not, which put 64 kbar into the
        # stress of a variable-cell step and moved the relaxed volume of QE's
        # ``vc-relax4`` by 2%. Host-side and concrete: it is a property of the
        # run, decided once.
        self._kcrystal = np.asarray(system.kpoints.crystal(system.cell))

        self.ewald_sum = build_ewald(system.cell, system.structure, dense, self.charges,
                                     cutoff_lz=self.cutoff_lz)
        self.ewald = float(
            self.ewald_sum.energy(system.cell, system.structure.positions, dense)
        )

        # The van der Waals correction, on exactly the same footing: a pair sum
        # over the nuclei whose neighbour list is fixed here and whose energy is
        # then a differentiable function of the positions, so its force and its
        # stress are ``grad`` of it and not two more expressions
        # (:mod:`defuqumat.vdw`). ``None`` when ``vdw_corr`` is 'none', which is
        # an empty pytree, so a run without one compiles exactly as before.
        #
        # **It never reaches the potential.** ``electrons.f90`` adds ``elondon``
        # to ``etot`` after the SCF loop, so the density, the eigenvalues and
        # every response are bit for bit what they would be without it; what it
        # changes is the total energy, the force, the stress -- and therefore a
        # relaxation and the elastic constants.
        self.dispersion_sum = build_vdw_correction(
            system.vdw_corr, system.cell, system.structure, **vdw_options(system)
        )
        self.dispersion = (
            0.0 if self.dispersion_sum is None
            else float(self.dispersion_sum.energy(system.structure.positions))
        )

        # The density built from a symmetry-reduced k-point set is not itself
        # symmetric; QE restores the symmetry explicitly and so must we, or
        # degenerate levels split by tens of meV and the energy is wrong in the
        # third decimal. See defuqumat.system.symmetry.
        # QE's default dual is 4, which is exactly the condition for the density
        # grid to resolve every G - G' between two wavefunction plane waves --
        # see Hamiltonian.matrix. An input with a smaller dual is legal, so the
        # question is asked rather than assumed. Gamma-only storage keeps half
        # the sphere, so a difference of two stored G's need not be a stored G at
        # all and the gather does not apply however large the dual is.
        # The gather reads the potential stored on the *smooth* grid, since that
        # is the grid H|psi> runs on, so the question is whether the smooth
        # cutoff reaches 4*ecutwfc -- which it does by construction whenever the
        # dual exceeds 4, and only then depends on ecutrho.
        self.resolves_differences = bool(
            smooth.ecut >= 4.0 * system.ecutwfc - 1e-8 and not smooth.gamma_only
        )

        # ``nosym`` is not a speed switch. An input can ask for a state that
        # does not have the crystal's symmetry -- one of an atom's three p
        # channels occupied and the others empty, which is what
        # ``pw_pawatom/paw-atom_spin*.in`` does -- and symmetrising the density
        # or ``becsum`` anyway averages the three and converges somewhere else
        # entirely. QE requires ``nosym = .true.`` for those inputs; honouring it
        # is a correctness matter.
        # The magnetic case has a *smaller* group and operations that are only
        # symmetries together with time reversal; ``System.symmetry_group`` is
        # the single place that rule lives, so the group used here is the one
        # the k-point set was reduced with.
        # ``compute_ux``: the fixed axis a gradient-corrected noncollinear run
        # takes the sign of the magnetization along. ``None`` -- QE's
        # ``lsign = .FALSE.`` -- whenever the starting moments are not all
        # parallel; the uniform field's direction when there is no starting
        # moment at all and the field alone made the run magnetic. Kept as a
        # tuple, which compares and hashes on the host; what crosses a ``jit``
        # boundary is the array :meth:`_axis_argument` builds from it.
        axis = (
            self._compute_ux()
            if self.nspin_mag == 4 and not self.spiral else None
        )
        self.quantization_axis = None if axis is None else tuple(float(v) for v in axis)

        #: ``nosource``: whether the exchange-correlation field has its
        #: longitudinal part projected out (:mod:`defuqumat.scf.sourcefree`). A
        #: plain ``bool`` because it crosses the ``jit`` boundary as a static
        #: argument, and the refusals are made **here**, at the door, rather
        #: than inside the potential -- a run that cannot have it must not
        #: start, since the symptom otherwise is a converged number.
        self.source_free = bool(getattr(system, "nosource", False))
        if self.source_free:
            # ``pseudos`` rather than ``self.is_paw``: the PAW refusal belongs
            # with the others, so that a caller who reaches the guard directly
            # gets it too.
            refuse_source_free(system, self.functional, self.pseudos)

        #: ``noncollinear_gga``: which gradient correction an ``nspin = 4``
        #: magnetization takes, ``'grad_m'`` (the default wherever it applies,
        #: :func:`~defuqumat.scf.potential._noncollinear_gradient_correction_grad_m`)
        #: or ``pw.x``'s ``'kubler'``. Static, and an explicit choice is refused
        #: at the door where it would mix two functionals.
        self.noncollinear_gga = resolve_noncollinear_gga(
            getattr(system, "noncollinear_gga", None), self.nspin_mag,
            self.functional, self.is_paw, self.source_free,
        )

        self.symmetries = system.symmetry_group()
        #: Whether this run actually symmetrises with :attr:`symmetries`.
        #:
        #: **The group is kept whole and the switch sits beside it**, because
        #: the group is a property of the crystal and is wanted in places an
        #: input's ``nosym`` has no say over -- ``basis/builder.py`` needs the
        #: fractional translations to size the FFT box whatever the input says.
        #: The consequence is that ``calculation.symmetries`` is **not** the
        #: group a run symmetrises with, and every consumer has to say so; the
        #: ``symmetrize_*`` methods on this class are where that is said, which
        #: is why a caller should reach for them rather than for the group.
        #: Three places in ``response/`` reached for the group instead and so
        #: symmetrised a ``nosym`` run (``PLAN.md`` P28a).
        self.use_symmetry = bool(not system.nosym and self.symmetries.nsym > 1)
        use_symmetry = self.use_symmetry
        if self.spiral and use_symmetry:
            # The spin space group (:func:`~defuqumat.system.spiral.spiral_symmetries`)
            # is what :attr:`symmetries` is for a spiral, but a ``System`` can
            # reach here without the reader -- directly, or through the
            # ``dataclasses.replace`` that ``at_spiral_q`` and
            # ``workflows/spiral`` use -- carrying a k-set reduced with some
            # other group, and the regimes the group was not written for are
            # refused by name.
            _require_a_spiral_wedge(system, self.symmetries, self.is_ultrasoft)
        if self.spiral and self.lspinorb and float(system.soc_scale) != 0.0:
            # The reader refuses this pair too (``_spiral_q``), and for the
            # reason the ``nosym`` check above gives a ``System`` can reach here
            # without it: ``with_soc_scale`` is a plain field replacement. With
            # the coupling on, translating by ``R`` and turning every spin by
            # ``q . R`` is not a symmetry, so the two-sphere layout is not the
            # Hamiltonian's eigenbasis, and its nonlocal term would apply the
            # coupling's spin off-diagonal blocks as though the lattice turned
            # with the spins. ``soc_scale = 0`` is the zeroth order, and
            # ``spiral_spin_orbit_energy`` adds the coupling on top of it.
            raise NotImplementedError(
                "a spin spiral with spin-orbit coupling switched on is not a "
                "calculation: the coupling breaks the generalized Bloch "
                "theorem. Run the spiral at soc_scale = 0 and take the "
                "coupling to first order with spiral_spin_orbit_energy"
            )
        if self.spiral:
            # **A moment on the rotation axis is a stationary point at every
            # q.** The spiral's spin rotation is about ``z``, so a moment along
            # it is a cone of zero opening angle -- the ferromagnet -- and ``q``
            # plays no part in what the run converges to. Nothing in the SCF
            # breaks that symmetry on its own, exactly as nothing makes an
            # unpolarized run magnetic, so the run converges, reports a moment
            # and has computed a different calculation than the one asked for.
            # The continuation refuses the same state crossing into a spiral
            # (``scf/continuation.py``); this is its fresh-run sibling, and it
            # is checked at the door because a scan installs its wavevectors
            # afterwards through :meth:`at_spiral_q`.
            #
            # **Including q = 0**, where the collapsed arm is the right answer
            # and refusing it looks over-strict. It is not: a scan builds every
            # other point from this same system, so the one place the moments
            # can be looked at is here, and a run whose q = 0 point is a
            # ferromagnet by construction is the one whose E(q) is measured
            # against the wrong reference.
            moments = np.asarray(system.local_moments, dtype=float)
            transverse = np.linalg.norm(moments[:, :2], axis=-1)
            if not np.any(transverse > VANISHING_MOMENT):
                raise NotImplementedError(
                    "a spin spiral needs starting moments off its rotation "
                    "axis, and every atom here starts on it (or at zero): the "
                    "spiral turns the moment about z, so a moment along z is "
                    "invariant under it and stationary at every q -- the run "
                    "would converge to the ferromagnet and report it as the "
                    "spiral. Set angle1 (90 degrees puts the moment in the "
                    "plane, which is the proper screw), or give a "
                    "STARTING_MOMENTS card with a transverse component"
                )
        # The axial-vector rotations, signs folded in, that the magnetization
        # needs and the charge does not.
        self._magnetization_rotations = (
            jnp.asarray(self._spin_rotations()) if use_symmetry and self.nspin_mag == 4
            else None
        )
        # The projector occupations of every augmented species get the group
        # average -- see defuqumat.paw.symmetry: PAW needs it for the one-centre
        # terms, and an ultrasoft one since P148 so that ``becsum`` is a
        # single-valued state (the Newton-Krylov vector, the checkpoint) where a
        # raw one-k sum follows the rotation the eigensolver returned inside a
        # degenerate multiplet. Built after the symmetry search, which is why it
        # is not up with the rest of the augmentation setup.
        self._becsum_symmetry = (
            build_becsum_symmetry(self.pseudos, system.structure, system.cell,
                                  self.symmetries, self.nspin_mag)
            if self.is_ultrasoft and use_symmetry else None
        )
        self._symmetry_maps = symmetry_maps(dense, self.symmetries) if use_symmetry else None
        # ``colin_mag = 2``: the sign each operation gives the magnetization of
        # a collinear run, ``-1`` where it swaps the two channels. ``None``
        # whenever no operation does, which keeps every other run on the
        # kernel it has always used.
        self._spin_flip_signs = (
            np.where(self.symmetries.spin_flip_array() == 1, -1.0, 1.0)
            if use_symmetry and self.nspin_mag == 2 and self.symmetries.spin_flip
            else None
        )
        if self._spin_flip_signs is not None:
            require_a_spin_flip_regime(system)

        # DFT+U (P20). Built after the symmetry search, because the occupation
        # matrix needs the same group average ``becsum`` does, and after the
        # projectors, because the Hubbard projectors are ``S`` applied to the
        # atomic orbitals. ``None`` -- the normal case -- costs nothing: the term
        # is absent from the Hamiltonian rather than added as a zero.
        self.hubbard = build_hubbard_setup(
            system.hubbard, system.structure, self.pseudos, noncolin=self.noncolin,
            nspin=int(system.nspin),
        )
        self._setup_hubbard(use_symmetry)

        # External fields and constrained moments (P18). ``None`` -- the normal
        # case -- costs nothing: the whole term is absent rather than added as a
        # zero to every potential.
        self.magnetic_field = self._build_magnetic_field()
        # ``tefield``/``dipfield``: independent of the positions and the cell,
        # which it reads from ``self.system`` at every call, so a moved or
        # strained copy carries it unchanged.
        self.sawtooth = build_sawtooth(system.efield, system.cell.precision)
        # ``lelfield``: the string layout and the Miller gathers between
        # neighbouring k-points, fixed for the run (:mod:`defuqumat.scf.berryfield`).
        self.berry_field = None
        if system.berry_field is not None:
            require_a_berry_field_regime(self)
            self.berry_field = BerryFieldSetup.build(self, system.berry_field)
        # The integration spheres the *reporting* uses. Built on demand rather
        # than here, because a nonmagnetic run never asks for them; shared with
        # the field's when there is one, so a constrained run builds one set.
        self._reporting_regions = None
        #: The floor under the SCF's diagonalisation threshold, in Ry: QE's
        #: 1e-13, and in single band precision what a single ``H|psi>`` can
        #: resolve (:meth:`_require_band_precision_supported`).
        self.ethr_floor = ETHR_MIN
        #: The tightest ``conv_thr`` :func:`run_scf` accepts: none in the cell's
        #: own precision, and what single delivers in it.
        self.conv_thr_floor = 0.0
        if self.band_precision.real != system.cell.precision.real:
            self._require_band_precision_supported()


    def _band_real(self):
        """The real dtype of the band side, read off the projector core (see its note)."""
        complex_dtype = self.projector_core.complex_dtype or self.system.cell.precision.complex
        return jnp.zeros((), complex_dtype).real.dtype

    #: The floor under ``ethr`` in single band precision, in units of the
    #: precision's epsilon times ``ecutwfc``: a Davidson step resolves a change in
    #: an eigenvalue no finer than the round-off of ``<psi|H|psi>`` over the
    #: subspace, which reaches the kinetic energy at the cutoff.
    SINGLE_ETHR_FACTOR = 4.0

    #: The tightest ``conv_thr`` a single-precision band side accepts, in Ry.
    #: Below it the SCF still converges in its own measure and the energy does
    #: not follow: against a double run at 1e-13 it stays 1e-6 to 2e-6 Ry off on
    #: eight-atom silicon at 12 Ry whatever ``conv_thr`` is below 1e-8, and 6e-6
    #: to 8e-6 Ry off on sixteen atoms at 30 Ry from 1e-5 to 1e-7, the round-off
    #: of a float32 ``H|psi>`` summed into a total of a hundred Ry.
    SINGLE_CONV_THR_FLOOR = 1.0e-7

    def _require_band_precision_supported(self) -> None:
        """What a band side in another precision than the grid's supports, and its floor.

        **Supported**: the SCF of a collinear norm-conserving calculation, one or
        two spin channels, and since I119 each of an ultrasoft or PAW dataset, a
        spinor (``noncolin``), a spin spiral, DFT+U and a potential-only
        meta-GGA on its own, and an augmented dataset under a spinor or a spiral.
        Each was measured against its double state (``notes/incompat/I119.md``):
        at ``conv_thr = 1e-7`` the total energy within about 1e-7 of ``|E|``
        (a plateau of 1e-7 to 4.4e-6 Ry, the largest on the 40 Ry PAW O chain;
        TB09's total, which is not the value of anything, apart), a double run
        continued from it reaching the double state to 3e-11 Ry, and the gap
        falling with ``conv_thr`` as the SCF's own error does down to the
        precision's. A constrained moment, an applied field and a Berry-phase
        field are refused by name: the constrained H atom landed 1.2e-4 Ry off
        against 2.5e-5 for a double run at the same ``conv_thr``. A saw-tooth
        field (``tefield``, with or without ``dipfield``) is refused beside them,
        because it was never measured (audit 2026-11-20b #34). Three things had to
        change: ``H|psi>`` of a spinor and of DFT+U came back complex128, and
        the Davidson work array refused it, until the spinor's kinetic energy
        and potential and the Hubbard projectors (:meth:`band_wfcU`) were cast
        to the bands' precision; and ``becsum`` was summed in the bands'
        precision (a spiral on an ultrasoft dataset handed the mixer a float32
        one) until the projections were promoted to the weights' precision
        before the sums (:func:`~defuqumat.scf.density.becsum`). ``ns`` is
        accumulated against the float64 ``wfcU``, so in double.
        **Refused by name**: DFT+U or a meta-GGA together with another of these
        regimes, not measured; and every derivative of the energy -- forces,
        stress, the response stack, a spiral's ``dE/dq`` -- which
        :func:`~defuqumat.forces.energy.reject_single_band_side` refuses, since a
        gradient taken through a float32 ``H|psi>`` carries its round-off as a
        plausible force; and, for the same reason, everything built from
        fixed-density states (the invariants, the Berry-phase polarization, the
        Kubo conductivities, the orbital magnetization, through
        ``DFTSource._base``) and the anisotropy and torque legs, which build
        their own calculation at the default band precision.

        **The floor.** Davidson stops on the change in each eigenvalue between
        two steps, and in single precision that change is resolved no finer than
        about ``eps x ecutwfc``; with QE's 1e-13 kept, the calls stall at the
        budget and the SCF can report itself converged with the energy 5.5e-5 Ry
        wrong (eight-atom silicon at 12 Ry, the plan review of 2026-10-01). So
        ``ethr`` is floored at :data:`SINGLE_ETHR_FACTOR` ``x eps x ecutwfc``,
        and :func:`run_scf` refuses a ``conv_thr`` that floor cannot deliver.

        **On an accelerator a float32 matrix product may run on TF32**, a 10-bit
        mantissa, unless the precision is pinned; it is pinned to ``highest``
        here, for the process, which changes nothing for a float64 product.
        """
        system = self.system
        fields = []
        constraint = getattr(system, "constrained_magnetization", "none")
        if constraint != "none":
            fields.append(f"constrained_magnetization = {constraint!r}")
        if getattr(self, "magnetic_field", None) is not None:
            fields.append("an applied magnetic field")
        if getattr(self, "berry_field", None) is not None:
            fields.append("a Berry-phase electric field (lelfield)")
        if getattr(self, "sawtooth", None) is not None:
            # Not measured at all (audit 2026-11-20b #34): I119 has no number for
            # it, and it sat unrefused beside the fields that were measured.
            fields.append("a saw-tooth electric field (tefield)")
        if fields:
            # Measured on h-atom-noncolin.in at angle1 = 60 (the I119 review):
            # 'atomic' at lambda = 0.5 lands 1.2e-4 Ry off against 2.5e-5 for a
            # double run at the same conv_thr, 'total' 1.2e-5 against 1.2e-6.
            raise NotImplementedError(
                f"band_precision = {self.band_precision.name!r} is not checked "
                f"with {', '.join(fields)}: a constraint or a field measured "
                "an order of magnitude further from its double state than the "
                "SCF's own error, and the saw-tooth was not measured. Run it "
                "with band_precision='double'"
            )
        regimes = []
        if any(getattr(p, "is_ultrasoft", False) for p in self.pseudos):
            regimes.append("an ultrasoft or PAW dataset")
        if self.spiral:
            regimes.append("a spin spiral")
        elif self.noncolin:
            regimes.append("a spinor (noncolin) calculation")
        unmeasured = []
        if self.hubbard is not None:
            unmeasured.append("DFT+U")
        if self.functional.is_meta:
            unmeasured.append(f"the meta-GGA {self.functional.name}")
        from defuqumat.xc.functional import refuse_local_meta

        refuse_local_meta(self.functional, f"band_precision = {self.band_precision.name!r}")
        if unmeasured and len(regimes) + len(unmeasured) > 1:
            raise NotImplementedError(
                f"band_precision = {self.band_precision.name!r} is checked on "
                f"{' and '.join(unmeasured)} only on a collinear norm-conserving "
                f"calculation; this one combines {', '.join(unmeasured + regimes)}, "
                "which is not checked in single precision. "
                "Run it with band_precision='double'"
            )
        self.ethr_floor = max(
            ETHR_MIN, self.SINGLE_ETHR_FACTOR * self.band_precision.eps * float(system.ecutwfc))
        self.conv_thr_floor = self.SINGLE_CONV_THR_FLOOR
        from defuqumat import batching

        if batching._backend() != "cpu":
            jax.config.update("jax_default_matmul_precision", "highest")

    def _require_meta_supported(self, system) -> None:
        """What a potential-only meta-GGA cannot be combined with, refused by name.

        Each of these is refused because the *implementation* is missing, not
        because the physics is:

        * **Ultrasoft**, but not PAW. ``tau`` on the grid is the smooth
          states' and needs a one-centre correction inside the spheres; a PAW
          dataset carries the partial waves that supply it (``PLAN.md`` P32)
          and a plain ultrasoft one does not.
        Noncollinear magnetism and spin-orbit coupling **are** supported
        (``PLAN.md`` P31), which is where this implementation goes beyond
        ``pw.x``: ``setup.f90`` raises "Non-collinear Meta-GGA not implemented"
        and stops. Here ``tau`` is carried as the 2x2 matrix it is and resolved
        onto the density's local spin axis
        (:func:`~defuqumat.scf.potential._noncollinear_meta_exchange`).
        * **Spin spirals under ``noncollinear_gga = 'grad_m'``, or on a PAW
          dataset.** A norm-conserving spiral under ``'kubler'`` runs: each
          component is differentiated with its own ``k +- q/2 + G``
          (:func:`~defuqumat.scf.density.spinor_band_kinetic_density`), which
          gives a ``tau`` in the frame that turns with ``q``, resolved onto the
          local axis as the density is. ``'grad_m'`` takes the laboratory
          gradient of the transverse pair, ``i (G - q)``, which its meta-GGA
          branch does not carry, and PAW's one-centre ``tau`` on a spiral has
          no check.
        """
        if any(p.is_ultrasoft and not p.is_paw for p in self.pseudos):
            # **Ultrasoft, but not PAW.** The distinction is the partial waves:
            # a PAW dataset carries the all-electron and pseudo pairs that let
            # ``tau`` be reconstructed inside the sphere (``PLAN.md`` P32), and
            # a plain ultrasoft one carries only the augmentation charge, which
            # is a correction to the *density* with no kinetic counterpart
            # anywhere -- not here and not in QE. Running it would pair a full
            # density with a smooth tau, and their ratio is what the whole
            # Becke-Roussel fit is built on.
            raise NotImplementedError(
                f"{self.functional.name} is a meta-GGA and needs the kinetic "
                "energy density tau inside the augmentation spheres; an "
                "ultrasoft dataset has no partial waves to reconstruct it from, "
                "where a PAW one does. Use a PAW or norm-conserving dataset -- "
                "pw.x refuses both (setup.f90: 'Meta-GGA not implemented with "
                "USPP/PAW')"
            )
        if getattr(system, "spiral_q", None) is not None and (
                getattr(system, "noncollinear_gga", None) != "kubler"
                or any(p.is_paw for p in self.pseudos)):
            raise NotImplementedError(
                f"{self.functional.name} with a spin spiral is implemented for a "
                "norm-conserving dataset under noncollinear_gga = 'kubler' only: "
                "the default 'grad_m' takes the laboratory gradient of the "
                "transverse pair, i (G - q), which its meta-GGA branch does not "
                "carry, and PAW's one-centre tau on a spiral has no check. Set "
                "noncollinear_gga = 'kubler'"
            )
        if getattr(system, "hubbard", None) and (
                bool(getattr(system, "noncolin", False)) or self.functional.is_local_meta):
            # A potential-only meta-GGA with a Hubbard U runs collinear (I124,
            # PLAN.md P186): the Hubbard operator does not touch ``tau``, and the
            # mixing loop and the residual solver land on one state at
            # ``nspin = 1`` and ``2``, norm-conserving and PAW. A spinor run has
            # no number: on the magnetic fcc H cell with ``tb09`` and U = 2 eV the
            # mixing loop did not converge in 100 steps, and the residual solver
            # has no spinor Hubbard form. The local mBJ with a U has no run at all.
            raise NotImplementedError(
                f"{self.functional.name} with a Hubbard U is implemented for a "
                "collinear run (nspin = 1 or 2) and the Tran-Blaha or "
                "Becke-Johnson potential only: a spinor run and the local mBJ "
                "with a U have not been checked"
            )
        if self.functional.is_local_meta:
            # Measured at nspin = 1 and on the unpolarized nspin = 2 identity
            # only (P182). A spinor run reaches c(r) through the local-frame
            # rotation or the parity form, a spiral and nosource through their
            # own branches; none of them has a number with c a field.
            unmeasured = [
                name for name, present in (
                    ("a spinor (noncolin) calculation", bool(getattr(system, "noncolin", False))),
                    ("a spin spiral", getattr(system, "spiral_q", None) is not None),
                    ("nosource", bool(getattr(system, "nosource", False))),
                ) if present
            ]
            if unmeasured:
                raise NotImplementedError(
                    f"the local mBJ (input_dft = 'lmbj') with {unmeasured[0]} is not "
                    "implemented: it is measured at nspin = 1 and on the "
                    "unpolarized nspin = 2 identity only, and the spinor, spiral "
                    "and nosource branches have no number with c a field. "
                    "input_dft = 'tb09' runs there"
                )
        if self.functional.is_local_meta and any(p.is_paw for p in self.pseudos):
            # The one-centre terms take one Tran-Blaha c (``Potential.meta_c``),
            # and under the local form that slot holds the cell mean, so a PAW
            # run would put the mean on every sphere without an error. The value
            # of c(r) at each atom (the field is smooth over a sphere at the
            # paper's sigma) is the missing piece.
            raise NotImplementedError(
                "the local mBJ (input_dft = 'lmbj') with a PAW dataset is not "
                "implemented: the PAW one-centre terms take one c, and the "
                "local form's c is a field whose value at each atom they would "
                "need. Use a norm-conserving dataset"
            )

    def _setup_hubbard(self, use_symmetry: bool) -> None:
        """Everything a DFT+U run needs beyond the manifold list.

        The projectors themselves, the static index arrays that move an
        occupation matrix between its padded per-atom form and the block matrix
        the Hamiltonian contracts with, the group average, and the parameter
        coefficients. All of it is fixed for the geometry, so it is built here
        and rebuilt only where the geometry or the k-list changes
        (:meth:`at_positions`, :meth:`at_kpoints`).
        """
        if self.hubbard is None:
            self.wfcU = None
            self.hubbard_coefficients = None
            self.hubbard_symmetry = None
            self._hubbard_columns = self._hubbard_mask = None
            self._hubbard_blocks = None
            return

        setup = self.hubbard
        self.require_spin_diagonal_overlap("DFT+U")
        if (
            not self.noncolin
            and use_symmetry
            and np.any(np.asarray(self.symmetries.t_rev_array()) != 0)
        ):
            # A collinear group never carries ``t_rev``: the operations that
            # need the spin flip are kept, under ``use_spinflip``, in
            # ``Symmetries.spin_flipped``, and ``NsSymmetry`` swaps the two
            # channels on them (``new_ns``'s ``is2 = 3 - is``). A ``t_rev`` here
            # would be a noncollinear time reversal handed to a collinear
            # ``ns``, whose antiunitary half (``_time_reverse``) has nothing to
            # act on, so it is an internal inconsistency rather than a regime.
            #
            # **The spinor branch is not refused, because it does not need a
            # flip.** A spinor ``ns`` keeps both spin indices, so time reversal
            # acts on the object itself rather than by permuting two channels:
            # ``spin_rotations`` carries the ``i sigma_y D*`` twist and
            # ``NsSymmetry._time_reverse`` the transpose that goes with it, both
            # of which are QE's own (``comp_dspinldau``, and ``new_ns_nc``
            # reading ``nr(m4, m3, is4, is3, nb)``). It is exercised rather than
            # assumed: ``si-ldau-noncol.in`` has a magnetic group of 16 with
            # **eight** ``t_rev = 1`` operations, and it is the cell the
            # wedge-against-closed-grid check runs on.
            raise ValueError(
                "a collinear DFT+U run was handed a symmetry group carrying "
                "noncollinear time-reversed operations (t_rev); a collinear "
                "group marks the operations that swap the spins in "
                "Symmetries.spin_flipped (use_spinflip) instead"
            )

        self.hubbard_coefficients = coefficients_from_setup(setup)
        self._hubbard_columns = jnp.asarray(setup.column_map())
        self._hubbard_mask = jnp.asarray(setup.slot_mask())
        spin_index, slot_index, row, column = setup.block_indices()
        block_row, block_column = setup.padded_indices()
        self._hubbard_blocks = (
            jnp.asarray(spin_index), jnp.asarray(slot_index),
            jnp.asarray(row), jnp.asarray(column),
            jnp.asarray(block_row), jnp.asarray(block_column), setup.nwfcU,
        )
        # A nonmagnetic spinor ``ns`` summed on a k-set reduced with time
        # reversal is averaged with its Kramers partner as well (audit
        # 2026-11-20 #14, a departure from ``new_ns_nc``; see
        # :class:`~defuqumat.hubbard.occupations.NsSymmetry`). Not for a
        # magnetic run, ``noinv``, or a fixed tensor moment, which may ask for
        # a time-reversal-odd moment on purpose. The k-set is reduced when the
        # automatic grid says so, and an explicit list is read as reduced
        # unless it is a whole grid, since ``irreducible_BZ`` takes it with
        # time reversal on (audit 2026-11-20b #10). On a whole grid the
        # partner changes ``ns`` only at round-off, so a wrong "reduced" costs
        # nothing.
        kset = self.system.kpoints
        halved = is_reduced(kset) or (
            kset.grid is None and not covers_a_whole_grid(kset, self.system.cell))
        kramers = bool(
            setup.noncolin
            and not self.system.domag
            and not self.system.noinv
            and setup.constraints is None
            and not np.any(np.asarray(self.symmetries.t_rev_array()) != 0)
            and halved
        )
        self.hubbard_symmetry = (
            build_ns_symmetry(
                setup, self.system.cell, self.system.structure,
                self.symmetries if use_symmetry else None, kramers=kramers,
            ) if use_symmetry or kramers else None
        )
        # A collinear constraint on ``ns`` is evaluated on the averaged matrix,
        # so the group must keep its target directions (modulo 2 pi, not only
        # its penalty): otherwise the average takes a held state to tau = 0,
        # which pays no penalty (``notes/spin-orbital/stage2/DESIGN.md`` point
        # 3). Here, so it fires for every way a Calculation is built.
        require_kept_targets(setup.constraints, self.hubbard_symmetry)
        self.wfcU = self._build_hubbard_projectors()

    def require_spin_diagonal_overlap(self, what: str) -> None:
        """Refuse ``what`` on an augmented spiral whose ``S`` couples the two spins.

        An augmented spiral's atomic orbitals (DFT+U's ``wfcU``, the projected
        density of states) are spliced from two rows of the doubled list
        (:meth:`_build_hubbard_projectors`,
        :func:`~defuqumat.projwfc.projections.atomic_orbitals`), and the splice
        is exact only while ``S`` is diagonal in the spinor index: then the up
        half of row ``ik`` has been orthogonalised with ``S`` at ``k + q/2``
        alone and the down half of row ``nk + ik`` with ``S`` at ``k - q/2``
        alone. A spin off-diagonal ``qq_so`` would pair the two halves through
        one sphere, which no spiral state does. A fully relativistic ultrasoft
        spiral at ``soc_scale = 0`` reaches this check and passes it: the spin
        off-diagonal block of its ``qq_so`` is exactly 0 there
        (``O.rel-pbe-n-rrkjus_psl``, as P184 found on Co and Ni), so its PDOS
        runs (P203, V6). The refusal fires on a ``qq_so`` whose spin
        off-diagonal block is not zero, which the reader does not produce on a
        spiral today (it refuses the coupling switched on); a test sets one by
        hand. Silent on every calculation that is not an augmented spiral.
        """
        if not self.spiral or self.qq_so is None:
            return
        qq = np.asarray(self.qq_so)
        if np.abs(qq[0, 1]).max(initial=0.0) or np.abs(qq[1, 0]).max(initial=0.0):
            raise NotImplementedError(
                f"{what} on an ultrasoft or PAW spin spiral needs an overlap "
                "S diagonal in spin (no spin-orbit coupling in qq_so): the "
                "projector of each spinor component is built with S on its "
                "own sphere"
            )

    def _overlap(self, psi: jnp.ndarray, ik: int) -> jnp.ndarray:
        """``S|psi>`` without a Hamiltonian to hang it on (``s_psi``).

        The Hubbard projectors are built before any potential exists, so they
        cannot go through :meth:`Hamiltonian.apply_s`; this is the same operator
        written against the projectors alone.
        """
        if self.projectors.qq is None:
            return psi
        vkb = self.projectors.at_k(ik)  # one k-point's, built when lazy
        becp = jnp.einsum("gk,...g->...k", vkb.conj(), psi)
        qq = self.projectors.qq.astype(vkb.dtype)
        return psi + jnp.einsum("gk,...k->...g", vkb, becp @ qq.T)

    def _spinor_overlap(self, psi: jnp.ndarray, ik: int) -> jnp.ndarray:
        """:meth:`_overlap` for a two-component spinor (``s_psi`` with ``qq_so``).

        ``psi`` is ``(..., 2 npwx)``, the layout ``SpinorHamiltonian`` uses.
        The augmentation matrix is ``qq_so`` rather than ``qq``: a
        fully-relativistic dataset's overlap has **off-diagonal spin blocks**
        (``transform_qq_so``), so contracting each component against the scalar
        ``qq`` separately is not the same operator -- it is the ``j``-averaged
        one, and it silently drops exactly the term that distinguishes the two
        ``j`` channels.

        Written here for the same reason :meth:`_overlap` is: a projection has
        no Hamiltonian to hang the operator on, and building one only to reach
        :meth:`~defuqumat.hamiltonian.noncollinear.SpinorHamiltonian.apply_s`
        would need a potential this does not have.
        """
        if self.qq_so is None:
            return psi
        return spinor_s_psi(psi, self.projectors.at_k(ik),  # built when lazy
                            self.basis.planewaves.mask[ik], self.qq_so)

    def _build_hubbard_projectors(self, kcart=None) -> jnp.ndarray:
        """``wfcU`` at every k-point of this calculation.

        ``kcart`` is for :meth:`at_strain` and :meth:`at_kcart`: the atomic
        orbitals are built at ``k + G``, and under a strain the k-points move
        with the reciprocal cell while ``KPoints.coords`` -- being in units of a
        *static* ``alat`` -- do not, while ``at_kcart`` moves them directly.
        Every caller of ``at_kcart`` either takes a ``jvp`` through it (the
        velocity operator, ``realtime/dense.py``) or passes concrete k-points
        (``workflows/nscf.py``), so no reverse-mode gradient reaches ``wfcU``
        that way today.
        """
        projectors = build_hubbard_projectors(
            self.hubbard, self.pseudos, self.system.structure, self.system.cell,
            self.basis.smooth, self.basis.planewaves, self.basis_kpoints,
            self._spinor_overlap if self.noncolin else self._overlap, kcart,
        )
        if not self.spiral:
            return projectors
        # **A spin spiral's spinor projector takes its two halves from two
        # rows.** Built on the doubled list, row ``ik`` is the orbital set at
        # ``k + q/2`` and row ``nk + ik`` the one at ``k - q/2``, each a whole
        # spinor set in the ``'updown'`` basis -- every column pure up or pure
        # down. The up component of a spiral state lives on the first sphere and
        # the down on the second, so the projector it meets is the up half of
        # row ``ik`` laid beside the down half of row ``nk + ik``. A pure-up
        # column has nothing in its down half and the reverse, so nothing is
        # lost in the splice, and the Löwdin orthogonalisation of each row is
        # block diagonal in spin, so each half is orthogonalised in its own
        # sphere. That holds for an ultrasoft or PAW dataset too, because ``S``
        # is diagonal in the spinor index on a spiral (``_setup_hubbard``
        # checks it): the up half of row ``ik`` is ``S phi`` with the
        # projectors at ``k + q/2`` and the down half of row ``nk + ik`` with
        # those at ``k - q/2``, which is the ``S`` each component of a spiral
        # state meets in the Hamiltonian. The site matrix ``ns``
        # it measures is the laboratory one of the atoms in the home cell,
        # which the rotationally invariant energy needs no frame for.
        nk = self.system.kpoints.nk
        npwx = self.basis.planewaves.npwx
        return jnp.concatenate(
            [projectors[:nk, :npwx], projectors[nk:, npwx:]], axis=1)

    @property
    def is_hubbard(self) -> bool:
        """Whether any species carries a Hubbard U."""
        return self.hubbard is not None

    def occupation_matrix(self, wavefunctions, weights, *, rows=None,
                          symmetrize: bool = True) -> jnp.ndarray:
        """``new_ns``: the symmetrised occupation matrix of the current states.

        ``rows`` and ``symmetrize = False`` are :meth:`becsum`'s: one chunk's
        raw sum, to be added to the others and symmetrised once
        (:meth:`finish_occupation_matrix`).
        """
        wfcU = self.wfcU if rows is None else self.wfcU[
            rows if isinstance(rows, jax.Array) else np.asarray(rows)]
        ns = occupation_matrix(
            wfcU, wavefunctions, weights,
            self._hubbard_columns, self._hubbard_mask, self.k_batch,
        )
        if symmetrize:
            ns = self.finish_occupation_matrix(ns)
        return ns

    def finish_occupation_matrix(self, ns) -> jnp.ndarray:
        if self.hubbard_symmetry is not None:
            ns = self.hubbard_symmetry.apply(ns)
        return ns

    def band_wfcU(self) -> jnp.ndarray:
        """The Hubbard projectors in the bands' precision, for ``V_U|psi>``.

        ``wfcU`` is built and kept in the cell's precision, which is what the
        occupation matrix is accumulated in (a float32 ``psi`` against a float64
        ``wfcU`` promotes, so ``ns`` stays a grid-side quantity); the term the
        Hamiltonian applies takes them cast, as ``vkb`` is, or a float32
        ``H|psi>`` would come back complex128.
        """
        dtype = jnp.dtype(self.projector_core.complex_dtype or self.wfcU.dtype)
        return self.wfcU if self.wfcU.dtype == dtype else self.wfcU.astype(dtype)

    def hubbard_terms(self, ns: jnp.ndarray) -> tuple:
        """``(eth, v_ns, one HubbardTerm per spin channel)`` for an occupation matrix.

        The energy is QE's ``eth``, added to the total energy; ``v_ns`` is its
        derivative, which ``deband`` pairs with the *output* occupation matrix
        exactly as it pairs ``v_scf`` with the output density.
        """
        energy = hubbard_energy(ns, self.hubbard_coefficients)
        v_ns = hubbard_potential(ns, self.hubbard_coefficients)
        blocks = block_potential(v_ns, self._hubbard_blocks)
        # A spinor has **one** Hamiltonian on a space twice as large, so its
        # four spin blocks are four quadrants of one operator rather than four
        # operators (`CLAUDE.md`: ``nspin``, ``npol`` and ``nspin_mag`` are
        # three different numbers).
        channels = 1 if self.noncolin else ns.shape[0]
        return energy, v_ns, tuple(
            HubbardTerm(wfcU=self.band_wfcU(), vns=blocks[spin]) for spin in range(channels)
        )

    def starting_ns(self) -> jnp.ndarray:
        """``init_ns``: the occupation matrix the first potential is built from.

        Diagonal, filled by Hund's rule from the reference occupation. **Not**
        adjusted by ``starting_ns_eigenvalue`` -- ``ns_adj`` runs at the end of
        the *first* iteration, on the matrix measured from the first
        diagonalisation, not on this one (``electrons.f90``, after ``sum_band``).
        Applying it here instead would steer the first Hamiltonian rather than
        the second and give a different self-consistent solution.
        """
        if self.noncolin:
            ns = initial_ns_noncollinear(
                self.hubbard, self.starting_magnetization,
                self.system.angle1, self.system.angle2,
                per_atom=(
                    np.asarray(self.system.local_moments, dtype=float)
                    if self.system.starting_moments else None
                ),
            )
            turn = self._spiral_site_turn()
            if turn is not None:
                from defuqumat.scf.spiral_transport import transport_ns

                ns = transport_ns(ns, self.hubbard.atoms, turn)
            return ns
        return initial_ns(
            self.hubbard, self.nspin, self.starting_magnetization,
            per_atom=(
                self.local_seed_weights[:, 2]
                if self.system.starting_moments else None
            ),
        )

    def adjust_ns(self, ns: jnp.ndarray) -> jnp.ndarray:
        """``ns_adj``: impose ``starting_ns_eigenvalue`` on a measured ``ns``."""
        return adjust_ns(ns, self.hubbard)

    def ns_accuracy(self, residual: jnp.ndarray) -> jnp.ndarray:
        """``ns_ddot``: the occupation matrix's share of ``dr2``."""
        return ns_ddot(residual, self.hubbard_coefficients)

    def _build_magnetic_field(self) -> MagneticField | None:
        """``add_bfield``'s inputs, resolved once (``input.f90``'s ``i_cons``)."""
        system = self.system
        constraint = system.constrained_magnetization
        uniform = np.asarray(system.b_field, dtype=float)
        atomic = (
            np.asarray(system.atomic_b_field, dtype=float)
            if system.atomic_b_field else None
        )
        if not system.has_applied_field:
            return None
        if self.nspin == 1:
            raise ValueError(
                "a magnetic field needs nspin = 2 or noncolin = .true.: there is "
                "no magnetization for it to act on"
            )
        if self.noncolin and self.nspin_mag != 4:
            # Unreachable while ``is_magnetic`` counts every applied field, which
            # it has since 2026-09-23: a uniform ``B_field`` or a
            # ``LOCAL_MAGNETIC_FIELDS`` card makes the run magnetic by itself,
            # so a field always finds four channels. Kept as the guard for the
            # two rules drifting apart, because what it guards against is
            # silent: a one-channel density and a one-channel potential, with
            # nowhere to put a field that is three components wide. ``pw.x``
            # sets ``domag`` from ``starting_magnetization`` alone
            # (``setup.f90:219``) and fails worse -- it allocates ``rho%of_r``
            # with ``nspin = 4`` whatever ``domag`` says (``scf_mod.f90:140``),
            # so ``add_bfield`` writes the field into channels 2:4, and
            # ``vloc_psi_nc`` applies them only ``IF (domag)``
            # (``vloc_psi_acc.f90:331``), so the field never reaches a
            # wavefunction. Such a run converges, reports success, and is the
            # field-free calculation.
            raise ValueError(
                "a magnetic field in a noncollinear run needs a magnetization to "
                "act on, and this run has none: every starting_magnetization is "
                "zero, so nspin_mag = 1 and the density has no magnetization "
                "channels (setup.f90's domag). Set starting_magnetization for at "
                "least one species -- any nonzero value will do, the field is "
                "what decides where the moment ends up. Note that pw.x accepts "
                "this input and silently ignores the field (vloc_psi_nc applies "
                "the magnetization channels only if domag), so its answer for it "
                "is the field-free one"
            )
        # A collinear run has one magnetization component and a noncollinear one
        # has three, and every array here follows that -- ``npol = nspin - 1`` in
        # ``add_bfield``.
        components = 3 if self.nspin_mag == 4 else 1
        if components == 1:
            uniform = uniform[2:3]
            if atomic is not None:
                atomic = atomic[:, 2:3]

        # The atom-resolved schemes need the integration spheres; the total ones
        # do not, and building them costs a pass over the dense grid per atom.
        needs_regions = atomic is not None or constraint in ATOM_RESOLVED
        regions = (
            build_local_regions(
                system.cell, system.structure, self.basis.dense.grid,
                radii=system.integration_radii or None,
                scheme=system.local_weights,
            )
            if needs_regions else None
        )
        targets = constraint_targets(
            constraint,
            system.structure.types,
            system.starting_magnetization,
            system.angle1,
            system.angle2,
            system.fixed_magnetization,
            system.structure.ntyp,
            self.nspin_mag == 4,
            per_atom=system.starting_moments,
        )
        if constraint in FEEDBACK_ATOMIC and atomic is None:
            # The per-atom feedback schemes *are* a per-atom field, driven from
            # zero. Without this the field has nothing to write into and the
            # constraint is silently inert -- which is the failure mode this
            # package has already met twice (``ATOM_RESOLVED``'s own comment,
            # and the spinor ``ns`` cast). A ``LOCAL_MAGNETIC_FIELDS`` card
            # would occupy the same slot and is refused at input, so reaching
            # here with ``atomic`` already set is not possible.
            atomic = np.zeros((system.structure.nat, components))
        return MagneticField(
            regions=regions,
            uniform=jnp.asarray(uniform),
            atomic=None if atomic is None else jnp.asarray(atomic),
            targets=jnp.asarray(targets) if len(targets) else None,
            penalty=float(system.constraint_lambda),
            constraint=constraint,
            reducebf=float(system.reducebf),
            fsm_update=system.fsm_update,
        )

    def local_regions(self):
        """``make_pointlists``' spheres, for any quantity resolved by atom.

        The field builds these when a per-atom field or an ``atomic``
        constraint needs them; this is the same object for everything else that
        wants a site-resolved number, so a constrained run builds one set and a
        plain magnetic run builds one on first use.

        The cost is stated in :class:`~defuqumat.scf.locals.LocalRegions`: the
        packed layout is ``ngrid`` and does not grow with the number of atoms,
        which is what lets the per-site moment be reported every iteration
        rather than only on small cells.
        """
        field = self.magnetic_field
        if field is not None and field.regions is not None:
            return field.regions
        if self._reporting_regions is None:
            self._reporting_regions = build_local_regions(
                self.system.cell, self.system.structure, self.basis.dense.grid,
                radii=self.system.integration_radii or None,
                scheme=self.system.local_weights,
            )
        return self._reporting_regions

    def site_moments(self, rho_r):
        """``(charge, moment)`` per atom -- ``report_mag``'s printed block.

        ``charge`` is ``(nat,)`` in electrons and ``moment`` is ``(nat, 1)`` for
        a collinear run and ``(nat, 3)`` for a noncollinear one, in Bohr
        magnetons. **This is the only quantity a run reports that can tell a
        compensated magnet from the nonmagnetic state it may have collapsed
        to**: the cell total is zero for both.
        """
        return get_locals(rho_r, self.local_regions(), self.system.cell)

    def _moved_magnetic_field(self, system):
        """The field's integration spheres, rebuilt for a geometry that moved.

        ``make_pointlists`` assigns every dense-grid point to the atom whose
        sphere it falls in, so the spheres are a function of the positions and
        of the cell -- and ``at_positions``/``at_strain`` move both. Only the
        ``regions`` depend on the geometry; the uniform field, the per-atom
        fields and the constraint targets do not.

        **Frozen while differentiating, rebuilt when the atoms actually move.**
        ``build_local_regions`` is host-side NumPy and cannot run on a traced
        geometry -- and it does not need to: the assignment is piecewise
        constant in the positions, since a grid point changes owner discretely,
        so its derivative vanishes away from the crossings and freezing it is
        exact between them. That is the trade the spiral's plane-wave sphere
        makes (P21), for the same reason. What is *not* allowed is carrying a
        stale assignment across a concrete move, which is what a relaxation
        under ``constrained_magnetization = 'atomic'`` did: the penalty was
        integrated over spheres centred where the atoms started.
        """
        field = self.magnetic_field
        if field is None or field.regions is None:
            return field
        if _is_traced(system.structure.positions) or _is_traced(system.cell.at):
            return field
        return eqx.tree_at(
            lambda f: f.regions,
            field,
            build_local_regions(
                system.cell, system.structure, self.basis.dense.grid,
                radii=system.integration_radii or None,
                scheme=system.local_weights,
            ),
        )

    def _per_atom(self, per_species) -> jnp.ndarray:
        """A per-species ``(nh, nh)`` quantity, as the ``(nkb, nkb)`` block matrix."""
        blocks = tuple(
            jnp.broadcast_to(block, (len(atoms),) + block.shape)
            for block, atoms in zip(per_species, self.augmentation.species_atoms)
        )
        return self.augmentation.block_matrix(blocks)

    def _species_channels(self) -> tuple:
        """For each species, the projector columns of each of its atoms.

        ``None`` for a norm-conserving species: it has projectors, but no
        augmentation charge, so no ``becsum`` is needed from it.
        """
        offsets = self.augmentation.channel_offsets
        channels = []
        for t, atoms in enumerate(self.augmentation.species_atoms):
            nh = self.pseudos[t].nh
            if not self.pseudos[t].is_ultrasoft or nh == 0 or not atoms:
                channels.append(None)
                continue
            channels.append(
                jnp.asarray([[offsets[a] + i for i in range(nh)] for a in atoms])
            )
        return tuple(channels)

    def at_positions(self, positions: jnp.ndarray) -> "Calculation":
        """The same calculation with the atoms somewhere else.

        Everything that does not depend on where the atoms are is shared with
        ``self`` rather than rebuilt: the plane-wave basis and both FFT grids,
        the radial tables of every species, the symmetry group, the PAW and
        spin-orbit coefficients. What is rebuilt is exactly what the structure
        factor multiplies -- the local potential, the core charge, the
        projectors, the augmentation charge's phases -- plus the Ewald sum.

        The method is **traceable**: given traced ``positions`` it returns a
        calculation whose position-dependent arrays are traced, which is what
        makes the force ``grad`` of an energy evaluated through it
        (:mod:`defuqumat.forces`). It is also what a relaxation step uses to move
        the atoms.

        **Two things are deliberately not recomputed**, both following
        ``setup.f90``, which runs once whatever the ion dynamics does:

        * the **FFT grid**. Its dimensions must be a multiple of the
          denominators of the crystal's fractional translations, so a geometry
          that breaks a symmetry would be given a *different grid* -- and the
          exchange-correlation energy is evaluated pointwise on it, so the
          energy would jump by ~1e-6 Ry in the middle of a relaxation for a
          reason that has nothing to do with the physics.
        * the **symmetry group**. QE finds it once and afterwards only *checks*
          it (``checkallsym``); re-searching it here would symmetrise a
          distorted structure with operations it no longer has, or -- worse --
          quietly stop symmetrising and change the answer between two steps of
          the same relaxation. :func:`defuqumat.system.symmetry.check_symmetry`
          is the check to run instead.
        """
        moved = copy.copy(self)
        # The spiral gradient's compiled kernel closes over *this* calculation --
        # its local potential, its Ewald sum, its projector positions -- so it
        # cannot follow the atoms, and would otherwise be evaluated in silence at
        # the geometry it was built at. The autodiff force's and stress's, and
        # since 2026-10-09 the analytic force's, take the geometry as
        # arguments and are keyed on what they still close over
        # (:class:`~defuqumat.forces.energy.GeometryKey`), so they follow the move.
        moved.__dict__.pop("_spiral_gradient", None)
        moved.__dict__.pop("_spiral_gradient_chunk", None)
        moved.system = eqx.tree_at(
            lambda sys: sys.structure.positions, self.system, positions
        )
        dense = self.basis.dense
        cell = self.system.cell
        structure = moved.system.structure

        qq = None if self.projectors.qq is None else self.projectors.qq
        moved.projectors = self.projector_core.at_positions(
            positions, qq=qq, lazy=self.projector_storage == "rebuild",
            rows=self.projector_rows,
        )
        if self.augmentation is not None:
            moved.augmentation = self.augmentation.at_positions(
                positions, dense.cartesian(cell)
            )
        if self.cross_augmentation is not None:
            # The displaced table moves with the atoms exactly as the resident
            # one does: ``Q_ij(G - q)`` is a property of the species and only
            # the structure factor ``e^{-i (G - q).tau_a}`` follows the move.
            # It is handed the *unshifted* G set it was built on -- the
            # laboratory sphere :attr:`spiral_dense`, never the resident one,
            # whose phases would belong to other G-vectors -- and reapplies its
            # own displacement.
            moved.cross_augmentation = self.cross_augmentation.at_positions(
                positions, self.spiral_dense.cartesian(cell)
            )

        vloc_g = combine_species(self.vloc_species, structure, cell, dense)
        moved.vltot = jnp.real(g_to_r(vloc_g, dense.fft_index, dense.grid))
        if self.rho_core_species is None:
            moved.rho_core_g = moved.rho_core = None
        else:
            moved.rho_core_g = combine_species(
                self.rho_core_species, structure, cell, dense
            )
            moved.rho_core = jnp.real(
                g_to_r(moved.rho_core_g, dense.fft_index, dense.grid)
            )

        moved.ewald = self.ewald_sum.energy(cell, positions, dense)
        # The dispersion sum's neighbour list is a property of the cell, so a
        # displacement only moves where it is evaluated.
        if self.dispersion_sum is not None:
            moved.dispersion = self.dispersion_sum.energy(positions)
        # The Hubbard projectors are atomic orbitals centred on the atoms, so
        # they move with them -- and the fact that they do is the whole of the
        # Hubbard force (``force_hub``), which falls out of differentiating the
        # energy through this call rather than from a transcribed expression.
        if self.hubbard is not None:
            moved.wfcU = moved._build_hubbard_projectors()
        moved.magnetic_field = moved._moved_magnetic_field(moved.system)
        # The spheres are centred on the atoms, so a move invalidates them --
        # the ``test_geometry_invalidation`` defect, on the reporting copy.
        moved._reporting_regions = None
        return moved

    def at_cell(self, at: jnp.ndarray) -> "Calculation":
        """The same calculation in a different cell, host-side lists rebuilt.

        :meth:`at_strain`'s counterpart for a cell that has *moved* rather than
        been differentiated, and the pair is exactly :meth:`at_spiral_q`'s:
        **frozen while differentiating, rebuilt to move**. A stress is a
        derivative at one geometry, so freezing the Ewald and dispersion
        neighbour lists there is right -- no image is gained or lost, and the
        ``rmax``/``rcut`` boundary sits where the terms are 1e-8 and 1e-12 Ry.
        A variable-cell *step* is not a derivative: the cell can shrink by
        several per cent, and an image that was outside the enumeration radius
        at the starting cell is then inside ``rmax`` and simply missing. The
        error is an ``erfc`` tail rather than a shape mismatch, so it converges
        and reports success -- ``erfc(3.6) = 3.6e-7`` against a 1e-9 Ry
        comparison. ``rgen`` and ``ewald`` run afresh on every ionic step in
        QE for this reason, and so do they here.

        What stays frozen is what makes the run one run: the FFT grid, the
        G-sphere's Miller indices, the symmetry group and the k-points in
        crystal coordinates -- ``scale_h.f90`` exactly, which re-expresses the
        *same* G-vectors against the new reciprocal cell and changes nothing
        else. That is what lets a whole variable-cell relaxation be a single
        setup, with the basis rebuilt once at the end
        (:mod:`defuqumat.workflows.vc_relax`).

        **The augmentation charge and the projector core are built the
        constructor's way, not the strain derivative's.** :meth:`at_strain`
        chooses both for a tape: in memory mode the augmentation charge is the
        exact scanned table, which evaluates the radial transforms of ``Q_ij``
        inside every chunk of ``charge()`` and ``integrals()``, twice an SCF
        iteration, and the core is built whole. A moved cell runs SCF
        iterations rather than one derivative, so here the table is stored, or
        knot-tabulated above :data:`~defuqumat.pseudo.augmentation.AUG_MAX_BYTES`,
        and the core is built in k-chunks in memory mode, as the constructor
        builds both (`OPEN.md` Part XXIII item 15). The trade is one stored
        real ``(nh, nh, ngm)`` table for the moved calculation. The stress, a
        derivative, still calls :meth:`at_strain` inside its trace and keeps the
        scanned route.
        """
        refuse_cutoff_2d(
            self, "a moved cell (variable-cell relaxation)",
            "the cutoff's lz is fixed from the starting cell, and a cell that moves "
            "has not been measured against pw.x")
        at = jnp.asarray(at)
        current = self.system.cell.at
        # ``at_strain`` deforms by ``a_i -> D a_i``, i.e. ``at -> at @ D.T``.
        deformation = jnp.asarray(at).T @ jnp.linalg.inv(jnp.asarray(current)).T
        moved = self.at_strain(deformation - jnp.eye(3, dtype=deformation.dtype),
                               _moving=True)

        cell, structure = moved.system.cell, moved.system.structure
        dense = moved.basis.dense
        # Both lists are padded to at least the length this calculation's own
        # had, so that a step whose count of images fell does not hand the
        # compiled force and stress a new shape (:func:`_padded_translations`).
        moved.ewald_sum = _padded_translations(
            build_ewald(cell, structure, dense, moved.charges),
            self.ewald_sum.translations.shape[0], cell, structure,
        )
        moved.ewald = float(
            moved.ewald_sum.energy(cell, structure.positions, dense)
        )
        if moved.dispersion_sum is not None:
            moved.dispersion_sum = _padded_translations(
                build_vdw_correction(
                    moved.system.vdw_corr, cell, structure,
                    **vdw_options(moved.system),
                ),
                self.dispersion_sum.translations.shape[0], cell, structure,
            )
            moved.dispersion = float(
                moved.dispersion_sum.energy(structure.positions)
            )
        # Used only by the analytic ``force_corr`` (:mod:`defuqumat.forces`), and
        # left stale by ``at_strain`` because nothing on the differentiated path
        # reads it. A relaxation does read it, whenever it is asked for the
        # analytic force as a cross-check.
        moved.rho_atomic_species = species_atomic_charge(
            moved.pseudos, cell, dense
        )
        # ``at_strain`` leaves ``system.kpoints`` holding the *starting* cell's
        # cartesian coordinates, which is harmless while it is only ever a
        # tangent (nothing reads them inside a derivative) and is a stale
        # k-point list the moment the cell has actually moved. Everything on the
        # compute path goes through ``_kcart``, but a caller that asks the
        # system what its k-points are deserves the truth -- and
        # ``with_cell`` at the end of a relaxation reads exactly that.
        moved.system = eqx.tree_at(
            lambda sys: sys.kpoints.coords,
            moved.system,
            moved.system.cell.precision.as_real(
                np.asarray(self._kcrystal) @ np.asarray(cell.bg) / float(cell.tpiba)
            ),
        )
        # ``basis_kpoints`` is the same list for every calculation that is not a
        # spiral, and ``at_positions`` rebuilds ``wfcU`` and the atomic start
        # from it with no ``kcart``. Left at the starting cell's object, a DFT+U vc-relax ran
        # every step's SCF, energy and force on Hubbard projectors at the
        # starting cell's Cartesian k-points while the stress, which passes
        # ``kcart``, used the moved ones: 1.82e-2 on a largest entry of 0.944 at
        # a 3 per cent expansion of ``ni-ldau-stress.in``. ``pw.x`` moves ``xk``
        # with the new ``bg`` (``scale_h.f90:47-48``) and rebuilds the projectors
        # after every move (``hinit1.f90:130-134``).
        moved.basis_kpoints = moved.system.kpoints
        if self.spiral:
            # **A spiral's basis list is the doubled ``k + q/2``, ``k - q/2``**,
            # and ``q`` stays in lattice coordinates as ``k`` does, so the
            # shifted list is rebuilt at the new cell; the unshifted one above
            # would give ``wfcU`` and the atomic start at ``k`` for both
            # components on the next ``at_positions``. ``spiral_qcart`` is the
            # wavevector in 1/bohr at the cell, which a later strain sizes its
            # tabulated displaced table from. The spheres, the laboratory
            # spheres and the ``'grad_m'`` selection keep their Miller indices,
            # as every sphere of a moved cell does.
            moved.basis_kpoints = spiral_kpoints(moved.system.kpoints,
                                                 moved.system.spiral_q, cell)
            moved.spiral_qcart = (np.asarray(spiral_cartesian(moved.system.spiral_q, cell))
                                  * float(cell.tpiba))
        # The integration spheres are measured in the cell's own metric, so a
        # cell that has *moved* remeasures them -- the same rule
        # :meth:`_moved_magnetic_field` states for the atoms, and ``at_cell``
        # is the third concrete move (a vc-relax step) beside ``at_positions``
        # and ``at_strain``. Without this a relaxation under
        # ``constrained_magnetization = 'atomic'`` integrates its penalty over
        # spheres sized for the starting cell.
        moved.magnetic_field = moved._moved_magnetic_field(moved.system)
        moved._reporting_regions = None
        return moved

    def at_strain(self, strain: jnp.ndarray, *, _moving: bool = False) -> "Calculation":
        """The same calculation in a cell deformed by ``h -> (1 + epsilon) h``.

        The third member of the family, after :meth:`at_positions` and
        :meth:`at_spiral_q`, and the one the stress is ``grad`` of (P11,
        :mod:`defuqumat.stress`). ``strain`` is a ``(3, 3)`` array; the
        lattice vectors become ``a_i -> (1 + eps) a_i``, the atoms are carried
        along in **crystal** coordinates so ``tau_a -> (1 + eps) tau_a``, and
        every reciprocal-space quantity follows from ``G -> (1 + eps)^-T G``
        because the Miller indices are what is stored.

        Like :meth:`at_positions` it is **traceable**: given a traced ``strain``
        it returns a calculation whose cell-dependent arrays are traced, which is
        the whole of the stress tensor.

        **What is frozen, and why each is exact or nearly so.**

        * **Which plane waves are in the sphere.** Membership is
          ``|k + G|^2 <= ecutwfc`` evaluated on the host, so it cannot be traced;
          it is also piecewise constant in ``epsilon``, so on each piece the
          frozen-sphere derivative is the exact derivative. What it misses is the
          jump at the strains where a plane wave crosses the cutoff -- the
          **Pulay stress**, which is the finite basis's own error and is quoted
          against the cutoff in `PLAN.md`'s P11 section. This is
          :meth:`at_spiral_q`'s trade in the other coordinate, and unlike a
          spiral's it is what makes a stress at a low cutoff disagree with a
          re-converged finite difference.
        * **The FFT grid and the symmetry group**, for ``setup.f90``'s reason
          (:meth:`at_positions`, and the same in reverse: a strained cell would
          be given different FFT dimensions, and the exchange-correlation energy
          is evaluated pointwise on them).
        * **Ewald's ``alpha`` and its neighbour list.** The Ewald split is exact
          for any ``alpha``, so holding it fixed changes only how the total is
          divided between the two sums. The list of *images* is held fixed as a
          set of integer lattice translations and deformed with the cell, so no
          image is gained or lost; what a strain does change is which of them the
          ``rmax`` mask keeps, and that boundary is at ``erfc(4) ~ 2e-8``.
        * **``qq``**, the integral of the augmentation charge. It is
          ``int Q_ij(r) dr`` over all space and carries no cell at all.

        The atomic starting charge is deliberately *not* rebuilt: nothing in the
        energy being differentiated uses it (only the SCF's first guess and
        ``force_corr`` do).

        ``_moving`` is for :meth:`at_cell` alone, which calls this for a cell
        that has moved rather than one being differentiated: the augmentation
        charge, the projector core and the projectors are then built as the
        constructor builds them rather than for a tape.
        """
        # A spiral is strained below, its two spheres at ``k +- q/2`` with ``q``
        # held in lattice coordinates, and on an augmented dataset its displaced
        # table is rebuilt at the strained ``G - q``. A cell that *moves*
        # (``at_cell``) takes the same doubled ``kcart`` for the projector core,
        # ``|k+G|^2`` and ``wfcU``; ``at_cell`` then puts the shifted list back
        # on ``basis_kpoints`` and moves ``spiral_qcart``.
        strain = jnp.asarray(strain)
        deformation = jnp.eye(3, dtype=strain.dtype) + strain

        strained = copy.copy(self)
        # As in ``at_positions`` and ``at_spiral_q``: any compiled kernel that
        # closed over *this* cell cannot follow one that has been deformed. The
        # force's and the stress's gradients are not among them: they take the
        # geometry as arguments and are keyed on what they still close over
        # (:class:`~defuqumat.forces.energy.GeometryKey`), so a moved cell reuses
        # them, which is what keeps a variable-cell relaxation from compiling
        # both again at every step (`OPEN.md` Part XXIII item 7).
        strained.__dict__.pop("_spiral_gradient", None)
        strained.__dict__.pop("_spiral_gradient_chunk", None)
        strained.__dict__.pop("_analytic_terms", None)
        strained.__dict__.pop("_tetrahedra", None)

        # ``at[i]`` is a lattice vector as a *row*, so ``a_i -> D a_i`` is a
        # right-multiplication by ``D^T``. Getting this transpose wrong is
        # invisible for an isotropic strain and wrong for every shear.
        cell = eqx.tree_at(
            lambda c: c.at, self.system.cell, self.system.cell.at @ deformation.T
        )
        positions = self.system.structure.positions @ deformation.T
        system = eqx.tree_at(
            lambda sys: (sys.cell.at, sys.structure.positions),
            self.system,
            (cell.at, positions),
        )
        strained.system = system
        structure = system.structure
        dense, smooth = self.basis.dense, self.basis.smooth

        # **The k-points move with the reciprocal cell.** ``KPoints.coords`` are
        # cartesian in units of ``2 pi / alat`` and ``alat`` is static, so
        # ``kpoints.cartesian(strained_cell)`` returns the *unstrained* k-points
        # -- silently, and exactly zero at Gamma. What is fixed under a strain is
        # k in crystal coordinates, which is the same rule the G-vectors follow.
        kcart = jnp.asarray(self._kcrystal) @ cell.bg
        if self.spiral:
            # **A spiral's basis list is ``k + q/2`` then ``k - q/2``**, and
            # ``q`` is fixed under a strain in lattice coordinates exactly as
            # ``k`` is: a commensurate spiral is a supercell whose moments sit
            # on its atoms, and straining that supercell carries the atoms, so
            # the moments, along in crystal coordinates. The two spheres'
            # plane waves are then the supercell's at its own frozen sphere,
            # which is why the stress of the one is the stress of the other.
            half = 0.5 * jnp.asarray(
                np.asarray(self.system.spiral_q, dtype=float)) @ cell.bg
            kcart = jnp.concatenate([kcart + half, kcart - half])
        # Recorded because *nothing else can recover it*: ``KPoints.coords`` are
        # cartesian in units of ``2 pi / alat``, so
        # ``kpoints.cartesian(strained_cell)`` gives the unstrained k-points back
        # (the paragraph above). Anything that needs ``k`` in 1/bohr at this cell
        # -- the velocity operator, and so the position operator a dielectric
        # response is built from -- has to read this rather than recompute it.
        strained._kcart = kcart
        strained.kinetic = self.basis.planewaves.kinetic(
            smooth, self.basis_kpoints, cell, kcart
        )

        # The projectors: rebuilt whole, radial integrals included. Unlike a
        # change of position, ``|k+G|`` itself moves, so the form factors are
        # part of the derivative rather than a cached table it multiplies.
        # ``_moving`` is :meth:`at_cell`'s: a cell that has moved and will run
        # SCF iterations, so the core and the projectors are built the
        # constructor's way -- in k-chunks in memory mode, in the band side's
        # dtype, lazy or pool-restricted as the run stores them.
        if _moving:
            strained.projector_core = _projector_core(
                self.pseudos, structure, cell, smooth, self.basis.planewaves,
                self.basis_kpoints, self.origin_tangent,
                chunked=self.memory_mode == "memory", kcart=kcart,
            )
            if self.band_precision.complex != strained.projector_core.complex_dtype:
                strained.projector_core = dataclasses.replace(
                    strained.projector_core,
                    complex_dtype=self.band_precision.complex)
            strained.projectors = strained.projector_core.at_positions(
                positions, qq=self.projectors.qq,
                lazy=self.projector_storage == "rebuild", rows=self.projector_rows,
            )
        else:
            strained.projector_core = build_projector_core(
                self.pseudos, structure, cell, smooth, self.basis.planewaves,
                self.basis_kpoints, kcart, origin_tangent=self.origin_tangent,
            )
            strained.projectors = strained.projector_core.at_positions(
                positions, qq=self.projectors.qq
            )

        if self.augmentation is not None and _moving:
            # The constructor's rule for a cell that has moved: stored below
            # ``AUG_MAX_BYTES``, knot-tabulated above it, and never the exact
            # scanned table, whose radial transforms would be evaluated again
            # inside every ``charge()`` and ``integrals()`` of every SCF
            # iteration at a ``|G|`` that no longer changes (`OPEN.md` Part
            # XXIII item 15).
            strained.augmentation = build_augmentation(
                self.pseudos, structure, cell, dense,
            )
        elif self.augmentation is not None:
            # **Scanned in memory mode, stored in speed mode**, on the stored
            # route's numbers either way (to round-off). Stored, the whole
            # ``(nh, nh, ngm)`` array and its per-``L`` blocks are on the
            # strain gradient's tape: 4.15 GiB of temporaries on spin-orbit
            # bismuthene, which did not fit the GTX 1060, against 0.46 scanned;
            # 1.61 against 0.42 on ``bn-ldau-noncol``. Scanned, the table is
            # rebuilt a chunk at a time for every contraction and again in the
            # backward pass, which made BN's warm stress 6.2-7.3 s against 2.55
            # (``notes/GPU-MEMORY-NEXT.md`` item 15). That is the two modes' trade, so
            # the mode decides. Every validated stress on record before
            # 2026-10-21, when memory mode became the CPU default, was taken
            # stored, and ``memory_mode='speed'`` keeps that route.
            # A cell already on the tabulated route stays on it.
            strained.augmentation = build_augmentation(
                self.pseudos, structure, cell, dense,
                scanned=self.memory_mode == "memory",
            )
        if self.cross_augmentation is not None:
            # **A spiral's displaced table at the strained ``G - q``.** The
            # transverse pair's augmentation charge is the transform of
            # ``Q_ij(G - q) e^{-i (G - q).tau_a}`` on the laboratory sphere
            # :attr:`spiral_dense`, and under a strain both ``G`` and ``q``
            # follow the reciprocal cell: the Miller indices of the sphere are
            # frozen (its membership is a step function, like every sphere
            # here), and ``q`` is held in lattice coordinates, as the kinetic
            # table above holds it. So the shift is read off the *strained*
            # ``bg``, traced -- never :attr:`spiral_qcart`, which is the
            # unstrained wavevector on the host and would leave the
            # ``dQ_ij(G - q)/d epsilon`` of ``q`` out of the stress in silence.
            # Without this line ``copy.copy`` carries the unstrained table, and
            # the energy at zero strain is the same while its derivative is not.
            # Scanned or stored by the mode, as the resident table above;
            # ``shift_extent`` sizes a tabulated table's knots on the host from
            # the wavevector the constructor built it at (``at_spiral_q``'s
            # rule), and the scanned route does not read it.
            # A cell that has *moved* (``_moving``, ``at_cell``) takes the
            # constructor's route instead, stored or tabulated by size, with
            # its concrete shift sizing the knots exactly as the constructor's
            # own does.
            shift = -(jnp.asarray(np.asarray(self.system.spiral_q, dtype=float),
                                  dtype=cell.bg.dtype) @ cell.bg)
            strained.cross_augmentation = build_augmentation(
                self.pseudos, structure, cell, self.spiral_dense, shift=shift,
                scanned=self.memory_mode == "memory" and not _moving,
                shift_extent=None if _moving else float(np.linalg.norm(
                    np.asarray(self.spiral_qcart, dtype=float))),
            )

        # The local potential and the core charge: new radial transforms against
        # the moved ``|G|``, times structure factors that are themselves
        # invariant (``G . tau`` is integers against crystal coordinates), so
        # every bit of their strain dependence is in the radial half.
        vloc_species = species_local_potential(
            self.pseudos, cell, dense, self.cutoff_lz)
        vloc_g = combine_species(vloc_species, structure, cell, dense)
        strained.vloc_species = vloc_species
        strained.vltot = jnp.real(g_to_r(vloc_g, dense.fft_index, dense.grid))

        if self.rho_core_species is None:
            strained.rho_core_g = strained.rho_core = None
        else:
            strained.rho_core_species = species_core_charge(self.pseudos, cell, dense)
            strained.rho_core_g = combine_species(
                strained.rho_core_species, structure, cell, dense
            )
            strained.rho_core = jnp.real(
                g_to_r(strained.rho_core_g, dense.fft_index, dense.grid)
            )

        # The Ewald neighbour list is a set of lattice translations, so it
        # deforms with the cell exactly as the lattice vectors do.
        strained.ewald_sum = eqx.tree_at(
            lambda e: e.translations,
            self.ewald_sum,
            self.ewald_sum.translations @ deformation.T,
        )
        strained.ewald = strained.ewald_sum.energy(cell, positions, dense)
        # ... and the dispersion sum's list is deformed the same way, for the
        # same reason: it is a set of lattice translations.
        if self.dispersion_sum is not None:
            strained.dispersion_sum = self.dispersion_sum.at_cell(deformation)
            strained.dispersion = strained.dispersion_sum.energy(positions)

        if self.hubbard is not None:
            # The Hubbard projectors are atomic orbitals at ``k + G``, so they
            # need the *strained* k-points as well as the strained cell -- and
            # the fact that they move at all is the whole of ``stres_hub``,
            # which falls out of differentiating through this call rather than
            # from 2291 lines of transcribed Fortran.
            strained.wfcU = strained._build_hubbard_projectors(kcart)
        # ``build_local_regions`` takes its minimum-image distances in the cell's
        # own metric, so a deformed cell measures the spheres differently.
        strained.magnetic_field = strained._moved_magnetic_field(strained.system)
        strained._reporting_regions = None
        return strained

    def at_kpoints(self, kpoints, widths: tuple[int, int] | None = None) -> "Calculation":
        """The same calculation on a different k-point list.

        ``widths`` is ``(npwx, nsticks, npw_min)`` over a longer list this is
        one block of, walked a block at a time (:func:`~defuqumat.basis.
        planewaves.sphere_widths`): every block is padded to the first two and
        reports the third to its Hamiltonians (:attr:`hamiltonian_npw`), so the
        blocks have one shape and one compilation.

        The counterpart of :meth:`at_positions` on the other axis, and it exists
        for the same reason: **almost nothing depends on which k-points are
        asked for.** The G-vector sets of both grids, the FFT dimensions, the
        local potential, the core charge, the augmentation charge, the Ewald
        sum, the symmetry group, the radial tables, PAW's one-centre setup and
        the spin-orbit coefficients are all properties of the cell and the
        atoms. What a new k-list changes is only what carries a ``k`` index --
        the plane-wave spheres and their padding width, ``|k+G|^2``, the box
        indices, the stick layout, and the projectors ``vkb(k)``.

        This is what makes a Berry phase affordable. Every quantity in
        :mod:`defuqumat.topology` is built from states on a k-mesh or a loop, and
        the natural way to write that is one call per row -- which, when each
        call built a whole :class:`Calculation`, meant rebuilding the dense
        G set and ``Q_ij(G)`` every time: **~1 GB and 70 s per call** on
        bismuthene, more than the states of the entire mesh cost to hold. The
        choice was then between streaming (cheap in memory, ruinous in time) and
        holding the whole mesh (the opposite). Sharing the setup removes the
        choice.

        The k-independent arrays are *shared*, not copied, so ``n`` calls hold
        one copy between them.
        """
        if self.spiral:
            # A spiral's basis is built on the *shifted* list, so replacing the
            # k-points here would silently rebuild it without the shift. The
            # counterpart that keeps the shift is :meth:`at_spiral_q`; a new
            # k-list for a spiral means a new calculation.
            raise NotImplementedError(
                "at_kpoints on a spin spiral is not implemented: the basis is "
                "built at k +- q/2, so a new k-list has to rebuild both halves "
                "(see at_spiral_q, which does the same for a new q)"
            )
        system = eqx.tree_at(lambda sys: sys.kpoints, self.system, kpoints)
        moved = copy.copy(self)
        # As in ``at_positions`` and ``at_spiral_q``: a compiled ``dE/dq`` holds
        # the k-list and the sphere it was built with, so it cannot cross this.
        moved.__dict__.pop("_spiral_gradient", None)
        moved.__dict__.pop("_spiral_gradient_chunk", None)
        # The tetrahedra are the k-grid's own object -- corner indices into the
        # irreducible list, built from this grid's equivalence -- so on a
        # different k-set they index the new eigenvalues with the old grid's
        # corners. A JAX gather clamps rather than raising, so the Fermi level
        # and the weights would come out wrong in silence.
        moved.__dict__.pop("_tetrahedra", None)
        # The force's gradient takes the positions as an argument, so it crosses
        # ``at_positions`` legitimately -- but it closes over this k-set and its
        # weights, which is what changes here.
        moved.__dict__.pop("_energy_gradient", None)
        moved.__dict__.pop("_chunked_gradient", None)
        # Where the arrays are, recorded by :meth:`at_kcart` and
        # :meth:`at_strain`, is the k-set that is being replaced: a velocity
        # operator built on the result would otherwise differentiate around the
        # *old* points while its arrays sit at the new ones. It is not popped in
        # ``at_positions``, where it stays true -- the atoms move and the
        # k-points do not.
        moved.__dict__.pop("_kcart", None)
        moved.system = system
        # The dials were sized for the k-set they were resolved on. A whole-axis
        # chunk (``k_batch = None``), chosen on a card because the SCF's wedge
        # fitted, would otherwise follow the calculation to a whole grid up to 48
        # times larger in one ``vmap``; ``for_bands`` re-sizes only for more bands,
        # and the KPM routes never call it (audit 2026-11-15, ``opt-memory`` N1,
        # fable's decision). A stated ``None`` re-resolves to ``None``. The blocks
        # of a longer list (``widths``) are left: they share one shape, and a
        # per-block answer read off the card would compile again.
        from defuqumat import batching

        if (widths is None and self.k_batch is None and batching._backend() != "cpu"
                and getattr(self, "_dial_requests", None) is not None
                and int(kpoints.nk) > getattr(self, "_dial_nk", int(kpoints.nk))):
            nbnd = getattr(self, "_dial_nbnd", None) or self.band_count()
            verdicts: list = []
            dials = self._redialled(system, nbnd, f"a solve on {int(kpoints.nk)} k-points",
                                    verdicts=verdicts)
            moved.memory_mode, moved.k_batch, moved.band_batch = dials
            moved.card_fits = tuple(verdicts)
            moved.projector_storage = resolve_projectors(self._dial_requests[2], dials[0])
            moved._dial_nk = int(kpoints.nk)
        # The list everything with a ``k`` index is built on. Without a spiral it
        # *is* the system's, and it has to move with it: leaving it stale gives
        # the pseudo-atomic orbitals the old k-points, which is a merely worse
        # starting guess (they are diagonalised afterwards) and a genuinely wrong
        # set of Hubbard projectors (they are not).
        moved.basis_kpoints = kpoints
        # A genuinely different k-set, so the crystal coordinates that
        # ``at_strain`` rebuilds from are a different list too. Carrying the old
        # one over -- which ``copy.copy`` does by itself -- would give a stress
        # or a velocity on a band path the SCF grid's k-points.
        moved._kcrystal = np.asarray(kpoints.crystal(self.system.cell))

        smooth, cell = self.basis.smooth, self.system.cell
        npwx, nsticks, npw_floor = widths if widths is not None else (None,) * 3
        moved.npw_floor = npw_floor
        planewaves = build_plane_wave_basis(smooth, kpoints, cell, system.ecutwfc,
                                            npwx=npwx)
        moved.basis = Basis(
            dense=self.basis.dense, smooth=smooth, planewaves=planewaves
        )
        moved.kinetic = planewaves.kinetic(smooth, kpoints, cell)
        moved.fft_index = planewaves.fft_index(smooth)
        moved.sticks = moved._build_sticks(moved.fft_index, planewaves.mask,
                                           smooth.grid, nsticks=nsticks)
        _adopt_rebuilt_sphere(moved, self, planewaves, smooth, kpoints, cell)

        # The projectors are rebuilt whole: their radial half is tabulated
        # against ``|k+G|``, so unlike a change of position this is not a matter
        # of a new structure factor over a cached core.
        moved.projector_core = _projector_core(
            self.pseudos, system.structure, cell, smooth, planewaves, kpoints,
            self.origin_tangent, chunked=moved.memory_mode == "memory",
        )
        # The storage dial follows the calculation across a new k-set; it used
        # to be dropped here, so every band path and every derived mesh stored
        # the whole-k ``vkb`` whatever ``projectors`` said.
        moved.projector_rows = None
        moved.projectors = moved.projector_core.at_positions(
            system.structure.positions, qq=self.projectors.qq,
            lazy=moved.projector_storage == "rebuild",
        )
        # ``wfcU`` carries a k index, so a new k-list needs new projectors --
        # QE rebuilds them in ``orthoUwfc`` at the start of every run for the
        # same reason. Without this a band-structure run on a converged density
        # would apply the Hubbard potential through the *old* k-points'
        # projectors, which is silently wrong rather than an error.
        if self.hubbard is not None:
            moved.wfcU = moved._build_hubbard_projectors()
        return moved

    def with_texture(self, system: System) -> "Calculation":
        """The same calculation with its magnetic texture turned, every table shared.

        ``system`` is this calculation's own with ``angle1``/``angle2`` and a
        ``STARTING_MOMENTS`` card turned rigidly, which is what the force
        theorem and the orientation torque diagonalise one leg at, once per
        direction or orientation step (:mod:`defuqumat.workflows.anisotropy`).
        Turning requires ``nosym``, so the k-set does not move, and neither do
        the G sets, the grids, the projectors, the local potential or the
        augmentation and PAW tables. What a constructor reads off the texture
        is three things, and they are rebuilt here: the system itself, the
        quantization axis a gradient-corrected noncollinear functional takes
        the sign of the magnetization along (``compute_ux``), and the magnetic
        symmetry group, which a ``nosym`` run never applies but which is
        recomputed so that this object says what a fresh one would. The field
        and the constraint are rebuilt too, from the turned system, as the
        constructor builds them. On tetragonal cobalt turned from ``z`` to
        ``x``, a fresh build differs from the unturned one in exactly those
        attributes, bitwise (``OPEN.md`` Part XXIII item 14).

        Returns ``self`` for this calculation's own system or one equal to it.
        Refused: a turn on a run with symmetry, a spin spiral, and a system
        that differs from this one's in anything but the texture, the k-set
        included, compared bitwise.
        """
        if system is self.system:
            return self
        if self.spiral:
            raise NotImplementedError(
                "with_texture on a spin spiral is not implemented: the moments' "
                "angle to the spiral axis is checked when the calculation is "
                "built, and a new texture means a new calculation"
            )
        if not self.gamma_only:
            system = _without_gamma_storage(system)
        for field_ in dataclasses.fields(system):
            if field_.name in _TEXTURE_FIELDS:
                continue
            if not _same_value(getattr(system, field_.name),
                               getattr(self.system, field_.name)):
                raise ValueError(
                    f"with_texture turns the magnetic texture and nothing else, "
                    f"and this system differs from the calculation's in "
                    f"{field_.name}: build a calculation of it instead"
                )
        if all(_same_value(getattr(system, name), getattr(self.system, name))
               for name in _TEXTURE_FIELDS):
            # An equal system rebuilt rather than the same object, which a
            # ``with_soc_scale`` on every call of a scan gives: nothing turned.
            return self
        if not system.nosym:
            raise ValueError(
                "with_texture needs nosym = .true.: a magnetic noncollinear run "
                "reduces its k-set with a group that depends on where the "
                "moments point, so a turned texture is a different k-set and a "
                "new calculation"
            )
        moved = copy.copy(self)
        # Everything cached lazily that reads the system: the compiled
        # gradients close over it, and the tetrahedra and the reporting spheres
        # are built from it on demand.
        for name in ("_spiral_gradient", "_spiral_gradient_chunk", "_energy_gradient",
                     "_chunked_gradient", "_analytic_terms", "_tetrahedra"):
            moved.__dict__.pop(name, None)
        moved._reporting_regions = None
        moved.system = system
        # The constructor's three readings of the texture, in its words.
        axis = (
            moved._compute_ux()
            if self.nspin_mag == 4 and not self.spiral else None
        )
        moved.quantization_axis = None if axis is None else tuple(float(v) for v in axis)
        moved.symmetries = system.symmetry_group()
        moved.magnetic_field = moved._build_magnetic_field()
        return moved

    @property
    def hamiltonian_npw(self) -> int | None:
        """The smallest sphere's plane-wave count a Hamiltonian is built with.

        The sphere's own ``min_k npw``, except on a block of a longer list
        (:meth:`at_kpoints` or :meth:`at_spiral_q` with ``widths``), where it is
        the whole list's. A Hamiltonian reads it only for the eigensolver's cap,
        ``npol min_k npw``, and holds it **static**, so a block's own minimum
        would recompile the solve once per block; the whole list's minimum is
        also exactly the cap the unblocked list has. ``None`` for a sphere that
        carries no counts (a chunk of a force pass), which leaves the cap at
        ``npwx``.
        """
        floor = getattr(self, "npw_floor", None)
        if floor is not None:
            return int(floor)
        npw = self.basis.planewaves.npw
        return int(min(npw)) if npw else None

    def band_count(self, nbnd: int | None = None) -> int:
        """``nbnd`` if given, else the system's, else QE's default for this run."""
        system = self.system
        return nbnd or system.nbnd or default_nbnd(
            self.nelec,
            system.occupations,
            *((self.nelup, self.neldw) if system.nspin == 2 else (None, None)),
            noncolin=system.noncolin,
        )

    def for_bands(self, nbnd: int) -> "Calculation":
        """This calculation with its memory dials re-checked for ``nbnd`` bands.

        The memory mode and the band batch are decided once, at construction,
        for the SCF's band count. A fixed-density solve asks for its own, and
        it can be many times larger -- an optical spectrum's sixty bands on
        silicon, whose SCF has four -- so a dial that fitted the SCF can overflow
        the solve: on a card, speed mode's whole-k, whole-band block, or memory
        mode's band batch. Both are re-resolved here from the same requests at
        ``nbnd``: speed mode falls back to memory mode when the solve would not
        fit, and memory mode's batch is re-chosen from the card
        (``notes/GPU-MEMORY-NEXT.md``, "The dials are sized for the SCF's bands").

        Returns ``self`` when nothing changes -- on a CPU, for a band count no
        larger than the SCF's, and wherever the caller set the dials -- and
        otherwise a copy sharing every array, with only the dials moved. The
        numbers do not depend on any of them beyond round-off.
        """
        from defuqumat import batching

        if batching._backend() == "cpu" or nbnd <= self.band_count():
            return self
        verdicts: list = []
        dials = self._redialled(self.system, nbnd, f"a solve at {nbnd} bands",
                                verdicts=verdicts)
        if dials is None:
            return self
        if dials == (self.memory_mode, self.k_batch, self.band_batch):
            # Compared by verdict only: the estimate and the free bytes in a
            # choice differ at every call, and a run that fits must get ``self``
            # back exactly as before.
            new = [(what, choice.fits) for what, choice in verdicts]
            old = [(what, choice.fits) for what, choice
                   in getattr(self, "card_fits", ())]
            if new == old or all(fits for _, fits in new + old):
                return self
            # The same dials, and another verdict of the card at ``nbnd`` (a
            # block that fitted at the SCF's bands and not at the solve's):
            # the record moves, nothing that is computed does.
            moved = copy.copy(self)
            moved.card_fits = tuple(verdicts)
            return moved
        moved = copy.copy(self)
        moved.card_fits = tuple(verdicts)
        # A compiled function closes over the chunking it was built with.
        for name in ("_spiral_gradient", "_spiral_gradient_chunk",
                     "_energy_gradient", "_chunked_gradient"):
            moved.__dict__.pop(name, None)
        moved.memory_mode, moved.k_batch, moved.band_batch = dials
        # the band count the dials are now sized for, which ``at_kpoints`` keeps
        moved._dial_nbnd = int(nbnd)
        return moved

    def _redialled(self, system, nbnd, purpose, verdicts: list | None = None):
        """``(memory_mode, k_batch, band_batch)`` resolved again for ``system`` at ``nbnd``.

        From the requests the constructor kept, so a dial the caller stated
        comes back as stated and only a dial chosen by ``memory_mode`` moves.
        ``system`` carries the k-set the dials are sized for: :meth:`for_bands`
        passes its own, :meth:`at_kpoints` the new one. Speed mode falls back to
        memory mode, with ``purpose`` in its warning, when the solve would not
        fit. ``None`` for a calculation built without the requests.
        ``verdicts`` collects what the card said, as the constructor's does.
        """
        requests = getattr(self, "_dial_requests", None)
        if requests is None:
            return None
        memory_mode, k_batch, projectors, band_batch = requests
        mode = self.memory_mode
        if mode == "speed":
            mode = _resolve_memory_mode_for(
                memory_mode, system, self.pseudos, k_batch, projectors,
                self.david, purpose=purpose, nbnd=int(nbnd))
        bands = resolve_band_batch_for(band_batch, mode, system, self.pseudos, k_batch,
                                       projectors, self.david, nbnd=int(nbnd),
                                       verdicts=verdicts)
        return (mode,
                resolve_k_batch_for(k_batch, mode, system, self.pseudos, projectors,
                                    self.david, bands, nbnd=int(nbnd),
                                    verdicts=verdicts),
                bands)

    def at_band_precision(self, precision) -> "Calculation":
        """The same calculation with its band side in ``precision``, nothing else rebuilt.

        A shallow copy with the projector core's ``complex_dtype`` moved, the
        projectors formed again from it (a stored table is cast, a lazy set is
        cast as it is built), the plane-chunk budget re-sized for the new box
        bytes and the floors that follow the precision reset; every array of the
        grid side and of the basis is shared. This is what the ``'mixed'`` SCF
        switches with, so the switched calculation does not switch again.
        """
        precision = resolve_band_precision(precision)
        if (precision.complex == self.projector_core.complex_dtype
                and self.switch_precision is None):
            return self
        moved = copy.copy(self)
        for name in ("_spiral_gradient", "_spiral_gradient_chunk",
                     "_energy_gradient", "_chunked_gradient"):
            moved.__dict__.pop(name, None)
        moved.band_precision = precision
        moved.switch_precision = None
        moved.projector_core = dataclasses.replace(
            self.projector_core, complex_dtype=precision.complex)
        moved.projectors = moved.projector_core.at_positions(
            self.system.structure.positions, qq=self.projectors.qq,
            lazy=self.projector_storage == "rebuild", rows=self.projector_rows,
        )
        moved.plane_chunk = resolve_plane_chunk(
            self.basis.smooth.grid, jnp.dtype(precision.complex).itemsize,
            fields=self.system.npol, potentials=self.nspin_mag if self.noncolin else 1)
        moved.ethr_floor, moved.conv_thr_floor = ETHR_MIN, 0.0
        if precision.real != self.system.cell.precision.real:
            moved._require_band_precision_supported()
        return moved

    def at_rows(self, rows) -> "Calculation":
        """The same calculation restricted to the k-points ``rows``, nothing rebuilt.

        Every array with a k index is **sliced** -- the plane-wave spheres, the
        FFT and stick indices, ``|k+G|^2``, the projector core, ``wfcU`` -- and
        every k-independent one is shared. ``npwx`` and the stick count stay the
        whole set's, so one chunk of a ``(nspin, nk, nbnd, ndim)`` store is this
        calculation's store as it stands, and a Hamiltonian built here applies
        at those k-points exactly what the whole set's applies there. The
        k-points keep their weights: a sum over this calculation is the chunk's
        share of the whole sum, not a renormalised one.

        This is the primitive the streamed consumers that need a *Calculation*
        rather than a slice of arrays wait on (``notes/GPU-MEMORY-NEXT.md`` items 2
        and 6): a velocity operator's ``jvp`` over ``at_kcart``, or a
        Sternheimer solve, on one chunk of k-points at a time, without
        rebuilding every k-point's projector core per chunk.

        **A spin spiral takes two index sets.** Its basis list is the doubled
        ``k + q/2, k - q/2`` one, up block first, so the state rows ``rows``
        read the basis rows :meth:`basis_rows` gives, ``rows`` then
        ``nk + rows``. The k-point list, ``_kcrystal`` and ``wfcU`` (spliced
        from both spheres into ``nk`` rows of ``2 npwx``) are taken at the
        state rows; the spheres, ``|k+G|^2``, the FFT and stick indices and
        the projector core at the basis rows, in the same block order, so the
        sub-calculation's ``basis_rows`` and every consumer that splits at its
        own ``nk`` (``state_kinetic``, ``SpinorHamiltonian``, the ``wfcU``
        splice, ``at_strain``) read the pairs the whole set reads.
        """
        rows = np.asarray(rows)
        basis = np.asarray(self.basis_rows(rows))
        moved = copy.copy(self)
        # Every compiled function and cached object that closes over the k-set
        # is dropped, as ``at_kpoints`` drops them.
        for name in ("_spiral_gradient", "_spiral_gradient_chunk", "_tetrahedra",
                     "_energy_gradient", "_chunked_gradient", "_kcart"):
            moved.__dict__.pop(name, None)
        moved.system = eqx.tree_at(lambda sys: sys.kpoints, self.system,
                                   _kpoints_rows(self.system.kpoints, rows))
        moved.basis_kpoints = _kpoints_rows(self.basis_kpoints, basis)
        moved._kcrystal = np.asarray(self._kcrystal)[rows]
        planewaves = _planewaves_rows(self.basis.planewaves, basis)
        moved.basis = Basis(dense=self.basis.dense, smooth=self.basis.smooth,
                            planewaves=planewaves)
        moved.kinetic = self.kinetic[basis]
        moved.fft_index = self.fft_index[basis]
        if self.fft_index_minus is not None:
            moved.fft_index_minus = self.fft_index_minus[basis]
        if self.kplusg is not None:
            moved.kplusg = self.kplusg[basis]
        moved.sticks = None if self.sticks is None else eqx.tree_at(
            lambda sticks: (sticks.columns, sticks.index), self.sticks,
            (self.sticks.columns[basis], self.sticks.index[basis]))
        moved.projector_core = self.projector_core.rows(basis)
        moved.projector_rows = None
        moved.projectors = moved.projector_core.at_positions(
            self.system.structure.positions, qq=self.projectors.qq,
            lazy=self.projector_storage == "rebuild",
        )
        if self.hubbard is not None:
            # State rows: a spiral's ``wfcU`` is already one row per state
            # (:meth:`_build_hubbard_projectors` splices its two spheres).
            if self.wfcU.shape[0] != self.system.kpoints.nk:
                raise AssertionError(
                    f"wfcU has {self.wfcU.shape[0]} rows for "
                    f"{self.system.kpoints.nk} k-points; at_rows takes it by state row")
            moved.wfcU = self.wfcU[rows]
        return moved

    def restricted_hamiltonians(self, hamiltonians) -> tuple:
        """The whole set's Hamiltonians at this row subset's k-points.

        ``self`` is a calculation from :meth:`at_rows`; ``hamiltonians`` are what
        the whole set's :meth:`hamiltonian` returned. Every k-indexed field is
        replaced by this calculation's slice -- ``|k+G|^2``, the FFT and stick
        indices, the mask and the projectors -- and everything else is shared,
        above all ``deeq``, so ``newd`` is not redone per chunk. ``npw`` stays
        the whole set's: only the eigensolver's cap reads it, and a per-chunk
        value would compile per chunk. The result applies at local index ``i``
        what the whole set's applies at ``rows[i]``.

        Refused for DFT+U, whose ``wfcU`` term is a separate operator with a k
        index of its own; nothing that calls this runs with a Hubbard ``U``.
        """
        restricted = []
        for hamiltonian in hamiltonians:
            if hamiltonian.hubbard is not None:
                raise NotImplementedError(
                    "a row-subset Hamiltonian with a Hubbard term is not "
                    "implemented: its wfcU carries a k index of its own")
            fields = {
                "kinetic": self.kinetic.astype(hamiltonian.kinetic.dtype),
                "fft_index": self.fft_index,
                "mask": self.basis.planewaves.mask,
                "projectors": self.projectors,
                "sticks": self.sticks,
            }
            if not isinstance(hamiltonian, SpinorHamiltonian):
                fields["fft_index_minus"] = self.fft_index_minus
            restricted.append(dataclasses.replace(hamiltonian, **fields))
        return tuple(restricted)

    def at_kcart(self, kcart) -> "Calculation":
        """The same calculation with the k-points moved, at a **frozen sphere**.

        :meth:`at_kpoints` keeps the k-points and rebuilds the basis; this keeps
        the basis and moves the k-points. It is the ``k`` counterpart of
        :meth:`at_spiral_q` with ``rebuild_basis = False``, and exists for the same
        reason: which plane waves satisfy ``|k+G|^2 <= ecutwfc`` is a host-side
        decision that cannot be traced, while the arithmetic on top of it can.
        Given a *traced* ``kcart`` -- ``(nk, 3)`` in 1/bohr -- this returns a
        calculation whose ``k``-dependent arrays are traced, which is what makes
        the velocity operator a ``jvp`` (:mod:`defuqumat.response.velocity`).

        Only two things carry ``k``: ``|k+G|^2`` and ``vkb(k)``, plus ``wfcU``
        when there is a Hubbard ``U``, whose atomic orbitals live at ``k+G`` as
        the projectors do. The G sets, the FFT box, the stick layout, the mask,
        the local potential, the augmentation charge and the Ewald sum are all
        properties of the cell and the atoms, so they are shared rather than
        rebuilt.

        **The returned calculation has a** ``system.kpoints`` **that is not where
        its arrays are**, exactly as :meth:`at_spiral_q` leaves ``spiral_q`` behind:
        the k-points decide array lengths and so cannot hold a tracer. Every
        host-side consumer wants the original; the differentiated operator never
        reads it back. For an actual *move* of the k-list, use
        :meth:`at_kpoints`, which rebuilds the sphere.
        """
        if self.spiral and np.shape(kcart)[0] != 2 * self.system.kpoints.nk:
            # A spiral has its spheres centred at ``k +- q/2``, so its arrays are
            # built on the doubled list, up component first, and that is the
            # list this takes (:func:`~defuqumat.system.spiral.spiral_kcart`).
            # An ``nk``-row list would put both components on one sphere.
            raise ValueError(
                "at_kcart on a spin spiral takes the doubled basis list, "
                "k + q/2 then k - q/2 (2 nk rows; see spiral_kcart), got "
                f"{np.shape(kcart)[0]} rows for nk = {self.system.kpoints.nk}"
            )
        if self.gamma_only:
            # **The velocity operator never reaches this any more**:
            # :class:`~defuqumat.response.velocity.VelocityOperator` unfolds a
            # gamma-storage calculation onto the whole sphere at ``k = 0``
            # (:func:`~defuqumat.response.velocity.whole_sphere`) before it
            # differentiates, so this refuses only a direct call, for the
            # reason below.
            #
            # **The usual half-sphere rule is not the fix here**, which is why
            # this does not go through
            # :func:`~defuqumat.basis.gvectors.refuse_gamma_storage` and its
            # "wrong by about a factor of two". The velocity operator is *odd*
            # in ``G``, so ``f(-G) = -f(G)`` rather than ``conj(f(G))``: the
            # full-sphere sum is ``2i Im(sum_half)`` and the diagonal of a real
            # state is **exactly zero**, which is time reversal saying a real
            # state at ``Gamma`` does not move. The half-sum is therefore the
            # whole error rather than half of it. Measured on a displaced
            # two-atom silicon cell, same physics both ways: **0.863 Ry bohr**
            # under gamma storage against **1.8e-15** at an explicit ``k = 0``.
            #
            # The Sternheimer stack refuses the same operator by name
            # (``response/sternheimer.py``, quoting silicon's dielectric
            # constant at 501.7/213.1/253.1 against an isotropic 190.8); this
            # is the sum-over-states side of the same wall.
            raise NotImplementedError(
                "the velocity operator dH/dk is not implemented for gamma-only "
                "storage (K_POINTS gamma): only half of each (G, -G) pair is "
                "stored and dH/dk is odd in G, so the stored half does not "
                "cancel where the whole sphere does -- a real state's band "
                "velocity at Gamma is exactly zero by time reversal and the "
                "half-sum returns an O(1) number instead (0.863 Ry bohr "
                "against 1.8e-15 on two-atom silicon). Unlike a density, this "
                "is not recoverable by 2 Re(sum) minus the G = 0 term. "
                "VelocityOperator unfolds the states onto the whole sphere and "
                "is the route to dH/dk; otherwise run the "
                "same cell with an explicit k = 0 (K_POINTS automatic, "
                "1 1 1 0 0 0), which is the same physics on the whole sphere"
            )
        smooth, cell = self.basis.smooth, self.system.cell
        planewaves = self.basis.planewaves
        moved = copy.copy(self)
        # Both compiled gradients close over the sphere *and* the k-points they
        # were built with, so neither can follow this.
        moved.__dict__.pop("_spiral_gradient", None)
        moved.__dict__.pop("_spiral_gradient_chunk", None)
        # ``_velocity`` used to be popped here and **nothing has ever written
        # it**: the name appears once in the whole history, in the commit that
        # added this method, as this pop. It read as documentation of a cache
        # that exists, in a list whose every other member guards one that a
        # named module writes, so it is gone rather than kept as a placeholder.
        moved.__dict__.pop("_tetrahedra", None)
        moved.__dict__.pop("_energy_gradient", None)
        moved.__dict__.pop("_chunked_gradient", None)

        moved.kinetic = planewaves.kinetic(smooth, self.basis_kpoints, cell, kcart)
        moved.projector_core = build_projector_core(
            self.pseudos, self.system.structure, cell, smooth, planewaves,
            self.basis_kpoints, kcart, origin_tangent=self.origin_tangent,
        )
        moved.projectors = moved.projector_core.at_positions(
            self.system.structure.positions, qq=self.projectors.qq
        )
        if self.hubbard is not None:
            moved.wfcU = moved._build_hubbard_projectors(kcart)
        # Where the arrays actually are, since ``system.kpoints`` is not. It is
        # what :class:`~defuqumat.response.velocity.VelocityOperator` reads to
        # decide the point it differentiates around, the same way ``at_strain``
        # records the k-points that followed the strained reciprocal cell: a
        # velocity taken on a moved calculation without it would fall back to
        # ``system.kpoints`` and differentiate at the wrong k.
        moved._kcart = kcart
        return moved

    def at_spiral_q(self, q_crystal, rebuild_basis: bool = True,
                    widths: tuple[int, int, int] | None = None) -> "Calculation":
        """The same calculation at a different spin-spiral wavevector.

        :meth:`at_kpoints` in the one direction a spiral moves: ``q`` changes
        where the two components' spheres are centred and nothing else. The
        cell, the atoms, both G sets, the local potential, the core charge, the
        augmentation charge, the Ewald sum and the radial tables are all
        independent of it, and an ``E(q)`` scan is a loop over this method for
        that reason (:mod:`defuqumat.workflows.spiral`).

        ``widths`` is ``(npwx, nsticks, npw_min)`` over every wavevector of a
        scan at once (:func:`~defuqumat.workflows.spiral.scan_widths`), and it is
        :meth:`at_kpoints`' argument of the same name: the spheres are padded to
        the first two and the Hamiltonians are told the third, so that every
        point of the scan has one shape and the SCF compiles once rather than
        once for every padded width the wavevectors happen to give. Without it
        the spheres are padded to this wavevector's own widths. Only a rebuilt
        basis takes it.

        ``rebuild_basis = False`` is the counterpart of :meth:`at_positions`:
        it keeps *this* calculation's plane-wave spheres -- which plane waves
        are in them, their padding, their mask, their box indices and their
        stick layout -- and rebuilds only what is arithmetic on top of them,
        ``|k+G|^2`` and ``vkb(k +- q/2)``. It is therefore **traceable**: given
        a traced ``q`` it returns a calculation whose ``q``-dependent arrays are
        traced, which is what makes ``dE/dq`` a ``grad``
        (:mod:`defuqumat.forces.spiral`). Which plane waves are inside the cutoff
        is a host-side decision that cannot be traced, and it is also
        piecewise constant in ``q``, so freezing it loses no derivative except
        at the isolated wavevectors where a plane wave crosses the cutoff.

        It is the wrong thing to use for an actual *move*: after a step of any
        size the frozen sphere is no longer the one ``q`` asks for, and the
        energy it gives is the one a slightly wrong cutoff would give. A
        relaxation therefore evaluates the gradient with ``rebuild_basis =
        False`` and moves with ``rebuild_basis = True``.
        """
        if not self.spiral:
            raise ValueError(
                "at_spiral_q needs a calculation that is already a spiral: "
                "spiral_q decides the basis, which is built once"
            )
        if self.use_symmetry:
            # The group is the stabiliser of *this* q, so another q has another
            # group and another wedge; and ``dE/dq`` on a wedge is a vector in
            # q-space that the group's completion would have to finish, which
            # ``forces/spiral.py`` does not (its ``finish_becsum`` is the
            # identity a ``nosym`` run gives).
            raise NotImplementedError(
                "at_spiral_q needs nosym = .true.: this spiral's k-set is reduced "
                "with the operations that fix its own q, which are not those of "
                "another q, and dE/dq on that wedge is not completed by the group"
            )
        if widths is not None and not rebuild_basis:
            raise ValueError(
                "at_spiral_q pads a rebuilt basis to widths; with "
                "rebuild_basis=False the sphere is this calculation's own and "
                "keeps its own widths"
            )
        smooth, cell = self.basis.smooth, self.system.cell
        moved = copy.copy(self)
        # The compiled ``dE/dq`` closes over the sphere it was built with, so it
        # cannot follow a calculation whose sphere is a different one. Dropping
        # it here rather than letting ``copy.copy`` carry it across is the whole
        # of that: a stale one would be silently evaluated at the old cutoff.
        moved.__dict__.pop("_spiral_gradient", None)
        moved.__dict__.pop("_spiral_gradient_chunk", None)

        if not rebuild_basis:
            # The one ``q`` the exchange-correlation potential reads under
            # ``'grad_m'``, whose laboratory gradient is ``i (G - q)``: traced
            # here, so ``dE/dq`` sees it, on the laboratory sphere frozen with
            # the basis (:meth:`_spiral_q_argument`).
            moved.spiral_q_crystal = jnp.asarray(q_crystal)
            # ``spiral_q`` stays a *static* field -- static fields cannot hold a
            # tracer, and this one decides array lengths -- so the system is
            # left at the wavevector the frozen basis belongs to and only the
            # arrays move. **The returned calculation's ``system.spiral_q`` is
            # therefore not where its arrays are**, which is exactly right for
            # every host-side consumer of it (array lengths, the ``spiral``
            # flag) and wrong for anything that reports it. The caller here is
            # the differentiated energy, which never reads it back.
            if self.cross_augmentation is not None:
                # The transverse augmentation charge is the displaced table
                # ``Q_ij(G - q)``, so it is a function of ``q`` exactly as
                # ``|k+G|^2`` and ``vkb`` are, and it is rebuilt here for the
                # same reason they are. Leaving it at the old ``q`` would give
                # a traced energy that is wrong by the whole
                # ``dQ_ij(G - q)/dq`` term and silent about it, which is this
                # repository's P68 shape of error -- the energy right and the
                # derivative wrong.
                #
                # **This is the one expensive thing on a path that is otherwise
                # arithmetic**: the radial Bessel transforms run inside every
                # gradient evaluation rather than once per wavevector.
                # ``_qrad_kernel`` walks them ``formfactors.radial_chunk`` values
                # of ``|G - q|`` at a time, and their derivative in ``|G - q|`` is
                # ``formfactors.bessel_transform``'s rule, the same transform one
                # order up, so reverse mode keeps the slope of the radial table,
                # ``(nbeta, nbeta, nl, ngm)``, and no ``(chunk, kkbeta)`` kernel
                # at all; the displaced
                # ``Q_ij(G - q)``, its harmonics and phases are still
                # ``ngm``-long on the tape. It is the cost ``dE/dq`` pays for an
                # augmented dataset, measured in `PLAN.md` P96 before the chunking.
                # **A tabulated table is sized on the host, from the frozen
                # wavevector** (I121). Its radial knots reach ``cell_factor
                # G_rho + |q|``, and a traced ``q`` has no ``|q|`` to read, so
                # the extent is taken from ``spiral_qcart``, the wavevector this
                # calculation's own table and laboratory sphere were built at:
                # the knots are then the very ones the untraced build uses, and
                # at ``q = q_0`` the traced table is that table. A ``q`` away from
                # it reads ``|G - q| <= G_rho + |q - q_0|``, inside the table for
                # ``|q - q_0| < (cell_factor - 1) G_rho`` (one ``G_rho`` at the
                # default 2), and past it the stencil returns NaN, never a
                # clamp. The gradient differs from the stored route's by the
                # four-point stencil's interpolation error: the energy
                # difference falls as ``AUG_DQ^4`` (7.8e-9, 6.3e-10, 4.0e-11,
                # 1.3e-12 Ry at 0.04 to 0.005); the gradient difference
                # reaches a floor near 1e-11 by ``AUG_DQ = 0.01`` (measured in
                # ``notes/incompat/I121.md``).
                tabulated = isinstance(self.cross_augmentation,
                                       TabulatedAugmentation)
                extent = (float(np.linalg.norm(np.asarray(self.spiral_qcart,
                                                          dtype=float)))
                          if tabulated else None)
                qcart = cell.k_to_cartesian(jnp.asarray(q_crystal)) * cell.tpiba
                # **Stored in both modes, and that was measured**: the scanned
                # route ``at_strain`` takes in memory mode made ``dE/dq``'s global
                # tape *larger* on the one augmented spiral sized for it -- bcc
                # iron, ``nh = 18``, ``ngm = 6963``: 834 MB scanned against 262
                # MB stored (``notes/GPU-MEMORY-NEXT.md`` item 15).
                #
                # **On the frozen laboratory sphere**, :attr:`spiral_dense` as
                # it was built at this calculation's own ``q``: which G-vectors
                # are inside ``|G - q| < G_rho`` is a step function of ``q``,
                # like the wavefunction spheres, so it is frozen with them and
                # only the table's argument ``G - q`` is traced.
                moved.cross_augmentation = build_augmentation(
                    self.pseudos, self.system.structure, cell, self.spiral_dense,
                    shift=-qcart, shift_extent=extent,
                )
            planewaves = self.basis.planewaves
            kcart = spiral_kcart(self.system.kpoints, q_crystal, cell)
            moved.kinetic = planewaves.kinetic(smooth, self.basis_kpoints, cell, kcart)
            moved.projector_core = build_projector_core(
                self.pseudos, self.system.structure, cell, smooth, planewaves,
                self.basis_kpoints, kcart, origin_tangent=self.origin_tangent,
            )
            moved.projectors = moved.projector_core.at_positions(
                self.system.structure.positions, qq=self.projectors.qq
            )
            # A DFT+U spiral's ``wfcU`` is built on the two shifted spheres
            # (:meth:`_build_hubbard_projectors`), so the occupation matrix it
            # measures moves with ``q`` exactly as ``vkb`` does, and the
            # Hubbard energy's part of ``dE/dq`` comes through here (audit
            # 2026-11-20b #1).
            if self.hubbard is not None:
                moved.wfcU = moved._build_hubbard_projectors(kcart)
            return moved

        # ``spiral_q`` is a *static* field -- it decides array lengths -- so it
        # is replaced as a dataclass field rather than through ``tree_at``,
        # which only reaches pytree leaves.
        system = dataclasses.replace(
            self.system, spiral_q=tuple(float(v) for v in q_crystal)
        )
        moved.system = system
        moved.spiral_qcart = (
            np.asarray(spiral_cartesian(system.spiral_q, cell)) * float(cell.tpiba)
        )
        moved.spiral_q_crystal = np.asarray(system.spiral_q, dtype=float)
        # A new ``q`` is a new laboratory sphere for the transverse pair, and
        # on it a new displaced table. This branch rebuilds the spheres, so it
        # is host-side and can afford the radial transforms; it is what an
        # ``E(q)`` scan walks. The sphere's size changes with ``q`` by the
        # shell's asymmetry, so an augmented scan compiles its density and
        # ``newd`` kernels again at a wavevector whose count is new.
        moved.spiral_dense, moved.spiral_smooth = _spiral_gvectors(
            self.basis, cell, moved.spiral_qcart, self.spiral_dense is not None,
        )
        if self.cross_augmentation is not None:
            moved.cross_augmentation = build_augmentation(
                self.pseudos, system.structure, cell, moved.spiral_dense,
                shift=-moved.spiral_qcart,
            )
        moved.basis_kpoints = spiral_kpoints(system.kpoints, system.spiral_q, cell)
        # Set in both cases, as ``at_kpoints`` sets it: ``copy.copy`` would
        # otherwise carry a scan's floor to a later move that asked for none.
        npwx, nsticks, npw_floor = widths if widths is not None else (None,) * 3
        moved.npw_floor = npw_floor
        planewaves = build_plane_wave_basis(
            smooth, moved.basis_kpoints, cell, system.ecutwfc, npwx=npwx
        )
        moved.basis = Basis(
            dense=self.basis.dense, smooth=smooth, planewaves=planewaves
        )
        moved.kinetic = planewaves.kinetic(smooth, moved.basis_kpoints, cell)
        moved.fft_index = planewaves.fft_index(smooth)
        moved.sticks = moved._build_sticks(moved.fft_index, planewaves.mask, smooth.grid,
                                           nsticks=nsticks)
        _adopt_rebuilt_sphere(
            moved, self, planewaves, smooth, moved.basis_kpoints, cell
        )
        moved.projector_core = _projector_core(
            self.pseudos, system.structure, cell, smooth, planewaves,
            moved.basis_kpoints, self.origin_tangent,
            chunked=self.memory_mode == "memory",
        )
        # A spiral scan stays in the band precision it was asked for, as
        # ``at_strain`` keeps it: rebuilt in double, every scan point paid
        # double time and memory under the single-precision floors and label
        # it carried (audit 2026-11-15, ``driver-b`` F1).
        if self.band_precision.complex != moved.projector_core.complex_dtype:
            moved.projector_core = dataclasses.replace(
                moved.projector_core, complex_dtype=self.band_precision.complex)
        # Kept across a new wavevector: every step of ``run_spiral_scan`` and
        # ``relax_spiral_q`` comes through here, and dropping the dial made each
        # one store the whole-k ``vkb(k +- q/2)`` in ``memory`` mode.
        moved.projectors = moved.projector_core.at_positions(
            system.structure.positions, qq=self.projectors.qq,
            lazy=self.projector_storage == "rebuild", rows=self.projector_rows,
        )
        # ``wfcU`` carries the two spheres, so a new ``q`` needs new Hubbard
        # projectors, as a new k-list does in :meth:`at_kpoints`. Kept, the old
        # ones are indexed against the old spheres' plane waves: a shape error
        # when the padded width moves, and a silently wrong ``ns`` when it does
        # not (audit 2026-11-20b #2).
        if self.hubbard is not None:
            moved.wfcU = moved._build_hubbard_projectors()
        return moved

    @property
    def is_ultrasoft(self) -> bool:
        return self.augmentation is not None

    @property
    def is_paw(self) -> bool:
        return self.paw is not None

    def potential(self, rho_r: jnp.ndarray, field_scale: float = 1.0, field=None,
                  tau: jnp.ndarray | None = None):
        """``v_of_rho`` for this calculation: Hartree plus exchange-correlation.

        Everything the potential needs and the density does not carry -- the
        core charge on both grids, and which functional is in use -- comes from
        here rather than from a default, so that the same density cannot produce
        two different potentials depending on which call site built it.
        """
        potential = _potential_of_rho(
            rho_r,
            self.basis.dense,
            self.system.cell,
            self.rho_core,
            self.functional,
            self.rho_core_g,
            self._axis_argument(),
            tau,
            self.source_free,
            self.noncollinear_gga,
            self._spiral_q_argument(),
            self.cutoff_lz,
        )
        if self.sawtooth is not None:
            # ``add_efield``. The energy is written once and the potential is
            # its gradient, so QE's two branches (``vltot`` without
            # ``dipfield``, ``v_of_rho`` with it) are one here; the positions
            # are read from ``self.system``, which is what a moved copy traces.
            v_saw, e_saw, dipole = sawtooth_potential(
                self.sawtooth, rho_r, self.system.structure.positions,
                self.charges, self.system.cell,
            )
            potential = eqx.tree_at(
                lambda p: (p.v_scf, p.e_sawtooth, p.sawtooth_dipole), potential,
                (potential.v_scf + v_saw, e_saw, dipole),
            )
        field = self.magnetic_field if field is None else field
        if field is None:
            return potential
        # ``add_bfield``, and QE calls it from *inside* ``v_of_rho`` for a
        # reason that is not stylistic: the field is then part of ``v_scf``, so
        # every eigenvalue feels it and ``deband`` removes it again, which is
        # what keeps it out of the reported total energy.
        v_field, e_field, e_constraint = _field_potential(
            field, rho_r, self.system.cell, field_scale
        )
        return Potential(
            v_scf=potential.v_scf + v_field,
            ehart=potential.ehart,
            etxc=potential.etxc,
            e_field=e_field,
            e_constraint=e_constraint,
            e_sawtooth=potential.e_sawtooth,
            sawtooth_dipole=potential.sawtooth_dipole,
            meta_c=potential.meta_c,
            meta_c_field=potential.meta_c_field,
        )

    def onecenter(self, becsum_, meta_c=None):
        """``(epaw, ddd_paw)`` for the current ``becsum``, as a block matrix.

        ``(0, None)`` when no species is PAW. ``ddd_paw`` is
        ``(nspin_mag, nkb, nkb)``: the one-centre potential differs between the
        components exactly as the grid potential does, and there are as many of
        them as the density has -- one for a nonmagnetic spin-orbit run, whose
        spin structure comes entirely from ``fcoef`` afterwards and not from
        the one-centre terms.
        """
        if self.paw is None:
            return jnp.asarray(0.0), None
        if self.functional.is_meta and meta_c is None:
            # ``c`` is an average over the *cell*, so no sphere can compute its
            # own and the plane-wave part has to hand it down. Refused rather
            # than defaulted: silently using 1 here while the grid used 1.03
            # would make the two halves of the same potential belong to two
            # different functionals, and the only symptom would be a slightly
            # wrong gap.
            raise ValueError(
                f"{self.functional.name} needs its cell-averaged c passed to "
                "onecenter(): the PAW spheres and the plane-wave grid must use "
                "the same one. Potential.meta_c is where it comes from"
            )
        energy, blocks = _paw_onecenter(
            self.paw, becsum_, meta_c, self._axis_argument(),
            noncollinear_gga=self.noncollinear_gga,
        )
        return energy, _paw_block_matrices(self.augmentation, blocks, self.nspin_mag)

    def _spiral_q_argument(self):
        """A spiral's box frequencies, its laboratory sphere and ``q``, or ``None``.

        Read by ``noncollinear_gga = 'grad_m'`` only, whose ``grad m`` is taken
        in the laboratory frame (:func:`~defuqumat.scf.potential._spiral_transverse_gradient`);
        ``None`` for every other run so that nothing else is traced with it.
        The frequencies and the sphere belong to the basis -- built at
        :attr:`spiral_qcart`, once per basis -- while ``q`` is
        :attr:`spiral_q_crystal`, which ``at_spiral_q`` at a frozen basis
        carries traced so that ``dE/dq`` differentiates it. Lattice coordinates,
        so ``q`` strains with the cell.
        """
        if not self.spiral or self.noncollinear_gga != "grad_m":
            return None
        cell = self.system.cell
        # ``system.spiral_q`` is where the basis is in every move (a frozen-basis
        # ``at_spiral_q`` leaves it there), and the sphere is selected on the
        # cell as built, :attr:`_grad_m_reference_cell`, since a strained copy
        # traces its cell and the selection is frozen with the basis.
        basis_q = np.asarray(self.system.spiral_q, dtype=float)
        dense = self.basis.dense
        key = (tuple(np.round(basis_q, 12)), tuple(dense.grid))
        cache = self.__dict__.setdefault("_grad_m_spiral_box", {})
        if key not in cache:
            cache.clear()
            cache[key] = spiral_box_frequencies(
                dense.grid, self._grad_m_reference_cell, basis_q, dense.ecut)
        miller, inside = cache[key]
        q = getattr(self, "spiral_q_crystal", None)
        if q is None:
            q = basis_q
        return miller, inside, jnp.asarray(q, dtype=cell.precision.real)

    def _axis_argument(self):
        """:attr:`quantization_axis` as the array the compiled potentials take, or ``None``.

        A host array rather than the tuple, for two reasons. Static, the tuple
        made every orientation :meth:`with_texture` turns to a new executable of
        the grid potential. Handed to a ``jit`` as it is, three Python floats,
        it is three dynamic scalars to that ``jit`` but three *literals* in the
        jaxpr of anything tracing around it, so the torque's derivative
        (:mod:`defuqumat.eager` keys on the printed jaxpr) was a new program at
        every orientation on PAW as well. A NumPy array is one dynamic argument
        to the ``jit`` and a hoisted constant of an enclosing trace, whose value
        is never printed. Built from the tuple at each call rather than kept
        beside it, so that the two cannot disagree after a ``copy.copy``; it is
        three numbers. In the grid's real dtype, which is the dtype of the
        magnetization it is projected on.
        """
        axis = self.quantization_axis
        if axis is None:
            return None
        return np.asarray(axis, dtype=self.system.cell.precision.real)

    def becsum(self, wavefunctions, weights, *, rows=None,
               symmetrize: bool = True) -> tuple:
        """``becsum`` for every ultrasoft species, or ``()`` when there are none.

        ``rows`` names the k-points ``wavefunctions`` and ``weights`` hold when
        they are one chunk of a streamed pass (:func:`~defuqumat.batching.k_chunks`):
        the projectors are then that chunk's, built or sliced, and never the
        whole-k array -- which on a ``rebuild`` set this method otherwise
        materialises. ``symmetrize = False`` returns the raw sum over the
        chunk's k-points, so that the chunks can be added before the one
        symmetrisation the whole sum gets (it is linear, so the order is
        exact).
        """
        if not self.is_ultrasoft:
            return ()
        if rows is None and symmetrize and is_host_store(wavefunctions):
            # A streamed store (``SCFResult.wavefunctions`` in memory mode on a
            # card) is walked a chunk at a time rather than put on the device
            # whole (``notes/GPU-MEMORY-NEXT.md`` item 4); the sum is the same.
            return stream_becsum(self, wavefunctions, weights)
        # The whole k-set passes the projectors themselves, which a lazy set
        # rebuilds per k inside the sum rather than stacking (item 7).
        vkb = self.projectors if rows is None else self.projectors_at(rows)
        if self.noncolin:
            values = self._noncollinear_becsum(wavefunctions, weights, vkb)
        else:
            values = becsum(
                wavefunctions, vkb, weights, self.species_channels, self.k_batch,
            )
        if symmetrize and self._becsum_symmetry is not None:
            values = self._becsum_symmetry.apply(values)
        return values

    def finish_becsum(self, values) -> tuple:
        """The symmetrisation :meth:`becsum` skips under ``symmetrize = False``."""
        if self._becsum_symmetry is not None:
            values = self._becsum_symmetry.apply(values)
        return values

    def _build_sticks(self, fft_index, mask, grid, nsticks: int | None = None):
        """The stick layout of a basis, or ``None`` where the layout is the box.

        The one place that reads :attr:`fft_layout`, so every mover that
        rebuilds the sphere (``at_kpoints``, ``at_spiral_q``) keeps the layout
        the calculation was built with.
        """
        if self.fft_layout == "box":
            return None
        return build_sticks(fft_index, mask, grid, nsticks=nsticks)

    def basis_rows(self, rows) -> np.ndarray:
        """The rows of the *basis* list a chunk of states ``rows`` reads.

        The same rows for every regime but one: a spiral's basis list is the
        doubled ``k + q/2, k - q/2`` one, so the state at ``ik`` reads rows
        ``ik`` and ``ik + nk`` -- up block first, as the whole list is laid out.
        """
        # A traced ``rows`` stays traced: the chunked force and stress pass the
        # chunk as an argument so that every chunk shares one compilation.
        xp = jnp if isinstance(rows, jax.Array) else np
        rows = xp.asarray(rows)
        if not self.spiral:
            return rows
        return xp.concatenate([rows, self.system.kpoints.nk + rows])

    def projectors_at(self, rows) -> jnp.ndarray:
        """``vkb`` for the basis rows a chunk of states reads -- built, not sliced, when lazy."""
        return _projector_rows(self.projectors, jnp.asarray(self.basis_rows(rows)))

    def _noncollinear_becsum(self, wavefunctions, weights, vkb=None) -> tuple:
        """``sum_bec`` then ``add_becsum_so``, per species.

        The projector occupations are accumulated as a spin-density *matrix* and
        only then contracted with the spin-orbit coefficients into the
        ``nspin_mag`` real components everything downstream wants. Doing it in
        that order is not an implementation detail: the intermediate is the only
        place the two spin components of the spinor still appear separately, and
        it is what a fully-relativistic species needs in order to know which
        ``j`` shell its occupation belongs to.
        """
        spinors = spinor_becsum(
            wavefunctions[0], self.projectors if vkb is None else vkb,
            weights[0], self.species_channels, self.k_batch, spiral=self.spiral,
        )
        values = []
        for t, block in enumerate(spinors):
            if block is None:
                values.append(None)
                continue
            values.append(
                becsum_transform(
                    jnp.asarray(self.spin_orbit[t].fcoef).astype(block.dtype),
                    block,
                    self.nspin_mag,
                    soc_scale=float(self.system.soc_scale),
                )
            )
        return tuple(values)

    def coefficients(self, potential: jnp.ndarray, ddd_paw=None) -> jnp.ndarray | None:
        """``newd``: the ``D_ij`` the Hamiltonian should use with this potential.

        ``PW/src/newd_acc.f90``. ``D_ij^a = D_ij^(0) + int V_eff(r) Q_ij^a(r) dr``
        with ``V_eff`` the **total** local potential -- ``vltot`` included, which
        ``newq_acc`` folds in through its ``skip_vltot = .false.`` argument. The
        integral is done on the dense grid in G space, where ``Q_ij(G)`` already
        is. ``None`` means "nothing to rebuild": the norm-conserving case, where
        the file's ``D_ij`` is the answer for the whole run.
        """
        if self.noncolin:
            return self._noncollinear_coefficients(potential, ddd_paw)
        if not self.is_ultrasoft:
            return None
        dense = self.basis.dense
        deeq = _newd(
            potential, dense.fft_index, self.projectors.dij, self.augmentation
        )
        # ``add_paw_to_deeq``: the one-centre coefficients enter the nonlocal
        # term in exactly the same place the ultrasoft integral does.
        return deeq if ddd_paw is None else deeq + ddd_paw

    def _noncollinear_coefficients(self, potential, ddd_paw=None):
        """``deeq_nc``: the ``(2, 2, nkb, nkb)`` coefficients of a spinor run.

        Three things happen in the order ``newd_us`` does them, and the order is
        the point:

        1. the augmentation charge is integrated against each component of the
           potential, giving one *scalar* matrix per component;
        2. ``add_paw_to_deeq`` adds PAW's one-centre coefficients to those
           scalars -- **before** the spin transform, not after, because they are
           an addition to the same integral;
        3. only then are the components recombined into spin blocks and
           sandwiched between the spin-orbit coefficients.

        Adding ``ddd_paw`` after step 3 instead would put the one-centre term
        into the wrong spin structure, which converges perfectly well to the
        wrong answer.

        A norm-conserving spin-orbit run has no step 1 or 2 at all -- there is
        no augmentation charge to integrate -- and its coefficients are
        ``dvan_so``, fixed for the whole run.
        """
        if not self.is_ultrasoft:
            return self.dvan_so
        components, cross = self._noncollinear_components(potential, ddd_paw)
        return _newd_noncollinear(
            components, self.dvan_so, self.fcoef_matrix, self.system.soc_scale,
            cross,
        )

    def _noncollinear_components(self, potential, ddd_paw=None):
        """Steps 1 and 2 of :meth:`_noncollinear_coefficients`, before the spin transform.

        ``(components, cross)``: the ``(nspin_mag, nkb, nkb)`` scalar integrals
        ``int V_c Q_ij``, ``ddd_paw`` already added, and a spiral's ready-made
        ``up, down`` block (``None`` otherwise). Kept apart so that a caller
        who needs the sandwich at another ``soc_scale`` than the run's --
        :func:`~defuqumat.workflows.anisotropy.frozen_expectation`, which takes
        the coupled operator minus the reduced one at the same potential --
        reaches the integrals through the same door the SCF does.
        """
        dense = self.basis.dense
        spiral_cross = self.cross_augmentation is not None and potential.shape[0] == 4
        # The pair is gathered on the laboratory sphere the displaced table was
        # built on (:attr:`spiral_dense`), the adjoint of :meth:`augmented`'s
        # scatter, or the energy is right and ``D_ij`` is not.
        # ``D^{up,down}`` of a spiral is the one block whose two projectors sit
        # at different k-points, so its pair of components goes through the
        # displaced table as ``W = V_x + i V_y`` rather than through the
        # resident one; :func:`_newd_noncollinear_integrals` has the rest.
        potential_g = tuple(
            None if spiral_cross and channel in (1, 2)
            else r_to_g(potential[channel], dense.fft_index)
            for channel in range(potential.shape[0])
        )
        transverse_g = None
        if spiral_cross:
            transverse_g = r_to_g(jax.lax.complex(potential[1], potential[2]),
                                  self.spiral_dense.fft_index)
        components, cross = _newd_noncollinear_integrals(
            potential_g, self.augmentation, transverse_g,
            self.cross_augmentation if spiral_cross else None,
        )
        if ddd_paw is not None:
            components = components + ddd_paw
        if spiral_cross:
            # PAW's one-centre transverse term is **not** displaced and is not
            # part of ``cross``. It is the ordinary ``D_x - i D_y`` of the two
            # real components, which is why ``ddd_paw`` is added above, in the
            # channels the spiral zeroed, and folded in here rather than
            # rebuilt. The one-centre terms live inside a sphere around one
            # atom, where the spiral's ``e^{-i q.r}`` is the atom's own
            # constant phase and the radial energy depends on ``|m|``, so they
            # carry no wavevector at all.
            cross = cross + (components[1] - 1j * components[2])
        return components, cross

    def augmented(self, rho_r: jnp.ndarray, becsum_) -> jnp.ndarray:
        """``addusdens``: the augmentation charge added to a real-space density.

        On a **spiral** the transverse pair goes through the displaced table
        instead; see :func:`_addusdens_spiral`.
        """
        if not self.is_ultrasoft:
            return rho_r
        dense = self.basis.dense
        if self.cross_augmentation is not None:
            return _addusdens_spiral(
                rho_r, dense.fft_index, dense.grid,
                self.augmentation, self.cross_augmentation, becsum_,
                self.spiral_dense.fft_index,
            )
        return _addusdens(rho_r, dense.fft_index, dense.grid, self.augmentation, becsum_)

    @property
    def state_fft_index(self) -> jnp.ndarray:
        """The FFT index a whole *spinor* at one k-point needs.

        ``(nk, npwx)`` normally, and ``(nk, 2, npwx)`` for a spin spiral, where
        the two components are on different spheres.
        """
        if not self.spiral:
            return self.fft_index
        nk = self.system.kpoints.nk
        return jnp.stack([self.fft_index[:nk], self.fft_index[nk:]], axis=1)

    @property
    def state_kinetic(self) -> jnp.ndarray:
        """``|k+G|^2`` in the layout a whole *spinor* is stored in.

        ``(nk, 2 npwx)``, the sibling of :attr:`state_fft_index` and the same
        rule: a spiral's two components read different rows of ``kinetic``, so
        the two blocks are laid end to end along the plane-wave axis rather than
        one row being used twice. It is ``SpinorHamiltonian._as_state`` written
        where something that is not the Hamiltonian can reach it -- the energy
        differentiated for ``dE/dq`` is the caller
        (:mod:`defuqumat.forces.spiral`).
        """
        if not self.spiral:
            return jnp.concatenate([self.kinetic, self.kinetic], axis=-1)
        nk = self.system.kpoints.nk
        return jnp.concatenate([self.kinetic[:nk], self.kinetic[nk:]], axis=-1)

    def _spin_rotations(self) -> np.ndarray:
        """``(nsym, 3, 3)``: what each operation does to the magnetization's components.

        ``det(S) (-1)^t_rev S`` -- an axial vector -- in every noncollinear run
        but a spiral, and the **identity** in a spiral: there the operation of
        the spin space group carries the laboratory spin rotation
        ``Rot_z(q . f)``, which the spiral's own phase cancels on the
        rotated-frame components the SCF holds, so each is permuted as a scalar
        (:mod:`defuqumat.system.spiral`). One place for the rule, read by the
        density's symmetriser and by :meth:`symmetrize_directional`.
        """
        rotations = cartesian_rotations(self.system.cell, self.symmetries)
        if self.spiral:
            return np.broadcast_to(np.eye(3), rotations.shape).copy()
        return (magnetization_signs(self.system.cell, self.symmetries)[:, None, None]
                * rotations)

    def symmetrize(self, rho_r: jnp.ndarray) -> jnp.ndarray:
        """Impose the crystal symmetry on a real-space density."""
        if self._symmetry_maps is None:
            return rho_r
        gvectors = self.basis.dense
        if self.nspin_mag == 4:
            return _symmetrize_noncollinear(
                rho_r, gvectors.fft_index, gvectors.grid, self._symmetry_maps,
                self._magnetization_rotations,
            )
        if self._spin_flip_signs is not None:
            return _symmetrize_spin_flip(
                rho_r, gvectors.fft_index, gvectors.grid, self._symmetry_maps,
                self._spin_flip_signs,
            )
        return _symmetrize(rho_r, gvectors.fft_index, gvectors.grid, self._symmetry_maps)

    def symmetry_residual(self, rho_r: jnp.ndarray) -> tuple:
        """How much of a density :meth:`symmetrize` would remove.

        ``(charge, magnetization)``, each ``||f - sym(f)|| / ||f||`` over the
        dense grid, and ``(0.0, 0.0)`` when no symmetry is in force. The
        magnetization figure is ``None`` for a run that carries none.

        **This is a check on the density a run *starts* from, and it is not one
        on the density it produces.** An output density is a sum over an
        irreducible wedge, which is *not* invariant -- putting the rest of the
        zone back is exactly what ``sym_rho`` is for -- so the same number
        computed there is large whenever symmetry is doing its job and says
        nothing. An *input* density is different: the group a run uses is fixed
        for the run, so a seed the group does not leave alone is a seed the
        first iteration will average, and the residual is round-off or it is a
        bug.

        What it catches is P75's failure, one step earlier than the site moments
        do. A stated texture cuts the group down to the operations that preserve
        it (``sgam_at_mag``, and ``sgam_at_collin`` for the collinear case), so
        for a texture that came from a card this is round-off by construction.
        A texture handed in as ``starting_density`` or through
        ``starting_from`` carries no such guarantee: the group belongs to
        whatever the *input file* said, and where that was a ferromagnet or a
        nonmagnetic cell the texture is averaged away at iteration 1 -- after
        which the run converges cleanly to the wrong state.

        The two halves are reported apart for the reason ``scf_accuracy_split``
        reports its two apart: they are different physics with different
        thresholds, and a charge that is invariant tells nothing about a
        magnetization that is not.

        **Everything after the symmetrisation is on the host, and that is not a
        style choice** (:func:`_relative_residual`): dispatching any op here,
        right after the symmetrisation, is where a JAX thread-pool deadlock
        parks -- six hangs of the fast gate, ``OPEN.md`` Part IV item 1. The
        symmetrisation itself stays compiled, because it is the same kernel the
        SCF runs every iteration.

        **The transfer is taken once per array, before the arithmetic, and the
        order matters.** The slices and sums below are eager device ops when
        they are taken on a ``jax.Array``, so writing them that way dispatches
        exactly what this routine exists not to dispatch -- and ``np.asarray``
        on a ``jax.Array`` is the same blocking device-to-host wait a ``float()``
        is, which is where the sixth hang parked. Pulling both arrays across
        first leaves nothing between the compiled symmetrisation and NumPy.
        """
        if self._symmetry_maps is None:
            return 0.0, (None if self.nspin_mag == 1 else 0.0)

        rho_r = jnp.asarray(rho_r)
        symmetrized = np.asarray(self.symmetrize(rho_r))
        host = np.asarray(rho_r)
        if self.nspin_mag == 1:
            pairs = ((symmetrized, host),)
        elif self.nspin_mag == 2:
            # The collinear density is carried as ``(up, down)``, so neither
            # component is the charge or the magnetization on its own.
            pairs = (
                (symmetrized[0] + symmetrized[1], host[0] + host[1]),
                (symmetrized[0] - symmetrized[1], host[0] - host[1]),
            )
        else:
            pairs = ((symmetrized[0], host[0]), (symmetrized[1:4], host[1:4]))
        ratios = [_relative_residual(a, b) for a, b in pairs]
        return (ratios[0], None) if self.nspin_mag == 1 else (ratios[0], ratios[1])

    def symmetrize_directional(self, fields: jnp.ndarray) -> jnp.ndarray:
        """Impose the crystal symmetry on three densities that form a vector.

        ``LR_Modules/symdvscf.f90`` at ``q = 0``. A linear response to a
        perturbation along a *direction* is not three scalar densities: a
        symmetry operation rotates the directions into each other as well, so
        the average that a symmetry-reduced k-set needs is

            drho_a(r) <- (1/N) sum_S R_ab drho_b({S|f}^-1 r),

        with ``R`` the plain cartesian rotation. It is
        :func:`~defuqumat.system.symmetry.symmetrize_magnetization`'s
        construction without the axial sign -- an induced charge density is a
        **polar** vector under the group where a magnetization is an axial one,
        and applying the wrong one is a different symmetry rather than a worse
        average.

        **Skipping it entirely is not an option a shifted grid offers**, which
        is the trap this method exists for. A response is direction-dependent,
        so the usual escape -- run the *whole* k-grid, where the reduction has
        nothing to put back -- only works if that grid is closed under the point
        group, and a **shifted** Monkhorst-Pack grid is not: on fcc silicon
        2304 of the 3072 rotation images of a shifted 4x4x4 grid land off it.
        An unshifted grid is closed exactly, and both routes are tested against
        each other (``tests/regression/test_response.py``).

        **A spinor run's magnetization channels are not three more scalars.**
        At ``nspin_mag = 4`` the induced density carries a spin vector as well
        as a direction, and the two indices transform differently -- the
        perturbation direction is polar and the magnetization is axial, so the
        average is :func:`~defuqumat.system.symmetry.symmetrize_spin_vector_density`'s
        double rotation and not this one applied four times. Rotating only the
        direction is a *different* symmetry: the answer stays real, stays
        smooth, and satisfies the acoustic sum rule, because that rule is a sum
        over atoms and is blind to a transfer between spin components.

        Args:
            fields: ``(3, nspin_mag, n1, n2, n3)`` real, on the dense grid.
        """
        if self._symmetry_maps is None:
            return fields
        gvectors = self.basis.dense
        permutations, phases = self._symmetry_maps
        rotations = jnp.asarray(cartesian_rotations(self.system.cell, self.symmetries))

        def to_g(three):
            return jnp.stack([r_to_g(f, gvectors.fft_index) for f in three])

        def to_r(components):
            return jnp.stack([
                jnp.real(g_to_r(component, gvectors.fft_index, gvectors.grid))
                for component in components
            ])

        def channel(three):
            return to_r(symmetrize_vector_density(
                to_g(three), permutations, phases, rotations
            ))

        fields = jnp.asarray(fields)
        moved = jnp.moveaxis(fields, 1, 0)  # (nspin_mag, 3, ...)
        if self.nspin_mag != 4:
            return jnp.moveaxis(jnp.stack([channel(c) for c in moved]), 0, 1)

        charge = channel(moved[0])
        # ``(3 directions, 3 spin components, ngm)``: the magnetization block,
        # with both indices live.
        block = jnp.stack([to_g(moved[i]) for i in (1, 2, 3)], axis=1)
        rotated = symmetrize_spin_vector_density(
            block, permutations, phases, rotations,
            jnp.asarray(self._spin_rotations()),
        )
        magnetization = jnp.stack([to_r(rotated[:, i]) for i in range(3)])
        return jnp.moveaxis(
            jnp.concatenate([charge[None], magnetization], axis=0), 0, 1
        )

    def symmetrize_atom_tensor(self, tensors) -> np.ndarray:
        """``symtensor``: a rank-2 tensor per atom, carried between atoms.

        Born effective charges. Here rather than at the two call sites in
        :mod:`defuqumat.response.efield` and :mod:`defuqumat.response.born`
        because both of them reached for :attr:`symmetries` directly and so
        **symmetrised a ``nosym`` run** -- the group is kept whole beside
        :attr:`use_symmetry` and is not by itself the group a run uses. The
        stress and the forces got this right by writing the same two-clause
        guard a third and fourth time; writing it once is what this method is
        for.
        """
        from defuqumat.system.symmetry import atom_mapping, symmetrize_atom_tensor

        tensors = np.asarray(tensors)
        if not self.use_symmetry:
            return tensors
        return np.asarray(symmetrize_atom_tensor(
            tensors, self.system.cell, self.symmetries,
            atom_mapping(self.system.cell, self.system.structure, self.symmetries),
        ))

    def symmetrize_atom_pair_tensor(self, tensors, atoms=None) -> np.ndarray:
        """``symdynph_gq`` at ``q = 0``: the force constants' two atom indices.

        The companion of :meth:`symmetrize_atom_displacement` and **not** its
        mirror image: this one carries two atom labels and no spatial argument,
        so it uses ``irt`` where the displacement density needs ``irt^-1``
        (``PLAN.md`` P28a, and the docstrings of both functions in
        :mod:`defuqumat.system.symmetry`). Guarded on :attr:`use_symmetry` for
        the reason :meth:`symmetrize_atom_tensor` is.

        ``atoms``: the tensor is the ``(len(atoms), 3, len(atoms), 3)`` block of
        a subset, which must be a union of orbits; the average over the group
        then reads only entries inside the block, so it is the whole matrix's
        average restricted to it, exactly.
        """
        from defuqumat.system.symmetry import (
            atom_mapping, subset_atom_mapping, symmetrize_atom_pair_tensor,
        )

        tensors = np.asarray(tensors)
        if not self.use_symmetry:
            return tensors
        mapping = atom_mapping(self.system.cell, self.system.structure, self.symmetries)
        if atoms is not None:
            mapping = subset_atom_mapping(mapping, atoms)
        return np.asarray(symmetrize_atom_pair_tensor(
            tensors, self.system.cell, self.symmetries, mapping,
        ))

    def symmetrize_atom_vector(self, vectors, atoms=None) -> np.ndarray:
        """``symvector`` on ``(len(atoms), 3)``: one cartesian vector per displaced atom.

        What a metal's Gamma phonon needs it for is ``sym_def``
        (``LR_Modules/efermi_shift.f90``): the Fermi level's shift per
        displacement, ``def_{a,i} = d e_F / d u_{a,i}``, is the derivative of a
        scalar by a displacement and so transforms as a force does. On a wedge
        the raw shift is a wedge sum and only its average over the group is the
        whole zone's (AUDIT-2026-11-20b #12). Guarded on :attr:`use_symmetry`,
        and ``atoms`` as :meth:`symmetrize_atom_pair_tensor` takes it.
        """
        from defuqumat.system.symmetry import (
            atom_mapping, subset_atom_mapping, symmetrize_vector,
        )

        vectors = np.asarray(vectors, dtype=float)
        if not self.use_symmetry:
            return vectors
        mapping = atom_mapping(self.system.cell, self.system.structure, self.symmetries)
        if atoms is not None:
            mapping = subset_atom_mapping(mapping, atoms)
        return np.asarray(symmetrize_vector(
            vectors, self.system.cell, self.symmetries, mapping,
        ))

    def symmetrize_cartesian_tensor(self, tensor) -> np.ndarray:
        """``symmatrix3`` and its rank-4 sibling: a tensor of any rank.

        The third derivatives are what this is for. P26's elasto-optic tensor
        carries two field labels and two strain labels and P35's ``chi^(2)``
        three field labels, so both are wedge sums with more than one free
        index -- which is the *same* statement that makes the stress need
        ``symmatrix`` and the forces ``symvector``, at a rank Fortran had to
        write out again and this does not.

        Guarded on :attr:`use_symmetry` for the reason
        :meth:`symmetrize_atom_tensor` is.
        """
        from defuqumat.system.symmetry import symmetrize_cartesian_tensor

        tensor = np.asarray(tensor)
        if not self.use_symmetry:
            return tensor
        return np.asarray(symmetrize_cartesian_tensor(
            tensor, self.system.cell, self.symmetries
        ))

    def symmetrize_atom_cartesian_tensor(self, tensors) -> np.ndarray:
        """``symtensor3``: a rank-3 tensor per atom, carried between atoms.

        The Raman tensors. :meth:`symmetrize_atom_tensor` at the rank P35's
        object has, and it uses ``irt`` rather than its inverse for the reason
        that one does -- there is no spatial argument here, only labels.

        Args:
            tensors: ``(nat, 3, ..., 3)``, the atom axis leading.
        """
        from defuqumat.system.symmetry import (
            atom_mapping, symmetrize_atom_cartesian_tensor,
        )

        tensors = np.asarray(tensors)
        if not self.use_symmetry:
            return tensors
        return np.asarray(symmetrize_atom_cartesian_tensor(
            tensors, self.system.cell, self.symmetries,
            atom_mapping(self.system.cell, self.system.structure, self.symmetries),
        ))

    def symmetrize_atom_displacement(self, fields: jnp.ndarray,
                                     atoms=None) -> jnp.ndarray:
        """:meth:`symmetrize_directional` for the ``3 nat`` displacement patterns.

        ``LR_Modules/symdvscf.f90`` at ``q = 0``, for the *phonon* perturbation
        rather than the electric field's. The difference is one index and it is
        not cosmetic: an operation rotates the displacement direction **and**
        carries it to the atom it maps onto, so the average runs over both
        (:func:`~defuqumat.system.symmetry.symmetrize_atom_displacement_density`).
        On diamond silicon the operations that exchange the two sublattices are
        half the group.

        **A spinor with a magnetization** (I79): at ``nspin_mag = 4`` three of
        the channels are the magnetization and are an **axial** vector, so they
        rotate with ``det(R) (-1)^t_rev`` beside the atom permutation and the
        polar rotation of the displacement
        (:func:`~defuqumat.system.symmetry.symmetrize_atom_displacement_spin_density`),
        while the charge channel takes the scalar rule above. Rotating the
        magnetization as three scalars was measured at 66 per cent on the
        field-direction version of this method (``PLAN.md`` P81), which is why
        the double rotation is not optional. Summed over the displaced atom it
        equals :meth:`symmetrize_directional` to 7.1e-15 on the helix
        ``h4-cycloid-90``, and that method's axial rule is checked against the
        whole zone on the same helix; it is a projector, and its walked form
        equals the batched one (``tests/unit/test_magnetic_displacement_symmetry.py``).
        The wedge of a whole dynamical matrix against the whole zone is not yet
        measured (``notes/incompat/I79.md``).

        Args:
            fields: ``(nat, 3, nspin_mag, n1, n2, n3)`` real, on the dense grid,
                or ``(len(atoms), 3, ...)`` for a subset.
            atoms: the displaced atoms when they are a subset of the cell. It
                must be a union of orbits (:func:`~defuqumat.system.symmetry.
                subset_atom_mapping`): the average for ``drho_{a,i}`` reads
                ``drho_{S^-1(a),j}`` for every operation of the group the wedge
                was reduced by, so a subset the group carries outside itself
                has nothing to read there.
        """
        if self._symmetry_maps is None:
            return fields
        gvectors = self.basis.dense
        permutations, phases = self._symmetry_maps
        rotations = jnp.asarray(cartesian_rotations(self.system.cell, self.symmetries))
        mapping = atom_mapping(
            self.system.cell, self.system.structure, self.symmetries
        )
        if atoms is not None:
            mapping = subset_atom_mapping(mapping, atoms)

        def channel(patterns):
            """``patterns``: (nat, 3, n1, n2, n3) for one spin channel."""
            nat, ncart = patterns.shape[:2]
            flat = patterns.reshape((nat * ncart,) + patterns.shape[2:])
            in_g = jnp.stack([r_to_g(f, gvectors.fft_index) for f in flat])
            out_g = symmetrize_atom_displacement_density(
                in_g.reshape((nat, ncart, -1)), permutations, phases,
                rotations, mapping,
            )
            back = jnp.stack([
                jnp.real(g_to_r(component, gvectors.fft_index, gvectors.grid))
                for component in out_g.reshape((nat * ncart, -1))
            ])
            return back.reshape(patterns.shape)

        moved = jnp.moveaxis(jnp.asarray(fields), 2, 0)  # (nspin, nat, 3, ...)
        if self.nspin_mag != 4:
            return jnp.moveaxis(jnp.stack([channel(c) for c in moved]), 0, 2)

        rotated_spin = (
            jnp.asarray(magnetization_signs(self.system.cell, self.symmetries))
            [:, None, None] * rotations
        )
        nat, ncart = moved.shape[1:3]
        charge = channel(moved[0])
        # ``(nat, 3 directions, 3 spin components, ngm)``: the magnetization
        # block with every index live.
        block = jnp.stack([
            jnp.stack([r_to_g(f, gvectors.fft_index)
                       for f in moved[1 + i].reshape((nat * ncart,)
                                                     + moved.shape[3:])])
            .reshape((nat, ncart, -1))
            for i in range(3)
        ], axis=2)
        out_g = symmetrize_atom_displacement_spin_density(
            block, permutations, phases, rotations, rotated_spin, mapping,
        )
        magnetization = jnp.stack([
            jnp.stack([
                jnp.real(g_to_r(component, gvectors.fft_index, gvectors.grid))
                for component in out_g[:, :, i].reshape((nat * ncart, -1))
            ]).reshape(charge.shape)
            for i in range(3)
        ])
        return jnp.moveaxis(
            jnp.concatenate([charge[None], magnetization], axis=0), 0, 2
        )

    def symmetrize_strain_response(self, fields: jnp.ndarray) -> jnp.ndarray:
        """:meth:`symmetrize_directional` for the nine **strain** perturbations.

        ``symdvscf`` again, for the perturbation P26 adds. A strain is a rank-2
        tensor, so an operation rotates *both* of its indices
        (:func:`~defuqumat.system.symmetry.symmetrize_tensor_density`); the
        electric field's version rotates one and the phonon's rotates one and
        permutes the atoms.

        The escape hatch is the same one and so is the trap: a response computed
        on a symmetry-reduced k-set is not what the whole grid would give, and
        running the whole grid instead is only sound when that grid is closed
        under the point group -- true of an unshifted Monkhorst-Pack grid and
        false of a shifted one.

        Args:
            fields: ``(3, 3, nspin_mag, n1, n2, n3)`` real, on the dense grid.
        """
        if self._symmetry_maps is None:
            return fields
        gvectors = self.basis.dense
        permutations, phases = self._symmetry_maps
        rotations = jnp.asarray(cartesian_rotations(self.system.cell, self.symmetries))

        def channel(patterns):
            """``patterns``: (3, 3, n1, n2, n3) for one spin channel."""
            flat = patterns.reshape((9,) + patterns.shape[2:])
            in_g = jnp.stack([r_to_g(f, gvectors.fft_index) for f in flat])
            out_g = symmetrize_tensor_density(
                in_g.reshape((3, 3, -1)), permutations, phases, rotations
            )
            back = jnp.stack([
                jnp.real(g_to_r(component, gvectors.fft_index, gvectors.grid))
                for component in out_g.reshape((9, -1))
            ])
            return back.reshape(patterns.shape)

        moved = jnp.moveaxis(jnp.asarray(fields), 2, 0)  # (nspin, 3, 3, ...)
        return jnp.moveaxis(jnp.stack([channel(c) for c in moved]), 0, 2)

    def density(self, wavefunctions, weights, becsum_=None) -> jnp.ndarray:
        """The symmetrised output density from the occupied states.

        ``sum_band`` runs on the smooth grid, where the wavefunctions are; the
        result is lifted to the dense grid before it is symmetrised, because the
        dense grid is where the density is mixed, where the potential is built
        from it, and -- once there is an augmentation charge -- where the rest
        of it is added.

        A streamed store -- a numpy ``(nspin, nk, nbnd, ndim)`` array, which is
        what ``SCFResult.wavefunctions`` is in memory mode on a card -- is
        walked a chunk at a time (:func:`~defuqumat.scf.streaming.stream_densities`)
        rather than moved to the device whole, and the density is the same to
        round-off (``notes/GPU-MEMORY-NEXT.md`` item 4).
        """
        if is_host_store(wavefunctions):
            return stream_densities(self, wavefunctions, weights,
                                    becsum_=becsum_)[1]
        rho = self.smooth_density(wavefunctions, weights)
        if becsum_ is None:
            becsum_ = self.becsum(wavefunctions, weights)
        return self.finish_density(rho, becsum_)

    def ldos_weights(self, eigenvalues, levels):
        """The weights that turn the density routine into the LDOS at the Fermi level.

        ``w_k delta_sigma(e_F - e_nk)`` in place of the occupations, so that the
        density routine returns ``D(r)``, the local density of states at ``e_F``
        in states per Ry per bohr^3, summed over spin at ``nspin = 1`` because the
        k-weights carry the two. It integrates to ``dN/de_F``.

        **A Gaussian, whatever the run smears with**, of width
        ``max(degauss, LDOS_SIGMA_MIN)``: Methfessel-Paxton's and cold smearing's
        derivatives go negative, and :func:`~defuqumat.scf.mixing.ldos_preconditioner`
        needs ``D >= 0``. Each channel at its own level when the magnetization is
        constrained (``two_fermi_energies``). ``None`` where there are no states
        at the Fermi level to weight: fixed occupations and ``from_input``.

        **Tetrahedra take their own delta**, ``d wg_nk / d e_F``
        (:func:`~defuqumat.scf.tetrahedra.tetrahedron_fermi_weights`), with no
        width and no ``w_k`` factor, since the tetrahedra carry the zone
        measure. Its sum over states is the tetrahedron DOS at ``e_F`` exactly,
        and it is signed (Bloechl's correction, Kawamura's ``wlsm``), which the
        preconditioner's clamp to ``D >= 0`` deals with and records
        (``LDOSPreconditioner.clamped``).
        """
        scheme = self.system.occupations
        if scheme in ("fixed", "from_input"):
            return None
        eigenvalues = jnp.asarray(eigenvalues)
        two_levels = eigenvalues.shape[0] == 2 and "fermi_energy_up" in levels
        if scheme.startswith("tetrahedra"):
            from defuqumat.scf.tetrahedra import tetrahedron_fermi_weights

            if getattr(self, "_tetrahedra", None) is None:
                # The same construction as :meth:`occupations`, which is where
                # the attribute is normally filled.
                self._tetrahedra = tetrahedra_for(
                    scheme, self.system.kpoints, self.symmetries,
                    self.system.cell, self.system.grid_symmetry()
                )
            weights = jnp.asarray(self.system.kpoints.weights)
            channel_levels = (
                (levels["fermi_energy_up"], levels["fermi_energy_down"]) if two_levels
                else (levels["fermi_energy"],) * eigenvalues.shape[0])
            return jnp.stack([
                tetrahedron_fermi_weights(self._tetrahedra, channel, weights, level)
                for channel, level in zip(eigenvalues, channel_levels)
            ])
        sigma = max(float(self.system.degauss), mixing_module.LDOS_SIGMA_MIN)
        if two_levels:
            level = jnp.asarray([levels["fermi_energy_up"],
                                 levels["fermi_energy_down"]])[:, None, None]
        else:
            level = levels["fermi_energy"]
        x = (level - eigenvalues) / sigma
        delta = jnp.exp(-x * x) / (sigma * np.sqrt(np.pi))
        return jnp.asarray(self.system.kpoints.weights)[None, :, None] * delta

    def charge_channel(self, field) -> jnp.ndarray:
        """The charge of a density-shaped field: channel 0, or up plus down."""
        field = jnp.asarray(field)
        if field.shape[0] == 2 and not self.noncolin:
            return field[0] + field[1]
        return field[0]

    def density_and_ldos(self, wavefunctions, weights, ldos_weights):
        """``(becsum, rho, D)``: the density and the LDOS at ``e_F`` from one pass.

        Both are the density routine, which is linear in its weights, so the part
        that reads the states (:meth:`smooth_density`, and :meth:`becsum` before
        its symmetrisation) runs once under ``jax.vmap`` over the two weight sets
        with the states unbatched. JAX leaves every operation that depends on the
        states alone unbatched -- the transforms, ``<beta|psi>`` -- so they are
        done once; only the weighted sums gain the axis. Each set is then
        finished by the unbatched :meth:`finish_becsum` and :meth:`finish_density`,
        so the density is the one :meth:`density` returns, to round-off. ``D`` is
        :meth:`charge_channel` of the finished LDOS, on the dense grid. The
        augmentation charge is part of it, and on a d-metal it is about half of
        it.
        """
        if is_host_store(wavefunctions):
            becsum_, rho, _, _, ldos = stream_densities(
                self, wavefunctions, weights, ldos_weights=ldos_weights)
            return becsum_, rho, ldos
        stacked = jnp.stack([jnp.asarray(weights), jnp.asarray(ldos_weights)])
        smooth = jax.vmap(lambda w: self.smooth_density(wavefunctions, w))(stacked)
        becsums = [(), ()]
        if self.is_ultrasoft:
            raw = jax.vmap(
                lambda w: self.becsum(wavefunctions, w, symmetrize=False))(stacked)
            becsums = [self.finish_becsum(jax.tree_util.tree_map(lambda a: a[i], raw))
                       for i in (0, 1)]
        rho = self.finish_density(smooth[0], becsums[0])
        ldos = self.finish_density(smooth[1], becsums[1])
        return becsums[0], rho, self.charge_channel(ldos)

    def smooth_density(self, wavefunctions, weights, *, rows=None) -> jnp.ndarray:
        """``sum_band``'s ``|psi|^2`` on the smooth grid, before anything else.

        The part of :meth:`density` that reads the wavefunctions, and the part
        a streamed pass adds up chunk by chunk: ``rows`` names the k-points the
        arguments hold, and the per-k FFT indices are sliced to match.
        """
        smooth = self.basis.smooth
        # The stick layout and the plane chunk, when the bands can go through
        # the grid a chunk of planes at a time (:func:`~defuqumat.basis.fft.
        # sticks_density`): not for a spiral, whose two components live on two
        # spheres, nor for gamma storage, whose half sphere the layout does not
        # describe.
        sticks = None
        if (self.plane_chunk is not None and self.sticks is not None
                and not self.spiral and self.fft_index_minus is None):
            sticks = self.sticks if rows is None else Sticks(
                columns=self.sticks.columns[self.basis_rows(rows)],
                index=self.sticks.index[self.basis_rows(rows)],
                grid=self.sticks.grid, nsticks=self.sticks.nsticks)
        plane_chunk = self.plane_chunk if sticks is not None else None
        if self.noncolin:
            index = self.state_fft_index
            return _spinor_density_of_bands(
                wavefunctions[0], index if rows is None else index[rows],
                smooth.grid, weights[0], self.system.cell, self.nspin_mag,
                self.k_batch, self.band_batch, sticks=sticks, plane_chunk=plane_chunk,
            )
        index, minus = self.fft_index, self.fft_index_minus
        if rows is not None:
            index = index[self.basis_rows(rows)]
            minus = None if minus is None else minus[self.basis_rows(rows)]
        return _density_of_bands(
            wavefunctions, index, smooth.grid, weights, self.system.cell,
            self.k_batch, fft_index_minus=minus, band_batch=self.band_batch,
            sticks=sticks, plane_chunk=plane_chunk,
        )

    def finish_density(self, rho_smooth, becsum_) -> jnp.ndarray:
        """Lift to the dense grid, add the augmentation charge, symmetrise.

        All three are linear, which is why a sum of :meth:`smooth_density`
        over chunks can be finished once and be the whole-set density.
        """
        return self.symmetrize(self.augmented(self.lift_density(rho_smooth), becsum_))

    def lift_density(self, rho_smooth) -> jnp.ndarray:
        """``to_dense`` of a density, a spiral's transverse pair on its own sphere.

        The charge and ``m_z`` go up through the resident smooth sphere as on
        every run. A spin spiral's ``(m_x, m_y)`` goes up as ``m'_+`` through
        the displaced one, ``{G : |G - q| < G_s}`` (:attr:`spiral_smooth`),
        which is where ``2 conj(u_up) u_dn`` is band-limited to and what the
        unfolded supercell keeps (:func:`~defuqumat.basis.interpolate.pair_to_dense`).
        Without a separate smooth grid this is the identity either way.
        """
        dense, smooth = self.basis.dense, self.basis.smooth
        if self.spiral_smooth is None or rho_smooth.shape[0] != 4:
            return to_dense(rho_smooth, smooth, dense)
        scalar = to_dense(rho_smooth[::3], smooth, dense)
        pair = pair_to_dense(rho_smooth[1:3], self.spiral_smooth, self.spiral_dense)
        return jnp.stack([scalar[0], pair[0], pair[1], scalar[1]])

    def kinetic_energy_density(self, wavefunctions, weights,
                               symmetrize: bool = True, *, rows=None,
                               finish: bool = True) -> jnp.ndarray:
        """``tau`` from the occupied states, on the **dense** grid, Ry.

        ``sum_band.f90``'s meta-GGA branch, lifted to the dense grid the same
        way the density is -- and for the same reason: the potential is built
        there. QE lifts it through G space too (``rho_r2g`` on the smooth grid,
        ``rho_g2r`` on the dense one, at the end of ``sum_band``).

        **Symmetrised, and it is not optional.** ``sum_band.f90`` calls
        ``sym_rho`` on ``rho%kin_g`` immediately after it calls it on
        ``rho%of_g``, with ``nspin`` and in the ``(up, down)`` representation --
        which is exactly this call. ``tau(r)`` is a scalar field of the crystal
        and has the crystal's symmetry; a sum over an irreducible wedge does
        not, and the gap between the two is not small. On QE's own silicon the
        unsymmetrised ``tau`` is **11% asymmetric** and running with it moves the
        eigenvalues by **0.47 eV** and the total energy by 1.3e-2 Ry
        (``tests/regression/test_mbj.py``). ``symmetrize = False`` exists so
        that number can be measured rather than asserted; nothing should use it.

        ``tau`` is a scalar under the point group in every regime this
        functional runs in, so the density's own ``sym_rho`` serves without a
        new routine -- unlike a *response*, which is a polar vector and needs
        :meth:`symmetrize_directional`.
        """
        if self.kplusg is None:
            raise ValueError(
                "this calculation's functional is not a meta-GGA, so k + G was "
                "never built; tau has no consumer here"
            )
        smooth = self.basis.smooth
        # ``rows``: one chunk of a streamed pass, as in :meth:`smooth_density`;
        # ``finish = False`` then stops before the lift and the symmetrisation,
        # which :meth:`finish_kinetic_energy_density` applies to the sum.
        kplusg = self.kplusg
        if self.noncolin:
            index = self.state_fft_index
            if self.spiral:
                # ``(nk, 2, npwx, 3)``, :attr:`state_fft_index`'s layout: the
                # up component's ``k + q/2 + G`` and the down's ``k - q/2 + G``
                # at each k-point, rows ``ik`` and ``nk + ik`` of the basis list.
                nk = self.system.kpoints.nk
                kplusg = jnp.stack([kplusg[:nk], kplusg[nk:]], axis=1)
                if rows is not None:
                    index, kplusg = index[rows], kplusg[rows]
            elif rows is not None:
                index, kplusg = index[rows], kplusg[self.basis_rows(rows)]
            # ``tau`` is a 2x2 matrix in spin space, carried on the Pauli basis
            # exactly as the density is -- a trace and an axial vector, and the
            # same ``nspin_mag`` decides whether the vector part exists at all.
            tau = _spinor_kinetic_of_bands(
                wavefunctions[0], index, smooth.grid, weights[0],
                self.system.cell, kplusg, self.nspin_mag, self.k_batch,
                self.band_batch,
            )
        else:
            index = self.fft_index
            if rows is not None:
                index = index[self.basis_rows(rows)]
                kplusg = kplusg[self.basis_rows(rows)]
            tau = _kinetic_of_bands(
                wavefunctions, index, smooth.grid, weights,
                self.system.cell, kplusg, self.k_batch,
                # The half sphere needs ``4 (Re h)^2`` where the whole one
                # needs ``|grad psi|^2``: ``i(k+G) c_G`` is *odd* in ``G``, so
                # unlike the density this is not a conjugate fill inside the
                # transform but a different combination after it
                # (:func:`~defuqumat.scf.density.band_kinetic_density`).
                self.gamma_only, self.band_batch,
            )
        if not finish:
            return tau
        return self.finish_kinetic_energy_density(tau, symmetrize)

    def finish_kinetic_energy_density(self, tau, symmetrize: bool = True):
        """The dense-grid lift and the ``sym_rho`` of :meth:`kinetic_energy_density`.

        Lifted as the density is (:meth:`lift_density`): a spin spiral's
        transverse ``tau'_+`` carries the same ``e^{-i q.r}`` as ``m'_+`` and is
        band-limited to the displaced smooth sphere ``{G : |G - q| < G_s}``, so
        it goes up through :attr:`spiral_smooth`. Through the resident sphere
        the shell the two do not share was dropped: on the TB09 hydrogen chain
        at ``ecutrho = 8 ecutwfc`` that is 8.7e-10 of ``|tau'_+|^2`` and 2.4e-6
        of a pair of 0.082 pointwise, where the density's shell is 1.2e-12
        (audit 2026-11-20c #25). Without a separate smooth grid both lifts are
        the identity.
        """
        tau = self.lift_density(tau)
        return self.symmetrize(tau) if symmetrize else tau

    def hamiltonian(self, v_scf: jnp.ndarray, ddd_paw=None, hubbard=None) -> tuple:
        """One :class:`Hamiltonian` per spin channel.

        The kinetic term, the projectors and the local pseudopotential are
        shared; the self-consistent potential and ``D_ij`` are not. Returned as
        a tuple rather than one object with a spin axis because the eigensolver
        is written for a single Hamiltonian and a channel is simply another
        problem to solve -- which is also how QE sees it, its ``2 nks`` k-list
        differing only in which ``vrs(:, isk)`` each point reads.
        """
        return self.hamiltonian_from(self.local_terms(v_scf, ddd_paw), hubbard)

    def local_terms(self, v_scf: jnp.ndarray, ddd_paw=None) -> LocalTerms:
        """The half of :meth:`hamiltonian` that does not depend on the k-points.

        The total local potential on the smooth grid, in both layouts, and
        ``D_ij`` from ``newd``. A caller that builds Hamiltonians at many k-sets
        from one frozen potential -- a Berry phase walks one string at a time --
        builds these once and hands them to :meth:`hamiltonian_from` on each
        :meth:`at_kpoints` copy, which shares the grids, ``vltot`` and the
        augmentation charge they are made from.
        """
        # ``set_vrs`` adds the fixed local pseudopotential to the self-consistent
        # part on the dense grid, and ``interpolate`` hands the wavefunction
        # transforms a smooth-grid copy. ``newd`` reads the *dense* one, since
        # the augmentation charge it integrates against is only representable
        # there.
        #
        # ``set_vrs``: the local pseudopotential is felt in full by both
        # channels of an (up, down) potential and only by the charge component
        # of an (n, m) one. That is *not* the rule an unpolarized density
        # follows -- see as_potential_components -- and using the density's rule
        # here halves the local pseudopotential in an LSDA run.
        total = v_scf + as_potential_components(self.vltot, self.nspin_mag)
        deeq = self.coefficients(total, ddd_paw)
        if self.noncolin and self.spiral_smooth is not None and total.shape[0] == 4:
            # A spiral's ``W = V_x + i V_y`` goes down on the displaced sphere,
            # the one its density came up on (:meth:`lift_density`).
            scalar = to_smooth(total[::3], self.basis.dense, self.basis.smooth)
            pair = pair_to_smooth(total[1:3], self.spiral_dense, self.spiral_smooth)
            potentials = (jnp.stack([scalar[0], pair[0], pair[1], scalar[1]])
                          .astype(self._band_real()),)
        elif self.noncolin:
            potential = jnp.stack([
                to_smooth(component, self.basis.dense, self.basis.smooth)
                for component in total
            ]).astype(self._band_real())
            potentials = (potential,)
        else:
            potentials = tuple(
                to_smooth(total[spin], self.basis.dense, self.basis.smooth)
                .astype(self._band_real())
                for spin in range(self.nspin)
            )
        return LocalTerms(
            potentials=potentials,
            # the same potentials with their xy plane contiguous, which is the
            # layout the stick transforms hold the field in
            waves=tuple(jnp.moveaxis(p, -1, -3) for p in potentials),
            deeq=deeq,
        )

    def hamiltonian_from(self, terms: LocalTerms, hubbard=None) -> tuple:
        """:meth:`hamiltonian` from its k-independent half, built by :meth:`local_terms`.

        ``terms`` may come from another calculation of the same cell and
        datasets on another k-set (:meth:`at_kpoints`); everything with a ``k``
        index is read off this one.
        """
        deeq = terms.deeq
        if self.noncolin:
            return (self._spinor_hamiltonian(terms, hubbard),)
        hamiltonians = []
        for spin in range(self.nspin):
            # ``vhpsi`` is a separate term, not a contribution to ``deeq``: it
            # has its own projectors and its own coefficients. QE *does* fold it
            # into ``deeq`` in ``add_vhub_to_deeq`` -- but only when
            # ``Hubbard_projectors = 'pseudo'``, where the Hubbard projectors
            # *are* the beta functions and the two terms therefore share a
            # separable form. That projector set is refused here.
            hamiltonians.append(Hamiltonian(
                kinetic=self.kinetic.astype(self._band_real()),
                potential=terms.potentials[spin],
                potential_wave=terms.waves[spin],
                sticks=self.sticks,
                fft_index=self.fft_index,
                fft_index_minus=self.fft_index_minus,
                mask=self.basis.planewaves.mask,
                npw=self.hamiltonian_npw,
                projectors=self.projectors,
                grid=self.basis.smooth.grid,
                resolves_differences=self.resolves_differences,
                deeq=None if deeq is None else deeq[spin],
                hubbard=None if hubbard is None else hubbard[spin],
                band_batch=self.band_batch,
                plane_chunk=self.plane_chunk,
            ))
        return tuple(hamiltonians)

    def _spinor_hamiltonian(self, terms: LocalTerms, hubbard=None) -> SpinorHamiltonian:
        """The single noncollinear Hamiltonian, at the given local terms.

        ``hubbard`` is a one-tuple: a spinor has one Hamiltonian on a space
        twice as large, so the DFT+U term's four spin blocks are one operator
        over spinor projector columns rather than one operator per channel.
        """
        return SpinorHamiltonian(
            kinetic=self.kinetic.astype(self._band_real()),
            potential=terms.potentials[0],
            potential_wave=terms.waves[0],
            spiral=self.spiral,
            sticks=self.sticks,
            fft_index=self.fft_index,
            mask=self.basis.planewaves.mask,
            npw=self.hamiltonian_npw,
            projectors=self.projectors,
            deeq=terms.deeq,
            grid=self.basis.smooth.grid,
            resolves_differences=self.resolves_differences,
            qq=self.qq_so,
            hubbard=None if hubbard is None else hubbard[0],
            band_batch=self.band_batch,
            plane_chunk=self.plane_chunk,
        )

    def starting_density(self) -> jnp.ndarray:
        """The superposition of atomic charges, split by ``starting_magnetization``.

        ``atomic_rho_g``: the total is the sum of the species' tabulated atomic
        charges, and the magnetization is the same sum weighted by each species'
        ``starting_magnetization``. Nothing else in the calculation breaks the
        spin symmetry -- with every ``starting_magnetization`` at zero the two
        channels start identical, stay identical, and the run converges to the
        unpolarized solution, which for a symmetric crystal is always a
        stationary point. That is why QE demands the input variable rather than
        finding the magnetic state on its own.
        """
        dense = self.basis.dense
        if self.nspin_mag == 1:
            rho_g = starting_charge(
                self.pseudos, self.system.structure, self.system.cell, dense,
                self.nelec,
            )
            return jnp.real(g_to_r(rho_g, dense.fft_index, dense.grid))[None]

        if self.noncolin:
            return self._noncollinear_starting_density()

        rho_g, magnetization_g = starting_charge(
            self.pseudos, self.system.structure, self.system.cell, dense, self.nelec,
            magnetization=self.spin_weights[0] - self.spin_weights[1],
            per_atom=self._per_atom_magnetization(axis=2),
        )
        channels = jnp.stack([rho_g + magnetization_g, rho_g - magnetization_g]) / 2.0
        return jnp.real(g_to_r(channels, dense.fft_index, dense.grid))

    def _noncollinear_starting_density(self) -> jnp.ndarray:
        """``atomic_rho_g`` with ``nspin = 4``: charge, and a magnetization vector.

        The magnetization is the same superposition of atomic charges the
        collinear case builds, once per cartesian component, with each species'
        contribution weighted by its ``starting_magnetization`` *and* by the
        direction ``(angle1, angle2)`` points in. Three sums rather than one is
        the whole difference -- and it is why the angles are per species: two
        sublattices pointing different ways is exactly what a noncollinear
        calculation exists to describe, and a single common axis would make it a
        collinear one in disguise.
        """
        dense = self.basis.dense
        directions = self.magnetization_directions  # (ntyp, 3)
        magnitudes = self.starting_magnetization
        components = []
        rho_g = None
        for axis in range(3):
            rho_g, component = starting_charge(
                self.pseudos, self.system.structure, self.system.cell, dense,
                self.nelec, magnetization=magnitudes * directions[:, axis],
                per_atom=self._per_atom_magnetization(axis),
            )
            components.append(component)
        channels = jnp.stack([rho_g, *components])
        return jnp.real(g_to_r(channels, dense.fft_index, dense.grid))


    def _per_atom_magnetization(self, axis: int):
        """One cartesian component of each atom's starting moment, or ``None``.

        ``None`` where the ``STARTING_MOMENTS`` card is absent, which leaves the
        per-species path exactly as it was -- the card is the only thing that
        can say something a per-species number cannot.

        **The card was validated, documented as overriding all three of
        ``starting_magnetization``/``angle1``/``angle2``, and then reached only
        the constraint field.** So it started the per-species ferromagnet and
        penalised it toward the texture, rather than starting the texture; on a
        two-atom antiferromagnet given nothing else it started the two sites
        parallel and let a penalty pull one of them round. :attr:`System.local_moments`
        already folds the card over the per-species values in exactly the order
        the documentation states, so this is that array read a component at a
        time.

        **The other two consumers of the card now see it too**, which they did
        not: :meth:`_becsum_split_per_atom` gives an ultrasoft or PAW dataset's
        atomic ``becsum`` one row per atom, and :func:`initial_ns_noncollinear`
        takes its axis per slot. :attr:`spin_weights` says why that matters --
        "the two starting guesses have to agree about how polarized the atom is
        or the first iteration contradicts itself" -- and that sentence only
        means anything per *atom* once a texture is stateable. Checked on two
        PAW oxygens at 90 degrees in
        ``tests/unit/test_textured_seeding.py``: the sphere-integrated moment
        of the starting charge and the one-centre ``becsum`` agree in direction
        to 7.5e-6 on both sites, where the per-species split had them 90
        degrees apart on one.
        """
        if not self.system.starting_moments:
            return None
        return self.local_seed_weights[:, axis]

    @property
    def local_seed_weights(self) -> np.ndarray:
        """``(nat, 3)``: each atom's card moment as a **fraction of its charge**.

        The card is in **Bohr magnetons** -- that is what it is documented as in
        four places, what the ``atomic`` constraint aims at, and what
        ``get_locals`` reports back -- but what the starting density needs is a
        *weight* on that species' tabulated atomic charge, exactly as
        ``starting_magnetization`` is. So the rows are divided by the valence
        charge here, and nowhere else.

        **This division belongs to the seed alone.** ``System.local_moments``
        stays in Bohr magnetons, which is what the magnetic symmetry filter and
        the constraint targets read -- the filter tests a pattern of *physical*
        moments, and dividing a two-species texture by two different valence
        charges would change that pattern into one nothing physical has.

        Before this, a row of ``(0, 0, 1.0)`` seeded **6.0** mu_B on an oxygen
        atom and ``(0, 0, 3.0)`` seeded 18 and a channel of **-6 electrons**.
        The clamp is the same one ``starting_magnetization`` gets and for the
        same reason: a moment larger than the atom's valence charge is not one
        an atomic superposition can express.
        """
        moments = np.asarray(self.system.local_moments, dtype=float)
        types = np.asarray(self.system.structure.types, dtype=int)
        valence = np.array(
            [float(self.pseudos[t].z_valence) for t in types]
        )[:, None]
        weights = moments / valence
        # **On the norm, not component by component.** What must stay positive
        # is ``(n - |m|)/2``, so the bound is on ``|m|``: a row of
        # ``(0.8, 0.8, 0.8) Z_v`` has no component above 1 and a length of
        # 1.39, and a component-wise clip would pass it straight through into a
        # negative channel. Rescaling the row keeps its *direction*, which is
        # the part of a texture that matters.
        lengths = (
            np.linalg.norm(weights, axis=1) if weights.size else np.zeros(0)
        )
        longest = float(lengths.max()) if lengths.size else 0.0
        if longest > 1.0:
            warnings.warn(
                f"a STARTING_MOMENTS row asks for more moment than the atom has "
                f"valence charge (the longest is {longest:.3f} times it), which "
                f"an atomic superposition cannot seed -- a channel density would "
                f"go negative. The rows are in Bohr magnetons; they are shortened "
                f"to the valence charge for the starting guess, keeping their "
                f"direction, and the SCF is free to move away from it. The "
                f"constraint targets, if any, are not clamped",
                stacklevel=2,
            )
        scale = np.where(lengths > 1.0, lengths, 1.0)[:, None]
        return weights / scale

    @property
    def starting_magnetization(self) -> np.ndarray:
        """``starting_magnetization`` per species, in QE's units, padded to ``ntyp``.

        **A value at or above 1 is read as Bohr magnetons and divided by the
        valence charge**, which is `input.f90:1482-1483` (QE 7.5) and is not
        optional if the same input file is to mean the same thing in both codes:

            IF (ANY(ABS(starting_magnetization(1:nsp)) >= 1)) &
                 starting_magnetization = starting_magnetization / zv

        Two details of that line are easy to lose and both are kept. It is
        triggered by **any** species reaching 1 and then applied to **every**
        species, each by its own ``zv`` -- so one species written in Bohr
        magnetons reinterprets the whole card. And it sits outside the
        ``noncolin`` block and outside the ``constrained_magnetization``
        ``SELECT``, so it is unconditional.

        The clamp at `:1510-1514` is **not** unconditional -- QE applies it
        inside ``CASE('none')`` -- and it is what stops a channel density going
        negative: without it ``starting_magnetization = 2`` splits an oxygen
        atom into 9 up and **-3 down** electrons, which is not a density.

        This is the *seeding* number only. ``constraint_targets`` is built from
        ``system.starting_magnetization`` directly and is deliberately left
        alone: ``get_locals`` returns Bohr magnetons and a constraint aims at
        exactly the number the user wrote. That is a departure from ``pw.x``,
        which divides before it builds ``mcons`` (``input.f90:1540-1549``), so
        under ``'atomic'`` with a value at or above 1 the two codes aim at
        targets a factor ``zv`` apart, and the warning below names it.
        """
        return _starting_magnetization(self.system, self.pseudos, warn=True)

    def _compute_ux(self):
        """``compute_ux`` on this system: :func:`~defuqumat.scf.potential.fixed_quantization_axis` of ``m_loc``.

        ``m_loc`` as ``setup.f90`` builds it for ``compute_ux``: each species'
        ``starting_magnetization`` in ``pw.x``'s units, after the ``zv``
        division and the clamp (:attr:`starting_magnetization`, whose warning is
        about the starting guess and is not repeated here), times its direction.
        ``compute_ux``'s parallel test is on these lengths, so the raw input
        values of :attr:`System.local_moments` would not do once any species is
        written in Bohr magnetons (AUDIT-2026-11-20b #4). A ``STARTING_MOMENTS``
        card is handed over as it is, with ``card`` set. ``B_field`` is read
        when no atom has a moment, as the function says.
        """
        system = self.system
        if len(getattr(system, "starting_moments", ())):
            return fixed_quantization_axis(system.local_moments, system.b_field,
                                           card=True)
        types = np.asarray(system.structure.types, dtype=int)
        magnitudes = _starting_magnetization(system, self.pseudos, warn=False)
        moments = magnitudes[types, None] * self.magnetization_directions[types]
        return fixed_quantization_axis(moments, system.b_field)

    @property
    def magnetization_directions(self) -> np.ndarray:
        """``(ntyp, 3)`` unit vectors from ``angle1``/``angle2``, in degrees.

        ``input.f90`` converts the input's degrees to radians and
        ``angle1``/``angle2`` are the polar and azimuthal angles of that
        species' moment; both default to zero, which points along ``z`` and is
        what makes an unspecified noncollinear run start out collinear.
        """
        ntyp = self.system.structure.ntyp
        theta = np.zeros(ntyp)
        phi = np.zeros(ntyp)
        for target, given in ((theta, self.system.angle1), (phi, self.system.angle2)):
            values = np.asarray(given, dtype=float)
            target[: values.size] = np.radians(values[:ntyp])
        return np.stack([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ], axis=1)

    @property
    def spin_weights(self) -> np.ndarray:
        """``0.5 (1 +- starting_magnetization)`` per species, or ``[1]``.

        The split ``PAW_atomic_becsum`` applies to the reference occupations,
        which is the same split :meth:`starting_density` applies to the atomic
        charge -- the two starting guesses have to agree about how polarized the
        atom is or the first iteration contradicts itself.
        """
        if self.nspin == 1:
            return np.ones((1, self.system.structure.ntyp))
        # :attr:`starting_magnetization` and **not** a second copy of the
        # padding: QE's Bohr-magneton rule and its clamp live there, and this
        # method had its own copy of the three lines, which is how the rule
        # came to be applied to the noncollinear seed and not the collinear
        # one. The two guesses have to agree about how polarized the atom is.
        magnetization = self.starting_magnetization
        return 0.5 * np.stack([1.0 + magnetization, 1.0 - magnetization])

    def _spiral_site_turn(self):
        """The turn that makes a spiral's starting site objects agree with its density, or ``None``.

        The starting density lays the input direction in the frame that turns with
        ``q`` (the turning-frame angle ``phi'_a``), while ``becsum`` and ``ns`` are
        laboratory values of the atom at its stored position, whose transverse part
        carries ``exp(-i q.tau_a)`` (``notes/spin-orbital/stage6/TRANSPORT.md``). So
        the site objects laid along the input direction are turned by
        ``-2 pi q.x_a``: the transport from ``q = 0`` to ``q``
        (:class:`~defuqumat.scf.spiral_transport.SpiralTransport`). Without it the
        first iteration contradicts itself by an angle with no bound: measured on the
        hydrogen chain with a U at q = 0.25, the atom stored at crystal z = 1.8 (162
        degrees) converged without a moment, 43.4 mRy above the magnetic state, from
        the unturned start, and to the magnetic state in 9 iterations from the turned
        one (``PLAN.md`` P216, the second read's ``review/start_far.log``).
        """
        if not self.spiral:
            return None
        from defuqumat.scf.spiral_transport import SpiralTransport

        turn = SpiralTransport.between(self.system, (0.0, 0.0, 0.0), self.system.spiral_q)
        return None if turn.is_identity else turn

    def starting_becsum(self) -> tuple:
        """The projector occupations of isolated atoms (``PAW_atomic_becsum``).

        PAW needs a ``becsum`` before there are any wavefunctions, because the
        one-centre potential enters the very first Hamiltonian. QE takes it from
        the reference occupations the pseudopotential file records, spread evenly
        over the ``2l+1`` channels of each projector -- the atom's own ground
        state, which is the same information the starting density comes from.
        """
        if not self.is_ultrasoft:
            return ()
        becsum = []
        for t, atoms in enumerate(self.augmentation.species_atoms):
            channels = self.species_channels[t]
            if channels is None or not atoms:
                becsum.append(None)
                continue
            pseudo = self.pseudos[t]
            occupations = (
                pseudo.paw.occupations if pseudo.paw is not None
                else np.zeros(pseudo.nbeta)
            )
            diagonal = np.array([
                occupations[nb] / (2 * l + 1) for nb, l, _ in projector_channels(pseudo)
            ])
            # ``(natom, nspin_mag)`` -- one row per atom rather than one per
            # species, so a ``STARTING_MOMENTS`` texture reaches the one-centre
            # occupations and not only the charge.
            split = self._becsum_split_per_atom(t, atoms)
            per_atom_spin = split[:, :, None] * diagonal[None, None, :]
            becsum.append(
                jnp.stack([
                    jnp.stack([
                        jnp.diag(jnp.asarray(per_atom_spin[a, s]))
                        for a in range(len(atoms))
                    ])
                    for s in range(self.nspin_mag)
                ])
            )
        turn = self._spiral_site_turn()
        if turn is not None:
            # The transverse components turned to the laboratory value at the
            # atom, as the starting ``ns`` (``_spiral_site_turn``).
            from defuqumat.scf.spiral_transport import transport_becsum

            return transport_becsum(tuple(becsum), self.augmentation.species_atoms, turn)
        return tuple(becsum)

    def _becsum_split(self, t: int) -> np.ndarray:
        """How one species' reference occupations divide over ``nspin_mag``.

        ``PAW_atomic_becsum``. Collinear: the ``(1 +- m)/2`` pair. Noncollinear
        with a magnetization: the occupation itself, then ``m`` times the
        direction it points in -- which is the same information written in the
        other representation, and has to agree with what
        :meth:`_noncollinear_starting_density` does to the charge or the first
        iteration contradicts itself.
        """
        if not self.noncolin:
            return self.spin_weights[:, t]
        if self.nspin_mag == 1:
            return np.ones(1)
        moment = self.starting_magnetization[t] * self.magnetization_directions[t]
        return np.concatenate([[1.0], moment])

    def _becsum_split_per_atom(self, t: int, atoms) -> np.ndarray:
        """``(natom_of_species, nspin_mag)``: the split, one row per *atom*.

        The per-species version above starts every atom of a species pointing
        the same way. With a ``STARTING_MOMENTS`` card that is wrong in exactly
        the case the card exists for: the charge density carries the texture and
        the one-centre occupations do not, so iteration 1 contradicts itself on
        a PAW or ultrasoft dataset -- and for PAW the one-centre terms are a
        *function* of ``becsum``, so the contradiction is in the Hamiltonian and
        not only in the guess.

        The rows are :meth:`local_seed_weights`, the card divided by each atom's
        valence charge, because that is the same weight
        :meth:`_noncollinear_starting_density` applies to the tabulated atomic
        charge -- the two guesses have to agree about how polarized each atom
        is, which is what :attr:`spin_weights` says one species at a time.
        """
        rows = self._becsum_split(t)
        if self.nspin_mag == 1 or not self.system.starting_moments:
            return np.broadcast_to(rows, (len(atoms), rows.size))
        weights = self.local_seed_weights[np.asarray(atoms, dtype=int)]
        if not self.noncolin:
            # **The collinear case is not a special case any more.** A card is
            # accepted for ``nspin = 2`` as long as x and y vanish, and a
            # one-species antiferromagnet written that way now converges
            # (P77) -- so leaving this branch per species would put a
            # *ferromagnetic* ``becsum`` beside an antiferromagnetic charge on
            # any ultrasoft or PAW dataset, which is the same iteration-1
            # contradiction one regime over. The z column is the whole moment
            # a collinear run has.
            along_z = weights[:, 2]
            return 0.5 * np.stack([1.0 + along_z, 1.0 - along_z], axis=1)
        return np.concatenate([np.ones((len(atoms), 1)), weights], axis=1)

    def starting_wavefunctions(self, hamiltonians, nbnd: int, span=None,
                               rows=None, startingwfc: str = "atomic+random"
                               ) -> jnp.ndarray:
        """The first guess at the wavefunctions, from the atomic orbitals.

        QE's ``wfcinit``: build the pseudo-atomic orbitals of every atom, then
        diagonalise the Hamiltonian inside their span. What comes out is not the
        answer, but it is close enough that the first Davidson call costs two
        steps instead of eight -- the atoms already know roughly where their
        electrons are, and the pseudopotential file carries that knowledge.

        Falls back to random vectors for a pseudopotential with no ``PP_PSWFC``
        section, and tops up with them when a species has fewer orbitals than
        the calculation has bands.

        ``startingwfc`` is ``pw.x``'s variable. Under ``'atomic+random'``, the
        default here as in ``pw.x``, every coefficient of the atomic orbitals
        is multiplied by ``1 + 0.05 rr1 exp(2 pi i rr2)``
        (:func:`atomic_random_factor`) **when there is no random top-up**, that
        is when the orbitals number at least ``nbnd``, which is exactly
        ``wfcinit.f90:324-356``. ``'atomic'`` is the start without the factor.
        The factor is there because the atomic span keeps the symmetry of the
        crystal and the Davidson corrections keep the symmetry sectors of the
        vectors they start from: a state of a sector the span does not reach
        then never enters, and the SCF converges, quietly, to the wrong
        occupied manifold. Measured on bismuthene at 12/96 Ry (scalar
        ultrasoft PBE, ``nbnd = nocc = 15`` against 18 atomic orbitals):
        -259.3604365474 Ry from ``'atomic'``, 47.3 mRy above the
        -259.4077281706 Ry a random top-up reaches
        (``notes/incompat/startingwfc.md``). A given ``span`` is never
        perturbed: it is the caller's set of vectors, not the atomic orbitals.

        ``span`` replaces the atomic orbitals with any other set of vectors --
        ``(nk, nvec, npol npwx)`` shared by every channel, or one set per channel
        with a leading axis. **It is a span and not a set of wavefunctions**:
        what follows is the same Rayleigh-Ritz, so the vectors need not be
        orthonormal in the target's overlap operator, need not number ``nbnd``,
        and need not be sorted. That is what makes it safe to hand over the
        converged states of a *different* spin regime
        (:mod:`defuqumat.scf.continuation`).

        ``rows`` builds the start for one streamed chunk of k-points only --
        their orbitals, their random top-up, their Rayleigh-Ritz -- and
        returns ``(nspin, len(rows), nbnd, ndim)``. Every piece is per k-point
        (the random vectors use one fixed key at every k), so the chunks
        together are the whole-set start. Not to the last bit: a chunk's atomic
        orbitals differ from the whole set's by 2.0e-16 on eight-k-point
        silicon, the batch shape being different
        (``notes/incompat/startingwfc.md``), and the ``atomic+random`` factor,
        which has no k axis, adds nothing to that.
        """
        require_known_startingwfc(startingwfc)
        if rows is not None:
            rows = np.asarray(rows)
            basis_rows = self.basis_rows(rows)
            planewaves = _planewaves_rows(self.basis.planewaves, basis_rows)
            kpoints = _kpoints_rows(self.basis_kpoints, basis_rows)
        else:
            planewaves, kpoints = self.basis.planewaves, self.basis_kpoints
        if span is None:
            if self._starts_from_spin_angle_functions():
                # ``atomic_wfc_so``: the ``|l j m_j>`` themselves, which is what
                # ``wfcinit`` builds for a fully-relativistic dataset. The
                # *count* is the reason this is not merely a better-conditioned
                # start -- see the method's docstring.
                atomic = spinor_atomic_wavefunctions(
                    self.pseudos, self.system.structure, self.system.cell,
                    self.basis.smooth, planewaves, kpoints, lspinorb=True,
                )
            else:
                atomic = atomic_wavefunctions(
                    self.pseudos, self.system.structure, self.system.cell,
                    self.basis.smooth, planewaves, kpoints,
                )
                if self.noncolin:
                    atomic = self._as_spinors(atomic)
        else:
            expected = self.npol * self.basis.npwx
            # ``hamiltonians[0].nk`` and not ``basis_kpoints.nk``: a spiral's
            # basis list is the doubled one (``k +- q/2``) while its *states*
            # number one per physical k-point.
            nk = hamiltonians[0].nk
            held, sliced = nk, False
            if isinstance(span, PoolStore):
                # **A k-point pool's span is addressed by position, not by
                # row.** Its array holds the rows ``span.rows`` names, so the
                # global rows asked for are looked up there. Under pools
                # ``run_scf`` has already moved the rows into this run's layout
                # (``Pools.redistribute``), so a row it does not hold here is a
                # pool's share handed to a caller with no transport to the other
                # pools (one process, or this method called directly), refused
                # rather than read from the wrong k-point.
                if span.nk != nk or span.array.shape[-1] != expected:
                    raise ValueError(
                        f"a pool's span of {span.nk} k-points and "
                        f"{span.array.shape[-1]} coefficients per state; this "
                        f"calculation needs {nk} and {expected}")
                wanted = np.arange(nk) if rows is None else np.asarray(rows)
                where = {int(row): position for position, row in enumerate(span.rows)}
                missing_rows = [int(row) for row in wanted if int(row) not in where]
                if missing_rows:
                    raise NotImplementedError(
                        f"the seed's states were held by a different k-point pool "
                        f"layout: this pool needs rows {missing_rows} and the seed "
                        f"holds {span.rows[0]} to {span.rows[-1]}, and only "
                        f"run_scf under k-point pools moves rows between pools; "
                        f"seed a pooled run_scf with it, or seed from the density "
                        f"alone")
                span = span.array[..., [where[int(row)] for row in wanted], :, :]
                held, sliced = len(wanted), True
            if np.shape(span)[-1] != expected or np.shape(span)[-3] != held:
                raise ValueError(
                    f"span has shape {tuple(np.shape(span))}; this calculation "
                    f"needs (..., {nk}, nvec, {expected})"
                )
            # Sliced where it lives -- a streamed run's span is a host array,
            # and bringing it across whole is what streaming exists to avoid.
            atomic = jnp.asarray(span if rows is None or sliced else span[..., rows, :, :])

        # One span per channel, or one shared by all of them -- which is what
        # the atomic orbitals are, since what splits the channels is the
        # Hamiltonian they are diagonalised inside and not the vectors.
        per_channel = atomic.ndim == 4
        missing = nbnd - atomic.shape[-2]
        if missing > 0:
            # Aluminium has four atomic orbitals and a smeared calculation asks
            # for six bands; the rest are random, exactly as QE tops up.
            ndim = self.npol * self.basis.npwx
            # One row per *state*, which for a spiral means the two components'
            # rows side by side rather than one row used twice.
            reference = hamiltonians[0]
            kinetic = (
                reference.state_kinetic if self.noncolin
                else jnp.tile(self.kinetic, (1, self.npol))
            )
            mask = (
                reference.state_mask if self.noncolin
                else jnp.tile(self.basis.planewaves.mask, (1, self.npol))
            )
            if rows is not None:
                kinetic, mask = kinetic[rows], mask[rows]
            # Drawn at the sphere's own width, which padding (a spiral scan's
            # ``widths``) leaves unchanged since it only appends columns, so a
            # padded run tops up with the unpadded run's numbers. For every
            # unpadded basis the two widths are one and the draw is unchanged.
            own = int(np.asarray(self.basis.planewaves.mask).sum(-1).max())
            # Called once per SCF outside any trace, so compiled by its
            # structure rather than once per run (:mod:`defuqumat.eager`).
            extra = compiled(
                lambda arrays: map_k(
                    lambda one: starting_vectors(
                        None, missing, ndim, one[0], one[1], atomic.dtype,
                        npol=self.npol, width=own,
                    ),
                    arrays,
                    batch=self.k_batch,
                ),
                (kinetic, mask),
            )
            if per_channel:
                extra = jnp.broadcast_to(extra[None], atomic.shape[:1] + extra.shape)
            atomic = jnp.concatenate([atomic, extra], axis=-2)
        elif span is None and startingwfc == "atomic+random":
            # ``wfcinit``'s randomization, only where there is no top-up
            # (``n_starting_wfc == n_starting_atomic_wfc``). One factor for every
            # k-point and both channels, drawn in the cell's precision before
            # the cast below, so neither the chunking nor ``band_precision``
            # changes the numbers.
            own = int(np.asarray(self.basis.planewaves.mask).sum(-1).max())
            atomic = atomic * atomic_random_factor(
                atomic.shape[-2], self.npol, own, self.basis.npwx, atomic.dtype)

        # Built in the cell's precision and rotated in the bands'.
        atomic = atomic.astype(jnp.dtype(self.projector_core.complex_dtype or atomic.dtype))
        # One Rayleigh-Ritz per channel. A shared span -- the atomic orbitals,
        # or another regime's states -- seeds both channels with the same
        # vectors, and what splits them is the Hamiltonian they are diagonalised
        # inside, which is already spin-split at the first iteration because the
        # starting density is.
        return jnp.stack([
            _rotate_all(
                hamiltonian, atomic[channel] if per_channel else atomic,
                nbnd, self.k_batch,
                None if rows is None else jnp.asarray(rows),
            )[1]
            for channel, hamiltonian in enumerate(hamiltonians)
        ])

    def _starts_from_spin_angle_functions(self) -> bool:
        """Whether ``wfcinit`` would build ``|l j m_j>`` rather than doubling.

        ``n_atom_wfc``'s noncollinear count is ``sum (2j + 1)`` for a
        fully-relativistic dataset and ``sum 2 (2l + 1)`` otherwise, and those
        are different numbers -- 12 against 22 for ``Pt.rel-pz-n-rrkjus``,
        whose two ``6P`` channels carry a negative occupation and are skipped by
        both. **That count is not a detail, it decides whether the random
        vectors get added at all**, which is what the docstring below used to
        get wrong. A spiral keeps the doubling: its dataset is relativistic
        only at ``soc_scale = 0``, where nothing in the Hamiltonian couples spin
        to orbit, and its two components live on different spheres, so a
        spin-angle function, which puts both spin components on one sphere, is
        not a state of its layout at all.

        ``lspinorb`` is in the condition to state the precondition rather than
        to change the answer: ``spinor_orbital_blocks`` refuses a relativistic
        dataset without it, and :meth:`__init__` ``j``-averages such a dataset
        before anything reads it (QE's ``average_pp``, I123), so
        ``self.pseudos`` has no ``has_so`` left without ``lspinorb`` and the
        combination cannot reach here either way.
        """
        return (
            self.noncolin
            and self.lspinorb
            and not self.spiral
            and any(pseudo.has_so for pseudo in self.pseudos)
        )

    def _as_spinors(self, atomic: jnp.ndarray) -> jnp.ndarray:
        """Scalar atomic orbitals -> twice as many spinors, ``(nk, 2 n, 2 npwx)``.

        Each orbital is used twice, once in each spin component, which is
        exactly QE's ``atomic_wfc_nc`` and is right for a dataset with no ``j``
        channels -- ``n_atom_wfc`` counts ``2 (2l + 1)`` there.

        **It is wrong for a fully-relativistic one, and not merely as a slower
        start**, which is what this docstring used to say. QE builds the
        ``j``-resolved spin-angle functions there (``atomic_wfc_so``), and their
        count is ``sum (2j + 1)`` -- 12 against this doubling's 22 for
        ``Pt.rel-pz-n-rrkjus``. Since ``wfcinit`` tops the atomic set up with
        random vectors only when it is shorter than ``nbnd``, producing 22
        removes that top-up, and with it the only part of the span with generic
        angular character: a state no atomic orbital of the dataset carries is
        then unreachable, because the residual correction cannot leave a
        subspace the Hamiltonian preserves. That was a converged, plausible,
        0.20 Ry wrong answer (``notes/GAPS.md`` §2c).
        :meth:`_starts_from_spin_angle_functions` is the guard.
        """
        if self.spiral:
            # The two halves of the doubled list are the two components'
            # orbitals -- at ``k + q/2`` and at ``k - q/2`` -- so each one seeds
            # its own component and neither seeds the other. Half the rows
            # rather than ``kpoints.nk``, so that one streamed chunk's doubled
            # list splits the same way the whole one does.
            nk = atomic.shape[0] // 2
            upper, lower = atomic[:nk], atomic[nk:]
            up = jnp.concatenate([upper, jnp.zeros_like(upper)], axis=-1)
            down = jnp.concatenate([jnp.zeros_like(lower), lower], axis=-1)
            return jnp.concatenate([up, down], axis=1)
        nk, count, npwx = atomic.shape
        zero = jnp.zeros_like(atomic)
        up = jnp.concatenate([atomic, zero], axis=-1)
        down = jnp.concatenate([zero, atomic], axis=-1)
        return jnp.concatenate([up, down], axis=1)

    def diagonalize(self, hamiltonians, nbnd: int, psi0=None, ethr=None,
                    return_steps: bool = False, *, nbuffer: int = 0,
                    exit_residual=None):
        """Solve at every k-point of every channel.

        Returns ``(eigenvalues, wavefunctions)`` shaped ``(nspin, nk, nbnd)``
        and ``(nspin, nk, nbnd, npwx)``.

        ``psi0`` is the previous iteration's wavefunctions. Passing them is what
        makes an iterative solver cheap after the first SCF iteration: the
        density moves a little, so the eigenvectors do too, and Davidson starts
        one step away from the answer instead of from a random guess.

        ``ethr`` is how accurately to converge each eigenvalue. A scalar holds
        every band to the same threshold; a ``(nspin, nk, nbnd)`` array is QE's
        per-band one (:func:`band_thresholds`) and is sliced per channel exactly
        as ``psi0`` is. A direct solver ignores both.

        ``return_steps`` adds two ``(nspin, nk)`` arrays: how many Davidson
        steps each solve took, and how many bands it left unsettled. They are
        the solver's own loop counters, so nothing extra is computed and nothing
        is read on the host inside the loop.

        ``nbuffer`` and ``exit_residual`` are the eigensolver's buffer bands and
        residual check at the exit
        (:func:`~defuqumat.solvers.davidson.davidson_eigensolver`), for a
        fixed-density solve; ``nbnd`` is then the solved block and the arrays
        hold ``nbnd - nbuffer`` bands, sliced inside the compiled solve, so the
        stack below never holds a buffer row. With ``return_steps`` and either
        set, two more ``(nspin, nk)`` arrays follow, the edge gap and the
        largest residual. They are passed on only when set, so the SCF, which
        names neither, runs the executable of before.
        """
        extra = {} if self.david is None else {"david": self.david}
        if return_steps:
            extra["return_steps"] = True
        if nbuffer:
            extra["nbuffer"] = int(nbuffer)
        if exit_residual is not None:
            extra["exit_residual"] = exit_residual
        rank = 0 if ethr is None else jnp.ndim(ethr)
        if rank not in (0, 3):
            raise ValueError(
                f"ethr must be a scalar or a (nspin, nk, nbnd) array, got rank "
                f"{rank}. A bare (nk, nbnd) or (nbnd,) array would be sliced on "
                f"the wrong axis here and would silently converge the wrong "
                f"bands -- build it with band_thresholds()"
            )
        per_band = rank == 3
        # The channel's starting block is a fresh copy (an eager slice), so it
        # is donated to the solve, which writes its states into that buffer;
        # ``psi0`` itself is still held here, which is what a robust retry
        # re-slices. Without it three wavefunction sets were on the card at
        # every solve (``OPEN.md`` Part VII item 1, 2026-10-11).
        solved = [
            self.eigensolver(
                hamiltonian, nbnd, None if psi0 is None else psi0[spin],
                ethr[spin] if per_band else ethr,
                k_batch=self.k_batch,
                psi0_again=None if psi0 is None else (lambda spin=spin: psi0[spin]),
                **extra,
            )
            for spin, hamiltonian in enumerate(hamiltonians)
        ]
        stacked = (
            # in the grid's precision: the occupations, the weights the density
            # is accumulated with and the band energy are the grid side's
            jnp.stack([one[0] for one in solved]).astype(self.system.cell.precision.real),
            jnp.stack([one[1] for one in solved]),
        )
        if not return_steps:
            return stacked
        return stacked + tuple(
            jnp.stack([one[i] for one in solved]) for i in range(2, len(solved[0]))
        )

    @property
    def two_fermi_energies(self) -> bool:
        """Whether the magnetization is constrained (QE's ``two_fermi_energies``).

        :attr:`System.two_fermi_energies <defuqumat.system.builder.System.two_fermi_energies>`,
        which has the rule.
        """
        return self.system.two_fermi_energies

    def tetrahedron_table(self):
        """The tetrahedra of this run's k-grid, built once and kept.

        A property of the k-grid and the symmetry, not of the density, so it is
        host-side integer work done at the first call and a constant of every
        compiled path after it. Shared by :meth:`occupations` and the residual
        solver's ``_weights`` (``scf/residual.py``), so the two cannot build
        different tables.
        """
        if getattr(self, "_tetrahedra", None) is None:
            # **The triple, not the rotations alone.** The corners are
            # looked up in the list the k-set was reduced to, so the
            # tetrahedra have to be built with the group that reduced it --
            # under ``nosym`` the run diagonalises the complete grid while
            # the corners were folded onto half of it, and the Fermi level
            # this scheme produces comes off the wrong points.
            self._tetrahedra = tetrahedra_for(
                self.system.occupations, self.system.kpoints, self.symmetries,
                self.system.cell, self.system.grid_symmetry()
            )
        return self._tetrahedra

    def occupations(self, eigenvalues):
        """Occupation weights, plus whichever level statistic applies.

        ``eigenvalues`` is ``(nspin, nk, nbnd)`` and the weights come back the
        same shape.
        """
        weights = self.system.kpoints.weights
        scheme = self.system.occupations

        # How many electrons one band holds. It is the factor the k-point
        # weights already carry, and it appears here only where a *count* of
        # bands is taken -- a spinor band holds one electron, not two.
        degeneracy = 1 if self.noncolin else 2

        if scheme == "fixed":
            counts = (self.nelup, self.neldw) if self.two_fermi_energies else None
            wg, homo, lumo = fixed_occupations(
                eigenvalues, weights, self.nelec, degeneracy, counts=counts
            )
            # The gap across the cut, per channel, at the counts ``iweights``
            # fills -- ``NINT`` of each channel's electrons, which is
            # ``occupied_counts``' rule written on what this method already
            # holds; NaN where ``nbnd`` leaves no band above the cut. Reported
            # on the result and read by ``warn_about_a_cut_shell`` at the end.
            cuts = ((_nint(counts[0]), _nint(counts[1])) if counts is not None
                    else (int(round(self.nelec / degeneracy)),))
            cut_gap = tuple(float(g) for g in cut_gaps(eigenvalues, cuts))
            if counts is None:
                return wg, {"homo": float(homo),
                            "lumo": None if lumo is None else float(lumo),
                            "cut_gap": cut_gap}
            # ``iweights`` returns one level per channel and QE prints the pair
            # as ``ef_up``/``ef_dw``; the scalar HOMO and LUMO it also prints are
            # the extremes over both channels, which is why they can coincide --
            # a partly-filled degenerate shell in one channel puts its HOMO and
            # the other channel's LUMO at the same energy (the oxygen atom of
            # ``o-atom-fixed-lsda`` does exactly that).
            homo, lumo = np.asarray(homo), np.asarray(lumo)
            finite = lumo[np.isfinite(lumo)]
            return wg, {
                "homo": float(np.max(homo)),
                "lumo": float(np.min(finite)) if finite.size else None,
                "fermi_energy_up": float(homo[0]),
                "fermi_energy_down": float(homo[1]),
                "cut_gap": cut_gap,
            }

        if scheme == "from_input":
            if self.system.input_occupations is None:
                raise ValueError("occupations='from_input' needs an OCCUPATIONS card")
            return input_occupations(
                self.system.input_occupations, eigenvalues, weights, degeneracy
            ), {}

        if scheme.startswith("tetrahedra"):
            # The tetrahedra are a property of the k-grid and the symmetry, not
            # of the density, so they are built once and kept. There is no
            # ``-TS`` term: the method integrates the true step function, which
            # is why QE prints no "smearing contrib." for a tetrahedron run.
            counts = (self.nelup, self.neldw) if self.two_fermi_energies else None
            wg, ef = tetrahedron_occupations_spin(
                self.tetrahedron_table(), eigenvalues, weights, self.nelec,
                counts=counts,
            )
            if counts is None:
                return wg, {"fermi_energy": float(ef)}
            return wg, {
                "fermi_energy_up": float(ef[0]),
                "fermi_energy_down": float(ef[1]),
                "fermi_energy": 0.5 * (float(ef[0]) + float(ef[1])),
            }

        counts = (self.nelup, self.neldw) if self.two_fermi_energies else None
        wg, ef = smeared_occupations(
            eigenvalues, weights, self.nelec, self.system.degauss,
            self.system.smearing, counts=counts,
        )
        entropy = float(
            smearing_entropy(
                eigenvalues, weights, ef, self.system.degauss, self.system.smearing
            )
        )
        levels = {"smearing": entropy}
        if self.two_fermi_energies:
            levels["fermi_energy_up"] = float(ef[0])
            levels["fermi_energy_down"] = float(ef[1])
            # QE prints the mean as "the" Fermi energy in this case, with a
            # comment saying it is only to keep the printed value from being NaN.
            levels["fermi_energy"] = 0.5 * (float(ef[0]) + float(ef[1]))
        else:
            levels["fermi_energy"] = float(ef)
        return wg, levels


def _result_for_stress(calculation, eigenvalues, wg, wavefunctions, rho, terms):
    """The frozen state the stress is evaluated at, straight from the loop.

    :func:`~defuqumat.forces.energy.state_from_result` wants a finished
    :class:`SCFResult`, which does not exist yet at the point ``tstress`` is
    honoured -- the stress is what is being put *into* it. This builds the same
    :class:`~defuqumat.forces.energy.FrozenState` out of the loop's own arrays.
    """
    from defuqumat.forces.energy import FrozenState

    return FrozenState(
        wavefunctions=wavefunctions,
        weights=jnp.asarray(wg),
        eigenvalues=jnp.asarray(eigenvalues),
        entropy=float(terms.get("smearing", 0.0)),
        density=rho,
    )


#: A mid-SCF checkpoint, and the mixer history that belongs to it. Named apart
#: from ``run_relax``'s ``scf_state.npz`` on purpose: a relaxation writes a
#: *converged* state per ionic step, and the two must not overwrite each other
#: when one directory is given to both.
SCF_CHECKPOINT = "scf_iteration.npz"
SCF_MIXER = "scf_mixer.npz"
#: ``mixing_mode = 'robust'``'s supervisor, written beside the two above only by
#: a robust run (:func:`~defuqumat.scf.checkpoint.save_supervisor`).
SCF_SUPERVISOR = "scf_supervisor.npz"


class _InProgressState:
    """What the loop has, shaped like the part of an ``SCFResult`` a state is.

    :func:`~defuqumat.scf.checkpoint.save_state` reads its result entirely through
    ``getattr``, and :func:`~defuqumat.scf.checkpoint.state_fingerprint` needs only
    the density, the wavefunctions, the spin regime and ``becsum``. All of that
    exists inside the iteration loop, so a mid-SCF checkpoint is the **same file
    format** a converged one writes rather than a second one -- which is what
    lets a resume come back through ``starting_from`` with no new path.

    ``converged`` is ``False`` and ``iterations`` is how many have run, so a
    file that is read back says what it is. The fields a finished run reports
    rather than converges to -- the stress, the solver record, the per-iteration
    history -- are absent by construction, which is the same choice
    ``checkpoint._DROPPED`` already makes.
    """

    def __init__(self, *, density, wavefunctions, eigenvalues, occupations,
                 becsum, ns, tau, potential, nspin, nspin_mag, iterations,
                 accuracy, ethr, total_energy, energy_terms, system, field_scale,
                 fermi_energy=None, magnetization=None,
                 absolute_magnetization=None, magnetization_vector=None,
                 meta_c=None, magnetic_field=None, band_precision=None):
        self.density = density
        # the precision the bands are in at this iteration, so a resume from this
        # checkpoint keeps the continuation's count tolerance (audit ``scf-small`` F2)
        self.band_precision = band_precision
        self.wavefunctions = wavefunctions
        self.eigenvalues = eigenvalues
        self.occupations = occupations
        self.becsum = tuple(becsum or ())
        self.ns = ns
        self.tau = tau
        self.potential = potential
        self.potential_change = None
        self.nspin = nspin
        self.nspin_mag = nspin_mag
        self.iterations = iterations
        self.accuracy = accuracy
        self.ethr = ethr
        self.total_energy = total_energy
        self.energy_terms = energy_terms
        self.system = system
        self.field_scale = field_scale
        self.fermi_energy = fermi_energy
        self.fermi_energy_up = None
        self.fermi_energy_down = None
        self.homo = None
        self.lumo = None
        self.magnetization = magnetization
        self.absolute_magnetization = absolute_magnetization
        self.magnetization_vector = magnetization_vector
        self.meta_c = meta_c
        self.converged = False
        self.field_energy = None
        self.constraint_energy = None
        # **The field as the loop holds it, which is what the refusal reads.**
        # These were hardcoded to ``None`` under a comment claiming the opposite
        # -- "left None so the refusal fires" -- and ``None`` is precisely what
        # makes ``checkpoint._refusal`` pass. The consequence was a
        # fixed-spin-moment run writing a checkpoint every cadence with its
        # *driven* field dropped in silence, which is the one case the refusal
        # exists for. Passed in now, so the mid-SCF write asks the same question
        # the converged one does.
        self.magnetic_field = magnetic_field
        # **Not** carried, and that is not the same omission. A Hubbard setup is
        # the ``HUBBARD`` card's, unchanged by the loop, so the resume rebuilds
        # it from ``scf.in`` with the rest of the calculator and a mid-SCF
        # checkpoint loses nothing by leaving it out. This line is also the
        # standing evidence that made the converged refusal wrong: every DFT+U
        # run with ``checkpoint_dir`` has been writing and reloading a state
        # without a setup, correctly, since the day this class was written
        # (``OPEN.md`` Part VII item 3, closed 2026-09-15).
        self.hubbard_setup = None


def _write_supervisor(directory, robust, mixer, iteration, pair=None) -> None:
    """The robust mode's supervisor beside the mixer, or no stale one.

    ``robust`` is ``(supervisor, damping, hamiltonian_in)``, or ``None`` for a
    run in another mode, which removes a supervisor file a robust run left in
    the same directory: a later robust resume would otherwise pour another
    run's line search into its own (the iteration stamp catches a resume from
    the checkpoint, not a ``mixing_from`` alone). ``pair`` is the stamp of the
    state and mixer just written, which the resume compares.
    """
    from defuqumat.scf.checkpoint import save_supervisor

    path = Path(directory) / SCF_SUPERVISOR
    if robust is None:
        path.unlink(missing_ok=True)
        return
    supervisor, damping, hamiltonian_in = robust
    save_supervisor(path, supervisor, damping, hamiltonian_in, mixer, iteration,
                    pair=pair)


def _write_checkpoint(directory, state, mixer, iteration, verbose, pools=None,
                      robust=None, run=None, note=None):
    """One checkpoint: the state and the mixer's history, beside each other.

    **Both, or neither is worth writing.** A resume that restores the density
    and restarts Anderson with an empty history pays back the iterations it
    saved, so the mixer file is not an optional extra -- it is half of what a
    restart *is*. So the two are written as one pair
    (:func:`~defuqumat.scf.checkpoint.save_state_and_mixer`): both to scratch
    files, then both moved, with one stamp in both, so a kill between the two
    moves cannot pair a new state with an old history. ``run`` is the run
    fingerprint the resume compares (:func:`~defuqumat.scf.checkpoint.run_fingerprint`).

    The write is the wavefunctions, which dominate the file and are tens of
    gigabytes on a large cell, so this is a scratch-directory operation on a
    cadence and never every iteration. Failures are reported and do not stop the
    run: a full disk should cost the checkpoint, not the calculation that has
    been running for six hours.

    Under ``mixing_mode = 'robust'`` the supervisor is the third part
    (``robust``, see :func:`_write_supervisor`), since the next input is a
    fraction of a step the supervisor holds and the mixer does not.

    Returns ``"written"``, ``"failed"`` (an ``OSError``: the run goes on and
    tries again at the next cadence, and the previous pair stays) or
    ``"refused"`` (the state cannot be written whole; checkpointing stops for
    the run). A SIGTERM stop reads the difference: only a written pair may be
    reported as on disk.
    """
    from defuqumat.scf.checkpoint import save_state_and_mixer

    directory = Path(directory)
    # ``run_scf(checkpoint_note=...)``: written into the state's metadata.
    state.checkpoint_note = note
    if isinstance(state.wavefunctions, PoolStore):
        return _write_pooled_checkpoint(directory, state, mixer, iteration,
                                        verbose, pools, robust, run=run)
    try:
        stamp = save_state_and_mixer(state, mixer, directory / SCF_CHECKPOINT,
                                     directory / SCF_MIXER, run=run)
        _write_supervisor(directory, robust, mixer, iteration, pair=stamp)
    except NotImplementedError as refused:
        # ``save_state`` refuses a state it cannot write whole rather than
        # write a lossy one (``checkpoint._refusal``; a fixed-spin-moment
        # run's driven field was refused here until I65 wrote it). Say it once
        # and stop trying, instead of once per cadence for the rest of the run.
        if verbose:
            print(f"  checkpointing is off for this run: {refused}")
        return "refused"
    except OSError as failure:
        if verbose:
            print(f"  checkpoint at iteration {iteration} failed: {failure}")
        return "failed"
    if verbose:
        print(f"  checkpoint written at iteration {iteration} -> {directory}")
    return "written"


def _warn_unconverged_hand_over(solver_result, conv_thr) -> None:
    """Say so when Newton stops short under a feedback field and the loop takes over.

    The mixing loop after the solve stops when the density is below
    ``conv_thr`` *and* the moment is within :data:`FSM_TOLERANCE` (mu_B) of its
    target, :data:`FSM_ANGLE_TOLERANCE` (degrees) for ``'atomic fsm
    direction'``. A Newton state handed over with the density converged and the
    moment 1e-8 mu_B off passes both in one iteration, so ``SCFResult.converged``
    reads True while the reported total, which leaves the Zeeman term out, is
    off by about ``B . dm`` to first order: measured 1e-10 to 2.5e-9 Ry on the
    canted iron pair at a budget of 40 outer steps, and 1.8e-11 Ry on
    ``fe-fsm.in`` with the solver's default options (``notes/incompat/I73.md``,
    "The feedback field"). The field share of the accuracy bounds that error,
    so it is the number named. Silent when Newton converged or carried no
    feedback field: without one the loop's own test is the density's, which is
    ``conv_thr`` itself.
    """
    field = getattr(solver_result, "field", None)
    if field is None or solver_result.converged:
        return
    scheme = field.constraint
    tolerance = (f"{FSM_ANGLE_TOLERANCE} degrees" if scheme == "atomic fsm direction"
                 else f"{FSM_TOLERANCE} Bohr magnetons")
    share = float(getattr(solver_result, "field_accuracy", 0.0))
    warnings.warn(
        f"the Newton-Krylov solver stopped without converging under "
        f"constrained_magnetization = {scheme!r}: accuracy = "
        f"{float(solver_result.accuracy):.3e} Ry against conv_thr = {conv_thr:.3e} "
        f"after {solver_result.iterations} outer steps, of which the feedback "
        f"field's share |dm| (|B| + lambda |dm|) is {share:.3e} Ry. The mixing loop "
        f"takes over and accepts the field once the moment is within {tolerance} "
        "of its target, so SCFResult.converged can read True while the total "
        f"energy is off by up to about {share:.1e} Ry (it leaves the Zeeman term "
        "out, and B . dm is its first-order error). Raise "
        "scf_solver_options['max_iterations'] (the canted iron pair needed 60 to "
        "63 outer steps at conv_thr = 1e-11 with forcing 0.5 and warmup 6), or use "
        "the mixing loop (scf_solver='mixing')",
        RuntimeWarning,
        stacklevel=3,
    )


def _solve_residual(
    calculation, system, nbnd, rho, becsum_, ns_, conv_thr,
    scf_solver, options, mixing_beta, verbose, tau_=None, fit_in_rho_ddot=None,
    pools=None, pool_rows=None, pool_layout=None, field=None,
    startingwfc="atomic+random",
):
    """:func:`_solve_residual_body`, and under k-point pools its protocol's ends.

    With pools the residual is a :class:`~defuqumat.scf.residual.PooledScfResidual`:
    rank 0 runs the solver and the others serve its evaluations of ``F``, so
    rank 0 has to release them, with the result when the solve returns
    (``finish``, after which its ``psi`` is the pool's store rather than a
    token) and with an abort when it raises, or they would wait at the next
    collective until the heartbeat took them down.
    """
    holder = {}
    try:
        out = _solve_residual_body(
            calculation, system, nbnd, rho, becsum_, ns_, conv_thr, scf_solver,
            options, mixing_beta, verbose, tau_, fit_in_rho_ddot,
            pools=pools, pool_rows=pool_rows, pool_layout=pool_layout,
            holder=holder, field=field, startingwfc=startingwfc,
        )
    except BaseException:
        residual = holder.get("residual")
        if isinstance(residual, PooledScfResidual) and residual.pools.rank == 0:
            residual.abort()
        raise
    residual = holder.get("residual")
    if isinstance(residual, PooledScfResidual) and residual.pools.rank == 0:
        result = out[-1]
        residual.finish(result)
        out = out[:4] + (result.psi, result)
    return out


def _solve_residual_body(
    calculation, system, nbnd, rho, becsum_, ns_, conv_thr,
    scf_solver, options, mixing_beta, verbose, tau_=None, fit_in_rho_ddot=None,
    *, pools=None, pool_rows=None, pool_layout=None, holder=None, field=None,
    startingwfc="atomic+random",
):
    """Find the fixed point with a residual solver, before the mixing loop runs.

    ``field`` is the loop's starting field. Under a feedback (fixed-spin-moment)
    constraint its driven leaf is part of the solved state, and the solved
    field comes back on the result as ``result.field`` for the loop to carry on
    from (I73).

    Returns the converged state in the loop's own variables, plus the solver's
    own record of what it cost.

    Three choices are made here rather than inside the solver, because they are
    the driver's to make:

    * **``ethr`` is fixed and tight for the whole solve.** QE's schedule
      (``next_ethr``) loosens the diagonalisation while the density is still
      wrong, which is most of why a mixing run is cheap -- but it makes ``F`` a
      different function at every iteration, and a root-finder handed a moving
      target does not converge. The price is real and is stated in
      ``PERFORMANCE.md``: every evaluation of ``F`` here costs what a *converged*
      mixing iteration costs, not what an early one does.
    * **The Krylov system is preconditioned with Kerker by default**
      (``kerker=False`` turns it off), at ``beta = 1``, because a preconditioner
      for GMRES is an approximate *inverse Jacobian* and not a step length.
      **On a problem with more than one solution this is not a speed knob: it
      decides which one is found.** An inexact Newton step is only the Newton
      direction to the extent the inner solve converges, and a badly conditioned
      Krylov system degrades it towards a damped-mixing step -- which flows to
      the *stable* fixed point. On bcc iron kicked off its non-magnetic saddle
      a solve to a relative GMRES residual of 0.1 in 20 iterations returns to
      the saddle and one to 0.5 in 8 reaches the ferromagnetic ground state,
      with Kerker on or off, both reporting an accuracy below ``conv_thr``
      (``PLAN.md`` P22, ``test_scf_solvers.py``, re-measured 2026-10-12; P22
      first read the preconditioner as what decides it).
    * **A warm-up of ordinary mixing** is allowed and defaults to none. Newton
      converges from a good enough guess and wanders from a bad one, and the
      atomic superposition is a bad one for exactly the systems worth using this
      on -- but a warm-up is a *mixing* step, so it pulls towards the stable
      solution and should be left at zero when an unstable one is wanted.
    """
    solver = get_scf_solver(scf_solver)
    ethr = options.pop("ethr", max(1.0e-3 * conv_thr, resolve_ethr_floor(
        getattr(calculation, "ethr_floor", ETHR_MIN))))
    warmup = int(options.pop("warmup", 0))
    precondition = options.pop("precondition", None)
    wavefunctions = None

    residual = make_residual(calculation, nbnd, ethr, field=field)
    if pools is not None and pools.size > 1:
        # Rank 0 solves and the other pools serve its evaluations of ``F``
        # (``PooledScfResidual``); everything below this block is rank 0's.
        # The pools build their cold starts with ``stream_start``, the atomic
        # start, so they take the run's ``startingwfc``; the serial residual
        # starts from random vectors and has none to take.
        residual = PooledScfResidual.of(residual, pools, pool_rows, pool_layout,
                                        startingwfc=startingwfc)
        if pools.rank != 0:
            result = residual.serve()
            rho_out, becsum_out, ns_out, tau_out = residual.unpack(result.x)
            return rho_out, becsum_out, ns_out, tau_out, result.psi, result
    if holder is not None:
        holder["residual"] = residual
    x0 = residual.pack(
        rho, becsum_, ns_,
        None if residual.tau_shape is None
        else (tau_ if tau_ is not None else _starting_tau(rho, calculation)),
    )
    if precondition is True or (precondition is None and options.get("kerker", True)):
        precondition = kerker_preconditioner(
            calculation.basis.dense, calculation.system.cell, residual.shapes[0],
            beta=1.0,
            nelec=calculation.nelec,
        )
    elif precondition is not True and not callable(precondition):
        precondition = None
    options.pop("kerker", None)

    shape = residual.shapes[0]
    size = int(np.prod(shape))

    last_field_share = [0.0]

    def accuracy_of(r, x):
        """The mixing loop's own convergence measure, so ``conv_thr`` means one
        thing in this file.

        ``rho_ddot`` on the density part, plus ``ns_ddot`` when there is a
        Hubbard U, exactly as the loop adds it. A residual solver that converged
        on a *different* measure than the mixer could not be compared with it at
        all.

        **``becsum`` is not in it, and that is an omission rather than a
        redundancy.** ``addusdens`` puts ``Q_ij(r) becsum`` into the smooth
        density, so part of a ``becsum`` error does reach this number, at the
        charge half's ``1/|G|^2`` weight; what does not reach it at all is the
        PAW one-centre piece, the all-electron minus pseudo Hartree and XC
        evaluated on the radial grids, which is where a magnetic PAW cell keeps
        most of its energy. QE's ``paw_ddot`` term is written and commented out
        for the same result and a different reason (``PW/src/scf_mod.f90:843``,
        "commented out because it yields too often negative values"), so
        matching it here is deliberate: an indefinite term in ``accuracy`` would
        drive the ``ethr`` schedule and could take ``dr2`` negative. What it
        costs, and the diagnostic that would make it visible without feeding
        it back, is ``OPEN.md`` Y2."""
        accuracy = _accuracy(
            jnp.asarray(r[:size]).reshape(shape), calculation.basis.dense, calculation.system.cell
        )
        if residual.ns_shape is not None:
            # Sliced by ``unpack`` and not off the end of the vector: ``ns`` is
            # the last block only while nothing follows it, and ``tau`` does
            # (:class:`ScfResidual`).
            accuracy = accuracy + calculation.ns_accuracy(residual.unpack(r)[2])
        if residual.tau_shape is not None:
            # ``tau`` is in this measure since 2026-09-20, and it has to be:
            # ``conv_thr`` means the same thing here as in the mixing loop, and
            # that loop now carries ``tauk_ddot`` too. The sentence that used to
            # stand here said the loop "converges on the density alone", which
            # was true of the loop and was never true of ``pw.x``
            # (``rho_ddot:828``). Same order as the loop -- charge and
            # magnetization fused, then ``ns``, then ``tau`` -- which is
            # ``unpack``'s order, so the two routes compose the same floats the
            # same way.
            accuracy = accuracy + _tau_accuracy(
                jnp.asarray(residual.unpack(r)[3]),
                calculation.basis.dense, calculation.system.cell,
            )
        # The feedback field's share, ``|dm| (|B| + tau |dm|)`` with ``B``
        # the field ``x`` holds (I73): a bound on the first-order error of the
        # reported total, which leaves the Zeeman term out. Zero without a
        # feedback scheme. Last, as the field is last in the state. The last
        # value is kept: ``newton_krylov`` calls this on each accepted state and
        # on nothing else, so it is the share at the state it returns, which
        # ``run_scf`` names when an unconverged solve is handed over.
        field_share = residual.field_accuracy(r, x)
        last_field_share[0] = field_share
        return float(accuracy) + field_share

    if warmup:
        # Ordinary mixing, run through the *residual's* own step so that the
        # ultrasoft and PAW parts of the state come along without a second
        # unpacking. Newton converges from a good enough guess and wanders from
        # a bad one, and the superposition of atomic charges is a bad one for
        # exactly the systems this solver is worth using on.
        warmup_mixing = options.pop("warmup_mixing", "kerker")
        warm_ldos = warmup_mixing.lower() in LDOS_DEPENDENT
        if warm_ldos and calculation.system.occupations.startswith("tetrahedra"):
            # Each piece is measured on its own: Newton-Krylov with tetrahedra
            # (I71, against pw.x) and the LDOS warm-up under a smearing and the
            # LDOS mixing loop with tetrahedra (I75). The warm-up's tetrahedron
            # LDOS in front of a Newton solve, the three together, is not.
            raise NotImplementedError(
                f"warmup_mixing={warmup_mixing!r} with "
                f"occupations={calculation.system.occupations!r} is not "
                "measured: a residual solver takes tetrahedra (I71) and the "
                "LDOS warm-up runs under a smearing (I75), but the tetrahedron "
                "LDOS as a Newton warm-up has not been checked; use "
                "warmup_mixing='kerker' or 'anderson' with tetrahedra"
            )
        warm_mixer = get_mixer(warmup_mixing, beta=mixing_beta)
        if warm_ldos:
            # Herbst and Levitt's preconditioner at ``mixing_beta``, handed the
            # LDOS at the Fermi level of each warm-up step's own states below.
            # Real space, as the residual is: ``residual.shapes[0]`` is the
            # dense-grid density. Without an LDOS it would be plain anderson
            # under the name, which is why this was refused until I75.
            warm_mixer.precondition = ldos_preconditioner(
                calculation.basis.dense, calculation.system.cell, residual.shapes[0],
                beta=warm_mixer.beta,
            )
        if warmup_mixing.lower() in PRECONDITIONED:
            # Its own preconditioner at ``mixing_beta``, *not* the Krylov
            # system's, which is built at beta = 1 because a preconditioner for
            # GMRES is an approximate inverse Jacobian and not a step length.
            # Reusing that one here silently ran the warm-up at beta = 1, which
            # is a different and much more aggressive mixer than the one the
            # caller asked for -- and converged the slab on its own, hiding the
            # solver it was supposed to be warming up.
            build = (
                local_tf_preconditioner
                if warmup_mixing.lower() in DENSITY_DEPENDENT
                else kerker_preconditioner
            )
            warm_mixer.precondition = build(
                calculation.basis.dense, calculation.system.cell, residual.shapes[0],
                beta=warm_mixer.beta,
                **({"smooth": calculation.basis.smooth}
                   if warmup_mixing.lower() in DENSITY_DEPENDENT
                   else {"nelec": calculation.nelec}),
            )
        warm_metric = (_rho_ddot_metric(calculation)
                       if (RHO_DDOT_FIT if fit_in_rho_ddot is None else fit_in_rho_ddot)
                       and isinstance(warm_mixer, AndersonMixer) else None)
        for _ in range(warmup):
            if warm_ldos:
                fx, wavefunctions, eigenvalues = residual.step_states(x0, wavefunctions)
            else:
                # ``step``, which under pools is the pooled collective and
                # returns its token; ``step_states`` has no pooled form, so rank
                # 0 ran the whole set alone and handed the solver an array
                # (audit 2026-11-15, ``driver-c`` F2). Serially the two are the
                # same pass, ``step`` dropping the eigenvalues.
                fx, wavefunctions = residual.step(x0, wavefunctions)
            if warm_ldos:
                # One more density pass a warm-up step, with ``w_k delta(e_F -
                # e_nk)`` in place of the occupations (``ldos_weights``); zero,
                # and so the plain step, where there are no states at ``e_F``.
                # Tetrahedra never reach here: refused above.
                _, levels = calculation.occupations(eigenvalues)
                weights_at_ef = calculation.ldos_weights(eigenvalues, levels)
                warm_mixer.precondition.update_ldos(
                    jnp.zeros(int(np.prod(calculation.basis.dense.grid)))
                    if weights_at_ef is None else
                    calculation.charge_channel(
                        calculation.density(wavefunctions, weights_at_ef)))
            fit = None
            if warm_metric is not None:
                # The residual's own layout, unpacked: ``unpack`` is linear, so
                # the parts of the difference are the differences of the parts.
                drho, _, dns, dtau = residual.unpack(np.asarray(fx, dtype=float) - x0)
                fit = warm_metric(
                    jnp.asarray(drho),
                    None if dns is None else jnp.asarray(dns),
                    None if dtau is None else jnp.asarray(dtau),
                )
            x0 = np.asarray(warm_mixer.mix(x0, np.asarray(fx, dtype=float), fit=fit),
                            dtype=float)
        options["steps_already_taken"] = warmup

    result = solver(
        residual, x0, wavefunctions, accuracy_of, conv_thr=conv_thr,
        precondition=precondition, verbose=verbose, **options,
    )
    result.field = residual.field_at(result.x)
    result.field_accuracy = float(last_field_share[0])
    rho_out, becsum_out, ns_out, tau_out = residual.unpack(result.x)
    return rho_out, becsum_out, ns_out, tau_out, result.psi, result


def _onecenter_torque(calculation, becsum_in, becsum_out, meta_c=None,
                      wavefunctions=None, weights=None,
                      _whole_set: bool = False) -> np.ndarray:
    """PAW's share of the orientation torque: the one-centre field on the output.

    The band energy pairs the one-centre coefficients with the output
    occupations, ``sum ddd_paw[becsum_in] . becsum_out`` (the term ``deband``
    removes, :func:`_paw_deband`), and a rigid turn of the input texture turns
    ``becsum_in`` with the density. So the torque's one-centre part is minus the
    derivative of that pairing with respect to a turn of ``becsum_in`` at zero,
    taken through the one-centre calculation itself rather than by assuming
    ``ddd_paw`` turns as a vector: the gradient-corrected functional on the
    spheres reads a fixed axis that does not turn, and ``jax.grad`` sees what it
    does. It is the grid integral's partner, ``integral of m_out x B`` being the
    same derivative for the plane-wave part.

    **How ``becsum_in`` turns, and why it is not always as a vector.** Without
    the coupling ``becsum``'s three magnetization components are a cartesian
    vector and a spin rotation turns them as one, exactly (2.8e-16 on PAW
    nickel). With it they are not: the fully-relativistic ``becsum`` keeps only
    the blocks diagonal in ``j`` (the ``fcoef`` sandwich, cross-``j`` entries
    zeroed), and a spin rotation mixes ``j = l + 1/2`` with ``l - 1/2``, so
    ``becsum(U psi)`` differs from ``R becsum(psi)`` by 4.6e-2 there. Given the
    output states (``wavefunctions``, ``weights``) the turn is therefore taken
    through them, ``becsum_in + becsum(U(w) psi_out) - becsum_out``, which is the
    input turned the way the electrons turn; without them, as a vector, which is
    right for a source converged without the coupling.

    **Through the states, a k-chunk at a time in forward mode, wherever they
    live** (``OPEN.md`` Part XXII item 1). The whole-set ``jax.grad`` below kept
    the reverse tape of ``becsum(U(w) psi)`` over every output state: on nine
    atoms of spinor PAW NiI2 (``plans/open-d-inputs/nii2-3cell-paw.in``, two
    k-points, 116 bands) it raised the card's in-use bytes from 0.88 to 5.40
    GiB once an iteration, twice the run's whole estimated peak, and on the
    fifteen-cell NiBr2 source it was 19.50 GiB. The chunked route takes three
    forward derivatives per chunk instead (:func:`_streamed_onecenter_torque`),
    the same derivative regrouped; ``_whole_set`` keeps the old route for the
    test that holds the two to each other.
    """
    from defuqumat.forces.torque import rotate_texture, rotation_near
    from defuqumat.scf.orientation import spin_turned

    if wavefunctions is not None and not _whole_set:
        return _streamed_onecenter_torque(
            calculation, becsum_in, becsum_out, meta_c, wavefunctions, weights)
    if wavefunctions is not None:
        psi = jnp.asarray(wavefunctions)

        def turned_becsum(omega):
            turned = calculation.becsum(spin_turned(psi, omega), weights)
            return tuple(None if a is None else a + (t - o)
                         for a, t, o in zip(becsum_in, turned, becsum_out))
    else:
        def turned_becsum(omega):
            rotation = rotation_near(omega, jnp.eye(3))
            return tuple(None if values is None else rotate_texture(values, rotation)
                         for values in becsum_in)

    def pairing(omega):
        _, ddd_paw = calculation.onecenter(turned_becsum(omega), meta_c)
        return _paw_deband(ddd_paw, calculation.augmentation, becsum_out)

    zero = jnp.zeros(3)
    if _whole_set:
        return -np.asarray(jax.grad(pairing)(zero))
    # Three forward derivatives, one per generator, rather than one reverse
    # pass: the reverse pass through the one-centre calculation kept its tape,
    # 4.2 GiB on nine atoms of spinor PAW NiI2 where the calculation itself
    # holds a few MB (``OPEN.md`` Part XXII item 1). Three components is where
    # forward mode costs what reverse mode does.
    return -np.array([float(jax.jvp(pairing, (zero,), (axis,))[1])
                      for axis in jnp.eye(3)])


def _streamed_onecenter_torque(calculation, becsum_in, becsum_out, meta_c,
                               store, weights) -> np.ndarray:
    """:func:`_onecenter_torque` through the output states, a k-chunk at a time.

    A streamed store is not moved to the device whole (``notes/GPU-MEMORY-NEXT.md``
    item 4). The turned ``becsum`` is ``becsum_in + becsum(U(w) psi) -
    becsum_out``, a sum over k in its ``w`` dependence, so the torque is the
    pairing's gradient in the turned ``becsum``, ``g``, taken once at ``w = 0``,
    contracted with each chunk's forward derivative of its raw ``becsum`` along
    the three generators -- which the one symmetrisation, being linear, then
    finishes. The same derivative as the whole-set ``grad``, regrouped.
    """
    from defuqumat.scf.orientation import spin_turned

    pooled = isinstance(store, PoolStore)
    on_host = pooled or is_host_store(store)
    if pooled:
        # **A k-point pool's rows.** The base ``becsum`` of the output states is
        # ``becsum_out`` itself, to the order of the sums over k, so the turned
        # set at ``w = 0`` is ``becsum_in``; the tangents below are walked over
        # the pool's rows and summed across the pools before the one
        # symmetrisation, which is linear.
        array, held = store.array, store.rows
        turned0 = tuple(becsum_in)
    else:
        array, held = store, np.arange(store.shape[1])
        # A device store is the whole set already: its ``becsum`` is one call,
        # with no derivative and so no tape.
        base = (stream_becsum(calculation, store, weights) if on_host
                else calculation.becsum(store, weights))
        turned0 = tuple(None if a is None else a + (t - o)
                        for a, t, o in zip(becsum_in, base, becsum_out))

    def pairing(turned):
        _, ddd_paw = calculation.onecenter(turned, meta_c)
        return _paw_deband(ddd_paw, calculation.augmentation, becsum_out)

    weights = np.asarray(weights)
    zero = jnp.zeros(3)
    tangents = None
    for positions, live in k_chunks(len(held), calculation.k_batch):
        rows = held[positions]
        w = weights[:, rows].copy()
        w[:, live:] = 0.0
        w = jnp.asarray(w)
        psi = (jax.device_put(np.ascontiguousarray(array[:, positions])) if on_host
               else jnp.asarray(array)[:, jnp.asarray(positions)])

        def raw(omega, psi=psi, w=w, rows=rows):
            return calculation.becsum(spin_turned(psi, omega), w, rows=rows,
                                      symmetrize=False)

        part = [jax.jvp(raw, (zero,), (axis,))[1] for axis in jnp.eye(3)]
        tangents = part if tangents is None else [
            jax.tree_util.tree_map(jnp.add, a, b) for a, b in zip(tangents, part)]
    if pooled:
        tangents = list(current_pools().allreduce_sum(tuple(tangents)))
    # The pairing's derivative along each finished tangent, in forward mode: the
    # one-centre calculation's reverse tape was 4.2 GiB on nine atoms of spinor
    # PAW NiI2, and three directions are all that is asked of it.
    torque = []
    for tangent in tangents:
        finished = calculation.finish_becsum(tangent)
        direction = tuple(None if b is None else t for b, t in zip(turned0, finished))
        torque.append(float(jax.jvp(pairing, (turned0,), (direction,))[1]))
    return -np.asarray(torque)


#: Add DFT+U's share to the orientation torque (I112). Kept only so that the
#: A/B the check measures, the torque without the term, can be re-run.
HUBBARD_TORQUE = True

#: Take the applied field's share out of the torque ``rotate_moments`` steps on
#: (I113). Kept only so that the A/B the check measures can be re-run.
ZEEMAN_IN_STEP = True


def _hubbard_torque(ns_out, v_ns) -> np.ndarray:
    """DFT+U's share of the orientation torque: the input ``v_ns`` on the output ``ns``.

    The band energy pairs the Hubbard potential with the output occupations,
    ``Re sum(ns_out * v_ns)`` (the term ``deband`` removes), exactly as it pairs
    ``B[rho_in]`` with ``m_out`` on the grid. A rigid turn ``w`` of the output
    states turns ``ns_out`` as ``conj(U) N U^T``
    (:func:`~defuqumat.scf.orientation.spin_turned_ns`), so the torque's Hubbard
    part is the derivative of that pairing in ``w`` at zero, which is the grid
    integral's partner: ``integral of m_out x B`` is the same derivative of
    ``integral of B . R(w) m_out``. Three forward derivatives on an
    ``ns``-sized array.

    **Why it is needed and not a correction.** The output states are
    stationary in the input Hamiltonian, so the coupling's torque on them is
    minus the sum of the torques of every spin-dependent potential they were
    solved in, the exchange-correlation field's and ``v_ns``'s alike; the
    gradient of the energy in the orientation is that sum, and the grid
    integral alone is only its first term (I112). At self-consistency each
    term vanishes on its own, since ``E_U`` and ``E_xc`` are invariant under a
    global spin rotation; along the way they do not.
    """
    from defuqumat.scf.orientation import spin_turned_ns

    ns_out = jnp.asarray(ns_out)
    v_ns = jnp.asarray(v_ns)

    def pairing(omega):
        return jnp.real(jnp.sum(spin_turned_ns(ns_out, omega) * v_ns))

    zero = jnp.zeros(3, dtype=ns_out.real.dtype)
    return np.array([float(jax.jvp(pairing, (zero,), (axis,))[1])
                     for axis in jnp.eye(3, dtype=zero.dtype)])


def _zeeman_torque(field, rho_out, cell, field_scale) -> np.ndarray:
    """The torque of an applied field on the output moments, ``integral of m_out x b``.

    ``b`` is the field's own potential, :meth:`MagneticField.potential`, which for
    a field without a constraint is ``-B`` on the magnetization components and
    does not depend on the density. This is the derivative of the Zeeman energy
    ``-int B . R(w) m_out`` in a rigid turn ``w``, the same derivative the grid
    integral of :func:`~defuqumat.scf.spin_torque.exchange_torque` is of the
    band energy.

    **What the step acts on is the full torque minus this** (I113). The output
    states are stationary in the input Hamiltonian, which holds the field, so
    the coupling's torque on them is minus the torque of the exchange field and
    of the applied one together, and the grid integral of the whole ``v_scf``
    measures the gradient of the energy *without* the Zeeman term. The
    functional with the field, ``E + E_Z``, has the gradient that integral plus
    the Zeeman term's own derivative, which is this, with the opposite sign:
    the two field terms cancel and what is left is the exchange field's
    torque alone. Its fixed point is ``E + E_Z`` stationary in the
    orientation; the full integral's would ask the moment to lie along the
    field as well, which no self-consistent state does.
    """
    from defuqumat.scf.spin_torque import exchange_torque

    v_field, _, _ = _field_potential(field, rho_out, cell, field_scale)
    return np.asarray(exchange_torque(rho_out, v_field, cell).total)


#: How far ``|M|`` may move between the start and the end of a
#: ``rotate_moments`` run with a Hubbard U before the run warns (Bohr magnetons;
#: I112). On tetragonal Co at ``U = 1`` eV the end state of a rotation read
#: ``|M| = 1.7783`` against 1.7814 for plain runs from the atomic start, on a
#: different solution of the occupation matrix (``notes/incompat/I112.md``).
ROTATE_HUBBARD_MOMENT_TOL = 1.0e-3


def _warn_if_the_hubbard_moment_moved(start: float | None, end: float | None,
                                      reference: str) -> bool:
    """Warn at the end of a ``rotate_moments`` run with a U whose ``|M|`` moved (I112).

    The user's decision, taken by Fable while the user was away (2026-10-20):
    the torque with a U is measured right, but the occupation matrix of a
    DFT+U cell can have several self-consistent solutions, and the rotation
    stops at the easy orientation of the one it lands on. A change of ``|M|``
    by more than :data:`ROTATE_HUBBARD_MOMENT_TOL` is a cheap sign that the
    solution changed on the way; an unchanged ``|M|`` proves nothing.
    ``reference`` says what ``start`` is. Returns whether it warned.

    The user amended this on 2026-10-20: the check runs only when the run
    starts from a density (``starting_from`` or ``starting_density``). On an
    atomic start ``start`` is ``None`` and nothing is said, since the moment
    of a superposition of atoms is a guess and its change carries no sign of
    a change of solution.
    """
    if start is None or end is None:
        return False
    if abs(end - start) <= ROTATE_HUBBARD_MOMENT_TOL:
        return False
    warnings.warn(
        f"rotate_moments with a Hubbard U: |M| = {end:.6f} mu_B at the end "
        f"against {start:.6f} at the start ({reference}), a change of "
        f"{abs(end - start):.2e} mu_B, more than the threshold of "
        f"{ROTATE_HUBBARD_MOMENT_TOL:.0e} mu_B. A different solution of the "
        f"occupation matrix was likely reached, and the run stops at the easy "
        f"orientation of that solution, which need not be the lowest one. Run "
        f"from two or three starting orientations and keep the lowest energy. "
        f"An unchanged |M| is not evidence that the lowest solution was found",
        RuntimeWarning,
        stacklevel=3,
    )
    return True


def _starting_magnetization(system, pseudos, warn: bool = True) -> np.ndarray:
    """:attr:`Calculation.starting_magnetization` of ``system`` and ``pseudos``.

    The property's docstring says what it is. ``warn`` is off for a reader that
    is not the starting guess (:meth:`Calculation._compute_ux`), so the warning
    about the division is said once, by the guess.
    """
    ntyp = system.structure.ntyp
    values = np.zeros(ntyp)
    given = np.asarray(system.starting_magnetization, dtype=float)
    values[: given.size] = given[:ntyp]
    if np.any(np.abs(values) >= 1.0):
        valence = np.array(
            [float(pseudos[t].z_valence) for t in range(ntyp)]
        )
        divided = values / valence
        # The 'atomic' target stays undivided (the property's docstring), so the
        # sentence that says this run does the same must not cover it.
        target = (
            " The 'atomic' constraint target is the exception: it is the "
            "number written, in Bohr magnetons, where pw.x aims at the "
            "divided value, a factor of the valence charge smaller."
            if system.constrained_magnetization == "atomic" else ""
        )
        if warn:
            warnings.warn(
                f"starting_magnetization {np.round(values, 6).tolist()} has an "
                f"entry at or above 1, so pw.x reads the whole set as Bohr "
                f"magnetons and divides every species by its valence charge "
                f"({valence.tolist()}), giving {np.round(divided, 6).tolist()} as the "
                f"fraction of the valence charge each atom is polarised by "
                f"(input.f90:1482). This run does the same for the starting "
                f"guess.{target} If you meant a fraction, write a value below 1",
                stacklevel=3,
            )
        values = divided
    if system.constrained_magnetization == "none":
        # ``input.f90:1510-1514``, inside ``CASE('none')`` exactly as here.
        # A magnitude above 1 would otherwise seed a negative channel.
        values = np.clip(values, -1.0, 1.0)
    return values


def _refuse_rotating_moments(calculation, field, coupled: bool) -> None:
    """What ``rotate_moments`` cannot turn, from the assembled calculation.

    Each clause is a quantity the rotation would have to carry and does not, or
    a calculation in which the orientation is not a coordinate at all.
    """
    if not coupled:
        raise ValueError(
            "rotate_moments needs a magnetic noncollinear run with spin-orbit "
            "coupling (lspinorb = .true., soc_scale 1): without the coupling "
            "every orientation has the same energy and the torque is the "
            "eigensolver's noise, which a step divided by a vanishing curvature "
            "would turn into motion; and a spiral keeps its transverse pair in "
            "the frame that turns with q"
        )
    # **A meta-GGA's ``tau`` is not turned** (AUDIT-2026-11-20b #R2-extra). At
    # ``nspin_mag = 4`` it is carried on the Pauli basis, ``(tau_0, tau_vec)``
    # (:func:`~defuqumat.scf.density.spinor_kinetic_energy_density`), and the
    # Route C turn rotates the density, ``becsum``, ``ns`` and the mixer's
    # history but packs ``tau`` last and leaves it, in the state and in the
    # history alike. The next potential then projects an unturned ``tau_vec``
    # on the turned ``m-hat`` (:func:`~defuqumat.scf.potential._noncollinear_meta_exchange`).
    # Turning it needs ``tau_vec`` rotated as ``m`` is, in ``tau_state`` and
    # in the packed history, and on PAW its one-centre share checked; none of
    # it is written.
    functional = getattr(calculation, "functional", None)
    if functional is not None and functional.is_meta:
        raise NotImplementedError(
            f"rotate_moments with a meta-GGA ({functional.name}): the "
            "kinetic energy density tau of a spinor run has a vector part, "
            "which turns with the moments, and the step does not turn it, in "
            "the input or in the mixer's history; a meta-GGA runs at a fixed "
            "orientation"
        )
    # **A Hubbard U is turned with the step** (I112): ``ns`` turns as
    # ``conj(U) N U^T`` in its spin indices (:func:`~defuqumat.scf.orientation.rotate_ns`)
    # and its potential's share of the torque is added beside the grid
    # integral's (:func:`_hubbard_torque`). Kept on PAW, where the turned
    # ``becsum`` carries a shift measured on the states and the occupation
    # matrix would want the same, which is neither written nor checked; and
    # with a fixed tensor moment, which is a constraint holding the shell.
    if calculation.is_hubbard and calculation.is_paw:
        raise NotImplementedError(
            "rotate_moments with a Hubbard U on a PAW dataset: on PAW the turned "
            "becsum is corrected by a shift measured on the turned states, and "
            "the occupation matrix ns would need the same correction, which is "
            "not written; the U is turned with the step on a norm-conserving or "
            "ultrasoft dataset"
        )
    if calculation.is_hubbard and getattr(
            getattr(calculation, "hubbard", None), "constraints", None) is not None:
        raise NotImplementedError(
            "rotate_moments with a fixed tensor moment: the constraint holds the "
            "shell's spin structure in place while the step turns it"
        )
    # **A fixed applied field is in the step** (I113): the Zeeman energy
    # ``-int B . m`` is linear in the moments, so its torque is the grid
    # integral of the field's own potential, and the gradient of the energy
    # *with* the Zeeman term is the exchange-correlation field's torque alone
    # (:func:`_zeeman_torque`). What stays refused is a field that is not a
    # fixed function of position: a penalty constraint, whose stationary point
    # is of a modified functional and which holds the very orientation the
    # step moves (physics, not a missing term), a feedback (fixed spin moment)
    # field, which is driven towards a target, and ``reducebf``, which decays.
    if field is not None and field.constraint != "none":
        raise NotImplementedError(
            "rotate_moments with a constrained moment "
            f"(constrained_magnetization = '{field.constraint}'): the constraint "
            "holds the orientation the step is moving, so the two fight; a "
            "penalty's fixed point is a stationary point of a different "
            "functional, and a fixed-spin-moment field is driven towards its "
            "own target. An applied field without a constraint is admitted under nosym"
        )
    if field is not None and float(field.reducebf) != 1.0:
        raise NotImplementedError(
            "rotate_moments with reducebf != 1: the field decays between "
            "iterations, so the energy whose minimum the step looks for changes "
            "with the iteration count"
        )
    if field is not None and not calculation.system.nosym:
        raise NotImplementedError(
            "rotate_moments with an applied magnetic field needs nosym = .true.: "
            "the turning group {E, I} is checked without a field only, and a "
            "per-atom field on two atoms related by the inversion breaks it"
        )
    # **A symmetric run is taken on the group that constrains nothing** (I78):
    # the identity and the inversion with their translations, the only
    # operations whose action on an axial vector commutes with every global
    # spin rotation, so they hold for any orientation the run could reach.
    # ``with_turning_moments`` rebuilds the k-set with that group. The starting
    # orientation's magnetic group is *not* broken by the run: the stepper
    # builds every rotation from the torque and its BFGS inverse Hessian, both
    # invariant under that group (``scf/orientation.py:propose``, with
    # ``flat_curvature`` off), so each turn commutes with it and its wedge stays
    # complete; measured on cobalt 45 degrees off ``c``, 8 points against
    # ``nosym``'s 18, 1.8e-13 Ry. It is refused because it holds the moments in
    # its fixed subspace (``m_y = 0`` on that start) exactly, 6e-20 at the end,
    # where ``nosym`` and the turning group only drift from it as far as the
    # stepper's noise and stopping threshold let them (6.6e-8 and -4.9e-6 mu_B
    # there), so a start on a symmetric saddle stays on it; whether to accept that for the smaller
    # k-set is the user's open choice (``notes/incompat/I78.md``).
    system = calculation.system
    if not system.nosym and not getattr(system, "turning_moments", False):
        raise ValueError(
            "rotate_moments needs nosym = .true. or a System from "
            "with_turning_moments() (Calculator.with_turning_moments()). The "
            "k-set here is reduced with the starting orientation's magnetic "
            "group. The run keeps that group (every step is built from a torque "
            "that respects it), so the k-set stays complete, but it also holds "
            "the moments exactly inside the group's fixed subspace, and a start "
            "on a symmetric saddle would stay there; with_turning_moments keeps "
            "only the identity and the inversion, which constrain no "
            "orientation, and rebuilds the k-set with them"
        )
    if not system.nosym and calculation.is_paw:
        # **Kept on PAW, by measurement rather than by argument** (I78): the
        # turned ``becsum``, the density rebuilt from the turned states and the
        # one-centre torque all pass through the group-averaged ``becsum``, so
        # the wedge sums read as complete, but the nickel check could not show
        # it. Both arms were far from convergence and apart after five steps
        # (0.0024 Ry, torque 1e-2), with the torques already 1.45e-5 against
        # 1.97e-5 at the first iteration, at the loose first threshold where
        # the torque is the eigensolver's noise. ``notes/incompat/I78.md``.
        raise NotImplementedError(
            "rotate_moments on a PAW dataset with symmetry (with_turning_moments): "
            "the turning group is checked against nosym on an ultrasoft cell "
            "only, and on PAW nickel the two runs could not be compared; use "
            "nosym = .true. for a PAW run"
        )


def _write_pooled_checkpoint(directory, state, mixer, iteration, verbose, pools,
                             robust=None, run=None):
    """A checkpoint written by k-point pools: every pool's rows, then rank 0's state.

    **The order is what keeps the set whole.** Every pool writes its rows to a
    file stamped with this iteration (:func:`~defuqumat.scf.checkpoint.save_pool_rows`);
    only when all of them have succeeded does rank 0 write the state file and
    the mixer, which is what a resume looks for; and only then are the rows
    files of older iterations deleted. A kill at any point leaves either the
    previous checkpoint whole or this one whole. Every decision -- refused,
    failed, written -- is the same on every rank, since the next cadence and the
    run's ``checkpointing`` flag depend on it.

    **Only rank 0's mixer is written, and it is the only one there is**: the
    other pools do not mix (their input is rank 0's mixed state, broadcast), so
    every pool restores this history on resume.
    """
    from defuqumat.scf.checkpoint import (
        _refusal, remove_stale_pool_rows, run_tag, save_pool_rows,
        save_state_and_mixer)

    refused = _refusal(state)
    if refused is not None:
        if verbose:
            print(f"  checkpointing is off for this run: {refused}")
        return "refused"
    path = directory / SCF_CHECKPOINT
    try:
        # Tagged with the run, since the name says only the iteration: rows
        # another run left at the same iteration are not read back.
        save_pool_rows(state.wavefunctions, path, iteration, run=run_tag(run))
        failed = 0.0
    except OSError as failure:
        failed = 1.0
        print(f"  checkpoint at iteration {iteration}: pool {pools.rank} could not "
              f"write its rows: {failure}")
    if float(np.asarray(pools.allreduce_sum(np.asarray([failed])))[0]) > 0:
        if verbose:
            print(f"  checkpoint at iteration {iteration} skipped: a pool's rows "
                  f"were not written, and the previous checkpoint is kept")
        return "failed"
    written = True
    if pools.rank == 0:
        try:
            stamp = save_state_and_mixer(state, mixer, path, directory / SCF_MIXER,
                                         run=run)
            # The supervisor is rank 0's alone, as the mixer is: only rank 0
            # judges a trial, and every pool reads this file on a resume.
            _write_supervisor(directory, robust, mixer, iteration, pair=stamp)
            remove_stale_pool_rows(path, iteration)
        except OSError as failure:
            written = False
            print(f"  checkpoint at iteration {iteration} failed: {failure}")
    written = pools.broadcast_flag(written)
    if verbose and written:
        print(f"  checkpoint written at iteration {iteration} -> {directory} "
              f"({pools.size} pools' rows beside the state)")
    return "written" if written else "failed"


#: The leaves of a :class:`~defuqumat.scf.fields.MagneticField` its controller
#: changes between iterations; everything else on it is the input's. The same
#: list the checkpoint writes (:data:`~defuqumat.scf.fields.DRIVEN_LEAVES`).
_DRIVEN_FIELD_LEAVES = DRIVEN_LEAVES


def _carried_driven_field(field, seed_field, magnetization, resumed):
    """The field a run started from another state's continues with, and why not.

    Returns ``(field, None)`` with the seed's driven leaves poured onto this
    run's ``field``, or ``(field, reason)`` with this run's own field untouched
    and the reason the seed's could not be taken (``None`` reason and the input
    field where there is nothing to carry). Under a fixed-spin-moment scheme the
    field is the controller's state, replaced after every iteration, so a run
    that took the seed's density and not its field restarted the controller from
    the input's field beside a density converged under another, and said nothing
    (I65). Both routes reach this: the ``checkpoint_dir`` resume, whose
    ``load_state`` poured the leaves onto this calculation's field already, and
    an explicit ``starting_from`` -- ``load_state(..., calculation=c)`` or
    another run's result in memory, which no loader has checked.

    Only the leaves cross (:data:`~defuqumat.scf.fields.DRIVEN_LEAVES`); the
    spheres, the targets and the gain are this run's. Not carried, with a
    reason: another scheme or update rule, a leaf of another shape (a spin
    promotion reshapes the density and not the field). Not carried and not
    worth a reason: a continuation that reseeds or zeroes the magnetization
    (``magnetization = 'seed'`` or ``'none'``), which asked for the moment to
    start again, except on a resume, where the argument is refused anyway.
    """
    import equinox as eqx

    if (field is None or field.constraint not in FEEDBACK
            or not isinstance(seed_field, MagneticField)
            or seed_field.constraint not in FEEDBACK):
        return field, None
    if not resumed and magnetization in ("seed", "none"):
        return field, None
    if (seed_field.constraint != field.constraint
            or seed_field.fsm_update != field.fsm_update):
        return field, (
            f"the starting state's field is driven by {seed_field.constraint!r} "
            f"with the {seed_field.fsm_update!r} update and this run's by "
            f"{field.constraint!r} with {field.fsm_update!r}")
    carried = field
    for leaf in DRIVEN_LEAVES:
        value = getattr(seed_field, leaf)
        if value is None:
            continue
        current = getattr(field, leaf)
        if current is not None and np.shape(current) != np.shape(value):
            return field, (
                f"the starting state's driven {leaf} has shape "
                f"{np.shape(value)} and this run's {np.shape(current)}")
        dtype = jnp.asarray(field.uniform).dtype
        carried = eqx.tree_at(lambda f, leaf=leaf: getattr(f, leaf), carried,
                              jnp.asarray(value, dtype=dtype),
                              is_leaf=lambda x: x is None)
    return carried, None


def _broadcast_field(field, pools):
    """Rank 0's field, after its controller has stepped, on every pool.

    ``feedback`` steps on the output density, which every pool finishes itself
    from the reduced sums, so pools whose reductions differ in the last bit
    would drive the field to different values and the secant's history with
    it. The driven leaves go out from rank 0; the integration spheres and the
    targets are the input's and stay. A leaf that is ``None`` is ``None`` on
    every pool at the same iteration, since each one is set by the same step.
    """
    shared = pools.broadcast(tuple(getattr(field, name) for name in _DRIVEN_FIELD_LEAVES))
    for name, value in zip(_DRIVEN_FIELD_LEAVES, shared):
        if value is not None:
            field = eqx.tree_at(lambda f, name=name: getattr(f, name), field,
                                jnp.asarray(value), is_leaf=lambda x: x is None)
    return field


def _k_costs(calculation) -> np.ndarray:
    """What each k-point's solve costs relative to the others, for :func:`~defuqumat.parallel.balance`.

    Its plane waves (both spheres of a spiral's state), which is what ``h_psi``
    and the subspace products scale with, and **twice that at the Gamma point**,
    which took 60 Davidson steps per SCF where five other k-points took 32 to 34
    on the magnetic spinor si16 cell (``PERFORMANCE.md``, the pools against
    ``pw.x -nk``), and 98 against 42 in ``pw.x`` itself on the same cell. It is
    a static estimate on purpose: a solve timed at the second iteration runs at
    a loose threshold and does not predict the converged regime.
    ``DEFUQUMAT_POOL_BALANCE=blocks`` returns ``None``, which gives back the
    contiguous blocks, for an A/B.
    """
    if (os.environ.get("DEFUQUMAT_POOL_BALANCE") or "").strip().lower() == "blocks":
        # The contiguous blocks of ``divide_et_impera``, kept for an A/B.
        return None
    mask = np.asarray(calculation.basis.planewaves.mask)
    nk = calculation.system.kpoints.nk
    costs = np.array([float(mask[np.asarray(calculation.basis_rows(np.array([k])))].sum())
                      for k in range(nk)])
    gamma = np.all(np.abs(np.asarray(calculation.system.kpoints.coords)) < 1e-10, axis=1)
    return np.where(gamma, 2.0 * costs, costs)


def _refuse_under_pools(pools, calculation, *, checkpointing,
                        residual_solver, rotate_moments, field, warmup=0,
                        warmup_mixing="kerker") -> None:
    """Refuse by name what the k-point pools do not cover yet.

    Each of these reads or writes the whole set's wavefunctions, or takes a
    decision from a value only one pool holds, and none has been made
    pool-aware; running it anyway would return a rank-local number or leave
    one pool waiting at a collective the others have left.
    """
    nk = calculation.system.kpoints.nk
    refused = []
    if nk < pools.size:
        refused.append(f"{pools.size} pools for {nk} k-points (a pool with no "
                       "k-point has nothing to do)")
    # A spin spiral is not refused: the streamed passes address a k row and the
    # spiral's Hamiltonian, ``becsum`` and density kernels map it to its two
    # basis rows themselves (``basis_rows``), so a pool's rows need nothing
    # more. Measured: ``h-chain-spiral.in`` at 1, 2 and 3 pools, 5e-15 Ry after
    # six iterations; the ultrasoft ``o-chain-spiral-us.in``, 7e-14.
    # A seed is not refused: a whole-set span is sliced to the pool's rows by
    # ``stream_start``, and a pool's own span (a ``PoolStore``, what a pooled
    # result carries) is moved into this run's layout by ``Pools.redistribute``
    # before the loop and then taken by position.
    # A checkpoint is not refused: every pool writes its rows and rank 0 the
    # state (``_write_pooled_checkpoint``), and a load of any pool count
    # assembles the rows it holds (``checkpoint.load_state(rows=...)``).
    # A residual solver is not refused with its default Jacobian, the central
    # difference: ``F`` is the pooled iteration's own sequence at a fixed
    # ``ethr`` (``PooledScfResidual``), rank 0 runs the solver and the other
    # pools serve its evaluations. The two backends that differentiate stay
    # refused: ``autodiff`` traces the whole-set eigensolver, which a pool's
    # host store cannot enter, and ``sternheimer``'s solve reads every state.
    # ``residual_solver`` is the ``jvp`` backend's name, ``None`` for mixing.
    # Tetrahedra and ``from_input`` with a residual solver are refused here
    # under pools, on every rank before any pool work: one process takes them
    # (I71), the pooled pair is unmeasured, and raised inside a pooled
    # evaluation a refusal hung the run until the heartbeat
    # (``refuse_residual_occupations``).
    if residual_solver not in (None, False):
        refuse_residual_occupations(calculation.system)
    if residual_solver not in (None, False, "finite-difference"):
        refused.append(f"a residual scf_solver with jvp={residual_solver!r} (it "
                       "differentiates the whole set; jvp='finite-difference', "
                       "the default, runs under pools)")
    # Two that crashed rather than refused (audit 2026-11-15, ``driver-c`` F1
    # and F2), refused by name until each is made pool-aware and measured at two
    # pools. The switch to double casts the store with ``jnp.asarray``, and a
    # pool's store is a ``PoolStore`` whose ``__array__`` raises; the
    # Newton-Krylov warm-up calls ``step_states``, which ``PooledScfResidual``
    # does not override, so rank 0 ran the whole set alone and then handed the
    # solver an array where the pooled protocol expects a token. The warm-up
    # now takes ``step``, the pooled collective, except under an LDOS mixer,
    # which needs the states and eigenvalues of the whole set.
    if getattr(calculation, "switch_precision", None) is not None:
        refused.append("band_precision='mixed' (the switch to double does not "
                       "cast a pool's store; 'single' and 'double' run)")
    if (residual_solver not in (None, False) and int(warmup or 0) > 0
            and str(warmup_mixing).lower() in LDOS_DEPENDENT):
        refused.append(f"a Newton-Krylov warm-up with warmup_mixing={warmup_mixing!r} "
                       "(its LDOS pass reads the whole set; 'kerker' and 'anderson' run)")
    # ``rotate_moments`` is not refused: the torque is rank 0's before the
    # stepper sees it, and the states it turns and the sums it rebuilds from
    # them are each pool's rows, reduced.
    # A field or a constraint is not refused: ``converged`` reads the broadcast
    # ``accuracy`` and ``field.satisfied`` and is broadcast itself, and the
    # controller's driven leaves are rank 0's after every step
    # (``_broadcast_field``).
    if refused:
        raise NotImplementedError(
            "not available with k-point pools yet: " + "; ".join(refused)
            + ". Run with DEFUQUMAT_POOLS unset (one pool) for these.")


#: The vacuum fraction (:func:`~defuqumat.scf.robust.vacuum_fraction`) above
#: which ``mixing_mode = 'robust'`` starts a smeared cell on the LDOS
#: preconditioner. A monolayer it misfires on costs about one iteration
#: (``PLAN.md`` P129: NbSe2 10 against 9), so no film is told from a monolayer.
ROBUST_VACUUM = 0.3

#: The inner mixer ``mixing_mode = 'robust'`` uses, or ``None`` for the setup's
#: choice from the cell. Set only by ``tools/robust_mixing/run_one.py``, for the
#: control that separates the supervisor from the preconditioner it chose.
ROBUST_INNER = None

#: Whether the robust mode may raise plain Anderson's ``beta`` when every trial
#: is kept at once (:attr:`~defuqumat.scf.robust.Supervisor.beta`).
ROBUST_GROW_BETA = True



def _refuse_robust(calculation, *, scf_solver, rotate_moments,
                   mixing_beta_mag) -> None:
    """Every regime ``mixing_mode = 'robust'`` does not take, by name, at setup.

    Where the merit function does not exist or is not one functional over the
    run: a potential-only meta-GGA has no energy, the Berry-phase field's energy
    is on the states, tetrahedra give no smooth ``I``, and a feedback field, a
    fading one or the orientation stepper change the functional between
    iterations. The others are not implemented for it: a residual solver, and a
    separate magnetization step, which the mode sets itself.

    K-point pools and a checkpoint are not refused (``notes/incompat/I76.md``).
    Under pools only rank 0 judges a trial, as only it mixes, and what it
    decides reaches the others through the broadcast of the mixed state, plus,
    on the bottom rung, the mixed Hamiltonian, the step ``alpha`` and the stop
    (the loop's ``pooled and robust`` block). A checkpoint carries the
    supervisor in a third file (:func:`_write_supervisor`), which a resume pours
    back (:func:`_restore_supervisor`); a ``mixing_from`` alone carries the mixer
    history and starts the line search afresh.
    """
    reasons = []
    if calculation.functional.is_meta:
        reasons.append("a potential-only meta-GGA has no energy functional, so there "
                       "is no merit function to search on")
    if calculation.berry_field is not None:
        reasons.append("lelfield's energy is a Berry phase of the states")
    if calculation.system.occupations.startswith("tetrahedra"):
        reasons.append("the tetrahedron method gives no smooth energy in the input")
    field = calculation.magnetic_field
    if field is not None and (field.constraint in FEEDBACK or field.reducebf < 1.0):
        reasons.append("a feedback or fading field changes the functional between "
                       "iterations")
    if rotate_moments:
        reasons.append("rotate_moments turns the input between iterations")
    if get_scf_solver(scf_solver) is not None:
        reasons.append(f"scf_solver = {scf_solver!r} replaces the mixing loop")
    if mixing_beta_mag is not None:
        reasons.append("the mode sets the magnetization's step itself")
    if getattr(getattr(calculation, "hubbard", None), "constraints", None) is not None:
        reasons.append("a constraint on ns (TENSOR_MOMENTS or an orbital constraint) "
                       "makes the fixed point that of E plus the penalty, and the "
                       "merit is E alone")
    if reasons:
        raise NotImplementedError(
            "mixing_mode = 'robust' is refused here: " + "; ".join(reasons)
            + ". Use 'anderson' or 'ldos'")


def _robust_merit(calculation, total, terms, rho_out, becsum_out, ns_out,
                  field_scale, field) -> tuple:
    """``I = E_KS[P_out]``: the loop's total with every term at the output.

    ``eband + deband`` is already ``Tr[(T + V_ext) P_out]`` and the smearing
    term is this iteration's; what the mid-run total has at the *input* density
    is the Hartree and exchange-correlation energy, the PAW one-centre energy,
    the Hubbard energy and the saw-tooth's, and those are evaluated again here at
    the output, as the converged branch of ``run_scf`` does once. A fixed field's
    and a penalty constraint's energies are added, since the functional the
    supervisor searches on is the one the field is part of.

    ``total`` is the sum of ``terms`` **without** ``harris_correction``, the
    first-order term an unconverged iteration's reported total carries since
    P200: with every term at the output there is nothing for it to correct, and
    the merit is the number it was before that term existed, bit for bit.

    Returns ``(I, H_out)``, the second the Hamiltonian of the output,
    ``(v_scf, ddd_paw, v_ns)``, which the bottom rung mixes towards.
    """
    potential = calculation.potential(rho_out, field_scale, field)
    ddd_out = v_ns_out = None
    merit = total - terms["hartree"] - terms["xc"]
    pieces = [potential.ehart, potential.etxc]
    if calculation.is_paw:
        epaw, ddd_out = calculation.onecenter(becsum_out, None)
        pieces.append(epaw)
    if calculation.sawtooth is not None:
        pieces.append(potential.e_sawtooth)
    if field is not None:
        pieces += [potential.e_field, potential.e_constraint]
    values = [float(x) for x in jax.device_get(pieces)]
    merit += values[0] + values[1]
    position = 2
    if calculation.is_paw:
        merit += values[position] - terms["one_center_paw"]
        position += 1
    if calculation.sawtooth is not None:
        merit += values[position] - terms["efield"]
        position += 1
    if field is not None:
        merit += values[position] + values[position + 1]
    if calculation.is_hubbard:
        eth_out, v_ns_out, _ = calculation.hubbard_terms(ns_out)
        merit += float(eth_out) - terms["hubbard"]
    return merit, (potential.v_scf, ddd_out, v_ns_out)


def _take_rung(rung, mixer, calculation, layout, rho) -> None:
    """Change the inner mixer for one rung of the robust mode's ladder."""
    if rung == "restart":
        mixer.condition_limit = CONDITION_LIMIT_RESTART
    elif rung == "ldos":
        mixer.precondition = (
            ldos_preconditioner_g(layout, calculation.basis.dense,
                                  calculation.system.cell, beta=mixer.beta)
            if layout is not None else
            ldos_preconditioner(calculation.basis.dense, calculation.system.cell,
                                tuple(np.shape(rho)), beta=mixer.beta))
    mixer.reset()


def _restore_supervisor(supervisor, mixer, directory, resumed_at, calculation,
                        layout, rho, verbose, pair=None):
    """Pour a saved supervisor back; ``(damping, hamiltonian_in)`` for the loop.

    The counterpart of :func:`_write_supervisor`, called after the mixer
    history is restored. With no file, or one stamped with another iteration
    than the checkpoint being resumed, the supervisor starts afresh: the first
    input is kept and the line search starts from it, which costs at most the
    window and never the fixed point, and is said.

    **Only on a resume from a checkpoint** (``resumed_at > 0``). A
    ``mixing_from`` alone borrows a mixer history for a run whose input is not
    the checkpoint's, and Anderson can take a foreign history because it reads
    residual pairs; the supervisor cannot, since a rejected trial is rebuilt as
    ``_combine(_kept, _proposal, scale)``, a density of the other run. So there
    the mixer history crosses and the line search starts from this input.

    The mixer's ``beta`` and
    ``condition_limit`` come back as the supervisor left them, and an LDOS rung
    already taken is installed again *without* the history reset
    :func:`_take_rung` does, since the history restored is the one built under
    it.
    """
    from defuqumat.scf.checkpoint import load_supervisor
    from defuqumat.scf.robust import RUNGS

    path = Path(directory) / SCF_SUPERVISOR
    if not resumed_at:
        if verbose:
            print(f"  mixing_from = {directory} without a resumed state: "
                  f"mixing_mode = 'robust' keeps the mixer history and starts its "
                  f"line search from this input")
        return None, None
    if not path.exists():
        if verbose:
            print(f"  no supervisor state in {directory}: mixing_mode = 'robust' "
                  f"starts its line search from this input")
        return None, None
    try:
        saved = load_supervisor(path)
    except Exception as failure:       # noqa: BLE001 -- the mixer's reason
        warnings.warn(
            f"could not restore mixing_mode = 'robust''s supervisor from "
            f"{directory} ({type(failure).__name__}: {failure}); its line search "
            f"starts from this input. The density is unaffected",
            RuntimeWarning, stacklevel=3)
        return None, None
    if saved["iteration"] != resumed_at:
        warnings.warn(
            f"the supervisor in {directory} was written at iteration "
            f"{saved['iteration']} and the checkpoint resumed is iteration "
            f"{resumed_at}, so it belongs to another run and is not used; "
            f"mixing_mode = 'robust' starts its line search from this input",
            RuntimeWarning, stacklevel=3)
        return None, None
    if pair is not None and saved.get("pair") != pair:
        # Written after the state and the mixer moved into place, so a kill
        # between leaves the previous supervisor beside the new pair; the
        # stamp is what tells them apart when the iteration does not.
        warnings.warn(
            f"the supervisor in {directory} carries the pair stamp "
            f"{saved.get('pair')!r} and the state resumed {pair!r}, so it was "
            f"written beside another state and is not used; mixing_mode = "
            f"'robust' starts its line search from this input",
            RuntimeWarning, stacklevel=3)
        return None, None
    for name, value in saved["supervisor"].items():
        setattr(supervisor, name, value)
    if saved["mixer_beta"] is not None:
        mixer.beta = saved["mixer_beta"]
    if saved["condition_limit"] is not None:
        mixer.condition_limit = saved["condition_limit"]
    # The rungs taken so far, read off the module's ladder (which a control
    # run may have shortened, so ``RUNGS.index`` cannot be assumed).
    if ("ldos" in RUNGS[:supervisor.rung + 1] and supervisor.smeared
            and not supervisor.ldos):
        mixer.precondition = (
            ldos_preconditioner_g(layout, calculation.basis.dense,
                                  calculation.system.cell, beta=mixer.beta)
            if layout is not None else
            ldos_preconditioner(calculation.basis.dense, calculation.system.cell,
                                tuple(np.shape(rho)), beta=mixer.beta))
    if verbose:
        print(f"  supervisor restored from {directory}: rung "
              f"{supervisor.record['rung']}, step x{supervisor.scale:.3f}"
              f"{', damped Hamiltonian mixing' if saved['damping'] else ''}")
    return saved["damping"], saved["hamiltonian_in"]


def _turn_sites(site_turn, step, mixer, rho, becsum_state, ns_state, history_mode):
    """Turn the next input atom by atom, and the mixer's history with it (Stage 6d).

    The history is turned by the same function as the input, the projection of
    the change included, on the packed vector of :func:`_mix` (the dense box in
    real space, ``becsum`` per species, ``ns`` as its real view). Under
    ``rho_ddot`` the fit vectors are recomputed from the turned residuals, and
    the Gram matrix is dropped since the turn followed by the projection is not
    an isometry of either fit. ``'drop'`` forgets the history instead.
    """
    rho, becsum_new, ns_new = site_turn.turn(
        rho, tuple(becsum_state), ns_state if site_turn.slot_atoms else None, step)
    becsum_new = tuple(becsum_new) if becsum_state else becsum_state
    if site_turn.slot_atoms:
        ns_state = ns_new
    if history_mode == "drop":
        mixer.reset()
        return rho, becsum_new, ns_state
    if getattr(mixer, "layout", None) is not None:
        raise NotImplementedError(
            "turn_sites with a mixer layout in G (mixing_space = 'g') is refused "
            "at setup; this is the guard behind that refusal")
    rho_shape = tuple(np.shape(rho))
    head = int(np.prod(rho_shape))
    becsum_shapes = [None if b is None else tuple(np.shape(b)) for b in becsum_state]
    ns_spec = None
    if site_turn.slot_atoms and ns_state is not None:
        ns_dtype, ns_real = _ns_dtypes(ns_state)
        ns_spec = (tuple(np.shape(ns_state)), ns_dtype, ns_real)

    def unpack(vector):
        vector = np.asarray(vector)
        offset = head
        dens = vector[:head].reshape(rho_shape)
        blocks = []
        for shape in becsum_shapes:
            if shape is None:
                blocks.append(None)
                continue
            size = int(np.prod(shape))
            blocks.append(vector[offset:offset + size].reshape(shape))
            offset += size
        ns_block = None
        if ns_spec is not None:
            shape, dtype, real = ns_spec
            complex_ns = np.issubdtype(dtype, np.complexfloating)
            size = int(np.prod(shape)) * (2 if complex_ns else 1)
            block = np.ascontiguousarray(vector[offset:offset + size], dtype=real)
            if complex_ns:
                block = block.view(dtype)
            ns_block = block.reshape(shape)
            offset += size
        return dens, tuple(blocks), ns_block, offset

    def turn_vector(vector):
        dens, blocks, ns_block, end = unpack(vector)
        dens, blocks, ns_block = site_turn.turn(dens, blocks, ns_block, step)
        out = np.array(vector, copy=True)
        out[:head] = np.asarray(dens).ravel()
        offset = head
        for block in blocks:
            if block is None:
                continue
            size = int(np.size(block))
            out[offset:offset + size] = np.asarray(block).ravel()
            offset += size
        if ns_spec is not None:
            shape, dtype, real = ns_spec
            packed = _pack_ns(np.asarray(ns_block), dtype, real)
            out[offset:offset + packed.size] = packed
        return out

    refit = None
    metric = getattr(mixer, "metric", None)
    if metric is not None:
        def refit(residual):
            dens, _, ns_block, _ = unpack(residual)
            return metric(jnp.asarray(dens),
                          None if ns_block is None else jnp.asarray(ns_block), None)

    mixer.rotate_history(turn_vector, turn_vector, refit=refit, isometry=False,
                         keep_steps=True)
    return rho, becsum_new, ns_state


def _loop_keys(rotate_moments, turn_sites):
    """:func:`~defuqumat.scf.checkpoint.loop_keys`, imported where it is used."""
    from defuqumat.scf.checkpoint import loop_keys

    return loop_keys(rotate_moments, turn_sites)


#: Bytes of the path :func:`_broadcast_directory` carries between pools.
_DIRECTORY_BYTES = 4096


def _broadcast_directory(pools, directory):
    """Rank 0's automatic checkpoint directory on every pool, ``None`` for none.

    First one ``broadcast_flag``, the primitive every pooled run already uses,
    saying whether rank 0 resolved a folder; so a run with the switch off makes
    that one collective and nothing else. Only when it did, a fixed array of
    ``int32`` follows (the integer type of ``broadcast_flag``), the same shape on
    every pool whatever its own answer was. Its first entry is 1 for a path, 2
    for a path too long to carry, which every pool refuses.
    """
    if not pools.broadcast_flag(pools.rank == 0 and directory is not None):
        return None
    payload = np.zeros(_DIRECTORY_BYTES, dtype=np.int32)
    if pools.rank == 0:
        text = str(directory).encode("utf-8")
        if len(text) < _DIRECTORY_BYTES:
            payload[0] = 1
            payload[1:1 + len(text)] = np.frombuffer(text, dtype=np.uint8)
        else:
            payload[0] = 2
    payload = np.asarray(pools.broadcast(payload)).astype(np.int64)
    if int(payload[0]) == 2:
        raise ValueError(
            f"the automatic checkpoint directory is a path of more than "
            f"{_DIRECTORY_BYTES - 1} bytes and cannot be carried to every k-point "
            f"pool; set DEFUQUMAT_CHECKPOINT_ROOT to a shorter one, or name "
            f"checkpoint_dir")
    body = bytes(int(x) for x in payload[1:]).rstrip(b"\0")
    return Path(body.decode("utf-8"))


class _SignalToken:
    """A local of ``run_scf`` whose end tells :class:`_SignalStop` the run is gone."""


class _SignalStop:
    """A SIGTERM noted for one SCF, so the loop can write its state and stop.

    One object per ``run_scf`` call, held in its local ``signal_stop``, never a
    module-level flag. :meth:`install` puts :meth:`_note` in place of the
    process's SIGTERM handler and keeps the old one, and ``run_scf`` puts the
    old one back with :meth:`restore` on every exit of its loop.

    **An exception inside the loop leaves the handler in place, and the
    handler then acts as the old one.** A ``finally`` around the loop would
    re-indent a thousand lines, and a wrapper around ``run_scf`` would move
    every ``stacklevel`` of its warnings by one frame. So :meth:`_note` asks
    whether the ``run_scf`` that owns it is still on the stack (a frame named
    ``run_scf`` whose ``signal_stop`` is this object, above the frame the
    signal interrupted). If it is, the signal is noted; if it is not, the old
    handler is put back and the signal raised again, so it reaches that
    handler as if this one had never been there. No frame is held. It installs
    nothing off the main thread (where ``signal.signal`` raises), nothing over a
    handler Python cannot give back (``signal.getsignal`` answering ``None``:
    one installed outside Python) and nothing over ``SIG_IGN``.

    **The stop hands the signal on.** After the state is written ``run_scf``
    puts the old handler back and raises SIGTERM again, so the process ends the
    way the sender expects (the default handler: death by signal 15, exit code
    143). ``CheckpointedOnSignal`` is raised only if the old handler returns.
    """

    def __init__(self):
        self.fired = False
        self.installed = False
        self.previous = None

    def _owner_running(self, frame) -> bool:
        while frame is not None:
            if (frame.f_code.co_name == "run_scf"
                    and frame.f_locals.get("signal_stop") is self):
                return True
            frame = frame.f_back
        return False

    def _note(self, signum, frame):
        if self._owner_running(frame):
            self.fired = True
            return
        import signal

        self.restore()
        signal.raise_signal(signum)

    def guard(self) -> _SignalToken:
        """A token for a local of ``run_scf``: when it is freed, :meth:`_abandoned` runs.

        **A signal noted in a run that then leaves by an exception is handed
        on** (review of ``21b66ea7``): the exception skips the stop after the
        loop, so the flag stayed on a handler nobody read, and the SIGTERM was
        lost until a second one came. The token lives in the frame of
        ``run_scf``, which is freed when the exception has been handled and its
        traceback dropped (at once for a plain ``except``, at the next garbage
        collection when the frame is in a cycle).
        """
        import weakref

        token = _SignalToken()
        weakref.finalize(token, self._abandoned).atexit = False
        return token

    def _abandoned(self) -> None:
        """Restore the old handler and hand a noted signal on, if the run did not."""
        if not self.installed:
            return
        import signal

        try:
            self.restore()
        except ValueError:
            # Off the main thread ``signal.signal`` raises; the handler then
            # hands the next signal on itself (:meth:`_note`).
            return
        if self.fired:
            signal.raise_signal(signal.SIGTERM)

    def restore(self) -> None:
        """Put the handler found at :meth:`install` back."""
        import signal

        if self.installed:
            signal.signal(signal.SIGTERM, self.previous)
            self.installed = False

    def install(self) -> bool:
        import signal
        import threading

        if threading.current_thread() is not threading.main_thread():
            return False
        import sys

        here = sys._getframe(1)
        previous = signal.getsignal(signal.SIGTERM)
        # A handler left by an SCF that ended in an exception stands for the
        # one it replaced; take that one, so the chain does not grow. One whose
        # SCF is still running (a ``run_scf`` inside another) is kept, so this
        # run's restore gives it back.
        while (getattr(previous, "__func__", None) is _SignalStop._note
               and not previous.__self__._owner_running(here)):
            previous = previous.__self__.previous
        # ``None``: a handler installed outside Python, which could not be
        # restored. ``SIG_IGN``: the process was told to ignore SIGTERM, and a
        # run must not turn that into a stop.
        if previous is None or previous == signal.SIG_IGN:
            return False
        self.previous = previous
        signal.signal(signal.SIGTERM, self._note)
        self.installed = True
        return True


def run_scf(
    system: System,
    pseudos: tuple[Pseudopotential, ...],
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    max_iterations: int = 100,
    mixing_mode: str = "anderson",
    mixing_beta: float | None = None,
    mixing_ndim: int | None = None,
    calculation: Calculation | None = None,
    diagonalization: str | None = None,
    david: int | None = None,
    diago_full_acc: bool = False,
    verbose: bool = False,
    k_batch: int | None | str = "default",
    projectors: str | None = "default",
    wfc_store: str | None = "default",
    memory_mode: str | None = "default",
    band_batch: int | None | str = "default",
    band_precision: str | None = "default",
    starting_density: jnp.ndarray | None = None,
    starting_becsum: tuple | None = None,
    starting_ns: jnp.ndarray | None = None,
    starting_wavefunctions: jnp.ndarray | None = None,
    starting_from: object | None = None,
    magnetization: str = "auto",
    starting_tau: jnp.ndarray | None = None,
    mixing_fixed_ns: int = 0,
    tstress: bool | None = None,
    scf_solver: str = "mixing",
    scf_solver_options: dict | None = None,
    checkpoint_dir=None,
    checkpoint_every: int = 10,
    checkpoint_mismatch: str | None = None,
    checkpoint_requires_fingerprint: bool = False,
    auto_checkpoint: bool | str | None = None,
    checkpoint_automatic: bool = False,
    resume_over_seed: bool = False,
    checkpoint_note: dict | None = None,
    mixing_from=None,
    max_seconds: float | None = None,
    residual_split: bool = False,
    mixing_beta_mag: float | None = None,
    mixing_space: str | None = None,
    mixing_fit: str | None = None,
    rotate_moments: bool = False,
    torque_conv_thr: float = 1.0e-8,
    becsum_conv_thr: float | None = None,
    rotation_trust: float = 0.1,
    rotation_start: float = 1.0e-5,
    rotation_freeze_phase: bool = True,
    rotation_flat_curvature: float | None = None,
    turn_sites: bool | list | tuple = False,
    site_torque_conv_thr: float | None = None,
    site_turn_trust: float = 0.3,
    site_turn_start: float = 1.0e-3,
    site_moment_min: float = 0.1,
    site_turn_width: float = 0.7,
    site_turn_history: str = "rotate",
    pools=None,
    diago_thr_init: float | None = None,
    degeneracy_tol: float | None = None,
    startingwfc: str = "atomic+random",
    memory_check: str | None = None,
) -> SCFResult:
    """Run the self-consistent field loop to convergence.

    ``conv_thr`` is compared against the estimated self-consistency error --
    QE's ``dr2``, the Hartree energy of the density residual, in Ry -- so it
    means the same thing here as in a ``pw.x`` input.

    ``k_batch`` is how many k-points are held in flight at once: 1 is QE's
    ``k_loop``, ``None`` is one ``vmap`` over the whole axis, and it trades
    memory against speed without touching the answer
    (:mod:`defuqumat.batching`). It is ignored when ``calculation`` is given,
    which already carries its own.

    ``projectors`` is the other half of that trade and is a **resident**-set
    dial rather than an in-flight one: ``store`` holds ``<k+G|beta>`` for every
    k-point, ``rebuild`` keeps only the phase-free core and forms each
    k-point's on demand, which is ``init_us_2`` inside ``c_bands.f90``'s
    ``k_loop``. Same expression either way, so no number moves. It is ignored
    when ``calculation`` is given, for the same reason ``k_batch`` is.

    ``memory_mode`` (``'memory'`` or ``'speed'``) is the preset every
    ``'default'`` dial resolves from (:data:`~defuqumat.batching.MEMORY_MODES`),
    and ``band_batch`` is how many bands go through the grid at once, resolved
    by :func:`resolve_band_batch_for` -- chosen from the card in memory mode on
    an accelerator. Both are ignored when ``calculation`` is given.

    ``diago_full_acc`` is ``pw.x``'s switch of the same name, and it is
    ``False`` here as it is there. With it off, a band whose fractional
    occupation has fallen below 0.01 is diagonalised to ``max(5 ethr, 1e-5)``
    Ry instead of to ``ethr`` (:func:`band_thresholds`): empty states carry no
    charge, so nothing the SCF is solving for reads them, and converging them
    as hard as the occupied ones is work spent on numbers the density does not
    contain. ``True`` holds every band to ``ethr``, which is what to set when
    the empty eigenvalues are themselves the answer -- and it is also the
    control experiment, since the first SCF iteration has no occupations yet
    and is therefore identical either way. Band-structure, NSCF and response
    runs never take this path at all: they have no occupations of their own and
    diagonalise every band at full accuracy, exactly as ``non_scf.f90`` does.

    ``starting_density`` replaces the superposition of atomic charges the run
    would otherwise start from. It is what a relaxation hands the next geometry
    (``PW/src/update_pot.f90``): the density of the previous ionic step is a far
    better guess than the atomic one and costs several SCF iterations less.
    ``starting_becsum`` is its ultrasoft/PAW counterpart, and ``starting_ns``
    its DFT+U one. **The mixed state is all three together**, and giving one
    without the others starts the run from two different states at once.

    ``starting_wavefunctions`` is a *span* for the first Rayleigh-Ritz rather
    than a set of wavefunctions -- see
    :meth:`Calculation.starting_wavefunctions`. It replaces the pseudo-atomic
    orbitals, and it is ignored by a residual solver, which starts its own.

    ``startingwfc`` is ``pw.x``'s variable for the start from atomic orbitals:
    ``'atomic+random'`` (the default, ``pw.x``'s too) multiplies every
    coefficient of the orbitals by ``1 + 0.05 rr1 exp(2 pi i rr2)`` when they
    number at least ``nbnd``, and ``'atomic'`` leaves them as they are, which
    is the start of every run here before 2026-11-27
    (:meth:`Calculation.starting_wavefunctions` says why the factor is there).
    It does nothing to a given ``starting_wavefunctions``, a resumed state, or
    the serial residual solver's start. It is **not** read from an input
    file's ``&electrons``. ``'random'`` and ``'file'`` are refused by name.

    ``diago_thr_init`` is ``pw.x``'s variable of the same name, the eigenvalue
    threshold ``ethr`` of the first iteration, and ``None`` is ``ETHR_INIT``
    (1e-2), the value for a start from atomic orbitals. The second iteration
    resets it to 1e-2 and tightens it from ``dr2`` as always (``next_ethr``),
    and the first iteration's redo test reads it, so a first diagonalisation
    whose density turns out better than ``diago_thr_init * nelec`` is redone at
    ``0.1 dr2 / nelec``, which is ``tr2_min`` in ``electrons.f90:677``,
    ``:898-906``. It is floored at the band side's ``ethr`` floor. What it is
    for is a start from states that are already nearly converged: a relaxation
    passes 1e-6 with the previous ionic step's wavefunctions, which is what
    ``run_pwscf.f90:331-334`` sets for every step after the first. It is **not**
    read from an input file's ``&electrons``, and two things override it: a
    residual solver, which sets the threshold from its own converged ``dr2``,
    and a checkpoint resume, which restores the one it left with.

    ``starting_from`` is all four at once, taken from another run's
    :class:`SCFResult` **and promoted into this run's spin regime**: a converged
    unpolarized density becomes the starting point of a collinear run, a
    collinear one of a noncollinear run, and spin-orbit coupling is switched on
    and off without going back to the atoms
    (:mod:`defuqumat.scf.continuation`). Pass a
    :class:`~defuqumat.scf.continuation.ContinuedState` instead of the result
    itself to control how the magnetization crosses -- carried, or seeded from
    this run's ``starting_magnetization``, which is what decides whether a
    magnetic run started from a non-magnetic one can leave the symmetric
    solution at all.

    ``magnetization`` is that same choice without having to build the state by
    hand, and it is what a sweep over magnetic configurations needs: ``"auto"``
    carries the source's moment where it has one and seeds this run's
    ``starting_magnetization`` where it does not, ``"carry"`` insists on the
    first, ``"seed"`` insists on the second -- which is how a **different**
    magnetic state is reached from the same converged charge -- and ``"none"``
    starts unpolarized. It acts on ``starting_from`` and on nothing else, so it
    is refused rather than ignored when there is no seed for it to act on, when
    the seed is already a ``ContinuedState`` that has resolved the question, and
    on a **checkpoint resume**: a resubmitted command line carries its arguments
    every time, and a resume that re-seeded the magnetization would throw away
    the converged moment on every wall-clock kill.

    ``checkpoint_dir`` writes the run's state and its **mixer history** every
    ``checkpoint_every`` iterations, so a job killed at its wall clock loses at
    most that many rather than all of them. Pass the same ``checkpoint_dir``
    again to resume (below); by hand, the state is
    ``starting_from=load_state(dir / "scf-state.npz", system=..., calculation=...)``
    and the history ``mixing_from=dir``, which is what carries it: a resume that
    restores only the density restarts Anderson empty and pays back the
    iterations it saved. **The write is the wavefunctions**, tens of gigabytes
    on a large cell, so the interval is a knob and not every iteration -- and it
    is a scratch-directory operation. A run whose field changes between
    iterations checkpoints too: ``reducebf``'s scale and a fixed-spin-moment
    controller's field (the field and the secant's previous pair) are in the
    file, and the field comes back only with ``calculation=``, since its
    spheres, targets and gain are the input's.

    **The two resume routes do not restore the same things.** Passing the same
    ``checkpoint_dir`` again (below) is the resume: it also restores the loop's
    iteration count, ``ethr``, ``accuracy``, the occupations and
    ``reducebf``'s scale, so the resumed run is the uninterrupted one. The
    explicit ``starting_from`` route carries the density, ``becsum``, ``ns``,
    the wavefunctions and a fixed-spin-moment field, and starts the loop's
    schedule afresh, so it converges to the same state on a different
    schedule, and it does not carry ``reducebf``'s scale. A starting state whose
    driven field belongs to another scheme or update rule is warned about and
    the run keeps the input's field.

    **Two things about a resume that the argument names do not say.** Passing
    ``checkpoint_dir`` at a directory that already holds a state *resumes from
    it*, and if the same call also carries a seed (``starting_density`` and its
    siblings) the checkpoint wins and the seed is ignored with a warning -- the
    recovery this feature advertises is "resubmit the same command line", and a
    cluster script's line carries its seed on every submission. Pass
    ``checkpoint_dir=None`` to start from the seed instead. And
    ``max_iterations`` is this **submission's** budget rather than the run's
    total: the loop runs ``resumed_at + max_iterations``, which is what a
    resubmit wants and is not what the name suggests to a caller sizing a wall
    clock. Use ``max_seconds`` for the wall clock, which is a deadline rather
    than a count and stops the loop in time to write a checkpoint.

    **Only the run that wrote a checkpoint resumes it.** The file carries a
    run fingerprint (:func:`~defuqumat.scf.checkpoint.run_fingerprint`: the
    positions, cell, species, datasets, cutoffs, k-set, spin regime, starting
    moments and angles, Hubbard input, field and constraint, ``spiral_q``,
    quantization axis and ``soc_scale``), and the resume compares it with this
    run's before it loads anything. ``conv_thr``, the mixer, the iteration cap
    and the dials are not in it, so a tighter rerun still resumes. On a
    mismatch ``checkpoint_mismatch`` decides: ``'fresh'`` warns naming the keys
    and starts from this run's seed as if the directory were empty, ``'raise'``
    raises :class:`~defuqumat.scf.checkpoint.CheckpointMismatch` naming them.
    ``None`` reads ``DEFUQUMAT_CHECKPOINT_MISMATCH`` and then
    :data:`~defuqumat.scf.checkpoint.DEFAULT_MISMATCH` (``'fresh'``). A file
    written before the fingerprint existed resumes as before, unless
    ``checkpoint_requires_fingerprint`` is set, which treats it as another
    run's; that flag is for a directory the code names itself. A spiral
    checkpoint at another ``q`` stays the transported seed it was (P216).
    **A converged run writes its state too**, so the same command after it
    takes one iteration; ``SCFResult.iterations`` is absolute across a resume,
    so it reads the first run's count plus one there, and ``len(history)`` is
    this submission's.

    **The automatic directory** (``auto_checkpoint``, off by default). With it
    on and no ``checkpoint_dir`` named, the run writes to and resumes from
    ``./defuqumat-checkpoints/<digest>/`` under the working directory at the
    start of the run (``DEFUQUMAT_CHECKPOINT_ROOT`` replaces
    ``./defuqumat-checkpoints``), the digest being
    :func:`~defuqumat.scf.checkpoint.run_tag` of the run fingerprint with the
    seeds, so two runs that could reach different solutions never share a
    folder. ``None`` reads ``DEFUQUMAT_AUTO_CHECKPOINT`` (``on``/``off``) and
    then :data:`~defuqumat.scf.checkpoint.DEFAULT_AUTO` (``'off'``). A named
    ``checkpoint_dir`` always wins. There a file without the run fingerprint
    never resumes (``checkpoint_requires_fingerprint`` is forced on), a file of
    another run starts the run fresh whatever ``checkpoint_mismatch`` says, so
    does a state that cannot be read (truncated, another format), and a
    state that fails the electron count of the continuation starts the run
    fresh with a warning, where a named directory raises (``OPEN.md`` Part
    XXXII item 10). A run handed another run's computed state
    (:data:`~defuqumat.scf.checkpoint.AUTO_REFUSING_SEEDS`: ``starting_from``,
    a density, ``becsum``, states or ``tau``) takes no automatic directory, read
    or written; a ``starting_ns`` is in the digest and does. The SCFs inside
    one workflow call pass ``auto_checkpoint=False``; a scan (the spiral
    wavevectors, the directions of a relaxed anisotropy, the fields of the
    magnetoelectric tensor) hands each of its SCFs a folder of its own instead
    (:func:`~defuqumat.scf.checkpoint.scan_directories`). One state per folder,
    the newest write replacing the older; nothing is deleted.

    Two options are for those scans and not for a caller.
    ``checkpoint_automatic`` says that the named ``checkpoint_dir`` is one the
    code chose (a point of an automatic scan folder), so it behaves as the
    automatic directory does: an old file never resumes, and a file of another
    run, an unreadable one or a failed electron count starts fresh.
    ``resume_over_seed`` lets a state in ``checkpoint_dir`` win over
    ``starting_from``, which otherwise always wins: the seed is then the walk's
    (the state of the point before), and the point resumes its own state when it
    has one and starts from the seed when it has none. ``checkpoint_note``, a
    small JSON-able dict, is written into the metadata of every state file of
    the run (key ``note``), with an ``origin`` made when the run starts fresh;
    a resume keeps the note of the file it resumes, ``origin`` included. A
    warm walk records there the point its seed came from, whether that point
    had converged and its ``origin``
    (:func:`~defuqumat.scf.checkpoint.walk_point_options`).

    **A SIGTERM writes the state and stops the run** whenever a checkpoint
    directory is active, named or automatic. The run installs a handler for
    the length of the mixing loop, on the main thread only and not over
    ``SIG_IGN``, which sets a flag (a ``scf_solver`` solve before the loop is
    not covered). At the end of the iteration in progress the loop writes the
    state and mixer pair as a stop always does. If the pair was written, a line
    on stderr names the directory; then the previous handler is put back and
    SIGTERM raised again, so the process ends as the sender expects (the
    default handler: death by signal 15, exit code 143), and
    :class:`~defuqumat.scf.checkpoint.CheckpointedOnSignal` is raised only if
    that handler returns. If the write failed, nothing claims a state and the
    signal reaches the previous handler all the same. The iteration and the
    write must fit in the time between the SIGTERM and the SIGKILL. Without a
    checkpoint no handler is installed and SIGTERM ends the process as before.
    Under k-point pools JAX's preemption service owns the signal
    (:func:`~defuqumat.parallel.poll_stop`), the decision is broadcast from
    rank 0 at the iteration boundary, and with a written pair every pool raises
    ``CheckpointedOnSignal`` after the write, without raising the signal again.

    ``starting_ns`` also decides *which* self-consistent solution a DFT+U run
    finds, which ``starting_density`` alone does not: ``init_ns`` fills the
    occupation matrix diagonally by **Hund's rule**, so the default start is
    strongly spin-polarised however small ``starting_magnetization`` is. A run
    meant to begin near the unpolarised solution has to say so here.

    ``mixing_space`` is where the mixer keeps the density, and this code's own
    knob rather than ``pw.x``'s. ``'g'`` (also ``'reciprocal'``) is ``pw.x``'s
    ``mix_type``: the Anderson history holds the density's coefficients on the
    smooth sphere ``|G|^2 < 4 ecutwfc``, one G of each ``(G, -G)`` pair, and the
    shell between it and ``ecutrho`` is mixed linearly at ``mixing_beta`` and
    never stored, so above dual 4 the history is a fraction of what it was
    (:class:`~defuqumat.scf.mixing.SphereLayout`). ``'r'`` (also ``'real'``) is
    the whole dense grid in real space. ``None`` is
    :data:`~defuqumat.scf.mixing.DEFAULT_MIXING_SPACE`. Both reach the same fixed
    point; the path, and on a cell with more than one self-consistent state the
    state reached, can differ. The adaptive mixer is pointwise in real space
    and is always ``'r'``.

    ``mixing_fit`` is the inner product the Anderson mixer fits its
    coefficients in, and this code's own knob. ``'rho_ddot'`` is ``pw.x``'s:
    the same weighted metric ``conv_thr`` is measured in, which is what
    converges a metal film (``PLAN.md`` P146). ``'flat'`` is the plain Euclidean
    Gram matrix of the packed real-space vector, the default before P146; it
    also bounds the residual at high G, which ``rho_ddot`` weights by
    ``1/G^2`` and ``conv_thr`` does not ask for. ``None`` is
    :data:`RHO_DDOT_FIT`. Both reach the same fixed point; the path, the stop
    point and, on a cell with more than one state, the state reached can
    differ. Only the Anderson mixer fits coefficients, so the others ignore it.

    ``mixing_fixed_ns`` is QE's ``&electrons`` variable of the same name: for
    that many iterations the Hubbard occupation matrix is held at its starting
    value while the density relaxes around it. It is how a magnetic insulator is
    steered towards a particular one of several self-consistent occupations, and
    it does nothing at all in a run with no Hubbard U.

    ``tstress`` is QE's ``&control`` switch of the same name: compute the stress
    tensor once the density has converged and put it on
    :attr:`SCFResult.stress`. ``None`` -- the default -- takes it from the
    input, through :attr:`~defuqumat.system.builder.System.tstress`, so that a
    file carrying ``tstress = .true.`` gets a tensor here exactly as it does
    from ``pw.x``. It is not on unconditionally because it costs a strain
    gradient (roughly two SCF iterations, see `PERFORMANCE.md`), which is why
    ``run_pwscf`` calls ``stress()`` after ``electrons()`` rather than inside it.

    ``scf_solver`` chooses *how* the fixed point is found (rule R4, registry in
    :mod:`defuqumat.scf.solvers`). ``"mixing"`` is the loop below and the
    default. ``"newton-krylov"`` instead solves ``F(rho) - rho = 0`` with an
    inexact Newton method whose Jacobian action comes from differentiating one
    SCF step, and then hands its answer to this same loop as a starting density
    -- which converges in one iteration and is what builds the result, so no
    energy term has a second implementation. **Anderson mixing is already a
    quasi-Newton method on that residual**, so the difference is an exact
    Jacobian against a fitted one, and it pays only where the fit is bad; see
    :mod:`defuqumat.scf.solvers` and ``PLAN.md`` P22.

    **A stress the input asked for and this code cannot produce is skipped with
    a warning, not raised.** The regimes P11 does not cover -- noncollinear,
    spin spirals, an external field -- are common in inputs that also carry
    ``tstress = .true.``, and an optional diagnostic must not be able to fail
    the SCF that produced it. Passing ``tstress=True`` explicitly raises
    instead, because then the caller wants the number.

    **k-point pools** (:mod:`defuqumat.parallel`, ``pw.x -nk``): ``pools`` is a
    :class:`~defuqumat.parallel.Pools`, by default this process's, which is one
    pool unless ``DEFUQUMAT_POOLS`` started more. With more than one, every
    process runs this function on the same input, each diagonalises and sums
    its own share of the k-points through the streamed store, the raw sums over
    k are all-reduced before they are finished, the eigenvalues are gathered for
    the occupations, and rank 0's ``accuracy``, ``converged``, deadline and
    mixed state are broadcast so that no pool can take a different decision.
    Only rank 0 prints. The result's ``wavefunctions`` is the pool's own
    :class:`~defuqumat.parallel.PoolStore`, which no whole-set consumer can read.
    What phase 1 does not cover is refused by name before the loop.

    **``memory_check``** (``'warn'``, ``'off'`` or ``'refuse'``; ``None`` reads
    ``DEFUQUMAT_MEMORY_CHECK``, then the policy of :mod:`defuqumat.memory`, which
    is ``'warn'``) compares the SCF's working set with what this process has
    left, once, after the calculation is built and before the start and the
    first Davidson call: on a CPU :func:`~defuqumat.sizing.estimate_size` at the
    calculation's own dials against the memory limit (``DEFUQUMAT_MEMORY_LIMIT``,
    the cgroup, Slurm, or ``MemAvailable``) minus the resident set, on a card the
    choosers' own "does not fit". Over budget it warns
    (:class:`~defuqumat.memory.MemoryBudgetWarning`) or, under ``'refuse'``,
    raises :class:`~defuqumat.memory.MemoryBudgetExceeded`. It never changes a
    dial, and it is not part of a calculator's SCF cache key.

    **``turn_sites``** turns each magnetic atom after every mix
    (:mod:`defuqumat.scf.site_turn`, ``notes/spin-orbital/stage6/TURN-DESIGN.md``):
    ``True`` turns every atom with a starting moment, a list names the atoms. The
    magnetization is rotated pointwise by a partition of unity of rotation
    vectors, one per atom, ``becsum`` and ``ns`` rigidly at each atom's own
    vector, and the mixer's history with them (``site_turn_history = 'rotate'``,
    or ``'drop'``). The vectors are one joint quasi-Newton step on the residual
    torque ``T_a = int w_a (m_out - m_in) x B_in`` with its PAW and Hubbard
    shares, which is zero at self-consistency, so the fixed point does not move.
    The run is converged when ``dr2 < conv_thr`` and the largest per-atom norm of
    the projected torque is below ``site_torque_conv_thr`` (Ry per radian), which
    is also the torque below which no step is taken. ``None``, the default, is
    ``sqrt(conv_thr)`` (:func:`~defuqumat.scf.site_turn.resolve_site_torque_conv_thr`
    says why): the torque is linear in the residual where ``dr2`` is quadratic,
    and on every cell measured it is 0.01 to 0.19 of ``sqrt(dr2)``, so the
    default never holds a run past ``conv_thr`` there, while an absolute number
    did by up to five orders.
    ``site_turn_trust`` bounds each atom's turn per step (radians),
    ``site_turn_start`` is the ``dr2`` below which steps are taken,
    ``site_moment_min`` (Bohr magnetons) masks an atom with a smaller site moment,
    ``site_turn_width`` (bohr) is the width of the partition. For LSDA and
    ``'kubler'`` the torque is minus the gradient of the Harris-Foulkes energy;
    under ``'grad_m'``, and for PAW's one-centre share under a gradient
    functional, it is a search direction that vanishes with the residual. Off
    by default; its refusals are :func:`~defuqumat.scf.site_turn.refuse_turning_sites`.
    """
    require_known_startingwfc(startingwfc)
    pools = current_pools() if pools is None else pools
    pooled = pools.size > 1
    if pooled and pools.rank != 0:
        verbose = False
    calculation = calculation or Calculation(
        system, pseudos, diagonalization=diagonalization, k_batch=k_batch,
        david=david, projectors=projectors, memory_mode=memory_mode,
        band_batch=band_batch, band_precision=band_precision,
    )
    if becsum_conv_thr is not None:
        # The test reads ``becsum``, so a run with none would ignore it, and the
        # residual solver's convergence measure has no such term.
        if not any(getattr(p, "is_ultrasoft", False) for p in calculation.pseudos):
            raise ValueError(
                "becsum_conv_thr needs an ultrasoft or PAW dataset: it tests the "
                "change of becsum, and a norm-conserving run has none")
        if get_scf_solver(scf_solver) is not None:
            raise NotImplementedError(
                f"becsum_conv_thr is a test of the mixing loop; scf_solver = "
                f"{scf_solver!r} does not carry it. Use scf_solver = 'mixing'")
    # A threshold the band side cannot deliver is refused rather than chased: in
    # single precision the SCF would stop at the floor and report convergence.
    switch_to = getattr(calculation, "switch_precision", None)
    if switch_to is None and conv_thr < getattr(calculation, "conv_thr_floor", 0.0):
        raise ValueError(
            f"conv_thr = {conv_thr:.1e} is below what band_precision = "
            f"{calculation.band_precision.name!r} delivers on this calculation "
            f"({calculation.conv_thr_floor:.1e}); run the last iterations in "
            "double, run_scf(..., starting_from=result) with band_precision='double'")
    # The rows this pool holds, fixed for the run and computed before a resume
    # needs them: longest-first on each k-point's estimated cost, so that a pool
    # holding the Gamma point takes fewer others (``parallel.balance``).
    # Every pool's rows, which every pool computes alike, so the gather of the
    # eigenvalues below needs no shares or positions from the others.
    pool_layout = (pools.layout(calculation.system.kpoints.nk, costs=_k_costs(calculation))
                   if pooled else None)
    pool_rows = pool_layout[pools.rank] if pooled else None
    if pooled:
        # Every pool has built its calculation before the first collective, so
        # gloo's context is made with all of them present (``Pools.barrier``).
        pools.barrier("run_scf")
    nbnd = nbnd or system.nbnd or default_nbnd(
        calculation.nelec,
        system.occupations,
        *((calculation.nelup, calculation.neldw) if system.nspin == 2 else (None, None)),
        noncolin=system.noncolin,
    )

    # The loop state a resume re-enters with -- ``iter``, ``dr2``, ``ethr``. Set
    # only by the checkpoint path: an explicit ``starting_from`` is a *different
    # run's* converged state, whose iteration count and threshold say nothing
    # about this one's schedule.
    resumed_state = None
    seed_field = seed_magnetization = None
    # The pair stamp of the state a resume reads, which the mixer history
    # beside it must carry too (``checkpoint.save_state_and_mixer``).
    resumed_pair = state_pair = None
    # The start the caller named, digested here, before the resume branch
    # below drops it: it is part of the run fingerprint, so a run seeded
    # towards another solution does not resume this directory's
    # (``checkpoint.seed_digest``).
    seeds = None
    # A ``starting_ns`` the caller named, kept when a resume drops it below, so
    # that ``ns_distance_from_start`` is still measured from it (it is in the
    # run fingerprint, so the resumed run is the one that started from it).
    named_ns_start = None
    # **The automatic directory** (step 3b of ``plans/memory-management.md``),
    # resolved before anything reads ``checkpoint_dir``: from here on it is a
    # directory like a named one, with two differences kept in ``automatic``
    # (an old file never resumes, a failed electron count starts fresh). In a
    # pooled run rank 0 resolves it and every pool takes its path, so a pool
    # started from another working directory or environment cannot write or
    # read another folder (``_broadcast_directory``).
    automatic = False
    if checkpoint_dir is None and auto_checkpoint is not False:
        from defuqumat.scf.checkpoint import (
            automatic_directory, loop_keys, resolve_auto)

        # Read on every pool, so a misspelt switch is refused by every one of
        # them and not by rank 0 alone, which would leave the others waiting.
        switched_on = resolve_auto(auto_checkpoint)
        resolved = None
        if switched_on and (not pooled or pools.rank == 0):
            resolved = automatic_directory(
                calculation, True, loop=loop_keys(rotate_moments, turn_sites),
                starting_from=starting_from,
                starting_density=starting_density, starting_becsum=starting_becsum,
                starting_wavefunctions=starting_wavefunctions,
                starting_tau=starting_tau, starting_ns=starting_ns,
                mixing_fixed_ns=mixing_fixed_ns)
        if pooled:
            resolved = _broadcast_directory(pools, resolved)
        if resolved is not None:
            checkpoint_dir = resolved
            automatic = True
            checkpoint_requires_fingerprint = True
            if verbose:
                print(f"  automatic checkpoint directory: {checkpoint_dir}")
    if checkpoint_dir is not None and checkpoint_automatic:
        # A point of an automatic scan folder (step 3c): named by the
        # workflow, owned by the code, so it is read as the automatic folder.
        automatic = True
        checkpoint_requires_fingerprint = True
    # **The memory check, before the heavy work** (Phase 2 of
    # ``plans/memory-management.md``): the calculation exists, so the resident
    # set holds it, and the store, the start, the loop and a resume's read of
    # the states are all ahead. It comes after the switch of the automatic
    # folder, which every pool reads before any collective, since under pools
    # this check is a collective. The store is the one the loop will resolve
    # below, read here without side effects.
    from defuqumat.memory import check_step

    check_step(
        calculation, "the SCF", nbnd=int(nbnd),
        wfc_store=("stream" if pooled else resolve_scf_wfc_store(
            wfc_store, calculation.memory_mode, calculation.k_batch,
            calculation.system.kpoints.nk)),
        mixer=dict(mixing_mode=mixing_mode, mixing_ndim=mixing_ndim,
                   mixing_space=mixing_space),
        rows=None if pool_rows is None else len(pool_rows),
        hint=("Fewer bands (nbnd), a smaller k-mesh or cutoff, "
              "memory_mode='memory', or k-point pools on more nodes lower it."),
        memory_check=memory_check, pools=pools if pooled else None)
    if checkpoint_dir is not None:
        from defuqumat.scf.checkpoint import seed_digest

        seeds = seed_digest(
            starting_density=starting_density, starting_becsum=starting_becsum,
            starting_ns=starting_ns, starting_wavefunctions=starting_wavefunctions,
            starting_tau=starting_tau, mixing_fixed_ns=mixing_fixed_ns)
    # ``run_relax(checkpoint_dir=...)`` resumes from its own directory rather
    # than making the caller wire the state back by hand, and an sbatch that is
    # resubmitted after a wall-clock kill wants exactly that: the same command,
    # which continues if there is something to continue from. Explicit
    # ``starting_from`` wins -- an argument the caller passed is not something
    # to second-guess.
    #
    # **Only this run's state is resumed** (``plans/memory-management.md``
    # Phase 3 step 3a). The run fingerprint is compared before anything is
    # loaded, so a file of another run is neither read nor half-used: under
    # ``checkpoint_mismatch = 'fresh'`` the run starts from its seed with a
    # warning, its mixer history and supervisor untouched, and its first write
    # replaces the file; under ``'raise'`` it stops naming the keys.
    #
    # ``resume_over_seed`` (a point of a warm scan, step 3c): the seed is the
    # walk's, so the point's own state, when it has one, wins over it, and the
    # seed comes back below when there is none to resume.
    walk_seed = None
    if (resume_over_seed and starting_from is not None and checkpoint_dir is not None
            and (Path(checkpoint_dir) / SCF_CHECKPOINT).exists()):
        walk_seed, starting_from = starting_from, None
    resumable = (checkpoint_dir is not None and starting_from is None
                 and (Path(checkpoint_dir) / SCF_CHECKPOINT).exists())
    # Why an automatic folder's state is not resumed, for the one warning below;
    # ``None`` while it is.
    not_resumed = None
    meta = None
    if resumable:
        from defuqumat.scf.checkpoint import (
            UnreadableCheckpoint, checkpoint_meta, resume_allowed)

        # **In an automatic folder a state that cannot be read starts the run
        # fresh** (a file truncated by a kill of the filesystem, another
        # ``FORMAT_VERSION``), as the electron count does below. In a named
        # directory it stays an error, which names the file
        # (``checkpoint.UnreadableCheckpoint``).
        try:
            meta = checkpoint_meta(Path(checkpoint_dir) / SCF_CHECKPOINT)
        except UnreadableCheckpoint as failure:
            if not automatic:
                raise
            meta, not_resumed, resumable = None, failure, False
    if resumable:
        # In an automatic folder a file of another run (an old file, or one put
        # there by hand) always starts the run fresh: the folder is the code's,
        # so there is nothing for the caller to rename (review finding 1).
        resumable = resume_allowed(
            Path(checkpoint_dir) / SCF_CHECKPOINT, calculation,
            policy="fresh" if automatic else checkpoint_mismatch,
            require=checkpoint_requires_fingerprint,
            meta=meta, seeds=seeds, loop=_loop_keys(rotate_moments, turn_sites))
        resumed_pair = state_pair = meta.get("pair") if resumable else None
    if resumable and walk_seed is not None and checkpoint_note is not None:
        # **A point of a warm walk resumes its own state only if it was seeded
        # from the state the walk hands it now** (``walk_restart_reason``):
        # asked here, after the run fingerprint has accepted the file, so a
        # file of another run goes through the mismatch policy above. Every
        # pool reads the same file, so every pool decides alike.
        from defuqumat.scf.checkpoint import walk_restart_reason

        why = walk_restart_reason(meta.get("note"), checkpoint_note)
        if why is not None:
            warnings.warn(
                f"the state in {checkpoint_dir} {why}; starting from the seed, "
                "and the first write replaces the file", UserWarning, stacklevel=2)
            resumable = False
            resumed_pair = state_pair = None
    if resumable:
        from defuqumat.scf.checkpoint import load_state

        try:
            starting_from = load_state(
                Path(checkpoint_dir) / SCF_CHECKPOINT,
                system=system, calculation=calculation,
                # A pool loads the rows it will hold, from whichever rows files
                # hold them, so the pool count may change across a restart.
                rows=pool_rows,
            )
            unreadable = None
        except (ValueError, OSError) as failure:
            if not pooled and not automatic:
                raise
            unreadable = failure
        failed = unreadable is not None
        if pooled:
            failed = float(np.asarray(pools.allreduce_sum(
                np.asarray([1.0 if failed else 0.0])))[0]) > 0
        if failed and not automatic:
            # **Every pool refuses together.** A pool whose rows are missing would
            # raise alone and the others would wait in their next collective
            # until the heartbeat aborted them, a hundred seconds later and with
            # nothing in their log saying why.
            raise ValueError(
                f"the checkpoint in {checkpoint_dir} could not be read by every "
                f"k-point pool; this pool (rank {pools.rank}): "
                f"{'read its rows' if unreadable is None else unreadable}")
        if failed:
            # Every pool together, as above, but fresh: the folder is the code's.
            not_resumed = (unreadable if unreadable is not None
                           else "another k-point pool could not read it")
            starting_from = None
            resumable = False
            resumed_pair = state_pair = None
    if resumable and automatic:
        # **A state that fails the electron count starts the run fresh in
        # an automatic directory** (``OPEN.md`` Part XXXII item 10). At a
        # cutoff below the dataset's a mid-run density can miss the count
        # (8.999881 of 9 on tetragonal Co at 12/96 Ry), and the
        # continuation below refuses it by name. A directory the caller
        # named keeps that refusal; in one the code named, a rerun that
        # stopped there would fail where it used to start over. Fresh as
        # on a fingerprint mismatch: no mixer history, no supervisor, and
        # the first write replaces the file. Decided on rank 0's count.
        from defuqumat.scf.continuation import (
            ElectronCountMismatch, check_electron_count)

        try:
            check_electron_count(starting_from, calculation)
            miss = None
        except ElectronCountMismatch as failure:
            miss = failure
        fresh = miss is not None
        if pooled:
            fresh = pools.broadcast_flag(fresh)
        if fresh:
            not_resumed = miss if miss is not None else "rank 0 refused its electron count"
            starting_from = None
            resumable = False
            resumed_pair = state_pair = None
    if walk_seed is not None:
        if resumable:
            # ``ns_distance_from_start`` is measured from the walk's seed, as
            # the run that wrote the state measured it, and not from the
            # resumed matrix (``SpiralScan.ns_distances`` is the walk's branch
            # check; P223 measured the same slip for a named ``starting_ns``).
            if isinstance(walk_seed, ContinuedState):
                seed_ns = walk_seed.ns
            elif getattr(walk_seed, "ns", None) is not None:
                # Only the ``ns`` is read, so the states are not carried.
                seed_ns = continued_state(walk_seed, calculation,
                                          magnetization=magnetization,
                                          wavefunctions=False).ns
            else:
                seed_ns = None
            if seed_ns is not None:
                named_ns_start = seed_ns
            seed_ns = None
            if verbose:
                print(f"  the state in {checkpoint_dir} wins over the seed of the walk")
        else:
            starting_from = walk_seed
        walk_seed = None
    if checkpoint_note is not None:
        # **The note says how the state was started, so a resume keeps the
        # file's** (second read of ``531f2e11``): a capped rerun writing the
        # seed of its own submission turned a converged seed into an
        # unconverged one. ``origin`` is made when the run starts fresh and kept
        # across its resumes, so the point after it can tell whether the state
        # it was seeded from is still this one (``walk_point_options``).
        kept = (meta or {}).get("note") if resumable else None
        if kept and kept.get("origin"):
            checkpoint_note = dict(kept)
        else:
            import uuid

            checkpoint_note = {**checkpoint_note, "origin": uuid.uuid4().hex}
    if not_resumed is not None:
        warnings.warn(
            f"the checkpoint in the automatic directory {checkpoint_dir} "
            f"is not resumed: {not_resumed}. Starting from this run's own start; "
            "the file will be overwritten by this run's first write",
            UserWarning, stacklevel=2)
    if resumable:
        # **A checkpoint of another spiral wavevector is a seed, not a resume**:
        # its site objects belong to another q, and its loop counter, ``ethr``
        # and mixer history to another run. So its system is set to the one it
        # was written at, ``continued_state`` carries it by the transport, and
        # none of the loop state is taken. A file without the key (older, or
        # not a spiral) is a resume as before.
        from defuqumat.scf.checkpoint import written_at_another_q

        recorded_q = written_at_another_q(Path(checkpoint_dir) / SCF_CHECKPOINT, system)
        another_q = recorded_q is not None
        if another_q:
            starting_from = dataclasses.replace(
                starting_from, system=dataclasses.replace(system, spiral_q=recorded_q))
        else:
            resumed_state = starting_from
        # **The checkpoint wins over a seed the caller also passed, rather than
        # raising.** The recovery this feature advertises is "resubmit the same
        # line", and a cluster script's line carries its seed on every
        # submission -- so the mutual-exclusion check below fired on exactly the
        # run that was meant to be rescued. The checkpoint is strictly later
        # state than any seed, so preferring it is also the right answer and not
        # merely the convenient one. Said out loud, because silently ignoring an
        # argument is how a run comes back from a state nobody chose.
        dropped = [name for name, value in (
            ("starting_density", starting_density),
            ("starting_becsum", starting_becsum),
            ("starting_ns", starting_ns),
            ("starting_wavefunctions", starting_wavefunctions),
        ) if value is not None]
        if dropped:
            warnings.warn(
                f"resuming from the checkpoint in {checkpoint_dir} and ignoring "
                f"{', '.join(dropped)}: the checkpoint is later state than a "
                f"seed, and a resubmitted command line carries its seed every "
                f"time. Pass "
                f"{'auto_checkpoint=False' if automatic else 'checkpoint_dir=None'} "
                f"to start from the seed instead",
                RuntimeWarning, stacklevel=2,
            )
            if not another_q:
                named_ns_start = starting_ns
            starting_density = starting_becsum = None
            starting_ns = starting_wavefunctions = None
        if (not another_q and mixing_from is None
                and (Path(checkpoint_dir) / SCF_MIXER).exists()):
            mixing_from = checkpoint_dir
        else:
            # A history named by hand, or none: no pair to check it against.
            resumed_pair = None
        if verbose:
            if another_q:
                print(f"  seeding from the checkpoint in {checkpoint_dir}, written at "
                      f"spiral_q = {recorded_q}: carried to this q, no loop state")
            else:
                print(f"  resuming from {checkpoint_dir} at iteration "
                      f"{getattr(starting_from, 'iterations', '?')}")

    # Bound whether or not there is anything to continue from, because the loop
    # below releases it by name once the span has been read.
    state = None
    if starting_from is None and magnetization != "auto":
        raise ValueError(
            f"magnetization = {magnetization!r} says how a continuation's "
            "magnetization crosses into this run, and there is no continuation "
            "here: pass starting_from= a previous run's result. To set this "
            "run's own starting moments, use starting_magnetization (and "
            "angle1/angle2) on the system"
        )
    if starting_from is not None:
        if any(x is not None for x in (starting_density, starting_becsum,
                                       starting_ns, starting_wavefunctions)):
            raise ValueError(
                "starting_from already carries the density, becsum, ns and the "
                "wavefunctions; giving one of them separately would start the "
                "run from two states at once"
            )
        if magnetization != "auto" and resumed_state is not None:
            # **The resume is where this argument would do the most damage and
            # is the least likely to be noticed.** The recovery the checkpoint
            # advertises is "resubmit the same line", so whatever is on that
            # line arrives again on every wall-clock kill -- and a
            # ``magnetization='seed'`` on it would throw the converged moment
            # away and restart from the atomic superposition each time, on a
            # run whose moment is usually the slow variable.
            raise ValueError(
                f"magnetization = {magnetization!r} together with a resume from "
                f"the checkpoint in {checkpoint_dir}: a resume continues *this* "
                "run, so its magnetization is already this run's and there is "
                "nothing to decide. Drop the argument, or pass "
                "checkpoint_dir=None to treat the state as a seed from another "
                "run instead"
            )
        if magnetization != "auto" and isinstance(starting_from, ContinuedState):
            raise ValueError(
                f"magnetization = {magnetization!r} together with a "
                "ContinuedState, which has already resolved how the "
                "magnetization crosses: pass the SCFResult itself with this "
                "argument, or build the ContinuedState with its own "
                "magnetization= and drop this one"
            )
        state = (
            starting_from if isinstance(starting_from, ContinuedState)
            else continued_state(starting_from, calculation,
                                 magnetization=magnetization,
                                 # A resume carries its own moment, however
                                 # small (``continued_state``'s ``resume``).
                                 resume=resumed_state is not None)
        )
        starting_density = state.density
        starting_becsum = state.becsum or None
        starting_ns = state.ns
        starting_wavefunctions = state.wavefunctions
        # ``tau`` crosses only when the two runs agree about what shape it is.
        # A promotion between spin regimes reshapes the density through
        # :mod:`defuqumat.scf.continuation` and there is no counterpart for the
        # kinetic energy density, so rather than reshape it here the guess is
        # dropped and the Thomas-Fermi one is used -- which costs iterations and
        # cannot be wrong.
        source_tau = getattr(starting_from, "tau", None)
        if starting_tau is None and source_tau is not None:
            # The density's own shape, whole: ``tau`` has ``nspin_mag`` channels
            # and rebuilding the count from ``nspin`` made every promotion into a
            # spin-orbit run drop its converged ``tau`` without a word. What
            # else decides it (the magnetization, a spiral frame) is
            # ``carried_tau``'s, so the rule has one home and a unit test.
            expected = tuple(np.shape(calculation.starting_density()))
            starting_tau = carried_tau(state, source_tau, expected)
        # **...and the shape is only half the question.** The other half is the
        # one ``promote_ns`` had to be taught as well: a continuation that
        # reseeds or zeroes the magnetization must not hand the next run a
        # ``tau`` still carrying the source's. Same shape is exactly the case
        # where it silently could -- an ``nspin = 2`` to ``nspin = 2``
        # ``magnetization='none'`` -- and a potential-only meta-GGA reads
        # ``tau`` straight into ``v_x`` rather than through an energy, so the
        # first Hamiltonian would be split by a magnetization the density does
        # not have. ``'seed'`` drops it for ``promote_ns``'s reason: the
        # Thomas-Fermi guess ``_starting_tau`` builds costs iterations and
        # cannot be wrong, which is what the comment above already says about
        # dropping it. ``carried_tau`` applies the same rule to the source's
        # ``tau``; this branch is a ``starting_tau`` the caller passed.
        elif starting_tau is not None and state.magnetization in ("none", "seed"):
            if state.magnetization == "seed":
                starting_tau = None
            else:
                starting_tau = depolarize_tau(jnp.asarray(starting_tau))
        if verbose:
            print(f"  continuing a previous run: {state.description}")
        # The driven field goes with the density (I65), applied below where the
        # run's ``field`` is set; ``_carried_driven_field`` says when it cannot.
        # A ``ContinuedState`` carries no field, so ``None`` there.
        seed_field = getattr(starting_from, "magnetic_field", None)
        seed_magnetization = state.magnetization
        # **Released here because a *parameter* is a reference too, and it is
        # the one that does not look like an allocation anybody owns.** On a
        # resume ``starting_from`` is rebound above to the whole ``SCFResult``
        # ``load_state`` returns -- wavefunctions, density, ``becsum``,
        # potential, all of them ``jnp.asarray`` and so device-resident -- and
        # ``resumed_state`` below is an *alias* to the same object, taken 300
        # lines away for four scalars. Everything either of them carries has
        # been copied into a local by this point. Without this the checkpoint's
        # wavefunction set is pinned for the whole run beside the live one:
        # 12.10 GB on the 45-atom NiBr2 slab, which is most of what the
        # ``projectors`` dial buys, and it is why every resumed arm of that cell
        # died several iterations before a fresh one. The release at the head of
        # the loop clears ``state`` and ``starting_wavefunctions`` and cannot
        # reach these two, so deleting either one alone frees nothing and reads
        # as a refutation of a real mechanism.
        starting_from = None

    turned_atoms = ()
    if turn_sites is not False and turn_sites is not None:
        from defuqumat.scf.site_turn import refuse_turning_sites

        turned_atoms = refuse_turning_sites(
            calculation, mixing_mode=mixing_mode, scf_solver=scf_solver,
            mixing_space=mixing_space, rotate_moments=rotate_moments, pools=pools,
            atoms=turn_sites, history=site_turn_history)
        site_turn_history = str(site_turn_history).lower()

    started_at = time.time()
    budget_warned = False
    robust = str(mixing_mode).lower() in ROBUST_MODES
    if robust:
        # ``plans/robust-mixing.md``: the inner mixer is Anderson, with the LDOS
        # preconditioner when the cell is smeared and has vacuum, and the
        # supervisor below decides what is kept. Everything after this line sees
        # the inner mode, so the preconditioner and the fit are installed exactly
        # as they would be for it.
        _refuse_robust(calculation, scf_solver=scf_solver,
                       rotate_moments=rotate_moments, mixing_beta_mag=mixing_beta_mag)
        smeared = calculation.system.occupations == "smearing"
        vacuum = vacuum_fraction(np.asarray(calculation.system.structure.positions),
                                 np.asarray(calculation.system.cell.at))
        mixing_mode = "ldos" if smeared and vacuum > ROBUST_VACUUM else "anderson"
        if ROBUST_INNER is not None:
            mixing_mode = ROBUST_INNER
        if verbose:
            print(f"  mixing_mode = 'robust': vacuum fraction {vacuum:.2f}, "
                  f"inner mixer {mixing_mode!r}")
    mixer = get_mixer(mixing_mode, beta=mixing_beta, history=mixing_ndim)
    supervisor = damping = hamiltonian_in = None
    if robust:
        mixer.condition_limit = CONDITION_LIMIT
        smeared = calculation.system.occupations == "smearing"
        variational = (not smeared
                       or smearing_order(calculation.system.smearing) in (0, -99))
        if not variational:
            warnings.warn(
                f"mixing_mode = 'robust' with smearing = "
                f"{calculation.system.smearing!r}: its occupations leave [0, 1], so "
                f"the energy of the output states is not a lower bound and the "
                f"supervisor keeps a step on the residual alone, without its last "
                f"rung. A Gaussian or Fermi-Dirac smearing gives it both",
                RuntimeWarning, stacklevel=2)
        supervisor = Supervisor(
            nelec=float(calculation.nelec),
            smeared=smeared,
            ldos=mixing_mode == "ldos",
            variational=variational,
            beta=(mixer.beta if ROBUST_GROW_BETA and mixing_mode == "anderson"
                  else None),
        )
    # Turned off for the rest of the run the first time a write is refused, so a
    # ``reducebf`` run says so once rather than once per cadence.
    checkpointing = checkpoint_dir is not None
    if checkpointing and checkpoint_every < 1:
        raise ValueError(
            f"checkpoint_every = {checkpoint_every} is not a cadence; it is how "
            "many iterations pass between writes and must be at least 1"
        )
    run_print = None
    if checkpointing:
        from defuqumat.scf.checkpoint import resolve_mismatch, run_fingerprint

        # Validated here too, so a misspelt policy is refused on a run whose
        # directory is still empty rather than on its first resume.
        resolve_mismatch(checkpoint_mismatch)
        # Once per run: what every write of this run stores and what a resume
        # compares (``checkpoint.run_fingerprint``).
        run_print = run_fingerprint(calculation, seeds=seeds,
                                    loop=_loop_keys(rotate_moments, turn_sites))
    if mixing_from is not None:
        # Poured into a mixer built the normal way, which is what supplies the
        # settings ``save_mixer`` deliberately does not store. Same shape as
        # ``load_optimizer`` on the BFGS side.
        from defuqumat.scf.checkpoint import load_mixer

        # **Guarded, because the two halves of a restart are not equally
        # recoverable.** A state that will not load means there is nothing to
        # resume; a *mixer* that will not load costs the Anderson history, which
        # is some iterations of plain mixing and nothing else. Letting the
        # cheap failure raise turns "the resume is slower" into "the resume is
        # dead", which is backwards -- and it is the run after a kill, the one
        # least able to afford it. The write itself is already atomic
        # (``.partial`` then ``replace``), so this covers the cases that are not
        # a torn write: a format change, a truncated filesystem, an unreadable
        # file.
        try:
            # On a resume the history must be the one written with the state
            # (``resumed_pair``); a kill between the two moves of one write
            # leaves the previous history, which is dropped here like an
            # unreadable one.
            load_mixer(mixer, Path(mixing_from) / SCF_MIXER, pair=resumed_pair)
        except Exception as failure:       # noqa: BLE001 -- see above
            warnings.warn(
                f"could not restore the mixer history from {mixing_from} "
                f"({type(failure).__name__}: {failure}); continuing with an "
                f"empty history. The density is unaffected -- this costs the "
                f"iterations the saved history would have saved, and nothing "
                f"else",
                RuntimeWarning, stacklevel=2,
            )
        else:
            if verbose:
                print(f"  mixer history restored from {mixing_from}")
    rho = (
        calculation.starting_density() if starting_density is None
        else jnp.asarray(starting_density)
    )
    _warn_if_the_seed_is_not_symmetric(calculation, rho, starting_density is None)
    # I112: the |M| a rotation with a U is compared against at the end. Only a
    # handed-in state (``starting_density``, ``starting_from``) has one; an
    # atomic start's moment is a guess, and there the run does not warn (the
    # user's decision, 2026-10-20, amending Fable's).
    hubbard_start_moment = None
    if rotate_moments and calculation.is_hubbard and starting_density is not None:
        hubbard_start_moment = float(np.linalg.norm(np.asarray(
            _noncollinear_magnetization(rho, calculation.system.cell.volume))[:3]))
    # ``becsum`` is mixed alongside the density, not derived from it. For an
    # ultrasoft run it could be recomputed from the wavefunctions at any point,
    # but for PAW the one-centre potential is built from it *before* the
    # Hamiltonian exists, so it has to be part of the mixed state -- which is
    # why ``mix_rho.f90`` says it mixes "rho in g-space ... and becsum (for
    # paw)". The starting value is the isolated atoms', matching the starting
    # density.
    becsum_state = (
        calculation.starting_becsum() if starting_becsum is None else starting_becsum
    )
    # ``init_ns`` + ``ns_adj``. Like ``becsum`` it is part of the mixed state
    # rather than a function of the density: the Hubbard potential is built from
    # it before the Hamiltonian exists.
    ns_state = None
    if calculation.is_hubbard:
        if starting_ns is None:
            ns_state = calculation.starting_ns()
        else:
            # Through the precision policy, never a literal dtype (config.py)
            # -- and through the **complex** side of it for a spinor, because a
            # noncollinear ``ns`` is ``(4, nslot, ldmx, ldmx)`` complex and its
            # two off-diagonal spin blocks are where the canting lives. Forcing
            # it real discarded exactly those, silently, on every
            # ``starting_ns=`` and every checkpoint resume of a noncollinear
            # DFT+U run: the shell came back collinear and the run converged.
            precision = system.kpoints.precision
            if not calculation.noncolin:
                starting_ns = _real_collinear_ns(starting_ns)
            spinor = np.iscomplexobj(np.asarray(starting_ns))
            ns_state = (precision.as_complex if spinor else precision.as_real)(
                starting_ns)
            expected = ns_shape(calculation.hubbard, calculation.nspin)
            if ns_state.shape != expected:
                raise ValueError(
                    f"starting_ns has shape {ns_state.shape}, expected {expected} "
                    f"= (nspin, nslot, ldmx, ldmx). There is one slot per "
                    f"*correlated* atom, not per atom, and manifolds of different "
                    f"l are zero-padded to the largest -- build it with "
                    f"defuqumat.hubbard.uniform_ns / spin_averaged_ns, or start "
                    f"from Calculation.starting_ns()"
                )
    elif starting_ns is not None:
        raise ValueError(
            "starting_ns was given but this calculation has no Hubbard U; "
            "add a HUBBARD card rather than having the matrix silently ignored"
        )
    # 1e of plans/spin-orbital-model.md: a handed-in ns is kept on the host, so
    # the result can say how far the run moved from it. The narrowest place:
    # ``starting_from``, a checkpoint resume and a scan point all arrive here as
    # ``starting_ns``.
    ns_start = None
    if ns_state is not None and named_ns_start is not None:
        # **A resume of a run started from a named ``starting_ns`` measures
        # from that matrix**, not from the checkpoint's: the named seed is in
        # the run fingerprint, so this is the same run, and a distance from the
        # resumed ``ns`` read about 2.7e-6 on the AlAs cell where the run had
        # moved 1.187 from its seed (second read of ``fc16a8fe``). In a named
        # directory and in an automatic one alike. The first run warned about
        # an unsymmetric seed already.
        ns_start = np.array(named_ns_start if calculation.noncolin
                            else _real_collinear_ns(named_ns_start))
    elif ns_state is not None and starting_ns is not None:
        ns_start = np.array(ns_state)
        _warn_if_the_ns_seed_is_not_symmetric(calculation, ns_start)

    if mixing_beta_mag is not None:
        # **A separate step length for the magnetization**, VASP's ``AMIX_MAG``,
        # and a deliberate departure from ``pw.x``, which uses one ``alphamix``
        # for every component of ``mix_type``. Kerker cannot reach the magnetic
        # direction -- it divides out a ``1/q^2`` the magnetic kernel does not
        # have -- so a step length is the only thing acting on it. What it buys
        # is smaller than P106 first measured: on the corrected Anderson fit
        # (P107) it takes ``fe-noncolin-pbe-stress.in`` from 15 iterations to 11,
        # where P106's 43 to 20 was mostly the fit.
        if not mixer.accepts_precondition:
            # Refused **at setup** for the same reason a preconditioner is: a
            # run that cannot work should not find out three hours in. The
            # adaptive scheme keeps one step length per component already, so a
            # second global one for a subset of them is not defined rather than
            # merely unsupported.
            raise ValueError(
                f"mixing_beta_mag is not defined for mixing_mode "
                f"{mixing_mode!r}: its step is not one scalar times the "
                "residual -- it already carries a step length per component "
                "(Elk's mixadapt) -- so a separate magnetic one has nothing to "
                "multiply. Use 'anderson' or 'linear', or leave it unset"
            )
        if float(mixing_beta_mag) <= 0.0:
            raise ValueError(
                f"mixing_beta_mag = {mixing_beta_mag} is not a step length; it "
                "is the weight the magnetization's residual is mixed at and "
                "must be positive. Leave it unset for pw.x's rule, which is the "
                "charge's own beta"
            )
        mixer.beta_mag = float(mixing_beta_mag)
    if (system.constrained_magnetization in FEEDBACK_ATOMIC
            and system.fsm_update == "elk"
            and mixing_mode.lower() != "adaptive"):
        # Warned rather than refused: nothing is wrong with the input, but
        # the measurement says the run will not converge. A per-atom field
        # updated every iteration makes the SCF map change under the mixer,
        # and a mixer with a history extrapolates across maps that no longer
        # exist. On the canted iron pair (``PLAN.md`` P108) Anderson runs away
        # at every gain from 0.0025 to 0.04 Ry/mu_B, while Elk's own mixer,
        # which carries no history, holds 90 degrees to 0.001 in 46 to 64
        # iterations -- and is the mixer Elk itself ran the same scheme with.
        warnings.warn(
            f"constrained_magnetization = {system.constrained_magnetization!r} "
            f"with fsm_update = 'elk' under mixing_mode = {mixing_mode!r}: a "
            "per-atom feedback field changes the SCF map every iteration, and a "
            "mixer that extrapolates over a history of old maps was measured to "
            "run away on this scheme at every gain tried. Use mixing_mode = "
            "'adaptive' with mixing_beta = 0.05, which is Elk's mixer and "
            "Elk's beta0 and holds a canted iron pair to 0.001 degrees",
            RuntimeWarning, stacklevel=2,
        )
    if getattr(mixer, "beta_mag", None) is not None:
        # :meth:`Mixer.magnetic_step` finds the magnetization through the
        # density's shape and does nothing without one. This line sat inside the
        # warning's branch above from ``2d4c14b`` on, so ``mixing_beta_mag`` was
        # inert on every run that did not also trigger that warning. A layout
        # below replaces it with its own stored shape.
        mixer.shape = tuple(np.shape(rho))

    # **Where the history keeps the density** (``mixing_space``), installed
    # beside the preconditioner because it too needs the G-vectors. ``'g'`` is
    # ``pw.x``'s ``mix_type`` (:class:`SphereLayout`); its density block is
    # ``(nspin, ngms)`` reals, and ``mixer.shape`` says so, so that a
    # ``beta_mag`` finds the magnetization in the stored vector. Where there is
    # a shell (above dual 4) the layout is handed the augmentation charge, and
    # the shell of each mixed density is rebuilt from the mixed ``becsum``
    # rather than mixed linearly; at dual 4 nothing is installed, so the run is
    # the bare layout's bit for bit.
    space = resolve_mixing_space(mixing_space, mixer)
    fit_in_rho_ddot = resolve_mixing_fit(mixing_fit)
    layout = None
    if space == "g":
        if calculation.spiral and calculation.nspin_mag == 4:
            # The resident layout keeps each real channel on the *resident*
            # smooth sphere and its mirror, and a spiral's transverse pair lives
            # on the laboratory sphere ``|G - q| < G_s``
            # (:meth:`Calculation.lift_density`), so it would drop the shell
            # between the two at every step -- the cut ``OPEN.md`` Part XXI item
            # 1 removed from the density and the potential. The spiral's layout
            # keeps ``m'_+`` on that sphere instead, or on the whole box where
            # the run builds no displaced set (:class:`SpiralSphereLayout`).
            layout = SpiralSphereLayout(
                calculation.basis.dense, calculation.basis.ngms,
                calculation.system.cell, tuple(np.shape(rho)),
                *_spiral_pair_index(calculation))
        else:
            layout = SphereLayout(calculation.basis.dense, calculation.basis.ngms,
                                  calculation.system.cell, tuple(np.shape(rho)))
        if layout.nshell:
            layout.augmentation = _augmentation_of(calculation)
        mixer.layout = layout
        mixer.shape = layout.stored_shape
    restored_space = getattr(mixer, "_history_space", None) or "r"
    # A spiral's layout is tagged with the displaced sphere it was built on
    # (:attr:`SpiralSphereLayout.tag`), so a history written at another ``q``, or
    # by the resident layout, is dropped rather than combined with this run's.
    tag = getattr(layout, "tag", space)

    def described(t):
        if t == "r":
            return "real space"
        if t == "g":
            return "G on the smooth sphere"
        return "G with a spiral's transverse pair on its displaced sphere"

    if restored_space != tag and getattr(mixer, "_residuals", None):
        # A history written in the other layout -- every checkpoint from before
        # the layout existed is real space and carries no tag -- is not a set of
        # vectors this run can combine with its own, so it is dropped here, said
        # beside "mixer history restored", which would otherwise be the last
        # word on it.
        keep = (f"resume with mixing_space = {restored_space!r} to keep it"
                if restored_space in ("r", "g") else
                "only a run at the same spiral_q and cutoffs with mixing_space = "
                "'g' can keep it")
        warnings.warn(
            f"the mixer history restored from {mixing_from} keeps the density in "
            f"{described(restored_space)} and this run mixes it in "
            f"{described(tag)} (mixing_space = {space!r}), so it is dropped. The "
            f"density is unaffected -- this costs the iterations the saved history "
            f"would have saved, and nothing else; {keep}",
            RuntimeWarning, stacklevel=2,
        )
        mixer.reset()
    # Written with the history (``save_mixer`` stores a string), so a resume can
    # tell which layout its vectors are in.
    mixer._history_space = tag

    if mixing_mode.lower() in PRECONDITIONED:
        # A preconditioner's ``beta`` is an operator on the grid, so it cannot
        # be built inside ``get_mixer``, which knows only a number. It is
        # installed here, where the density's shape and the dense G-vectors are
        # both in hand. ``local-TF`` differs from the other two only in reading
        # the density it is handed at each step (``Mixer.step``).
        #
        # ``mixer.beta`` rather than ``mixing_beta``: the latter is ``None``
        # when the caller left it unset, and which number that resolves to is
        # the *mixer's* to decide -- 0.7 for the QE family, 0.05 for Elk's
        # adaptive scheme, where the parameter is an increment rather than a
        # step length.
        density_dependent = mixing_mode.lower() in DENSITY_DEPENDENT
        if layout is not None:
            # On the stored smooth sphere, as ``approx_screening`` and
            # ``approx_screening2`` act on ``of_g(:ngm0)``: Kerker is a
            # multiplication there, and local-TF solves on the smooth grid.
            mixer.precondition = (
                local_tf_preconditioner_g(layout, calculation.basis.smooth,
                                          calculation.system.cell, beta=mixer.beta)
                if density_dependent else
                kerker_preconditioner_g(layout, calculation.system.cell,
                                        beta=mixer.beta, nelec=calculation.nelec)
            )
        else:
            build = (
                local_tf_preconditioner if density_dependent
                else kerker_preconditioner
            )
            # local-TF solves on the smooth grid and leaves the shell at
            # ``beta``, as ``approx_screening2`` and ``high_frequency_mixing`` do.
            mixer.precondition = build(
                calculation.basis.dense, calculation.system.cell, tuple(np.shape(rho)),
                beta=mixer.beta,
                **({"smooth": calculation.basis.smooth} if density_dependent
                   else {"nelec": calculation.nelec}),
            )

    scheme = calculation.system.occupations
    if mixing_mode.lower() in PRECONDITIONED and scheme in ("fixed", "from_input"):
        # ``notes/VACUUM-MIXING-NEXT.md``: a Thomas-Fermi screening length derived from
        # the charge is a property an insulator does not have, and the screened
        # long wavelengths are then slowed rather than helped.
        warnings.warn(
            f"mixing_mode = {mixing_mode!r} screens the residual as a metal would, "
            f"and with occupations = {scheme!r} this run has no states at the Fermi "
            f"level to screen with: on an hBN monolayer it measured 15 to 24 "
            f"iterations against plain anderson's 11, growing with the vacuum. "
            f"'anderson' is the mode for an insulator",
            RuntimeWarning, stacklevel=2,
        )

    if mixing_mode.lower() in LDOS_DEPENDENT:
        # Herbst and Levitt's preconditioner reads the LDOS at the Fermi level,
        # which the loop below builds in the density's own pass and hands it at
        # every iteration (``Calculation.density_and_ldos``). Under tetrahedra
        # the delta is the method's own, ``d wg / d e_F`` (``ldos_weights``);
        # it was refused until I75 for want of a width, which it does not need.
        mixer.precondition = (
            ldos_preconditioner_g(layout, calculation.basis.dense,
                                  calculation.system.cell, beta=mixer.beta)
            if layout is not None else
            ldos_preconditioner(calculation.basis.dense, calculation.system.cell,
                                tuple(np.shape(rho)), beta=mixer.beta)
        )
        if scheme in ("fixed", "from_input"):
            warnings.warn(
                f"mixing_mode = 'ldos' with occupations = {scheme!r}: there are no "
                f"states at the Fermi level, so every step is the plain one, beta R, "
                f"and the run is plain anderson",
                RuntimeWarning, stacklevel=2,
            )

    if fit_in_rho_ddot and isinstance(mixer, AndersonMixer):
        # Beside the preconditioner and for the same reason: it needs the
        # G-vectors, which ``get_mixer`` does not have. Only Anderson fits
        # coefficients, so only it is handed one; ``_mix`` evaluates it.
        mixer.metric = _rho_ddot_metric(calculation, layout)
        if (mixer.metric is not None and mixer._residuals
                and len(mixer._fits) != len(mixer._residuals)):
            # A history restored from a flat-fit checkpoint has no fit vectors,
            # and the first ``mix`` drops it (``AndersonMixer.mix``). Said here,
            # beside "mixer history restored", which would otherwise be the
            # last word on it.
            warnings.warn(
                f"the mixer history restored from {mixing_from} was written with "
                f"the flat fit and cannot be fitted in rho_ddot's inner product, so "
                f"it will be dropped at the first mix. The density is unaffected -- "
                f"this costs the iterations the saved history would have saved, and "
                f"nothing else",
                RuntimeWarning, stacklevel=2,
            )

    previous_energy, history = None, []
    # Route C's diagnostic (``notes/ORIENTATION-NEXT.md``, P122): the torque on a rigid
    # rotation of the input texture, ``integral of B[rho_in] x m_out``. Every
    # iteration has just done the force theorem's calculation with ``rho_in`` as
    # the frozen density, so this is the gradient of the Harris-Foulkes energy in
    # the orientation, one integral and no derivative, and near self-consistency
    # it is the true orientation gradient. **It is what ``dr2`` cannot see**: the
    # orientation is a soft mode of a run with the coupling, and a run can reach
    # ``conv_thr`` with its moments still turning. Without the coupling it is zero
    # at every iteration by rotation invariance, at the eigensolver's noise, and
    # is recorded anyway as that control. On PAW the one-centre field turns the
    # moments too, and its share is added (:func:`_onecenter_torque`). Not on a
    # spiral, whose transverse pair is in the frame that turns with ``q``.
    track_orientation = (
        calculation.noncolin and calculation.nspin_mag == 4
        and not calculation.spiral
    )
    report_orientation = (
        track_orientation and bool(calculation.system.lspinorb)
        and float(calculation.system.soc_scale) != 0.0
    )
    # **On PAW, only when something reads it** (``OPEN.md`` Part XXII item 1,
    # the user's decision of 2026-10-10): Route C's step and its convergence
    # gate, or the printed ``|tau|``, which needs the coupling. The one-centre
    # share is three ``jax.jvp`` an iteration, through the output states where
    # the coupling is on, for a number that otherwise only the history held,
    # so a PAW run that reads nothing records ``None``. The grid integral alone
    # costs one pass over the density and is recorded on every other dataset
    # as before, the uncoupled run's zero being the control named above.
    record_orientation = track_orientation and (
        not calculation.is_paw or rotate_moments
        or (verbose and report_orientation))
    orientation_torque = None
    if record_orientation:
        from defuqumat.scf.spin_torque import exchange_torque
    # ``rotate_moments``: Route C itself, the input density turned after every
    # mix by ``w = -H^-1 G`` (:mod:`defuqumat.scf.orientation`), so that a run
    # with the coupling converges on the orientation of lowest energy instead
    # of wandering along the soft mode. ``torque_conv_thr`` (Ry per radian) then
    # joins ``conv_thr``: the run is converged when both hold.
    stepper = None
    if rotate_moments:
        _refuse_rotating_moments(calculation, calculation.magnetic_field,
                                 report_orientation)
        from defuqumat.forces.torque import rotate_texture
        from defuqumat.scf.orientation import (
            OrientationStepper,
            rotate_ns,
            rotate_spinors,
            rotation_matrix,
        )
        from defuqumat.forces.torque import frozen_generators, project_out

        stepper = OrientationStepper(trust=rotation_trust, start=rotation_start,
                                     flat_curvature=rotation_flat_curvature)
    # ``turn_sites``: one rotation per magnetic atom after every mix (Stage 6d,
    # :mod:`defuqumat.scf.site_turn`). Its torque is computed in its own block
    # below, since the global one is recorded only under ``record_orientation``,
    # which leaves spirals out.
    site_turn = site_stepper = None
    site_active = site_frozen = site_gradient = None
    site_torque_max = None
    site_torques_now = None
    if turned_atoms:
        from defuqumat.scf.site_turn import (
            SiteStepper,
            SiteTurn,
            projected_gradient,
            resolve_site_torque_conv_thr,
        )

        site_turn = SiteTurn(calculation, turned_atoms, site_turn_width)
        site_torque_conv_thr = resolve_site_torque_conv_thr(site_torque_conv_thr,
                                                            conv_thr)
        if calculation.is_paw:
            # The design's setup line: the smallest own weight in each PAW sphere.
            paw_weights = site_turn.warn_on_paw_spheres()
            if verbose and paw_weights:
                print(f"     smallest own weight inside each PAW sphere: "
                      f"{ {a: round(w, 4) for a, w in paw_weights.items()} }")
        site_stepper = SiteStepper(len(turned_atoms), trust=site_turn_trust,
                                   start=site_turn_start)
        if verbose:
            print(f"     turning atoms {list(turned_atoms)} one by one "
                  f"(history {site_turn_history!r}, trust {site_turn_trust} rad, "
                  f"start {site_turn_start:.1e}, width {site_turn_width} bohr, "
                  f"torque threshold {site_torque_conv_thr:.1e} Ry/rad)")
    # The occupations the *next* iteration's per-band thresholds are built from
    # (:func:`band_thresholds`). ``None`` until the first diagonalisation has
    # happened, which is ``btype`` coming out of ``init_run.f90:149`` all ones.
    #
    # **Deviation from ``pw.x``, stated rather than left implicit:** QE never
    # resets ``btype`` between SCFs in one process, so the second ionic step of
    # a relaxation diagonalises its first iteration with the previous geometry's
    # flags. Here every ``run_scf`` starts from ``None``, i.e. full accuracy for
    # every band, and a continuation through ``starting_from`` does not carry
    # ``wg`` either -- the occupations are rebuilt from the first
    # diagonalisation, as ``scf/continuation.py`` says. The deviation is one
    # iteration of extra accuracy on the empty bands of a seeded run, which is
    # the conservative direction, and its size is set by the first threshold:
    # at ``ETHR_INIT`` the empty bands are held to 1e-2 where ``max(5 ethr,
    # 1e-5)`` would be 5e-2, which is loose either way, and at the 1e-6 a
    # relaxation's later steps pass as ``diago_thr_init`` they are held to 1e-6
    # where ``pw.x``, with the previous geometry's ``btype``, holds them to
    # 1e-5, for that one iteration.
    #
    # **A checkpoint resume overwrites this below**, where the rest of the loop
    # state comes back: it re-enters with a converged ``ethr``, where a flat
    # threshold is not one extra iteration of accuracy but a whole Davidson
    # budget spent on bands nothing reads.
    wg = None
    potential_change = None
    converged = False
    wavefunctions = None
    ethr, accuracy = ETHR_INIT, None
    if diago_thr_init is not None:
        # Set before the residual solver's and the resume's assignments below,
        # so that both still win (see the docstring).
        ethr = max(float(diago_thr_init),
                   resolve_ethr_floor(getattr(calculation, "ethr_floor", ETHR_MIN)))
    # The two halves of ``accuracy``, set together with it inside the loop. Named
    # here so a resumed run that never reaches the retry block still has them.
    charge_accuracy = magnetic_accuracy = 0.0
    # External fields (P18). ``field`` is a loop variable rather than a property
    # of the calculation because two of its uses change it as the loop runs:
    # Elk's ``reducebf`` multiplies it down towards zero, and its fixed-spin-
    # moment scheme drives it from the moment's error. Both leave the
    # *calculation* untouched, so the same object can be reused afterwards.
    field = calculation.magnetic_field
    field_scale = 1.0
    # **A fixed-spin-moment field continues from the state the run starts
    # from**, on the checkpoint resume and on an explicit ``starting_from``
    # alike (I65): under a feedback scheme ``calculation.magnetic_field`` is the
    # *input's* field, not the one the starting density was mixed beside, and
    # taking it restarted the controller from there -- the same target by a
    # different route, more iterations, 2.2e-6 Ry off at ``conv_thr = 1e-8`` on
    # ``fe-fsm.in``, and no word said. Where the seed's field cannot be taken
    # the run says so and keeps its own.
    field, not_carried = _carried_driven_field(
        field, seed_field, seed_magnetization, resumed_state is not None)
    if not_carried is not None:
        warnings.warn(
            f"{not_carried}, so the driven field is not carried over: the "
            "fixed-spin-moment controller restarts from the input's field "
            f"({field.constraint!r}) beside a density converged under another",
            stacklevel=2)
    seed_field = None
    # **Where the store lives between the points that read it** (QE's
    # ``io_level``). ``device`` is this package's own history and is what a CPU
    # wants, since there the host *is* the device and parking is a memcpy of the
    # whole set for nothing; ``host`` is ``c_bands.f90``'s buffer and is the
    # accelerator default. See :mod:`defuqumat.batching` for what it wins and --
    # more to the point -- what it does not.
    #
    # ``stream`` -- the memory mode's default on an accelerator -- keeps the
    # store in host memory for the whole run and moves one k-chunk at a time
    # through every pass that reads it (:mod:`defuqumat.scf.streaming`), and only
    # where the chunk is smaller than the mesh: with every k-point in flight it
    # saves nothing and costs 1.9x on a fast card (``resolve_scf_wfc_store``).
    wfc_store = resolve_scf_wfc_store(wfc_store, calculation.memory_mode,
                                      calculation.k_batch, calculation.system.kpoints.nk)
    if pooled:
        _refuse_under_pools(
            pools, calculation, checkpointing=checkpointing,
            residual_solver=(
                dict(scf_solver_options or {}).get("jvp", "finite-difference")
                if get_scf_solver(scf_solver) is not None else None),
            rotate_moments=rotate_moments, field=field,
            warmup=dict(scf_solver_options or {}).get("warmup", 0),
            warmup_mixing=dict(scf_solver_options or {}).get("warmup_mixing", "kerker"),
        )
        # A pool keeps its own rows in host memory and walks them: the
        # streamed passes are the ones that take ``rows``.
        wfc_store = "stream"
        # A seed held under another pool layout (a source run whose k costs, and
        # so whose longest-first shares, differ from this one's) is moved into
        # this run's layout here, once and collectively, and not inside
        # ``starting_wavefunctions``: that is called once per k-chunk, and the
        # pools hold unequal numbers of chunks.
        if (isinstance(starting_wavefunctions, PoolStore)
                and starting_wavefunctions.nk == calculation.system.kpoints.nk):
            starting_wavefunctions = pools.redistribute(starting_wavefunctions,
                                                        pool_layout)
    streaming = wfc_store == "stream"
    if verbose:
        # **What is in force, said once.** All three of these are resolved from
        # the platform and then from an environment variable, and all three
        # warn-and-ignore a value they do not recognise -- so a typo in
        # ``DEFUQUMAT_WFC_STORE`` is indistinguishable in a log from a working
        # pin, which is exactly the thing a cluster job's provenance block
        # needs to record. ``None`` prints as ``all`` to match
        # :meth:`defuqumat.sizing.SizeEstimate.report`, so the estimate and the
        # run never disagree about the same setting. ``david`` is not here: it
        # is an explicit argument with no environment leg, so it cannot be
        # silently dropped.
        def _dial(value):
            return "all" if value is None else value

        print(f"  memory_mode = {calculation.memory_mode}  "
              f"k_batch = {_dial(calculation.k_batch)}  "
              f"band_batch = {_dial(resolve_band_batch())}  "
              f"wfc_store = {wfc_store}  "
              f"projectors = {calculation.projector_storage}")

    # A residual solver runs *before* the loop and hands it a density that is
    # already self-consistent, so the loop's first iteration is what turns that
    # density into an ``SCFResult`` -- every energy term, the magnetization, the
    # stress. Nothing about the result has a second implementation, and the one
    # iteration it costs is counted in ``solver.steps`` like any other.
    if calculation.source_free:
        warnings.warn(
            "nosource projects the longitudinal part out of the "
            "exchange-correlation magnetic field, which changes the potential "
            "and leaves the energy expression alone: the total energy this run "
            "reports is therefore not the value of anything the SCF minimised, "
            "it is not comparable with a total energy from a run without it, "
            "and forces, stress and response are refused for it. What it is "
            "for is the magnetic texture and the exchange-correlation torque, "
            "which is identically zero without it",
            RuntimeWarning,
            stacklevel=2,
        )
    if calculation.functional.is_meta:
        warnings.warn(
            f"{calculation.functional.name} is a potential and not the "
            "derivative of an energy: the total energy this run reports is the "
            "band term plus the electrostatics plus *correlation only*, and is "
            "not the value of any functional the SCF minimised. It is not "
            "comparable with a total energy from any other functional, and "
            "forces, stress and response are refused for it. The eigenvalues, "
            "the band gap and the density are what this functional is for",
            RuntimeWarning,
            stacklevel=2,
        )
    solver_result = None
    solved_tau = None
    if (get_scf_solver(scf_solver) is not None and calculation.is_hubbard
            and calculation.hubbard.starting_ns
            and starting_density is None and starting_ns is None):
        # The loop's ``ns_adj`` gate below, met by the hand-over iteration: a
        # residual solver leaves ``starting_density`` and ``starting_ns`` as
        # they were, so its first loop iteration is iteration 1 of a fresh run.
        # The requested eigenvalues were then imposed on the *converged* ``ns``
        # and the run reported convergence with it: on ni-u-unstable.in with
        # starting_ns_eigenvalue(5,2,1) = 0.5 the total moved by -2.76e-2 Ry and
        # ``SCFResult.ns`` was not the states' occupation matrix
        # (audit 2026-11-20c #3). ``pw.x`` has no residual solver to compare with.
        raise NotImplementedError(
            "starting_ns_eigenvalue with a residual SCF solver "
            f"(scf_solver={scf_solver!r}) is not implemented: pw.x applies it "
            "once, to the occupation matrix of the first iteration of the "
            "mixing loop (ns_adj in electrons_scf), and a residual solver has "
            "no such iteration, so the request would be ignored during the "
            "solve and imposed on the converged matrix afterwards. Use "
            "scf_solver='mixing', or converge a mixing run with it and pass "
            "that result to the residual solver as starting_from=, or give the "
            "occupation matrix you want as starting_ns="
        )
    if get_scf_solver(scf_solver) is not None:
        (
            rho, becsum_state, ns_state, solved_tau, wavefunctions, solver_result
        ) = _solve_residual(
            calculation, system, nbnd, rho, becsum_state, ns_state, conv_thr,
            scf_solver, dict(scf_solver_options or {}), mixing_beta, verbose,
            starting_tau, fit_in_rho_ddot=fit_in_rho_ddot,
            pools=pools if pooled else None, pool_rows=pool_rows,
            pool_layout=pool_layout, field=field, startingwfc=startingwfc,
        )
        if solver_result.field is not None:
            # The driven field Newton solved for beside the density (I73). The
            # loop carries on from it; handed the input's field instead, it
            # would drive the field again from where it started.
            field = solver_result.field
            _warn_unconverged_hand_over(solver_result, conv_thr)
        # The density is converged, so the eigenvalues must be too: the loose
        # start of the ``ethr`` schedule would otherwise throw the hand-off away
        # on the very first diagonalisation.
        ethr = max(0.1 * solver_result.accuracy / max(1.0, calculation.nelec),
                   resolve_ethr_floor(getattr(calculation, "ethr_floor", ETHR_MIN)))

    # ``potinit.f90``'s Thomas-Fermi guess. The first iteration has no states to
    # build ``tau`` from and the meta-GGA potential cannot be evaluated without
    # one. From the second iteration on ``tau`` comes from the states and is
    # **mixed with the density**, as ``mix_type``'s ``kin_g`` is in ``pw.x``
    # (:func:`_mix`, ``scf_mod.f90:320-326``), so the guess is the input
    # ``tau`` of the first mix, and the potential at iteration ``i`` sees the
    # mixed ``tau`` beside the mixed density. Until 2026-09-20 the output
    # ``tau`` replaced the input instead, on a reading of ``mix_rho.f90`` alone.
    tau_state = None
    if calculation.functional.is_meta:
        # In order of how much is known about ``tau``: a residual solver has
        # already found the joint fixed point in ``(rho, tau)``, so its answer
        # wins; then a converged ``tau`` handed in by the caller (another run at
        # a nearby geometry, ``starting_from``); then ``potinit.f90``'s
        # Thomas-Fermi guess, which costs iterations and cannot be wrong.
        if solver_result is not None and solved_tau is not None:
            tau_state = solved_tau
        elif starting_tau is not None:
            tau_state = jnp.asarray(starting_tau)
        else:
            tau_state = _starting_tau(rho, calculation)

    # **QE carries three numbers across a restart, not one.** ``iter``, ``dr2``
    # and ``ethr`` (``save_in_electrons.f90``), because ``next_ethr`` is indexed
    # on the iteration *number*: it resets to ``ETHR_INIT`` at iteration 2 and
    # only ever decreases. A resume that re-enters the loop at 1 with a fresh
    # threshold therefore converges on a different schedule than the one it
    # left -- measured at 5 + 8 = 13 iterations against 17 uninterrupted on
    # silicon, which looks like a saving and is a different calculation.
    resumed_at = 0
    if resumed_state is not None:
        resumed_at = int(getattr(resumed_state, "iterations", 0) or 0)
        resumed_accuracy = getattr(resumed_state, "accuracy", None)
        resumed_ethr = getattr(resumed_state, "ethr", None)
        if resumed_accuracy is not None:
            accuracy = float(resumed_accuracy)
        if resumed_ethr is not None:
            ethr = float(resumed_ethr)
        # **``reducebf`` is loop state too, and it was the one that got away.**
        # The scale was written into the checkpoint and then reset to 1.0 here,
        # so a run whose field had faded to 1e-6 over forty iterations came back
        # at *full* field and converged to a different state without a word --
        # the same silent loss ``checkpoint._refusal`` exists to prevent, one
        # level up. ``field_scale`` multiplies the external field only;
        # constraints are not reduced, so this is exactly Elk's ``reducebf``
        # picked up where it was left.
        resumed_scale = getattr(resumed_state, "field_scale", None)
        if resumed_scale is not None:
            field_scale = float(resumed_scale)
        # The fixed-spin-moment controller's field is loop state too, and is
        # taken where ``field`` is set, above, for this route and for an
        # explicit ``starting_from`` alike (``_carried_driven_field``).
        # **The occupations are loop state as well, and leaving them out cost a
        # whole Davidson budget.** ``band_thresholds`` reads ``wg = None`` as
        # "the first iteration of a fresh run, which has no occupations yet"
        # and holds *every* band to ``ethr``; that is right for a fresh run,
        # whose ``ethr`` is ``ETHR_INIT``, and wrong for a resume, whose
        # ``ethr`` comes back from the checkpoint converged. The first
        # iteration back then held thirty-six empty bands to a threshold a
        # steady-state iteration holds them to ``max(5 ethr, 1e-5)`` at, and
        # they did not get there: measured on two-atom silicon at
        # ``conv_thr = 1e-12``, 1.0 Davidson steps uninterrupted against 5.5
        # resumed at ``nbnd = 40``, and on a 45-atom NiBr2 slab at
        # ``nbnd = 403`` the resumed iteration reported ``avg # of iterations =
        # 100.0``, which is ``MAX_ITERATIONS`` exactly, on every k-point
        # (``OPEN.md`` Part VIII item 3). With no empty bands the effect is
        # absent, which is why the restart test at ``nbnd = 4`` could not see
        # it.
        resumed_occupations = getattr(resumed_state, "occupations", None)
        if resumed_occupations is not None:
            wg = resumed_occupations
        if verbose:
            faded = ("" if field_scale == 1.0
                     else f", field_scale = {field_scale:.3e}")
            restored = ("" if resumed_occupations is not None
                        else ", and no occupations, so every band starts at "
                             "full accuracy")
            print(f"  continuing the loop at iteration {resumed_at + 1} with "
                  f"ethr = {ethr:.2e}, accuracy = {accuracy:.2e}{faded}"
                  f"{restored}")
        # The alias the comment at ``starting_from = None`` describes. Both
        # names have to go or neither does: this one exists only to carry four
        # scalars across the setup, and all four are plain Python floats and
        # ints by now.
        resumed_state = None

    if robust and mixing_from is not None:
        # After the mixer history, and after ``resumed_at``, which the
        # supervisor file's stamp is checked against.
        damping, hamiltonian_in = _restore_supervisor(
            supervisor, mixer, mixing_from, resumed_at, calculation, layout, rho,
            verbose, pair=state_pair)

    stopped_early = False
    # **A SIGTERM writes the state and stops the run while a checkpoint is
    # active** (step 3c of ``plans/memory-management.md``). Slurm sends it some
    # seconds before SIGKILL at a time limit, and this workstation's capped
    # scope stops a run with it, so a run with a directory loses at most the
    # iteration in progress. On one process the flag is this run's own object;
    # under pools JAX's preemption service owns the signal and ``poll_stop``
    # is the collective answer, so nothing is installed over it.
    signal_stop = _SignalStop()
    # Never read: it lives as long as this frame, and its end hands a noted
    # signal on when the run leaves by an exception (``_SignalStop.guard``).
    signal_guard = (signal_stop.guard()
                    if checkpointing and not pooled and signal_stop.install() else None)
    stopped_by_signal = False
    berry_dipoles = None
    if calculation.berry_field is not None:
        if pooled:
            raise NotImplementedError(
                "lelfield with k-point pools is not implemented: the Berry operator "
                "couples every k-point to its neighbours on the string, which a "
                "pool's rows do not hold; a streamed store on one process runs it")
        # ``calc_pol``'s branch state belongs to one run, as QE's does to one
        # process: a fresh run starts on the principal branch with no jump.
        calculation.berry_field.previous = None
        calculation.berry_field.accumulated = 0.0
    for iteration in range(resumed_at + 1, resumed_at + max_iterations + 1):
        # **At least one iteration always runs.** The loop's arrays -- the
        # eigenvalues, the weights, the wavefunctions -- do not exist before the
        # first body, so a deadline honoured at the top of the first pass has
        # nothing to return and nothing to checkpoint. QE can stop there because
        # ``init_run`` has already allocated; here one iteration is the price of
        # having a state to write, and a run with no time for one has no time
        # for a restart either.
        late = (iteration > resumed_at + 1 and max_seconds is not None
                and time.time() - started_at > max_seconds)
        # A SIGTERM noted during the last iteration body: its state is the one
        # written below. Read at the top of the next iteration, which is the
        # end of the last one, and never before a body has run.
        signalled = signal_stop.fired and iteration > resumed_at + 1
        late = late or signalled
        if pooled:
            # **A SIGTERM stops the pools together** (:func:`poll_stop`). The
            # poll is made at every iteration top, the first included, because
            # the preemption protocol's step id must pass through every integer;
            # its answer is latched, so a notice that arrives during the first
            # iteration is acted on at the second, which is the first that has a
            # state to write. Each rank's clock is its own and rank 0 owns both
            # decisions, so the flag is broadcast whether or not a deadline was
            # set.
            # ``poll_stop`` answers alike on every pool by its protocol, and
            # the stop is rank 0's flag broadcast, so every pool leaves the loop
            # at the same iteration, writes, and raises the same exception.
            signalled = poll_stop() and iteration > resumed_at + 1
            late = pools.broadcast_flag(late or signalled)
        if late:
            # ``check_stop_now`` in ``electrons.f90``: the loop stops itself
            # before the scheduler does, so the checkpoint below is written
            # rather than the process killed between two of them. A wall clock
            # needs no handler; a SIGTERM is caught only while a checkpoint is
            # active (``signal_stop`` above), and the caller's handler is put
            # back when the run ends (``_SignalStop``).
            stopped_early = True
            stopped_by_signal = signalled
            if verbose:
                reason = (("a SIGTERM reached the k-point pools" if pooled
                           else "a SIGTERM") if signalled
                          else f"max_seconds ({max_seconds:g} s) reached")
                print(f"  stopping at iteration {iteration}: {reason}")
            break
        # The **absolute** iteration number: ``next_ethr``'s two special cases
        # are "the first iteration keeps the incoming threshold" and "the second
        # resets it to ETHR_INIT", and both are properties of the calculation
        # rather than of this process. Passing the relative number re-fires the
        # reset on the second iteration after every resume, which throws away
        # the threshold the checkpoint was carrying it for.
        ethr = next_ethr(ethr, accuracy, calculation.nelec, iteration,
                         floor=getattr(calculation, "ethr_floor", ETHR_MIN))
        # ``band_precision = 'mixed'``: the band side goes to double at the first
        # iteration whose threshold single cannot deliver -- the schedule's
        # ``0.1 accuracy / nelec`` under single's ``ethr`` floor -- or once the
        # error is within ten times the ``conv_thr`` asked for, in this loop, so
        # the mixer's history and the schedule carry across and the state
        # converged to is a double one. **Up to there a single iteration is a
        # double one**: on 64-atom silicon the first three agree with double's
        # in every printed digit of the error estimate and take the same
        # Davidson steps. Past it a single Davidson stops at the floor, one step
        # where double takes three, and the run converges to the fixed point of
        # an inexact map; switched later, the double phase pays for that (at
        # the energy floor ``eps |E|``: 5 single iterations and 14 double, 0.60x
        # on the card; at single's ``conv_thr`` floor of 1e-7: 9 and 9, 0.87x).
        # The store is cast where it lives.
        if (switch_to is not None and iteration > 1
                and (0.1 * accuracy / max(1.0, calculation.nelec) < calculation.ethr_floor
                     or accuracy < 10.0 * conv_thr)):
            calculation = calculation.at_band_precision(switch_to)
            ethr = max(min(ethr, 0.1 * accuracy / max(1.0, calculation.nelec)),
                       resolve_ethr_floor(calculation.ethr_floor))
            if wavefunctions is not None:
                wavefunctions = (np.asarray(wavefunctions, dtype=switch_to.complex)
                                 if isinstance(wavefunctions, np.ndarray)
                                 else jnp.asarray(wavefunctions, dtype=switch_to.complex))
            switch_to = None
            if verbose:
                print(f"  iteration {iteration:3d}   band side to {calculation.band_precision.name} "
                      f"precision at ethr = {ethr:.2e}")

        potential = calculation.potential(rho, field_scale, field, tau=tau_state)
        # Only the PAW spheres take ``c``: without them ``onecenter`` returns
        # before reading it, and the read would wait for the whole potential
        # before the Hamiltonian is dispatched (audit 2026-11-20 #24).
        epaw, ddd_paw = calculation.onecenter(
            becsum_state,
            _meta_c(potential, calculation.functional.is_meta and calculation.is_paw))
        hubbard_terms = v_ns = None
        eth = 0.0
        if calculation.is_hubbard:
            eth, v_ns, hubbard_terms = calculation.hubbard_terms(ns_state)
        # What the unconverged total's correction pairs (the note where the
        # energy terms are assembled): the occupation matrix ``eth`` and ``v_ns``
        # were built from, held here because iteration 1's ``ns_adj`` replaces
        # ``ns_state`` before the total is formed; and whether the Hamiltonian
        # is the input's own, which it is not on the robust mode's bottom rung.
        ns_in = ns_state if calculation.is_hubbard else None
        hamiltonian_is_inputs = hamiltonian_in is None
        if hamiltonian_in is not None:
            # The robust mode's bottom rung mixes the Hamiltonian itself, so the
            # one this iteration diagonalises is the mixed one, whatever the
            # density bookkeeping says; ``rho`` is the last output, which makes
            # ``accuracy`` the change in the output between two iterations.
            v_mixed, ddd_mixed, v_ns_mixed = hamiltonian_in
            potential = eqx.tree_at(lambda p: p.v_scf, potential, v_mixed)
            if ddd_mixed is not None:
                ddd_paw = ddd_mixed
            if v_ns_mixed is not None:
                v_ns = v_ns_mixed
                blocks = block_potential(v_ns, calculation._hubbard_blocks)
                hubbard_terms = tuple(
                    HubbardTerm(wfcU=calculation.band_wfcU(), vns=blocks[spin])
                    for spin in range(1 if calculation.noncolin else ns_state.shape[0]))
            # The energy-only acceptance needs the merit to be resolved: ``ethr``
            # a hundredth of the residual per electron, as fable's review set.
            ethr = max(min(ethr, 0.01 * accuracy / max(1.0, calculation.nelec)),
                       resolve_ethr_floor(getattr(calculation, "ethr_floor", ETHR_MIN)))
        hamiltonians = calculation.hamiltonian(potential.v_scf, ddd_paw, hubbard_terms)

        # QE's threshold for judging the *first* diagonalisation after the fact:
        # if the density turns out to be better than the eigenvalues, the loose
        # starting ethr was a false economy and the iteration is redone.
        floor = ethr * max(1.0, calculation.nelec)
        if wavefunctions is None:
            if streaming:
                wavefunctions = stream_start(
                    calculation, hamiltonians, nbnd, span=starting_wavefunctions,
                    rows=pool_rows if pooled else None, startingwfc=startingwfc)
            else:
                wavefunctions = calculation.starting_wavefunctions(
                    hamiltonians, nbnd, span=starting_wavefunctions,
                    startingwfc=startingwfc,
                )
            # ``wavefunctions`` is ``None`` exactly once -- it is set just above
            # the loop and rebound by every diagonalisation -- so the span is
            # provably never read again. A promotion between spin regimes
            # allocates it fresh (``promote_wavefunctions`` concatenates
            # ``([up, 0], [0, down])``), at the size of this run's *own*
            # wavefunctions, and without this it would sit under every Davidson
            # call for the rest of the run. **Both branches**: the streamed one
            # released nothing until 2026-09-28, so a streamed resume kept the
            # whole source set alive beside the store it had just streamed.
            state = starting_wavefunctions = None

        davidson_steps, davidson_unconverged = 0.0, 0
        robust_stop = False
        threshold_shape = (len(hamiltonians), hamiltonians[0].nk, nbnd)
        if wg is not None and np.size(wg) != int(np.prod(threshold_shape)):
            # **A resume is allowed to change ``nbnd`` and the checkpoint's
            # occupations are then about a different set of bands.** Nothing
            # upstream stops it: the fingerprint compares the loaded state
            # against itself, and the grid check is on the *density*, so a
            # resubmitted command with a larger ``nbnd`` reaches here. Dropping
            # them is the behaviour every resume had before they were carried at
            # all -- one iteration of full accuracy on the empty bands -- and it
            # is said out loud rather than left as the silent half of a feature
            # whose whole point is the loud half.
            warnings.warn(
                f"the checkpoint's occupations are {np.shape(wg)} and this run "
                f"diagonalises {threshold_shape}, so nbnd has changed since it "
                f"was written: the first iteration back holds every band to "
                f"ethr, which costs Davidson steps on the empty ones and is "
                f"the conservative direction",
                RuntimeWarning, stacklevel=2,
            )
            wg = None
        for attempt in range(2):
            # Rebuilt inside the attempt loop, because ``ethr`` can be
            # re-tightened below and ``empty_ethr`` is a function of it. This is
            # ``electrons.f90:890-908``'s ``CYCLE scf_step``, whose second
            # ``c_bands`` runs with the ``btype`` ``sum_band`` has just set.
            #
            # **The reshape is for the resumed ``wg`` and not for this loop's
            # own**, which is built at ``threshold_shape`` already. A converged
            # result saved by hand as a checkpoint comes back through
            # ``load_state`` with its channel axis *squeezed*, which is
            # ``SCFResult``'s convention at one channel and at ``nspin = 4``,
            # and ``band_thresholds`` takes its target from ``np.shape(wg)``
            # whenever ``wg`` is given.
            #
            # **Where that bites is narrower than it looks, and it was
            # measured rather than argued.** On the main branch a rank-2
            # ``(nk, nbnd)`` broadcasts against ``weights[None, :, None]`` into
            # ``(1, nk, nbnd)``, which is the right shape by construction, so
            # nothing goes wrong there. The ``diago_full_acc`` branch returns
            # ``full`` before any broadcast happens and hands back
            # ``(nk, nbnd)``, one axis short of what ``diagonalize`` slices per
            # channel. So this is a one-branch fix rather than the general
            # guard it reads as, and it is kept for the branch it is for.
            thresholds = band_thresholds(
                ethr,
                None if wg is None else jnp.reshape(wg, threshold_shape),
                calculation.system.kpoints.weights,
                shape=threshold_shape,
                diago_full_acc=diago_full_acc,
            )
            # Back from the buffer, QE's ``get_buffer``. Unconditional rather
            # than under the dial: a resume, or a caller that handed its own
            # span in, can reach here with a store the dial did not park.
            if streaming:
                # The store stays where it is and the solve walks it, chunk by
                # chunk, writing each chunk's states back in place. A store that
                # arrived on the device -- a resume, a caller's span -- is
                # brought across once here and stays.
                wavefunctions = park_wavefunctions(wavefunctions, "stream")
                berry = calculation.berry_field
                if berry is not None and berry.active:
                    # ``c_bands_efield`` on the store: the whole operator is built
                    # on the host before each walk, from the states the walk is
                    # about to overwrite, and each chunk is handed its rows.
                    steps = 0
                    for _cycle in range(berry.nberrycyc):
                        terms = tuple(berry.host_term(wavefunctions, spin)
                                      for spin in range(len(hamiltonians)))
                        eigenvalues, cycle_steps, unsettled = stream_diagonalize(
                            calculation, hamiltonians, nbnd, wavefunctions, thresholds,
                            per_chunk=lambda spin, h, rows: eqx.tree_at(
                                lambda h: h.berry, h, berry.chunk_term(terms[spin], rows),
                                is_leaf=lambda x: x is None))
                        steps = steps + cycle_steps
                else:
                    eigenvalues, steps, unsettled = stream_diagonalize(
                        calculation, hamiltonians, nbnd, wavefunctions, thresholds)
                if pooled:
                    # The occupations read every k-point (a Fermi level, the
                    # tetrahedra), so every pool evaluates them on the whole
                    # set; the step counts come along for the printed average,
                    # all three in one all-gather.
                    nk_all = calculation.system.kpoints.nk
                    eigenvalues, steps, unsettled = pools.gather_k(
                        (eigenvalues, steps, unsettled), nk_all, layout=pool_layout)
                eigenvalues = jnp.asarray(eigenvalues)
            elif calculation.berry_field is not None and calculation.berry_field.active:
                # ``c_bands_efield``: ``nberrycyc`` times, the Berry operator is
                # rebuilt from the current states and frozen for one
                # diagonalisation. From the first iteration, as in QE.
                wavefunctions = fetch_wavefunctions(wavefunctions)
                steps = 0.0
                for _cycle in range(calculation.berry_field.nberrycyc):
                    # One operator per channel, each from its own states
                    # (``h_epsi_her_set``'s ``is`` at ``nspin = 2``).
                    fielded = tuple(
                        eqx.tree_at(lambda h: h.berry, h,
                                    calculation.berry_field.term(wavefunctions, spin,
                                                                 calculation),
                                    is_leaf=lambda x: x is None)
                        for spin, h in enumerate(hamiltonians))
                    eigenvalues, wavefunctions, cycle_steps, unsettled = (
                        calculation.diagonalize(fielded, nbnd, wavefunctions,
                                                thresholds, return_steps=True))
                    steps = steps + cycle_steps
            else:
                wavefunctions = fetch_wavefunctions(wavefunctions)
                eigenvalues, wavefunctions, steps, unsettled = calculation.diagonalize(
                    hamiltonians, nbnd, wavefunctions, thresholds, return_steps=True
                )
            wg, levels = calculation.occupations(eigenvalues)
            wants_ldos = getattr(getattr(mixer, "precondition", None),
                                 "needs_ldos", False)
            ldos_weights = (calculation.ldos_weights(eigenvalues, levels)
                            if wants_ldos else None)
            if streaming:
                # One walk of the store for every sum over k the iteration
                # needs, each finished once; ``ns`` is picked up below where
                # the whole-set path computes it.
                streamed = stream_densities(
                    calculation, wavefunctions, wg,
                    kinetic=tau_state is not None,
                    hubbard=calculation.is_hubbard,
                    reduce=pools.allreduce_sum if pooled else None,
                    ldos_weights=ldos_weights,
                )
                becsum_out, rho_out, streamed_tau, streamed_ns = streamed[:4]
                if ldos_weights is not None:
                    ldos = streamed[4]
                if tau_state is not None:
                    tau_out = streamed_tau
            else:
                if ldos_weights is None:
                    becsum_out = calculation.becsum(wavefunctions, wg)
                    rho_out = calculation.density(wavefunctions, wg, becsum_out)
                else:
                    becsum_out, rho_out, ldos = calculation.density_and_ldos(
                        wavefunctions, wg, ldos_weights)
                if tau_state is not None:
                    tau_out = calculation.kinetic_energy_density(wavefunctions, wg)
            if wants_ldos:
                # Every iteration, from this iteration's states, before the mix
                # that uses it; zero where there are no states at ``e_F``, which
                # makes the step the plain one.
                mixer.precondition.update_ldos(
                    ldos if ldos_weights is not None
                    else jnp.zeros(int(np.prod(calculation.basis.dense.grid))))
            # The Hubbard occupation matrix reads the store too, so it is built
            # here, before the park, and not after it: with wfc_store='host'
            # the read below took the parked store back to the card, inside
            # the window the park exists to free (audit 2026-11-15,
            # ``opt-jit-host`` N1). The tau residual is dispatched here as well,
            # so the batched read below takes it (``opt-jit-host`` F1).
            measured_ns = (calculation.occupation_matrix(wavefunctions, wg)
                           if calculation.is_hubbard and not streaming else None)
            tau_residual = (_tau_accuracy(tau_out - tau_state, calculation.basis.dense,
                                          calculation.system.cell)
                            if tau_state is not None else None)
            # **The last read of the store in this iteration**, so back to the
            # buffer it goes. Everything between here and the fetch above --
            # the energy terms, ``v_of_rho`` on the dense grid, the mixer's
            # history, the PAW one-centre terms, the checkpoint write -- runs
            # with the wavefunctions off the accelerator. A second attempt
            # fetches them again, which is the same one transfer ``c_bands``
            # pays when ``electrons.f90`` cycles the step.
            wavefunctions = park_wavefunctions(wavefunctions, wfc_store)
            # On the dense grid, which is the grid the residual lives on. QE
            # sums rho_ddot over the *smooth* set instead (and says so, in a
            # comment noting the change from ngm to ngms); the difference is the
            # residual's high-G tail, which can only make dr2 larger, so this is
            # the conservative direction. Using the smooth GVectors here would
            # be a silent error whenever they differ: their fft_index addresses
            # a smaller box than the array being gathered from.
            # One call, three numbers, **one** transform of the residual. The
            # total is the fused ``charge + magnetic`` and not a Python sum of
            # the two halves: those differ by one ulp -- 2.2e-16 relative,
            # measured -- and ``accuracy`` is not only reported, the ``ethr``
            # schedule is computed from it, so one ulp there moves the
            # eigensolver's threshold and with it the last digits of every
            # eigenvalue. A diagnostic must not change the run it is diagnosing,
            # and it must not pay for a second FFT of the residual either.
            accuracy_terms = _accuracy_split(
                rho_out - rho, calculation.basis.dense, calculation.system.cell
            )
            # Which density each energy term is evaluated at is QE's
            # convention, and it is not uniform (``electrons.f90``, and the
            # comment there justifying ``descf``):
            #
            #   * ``eband``  -- the eigenvalues, hence the potential of the
            #     *input* density, the one the Hamiltonian was built from;
            #   * ``deband`` -- ``delta_e()``, which runs *before* ``v_of_rho``
            #     is called again, so it pairs the **output** density with the
            #     **input** potential;
            #   * ``ehart``/``etxc`` -- ``v_of_rho`` on the density that will be
            #     used next, which at convergence is the unmixed **output** one.
            #
            # ``descf`` is QE's first-order correction for that mismatch, and it
            # is identically zero at convergence, which is the only iteration
            # whose terms are compared with ``pw.x``'s.
            #
            # **An iteration that does not converge evaluates the Hartree,
            # exchange-correlation, one-centre and Hubbard energies at the
            # input**, since the mixed density's potential belongs to the next
            # iteration here, and its total takes the first-order term that
            # goes with that choice: ``-int (rho_in - rho_out) v_in`` with its
            # ``becsum`` and ``ns`` analogues, ``delta_escf``'s form at the
            # input (:func:`_harris_correction`, ``terms['harris_correction']``).
            # ``eband + deband`` plus it is ``eband - int rho_in v_in``, so the
            # total is the Harris-Weinert-Foulkes functional of the input
            # density, ``pw.x``'s ``hwf_energy`` and its "Harris-Foulkes
            # estimate" line, second order in ``rho_out - rho_in``. It is *not*
            # ``pw.x``'s "total energy" line of the same iteration, which
            # expands around the *mixed* density (``v_of_rho(rhoin)`` and then
            # ``delta_escf``); the two differ at second order. Without the term
            # the total is first order, its Hartree part bounded by
            # ``2 sqrt(dr2 E_H)``: 1.7e-3 Ry at ``dr2`` = 7e-9 on a nickel chain,
            # 2.3e-3 Ry at 4.8e-6 on two-atom silicon (``PLAN.md`` P200,
            # ``OPEN.md`` Part XXXIII item 4).
            # The converged branch takes no such term and is unchanged.
            #
            # Dispatched here, inside the attempt, so that its three numbers
            # come back in the one fetch below; an attempt that is redone throws
            # them away, which happens at most once a run, at iteration 1.
            iteration_terms = _iteration_scalars(
                eigenvalues, wg, rho, rho_out, potential.v_scf,
                # ``calculation.system``, never the ``system`` argument. They are
                # the same object for every ordinary call and *not* for one that
                # supplies its own ``calculation`` -- which is exactly what a run
                # on a deformed cell does (:meth:`Calculation.at_strain`). With
                # the caller's volume here, ``deband`` is scaled wrongly and the
                # reported total energy acquires a slope in the strain of
                # **3.9 Ry per unit strain** on two-atom silicon, against a true
                # ``dE/d(eps)`` of 0.09. The density, the potential and every
                # response are unaffected, which is why it survived: only the
                # number printed at the end is wrong.
                calculation.system.cell.volume
            )
            # PAW's contribution to ``deband``: ``delta_e`` subtracts
            # ``sum ddd_paw * becsum`` for the same reason it subtracts
            # ``int rho v_scf`` -- the one-centre potential is already inside
            # every eigenvalue through ``deeq``, and ``eband`` would
            # double-count it. Neither input changes after this attempt (the
            # converged branch below refreshes ``epaw`` and deliberately not
            # ``ddd_paw``), so it is dispatched here with the others.
            paw_deband = (_paw_deband(ddd_paw, calculation.augmentation, becsum_out)
                          if calculation.is_paw else None)
            # The unconverged total's first-order term (the note above), its grid
            # part and its one-centre part, ``-sum ddd_paw (becsum_in -
            # becsum_out)``; the ``ns`` part is formed with ``deband``'s below.
            # Dispatched for every attempt and read only by one that does not
            # converge. **Not on the robust mode's bottom rung**: the Hamiltonian
            # diagonalised there is the mixed one and ``rho`` the last kept
            # output, so ``v_scf`` is not the derivative of the energies the
            # total holds and the term would correct nothing; that rung's total
            # stays as it was, with the merit ``E_KS[P_out]`` beside it.
            harris_grid = harris_paw = None
            if hamiltonian_is_inputs:
                harris_grid = _harris_correction(
                    rho, rho_out, potential.v_scf, calculation.system.cell.volume)
                if calculation.is_paw:
                    harris_paw = _paw_deband(
                        ddd_paw, calculation.augmentation,
                        tuple(None if out is None else here - out
                              for here, out in zip(becsum_state, becsum_out)))
            # **One fetch for the iteration's scalars** (``OPEN.md`` Part XXIII
            # item 21). They were read one ``float()`` or ``np.asarray`` at a
            # time, ten blocking reads on the simplest path (eleven when the
            # eigensolver used its budget), each waiting for its own producer;
            # here every copy is started before any is waited for. Every
            # expression above is the one that was there and each is still its
            # own ``jit``: fusing ``_accuracy_split`` with ``_iteration_scalars``
            # could reassociate ``dr2``, and one ulp there moves the ``ethr``
            # schedule. The Hartree and
            # exchange-correlation energies are the *input* potential's, which
            # is what the total reports unless the run converges, and the
            # converged branch reads its rebuilt ones again.
            (steps, unsettled, accuracy_terms, iteration_terms,
             (ehart, etxc, epaw_value, paw_deband), tau_residual,
             (harris_grid, harris_paw)) = jax.device_get((
                 steps, unsettled, accuracy_terms, iteration_terms,
                 (potential.ehart, potential.etxc,
                  epaw if calculation.is_paw else None, paw_deband),
                 tau_residual,
                 (harris_grid, harris_paw),
             ))
            accuracy, charge_accuracy, magnetic_accuracy = (
                float(term) for term in accuracy_terms
            )
            # ``c_bands.f90:159``: ``avg_iter / nkstot``, and ``nkstot`` counts
            # spin channels, so the mean over both axes is the same quantity.
            # One line per attempt, as ``pw.x`` prints one per ``c_bands``
            # call; the history entry below sums them, since that is what the
            # SCF iteration paid.
            steps_here = float(np.mean(steps))
            davidson_steps += steps_here
            davidson_unconverged = int(np.max(unsettled))
            if (not budget_warned and davidson_unconverged > 0
                    and int(np.max(steps)) >= MAX_ITERATIONS):
                # ``c_bands`` prints "eigenvalues not converged" here; a quiet run
                # that spent most of its time in one call gave no sign of it.
                budget_warned = True
                warnings.warn(
                    f"SCF iteration {iteration}: the eigensolver used its whole budget of "
                    f"{MAX_ITERATIONS} steps and left up to {davidson_unconverged} of {nbnd} "
                    f"bands unsettled at ethr = {ethr:.2e}. The step count is what the run paid "
                    "for this iteration (history['davidson_iterations']). At a threshold this "
                    "tight the stopping test, a change in an eigenvalue between two steps, "
                    "can be decided by round-off; DEFUQUMAT_ETHR_MIN raises the floor under "
                    "the threshold at some cost in accuracy.",
                    RuntimeWarning, stacklevel=2,
                )
            if verbose:
                # **The unsettled count is printed and not only recorded.** A
                # step count says how hard the solve worked; it does not say
                # whether it gave up, and the two look the same in a log --
                # ``avg # of iterations = 100.0`` is the budget exactly, which
                # means every k-point was cut off mid-flight rather than that
                # the last one took a hundred steps. It is appended only when
                # something is actually unsettled, so a healthy run's line is
                # byte for byte ``pw.x``'s.
                stalled = ("" if davidson_unconverged == 0 else
                           f",  up to {davidson_unconverged} of {nbnd} bands "
                           "unsettled")
                print(f"     ethr = {ethr:9.2E},  avg # of iterations = "
                      f"{steps_here:4.1f}{stalled}")
            # **The half `accuracy` cannot see**, reported every iteration and
            # fed to nothing. What reaches `accuracy` from `becsum` is only what
            # `addusdens` put on the grid; PAW's one-centre piece is not in it
            # at all, and that matches `pw.x`, which writes the term and
            # comments it out because `paw_ddot` is not positive definite
            # (`scf_mod.f90:843`). So the fix is to *report* it: a run stalling
            # inside `becsum` -- measured, growing fourfold between iterations 6
            # and 11 on an ultrasoft magnet while every grid bin fell -- looked
            # exactly like a run converging. Two small host transfers.
            becsum_accuracy, becsum_magnetic = becsum_residual(
                becsum_state, becsum_out
            )
            if residual_split:
                # ``notes/MAGNETISM-NEXT.md`` F2 Option 0: which of the four
                # directions the run is still moving in. Off by default and
                # feeding nothing -- it is read from the same ``rho_out - rho``
                # the mixer is about to be handed, and ``accuracy`` above is
                # untouched, because that number drives the ``ethr`` schedule
                # and a diagnostic must not change the run it is diagnosing.
                iteration_split = residual_bins(
                    rho, rho_out, calculation.system.cell,
                    becsum_state, becsum_out,
                )
            if calculation.is_hubbard:
                ns_out = streamed_ns if streaming else measured_ns
                if iteration == 1 and starting_density is None and starting_ns is None:
                    # ``IF (first .AND. starting_pot == 'atomic') CALL ns_adj()``:
                    # skipped when the caller supplied ``starting_ns`` as well:
                    # ``ns_adj`` exists to steer a *fresh* run towards one of
                    # several solutions, and overriding an explicitly given
                    # matrix with ``starting_ns_eigenvalue`` would defeat the
                    # only mechanism that targets a solution reliably.
                    # the requested eigenvalues are imposed on the *measured*
                    # matrix and become both the output and the input of this
                    # step, so the residual of the ns block is zero here and the
                    # second Hamiltonian is the one that is steered.
                    ns_out = calculation.adjust_ns(ns_out)
                    ns_state = ns_out
                if iteration <= mixing_fixed_ns:
                    # ``RESET ns to initial values (iter <= mixing_fixed_ns)``:
                    # the density relaxes around a *frozen* occupation matrix.
                    ns_out = ns_state
                # ``rho_ddot`` gains ``ns_ddot`` when there is a Hubbard term,
                # so that ``dr2`` estimates the error in the whole functional
                # and the ``ethr`` schedule it drives is QE's.
                accuracy += float(calculation.ns_accuracy(ns_out - ns_state))

            if tau_state is not None:
                # ``rho_ddot`` gains ``tauk_ddot`` under a meta-GGA for the same
                # reason it gains ``ns_ddot`` under a Hubbard U: ``tau`` is an
                # ingredient of the potential that is not a function of the
                # density, so a stopping test built from the density residual
                # alone does not bound it. Added here, in ``unpack``'s order
                # (charge and magnetization fused, then ``ns``, then ``tau``),
                # so the loop and ``accuracy_of`` compose the same floats in the
                # same order and agree to the last bit.
                tau_accuracy_term = float(tau_residual)
                accuracy += tau_accuracy_term
            else:
                tau_accuracy_term = 0.0
            if pooled:
                # The retry below, the ``ethr`` schedule and the convergence
                # test all read ``accuracy``: rank 0's is everyone's.
                accuracy = pools.broadcast_scalar(accuracy)

            if iteration > 1 or attempt > 0 or accuracy >= floor:
                break
            ethr = max(0.1 * accuracy / max(1.0, calculation.nelec),
                       resolve_ethr_floor(getattr(calculation, "ethr_floor", ETHR_MIN)))
            if verbose:
                print(f"  iteration {iteration:3d}   ethr was too large; "
                      f"diagonalising again at {ethr:.2e}")

        # ``eband``, ``deband`` and ``|drho|``, read in the attempt's one fetch;
        # the comment there says which density each is evaluated at.
        eband, deband, residual = (float(x) for x in iteration_terms)
        unscaled_accuracy = None
        if damping is not None and hamiltonian_in is not None:
            # On the robust mode's bottom rung ``rho`` is the kept trial's
            # *output*, so ``accuracy`` measured the change in the output over a
            # step ``alpha`` along the residual, ``alpha chi0 R`` to first order.
            # ``rho_ddot`` is quadratic, so the residual it stands for is that
            # over ``alpha^2``; without this the run stops ``1/alpha^2`` early
            # (measured on the aluminium slab: 1.2e-7 Ry off the converged energy
            # at ``conv_thr = 1e-8``).
            unscaled_accuracy = accuracy
            accuracy = accuracy / damping.alpha ** 2
        if pooled and robust:
            # Only rank 0's supervisor holds the step ``alpha`` (the others never
            # judge a trial), so the rescaled residual the ``ethr`` schedule and
            # the stop read is rank 0's.
            accuracy = pools.broadcast_scalar(accuracy)

        if record_orientation:
            # ``potential`` is still the input's here, which is the field the
            # states were solved in; a field or constraint in the run is part
            # of it and its torque is included.
            torque_now = np.asarray(
                exchange_torque(rho_out, potential.v_scf,
                                calculation.system.cell).total)
            if calculation.is_paw:
                # **Through the states only where the coupling is on**
                # (``OPEN.md`` Part XXII item 1). Without it ``becsum``'s three
                # magnetization components turn as a vector exactly (2.8e-16,
                # ``test_orientation_paw.py``), so the vector turn of the input
                # is the derivative itself, with no reverse pass through
                # ``becsum(U(w) psi)`` over every output state: that tape was
                # 19.50 GiB on the fifteen-cell NiBr2 source at ``soc_scale = 0``
                # and stopped it before its first iteration, for a number only
                # the history recorded.
                torque_now = torque_now + _onecenter_torque(
                    calculation, becsum_state, becsum_out,
                    _meta_c(potential, calculation.functional.is_meta),
                    **({"wavefunctions": fetch_wavefunctions(wavefunctions),
                        "weights": wg} if report_orientation else {}))
            if calculation.is_hubbard and calculation.noncolin and HUBBARD_TORQUE:
                # ``v_ns`` is the input's, as ``potential`` is: the field the
                # states were solved in (I112, :func:`_hubbard_torque`).
                torque_now = torque_now + _hubbard_torque(ns_out, v_ns)
            if (stepper is not None and field is not None and ZEEMAN_IN_STEP
                    and field.has_field):
                # Route C moves along the gradient of the energy *with* the
                # Zeeman term, which is the torque above without the applied
                # field's share (I113, :func:`_zeeman_torque`). What is
                # recorded is the same number, so ``orientation_torque`` under
                # ``rotate_moments`` is what the stop reads. A run that does not
                # turn its moments keeps the field's share, as the comment at
                # the head of this block says.
                torque_now = torque_now - _zeeman_torque(
                    field, rho_out, calculation.system.cell, field_scale)
            if pooled:
                # The stepper keeps a quasi-Newton history of the torques it is
                # handed, so a torque that differs between pools in its last bit
                # would turn them by different angles; rank 0's is everyone's.
                torque_now = np.asarray(pools.broadcast(np.asarray(torque_now)))
            orientation_torque = tuple(float(x) for x in torque_now)
            if stepper is not None:
                # What Route C acts on: the torque without the turns the texture
                # does not feel or should not move along (its axis if collinear,
                # its phase if coplanar, read off this iteration's input), nor
                # the directions the stepper has measured flat.
                held_now = np.concatenate([
                    frozen_generators(rho, phase=rotation_freeze_phase),
                    stepper.flat,
                ]).reshape(-1, 3)
                acting_torque = project_out(torque_now, held_now)

        if site_turn is not None:
            # ``potential``, ``ddd_paw`` and ``v_ns`` are still the input's: the
            # fields the states were solved in. The residual form, so the torque
            # is zero at self-consistency for any field (``TURN-DESIGN.md``).
            site_torques_now = site_turn.torques(
                rho, rho_out, potential.v_scf,
                becsum_in=becsum_state if calculation.is_paw else (),
                becsum_out=becsum_out if calculation.is_paw else (),
                deband=(partial(_paw_deband, ddd_paw, calculation.augmentation)
                        if calculation.is_paw else None),
                ns_in=ns_state if calculation.is_hubbard else None,
                ns_out=ns_out if calculation.is_hubbard else None,
                v_ns=v_ns if calculation.is_hubbard else None)
            # What the stepper moves along and what the stop reads: the gradient
            # with the masked atoms, the turn about each moment and the common
            # rotations taken out (the Opus review of the design).
            site_gradient, site_frozen, site_active, site_torque_max = projected_gradient(
                site_torques_now, site_turn.site_moments(rho), site_active,
                site_moment_min, phase_only=site_turn.spiral)

        converged = accuracy < conv_thr
        # The density is self-consistent *at this field*, which is the state the
        # secant update is allowed to measure: see ``MagneticField.feedback``.
        inner_converged = converged
        if converged and field is not None and not field.satisfied(
            rho_out, calculation.system.cell
        ):
            # A fixed-spin-moment run is not converged until the moment is where
            # it was asked to be: the constraining field is outside the density,
            # so ``dr2`` can fall below ``conv_thr`` while the field is still
            # being driven and the moment is still moving.
            converged = False
        if (converged and becsum_conv_thr is not None
                and becsum_accuracy is not None
                and becsum_accuracy >= becsum_conv_thr):
            # ``becsum_conv_thr``: the PAW one-centre half that ``accuracy``
            # does not see (``OPEN.md`` Y2), made a stop condition on request.
            # ``becsum_accuracy`` is :func:`becsum_residual`'s norm of
            # ``becsum_out - becsum_in`` over every augmented species, printed
            # on the log line already; ``pw.x`` has no such test (its
            # ``paw_ddot`` is commented out, ``scf_mod.f90:843``). Asked for by
            # a PAW spiral project, where the energy still moved 0.3 mRy in
            # the last step of a run converged at ``conv_thr = 1e-8``.
            converged = False
        if (converged and stepper is not None and orientation_torque is not None
                and float(np.linalg.norm(acting_torque)) > torque_conv_thr):
            # The orientation is a soft mode ``dr2`` does not see, which is the
            # reason this option exists: converged only when it has stopped
            # turning as well.
            converged = False
        if (converged and site_torque_max is not None
                and site_torque_max > site_torque_conv_thr):
            # The same for the relative angles: ``dr2`` goes as the square of
            # the lean, so it can meet ``conv_thr`` with the angle still moving.
            converged = False
        if converged and switch_to is not None:
            # A 'mixed' run converges in double: a state that met ``conv_thr``
            # before the band side switched takes the switch and goes on.
            converged = False
        if pooled:
            converged = pools.broadcast_flag(converged)
        if converged:
            # QE's ``vnew``: the potential the last step did *not* apply,
            # V[rho_out] - V[rho_in]. It is zero at exact self-consistency and it
            # is what ``force_corr`` pairs with the atomic charges to correct a
            # force for a run that stopped short (``PW/src/force_corr.f90``).
            v_in = potential.v_scf
            potential = calculation.potential(
                rho_out, field_scale, field,
                tau=tau_out if tau_state is not None else None,
            )
            potential_change = potential.v_scf - v_in
            # ... and the one-centre energy with it. ``ddd_paw`` is deliberately
            # *not* refreshed: ``deband`` below pairs it with the output becsum
            # exactly as ``delta_e`` does, which runs before QE recomputes it.
            epaw, _ = calculation.onecenter(
                becsum_out,
                _meta_c(potential, calculation.functional.is_meta and calculation.is_paw))
            ehart, etxc, epaw_value = jax.device_get((
                potential.ehart, potential.etxc,
                epaw if calculation.is_paw else None))
            if calculation.is_hubbard:
                # ``eth`` is recomputed by ``v_of_rho`` on the density that will
                # be used next, which at convergence is the unmixed output one.
                # ``v_ns`` is not refreshed, for the same reason ``ddd_paw`` is
                # not: ``deband`` pairs it with the output occupations.
                eth = hubbard_energy(ns_out, calculation.hubbard_coefficients)

        # PAW's contribution to ``deband``, computed and fetched with the
        # attempt's other scalars (the comment there gives the reason for it).
        if calculation.is_paw:
            deband -= float(paw_deband)
        if calculation.is_hubbard:
            # ``delta_e``'s ``- SUM(rho%ns * v%ns)``, doubled when there is one
            # spin channel. Same pairing as every other term there: the
            # **output** occupation matrix against the **input** potential, since
            # ``delta_e`` runs before ``v_of_rho`` is called again. The Hubbard
            # potential is inside every eigenvalue through ``vhpsi``, so
            # ``eband`` double-counts it and this removes exactly that.
            # ``Tr(N V)`` over the combined ``(m, spin)`` index, which for a
            # real symmetric collinear pair is the plain elementwise sum and for
            # a spinor's Hermitian pair needs the conjugate -- the transpose is
            # the conjugate, so ``sum(conj(N) V)`` is the trace either way and
            # is real by construction.
            overlap = float(jnp.real(jnp.sum(ns_out * v_ns)))
            deband -= 2.0 * overlap if calculation.nspin == 1 else overlap

        # The first-order term of a total that did not converge (the note where
        # the iteration's scalars are dispatched): the grid part, the one-centre
        # part and ``delta_escf``'s ``- SUM((rhoin%ns - rho%ns) * v%ns)``, with
        # ``deband``'s trace and its doubling at one spin channel. ``ns_in`` is
        # the matrix ``eth`` and ``v_ns`` were built from.
        harris = None
        if not converged and harris_grid is not None:
            harris = float(harris_grid)
            if harris_paw is not None:
                harris -= float(harris_paw)
            if calculation.is_hubbard:
                moved = float(jnp.real(jnp.sum((ns_in - ns_out) * v_ns)))
                harris -= 2.0 * moved if calculation.nspin == 1 else moved

        terms = {
            "one-electron": eband + deband,
            "hartree": float(ehart),
            "xc": float(etxc),
            "ewald": float(calculation.ewald),
        }
        if calculation.dispersion_sum is not None:
            # QE's ``Dispersion Correction`` line. It is a constant of the
            # geometry -- nothing in the loop above depends on it -- so it is
            # added to the printed total and to nothing else, exactly as
            # ``electrons.f90`` adds ``elondon``.
            terms["dispersion"] = float(calculation.dispersion)
        if calculation.berry_field is not None:
            # ``calc_pol``'s ``en_el``, added to ``etot`` (``electrons.f90``) and
            # evaluated on this iteration's states, once per iteration, which
            # is what its branch tracking assumes.
            en_el, el_pol, ion_pol = calculation.berry_field.energy(
                fetch_wavefunctions(wavefunctions),
                np.asarray(calculation.system.structure.positions), calculation)
            terms["efield"] = en_el
            berry_dipoles = (el_pol, ion_pol, calculation.berry_field.accumulated)
        if calculation.sawtooth is not None:
            # ``etotefield``, added to ``etot`` as ``electrons.f90`` does. The
            # whole term, electrons and ions: the electrons' half sits inside
            # ``v_scf`` here and ``deband`` takes it out of the one-electron
            # term, where without ``dipfield`` QE leaves it in ``eband`` through
            # ``vltot`` and prints only the ions' half. Same total.
            terms["efield"] = float(potential.e_sawtooth)
        if calculation.is_paw:
            terms["one_center_paw"] = float(epaw_value)
        if calculation.is_hubbard:
            terms["hubbard"] = float(eth)
        if "smearing" in levels:
            terms["smearing"] = levels["smearing"]
        total = sum(terms.values())
        # ``E_KS``'s pieces as the robust mode's merit reads them: the sum
        # without the term below, so that the merit, and every decision taken
        # on it, is the one it was, bit for bit.
        uncorrected_total = total
        if harris is not None:
            # Last, so that ``sum(terms.values())`` is still the total exactly.
            terms["harris_correction"] = harris
            total = total + harris

        change = None if previous_energy is None else abs(total - previous_energy)
        magnetization = moment = None
        if calculation.nspin == 2:
            magnetization = [
                float(x) for x in _magnetization(rho_out, calculation.system.cell.volume)
            ]
        elif calculation.nspin_mag == 4:
            values = [
                float(x) for x in _noncollinear_magnetization(
                    rho_out, calculation.system.cell.volume
                )
            ]
            moment, magnetization = tuple(values[:3]), [None, values[3]]
        site_charges = site_moments = None
        if calculation.nspin_mag in (2, 4):
            # ``report_mag`` per iteration, not only at the end: a texture that
            # is going to be symmetrised away goes early and then converges
            # cleanly, so the *last* value is exactly the one that cannot see
            # it. One host transfer of an ``(nat, 4)`` array.
            charges, moments = calculation.site_moments(rho_out)
            site_charges = np.asarray(charges)
            site_moments = np.asarray(moments)

        entry = {"iteration": iteration, "total_energy": total,
                 "accuracy": accuracy, "ethr": ethr,
                 # The two halves ``rho_ddot`` adds, because the sum hides which
                 # one is still moving. ``rho_ddot`` weights the charge by
                 # ``1/G^2`` and the magnetization by a constant -- a factor of
                 # 13.6 apart at ``G_min`` on ``fe-mag-1k`` -- so an
                 # ``accuracy`` under ``conv_thr`` bounds the moment much more
                 # weakly than it bounds the charge, and a magnetic run can stop
                 # with the charge converged and the moment still drifting.
                 "charge_accuracy": charge_accuracy,
                 "magnetic_accuracy": magnetic_accuracy,
                 # The third half of ``dr2`` under a meta-GGA, reported for the
                 # reason the other two are: the sum hides which one is still
                 # moving, and ``tau`` is the one whose residual nothing else in
                 # this record would show.
                 "tau_accuracy": tau_accuracy_term,
                 "residual": residual, "change": change,
                 # Davidson steps per k-point per spin channel, summed over the
                 # attempts this iteration made -- ``pw.x``'s "avg # of
                 # iterations", which is comparable step for step even though
                 # the *cost* of a step is not: ``h_psi`` is applied here at
                 # full ``nbnd`` width where ``cegterg`` narrows it to
                 # ``notcnv``. ``davidson_unconverged`` is the worst k-point of
                 # the last attempt, so a stall shows as a large number beside
                 # a step count at the budget.
                 "davidson_iterations": davidson_steps,
                 "davidson_unconverged": davidson_unconverged,
                 # which precision the band side ran in, since 'mixed' moves it
                 "band_precision": calculation.band_precision.name}
        if calculation.sawtooth is not None:
            entry["efield_dipole"] = float(calculation.sawtooth.dipole(
                potential.sawtooth_dipole, calculation.system.cell))
        if tau_state is not None:
            # ``c`` is a cell average of the density, so it moves with the SCF
            # and settling is part of convergence: a run whose density has
            # stopped moving but whose ``c`` has not is not converged, and the
            # only way to see that is to have the number per iteration.
            entry["meta_c"] = float(potential.meta_c)
        if field is not None:
            # Reported, never added: ``etcon`` is printed by ``add_bfield`` and
            # never returned to ``electrons.f90``, and Elk keeps its external
            # field energy out of the total for the same reason. See
            # :mod:`defuqumat.scf.fields`.
            entry["field_energy"] = float(potential.e_field)
            entry["constraint_energy"] = float(potential.e_constraint)
            residuals = field.site_residuals(rho_out, calculation.system.cell)
            if residuals is not None:
                entry["site_residuals"] = np.asarray(residuals)
            cell_residual = field.cell_residual(rho_out, calculation.system.cell)
            if cell_residual is not None:
                # Per iteration as well as at the end, because an ``fsm`` field
                # steps only on *converged* pairs: the history is where the
                # sequence of field steps is visible, and a run that stops on
                # the iteration budget rather than on the constraint looks
                # identical to one that diverged unless the trajectory is there.
                entry["constraint_residual"] = np.asarray(cell_residual)
        if harris is not None:
            # What the total of this iteration holds beyond its terms at the
            # input; ``total_energy`` minus it is the first-order number the
            # loop reported before P200.
            entry["harris_correction"] = harris
        if calculation.is_hubbard:
            entry["hubbard_energy"] = float(eth)
            # ``write_ns``'s headline number, per correlated atom: the trace of
            # the occupation matrix in each channel. It is what says whether the
            # run settled on the intended orbital occupation, and it moves long
            # after the total energy has stopped moving.
            entry["hubbard_traces"] = np.asarray(
                jnp.einsum("snmm->sn", ns_out)
            ).T.tolist()
        if magnetization is not None:
            entry["magnetization"] = magnetization[0]
            entry["absolute_magnetization"] = magnetization[1]
        if moment is not None:
            entry["magnetization_vector"] = moment
        if site_moments is not None:
            entry["site_charges"] = site_charges.tolist()
            entry["site_moments"] = site_moments.tolist()
        if becsum_accuracy is not None:
            entry["becsum_accuracy"] = becsum_accuracy
            entry["becsum_magnetic_accuracy"] = becsum_magnetic
        if residual_split:
            entry["residual_split"] = iteration_split
        if site_torques_now is not None:
            entry["site_torques"] = np.asarray(site_torques_now).tolist()
            entry["site_torque_max"] = site_torque_max
        if orientation_torque is not None:
            entry["orientation_torque"] = orientation_torque
            if stepper is not None and len(stepper.flat):
                entry["orientation_flat"] = stepper.flat.tolist()
        history.append(entry)
        if verbose:
            if moment is not None:
                # ``{:7.4f}`` and not ``{:6.3f}``: the collinear branch below
                # has always printed four decimals, and the *harder* regime
                # was the coarser one. A monitor read off a log line stops
                # moving when the format runs out rather than when the physics
                # does, and 1e-3 is also ``FSM_TOLERANCE``.
                extra = (
                    f"   m = ({moment[0]:7.4f}, {moment[1]:7.4f}, {moment[2]:7.4f})"
                    f" [{magnetization[1]:7.4f}] mu_B"
                )
            elif magnetization is None:
                extra = ""
            else:
                extra = f"   m = {magnetization[0]:7.4f} ({magnetization[1]:7.4f}) mu_B"
            if site_moments is not None:
                # **The pair that says whether a compensated state is still
                # there.** Both totals above are zero for an antiferromagnet,
                # for a spiral and for the nonmagnetic state one can collapse
                # into; the largest site moment separates them, and the
                # smallest says whether the collapse took some sites and not
                # others. The full block is printed at convergence and the
                # whole array is in ``history`` every iteration.
                lengths = np.linalg.norm(site_moments, axis=1)
                extra += f"   |m|_site = {lengths.min():.4f}..{lengths.max():.4f}"
            if magnetic_accuracy > 0.0 or tau_accuracy_term > 0.0:
                # Gated on either, not on the magnetization alone: an
                # ``nspin = 1`` meta-GGA run has a tau half and no magnetic one,
                # and printing nothing there would hide exactly the term this
                # line exists to show.
                parts = [f"charge {charge_accuracy:.2e}"]
                if magnetic_accuracy > 0.0:
                    parts.append(f"mag {magnetic_accuracy:.2e}")
                if tau_accuracy_term > 0.0:
                    parts.append(f"tau {tau_accuracy_term:.2e}")
                extra += "   (dr2: " + " + ".join(parts) + ")"
            if becsum_accuracy is not None:
                # **Outside the parentheses on purpose.** `becsum` is not in
                # `dr2` and printing it inside would say it was; its units are
                # the occupations' rather than the density's, so it is
                # comparable with itself across iterations and not with the
                # number beside it.
                extra += (
                    f"   becsum {becsum_accuracy:.2e}"
                    + (f"/{becsum_magnetic:.2e} mag" if becsum_magnetic else "")
                    + " (outside dr2)"
                )
            if report_orientation and orientation_torque is not None:
                extra += f"   |tau| = {float(np.linalg.norm(orientation_torque)):.2e} Ry/rad"
            print(f"  iteration {iteration:3d}   E = {total:16.8f} Ry"
                  f"   accuracy = {accuracy:.2e}   ethr = {ethr:.2e}"
                  f"   |drho| = {residual:.2e}{extra}")

        if converged:
            rho = rho_out
            becsum_state = becsum_out
            if tau_state is not None:
                tau_state = tau_out
            if calculation.is_hubbard:
                ns_state = ns_out
            break

        previous_energy = total
        # ``tau`` is mixed with the density and not replaced by the output, which
        # is what ``mix_type``'s ``kin_g`` is (``scf_mod.f90:320-326``,
        # ``:443-447``, ``:368-375``, all under
        # ``IF (xclib_dft_is('meta') .OR. lxdm)``). It was replaced until
        # 2026-09-20 on a justification read off ``mix_rho.f90``, which does not
        # mention ``kin_r`` because it works through those helpers.
        if pooled and pools.rank != 0:
            # **Only the root pool mixes** (``mix_rho`` runs on the root in
            # ``electrons.f90`` too): its result is every pool's through the
            # broadcast below, so a history here would be ``mixing_ndim`` dense
            # densities held for nothing -- about 1.3 GB a pool on the NiBr2 slab.
            # What goes into the broadcast from this side is a placeholder of the
            # same structure, which ``broadcast_one_to_all`` replaces.
            rho, becsum_state = rho_out, becsum_out
            if calculation.is_hubbard:
                ns_state = ns_out
            if tau_state is not None:
                tau_state = tau_out
        elif damping is not None:
            # The bottom rung: the Hamiltonian is what is mixed, the density
            # state is the output (``accuracy`` is then the change in the output).
            merit, h_out = _robust_merit(calculation, uncorrected_total, terms, rho_out,
                                         becsum_out,
                                         ns_out if calculation.is_hubbard else None,
                                         field_scale, field)
            h_in = (potential.v_scf, ddd_paw if calculation.is_paw else None,
                    v_ns if calculation.is_hubbard else None)
            h_out = (h_out[0], h_out[1] if calculation.is_paw else None,
                     h_out[2] if calculation.is_hubbard else None)
            if damping.judge(merit, davidson_unconverged):
                hamiltonian_in = damping.kept(h_in, h_out, merit)
            else:
                hamiltonian_in = damping.retry()
            history[-1]["merit"] = merit
            history[-1]["supervisor"] = damping.record
            if unscaled_accuracy is not None:
                # ``accuracy`` on this rung is the output's change over
                # ``alpha^2``; the raw change is kept beside it.
                history[-1]["supervisor"]["output_change"] = unscaled_accuracy
            if verbose:
                record = history[-1]["supervisor"]
                print(f"     robust (hamiltonian): "
                      f"{'kept' if record['kept'] else 'rejected'} ({record['reason']}), "
                      f"I = {merit:.8f} Ry, next alpha {record['next_scale']:.4f}")
            if history[-1]["supervisor"]["kept"]:
                # The kept trial's output is the reference the next ``accuracy``
                # is measured from; a rejected one leaves it alone.
                rho, becsum_state = rho_out, becsum_out
                if calculation.is_hubbard:
                    ns_state = ns_out
            if damping.at_floor:
                warnings.warn(
                    f"mixing_mode = 'robust' stopped at iteration {iteration}: on its "
                    f"last rung, damped Hamiltonian mixing, the energy of the output "
                    f"states did not fall at the smallest step {damping.patience} "
                    f"times running, with the residual at {accuracy:.2e}. The SCF map "
                    f"is not single-valued at the eigensolver's floor here (a "
                    f"degenerate cut or a limit cycle), and no mixer converges it; "
                    f"a smearing is the usual cure",
                    RuntimeWarning, stacklevel=2)
                history[-1]["supervisor"]["terminal"] = True
                # Out of the loop below the chain, after every pool has heard.
                robust_stop = True
        elif supervisor is not None and iteration > mixing_fixed_ns:
            # ``mixing_mode = 'robust'`` (``scf/robust.py``): keep this input or
            # cut the step back, on the merit and the residual. The inner mixer
            # is called only on a kept input, so its history never holds a
            # rejected one.
            merit, _ = _robust_merit(calculation, uncorrected_total, terms, rho_out,
                                     becsum_out,
                                     ns_out if calculation.is_hubbard else None,
                                     field_scale, field)
            state = (rho, tuple(becsum_state),
                     ns_state if calculation.is_hubbard else None, None)
            if supervisor.judge(merit, accuracy, ethr, davidson_unconverged):
                proposal = _mix(
                    mixer, rho, rho_out, becsum_state, becsum_out,
                    ns_state if calculation.is_hubbard else None,
                    ns_out if calculation.is_hubbard else None,
                )
                following = supervisor.kept(state, proposal, merit, accuracy, ethr)
                if supervisor.stalled():
                    rung = supervisor.on_stall()
                    if rung == "hamiltonian":
                        damping = HamiltonianDamping()
                        following = supervisor.restart_from_best()
                    elif rung is not None:
                        _take_rung(rung, mixer, calculation, layout, rho)
                        following = supervisor.restart_from_best()
                        if verbose:
                            print(f"  iteration {iteration:3d}   robust: stalled, "
                                  f"rung {rung!r} from the best input "
                                  f"(accuracy {supervisor._best_accuracy:.2e})")
            else:
                # **The rejected pair enters the history.** It is a valid secant
                # pair, and it is what Anderson recovers with: on the PAW nickel
                # cell under a Gaussian, plain Anderson took the residual from
                # 0.28 to 3.5 at iteration 2 and was at 3.4e-3 at iteration 3,
                # while a supervisor that discarded the pair half-stepped to 0.53
                # and never caught up (D22, 2026-10-16). This overrides the plan
                # review's decision 2 on that measurement. The trial is still not
                # the reference: the next one is the mixer's new proposal, made
                # with the pair in its history, cut back from the kept input.
                # Measured against halving the kept input's old step instead
                # (D22, 2026-10-16): the four-cell cobalt helix at 1.0 took 34
                # against 63, fe-unstable at 0.1 20 against 24, graphene at 0.1
                # 19 against 21, and the cobalt film at 0.1 55 either way.
                rejected_proposal = _mix(
                    mixer, rho, rho_out, becsum_state, becsum_out,
                    ns_state if calculation.is_hubbard else None,
                    ns_out if calculation.is_hubbard else None,
                )
                following = supervisor.retry(rejected_proposal)
            if supervisor.beta is not None and mixer.precondition is None:
                # The step length the supervisor grew or cut, for the next mix.
                mixer.beta = supervisor.beta
            history[-1]["merit"] = merit
            history[-1]["supervisor"] = supervisor.record
            if verbose:
                record = history[-1]["supervisor"]
                print(f"     robust: {'kept' if record['kept'] else 'rejected'} "
                      f"({record['reason']}), I = {merit:.8f} Ry, next step "
                      f"x{record.get('next_scale', 1.0):.3f}")
            rho, becsum_state, mixed_ns, _ = following
            if calculation.is_hubbard:
                ns_state = mixed_ns
        else:
            rho, becsum_state, ns_state, mixed_tau = _mix(
                mixer, rho, rho_out, becsum_state, becsum_out,
                ns_state if calculation.is_hubbard else None,
                ns_out if calculation.is_hubbard else None,
                # ``tau_out`` exists only on the meta branch, so it is reached
                # through ``tau_state`` rather than named unconditionally: an
                # LDA run never assigns it.
                tau_state, tau_out if tau_state is not None else None,
            )
            if tau_state is not None:
                tau_state = mixed_tau
        if pooled and robust:
            # **The pooled robust mode: rank 0 decides, the others are told.**
            # Only rank 0 judges a trial, as only it mixes; the next input
            # reaches the others through the broadcast of the mixed state just
            # below. Three of its decisions act outside that state and are
            # broadcast here: whether the LDOS preconditioner is installed (it
            # changes what every pool's density pass sums and reduces, so a pool
            # without it would leave a collective the others are in; the
            # preconditioner a pool other than 0 builds is never applied, only its
            # flag and its LDOS update are), the Hamiltonian the bottom rung
            # mixes, and the stop at that rung's floor.
            ldos_now = getattr(getattr(mixer, "precondition", None), "needs_ldos",
                               False)
            if pools.broadcast_flag(ldos_now) and not ldos_now:
                _take_rung("ldos", mixer, calculation, layout, rho)
            if pools.broadcast_flag(hamiltonian_in is not None):
                own = (hamiltonian_in if hamiltonian_in is not None else
                       (potential.v_scf, ddd_paw if calculation.is_paw else None,
                        v_ns if calculation.is_hubbard else None))
                hamiltonian_in = jax.tree_util.tree_map(jnp.asarray,
                                                        pools.broadcast(own))
            else:
                hamiltonian_in = None
            robust_stop = pools.broadcast_flag(robust_stop)
        if robust_stop:
            break
        if pooled:
            # ``electrons.f90:877``: the root pool's mixed density is every
            # pool's, so that pools whose reductions differ in the last bit (an
            # unequal thread count is enough) cannot drift apart.
            rho, becsum_state, ns_state, tau_state = jax.tree_util.tree_map(
                jnp.asarray, pools.broadcast((rho, becsum_state, ns_state, tau_state)))
        if field is not None:
            # ``reducebf`` (Elk 5.104), and the fixed-spin-moment feedback, both
            # act between iterations -- after the density is mixed and before
            # the next potential is built.
            field_scale *= field.reducebf
            if field.fsm_update == "elk" or field.constraint not in FEEDBACK:
                # **The output density, as Elk reads it.** ``bfieldfsm`` steps on
                # ``mommt``, which ``rhomag`` computes from the density this
                # iteration's states produced, before the mixer touches it
                # (``gndstate.f90``: ``rhomag`` -> ``mixerifc`` -> ``bfieldfsm``).
                # Reading the mixed density instead feeds the controller a moment
                # the mixer has already damped, which is a lag, and a fixed-gain
                # integrator against a lagging moment winds up: measured on the
                # two-atom canted iron cell (``PLAN.md`` P108), the field climbed
                # to 0.25 Ry while the moment it was turning did not move, where
                # 0.03 Ry holds the state. With the output density and Elk's
                # adaptive mixer the same scheme holds 90 degrees to 0.001 in 63
                # iterations. For a non-feedback constraint ``feedback`` is the
                # identity, so which density it is handed does not matter.
                field = field.feedback(
                    rho_out if field.constraint in FEEDBACK else rho,
                    calculation.system.cell,
                )
            elif inner_converged:
                # The secant scheme steps on *converged* pairs only. Between
                # steps the field is held and the SCF is an ordinary one, which
                # is the whole of why it costs a handful of solves rather than a
                # thousand interleaved iterations -- ``m(B)`` is smooth where
                # ``m`` at iteration ``i`` is not. The mixer keeps its history
                # across the step: the density it holds is a better start for
                # the next field than the atomic guess, and the field moves by
                # less each time.
                field = field.feedback(rho_out, calculation.system.cell)
            if pooled:
                field = _broadcast_field(field, pools)
        if (stepper is not None and orientation_torque is not None
                and float(np.linalg.norm(acting_torque)) > torque_conv_thr):
            # **No step below the threshold.** There the torque is at its own
            # noise, and a step it drives kicks the density without moving the
            # orientation anywhere that matters: on the four-cell cobalt helix
            # with the coupling the moments sat at 0.05 degrees from their
            # minimum with a torque of 2e-8 against a threshold of 1e-8, and the
            # steps held ``dr2`` near 1e-7 for a hundred iterations.
            step = stepper.propose(-acting_torque, accuracy)
            if step is not None:
                # Everything carried into the next iteration turns together:
                # the input density, ``becsum``, the mixer's history (whose Gram
                # matrix a common rotation leaves alone) and the states the next
                # diagonalisation starts from. ``tau`` is not turned: at
                # ``nspin_mag = 4`` it has a vector part, so a meta-GGA is
                # refused by :func:`_refuse_rotating_moments` (AUDIT-2026-11-20b
                # #R2-extra). The static GGA axis stays where it is: for a collinear
                # texture ``sign(m . u)`` is right for any axis not perpendicular
                # to the moment (``notes/ORIENTATION-NEXT.md`` Route C).
                turn = rotation_matrix(step)
                shapes = [tuple(np.shape(rho))] + [
                    tuple(np.shape(b)) for b in becsum_state if b is not None]
                # **On PAW the turn is affine, and the shift is measured on the
                # states.** With the coupling, ``becsum`` is not a vector under a
                # spin rotation (:func:`_onecenter_torque` has the numbers), so
                # the input is turned as a vector and then corrected by what the
                # vector turn misses on the output states, ``becsum(U psi_out)
                # - R becsum_out``, and the density by the same measurement,
                # which differs from its vector turn only through the
                # augmentation built from ``becsum``. Near convergence, where the
                # input is the output, that is the state the electrons would
                # have if they were turned. Without the correction a step left a
                # ``becsum`` residual of 0.1 that never closed.
                shifts = [None] * len(shapes)
                if calculation.is_paw:
                    # Turned on the host; a streamed store stays there and the
                    # density and ``becsum`` walk it a chunk at a time
                    # (``notes/GPU-MEMORY-NEXT.md`` item 4).
                    if pooled:
                        # Each pool turns its own rows; ``becsum`` and the
                        # density are sums over k, reduced before they are
                        # finished, as the iteration's own are.
                        turned_states = PoolStore(
                            rotate_spinors(wavefunctions.array, step),
                            wavefunctions.rows, wavefunctions.nk)
                        turned_becsum, turned_density, _, _ = stream_densities(
                            calculation, turned_states, wg,
                            reduce=pools.allreduce_sum)
                    else:
                        turned_states = rotate_spinors(
                            np.asarray(fetch_wavefunctions(wavefunctions)), step)
                        if wfc_store != "stream":
                            turned_states = jnp.asarray(turned_states)
                        turned_becsum = calculation.becsum(turned_states, wg)
                        turned_density = calculation.density(turned_states, wg,
                                                             turned_becsum)
                    shifts = [np.asarray(turned_density)
                              - np.asarray(rotate_texture(rho_out, turn))] + [
                        np.asarray(t) - np.asarray(rotate_texture(o, turn))
                        for t, o in zip(turned_becsum, becsum_out) if o is not None]
                # The history's density block is in the mixer's layout: on the
                # smooth sphere in G it is ``(nspin, ngms)`` stored reals, which
                # a spin rotation turns as it turns the field (it acts on the
                # channel axis alone and commutes with the transform), and the
                # shift goes in as its smooth part; the shell has no entry.
                history_shapes, history_shifts = list(shapes), list(shifts)
                if mixer.layout is not None:
                    history_shapes[0] = mixer.layout.stored_shape
                    if shifts[0] is not None:
                        history_shifts[0] = mixer.layout.stored_of(shifts[0])

                # ``ns`` follows ``becsum`` in the packed vector (:func:`_mix`),
                # its complex entries viewed as interleaved reals, and turns in
                # its spin indices as the states do (I112).
                turns_ns = calculation.is_hubbard and ns_state is not None
                if turns_ns:
                    ns_dtype, _ = _ns_dtypes(ns_state)
                    turned_ns_shape = tuple(np.shape(ns_state))

                def turn_packed(vector, turn=turn, shapes=history_shapes,
                                shifts=history_shifts, shifted=True):
                    vector = np.array(vector, copy=True)
                    offset = 0
                    for shape, shift in zip(shapes, shifts):
                        size = int(np.prod(shape))
                        block = np.asarray(rotate_texture(
                            vector[offset:offset + size].reshape(shape), turn))
                        if shifted and shift is not None:
                            block = block + shift
                        vector[offset:offset + size] = block.ravel()
                        offset += size
                    if turns_ns:
                        vector = _turn_packed_ns(vector, offset, turned_ns_shape,
                                                 ns_dtype, step)
                    return vector

                rho = rotate_texture(rho, turn)
                if shifts[0] is not None:
                    rho = rho + jnp.asarray(shifts[0])
                if turns_ns:
                    ns_state = jnp.asarray(rotate_ns(ns_state, step))
                species_shifts = iter(shifts[1:])
                becsum_state = tuple(
                    None if b is None else (
                        rotate_texture(b, turn) + jnp.asarray(next(species_shifts))
                        if calculation.is_paw else rotate_texture(b, turn))
                    for b in becsum_state
                )
                # On PAW the shift is measured on the current states and is
                # exact for the newest entry only. Dropping the history instead
                # was measured and is worse (PAW nickel: ``dr2`` swinging up to
                # 5e-3 after each reset, against 2e-4 turning it). That was on
                # the flat fit. Under the default ``rho_ddot`` fit (P146) the
                # mixer holds fit vectors, and ``rotate_history`` drops the
                # whole history at every turn (AUDIT-2026-11-20b #3). A patch
                # that turns the fit vectors instead is measured and held: on
                # the oblique cobalt it moves the iterations by -11 or +7
                # depending on the arithmetic order, and it would move I78,
                # I112 and I113.
                mixer.rotate_history(
                    turn_packed,
                    lambda vector: turn_packed(vector, shifted=False),
                )
                if isinstance(wavefunctions, PoolStore):
                    wavefunctions = PoolStore(
                        rotate_spinors(wavefunctions.array, step),
                        wavefunctions.rows, wavefunctions.nk)
                elif wavefunctions is not None:
                    turned = rotate_spinors(
                        np.asarray(fetch_wavefunctions(wavefunctions)), step)
                    wavefunctions = park_wavefunctions(
                        turned if wfc_store == "stream" else jnp.asarray(turned),
                        wfc_store,
                    )
                if verbose:
                    angle = float(np.degrees(np.linalg.norm(step)))
                    print(f"     turned the moments by {angle:.4f} deg about "
                          f"({step[0]:+.3f}, {step[1]:+.3f}, {step[2]:+.3f})/|w|")
        if (site_stepper is not None and site_torque_max is not None
                and site_torque_max > site_torque_conv_thr):
            site_step = site_stepper.propose(site_gradient, accuracy, site_frozen,
                                             site_active)
            if site_step is not None:
                rho, becsum_state, ns_state = _turn_sites(
                    site_turn, site_step, mixer, rho, becsum_state, ns_state,
                    site_turn_history)
                history[-1]["site_turn"] = np.asarray(site_step).tolist()
                if verbose:
                    angles = np.degrees(np.linalg.norm(site_step, axis=1))
                    print(f"     turned the atoms by "
                          f"{', '.join(f'{a:.4f}' for a in angles)} deg "
                          f"(largest projected torque {site_torque_max:.3e} Ry/rad)")
        # **After the mix and after the field steps.** The saved ``rho`` is the
        # next iteration's *input* and the mixer holds the history that belongs
        # to it, so a resume re-enters exactly where this iteration left -- which
        # is the whole difference between a restart that costs nothing and one
        # that pays back the iterations it saved. Checkpointing before the mix
        # would save a density the mixer's history does not match.
        #
        # **And after the field steps for the same reason, which it did not used
        # to be.** ``reducebf`` and the feedback act between iterations, so a
        # write placed before them pairs iteration ``i + 1``'s density with
        # iteration ``i``'s ``field_scale`` and ``field``. A resume then enters
        # ``i + 1`` with a field a factor ``1/reducebf`` too strong and, the
        # decay being cumulative, stays that way for the whole of the rest of
        # the run. The unconverged-exit write below already sat after the step,
        # so the two write sites disagreed with each other about what a
        # checkpoint means; they now agree, and what both mean is the state at
        # the *start* of the next iteration.
        if checkpointing and iteration % checkpoint_every == 0:
            checkpointing = "refused" != _write_checkpoint(
                checkpoint_dir,
                _InProgressState(
                    density=rho, wavefunctions=wavefunctions,
                    eigenvalues=eigenvalues, occupations=wg,
                    becsum=becsum_state, ns=ns_state, tau=tau_state,
                    potential=potential.v_scf,
                    nspin=calculation.nspin, nspin_mag=calculation.nspin_mag,
                    iterations=iteration, accuracy=float(accuracy),
                    ethr=float(ethr),
                    total_energy=float(total), energy_terms=dict(terms),
                    system=calculation.system, field_scale=float(field_scale),
                    band_precision=calculation.band_precision.name,
                    magnetic_field=field,
                    magnetization=None if magnetization is None else magnetization[0],
                    absolute_magnetization=(
                        None if magnetization is None else magnetization[1]),
                    magnetization_vector=moment,
                ),
                mixer, iteration, verbose, pools,
                robust=(supervisor, damping, hamiltonian_in) if robust else None,
                run=run_print, note=checkpoint_note,
            )

    # ``iteration > resumed_at + 1`` is "at least one iteration body ran": a
    # deadline already past when the loop is entered leaves no state to write,
    # and the loop's arrays do not exist yet.
    # The deadline breaks at the *top* of an iteration whose body never ran, so
    # what the run completed is one fewer. Everything downstream -- the reported
    # count, the checkpoint a resume re-enters from -- must say the same number,
    # or a resume repeats an iteration or skips one.
    completed = iteration - 1 if stopped_early else iteration
    final_write = None
    if checkpointing:
        # **Any** unconverged exit, not only the deadline: a run that stops at
        # ``max_iterations`` between two cadence boundaries has a perfectly good
        # state and is exactly the "continue it later" case. Writing only on the
        # cadence made ``max_iterations = 3`` with the default ``every = 10``
        # leave an empty directory, and the next run started over in silence.
        #
        # **And a converged exit too** (``plans/memory-management.md`` Phase 3
        # step 3a). It used to write nothing, on the argument that the caller
        # has the result; the caller's process does, and a job killed in the
        # step after the SCF (a force, a band path) did not, so a run that
        # converged at iteration 8 left no state and one that converged at 22
        # left iteration 20. The state is the converged output density, the
        # potential of it and the last iteration's states, so the same command
        # again takes one iteration. The loop broke before the mix, so the
        # mixer holds the history of the inputs up to the last one, which is
        # what a resume from that output needs.
        final_state = _InProgressState(
            density=rho, wavefunctions=wavefunctions, eigenvalues=eigenvalues,
            occupations=wg, becsum=becsum_state, ns=ns_state, tau=tau_state,
            potential=potential.v_scf, nspin=calculation.nspin,
            nspin_mag=calculation.nspin_mag, iterations=completed,
            accuracy=float(accuracy), ethr=float(ethr),
            total_energy=float(total), energy_terms=dict(terms),
            system=calculation.system, field_scale=float(field_scale),
            band_precision=calculation.band_precision.name,
            magnetic_field=field,
            magnetization=None if magnetization is None else magnetization[0],
            absolute_magnetization=(
                None if magnetization is None else magnetization[1]),
            magnetization_vector=moment,
        )
        # The file says what it is: a converged state records the stop it met,
        # as ``SCFResult`` does; a mid-run one keeps ``False`` and ``None``.
        # Nothing on the resume path reads either.
        final_state.converged = bool(converged)
        final_state.conv_thr = float(conv_thr) if converged else None
        # **A converged exit writes no supervisor, and removes the last one.**
        # The supervisor's ``hamiltonian_in`` is the Hamiltonian the last
        # iteration diagonalised, and the state written here is that
        # iteration's *output*: a resume that poured both back diagonalised
        # the same Hamiltonian again on the bottom rung, so its accuracy was
        # eigensolver noise and not a residual. Measured on ``si-1k.in`` with
        # the rung forced: a rerun at 1e-8 on a 1e-5 directory stopped after
        # one iteration at accuracy 6.0e-10 and 2.5e-7 Ry from the reference,
        # where a fresh run at 1e-8 is 1.5e-9 off (review of ``ea0feef1``).
        # Without the file the resume starts its line search from the output
        # density, which is what that density is.
        final_write = _write_checkpoint(
            checkpoint_dir, final_state,
            mixer, completed, verbose, pools,
            robust=((supervisor, damping, hamiltonian_in)
                    if robust and not converged else None),
            run=run_print, note=checkpoint_note,
        )

    # A SIGTERM that stopped the loop, or arrived in its last iteration or in
    # the write above. **Only a pair that was written is reported as on
    # disk**: ``final_write`` is ``"written"``, ``"failed"`` (an ``OSError``,
    # for example a directory that cannot be made) or ``"refused"``.
    #
    # On one process the old handler is put back and the signal raised again,
    # so the process ends as the sender expects (the default handler: death by
    # signal 15, exit 143) and a host that catches exceptions per task (pytest)
    # does not take it for one failed task. A line names the folder first.
    # ``CheckpointedOnSignal`` is raised only if the old handler returns and
    # the pair was written; without a written pair, once the old handler
    # returns, the run returns the result of the iteration it stopped at,
    # unconverged, with nothing said about a state.
    #
    # Under pools JAX's preemption service owns SIGTERM, so nothing is raised
    # again: with a written pair every pool raises ``CheckpointedOnSignal``
    # together, and otherwise a pooled run returns as before, which is what
    # ``run_relax`` reads through ``stop_latched``.
    signal_stop.restore()
    written = final_write == "written"
    if (stopped_by_signal or signal_stop.fired) and written:
        import sys

        print(f"defuqumat: a SIGTERM stopped the SCF after iteration {completed}; "
              f"its state and mixer history are in {checkpoint_dir}, and the same "
              "command resumes from there", file=sys.stderr, flush=True)
    if signal_stop.fired:
        import signal

        signal.raise_signal(signal.SIGTERM)
    if (stopped_by_signal or signal_stop.fired) and written:
        from defuqumat.scf.checkpoint import CheckpointedOnSignal

        raise CheckpointedOnSignal(checkpoint_dir, completed)

    _warn_if_the_field_did_not_fade(
        field, field_scale, converged,
        0.0 if field is None else float(potential.e_field),
    )

    if not converged:
        # ``pw.x`` prints "convergence NOT achieved after N iterations:
        # stopping" and exits non-zero. Here the loop simply falls out and the
        # attribute says so, which a script driving ``run_scf`` -- a spiral
        # scan, a lambda ramp, a moment-versus-field sweep, all the things a
        # hard magnetic cell is used for -- has to remember to read. The facade
        # raises (``Calculator._ground_state``); the functional entry point is
        # the one that cannot, because a deliberate one-iteration run is a
        # legitimate thing to ask for.
        #
        # **A fixed-spin-moment run that stops here is usually not a density
        # failure**, and saying so is the difference between a diagnosis and a
        # shrug: ``accuracy`` can be *below* ``conv_thr`` while ``converged`` is
        # False, because ``MagneticField.satisfied`` is a second condition on top
        # of it (measured at 3.9e-11 against a 1e-10 threshold with the moment
        # 0.174 mu_B from target, ``PLAN.md`` P80). The advice is then the
        # opposite of the generic one -- the density is fine and it is the outer
        # field loop that ran out of room, which matters because the iteration
        # budget is *shared* between the two.
        reached = field is not None and accuracy is not None and accuracy < conv_thr
        if reached and field.constraint in FEEDBACK_ATOMIC:
            # The per-atom feedback schemes have no ``cell_residual`` -- their
            # target is one vector per atom -- so the same diagnosis reads their
            # per-site residual instead. **Without this branch they fell into
            # the generic "raise electron_maxstep" advice**, which is backwards
            # for exactly the same reason it is backwards for ``'fsm'``.
            unmet = field.site_residuals(rho_out, calculation.system.cell)
            unit = ("degrees" if field.constraint == "atomic fsm direction"
                    else "Bohr magnetons")
            tolerance = (FSM_ANGLE_TOLERANCE
                         if field.constraint == "atomic fsm direction"
                         else FSM_TOLERANCE)
        else:
            unmet = (
                None if not reached
                else field.cell_residual(rho_out, calculation.system.cell)
            )
            unit, tolerance = "Bohr magnetons", FSM_TOLERANCE
        if unmet is not None:
            largest = float(jnp.max(jnp.abs(jnp.asarray(unmet))))
            warnings.warn(
                f"the SCF stopped without converging, but its **density** did: "
                f"accuracy = {accuracy:.3e} Ry is below conv_thr = "
                f"{conv_thr:.3e} and what is unmet is the "
                f"constrained_magnetization = {field.constraint!r} target, by "
                f"{largest:.3e} {unit} against a tolerance of "
                f"{tolerance:.0e} (SCFResult.constraint_residual is the "
                f"signed vector for a cell-wide scheme and "
                f"SCFResult.site_residuals the per-atom one, and history "
                f"carries whichever applies per iteration). The "
                f"field steps only on converged pairs, so electron_maxstep is "
                f"shared between the inner SCF and the outer field loop and a "
                f"cell whose *bare* SCF needs most of it leaves the field almost "
                f"no steps: raise electron_maxstep well above the bare run's own "
                f"iteration count first. A residual that has changed **sign** "
                f"relative to the target is an overshoot rather than a slow "
                f"approach, and a smaller `lambda` is what that wants",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"the SCF stopped without converging: {completed} iterations "
                f"reached accuracy = "
                f"{'unmeasured' if accuracy is None else format(accuracy, '.3e')} Ry "
                f"against conv_thr = "
                f"{conv_thr:.3e}. Every quantity on this result is computed from an "
                f"unconverged density. Raise electron_maxstep, change the mixing "
                f"(a smaller mixing_beta for a run that is oscillating; "
                f"mixing_mode = 'adaptive' for one that is crawling, where "
                f"mixing_beta means an increment and a smaller one is the wrong "
                f"reflex), or start from a better density "
                f"(run_scf(starting_from=...)); "
                f"SCFResult.converged and .accuracy are what say which this is",
                RuntimeWarning,
                stacklevel=2,
            )

    if verbose and site_moments is not None:
        _report_mag(
            calculation.system, calculation.local_regions(),
            site_charges, site_moments,
        )

    nspin = calculation.nspin
    stress = None
    asked_by_hand = tstress is not None
    if system.tstress if tstress is None else tstress:
        # Imported here rather than at the top of the module: ``defuqumat.stress``
        # sits *above* ``scf`` in the layering (rule R3) because it
        # differentiates through a whole calculation, so a module-level import
        # would point the wrong way. The deferral is the price of letting one
        # switch in ``&control`` reach the result object the way ``pw.x`` does.
        from defuqumat.stress import compute_stress

        state = _result_for_stress(
            calculation, eigenvalues, wg, wavefunctions, rho, terms
        )
        try:
            stress = compute_stress(calculation, state)
        except NotImplementedError as unsupported:
            # **An optional diagnostic must not be able to fail the run that
            # produced it.** ``tstress = .true.`` is a common thing to leave in
            # an input -- three of QE's own spin-orbit benchmarks carry it --
            # and a noncollinear SCF that converged perfectly must not end in an
            # exception because the *stress* for that regime is not written.
            #
            # This is QE's convention, not a softening of the house rule:
            # ``input.f90`` computes ``tstress_ = lmovecell .OR. (tstress .AND.
            # lscf)`` and then switches it off again for combinations it cannot
            # do (``tefield``, ``gate``, ``do_comp_mt``), and ``stress()``
            # itself opens with an ``infomsg`` and a bare ``RETURN`` for
            # electric fields with ultrasoft. Asked for by *hand* -- an explicit
            # ``tstress=True``, or a direct ``compute_stress`` -- it still
            # raises, because then somebody wants the number rather than having
            # left a flag in a file.
            if asked_by_hand:
                raise
            warnings.warn(
                f"tstress = .true. in the input, but {unsupported}. The SCF is "
                "unaffected and SCFResult.stress is None.",
                RuntimeWarning,
                stacklevel=2,
            )

    if levels.get("cut_gap") is not None:
        warn_about_a_cut_shell(levels["cut_gap"], ethr,
                               occupied_counts(calculation), int(nbnd),
                               degeneracy_tol=degeneracy_tol)

    if calculation.functional.is_local_meta:
        # The faces of the vacuum hold are found inside the jit and nothing
        # there can warn; one host read of the density here says whether
        # separate pieces of the shell shared one tail value (audit 2026-11-20
        # #9 and #10).
        warn_about_the_vacuum_hold(rho, calculation.rho_core)

    if rotate_moments and calculation.is_hubbard and moment is not None:
        _warn_if_the_hubbard_moment_moved(
            hubbard_start_moment, float(np.linalg.norm(moment)),
            "the starting state handed in")

    return SCFResult(
        converged=converged,
        band_precision=calculation.band_precision.name,
        # Absolute across a resume, which is what the next one re-enters with.
        iterations=completed,
        ethr=float(ethr),
        total_energy=total,
        energy_terms=terms,
        # The spin axis is dropped when there is only one channel: an
        # unpolarized result then has exactly the shape it always had.
        eigenvalues=np.asarray(eigenvalues if nspin == 2 else eigenvalues[0]),
        occupations=np.asarray(wg if nspin == 2 else wg[0]),
        # **Back on the device, whatever the dial said.** The store is parked
        # between the iterations of *this* loop and nowhere else: what leaves
        # here is an ordinary result, and forces, bands, a response and a
        # checkpoint all read it without knowing a buffer existed. A caller that
        # wants the final set off the accelerator is a separate decision from
        # where the loop keeps it, and is not this one.
        wavefunctions=fetch_wavefunctions(wavefunctions),
        density=rho,
        # ``set_vrs`` again: the local pseudopotential belongs to the charge
        # component alone once the potential is ``(n, m)``, so it cannot be
        # broadcast onto the magnetic components.
        potential=as_potential_components(calculation.vltot, calculation.nspin_mag)
        + potential.v_scf,
        potential_change=potential_change,
        accuracy=accuracy,
        conv_thr=float(conv_thr),
        nspin=nspin,
        nspin_mag=calculation.nspin_mag,
        ns=ns_state,
        hubbard_setup=calculation.hubbard,
        ns_distance_from_start=(
            None if ns_start is None or ns_state is None
            else ns_distances(ns_start, ns_state, calculation.hubbard)),
        checkpoint_note=checkpoint_note,
        becsum=tuple(becsum_state),
        system=calculation.system,
        stress=stress,
        magnetization=None if magnetization is None else magnetization[0],
        absolute_magnetization=None if magnetization is None else magnetization[1],
        magnetization_vector=moment,
        site_charges=None if site_charges is None else tuple(site_charges.tolist()),
        site_moments=(
            None if site_moments is None
            else tuple(tuple(row) for row in site_moments.tolist())
        ),
        field_energy=None if field is None else float(potential.e_field),
        efield_energy=(float(potential.e_sawtooth) if calculation.sawtooth is not None
                       else None if berry_dipoles is None else float(terms["efield"])),
        berry_dipoles=berry_dipoles,
        efield_dipole=(None if calculation.sawtooth is None
                       else float(calculation.sawtooth.dipole(
                           potential.sawtooth_dipole, calculation.system.cell))),
        constraint_energy=None if field is None else float(potential.e_constraint),
        # ``rho_out``, which is what ``site_moments`` is measured on, and not
        # the mixed ``rho`` the *potential's* penalty was built from. QE's own
        # note in ``add_bfield.f90`` says the two differ during a run and
        # coincide at convergence; reporting the constraint's residual against a
        # different density than the moments beside it would be unreadable --
        # measured at 7.0 degrees against 4.3 on an unconverged 120-degree cell.
        site_residuals=None if field is None else _as_tuple(
            field.site_residuals(rho_out, calculation.system.cell)),
        constraint_residual=None if field is None else _as_tuple(
            field.cell_residual(rho_out, calculation.system.cell)),
        magnetic_field=field,
        field_scale=float(field_scale),
        orientation_torque=orientation_torque,
        site_torques=(None if site_torques_now is None
                      else tuple(map(tuple, np.asarray(site_torques_now).tolist()))),
        fermi_energy=levels.get("fermi_energy"),
        fermi_energy_up=levels.get("fermi_energy_up"),
        fermi_energy_down=levels.get("fermi_energy_down"),
        homo=levels.get("homo"),
        lumo=levels.get("lumo"),
        cut_gap=levels.get("cut_gap"),
        history=history,
        solver=solver_result,
        tau=tau_state,
        meta_c=None if tau_state is None else float(potential.meta_c),
        meta_c_field=(np.asarray(potential.meta_c_field)
                      if calculation.functional.is_local_meta else None),
    )
