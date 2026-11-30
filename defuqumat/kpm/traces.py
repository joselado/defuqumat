"""Deterministic KPM traces: the projected DOS and the local DOS at points.

These are traces of rank ``r``, ``sum_k w_k sum_a <v_a(k)|delta(E - H_k)|v_a(k)>``,
with one recursion per start vector and no random vectors, so they carry no
statistical error; what remains is the kernel's broadening.

* **The projected DOS.** The start vectors come from the atomic orbitals of
  ``projwfc``, Loewdin-orthonormalised (:func:`~defuqumat.projwfc.projections.atomic_orbitals`),
  so ``<phi_a|delta(E - H)|phi_a> = sum_n |<phi_a|psi_n>|^2 delta(E - e_n)`` is
  exactly what ``run_pdos`` integrates, with every state of the basis in it, the
  empty ones up to the cutoff included. On an ultrasoft or PAW run the states
  solve ``H x = e S x``, ``atomic_orbitals`` returns ``chi = S phi`` (QE's
  ``wfcU``) and ``projwfc``'s weight is ``|<chi|x_n>|^2 = |<phi|S|x_n>|^2``. The
  trace runs on ``S^(-1/2) H S^(-1/2)``, whose eigenvectors are ``S^(1/2) x``,
  with ``S^(-1/2) chi = S^(1/2) phi`` as start vectors
  (:func:`~defuqumat.kpm.overlap.half_inverse_vectors`), since
  ``<chi|x> = <S^(-1/2) chi|S^(1/2) x>``; ``mu_0`` of a Loewdin orbital is then
  ``<phi|S|phi> = 1`` at every k-point. (Until P204 the start was
  ``S^(1/2) chi = S^(3/2) phi``, the weight ``|<chi|S|x>|^2``, 6 to 10 per cent
  low on silicon.) A spinor takes the same start with the ``S^(-1/2)`` of the
  whole ``2 npwx`` vector, ``qq_so`` included, so the ``|l j m_j>`` orbitals of a
  fully relativistic dataset are projected in the metric that tells the two
  ``j`` apart (P205). A single orbital's trace is not
  invariant under the point group (the orbitals of a shell rotate into each
  other, and atoms into their images), so on a symmetry-reduced wedge the trace
  runs on the whole Monkhorst-Pack grid of the run instead.
* **The local DOS at a point.** The start vector is ``delta(r - r0)`` in plane
  waves, ``<k+G|r0> = exp(-i (k+G) . r0) / sqrt(Omega)``, so
  ``<r0|delta(E - H)|r0> = sum_n |psi_n(r0)|^2 delta(E - e_n)``. Its norm is
  ``npw_k / Omega``, not one. This is the pseudo-LDOS, the smooth part, with no
  augmentation (norm-conserving only: an ultrasoft or PAW dataset is refused,
  since the augmentation charge at the point is not in it). Integrated to the
  Fermi level it is the density at ``r0``, which is the check. A point does not
  self-average, so it is exact here rather than stochastic.

A norm-conserving spin spiral (P206) runs both: the orbitals are P203's spliced
set, the up half of each on the sphere of ``k + q/2`` beside the down half on
the sphere of ``k - q/2``, and a point's up vector is built on the first sphere
and its down vector on the second. Its PDOS is resolved along each atom's own
moment by default, as ``get_pdos`` does (:func:`run_kpm_pdos`).

Memory: the start block ``(nk, r, ndim)`` complex is built whole (``r`` orbitals
or points, ``2 r`` for a spinor's points), plus the ``(nk, r, N)`` moments. On a
spiral the orbital build holds ``2 nk x 2 npwx x natw`` complex numbers before
the splice and ``nk x 2 npwx x natw`` after it, and the point vectors are built
on the ``2 nk`` basis rows before they are laid into ``(nk, 2 np, 2 npwx)``; the
start block along an axis is ``(nk, natw, 2 npwx)``, the size of the ``"z"``
one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.kpm.bounds import EDGE_MARGIN, LANCZOS_STEPS
from defuqumat.kpm.dos import (
    DEFAULT_BROADENING, DEFAULT_DELTA_E, _evaluate, interval_and_moments, kpm_setup,
)
from defuqumat.kpm.guard import check_moments
from defuqumat.kpm.kernels import get_kernel
from defuqumat.kpm.moments import chebyshev_moments, live_mask


@dataclass(frozen=True)
class KPMProjectedDOS:
    """``D_a(E)`` per atomic orbital from Chebyshev moments, states per Ry per cell.

    ``pdos`` is ``(nproj, nE)``, or ``(2, nproj, nE)`` for ``nspin = 2``; the
    channels are ``projwfc``'s (:class:`~defuqumat.projwfc.channels.AtomicChannel`).
    ``moments`` is ``(nspin, nproj, N)``, the k-weighted ``<phi_a|T_n(H')|phi_a>``.
    Along an axis other than ``z`` (a spin spiral's default, ``"local"``) the
    layout is :class:`~defuqumat.workflows.pdos.ProjectedDOS`': ``nspin = 2``,
    ``pdos`` ``(2, nproj, nE)`` with spatial labels (``s_z = None``), row 0 the
    curve along the axis and row 1 against it.
    """

    energies: np.ndarray
    pdos: np.ndarray
    integrated: np.ndarray
    channels: tuple
    moments: np.ndarray
    centre: float
    half_width: float
    kernel: str
    n_moments: int
    broadening: float
    nspin: int
    projectors: str = "ortho-atomic"
    fermi_energy: float | None = None
    #: The spin axis of a noncollinear run without spin-orbit coupling, as
    #: :class:`~defuqumat.workflows.pdos.ProjectedDOS` has it: ``"z"`` (the up
    #: and down columns), ``"local"`` or ``"vector"``; ``None`` otherwise.
    spin_axis: str | None = None
    #: ``(nat, 3)``: the axis of each atom, laboratory frame of the home cell.
    spin_axes: np.ndarray | None = None
    #: The atoms ``"local"`` left along ``z`` (Löwdin moment below the floor).
    kept_z: tuple = ()

    @property
    def pdos_by_spin(self) -> np.ndarray:
        return self.pdos if self.nspin == 2 else self.pdos[None]

    def select(self, atom=None, l=None, species=None, m=None, wfc=None) -> np.ndarray:
        """The channels matching every constraint, summed, as ``ProjectedDOS.select``."""
        from defuqumat.projwfc.channels import L_LABELS

        if isinstance(l, str):
            l = L_LABELS.index(l.lower())
        picked = [c.index for c in self.channels
                  if (atom is None or c.atom == atom) and (l is None or c.l == l)
                  and (species is None or c.species == species)
                  and (m is None or c.m == m) and (wfc is None or c.wfc == wfc)]
        chosen = self.pdos_by_spin[:, picked].sum(axis=1)
        return chosen if self.nspin == 2 else chosen[0]

    def charges_at(self, energy: float) -> np.ndarray:
        """``(nspin, nproj)``: the charge of each orbital below ``energy``, its Loewdin charge at the Fermi level."""
        _, count = _evaluate(self.moments, self.kernel, self.n_moments, self.centre,
                             self.half_width, np.array([energy]))
        return count[..., 0]


@dataclass(frozen=True)
class KPMLocalDOS:
    """``LDOS(r_j, E)`` at given points, states per Ry per bohr^3.

    ``ldos`` is ``(npoints, nE)``, or ``(2, npoints, nE)`` for ``nspin = 2``;
    ``points`` in crystal coordinates. ``moments`` is ``(nspin, npoints, N)``.
    """

    energies: np.ndarray
    ldos: np.ndarray
    points: np.ndarray
    moments: np.ndarray
    centre: float
    half_width: float
    kernel: str
    n_moments: int
    broadening: float
    nspin: int
    fermi_energy: float | None = None

    def density_at(self, energy: float) -> np.ndarray:
        """``(nspin, npoints)``: the charge density below ``energy`` at each point, electrons per bohr^3."""
        _, count = _evaluate(self.moments, self.kernel, self.n_moments, self.centre,
                             self.half_width, np.array([energy]))
        return count[..., 0]


SPIRAL_WEDGE_REFUSED = (
    "a spin spiral's projected, local and velocity traces need the whole grid, and a "
    "spiral's calculation is not moved to another k-set: run it with nosym = .true. on an "
    "automatic grid (the total KPM DOS runs on the wedge)")

SPIRAL_UNFOLDING_REFUSED = (
    "the KPM unfolding of a spin spiral is not implemented: its subset is the plane waves "
    "k_p + G_p of the primitive cell, and on a spiral each spinor component carries "
    "k_p + q/2 or k_p - q/2, so the subset and what A(k_p, E) means need a convention per "
    "component, for which there is no reference")


def whole_grid_calculation(calculation):
    """``calculation`` on the whole Monkhorst-Pack grid of its run, if its k-set is a wedge.

    A set built by :meth:`~defuqumat.system.kpoints.KPoints.automatic` says
    whether it was reduced and from which grid, and a reduced one is moved to
    that grid. An explicit list says neither, so it passes only if it is a
    whole grid itself (:func:`~defuqumat.system.kpoints.covers_a_whole_grid`),
    and is refused otherwise: a wedge written out as a list, with unequal
    weights or with equal ones, used to pass unchanged, and its weights summed
    an axial or per-orbital trace to a number the zone sum is not (audit
    2026-11-20 #11).

    **Under an active ``lelfield``** the k-set is the run's own strings, and it
    comes back as it is, whole grid or not (P207): it is ``nosym`` by force (the
    builder sets it), so no group reduced it, it is the sampling the SCF used,
    and no other k-set has a term ``H_E``. One with unequal weights is refused by
    name (:data:`~defuqumat.kpm.dos.FIELD_UNEQUAL_WEIGHTS`); that is not a wedge
    detector, since there is no wedge to detect.
    """
    from defuqumat.kpm.dos import FIELD_UNEQUAL_WEIGHTS, field_is_active
    from defuqumat.system.kpoints import KPoints, covers_a_whole_grid, for_spin, is_reduced

    kpoints = calculation.system.kpoints
    if field_is_active(calculation):
        if is_reduced(kpoints):
            raise NotImplementedError(FIELD_UNEQUAL_WEIGHTS)
        return calculation
    if not is_reduced(kpoints) and (kpoints.grid is not None or covers_a_whole_grid(
            kpoints, calculation.system.cell)):
        return calculation
    if getattr(calculation, "spiral", False):  # before ``at_kpoints``, which refuses it
        raise NotImplementedError(SPIRAL_WEDGE_REFUSED)
    if kpoints.grid is None:
        raise ValueError(
            "a per-orbital, per-point, velocity or spin trace needs the whole zone, and "
            "this k-set is an explicit list that is not a whole grid (equal weights on "
            "every point of an n1 x n2 x n3 mesh), so it may be a symmetry-reduced "
            "wedge and does not say which grid it came from: pass the whole grid as "
            "kpoints")
    whole = KPoints.automatic(kpoints.grid, kpoints.shift or (0, 0, 0),
                              calculation.system.cell)
    return calculation.at_kpoints(for_spin(whole, calculation.system.nspin))


def _given_moments(hamiltonians, starts, centre, half, n_moments, weights, batch):
    """``(nspin, r, N)``: the k-weighted moments of the given start block, guarded."""
    key = jax.random.PRNGKey(0)  # unused by kind="given", a fixed argument
    out = []
    for hamiltonian in hamiltonians:
        raw = np.asarray(chebyshev_moments(hamiltonian, centre, half, key,
                                           n_moments // 2 - 1, starts.shape[1],
                                           kind="given", k_batch=batch, given=starts))
        check_moments(raw, centre, half)
        out.append(np.einsum("k,krn->rn", weights, raw))
    return np.stack(out)


def _common(system, pseudos, density, broadening, n_moments, kernel, emin, emax, delta_e,
            reference_energy, lanczos_steps, edge_margin, fermi_energy, k_batch, state,
            calculation, whole_grid, *, trace, symmetrize=False, result=None):
    from defuqumat.workflows.nscf import threaded_calculation

    if n_moments is not None and n_moments % 2:
        raise ValueError(f"n_moments must be even, got {n_moments}")
    calculation, system, kpoints, k_batch = threaded_calculation(calculation, system, None,
                                                                 k_batch)
    if calculation is None:
        from defuqumat.scf.driver import Calculation

        calculation = Calculation(system, pseudos, k_batch=k_batch)
    if whole_grid:
        calculation = whole_grid_calculation(calculation)
    calculation, hamiltonians, batch = kpm_setup(
        system, pseudos, density, k_batch=k_batch, calculation=calculation,
        symmetrize=symmetrize, trace=trace, result=result, **state)
    interval = interval_and_moments(hamiltonians, batch, 0, lanczos_steps, edge_margin, emin,
                                    emax, reference_energy, fermi_energy, broadening,
                                    n_moments, kernel)
    return calculation, hamiltonians, batch, interval


def run_kpm_pdos(system, pseudos, density, *, projectors: str = "ortho-atomic",
                 broadening: float = DEFAULT_BROADENING, n_moments: int | None = None,
                 kernel: str = "jackson", emin=None, emax=None,
                 delta_e: float = DEFAULT_DELTA_E, reference_energy=None,
                 lanczos_steps: int = LANCZOS_STEPS, edge_margin: float = EDGE_MARGIN,
                 fermi_energy=None, k_batch="default", ns=None, tau=None, becsum=(),
                 field=None, field_scale=None, calculation=None, spin_axis=None,
                 axes=None, result=None) -> KPMProjectedDOS:
    """The projected density of states on the atomic orbitals, by Chebyshev moments.

    The arguments are :func:`~defuqumat.kpm.dos.run_kpm_dos`' (no random vectors
    here), plus ``projectors``, ``projwfc``'s orbital set (``"ortho-atomic"``,
    Loewdin's, by default). A wedge is replaced by the whole grid of the run.

    ``spin_axis`` is :func:`~defuqumat.workflows.pdos.project_states`':
    ``None`` reads :func:`~defuqumat.workflows.pdos.default_spin_axis`,
    ``"local"`` on a spin spiral and ``"z"`` on another noncollinear run
    without spin-orbit coupling. On a spiral ``"local"`` takes each atom's axis
    from ``result``, the SCF's own states (:func:`~defuqumat.workflows.pdos.local_axes`,
    the one computation ``get_pdos`` makes), or from ``axes``, ``(nat, 3)`` in
    the laboratory frame of the home cell; a direct call with neither is
    refused by name. An array is ``+z`` or ``-z`` only on a spiral. Along an
    axis ``a`` the two curves of a spatial orbital are the moments of two start
    vectors, ``v_+- = alpha_+- e^{+i pi q . tau} phi_up + beta_+- e^{-i pi q . tau}
    phi_dn`` with ``(alpha, beta)_+-`` the spinor along ``+-a`` in the frame
    turned by ``q . tau`` (``tau`` the stored position), so ``|<v_+-|psi>|^2 =
    (n +- a . s) / 2`` with P203's turned components, non-negative by
    construction (:func:`axis_start_vectors`). An axis other than ``z`` on a
    noncollinear run that is not a spiral is refused: not measured.

    ``result`` also carries the states of an active ``lelfield``'s ``H_E``
    (:func:`~defuqumat.kpm.dos.run_kpm_dos`); the k-points are then the run's
    own strings, whole grid or not.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_kpm_pdos")
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels

    along = _kpm_spin_axis(system, calculation, spin_axis, axes, result)
    state = dict(ns=ns, tau=tau, becsum=becsum, field=field, field_scale=field_scale)
    calculation, hamiltonians, batch, interval = _common(
        system, pseudos, density, broadening, n_moments, kernel, emin, emax, delta_e,
        reference_energy, lanczos_steps, edge_margin, fermi_energy, k_batch, state,
        calculation, whole_grid=True, symmetrize=True, trace="pdos", result=result)
    centre, half, emin, emax, reference_energy, n_moments, broadening = interval
    channels = calculation_channels(calculation)
    if not channels:
        raise ValueError("none of the pseudopotentials carries an atomic orbital to project on")
    orbitals = jnp.swapaxes(atomic_orbitals(calculation, projectors), 1, 2)  # (nk, r, ndim)
    # the orbitals are chi = S phi, and an augmented run's projection <chi|x> is
    # <S^(-1/2) chi|x^> with x^ = S^(1/2) x the eigenvector of S^(-1/2) H S^(-1/2)
    from defuqumat.kpm.overlap import half_inverse_vectors

    orbitals = half_inverse_vectors(hamiltonians[0], orbitals, k_batch=batch)
    weights = np.asarray(calculation.system.kpoints.weights)
    nat = calculation.system.structure.nat
    if along is None or (isinstance(along, str) and along == "z"):
        moments = _given_moments(hamiltonians, orbitals, centre, half, n_moments, weights,
                                 batch)
        label, lab_axes, kept = along, None, ()
        if along is not None:
            lab_axes = np.tile([0.0, 0.0, 1.0], (nat, 1))
    else:
        from defuqumat.workflows.pdos import laboratory_to_turned, local_axes

        if isinstance(along, str):  # "local"
            label = "local"
            if axes is not None:
                lab_axes, kept = _unit_axes(axes, nat), ()
            else:
                lab_axes, kept = local_axes(calculation, result, projectors)
        else:
            label, lab_axes, kept = "vector", _unit_axes(along, nat), ()
        starts, channels = axis_start_vectors(
            calculation, orbitals, channels, laboratory_to_turned(lab_axes, calculation))
        raw = _given_moments(hamiltonians, starts, centre, half, n_moments, weights, batch)
        moments = raw[0].reshape((2, len(channels)) + raw.shape[2:])
    energies = np.arange(emin, emax + 0.5 * delta_e, delta_e)
    pdos, integrated = _evaluate(moments, kernel, n_moments, centre, half, energies)
    nspin = moments.shape[0] if moments.shape[0] == 2 else 1
    if nspin == 1:
        pdos, integrated = pdos[0], integrated[0]
    return KPMProjectedDOS(energies=energies, pdos=pdos, integrated=integrated,
                           channels=channels, moments=moments, centre=centre,
                           half_width=half, kernel=kernel, n_moments=n_moments,
                           broadening=broadening, nspin=nspin, projectors=projectors,
                           fermi_energy=fermi_energy, spin_axis=label, spin_axes=lab_axes,
                           kept_z=kept)


KPM_AXIS_NOT_A_SPIRAL = (
    "a KPM PDOS along an axis other than z on a noncollinear run that is not a spin spiral "
    "is not measured: use spin_axis='z' (the up and down columns), or get_pdos, whose "
    "axes are checked there")

KPM_LOCAL_NEEDS_STATES = (
    "the KPM PDOS of a spin spiral is resolved along each atom's own moment by default "
    "(spin_axis='local'), and the KPM route has no states to find that moment with: pass "
    "result=scf_result (the axes get_pdos takes, from the SCF's own states), or "
    "axes= (nat, 3) in the laboratory frame of the home cell, or ask for spin_axis='z'")


def _kpm_spin_axis(system, calculation, spin_axis, axes, result):
    """The spin axis of a KPM PDOS: ``None``, ``"z"``, ``"local"`` or an array; refused where not measured.

    Read before any recursion, so a refused call costs none.
    """
    import types

    from defuqumat.workflows.pdos import default_spin_axis

    spiral = bool(calculation.spiral if calculation is not None
                  else getattr(system, "spiral", False))
    default = default_spin_axis(calculation if calculation is not None
                                else types.SimpleNamespace(system=system, spiral=spiral))
    if spin_axis is None:
        spin_axis = default
    is_z = isinstance(spin_axis, str) and spin_axis == "z"
    if default is None:
        if not (spin_axis is None or is_z):
            raise ValueError(
                "spin_axis other than 'z' needs a noncollinear run without spin-orbit "
                "coupling: a |l j m_j> column has no spin axis, and a collinear run "
                "carries its two channels already")
        return None
    if is_z:
        if axes is not None and not np.allclose(np.asarray(axes, dtype=float),
                                                [0.0, 0.0, 1.0], atol=1e-12):
            raise ValueError(
                "spin_axis='z' with axes that are not +z: the weights would be resolved "
                "along the given axes and labelled 'z'. Pass spin_axis='local' with "
                "these axes")
        return "z"
    if isinstance(spin_axis, str) and spin_axis != "local":
        raise ValueError(f"unknown spin_axis {spin_axis!r}; expected 'z', 'local' or an axis")
    if not spiral:
        raise NotImplementedError(KPM_AXIS_NOT_A_SPIRAL)
    if isinstance(spin_axis, str):
        if axes is not None:
            _unit_axes(axes, system.structure.nat)  # its shape and length, before any build
            return "local"
        if result is None:
            raise NotImplementedError(KPM_LOCAL_NEEDS_STATES)
        if getattr(result, "wavefunctions", None) is None:
            from defuqumat.workflows.pdos import LOCAL_AXES_NEED_STATES

            raise ValueError(LOCAL_AXES_NEED_STATES)
        return "local"
    if axes is not None:
        raise ValueError(
            "a spin_axis array with axes given: the array decides the split and the axes "
            "would be dropped. Pass spin_axis='local' with the axes, or the array alone")
    vector = np.asarray(spin_axis, dtype=float)
    if np.any(np.linalg.norm(vector.reshape(-1, 3)[:, :2], axis=1) > 1e-10):
        raise ValueError(
            "a fixed spin axis with a part across z is refused for a spin spiral: the "
            "moment turns about z from one cell to the next, so the weight along a fixed "
            "transverse axis is not the same in every cell. Use spin_axis='local' (each "
            "atom along its own moment) or 'z'")
    return vector


def _unit_axes(axes, nat: int) -> np.ndarray:
    """``(nat, 3)`` unit vectors from a ``(3,)`` or ``(nat, 3)`` array."""
    axes = np.asarray(axes, dtype=float)
    if axes.shape == (3,):
        axes = np.tile(axes, (nat, 1))
    if axes.shape != (nat, 3):
        raise ValueError(f"axes has shape {axes.shape}; expected (3,) or ({nat}, 3)")
    norm = np.linalg.norm(axes, axis=1)
    if np.any(norm < 1e-12):
        raise ValueError("a spin axis of zero length")
    return axes / norm[:, None]


def axis_start_vectors(calculation, orbitals, channels, turned_axes):
    """``((nk, 2 nproj, ndim), labels)``: the start vectors ``v_+`` of every spatial orbital, then ``v_-``.

    ``orbitals`` is the start block ``(nk, natw, ndim)`` of the up/down columns
    (the spliced set of a spiral, after ``S^(-1/2)``), ``turned_axes`` the
    ``(nat, 3)`` unit axes in the frame turned by ``q . tau``. With ``theta``,
    ``phi`` the polar angles of the atom's axis and ``t = pi q . tau`` (``q``
    and ``tau`` crystal, ``tau`` the stored position),

        v_+ = cos(theta/2) e^{+i t} phi_up + sin(theta/2) e^{i (phi - t)} phi_dn,
        v_- = sin(theta/2) e^{+i t} phi_up - cos(theta/2) e^{i (phi - t)} phi_dn,

    the spinors along ``+a`` and ``-a`` with P203's turn on each column, so
    ``|<v_+-|psi>|^2 = (n +- a . s) / 2`` with ``s_x + i s_y = 2 conj(u') d'``,
    ``u' = e^{-i t} <phi_up|psi>``, ``d' = e^{+i t} <phi_dn|psi>``
    (:func:`~defuqumat.projwfc.projections.atomic_projections`' spin components).
    The labels are the up ones with ``s_z = None``. The coefficients are built
    host-side and cast to the orbitals' dtype.
    """
    from dataclasses import replace

    from defuqumat.projwfc.projections import spin_columns

    up, down = spin_columns(channels)
    atom = np.array([channels[i].atom for i in up])
    a = np.asarray(turned_axes, dtype=float)[atom]
    theta = np.arccos(np.clip(a[:, 2], -1.0, 1.0))
    phi = np.arctan2(a[:, 1], a[:, 0])
    system = calculation.system
    if calculation.spiral:
        q = np.asarray(system.spiral_q, dtype=float)
        tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)
        turn = math.pi * (tau[atom] @ q)
    else:
        turn = np.zeros(len(up))
    real = jnp.zeros((), orbitals.dtype).real.dtype

    def phase(magnitude, angle):
        return jax.lax.complex(jnp.asarray(magnitude * np.cos(angle), dtype=real),
                               jnp.asarray(magnitude * np.sin(angle), dtype=real))

    c, s = np.cos(0.5 * theta), np.sin(0.5 * theta)
    first = jnp.stack([phase(c, turn), phase(s, turn)])  # (2, nproj) on phi_up
    second = jnp.stack([phase(s, phi - turn), phase(-c, phi - turn)])  # on phi_dn
    orbitals = jnp.asarray(orbitals)
    starts = (first[None, :, :, None] * orbitals[:, None, up, :]
              + second[None, :, :, None] * orbitals[:, None, down, :])
    starts = starts.reshape((orbitals.shape[0], 2 * len(up), orbitals.shape[-1]))
    labels = tuple(replace(channels[i], index=j, s_z=None) for j, i in enumerate(up))
    return starts.astype(orbitals.dtype), labels


def point_vectors(hamiltonian, kcrystal, points, volume):
    """``(nk, np, ndim)``: ``exp(-i (k+G) . r) / sqrt(Omega)`` on each k's sphere.

    ``points`` in crystal coordinates. The Miller index of each plane wave is
    the box coordinate of its ``fft_index`` taken in ``(-n/2, n/2]``, which is
    the vector itself as long as the box holds the sphere. A spinor gets two
    vectors per point, up then down, ``(nk, 2 np, 2 npwx)``. A spin spiral's
    basis is the doubled list (``kcrystal`` then has ``2 nk`` rows, the basis
    k-points): the up vector is built on row ``ik`` at ``k + q/2`` and the down
    one on row ``nk + ik`` at ``k - q/2``, each on its own sphere (P206). The
    ``exp(-+ i pi q . r0)`` part of the phase is a global phase of each vector,
    which the trace does not see; the rows are what matter.
    """
    n1, n2, n3 = hamiltonian.grid
    index = np.asarray(hamiltonian.fft_index)
    a, b, c = index // (n2 * n3), (index // n3) % n2, index % n3
    miller = np.stack([np.where(a > n1 // 2, a - n1, a), np.where(b > n2 // 2, b - n2, b),
                       np.where(c > n3 // 2, c - n3, c)], axis=-1)  # (rows, npwx, 3)
    kcrystal = np.asarray(kcrystal)
    if kcrystal.shape[0] != index.shape[0]:
        raise ValueError(
            f"point_vectors takes one k-point per basis row: {kcrystal.shape[0]} k-points "
            f"for {index.shape[0]} rows (a spin spiral's basis is the doubled list)")
    frac = np.asarray(points, dtype=float)
    phase = 2.0 * math.pi * np.einsum("kgi,pi->kpg", miller + kcrystal[:, None, :], frac)
    vectors = np.exp(-1j * phase) / math.sqrt(volume)
    mask = np.asarray(hamiltonian.mask)[:, None, :]
    vectors = np.where(mask, vectors, 0.0)
    if hasattr(hamiltonian, "_as_state"):
        if getattr(hamiltonian, "spiral", False):
            nk = index.shape[0] // 2
            up, down = vectors[:nk], vectors[nk:]
        else:
            up = down = vectors
        vectors = np.concatenate([np.concatenate([up, np.zeros_like(up)], axis=-1),
                                  np.concatenate([np.zeros_like(down), down], axis=-1)],
                                 axis=1)
    return jnp.asarray(vectors, dtype=hamiltonian.dtype)


def run_kpm_ldos(system, pseudos, density, points, *,
                 broadening: float = DEFAULT_BROADENING, n_moments: int | None = None,
                 kernel: str = "jackson", emin=None, emax=None,
                 delta_e: float = DEFAULT_DELTA_E, reference_energy=None,
                 lanczos_steps: int = LANCZOS_STEPS, edge_margin: float = EDGE_MARGIN,
                 fermi_energy=None, k_batch="default", ns=None, tau=None, becsum=(),
                 field=None, field_scale=None, calculation=None,
                 result=None) -> KPMLocalDOS:
    """The local density of states at ``points`` (crystal coordinates, ``(np, 3)``), by Chebyshev moments.

    The other arguments are :func:`run_kpm_pdos`'. A wedge is replaced by the
    whole grid of the run: the LDOS at a point is not invariant under the group.
    ``result`` carries the states of an active ``lelfield``'s ``H_E``
    (:func:`~defuqumat.kpm.dos.run_kpm_dos`).
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_kpm_ldos")
    state = dict(ns=ns, tau=tau, becsum=becsum, field=field, field_scale=field_scale)
    calculation, hamiltonians, batch, interval = _common(
        system, pseudos, density, broadening, n_moments, kernel, emin, emax, delta_e,
        reference_energy, lanczos_steps, edge_margin, fermi_energy, k_batch, state,
        calculation, whole_grid=True, trace="ldos", result=result)
    centre, half, emin, emax, reference_energy, n_moments, broadening = interval
    points = np.atleast_2d(np.asarray(points, dtype=float))
    cell = calculation.system.cell
    # a spiral's basis rows are the doubled list, k + q/2 then k - q/2
    kset = calculation.basis_kpoints if calculation.spiral else calculation.system.kpoints
    kcrystal = np.asarray(kset.crystal(cell))
    vectors = point_vectors(hamiltonians[0], kcrystal, points, float(cell.volume))
    weights = np.asarray(calculation.system.kpoints.weights)
    moments = _given_moments(hamiltonians, vectors, centre, half, n_moments, weights, batch)
    if vectors.shape[1] == 2 * points.shape[0]:  # a spinor: up and down add
        moments = moments[:, :points.shape[0]] + moments[:, points.shape[0]:]
    energies = np.arange(emin, emax + 0.5 * delta_e, delta_e)
    ldos, _ = _evaluate(moments, kernel, n_moments, centre, half, energies)
    nspin = len(hamiltonians) if len(hamiltonians) == 2 else 1
    return KPMLocalDOS(energies=energies, ldos=ldos if nspin == 2 else ldos[0],
                       points=points, moments=moments, centre=centre, half_width=half,
                       kernel=kernel, n_moments=n_moments, broadening=broadening,
                       nspin=nspin, fermi_energy=fermi_energy)


@dataclass(frozen=True)
class KPMUnfoldedSpectrum:
    """``A(k_p, E)``: the spectral function of a supercell unfolded to primitive k-points.

    ``spectral`` is ``(nk, nE)``, or ``(2, nk, nE)`` for ``nspin = 2``, in states
    per Ry per spin channel at each primitive ``k_p`` (crystal coordinates of the
    primitive reciprocal lattice, ``kpoints``). In a crystal with the primitive
    period it is ``sum_n delta(E - e_n(k_p))`` broadened by the kernel; a defect
    or disorder broadens and shifts its weight. ``moments`` is ``(nspin, nk, N)``
    (the mean over the samples for a stochastic trace).
    """

    energies: np.ndarray
    spectral: np.ndarray
    kpoints: np.ndarray
    moments: np.ndarray
    centre: float
    half_width: float
    kernel: str
    n_moments: int
    broadening: float
    nspin: int
    trace: str
    subset_size: np.ndarray
    fermi_energy: float | None = None


def supercell_matrix(supercell_at, primitive_at) -> np.ndarray:
    """The integer ``M`` with ``A_super = M A_prim`` (rows are lattice vectors), or an error."""
    m = np.asarray(supercell_at, dtype=float) @ np.linalg.inv(np.asarray(primitive_at, dtype=float))
    rounded = np.rint(m)
    if np.max(np.abs(m - rounded)) > 1e-6:
        raise ValueError(
            "the cell is not a supercell of the primitive lattice given: A_super A_prim^-1 = "
            f"{np.round(m, 6).tolist()} is not an integer matrix")
    return rounded.astype(int)


def primitive_subset(hamiltonian, matrix) -> np.ndarray:
    """``(nk, ndim)``: which plane waves of each k's sphere are ``k_p + G_p``, ``G_p`` primitive.

    A supercell reciprocal vector with Miller indices ``m`` is a primitive one
    when ``M^-1 m`` is integer, since ``b_super_j . a_prim_i = 2 pi (M^-1)_ij``.
    The test is on Miller indices, never on cartesian lengths.
    """
    n1, n2, n3 = hamiltonian.grid
    index = np.asarray(hamiltonian.fft_index)
    a, b, c = index // (n2 * n3), (index // n3) % n2, index % n3
    miller = np.stack([np.where(a > n1 // 2, a - n1, a), np.where(b > n2 // 2, b - n2, b),
                       np.where(c > n3 // 2, c - n3, c)], axis=-1)
    prim = miller @ np.linalg.inv(matrix).T
    subset = np.all(np.abs(prim - np.rint(prim)) < 1e-8, axis=-1) & np.asarray(hamiltonian.mask)
    if hasattr(hamiltonian, "_as_state"):
        subset = np.concatenate([subset, subset], axis=-1)
    return subset


def run_kpm_unfolded(system, pseudos, density, primitive_lattice, kpoints, *,
                     trace: str = "exact", n_random: int = 8, seed: int = 0,
                     broadening: float = DEFAULT_BROADENING, n_moments: int | None = None,
                     kernel: str = "jackson", emin=None, emax=None,
                     delta_e: float = DEFAULT_DELTA_E, reference_energy=None,
                     lanczos_steps: int = LANCZOS_STEPS, edge_margin: float = EDGE_MARGIN,
                     fermi_energy=None, k_batch="default", ns=None, tau=None, becsum=(),
                     field=None, field_scale=None, calculation=None) -> KPMUnfoldedSpectrum:
    """The supercell's spectral function unfolded to primitive ``kpoints``, with no bands.

    ``primitive_lattice`` is ``(3, 3)``, the primitive lattice vectors as rows in
    bohr; the run's cell must be an integer supercell of it. ``kpoints`` is
    ``(nk, 3)`` in crystal coordinates of the primitive reciprocal lattice. The
    supercell Hamiltonian is taken at each ``k_p`` itself, and the trace runs over
    its plane waves ``k_p + G_p`` (``trace = "exact"``, one recursion each) or over
    random phases on them (``"stochastic"``, ``n_random`` vectors).
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_kpm_unfolded")
    from defuqumat.system.kpoints import KPoints, for_spin
    from defuqumat.workflows.nscf import threaded_calculation

    if trace not in ("exact", "stochastic"):
        raise ValueError(f"trace must be 'exact' or 'stochastic', got {trace!r}")
    if n_moments is not None and n_moments % 2:
        raise ValueError(f"n_moments must be even, got {n_moments}")
    calculation, system, _, k_batch = threaded_calculation(calculation, system, None, k_batch)
    if calculation is None:
        from defuqumat.scf.driver import Calculation

        calculation = Calculation(system, pseudos, k_batch=k_batch)
    if calculation.spiral:  # before ``at_kpoints``, which a spiral refuses for its basis
        raise NotImplementedError(SPIRAL_UNFOLDING_REFUSED)
    from defuqumat.kpm.dos import FIELD_UNFOLDING_REFUSED, field_is_active

    if field_is_active(calculation):  # before ``at_kpoints``, which keeps the old strings
        raise NotImplementedError(FIELD_UNFOLDING_REFUSED)
    cell = calculation.system.cell
    matrix = supercell_matrix(np.asarray(cell.at), primitive_lattice)
    kpoints = np.atleast_2d(np.asarray(kpoints, dtype=float))
    primitive_bg = 2.0 * math.pi * np.linalg.inv(np.asarray(primitive_lattice, dtype=float)).T
    kcart = kpoints @ primitive_bg  # 1/bohr
    path = KPoints.from_cartesian(kcart / float(cell.tpiba), np.ones(len(kpoints)))
    calculation = calculation.at_kpoints(for_spin(path, calculation.system.nspin))
    state = dict(ns=ns, tau=tau, becsum=becsum, field=field, field_scale=field_scale)
    calculation, hamiltonians, batch = kpm_setup(system, pseudos, density, k_batch=k_batch,
                                                 calculation=calculation, trace="unfolded",
                                                 **state)
    centre, half, emin, emax, reference_energy, n_moments, broadening = interval_and_moments(
        hamiltonians, batch, seed, lanczos_steps, edge_margin, emin, emax, reference_energy,
        fermi_energy, broadening, n_moments, kernel)
    subset = primitive_subset(hamiltonians[0], matrix)  # (nk, ndim)
    counts = subset.sum(axis=-1)
    nk, ndim = subset.shape
    if trace == "exact":
        # the indices of the unit vectors, built into vectors a k-chunk at a
        # time inside the recursion: the whole (nk, width, ndim) block was the
        # largest array of the route (audit 2026-11-15, ``kpm`` N2)
        width = int(counts.max())
        starts = np.full((nk, width), -1, dtype=np.int32)
        for ik in range(nk):
            columns = np.flatnonzero(subset[ik])
            starts[ik, :columns.size] = columns
        starts, kind = jnp.asarray(starts), "columns"
        scale = np.ones(nk)
    else:
        rng = np.random.default_rng(seed)
        angle = 2.0 * math.pi * rng.random((nk, n_random, ndim))
        starts = np.where(subset[:, None, :], np.exp(1j * angle), 0.0) / np.sqrt(
            counts)[:, None, None]
        starts, kind = jnp.asarray(starts, dtype=hamiltonians[0].dtype), "given"
        scale = counts / n_random
    key = jax.random.PRNGKey(0)
    moments = []
    for hamiltonian in hamiltonians:
        raw = np.asarray(chebyshev_moments(hamiltonian, centre, half, key, n_moments // 2 - 1,
                                           starts.shape[1], kind=kind, k_batch=batch,
                                           given=starts))
        check_moments(raw, centre, half)
        moments.append(raw.sum(axis=1) * scale[:, None])
    moments = np.stack(moments)  # (nspin, nk, N)
    energies = np.arange(emin, emax + 0.5 * delta_e, delta_e)
    spectral, _ = _evaluate(moments, kernel, n_moments, centre, half, energies)
    nspin = len(hamiltonians) if len(hamiltonians) == 2 else 1
    return KPMUnfoldedSpectrum(
        energies=energies, spectral=spectral if nspin == 2 else spectral[0], kpoints=kpoints,
        moments=moments, centre=centre, half_width=half, kernel=kernel, n_moments=n_moments,
        broadening=broadening, nspin=nspin, trace=trace, subset_size=counts,
        fermi_energy=fermi_energy)
