"""``run_stm``: a scanning-tunnelling image of a converged surface.

Elk's task 162 and QE's ``PP/src/stm.f90``, which compute the same thing two
ways round the same idea -- Tersoff-Hamann, in which the tunnelling current at
the tip is the sample's local density of states at the tip's position and at the
energy the bias selects. Both codes get there by rebuilding the density with
different occupations, and so does this: the physics is in
:mod:`defuqumat.stm.image`, and what is here is the part specific to a plane-wave
run -- which states are summed, on which k-set, and how a field on an FFT grid
is read on a plane that does not pass through its points.

**Nothing new is summed over bands.** The tunnelling weights go straight into
:meth:`~defuqumat.scf.driver.Calculation.density`, the same masked-weight call
:func:`defuqumat.workflows.sfac.run_structure_factors` makes for Elk's ``wsfac``
window, so the symmetrisation and the augmentation charge follow the weights
instead of being left behind -- which is one thing this has over ``stm.f90``,
whose sum is over ``|psi|^2`` alone and is therefore norm-conserving only.

**The plane is read exactly, not interpolated.** The tunnelling density is a
finite sum of plane waves, so its value at a point between grid points is that
sum evaluated there (:mod:`defuqumat.basis.sample`) rather than a spline through
neighbours. That matters for the one thing an STM image is about: the
corrugation in the vacuum is a small modulation on a quantity falling by orders
of magnitude across one grid spacing, and a trilinear interpolant of it carries
the grid's own periodicity as a false corrugation.

**A denser k-grid is usually wanted and is an NSCF run**, exactly as it is for a
density of states: a delta at the Fermi level on the SCF's own handful of
k-points is a sum over the few bands that happen to be near it. ``grid=``
re-solves the bands at fixed density and **recomputes the Fermi level there**,
because it is the level of that k-set that makes the cell neutral and the one
the delta has to sit on for the sum rule to hold; ``energy=`` overrides it.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np

from defuqumat.basis.builder import build_basis
from defuqumat.basis.fft import r_to_g
from defuqumat.basis.sample import sample_coefficients, sample_wavefunctions
from defuqumat.scf.driver import Calculation
from defuqumat.stm.image import (
    STMImage,
    constant_current_height,
    project_spin,
    tunnelling_weights,
)
from defuqumat.stm.spectrum import (
    STMSpectrum,
    accumulate_spectrum,
    spectrum_weights,
)
from defuqumat.stm.plane import PlotPlane, plot_plane
from defuqumat.workflows.nscf import (
    denser_grid, fixed_density_states, threaded_calculation,
)
from defuqumat.system.kpoints import is_reduced

__all__ = ["run_stm", "run_sts", "sample_spectrum",
           "refuse_an_ultracell_result"]

#: QE's ``stm.f90`` broadening for a run with no smearing of its own, in Ry.
INSULATOR_WIDTH = 1.0e-5


def run_stm(
    system,
    pseudos,
    result,
    *,
    height: float | None = None,
    axis: int = 2,
    plane: tuple | PlotPlane | None = None,
    shape: tuple[int, int] = (40, 40),
    mode: str = "constant-height",
    current: float | None = None,
    heights: tuple[float, float] | None = None,
    nheights: int = 60,
    spin=None,
    polarization: float = 1.0,
    bias: float | None = None,
    band_cutoff: float | None = None,
    energy: float | None = None,
    width: float | None = None,
    smearing: str = "gaussian",
    grid: tuple[int, int, int] | None = None,
    shift: tuple[int, int, int] | None = None,
    kpoints=None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    calculation=None,
) -> STMImage:
    """A Tersoff-Hamann STM image of a converged run.

    Args:
        system, pseudos: the run's :class:`~defuqumat.system.builder.System` and
            its pseudopotentials.
        result: the :class:`~defuqumat.scf.driver.SCFResult`. Its wavefunctions
            are needed, not only its density.
        height: crystal coordinate of the tip plane along ``axis`` -- the
            shortcut for a slab, spanning the whole surface cell. In
            constant-current mode it is where the scan starts, and the tip is
            withdrawn along ``+a_axis``, whatever the handedness of the cell.
        axis: which lattice vector ``height`` measures along, 0, 1 or 2.
            It describes the shortcut and nothing else: a scan takes its
            direction from the plane's own normal, so an explicit ``plane``
            need not be perpendicular to a lattice vector. Its normal is the
            cross product of its two edges, in the order given.
        plane: the general form, ``(origin, edge1, edge2)`` in crystal
            coordinates -- Elk's ``vclp2d`` -- or a
            :class:`~defuqumat.stm.plane.PlotPlane` already built. Mutually
            exclusive with ``height``.
        shape: the sampling, Elk's ``np2d``.
        mode: ``"constant-height"``, Elk's, or ``"constant-current"``.
        current: the set-point for constant-current, in the units of the
            tunnelling density -- 1/(bohr^3 Ry) at zero bias, electrons/bohr^3
            in a window.
        heights: ``(lo, hi)`` in **bohr** along the surface normal, measured
            from the plane, over which the tip is scanned. **Required in
            constant-current mode**: the scan has to end in the vacuum, before
            the next copy of the slab, and only the caller knows where that is
            (audit 2026-11-20c #9). A scan of one lattice period along the
            normal or more is refused, since its last plane is the first one
            again; a slab whose vacuum is thinner than the period shows the
            next surface coming the other way well before that.
        nheights: planes in the scan.
        spin: image one spin channel instead of the charge -- a magnetic tip.
            A cartesian 3-vector (the tip's moment direction), or ``"up"`` /
            ``"down"`` for a collinear run. ``None`` is the ordinary charge
            image. See :func:`defuqumat.stm.image.project_spin`.
        polarization: the tip's spin polarization in ``[-1, 1]``. ``1`` is a
            fully polarized tip, which makes the image a genuine spin channel.
        band_cutoff: drop states further than this many widths outside the
            window, ``stm.f90``'s fixed 3. Off by default; it is what makes an
            image reproduce ``pp.x`` bit for bit and it is an approximation.
        bias: the sample bias in Ry. ``None`` is Elk's zero-bias delta;
            a positive value images empty states between ``E`` and ``E + V``
            and a negative one the filled states below ``E``.
        energy: the energy the tip is tuned to, in Ry. Defaults to the Fermi
            level of the k-set actually used.
        width: the smeared delta's width in Ry. Defaults to the run's
            ``degauss``, and to ``1e-5`` for a run with none -- ``stm.f90``'s
            own choice for an insulator.
        smearing: which smeared delta. Gaussian whatever the run used; see
            :mod:`defuqumat.stm.image`.
        grid, shift, kpoints, nbnd, conv_thr: re-solve the bands at fixed
            density on a denser k-set first.
        k_batch: the k-axis batching dial.
        calculation: the SCF's own :class:`~defuqumat.scf.driver.Calculation`,
            used on its own k-set or moved to ``kpoints`` with ``at_kpoints``
            rather than a second one built beside it
            (:func:`~defuqumat.workflows.nscf.threaded_calculation`).

    Returns an :class:`~defuqumat.stm.image.STMImage`.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_stm")
    refuse_an_ultracell_result(
        result, "an STM image", "defuqumat.workflows.ultracell.run_ultracell_stm")
    if mode == "constant-current":
        _require_a_scan_range(heights)     # before the band solve, not after it
    _refuse_what_has_no_fermi_level(system, result, charge_image=spin is None,
                                    field_measured=True)
    # Gamma-only storage needs nothing here. The image is the tunnelling
    # density built by the calculation's own density routine, which on a half
    # sphere is ``sum_band``'s ``g_to_r_gamma`` (the SCF's), and it is sampled
    # from that density's coefficients on the dense set, which is never halved;
    # ``basis/sample.py``'s ``psi(r)`` is the spectrum's route, not this one.

    if kpoints is None and grid is not None:
        kpoints = denser_grid(system, grid, shift)

    # The caller's own calculation, when handed one, is used on its own k-set or
    # moved to ``kpoints`` rather than a second one built beside it
    # (``notes/GPU-MEMORY-NEXT.md`` item 20); ``resolve`` remembers which branch the
    # k-set asked for, since a moved calculation carries it and ``kpoints``
    # comes back ``None``.
    resolve = kpoints is not None
    calculation, system, kpoints, k_batch = threaded_calculation(
        calculation, system, kpoints, k_batch)
    if not resolve:
        if calculation is None:
            calculation = Calculation(system, pseudos, k_batch=k_batch)
        eigenvalues = np.asarray(result.eigenvalues_by_spin)
        wavefunctions = result.wavefunctions
        levels = {"fermi_energy": result.fermi_energy,
                  "homo": result.homo, "lumo": result.lumo}
    else:
        calculation, system, eigenvalues, wavefunctions = fixed_density_states(
            system, pseudos, result.density, kpoints, nbnd, conv_thr, k_batch,
            ns=getattr(result, "ns", None),
            tau=getattr(result, "tau", None),
            becsum=tuple(getattr(result, "becsum", ()) or ()),
            field=getattr(result, "magnetic_field", None),
            field_scale=getattr(result, "field_scale", None),
            calculation=calculation,
        )
        eigenvalues = np.asarray(eigenvalues)
        _, levels = calculation.occupations(eigenvalues)

    if wavefunctions is None:
        raise ValueError(
            "an STM image is built from the wavefunctions and this result "
            "carries none: run the SCF without discarding them, or pass a grid "
            "so the bands are re-solved"
        )

    energy = _tip_energy(energy, levels, bias)
    width = _tip_width(width, system)

    weights = tunnelling_weights(
        eigenvalues, np.asarray(calculation.system.kpoints.weights),
        energy=energy, width=width, smearing=smearing, bias=bias,
        band_cutoff=band_cutoff,
    )
    density = np.asarray(calculation.density(wavefunctions, weights))

    dense = build_basis(calculation.system).dense
    volume = float(calculation.system.cell.volume)
    # What the tip measures: the charge, or one spin channel of it. The
    # projection is linear, so doing it on the grid and doing it on the plane
    # are the same thing -- it is done here so that a constant-current scan has
    # a single scalar field to invert.
    if spin is None:
        field = density[0] + density[1] if density.shape[0] == 2 else density[0]
    else:
        field = project_spin(density, spin, polarization)
    integral = float(field.mean() * volume)

    geometry = _plane(calculation.system.cell, height, axis, plane, shape)
    coefficients = np.asarray(r_to_g(field, dense.fft_index))
    # A spiral's transverse pair is stored in the frame that turns with ``q``,
    # so its channels are not the laboratory ones and are not reported.
    channels = (np.asarray(r_to_g(density, dense.fft_index))
                if density.shape[0] > 1 and not calculation.spiral else None)

    if mode == "constant-height":
        values = sample_coefficients(coefficients, dense, geometry.flat())
        values = values.reshape(geometry.shape)
        by_spin = None if channels is None else sample_coefficients(
            channels, dense, geometry.flat()
        ).reshape((density.shape[0],) + geometry.shape)
        image = STMImage(values=values, plane=geometry, values_by_spin=by_spin)
    elif mode == "constant-current":
        if current is None:
            raise ValueError(
                "constant-current mode needs a set-point: pass current=, in "
                + ("1/(bohr^3 Ry)" if bias is None else "electrons/bohr^3")
            )
        image = _constant_current(
            lambda points: sample_coefficients(coefficients, dense, points),
            geometry, calculation.system.cell, current, heights, nheights,
        )
    else:
        raise ValueError(
            f"unknown mode {mode!r}: use 'constant-height' (Elk's) or "
            "'constant-current'"
        )

    image.density = density[0] if density.shape[0] == 1 else density
    image.mode = mode
    image.energy = float(energy)
    image.bias = None if bias is None else float(bias)
    image.width = float(width)
    image.smearing = smearing
    image.spin = None if spin is None else (
        spin if isinstance(spin, str) else tuple(float(c) for c in np.ravel(spin)))
    image.polarization = float(polarization)
    image.integral = integral
    image.grid = None if grid is None else tuple(int(n) for n in grid)
    image.field_scale = _applied_field_scale(result)
    return image


def run_sts(
    system,
    pseudos,
    result,
    *,
    energies=None,
    height: float | None = None,
    axis: int = 2,
    plane: tuple | PlotPlane | None = None,
    shape: tuple[int, int] | None = None,
    tip=None,
    spin=None,
    polarization: float = 1.0,
    bias: float | None = None,
    band_cutoff: float | None = None,
    width: float | None = None,
    smearing: str = "gaussian",
    mode: str = "constant-height",
    grid=None,
    shift=None,
    kpoints=None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    calculation=None,
    states=None,
) -> STMSpectrum:
    """``dI/dV(r, V)``: a tunnelling spectrum at a point, a line or a plane.

    :func:`run_stm` gives the local density of states at one tip energy, which
    is one picture at one bias. This is the other section of the same function,
    the curve at one place over many biases, which is what scanning tunnelling
    spectroscopy measures and what resolves a gap, a band edge or a defect state
    where an image only shows where the charge is.

    Args:
        system, pseudos, result: as :func:`run_stm`.
        energies: ``(nE,)`` the tip energies in Ry, ``E_F + V``. There is no
            default: the axis *is* the measurement, and a range has no natural
            width.
        tip: ``(npoints, 3)`` crystal coordinates of the tip, the usual form of
            this quantity -- one point is a spectrum and a row of them is a line
            cut. Mutually exclusive with ``height``/``plane``.
        height, axis, plane, shape: a whole plane instead, giving a map at
            every energy. ``shape`` defaults to a coarse ``(24, 24)``, because
            a spectrum over a fine map is a large array rather than a slow one.
        spin, polarization: a magnetic tip, exactly :func:`run_stm`'s.
        bias: refused here. An energy axis is the derivative of the window, so
            the window is :attr:`~defuqumat.stm.spectrum.STMSpectrum.current`.
        band_cutoff, width, smearing: the smeared delta, as in :func:`run_stm`.
        mode: ``"constant-height"`` only; a constant-current spectrum moves the
            tip as the bias is swept and is a different experiment.
        grid, shift, kpoints, nbnd, conv_thr: re-solve the bands at fixed
            density on a **complete** k-set first, which a spectrum wants more
            than an image does -- every feature in a dI/dV curve is a band edge,
            and a handful of k-points puts edges where the k-set happens to have
            states. It is :func:`~defuqumat.workflows.transport.whole_grid` rather
            than :func:`~defuqumat.workflows.nscf.denser_grid`, for the reason the
            wedge is refused below.
        k_batch: the k-axis batching dial, for the band solve.
        calculation: the SCF's own :class:`~defuqumat.scf.driver.Calculation`,
            used on its own k-set or moved to ``kpoints`` with ``at_kpoints``
            rather than a second one built beside it
            (:func:`~defuqumat.workflows.nscf.threaded_calculation`).
        states: a :class:`~defuqumat.workflows.transport.WholeGridStates` from
            :func:`~defuqumat.workflows.transport.whole_grid_states`, so several
            tips, heights or energy axes cost one band solve. With it, ``grid``,
            ``shift`` and ``kpoints`` are refused and ``nbnd``, ``conv_thr`` and
            ``k_batch`` are not read.

    Returns an :class:`~defuqumat.stm.spectrum.STMSpectrum`.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_sts")
    refuse_an_ultracell_result(
        result, "a tunnelling spectrum",
        "defuqumat.workflows.ultracell.run_ultracell_sts")
    _refuse_what_has_no_fermi_level(system, result, field_measured=True)
    _refuse_a_window_under_an_axis(bias, mode)

    from defuqumat.workflows.transport import (
        _geometry, _refuse_an_augmented_plane, _tip_points, states_or_solve,
    )

    states = states_or_solve(
        states, system, pseudos, result, grid=grid, shift=shift, kpoints=kpoints,
        nbnd=nbnd, conv_thr=conv_thr, k_batch=k_batch, calculation=calculation,
        what="a tunnelling spectrum")
    calculation, eigenvalues, wavefunctions = (
        states.calculation, states.eigenvalues, states.wavefunctions)
    levels, grid = states.levels, states.grid

    group = _refuse_a_reduced_k_set(calculation.system, pseudos)
    axis_energies, fermi = _spectrum_energies(energies, levels)
    width = _tip_width(width, system)
    used = calculation.system
    geometry, points = _tip_points(used.cell, height, axis, plane,
                                   shape or (24, 24), tip)
    _refuse_an_augmented_plane(
        used, pseudos, axis, np.unique(np.round(points[:, axis], 10)),
        "a tunnelling spectrum's tip")
    sampled_at, nop = (points, 1) if group is None else _tip_orbit(group, points)
    channels, dos = sample_spectrum(
        _geometry(calculation), wavefunctions, eigenvalues, sampled_at,
        energies=axis_energies, width=width, smearing=smearing, bias=bias,
        band_cutoff=band_cutoff, nspin_mag=int(used.nspin_mag),
    )
    if nop > 1:
        # The wedge's spectrum averaged over the tip's images: the whole zone's.
        channels = channels.reshape(channels.shape[:2] + (nop, -1))
        if channels.shape[0] == 4:
            channels = _turned_back(group, channels)
        channels = channels.mean(axis=2)
    spectrum = _finish_spectrum(
        channels, dos, axis_energies, points, geometry, spin, polarization,
        width=width, smearing=smearing, bias=bias, fermi=fermi,
        grid=grid, supercell=None,
    )
    spectrum.field_scale = _applied_field_scale(result)
    return spectrum


def _finish_spectrum(channels, dos, energies, points, geometry, spin,
                     polarization, *, width, smearing, bias, fermi, grid=None,
                     supercell=None):
    """The spin projection, the sum rule and the shape, for either route.

    **The integral is exact rather than sampled**, which is the one place the
    spectrum differs from the image: an image integrates its own field over the
    grid, and here there is no field, only its value at the tip points. What
    there is instead is orthonormality -- every state integrates to 1 over the
    cell it is normalised in -- so the integral of ``dI/dV`` over that cell is
    the sum of the weights, exactly. It is bookkeeping and not a measurement,
    and what measures it is the test against ``compute_dos``.

    **It is the charge's integral whatever the tip is**, and that is a real
    limitation rather than a convention: a polarized tip's own field integrates
    to ``[D(E) + P n.M(E)]/2``, and while the collinear ``M`` is a difference of
    two weight sums, the transverse one is a spin expectation value and no sum
    of weights gives it. One quantity that is exact in every regime is better
    than one that is exact in two of the three.
    """
    cells = 1 if supercell is None else int(np.prod(supercell))
    if spin is None:
        values = (channels[0] + channels[1] if channels.shape[0] == 2
                  else channels[0])
    else:
        values = project_spin(channels, spin, polarization)
    shaped = geometry.shape if geometry is not None else (points.shape[0],)
    by_spin = (None if channels.shape[0] == 1 else
               channels.reshape(channels.shape[:2] + shaped))
    return STMSpectrum(
        values=values.reshape((values.shape[0],) + shaped),
        energies=np.asarray(energies, dtype=float),
        points=points,
        plane=geometry,
        values_by_spin=by_spin,
        integral=np.asarray(dos, dtype=float) / cells,
        spin=None if spin is None else (
            spin if isinstance(spin, str)
            else tuple(float(c) for c in np.ravel(spin))),
        polarization=float(polarization),
        width=float(width),
        smearing=smearing,
        bias=None if bias is None else float(bias),
        fermi_energy=None if fermi is None else float(fermi),
        supercell=supercell,
        notes={"grid": None if grid is None else tuple(int(n) for n in grid),
               "cells": cells},
    )


# --------------------------------------------------------------------------
# the spectrum: the same sum, sectioned the other way
# --------------------------------------------------------------------------


def sample_spectrum(geometry, wavefunctions, eigenvalues, points, *,
                    energies, width, smearing="gaussian", bias=None,
                    band_cutoff=None, nspin_mag=1):
    """``(nspin_mag, nE, npoints)``: dI/dV at every point and every energy.

    The counterpart of :func:`defuqumat.workflows.transport._assemble`, and it
    takes the same bundle for the same reason -- an ordinary run and an
    ultracell (``PLAN.md`` P89) differ only in which sphere, cell and k-points
    the bands live on, and neither this contraction nor the sampler has to know
    which it was handed.

    **The states are sampled once and the energy axis is a matrix product.**
    ``psi_n(r)`` does not depend on the energy, so what depends on it is the
    per-state weight alone: sampling is ``nk nbnd npoints npw`` and is paid
    once, and each energy after that costs one ``(nE, nbnd) x (nbnd, npoints)``
    contraction. That is the whole reason a spectrum is not a loop over
    :func:`run_stm`, which would rebuild the density from every state at every
    energy.

    Args:
        geometry: the sphere, the cell and the k-points
            (:class:`~defuqumat.transport.green.TransportGeometry`).
        wavefunctions: indexable as ``[ispin, ik]``, giving
            ``(nbnd, npol npwx)`` -- an array, or an
            :class:`~defuqumat.ultracell.states.UltracellStates`.
        eigenvalues: ``(nspin, nk, nbnd)`` in Ry.
        points: ``(npoints, 3)`` crystal coordinates of the tip, in the basis
            of ``geometry.cell``.
        nspin_mag: 1 for a charge alone, 2 for the two collinear channels, 4
            for ``(n, m_x, m_y, m_z)``.

    **There is no k dial here and there is nothing for one to bound**, which is
    the difference from :func:`~defuqumat.workflows.transport._assemble`: that
    one holds ``(npol, nk, nbnd, npoints)`` amplitudes at once because the
    contraction needs a whole chunk of them together, and each k-point here is
    sampled and added straight into the total, so the peak is one k-point's
    ``(nbnd, npol, npoints)`` complex whatever is asked. On an ultracell the
    larger term is the state block itself, ``N^2 nbnd npwx npol`` complex
    (:class:`~defuqumat.ultracell.states.UltracellStates`), and it is also per
    ``k0``.

    The volume the states are normalised over is ``geometry.cell``'s, so an
    ultracell's weights go in **undivided**: the ``N`` sits in ``Omega_u``
    there, where the density route puts it in the occupations instead
    (:class:`~defuqumat.ultracell.states.UltracellStates`).

    Returns ``(channels, dos)`` -- the spectrum and ``D(E)`` of the states it
    was summed from, in states/Ry over the whole of ``geometry.cell``.
    """
    miller = np.asarray(geometry.miller)
    mask = np.asarray(geometry.mask)
    kcrystal = np.asarray(geometry.kcrystal)
    kweights = np.asarray(geometry.kweights, dtype=float)
    volume = geometry.volume
    npol = int(geometry.npol)
    npwx = geometry.npwx

    eigenvalues = np.asarray(eigenvalues, dtype=float)
    nspin, nk, nbnd = eigenvalues.shape
    weights = spectrum_weights(eigenvalues, kweights, energies, width=width,
                               smearing=smearing, bias=bias,
                               band_cutoff=band_cutoff)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    total = np.zeros((int(nspin_mag), weights.shape[0], points.shape[0]))
    # ``D(E)`` of these states, which is what the spectrum integrates to over
    # the cell the states are normalised in -- exactly, by orthonormality, so
    # it is carried out of here rather than sampled back.
    density_of_states = weights.reshape(weights.shape[0], -1).sum(axis=1)

    # A collinear run is two independent channels and a spinor state carries
    # every component itself, which is the one structural difference between
    # the two and the same split ``ultracell_band_density`` makes.
    channels = None if npol == 2 else (None if int(nspin_mag) == 1 else 0)
    for ispin in range(nspin):
        channel = None if channels is None else ispin
        for ik in range(nk):
            block = np.asarray(wavefunctions[ispin, ik])
            sampled = sample_wavefunctions(
                block.reshape((nbnd, npol, npwx)), miller[ik],
                kcrystal[ik], points, volume, mask=mask[ik],
            )
            accumulate_spectrum(total, weights[:, ispin, ik], sampled,
                                channel=channel, nspin_mag=int(nspin_mag))
    return total, density_of_states


def _spectrum_energies(energies, levels):
    """The axis, and the zero the bias is measured from.

    **A spectrum needs that zero where an image does not**, which is the one
    thing here that is not shared with :func:`run_stm`: an image is taken at an
    energy and reports it, while ``dI/dV`` is plotted against a *bias* and
    ``I(V)`` is integrated outwards from ``V = 0``, so a spectrum with no zero
    has an axis with no origin and a current that starts nowhere. The zero is
    the Fermi level, and for a fixed-occupation run it is the middle of the gap
    -- the same fallback :func:`_tip_energy` and
    :func:`defuqumat.workflows.transport._energies` already take, said once here
    so that a run without a Fermi level gets a defined ``V = 0`` rather than
    0 Ry, which is a point in the middle of the valence band and is where an
    unset reference silently puts it.
    """
    if energies is None:
        raise ValueError(
            "a tunnelling spectrum needs an energy axis and there is no "
            "default width for one: pass energies= in Ry, usually the Fermi "
            "level plus a range of biases. An image at one energy is run_stm"
        )
    axis = np.atleast_1d(np.asarray(energies, dtype=float))
    if axis.ndim != 1 or axis.size == 0:
        raise ValueError(
            f"the energies are a one-dimensional axis, got shape {axis.shape}")

    fermi = levels.get("fermi_energy")
    if fermi is not None:
        return axis, float(fermi)
    homo, lumo = levels.get("homo"), levels.get("lumo")
    if homo is None or lumo is None:
        warnings.warn(
            "this run has no Fermi level and no gap to put one in, so the "
            "spectrum carries no zero of bias: STMSpectrum.bias_axis is then "
            "the energies themselves and STMSpectrum.current is refused. Pass "
            "energies= measured from wherever the tip is referenced",
            stacklevel=3,
        )
        return axis, None
    midgap = 0.5 * (float(homo) + float(lumo))
    warnings.warn(
        "this run has fixed occupations, so there is no Fermi level: the zero "
        f"of the bias axis is the middle of the gap, {midgap:.4f} Ry, which is "
        "stm.f90's own rule. Every dI/dV value is unaffected -- it is the bias "
        "axis and the current that are measured from it",
        stacklevel=3,
    )
    return axis, midgap


def _refuse_a_reduced_k_set(system, pseudos=None):
    """The group a wedge's spectrum is completed with, or ``None`` on a whole set.

    A wedge sum of ``|psi_k(r)|^2`` is not the local density of states: the
    amplitude route adds it point by point, where :func:`run_stm` goes through
    :meth:`~defuqumat.scf.driver.Calculation.density`, which symmetrises. **This
    was a refusal**, and the escape it named was a re-solve on the whole grid.
    The completion is cheaper than that and exact: the density of states at a
    point is a scalar field, and ``|psi_{gk}(r)|^2 = |psi_k(g^-1 r)|^2`` for an
    operation ``g`` of the group the wedge was cut with, so the whole zone's
    spectrum at ``r`` is the wedge's averaged over the images ``g(r)`` of the
    tip (:func:`_tip_orbit`). Time reversal leaves ``|psi|^2`` where it was, so
    its copy of the group adds no point.

    **A spinor with a moment** (``nspin_mag = 4``, a magnetic group) is
    completed the same way, with two differences (``notes/incompat/magwedge.md``):
    the operations carrying time reversal have spatial parts the unitary half
    does not have, so their images of the tip are taken too; and the three
    magnetization channels are an axial vector field, ``m_{gk}(r) = d_g R_g
    m_k(g^-1 r)`` with ``d_g = det(R_g) (-1)^t_rev``, so the value read at the
    image ``g(r)`` is turned back by ``d_g R_g^T`` before the average.

    **A collinear** ``nspin = 2`` **run** is two scalar channels, each completed
    over the tip images as the charge is; measured on a three-hydrogen chain
    polarized by ``B_field(3) = 0.03`` (0.25 mu_B, ``C4v`` with time reversal, 15
    of 32 points), 3.5e-9 and 2.8e-9 on the two channels.

    **A spinor without a moment** (``nspin_mag = 1``) is the charge alone,
    completed over the tip images as an ``nspin = 1`` run is, the time-reversed
    copy of the group adding no point. Measured on norm-conserving datasets
    against the whole unshifted grid (``notes/incompat/magwedge.md``,
    "Verification"): bcc Nb (``Nb.rel-pbe-nc-sg15``, 30 Ry, 8 of 64 points, 96
    operations) 1.1e-9, the tip alone 0.93 off; trigonal Se (7 of 27 points, 12
    operations) 3.2e-8, the tip alone 0.74 off.

    What is still refused: :func:`~defuqumat.system.wedge.wedge_group`'s (a set
    the group does not unfold uniformly, a reduced set on a ``nosym`` run), and
    a spinor wedge without a moment on an ultrasoft or PAW dataset, or when
    ``pseudos`` is not given, which reaches the same completion with no number
    behind it. ``pseudos`` is optional for that reason: a caller that does not
    pass it gets the refusal.

    The wedge test underneath is :func:`~defuqumat.system.kpoints.is_reduced`:
    the flag :meth:`KPoints.automatic` records with the weight spread as a
    fallback, which matters because the spread alone is exactly zero on a
    symmetry-reduced *shifted* Monkhorst-Pack grid whenever the group acts
    freely on it -- 32 of 64 points at ``ptp(weights) = 0`` on the ordinary
    ``4 4 4 1 1 1``.
    """
    from defuqumat.system.wedge import wedge_group

    spinor = bool(getattr(system, "noncolin", False))
    without_a_moment = spinor and int(getattr(system, "nspin_mag", 1)) != 4
    norm_conserving = pseudos is not None and all(
        getattr(p, "augmentation", None) is None and getattr(p, "paw", None) is None
        for p in pseudos)
    if is_reduced(system.kpoints) and without_a_moment and not norm_conserving:
        raise NotImplementedError(
            "a tunnelling spectrum on a symmetry-reduced k-set of a spinor run "
            "without a moment is measured for norm-conserving datasets (bcc Nb, "
            "trigonal Se) against their whole grids: a non-magnetic spinor wedge "
            "on an ultrasoft or PAW dataset, or with no datasets given to tell, "
            "has not been checked. Pass grid= to re-solve on the whole grid, or "
            "run with nosym = .true."
        )
    return wedge_group(system, quantity="a tunnelling spectrum", magnetic=True)


def _tip_orbit(group, points):
    """``(nop * npoints, 3)``: every image ``c M + t`` of the tip, operation-major.

    :class:`~defuqumat.system.symmetry.Symmetries`'s convention for a position in
    crystal coordinates. Each spatial operation is taken once: the time-reversed
    copy of a non-magnetic group is the same points again, while a magnetic
    group's anti-unitary operations are spatial operations of their own and are
    kept (:func:`_refuse_a_reduced_k_set`).
    """
    keep = _spatial_operations(group)
    rotations = np.asarray(group.crystal)[keep]
    shifts = np.asarray(group.translations)[keep]
    images = np.einsum("pi,sij->spj", points, rotations) + shifts[:, None, :]
    return images.reshape(-1, 3), int(rotations.shape[0])


def _spatial_operations(group) -> np.ndarray:
    """The index of the first operation with each ``(M, t)``, in group order."""
    seen, keep = set(), []
    for index, (rotation, shift) in enumerate(zip(np.asarray(group.crystal),
                                                  np.asarray(group.translations))):
        key = (tuple(np.round(rotation, 8).ravel()),
               tuple(np.round(np.mod(shift, 1.0), 8) % 1.0))
        if key not in seen:
            seen.add(key)
            keep.append(index)
    return np.asarray(keep, dtype=int)


def _turned_back(group, channels):
    """``(n, m_x, m_y, m_z)`` read at the tip's images, each turned back.

    ``channels`` is ``(4, nE, nop, npoints)``, operation-major as
    :func:`_tip_orbit` lays it out. The charge is a scalar and is left; the
    magnetization read at ``g(r)`` is ``d_g R_g m(r)`` of the image state, so
    ``d_g R_g^T`` takes it back to the frame of ``r``, with ``d_g = det(R_g)``
    and a further minus sign where ``g`` carries time reversal.
    """
    keep = _spatial_operations(group)
    rotations = np.asarray(group.rotations, dtype=float)[keep]
    signs = (np.sign(np.linalg.det(rotations))
             * np.where(np.asarray(group.antiunitary)[keep], -1.0, 1.0))
    turned = np.array(channels, copy=True)
    turned[1:] = np.einsum("s,sji,jesp->iesp", signs, rotations, channels[1:])
    return turned


def _refuse_a_window_under_an_axis(bias, mode):
    """Two knobs an energy axis turns into a different experiment."""
    if bias is not None:
        raise ValueError(
            "bias= integrates the states in a window and an energy axis is "
            "the derivative of exactly that integral, so asking for both is "
            "asking for I(V) twice: run without bias= and read "
            "STMSpectrum.current, which is the same window count and is "
            "carried rather than recomputed"
        )
    if mode != "constant-height":
        raise NotImplementedError(
            f"a spectrum in {mode!r} mode is refused: a constant-current "
            "spectrum re-inverts the scan at every energy, which is a "
            "different experiment (the tip moves as the bias is swept) and a "
            "different cost. Take the spectrum at fixed height, which is what "
            "dI/dV spectroscopy is"
        )


# --------------------------------------------------------------------------
# the plane, and the scan built out of it
# --------------------------------------------------------------------------


def _plane(cell, height, axis, plane, shape, span=(1.0, 1.0, 1.0)):
    """Either the ``height`` shortcut or Elk's three corners.

    ``span`` is how far the shortcut's plane reaches along each lattice vector,
    in crystal coordinates. One cell everywhere is an ordinary surface image;
    an ultracell image spans ``n_i``, because the modulation is the thing being
    looked at (:func:`defuqumat.workflows.ultracell.run_ultracell_stm`).
    """
    if isinstance(plane, PlotPlane):
        return plane
    if plane is not None:
        if height is not None:
            raise ValueError(
                "height= and plane= are two ways of saying the same thing: "
                "pass one. height is the surface-cell plane at that crystal "
                "coordinate; plane is Elk's three corners"
            )
        origin, edge1, edge2 = plane
        return plot_plane(cell, origin, edge1, edge2, shape)
    if height is None:
        raise ValueError(
            "an STM image needs a plane: pass height= (the crystal coordinate "
            "of the tip plane above the slab) or plane= (Elk's three corners)"
        )
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
    origin = np.zeros(3)
    origin[axis] = float(height)
    first, second = [i for i in (0, 1, 2) if i != axis]
    edge1, edge2 = origin.copy(), origin.copy()
    edge1[first] = float(span[first])
    edge2[second] = float(span[second])
    geometry = plot_plane(cell, origin, edge1, edge2, shape)
    # **The shortcut's normal points along +a_axis**, the way a tip is
    # withdrawn from a slab below it. ``plot_plane``'s normal is the cross
    # product of the edges in this order, which is +a1 and +a3 for axis 0 and 2
    # in a right-handed cell but -a2 for axis 1, and every axis turns over in
    # a left-handed cell; a constant-current scan along it walks into the slab
    # (audit 2026-11-20c #10). Only the normal is turned, so the points and the
    # layout of the image stay as they were. An explicit ``plane=`` keeps the
    # normal its corners give.
    at = np.asarray(cell.at, dtype=float)
    normal = np.asarray(geometry.normal, dtype=float)
    if float(normal @ at @ at[axis]) < 0.0:
        geometry = dataclasses.replace(geometry, normal=-normal)
    return geometry


def _constant_current(sample, geometry, cell, current, heights, nheights):
    """Scan the plane outwards and invert for the height at the set-point.

    ``sample`` takes ``(np, 3)`` crystal coordinates of ``cell`` and returns the
    tunnelling density there. It is a callable rather than the pair
    ``(coefficients, G-set)`` because an ultracell image samples the same field
    on the ultracell's own ``G + Q`` set and in its own coordinates, and
    everything else about the scan -- how far the tip may be withdrawn, where
    the set-point is crossed -- is a statement about the cell it is scanning
    over.
    """
    at = np.asarray(cell.at, dtype=float)
    normal = np.asarray(geometry.normal, dtype=float)
    # The scan coordinate is bohr along the surface normal, so the corrugation
    # is a length rather than a fraction of a cell nobody thinks in.
    # How far the tip can be withdrawn before it meets the periodic image of
    # the surface: the shortest lattice period along the plane's own normal,
    # which is the plane's property and not the ``axis`` argument's -- an
    # explicit ``plane=`` need not be perpendicular to a lattice vector at all.
    projections = np.abs(at @ (normal @ at))
    moving = projections[projections > 1.0e-8]
    reach = float(moving.min()) if moving.size else float(projections.max())
    _require_a_scan_range(heights)
    lo, hi = float(heights[0]), float(heights[1])
    if not hi > lo:
        raise ValueError(f"the scan must have hi > lo, got {heights}")
    if int(nheights) < 2:
        raise ValueError(f"a scan needs at least two planes, got {nheights}")
    # ``>=``: a scan of exactly one period ends on the periodic image of the
    # plane it started from, so its last plane is its first one again
    # (audit 2026-11-20c #9).
    if hi - lo >= reach - 1.0e-8:
        # **The tunnelling density is periodic and a long scan finds the next
        # slab.** Withdrawing the tip past the cell brings it up underneath the
        # image of the surface it started on, where the density rises again --
        # so the outermost crossing is the wrong one, or there is none at all
        # and the pixel comes back ``nan``. It is silent and it looks like a
        # set-point that is merely too low.
        raise ValueError(
            f"the scan spans {hi - lo:.3f} bohr and the cell is only "
            f"{reach:.3f} bohr along this normal: at that distance the tip is "
            "back on the periodic image of the plane it started from, and "
            "before it the density of the next copy of the surface rises again"
        )

    scan = np.linspace(lo, hi, int(nheights))
    points = np.concatenate([geometry.offset(z * normal).flat() for z in scan])
    values = sample(points)
    values = values.reshape((scan.shape[0],) + geometry.shape)

    corrugation = constant_current_height(scan, values, current)
    missed = int(np.isnan(corrugation).sum())
    if missed:
        warnings.warn(
            f"{missed} of {corrugation.size} points never cross the set-point "
            f"{current:g} inside the scan and come back nan: the tunnelling "
            "density is below it everywhere there (raise the set-point or "
            "start closer in), or above it everywhere (lower it)",
            stacklevel=3,
        )
    return STMImage(
        values=np.full(geometry.shape, float(current)),
        plane=geometry,
        heights=corrugation,
        heights_bohr=corrugation,
    )


def _require_a_scan_range(heights):
    """A constant-current scan is told how far the tip may be withdrawn.

    **No default is safe.** The scan has to end in the vacuum, before the next
    copy of the slab, and that depends on where the slab and the tip plane
    are, which the scan does not know. One lattice period, the old default,
    ends on the periodic image of the plane it started from, so every pixel
    came back ``nan`` or one period too high; half a period still ends inside
    the next copy of a graphite bilayer with 13 bohr of vacuum and the tip
    3.5 bohr above it (audit 2026-11-20c #9).
    """
    if heights is None:
        raise ValueError(
            "a constant-current scan needs heights=(lo, hi), in bohr along the "
            "plane's normal from the tip plane: the scan has to end in the "
            "vacuum, before the next copy of the slab, and the code does not "
            "know where the vacuum is. For a tip that starts near the surface, "
            "the vacuum midpoint is a good upper end"
        )


# --------------------------------------------------------------------------
# what the image needs from the run, and what it refuses
# --------------------------------------------------------------------------


def _tip_energy(energy, levels, bias):
    """The energy the delta or the window edge sits at, in Ry."""
    if energy is not None:
        return float(energy)
    fermi = levels.get("fermi_energy")
    if fermi is not None:
        return float(fermi)
    homo, lumo = levels.get("homo"), levels.get("lumo")
    if homo is None:
        raise ValueError(
            "this run has no Fermi level and no HOMO to put the tip at: pass "
            "energy= in Ry"
        )
    if lumo is None:
        raise ValueError(
            "this run fills every band it has, so there is no gap to place a "
            "tip energy in: add empty bands (nbnd), or pass energy= in Ry"
        )
    midgap = 0.5 * (float(homo) + float(lumo))
    if bias is None:
        warnings.warn(
            "a zero-bias image of a gapped run is identically zero: the delta "
            f"sits at midgap ({midgap:.4f} Ry) where there are no states. Pass "
            "bias= to image the states on one side of the gap, which is what "
            "an experiment does",
            stacklevel=3,
        )
    else:
        warnings.warn(
            "this run has fixed occupations, so there is no Fermi level: the "
            f"tip energy is the middle of the gap, {midgap:.4f} Ry, which is "
            "stm.f90's own rule",
            stacklevel=3,
        )
    return midgap


def _applied_field_scale(result):
    """``None`` for a run with no applied field, else the ``field_scale`` it
    ended with, so that an image or a spectrum of a sample in a field says it
    is one rather than being read as the field-free one."""
    if getattr(result, "magnetic_field", None) is None:
        return None
    return float(getattr(result, "field_scale", 1.0))


def _tip_width(width, system):
    if width is not None:
        if not width > 0.0:
            raise ValueError(f"the smearing width must be positive, got {width}")
        return float(width)
    degauss = float(getattr(system, "degauss", 0.0) or 0.0)
    return degauss if degauss > 0.0 else INSULATOR_WIDTH


def refuse_an_ultracell_result(result, quantity: str, instead: str):
    """An ultracell result is not a ground state and says so by name.

    It has no wavefunctions on the unit cell's spheres and no eigenvalues on its
    k-set -- its states live on the ultracell's own sphere at ``k0``
    (:mod:`defuqumat.ultracell.states`) -- so what would otherwise happen here is
    an ``AttributeError`` three lines in, which says nothing about why. The
    quantity itself exists and is one function away, which is what the message
    is for.
    """
    if getattr(result, "ultracell", None) is None:
        return
    raise NotImplementedError(
        f"{quantity} of an ultracell is {instead}, not this: an "
        "UltracellResult carries states on the ultracell's own plane-wave "
        "sphere at k0 rather than wavefunctions on the unit cell's, so nothing "
        "here can read it. Pass the unit cell's own SCF result to image the "
        "unmodulated crystal"
    )


def _refuse_what_has_no_fermi_level(system, result, charge_image: bool = False,
                                    field_measured: bool = False):
    """The combinations whose energy selection is not one number.

    Every one of them is a statement about what "the states at the tip energy"
    means, not about the plane or the sampling -- except the spiral's, which is
    about what can be put on one cell's plane. ``charge_image`` is
    :func:`run_stm` without a ``spin``: the charge of a spin spiral,
    ``|U_up|^2 + |U_dn|^2``, is lattice periodic, and the tip-energy density
    :meth:`~defuqumat.scf.driver.Calculation.density` builds from the two
    spheres is exactly it, so that image is computed.
    """
    if getattr(system, "spiral_q", None) is not None and not charge_image:
        raise NotImplementedError(
            "a spin-resolved STM image, a tunnelling spectrum or a tunnelling "
            "map of a spin spiral is refused: the charge image is computed (its "
            "|psi(r)|^2 = |U_up|^2 + |U_dn|^2 is lattice periodic), but the "
            "laboratory transverse moment turns by q . R from cell to cell, so "
            "a spin projection is not a function on one cell's plane; and the "
            "spectrum and the maps sample psi(r) on one k + G list, where a "
            "spiral's components are on k + q/2 + G and k - q/2 + G"
        )
    if getattr(result, "fermi_energy_up", None) is not None:
        raise NotImplementedError(
            "an STM image with a constrained tot_magnetization is refused: the "
            "two channels have their own Fermi levels and a tip sees one "
            "energy. Pass energy= only if the two levels are known to coincide"
        )
    # An applied field (I118). The field's *energy* is outside the reported
    # total, by QE's and Elk's convention, but nothing here reads the total:
    # the eigenvalues, the wavefunctions and the Fermi level are those of the
    # Hamiltonian with the field in it (``add_bfield`` sits inside
    # ``v_of_rho``), and the occupations count the electrons on them, so the
    # tip at that level sees the sample in the field -- which is what an STM in
    # a field measures. The re-solve on a denser k-set takes the pair
    # ``(magnetic_field, field_scale)`` the SCF ended with. Measured for the
    # image and the spectrum (``field_measured``), on the collinear and the
    # noncollinear hydrogen sheet under a uniform field (notes/incompat/I118.md):
    # the stored-state image against the re-solve under the field, and the
    # weak-field limit. Kept: a constrained moment (the same argument, its
    # field a Lagrange multiplier, not measured), and the callers not measured
    # -- the vertical and momentum transport and the QPI.
    field = getattr(result, "magnetic_field", None)
    if field is None:
        return
    if getattr(system, "spiral_q", None) is not None:
        # The charge image of a spiral passes the spiral guard above, and a
        # field passes below, but the pair was not measured: on
        # h-chain-spiral.in the image moved 5.9e-2 from B = 0 at B = 0.005 Ry
        # and 3.6e-2 at 0.01, with E_F +1.2e-3 then +1.2e-2 Ry, not monotonic
        # (the SCF plausibly lands in different cone states).
        raise NotImplementedError(
            "an STM image of a spin spiral in an applied magnetic field is "
            "refused: the charge image of a spiral and the image in a field "
            "are each computed (notes/incompat/I118.md), but the pair has not "
            "been measured, and its weak-field limit was not monotonic on the "
            "spiral chain"
        )
    constraint = getattr(field, "constraint", "none")
    if constraint not in (None, "none"):
        raise NotImplementedError(
            "an STM image, a tunnelling spectrum or a tunnelling map of a run "
            f"with a constrained moment (constrained_magnetization = "
            f"'{constraint}') is refused: an applied field is taken by the "
            "image and the spectrum (notes/incompat/I118.md), and the "
            "constraining field enters the states the same way, but that "
            "reading has not been measured"
        )
    if not field_measured:
        raise NotImplementedError(
            "this quantity of a run with an applied magnetic field is refused: "
            "the STM image and the tunnelling spectrum take one (run_stm, "
            "run_sts, notes/incompat/I118.md), with the states and the Fermi "
            "level of the run in the field, but the same reading has not been "
            "measured here"
        )
