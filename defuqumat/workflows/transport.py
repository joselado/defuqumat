"""``run_vertical_transport``: tunnelling *through* a two-dimensional material.

An electron enters at the tip, at a point ``r`` above the material, and leaves
into the substrate, anywhere in a plane below it. What decides how much current
flows is the nonlocal Green's function between the two,
``G(r, r') ~ sum psi(r) psi*(r')``, so this is a scanning-tunnelling image of a
quantity that has been *through* the sample rather than of the sample's surface
density of states.

**The two limits are what it is for.** When one band carries the current -- a
single sheet of graphene at the Fermi level -- the exit-plane Gram matrix is
effectively one-dimensional and the map is proportional to the Tersoff-Hamann
image at the tip: the same picture P65 draws. When several bands are degenerate
at the same lateral momentum -- a bilayer, a stack, a moire -- they interfere on
the way through, and the map departs from any local density of states. That
departure is reported separately (:attr:`~defuqumat.transport.green.
VerticalTransport.interference`) rather than left implicit, because it is the
only part of the answer P65 cannot already give.

**What the substrate is.** An infinite, featureless plane, invariant under every
lateral lattice translation -- a metal the material sits on. That makes lateral
momentum conserved, so the sum over ``k`` is incoherent and the interference is
between bands at the same ``k``. :mod:`defuqumat.transport.substrate` derives it.
A *finite* contact patch is a different physical regime and is not this.

**Where the two planes go.** The exit plane is a crystal coordinate along the
stacking axis and so is the tip plane, and the material has to lie **between**
them -- a cell is periodic, so "above" and "below" are only meaningful relative
to where the atoms are. That is checked and warned about rather than assumed.

**The conjugate question is :func:`run_momentum_transport`.** Replace the point
tip by a *plane* and the real-space map collapses; what is left is one weight
per k-point -- which pocket of the Fermi surface the current actually comes out
of. It is the same object: integrating the point-tip map over the tip plane
gives the sum over k of the other. :mod:`defuqumat.transport.momentum` derives it,
and it costs a small fraction of the map, because nothing is sampled in real
space.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

from defuqumat.basis.builder import build_basis
from defuqumat.basis.sample import sample_wavefunctions
from defuqumat.scf.driver import Calculation
from defuqumat.scf.whole_sphere import unfold_gamma_states
from defuqumat.stm.plane import PlotPlane
from defuqumat.workflows.stm import refuse_an_ultracell_result
from defuqumat.transport.green import (
    DEGENERACY_TOL,
    TransportGeometry,
    VerticalTransport,
    amplitude_weights,
    channel_basis,
    multiplets,
    spin_transmission,
    transmission,
)
from defuqumat.transport.momentum import MomentumTransport, momentum_weights
from defuqumat.transport.substrate import (
    exit_overlap,
    fold_onto_plane,
    folded_gram,
    plane_groups,
    spin_projector,
    surface_area,
    volume_overlap,
)
from defuqumat.transport.tip import (
    LAPLACIAN,
    continued_components,
    TipAssembly,
    TipOrbital,
    decay_constants_at,
    multiplier,
    potential_at,
    rotation_representation,
    scalar_potential,
    tip_frame,
    tip_side,
    tip_vectors,
    vacuum_level,
)
from defuqumat.system.kpoints import KPoints, is_reduced
from defuqumat.system.kpoints import for_spin as kpoints_for_spin
from defuqumat.solvers.davidson import degeneracy_tolerance
from defuqumat.workflows.nscf import (
    fixed_density_ethr, fixed_density_states, threaded_calculation,
)
from defuqumat.workflows.stm import _plane, _refuse_what_has_no_fermi_level

__all__ = ["run_vertical_transport", "run_momentum_transport",
           "whole_grid"]

#: The leads' broadening when none is given, in Ry. Small enough to resolve a
#: band structure and large enough that a discrete k-mesh does not show as
#: spikes; it is the one number here with no first-principles value.
DEFAULT_BROADENING = 1.0e-3


def run_vertical_transport(
    system,
    pseudos,
    result,
    *,
    exit_height: float,
    exit_axis: int = 2,
    height: float | None = None,
    axis: int | None = None,
    plane: tuple | PlotPlane | None = None,
    shape: tuple[int, int] = (40, 40),
    tip=None,
    energies=None,
    bias: float | None = None,
    nenergies: int = 1,
    broadening: float = DEFAULT_BROADENING,
    method: str = "spectral",
    smearing: str = "gaussian",
    spin=None,
    polarization: float = 1.0,
    tip_spin=None,
    tip_polarization: float = 1.0,
    tip_orbital=None,
    tip_kappa=None,
    tip_frame=None,
    tip_channels: bool = False,
    match_height: float | None = None,
    incoherent: bool = True,
    exit_region: str = "plane",
    grid: tuple[int, int, int] | None = None,
    shift: tuple[int, int, int] | None = None,
    kpoints=None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    degeneracy_tol: float | None = None,
    k_batch: int | None | str = "default",
    calculation=None,
    states=None,
) -> VerticalTransport:
    """``T(r; E)``: the vertical transmission from a tip at ``r`` to a substrate.

    Args:
        system, pseudos, result: the converged run. Its wavefunctions are
            needed, not only its density.
        exit_height: the substrate plane's crystal coordinate along
            ``exit_axis``. It should sit in the vacuum below the material.
        exit_axis: the stacking axis, 2 for an ordinary slab.
        height: the tip plane's crystal coordinate, spanning the surface cell
            -- P65's shortcut, and the usual way to ask for an image.
        axis: which lattice vector ``height`` measures along; defaults to
            ``exit_axis``.
        plane: the general form for the *tip* plane, ``(origin, edge1, edge2)``
            in crystal coordinates, or a
            :class:`~defuqumat.stm.plane.PlotPlane`. The tip plane may be tilted;
            the exit plane may not, for the reason
            :mod:`defuqumat.transport.substrate` gives.
        shape: the tip sampling.
        tip: explicit tip points, ``(np, 3)`` in crystal coordinates, instead
            of a plane -- for a spectrum at one place rather than a map.
        energies: the energies in Ry, a scalar or a sequence. Defaults to the
            Fermi level of the k-set actually used.
        bias: a sample bias in Ry. The transmission is integrated over
            ``[E, E + V]`` on ``nenergies`` points, which is the finite-bias
            current; ``None`` is the zero-bias conductance at ``energies``.
        nenergies: points in the bias window.
        broadening: ``eta`` in Ry -- the width of the energy window the tip
            and the substrate let states through in, which is the leads' own
            coupling and not a numerical smearing.
        method: ``"spectral"``, the on-shell amplitude, which is what converges;
            or ``"resolvent"``, the exact Landauer denominator, which a
            truncated band sum cannot evaluate and which therefore warns. The
            module docstring of :mod:`defuqumat.transport.green` measures why.
        smearing: which delta the on-shell amplitude is the square root of. A
            Gaussian by default, and a delta that goes negative is refused --
            an amplitude has no square root there.
        spin: a spin-selective **substrate**. ``"up"``/``"down"`` for a
            collinear run, a cartesian direction for a spinor one, ``None`` for
            a substrate that takes both spins equally. **Note the asymmetry
            with** :func:`defuqumat.workflows.stm.run_stm`, where ``spin``
            describes the *tip*: here the substrate was the polarizer first and
            the name is kept for the runs already written against it. The tip's
            own moment is ``tip_spin``.
        polarization: the substrate's spin polarization, in ``[-1, 1]``.
        tip_spin: a spin-polarized **tip**, which is P65's ``spin`` and the
            magnetic counter-electrode of a tunnelling-magnetoresistance
            measurement. Same spelling of a direction as ``spin``, and the two
            may be used together: the answer then depends on the angle between
            the tip's moment and the substrate's.
        tip_polarization: the tip's spin polarization, in ``[-1, 1]``. ``0`` is
            a nonmagnetic tip and gives exactly **half** the unpolarized map,
            which is :func:`defuqumat.stm.image.project_spin`'s convention.
        tip_orbital: the orbital of the tip apex (``PLAN.md`` P179, Chen's
            derivative rule as Landauer channels, :mod:`defuqumat.transport.tip`).
            ``None`` or ``"s"`` is the point tip, which is exactly the s tip;
            ``"pz"``, ``"px"``, ``"py"`` and the d orbitals ``"dxy"``,
            ``"dyz"``, ``"dz2"``, ``"dxz"``, ``"dx2-y2"`` are one orbital;
            ``"pxy"`` is two incoherent channels, px and py (a CO-like tip), and
            ``"p"`` the three; a dict such as ``{"s": 1, "pz": -1}`` is one
            coherent tip state with Chen's weights ``C_b``; a list of these is
            several incoherent channels; and the name of a preset of
            :mod:`defuqumat.transport.tip_presets`. The tip's z points from the
            material to the tip, so ``{"s": 1, "pz": -1}`` has its lobe at the
            sample.
        tip_kappa: the vacuum decay constant of Chen's rule, in 1/bohr, a number
            or one per energy. If you do not give it, it is ``sqrt(V_vac - E)``
            with ``V_vac`` the plateau of the planar average of the local
            potential in the vacuum. Required when there is no plateau (a
            saw-tooth or Berry-phase field).
        tip_frame: ``(3, 3)``, the rows the tip's x, y, z in cartesian
            components: a tilted tip. By default z is the normal of the exit
            plane towards the tip and x the first in-plane lattice vector.
        tip_channels: also return the map of each tip channel on its own
            (:attr:`~defuqumat.transport.green.VerticalTransport.tip_channels`).
        match_height: continue every state into the vacuum from this plane (a
            crystal coordinate along ``exit_axis``, between the material and the
            tip) instead of reading its plane-wave tail at the tip: each
            in-plane component then decays as ``exp(-int_0^d kappa_nG(t) dt)``
            with ``kappa_nG(t)^2 = Vbar(t) - e_n + |k + G_par|^2``, ``Vbar`` the
            planar average of ``SCFResult.potential`` between the plane and the
            tip (the vacuum level alone when ``tip_kappa`` is given), and Chen's
            operators act on it analytically. The lateral change of the
            potential above the plane is left out, 2 to 7 per cent in a lateral
            ratio on graphene 0.5 to 1 bohr above it. The plane-wave tail has a floor in the
            vacuum, and a derivative amplifies it: on graphene at 40 and 60 Ry
            the pz/s ratio over an atom stops following the decay above about 4
            bohr (``PLAN.md`` P179). The plane should be close enough for the
            basis to represent the state there and far enough for the
            potential to be nearly flat; ``notes["tip"]`` gives both conditions
            at the plane. It applies to the s tip too.
        incoherent: also build the map with every band tunnelling
            independently, so that the interference can be read off.
        exit_region: ``"plane"``, or ``"volume"`` for the diagnostic in which
            the substrate is the whole cell -- which is Tersoff-Hamann exactly
            and is what :func:`defuqumat.workflows.stm.run_stm` computes.
        grid, shift, kpoints, nbnd, conv_thr: re-solve the bands at fixed
            density on a denser k-set first, as a density of states wants.
            The grid is built **whole**, not reduced to a wedge, because a
            wedge is refused here -- see :func:`whole_grid`.
        k_batch: the band solve's k-axis dial, as everywhere else. The
            assembly does not read it: it holds one k-point, the bands inside
            the energy window and a fixed block of tip pixels at a time, so its
            working set does not grow with ``nk``, ``nbnd`` or the image
            (:func:`_assemble`). Through :class:`~defuqumat.calculator.Calculator`
            the solve uses the calculator's own chunk, whatever is passed here.
        calculation: the SCF's own :class:`~defuqumat.scf.driver.Calculation`,
            used on its own k-set or moved to ``kpoints`` with ``at_kpoints``
            rather than a second one built beside it
            (:func:`~defuqumat.workflows.nscf.threaded_calculation`).
        states: a :class:`WholeGridStates` from :func:`whole_grid_states`, so a
            scan of heights, exit planes or energy windows costs one band
            solve. With it, ``grid``, ``shift`` and ``kpoints`` are refused and
            ``nbnd``, ``conv_thr`` and ``k_batch`` are not read.

    Returns a :class:`~defuqumat.transport.green.VerticalTransport`.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_vertical_transport")
    _refuse_what_has_no_fermi_level(system, result)
    if method.strip().lower() == "resolvent":
        warnings.warn(
            "method='resolvent' is the exact Landauer denominator and a "
            "truncated band sum cannot evaluate it: its far-from-E states "
            "carry the barrier's evanescent decay entirely by cancellation, "
            "measured at a factor of 349 on a cell diagonalised completely. "
            "The result depends on nbnd at every band count and is not a "
            "converged transmission",
            stacklevel=2,
        )
    refuse_an_ultracell_result(
        result, "a vertical transmission",
        "defuqumat.workflows.ultracell.run_ultracell_transport")
    if exit_axis not in (0, 1, 2):
        raise ValueError(f"exit_axis must be 0, 1 or 2, got {exit_axis}")
    if axis is None:
        axis = exit_axis
    if exit_region not in ("plane", "volume"):
        raise ValueError(
            f"unknown exit_region {exit_region!r}: use 'plane' (the substrate) "
            "or 'volume' (the Tersoff-Hamann diagnostic)"
        )
    _check_bias_axis(bias, nenergies, broadening)

    states = states_or_solve(
        states, system, pseudos, result, grid=grid, shift=shift, kpoints=kpoints,
        nbnd=nbnd, conv_thr=conv_thr, k_batch=k_batch, calculation=calculation,
        what="a transmission")
    calculation, eigenvalues, wavefunctions = (
        states.calculation, states.eigenvalues, states.wavefunctions)
    levels, grid = states.levels, states.grid

    used = calculation.system
    group = _vertical_wedge(used, exit_axis, spin, tip_spin)
    _refuse_an_augmented_plane(used, pseudos, exit_axis,
                              (float(exit_height),), "the exit plane")

    geometry, points = _tip_points(used.cell, height, axis, plane, shape, tip)
    _warn_if_the_slab_is_not_between(used, exit_axis, exit_height, points, axis)
    _refuse_an_augmented_plane(
        used, pseudos, exit_axis,
        tuple(float(s) for s in np.unique(np.round(points[:, exit_axis], 12))),
        "the tip plane")

    grid_energies = _energies(energies, levels, bias, nenergies,
                              float(broadening))
    tip, tip_notes = _tip_assembly(
        tip_orbital, used, result, exit_axis, float(exit_height), points,
        grid_energies, tip_kappa, tip_frame, states, bool(tip_channels),
        wedge=group is not None, match_height=match_height, pseudos=pseudos)

    # The store is handed over as it is -- a device array or a host one -- and
    # read one k-point at a time; converting it here would copy every k-point
    # to the host at once, beside the device copy the result still holds.
    degeneracy_tol = _resolved_degeneracy_tol(degeneracy_tol, states)
    assemble = dict(
        exit_axis=exit_axis,
        energies=grid_energies, broadening=float(broadening),
        spin=spin, polarization=float(polarization),
        tip_spin=tip_spin, tip_polarization=float(tip_polarization),
        incoherent=bool(incoherent), exit_region=exit_region,
        method=method, smearing=smearing, degeneracy_tol=degeneracy_tol,
        tip=tip,
    )
    if group is None:
        values, extras = _assemble(
            _geometry(calculation), wavefunctions, eigenvalues, points,
            exit_height=float(exit_height), **assemble)
    else:
        values, extras = _completed_on_a_wedge(
            group, _geometry(calculation), wavefunctions, eigenvalues, points,
            float(exit_height), exit_axis, used, pseudos, assemble)

    if bias is not None:
        # The finite-bias current: the conductance integrated over the window.
        values = {key: np.trapezoid(array, grid_energies, axis=0)[None]
                  for key, array in values.items()}

    shaped = geometry.shape if geometry is not None else (points.shape[0],)
    coherent = values["coherent"].reshape((-1,) + shaped)
    incoherent_map = (None if "incoherent" not in values
                      else values["incoherent"].reshape((-1,) + shaped))
    channel_maps = (None if "channels" not in values else
                    values["channels"].reshape(
                        values["channels"].shape[:2] + shaped))
    if coherent.shape[0] == 1:
        coherent = coherent[0]
        if incoherent_map is not None:
            incoherent_map = incoherent_map[0]
        if channel_maps is not None:
            channel_maps = channel_maps[0]
    notes = extras["notes"]
    if tip is not None:
        notes = {**notes, "tip": {**tip_notes, **notes.get("tip", {})}}

    return VerticalTransport(
        values=coherent,
        plane=geometry,
        energies=np.atleast_1d(grid_energies if bias is None
                               else np.array([grid_energies[0]])),
        broadening=float(broadening),
        exit_height=float(exit_height),
        exit_axis=int(exit_axis),
        incoherent=incoherent_map,
        fermi_energy=levels.get("fermi_energy"),
        spin=_label(spin),
        polarization=float(polarization),
        tip_spin=_label(tip_spin),
        tip_polarization=float(tip_polarization),
        grid=None if grid is None else tuple(int(n) for n in grid),
        least_eigenvalue=extras["least_eigenvalue"],
        offdiagonal_weight=extras["offdiagonal_weight"],
        notes=notes,
        tip_orbital=("s" if tip is None else tip.orbital.describe()),
        tip_channels=channel_maps,
    )


def _tip_assembly(spec, system, result, exit_axis, exit_height, points,
                  energies, tip_kappa, frame, states, channel_maps, *,
                  wedge=False, match_height=None, pseudos=()):
    """``(TipAssembly or None, notes)``: the tip orbital, ready to assemble.

    ``None`` for the point tip, which then takes P66's branch unchanged. The
    refusals are the plan's (``plans/tip-orbitals.md`` section 9): a spin
    spiral, whose two spinor components live at ``k +- q/2`` and would need a
    factor each; a complex channel on a symmetry-reduced k-set, since the
    completion drops the time-reversed operations that would carry it to its
    conjugate (``T_-k(C) = T_k(C^*)``); and no plateau to take ``kappa`` from.
    A matching plane inside an augmentation sphere of ``pseudos`` is refused by
    :func:`_refuse_an_augmented_plane`'s rule: the state folded there is the
    pseudo-wavefunction, and the continuation above it leaves out the
    projectors and ``Q_ij`` that still act there.
    """
    orbital = TipOrbital.resolve(spec)
    if orbital.is_point and match_height is None:
        return None, {}
    if match_height is not None and wedge:
        raise NotImplementedError(
            "match_height on a symmetry-reduced k-set is not implemented: the "
            "matching plane and the direction of the continuation would have to "
            "go through every operation's image geometry with the tip. Run the "
            "whole grid (grid=, or nosym = .true.)")
    if getattr(system, "spiral", False):
        raise NotImplementedError(
            "a tip orbital on a spin spiral is not implemented: the two spinor "
            "components live at k + q/2 and k - q/2, so Chen's derivative would "
            "need its own k + G on each. Use the s tip")
    if wedge and not orbital.is_real:
        raise NotImplementedError(
            "a complex tip channel on a symmetry-reduced k-set is not "
            "implemented: completing the wedge drops the time-reversed "
            "operations, which carry the map at -k to the map with the "
            "conjugate weights, so px + i py would be summed as if it were its "
            "own time reverse. Run the whole grid (grid=, or nosym = .true.)")

    side = tip_side(system, exit_axis, exit_height, points)
    axes = tip_frame(system.cell, exit_axis, side, frame)
    energies = np.atleast_1d(np.asarray(energies, dtype=float))
    notes = {"orbital": orbital.label, "channels": orbital.describe(),
             "side": int(side), "frame": axes.tolist()}
    if tip_kappa is not None:
        kappa = np.broadcast_to(np.asarray(tip_kappa, dtype=float),
                                energies.shape).copy()
        if np.any(kappa <= 0.0):
            raise ValueError(f"tip_kappa must be positive, got {tip_kappa!r}")
        notes["kappa_source"] = "given"
    else:
        if (getattr(system, "efield", None) is not None
                or getattr(system, "berry_field", None) is not None):
            raise NotImplementedError(
                "this run has an electric field, so the vacuum has no single "
                "level to take Chen's decay constant from: pass tip_kappa= (in "
                "1/bohr)")
        level = vacuum_level(system, result.potential, exit_axis)
        kappa = decay_constants_at(level["plateau"], energies)
        heights = np.unique(np.round(np.atleast_2d(points)[:, exit_axis], 12))
        offsets = [potential_at(level["profile"], h) - level["plateau"]
                   for h in heights]
        notes.update({
            "kappa_source": "plateau",
            "vacuum_level": level["plateau"],
            "plateau_spread": level["spread"],
            "vacuum_gap_bohr": level["gap_bohr"],
            # the planar average at the tip against the plateau: large means
            # the tip is not yet in the flat vacuum
            "tip_potential_offset": float(max(offsets, key=abs)),
        })
    notes["kappa"] = [float(k) for k in kappa]
    basis = orbital.basis()
    potential, plateau = None, None
    if result is not None and getattr(result, "potential", None) is not None:
        scalar = scalar_potential(system, result.potential)
        potential = np.fft.fftn(scalar) / scalar.size
        plateau = notes.get("vacuum_level")
        if plateau is None and not (getattr(system, "efield", None) is not None
                                    or getattr(system, "berry_field", None) is not None):
            plateau = vacuum_level(system, result.potential, exit_axis)["plateau"]
    match = None
    if match_height is not None:
        match = _matching_plane(system, exit_axis, exit_height, points,
                                float(match_height), side, plateau, energies,
                                kappa)
        _refuse_an_augmented_plane(system, pseudos, exit_axis,
                                   (float(match_height),), "the matching plane")
        # the planar average the continuation decays through (the WKB exponent,
        # without its amplitude factor: continued_components); without a
        # plateau (tip_kappa in a field) the vacuum is taken as flat
        if notes.get("kappa_source") == "plateau":
            match["profile"] = vacuum_level(system, result.potential,
                                            exit_axis)["profile"]
            notes["continuation"] = "wkb through the planar average"
        else:
            notes["continuation"] = "flat, at the given kappa"
        notes.update({"match_height": float(match_height),
                      "match_distance_bohr": match["distances"]})
    return TipAssembly(
        orbital=orbital, basis=basis,
        coefficients=orbital.coefficients(kappa, basis),
        frame=axes, kappa=kappa,
        ethr=None if states is None else getattr(states, "ethr", None),
        channel_maps=channel_maps, potential=potential, plateau=plateau,
        match=match,
    ), notes


def _matching_plane(system, exit_axis, exit_height, points, height, side,
                    plateau, energies, kappa):
    """The matching plane of a vacuum continuation, checked.

    It has to lie between the material and every tip point, on the tip side:
    going from the exit plane towards the tip, the atoms come first, then the
    matching plane, then the tip. The plateau the continuation decays against is
    the vacuum level, or, when ``tip_kappa`` was given instead,
    ``E + kappa(E)^2`` at the first energy, which is the same statement.
    """
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    along = lambda x: np.mod(side * (np.asarray(x, dtype=float)
                                     - float(exit_height)), 1.0)
    atoms = along(positions[:, exit_axis])
    plane = float(along(height))
    tips = along(np.atleast_2d(points)[:, exit_axis])
    if not (atoms.max() < plane and np.all(plane < tips)):
        raise ValueError(
            f"match_height = {height:g} must lie between the material and the "
            "tip: going from the exit plane towards the tip, the atoms first, "
            "then the matching plane, then every tip point")
    bg = np.asarray(system.cell.bg, dtype=float)
    normal = float(side) * bg[exit_axis] / np.linalg.norm(bg[exit_axis])
    spacing = float(system.cell.volume) / surface_area(system.cell, exit_axis)
    if plateau is None:
        plateau = float(np.atleast_1d(energies)[0] + np.atleast_1d(kappa)[0] ** 2)
    distances = sorted({round(float(np.mod(side * (p - height), 1.0) * spacing), 8)
                        for p in np.atleast_2d(points)[:, exit_axis]})
    return {"height": height, "axis": int(exit_axis), "normal": normal,
            "side": int(side), "spacing": spacing, "plateau": float(plateau),
            "distances": distances}


def _turned_tips(tip, rotations, cell, npts):
    """The tip carried by each operation completing a wedge, per image point.

    An operation takes the tip to ``r M + t`` (crystal rows); the orbital goes
    with it, which in the tip frame is the rotation ``F Q^T F^T`` with ``Q =
    A^-1 M A`` the same operation on cartesian rows. Its channels' coefficients
    turn by :func:`~defuqumat.transport.tip.rotation_representation` on whole
    shells. Returns ``None`` when the tip is the same in every image (``s``,
    ``pz``, the incoherent ``pxy``): ``sum_c c c^dagger`` is then invariant and
    nothing has to be sampled per point.

    **With per-channel maps** (``tip.channel_maps``) the test is made on each
    channel, ``c c^dagger`` for every ``c``, because the sum being invariant
    says nothing about one channel: a C3 or C4 turn takes ``px`` into a
    combination of ``px`` and ``py``, so an unturned ``pxy`` would return each
    channel map averaged over the group, half the total each (audit
    2026-11-20 #4 and #5). The total and the incoherent map are the same
    either way.
    """
    basis = tip.orbital.basis(full_shells=True)
    base = tip.orbital.coefficients(tip.kappa, basis)       # (nE, nc, nb)
    at = np.asarray(cell.at, dtype=float)
    frame = np.asarray(tip.frame, dtype=float)
    # ``(nE, nc, nb, nb)`` per channel, or ``(nE, nb, nb)`` summed over them
    pattern = "eca,ecb->ecab" if tip.channel_maps else "eca,ecb->eab"
    density = np.einsum(pattern, base, base.conj())
    turned, same = [], True
    for operation in np.asarray(rotations, dtype=float):
        cartesian = np.linalg.inv(at) @ operation @ at
        rotation = frame @ cartesian.T @ frame.T
        representation = rotation_representation(basis, rotation)
        image = np.einsum("ab,ecb->eca", representation, base)
        turned.append(image)
        moved = np.einsum(pattern, image, image.conj())
        same = same and np.allclose(moved, density, rtol=1e-10,
                                    atol=1e-12 * max(1.0, np.abs(density).max()))
    if same:
        return None
    # ``(nE, n_ops, nc, nb)``: the image points are operation-major, ``npts``
    # to an operation, and :meth:`TipAssembly.at_points` reads them that way
    return tip.with_coefficients(np.stack(turned, axis=1), basis,
                                 points_per_image=int(npts))


def run_momentum_transport(
    system,
    pseudos,
    result,
    *,
    exit_height: float,
    height: float,
    exit_axis: int = 2,
    energies=None,
    bias: float | None = None,
    nenergies: int = 1,
    broadening: float = DEFAULT_BROADENING,
    method: str = "spectral",
    smearing: str = "gaussian",
    spin=None,
    polarization: float = 1.0,
    tip_orbital=None,
    tip_kappa=None,
    tip_frame=None,
    match_height: float | None = None,
    grid: tuple[int, int, int] | None = None,
    shift: tuple[int, int, int] | None = None,
    kpoints=None,
    nbnd: int | None = None,
    conv_thr: float = 1.0e-6,
    k_batch: int | None | str = "default",
    report=None,
    calculation=None,
    degeneracy_tol: float | None = None,
    states=None,
) -> MomentumTransport:
    """``W(k; E)``: which k-points the tunnelling current comes out of.

    The tip is a **plane** here rather than a point, so there is no image and no
    real-space sampling: one Gram matrix per k-point at each of the two heights
    and one ``nbnd^2`` trace between them, which is
    :func:`~defuqumat.transport.momentum.momentum_weights`. That derivation, and
    the reason the answer is the plane integral of
    :func:`run_vertical_transport`'s map, are in
    :mod:`defuqumat.transport.momentum`.

    Args:
        system, pseudos, result: the converged run, wavefunctions and all.
        exit_height: the substrate plane's crystal coordinate along
            ``exit_axis``, in the vacuum below the material.
        height: the **tip** plane's crystal coordinate along the same axis, in
            the vacuum above it -- or a *sequence* of them, which is a height
            sweep and is what the vacuum decay constants are fitted to. Unlike
            :func:`run_vertical_transport` this is required and may not be
            tilted: a tilted plane is not spanned by two lattice vectors, and
            the exact Miller-index orthogonality
            :func:`~defuqumat.transport.substrate.exit_overlap` rests on is what
            makes both sides cheap.

            **A sweep costs one band solve, not one per height.** The bands do
            not know where the tip is; only the tip's Gram matrix does, and
            that is two gathers and an ``nbnd x n_hpar`` product. The whole
            six-height sweep is therefore a rounding error on top of the
            diagonalisations, which is the same observation the energy axis
            rests on one level down.
        exit_axis: the stacking axis, 2 for an ordinary slab.
        energies, bias, nenergies, broadening, method, smearing: exactly as in
            :func:`run_vertical_transport`, and they mean the same thing.
        spin, polarization: a spin-selective **substrate**, as there. There is
            no ``tip_spin`` here: a magnetic *plane* tip would contract the two
            spinor components through its own 2x2 projector, which the trace
            over a plane does not collapse the same way, so it is left to the
            map rather than approximated.
        tip_orbital, tip_kappa, tip_frame: the orbital of the tip, as in
            :func:`run_vertical_transport` (``PLAN.md`` P179). A plane tip has
            no position, so only its orientation enters: the tip plane's Gram
            matrix is built from the coefficients multiplied by Chen's ``D_b``,
            one per incoherent channel, and the columns are summed over the
            channels. A ``px, py`` tip weights each state by ``|k+G|_par^2 /
            kappa^2``, so it does not see ``k_par = 0``.
        match_height: the vacuum continuation of :func:`run_vertical_transport`:
            the tip plane's Gram matrix from the states continued from this
            plane.
        grid, shift, kpoints, nbnd, conv_thr: re-solve at fixed density on a
            denser k-set. This is the convergence parameter of the whole
            quantity -- ``W(k)`` *is* a function of k, so the grid is its
            resolution -- and it is built **whole** rather than reduced, for
            the reason :func:`whole_grid` gives.
        k_batch: the band solve's batching dial. The assembly here allocates
            only ``(nk, nbnd, nbnd)`` per plane, ``nb^2`` of them with a tip
            orbital of ``nb`` basis orbitals, so it needs no bound of its
            own.
        calculation: the SCF's own :class:`~defuqumat.scf.driver.Calculation`,
            used on its own k-set or moved to ``kpoints`` with ``at_kpoints``
            rather than a second one built beside it
            (:func:`~defuqumat.workflows.nscf.threaded_calculation`).
        degeneracy_tol: the gap below which two levels are one block for the
            incoherent column, ``None`` resolving to the solver's promise on
            the states used, as for :func:`run_vertical_transport` (``PLAN.md``
            P149).
        report: a ``callable(str)`` -- ``print``, or a logger -- told what this
            is about to do and what it has finished. ``None`` is silent, which
            is what every test wants and is therefore the default.

            **It exists because the expensive half cannot report on itself.**
            The band solve is one call into
            :meth:`~defuqumat.scf.driver.Calculation.diagonalize`, whose k loop is
            a compiled ``lax.map`` with no Python frame to print from; a whole
            grid of a real slab is an hour with nothing on stdout, and an hour of
            silence cannot be told from a hang. What *can* be said is the shape
            of the work before it starts -- how many diagonalisations, of how
            many bands, on how many plane waves -- which is enough to decide
            whether to wait, and how long each stage took afterwards.

    Returns a :class:`~defuqumat.transport.momentum.MomentumTransport`, carrying
    the transmission and its two limits -- the Tersoff-Hamann one and the plain
    Fermi surface -- because all three come from the same two arrays and the
    physics is in their ratio. Its columns are ``(nheights, nenergies, nk)``
    with each of the first two axes **squeezed away when a scalar was asked
    for**, which is the convention the rest of this package uses for the energy
    axis already.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_momentum_transport")
    refuse_an_ultracell_result(
        result, "a momentum-resolved transmission",
        "not written: it is P89's outstanding line, because the weight would be "
        "one number per ultracell k0 and the question worth asking is which Q "
        "the current leaves through")
    _refuse_what_has_no_fermi_level(system, result)
    if method.strip().lower() == "resolvent":
        warnings.warn(
            "method='resolvent' is the exact Landauer denominator and a "
            "truncated band sum cannot evaluate it: measured at a cancellation "
            "factor of 349 on a cell diagonalised completely. The result "
            "depends on nbnd at every band count",
            stacklevel=2,
        )
    if exit_axis not in (0, 1, 2):
        raise ValueError(f"exit_axis must be 0, 1 or 2, got {exit_axis}")
    _check_bias_axis(bias, nenergies, broadening)

    say = report if callable(report) else (lambda _line: None)
    states = states_or_solve(
        states, system, pseudos, result, grid=grid, shift=shift, kpoints=kpoints,
        nbnd=nbnd, conv_thr=conv_thr, k_batch=k_batch, calculation=calculation,
        what="a tunnelling weight", say=say)
    calculation, eigenvalues, wavefunctions = (
        states.calculation, states.eigenvalues, states.wavefunctions)
    levels, grid = states.levels, states.grid

    sweep = np.atleast_1d(np.asarray(height, dtype=float))
    if sweep.ndim != 1 or sweep.size == 0:
        raise ValueError(
            f"height must be a number or a sequence of them, got {height!r}")
    scalar_height = np.ndim(height) == 0

    used = calculation.system
    _refuse_a_k_set_this_cannot_sum(used, exit_axis)
    _refuse_an_augmented_plane(used, pseudos, exit_axis,
                               (float(exit_height), *map(float, sweep)),
                               "the two planes")
    for one in sweep:
        _warn_if_the_planes_do_not_straddle(used, exit_axis, float(exit_height),
                                            float(one))

    grid_energies = _energies(energies, levels, bias, nenergies,
                              float(broadening))
    wavefunctions = np.asarray(wavefunctions)
    probe = np.zeros((sweep.size, 3))
    probe[:, exit_axis] = sweep
    tip, tip_notes = _tip_assembly(
        tip_orbital, used, result, exit_axis, float(exit_height), probe,
        grid_energies, tip_kappa, tip_frame, states, False,
        match_height=match_height, pseudos=pseudos)

    columns, extras = _assemble_momentum(
        calculation, wavefunctions, eigenvalues,
        exit_height=float(exit_height), heights=sweep,
        exit_axis=exit_axis, energies=grid_energies,
        broadening=float(broadening), spin=spin,
        polarization=float(polarization), method=method, smearing=smearing,
        say=say, degeneracy_tol=_resolved_degeneracy_tol(degeneracy_tol, states),
        tip=tip,
    )
    if tip is not None:
        extras["notes"] = {**extras["notes"], "tip": tip_notes}

    if bias is not None:
        # The finite-bias current: the conductance integrated over the window.
        columns = {key: np.trapezoid(array, grid_energies, axis=1)[:, None]
                   for key, array in columns.items()}
    if columns["weight"].shape[1] == 1:
        columns = {key: array[:, 0] for key, array in columns.items()}
    if scalar_height:
        columns = {key: array[0] for key, array in columns.items()}

    crystal = np.asarray(used.kpoints.crystal(used.cell))
    return MomentumTransport(
        weight=columns["weight"],
        tersoff_hamann=columns["tersoff_hamann"],
        bare=columns["bare"],
        incoherent=columns["incoherent"],
        kpoints=crystal,
        kcartesian=np.asarray(used.kpoints.cartesian(used.cell)),
        kweights=np.asarray(used.kpoints.weights, dtype=float),
        energies=np.atleast_1d(grid_energies if bias is None
                               else np.array([grid_energies[0]])),
        broadening=float(broadening),
        smearing=str(smearing),
        height=float(sweep[0]) if scalar_height else tuple(map(float, sweep)),
        exit_height=float(exit_height),
        exit_axis=int(exit_axis),
        grid=None if grid is None else tuple(int(n) for n in grid),
        fermi_energy=levels.get("fermi_energy"),
        least_eigenvalue=extras["least_eigenvalue"],
        hermiticity=extras["hermiticity"],
        notes=extras["notes"],
        tip_orbital=("s" if tip is None else tip.orbital.describe()),
    )


# --------------------------------------------------------------------------
# the k-set
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WholeGridStates:
    """The states a tunnelling route or a QPI map is built from, solved once.

    On a surface of useful size the band solve is nearly all of the cost of
    :func:`run_vertical_transport`, :func:`run_momentum_transport`,
    :func:`~defuqumat.workflows.stm.run_sts` and
    :func:`~defuqumat.workflows.qpi.run_qpi`, and it does not depend on the tip,
    the planes, the energies, the broadening or the impurity. So it is a value
    of its own, passed to each as ``states=`` (audit 2026-11-15, item 31, fable's
    decision); :class:`~defuqumat.workflows.qpi.QPIBands` is the same type. It
    records the threshold it was solved to, and a consumer takes it as given:
    the transport's block tolerance is resolved from :attr:`ethr`.
    """

    calculation: object
    #: ``(nspin, nk, nbnd)`` in Ry.
    eigenvalues: np.ndarray
    #: indexable as ``[ispin, ik]``, on the whole sphere.
    wavefunctions: object
    fermi_energy: float | None
    homo: float | None = None
    lumo: float | None = None
    #: The fixed-density ``conv_thr`` the bands were re-solved to; ``None`` for
    #: the SCF's own states.
    conv_thr: float | None = None
    #: The scalar ``ethr`` every band was held to when re-solved, or the SCF's
    #: last ``ethr`` for its own states, whose empty bands were held only to the
    #: empty-band floor.
    ethr: float | None = None
    #: The grid the bands were re-solved on, as asked; ``None`` otherwise.
    grid: tuple | None = None

    @property
    def resolved(self) -> bool:
        """Whether the bands were re-solved at fixed density."""
        return self.conv_thr is not None

    @property
    def levels(self) -> dict:
        return {"fermi_energy": self.fermi_energy, "homo": self.homo, "lumo": self.lumo}


def whole_grid_states(system, pseudos, result, *, grid=None, shift=None, kpoints=None,
                      nbnd: int | None = None, conv_thr: float = 1.0e-6,
                      k_batch="default", calculation=None, what: str = "a tunnelling weight",
                      say=None) -> WholeGridStates:
    """The run's own states, or the bands re-solved at fixed density on ``grid`` or ``kpoints``.

    A ``grid`` is built **whole** (:func:`whole_grid`). The ground state's
    ``ns``, ``tau``, ``becsum`` and field go to the solve. No k-set is refused
    here, since the vertical map and a spectrum each admit their own wedges and
    QPI admits none; each consumer checks its own. A half sphere (the run's own
    states under ``K_POINTS gamma``) is put on the whole one, because ``psi(r)``
    and the exit-plane Gram matrix are bare sums over the k + G list. ``say``
    reports the shape of the solve before it starts and its time after.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "whole_grid_states")
    say = say if callable(say) else (lambda _line: None)
    if kpoints is None and grid is not None:
        kpoints = whole_grid(system, grid, shift)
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
        say(f"using the run's own {calculation.system.kpoints.nk} k-points; "
            "no band solve")
    else:
        # The shape of the work, before an hour of silence rather than after it.
        # A moved calculation carries the k-set, and ``kpoints`` is then None.
        solving = system.kpoints if kpoints is None else kpoints
        wanted = nbnd or system.nbnd
        say(f"solving {solving.nk} k-points"
            + (f" x {wanted} bands" if wanted else "")
            + " at fixed density -- the whole grid, because W(k) is a function "
              "of k. This is the long part and it cannot report from inside: "
              "its k loop is compiled")
        began = time.time()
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
        elapsed = time.time() - began
        say(f"  solved in {elapsed:.0f} s "
            f"({elapsed / max(1, solving.nk):.2f} s per k-point)")
    if wavefunctions is None:
        raise ValueError(
            f"{what} is built from the wavefunctions and this result carries "
            "none: run the SCF without discarding them, or pass a grid so the "
            "bands are re-solved")
    calculation, wavefunctions = unfold_gamma_states(calculation, wavefunctions)
    return WholeGridStates(
        calculation=calculation, eigenvalues=eigenvalues, wavefunctions=wavefunctions,
        fermi_energy=levels.get("fermi_energy"), homo=levels.get("homo"),
        lumo=levels.get("lumo"),
        conv_thr=float(conv_thr) if resolve else None,
        ethr=(fixed_density_ethr(conv_thr, calculation.nelec) if resolve
              else getattr(result, "ethr", None)),
        grid=None if grid is None else tuple(int(n) for n in grid))


def states_or_solve(states, system, pseudos, result, *, grid=None, shift=None,
                    kpoints=None, **build) -> WholeGridStates:
    """``states`` as given, refusing a k-set beside them, or :func:`whole_grid_states`."""
    if states is None:
        return whole_grid_states(system, pseudos, result, grid=grid, shift=shift,
                                 kpoints=kpoints, **build)
    if grid is not None or shift is not None or kpoints is not None:
        raise ValueError(
            "states= are already solved on their own k-set: pass grid, shift or "
            "kpoints to the call that solves them (get_tunnelling_states, "
            "whole_grid_states), not beside them")
    if not isinstance(states, WholeGridStates):
        raise TypeError(f"states= takes a WholeGridStates, got {type(states).__name__}")
    return states


def whole_grid(system, grid, shift=None) -> KPoints:
    """A denser Monkhorst-Pack grid, **complete** rather than reduced.

    :func:`defuqumat.workflows.nscf.denser_grid` reduces with the run's own
    symmetry, which is right for a density of states and wrong here: a wedge is
    refused (:func:`_refuse_a_k_set_this_cannot_sum` says why), and unfolding it
    is not the escape it is for the nesting function, because unfolding a
    *wavefunction* means rotating it and not merely relabelling a scalar.

    So the whole grid is built instead -- ``KPoints.automatic`` with no
    rotations, which is what a ``nosym`` run gets -- and the spin degeneracy is
    applied through :func:`~defuqumat.system.kpoints.for_spin` (imported here as
    ``kpoints_for_spin``) for the reason ``denser_grid`` documents at length:
    every constructor applies it unconditionally, and a spinor band holds one
    electron.
    """
    if shift is None:
        shift = system.kpoints.shift or (0, 0, 0)
    return kpoints_for_spin(
        KPoints.automatic(
            tuple(int(n) for n in grid),
            tuple(int(s) for s in shift),
            system.cell,
            precision=system.kpoints.precision,
            rotations=None,
        ),
        system.nspin,
    )


# --------------------------------------------------------------------------
# the assembly
# --------------------------------------------------------------------------




def _resolved_degeneracy_tol(explicit, states) -> float:
    """The block tolerance for this run's states (``PLAN.md`` P149).

    On the re-solved branch every band was held to the fixed-density scalar
    ``ethr``; on the other the states are the SCF's own, whose empty bands in
    the window were converged only to ``empty_band_threshold(ethr)``, the 1e-5
    floor, against which :data:`~defuqumat.transport.green.DEGENERACY_TOL`'s
    1e-6 was the one real margin item 3 found. ``None`` resolves; a number
    is the caller's, warned about below the promise.
    """
    return degeneracy_tolerance(explicit, DEGENERACY_TOL, ethr=states.ethr,
                                empty_floor=not states.resolved,
                                site="the transport channel basis")


def _geometry(calculation) -> TransportGeometry:
    """The bundle :func:`_assemble` walks, out of a plane-wave run."""
    used = calculation.system
    basis = build_basis(used)
    return TransportGeometry(
        miller=np.asarray(basis.planewaves.miller(basis.smooth)),
        mask=np.asarray(basis.planewaves.mask),
        kcrystal=np.asarray(used.kpoints.crystal(used.cell)),
        kweights=np.asarray(used.kpoints.weights, dtype=float),
        cell=used.cell,
        npol=2 if calculation.noncolin else 1,
        apply_s=(calculation._spinor_overlap if calculation.noncolin
                 else calculation._overlap),
    )


def _assemble(geometry, wavefunctions, eigenvalues, points, *,
              exit_height, exit_axis, energies, broadening, spin,
              polarization, tip_spin, tip_polarization, incoherent,
              exit_region, method, smearing, degeneracy_tol=DEGENERACY_TOL,
              tip=None):
    """Sample the tip, build every ``S_k``, contract. One channel at a time.

    **A spinor's two components are two amplitude vectors, not one**, and what
    joins them is the tip's own spin structure. With a nonmagnetic tip the
    Landauer expression is traced over the tip's spin and the two components
    add incoherently,

        T = sum_s  a_s^T S a_s^*

    with ``a_s`` the amplitude vector of one spinor component and ``S`` the
    exit-plane overlap, which carries the *substrate's* spin acceptance inside
    it. It is a sum of two quadratic forms and not one form on a doubled
    vector: the two components leave through the same substrate but enter
    through independent tip channels.

    A **magnetic** tip couples through ``P_t = (1 + P n.sigma)/2`` instead of
    through the identity, and then the two components are contracted rather
    than added: ``T = Tr[P_t M]`` with ``M[s,s'] = a_s^T S a_{s'}^*``
    (:func:`defuqumat.transport.green.spin_transmission`). ``P_t = 1`` is the sum
    above, so ``tip_spin=None`` takes the branch it always took.

    **What is held, and why it no longer grows with the cell.** Everything here
    is host memory: the band solve is the only part of a transmission that
    runs on an accelerator. Three things bound it, and each changes the order a
    sum is added in and nothing else.

    * **One k-point at a time.** The sum over k is incoherent, ``kweights @
      term`` in every branch, so nothing is gained by holding two. A k-point's
      states are read from the store one at a time, so a store that lives on a
      device is never copied to the host whole.
    * **Only the bands the energy window lets through are sampled**
      (:func:`_band_window`). The on-shell amplitude is the square root of a
      Gaussian, and a band many broadenings from every requested energy carries
      nothing the map can show; its rows of ``S_k`` multiply an amplitude that
      is zero to round-off. ``S_k`` itself is built on every band, because the
      diagnostics below are properties of the substrate and not of the window.
    * **The tip pixels are taken in blocks** of :data:`_AMPLITUDE_BLOCK`
      complex amplitudes. The contraction is independent pixel by pixel, so
      the block decides only how many pixels are in flight: the amplitude
      array is ``(npol, n_window, pixels)`` with ``npol n_window pixels`` held
      at that size whatever the image and the cell.

    A flat tip plane is also **folded** before it is sampled
    (:func:`~defuqumat.transport.substrate.fold_onto_plane`): every pixel shares
    one crystal coordinate along an axis, so the sum over that Miller index is
    done once per band rather than once per pixel.

    **A tip orbital** (``tip``, a :class:`~defuqumat.transport.tip.TipAssembly`,
    ``PLAN.md`` P179) multiplies the window by Chen's ``D_b`` per plane wave
    **before** the fold, since ``(k+G)_z`` depends on the folded index, and
    samples one amplitude per orbital of the basis. Each channel is then a
    combination of those amplitudes, with its own coefficients per energy (the
    ``kappa(E)^-l``) and, on a wedge, per tip point, and goes through the same
    contraction as the point tip; the channels add. ``tip=None`` takes the old
    branch, unchanged. The diagnostics of the derivative rule (the Helmholtz
    residue and the tail noise) are taken on at most
    ``tip.diagnostic_points`` tip points.
    """
    miller = np.asarray(geometry.miller)
    mask = np.asarray(geometry.mask)
    kcrystal = np.asarray(geometry.kcrystal)
    kweights = np.asarray(geometry.kweights, dtype=float)
    volume = geometry.volume
    npol = int(geometry.npol)
    npwx = geometry.npwx
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    energies = np.atleast_1d(np.asarray(energies, dtype=float))
    points = np.atleast_2d(np.asarray(points, dtype=float))

    nspin, nk, nbnd = (int(n) for n in wavefunctions.shape[:3])
    projector, channel_scale = _substrate_acceptance(
        spin, polarization, npol, nspin)
    tip_projector, tip_scale = _tip_acceptance(
        tip_spin, tip_polarization, npol, nspin)
    # ``S`` without a Hamiltonian to hang it on, which the volume diagnostic
    # needs and the plane does not: the augmentation charge is zero in the
    # vacuum where both planes of a tunnelling geometry sit. ``None`` is the
    # identity, which is what a norm-conserving dataset's overlap is.
    apply_s = geometry.apply_s

    npts = points.shape[0]
    total = np.zeros((energies.shape[0], npts))
    total_incoherent = np.zeros_like(total) if incoherent else None
    top_band = np.zeros_like(total) if incoherent else None
    least, offdiagonal, hermiticity, channels = np.inf, [], 0.0, []
    if tip is not None:
        channel_totals = (np.zeros((energies.shape[0], tip.nchannels, npts))
                          if tip.channel_maps else None)
        diagnostic = np.unique(np.linspace(
            0, npts - 1, min(npts, int(tip.diagnostic_points))).astype(int))
        residue = np.zeros((4, energies.shape[0]))
        noise = np.zeros((2, len(tip.basis)))
        potential_there = None
        if diagnostic.size:
            potential_there = tip.potential_at(
                points[diagnostic] if tip.match is None
                else _feet(tip.match, points[diagnostic], geometry.cell)[0])

    # Every per-state factor at once, ``(nspin, nE, nk, nbnd)``: it is small,
    # and the window is decided from all of it.
    state_weights = np.stack([
        np.stack([amplitude_weights(eigenvalues[ispin], float(energy),
                                    broadening, method, smearing)
                  for energy in energies])
        for ispin in range(nspin)])
    # Two polarizers multiply: on a collinear run each is a weight on the
    # channel, and a channel the tip does not accept is one the substrate never
    # sees. The window is decided on these, so that a closed channel's states
    # set no scale for an open one's.
    scales = []
    for ispin in range(nspin):
        scale = 1.0 if channel_scale is None else channel_scale[ispin]
        if tip_scale is not None:
            scale *= tip_scale[ispin]
        scales.append(float(scale))
    windows = _band_window(state_weights, eigenvalues, method, scales,
                           tol=degeneracy_tol)
    flat = _flat_axis(points, miller)

    open_path = 0.0
    for ispin in range(nspin):
        scale = scales[ispin]
        open_path += scale
        # Which bands the band-count truncation actually cuts: the topmost
        # *multiplet*, in the same channel basis the denominator is taken in.
        top_multiplet = _top_multiplet_mask(eigenvalues[ispin], degeneracy_tol)

        for ik in range(nk):
            block = np.asarray(wavefunctions[ispin, ik])
            groups = plane_groups(miller[ik], exit_axis)
            if exit_region == "volume":
                overlap = volume_overlap(
                    block, mask[ik], npol,
                    overlap=(None if apply_s is None
                             else (lambda p, i=ik: apply_s(p, i))))
            else:
                overlap = exit_overlap(
                    block, miller[ik], exit_height, exit_axis,
                    geometry.cell, mask=mask[ik], npol=npol,
                    projector=projector, groups=groups,
                )
            bands = eigenvalues[ispin][ik]
            hermiticity, least = _diagnose(overlap, bands, hermiticity, least,
                                           channels, offdiagonal,
                                           tol=degeneracy_tol)

            rows = windows[ispin][ik]
            if scale == 0.0 or rows.size == 0:
                continue
            # The window's rows, copied out so the whole block can go before the
            # pixels are sampled.
            window = block.reshape((nbnd, npol * npwx))[rows]
            del block
            overlaps = overlap[np.ix_(rows, rows)][None]
            weight_of_k = kweights[ik:ik + 1]
            windowed = state_weights[ispin][:, ik, rows]
            in_window = bands[rows][None]
            cut = top_multiplet[ik, rows][None]

            def accumulate(amplitudes, ie, here):
                """Add one block of tip amplitudes at one energy to the maps.

                ``amplitudes`` is ``(npol, 1, n_window, pixels)``. Returns the
                coherent part that was added, for the per-channel maps.
                """
                weights = windowed[ie][None]
                if tip_projector is not None:
                    piece = scale * spin_transmission(
                        amplitudes, overlaps, weight_of_k, weights,
                        tip_projector, coherent=True)
                    total[ie, here] += piece
                    if incoherent:
                        # the resolved tolerance, as the window and the
                        # top-multiplet mask take it (audit 2026-11-15,
                        # ``transport-stm`` F1): at the 1e-6 default the
                        # rotation split a pair the mask kept whole
                        total_incoherent[ie, here] += scale * spin_transmission(
                            amplitudes, overlaps, weight_of_k, weights,
                            tip_projector, coherent=False,
                            eigenvalues=in_window, tol=degeneracy_tol)
                        top_band[ie, here] += scale * spin_transmission(
                            amplitudes, overlaps, weight_of_k,
                            weights * cut, tip_projector,
                            coherent=False, eigenvalues=in_window,
                            tol=degeneracy_tol)
                    return piece
                added = 0.0
                for component in range(npol):
                    piece = scale * transmission(
                        amplitudes[component], overlaps, weight_of_k,
                        weights, coherent=True)
                    total[ie, here] += piece
                    added = added + piece
                    if incoherent:
                        total_incoherent[ie, here] += scale * transmission(
                            amplitudes[component], overlaps, weight_of_k,
                            weights, coherent=False, eigenvalues=in_window,
                            tol=degeneracy_tol)
                        top_band[ie, here] += scale * transmission(
                            amplitudes[component], overlaps, weight_of_k,
                            weights * cut, coherent=False,
                            eigenvalues=in_window, tol=degeneracy_tol)
                return added

            if tip is None:
                sphere = _tip_sphere(window, miller[ik], mask[ik], kcrystal[ik],
                                     npol, flat, points, exit_axis, groups)
                pixels = max(1, int(_AMPLITUDE_BLOCK // (npol * rows.size)))
                for start in range(0, npts, pixels):
                    here = slice(start, min(start + pixels, npts))
                    coefficients, sphere_miller, sphere_k, sphere_mask = sphere
                    sampled = sample_wavefunctions(
                        coefficients, sphere_miller, sphere_k, points[here],
                        volume, mask=sphere_mask,
                    )
                    # ``(npol, 1, n_window, pixels)``: the spinor component
                    # leads, then the one k-point, which is the layout the
                    # contractions take.
                    amplitudes = np.moveaxis(sampled, 1, 0)[:, None]
                    del sampled
                    for ie in range(energies.shape[0]):
                        accumulate(amplitudes, ie, here)
                    del amplitudes
                continue

            # A tip orbital: Chen's D_b on the window, one sphere per orbital,
            # or the window continued into the vacuum from a matching plane and
            # the orbitals taken on the continued state (``match_height``).
            vectors = tip_vectors(miller[ik], kcrystal[ik], geometry.cell,
                                  tip.frame)
            live = np.asarray(mask[ik], dtype=bool)
            shaped = window.reshape((rows.size, npol, npwx))

            def multiplied_sphere(factor):
                return _tip_sphere(
                    (shaped * factor[None, None, :]).reshape(window.shape),
                    miller[ik], mask[ik], kcrystal[ik], npol, flat, points,
                    exit_axis, groups)

            factors = [multiplier(name, vectors) for name in tip.basis]
            if tip.match is None:
                point_groups = [(np.arange(npts), points,
                                 [multiplied_sphere(f) for f in factors])]
                diagnostic_at = points[diagnostic]
            else:
                point_groups = _continued_groups(
                    tip, window, npol, miller[ik], mask[ik], kcrystal[ik],
                    bands[rows], points, geometry.cell,
                    groups if tip.match["axis"] == exit_axis else None)
                diagnostic_at = _feet(tip.match, points[diagnostic],
                                      geometry.cell)[0]
            for index, where, spheres in point_groups:
                pixels = max(1, int(_AMPLITUDE_BLOCK
                                    // (npol * rows.size * (len(spheres) + 1))))
                for start in range(0, index.size, pixels):
                    here = index[start:start + pixels]
                    # ``(n_basis, npol, n_window, pixels)``
                    sampled = np.stack([
                        _sample_sphere(sphere, where[start:start + pixels], volume)
                        for sphere in spheres])
                    for ie in range(energies.shape[0]):
                        weights_e = tip.coefficients[ie]
                        for ic in range(tip.nchannels):
                            if tip.per_point:
                                combined = np.einsum(
                                    "pb,bsnp->snp", tip.at_points(ie, ic, here),
                                    sampled)
                            else:
                                combined = np.einsum("b,bsnp->snp",
                                                     weights_e[ic], sampled)
                            piece = accumulate(combined[:, None], ie, here)
                            if channel_totals is not None:
                                channel_totals[ie, ic, here] += piece
                    del sampled

            # How well the derivative rule holds here, on a few tip points: the
            # Helmholtz residue of the states themselves, and the noise a white
            # error of norm^2 ``ethr`` in the coefficients would put on each
            # orbital's amplitude against the amplitude itself.
            if diagnostic.size:
                # The raw states where the diagnostics are taken: at the tip
                # points, or at their feet on the matching plane, folded there
                # and not at the tip's height.
                at = diagnostic_at
                at_flat = _flat_axis(at, miller[ik])

                def raw_sphere(factor=None):
                    block_ = (window if factor is None else
                              (shaped * factor[None, None, :]).reshape(window.shape))
                    return _tip_sphere(block_, miller[ik], mask[ik], kcrystal[ik],
                                       npol, at_flat, at, exit_axis, groups)

                plain = _sample_sphere(raw_sphere(), at, volume)
                curved = _sample_sphere(
                    raw_sphere(multiplier(LAPLACIAN, vectors)), at, volume)
                squares = np.real(windowed) ** 2            # (nE, n_window)
                for ie in range(energies.shape[0]):
                    k2 = float(tip.kappa[ie]) ** 2
                    off = np.sum(np.abs(curved - k2 * plain) ** 2, axis=(0, 2))
                    on = np.sum(np.abs(k2 * plain) ** 2, axis=(0, 2))
                    weight = scale * kweights[ik]
                    residue[0, ie] += weight * float(squares[ie] @ off)
                    residue[1, ie] += weight * float(squares[ie] @ on)
                    if potential_there is not None and tip.plateau is not None:
                        # the two halves of the residue: the potential at the
                        # tip against the plateau, and what the basis cannot
                        # represent of the Kohn-Sham equation in the vacuum,
                        # where the nonlocal projectors are zero
                        height = potential_there[None, None, :] - float(tip.plateau)
                        vacuum = np.sum(np.abs(height * plain) ** 2, axis=(0, 2))
                        level = (potential_there[None, None, :]
                                 - bands[rows][None, :, None])
                        basis_error = np.sum(np.abs(curved - level * plain) ** 2,
                                             axis=(0, 2))
                        residue[2, ie] += weight * float(squares[ie] @ vacuum)
                        residue[3, ie] += weight * float(squares[ie] @ basis_error)
                if tip.ethr is not None:
                    npw_here = max(int(live.sum()), 1)
                    for ib, factor in enumerate(factors):
                        amplitude = _sample_sphere(raw_sphere(factor), at, volume)
                        signal = np.sum(np.abs(amplitude) ** 2, axis=(0, 2))
                        white = (float(tip.ethr) * float(np.sum(np.abs(factor[live]) ** 2))
                                 / (npw_here * volume) * diagnostic.size)
                        noise[0, ib] += scale * kweights[ik] * float(squares[0] @ signal)
                        noise[1, ib] += scale * kweights[ik] * float(squares[0].sum()) * white

    if not np.any(total > 0.0) and open_path == 0.0:
        # Two spin filters in series with nothing in common pass nothing, and
        # that is the answer rather than a k-set that misses the states: a
        # fully polarized tip on one channel of a collinear run and a fully
        # polarized substrate on the other leave no path at all. Saying the
        # k-set is at fault here would be a wrong diagnosis of a right number.
        warnings.warn(
            "the transmission is identically zero because the tip's and the "
            "substrate's spin acceptances leave no channel open between them: "
            "two fully polarized leads on opposite channels of a collinear run "
            "pass nothing. That is the answer, not a numerical accident",
            stacklevel=4,
        )
    elif not np.any(total > 0.0):
        # **A Gaussian delta returns exactly zero, not something small.** With
        # no state within a few ``broadening`` of the tip energy every
        # amplitude underflows and the map is identically 0.0 -- which reads
        # like a bug in the assembly and is a statement about the k-set. It is
        # P65's "a zero-bias image of a gapped run is identically zero" with a
        # second way in: a semimetal whose states sit at a symmetry point the
        # grid misses (a 4x4 mesh has no K, so graphene has nothing at E_F).
        warnings.warn(
            "the transmission is identically zero: no state lies within "
            f"{broadening:g} Ry of the tip energy on this k-set. Either the "
            "run is gapped there, or the grid misses the point the states sit "
            "at -- graphene's are at K, which a mesh whose divisions are not a "
            "multiple of three does not contain -- or, with a fully polarized "
            "lead on a spinor run, the states that do lie there carry the spin "
            "it rejects. Widen broadening=, move energies=, or use a grid that "
            "carries the states",
            stacklevel=4,
        )

    values = {"coherent": total}
    if incoherent:
        values["incoherent"] = total_incoherent
    if tip is not None and channel_totals is not None:
        values["channels"] = channel_totals
    notes = {
        "exit_region": exit_region,
        "npol": npol,
        # The open transmission channels, averaged over the k-set.
        "channels": float(np.mean(channels)) if channels else 0.0,
        # A Gram matrix is Hermitian; that it comes back Hermitian is a check
        # on the h3 sum and the grouping, and it is free.
        "hermiticity": hermiticity,
        # How much of the transmission the topmost band carries: the band-count
        # truncation, which the resolvent suppresses as 1/(E - e)^2 and which is
        # therefore mild here in a way a sum-over-states response never is.
        "band_edge_weight": (
            float("nan") if not incoherent or total_incoherent.sum() == 0.0
            else float(top_band.sum() / total_incoherent.sum())),
        # How many bands were sampled, out of how many there are: the window.
        "window": (int(sum(kept.size for row in windows for kept in row)),
                   int(nspin * nk * nbnd)),
    }
    if tip is not None:
        notes["tip"] = {
            # |nabla^2 psi - kappa^2 psi| / |kappa^2 psi| over the states at the
            # tip, weighted as the map weights them: how far the derivative
            # rule's condition is from holding. It also measures the cutoff in
            # the vacuum tail, not only the potential (plans/tip-orbitals.md,
            # section 5).
            "helmholtz_residue": [
                float(np.sqrt(num / den)) if den > 0.0 else float("nan")
                for num, den in zip(residue[0], residue[1])],
            # its first half, |V(r) - V_vac| psi against kappa^2 psi: whether
            # the tip is in the flat vacuum, which is the condition of Chen's
            # rule itself, and what moving the tip out improves
            "vacuum_condition": [
                float(np.sqrt(num / den)) if den > 0.0 else float("nan")
                for num, den in zip(residue[2], residue[1])],
            # its second half, |nabla^2 psi - (V - e) psi| against kappa^2 psi:
            # the Kohn-Sham equation in the vacuum, which a truncated basis
            # does not satisfy pointwise; what raising ecutwfc improves, and
            # what grows as the tail decays. It is a second derivative, so it
            # is the bound for a d orbital and pessimistic for a p one
            "basis_residue": [
                float(np.sqrt(num / den)) if den > 0.0 else float("nan")
                for num, den in zip(residue[3], residue[1])],
            # per orbital, the noise a white error of norm^2 ``ethr`` in every
            # state's coefficients would put on its amplitude at the tip,
            # against the amplitude: the derivative amplifies the large-G tail
            "tail_noise": (None if tip.ethr is None else {
                name: (float(np.sqrt(noise[1, ib] / noise[0, ib]))
                       if noise[0, ib] > 0.0 else float("nan"))
                for ib, name in enumerate(tip.basis)}),
            "diagnostic_points": int(diagnostic.size),
        }
    extras = {
        "least_eigenvalue": float(least),
        "offdiagonal_weight": float(np.mean(offdiagonal)) if offdiagonal else 0.0,
        "notes": notes,
    }
    return values, extras


#: Complex tip amplitudes held at once, ``npol x n_window x pixels`` -- 32 MB
#: of complex128, the size of :mod:`defuqumat.basis.sample`'s phase block. The
#: contraction makes about three more arrays of one component's size beside
#: it, so the assembly's own working set is of order 100 MB on any cell.
_AMPLITUDE_BLOCK = 2_000_000

#: An amplitude below this fraction of the largest at the same energy is not
#: sampled. The spectral amplitude of a Gaussian falls as ``exp(-x^2/2)`` with
#: ``x`` the distance in broadenings, so this is ``x = 9.1``; a Fermi-Dirac
#: delta's square root falls as ``exp(-|x|/2)`` and reaches it at ``x = 84``.
#: ``None`` samples every band, which is the reference the window is tested
#: against.
_WINDOW_TOL = 1.0e-18


def _band_window(weights, eigenvalues, method, scales=None, tol=DEGENERACY_TOL):
    """Per channel and k-point, the bands whose amplitude can reach the map.

    ``weights`` is ``(nspin, nE, nk, nbnd)``, the per-state factor of
    :func:`~defuqumat.transport.green.amplitude_weights` at every energy, and
    ``scales`` the weight each channel enters the map with, which is what a
    spin-selective lead on a collinear run is (``None``: every channel at 1).
    A band is kept if, **at some energy**, its factor times the square root of
    its channel's weight is above :data:`_WINDOW_TOL` of the largest such
    product at that energy over every channel, k-point and band.

    **The reference is the map's own, and two things follow from that.** It is
    not the k-point's own, because a k-point far from every state would
    otherwise keep bands whose contribution is nothing on the map's scale. And
    a channel the leads do not accept sets no scale for one they do: with
    ``spin="up"`` a down state on the energy would otherwise push every up
    tail below the threshold, and the up map, which is those tails, would read
    zero. With the weights in, a dropped term ``scale a_n a_m* S_nm`` is below
    ``_WINDOW_TOL`` of the map's largest term, pixel by pixel, times the ratio
    of the two bands' ``|psi|`` at that pixel and their overlaps.

    **What it does not see is a spin projector inside a channel**: a spinor
    run's polarized substrate or tip acts on the spin of each state, and a
    state of the rejected spin still counts here at its full amplitude. With a
    fully polarized lead and only such states near the energy, the window
    drops the accepted states' tails, which are below 1e-18 of the unpolarized
    map there, and the polarized map reads zero rather than those tails.

    **A degenerate block is kept whole.** The incoherent map is a diagonal in
    the substrate's channel basis, which rotates inside each block
    (:func:`~defuqumat.transport.green.channel_basis`), and a block cut in two
    would rotate a different pair: the members of a block have equal energies
    to ``DEGENERACY_TOL`` and so near-equal factors, and a threshold can still
    fall between them.

    ``method = "resolvent"`` keeps everything: ``1/(E - e + i eta)`` is nowhere
    small enough to drop, which is the reason that method does not converge.

    Returns ``windows[ispin][ik]``, an ascending integer index array.
    """
    weights = np.asarray(weights)
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    nspin, _, nk, nbnd = weights.shape
    every = np.arange(nbnd)
    if _WINDOW_TOL is None or method.strip().lower() == "resolvent":
        return [[every for _ in range(nk)] for _ in range(nspin)]
    root = np.sqrt(np.ones(nspin) if scales is None
                   else np.clip(np.asarray(scales, dtype=float), 0.0, None))
    size = np.abs(weights) * root[:, None, None, None]
    reference = size.max(axis=(0, 2, 3))
    reached = (size > _WINDOW_TOL * reference[None, :, None, None]).any(axis=1)
    windows = []
    for ispin in range(nspin):
        row = []
        for ik in range(nk):
            keep = reached[ispin, ik].copy()
            if keep.any():
                for block in multiplets(eigenvalues[ispin, ik], tol):
                    if keep[block].any():
                        keep[block] = True
            row.append(np.flatnonzero(keep))
        windows.append(row)
    return windows


def _flat_axis(points, miller):
    """The lattice axis every tip point shares a crystal coordinate along, or ``None``.

    A map made with ``height=`` is one, exactly: the plane's origin and both
    edges carry the same coordinate along ``axis`` and the points are built
    from them with nothing added along it. When more than one axis qualifies
    -- a single tip point -- the fold goes along the one whose Miller indices
    run furthest, which is the stacking axis of a slab and the one that folds
    the most plane waves into each column.
    """
    constant = [c for c in range(3) if np.ptp(points[:, c]) == 0.0]
    if not constant:
        return None
    reach = [int(np.ptp(np.asarray(miller)[..., c])) for c in constant]
    return constant[int(np.argmax(reach))]


def _tip_sphere(window, miller, mask, kcrystal, npol, flat, points, exit_axis,
                groups):
    """``(coefficients, miller, k, mask)`` to sample one k-point's window with.

    The sphere itself where the tip points are not on one lattice plane; the
    sphere folded onto that plane where they are, with the plane's coordinate
    and the k-point's along it already in the coefficients, so the sampler
    sums over ``h_par`` alone and the phase it adds along ``flat`` is zero.
    """
    npw = miller.shape[0]
    if flat is None:
        return window.reshape((-1, npol, npw)), miller, kcrystal, mask
    folded, inplane = fold_onto_plane(
        window, miller, float(points[0, flat]), flat, npol=npol, mask=mask,
        k_along=float(kcrystal[flat]),
        groups=groups if flat == exit_axis else None,
    )
    lateral = np.array(kcrystal, dtype=float)
    lateral[flat] = 0.0
    return folded, inplane, lateral, None


def _sample_sphere(sphere, points, volume):
    """``(npol, n_window, npoints)``: one :func:`_tip_sphere` at some points."""
    coefficients, sphere_miller, sphere_k, sphere_mask = sphere
    sampled = sample_wavefunctions(coefficients, sphere_miller, sphere_k,
                                   points, volume, mask=sphere_mask)
    return np.moveaxis(sampled, 1, 0)


def _feet(match, points, cell):
    """``(feet, distances)``: each tip point's foot on the matching plane.

    The foot is the point of the matching plane straight below the tip along
    the normal -- not at the same in-plane crystal coordinates, which differ
    from it when ``a3`` is tilted -- and the distance is in bohr, positive on
    the tip side.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    axis, side = int(match["axis"]), int(match["side"])
    distance = np.mod(side * (points[:, axis] - float(match["height"])), 1.0) \
        * float(match["spacing"])
    shift = np.outer(distance, np.asarray(match["normal"], dtype=float)) \
        @ np.linalg.inv(np.asarray(cell.at, dtype=float))
    return points - shift, distance


def _continued_groups(tip, window, npol, miller, mask, kcrystal, energies,
                      points, cell, groups):
    """``[(indices, feet, spheres)]``: one group per tip height, continued.

    The window is folded onto the matching plane once, then each in-plane
    component is carried up by ``exp(-int_0^d kappa_nG(t) dt)`` with its own
    state's decay through the planar average of the potential
    (:func:`~defuqumat.transport.tip.continued_components`; the flat vacuum
    when the match carries no profile), and each orbital is the multiplier
    evaluated at the complex ``Q``. The spheres are
    sampled at the feet of the tip points, in the matching plane's in-plane
    basis, exactly as a folded flat plane is.
    """
    match = tip.match
    axis = int(match["axis"])
    folded, inplane = fold_onto_plane(
        window, miller, float(match["height"]), axis, npol=npol, mask=mask,
        k_along=float(kcrystal[axis]), groups=groups)
    lateral = np.array(kcrystal, dtype=float)
    lateral[axis] = 0.0
    feet, distance = _feet(match, points, cell)
    out = []
    for value in np.unique(np.round(distance, 10)):
        index = np.flatnonzero(np.round(distance, 10) == value)
        wavevectors, decay = continued_components(
            inplane, lateral, cell, match, energies, float(value))
        in_frame = wavevectors @ np.asarray(tip.frame, dtype=float).T
        spheres = [((folded * (decay * multiplier(name, in_frame))[:, None, :]),
                    inplane, lateral, None) for name in tip.basis]
        out.append((index, feet[index], spheres))
    return out


def _diagnose(overlap, bands, hermiticity, least, channels, offdiagonal,
              tol=DEGENERACY_TOL):
    """What one ``S_k`` says about the substrate, on every band.

    Returns the running ``(hermiticity, least)`` and appends to ``channels``
    and ``offdiagonal``.
    """
    overlaps = overlap[None]
    hermiticity = max(hermiticity, float(
        np.abs(overlaps - np.conj(np.swapaxes(overlaps, 1, 2))).max()))
    hermitian = 0.5 * (overlaps + np.conj(np.swapaxes(overlaps, 1, 2)))
    spectrum = np.linalg.eigvalsh(hermitian)
    least = min(least, float(spectrum.min()))
    # How many independent ways there are through the substrate: the
    # participation ratio of S_k's spectrum, which is the number of open
    # transmission channels. In the vacuum it is close to **one** -- every
    # band's evanescent tail has nearly the same shape on the plane and differs
    # only by a coefficient -- and that is precisely why the interference here
    # is large rather than a correction: the plane sees one amplitude, so what
    # tunnels is |sum_n a_n c_n|^2 and not sum |a_n|^2.
    positive = np.clip(spectrum, 0.0, None)
    norms2 = (positive ** 2).sum(axis=1)
    channels.extend(
        np.where(norms2 > 0.0, positive.sum(axis=1) ** 2
                 / np.where(norms2 > 0.0, norms2, 1.0), 0.0))
    # In the channel basis, so that "how much sits off the diagonal" is a
    # property of the substrate and not of which basis the eigensolver
    # returned inside a multiplet.
    u = channel_basis(overlaps, np.asarray(bands)[None], tol)
    rotated = np.einsum("kni,knm,kmj->kij", u.conj(), overlaps, u,
                        optimize=True)
    norms = np.linalg.norm(rotated, axis=(1, 2))
    diagonals = np.linalg.norm(np.einsum("knn->kn", rotated), axis=1)
    offdiagonal.extend(
        np.sqrt(np.clip(norms ** 2 - diagonals ** 2, 0.0, None))
        / np.where(norms > 0.0, norms, 1.0))
    return hermiticity, least



def _assemble_momentum(calculation, wavefunctions, eigenvalues, *,
                       exit_height, heights, exit_axis, energies, broadening,
                       spin, polarization, method, smearing, say=None,
                       degeneracy_tol=None, tip=None):
    """A Gram matrix per plane per k-point, then one trace. No real-space sampling.

    The whole cost of :func:`_assemble` is the ``(npol, nk, nbnd, npoints)``
    array of tip amplitudes; there is none here, because a plane tip integrates
    the map away analytically. What is allocated is ``(nk, nbnd, nbnd)`` per
    plane, and the energy loop is free on top of it -- the overlaps do not
    depend on ``E`` and only the per-state weight does, which is the same
    observation the map's docstring makes. **With a tip orbital** the energy
    enters the tip plane's Gram matrix too, through the coefficients ``C_b
    kappa(E)^-l`` of each channel, and only there: the plane holds one Gram
    matrix per pair of basis orbitals, ``(nb, nb, nk, nbnd, nbnd)``, and each
    channel's at each energy is the contraction ``sum_bb' C_b^* C_b' G_bb'``,
    made when it is used (audit 2026-11-20 #7). Before, one Gram matrix was
    built and stored per energy and per channel, ``(nE, nc, nk, nbnd,
    nbnd)``, 3.3 GB at 21 energies of a ``p`` tip on 900 k-points and 60
    bands. **The height axis is free in the same
    sense and for a different reason**: the *bands* do not depend on where the
    tip is, so a sweep pays one extra Gram matrix per height against a whole
    band solve.

    **A spinor's two components are added, not contracted**, which is the
    nonmagnetic-tip trace of :func:`_assemble`; ``exit_overlap`` already sums
    them when ``projector`` is ``None``, and the substrate's own acceptance goes
    inside it exactly as it does there. The two heights use the *same*
    projector: it describes which spins leave, and the tip plane is where they
    come from.
    """
    used = calculation.system
    basis = build_basis(used)
    miller = np.asarray(basis.planewaves.miller(basis.smooth))
    mask = np.asarray(basis.planewaves.mask)
    kweights = np.asarray(used.kpoints.weights, dtype=float)
    npol = 2 if calculation.noncolin else 1

    projector, channel_scale = _substrate_acceptance(
        spin, polarization, npol, wavefunctions.shape[0])

    nspin, nk, nbnd, _ = wavefunctions.shape
    shape = (len(heights), energies.shape[0], nk)
    columns = {name: np.zeros(shape) for name in
               ("weight", "tersoff_hamann", "bare", "incoherent")}
    least, hermiticity = np.inf, 0.0

    def gram_at(block_of, plane_height):
        out = np.empty((nk, nbnd, nbnd), dtype=complex)
        for ik in range(nk):
            out[ik] = exit_overlap(
                block_of(ik), miller[ik], plane_height, exit_axis, used.cell,
                mask=mask[ik], npol=npol, projector=projector,
            )
        return out

    kcrystal = np.asarray(used.kpoints.crystal(used.cell))
    plane_scale = surface_area(used.cell, exit_axis) / float(used.cell.volume)

    def tip_grams_at(block_of, plane_height):
        """``(nb, nb, nk, nbnd, nbnd)``: the tip plane's Gram matrix of each
        pair of basis orbitals, ``G_bb' = scale (D_b psi)^dagger (D_b' psi)``
        on the plane, from the coefficients multiplied by ``D_b`` (P179). A
        channel's is :func:`_channel_gram` of it. One product of the stacked
        ``(nb nbnd, npol, ng)`` array gives every pair, the spin acceptance
        included, so this is :func:`folded_gram` exactly as one channel takes
        it."""
        nb = len(tip.basis)
        out = np.empty((nb, nb, nk, nbnd, nbnd), dtype=complex)
        for ik in range(nk):
            block = np.asarray(block_of(ik)).reshape((nbnd, npol, -1))
            if tip.match is not None:
                # continued from the matching plane to this one (P179)
                match = tip.match
                base, inplane = fold_onto_plane(
                    block.reshape((nbnd, -1)), miller[ik], float(match["height"]),
                    exit_axis, npol=npol, mask=mask[ik])
                lateral = np.array(kcrystal[ik], dtype=float)
                lateral[exit_axis] = 0.0
                # Only the bands below the vacuum level decay into it; the rest
                # are rows that the on-shell weights zero, which is checked.
                below = eigenvalues_of_k[ik] < float(match["plateau"])
                if not np.all(below) and (np.max(weight_reach[ik][~below])
                                          > _WINDOW_TOL * np.max(weight_reach)):
                    raise ValueError(
                        "a band above the vacuum level carries weight at a "
                        "requested energy, so it would have to be continued from "
                        "the matching plane and it does not decay; narrow the "
                        "energies or drop match_height")
                distance = float(np.mod(match["side"] * (plane_height
                                                         - match["height"]), 1.0)
                                 * match["spacing"])
                wavevectors, decay = continued_components(
                    inplane, lateral, used.cell, match,
                    np.where(below, eigenvalues_of_k[ik],
                             float(match["plateau"]) - 1.0), distance)
                in_frame = wavevectors @ np.asarray(tip.frame).T
                decay = decay * below[:, None]
                folded = np.stack([
                    base * (decay * multiplier(name, in_frame))[:, None, :]
                    for name in tip.basis])
            else:
                vectors = tip_vectors(miller[ik], kcrystal[ik], used.cell,
                                      tip.frame)
                folded = np.stack([
                    fold_onto_plane(
                        (block * multiplier(name, vectors)[None, None, :]).reshape(
                            (nbnd, -1)),
                        miller[ik], plane_height, exit_axis, npol=npol,
                        mask=mask[ik])[0]
                    for name in tip.basis])            # (nb, nbnd, npol, ng)
            stacked = folded.reshape((nb * nbnd,) + folded.shape[2:])
            gram = folded_gram(stacked, plane_scale, npol=npol,
                               projector=projector)
            out[:, :, ik] = gram.reshape((nb, nbnd, nb, nbnd)).transpose(
                0, 2, 1, 3)
        return out

    def check(gram, hermiticity, least):
        """A Gram matrix is Hermitian and positive: the running diagnostics."""
        hermiticity = max(hermiticity, float(
            np.abs(gram - np.conj(np.swapaxes(gram, 1, 2))).max()))
        hermitian = 0.5 * (gram + np.conj(np.swapaxes(gram, 1, 2)))
        return hermiticity, min(least, float(np.linalg.eigvalsh(hermitian).min()))

    for ispin in range(nspin):
        scale = 1.0 if channel_scale is None else channel_scale[ispin]
        block_of = lambda ik, s=ispin: np.asarray(wavefunctions[s, ik])
        eigenvalues_of_k = np.asarray(eigenvalues[ispin])
        # how far each band's on-shell weight reaches, over every energy: what
        # says a band above the vacuum level may be left out of a continuation
        weight_reach = np.max(np.abs(np.stack([
            amplitude_weights(eigenvalues_of_k, float(energy), broadening,
                              method, smearing) for energy in energies])), axis=0)
        exit_gram = gram_at(block_of, exit_height)
        for ih, plane_height in enumerate(heights):
            if say is not None:
                say(f"  tip plane {ih + 1} of {len(heights)} "
                    f"at crystal height {float(plane_height):.4f}")
            if tip is None:
                tip_gram = gram_at(block_of, float(plane_height))
                checked = (exit_gram, tip_gram)
            else:
                basis_grams = tip_grams_at(block_of, float(plane_height))
                # each channel's Gram matrix is checked where it is made, below
                checked = (exit_gram,)
            for gram in checked:
                hermiticity, least = check(gram, hermiticity, least)

            for ie, energy in enumerate(energies):
                weights = amplitude_weights(
                    eigenvalues[ispin], float(energy), broadening, method,
                    smearing)
                if tip is not None:
                    # One trace per incoherent channel; ``bare`` does not see
                    # the tip and is taken once.
                    for ic in range(tip.nchannels):
                        tip_gram = _channel_gram(basis_grams,
                                                 tip.coefficients[ie, ic])
                        hermiticity, least = check(tip_gram, hermiticity, least)
                        here = momentum_weights(exit_gram, tip_gram,
                                                kweights, np.real(weights),
                                                eigenvalues=eigenvalues[ispin],
                                                tol=degeneracy_tol)
                        for name, column in here.items():
                            if name != "bare" or ic == 0:
                                columns[name][ih, ie] += scale * column
                    continue
                # the incoherent column decides a block by this tolerance
                # (audit 2026-11-15, ``transport-stm`` F2)
                here = momentum_weights(exit_gram, tip_gram, kweights,
                                        np.real(weights),
                                        eigenvalues=eigenvalues[ispin],
                                        tol=degeneracy_tol)
                for name, column in here.items():
                    columns[name][ih, ie] += scale * column

    notes = {
        "bands": int(nbnd),
        "planes": (tuple(map(float, heights)), float(exit_height)),
        # What the plane sees of the topmost multiplet: the band-count
        # truncation measure, in the same spirit as the map's.
        "top_multiplet_share": _top_multiplet_share(
            eigenvalues, energies, broadening, smearing),
    }
    return columns, {"least_eigenvalue": float(least),
                     "hermiticity": float(hermiticity), "notes": notes}


def _channel_gram(basis_grams, coefficients):
    """``(nk, nbnd, nbnd)``: one channel's tip Gram matrix from the basis ones.

    ``basis_grams`` is ``(nb, nb, nk, nbnd, nbnd)`` with ``G_bb'`` the plane
    integral of ``(D_b psi)^dagger (D_b' psi)`` and ``coefficients`` the
    channel's ``(nb,)`` at one energy; the channel ``F = sum_b C_b D_b psi``
    has ``F^dagger F = sum_bb' C_b^* C_b' G_bb'``, bilinear in the folded
    arrays as :func:`folded_gram` is (audit 2026-11-20 #7).
    """
    coefficients = np.asarray(coefficients)
    return np.einsum("b,c,bcknm->knm", coefficients.conj(), coefficients,
                     basis_grams, optimize=True)


def _top_multiplet_share(eigenvalues, energies, broadening, smearing):
    """How much of the answer the highest band carries -- a truncation measure.

    A band sum stops somewhere, and the honest question is not "how many bands"
    but "how much is the last one worth". The highest band's amplitude weight,
    summed over the k-set and divided by every band's, is that number: it is
    zero when the band set reaches past the window and grows as the window
    approaches the top of it.

    It uses the run's **own** delta rather than a Gaussian: a Fermi-Dirac one
    of the same width is 2.1x wider in full width and still carries 1.3e-3 of
    its peak eight widths out, so a diagnostic hardcoded to a Gaussian would
    say the truncation was harmless on exactly the shape where it is not.
    """
    eigenvalues = np.asarray(eigenvalues)
    from defuqumat.stm.image import smeared_delta

    share = 0.0
    for energy in np.atleast_1d(energies):
        delta = smeared_delta((float(energy) - eigenvalues) / broadening,
                              smearing)
        total = float(delta.sum())
        if total > 0.0:
            share = max(share, float(delta[..., -1].sum()) / total)
    return share


def _warn_if_the_planes_do_not_straddle(system, axis, exit_height, height):
    """Both planes in the vacuum, with the atoms between them.

    A cell is periodic, so "above" and "below" mean nothing until the atoms say
    where they are -- and a tip plane on the *same* side as the exit plane is a
    perfectly well-defined number that is not a transmission through anything.
    """
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    along = np.sort(positions[:, axis] % 1.0)
    lo, hi = float(along[0]), float(along[-1])
    inside = [name for name, s in (("the exit plane", exit_height % 1.0),
                                   ("the tip plane", height % 1.0))
              if lo - 1.0e-9 <= s <= hi + 1.0e-9]
    if inside:
        warnings.warn(
            f"{' and '.join(inside)} sits inside the slab, whose atoms span "
            f"[{lo:.3f}, {hi:.3f}] along axis {axis}: the material has to lie "
            "between the two planes for this to be a transmission through it",
            stacklevel=3,
        )
    elif (exit_height % 1.0 < lo) == (height % 1.0 < lo):
        warnings.warn(
            f"both planes are on the same side of the slab (atoms span "
            f"[{lo:.3f}, {hi:.3f}] along axis {axis}): nothing tunnels through "
            "the material between a tip and a substrate that are both above it",
            stacklevel=3,
        )


def _top_multiplet_mask(eigenvalues, tol: float = DEGENERACY_TOL):
    """``(nk, nbnd)``: which bands share the topmost band's multiplet.

    **The band-count diagnostic is a diagonal, and rule D4 says a diagonal is
    not invariant under the rotation a degenerate eigensolver is free in.** The
    quantity is "how much of the transmission the topmost band carries", and it
    was built from the raw diagonal of the *single* topmost band -- so wherever
    that band sits in a multiplet it depended on which basis the solver
    happened to return, while the denominator it was divided by had already
    been rotated into the substrate's channels (:func:`channel_basis`). Two
    bases, one ratio, and the check that certifies the truncation was itself
    the thing rule D4 says cannot be trusted band by band.

    Taking the whole multiplet fixes both halves at once, and it is also the
    better diagnostic: a truncation at ``nbnd`` cuts the multiplet, not one
    member of it.

    The grouping rule is :func:`channel_basis`'s own, read from the one place
    it is written (:func:`~defuqumat.transport.green.multiplets`), so the mask
    and the rotation always agree about where the block is.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    nk, nbnd = eigenvalues.shape
    mask = np.zeros((nk, nbnd), dtype=float)
    for ik in range(nk):
        mask[ik, multiplets(eigenvalues[ik], tol)[-1]] = 1.0
    return mask


def _substrate_acceptance(spin, polarization, npol, nspin):
    """The substrate's spin selection: a 2x2 matrix, or a weight per channel."""
    if spin is None:
        return None, None
    if npol == 2:
        return spin_projector(spin, polarization), None
    if nspin == 2:
        return None, _collinear_acceptance(spin, polarization)
    raise NotImplementedError(
        "a spin-selective substrate needs a magnetization to select from and "
        "this run has none: every direction would take half of everything, "
        "which is the charge map again"
    )


def _tip_acceptance(spin, polarization, npol, nspin):
    """The **tip's** spin selection: a 2x2 matrix, or a weight per channel.

    The mirror image of :func:`_substrate_acceptance` and physically the more
    familiar of the two -- this is the magnetic tip of spin-polarized STM,
    P65's ``spin``. It is spelled ``tip_spin`` here only because the substrate
    got the plain name first.

    On a **collinear** run it is exact rather than approximate: spin is
    conserved through the junction, the two channels are two independent
    calculations, and a polarized tip is the weight ``(1 +- P)/2`` on each --
    the same three lines the substrate's acceptance is. The two weights then
    simply multiply, which is a series of two spin filters.
    """
    if spin is None:
        return None, None
    if npol == 2:
        return spin_projector(spin, polarization, what="tip"), None
    if nspin == 2:
        return None, _collinear_acceptance(spin, polarization, what="tip")
    raise NotImplementedError(
        "a spin-polarized tip needs a magnetization to couple to and this run "
        "has none: every direction would take half of everything, which is the "
        "charge map again"
    )


def _collinear_acceptance(spin, polarization, what: str = "substrate"):
    """``(1 +- P)/2`` per channel -- P65's ``[rho + P n.m]/2``, one level down.

    A collinear run's two channels are two calculations, so a polarized lead is
    a weight on each rather than a matrix between them. The identity is the
    same one :func:`defuqumat.stm.image.project_spin` writes:
    ``[rho + P m]/2 = (1+P)/2 rho_up + (1-P)/2 rho_down``.
    """
    from defuqumat.stm.image import _collinear_axis

    axis = _collinear_axis(spin)
    p = float(polarization) * axis
    if not -1.0 <= float(polarization) <= 1.0:
        raise ValueError(
            f"the {what} polarization must be in [-1, 1], got {polarization}")
    return (0.5 * (1.0 + p), 0.5 * (1.0 - p))


def _label(spin):
    """A direction as something a result object can carry and print."""
    if spin is None:
        return None
    if isinstance(spin, str):
        return spin
    return tuple(float(c) for c in np.ravel(spin))


# --------------------------------------------------------------------------
# where the tip goes, which energies, and what is refused
# --------------------------------------------------------------------------


def _tip_points(cell, height, axis, plane, shape, tip,
                span=(1.0, 1.0, 1.0)):
    """``(geometry, points)``: a plane to make a map on, or explicit points.

    ``span`` is how far the plane reaches along each lattice vector, one cell
    by default and ``n_i`` for an ultracell map (``PLAN.md`` P89).
    """
    if tip is not None:
        if height is not None or plane is not None:
            raise ValueError(
                "tip= gives the tip positions explicitly and height=/plane= "
                "build them from a plane: pass one or the other"
            )
        points = np.atleast_2d(np.asarray(tip, dtype=float))
        if points.shape[-1] != 3:
            raise ValueError(
                f"tip points are (np, 3) crystal coordinates, got {points.shape}")
        return None, points
    geometry = _plane(cell, height, axis, plane, shape, span=span)
    return geometry, geometry.flat()


def _check_bias_axis(bias, nenergies, broadening):
    """The bias window's own axis, checked **at the door**.

    It needs none of the run -- only ``bias``, ``nenergies`` and ``broadening``
    -- so it is called before the fixed-density re-solve a ``grid=`` asks for,
    rather than from :func:`_energies` alone, which runs after it. Being refused
    after paying for an NSCF is the thing ``OPEN.md`` Part VI item 1 calls
    refusing at the door, one entry point over.
    """
    if bias is None:
        return
    if int(nenergies) < 2:
        raise ValueError(
            f"integrating a bias window needs at least two points, got "
            f"{nenergies}: without bias= a single energy is the zero-bias "
            "conductance"
        )
    # **A trapezoid cannot integrate a delta it does not resolve**, the same
    # guard :meth:`defuqumat.stm.spectrum.STMSpectrum.current` carries and for the
    # same reason. ``amplitude_weights`` is the square root of the smeared
    # delta and the transmission squares it back, so the integrand is the delta
    # itself and the threshold is the delta's. Measured on ``h-sheet.in`` at
    # ``broadening = 0.02`` Ry over a 0.24 Ry window, against a ``w/8`` axis:
    # 0.99917 at ``h = w/2``, 0.99673 at ``w``, **1.00977 at ``2w``**, 0.29828
    # at ``4w`` and 0.12112 at ``12w`` -- so the failure is not monotone either,
    # and a coarse axis reads high before it collapses.
    width = float(broadening)
    step = abs(float(bias)) / (int(nenergies) - 1)
    # One point per width is the boundary and it passes, at 0.997. The tolerance
    # is there so that a window built to land exactly on it does not fail on the
    # last bit of the division.
    if step > width * (1.0 + 1.0e-8):
        needed = int(np.ceil(abs(float(bias)) / width)) + 1
        raise ValueError(
            f"the bias window steps {step:.3e} Ry where the leads let states "
            f"through over {width:.3e} Ry, so the trapezoid steps over the "
            "levels rather than integrating them and the current would be "
            "wrong by orders rather than by per cent -- and it can read high "
            f"before it reads low. Use nenergies >= {needed}, or a wider "
            "broadening=, which is what a window meant to be integrated wants"
        )


def _energies(energies, levels, bias, nenergies, broadening):
    """The energies in Ry: one, a list, or a bias window to integrate over."""
    if energies is None:
        fermi = levels.get("fermi_energy")
        if fermi is None:
            homo, lumo = levels.get("homo"), levels.get("lumo")
            if homo is None or lumo is None:
                raise ValueError(
                    "this run has no Fermi level to put the tip at: pass "
                    "energies= in Ry"
                )
            fermi = 0.5 * (float(homo) + float(lumo))
            warnings.warn(
                "this run has fixed occupations, so there is no Fermi level: "
                f"the energy is the middle of the gap, {fermi:.4f} Ry",
                stacklevel=3,
            )
        energies = float(fermi)
    grid = np.atleast_1d(np.asarray(energies, dtype=float))

    if bias is None:
        return grid
    if grid.size != 1:
        raise ValueError(
            "a bias window starts at one energy: pass a scalar energies= with "
            "bias=, or a list of energies without it"
        )
    # Both of the window's own checks, so that calling this without having gone
    # through the door is still guarded; the entry points call it first.
    _check_bias_axis(bias, nenergies, broadening)
    low, high = sorted((float(grid[0]), float(grid[0]) + float(bias)))
    return np.linspace(low, high, int(nenergies))


def _vertical_wedge(system, exit_axis, spin, tip_spin):
    """The group a vertical map's wedge is completed with, or ``None``.

    **This was** :func:`_refuse_a_k_set_this_cannot_sum`'s **refusal**, which
    said that a wedge sums to the map symmetrised over the whole point group
    while only the subgroup keeping the exit plane in place belongs to the
    geometry -- a mirror through the slab exchanges the tip side with the
    substrate side. Both halves are true and neither needs the whole grid. The
    term at the image ``gk`` of a wedge point is the term at ``k`` *of the
    image geometry*: tip at ``g^-1 r`` and exit plane at ``g^-1`` of the exit
    plane, which for a mirror through the slab is the plane on the other side.
    So the wedge is completed by evaluating it in every image geometry and
    averaging (:func:`_completed_on_a_wedge`), which is exact, rather than by
    pretending the mirror is a symmetry of the junction, which it is not.

    Still refused: what :func:`~defuqumat.system.wedge.wedge_group` refuses (a
    set the group does not tile, a reduced set under ``nosym``, a magnetic
    group), a spin-selective lead on a wedge, whose acceptance is an axial
    vector the operations turn, and an operation that tilts the stacking axis
    rather than keeping it or reversing it.
    """
    from defuqumat.system.wedge import wedge_group

    crystal = np.asarray(system.kpoints.crystal(system.cell))
    along = np.unique(np.round(crystal[:, exit_axis], 8))
    if along.size > 1:
        _refuse_a_k_set_this_cannot_sum(system, exit_axis)
    group = wedge_group(system, quantity="a vertical transmission map")
    if group is None:
        return None
    if spin is not None or tip_spin is not None:
        raise NotImplementedError(
            "a spin-selective lead on a symmetry-reduced k-set is not "
            "implemented: the lead's acceptance is an axial vector that the "
            "operations completing the wedge turn. Run the whole grid "
            "(grid=, or nosym = .true.)"
        )
    return group


def _completed_on_a_wedge(group, geometry, wavefunctions, eigenvalues, points,
                          exit_height, exit_axis, system, pseudos, options):
    """The vertical map on a wedge, averaged over every image geometry.

    For an operation ``c -> c M + t`` (crystal rows) the tip goes to ``r M + t``
    and the exit plane, ``c_axis = h``, to ``c_axis = h M[axis, axis] +
    t_axis`` -- a plane again only when ``M`` keeps the stacking axis, which a
    slab's operations do. The operations are grouped by where they put the exit
    plane (two places at most: here, and through a mirror), and each group is
    one :func:`_assemble` over all of its tip images.
    """
    keep = ~np.asarray(group.antiunitary)
    rotations = np.asarray(group.crystal)[keep]
    shifts = np.asarray(group.translations)[keep]
    others = [i for i in range(3) if i != exit_axis]
    if np.any(np.abs(rotations[:, others, exit_axis]) > 1e-8):
        raise NotImplementedError(
            "a vertical transmission map on this symmetry-reduced k-set is "
            "refused: one of the operations completing the wedge tilts the "
            "stacking axis rather than keeping or reversing it, so it carries "
            "the exit plane onto no plane. Run the whole grid"
        )
    heights = np.mod(exit_height * rotations[:, exit_axis, exit_axis]
                     + shifts[:, exit_axis], 1.0)
    heights = np.round(heights, 10) % 1.0
    _refuse_an_augmented_plane(system, pseudos, exit_axis,
                               tuple(float(h) for h in np.unique(heights)),
                               "the exit plane's image")
    points = np.atleast_2d(np.asarray(points, dtype=float))
    total, extras = None, None
    tip = options.get("tip")
    for height in np.unique(heights):
        chosen = np.flatnonzero(heights == height)
        images = (np.einsum("pi,sij->spj", points, rotations[chosen])
                  + shifts[chosen][:, None, :]).reshape(-1, 3)
        here = options
        if tip is not None:
            # The orbital goes with the tip: a p lobe is a polar vector and the
            # mirror through the slab flips pz (P179). ``None`` is a tip every
            # operation leaves as it is.
            turned = _turned_tips(tip, rotations[chosen], geometry.cell,
                                  points.shape[0])
            if turned is not None:
                here = {**options, "tip": turned}
        values, found = _assemble(geometry, wavefunctions, eigenvalues, images,
                                  exit_height=float(height), **here)
        summed = {key: np.asarray(array).reshape(
                      array.shape[:-1] + (len(chosen), points.shape[0])).sum(axis=-2)
                  for key, array in values.items()}
        total = summed if total is None else {
            key: total[key] + summed[key] for key in total}
        extras = found if extras is None else extras
    return {key: array / rotations.shape[0] for key, array in total.items()}, extras


def _refuse_a_k_set_this_cannot_sum(system, exit_axis):
    """The two k-set assumptions, both of them exact statements rather than taste."""
    crystal = np.asarray(system.kpoints.crystal(system.cell))
    along = np.unique(np.round(crystal[:, exit_axis], 8))
    if along.size > 1:
        raise NotImplementedError(
            f"the k-set has {along.size} divisions along the stacking axis and "
            "this quantity needs one: lateral momentum is conserved exactly, "
            "the momentum along the normal is not, so states at the same "
            "k_parallel and different k_perp interfere with a phase that "
            "depends on where the exit plane sits -- and the counting of "
            "lateral cells changes with them. A two-dimensional material is a "
            "slab with one k-point along its normal"
        )
    if is_reduced(system.kpoints):
        raise NotImplementedError(
            "a symmetry-reduced k-set is refused: the wedge sum returns the "
            "map symmetrised over the *whole* point group, and only the "
            "subgroup that leaves the exit plane where it is belongs to this "
            "geometry -- a mirror through the slab exchanges the tip side with "
            "the substrate side, which is not a symmetry of a tip above a "
            "substrate. Run the whole grid (nosym = .true.)"
        )


def _refuse_an_augmented_plane(system, pseudos, axis, heights, what):
    """A plane that cuts an augmentation sphere is not the pseudo-density's.

    In the vacuum a pseudo-wavefunction *is* the true one, which is why an
    ultrasoft or PAW dataset needs nothing extra here; inside a sphere the two
    differ and the overlap would want ``Q_ij``. Both planes of a tunnelling
    geometry are in vacuum by construction, so this is a guard on a mistake
    rather than a restriction on the physics.
    """
    radius = _augmentation_radius(pseudos)
    if radius <= 0.0:
        return
    spacing = float(system.cell.volume) / surface_area(system.cell, axis)
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    for height in heights:
        offset = positions[:, axis] - float(height)
        distance = np.abs(offset - np.round(offset)) * spacing
        if distance.min() < radius:
            raise NotImplementedError(
                f"{what} at crystal coordinate {height:g} passes "
                f"{distance.min():.3f} bohr from an atom, inside the "
                f"{radius:.3f} bohr augmentation sphere of this dataset: there "
                "the pseudo-wavefunction is not the true one and the overlap "
                "would need the augmentation charge. Put both planes in the "
                "vacuum, which is where a tip and a substrate are"
            )


def _augmentation_radius(pseudos) -> float:
    """The largest radius any dataset's augmentation charge reaches."""
    radius = 0.0
    for pseudo in pseudos:
        if pseudo.augmentation is None and pseudo.paw is None:
            continue
        r = np.asarray(pseudo.r, dtype=float)
        indices = [p.cutoff_index for p in pseudo.projectors]
        if pseudo.paw is not None:
            indices.append(pseudo.paw.cutoff_index)
        for index in indices:
            if 0 < int(index) < r.size:
                radius = max(radius, float(r[int(index)]))
    return radius


def _warn_if_the_slab_is_not_between(system, exit_axis, exit_height, points, axis):
    """The cell is periodic, so "above" and "below" are relative to the atoms.

    A tip and a substrate on the *same* side of the slab measure tunnelling
    through the vacuum gap and around the periodic image, which is a real
    number and not the one anybody wants.
    """
    if axis != exit_axis:
        return
    positions = np.asarray(system.structure.positions_crystal(system.cell))
    slab = positions[:, exit_axis]
    tip = np.unique(np.round(points[:, exit_axis], 12))
    if tip.size != 1:
        return
    # Fold the slab into the window that starts at the exit plane: the material
    # lies between the two planes exactly when every atom is below the tip --
    # or, for a tip below the material and the exit plane above it, every atom
    # is above the tip going the other way (P179's mirrored geometry).
    def between(sign):
        folded = np.mod(sign * (slab - float(exit_height)), 1.0)
        edge = np.mod(sign * (float(tip[0]) - float(exit_height)), 1.0)
        return edge > 0.0 and folded.max() < edge and folded.min() > 0.0

    if not (between(1.0) or between(-1.0)):
        warnings.warn(
            f"the atoms do not lie between the exit plane ({exit_height:g}) "
            f"and the tip ({tip[0]:g}) along axis {exit_axis}: the electron "
            "then tunnels through the vacuum rather than through the material, "
            "which is a different calculation from the one this is for",
            stacklevel=3,
        )
