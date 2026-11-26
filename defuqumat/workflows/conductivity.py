"""``run_conductivity``: the optical conductivity from a converged density.

``PLAN.md`` P51. One fixed-density run with empty states, then the
Kubo-Greenwood sum of :mod:`defuqumat.response.conductivity`. It is the same
shape as :func:`~defuqumat.workflows.tddft.run_absorption` and for the same
reason -- a sum over states needs the empty ones, and how many is the
convergence parameter of the whole phase.

**The k-set is the thing to think about**, and it is a different question from
the one a ground state answers. An optical spectrum is an integral over the
Brillouin zone of a quantity with a sharp frequency dependence, so it wants a
grid far denser than the density needed; and the antisymmetric part is an axial
vector, so it wants the **whole** grid rather than a wedge. ``kpoints`` is the
argument that lets both be true at once: converge the density where it is
cheap, evaluate the conductivity where it is right.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from defuqumat.response.conductivity import (
    OpticalConductivity,
    optical_conductivity,
    require_a_conductivity_regime,
    DEGENERACY_TOL,
)
from defuqumat.solvers.davidson import degeneracy_tolerance
from defuqumat.workflows.nscf import (
    fixed_density_ethr, fixed_density_states, threaded_calculation,
)
from defuqumat.scf.occupations import cut_gaps

__all__ = ["run_conductivity"]


def run_conductivity(
    system,
    pseudos,
    density,
    *,
    kpoints=None,
    nbnd: int | None = None,
    frequencies=None,
    window: float = 1.5,
    nw: int = 300,
    broadening: float = 0.01,
    relaxation: float | None = None,
    intraband: bool = True,
    scissor: float = 0.0,
    method: str = "frequency",
    becsum: tuple = (),
    ns=None,
    tau=None,
    field=None,
    field_scale=None,
    fermi_energy: float | None = None,
    conv_thr: float = 1.0e-10,
    degeneracy_tol: float | None = None,
    k_batch="default",
    calculation=None,
) -> OpticalConductivity:
    """``sigma_ab(omega)`` for a converged run.

    Args:
        system: the converged :class:`~defuqumat.system.builder.System`.
        pseudos: its pseudopotentials.
        density: the converged density (``SCFResult.density``).
        kpoints: the k-set the conductivity is evaluated on, if it is not the
            one the density converged on. The whole grid, or a wedge of one the
            group maps onto itself, which is completed by that group; see
            :func:`~defuqumat.response.conductivity.require_a_conductivity_regime`.
        nbnd: how many bands the fixed-density run resolves. Defaults to three
            times the occupied count. It is the truncation the f-sum rule
            measures and is not a knob to raise until a test passes.
        fermi_energy: in Ry. Defaults to the level the fixed-density run finds
            for its own band set, which is the right one whenever the k-set is
            the ground state's; pass the SCF's own when it is not. A run with
            two Fermi levels (``tot_magnetization``) takes ``(ef_up, ef_dw)``
            and refuses one number.
        degeneracy_tol: the gap below which an occupied/empty pair is not a
            pair, in Ry. **Not derived from ``conv_thr``, and that was worth
            measuring**: the splitting an eigensolver leaves on a pair that is
            degenerate *by symmetry* sits on an arithmetic floor until ``ethr``
            rises past it -- on nonmagnetic fcc nickel, 5.5e-12 Ry at ``ethr``
            of both 5.6e-13 and 5.6e-11, and 1.2e-10 at 5.6e-9. See
            :data:`~defuqumat.response.conductivity.DEGENERACY_TOL`.
        calculation: the SCF's own, used on its own k-set or moved to
            ``kpoints`` rather than a second one built beside it
            (:func:`~defuqumat.workflows.nscf.threaded_calculation`).

    The remaining arguments are
    :func:`~defuqumat.response.conductivity.optical_conductivity`'s.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_conductivity")
    from defuqumat.scf.driver import Calculation

    # The refusals are checked **before** the fixed-density run, as
    # ``run_absorption`` checks its own: they are statements about the
    # calculation, and a caller asking for something this cannot do should not
    # first pay for three times the bands at every k-point.
    # The caller's own calculation, when handed one, is used on its own k-set or
    # moved to ``kpoints`` rather than a second one built beside it, so it
    # follows the caller's memory mode (``notes/GPU-MEMORY-NEXT.md`` item 20).
    calculation, system, kpoints, k_batch = threaded_calculation(
        calculation, system, kpoints, k_batch)
    if kpoints is not None:
        import equinox as eqx

        from defuqumat.system.kpoints import for_spin

        # **``for_spin`` has to be applied here**, and this boundary is exactly
        # the one its docstring warns about: every ``KPoints`` constructor
        # applies the unpolarized factor of two unconditionally, and a spinor
        # band holds *one* electron rather than two. A caller who builds a
        # denser mesh with ``KPoints.automatic`` and hands it over gets weights
        # summing to 2 where the run needs 1, which does not look like an
        # error -- the Fermi level simply lands somewhere else. Measured on fcc
        # nickel with spin-orbit coupling, that put the plasma frequency at
        # 13.11 eV instead of 0.60 and flipped the sign of the anomalous Hall
        # conductivity, on the same density and the same 64 k-points. It is
        # idempotent, so a correctly scaled set passes through untouched.
        system = eqx.tree_at(
            lambda s: s.kpoints, system, for_spin(kpoints, system.nspin)
        )
    # **One calculation, built once**, and it is the one the fixed-density run
    # below diagonalises in. This used to build up to three on the same system
    # -- one for the refusals, one for ``_default_nbnd`` to read the electron
    # count off, and the one ``fixed_density_states`` kept -- and each discarded
    # one was the whole constructor (``OPEN.md`` Part III, H3). ``k_batch`` is
    # the value the kept build always had; the ``_default_nbnd`` build went
    # without it, and read only ``nelec`` and ``noncolin``, which no chunk size
    # touches.
    if calculation is None:
        calculation = Calculation(system, pseudos, k_batch=k_batch)
    require_a_conductivity_regime(calculation)
    _check_the_fermi_level(calculation, fermi_energy)

    # **One band more than the sum uses**, and it is not an accident of
    # rounding. Where the truncation falls is the difference between an
    # antisymmetric residue of 4e-13 and one of 2e-6 on a crystal whose
    # antisymmetric conductivity is zero by time reversal -- cutting *inside* a
    # degenerate multiplet keeps some of its members and drops others, and the
    # cancellation they were making between them does not happen. The gap that
    # says which of the two happened is between the last band kept and the
    # first dropped, so it cannot be measured from the sum's own band set. One
    # extra band buys it, and it is one band out of dozens.
    nbnd = int(nbnd or _default_nbnd(calculation))
    calculation, system, eigenvalues, wavefunctions = fixed_density_states(
        system, pseudos, density, nbnd=nbnd + 1,
        conv_thr=conv_thr, k_batch=k_batch, ns=ns, becsum=becsum, tau=tau,
        field=field, field_scale=field_scale, calculation=calculation,
    )
    # The solve re-checks the dials at its own band count (``Calculation.
    # for_bands``); what follows runs at whatever it resolved to.
    k_batch = calculation.k_batch
    eigenvalues = jnp.asarray(eigenvalues)
    if eigenvalues.ndim == 2:
        eigenvalues = eigenvalues[None]
    band_cut_gap = float(np.min(cut_gaps(eigenvalues, (nbnd,) * eigenvalues.shape[0])))
    eigenvalues = eigenvalues[..., :nbnd]
    # The band slice is handed on where it is, a view of a streamed store in
    # host memory or a device array: the assembly walks the k axis and takes
    # one chunk's rows to the device at a time (``OPEN.md`` Part XXIII item 24).
    wavefunctions = wavefunctions[..., :nbnd, :]
    # ``field``/``field_scale`` reach the states above and must reach the
    # potential too: accepting an argument and dropping it half way is how the
    # input's field gets rebuilt at full strength over a ground state that
    # converged under a reduced one. It is not a formality on a **soft**
    # dataset -- ``deeq`` is built from this potential and multiplies
    # ``vkb(k)``, so the whole velocity operator, and the conductivity and
    # anomalous Hall number on top of it, move with which field was used
    # (:mod:`tests.unit.test_velocity_locality`).
    potential = calculation.potential(
        jnp.asarray(density),
        1.0 if field_scale is None else float(field_scale),
        field,
        # ``tau=tau``, which this used to drop. It is accepted at the top of
        # this function and forwarded to the band solve, and then the potential
        # was rebuilt here without it -- so a potential-only meta-GGA, whose
        # ``v_x`` *is* a function of ``tau``, raised about a missing kinetic
        # energy density **after** the run had diagonalised three times the
        # occupied bands at every k-point. ``fixed_density_states`` passes it at
        # its own ``calculation.potential`` call, which is the sibling this one
        # diverged from.
        tau=tau,
    )
    # A potential-only meta-GGA's PAW spheres take the cell-averaged ``c`` of
    # this potential, as ``fixed_density_hamiltonians`` passes it to the band
    # solve; without it ``onecenter`` raised after the solve (audit
    # 2026-11-20c #6).
    _, ddd_paw = calculation.onecenter(becsum, None if tau is None else potential.meta_c)

    if fermi_energy is None:
        fermi_energy = _fermi_level(calculation, eigenvalues)

    # ``None`` resolves to the solver's promise on *these* states, every band
    # held to the scalar ``ethr`` of the fixed-density solve above; a number is
    # the caller's and is warned about below that promise (``PLAN.md`` P149).
    degeneracy_tol = degeneracy_tolerance(
        degeneracy_tol, DEGENERACY_TOL,
        ethr=fixed_density_ethr(conv_thr, calculation.nelec),
        site="the optical conductivity")
    return optical_conductivity(
        calculation, wavefunctions, eigenvalues, potential.v_scf,
        fermi_energy=fermi_energy, frequencies=frequencies, window=window,
        nw=nw, broadening=broadening, relaxation=relaxation,
        intraband=intraband, scissor=scissor, method=method,
        ddd_paw=ddd_paw, ns=ns, band_cut_gap=band_cut_gap,
        degeneracy_tol=degeneracy_tol,
        k_batch=k_batch,
    )


def _default_nbnd(calculation) -> int:
    """Three times the occupied count, which is a starting point and not a choice.

    **A spinor band holds one electron and an unpolarized band holds two**, so
    the occupied count is ``nelec`` for ``noncolin`` and ``nelec/2`` otherwise
    -- the same rule ``Calculation.occupations`` calls ``degeneracy``. Getting
    it wrong on a spinor run asks for half the bands and truncates the sum
    silently.

    It takes the caller's calculation rather than building its own: both
    numbers are already on it, and a build here was a whole constructor for
    two attributes (``OPEN.md`` Part III, H3).
    """
    degeneracy = 1 if calculation.noncolin else 2
    return max(4, int(np.ceil(3.0 * calculation.nelec / degeneracy)))


def _check_the_fermi_level(calculation, fermi_energy) -> None:
    """Refuse a caller's level whose count does not match the run's, as ``run_nesting`` does."""
    if fermi_energy is None:
        return
    given = np.asarray(fermi_energy, dtype=float).ravel()
    if bool(getattr(calculation, "two_fermi_energies", False)) and given.shape[0] != 2:
        raise ValueError(
            "this run constrains tot_magnetization, so each spin channel has its "
            "own Fermi level: pass fermi_energy=(ef_up, ef_dw) in Ry, not one "
            "number -- the scalar such a run prints is the mean of the two, and "
            "neither channel's Fermi surface sits at it")


def _fermi_level(calculation, eigenvalues):
    """The level the fixed-density band set implies, whatever the scheme.

    ``Calculation.occupations`` returns it beside the weights for a smeared
    run and returns the HOMO for a fixed one; the Drude term wants the first
    and does not run at all in the second case, so either is fine here. A run
    with two Fermi levels (``tot_magnetization``) gives ``(ef_up, ef_dw)``:
    its ``fermi_energy`` is the mean ``pw.x`` prints, and the Drude term of
    neither channel sits there (audit 2026-11-15, ``optics`` F1).
    """
    eigenvalues = jnp.asarray(eigenvalues)
    if eigenvalues.ndim == 2:
        eigenvalues = eigenvalues[None]
    _, statistic = calculation.occupations(eigenvalues)
    if isinstance(statistic, dict) and "fermi_energy_up" in statistic:
        return (float(statistic["fermi_energy_up"]), float(statistic["fermi_energy_down"]))
    for key in ("fermi_energy", "homo"):
        value = statistic.get(key) if isinstance(statistic, dict) else None
        if value is not None:
            return float(value)
    return 0.0
