"""``run_shift_current``: the bulk photovoltaic effect from a converged density.

One fixed-density run with empty states, then the second-order sum of
:mod:`defuqumat.response.photocurrent`. The same shape as
:func:`~defuqumat.workflows.conductivity.run_conductivity`, and the same two
questions decide whether the answer is any good.

**The k-set.** A shift current is a Brillouin-zone integral of a quantity with
a delta-function resonance in it, so it wants a grid far denser than the one
that converged the density -- and it wants the *whole* grid, because
``sigma^abc`` is a polar rank-3 tensor and a symmetry-reduced wedge does not
sum to the cell's until it is averaged over the point group. ``kpoints`` is what
lets the density be converged where it is cheap and the current evaluated where
it is right.

**The band count.** It is the convergence parameter of the whole phase and it
is worse here than for an absorption spectrum, because the *intermediate* sum
of the generalised derivative runs over the same bands and converges only when
they span the space. :attr:`~defuqumat.response.photocurrent.ShiftCurrent.
truncation` measures it per run; the module docstring measures what it is worth
on AlAs.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from defuqumat.response.photocurrent import (
    ShiftCurrent,
    require_a_shift_current_regime,
    shift_current,
    DEGENERACY_TOL,
)
from defuqumat.solvers.davidson import degeneracy_tolerance, resolve_degeneracy_tol
from defuqumat.workflows.nscf import (
    fixed_density_ethr, fixed_density_states, threaded_calculation,
)
from defuqumat.scf.occupations import cut_gaps

__all__ = ["run_shift_current"]


def run_shift_current(
    system,
    pseudos,
    density,
    *,
    kpoints=None,
    nbnd: int | None = None,
    frequencies=None,
    window: float = 1.0,
    nw: int = 200,
    broadening: float = 0.01,
    smearing: str = "gaussian",
    degeneracy_tol: float | None = None,
    conv_thr: float = 1.0e-10,
    k_batch="default",
    calculation=None,
    ns=None,
    tau=None,
    field=None,
    field_scale=None,
) -> ShiftCurrent:
    """``sigma^abc(0; w, -w)`` in A/V^2 for a converged run.

    Args:
        system: the converged :class:`~defuqumat.system.builder.System`.
        pseudos: its pseudopotentials.
        density: the converged density.
        kpoints: a denser k-set to evaluate on. The whole grid, or a
            wedge completed by its group (:func:`~defuqumat.response.photocurrent.wedge`).
        nbnd: how many bands to diagonalise. Both sums use them.
        calculation: the SCF's own, used on its own k-set or moved to
            ``kpoints`` rather than a second one built beside it
            (:func:`~defuqumat.workflows.nscf.threaded_calculation`).
        tau, field, field_scale: the rest of the converged state
            (``SCFResult.tau``, ``.magnetic_field``, ``.field_scale``), as for
            :func:`~defuqumat.workflows.conductivity.run_conductivity`: a
            potential-only meta-GGA and a ground state under a field cannot be
            rebuilt without them, and the fixed-density solve asks for them by
            these names (audit 2026-11-15, ``optics`` N1).
        ns: the converged Hubbard occupation matrix of a DFT+U run
            (``SCFResult.ns``; :class:`~defuqumat.calculator.Calculator`
            passes it). The fixed-density run needs it for ``H`` and the
            assembly for ``dH/dk``, and it cannot be rebuilt from the density.

    The remaining arguments are
    :func:`~defuqumat.response.photocurrent.shift_current`'s.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(system, "run_shift_current")
    from defuqumat.scf.driver import Calculation

    # The caller's own calculation, when handed one, is used on its own k-set or
    # moved to ``kpoints`` rather than a second one built beside it, so it
    # follows the caller's memory mode (``notes/GPU-MEMORY-NEXT.md`` item 20).
    calculation, system, kpoints, k_batch = threaded_calculation(
        calculation, system, kpoints, k_batch)
    if kpoints is not None:
        import equinox as eqx

        from defuqumat.system.kpoints import for_spin

        # The ``for_spin`` boundary P51 records: every ``KPoints`` constructor
        # applies the unpolarized factor of two unconditionally and a spinor
        # band holds one electron, so a caller-built mesh has to cross it here.
        # It is idempotent, so a correctly scaled set passes through untouched.
        system = eqx.tree_at(
            lambda s: s.kpoints, system, for_spin(kpoints, system.nspin)
        )
    # Checked before the fixed-density run, as ``run_conductivity`` checks its
    # own: a caller asking for something this cannot do should not first pay
    # for the empty states. The calculation the check reads is then the one
    # the run diagonalises in, where it used to be built a second time
    # (``OPEN.md`` Part III, H3), with the ``k_batch`` both builds carried.
    if calculation is None:
        calculation = Calculation(system, pseudos, k_batch=k_batch)
    require_a_shift_current_regime(calculation)

    if nbnd is None:
        raise ValueError(
            "run_shift_current needs an explicit nbnd: the intermediate sum of "
            "the generalised derivative runs over the same bands as the pair "
            "sum, so the band count is the convergence parameter and there is "
            "no default that is right for a material. Start from four times "
            "the occupied count and read ShiftCurrent.truncation"
        )
    nbnd = int(nbnd)

    # One band more than the sum uses, for ``band_cut_gap`` -- the same
    # measurement ``run_conductivity`` buys the same way, and for the same
    # reason: where the truncation falls matters more than how far out it is.
    calculation, system, eigenvalues, wavefunctions = fixed_density_states(
        system, pseudos, density, nbnd=nbnd + 1,
        conv_thr=conv_thr, k_batch=k_batch, ns=ns, calculation=calculation,
        tau=tau, field=field, field_scale=field_scale,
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
    # the same field, scale and tau as the band solve, or the potential the
    # velocity is built on is another one (``workflows/conductivity.py``)
    potential = calculation.potential(
        jnp.asarray(density), 1.0 if field_scale is None else float(field_scale), field,
        tau=tau)

    # ``None`` resolves to the broadening, Elk's rule, or to the solver's own
    # promise on these states where that is looser (``PLAN.md`` P149); the
    # cut's warning reads the promise alone, since the broadening is no
    # statement about where the band set ends.
    ethr = fixed_density_ethr(conv_thr, calculation.nelec)
    degeneracy_tol = degeneracy_tolerance(
        degeneracy_tol, max(float(broadening), DEGENERACY_TOL), ethr=ethr,
        site="the shift current")
    return shift_current(
        calculation, wavefunctions, eigenvalues, potential.v_scf,
        frequencies=frequencies, window=window, nw=nw, broadening=broadening,
        smearing=smearing, degeneracy_tol=degeneracy_tol,
        band_cut_gap=band_cut_gap, k_batch=k_batch,
        cut_tol=resolve_degeneracy_tol(DEGENERACY_TOL, ethr), ns=ns,
    )
