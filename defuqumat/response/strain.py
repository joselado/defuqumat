"""The response to a homogeneous strain: ``dpsi/d(eps)``, ``drho/d(eps)``.

``PLAN.md`` P26. The third perturbation of the linear-response family, after the
electric field (P24) and the atomic displacement (P25), and the one that carries
a **rank-2** label rather than a direction or a direction-and-an-atom.

**Nothing here is transcribed, and the reason is the same one twice.** Abinit's
strain perturbation is a phase of its own -- the metric-tensor formulation of
Hamann, Wu and Vanderbilt (`PRB 71, 035117 <https://arxiv.org/abs/cond-mat/0409269>`_,
`PRB 72, 035105 <https://arxiv.org/abs/cond-mat/0501548>`_), whose whole
difficulty is that a strain moves the plane-wave basis, so the nonlocal
projectors' strain derivative has to be derived by hand in reduced coordinates.
:meth:`~defuqumat.scf.driver.Calculation.at_strain` is already written in exactly
those coordinates -- what is stored is a set of **Miller indices** and the
sphere is frozen while differentiating (P11) -- so the bare perturbation is one
``jvp`` through it, the way ``dvqpsi_us`` became one ``jvp`` through
``at_positions``. The metric-tensor trick is not implemented here; it is what
the data structure already was.

**Two things separate this from the displacement perturbation, and both are
silent.**

*The frozen potential is not a frozen array of values.* For a displacement,
``dV_H/du`` at frozen ``rho`` is zero -- the Hartree kernel does not know where
the atoms are -- so ``_bare_displacements`` can hold ``v_scf`` fixed as an
array. Under a strain it *is* not: the Hartree kernel is ``4 pi / G^2`` and
``G`` moves with the cell, and a GGA's gradient moves with it too. The bare term
here therefore rebuilds the potential **from the frozen density, inside the
trace**::

    bare = jvp[ eps -> at_strain(eps).hamiltonian(at_strain(eps).potential(rho)) ]

so that ``dH/d(eps) = d_eps H|_rho + K . drho/d(eps)`` is the exact chain rule
with the induced half unchanged. Freezing the array instead drops
``dV_H/d(eps)|_rho``, which is first order in every material.

*The density responds even at frozen states.* ``rho`` is stored as values on an
FFT grid that does not move, and the self-consistent density carries a factor
``1/Omega``; a strain changes ``Omega``, so ``drho/d(eps)`` has a piece that is
there with ``dpsi = 0``. It is not a normalisation convention that could be
chosen away -- it is what keeps the electron count fixed as the cell deforms --
and it is obtained here from the same ``jvp``, by making the density a function
of **both** the strain and the states and differentiating along both at once.
The displacement perturbation has no counterpart (moving an atom leaves
``Omega`` alone), which is why this is the first place it appears.

**The eigenvalue response is a diagnostic and has no consumer.**
``deps_n/d(eps)`` is returned because it is the cheapest sharp check on the
perturbation -- its trace over the occupied bands at each k-point is invariant
and can be differenced against a re-converged run -- and *not* because anything
downstream needs it. :mod:`defuqumat.response.electrostriction` writes every
operator that would need it with the multiplier **matrix**
``Lambda_mn = <psi_m|H|psi_n>`` instead, which is a strictly better object:
inside a degenerate multiplet -- which silicon's valence bands are at most
k-points -- the diagonal ``deps_n`` is basis-dependent where the matrix is not.

Two things to know before reading the numbers. They carry the ``G = 0``
ambiguity of every absolute deformation potential: the mean electrostatic
potential of a periodic solid is undefined, ``dv_of_drho`` drops the ``G = 0``
Hartree component, and a constant added to ``dH`` shifts every ``deps_n``
together -- so only *differences* between them mean anything. And a single
``deps_n`` is defined only up to the rotation a degenerate multiplet is free in,
so the trace is what a comparison can use.

**Where the field response walks the k axis a chunk at a time, so does this**
(:mod:`defuqumat.response.chunked_strain`, the field response's rule in
:func:`~defuqumat.response.efield._streams`): the bare perturbations and the
first-order states are then host stores, and so are ``dpsi``, ``ort`` and
``overlap_derivatives`` on the :class:`StrainResponse` it returns. The
self-consistent loop is one function for both routes.

**A smeared metal runs** (``notes/incompat/I88.md``), with the phonon's two
metallic terms carried onto the strain: ``ef_shift`` on the states' half of the
density -- *not* on ``frozen_drho``, which already holds the electron count of
the deformed cell -- and ``ef_shift_wfc`` on ``dpsi`` after the loop, since the
elastic constants consume ``dpsi`` as a tangent.

**``nspin = 2`` and a spinor run** (``notes/incompat/I10.md``, ``I11.md``):
two identical channels and a spinor without spin-orbit coupling give the
``nspin = 1`` response, and a spin-orbit spinor's elastic constant matches a
five-point difference of the energy; :func:`require_a_measured_spin_regime`
names what is not measured.

**Refused rather than approximated**: everything
:func:`~defuqumat.response.sternheimer.require_a_sternheimer_regime` refuses, which
for this perturbation means tetrahedra and an ``OCCUPATIONS`` card; a GGA at
``nspin = 2``, a noncollinear magnetization and an ultrasoft or PAW spinor
(:func:`require_a_measured_spin_regime`); and, of a metal, an ultrasoft or PAW
dataset, a symmetry-reduced k-set, the k-walked route, ``nspin = 2`` and a
spinor.

*This paragraph used to refuse collinear ultrasoft and PAW as well, on the grounds
that the augmentation charge ``Q_ij(r)`` is a function of the cell so ``dbecsum``
acquires a strain term of its own. That term is where the work went:*
:func:`overlap_derivatives` *and* :func:`density_of_strained_states` *differentiate
it (``PLAN.md`` P41), and* ``tests/regression/test_electrostriction.py::
test_a_moving_overlap_strain_response_matches_a_finite_difference`` *pins both
datasets against a central difference of the converged density -- 4.6e-4 for
ultrasoft and 4.7e-4 for PAW on the ``(0,0)`` strain against the norm-conserving
control's 1.9e-4. The refusal outlived the thing it refused, which matters twice
over: a refusal nobody can trip is a refusal nobody checks, and the six extra
``(nspin, nk, nbnd, ndim)`` blocks this path allocates went unsized because the
docstring said the path did not exist* (``notes/MEMORY-AUDIT.md`` §6.6, A6(i)).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.basis.interpolate import to_dense
from defuqumat.batching import map_k
from defuqumat.response.efield import require_a_symmetrisable_response
from defuqumat.response.mixing import DEFAULT_RESPONSE_MIXING, ResponseMixer, ddv_scf
from defuqumat.response.sternheimer import (
    paw_response,
    SternheimerSolver,
    occupied_counts,
    pass_threshold,
    require_a_sternheimer_regime,
    smearing_of,
)
from defuqumat.response.velocity import over_kpoints
from defuqumat.scf.density import becsum as becsum_of
from defuqumat.system.symmetry import cartesian_rotations
from defuqumat.scf.density import spinor_sum_band, sum_band
from defuqumat.eager import compiled, compiled_jvp

__all__ = ["StrainResponse", "strain_response", "strain_tangent",
           "density_of_strained_states", "occupied_block",
           "require_a_measured_spin_regime"]

#: ``alpha_mix(1)``, as the other two perturbations use it.
#: QE's ``alpha_mix(1)``: the weight the mixer gives the residual. It is no
#: longer the *whole* of the mixing -- :mod:`defuqumat.response.mixing` builds an
#: Anderson history on top of it -- which is what makes 0.7 a safe default here
#: rather than a value each system has to be tuned to.
ALPHA_MIX = 0.7

#: ``ph.x``'s ``tr2_ph``, in its units (:data:`defuqumat.response.efield.TR2` says
#: what they are), tested as the phonon tests it: the largest ``|ddv_scf|^2`` of
#: one strain component below ``tr2 / npol``, over the six independent
#: components, since ``[a, b]`` and ``[b, a]`` are one object.
TR2 = 1.0e-14

MAX_ITERATIONS = 60

#: The CG threshold of every solve that is not scheduled: the bare
#: perturbation's always, and the loop's when a caller asks for a fixed one.
#: It was the loop's too until 2026-10-03.
FIXED_THRESHOLD = 1.0e-12


def strain_tangent(a: int, b: int) -> jnp.ndarray:
    """The symmetric strain direction ``T^(ab) = (E_ab + E_ba) / 2``.

    Nine of these span the six-dimensional space of symmetric strains, with
    ``T^(ab) = T^(ba)``, and a derivative along ``T^(ab)`` is exactly the
    symmetrised gradient ``(dF/d(eps_ab) + dF/d(eps_ba)) / 2`` -- which is
    ``dF/dx_ab`` for the **tensor** strain ``x``, the convention in which
    ``delta F = sum_ab (dF/dx_ab) x_ab`` runs over all nine pairs with no
    factors of two anywhere. Voigt's engineering shear, where the off-diagonal
    carries a two, is a reporting convention and is applied at the boundary
    (:mod:`defuqumat.response.electrostriction`) rather than here.
    """
    e = jnp.zeros((3, 3))
    return 0.5 * (e.at[a, b].add(1.0).at[b, a].add(1.0))


@dataclass
class StrainResponse:
    """The first-order state, density and eigenvalues under the six strains."""

    #: Object array ``(3, 3)``; each entry ``(nspin, nk, nocc, npwx)`` complex.
    #: Symmetric in its two labels -- ``dpsi[a, b] is dpsi[b, a]``. A device
    #: array on the whole-k route and a numpy host store on the walked one
    #: (:mod:`defuqumat.response.chunked_strain`); ``ort`` and
    #: ``overlap_derivatives`` follow it.
    dpsi: np.ndarray
    #: ``(3, 3, nspin_mag, n1, n2, n3)`` -- the total ``drho/dx_ab`` on the
    #: dense grid, symmetrised as a rank-2 tensor field, **including** the
    #: frozen-state part the changing volume contributes.
    drho: jnp.ndarray
    #: ``(3, 3, nspin, nk, nocc)`` -- ``<psi_n|dH|psi_n>`` with the induced
    #: potential in it, and inside a degenerate multiplet the spectrum of the
    #: block of ``dH_ab`` in ascending order (one strain pair at a time; the
    #: blocks of two pairs do not commute). Defined only up to a common
    #: constant; see the module docstring.
    #:
    #: **At ``nspin = 2`` with unequal channels some entries are padding.**
    #: ``nocc`` is the larger channel's occupied count, so the channel with fewer
    #: electrons carries its lowest empty bands in the same block, and their
    #: entries are the first-order shifts of those *empty* bands, unlabelled and
    #: not masked (no mask is kept on this result). The padding of channel ``s``
    #: is ``deigenvalues[..., s, :, n]`` for
    #: ``n >= occupied_counts(calculation)[s]``
    #: (:func:`~defuqumat.scf.occupations.occupied_counts`), the bands whose
    #: weight in the ground state is zero. They are not checked to the level of
    #: the occupied ones: on the ``h3`` chain they read up to 5.5e-4 Ry from a
    #: central difference of the self-consistent eigenvalues (the four k-points
    #: the log prints), against 5e-5 for the occupied bands
    #: (``notes/incompat/I11-ver/logs/h3.log``). A cell with two
    #: equal channels, and every spinor, has no padding.
    deigenvalues: np.ndarray
    #: ``(3, 3, nspin_mag, n1, n2, n3)`` -- the converged induced potential.
    dvscf: jnp.ndarray
    history: list = field(default_factory=list)
    average_iterations: float = 0.0
    converged: bool = False
    #: The occupied block of the first-order state, ``(3, 3)`` object array, or
    #: ``None`` for a norm-conserving dataset where ``S`` does not deform.
    ort: np.ndarray | None = None
    #: ``<psi_m|dS/d(eps)|psi_n>``, which the multipliers' own tangent is built
    #: from. ``None`` for the same reason.
    overlap_derivatives: np.ndarray | None = None
    #: ``dLambda_mn``, the orthonormality multipliers' own tangent in the gauge
    #: ``ort`` fixes, ``(3, 3)`` object array of ``(nspin, nk, nocc, nocc)``
    #: blocks (:func:`multiplier_response`). ``None`` for a norm-conserving
    #: dataset, where what it multiplies is zero, and on the walked route.
    multipliers: np.ndarray | None = None
    #: The ``moved`` half of the frozen-state response -- the mixed state's
    #: change at frozen *states*, without the orthogonality block. A consumer
    #: that hands the mixed state to an energy as a function of the strain
    #: generates this half itself and has to subtract it; one that freezes the
    #: density as an array does not. ``PLAN.md`` P39 records what happens when
    #: the distinction is missed.
    moved_drho: jnp.ndarray | None = None
    #: The same split for ``becsum``: ``(total, moved)`` per strain.
    becsum: np.ndarray | None = None
    moved_becsum: np.ndarray | None = None


def density_of_strained_states(calculation, states, weights, strain):
    """``rho`` from occupied states in a cell deformed by ``strain``.

    :meth:`~defuqumat.response.sternheimer.SternheimerSolver.density_at` with the
    strain as a second argument, and **without the symmetrisation** for that
    method's reason: a response is symmetrised as a tensor, not as a scalar, so
    the caller does it once at the end.

    Differentiable in both arguments, which is the whole point: one ``jvp``
    along ``(tangent_strain, dpsi)`` returns the total density response, the
    volume's own contribution included.
    """
    moved = calculation.at_strain(strain)
    smooth, dense = moved.basis.smooth, moved.basis.dense
    rho = _smooth_density(moved, states, weights)
    return moved.augmented(to_dense(rho, smooth, dense),
                           mixed_becsum(moved, states, weights))


def _smooth_density(moved, states, weights) -> jnp.ndarray:
    """``sum_band`` on the smooth grid of the strained cell, collinear or spinor.

    The branch :meth:`~defuqumat.response.sternheimer.SternheimerSolver.
    density_parts` makes, at the strained cell: a spinor carries its own spin
    axis inside the state, so the leading channel axis of ``states`` is 1 and
    the density it gives has ``nspin_mag`` components. The collinear call is
    the one this module made before the spinor branch was written, unchanged.
    """
    smooth = moved.basis.smooth
    if moved.noncolin:
        return spinor_sum_band(
            states[0], moved.state_fft_index, smooth.grid, weights[0],
            moved.system.cell, moved.nspin_mag, moved.k_batch,
        )
    return sum_band(
        states, moved.fft_index, smooth.grid, weights,
        moved.system.cell, moved.k_batch,
    )


def mixed_becsum(moved, states, weights) -> tuple:
    """``becsum`` at the strained cell, unsymmetrised -- ``()`` for a NC dataset.

    **The augmentation charge is a function of the cell**, which is what makes a
    strain different from a displacement one level deeper than it looks: a
    displacement moves ``Q_ij(r - tau)`` rigidly, and a strain deforms the
    reciprocal-space table it is tabulated on. Both fall out of the same ``jvp``
    through :meth:`~defuqumat.scf.driver.Calculation.at_strain`, which is why
    this is a builder and not an array.

    **A spinor takes ``sum_bec`` then ``add_becsum_so``**
    (:meth:`~defuqumat.scf.driver.Calculation._noncollinear_becsum`), the branch
    :meth:`~defuqumat.response.sternheimer.SternheimerSolver._raw_becsum` and
    :func:`~defuqumat.response.born._raw_mixed_state` make: the collinear
    builder projects over ``npwx`` where a spinor is ``2 npwx`` long. The third
    derivatives of a spinor reach it through the second-order energy
    (``PLAN.md`` P202); the strain response of an ultrasoft or PAW spinor is
    still refused before it gets here (:func:`require_a_measured_spin_regime`).
    """
    if not moved.is_ultrasoft:
        return ()
    if moved.noncolin:
        return moved._noncollinear_becsum(states, weights)
    return becsum_of(
        states, moved.projectors.vkb, weights, moved.species_channels,
        moved.k_batch,
    )


def strain_response(
    calculation,
    wavefunctions,
    eigenvalues,
    density,
    becsum=(),
    alpha_mix: float = ALPHA_MIX,
    tr2: float = TR2,
    max_iterations: int = MAX_ITERATIONS,
    threshold: float | None = None,
    mixing_mode: str = DEFAULT_RESPONSE_MIXING,
    verbose: bool = False,
    degeneracy_tol: float | None = None,
    walk: bool | None = None,
) -> StrainResponse:
    """``solve_linter``'s loop for the six independent homogeneous strains.

    Args:
        calculation: the :class:`~defuqumat.scf.driver.Calculation` the states
            belong to, with its own k-set. A ``nosym`` run is accepted only on
            an **unshifted** grid, for
            :func:`~defuqumat.response.efield.require_a_symmetrisable_response`'s
            reason.
        wavefunctions: ``(nspin, nk, nbnd, ndim)`` from the converged run.
        eigenvalues: ``(nspin, nk, nbnd)`` or the squeezed ``(nk, nbnd)``.
        density: the converged density the fixed potential is built from.
        becsum: accepted so the signature matches the other two perturbations;
            a nonempty one is refused with the dataset it comes from.
        threshold: the CG threshold of the linear solves. ``None``, the
            default, is ``ph.x``'s schedule (:func:`~defuqumat.response.
            sternheimer.pass_threshold`); a number holds that threshold on every
            pass (:func:`~defuqumat.response.efield.dielectric_tensor` says when
            that is wanted).
        tr2: ``ph.x``'s ``tr2_ph``, in its units (:data:`TR2`).
        degeneracy_tol: the gap in Ry below which two occupied bands are one
            multiplet for :attr:`StrainResponse.deigenvalues`. ``None`` takes
            the floor for states of unknown provenance;
            :meth:`~defuqumat.calculator.Calculator.get_strain_response` passes
            the eigensolver's promise on the SCF's own states.
        walk: ``None`` decides the route by
            :func:`~defuqumat.response.efield._streams`; ``False`` takes the
            whole-k route, which the elastic constants of an ultrasoft or PAW
            dataset need (their tangent reads ``ort`` and ``multipliers``, which
            the walked route does not write); ``True`` walks.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(getattr(calculation, "system", None), "strain_response")
    eigenvalues = jnp.asarray(eigenvalues)
    if eigenvalues.ndim == 2:
        eigenvalues = eigenvalues[None]
    require_a_symmetrisable_response(calculation)
    # Before the generic guard, so that the message names the strain response.
    require_a_measured_spin_regime(calculation)
    # **A smeared metal is admitted** (``notes/incompat/I88.md``): an elastic
    # constant exists for aluminium where a Born effective charge exists for no
    # metal, and what this perturbation lacked was the phonon's ``ef_shift``,
    # which :func:`_self_consistent_response` now applies to the states' half of
    # the density. Tetrahedra and an ``OCCUPATIONS`` card stay refused inside
    # the shared guard, for its reasons. ``spin_polarized`` and ``noncollinear``
    # are opted into because :func:`require_a_measured_spin_regime` has already
    # said which part of each regime this response is measured in.
    require_a_sternheimer_regime(calculation, metals=True,
                                 spin_polarized=True, noncollinear=True)
    metallic = calculation.system.occupations != "fixed"
    if metallic:
        _require_a_measured_metal_regime(calculation)

    # **The route is decided before anything converts the states**, by the
    # field response's rule (:func:`~defuqumat.response.efield._streams`): where it
    # walks the k axis a chunk at a time, so does this
    # (:mod:`defuqumat.response.chunked_strain`), with the bare perturbations and
    # the first-order states in host memory.
    from defuqumat.response.efield import _streams

    if walk is None:
        lacks = ("the metal's Fermi-level shift (ef_shift, ef_shift_wfc)"
                 if metallic else None)
        streamed = _streams(calculation, wavefunctions, False,
                            what="the strain response", whole_k=lacks)
    else:
        streamed = bool(walk)
    if metallic and streamed:
        raise NotImplementedError(_NO_WALKED_METAL)
    if not streamed:
        wavefunctions = jnp.asarray(wavefunctions)
    weights, levels = calculation.occupations(eigenvalues)
    weights = jnp.asarray(weights)
    if metallic:
        _require_an_empty_top_band(calculation, eigenvalues,
                                   levels.get("fermi_energy"))
    nocc = occupied_counts(calculation)
    potential = calculation.potential(density)
    _, ddd_paw = calculation.onecenter(becsum)
    hamiltonians = calculation.hamiltonian(potential.v_scf, ddd_paw)
    solver = SternheimerSolver(
        calculation, hamiltonians, wavefunctions, eigenvalues, weights,
        nocc, FIXED_THRESHOLD if threshold is None else threshold,
        v_scf=potential.v_scf, becsum=becsum,
        # The level the occupations were just evaluated at, which is the call
        # the SCF made on the same eigenvalues (:func:`smearing_of`); ``None``
        # for an insulator. ``kpoint_weights`` makes the density response
        # accumulate with ``wk`` (``incdrhoscf``), since a metal's ``dpsi``
        # carries its occupation already.
        # At :data:`STRAIN_SMEARING_SMALL`, not QE's cutoff: see there.
        smearing=smearing_of(calculation, _Level(
            levels.get("fermi_energy") if metallic else None),
            small=STRAIN_SMEARING_SMALL),
        kpoint_weights=calculation.system.kpoints.weights,
    )
    solver.schedule = threshold is None
    density = jnp.asarray(density)

    if streamed:
        from defuqumat.response.chunked_strain import StreamedStrains

        strains = StreamedStrains(calculation, solver, density)
        # 0 and 1 walked: the bare perturbations, ``S'`` and the frozen-state
        # half of ``drho``.
        frozen_drho, moved_drho, frozen_becsum, moved_becsum = strains.prepare()
    else:
        # 0. What a deforming ``S`` adds, and all of it is zero for a
        #    norm-conserving dataset (``PLAN.md`` P41).
        derivatives = overlap_derivatives(calculation, solver)
        ort = orthogonality_states(calculation, solver, derivatives)

        # 1. The bare perturbation and the frozen-state half of ``drho``, both
        #    from ``at_strain`` and both stored: the loop below drives on them at
        #    every iteration and neither changes.
        bare = _bare_strains(calculation, solver, density)
        frozen_drho, moved_drho, frozen_becsum, moved_becsum = (
            _frozen_density_response(calculation, solver, weights, ort)
        )
        strains = _WholeStrains(solver, bare)

    # 2. ``solve_linter``'s loop, one loop for both routes.
    drho, dvscf, history, converged, onecentre = _self_consistent_response(
        calculation, solver, strains, frozen_drho, density,
        alpha_mix=alpha_mix, tr2=tr2, max_iterations=max_iterations,
        mixing_mode=mixing_mode, verbose=verbose,
        frozen_becsum=frozen_becsum,
    )
    average_iterations = strains.iterations / max(strains.solves, 1)

    # 3. The eigenvalue response, from the converged perturbation.
    multipliers = None
    if streamed:
        dpsi = strains.first_order_states()
        derivatives, ort = strains.overlap_derivatives()
        elements = strains.eigenvalue_response(dvscf, onecentre)
    else:
        dpsi = strains.dpsi
        elements = _eigenvalue_response(solver, bare, dvscf, onecentre)
        # 4. The multipliers' own tangent, which the elastic constants of an
        #    ultrasoft or PAW dataset need beside ``dpsi + ort`` (I87). Not
        #    written for the walked route, which the elastic constants refuse
        #    for such a dataset.
        if derivatives is not None:
            multipliers = multiplier_response(
                solver, bare, dvscf, onecentre, weights, derivatives)
    deigenvalues = _shifts(elements, eigenvalues, degeneracy_tol)

    return StrainResponse(
        dpsi=dpsi,
        drho=drho,
        deigenvalues=deigenvalues,
        dvscf=dvscf,
        history=history,
        average_iterations=average_iterations,
        converged=converged,
        ort=ort,
        overlap_derivatives=derivatives,
        multipliers=multipliers,
        moved_drho=moved_drho,
        moved_becsum=moved_becsum,
    )


def _bare_strains(calculation, solver, density) -> np.ndarray:
    """``dH/d(eps)|_rho |psi>`` for the six independent strains.

    The potential is rebuilt from the frozen density **inside** the traced
    function -- see the module docstring on why holding an array of values fixed
    is the wrong "bare" here.
    """
    batch = calculation.k_batch
    psi = solver.psi
    zero = jnp.zeros((3, 3))

    eigenvalues = solver.eigenvalues

    def h_psi(strain):
        moved = calculation.at_strain(strain)
        hamiltonians = moved.hamiltonian(
            moved.potential(density).v_scf, solver.ddd_paw
        )
        applied = []
        for spin, hamiltonian in enumerate(hamiltonians):
            values = over_kpoints(hamiltonian, psi[spin], batch)
            if hamiltonian.has_overlap:
                # ``compute_deff`` again (``PLAN.md`` P39): the source term of
                # the Sternheimer equation is ``(dH - eps dS)|psi>`` whenever
                # ``S`` moves with the perturbation, and a strain deforms the
                # augmentation charge exactly as a displacement translates it.
                overlap = over_kpoints(hamiltonian, psi[spin], batch, overlap=True)
                values = values - eigenvalues[spin][..., None] * overlap
            applied.append(values)
        return jnp.stack(applied)

    bare = np.empty((3, 3), dtype=object)
    for a in range(3):
        for b in range(a, 3):
            value = compiled_jvp(h_psi, (zero,), (strain_tangent(a, b),))[1]
            bare[a, b] = bare[b, a] = value
    return bare


def overlap_derivatives(calculation, solver) -> np.ndarray | None:
    """``S'_mn = <psi_m|dS/d(eps_ab)|psi_n>`` for the six strains, or ``None``.

    ``PLAN.md`` P39's object in the strain coordinate. ``None`` for a
    norm-conserving dataset, where ``S`` is the identity and does not deform.

    **For a spinor the band is ``2 npwx`` long and the metric is ``qq_so``**,
    the contraction :func:`~defuqumat.response.phonon.orthogonality_states`
    has in the position coordinate (I3). It is here for one caller, the
    transcribed piezoelectric route of an ultrasoft spinor
    (:func:`~defuqumat.response.piezo._multiplier_strain_term`, ``PLAN.md``
    P202); the strain response of an augmented spinor is still refused before
    it reaches this function (:func:`require_a_measured_spin_regime`).
    """
    if not calculation.is_ultrasoft:
        return None
    psi = solver.psi
    batch = calculation.k_batch
    zero = jnp.zeros((3, 3))
    noncolin = bool(calculation.noncolin)

    def overlap_matrix(strain):
        moved = calculation.at_strain(strain)
        vkb = moved.projectors.vkb
        npwx = vkb.shape[1]
        qq = jnp.asarray(
            moved.qq_so if noncolin else moved.projectors.qq
        ).astype(psi.dtype)
        blocks = []
        for spin in range(psi.shape[0]):
            def one_k(ik, spin=spin):
                if noncolin:
                    bands = psi[spin][ik]
                    becp = jnp.einsum(
                        "gc,nag->nac", vkb[ik].conj(),
                        bands.reshape(bands.shape[:-1] + (2, npwx)),
                    )
                    return jnp.einsum("mai,abij,nbj->mn", becp.conj(), qq, becp)
                becp = jnp.einsum("gc,ng->nc", vkb[ik].conj(), psi[spin][ik])
                return jnp.einsum("mi,ij,nj->mn", becp.conj(), qq, becp)

            blocks.append(map_k(one_k, jnp.arange(psi.shape[1]), batch=batch))
        return jnp.stack(blocks)

    out = np.empty((3, 3), dtype=object)
    for a in range(3):
        for b in range(a, 3):
            out[a, b] = out[b, a] = occupied_block(compiled_jvp(
                overlap_matrix, (zero,), (strain_tangent(a, b),)
            )[1], solver.projector_mask)
    return out


def occupied_block(overlap, mask):
    """``S'_mn`` with every row and column outside the occupied set zeroed.

    ``(nspin, nk, nocc, nocc)`` against the solver's ``projector_mask``
    ``(nspin, nk, nocc)``. At ``nspin = 2`` the solver carries ``max(nocc)``
    bands in both channels and masks the deficient channel's extra ones
    (:func:`~defuqumat.response.sternheimer.occupied_counts`), so the block it is
    handed holds empty bands in that channel. Left in, ``-1/2 sum_m psi_m S'_mn``
    puts an empty band into the first-order state of an occupied one wherever
    ``<psi_m|dS|psi_n>`` couples them: on triplet O2 the minority pi* under the
    xz and yz shears, 10.7 % of the minority ``drho`` against a central
    difference whose value does not move between h = 1e-3 and 1e-2, where the
    xy shear (no sigma to pi* coupling) read 4.5e-5. An identity on every
    ``nspin = 1`` insulator, whose mask is all true.
    """
    mask = jnp.asarray(mask)
    pair = jnp.logical_and(mask[..., :, None], mask[..., None, :])
    return jnp.where(pair, overlap, jnp.zeros_like(overlap))


def orthogonality_states(calculation, solver, derivatives) -> np.ndarray | None:
    """``dpsi^ort = -1/2 sum_m psi_m <psi_m|dS/d(eps)|psi_n>``, per strain.

    The occupied block the Sternheimer solve does not produce, because
    ``orthogonalize``'s projector makes its answer orthogonal to the occupied
    manifold while the physical first-order state satisfies
    ``<psi + dpsi|S(eps + deps)|psi + dpsi> = 1`` with ``S`` itself deformed.
    ``PLAN.md`` P39, and the identity that checks it is the same one: the
    first-order constraint residual has to vanish.
    """
    if derivatives is None:
        return None
    psi = solver.psi
    out = np.empty((3, 3), dtype=object)
    for a in range(3):
        for b in range(a, 3):
            out[a, b] = out[b, a] = -0.5 * jnp.einsum(
                "skmg,skmn->skng", psi, derivatives[a, b]
            )
    return out


def _frozen_density_response(calculation, solver, weights, ort=None):
    """``drho/d(eps)`` at frozen *variational* states -- ``drho.f90``'s twin.

    Zero for a displacement and not for a strain, which is the trap the module
    docstring names: the volume changes even when nothing else does. Computed
    here rather than folded into the loop because it does not change between
    iterations.

    **For an ultrasoft or PAW dataset it carries two more things**, and they are
    the same two ``PLAN.md`` P39 adds one coordinate over: the augmentation
    charge deforms with the cell (so ``becsum`` and ``Q_ij`` both move, which
    :func:`density_of_strained_states` now differentiates), and the occupied
    block of the first-order state is not zero. Returns
    ``(total, moved_half, becsum_total, becsum_moved)`` -- the ``moved`` halves
    apart because a consumer that hands the mixed state to the energy as a
    *function* of the strain generates them itself and would count them twice.
    """
    zero = jnp.zeros((3, 3))
    psi = solver.psi
    zero_states = jnp.zeros_like(psi)

    def mixed(strain, states):
        moved = calculation.at_strain(strain)
        parts = mixed_becsum(moved, states, solver.weights)
        smooth, dense = moved.basis.smooth, moved.basis.dense
        rho = _smooth_density(moved, states, solver.weights)
        return moved.augmented(to_dense(rho, smooth, dense), parts), parts

    # Six evaluations, not nine. Both tangents a pair is differentiated along
    # are symmetric under exchanging its labels -- ``strain_tangent`` returns
    # ``(E_ab + E_ba)/2`` and :func:`orthogonality_states` writes ``out[a, b]``
    # and ``out[b, a]`` as the same object -- so the transposed pair is not an
    # approximation of this one, it is bit for bit this one, and running it is
    # a third of the stage spent on an answer already in hand.
    computed = {}
    grids, moved_grids = [], []
    parts_total = np.empty((3, 3), dtype=object)
    parts_moved = np.empty((3, 3), dtype=object)
    for a in range(3):
        row, moved_row = [], []
        for b in range(3):
            pair = (min(a, b), max(a, b))
            if pair not in computed:
                tangent = strain_tangent(*pair)
                rho_m, bec_m = compiled_jvp(mixed, (zero, psi), (tangent, zero_states))[1]
                if ort is None:
                    rho_t, bec_t = rho_m, bec_m
                else:
                    rho_o, bec_o = compiled_jvp(
                        mixed, (zero, psi), (jnp.zeros((3, 3)), ort[pair[0], pair[1]])
                    )[1]
                    rho_t = rho_m + rho_o
                    bec_t = tuple(
                        None if x is None else x + y for x, y in zip(bec_m, bec_o)
                    )
                computed[pair] = (rho_t, bec_t, rho_m, bec_m)
            rho_t, bec_t, rho_m, bec_m = computed[pair]
            row.append(rho_t)
            moved_row.append(rho_m)
            parts_total[a, b] = bec_t
            parts_moved[a, b] = bec_m
        grids.append(jnp.stack(row))
        moved_grids.append(jnp.stack(moved_row))
    return (jnp.stack(grids), jnp.stack(moved_grids), parts_total, parts_moved)


class _WholeStrains:
    """The six solves with every k-point in one array: the route as it was.

    :class:`~defuqumat.response.chunked_strain.StreamedStrains` is the other one;
    :func:`_self_consistent_response` drives either through :meth:`respond`.
    """

    def __init__(self, solver, bare):
        self.solver = solver
        self.bare = bare
        self.dpsi = np.empty((3, 3), dtype=object)
        self.iterations = 0
        self.solves = 0

    def respond(self, dvscf, onecentre, include_induced: bool,
                frozen_becsum=None, threshold=None):
        """One iteration's six solves: the unsymmetrised response density and
        (PAW) the raw ``becsum`` response plus its frozen-state part, as
        ``(3, 3)`` object arrays. Each solve starts from the previous pass's
        ``dpsi``, zeros on the first (``iudwf``); ``threshold`` is this pass's
        CG threshold."""
        solver = self.solver
        response = np.empty((3, 3), dtype=object)
        becsum_response = np.empty((3, 3), dtype=object)
        for a in range(3):
            for b in range(a, 3):
                perturbation = _bare_plus_induced(
                    solver, self.bare[a, b], dvscf[a, b], include_induced,
                    None if onecentre is None else onecentre[a, b],
                )
                previous = self.dpsi[a, b]
                start = (jnp.zeros_like(self.bare[a, b]) if previous is None
                         else previous)
                solution = solver.solve(perturbation, start=start,
                                        threshold=threshold)
                self.dpsi[a, b] = self.dpsi[b, a] = solution.dpsi
                self.iterations += solution.iterations
                self.solves += 1
                value = solver.response_density(solution.dpsi)
                response[a, b] = response[b, a] = value
                if onecentre is not None:
                    parts = solver.response_becsum(solution.dpsi)
                    if frozen_becsum is not None:
                        parts = tuple(
                            None if x is None else x + y
                            for x, y in zip(parts, frozen_becsum[a, b])
                        )
                    becsum_response[a, b] = becsum_response[b, a] = parts
        return response, becsum_response

    def shift_states(self, shifts) -> None:
        """``ef_shift_wfc`` on each strain's ``dpsi``, ``shifts`` keyed ``(a, b)``."""
        for (a, b), shift in shifts.items():
            self.dpsi[a, b] = self.dpsi[b, a] = (
                self.solver.fermi_level_shift_states(self.dpsi[a, b], shift))


def _self_consistent_response(
    calculation, solver, strains, frozen_drho, density,
    alpha_mix, tr2, max_iterations, verbose, mixing_mode=DEFAULT_RESPONSE_MIXING,
    frozen_becsum=None,
):
    """The loop, with the frozen-state density response added at every pass.

    Structurally :func:`~defuqumat.response.phonon.self_consistent_response` with
    the rank-2 symmetriser and one extra term: ``drho`` is the states' response
    **plus** ``frozen_drho``, so the induced potential the next iteration sees
    carries the volume's contribution as well. ``strains`` does the solves --
    :class:`_WholeStrains`, or :class:`~defuqumat.response.chunked_strain.
    StreamedStrains` a k-chunk at a time -- and everything here acts on
    whole-grid objects with no k index. Returns ``(drho, dvscf, history,
    converged)``; the first-order states are the object's own store.
    """
    grid_shape = jnp.asarray(density).shape
    dvscf = jnp.zeros((3, 3) + grid_shape)
    history = []
    symmetrised = jnp.zeros_like(dvscf)
    converged = False
    mixer = ResponseMixer(mixing_mode, beta=alpha_mix)

    onecentre = None if solver.ddd_paw is None else jnp.zeros(
        (3, 3) + solver.ddd_paw.shape
    )

    shifts = None
    for iteration in range(max_iterations):
        response, becsum_response = strains.respond(
            dvscf, onecentre, iteration > 0, frozen_becsum,
            threshold=pass_threshold(solver, history))

        # ``ef_shift`` on the **states' half only**, before ``frozen_drho`` is
        # added. At frozen coefficients the density of a strained cell holds N
        # electrons for every strain -- ``frozen_drho`` integrates to
        # ``-N Tr(T)`` over the undeformed cell, which is exactly what
        # ``d(Omega)`` takes back -- so the count the Fermi level has to restore
        # is the Sternheimer part's, which must integrate to zero. Shifting the
        # sum instead would impose the wrong condition on every
        # volume-changing strain, by ``N Tr(T) / N(e_F)``. It is the phonon
        # loop's ordering, where ``drhous`` is added after the shift too.
        if solver.smearing is not None:
            shifts = {}
            for a in range(3):
                for b in range(a, 3):
                    corrected, shift = solver.fermi_level_shift(response[a, b])
                    response[a, b] = response[b, a] = corrected
                    shifts[a, b] = float(shift)

        stacked = jnp.stack([
            jnp.stack([response[a, b] for b in range(3)]) for a in range(3)
        ]) + frozen_drho
        symmetrised = calculation.symmetrize_strain_response(stacked)

        # **Six screenings, not nine.** ``[a, b]`` and ``[b, a]`` are one strain
        # and the response is symmetric in them (``strain_tangent`` is
        # ``(E_ab + E_ba)/2``), so ``[b, a]`` takes ``[a, b]``'s kernel; the
        # symmetriser's sums run in a different order for the two, so what
        # this drops is a round-off difference and nothing else.
        screened = {}
        for a in range(3):
            for b in range(a, 3):
                screened[a, b] = compiled_jvp(
                    lambda r: calculation.potential(r).v_scf,
                    (jnp.asarray(density),), (symmetrised[a, b],),
                )[1]
        induced = jnp.stack([
            jnp.stack([screened[min(a, b), max(a, b)] for b in range(3)])
            for a in range(3)
        ])

        induced_onecentre = None
        if onecentre is not None:
            # ``PAW_dpotential``, from the ``becsum`` response -- the
            # variational part plus the cell's own, exactly as the phonon loop
            # adds ``becsumort`` (``PLAN.md`` P39).
            symmetrised_becsum = _symmetrize_becsum_strain(
                calculation, becsum_response
            )
            onecentre_of = {
                (a, b): paw_response(calculation, symmetrised_becsum[a, b],
                                     solver.becsum)
                for a in range(3) for b in range(a, 3)
            }
            induced_onecentre = jnp.stack([
                jnp.stack([onecentre_of[min(a, b), max(a, b)] for b in range(3)])
                for a in range(3)
            ])

        independent = [(a, b) for a in range(3) for b in range(a, 3)]
        difference = induced - dvscf
        onecentre_difference = (None if onecentre is None
                                else induced_onecentre - onecentre)
        change = ddv_scf(
            [difference[a, b] for a, b in independent],
            None if onecentre is None else [
                onecentre_difference[a, b] for a, b in independent
            ],
            joint=False,
        )
        history.append(change)
        if verbose:
            print(f"  iter {iteration + 1}: |ddv_scf|^2 = {change:.3e}")
        # Tested before mixing, and on convergence the *input* is kept, as
        # ``mix_potential`` returns it: the potential the states were solved at,
        # which ``eigenvalue_response`` and the piezoelectric assembly rebuild
        # their perturbation from.
        if change < tr2 / calculation.system.npol:
            converged = True
            break
        # **The six independent components are mixed, not nine**: ``[b, a]``
        # is ``[a, b]`` exactly (the six screenings above are shared), and
        # mixing both would weight the off-diagonal strains twice in one
        # Anderson fit.
        def independent_of(field):
            return jnp.stack([field[a, b] for a, b in independent])

        def symmetric_from(pieces):
            index = {pair: n for n, pair in enumerate(independent)}
            return jnp.stack([
                jnp.stack([pieces[index[min(a, b), max(a, b)]] for b in range(3)])
                for a in range(3)
            ])

        if onecentre is None:
            dvscf = symmetric_from(
                mixer.mix(independent_of(dvscf), independent_of(induced)))
        else:
            mixed, mixed_onecentre = mixer.mix(
                [independent_of(dvscf), independent_of(onecentre)],
                [independent_of(induced), independent_of(induced_onecentre)],
            )
            dvscf = symmetric_from(mixed)
            onecentre = symmetric_from(mixed_onecentre)

    # ``ef_shift_wfc``, once, on the states the last pass solved, as
    # :func:`~defuqumat.response.phonon.screening_loop` applies it: the loop is
    # driven by the density, which already carries the shift, while the elastic
    # constants consume ``dpsi`` as a tangent.
    if shifts is not None:
        strains.shift_states(shifts)

    return symmetrised, dvscf, history, converged, onecentre


def _symmetrize_becsum_strain(calculation, per_strain):
    """``PAW_dusymmetrize`` on the six strains -- :meth:`BecsumSymmetry.apply_strain`.

    A no-op when there is no PAW species or no symmetry to average over.
    """
    sample = per_strain[0, 0]
    if calculation._becsum_symmetry is None or not sample:
        return per_strain
    rotations = cartesian_rotations(calculation.system.cell, calculation.symmetries)
    stacked = tuple(
        None if sample[species] is None else jnp.stack([
            jnp.stack([per_strain[a, b][species] for b in range(3)])
            for a in range(3)
        ])
        for species in range(len(sample))
    )
    symmetrised = calculation._becsum_symmetry.apply_strain(stacked, rotations)
    out = np.empty((3, 3), dtype=object)
    for a in range(3):
        for b in range(3):
            out[a, b] = tuple(
                None if values is None else values[a, b] for values in symmetrised
            )
    return out


def _bare_plus_induced(solver, bare_component, dv, include_induced: bool,
                       dddd_paw=None):
    """``dH_bare|psi> + dV_scf|psi>`` -- :mod:`defuqumat.response.phonon`'s."""
    if not include_induced:
        return lambda psi, ik, spin: bare_component[spin][ik]

    induced = solver.perturbation(dv, dddd_paw)

    def perturbation(psi, ik, spin):
        return bare_component[spin][ik] + induced(psi, ik, spin)

    return perturbation


def multiplier_response(solver, bare, dvscf, onecentre, weights,
                        derivatives) -> np.ndarray:
    """``dLambda_mn`` per strain: :func:`~defuqumat.response.phonon.multiplier_response`
    in the strain coordinate.

    Stationarity gives ``Lambda_mn = w_n <psi_m|H|psi_n>``, and along the branch
    whose first-order state is ``dpsi + ort`` (``dpsi`` ``S``-orthogonal to the
    occupied manifold, ``ort = -1/2 sum_m psi_m S'_mn``) its derivative is

        dLambda_mn = w_n [ <psi_m|dH|psi_n> - 1/2 (eps_m + eps_n) S'_mn ]

    with ``dH`` the bare strain derivative at the frozen density plus the
    converged induced potential and, for PAW, the converged one-centre
    response. ``bare`` already carries ``-eps_n dS|psi_n>`` (``compute_deff``),
    so what is added back is ``+1/2 (eps_n - eps_m) S'_mn w_n``, the phonon's
    correction verbatim. The weight is on the column and
    :attr:`~defuqumat.response.sternheimer.SternheimerSolver.projector_mask` on
    the row, as :func:`~defuqumat.response.born._multiplier_response` has them.

    Returns the occupied block, ``(nspin, nk, nocc, nocc)`` per strain; the
    consumer pads it to its own ``nbnd``.
    """
    from defuqumat.response.born import _multiplier_response

    nocc = solver.nocc
    eps = solver.eigenvalues[..., :nocc]
    # (eps_n - eps_m) with m the row.
    gaps = eps[..., None, :] - eps[..., :, None]
    out = np.empty((3, 3), dtype=object)
    for a in range(3):
        for b in range(a, 3):
            perturbation = _bare_plus_induced(
                solver, bare[a, b], dvscf[a, b], True,
                None if onecentre is None else onecentre[a, b],
            )
            matrix = _multiplier_response(solver, perturbation, weights, nocc, nocc)
            correction = 0.5 * gaps * derivatives[a, b] * weights[:, :, None, :nocc]
            out[a, b] = out[b, a] = matrix + correction
    return out


def _shifts(elements, eigenvalues, degeneracy_tol) -> np.ndarray:
    """``(3, 3, nspin, nk, nocc)`` first-order eigenvalues from the matrices.

    The diagonal outside a degenerate multiplet, the block's spectrum inside one
    (:func:`~defuqumat.scf.occupations.block_spectra`): the deformation
    potentials of the bands a strain splits the level into, which no rotation
    inside it moves. The per-band diagonal moved by 0.27 to 0.66 under a random
    unitary inside silicon's multiplets (``PLAN.md`` P151). ``degeneracy_tol``
    ``None`` takes :func:`~defuqumat.solvers.davidson.resolve_degeneracy_tol` of
    unknown provenance; the calculator passes the SCF's own.
    """
    from defuqumat.scf.occupations import block_spectra, multiplet_labels
    from defuqumat.solvers.davidson import resolve_degeneracy_tol

    nocc = elements.shape[-1]
    energies = np.asarray(eigenvalues)
    energies = (energies if energies.ndim == 3 else energies[None])[..., :nocc]
    tol = resolve_degeneracy_tol(0.0) if degeneracy_tol is None else float(degeneracy_tol)
    labels = multiplet_labels(energies, tol)
    out = np.empty(elements.shape[:-1])
    for a in range(3):
        for b in range(3):
            out[a, b] = block_spectra(elements[a, b], labels)
    return out


def _eigenvalue_response(solver, bare, dvscf, onecentre=None) -> np.ndarray:
    """``<psi_m|dH_bare + dV_scf|psi_n>``, ``(3, 3, nspin, nk, nocc, nocc)``.

    The matrix rather than its diagonal, so that :func:`_shifts` can take the
    first-order eigenvalues inside a degenerate multiplet from the block.

    ``onecentre`` is PAW's converged one-centre response (``PAW_dpotential``,
    ``(3, 3, nspin_mag, nkb, nkb)``), which is part of ``dV_scf``'s ``dH``
    as ``int3_paw`` is part of ``adddvscf``'s, and which
    :func:`multiplier_response` adds too. ``None`` for a norm-conserving or an
    ultrasoft dataset. It was left out until audit 2026-11-20c #20.

    QE computes this nowhere for a strain: ``ph.x`` has no strain perturbation.
    It is needed because the Sternheimer operator carries ``eps_n`` explicitly,
    so the operator itself has a strain derivative
    (:mod:`defuqumat.response.electrostriction`, ``db/d(eps)``).

    Defined up to a common constant -- see the module docstring.
    """
    batch = solver.calculation.k_batch
    psi = solver.psi
    out = np.empty((3, 3) + psi.shape[:3] + psi.shape[2:3], dtype=complex)
    for a in range(3):
        for b in range(a, 3):
            induced = solver.perturbation(
                dvscf[a, b], None if onecentre is None else onecentre[a, b])
            blocks = []
            for spin in range(solver.nspin):
                def one_k(ik, spin=spin, a=a, b=b):
                    states = psi[spin][ik]
                    total = bare[a, b][spin][ik] + induced(states, ik, spin)
                    return jnp.einsum("mg,ng->mn", jnp.conj(states), total)

                blocks.append(compiled(
                    lambda indices, one_k=one_k: map_k(one_k, indices, batch=batch),
                    jnp.arange(psi.shape[1]),
                ))
            value = np.asarray(jnp.stack(blocks))
            out[a, b] = out[b, a] = value
    return out


def require_a_measured_spin_regime(calculation) -> None:
    """``nspin = 2`` and spinors: what the strain response is measured in, by name.

    **The spin axis was never the missing term.** Every array here carries the
    channel as its leading axis -- the bare perturbation, ``S'``, ``ort``, the
    multiplier matrix, the eigenvalue response all loop over it -- and the
    refusal this replaces said only that the axis had never been run. It has now
    been run, and what it is measured in is what passes:

    * **collinear ``nspin = 2`` with an LDA**: a nonmagnetic cell at ``nspin = 2``
      gives the ``nspin = 1`` strain response and elastic constants
      (``tests/regression/test_strain_spin.py``). That identity sees the spin sum
      and the channel normalisation, and it cannot see a term proportional to the
      magnetization. **On a magnet the check is triplet O2** (ultrasoft,
      ``tot_magnetization = 2``) against a central difference of the
      self-consistent density, and it found the one term that was missing: the
      minority channel's empty bands inside the solver's padded block entered
      ``ort`` through ``S'`` (:func:`occupied_block`), 10.7 % of the minority
      ``drho`` under the xz shear. The identity holds on norm-conserving,
      ultrasoft and PAW silicon (``notes/incompat/I10.md``, 2026-11-26), so
      I87's augmented ``C_ijkl`` runs at ``nspin = 2`` too; the elastic
      constants of a magnet are not measured, since no magnetic insulator's
      ``C_ijkl`` has been put against a difference of the stress
      (:func:`~defuqumat.response.elastic._require_a_measured_spin_state`). A
      **GGA** stays refused at ``nspin = 2``, since ``dgcxc_spin``'s
      thresholds are not transcribed (:mod:`defuqumat.response.efield`'s NaN
      guard says so for the field) and nothing has measured it here.
    * **a spinor without a magnetization** (``nspin_mag = 1``) on a
      norm-conserving dataset: the strained density takes the spinor branch
      (:func:`_smooth_density`), and the identity is ``noncolin`` without
      spin-orbit coupling against ``nspin = 1``; with spin-orbit coupling the
      elastic constants of trigonal Se match a five-point difference of the
      self-consistent energy on ``C_1111`` to 2.0e-8 with the ground state at
      ``conv_thr = 1e-12`` and to 4.8e-9 at 1e-14 (``notes/incompat/I11.md``,
      the fix round). The ``jvp`` is first order in the ground state's error,
      where the energy the reference differentiates is variational, so the
      SCF's stop sets the agreement and the response's does not
      (``tr2 = 1e-28`` left the 2.0e-8 where it was). A noncollinear magnetization
      (``nspin_mag = 4``) and an ultrasoft or PAW spinor are refused: the first
      needs the magnetization symmetrised as an axial field under a rank-2
      perturbation, and the second the spinor ``becsum`` and ``S'`` in the
      strain coordinate (:func:`overlap_derivatives` contracts ``vkb`` with one
      ``npwx`` block), and neither has been run.
    """
    if calculation.nspin == 2 and calculation.functional.is_gradient:
        raise NotImplementedError(
            f"nspin = 2 with a gradient-corrected functional "
            f"({calculation.functional.name!r}): the strain response is measured "
            "at nspin = 2 for the LDA only (a nonmagnetic cell reproduces "
            "nspin = 1). A GGA's spin kernel carries dgcxc_spin's own thresholds "
            "and zeta gates, which are not transcribed, and nothing has measured "
            "it here, so it is refused rather than run"
        )
    if calculation.noncolin:
        if calculation.nspin_mag != 1:
            raise NotImplementedError(
                "a noncollinear magnetization: the strain response is measured "
                "for a spinor without one (nspin_mag = 1, noncolin without SOC "
                "against nspin = 1). With a magnetization the response density "
                "has four components and the magnetization has to be symmetrised "
                "as an axial field under a rank-2 perturbation, which has never "
                "been run"
            )
        if calculation.is_ultrasoft:
            raise NotImplementedError(
                "an ultrasoft or PAW spinor: the strain response is measured for a "
                "norm-conserving spinor only. The strain derivative of the overlap "
                "(overlap_derivatives) and of becsum contract the projectors with "
                "one npwx block, where a spinor has two, and the spinor form "
                "of both is not written"
            )


#: Where the smearing counts as zero for the metal's projector on the strain
#: route: the band set ``alpha_pv`` and the level-shift correction run over is
#: ``eps < ef + xmax degauss`` with the smearing fallen to this value at
#: ``xmax``. QE's ``setup_nbnd_occ`` value, 6.96e-5, which the phonon keeps
#: because it is checked against ``ph.x``, leaves the bands with an occupation
#: below it out of the correction, and a Gaussian or Methfessel-Paxton tail
#: still has weight there. The phonon cannot see it (``ph.x`` makes the same
#: cut); a free-energy difference does. Measured on D22 against a five-point
#: difference of ``F`` (``notes/incompat/I88.md``, fix round): at QE's value a
#: Methfessel-Paxton ``degauss = 0.04`` copy of ``al2-metal.in`` is off by
#: -4.6e-4 on ``C_1111``, flat in the step, and a Gaussian ``0.03`` cell by
#: +8.7e-5; at 1e-12 both fall to the stencil's own ``h^4`` truncation.
#: Marzari-Vanderbilt's upper tail is already below either value, which is why
#: ``al2-metal.in`` itself did not move.
STRAIN_SMEARING_SMALL = 1.0e-12


class _Level:
    """The one field :func:`~defuqumat.response.sternheimer.smearing_of` reads."""

    def __init__(self, fermi_energy):
        self.fermi_energy = fermi_energy


#: Why the k-walked route refuses a metal.
_NO_WALKED_METAL = (
    "the strain response of a metal walked a k-chunk at a time is not "
    "implemented: the Fermi-level shift (ef_shift on the states' half of the "
    "density, ef_shift_wfc on dpsi) is written for the whole-k route only, and "
    "response/chunked_strain.py has neither, nor the local density of states "
    "walked over the chunks that response/chunked_phonon.py builds for the "
    "phonon. On a CPU, run with memory_mode='speed' or a k_batch that holds "
    "the whole mesh; on an accelerator, memory_mode='memory' walks the mesh "
    "whatever the chunk, so only memory_mode='speed' runs it"
)


def _require_a_measured_metal_regime(calculation) -> None:
    """A smeared metal with an ultrasoft or PAW dataset stays refused.

    The norm-conserving metal is measured (``notes/incompat/I88.md``). An
    augmented one meets the phonon's reason one coordinate over
    (:func:`~defuqumat.response.phonon._require_a_moving_overlap_regime`): the
    metal's weight split puts the states at ``wk`` and the coordinate at
    ``wg``, and with ``S`` and ``Q_ij`` deforming the two meet in a cross term
    and in an occupied block (``ort``) whose metallic form is not written.

    **A metal with a spin axis stays refused too.** The metal is measured at
    ``nspin = 1`` only, and the spin identities of ``notes/incompat/I10.md`` and
    ``I11.md`` are insulators: the Fermi-level shift (``ef_shift``, one level
    for two channels or for a spinor) and the ``wg``/``wk`` split of the
    elastic constants have not been run with a second channel or a
    two-component state. Only ``nspin`` and ``noncolin`` are read, which every
    stub of this guard carries.
    """
    if calculation.nspin == 2 or calculation.noncolin:
        raise NotImplementedError(
            "the strain response of a metal is measured at nspin = 1 only "
            "(al2-metal.in against a five-point difference of the free energy, "
            "notes/incompat/I88.md), and the strain response at nspin = 2 and "
            "for a spinor is measured on insulators (notes/incompat/I10.md, "
            "I11.md). The Fermi-level shift and the wg/wk split of the elastic "
            "constants have never been run with a second spin channel or a "
            "two-component state, so a smeared run with "
            + ("nspin = 2" if calculation.nspin == 2 else "noncolin")
            + " is refused rather than run. Run the metal at nspin = 1, or the "
            "magnet as an insulator with occupations = 'fixed'"
        )
    if getattr(calculation, "_symmetry_maps", None) is not None:
        # Not wrong by any argument here -- ``ldos`` is a scalar field and the
        # shift is applied before the rank-2 symmetrisation, as the phonon
        # applies it -- but measured only on a ``nosym`` cell, and the elastic
        # constants the shift exists for refuse a wedge anyway.
        raise NotImplementedError(
            "the strain response of a metal on a symmetry-reduced k-set is not "
            "implemented: the Fermi-level shift is measured on a nosym cell "
            "only (al2-metal.in, notes/incompat/I88.md), and the elastic "
            "constants it serves need the whole grid. Run the whole grid -- an "
            "unshifted Monkhorst-Pack grid with nosym"
        )
    if calculation.is_ultrasoft:
        raise NotImplementedError(
            "the strain response of a metal with an ultrasoft or PAW dataset is "
            "not implemented: the norm-conserving metal is (the Fermi-level "
            "shift on the states' half of the density, and the wg/wk split in "
            "the elastic constants), but with S deforming the occupied block "
            "dpsi^ort and the cross term d^2(rho)/d(eps)d(psi) meet the wk "
            "weight of a metal's dpsi, which is the phonon's refusal of an "
            "ultrasoft metal one coordinate over, and nothing has been measured"
        )


#: The occupation of the highest computed band above which a metal's strain
#: response is refused. It is numerically :data:`STRAIN_SMEARING_SMALL`, by
#: measurement rather than by construction, but the cutoff applies that value
#: to the Gaussian delta function (5.20 degauss), not to the occupation, so a
#: Gaussian top band between 4.97 and 5.20 degauss above the Fermi level, or a
#: Marzari-Vanderbilt one between 4.47 and 5.20, is admitted and still solved
#: for (``notes/incompat/I88.md``, third fix round, D22
#: ``review/incompat/I88/r3``).
#: The systematic it guards against reads, on the curve, as the solve for a
#: band that holds weight dividing by that band's gap to the first band *not*
#: computed, which on a ``nosym`` grid can be 1e-8 Ry (a reading of the pair
#: below, not a measured term), and it does not fall monotonically with the top
#: band's occupation: on the
#: Fermi-Dirac ``degauss = 0.05`` copy of ``al2-metal.in``, ``C_1111`` is off a
#: five-point difference of ``F`` by -9.0e-4 at ``nbnd = 12`` (3.0e-8 in the top
#: band) and -4.0e-4 at ``nbnd = 13`` (6.6e-10), flat in the step, while
#: ``nbnd = 14``, 15, 16 and 17 (2.1e-10, 8.1e-11, 1.7e-11, 3.6e-13) sit at the
#: stencil's floor, within 6e-8. That the gap is what decides it is the reading
#: of ``nbnd = 13`` against 14: a factor 3 apart in the top occupation and 1.4e4
#: in the error, and only at 13 is the band above within 3.7e-8 Ry of the top
#: one (at 14 it is 6.2e-3 Ry away). A guard cannot see the gap to a band it did not
#: compute, so the limit is where the worst measured case, scaled linearly in the
#: occupation, falls below 1e-6: 6.6e-10 x 1e-6 / 4.0e-4 = 1.6e-12, which is the
#: cutoff's own 1e-12. It refuses cases measured right on that cell (Gaussian
#: ``0.08`` at the default ``nbnd = 7`` with 3.4e-5 in band 7, Marzari-Vanderbilt
#: ``0.08`` with 1.9e-6, Gaussian and Methfessel-Paxton ``0.05`` with 1.1e-11 and
#: 3.8e-11), because at ``degauss = 0.05`` to 0.08 the near-degenerate pairs
#: above the cut sit where those tails hold nothing, which is a property of the
#: cell and not of the smearing; at ``degauss = 0.17`` to 0.19 the tail reaches
#: the 11/12 pair and an admitted top band reads 2.7e-6 to 7.0e-6 off
#: (``notes/incompat/I88.md``, third verification). At ``degauss = 0.1``, one
#: more band takes each below 2e-13. ``al2-metal.in`` (3.2e-14) and
#: ``al2-metal-mp.in`` (1.6e-17) pass.
STRAIN_TOP_BAND_OCCUPATION = STRAIN_SMEARING_SMALL


def _require_an_empty_top_band(calculation, eigenvalues, fermi_energy) -> None:
    """Refuse a metal whose highest computed band still holds weight.

    The ground state's free energy is the one of ``nbnd`` bands, while the
    Sternheimer solve for a band that holds weight works in the complement of
    the computed ones, so it divides by the gap between that band and the
    first one not computed. Where the two are degenerate to 1e-8 Ry the
    response is then wrong by the band's weight over that gap, which is how
    the measured curve reads (not a measured term), and a difference of the
    free energy sees a systematic flat in the step (-4.0e-4 on
    ``C_1111`` with 6.6e-10 in the top band, see
    :data:`STRAIN_TOP_BAND_OCCUPATION`), and with 1.2e-2 in band 7
    (``al2-metal.in`` with Fermi-Dirac ``degauss = 0.05`` at ``nbnd = 7``) the
    response did not return in 31 minutes. The limit is
    :data:`STRAIN_TOP_BAND_OCCUPATION`, 1e-12, on the occupation itself.

    It is not ``ph.x``'s test. ``setup_nbnd_occ`` warns ("Possibly too few
    bands at point") and carries on when the top band lies below ``e_F + xmax
    degauss``, with ``xmax`` where the smearing's delta function falls to
    6.96e-5 under the Gaussian's formula for every ``ngauss`` but
    Fermi-Dirac's: 3.000 for Gaussian, Methfessel-Paxton and
    Marzari-Vanderbilt alike, 9.572 for Fermi-Dirac. The occupation there is
    1.1e-5, 9.3e-5, 5.1e-7 and 7.0e-5 respectively. This guard fires for a top
    band within 4.97, 5.29, 4.47 and 27.63 ``degauss`` of the Fermi level,
    beyond the warning for every smearing.
    """
    from defuqumat.scf.occupations import smearing_order, wgauss

    system = calculation.system
    top = np.asarray(eigenvalues)[..., -1]
    occupation = np.abs(np.asarray(wgauss(
        (float(fermi_energy) - top) / float(system.degauss),
        smearing_order(system.smearing))))
    worst = float(np.max(occupation))
    if worst > STRAIN_TOP_BAND_OCCUPATION:
        raise NotImplementedError(
            f"the strain response of a metal needs an empty highest band, and "
            f"band {np.asarray(eigenvalues).shape[-1]} holds an "
            f"occupation of {worst:.3e} at its fullest k-point (the limit is "
            f"{STRAIN_TOP_BAND_OCCUPATION:.0e}). The solve for a band that "
            "holds weight divides by its gap to the first band not computed, "
            "which can be 1e-8 Ry: on al2-metal.in with fermi-dirac "
            "degauss=0.05, nbnd=13 (6.6e-10 in band 13) puts C_1111 4.0e-4 "
            "off a difference of the free energy, and nbnd=7 (1.2e-2) did not "
            "return in 31 minutes. ph.x only warns, and only for a top band "
            "within 3.0 degauss of the Fermi level (9.57 for fermi-dirac). "
            "Raise nbnd until the highest band is empty"
        )
