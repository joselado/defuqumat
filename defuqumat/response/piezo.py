"""The clamped-ion piezoelectric tensor as the mixed second derivative it is.

``PLAN.md`` P50. ``e_(k)ij = dP_k/d(eps_ij) = d(sigma_ij)/dE_k``: the
polarization a strain induces, which is the same number as the stress an
electric field induces. This holds with the stress of ``pw.x``,
``sigma = -(1/Omega) dE/d(eps)``, positive under compression
(:mod:`defuqumat.stress.autodiff`); with the tensile-positive stress the second
form takes a minus sign. Both are

    e_(k)ij = -(1/Omega) d^2 E / d(eps_ij) dE_k

and a mixed second derivative does not care which leg is taken first. Baroni,
de Gironcoli, Dal Corso and Giannozzi's review (`Rev. Mod. Phys. 73, 515
<https://arxiv.org/abs/cond-mat/0012092>`_, §II.C.2) states the equivalence and
records that the stress-under-a-field route is the one de Gironcoli, Baroni and
Resta took for the III-V compounds (PRL **62**, 2853 (1989)).

**It is P24b's construction with one coordinate changed.** A Born effective
charge is ``Z* = dF/dE``, and :mod:`defuqumat.response.born` computes it as one
``jvp`` of the *force* along the field's response. The force is ``jax.grad`` of
the frozen-state energy in the atomic positions; the **stress** is ``jax.grad``
of the same functional in a strain (:mod:`defuqumat.stress.energy`). So the
piezoelectric tensor is one ``jvp`` of the stress along the same field
response, per field direction -- three of them and the tensor is complete, at
the cost of the dielectric constant that was going to be solved anyway.

**For a norm-conserving dataset the strain leg has no orthonormality term, and
that is what makes this cheaper than the Born charge it copies.**
``<psi|S|psi>`` is then a sum over the plane-wave sphere of ``|c_G|^2`` and the
sphere is a set of *integers*, so the constraint is strain-independent, its
strain derivative vanishes identically as a function of the states too, and the
multiplier response ``dLambda`` that :mod:`defuqumat.response.born` needs (QE's
``psidspsi``, ``add_dkmds``, ``add_for_charges``) has nothing to contribute.
What is left is one term::

    Omega e_(k)ij = -d/dE_k [ dE/d(eps_ij) ] = -(d_psi d_eps E) . dpsi_k

*This paragraph used to say that without its first three words, and it was
false on an augmented dataset by* **-0.0055 C/m^2** *on ultrasoft AlAs.*
``qq_ij = int Q_ij(r) d3r`` *has no cell in it, which is true, and the
conclusion does not follow:* ``S = 1 + sum |beta> qq <beta|`` *also carries*
``vkb``, *which is* ``beta(|k+G|)`` *and deforms with the cell like every other
radial transform. So an augmented dataset has both halves of* ``dLambda``
*after all, and* :func:`clamped_ion_piezoelectric` *carries them
(*``solver``, ``field_perturbations`` *and* ``commutators`` *together switch
them on) while a norm-conserving run skips them exactly rather than
approximately, since both are contracted with a* ``dS/d(eps)`` *that is
identically zero.*

*Units.* The field response is the one :mod:`defuqumat.response.born` divides
into the force to get a charge in units of ``e``, so the same tangent through a
gradient in the dimensionless strain gives ``e bohr``; divided by the cell
volume that is ``e/bohr^2``, and :data:`~defuqumat.units.E_BOHR2_TO_C_M2` takes
it to C/m^2. Nothing about the field's normalisation has to be known here, and
that is deliberate: :func:`born_charges_from_stress_route` runs this module's
own assembly with :meth:`~defuqumat.scf.driver.Calculation.at_positions` in
place of :meth:`~defuqumat.scf.driver.Calculation.at_strain` and must reproduce
the Born charges, which are validated against ``ph.x`` to every digit it
prints. That is the test the scale and the sign rest on.

**The tensor computed is the proper one, and that is why a polar crystal needs
no correction** (I90). What a measurement sees is Vanderbilt's proper
piezoelectric response (`J. Phys. Chem. Solids 61, 147 (2000)
<https://doi.org/10.1016/S0022-3697(99)00273-5>`_; QE cites it in
``PW/src/bp_c_phase.f90`` and computes nothing from it), the strain derivative
of the reduced Berry phases with the lattice held,
``e^proper_(k)ij = (1/Omega) sum_g a_(g)k d(phi_g)/d(eps_ij)`` in units of the
quantum. The improper ``dP_k/d(eps_ij)`` of the Cartesian polarization also
moves the lattice vectors and the volume that divides them, so

    e^improper_(k)ij = e^proper_(k)ij + delta_ki P_j - delta_ij P_k

(symmetrised in ``ij``). Which one the contraction is follows from writing it
as the mixed derivative of ``E - Omega E.P`` at frozen plane-wave
coefficients: the frozen-state strain derivative of ``Omega P_k`` is
``delta_ki Omega P_j``, exactly the lattice's part of the total
``d(Omega P_k)/d(eps_ij)``, so the contraction ``-(d_psi d_eps E) . dpsi_k`` is
the part the phases carry, the proper tensor. **This paragraph said the
opposite until I90**, with the sign of the ``delta P`` terms reversed as well,
and refused every polar crystal for a correction that was never missing. The
check is a Berry-phase finite difference on a polar cell (AlAs with As at
``a(1/4, 1/4, 0.29)``, ``mm2``, ``P_z = -0.180 C/m^2``): at an ``8 8 8`` mesh
the response route sits 2.8e-3, 5.4e-4 and 1.6e-3 C/m^2 from the proper
difference on ``e_31``, ``e_33`` and ``e_15``, where the improper reading of
``e_31`` and ``e_15`` and the fixed-Cartesian-field reading of ``e_33`` are
0.18, 0.09 and 0.18 away (``notes/incompat/I90.md``,
``test_piezoelectric.py::test_a_polar_crystal_reads_the_proper_tensor``). The
proper tensor is also the one that does not depend on the branch of ``P``,
which the improper one does by a quantum, 1.45 C/m^2 on that cell.

**An augmented dataset on a polar crystal is still refused**
(:func:`require_a_measured_polar_crystal`): the argument needs the frozen
phases to be strain-independent, and with ``S`` in the Berry overlaps they are
not, a term that has been checked only on zincblende ``e_14``, where every
polar component vanishes by symmetry.

**What is left out and is not an approximation.** This is the *clamped-ion*
constant: the atoms are carried along by the strain in crystal coordinates and
are not allowed to relax. The measured constant adds the internal-strain term
``sum_a Z*_a (C^-1)_a,b Lambda_b`` of the review's Eq. (111), and the review is
also where the warning about it belongs -- the two contributions "are often of
opposite sign and close in absolute value, so that a well converged calculation
is needed in order to extract a reliable value for their sum". Every ingredient
of that term is in this package (``Z*`` from P24b, the force constants from
P25, and ``Lambda = -d^2E/du d(eps)`` which is this module's ``jvp`` with the
strain response as its tangent instead of the field's), and it is the next step
rather than part of this one.

**The peak working set is the tape of a strained gradient, and it is large.**
Forward-over-reverse through :func:`~defuqumat.stress.energy.strained_energy`
holds every radial and reciprocal-space intermediate the *setup* rebuilds when
the cell moves -- ``V_loc(|G|)``, ``rho_core(|G|)``, ``f_l(|k+G|)``,
``Q^L_nm(|G|)`` -- which a displacement does not touch at all. Measured on
two-atom AlAs at ``ecutwfc = 10`` with 64 k-points: **4.2 GB** against the Born
charge's 1.13 on the same field response, and 6.4 s against 0.8. It does **not**
move with ``k_batch``, because what the tape holds is not the k axis.
:func:`piezoelectric_zstar_eu_style` is the same number for 4.0 s and no extra
memory, and on a cell where this one does not fit it is the route to reach for.
`PERFORMANCE.md` carries the table. **Where the field response walks the k axis
a chunk at a time** (memory mode on a card, a streamed store; ``efield._streams``)
this route walks it too (:meth:`~defuqumat.response.chunked.StreamedField.
piezoelectric`), and its tape is one chunk's: on two-atom ultrasoft AlAs on the
RTX A2000 the call no longer grows with the mesh, 769 MB at 64 k-points against
1350 before and an SCF of 178 (`PERFORMANCE.md`, "The piezoelectric tensor a
k-chunk at a time").

**Elk is the only established code with a piezoelectric tensor and it takes the
expensive route.** ``piezoelt.f90`` (task 380) runs a full ground state per
strain tensor, computes the Berry-phase polarization of each, and finite-
differences them with a ``2 pi`` branch fix-up between the two -- ``nstrain``
self-consistent calculations where this is one. ``pw.x`` has no piezoelectric
tensor at all: the only occurrence of the word in the vendored tree is a
citation of Vanderbilt's paper in a comment in ``PW/src/bp_c_phase.f90``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.batching import map_k
from defuqumat.forces.energy import FrozenState, energy_at
from defuqumat.response.born import _raw_mixed_state
from defuqumat.response.efield import (
    dielectric_tensor,
    require_a_symmetrisable_response,
)
from defuqumat.response.electrostriction import (
    refined_states,
    require_a_measured_spinor_third_derivative,
    require_converged_responses,
)
from defuqumat.response.sternheimer import require_a_sternheimer_regime
from defuqumat.stress.energy import require_a_differentiable_cell
from defuqumat.units import E_BOHR2_TO_C_M2
from defuqumat.eager import compiled_jvp

__all__ = [
    "PiezoelectricTensor",
    "piezoelectric_tensor",
    "clamped_ion_piezoelectric",
    "born_charges_from_stress_route",
    "piezoelectric_zstar_eu_style",
    "piezoelectric_from_strain_response",
    "require_a_piezoelectric_tensor",
    "KMESH_STEP",
    "ULTRASOFT_MESH",
    "PAW_KMESH_DEFICIT",
    "require_a_measured_dataset",
    "require_a_measured_polar_crystal",
    "polar_direction",
    "is_a_polar_crystal",
    "to_voigt",
]

#: ``(i, j)`` of each Voigt index, in the standard order ``xx yy zz yz xz xy``.
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


@dataclass(frozen=True)
class PiezoelectricTensor:
    """What :func:`piezoelectric_tensor` returns.

    Attributes:
        e: ``(3, 3, 3)`` in ``e/bohr^2``, indexed ``e[k, i, j]`` -- the
            polarization along ``k`` induced by the strain component ``ij``,
            symmetric in the last two indices.
        voigt: ``(3, 6)`` in **C/m^2**, the form a table quotes ``e_14`` in:
            the columns are ``xx yy zz yz xz xy`` and there are no factors of
            two, for :class:`~defuqumat.response.elastic.ElasticConstants`'
            reason -- the engineering convention puts the two on the *strain*
            (``eps_4 = 2 eps_23``), so ``P_i = e_iJ eps_J`` needs none on the
            coefficient.
        dielectric: the :class:`~defuqumat.response.efield.DielectricTensor` the
            field response was taken from, so that ``epsilon_infinity`` and (if
            it was asked for) the Born charges come back with it rather than
            costing a second solve.
        converged: whether that response converged.
        nk: how many k-points the response was integrated over, and ``grid``
            the Monkhorst-Pack divisions behind them when the set came from a
            grid rather than from an explicit list. **This is on the result
            because it is the one parameter of this quantity that nothing
            inside it can see**: the three routes share one field response and
            the ``Z*`` anchor is the same assembly in another coordinate, so
            every internal check moves with the mesh instead of catching it.
        kmesh_drift: the relative change of ``e`` across the last step of a
            k-mesh ladder, when one was run
            (:func:`~defuqumat.workflows.piezo_ladder.piezoelectric_kmesh_ladder`),
            and ``None`` when the mesh was taken on trust. It is a *step* and
            not an error: on the one cell where both are known the remaining
            distance to the Berry-phase value was about three times the last
            step.
    """

    e: np.ndarray
    voigt: np.ndarray
    dielectric: object = None
    converged: bool = True
    nk: int | None = None
    grid: tuple | None = None
    kmesh_drift: float | None = None

    @property
    def e14(self) -> float:
        """The single independent component of a zincblende crystal, in C/m^2."""
        return float(self.voigt[0, 3])


def to_voigt(e: np.ndarray) -> np.ndarray:
    """``(3, 3, 3)`` -> ``(3, 6)``: ``e_iJ = e_(i)jk``, no factors of two.

    The engineering convention puts the two on the **strain**
    (``eps_4 = 2 eps_23``), so that ``P_i = sum_jk e_(i)jk eps_jk`` is
    ``sum_J e_iJ eps_J`` with the coefficient untouched -- and equivalently
    ``e_iJ = d(sigma_J)/dE_i``, where a stress in Voigt form carries no two
    either. It is :class:`~defuqumat.response.elastic.ElasticConstants`'
    convention one rank down, and it is the one every table of ``e_14`` is in.
    """
    e = np.asarray(e)
    return np.stack([e[:, i, j] for i, j in VOIGT], axis=1)


#: The last ladder step below which :func:`piezoelectric_tensor` stops warning.
#:
#: **It is a threshold on the step and the step is not the error**, which
#: is the one thing to know before reading a silent run as a converged one. On
#: zincblende AlAs, where the ladder and an independent Berry-phase value are
#: both known, ``e_14`` moves 10 per cent from ``4 4 4`` to ``6 6 6``, 2.1 per
#: cent to ``8 8 8``, 0.44 per cent to ``10 10 10`` and 0.12 per cent to
#: ``12 12 12`` (-0.669096, 2026-10-09), so the approach is geometric with a
#: ratio of about a quarter and the distance left after a step is about a third
#: of the step. The 1.2 per cent that ``10 10 10`` sat from the Berry value is
#: the cell's ``ecutwfc = 10`` and not the mesh: at 30 Ry the ``12 12 12`` rung
#: and the Berry value agree to 0.25 per cent (``OPEN.md`` Part XIII item 3).
#: So one per cent here means a few tenths of a per cent of mesh error left on
#: that cell, it says nothing about the cutoff, and it is a place to stop
#: warning rather than a claim of convergence.
KMESH_STEP = 0.01

#: ``e_14`` in C/m^2 on zincblende AlAs at ``4 4 4``, ``6 6 6``, ``8 8 8`` and
#: ``10 10 10``, against a Berry-phase finite difference of -0.6614 to -0.6620
#: on the same cell (``PLAN.md`` P50, Triton ``20337789``). The curve's own
#: limit is about -0.6688 (``12 12 12`` reads -0.669096), and the 1 per cent
#: between it and the Berry value is the 10 Ry cutoff, which a finite
#: difference at constant cutoff feels and a derivative at a fixed basis does
#: not. Quoted in the warning because a user with no ladder of their own still
#: needs a number.
KMESH_CURVE = (-0.763786, -0.687475, -0.672897, -0.669907)

#: The deficit of ``e_14`` from each cell's own Berry-phase value, in per cent,
#: at ``4 4 4``, ``6 6 6`` and ``8 8 8`` on zincblende AlAs, ultrasoft (at 45
#: Ry; 25 and 35 Ry agree to 0.03 points) and norm-conserving (at 30 Ry), both
#: cutoffs converged (``OPEN.md`` Part XIII item 3, 2026-10-10). Quoted in the
#: k-mesh warning of an ultrasoft run, which is what replaced refusing one
#: below :data:`ULTRASOFT_MESH`.
ULTRASOFT_KMESH_DEFICIT = (15.30, 3.73, 0.86)
CALIBRATION_KMESH_DEFICIT = (14.54, 3.65, 1.01)

#: The same deficit on the PAW cell, ``tests/data/qe/alas-piezo-paw.in`` at
#: 25/200 Ry, against **pw.x's** Berry-phase finite difference on the two
#: strained cells (0.693273 C/m^2; 0.693240 at 30/240 Ry, where the ``8 8 8``
#: deficit is 0.92), 2026-10-19 (``notes/incompat/I89.md``). Quoted in the
#: k-mesh warning of a PAW run, which is what replaced refusing one.
PAW_KMESH_DEFICIT = (15.22, 3.71, 0.86)


def _kmesh_of(calculation):
    """``(nk, grid)`` of the set the response will be integrated over."""
    kpoints = calculation.system.kpoints
    grid = getattr(kpoints, "grid", None)
    return int(kpoints.nk), (None if grid is None else tuple(int(n) for n in grid))


def _warn_about_the_kmesh(calculation, drift) -> None:
    """Say that nothing in this assembly can see its own Brillouin-zone sum.

    **The one guard this quantity had no version of.** Every internal check it
    carries -- the three routes against each other, the symmetry statements, the
    wedge against the closed grid, the ``Z*`` anchor -- is insensitive to the
    k-mesh, because the routes share the field response and the anchor is the
    same assembly in the position coordinate. So a run on a mesh that would be
    ample for a total energy returns a tensor that is thirteen per cent out and
    announces nothing, which is what happened here on the committed ``4 4 4``
    input (``OPEN.md`` Part XIII item 3). A warning is the honest answer rather
    than a refusal: which mesh is enough is a property of the crystal, and the
    ladder that measures it is one call away.
    """
    if drift is not None and drift < KMESH_STEP:
        return
    nk, grid = _kmesh_of(calculation)
    where = f"{nk} k-points" + ("" if grid is None else f" ({grid[0]} {grid[1]} {grid[2]})")
    if drift is None:
        measured = (
            "this run's own k-convergence has not been measured. On zincblende "
            "AlAs, against a Berry-phase finite difference that shares no "
            "machinery with it, e_14 reads "
            + ", ".join(f"{value:.4f}" for value in KMESH_CURVE)
            + " C/m^2 at 4 4 4, 6 6 6, 8 8 8 and 10 10 10 and -0.6691 at "
              "12 12 12, so a committed-quality 4 4 4 mesh is 14 per cent out "
              "there and 8 8 8 is 0.6"
        )
        if getattr(calculation, "is_paw", False):
            # The PAW counterpart of the branch below, measured against pw.x's
            # Berry-phase value on the same crystal (2026-10-19).
            measured += (
                ". On a PAW dataset of the same crystal the deficit from pw.x's "
                "Berry-phase value is "
                + ", ".join(f"{value:.2f}" for value in PAW_KMESH_DEFICIT)
                + " per cent at 4 4 4, 6 6 6 and 8 8 8, against "
                + ", ".join(f"{value:.2f}" for value in CALIBRATION_KMESH_DEFICIT)
                + " for the norm-conserving cell at a converged cutoff, so the "
                  "dataset moves it by less than a point and the mesh is the "
                  "error"
            )
        elif getattr(calculation, "is_ultrasoft", False):
            # The one place the dataset enters this warning: what an
            # ultrasoft run on a coarse mesh used to be refused for, measured
            # (``ULTRASOFT_MESH``, 2026-10-10 at a converged cutoff).
            measured += (
                ". On an ultrasoft dataset of the same crystal the deficit "
                "from its own Berry-phase value is "
                + ", ".join(f"{value:.2f}" for value in ULTRASOFT_KMESH_DEFICIT)
                + " per cent at 4 4 4, 6 6 6 and 8 8 8, against "
                + ", ".join(f"{value:.2f}" for value in CALIBRATION_KMESH_DEFICIT)
                + " for the norm-conserving cell at a converged cutoff, so the "
                  "dataset moves it by less than a point and the mesh is the "
                  "error"
            )
    else:
        measured = (
            f"the last step of the ladder that was run moved the tensor by "
            f"{drift * 100:.1f} per cent, which is above the {KMESH_STEP * 100:.0f} "
            "per cent this stops warning at; the step measures the error "
            "rather than equalling it (a third of it was left after the last "
            "step on AlAs, more on a crystal that converges more slowly)"
        )
    warnings.warn(
        f"the piezoelectric tensor was integrated over {where} and {measured}. "
        "Nothing inside this quantity can see that: the three routes share one "
        "field response and the Z* anchor is the same assembly in the position "
        "coordinate, so every internal check moves with the mesh instead of "
        "catching it. Measure this crystal's own curve with "
        "defuqumat.workflows.piezo_ladder.piezoelectric_kmesh_ladder "
        "(Calculator.get_piezoelectric_kmesh_ladder), which reruns the ground "
        "state and the response on a ladder of meshes and puts the last step on "
        "the result; pass kmesh_warning=False to silence this once the mesh is "
        "known to be enough",
        RuntimeWarning,
        stacklevel=3,
    )


# -- the refusals ------------------------------------------------------------


def polar_direction(calculation) -> np.ndarray:
    """The projector onto the directions a spontaneous polarization may point.

    ``(1/N) sum_R R`` over the crystal's point group: a vector survives it only
    if every operation leaves it alone, which is exactly the condition for the
    class to be polar. Zero for ``-43m`` (AlAs) and for any centrosymmetric
    class (silicon), rank one for ``6mm`` (wurtzite), rank three for ``P1``.

    **Taken from the crystal rather than from the run.** A response is often
    computed with ``nosym``, whose symmetry list is the identity alone and
    would call every crystal polar; what decides whether a polarization can
    exist is the crystal, so the operations are searched for here.
    """
    from defuqumat.system.symmetry import cartesian_rotations, find_symmetries

    cell = calculation.system.cell
    symmetries = find_symmetries(cell, calculation.system.structure)
    return cartesian_rotations(cell, symmetries).mean(axis=0)


def is_a_polar_crystal(calculation) -> bool:
    """Whether :func:`polar_direction` is nonzero: the crystal's class is polar."""
    return bool(np.abs(polar_direction(calculation)).max() > 1.0e-6)


def require_a_measured_polar_crystal(calculation) -> None:
    """A polar crystal runs on a norm-conserving dataset and is refused on an
    augmented one.

    **What this used to refuse was not a missing term** (I90). The contraction
    this module computes, the field response against the strain derivative of
    the energy at frozen plane-wave coefficients, is Vanderbilt's *proper*
    tensor ``(1/Omega) sum_g a_g d(phi_g)/d(eps_ij)``, the one a measurement
    sees, and not the improper ``dP_k/d(eps_ij)`` it was taken to be: written
    as the mixed derivative of ``E - Omega E.P``, the frozen-state strain
    derivative of ``Omega P_k`` is ``delta_ki Omega P_j``, which is exactly the
    part of ``d(Omega P_k)/d(eps_ij)`` that the lattice carries, so the
    contraction is the part that the reduced phases carry. On a polar
    norm-conserving cell (AlAs with As moved to ``a(1/4, 1/4, 0.29)``,
    ``mm2``) it agrees with a Berry-phase finite difference of the proper form
    on the components the ``delta P`` terms reach; ``notes/incompat/I90.md``
    has the numbers. So nothing is added and a polar norm-conserving crystal
    is not refused. What a polar crystal does need, on a symmetry-reduced
    k-set and on the differentiated route, is the wedge completion of the
    field's density response (:func:`_polar_norm_conserving`), since the
    residue a diagonal strain leaves lands exactly on the polar direction.

    **An augmented dataset is still refused on a polar crystal**, for a reason
    of its own. The argument above needs the reduced polarization at frozen
    coefficients to be strain-independent, which holds when the Berry overlaps
    are ``sum_G c* c`` over the integer sphere. For an ultrasoft dataset they
    carry ``S``, whose ``vkb`` is ``beta(|k+G|)`` and deforms with the cell, so
    the frozen phases move under a strain, and that term has been measured
    only on zincblende ``e_14``, where every polar component is zero by
    symmetry. A polar PAW crystal is refused here too: ``is_ultrasoft`` is true for
    any augmented dataset, and :func:`require_a_measured_dataset` refuses nothing since
    I89 lifted its PAW half (audit 2026-11-15, ``strain`` F2).
    """
    if not calculation.is_ultrasoft:
        return
    if is_a_polar_crystal(calculation):
        projector = polar_direction(calculation)
        directions = np.linalg.matrix_rank(projector, tol=1.0e-6)
        raise NotImplementedError(
            "the piezoelectric tensor of a polar crystal with an ultrasoft or PAW "
            "dataset is not implemented: this crystal's point group leaves "
            f"{directions} direction(s) invariant, and on a polar crystal the "
            "components that pair two equal Cartesian labels (e_31, e_33, e_15) "
            "are allowed. The proper tensor computed here equals a Berry-phase "
            "finite difference on a norm-conserving polar crystal, but for an "
            "augmented dataset the Berry overlaps carry S, whose projectors "
            "deform with the cell, and that strain term has been checked only "
            "on zincblende e_14, where those components vanish by symmetry. "
            "A norm-conserving dataset, or a non-polar class, has no such term"
        )


#: The Monkhorst-Pack division at which an **ultrasoft** dataset's own error
#: first falls below the norm-conserving calibration's, on one crystal.
#:
#: **A documented number and no longer a refusal** (2026-10-11, the user's
#: decision, ``OPEN.md`` Part XIII item 3). Re-measured on zincblende AlAs at a
#: converged cutoff (2026-10-10, 25 to 45 Ry for the ultrasoft cell, 30 Ry for
#: the calibration), the deficit of ``e_14`` from each cell's own Berry-phase
#: finite difference is 15.30, 3.73 and 0.86 per cent at ``4 4 4``, ``6 6 6``
#: and ``8 8 8`` for ultrasoft against 14.54, 3.65 and 1.01 for
#: norm-conserving, so the dataset's share is +0.75, +0.08 and -0.15 points
#: against mesh errors of 15, 3.7 and 0.9 per cent. Eight is still where the
#: ultrasoft deficit first falls below the calibration's, which is the rule
#: this constant was set by; what fell is the premise of refusing below it,
#: that the dataset and the mesh could not be told apart there. They can at
#: every mesh measured, and the mesh is the larger error at every one, so an
#: ultrasoft run on a coarse mesh gets the same k-mesh warning a
#: norm-conserving one does (:func:`_warn_about_the_kmesh`), with the three
#: ultrasoft offsets in it. (The 2026-09-20 figures this replaced, 1.26 per
#: cent at ``8 8 8`` against the calibration's 1.62, were taken against a
#: Berry value on 7 strings over 4x4 and at the calibration's 10 Ry.)
ULTRASOFT_MESH = 8


def require_a_measured_dataset(calculation, drift=None,
                               allow_a_coarse_mesh: bool = False) -> None:
    """Nothing since 2026-10-19: the PAW half was lifted by a measurement.

    **PAW is measured and no longer refused** (``notes/incompat/I89.md``).
    On ``tests/data/qe/alas-piezo-paw.in``, zincblende AlAs with
    ``Al/As.pbe-n-kjpaw_psl.1.0.0`` at 25/200 Ry, the taped route on the
    wedges of ``4 4 4``, ``6 6 6`` and ``8 8 8`` reads ``e_14`` = 0.817718,
    0.720006 and 0.699317 C/m^2 (0.699698 at 30/240 Ry), against **pw.x's own
    Berry-phase finite difference** on the two strained cells, 0.693273
    (0.693240 at 30/240 Ry; 15 strings over 8x8, ``eps_4 = 0.01``, ground
    state on ``6 6 6``), which shares no code with this package. The deficit
    is :data:`PAW_KMESH_DEFICIT`, 15.22, 3.71 and 0.86 per cent, beside the
    ultrasoft cell's 15.30, 3.73 and 0.86 and the norm-conserving
    calibration's 14.54, 3.65 and 1.01: the dataset moves the deficit by less
    than a tenth of a point at ``8 8 8`` and the mesh is the error, as it is
    for the other two. The ``10 10 10`` and ``12 12 12`` rungs read 0.694466
    and 0.693264, deficits of 0.17 and -0.001 per cent, and the last of those
    is better than the reference: ``pw.x`` moves by 0.10 per cent from 15
    strings over 8x8 to 21 over 12x12 (0.693240 to 0.693927 at 30 Ry), and the
    ``12 12 12`` rung by 0.05 per cent across 25, 30 and 35 Ry. This
    package's own PAW Berry phase was checked against ``pw.x`` on the same
    cell (strings to 3.2e-06, ``P`` to 1.0e-07 e/Omega bohr), and its finite
    difference reads 0.693263 against ``pw.x``'s 0.693273.

    **What the comparison can and cannot see.** The one term this route has
    and ``method='zstar_eu'`` lacks on a PAW dataset, the one-centre cross
    term of :func:`require_a_norm_conserving_transcription`, moves ``e_14`` by
    7.5e-04 at ``4 4 4`` and 5.3e-04 at every mesh from ``8 8 8`` to
    ``12 12 12`` (0.08 per cent), which is below the 0.10 per cent the
    reference's own string mesh is worth. So the Berry value checks the PAW
    tensor as a whole, the dataset and the mesh, and it does not resolve that
    one term; what says the term is carried is that this route differentiates
    the energy, whose one-centre part is a function of ``becsum``.

    **The ultrasoft mesh condition was dropped on 2026-10-11** (the user's
    decision, ``OPEN.md`` Part XIII item 3): at a converged cutoff the
    ultrasoft deficit from its own Berry value is within 0.75 points of the
    norm-conserving calibration's at every mesh measured (:data:`ULTRASOFT_MESH`
    has the table), so below eight divisions the error is the mesh's and the
    k-mesh warning, which both datasets get, is the honest answer. ``drift``
    and ``allow_a_coarse_mesh`` are kept so that no caller breaks, and neither
    does anything any more; everything below up to the PAW refusal is the
    history of how the ultrasoft half was lifted.

    Nothing in the assembly is norm-conserving. The density and ``becsum`` are
    handed to the functional as builders that carry the strain, which is what
    the strain response already needed, and the *displacement* leg of the same
    assembly is validated on all three pseudopotential kinds, being the Born
    charge.

    **One sentence that stood here is false and was measured to be false on
    2026-09-19.** It said that "``qq_ij`` has no cell in it, so the constraint
    stays strain-independent for an ultrasoft dataset exactly as it is for a
    norm-conserving one". ``qq_ij`` indeed has no cell in it and the conclusion
    does not follow: ``S = 1 + sum_ij |beta_i> q_ij <beta_j|`` also carries
    ``vkb``, which is ``beta(|k+G|)`` and moves with the cell like every other
    radial transform, so ``<psi|S|psi>`` deforms under a strain whatever
    ``q_ij`` does. :func:`~defuqumat.response.strain.overlap_derivatives` is the
    ``jvp`` that says so, and it is *not* zero here:
    :func:`_multiplier_strain_term`, which is that object contracted with the
    multipliers' own response, is **-0.00325 C/m^2** on ``alas-piezo.in`` at 64
    k-points (Triton ``20339308_0``). A term measured at a fifth of the
    disagreement between two routes is not a term that vanishes.

    *All three of those terms were written on 2026-09-19 and the two routes now
    agree to 3.4e-08 on a wedge and 1.0e-07 at 64 k-points; what the paragraph
    below describes is what the refusal was protecting against until then, and
    the refusal stays for the separate reason the last paragraph gives.*

    *(History, 2026-09-19: the two paragraphs below are what the PAW refusal
    rested on until 2026-10-19. The first stays true -- ``zstar_eu`` still
    refuses PAW -- and the second is closed by
    ``tests/regression/test_piezoelectric_paw.py`` and the measurement above.)*
    **Two things about PAW, and both are reasons this refusal is not a
    formality.** :func:`piezoelectric_zstar_eu_style` refuses it outright
    (:func:`require_a_norm_conserving_transcription`), and in the taped route
    :func:`~defuqumat.response.born._full_zone_becsum_response` is now **live in
    the strain coordinate and exercised by nothing**: the wedge completion runs
    for PAW as well as for ultrasoft, and no non-centrosymmetric PAW cell is
    committed, so the one dataset kind whose ``becsum`` reaches the energy
    outside the dense grid has neither of its two new paths under a test. That is
    a hole in the coverage rather than a known defect, and it is written here
    because this refusal is what stands between it and a user.

    **The consequence is larger than the sentence.** If ``S`` deforms then this
    assembly, carrying only the states tangent -- no multipliers, no
    ``add_for_charges`` sandwich, no full-zone shift -- was missing on an
    ultrasoft dataset exactly what
    :func:`~defuqumat.response.born.born_effective_charges` supplies in the
    position coordinate, and :func:`born_charges_from_stress_route`'s docstring
    has said as much all along: run in the position coordinate this assembly is
    ``Z*`` *minus the constraint term an ultrasoft dataset adds*. So the
    refusal below is not a formality waiting on a measurement; **both** routes
    to this tensor are incomplete for an augmented dataset, and the one
    reference that is not is the Berry-phase finite difference.

    **What is missing is a measurement, and what stood here named the wrong
    obstacle.** The claim was that "every ultrasoft and PAW dataset committed
    here belongs to a centrosymmetric crystal", and it was already false on the
    day it was written: ``Al.pbe-n-rrkjus_psl.1.0.0.UPF`` and
    ``As.pbe-n-rrkjus_psl.1.0.0.UPF`` are committed and
    ``tests/data/qe/alas-magnetoelectric-nosoc.in`` already builds zincblende
    from them, which is exactly the non-polar, non-centrosymmetric class
    the polar refusal (now :func:`require_a_measured_polar_crystal`) named as
    handled. A reader who believed the
    sentence would have gone looking for a pseudopotential; the case exists and
    ``tests/data/qe/alas-piezo.in`` is now the nonmagnetic version of it.

    **What blocks it is a missing measurement, not a missing term.** An earlier
    form of this docstring, and of the message below, said that the strain leg
    goes through :func:`~defuqumat.response.strain.strain_response` and that
    *that* refuses ultrasoft and PAW because ``Q_ij(r)`` is a function of the
    cell. It does not: P41 lifted that refusal, ``overlap_derivatives`` and
    ``density_of_strained_states`` are the term, and
    ``test_electrostriction.py`` pins them against a central difference of the
    converged density at 4.6e-4 (ultrasoft) and 4.7e-4 (PAW) beside a
    norm-conserving control at 1.9e-4. Sending a reader to write a term that has
    existed since P41 is wasted work, which is why the cause is corrected here
    while the refusal stays.

    **What stays true is that the quantity has never been measured on an
    augmented dataset.** Whether *this* assembly, a ``jvp`` of the stress rather
    than of the density, needs anything beyond what ``strain_response`` already
    carries is a separate question, and a plausible argument about the strain
    coordinate is exactly what P44 falsified by measurement on the third
    derivative: two of its ingredients transferred, the residue did not, and it
    was localised only because it could be measured.

    The one attempt so far does not count (Triton `20336374`, 2026-09-19):
    ``tests/data/qe/alas-piezo.in`` gave ``e_14 = +0.815929`` against a
    Berry-phase finite difference's ``+0.687757``, 15.7 per cent, but the same
    comparison on the norm-conserving calibration cell is 13.4 per cent out at
    the same ``4 4 4`` mesh and falls to 1.6 per cent at ``8 8 8``, so that
    number measures this quantity's own k-convergence and not the dataset (see
    ``PLAN.md`` P50). Lifting the refusal is the ultrasoft tensor at a converged
    mesh against a Berry-phase value on the same cell, and the cell is
    committed.
    """
    # PAW was refused here until 2026-10-19 and is measured now (the
    # docstring); nothing is left to refuse, and the function is kept so that
    # no caller breaks.
    # ``drift`` and ``allow_a_coarse_mesh`` are no longer read: an ultrasoft
    # run on any mesh goes on to the k-mesh warning, where the mesh's error is
    # quoted for both datasets (2026-10-11).


@dataclass(frozen=True)
class _Regime:
    """The regime a ``System`` will run in, read off it and its pseudopotentials.

    **What the refusals below read, and nothing else**, so that
    :func:`require_a_piezoelectric_tensor` can answer from the input rather
    than from a built :class:`~defuqumat.scf.driver.Calculation`. Every guard in
    the chain duck-types its argument by attribute -- the spin regime, the
    occupations and the k-set off ``system``, the symmetry off ``symmetries``,
    which kind of dataset off ``is_ultrasoft``/``is_paw`` -- and none of them
    reads the G sphere, either FFT grid, ``vkb`` or ``Q_ij(G)``, which are what
    the constructor spends its time and memory on.

    **Each field is computed by the function ``Calculation.__init__`` itself
    calls**, rather than by a transcription of it, so an edit to the rule moves
    both (``OPEN.md`` Part XVII item 1). ``functional`` is
    :func:`~defuqumat.xc.functional.functional_of`; ``two_fermi_energies`` and
    ``magnetic_field`` are :attr:`System.two_fermi_energies` and
    :attr:`System.has_applied_field`, the second being
    ``_build_magnetic_field``'s early return, and carrying only **whether**
    there is a field or a constrained moment (``True``) or not (``None``),
    since the rest of that method builds integration spheres on the dense grid
    and every guard asks ``is not None`` and nothing more. ``is_ultrasoft`` and
    ``is_paw`` are :func:`~defuqumat.pseudo.augmentation.is_augmented` and
    :func:`~defuqumat.paw.onecenter.has_paw`, the two builders' early returns,
    where the constructor reads whether the builder returned ``None``; the
    first runs over the *atoms'* species and the second over every species
    given, and that difference is the builders'. ``gamma_only``, ``is_hubbard``
    and ``symmetries`` call what the constructor calls.

    ``system`` is the input as given, **without** the ``K_POINTS gamma``
    substitution the constructor makes when it cannot consume the half-sphere
    storage. That substitution is ``dataclasses.replace(kpoints,
    gamma_only=False)`` (:func:`~defuqumat.scf.driver._without_gamma_storage`),
    so the shift, the grid and the count -- everything a guard here reads off
    the set -- are the same either way, and making it would only issue the
    warning the calculation built afterwards issues again. ``gamma_only``
    itself is the constructor's own predicate.
    """

    system: object
    symmetries: object
    functional: object
    nspin: int
    noncolin: bool
    #: ``System.nspin_mag``: 4 for a spinor that carries a magnetization, which
    #: the tensor refuses (:func:`~defuqumat.response.electrostriction.
    #: require_a_measured_spinor_third_derivative`), and 1 for one that does not.
    nspin_mag: int
    spiral: bool
    gamma_only: bool
    two_fermi_energies: bool
    is_ultrasoft: bool
    is_paw: bool
    is_hubbard: bool
    magnetic_field: object

    @classmethod
    def of(cls, system, pseudos) -> "_Regime":
        """Build it the way ``Calculation.__init__`` builds each attribute."""
        from defuqumat.hubbard.manifold import build_hubbard_setup
        from defuqumat.paw.onecenter import has_paw
        from defuqumat.pseudo.augmentation import is_augmented
        from defuqumat.scf.driver import gamma_storage_is_consumable
        from defuqumat.xc.functional import functional_of

        pseudos = tuple(pseudos)
        noncolin = bool(system.noncolin)
        return cls(
            system=system,
            symmetries=system.symmetry_group(),
            functional=functional_of(system, pseudos),
            nspin=int(system.nspin),
            noncolin=noncolin,
            nspin_mag=int(system.nspin_mag),
            spiral=bool(system.spiral),
            gamma_only=gamma_storage_is_consumable(system, pseudos),
            two_fermi_energies=system.two_fermi_energies,
            is_ultrasoft=is_augmented(pseudos, system.structure),
            is_paw=has_paw(pseudos),
            # The builder rather than ``system.hubbard is not None``: a card
            # whose parameters are all zero resolves to ``None`` there, and
            # that is the case where the two would disagree.
            is_hubbard=build_hubbard_setup(
                system.hubbard, system.structure, pseudos, noncolin=noncolin,
                nspin=int(system.nspin),
            ) is not None,
            magnetic_field=True if system.has_applied_field else None,
        )


def require_a_piezoelectric_tensor(calculation, drift=None,
                                   allow_a_coarse_mesh: bool = False,
                                   *, pseudos=None) -> None:
    """Everything that makes the mixed derivative above not be the answer.

    ``calculation`` is a :class:`~defuqumat.scf.driver.Calculation`, or a
    :class:`~defuqumat.system.builder.System` when ``pseudos`` is given, and
    **the second form is the one to refuse with.** Nothing in this chain reads
    what a calculation builds; it reads the spin regime, the occupations, the
    k-set, the symmetry and which kind of dataset each species is, and all of
    those are properties of the input (:class:`_Regime`). A refusal that had to
    allocate the calculation it was refusing was a refusal at the wrong
    boundary (``OPEN.md`` Part III X3): a caller holding only the input --
    :meth:`~defuqumat.calculator.Calculator.get_piezoelectric_tensor`,
    :func:`~defuqumat.workflows.piezo_ladder.piezoelectric_kmesh_ladder` -- now
    refuses before it runs a ground state rather than after one.

    ``pseudos`` is keyword-only because ``drift`` is the second positional
    argument (:func:`piezoelectric_tensor` passes it that way), and a tuple of
    pseudopotentials slid into its place would not fail.

    **What the ``System`` form does not do is the constructor's own
    refusals** -- a fully-relativistic dataset without ``lspinorb``, a spiral
    with symmetry, a functional with no spin-polarized form, a field on an
    ``nspin = 1`` run. Those are still met when the calculation is built, so
    for a ``System`` no calculation can be built from, this may name a
    refusal of its own where the constructor would have named another; for
    every other ``System`` the two forms raise the same one.
    """
    if pseudos is not None:
        if hasattr(calculation, "system"):
            raise TypeError(
                "pass a Calculation, or a System together with its "
                "pseudopotentials, and not both: a Calculation already "
                "carries the pseudopotentials it was built with"
            )
        calculation = _Regime.of(calculation, pseudos)
    elif not hasattr(calculation, "system"):
        raise TypeError(
            "a System needs its pseudopotentials to be refused on (pass "
            "pseudos=...): whether the dataset is ultrasoft or PAW, and "
            "which functional runs, are read off them"
        )
    require_a_symmetrisable_response(calculation)
    # Not ``metals=True``/``spin_polarized=True``: the *solve* runs for a
    # metal and for two spin channels, and this assembly on top of it has been
    # run with neither. ``noncollinear``: a spinor without a magnetization is
    # measured (``PLAN.md`` P202), and the guard after this one names what is
    # not.
    require_a_sternheimer_regime(calculation, noncollinear=True)
    require_a_measured_spinor_third_derivative(
        calculation, "the piezoelectric tensor")
    require_a_differentiable_cell(calculation)
    require_a_measured_dataset(calculation, drift,
                               allow_a_coarse_mesh=allow_a_coarse_mesh)
    require_a_measured_polar_crystal(calculation)


# -- the assembly ------------------------------------------------------------


def _frozen_energy_of(calculation, psi, eigenvalues, weights, density, becsum):
    """``E(coordinate, states)`` with the mixed state a *function* of both.

    The density and ``becsum`` are handed over as builders rather than as
    arrays, and :mod:`defuqumat.response.born` gives the two reasons in full:
    the SCF's *scalar* symmetrisation must not stand inside a chain rule whose
    tangent is a response, and for an ultrasoft dataset the density itself
    carries the coordinate. Under a strain there is a third reason of the same
    kind -- the density is stored on a grid that does not move and carries a
    factor ``1/Omega``, so it responds to a strain even at frozen states.

    **This is the norm-conserving assembly's energy**, with no multipliers and no
    wedge completion; :func:`_shifted_frozen_energy_of` is the augmented one.
    It carried an optional ``multipliers`` argument until the augmented branch
    needed two more and moved to that function, at which point nothing passed it
    any more.
    """
    positions = jnp.asarray(calculation.system.structure.positions)
    density_of, becsum_of = _raw_mixed_state(
        calculation, positions, psi, weights, density, becsum
    )

    def energy(moved, states):
        return energy_at(
            moved,
            FrozenState(
                wavefunctions=states, weights=weights, eigenvalues=eigenvalues
            ),
            density=density_of, becsum=becsum_of,
            # Asked for exactly when the run is a spinor, as
            # :func:`~defuqumat.forces.energy.reject_spinors` requires of every
            # consumer: the tangent is the field's first-order spinor state,
            # which the dielectric response measures (P83, P98), and the
            # builders are the Born charges' spinor ones (``PLAN.md`` P202).
            spinors=bool(calculation.noncolin),
        )

    return energy


def _shifted_frozen_energy_of(calculation, psi, eigenvalues, weights, density,
                              becsum):
    """:func:`_frozen_energy_of` with the wedge completion as two more arguments.

    Returns ``(energy, density_of, becsum_of)``: the energy takes
    ``(moved, states, multipliers, shift, becsum_shift)``, and the two shifts
    are added to the builders' output. **Their primal is zero and only their
    tangent is used**, so the value of the density is untouched and what moves
    is the *derivative* -- which is the whole construction, since what has to be
    the full-zone object is a factor inside a term quadratic in a per-k tangent
    rather than the density itself.

    The builders come back because
    :func:`~defuqumat.response.born._full_zone_field_response` needs them to build
    the shifts in the first place. This is
    :func:`~defuqumat.response.born.born_effective_charges`' arrangement one
    coordinate over, and the two are deliberately the same shape: the term being
    completed is the same one.
    """
    positions = jnp.asarray(calculation.system.structure.positions)
    density_of, becsum_of = _raw_mixed_state(
        calculation, positions, psi, weights, density, becsum
    )

    def energy(moved, states, multipliers, shift, becsum_shift):
        def shifted_becsum(inner, inner_states, occupations):
            return tuple(
                None if part is None else part + offset
                for part, offset in zip(
                    becsum_of(inner, inner_states, occupations), becsum_shift
                )
            )

        return energy_at(
            moved,
            FrozenState(
                wavefunctions=states, weights=weights, eigenvalues=eigenvalues
            ),
            density=lambda inner, inner_states, occupations, parts: (
                density_of(inner, inner_states, occupations, parts) + shift
            ),
            becsum=shifted_becsum, multipliers=multipliers,
            spinors=bool(calculation.noncolin),
        )

    return energy, density_of, becsum_of


def _field_column(gradient, coordinate, psi, dpsi, nocc):
    """One ``jvp`` of a coordinate gradient along one field response.

    The tangent is the field's first-order wavefunction in the occupied block
    and zero in the coordinate, so what comes back is
    ``d/dE_k [dE/d(coordinate)]`` and nothing else. JAX's ``jvp`` of a
    real-valued function of complex primals is the real-linear tangent map,
    which is where the ``+ c.c.`` of the hand-derived expression comes from.

    **This is the states tangent alone, and that is the whole derivative only
    for a norm-conserving dataset.** An augmented one moves three more things
    with the coordinate -- the multipliers, the constraint's own sandwich and
    the wedge completion of the density -- and
    :func:`clamped_ion_piezoelectric` carries its own loop for them rather than
    growing three more optional arguments here. It used to grow two, and the
    branch went unreachable the moment the third arrived, which is the reason it
    is not four now.
    """
    states = jnp.zeros_like(psi).at[:, :, :nocc].set(dpsi)
    _, column = compiled_jvp(
        gradient, (coordinate, psi), (jnp.zeros_like(coordinate), states)
    )
    return np.asarray(column)


def constraint_strain_term(calculation, solver, weights, commutator) -> np.ndarray:
    """``sum_n w_n <psi_n| dS/d(eps_ab) | P_c r_k psi_n>`` -- ``(3, 3)`` complex.

    :func:`~defuqumat.response.born.constraint_position_term`'s sandwich with
    :meth:`~defuqumat.scf.driver.Calculation.at_strain` where it has
    ``at_positions``, and it is here for the same reason it is there:
    ``dLambda_mn = w_n <psi_m|X|psi_n>`` wants the occupied-occupied block of
    the position operator, and ``<psi_m|r|psi_n>`` is the Berry connection,
    gauge-dependent and not a matrix element of any operator in a periodic
    cell. :func:`~defuqumat.response.born._multiplier_response` therefore reaches
    only the part ``P_c^+ r|psi>`` carries; what is left is finite only in the
    combination it appears in, contracted with ``<psi_n|dS/d(eps)|psi_m>``.
    ``add_for_charges.f90`` is that combination and this is it in the strain
    coordinate.

    **It is worth 0.55 on ultrasoft silicon in the position coordinate**, the
    difference between +0.47 and -0.079, so it is not a correction to be left
    for later; and it is identically zero for a norm-conserving dataset, where
    ``S = 1`` and does not deform.

    ``commutator`` is ``P_c r|psi>`` **before** ``S`` and before
    ``adddvepsi_us``, which is what ``dielectric_tensor`` keeps in
    ``internals["commutators"]`` for exactly this use.
    """
    if not calculation.is_ultrasoft:
        return np.zeros((3, 3))
    from defuqumat.response.strain import strain_tangent

    occupied = solver.psi
    nocc = solver.nocc
    batch = calculation.k_batch
    noncolin = bool(calculation.noncolin)

    def sandwich(strain):
        moved = calculation.at_strain(strain)
        vkb = moved.projectors.vkb
        npwx = vkb.shape[1]
        qq = jnp.asarray(
            moved.qq_so if noncolin else moved.projectors.qq
        ).astype(vkb.dtype)
        total = jnp.zeros((), dtype=vkb.dtype)
        for spin in range(occupied.shape[0]):
            def one_k(ik, spin=spin):
                if noncolin:
                    shape = occupied[spin][ik].shape[:-1] + (2, npwx)
                    left = jnp.einsum(
                        "gc,nag->nac", vkb[ik].conj(),
                        occupied[spin][ik].reshape(shape),
                    )
                    right = jnp.einsum(
                        "gc,nag->nac", vkb[ik].conj(),
                        commutator[spin][ik].reshape(shape),
                    )
                    return jnp.einsum("nai,abij,nbj->n", left.conj(), qq, right)
                left = jnp.einsum("gc,ng->nc", vkb[ik].conj(), occupied[spin][ik])
                right = jnp.einsum("gc,ng->nc", vkb[ik].conj(), commutator[spin][ik])
                return jnp.einsum("ni,ij,nj->n", left.conj(), qq, right)

            values = map_k(one_k, jnp.arange(occupied.shape[1]), batch=batch)
            total = total + jnp.sum(weights[spin][:, :nocc] * values)
        return total

    zero = jnp.zeros((3, 3))
    out = np.zeros((3, 3), dtype=complex)
    for a in range(3):
        for b in range(a, 3):
            _, derivative = compiled_jvp(sandwich, (zero,), (strain_tangent(a, b),))
            out[a, b] = out[b, a] = complex(derivative)
    return out


def _symmetric_in_the_strain(calculation, tensor):
    """``e[k, i, j]`` with its strain pair symmetrised, for a spinor.

    **A strain is symmetric, and the differentiated route takes the gradient in
    all nine components of the deformation.** The antisymmetric three are a
    rigid rotation of the lattice. Without spin-orbit coupling the energy at
    frozen plane-wave coefficients does not change under it, as a function of
    the states, so that part of the mixed derivative is zero and the nine
    columns are the six. **With spin-orbit coupling it is not**: the spinor
    components are frozen too, so the lattice turns against the spin frame,
    the frozen energy changes by the spin torque, and its response to the
    field is a rank-2 pseudotensor that a chiral class allows. On trigonal Se
    (class 32, ``lspinorb``) it reads 6.3e-4 of the largest element on
    ``e[z, x, y] - e[z, y, x]`` and 2.5e-5 on the two other axes, the form
    ``diag(g, g, g')`` of that class, where the symmetric part meets the
    transcribed route to 6.9e-14; at ``soc_scale = 0`` and on zincblende AlAs
    with spin-orbit coupling (not a chiral class) it is zero
    (``notes/incompat/spinor-third.md``). It is not a strain response, and
    :func:`to_voigt` reads one ordering of each pair, so it is removed here.
    The transcribed route differentiates along the six symmetric tangents and
    never has it. ``nspin = 1`` is left as it was, bit for bit.
    """
    if not calculation.noncolin:
        return tensor
    tensor = np.asarray(tensor)
    return 0.5 * (tensor + tensor.transpose(0, 2, 1))


def clamped_ion_piezoelectric(
    calculation, psi, eigenvalues, weights, density, becsum, dpsi, nocc,
    solver=None, field_perturbations=None, commutators=None,
    full_zone: bool = True,
) -> np.ndarray:
    """``(3, 3, 3)`` in ``e/bohr^2``: ``e[k, i, j]``, symmetrised.

    Args:
        calculation: the one the states belong to, at its own cell.
        psi: ``(nspin, nk, nbnd, ndim)``, all bands.
        eigenvalues, weights: ``(nspin, nk, nbnd)``.
        density, becsum: the converged mixed state.
        dpsi: three ``(nspin, nk, nocc, ndim)`` field responses.
        nocc: how many bands they cover -- the solver's own ``nocc``, which is
            one number across the spin channels.
        solver, field_perturbations, commutators: what an **augmented** dataset
            needs and a norm-conserving one has no use for. Given all three,
            the derivative gains three terms that do not exist when ``S`` is the
            identity and the density does not move with the cell at frozen
            states: the multipliers' own first-order change, carried as a third
            tangent the way
            :func:`~defuqumat.response.born.born_effective_charges` carries it;
            :func:`constraint_strain_term`, which is ``add_for_charges.f90``;
            and :func:`~defuqumat.response.born._full_zone_field_response`, which
            completes the one factor of this derivative that is **quadratic** in
            a per-k tangent and which no average of the finished tensor can
            repair. Omit them and the assembly is the states-tangent-only one it
            has always been, which is complete for a norm-conserving dataset and
            short of all three otherwise.
        full_zone: keep the third of those terms. **It exists to be switched
            off in a test and for nothing else.** The completion is identically
            zero on a run with no symmetry, so the only way to see that it is
            doing anything is to run a wedge with it and without it, and a
            wedge test that cannot fail is the trap ``CLAUDE.md`` calls a check
            whose null result cannot be told from a pass. Off, the wedge and the
            closed grid disagree by a thousand times more.

    **Why the augmented branch is skipped exactly and not approximately.** The
    first two extra terms are contracted with ``dS/d(eps)``, and ``S`` is the
    identity for a norm-conserving dataset; the third multiplies the
    frozen-state density response, which at frozen plane-wave coefficients is
    ``-delta_ab rho`` and therefore zero for every traceless strain (on a
    diagonal strain it is not, and on a polar crystal its wedge residue
    survives the average, so a polar norm-conserving crystal takes the third
    term alone, :func:`_polar_norm_conserving`). All of them
    are identically zero on a norm-conserving shear rather than small -- which
    is why this assembly agreed with the transcribed one to 6.2e-15 on a
    norm-conserving cell while both were missing all three. The cost of
    switching them on is real: the matrix-multiplier constraint is an
    ``nbnd x nbnd`` Gram per k-point where the diagonal form is a vector, which
    is why :func:`~defuqumat.forces.energy._constraint_energy` exists separately
    and why a force, a stress and a ``Gamma`` phonon do not pay for it.
    """
    energy = _frozen_energy_of(
        calculation, psi, eigenvalues, weights, density, becsum
    )
    zero = jnp.zeros((3, 3))
    volume = calculation.system.cell.volume

    # **The augmented branch, and it is skipped exactly rather than
    # approximately for a norm-conserving dataset.** Both extra terms are
    # contracted with ``dS/d(eps)``, which is identically zero when ``S`` is the
    # identity, so not paying for them there is a statement about the physics
    # and not a tolerance -- and ``_constraint_energy``'s matrix form is an
    # ``nbnd x nbnd`` Gram per k-point where the diagonal one is a vector.
    augmented = (
        calculation.is_ultrasoft
        and solver is not None
        and field_perturbations is not None
        and commutators is not None
    )
    if not augmented and not is_a_polar_crystal(calculation):
        gradient = jax.grad(
            lambda strain, states: energy(calculation.at_strain(strain), states),
            argnums=0,
        )
        tensor = np.stack([
            -_field_column(gradient, zero, psi, dpsi[axis], nocc) / volume
            for axis in range(3)
        ])
        tensor = _symmetric_in_the_strain(calculation, tensor)
        return calculation.symmetrize_cartesian_tensor(tensor)

    if not augmented:
        return _polar_norm_conserving(
            calculation, psi, eigenvalues, weights, density, becsum, dpsi,
            nocc, full_zone,
        )

    from defuqumat.response.born import (
        _full_zone_field_response, _ground_state_multipliers,
        _multiplier_response,
    )

    # ``_frozen_energy_of`` again, with the wedge completion as two further
    # arguments whose primal is zero: see the comment on ``shifts`` below.
    energy, density_of, becsum_of = _shifted_frozen_energy_of(
        calculation, psi, eigenvalues, weights, density, becsum
    )
    positions = jnp.asarray(calculation.system.structure.positions)
    states_by_axis = [
        jnp.zeros_like(psi).at[:, :, :nocc].set(dpsi[axis]) for axis in range(3)
    ]
    # **The one term of this assembly that is quadratic in a per-k tangent**, and
    # therefore the one a rank-3 average of the finished tensor cannot complete:
    # on an augmented dataset the density moves with the coordinate at frozen
    # states, so the mixed derivative carries ``int (drho/d(eps)) K (drho/dE)``
    # and a wedge sum of a product is not the product of the full-zone objects.
    # P36's rule is that *one* factor has to be made whole and the other left as
    # the raw wedge sum; the field response is the one made whole, because an
    # induced charge density is a polar vector field and ``symdvscf``'s average
    # is already written for it. It is identically zero on a run with no
    # symmetry, which is what makes the wedge and the closed grid a real check of
    # each other. Measured on the committed tiny cell: without it the wedge gives
    # 1.475427270 C/m^2 against the closed grid's 1.474377366, **1.05e-03**,
    # where the contracted route -- which needs none of this, its own screening
    # factor being full-zone already -- splits by 4.8e-06.
    shifts, becsum_shifts = _full_zone_field_response(
        calculation, positions, psi, weights, density_of, becsum_of,
        states_by_axis,
    )
    if not full_zone:
        # The falsifier, and it is a *tangent* that is zeroed rather than a term
        # deleted: everything else about the assembly, including the two
        # constraint terms, stays exactly where it is, so what the pair measures
        # is this completion and not a different calculation.
        shifts = tuple(jnp.zeros_like(shift) for shift in shifts)
        becsum_shifts = tuple(
            tuple(None if offset is None else jnp.zeros_like(offset)
                  for offset in per_axis)
            for per_axis in becsum_shifts
        )

    gradient = jax.grad(
        lambda strain, states, mult, shift, becsum_shift: energy(
            calculation.at_strain(strain), states, mult, shift, becsum_shift
        ),
        argnums=0,
    )
    ground = _ground_state_multipliers(weights, eigenvalues, psi.dtype)
    unshifted = jnp.zeros_like(shifts[0])
    no_becsum_shift = tuple(
        None if offset is None else jnp.zeros_like(offset)
        for offset in becsum_shifts[0]
    )
    columns = []
    for axis in range(3):
        multipliers = _multiplier_response(
            solver, field_perturbations[axis], weights, psi.shape[2], nocc
        )
        _, column = compiled_jvp(
            gradient, (zero, psi, ground, unshifted, no_becsum_shift),
            (jnp.zeros_like(zero), states_by_axis[axis], multipliers,
             shifts[axis], becsum_shifts[axis]),
        )
        column = np.asarray(column)
        # ``born_effective_charges`` subtracts this beside its own column, for
        # the reason :func:`constraint_strain_term` gives: it is the half of
        # ``dLambda`` that the occupied-occupied block cannot carry.
        column = column + np.real(
            constraint_strain_term(calculation, solver, weights, commutators[axis])
        )
        columns.append(-column / volume)
    tensor = _symmetric_in_the_strain(calculation, np.stack(columns))
    # ``symmatrix3``: a wedge sum is exact for a scalar and not for a rank-3
    # tensor. Everything left in this assembly by the time the average is taken
    # *is* linear in the response, which is why the average is the whole of the
    # completion -- the one term that was not is the shift above, and it is
    # completed before it enters rather than after.
    return calculation.symmetrize_cartesian_tensor(tensor)


def _polar_norm_conserving(calculation, psi, eigenvalues, weights, density,
                           becsum, dpsi, nocc, full_zone):
    """The norm-conserving assembly with the field's density response made whole.

    **Why a norm-conserving polar crystal needs the completion** (I90 fix
    round). At frozen plane-wave coefficients the density still moves with a
    *diagonal* strain, as ``-delta_ab rho`` through its ``1/Omega``, so the
    mixed derivative carries ``-delta_ab int rho_raw K (drho/dE_k)_raw``, a
    product of two raw wedge sums. On a symmetry-reduced k-set it leaves a
    residue ``T_(k)ab = delta_ab w_k`` that the rank-3 average maps onto
    :func:`polar_direction`; that is zero for a non-polar class, which is why
    the cheaper branch above is exact there, and it is not zero here. Measured
    on AlAs with As at ``a(1/4, 1/4, 0.29)`` (``mm2``), without this the wedge
    read ``e_31`` and ``e_33`` 1.11e-3, 0.88e-3 and 0.87e-3 C/m^2 above the
    closed grid at ``4 4 4``, ``6 6 6`` and ``8 8 8``, the same on both and
    zero on ``e_15`` and ``e_14``. The cure is the augmented branch's: the
    field response enters as the full-zone object
    (:func:`~defuqumat.response.born._full_zone_field_response`, whose
    ``becsum`` half is empty here), and the strain factor stays raw.

    ``full_zone=False`` zeroes the shift and nothing else, which is the
    falsifier: it is the uncompleted assembly exactly.
    """
    from defuqumat.response.born import _full_zone_field_response

    energy, density_of, becsum_of = _shifted_frozen_energy_of(
        calculation, psi, eigenvalues, weights, density, becsum
    )
    zero = jnp.zeros((3, 3))
    volume = calculation.system.cell.volume
    positions = jnp.asarray(calculation.system.structure.positions)
    states_by_axis = [
        jnp.zeros_like(psi).at[:, :, :nocc].set(dpsi[axis]) for axis in range(3)
    ]
    shifts, _ = _full_zone_field_response(
        calculation, positions, psi, weights, density_of, becsum_of,
        states_by_axis,
    )
    if not full_zone:
        shifts = jnp.zeros_like(shifts)
    gradient = jax.grad(
        lambda strain, states, shift: energy(
            calculation.at_strain(strain), states, None, shift, ()
        ),
        argnums=0,
    )
    unshifted = jnp.zeros_like(shifts[0])
    columns = []
    for axis in range(3):
        _, column = compiled_jvp(
            gradient, (zero, psi, unshifted),
            (jnp.zeros_like(zero), states_by_axis[axis], shifts[axis]),
        )
        columns.append(-np.asarray(column) / volume)
    return calculation.symmetrize_cartesian_tensor(
        _symmetric_in_the_strain(calculation, np.stack(columns)))


def born_charges_from_stress_route(
    calculation, psi, eigenvalues, weights, density, becsum, dpsi, nocc,
) -> np.ndarray:
    """The same ``jvp``, with the atoms as the coordinate: ``(nat, 3, 3)``.

    **This exists to be compared, not to be used.** Run in the position
    coordinate, :func:`clamped_ion_piezoelectric`'s assembly is the *electronic*
    half of a Born effective charge -- ``Z*`` minus its bare ionic term and
    minus the constraint term an ultrasoft dataset adds -- so for a
    norm-conserving crystal ``Z_a delta_ij - this`` is
    :func:`~defuqumat.response.born.born_effective_charges` exactly. Since that
    number is validated against ``ph.x`` to every digit it prints, the
    comparison fixes the sign, the field's normalisation and the volume factor
    of the piezoelectric tensor, none of which any symmetry check would catch.

    Returned unsymmetrised and indexed ``[a, k, j]``: field along ``k``, atom
    ``a`` displaced along ``j``.
    """
    energy = _frozen_energy_of(
        calculation, psi, eigenvalues, weights, density, becsum
    )
    positions = jnp.asarray(calculation.system.structure.positions)
    gradient = jax.grad(
        lambda pos, states: energy(calculation.at_positions(pos), states),
        argnums=0,
    )
    return np.stack([
        _field_column(gradient, positions, psi, dpsi[axis], nocc)
        for axis in range(3)
    ], axis=1)


def require_a_norm_conserving_transcription(calculation) -> None:
    """:func:`piezoelectric_zstar_eu_style` refuses **PAW**, and only PAW.

    **This is a separate refusal from :func:`require_a_measured_dataset` and it
    has to be**, because the two are about different things: that one says the
    *quantity* has never been measured against an independent reference on an
    augmented dataset, and this one says whether this particular assembly is the
    one to measure it with. Lifting the first must not lift the second.

    **Ultrasoft was refused here until 2026-09-19 and is not any more, because
    the two terms it was missing were found and both are in.**
    ``zstar_eu.f90`` line 90 is ``if (okvan) call zstar_eu_us``, three hundred
    further lines this transcription does not have, and what those lines are
    worth here turned out to be two contractions rather than three hundred
    lines, for the reason :mod:`defuqumat.response.born` gives one coordinate
    over: **only one leg of this derivative moves ``S``**, so the case has the
    Born charge's shape and not a phonon's. They are
    :func:`_multiplier_strain_term`, the multipliers' own response against
    ``<psi_m|dS/d(eps)|psi_n>`` together with the ``add_for_charges`` sandwich
    beside it, and :func:`_screened_strain_term`, which is not about the
    constraint at all but about what "bare" means when the coordinate is a
    strain -- ``_bare_strains`` freezes the density *array*, and the density is
    a function of the cell as well as of the states.

    **The measurement, and the cell it was taken on is the point.** The two
    routes are made to agree on ``tests/data/qe/alas-piezo-tiny.in``, ultrasoft
    AlAs at 8 k-points -- a cell chosen for cost and not for physics, which is
    legitimate because **two assemblies of the same mixed second derivative must
    agree at any cutoff and on any mesh**, so their disagreement is a defect and
    not a convergence question. Two rungs of it were run and **each number below
    belongs to one of them**, the committed ``ecutwfc = 10, ecutrho = 44`` and
    the ``12 / 96`` the identity was first read at:

    ===========  ============  ===========  ==========  ==========
    rung         gap before    the term     gap after   peak
    ===========  ============  ===========  ==========  ==========
    ``12 / 96``  -0.023777619  -0.023777621  2.6e-09    18.9 GiB
    ``10 / 44``  (not taken)   -0.022727213  1.7e-07    10.1 GiB
    ===========  ============  ===========  ==========  ==========

    on values of 1.473304 and 1.474377, so the defect is 1.61 and 1.54 per cent
    and the cutoff moves neither it nor ``e_14``. What is left in each case is
    the Sternheimer solve's own threshold rather than round-off, since the two
    routes contract differently-converged intermediates. The same two terms were
    measured together on ``alas-piezo.in`` at 64 k-points (Triton
    ``20339831``), where the gap was 1.8 per cent.

    **What the norm-conserving agreement was worth, which is less than it
    looked.** The two routes agree to ``6.2e-15`` on ``alas-raman.in`` and did
    so while both were missing all of this, because every missing term is
    contracted either with ``dS/d(eps)``, identically zero when ``S`` is the
    identity, or with the frozen-state density response, which for a traceless
    strain at frozen plane-wave coefficients is identically zero as well. A
    zincblende crystal's only independent component is the shear ``e_14``, so
    the calibration cell could not have seen any of it. That agreement is still
    the check that the new terms cannot *break* a norm-conserving answer, and
    it is nothing more.

    **PAW is refused and is not an inherited refusal.**
    :func:`_screened_strain_term` integrates the field's induced potential
    against the frozen-state density response on the dense grid, and for an
    ultrasoft dataset that is the whole coupling, because ``becsum`` reaches the
    energy only through the augmentation charge that is on that grid. PAW adds a
    one-centre energy that is a function of ``becsum`` directly, so its cross
    term with the field's ``dbecsum`` is on no grid at all and is not in this
    route. :func:`clamped_ion_piezoelectric` has it because it differentiates
    the energy rather than an operator, which is why the default stays there.

    **The size of that term, measured 2026-10-19** (``notes/incompat/I89.md``),
    on ``alas-piezo-paw.in`` with this refusal patched out in a harness: this
    route reads ``e_14`` = 0.818464 and 0.699860 C/m^2 on the ``4 4 4`` and
    ``8 8 8`` wedges against the taped route's 0.817718 and 0.699317, so the
    one-centre cross term is 7.5e-04 and 5.4e-04 C/m^2 (0.09 and 0.08 per
    cent), where the same pair agrees to 1e-07 on ultrasoft. The refusal stays:
    the gap is the term, not round-off, and it is small rather than absent.
    """
    if calculation.is_paw:
        raise NotImplementedError(
            "method='zstar_eu' refuses a PAW dataset: the term that screens "
            "the frozen-state density response is integrated on the dense "
            "grid, which is the whole coupling for ultrasoft and not for PAW, "
            "whose one-centre energy is a function of becsum directly and "
            "whose cross term with the field's dbecsum is on no grid. "
            "Measured on alas-piezo-paw.in with this refusal patched out, the "
            "route without that term reads e_14 7.5e-04 C/m^2 above "
            "method='autodiff' at 4 4 4 and 5.4e-04 at 8 8 8 (0.08 per cent), "
            "where the two agree to 1e-07 on ultrasoft. "
            "Ultrasoft runs here and agrees with method='autodiff' to 2.6e-09 "
            "C/m^2 on alas-piezo-tiny.in at ecutwfc = 12. Use "
            "method='autodiff', which "
            "differentiates the energy and therefore carries the one-centre "
            "term too"
        )


def piezoelectric_zstar_eu_style(
    calculation, solver, density, dpsi,
    field_perturbations=None, band_weights=None, nocc=None, commutators=None,
    field_dvscf=None,
) -> np.ndarray:
    """``zstar_eu.f90``'s contraction with the strain in place of the atom.

    **Ultrasoft runs here and PAW is refused** --
    :func:`require_a_norm_conserving_transcription` is the guard and carries
    the measurement. ``zstar_eu.f90`` line 90 is ``if (okvan) call
    zstar_eu_us``, and what those three hundred further lines are worth in this
    coordinate is the two contractions below, :func:`_multiplier_strain_term`
    and :func:`_screened_strain_term`, because only one leg of this derivative
    moves ``S``. With both in, the two routes agree to **2.6e-09** C/m^2 on
    ultrasoft AlAs at ``ecutwfc = 12`` where they were 1.6 per cent apart, and
    to 1.7e-07 at the ``ecutwfc = 10`` the test cell is committed at.

    **The transcribed expression put beside the differentiated one**, in this
    project's usual arrangement. QE writes a Born charge as a bare perturbation
    against the field's self-consistent response,

        Z*_(a)ij = Z_a delta_ij - 2 sum_n w_n Re <dpsi^(E_i)_n | dV/du_(a)j psi_n>

    (:func:`~defuqumat.response.efield.born_charges_zstar_eu`), and a
    piezoelectric constant is the same object with ``d/d(eps_ab)`` where that
    has ``d/du_(a)j``::

        e_(k)ab = -(2/Omega) sum_n w_n Re <dpsi^(E_k)_n | dH/d(eps_ab) psi_n>

    with no ionic term and no ``delta_ki Omega P_j``, the frozen polarization's
    own strain derivative: leaving that out is what makes this the *proper*
    tensor, on a polar crystal as on any other (I90, the module docstring).
    The bare strain perturbation is
    :func:`~defuqumat.response.strain._bare_strains` -- the same ``jvp`` through
    :meth:`~defuqumat.scf.driver.Calculation.at_strain` P26 drives its response
    with -- so **this route needs no strain response at all**: it is three
    ``jvp`` calls of ``H|psi>`` and a contraction, and it shares with
    :func:`clamped_ion_piezoelectric` only the field response both consume.

    **The factor is 2 and not 4, and the difference is Rydberg's ``e^2``.**
    :func:`~defuqumat.response.efield._assemble` builds ``epsilon`` from the same
    field response with a 4 in front, because a *susceptibility* is a
    Coulomb-normalised quantity and carries ``e^2 = 2`` where a bare mixed
    second derivative does not -- and the piezoelectric constant is a mixed
    derivative, in units of ``e/bohr^2``, exactly as the Born charge it copies
    is in units of ``e``. Taking the 4 gives a tensor that is right in every
    symmetry and twice too large, which no symmetry check sees; what says so is
    that ``zstar_eu.f90``'s own constant, on the leg that is validated against
    ``ph.x``, is 2.
    """
    from defuqumat.response.strain import _bare_strains

    volume = calculation.system.cell.volume
    weights = solver.weights
    bare = _bare_strains(calculation, solver, density)
    tensor = np.zeros((3, 3, 3))
    for k in range(3):
        for a in range(3):
            for b in range(a, 3):
                overlap = jnp.einsum(
                    "skng,skng->skn", jnp.conj(dpsi[k]), bare[a, b]
                )
                value = -2.0 * float(
                    jnp.sum(weights * jnp.real(overlap))
                ) / volume
                tensor[k, a, b] = tensor[k, b, a] = value
    constraint = _multiplier_strain_term(
        calculation, solver, field_perturbations, band_weights, nocc
    )
    if constraint is not None:
        tensor = tensor + constraint
    # The screening of the frozen-state density response, which is what
    # ``_bare_strains``' frozen density *array* leaves out and the taped route
    # generates through its density builder. Zero for a shear on a
    # norm-conserving dataset, and it is the whole of the two routes' remaining
    # disagreement on an augmented one (:func:`_screened_strain_term`).
    screened = _screened_strain_term(calculation, solver, field_dvscf)
    if screened is not None:
        tensor = tensor + screened
    # The other half of the same ``dLambda``, which the occupied-occupied block
    # cannot carry -- ``add_for_charges.f90``. Zero for a norm-conserving
    # dataset, and in the position coordinate it is the larger of the two by an
    # order of magnitude, so a route with one and not the other is worse placed
    # than a route with neither.
    if commutators is not None and calculation.is_ultrasoft:
        volume = calculation.system.cell.volume
        for k in range(3):
            tensor[k] = tensor[k] - np.real(constraint_strain_term(
                calculation, solver, band_weights, commutators[k]
            )) / volume
    return calculation.symmetrize_cartesian_tensor(tensor)


def _screened_strain_term(calculation, solver, field_dvscf) -> np.ndarray | None:
    """``(3, 3, 3)``: the screening of the frozen-state density response.

    **This is the second thing ``zstar_eu.f90`` hands to ``zstar_eu_us.f90``
    for**, and unlike :func:`_multiplier_strain_term` it is not about the
    constraint at all -- it is about what "bare" means when the coordinate is a
    strain.

    The transcribed route contracts the field response against
    :func:`~defuqumat.response.strain._bare_strains`, which rebuilds the potential
    from the converged density **array** at the deformed cell, so what it
    differentiates is ``dH/d(eps)`` at frozen ``rho``. The derivative the tensor
    is is taken at frozen *states*, and the density is a function of the states
    **and** of the cell, so the chain rule has one more link::

        dH/d(eps)|_psi = dH/d(eps)|_rho + K . (drho/d(eps))|_psi

    with ``K = dV_Hxc/drho``. Contracted with the field response and using that
    ``K`` is symmetric, the second link is

        -(1/Omega) int dV_scf^(E_k)(r) [drho/d(eps_ab)]_psi (r) d3r

    -- no factor of two, because the ``2 Re sum_n w_n`` of the main term is
    exactly what turns ``<dpsi|K.x|psi>`` into ``int x drho^(E)``, and the
    volume cancels against the ``Omega/N`` of the quadrature, leaving a mean
    over the grid. :func:`clamped_ion_piezoelectric` needs none of this because
    it hands the density to the energy as a *builder* that carries the strain,
    so its ``jvp`` generates the link itself.

    **Why a norm-conserving cell cannot see it, and that is a statement about
    the cell rather than a tolerance.** At frozen plane-wave coefficients the
    smooth density in crystal coordinates does not move under a strain at all --
    the exponentials are indexed by integers -- so ``[drho/d(eps_ab)]_psi`` is
    ``-delta_ab rho`` exactly, the volume's own ``1/Omega`` and nothing else,
    and it **vanishes for every traceless strain**. A zincblende crystal's only
    independent component is ``e_14``, a pure shear, so on the calibration cell
    this term is zero to 1e-15 and the two routes agreed to 6.2e-15 while one of
    them was missing it. An augmented dataset is where it exists: the
    augmentation charge ``Q_ij(r)`` deforms with the cell, so a shear moves the
    density even at frozen states.

    **Measured, and it is the whole of what was left** (``alas-piezo-tiny.in``,
    ultrasoft AlAs at 8 k-points, **at the ``ecutwfc = 12, ecutrho = 96`` rung
    rather than the committed ``10 / 44``**): the two routes were
    **-0.023777619** C/m^2 apart on ``e_14`` and this term is **-0.023777621**,
    agreeing to **2.6e-09**, which is the Sternheimer solve's own threshold
    rather than round-off -- the two routes contract differently-converged
    intermediates. At the committed rung the same pair reads **-0.022727213**
    and **1.7e-07**. Every other component of the term is 1e-15 at both.

    **PAW is refused above rather than approximated here**
    (:func:`require_a_norm_conserving_transcription`). For an ultrasoft dataset
    ``becsum`` reaches the energy only through the augmented density on the
    dense grid, which ``moved`` below already carries, so the grid integral is
    the whole coupling; PAW adds a one-centre energy that is a function of
    ``becsum`` directly, and its cross term with the field's ``dbecsum`` is not
    on any grid.

    ``None`` when the field's converged induced potential was not handed over,
    which is what the norm-conserving cross-check in ``test_piezoelectric.py``
    passes and what keeps that comparison at 6.2e-15.
    """
    if field_dvscf is None:
        return None
    from defuqumat.response.strain import _frozen_density_response

    # ``ort = None``: what is wanted is the derivative at frozen *states*, and
    # the orthogonality block is a change of the states. The function returns
    # the ``moved`` half separately for exactly this reason.
    _, moved, _, _ = _frozen_density_response(
        calculation, solver, solver.weights, None
    )
    points = int(np.prod(np.asarray(moved.shape[-3:])))
    out = np.zeros((3, 3, 3))
    for k in range(3):
        for a in range(3):
            for b in range(a, 3):
                value = -float(
                    jnp.sum(field_dvscf[k] * moved[a, b])
                ) / points
                out[k, a, b] = out[k, b, a] = value
    return out


def _multiplier_strain_term(
    calculation, solver, field_perturbations, band_weights, nocc,
) -> np.ndarray | None:
    """``(3, 3, 3)``: what the multipliers' own response adds, or ``None``.

    **This is the term ``zstar_eu.f90`` delegates to ``zstar_eu_us.f90`` for**,
    and it is one contraction here rather than three hundred lines there,
    because only *one* leg of this derivative moves ``S``. The reasoning is
    :mod:`defuqumat.response.born`'s, one coordinate over: the stationary
    functional carries the orthonormality constraint with matrix multipliers as
    ``-Re Tr[Lambda (G - 1)]`` (``forces/energy.py:_constraint_energy``, entering
    the total as ``-norm``), so the mixed second derivative picks up

        (d_Lambda d_eps E) . dLambda^E = -Re sum_mn dLambda^E_mn S'_nm

    with ``S'_nm = d<psi_n|S|psi_m>/d(eps_ab)``, and since
    ``e_(k)ab = -(1/Omega) d^2E/d(eps_ab) d(E_k)`` the tensor gains
    ``+(1/Omega) Re sum_mn dLambda^E_mn S'_nm``. **There is no factor of two**:
    the ``+ c.c.`` that doubles the main term is what ``jvp`` of a real function
    of complex primals produces for the *states* tangent, while ``Lambda``
    enters ``_constraint_energy`` linearly under an explicit ``Re``.

    Both factors already existed and both are ``None``/zero for a
    norm-conserving dataset, which is why the two routes agree to 6.2e-15 there
    and why this term cannot perturb that agreement:
    :func:`~defuqumat.response.strain.overlap_derivatives` returns ``None`` when
    ``S`` does not deform, and
    :func:`~defuqumat.response.born._multiplier_response` multiplies exactly the
    object that vanishes with it. The index order is the one trap and is not a
    convention -- ``_multiplier_response``'s own docstring records that the
    weight belongs to the *column* and that transposing it costs 0.28 on
    ultrasoft silicon while costing nothing at all on a norm-conserving cell.

    ``field_perturbations`` are the three callables the last Sternheimer solve
    was driven by, rebuilt at the converged ``dV_scf``; ``None`` skips the term,
    which is what the norm-conserving cross-check in
    ``test_piezoelectric.py`` passes.

    **Measured, and it is right and not sufficient** (Triton `20339308_0`,
    ultrasoft AlAs on the whole ``4 4 4`` grid, 64 k-points). Adding it moves
    the transcribed route from ``+0.830702`` to ``+0.827448`` where
    :func:`clamped_ion_piezoelectric` reads ``+0.815802``: the right sign,
    ``21.8 per cent`` of the gap, and the disagreement falls from 1.79 to 1.41
    per cent. So this is one piece of what ``zstar_eu_us.f90`` adds and not all
    of it, and the refusal stays.

    **The target it was aimed at is not the truth, which is why a fifth was
    all it could close.** ``+0.815802`` is
    :func:`clamped_ion_piezoelectric`, and that assembly carries only the
    states tangent: ``multipliers``, ``constraint_position_term``,
    ``commutator`` and ``_full_zone`` appear nowhere in it, where
    :func:`~defuqumat.response.born.born_effective_charges` -- the function that
    actually matches ``ph.x`` on an ultrasoft cell -- carries all of them.
    :func:`born_charges_from_stress_route` says the same thing from the other
    side: in the position coordinate this tape is ``Z*`` *minus the constraint
    term an ultrasoft dataset adds*. **So on an augmented dataset both routes
    are incomplete and this term belongs in both**, and the only reference here
    that needs none of it is the Berry-phase finite difference, ``+0.692986``.

    The piece still missing from *both* is
    :func:`~defuqumat.response.born.constraint_position_term`'s, which is
    ``sum_n w_n <psi_n| dS/d(eps) | P_c r_k psi_n>`` in this coordinate:
    ``_multiplier_response`` reaches only what the occupied-occupied block
    carries, and its docstring says so, while ``add_for_charges`` is the rest
    and is **worth 0.55 on ultrasoft silicon**, the difference between +0.47
    and -0.079. ``internals["commutators"]`` is the ``P_c r|psi>`` it needs and
    the sandwich is ``constraint_position_term``'s with
    :meth:`~defuqumat.scf.driver.Calculation.at_strain` in place of
    ``at_positions``.
    """
    if field_perturbations is None or band_weights is None:
        return None
    if not isinstance(nocc, (int, np.integer)):
        raise TypeError(
            f"nocc must be the single occupied-band count, got {nocc!r}. "
            "``SternheimerSolver.nocc`` is that number; the response's "
            "``internals['nocc']`` is the per-spin tuple beside it"
        )
    from defuqumat.response.born import _multiplier_response
    from defuqumat.response.strain import overlap_derivatives

    derivatives = overlap_derivatives(calculation, solver)
    if derivatives is None:
        return None

    volume = calculation.system.cell.volume
    nbnd = derivatives[0, 0].shape[-1]
    out = np.zeros((3, 3, 3))
    for k in range(3):
        dlambda = _multiplier_response(
            solver, field_perturbations[k], band_weights, nbnd, nocc
        )
        for a in range(3):
            for b in range(a, 3):
                value = float(jnp.real(jnp.einsum(
                    "skmn,sknm->", dlambda, derivatives[a, b]
                ))) / volume
                out[k, a, b] = out[k, b, a] = value
    return out


def piezoelectric_from_strain_response(calculation, solver, bare, strain) -> np.ndarray:
    """The same tensor with the two perturbations interchanged -- ``(3, 3, 3)``.

    A mixed second derivative can be contracted either way round, and this is
    the other one: the **strain's** self-consistent response against the
    field's bare perturbation::

        e_(k)ab = -(2/Omega) sum_n w_n Re <b_k | dpsi^(ab)_n>

    where ``b_k`` is ``P_c r_k|psi>``, the array
    :func:`~defuqumat.response.efield._assemble` builds ``epsilon`` from, and
    ``dpsi^(ab)`` is P26's strain response. It costs six more Sternheimer
    solves, which :func:`piezoelectric_zstar_eu_style` does not, and it is here
    because it is the only route that puts the **strain** response on the
    screened side -- so agreement between the three is a statement about that
    response as well as about the assembly.

    The factor is 2 for :func:`piezoelectric_zstar_eu_style`'s reason.
    """
    volume = calculation.system.cell.volume
    weights = solver.weights
    tensor = np.zeros((3, 3, 3))
    for k in range(3):
        for a in range(3):
            for b in range(3):
                overlap = jnp.einsum(
                    "skng,skng->skn", jnp.conj(bare[k]), strain.dpsi[a, b]
                )
                tensor[k, a, b] = -2.0 * float(
                    jnp.sum(weights * jnp.real(overlap))
                ) / volume
    return calculation.symmetrize_cartesian_tensor(tensor)


# -- the driver --------------------------------------------------------------


#: The routes :func:`piezoelectric_tensor` will assemble the tensor with. Both
#: consume the *same* field response, so neither is a check on the other's
#: solve; what they differ in is what happens above it. See the module
#: docstring's cost table for why the default is the dear one.
PIEZOELECTRIC_METHODS = ("autodiff", "zstar_eu")


def piezoelectric_tensor(
    calculation,
    result,
    verbose: bool = False,
    allow_unconverged: bool = False,
    method: str = "autodiff",
    kmesh_warning: bool = True,
    kmesh_drift: float | None = None,
    allow_a_coarse_mesh: bool = False,
    **response_options,
) -> PiezoelectricTensor:
    """The clamped-ion piezoelectric tensor of a converged insulator.

    Args:
        calculation: the :class:`~defuqumat.scf.driver.Calculation` the run used.
            An ordinary symmetry-reduced wedge is fine and is averaged as a
            rank-3 tensor; a ``nosym`` run is accepted only on an unshifted
            grid, which is :mod:`defuqumat.response.efield`'s own rule.
        result: the converged :class:`~defuqumat.scf.driver.SCFResult`. Its
            states are re-diagonalised first
            (:func:`~defuqumat.response.electrostriction.refined_states`).
        allow_unconverged: return an answer even when the field response did
            not converge. Off by default.
        method: ``'autodiff'`` (default), the ``jvp`` of the stress that this
            module is built around, or ``'zstar_eu'``, the transcribed
            contraction of the field response against the bare strain
            perturbation. **They are the same number and not the same cost**:
            on the two-atom AlAs cell the second is 4.0 s against 6.4 and
            carries no extra memory at all, where the first holds a
            forward-over-reverse tape of every radial and reciprocal-space
            intermediate the cell derivative rebuilds. That is worth reaching
            for on a large cell or a dense mesh -- measured on the ultrasoft
            cell, the autodiff route peaks at **139.6 GiB** at 64 k-points and
            scales at 1.6 GiB a point, which puts ``6 6 6`` on a whole node.
            The default stays ``'autodiff'`` because it is the route that
            extends, and because the transcribed one is only as good as the
            transcription, which is why both run in the regression file.
        kmesh_warning: warn that the Brillouin-zone sum is the one parameter
            of this quantity no check inside it can see
            (:func:`_warn_about_the_kmesh`). On by default, and the reason it
            is a warning rather than a refusal is that which mesh is enough is
            a property of the crystal.
        kmesh_drift: the last step of a k-mesh ladder, when one was run, which
            is what
            :func:`~defuqumat.workflows.piezo_ladder.piezoelectric_kmesh_ladder`
            passes. Below :data:`KMESH_STEP` it silences the warning; above it,
            the warning quotes it instead of quoting AlAs.
        allow_a_coarse_mesh: **does nothing since 2026-10-11**, and is kept
            so that no caller breaks. It let an ultrasoft dataset run below
            :data:`ULTRASOFT_MESH` divisions, which was refused until the
            dataset's own error was measured to be the smaller one at every
            mesh; such a run now gets the k-mesh warning instead, as a
            norm-conserving one does.
        response_options: passed to the field response.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(getattr(calculation, "system", None), "piezoelectric_tensor")
    require_a_piezoelectric_tensor(
        calculation, kmesh_drift, allow_a_coarse_mesh=allow_a_coarse_mesh
    )
    if kmesh_warning:
        _warn_about_the_kmesh(calculation, kmesh_drift)
    if method not in PIEZOELECTRIC_METHODS:
        raise ValueError(
            f"unknown piezoelectric method {method!r}; expected one of "
            f"{', '.join(PIEZOELECTRIC_METHODS)}"
        )
    if method == "zstar_eu":
        require_a_norm_conserving_transcription(calculation)

    # **The route is decided before the states are touched**, by the field
    # response's own rule: where it walks the k axis a chunk at a time, the
    # differentiated route walks it too (:meth:`~defuqumat.response.chunked.
    # StreamedField.piezoelectric`) and the re-diagonalisation writes into a host
    # store rather than stacking the set onto the device. The transcribed route
    # reads the field's stores whole and keeps the whole-k route.
    from defuqumat.response.efield import _streams

    streamed = method == "autodiff" and _streams(
        calculation, result.wavefunctions, False, what="the piezoelectric tensor")
    eigenvalues, psi = refined_states(calculation, result, stream=streamed)
    e, field = _piezoelectric_from_states(
        calculation, psi, eigenvalues, jnp.asarray(result.density), result.becsum,
        method=method, verbose=verbose, allow_unconverged=allow_unconverged,
        **response_options,
    )
    nk, grid = _kmesh_of(calculation)
    return PiezoelectricTensor(
        e=e,
        voigt=to_voigt(e) * E_BOHR2_TO_C_M2,
        dielectric=field,
        converged=bool(field.converged),
        nk=nk,
        grid=grid,
        kmesh_drift=kmesh_drift,
    )


def _piezoelectric_from_states(calculation, psi, eigenvalues, density, becsum,
                               method="autodiff", verbose=False,
                               allow_unconverged=False, **response_options):
    """``(e, field)`` from re-diagonalised states: the field response and the assembly.

    The states decide the route: a host store walks the k axis a chunk at a time
    (the differentiated route only), a device array takes the whole-k route. So
    the same states handed in both ways are the identity
    ``tests/regression/test_streamed_piezo.py`` holds the walk to.
    """
    field = dielectric_tensor(
        calculation, psi, eigenvalues, density, becsum,
        born_charges=False, keep_internals=True, verbose=verbose,
        streamed_internals=(method == "autodiff"),
        **response_options,
    )
    if not allow_unconverged:
        require_converged_responses(field, None)

    internals = field.internals
    if "field" in internals:
        # The walked route: the field's stores are in host memory and every
        # pass is one chunk's. Its column is the whole route's below, term for
        # term, before the ``-1/Omega`` and the rank-3 average.
        columns = internals["field"].piezoelectric(
            internals["dvscf"], internals["onecentre"], psi, eigenvalues,
            internals["weights"], density, becsum,
        )
        volume = calculation.system.cell.volume
        return calculation.symmetrize_cartesian_tensor(
            _symmetric_in_the_strain(calculation, -columns / volume)), field
    # The three callables the last Sternheimer solve was driven by, rebuilt at
    # the converged ``dV_scf`` exactly as
    # :func:`~defuqumat.response.efield.dielectric_tensor` rebuilds them for the
    # Born charges. They are what the multipliers' own response is a matrix
    # element of, so nothing new is solved -- only contracted differently. Both
    # routes need them on an augmented dataset and neither uses them otherwise.
    from defuqumat.response.efield import _bare_plus_induced as _perturbation_of

    _onecentre = internals["onecentre"]
    _perturbations = [
        _perturbation_of(
            internals["solver"], internals["bare"][axis],
            internals["dvscf"][axis],
            None if _onecentre is None else _onecentre[axis], True,
        )
        for axis in range(3)
    ]
    if method == "zstar_eu":
        # The three callables the last Sternheimer solve was driven by, rebuilt
        # at the converged ``dV_scf`` exactly as
        # :func:`~defuqumat.response.efield.dielectric_tensor` rebuilds them for
        # the Born charges. They are what the multipliers' own response is a
        # matrix element of, so nothing new is solved -- only contracted
        # differently (:func:`_multiplier_strain_term`).
        from defuqumat.response.efield import _bare_plus_induced

        onecentre = internals["onecentre"]
        perturbations = [
            _bare_plus_induced(
                internals["solver"], internals["bare"][axis],
                internals["dvscf"][axis],
                None if onecentre is None else onecentre[axis], True,
            )
            for axis in range(3)
        ]
        e = piezoelectric_zstar_eu_style(
            calculation, internals["solver"], density, internals["dpsi"],
            commutators=internals["commutators"],
            field_perturbations=perturbations,
            band_weights=jnp.asarray(internals["weights"]),
            # ``solver.nocc`` and *not* ``internals["nocc"]``: the latter is the
            # per-spin tuple ``(4,)`` and the former the one number across the
            # channels, which is what slices an array.
            # :func:`clamped_ion_piezoelectric` is handed the same thing one
            # line further down, and getting it wrong here could not be caught
            # on a norm-conserving cell, where
            # :func:`_multiplier_strain_term` returns before it is used.
            nocc=internals["solver"].nocc,
            # The converged induced potential of the field response, which is
            # the ``K . drho^(E)`` half of :func:`_screened_strain_term` and is
            # already built -- nothing further is solved for it either.
            field_dvscf=internals["dvscf"],
        )
    else:
        e = clamped_ion_piezoelectric(
            calculation, psi, eigenvalues, jnp.asarray(internals["weights"]),
            density, becsum, internals["dpsi"], internals["solver"].nocc,
            solver=internals["solver"], field_perturbations=_perturbations,
            commutators=internals["commutators"],
        )
    return e, field
