"""Elastic constants: the second derivative of the energy with respect to strain.

``PLAN.md`` P26. ``C_ijkl = (1/Omega) d^2E/dx_ij dx_kl``, and it is
:mod:`defuqumat.response.phonon`'s construction with the *cell* in place of the
atoms -- the same sentence one coordinate over:

    the **stress** is ``jax.grad`` of the frozen-state energy with respect to a
    strain (P11); the **elastic constants** are that gradient differentiated
    once more, along a tangent that carries the strain, the states and the
    density together.

    C[:, :, k, l] = (1/Omega) jvp( grad_x E )( x, psi, rho ; T_kl, dpsi_kl, drho_kl )

so nothing is derived: the ``T_kl`` half is the frozen second derivative -- QE
has no counterpart at all, ``pw.x`` computing no elastic constants -- and the
``dpsi``/``drho`` half is the electronic relaxation, which comes from
:mod:`defuqumat.response.strain`. The two are components of one tangent vector,
exactly as ``dynmat0`` and ``drhodv`` are for a phonon.

**These are the clamped-ion constants**, and the distinction is not small for
``C_44``. A strain of a crystal with more than one atom in the cell relaxes the
internal coordinates as well, and the correction is
``C^relaxed = C - Lambda^T Phi^-1 Lambda`` with ``Phi`` the ``Gamma``-point force
constants (P25 has them) and ``Lambda_ij,ak = d^2E/dx_ij du_ak`` the internal-strain
tensor -- one more mixed ``jvp`` of the same two families, and not written here.
For diamond silicon ``C_11`` and ``C_12`` are unaffected by symmetry (no
displacement is compatible with a tetragonal strain) and ``C_44`` is: the
relaxation is what takes the clamped-ion value down to the measured one, so
``C_44`` here is expected to sit *above* experiment's 79.6 GPa and is not a
disagreement. ``C_11`` and ``C_12`` are the ones to compare.

**The Pulay error is the stress's**, one order up: the plane-wave sphere is
frozen while differentiating (:meth:`~defuqumat.scf.driver.Calculation.at_strain`),
so what is missing is the jump at the strains where a plane wave crosses the
cutoff. That makes the *comparison* to run a finite difference that freezes the
sphere too -- which is what
:meth:`~defuqumat.scf.driver.Calculation.at_strain` does, so re-running the SCF on
a strained calculation gives a reference on the same footing. Measured that way,
``C_11`` on two-atom silicon at ``ecutwfc = 12`` is **209.38 GPa** from one
``jvp`` and **209.38** from a five-point second difference of the energy, against
a measured 166 -- and the cutoff dependence of the difference is flat, so the
residual is the functional and the pseudopotential rather than the basis.

**An ultrasoft or PAW dataset adds two components to the tangent** (I87), both
zero when ``S`` is the identity: the occupied block of the first-order state,
:attr:`~defuqumat.response.strain.StrainResponse.ort`, and the orthonormality
multipliers' own tangent ``dLambda``
(:func:`~defuqumat.response.strain.multiplier_response`), carried through the
constraint written with the matrix ``Lambda_mn``. Against the same five-point
difference, on two-atom ultrasoft and PAW silicon at ``ecutwfc = 12``, ``C_1111``
is 22 per cent off with neither, 10 per cent with ``ort`` alone, and within
1e-7 with both, where the norm-conserving control reads 1.1e-7.

**A smeared metal** (``notes/incompat/I88.md``) differs from an insulator in
one weight: its ``dpsi`` carries the occupation already, so the states' tangent
is contracted at ``wk`` while the coordinate keeps ``wg``. The phonon splits its
``jvp`` for this; here the functional builds its own density, so the split is
written on the density matrix instead, as two copies of the band block
(:func:`_split_weights`). Norm-conserving only, on the whole-k route, on a
closed grid.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from defuqumat.forces.energy import FrozenState, energy_at

from defuqumat.response.strain import StrainResponse, strain_tangent
from defuqumat.units import RY_TO_KBAR
from defuqumat.eager import compiled_function, sized_function

__all__ = ["ElasticConstants", "elastic_constants",
           "require_a_measured_elastic_regime", "VOIGT", "SHARED_PRIMAL_BYTES"]

#: The six independent components of a symmetric strain, in Voigt order.
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: The most XLA scratch the six columns may hold at once, in bytes, for them to
#: share their primal (``OPEN.md`` Part III H7; 1 GiB, the user's decision of
#: 2026-10-10). The six columns are one ``jvp`` of the stress each at the same
#: point, and evaluated as one ``vmap`` over the six tangents the forward-over-
#: reverse primal is computed once instead of six times: against the
#: one-trace loop, 3.7x on ``rbn-electrostriction``, 3.4x on
#: ``si-epsilon-unshifted-nosym`` and 1.6x on ``si-electrostriction``
#: (2026-10-09, D22, second calls), with the tensor moved by 1.6e-11 on 26.2.
#: The price is the temporaries, 3.5x one column's on rBN (1.61 GB against
#: 0.46, so rBN itself is above the default and runs the loop; the silicon
#: cell's 204 MB is below it), and the shared form is taken only when the compiled program's own
#: ``memory_analysis().temp_size_in_bytes``, read before it runs, is at most
#: this; above it the columns run one at a time through one trace, the form
#: this file had before. ``DEFUQUMAT_ELASTIC_SHARED_BYTES`` moves it, and 0
#: turns the shared form off without compiling it.
SHARED_PRIMAL_BYTES = int(os.environ.get("DEFUQUMAT_ELASTIC_SHARED_BYTES", str(1 << 30)))

#: Ry/bohr^3 to GPa. ``RY_TO_KBAR`` is what the stress is printed in.
RY_TO_GPA = RY_TO_KBAR / 10.0


@dataclass
class ElasticConstants:
    """``C_ijkl`` and the compliance that inverts it.

    **Clamped-ion**, which for ``C_11`` and ``C_12`` in the diamond structure is
    the whole answer by symmetry and for ``C_44`` is not: the internal relaxation
    that is missing is what brings ``C_44`` down toward the measured value, so it
    is expected high here. ``M`` and ``Q`` in
    :class:`~defuqumat.response.electrostriction.Electrostriction` are built from
    the compliance and inherit that; ``m``, ``q`` and the elasto-optic tensor do
    not.
    """

    #: ``(3, 3, 3, 3)`` in **Ry/bohr^3**, clamped-ion.
    tensor: np.ndarray
    #: ``(6, 6)`` in **GPa**. ``C_IJ = C_ijkl`` with no factors of two: Voigt's
    #: doubling lives in the engineering strain, so ``sigma_I = C_IJ e_J`` holds
    #: with ``e_4 = 2 x_23`` and ``C_44 = C_2323``.
    voigt: np.ndarray

    @property
    def compliance(self) -> np.ndarray:
        """``S = C^-1`` as ``(6, 6)`` in 1/GPa, the inverse in Voigt form."""
        return np.linalg.inv(self.voigt)

    @property
    def bulk_modulus(self) -> float:
        """``B = (C_11 + 2 C_12)/3`` for a cubic crystal, in GPa.

        Written as ``1/(S_11 + 2 S_12 + ...)`` so that it is the *hydrostatic*
        modulus of whatever symmetry the crystal has: ``B = 1 / sum_IJ S_IJ``
        over the ``3x3`` block, which reduces to the cubic expression.
        """
        return float(1.0 / self.compliance[:3, :3].sum())


def elastic_constants(
    calculation, wavefunctions, eigenvalues, density, response: StrainResponse,
    allow_unconverged: bool = False,
    shared_primal_bytes: int | None = None,
    ground_state_conv_thr: float | None = None,
) -> ElasticConstants:
    """``C_ijkl`` from one ``jvp`` of the stress per independent strain.

    Args:
        calculation: the converged run's calculation.
        wavefunctions: ``(nspin, nk, nbnd, npwx)`` -- **all** bands, since the
            energy functional sums over all of them.
        eigenvalues: ``(nspin, nk, nbnd)`` or the squeezed shape.
        density: the converged density, required at ``nspin = 2``, where the
            refusal of an antiferromagnet reads its two channels.
        response: the strain response, whose ``dpsi`` and ``drho`` are the
            tangent's other two components.
        shared_primal_bytes: the gate of :data:`SHARED_PRIMAL_BYTES` for this
            call, in bytes of XLA scratch; ``None`` takes the module's, and 0
            evaluates the six columns one at a time without compiling the
            shared form. The two forms agree to round-off (1.6e-11 on 26.2 on
            rBN), not to the bit.
        ground_state_conv_thr: the ``conv_thr`` the SCF that produced
            ``density`` stopped at, :attr:`~defuqumat.scf.driver.SCFResult.
            conv_thr`. At ``nspin = 2`` it sets how far the two spin channels
            may differ before the state is read as a magnet
            (:func:`magnetization_tolerance`); ``None`` keeps the floor
            :data:`MAGNETIZATION_TOLERANCE` alone, which refuses a nonmagnetic
            insulator started with a moment. Named apart from the shared
            ``conv_thr`` on purpose: it is the stop of the state handed in, not
            a threshold to run at, and :meth:`~defuqumat.calculator.Calculator.
            get_elastic_constants` passes the cached state's own.

    **The density is rebuilt inside, and this is where a strain parts company
    with a displacement.** :func:`~defuqumat.response.phonon._force_constants`
    hands the density in as an independent argument, because the functional
    symmetrises its own as a *scalar* -- right for a ground state, wrong for a
    response. Doing the same here is **wrong by a factor of three**, and the
    reason is that ``jax.grad`` of the functional at a *fixed density array* is
    not the stress. The stress is the total derivative, and

        dE/dx = d_x E|_rho + (dE/d rho) . (d rho/dx)|_psi

    where the second term vanishes for a displacement -- moving an atom does not
    change ``sum_n w |psi_n(r)|^2`` at frozen coefficients -- and does not vanish
    for a strain, because the density carries a ``1/Omega``
    (:mod:`defuqumat.response.strain`). Letting the functional build its own
    density puts that term back through the chain rule, and then the tangent is
    ``(strain, dpsi)`` with no density component at all. Measured: 671 GPa the
    wrong way against 209 the right way, on silicon whose ``C_11`` is 166.

    **The price is that a symmetry-reduced k-set is refused**, since the
    functional's scalar symmetrisation would then be in the chain rule. That is
    the condition :mod:`defuqumat.response.electrostriction` imposes anyway.
    """
    from defuqumat.system.symmetry import require_no_spin_flip
    require_no_spin_flip(getattr(calculation, "system", None), "elastic_constants")
    if not allow_unconverged and response is not None and not response.converged:
        # The same refusal :func:`defuqumat.response.electrostriction.
        # require_converged_responses` makes, stated here as well because this
        # function is a public entry point of its own. What it caught: a
        # diverged strain response gives a ``C_ijkl`` that is not symmetric
        # under ``C_ijkl = C_klij``, which no amount of reading the numbers
        # reveals -- 49817 GPa against -243233 for the same index pair.
        last = response.history[-1] if response.history else float("nan")
        raise ValueError(
            f"the strain response did not converge (|ddv_scf|^2 = {last:.3e} "
            f"after {len(response.history)} iterations, against the requested "
            "tr2); the elastic constants built on it would not even be "
            "symmetric under C_ijkl = C_klij. If this run set "
            "mixing_mode='linear', try the default Anderson mixer "
            "(defuqumat.response.mixing); otherwise raise max_iterations or "
            "lower alpha_mix"
        )
    # The refusal this function documented and did not make, now measured on
    # the quantity it is about rather than inherited from a different
    # derivative. :meth:`defuqumat.calculator.Calculator.get_elastic_constants`
    # calls this function directly, so the check has to be here and not only in
    # :mod:`~defuqumat.response.electrostriction`.
    _require_a_measured_spin_state(calculation, density, ground_state_conv_thr)
    from defuqumat.response.efield import _streams

    streamed = _streams(calculation, wavefunctions, False,
                        what="the elastic constants",
                        whole_k=_walk_lacks(calculation))
    require_a_measured_elastic_regime(calculation, streamed=streamed,
                                      response=response)
    eigenvalues = jnp.asarray(eigenvalues)
    if eigenvalues.ndim == 2:
        eigenvalues = eigenvalues[None]
    _require_a_closed_grid(calculation)
    weights, _ = calculation.occupations(eigenvalues)
    # **Walked where the strain response walked**: the field response's rule
    # (:func:`~defuqumat.response.efield._streams`), so the states and the
    # first-order states stay in host memory and each column is the chunked
    # stress differentiated once more
    # (:func:`~defuqumat.forces.chunked.chunked_gradient_tangent`). The same
    # functional as the single pass below, the k axis off the tape.
    if streamed:
        if calculation.system.occupations != "fixed":
            raise NotImplementedError(
                "the elastic constants of a metal walked a k-chunk at a time are "
                "not implemented: the wg/wk split of the whole-k route (two "
                "copies of the band block, notes/incompat/I88.md) is not in "
                "forces/chunked.py's chunked_gradient_tangent. Run with "
                "memory_mode='speed' or a k_batch that holds the whole mesh")
        # The walked stress (:func:`~defuqumat.forces.chunked.
        # chunked_gradient_tangent`) on a spinor and at ``nspin = 2`` matches the
        # whole-k route to 4.6e-14 and 6.8e-14 relative on silicon (D22,
        # ``notes/incompat/I11.md``), so it is not refused.
        return _walked_elastic_constants(calculation, wavefunctions, eigenvalues,
                                         np.asarray(weights), response)
    psi = jnp.asarray(wavefunctions)
    weights = jnp.asarray(weights)
    # ``.shape`` off the device array, not ``np.asarray(...).shape``: the entry
    # is the solver's ``(nspin, nk, nocc, npwx)`` block, so materialising it to
    # read one integer pulls a wavefunction-sized array to the host -- 1.02 GB
    # of complex128 on a 16 k-point slab at ``nbnd_occ = 100`` and
    # ``npwx = 40000`` -- and JAX caches that host copy on the array for its
    # lifetime, which here is the calculator's cached strain response. On this
    # CPU backend it aliases the device buffer and costs nothing, which is why
    # the committed cells never showed it; on the GPU this code is meant to run
    # on unchanged, it is a transfer and a retained copy.
    nocc = response.dpsi[0, 0].shape[2]
    zero = jnp.zeros((3, 3))
    # **An ultrasoft or PAW dataset adds two tangents, and both are zero at
    # ``S = 1``** (I87). The occupied block of the first-order state,
    # ``response.ort``, which the constraint fixes and the Sternheimer solve
    # does not produce; and the multipliers' own tangent ``dLambda``, which
    # needs the constraint written with the matrix ``Lambda_mn`` rather than
    # the frozen diagonal ``w_n eps_n`` -- the pair ``(dpsi + ort, dLambda)``
    # transforms together under a rotation of the occupied manifold, so the
    # gauge ``ort`` picks cancels between them. P39's dynamical matrix one
    # coordinate over. A norm-conserving dataset keeps the two-argument form,
    # bit for bit.
    augmented = calculation.is_ultrasoft
    # **A smeared metal splits the band block** (I88, :func:`_split_weights`),
    # so that the states' tangent is contracted at ``wk`` and the coordinate
    # keeps ``wg``. The strain response refuses an augmented metal, so the
    # two branches never meet.
    metallic = calculation.system.occupations != "fixed"
    tangent_block = None
    if metallic:
        psi, weights, eigenvalues, tangent_block = _split_weights(
            calculation, psi, weights, eigenvalues)

    def energy(strain, states, lambdas=None):
        # ``spinors`` asked for exactly when the run is one: the strain
        # response under this tangent is spinor-aware, which is the condition
        # :func:`~defuqumat.forces.energy.reject_spinors` sets for asking.
        return energy_at(
            calculation.at_strain(strain),
            FrozenState(
                wavefunctions=states, weights=weights, eigenvalues=eigenvalues
            ),
            multipliers=lambdas,
            spinors=bool(calculation.noncolin),
        )

    gradient = jax.grad(energy, argnums=0)
    volume = calculation.system.cell.volume

    # **One trace for the six columns** (``OPEN.md`` Part III H7). Every column
    # is the same program at the same primal with a different tangent, and
    # :func:`~defuqumat.eager.compiled_jvp` traced the whole forward-over-reverse
    # derivative again at each call to find the program it had kept: on
    # ``si-electrostriction.in`` that was 0.84 s for the six against 0.29 s
    # traced once, with the tensor identical to the bit and nothing new held.
    # **Sharing the primal as well, one ``vmap`` over the six tangents, is
    # tried first** and taken when its temporaries are within
    # :data:`SHARED_PRIMAL_BYTES` (:func:`_shared_primal_columns`); it moves
    # the last bits and holds more, and the one-trace loop below is what runs
    # above the gate.
    def column_of(primals, tangents):
        return jax.jvp(gradient, primals, tangents)

    def tangent_states(k, l):
        # ``dpsi`` carries the occupied bands only, which is all the Sternheimer
        # equation solves for; the empty ones have zero weight in every term of
        # the functional, so padding with zeros is exact rather than an
        # approximation. P25's rule, verbatim.
        block = jnp.asarray(response.dpsi[k, l])
        if augmented:
            block = block + jnp.asarray(response.ort[k, l])
        if tangent_block is not None:
            return tangent_block(block)
        return jnp.zeros_like(psi).at[:, :, :nocc].set(block)

    if augmented:
        from defuqumat.response.born import _ground_state_multipliers

        ground = _ground_state_multipliers(weights, eigenvalues, psi.dtype)

        def tangent_multipliers(k, l):
            # The occupied block, padded to this call's ``nbnd`` as ``dpsi`` is.
            return jnp.zeros(ground.shape, psi.dtype).at[
                :, :, :nocc, :nocc].set(jnp.asarray(response.multipliers[k, l]))

        def tangent_of(k, l):
            return (strain_tangent(k, l), tangent_states(k, l),
                    tangent_multipliers(k, l))

        primals = (zero, psi, ground)
    else:
        def tangent_of(k, l):
            return (strain_tangent(k, l), tangent_states(k, l))

        primals = (zero, psi)

    columns = _shared_primal_columns(
        gradient, primals, tangent_of,
        SHARED_PRIMAL_BYTES if shared_primal_bytes is None else shared_primal_bytes)
    if columns is None:
        run = compiled_function(column_of, primals, tangent_of(*VOIGT[0]))
        columns = [run(primals, tangent_of(k, l))[1] for (k, l) in VOIGT]
    tensor = np.zeros((3, 3, 3, 3))
    for (k, l), column in zip(VOIGT, columns):
        column = np.asarray(column) / volume
        # The gradient's own two indices are the *full-matrix* ones; the tensor
        # convention wants them symmetrised as the ``(k, l)`` pair already is.
        column = 0.5 * (column + column.T)
        tensor[:, :, k, l] = tensor[:, :, l, k] = column

    return _from_tensor(tensor)


def _split_weights(calculation, psi, weights, eigenvalues):
    """The band block doubled, so that the states' tangent is taken at ``wk``.

    **A metal's ``dpsi`` already carries its occupation** -- ``orthogonalize``'s
    smearing branch scales the right-hand side by ``wg1 = f``, ``ef_shift_wfc``
    adds the Fermi level's motion, and ``incdrhoscf`` accumulates the result
    with ``wk`` -- so contracting it against a ``wg``-weighted functional counts
    ``f`` twice. The phonon splits its ``jvp`` in two for this
    (:func:`~defuqumat.response.phonon._state_weights`), which works there
    because the density is an independent argument. Here it is not: the
    functional builds its density from ``(strain, states)`` so that its
    gradient is the stress, so a states-only ``jvp`` at ``wk`` would evaluate
    the Hartree and exchange-correlation terms at a *primal* density built at
    ``wk``, which is not the ground state's.

    The functional is linear in the band projectors ``w_n |psi_n><psi_n|`` --
    kinetic, nonlocal, the density and the diagonal constraint all are -- so the
    split is written on the density matrix instead::

        P(s) = sum_n (wg_n - wk_n) |psi_n><psi_n| + sum_n wk_n |s_n><s_n|

    two copies of the band block, the first frozen at the ground state and the
    second the variable. At ``s = psi`` this is the ground state's ``P`` at
    every strain, so the strain gradient is the stress and the strain tangent
    is the frozen second derivative at ``wg``; the tangent ``ds = dpsi`` gives
    ``dP = sum wk (|dpsi><psi| + h.c.)``, de Gironcoli's density-matrix
    response, which reaches the band energies, the density and the density's
    own ``1/Omega`` together. For an insulator the first copy has weight zero
    on every occupied band and the form reduces to the single block exactly.

    Returns ``(psi2, weights2, eigenvalues2, tangent_block)``, with
    ``tangent_block(dpsi)`` placing a first-order state in the second copy.
    """
    nbnd = psi.shape[2]
    wk = jnp.broadcast_to(
        jnp.asarray(calculation.system.kpoints.weights, dtype=weights.dtype)[None, :, None],
        weights.shape)
    doubled = jnp.concatenate([psi, psi], axis=2)
    split = jnp.concatenate([weights - wk, wk], axis=2)
    energies = jnp.concatenate([eigenvalues, eigenvalues], axis=2)

    def tangent_block(dpsi):
        dpsi = jnp.asarray(dpsi)
        return jnp.zeros_like(doubled).at[:, :, nbnd:nbnd + dpsi.shape[2]].set(dpsi)

    return doubled, split, energies, tangent_block


def _shared_primal_columns(gradient, primals, tangent_of, budget):
    """The six columns from one ``vmap`` of the ``jvp``, or ``None`` above ``budget``.

    The program is compiled first with the six stacked first-order states as a
    shape only (:func:`~defuqumat.eager.sized_function`), so a refusal builds
    nothing of their size and runs nothing; the compile is paid either way,
    once per shape in a process and once per machine with the kernel cache on.
    What is compared with ``budget`` is the compiler's own temp size of the
    whole program, which on rBN was 1609.6 MB against one column's 459.3 MB,
    and on ``si-electrostriction`` 58.9 against 49.6.
    """
    if budget <= 0:
        return None
    strains = jnp.stack([strain_tangent(k, l) for (k, l) in VOIGT])
    # The state tangent (and, for an augmented dataset, the multipliers') as a
    # shape only, so a refusal builds nothing of their size.
    stacked = tuple(jax.ShapeDtypeStruct((len(VOIGT),) + p.shape, p.dtype)
                    for p in primals[1:])

    def columns_of(primals, strains, rest):
        return jax.vmap(
            lambda s, r: jax.jvp(gradient, primals, (s,) + tuple(r))[1]
        )(strains, rest)

    sized = sized_function(columns_of, primals, strains, stacked)
    if sized is None or sized[1] > budget:
        return None
    run, _ = sized
    tangents = [tangent_of(k, l)[1:] for (k, l) in VOIGT]
    rest = tuple(jnp.stack([t[i] for t in tangents]) for i in range(len(primals) - 1))
    return list(run(primals, strains, rest))


def _from_tensor(tensor) -> ElasticConstants:
    voigt = np.array([
        [tensor[i][j][k][l] for (k, l) in VOIGT] for (i, j) in VOIGT
    ]) * RY_TO_GPA
    return ElasticConstants(tensor=tensor, voigt=voigt)


def _walked_elastic_constants(calculation, wavefunctions, eigenvalues, weights,
                              response) -> ElasticConstants:
    """:func:`elastic_constants` with the k axis walked a chunk at a time.

    Each column is :func:`~defuqumat.forces.chunked.chunked_gradient_tangent` of
    the stress along ``(T_kl, dpsi_kl)``: the frozen energy split as the chunked
    stress splits it, with its diagonal constraint, which is the functional
    :func:`~defuqumat.forces.energy.energy_at` differentiates in the single pass.
    ``response.dpsi`` may be a host store (a walked strain response) or a device
    array; each chunk takes its rows.
    """
    from defuqumat.forces.chunked import chunked_gradient_tangent

    state = FrozenState(wavefunctions=wavefunctions, weights=weights,
                        eigenvalues=np.asarray(eigenvalues))
    zero = jnp.zeros((3, 3))
    volume = calculation.system.cell.volume
    tensor = np.zeros((3, 3, 3, 3))
    for (k, l) in VOIGT:
        column = np.asarray(chunked_gradient_tangent(
            calculation, state, "strain", zero, strain_tangent(k, l),
            response.dpsi[k, l])) / volume
        column = 0.5 * (column + column.T)
        tensor[:, :, k, l] = tensor[:, :, l, k] = column
    return _from_tensor(tensor)


def _walk_lacks(calculation) -> str | None:
    """The term the walked ``C_ijkl`` does not carry here, or ``None``.

    Named to :func:`~defuqumat.response.efield._streams`, which then takes the
    whole-k route, the one these regimes were measured on.
    """
    if calculation.is_ultrasoft:
        return ("the occupied block and the multipliers' tangent of an "
                "ultrasoft or PAW dataset (StrainResponse.ort, .multipliers)")
    if calculation.system.occupations != "fixed":
        return "the metal's two copies of the band block (wg/wk)"
    return None


def strain_route(calculation, wavefunctions) -> dict:
    """The option :func:`~defuqumat.response.strain.strain_response` needs to feed ``C_ijkl``.

    ``{"walk": False}`` where the elastic constants take the whole-k route but
    the strain response alone would walk (an ultrasoft or PAW insulator: the
    walked strain response writes ``ort`` and not ``multipliers``), and ``{}``
    otherwise, so that the cached response of every other run is reused.
    """
    from defuqumat.response.efield import _streams

    if (calculation.is_ultrasoft
            and _streams(calculation, wavefunctions, False)):
        return {"walk": False}
    return {}


def require_a_measured_elastic_regime(calculation, streamed: bool = False,
                                      response=None) -> None:
    """Ultrasoft and PAW: ``C_ijkl`` runs on the whole-k route, and is refused walked.

    ``PLAN.md`` P100 measured the elastic constants of an augmented dataset
    22 per cent from a five-point second difference of the self-consistent
    total energy on ``C_1111`` and 2.9 per cent on ``C_1212``, the same on
    ultrasoft and PAW, beside a norm-conserving control of 6.2e-08, and named
    two missing terms. Both are in now (I87): the occupied block of the
    first-order state, :attr:`~defuqumat.response.strain.StrainResponse.ort`,
    and the multipliers' own tangent,
    :attr:`~defuqumat.response.strain.StrainResponse.multipliers`, carried
    through the matrix constraint
    (:func:`defuqumat.forces.energy._constraint_energy`). Both are identically
    zero for a norm-conserving dataset: ``ort`` because ``S`` does not deform,
    and ``dLambda`` because it multiplies ``<psi|dS/d(eps)|psi>``.
    ``notes/incompat/I87.md`` has the numbers.

    **What still refuses is the walked route**
    (:func:`_walked_elastic_constants`, chosen by
    :func:`~defuqumat.response.efield._streams`): its chunked tangent carries
    the diagonal constraint and the state tangent ``dpsi`` alone, and the
    walked strain response writes ``ort`` but not ``dLambda``. ``response``,
    when handed in, must carry both, which a strain response from the whole-k
    route does.
    """
    if not calculation.is_ultrasoft:
        return
    if streamed:
        raise NotImplementedError(
            "the elastic constants of an ultrasoft or PAW dataset are not "
            "implemented on the walked route (k chunks streamed through host "
            "memory): its chunked tangent carries the diagonal orthonormality "
            "constraint and dpsi alone, without the occupied block "
            "(StrainResponse.ort) and the multipliers' own tangent "
            "(StrainResponse.multipliers) that an augmented dataset needs. "
            "Without them C_1111 is 22 per cent from a five-point second "
            "difference of the energy (PLAN.md P100). Run with every k-point "
            "in flight (k_batch=None, or memory_mode='speed'); the strain "
            "response, the elasto-optic tensor and d(chi)/d(strain) run "
            "walked, and electrostriction() takes elastic=False to get those"
        )
    if response is not None and (getattr(response, "ort", None) is None
                                 or getattr(response, "multipliers", None) is None):
        raise NotImplementedError(
            "the elastic constants of an ultrasoft or PAW dataset need the "
            "strain response's occupied block (StrainResponse.ort) and the "
            "multipliers' own tangent (StrainResponse.multipliers), and this "
            "response carries "
            + ("neither" if getattr(response, "ort", None) is None
               and getattr(response, "multipliers", None) is None else
               "only one of them")
            + ": without them C_1111 is 22 per cent from a five-point second "
            "difference of the energy (PLAN.md P100). A strain response from "
            "the whole-k route carries both"
        )


def _require_a_measured_spin_state(calculation, density=None, conv_thr=None) -> None:
    """``nspin = 2`` with a magnetization, or a metal with a spin axis: refused.

    **A metal** is measured at ``nspin = 1`` only (``notes/incompat/I88.md``),
    and the strain response refuses one at ``nspin = 2`` or as a spinor
    (:func:`~defuqumat.response.strain._require_a_measured_metal_regime`). The
    refusal is repeated here because :meth:`~defuqumat.calculator.Calculator.
    get_elastic_constants` reaches this function directly, and the ``wg``/``wk``
    split (:func:`_split_weights`) has not been run with a spin axis.

    **A magnet** reaches this function with fixed occupations and a nonzero
    ``tot_magnetization``, or, as an antiferromagnet, with a zero one and a
    magnetization density, which is read off ``density``
    (:func:`_require_no_magnetization_density`, against
    :func:`magnetization_tolerance` of ``conv_thr``, the SCF's own stop). At
    ``nspin = 2`` the density is required. A cell with no magnetization at ``nspin = 2`` gives
    the ``nspin = 1`` ``C_ijkl`` to 1.8e-13 (``notes/incompat/I10.md``), and
    that identity cannot see a term proportional to the magnetization. The
    response density of a magnet is checked (triplet O2 against a central
    difference), but O2 is ultrasoft, and no magnetic insulator's ``C_ijkl``
    has been put against a finite difference of the ``nspin = 2`` stress,
    which is ``pw.x``-validated. That is the missing check.
    """
    if (calculation.nspin == 2 or calculation.noncolin) and (
            calculation.system.occupations != "fixed"):
        raise NotImplementedError(
            "the elastic constants of a metal are measured at nspin = 1 only "
            "(notes/incompat/I88.md): the wg/wk split of the band block has not "
            "been run with a second spin channel or a two-component state, so a "
            "smeared run with "
            + ("nspin = 2" if calculation.nspin == 2 else "noncolin")
            + " is refused rather than run"
        )
    moment = getattr(calculation.system, "tot_magnetization", None)
    if calculation.nspin == 2 and moment is not None and float(moment) != 0.0:
        raise NotImplementedError(
            f"the elastic constants of a magnet (nspin = 2, tot_magnetization = "
            f"{float(moment):g}) are not measured: a cell with no magnetization at "
            "nspin = 2 reproduces nspin = 1 to 1.8e-13, which cannot see a term in "
            "the magnetization, and no magnetic insulator's C_ijkl has been "
            "checked against a finite difference of the stress. The strain "
            "response of a magnet is checked and runs"
        )
    _require_no_magnetization_density(calculation, density, conv_thr)


def _require_no_magnetization_density(calculation, density, conv_thr=None) -> None:
    """At ``nspin = 2``, refuse a density whose two channels differ beyond the SCF's noise.

    An antiferromagnet has ``tot_magnetization = 0`` and a magnetization density
    all the same, and the identity of two equal channels cannot see a term in it
    either, so the converged density is read, host-side (nothing here is
    differentiated), against :func:`magnetization_tolerance` of the SCF's own
    ``conv_thr``. **The density is required at** ``nspin = 2``: without it, or
    without its two channels, an antiferromagnet would pass unread, which is what
    ``density=None`` did until the fix round of 2026-11-27
    (``notes/incompat/I11-ver/``).
    """
    if calculation.nspin != 2:
        return
    channels = None if density is None else np.asarray(density)
    if channels is None or channels.ndim < 1 or channels.shape[0] != 2:
        raise ValueError(
            "the elastic constants at nspin = 2 need the converged density with "
            "its two spin channels, shape (2, n1, n2, n3), and got "
            + ("none" if channels is None else f"an array of shape {channels.shape}")
            + ": the refusal of an antiferromagnet (tot_magnetization = 0 with a "
            "magnetization density) reads n_up - n_down off it, and without it a "
            "magnet would pass unchecked. Pass SCFResult.density"
        )
    scale = float(np.max(np.abs(channels[0] + channels[1])))
    moment = float(np.max(np.abs(channels[0] - channels[1])))
    tolerance = magnetization_tolerance(conv_thr)
    if scale > 0.0 and moment > tolerance * scale:
        bound = (f"sqrt(conv_thr) = {tolerance:.1e} for this state's conv_thr = "
                 f"{float(conv_thr):g}" if tolerance > MAGNETIZATION_TOLERANCE else
                 f"the floor {MAGNETIZATION_TOLERANCE:g}"
                 + ("" if conv_thr is not None else
                    ", since the SCF's conv_thr was not given "
                    "(ground_state_conv_thr=SCFResult.conv_thr)"))
        raise NotImplementedError(
            f"the elastic constants of a magnet are not measured, and this "
            f"nspin = 2 ground state carries a magnetization density "
            f"(max |n_up - n_down| = {moment / scale:.2e} of max n, above {bound}), "
            "with tot_magnetization zero or not, as in an antiferromagnet: a "
            "cell with two equal channels reproduces nspin = 1 to 1.8e-13, "
            "which cannot see a term in the magnetization, and no magnetic "
            "insulator's C_ijkl has been checked against a finite "
            "difference of the stress. A nonmagnetic insulator started with a "
            "moment keeps at most about 0.3 sqrt(conv_thr) of it (silicon, the "
            "cells measured), so a residue of the SCF passes and a real moment "
            "(0.30 to 0.96 on the magnets measured) does not"
        )


def magnetization_tolerance(conv_thr: float | None = None) -> float:
    """The largest ``max|n_up - n_down| / max n`` read as two equal channels.

    ``max(MAGNETIZATION_TOLERANCE, sqrt(conv_thr))``, with ``conv_thr`` the stop
    of the SCF the density came from (:attr:`~defuqumat.scf.driver.SCFResult.
    conv_thr`), and the floor alone when that is not known. **A nonmagnetic
    insulator started with a moment does not lose it to round-off**: silicon at
    ``nspin = 2``, ``tot_magnetization = 0``, starting moment 0.5, keeps a
    ratio of 0.08 to 0.28 times ``sqrt(conv_thr)`` over eight decades on the
    2x2x2 mesh (2.8e-4 at ``conv_thr = 1e-6``, 1.0e-7 at 1e-12, 2.0e-8 at
    1e-14; ``notes/incompat/I11-ver/logs/floor.log``, ``floor14.log``) and
    0.024 on one k-point at 1e-6, which a fixed 1e-8 refused at every stop.
    Measured on silicon only. The square root is the density's error
    when ``conv_thr`` bounds its square (``rho_ddot`` of the residual). The
    magnets measured read 0.30 (triplet O2), 0.39 (the ``h3`` chain) and 0.96
    (the antiferromagnetic H chain), so they are refused at any ``conv_thr``
    below about 0.09; **there is no cap above that**, since no run here stops
    that loosely and a response is not converged on such a state anyway.
    """
    if conv_thr is None or not float(conv_thr) > 0.0:
        return MAGNETIZATION_TOLERANCE
    return max(MAGNETIZATION_TOLERANCE, math.sqrt(float(conv_thr)))


#: The floor of :func:`magnetization_tolerance`, and all of it when the SCF's
#: ``conv_thr`` is not known. The identity cells are equal to round-off, since
#: nothing breaks the spin symmetry when the starting moment is zero.
MAGNETIZATION_TOLERANCE = 1e-8


def _require_a_closed_grid(calculation) -> None:
    """A wedge is refused, for the reason :func:`elastic_constants` documents."""
    if getattr(calculation, "_symmetry_maps", None) is not None:
        raise NotImplementedError(
            "elastic constants on a symmetry-reduced k-set are not implemented: "
            "the energy functional has to build its own density here (so that "
            "its gradient is the stress and not a partial derivative at fixed "
            "rho), and it symmetrises that density as a *scalar*, which a "
            "response must not go through. Run the whole grid instead -- an "
            "unshifted Monkhorst-Pack grid with nosym is closed under the point "
            "group. This is the one refusal a rank-4 average does not lift: "
            "defuqumat.response.electrostriction's own half runs on a wedge now, "
            "and takes elastic=False to leave this one out"
        )
