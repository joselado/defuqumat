"""The Sternheimer response of a spin-polarized system (``nspin = 2``).

``notes/GAPS.md`` section 3 called this "the single widest guard": one refusal in
:func:`~defuqumat.response.sternheimer.require_a_sternheimer_regime` blocked
*every* response quantity for *every* spin-polarized system, and the reason it
gave was an occupied-band count. The count is per spin channel now
(:func:`~defuqumat.response.sternheimer.occupied_counts`), which is what QE gets
for free by doubling ``nks`` in LSDA -- there each channel is a separate
k-point and ``setup_nbnd_occ`` writes its own ``nbnd_occ(ik)``.

**The anchors here are QE-free**, in the order ``notes/NEXT-SESSION.md`` asks for:

1. ``chi_0`` against a central difference of the density, for a spin-polarized
   *metal* (``h-chain-afm``) and for a spin-polarized *insulator*
   (``o2-fixed-lsda``). Both use a **spin-dependent probe potential** -- a
   different amplitude and sign in each channel -- because ``chi_0`` is
   block-diagonal in spin and a probe that is the same in both channels would
   not tell the two blocks apart. This is P24c's harness with a spin axis.
2. The identity that catches the one bug this change is most likely to have:
   the same cell run as ``nspin = 1`` and as ``nspin = 2`` with no
   magnetization must give the *same* dielectric constant. The spin sum is
   where a factor of two would hide, and the kernel (Hartree plus ``f_xc``) is
   where the channels couple, so the identity is run end to end on
   ``epsilon_infinity`` rather than on ``chi_0``.
3. What is still refused, by name, with the missing piece in the message.

**The insulator cell is not the obvious one, and it fails silently.**
``o-atom-fixed-lsda`` -- the oxygen *atom* -- cannot be used: at
``tot_magnetization = 2`` its minority channel holds two electrons, so its
filling cuts the triply degenerate 2p shell (the two levels are 1.4e-14 Ry
apart). What that does was **measured rather than assumed**, and the result is
why the refusal exists: the CG converges normally -- 42 iterations to a
residual of 5e-12 against a 1e-11 threshold -- and ``chi_0`` then disagrees
with a central difference of the density by **100 per cent** (1.24, 1.02, 1.01
and 1.01 relative, for probes at Miller (1,0,0), (0,0,1), (1,1,0) and (1,1,1)).
The difference re-selects which member of the shell falls below the cut,
because the perturbation splits it at first order; the solve keeps the member
the eigensolver handed it, which is an arbitrary one. Nothing inside the solve
can see that, so it is refused by name
(:data:`~defuqumat.response.sternheimer.DEGENERATE_CUT_RY`).

The oxygen *molecule* is the case that works: twelve electrons and
``tot_magnetization = 2`` give seven up and five down, and both are closed
shells with a real gap (0.438 Ry up, 0.517 Ry down, measured).
"""

from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.response.sternheimer import (
    make_sternheimer,
    occupied_counts,
    require_a_sternheimer_regime,
)
from defuqumat.scf import run_scf
from defuqumat.system import build_system


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """``jax.clear_caches()`` between tests, for ``CLAUDE.md``'s reason.

    Twenty-six of this file's failures on a cluster node were
    ``INTERNAL: Failed to materialize symbols``, and the spin-polarized branch
    compiles a second kernel beside every unpolarized one it compares against.

    The results stay cached and only the compiled executables are dropped, which
    trades recompilation against both the resident set and the process's count
    of virtual-memory mappings -- ``vm.max_map_count`` is 65530 on an ordinary
    node and XLA maps every compiled executable anonymously. Measured on a
    Berry-phase loop, one ``jax.clear_caches()`` released 8924 mappings where
    ``gc.collect()`` released none, so this does reach them (``OPEN.md``
    Part XIII item 2).

    **What it cannot do is help a single test that exhausts them on its own**,
    because a fixture with a ``yield`` fires between tests. Where one test is
    the offender the clear has to go inside its loop, which is what
    ``run_polarization``'s ``clear_caches`` does, or the test has to run in a
    process of its own -- ``tools/run_regression.sh`` takes node IDs for that.
    """
    yield
    jax.clear_caches()


pytestmark = [pytest.mark.regression]

CASES = Path(__file__).resolve().parents[1] / "data" / "qe"
PSEUDO = Path(__file__).resolve().parents[1] / "data" / "pseudo"

#: Miller index of the probe potential, as ``test_response.py`` uses it.
PROBE_MILLER = (1, 0, 0)

#: How far ``chi_0 dV`` may sit from a central difference of the density, as a
#: fraction of the largest response. Measured in this session, and it is the
#: difference's own truncation rather than the solve's -- see the constants
#: below for the step each was measured at.
CHI0_RELATIVE = 1e-5

#: The step for the metallic hydrogen chain. Measured: the error falls as
#: ``h^2`` through 3e-4, so this is truncation.
METAL_CHI0_STEP = 3.0e-4

#: The step for the O2 insulator, and the buffer bands its reference
#: diagonalises and throws away -- Davidson converges its topmost requested root
#: worst, and without the buffer it is the *reference* that fails.
INSULATOR_CHI0_STEP = 1.0e-4
REFERENCE_BUFFER = 4

#: How far the ``nspin = 2`` dielectric constant of a cell with no magnetization
#: may sit from the ``nspin = 1`` one. Both SCFs are run to ``conv_thr = 1e-12``
#: and land on the same fixed point to about that; anything larger than
#: round-off here is a factor in the spin sum.
IDENTITY_TOLERANCE = 1e-8


def _probe_potential(calculation, amplitudes):
    """``a_s cos(2 pi G.r)`` on the dense grid, ``(nspin, n1, n2, n3)``.

    ``amplitudes`` is one number per spin channel. Giving the channels
    *different* amplitudes is the point: ``chi_0`` is block-diagonal in spin
    (the independent-particle response of one channel cannot see the other's
    potential), so a probe equal in both channels leaves the two blocks
    indistinguishable and a swapped or shared count would pass.
    """
    grid = calculation.basis.dense.grid
    axes = [np.arange(n) / n for n in grid]
    positions = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    field = np.cos(2.0 * np.pi * (positions @ np.asarray(PROBE_MILLER)))
    return jnp.asarray(np.stack([a * field for a in amplitudes]))


def _converged(name, origin_tangent=True, **kwargs):
    from defuqumat.scf import Calculation

    system = build_system(read_pw_input(CASES / f"{name}.in"))
    pseudos = tuple(
        read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species
    )
    calculation = Calculation(system, pseudos, origin_tangent=origin_tangent)
    result = run_scf(system, pseudos, calculation=calculation, **kwargs)
    assert result.converged
    return system, pseudos, calculation, result


@lru_cache(maxsize=None)
def _hydrogen_chain():
    """The antiferromagnetic hydrogen chain of ``h-chain-afm.in``.

    A **metal**: gaussian smearing, one Fermi level shared by the channels,
    ``nosym``. The smearing branch of the solve never takes the occupied slice
    at all -- every band stays in the block and the occupation rides inside
    ``dpsi`` -- so what this case tests is that the branch works with a spin
    axis, which is exactly the half of the old refusal that never bound it.

    **``conv_thr = 1e-13``, because the comparison below reads the ground
    state's self-consistency and 1e-12 does not deliver ``CHI0_RELATIVE``.**
    The solve takes the ground state's wavefunctions as the unperturbed ones
    and the reference diagonalises at its potential, so the two differ by
    however far the last iteration is from self-consistent. Measured on D22,
    2026-10-12: at 1e-12 this SCF stopped at an accuracy of 2.93e-14 before
    ``22842dc`` (12 iterations, ``chi_0`` to 1.07e-6) and at 9.93e-13 after it
    (10 iterations, 1.48e-5, failing), the reference unchanged to three digits
    whether it diagonalises to 1e-13 or 1e-15. At 1e-13 it reads 1.13e-6 after
    ``22842dc`` (12 iterations, 3.04e-14), and 1.98e-6 at 1e-14.
    """
    return _converged("h-chain-afm", conv_thr=1e-13, max_iterations=200)


@lru_cache(maxsize=None)
def _oxygen_molecule(origin_tangent=True):
    """The triplet O2 of ``o2-fixed-lsda.in`` -- seven bands up, five down.

    ``origin_tangent=False`` is **Quantum ESPRESSO's convention** for the
    ``l = 1`` tangent of ``<k+G|beta>`` at ``k + G = 0``, and the two ``ph.x``
    comparisons below take it while the QE-free checks keep the default. This
    cell is Gamma-only, so it is the cell where the row carries its full weight
    rather than one k-point's share: see
    :func:`~defuqumat.pseudo.projectors.build_projector_core` and `PLAN.md` P24.

    The ground state itself does not depend on it -- the rule is the identity in
    the primal and the total energy is **-63.3630837811 Ry on both legs**, every
    digit -- so what the second SCF here buys is a second *projector core*, not
    a second state.
    """
    return _converged("o2-fixed-lsda", origin_tangent=origin_tangent,
                      conv_thr=1e-12, max_iterations=200)


@pytest.mark.slow
def test_the_occupied_counts_are_per_channel():
    """``(7, 5)`` and not ``(6, 6)``, and the mask that comes with it.

    ``nelec / 2`` is 6 here, which is neither channel's filling. The whole
    refusal this file lifts was that one number; the assertion is that the
    solver now carries the pair, keeps ``max`` of them as the block depth (rule
    R2: the shape is static and the deficient channel is masked, not resized),
    and that the ground state's own weights agree -- the down channel's bands 5
    and 6 are in the array and carry no charge.
    """
    _, _, calculation, result = _oxygen_molecule()
    assert occupied_counts(calculation) == (7, 5)

    solver = make_sternheimer(calculation, result, spin_polarized=True)
    assert solver.occupied_counts == (7, 5)
    assert solver.nocc == 7
    mask = np.asarray(solver.projector_mask)
    assert mask.shape == (2, 1, 7)
    assert mask[0].all()
    assert mask[1, :, :5].all() and not mask[1, :, 5:].any()
    # The occupations the SCF built its density from say the same thing.
    assert np.allclose(np.asarray(solver.weights)[1, :, 5:], 0.0)
    assert np.asarray(solver.weights)[1, :, 4] > 0.0


@pytest.mark.slow
def test_chi0_matches_a_finite_difference_for_a_spin_polarized_metal():
    """P24c's measurement with a spin axis, on the AFM hydrogen chain.

    The reference re-occupies at the **same** Fermi level rather than
    re-converging it, for the reason the unpolarized version gives: the
    Sternheimer response of a metal is the response at fixed ``ef``, and the
    level's own motion is a separate correction (``ef_shift``). The level is
    shared between the channels here, which is the case this change ships --
    ``tot_magnetization`` with a smearing gives two levels and is refused below.

    The probe is **twice as strong in the up channel and opposite in sign in the
    down one**, so the two blocks are told apart.
    """
    from defuqumat.basis.interpolate import to_dense
    from defuqumat.scf.density import sum_band
    from defuqumat.scf.occupations import smearing_order, wgauss

    system, _, calculation, result = _hydrogen_chain()
    solver = make_sternheimer(
        calculation, result, metals=True, spin_polarized=True
    )
    assert solver.smearing is not None
    assert solver.nspin == 2
    dv = _probe_potential(calculation, (1.0, -0.5))

    solution = solver.solve(solver.perturbation(dv))
    assert solution.converged
    drho = np.asarray(solver.response_density(solution.dpsi))
    assert drho.shape[0] == 2
    # The response is genuinely different in the two channels, which is what
    # makes the comparison below a two-block test rather than one repeated.
    assert not np.allclose(drho[0], drho[1])

    smooth, dense = calculation.basis.smooth, calculation.basis.dense
    v_scf = calculation.potential(result.density).v_scf
    ngauss = smearing_order(system.smearing)
    kweights = jnp.asarray(system.kpoints.weights)
    nbnd = np.asarray(result.wavefunctions).shape[2]

    def density_at(scale):
        hamiltonians = calculation.hamiltonian(v_scf + scale * dv, None)
        eigenvalues, psi = calculation.diagonalize(hamiltonians, nbnd, None, 1e-13)
        occupation = wgauss(
            (result.fermi_energy - eigenvalues) / system.degauss, ngauss
        )
        rho = sum_band(
            psi, calculation.fft_index, smooth.grid,
            occupation * kweights[None, :, None], system.cell,
            calculation.k_batch,
        )
        return np.asarray(to_dense(rho, smooth, dense))

    step = METAL_CHI0_STEP
    reference = (density_at(step) - density_at(-step)) / (2.0 * step)
    relative = np.abs(drho - reference).max() / np.abs(drho).max()
    print(f"\nmetal nspin=2 chi_0 relative error: {relative:.3e}")
    assert relative < CHI0_RELATIVE


@pytest.mark.slow
def test_chi0_matches_a_finite_difference_for_a_spin_polarized_insulator():
    """The sliced branch, where the two channels are filled to different depths.

    This is the measurement the old refusal was a placeholder for. If the
    occupied count were shared -- six bands in each channel, ``nelec / 2`` --
    then ``P_c^+`` would project the up channel's response onto a manifold one
    band too small and the down channel's onto one a band too large, and the
    density response would be wrong with no shape error and no failed
    convergence. Here it is compared against a central difference of the density
    itself, which shares the Hamiltonian with the solve and nothing else.

    The dataset is **ultrasoft**, so the reference carries ``becsum`` and the
    augmentation charge, and the perturbation carries ``int3`` -- all of them
    with the spin axis they have had since P12 and none of them exercised in a
    response before.
    """
    from defuqumat.basis.interpolate import to_dense
    from defuqumat.scf.density import becsum as becsum_of, sum_band

    system, _, calculation, result = _oxygen_molecule()
    solver = make_sternheimer(calculation, result, spin_polarized=True)
    assert solver.smearing is None, "this cell must be the sliced branch"
    dv = _probe_potential(calculation, (1.0, -0.5))

    solution = solver.solve(solver.perturbation(dv))
    assert solution.converged
    drho = np.asarray(solver.response_density(solution.dpsi))
    assert not np.allclose(drho[0], drho[1])

    smooth, dense = calculation.basis.smooth, calculation.basis.dense
    v_scf = calculation.potential(result.density).v_scf
    _, ddd_paw = calculation.onecenter(result.becsum)
    nbnd = np.asarray(result.wavefunctions).shape[2]
    weights = solver.weights

    def density_at(scale):
        hamiltonians = calculation.hamiltonian(v_scf + scale * dv, ddd_paw)
        _, psi = calculation.diagonalize(
            hamiltonians, nbnd + REFERENCE_BUFFER, None, 1e-13
        )
        psi = psi[:, :, : solver.nocc]
        becsum_ = becsum_of(
            psi, calculation.projectors.vkb, weights,
            calculation.species_channels, calculation.k_batch,
        ) if calculation.is_ultrasoft else ()
        rho = sum_band(
            psi, calculation.fft_index, smooth.grid, weights,
            system.cell, calculation.k_batch,
        )
        return np.asarray(
            calculation.augmented(to_dense(rho, smooth, dense), becsum_)
        )

    step = INSULATOR_CHI0_STEP
    reference = (density_at(step) - density_at(-step)) / (2.0 * step)
    relative = np.abs(drho - reference).max() / np.abs(drho).max()
    print(f"\ninsulator nspin=2 chi_0 relative error: {relative:.3e}")
    assert relative < CHI0_RELATIVE


#: What an identity between two runs of the response needs: the convergence it
#: was measured at before 2026-10-03, when ``tr2`` became ``ph.x``'s (a raw
#: ``sum(dV^2)`` of 1e-14 is about 1e-24 in those units on these grids) and the
#: CG threshold became scheduled. At the defaults both runs stop where ``ph.x``
#: would and agree only to that level: the polarized and unpolarized dielectric constants of silicon to 1.3e-7
#: when this was written and to 4.24e-8 on D22 on 2026-10-09 (five passes each), since ``nspin_mag = 2``
#: doubles ``ndimtot`` and halves ``dr2`` for the same potential. At these settings, 4.3e-14 (``OPEN.md``
#: Part XIV item 4).
IDENTITY = {"tr2": 1.0e-24, "threshold": 1.0e-12}


@lru_cache(maxsize=None)
def _silicon_dielectric(nspin: int):
    """``epsilon_infinity`` of ``si-epsilon.in`` at ``nspin = 1`` or ``2``.

    The ``nspin = 2`` run is the *same input file* with two lines added --
    ``nspin = 2`` and ``tot_magnetization = 0`` -- rather than a second
    committed input, so that the identity below cannot be weakened by the two
    sides drifting apart. ``occupations = 'fixed'`` with LSDA needs an integer
    ``tot_magnetization`` (``input.f90:784-800``), and zero is one; it fills
    four bands in each channel, which is ``nelec / 2`` twice.
    """
    from defuqumat.response.efield import dielectric_tensor
    from defuqumat.scf import Calculation

    parsed = read_pw_input(CASES / "si-epsilon.in")
    if nspin == 2:
        parsed.namelists["system"]["nspin"] = 2
        parsed.namelists["system"]["tot_magnetization"] = 0.0
        parsed.namelists["system"]["starting_magnetization"] = {(1,): 0.0}
    system = build_system(parsed)
    assert system.nspin == nspin
    pseudos = tuple(
        read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species
    )
    calculation = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-12,
                     max_iterations=80)
    assert result.converged
    response = dielectric_tensor(
        calculation, result.wavefunctions, result.eigenvalues, result.density,
        result.becsum, born_charges=False, **IDENTITY,
    )
    assert response.converged
    return result, response


@pytest.mark.slow
def test_the_polarized_dielectric_constant_reduces_to_the_unpolarized_one():
    """The identity that catches a factor of two in the spin sum.

    Silicon has no magnetization, so an ``nspin = 2`` run of it is the
    unpolarized one written twice -- two identical channels, each carrying half
    the k-point weight. Every stage of the response must therefore return the
    *same* number: the occupied count (four bands per channel, where ``nelec /
    2`` is also four), the spin sum in ``dielec.f90``'s assembly, and the
    screening kernel, which is where the two channels talk to each other and
    where a Hartree term counted once per channel would double.

    Run end to end on ``epsilon_infinity`` rather than on ``chi_0`` for exactly
    that last reason: ``chi_0`` is block-diagonal and would not see it.
    """
    result1, response1 = _silicon_dielectric(1)
    result2, response2 = _silicon_dielectric(2)

    # First the ground states, so that a disagreement below is the response's.
    assert float(result2.total_energy) == pytest.approx(
        float(result1.total_energy), abs=1e-9
    )
    difference = abs(float(response2.isotropic) - float(response1.isotropic))
    print(f"\nepsilon nspin=1 {response1.isotropic:.9f} "
          f"nspin=2 {response2.isotropic:.9f} diff {difference:.3e}")
    assert difference < IDENTITY_TOLERANCE
    assert np.allclose(
        np.asarray(response2.epsilon), np.asarray(response1.epsilon),
        atol=IDENTITY_TOLERANCE,
    )


@pytest.mark.slow
def test_a_magnetic_insulators_dielectric_constant_matches_ph_x():
    """``epsilon_infinity`` of a magnetic insulator, against the vendored ``ph.x``.

    **This case used to be a refusal and the refusal was reasoning about the
    wrong code.** ``dv_of_drho`` is one ``jvp`` of ``v_of_rho``, so for
    ``nspin = 2`` it is the second derivative of the LSDA exchange-correlation
    energy in the two channel densities -- and that is infinite wherever a
    channel density reaches zero, which a plane-wave magnetization does in
    vacuum. Measured on this cell: **1504 of 91125 grid points** have
    ``|m| >= |n|``, and ``dv_of_drho`` had exactly 1504 ``NaN``. What was
    concluded from that was that ``defuqumat.xc``'s spin branch had to be made
    twice differentiable at a fully polarized point.

    It does not: **QE does not compute a kernel there either.** ``dmxc_lsda``
    *defines* it to be zero, on both of its branches -- the analytic one
    pre-zeroes the whole ``dmuxc`` block and ``CYCLE``s past ``|zeta| >= 1``
    (``XClib/qe_drivers_d_lda_lsda.f90:234-237, :255, :257``), the numerical one
    clamps ``zeta`` to ``1 - 2e-6`` and sets ``rhotot = dr = 0``
    (``:341, :344-346``). So the missing piece was a convention, not an
    analysis.

    **Why the recorded attempts failed is worth keeping**: clipping the density
    to ``1 - eps`` at 1e-12, 1e-10 and 1e-8 left all 1504 points ``NaN``,
    because that masks the *value* and leaves the primal singular -- the tangent
    is still ``0 * inf``. Masking the **argument** the derivative is taken at is
    what works, and at a regular point the masked and unmasked expressions are
    bit-identical, so nothing already validated moves.

    ``ph.x`` computes this happily -- ``phq_readin.f90:546`` refuses an electric
    field only for *noncollinear* magnetism and ``:957`` only for a smeared or
    tetrahedron metal -- and ``reference.out.ph-o2-fixed-lsda`` is its output.

    **It runs on QE's convention for the ``l = 1`` tangent at ``k + G = 0``**
    (``_oxygen_molecule(origin_tangent=False)``), because this cell is
    Gamma-only and that row therefore carries its full weight here. QE zeroes it
    -- ``commutator_Hx_psi.f90:113-118`` sets ``gk_vpol = 0`` and
    ``dylmr2.f90:88-92`` sets ``dylm = 0`` -- where the product
    ``f_1(q) Y_1m(qhat) -> c sqrt(3/4pi) q_m`` is linear in the vector and so
    has a nonzero gradient there. Keeping the term is this code's default and
    what it is worth against ``ph.x`` is measured rather than argued:
    ``eps_xx`` reads 1.11644639 with the term and 1.11091517
    without it, against ``ph.x``'s 1.110915996. `PLAN.md` P24.
    """
    from defuqumat.response.efield import dielectric_tensor

    _, _, calculation, result = _oxygen_molecule(origin_tangent=False)
    response = dielectric_tensor(
        calculation, result.wavefunctions, result.eigenvalues,
        result.density, result.becsum, born_charges=False, max_iterations=40,
    )
    assert response.converged
    epsilon = np.asarray(response.epsilon)
    # ``reference.out.ph-o2-fixed-lsda``, the "Dielectric constant in cartesian
    # axis" block. The molecule lies along z, so xx = yy and zz is the odd one.
    assert np.allclose(np.diag(epsilon), [1.110915996, 1.110915996, 1.198004867],
                       atol=2e-5)
    off = epsilon - np.diag(np.diag(epsilon))
    assert np.abs(off).max() < 1e-10


@pytest.mark.slow
def test_the_lsda_born_charges_match_ph_x():
    """``Z*`` for ``nspin = 2``, against ``reference.out.ph-o2-fixed-lsda``.

    **The bug this closes could not be seen by anything already validated, and
    that is the point of the case.** The solver keeps ``max(occupied_counts)``
    bands in every channel because the shape has to be static, so triplet O2's
    counts of ``(7, 5)`` leave the down channel carrying its two empty pi*_g
    bands. In ``_multiplier_response`` the weight was applied to the *column* of
    ``dLambda_mn`` and nothing to the *row*, so those two bands entered as rows
    with their full interband position matrix element -- ``P_c`` does not remove
    a state that is conduction in its own channel -- and were contracted against
    ``<psi_n|dS/du|pi*>``.

    Three things had to be true at once for it to survive: the term it feeds is
    ``dS/du``, which is **zero for a norm-conserving dataset**; the mask is all
    ones wherever the two channels are occupied to the **same depth**, which is
    every ``nspin = 1`` run and every LSDA run at ``tot_magnetization = 0``; and
    a **metal** never reaches here at all. QE cannot write the bug down --
    ``zstar_eu_us.f90:224-231`` runs both band loops over ``nbnd_occ(ikk)``, the
    spin-resolved k-point's own count.

    Worth 0.0918 on ``Z*_xx`` of an answer of 0.1337, and 0.0100 on ``zz`` of
    0.2004. The transverse component was out by a factor of three and ``zz`` by
    5 per cent, for a reason the numbers show: the genuine ``x`` occupied block
    holds only the augmentation dipole and a weakly screened ``dV_scf``
    (``eps_xx = 1.11``), so the leak dominated it, where along the molecular
    axis the genuine block is eight times larger.

    Compared against the **raw** block -- QE prints ``Z*`` both with and without
    the acoustic sum rule, and the ASR-applied one is ~0 by construction on a
    homonuclear molecule and would agree with anything.

    **It runs on QE's convention for the ``l = 1`` tangent at ``k + G = 0``**
    (``_oxygen_molecule(origin_tangent=False)``), because this cell is
    Gamma-only and that row therefore carries its full weight here. QE zeroes it
    -- ``commutator_Hx_psi.f90:113-118`` sets ``gk_vpol = 0`` and
    ``dylmr2.f90:88-92`` sets ``dylm = 0`` -- where the product
    ``f_1(q) Y_1m(qhat) -> c sqrt(3/4pi) q_m`` is linear in the vector and so
    has a nonzero gradient there. Keeping the term is this code's default and
    what it is worth against ``ph.x`` is measured rather than argued:
    ``Z*_xx`` reads 0.1011009 with the term and 0.1337198
    without it, against ``ph.x``'s 0.13367. `PLAN.md` P24.
    """
    from defuqumat.response.efield import VACUUM_TR2, dielectric_tensor

    _, _, calculation, result = _oxygen_molecule(origin_tangent=False)
    # **The convergence the reference reached, which is now the default for
    # Born charges on a cell with vacuum** (2026-10-10, the user's decision;
    # 56 per cent of this box is below ``VACUUM_DENSITY``). ``ph.x``'s
    # history here hovers above its ``tr2_ph`` (pass 7 at 1.14e-14 against
    # 1e-14) and its eighth pass lands at 4.0e-17, so its ``Z*`` is converged
    # past what 1e-14 promises. This code's pass 7 lands at 4.56e-15 and stops
    # there at the default, with ``Z*_zz`` 0.19766 and the largest deviation
    # 2.57e-3; at 1e-16 it takes ``ph.x``'s eight passes (the eighth at 6.5e-17)
    # and deviates by 1.51e-4; converged (1e-18 or tighter) ``Z*_zz`` is
    # 0.200414 and the deviation 1.84e-4, which is ``ph.x``'s own distance from
    # converged in the same direction. A raw Born charge of a homonuclear
    # molecule is a residue (0.2 left of an electronic 5.8 against an ionic 6),
    # and on a vacuum box ``ph.x``'s criterion admits an RMS residual of
    # ``sqrt(ndimtot npert tr2)``, 1.8e-4 Ry here against 3.8e-5 on silicon, so
    # a residue-sized quantity names the ``tr2`` it was compared at.
    response = dielectric_tensor(
        calculation, result.wavefunctions, result.eigenvalues,
        result.density, result.becsum, born_charges=True, max_iterations=40,
    )
    assert response.tr2 == VACUUM_TR2 == 1.0e-16
    charges = np.asarray(response.born_charges)
    # "Effective charges (d Force / dE) in cartesian axis without acoustic sum
    # rule applied (asr)", reference.out.ph-o2-fixed-lsda:181-192.
    reference = np.array([
        [[0.13367, 0.0, 0.0], [0.0, 0.13367, 0.0], [0.0, 0.0, 0.20023]],
        [[0.13366, 0.0, 0.0], [0.0, 0.13366, 0.0], [0.0, 0.0, 0.20025]],
    ])
    assert np.abs(charges - reference).max() < 5e-4
    # The molecule is homonuclear, so the two atoms carry the same charge and
    # ph.x's own spread between them (1-2e-5) is the floor this can be held to.
    assert np.abs(charges[0] - charges[1]).max() < 5e-5


#: ``reference.dyn.o2-fixed-lsda-phonon``, the "Dynamical Matrix in cartesian
#: axes" block, ``(atom, cart, atom, cart)`` in Ry/bohr^2. Every imaginary part
#: there is zero.
O2_LSDA_DYN = np.zeros((2, 3, 2, 3))
O2_LSDA_DYN[0, :2, 0, :2] = -0.01018884 * np.eye(2)
O2_LSDA_DYN[0, :2, 1, :2] = 0.01889432 * np.eye(2)
O2_LSDA_DYN[1, :2, 0, :2] = 0.01889442 * np.eye(2)
O2_LSDA_DYN[1, :2, 1, :2] = -0.01050535 * np.eye(2)
O2_LSDA_DYN[:, 2, :, 2] = [[1.67938263, -1.67643488], [-1.67643401, 1.67718397]]


@pytest.mark.slow
def test_the_lsda_dynamical_matrix_matches_ph_x():
    """The ``Gamma`` force constants of triplet O2, element by element.

    Against ``reference.dyn.o2-fixed-lsda-phonon`` (``ph.x`` on
    ``o2-fixed-lsda.in``, ``tr2_ph = 1e-14``), at ``ph.x``'s own ``tr2`` so the
    two loops stop at the same place.

    **The bug this closes is the Born charges' bug one level up**
    (:func:`test_the_lsda_born_charges_match_ph_x`). The solver keeps
    ``max(occupied_counts)`` bands in every channel, so the down channel of
    this cell carries its two empty pi*_g bands inside the block that
    ``S'_mn = <psi_m|dS/du|psi_n>`` is built over. They entered
    ``orthogonality_states`` as partners of the occupied bands, adding to the
    first-order state a component along pi*_g that the Sternheimer solve had
    already produced, and the multipliers' gauge correction as rows. With
    them (the code before ``occupied_pairs``) the transverse block reads
    ``D_xx(1,1) = -0.12882`` and ``D_xx(1,2) = -0.00838`` against ``ph.x``'s
    -0.01019 and +0.01889, and the transverse modes come out at -337 and
    -316 cm^-1; with them masked the largest deviation in the transverse block
    is 4.0e-5 and over the whole matrix 2.6e-4 (measured on D22,
    2026-10-16, ``notes/incompat/I2.md``).

    **The ``zz`` tolerance is ``ph.x``'s own spread, not this code's.** The two
    atoms are equivalent, and ``ph.x``'s ``D_zz(1,1)`` and ``D_zz(2,2)`` differ
    by 2.2e-3; here they differ by 2.2e-3 as well, and the ``zz`` entries move by
    up to 3.8e-4 between ``tr2 = 1e-14`` and ``1e-18``, which is the loop on a
    box that is half vacuum. The stretch, which is what the two atoms do
    against each other, does not discriminate (1664.369 cm^-1 with and without
    the mask, against 1664.402); the transverse block is what does.
    """
    from defuqumat.response.phonon import dynamical_matrix

    _, _, calculation, result = _oxygen_molecule(origin_tangent=False)
    phonons = dynamical_matrix(
        calculation, result.wavefunctions, result.eigenvalues, result.density,
        result.becsum, tr2=1.0e-14,
    )
    assert phonons.converged
    matrix = np.asarray(phonons.matrix)
    difference = np.abs(matrix - O2_LSDA_DYN)
    # The transverse block: 4.0e-5 measured, 0.119 before the mask.
    assert difference[:, :2, :, :2].max() < 1.0e-4
    # The whole matrix, the zz entries included: 2.6e-4 measured.
    assert difference.max() < 5.0e-4
    stretch = np.sort(phonons.frequencies)[-1]
    assert stretch == pytest.approx(1664.401578, abs=0.1)


@pytest.mark.slow
def test_the_lsda_paw_phonon_matches_the_test_suite(qe_testsuite, pseudo_dir):
    """The second reference: ``test-suite/ph_insulator_paw_magn``, PAW, ``nspin = 2``.

    A trigonal crystal of triplet O2 (``O2.scf.2.in``: ``O.pz-kjpaw.UPF``, fixed
    occupations at ``tot_magnetization = 2``, a 2x2x2 mesh reduced to 4 points
    by 12 operations), against the frequencies of
    ``benchmark.out.git.inp=O2.phG.in.args=2`` at its ``tr2_ph = 1e-14``. It
    reaches what the molecule above does not: PAW, a k-point wedge and the
    symmetrisation of a spin-polarized displacement response.

    Measured on D22, 2026-10-16: the pair at -618.9922 against -618.947140 and
    the stretch at 2374.6975 against 2374.699451 cm^-1; without the per-channel
    mask they read -684.98 and 2374.86. **The three low modes are the acoustic
    residue and are not compared**: here they are -11.2 (twice) and 14.0, and in
    ``ph.x`` -16.0 and 26.2 (twice), so both codes leave a few times 1e-4
    Ry/bohr^2 on a matrix of 1.2, ``ph.x`` the larger, and a residue that size
    is a square root away from any number a frequency test could hold.
    """
    from defuqumat.response.phonon import dynamical_matrix
    from defuqumat.scf import Calculation

    directory = qe_testsuite / "ph_insulator_paw_magn"
    system = build_system(read_pw_input(directory / "O2.scf.2.in"))
    pseudos = tuple(read_upf(pseudo_dir / s.pseudo_file)
                    for s in system.structure.species)
    # QE's ``l = 1`` tangent convention, as the ph.x comparisons above take it.
    calculation = Calculation(system, pseudos, origin_tangent=False)
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-11,
                     max_iterations=200)
    assert result.converged
    phonons = dynamical_matrix(
        calculation, result.wavefunctions, result.eigenvalues, result.density,
        result.becsum, tr2=1.0e-14,
    )
    assert phonons.converged
    text = (directory / "benchmark.out.git.inp=O2.phG.in.args=2").read_text()
    reference = sorted(
        float(line.split("=")[2].split("[")[0])
        for line in text.splitlines() if line.strip().startswith("freq (")
        and "[cm-1]" in line and "THz" in line
    )
    frequencies = np.sort(phonons.frequencies)
    for mode in (0, 1, 5):
        assert frequencies[mode] == pytest.approx(reference[mode], abs=0.2)


# -- what is still refused, and why -------------------------------------------


def _calculation(name, **overrides):
    from defuqumat.scf import Calculation

    parsed = read_pw_input(CASES / f"{name}.in")
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(
        read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species
    )
    return Calculation(system, pseudos)


@pytest.mark.slow
def test_a_filling_that_cuts_a_degenerate_multiplet_is_refused():
    """The oxygen *atom*: ``neldw = 2`` cuts the triply degenerate 2p shell.

    Not a missing term and not a tolerance. Which member of the multiplet the
    eigensolver returned is arbitrary, so ``P_c`` is built for an arbitrary
    subspace of a degenerate shell and the answer is a property of the
    eigensolver rather than of the density -- the same multivaluedness the
    *residual* solver is diagnosed for, one layer up.

    **And it converges**, which is the measurement that turned this from a
    guess into a refusal: with the check bypassed the CG finishes in 42
    iterations at a residual of 5e-12, and the ``chi_0`` it returns is 100 per
    cent away from a central difference of the density (1.24, 1.02, 1.01, 1.01
    for four different probes). A stalling solve would have announced itself;
    this one does not.

    The refusal is raised by the solver rather than by the guard, because it is
    a property of the converged spectrum and not of the input.
    """
    _, _, calculation, result = _converged(
        "o-atom-fixed-lsda", conv_thr=1e-10, max_iterations=200
    )
    assert occupied_counts(calculation) == (4, 2)
    with pytest.raises(NotImplementedError, match="degenerate multiplet"):
        make_sternheimer(calculation, result, spin_polarized=True)


def test_two_fermi_levels_are_refused_by_name():
    """``tot_magnetization`` with a *smearing*: the descoped case.

    Deliberately not shipped. ``Smearing`` carries a single scalar ``ef`` and
    ``smearing_of`` reads ``result.fermi_energy``, which for a constrained
    magnetization is the **mean** of the two levels -- a number QE prints only
    so that the field is not NaN. Every weight in ``orthogonalize``'s smearing
    branch would then be evaluated at a level neither channel has. Giving
    ``Smearing.ef`` a spin axis is the missing piece and it is named in the
    message.
    """
    calculation = _calculation("h-chain-afm", tot_magnetization=0.0)
    assert calculation.two_fermi_energies
    with pytest.raises(NotImplementedError, match="tot_magnetization"):
        require_a_sternheimer_regime(
            calculation, metals=True, spin_polarized=True
        )
    # And the same run without the constraint is not refused.
    shared = _calculation("h-chain-afm")
    assert not shared.two_fermi_energies
    require_a_sternheimer_regime(shared, metals=True, spin_polarized=True)


def test_an_unflagged_quantity_still_refuses_nspin_two():
    """The guard is opt-in, exactly as ``metals`` is.

    Lifting the refusal for everything at once would have silently opened the
    third derivatives of :mod:`defuqumat.response.electrostriction` and
    :mod:`defuqumat.response.nonlinear`, neither of which has ever been run with
    a spin axis and neither of which has a reference here. The flag keeps them
    refusing, and the message says what is now true: the *solve* is
    spin-polarized and the *assembly* is what is missing.
    """
    calculation = _calculation("h-chain-afm")
    with pytest.raises(NotImplementedError, match="not implemented for nspin = 2"):
        require_a_sternheimer_regime(calculation, metals=True)


def test_a_potential_only_functional_is_refused_by_name():
    """The free half of this pass (``notes/GAPS.md`` section 3, part (a)).

    A meta-GGA whose *potential* is written down and whose energy does not exist
    reached the response stack and surfaced as ``v_of_rho`` asking for a ``tau``
    nobody had passed. ``reject_potential_only`` is the refusal the stress, the
    dynamical matrix and the elastic constants already make, reused rather than
    restated, and it is now made at the top of the Sternheimer guard so every
    response entry point inherits it.
    """
    calculation = _calculation("si-epsilon", input_dft="tb09")
    assert calculation.functional.is_meta
    with pytest.raises(NotImplementedError, match="meta-GGA|Tran|potential"):
        require_a_sternheimer_regime(calculation)


def test_the_walked_dynamical_matrix_takes_the_whole_k_route_at_nspin_two():
    """The dynamical matrix takes the whole-k route at ``nspin = 2``.

    The whole-k dynamical matrix is measured against ``ph.x`` on triplet O2
    (:func:`test_the_lsda_dynamical_matrix_matches_ph_x`). The route that walks
    the k axis a chunk at a time (a streamed store, memory mode with a chunk
    smaller than the mesh, memory mode on a card) carries the same mask but
    has not been run at ``nspin = 2``. It used to be refused; since memory mode
    became the CPU default (2026-10-21) the whole-k route is taken instead, with
    a warning where that puts a streamed store on the device whole. A
    ``(nspin, nk, nbnd, ndim)`` numpy array is a streamed store, which is
    enough to ask the question with no SCF at all.

    The strain response's own ``nspin = 2`` refusal is lifted for an LDA
    insulator (``tests/regression/test_strain_spin.py``), so its spin guard lets
    this LDA chain through, and what refuses it is that it is a smeared metal at
    ``nspin = 2``, by name.
    """
    from defuqumat.response.efield import _streams
    from defuqumat.response.phonon import _walk_lacks
    from defuqumat.response.strain import require_a_measured_spin_regime, strain_response

    calculation = _calculation("h-chain-afm")
    assert calculation.nspin == 2
    store = np.zeros((2, 2, 12, 4))
    assert _streams(calculation, store, False)
    with pytest.warns(RuntimeWarning, match="second spin channel"):
        assert not _streams(calculation, store, False,
                            whole_k=_walk_lacks(calculation, None))
    require_a_measured_spin_regime(calculation)
    nk = calculation.system.kpoints.nk
    with pytest.raises(NotImplementedError, match="strain response of a metal is measured"):
        strain_response(calculation, None, np.zeros((2, nk, 12)), None)
