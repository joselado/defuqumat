"""The KPM traces of a two-component spinor on an ultrasoft or PAW dataset (P205).

The symmetrised operator ``S^(-1/2) H S^(-1/2)`` of a spinor takes ``S^(-1/2)``
of the whole ``2 npwx`` vector, ``qq_so`` included, from one QR per k-point and
a matrix of side ``2 nkb`` (:class:`~defuqumat.kpm.overlap.SymmetrizedSpinorHamiltonian`).
The checks share no machinery with it: the dense ``SpinorHamiltonian.matrix``
(assembled block by block, not by application), ``S`` from ``apply_s`` on the
identity, unsymmetrised (the dense ``overlap_matrix`` hermitises, which would
hide a transposed index of ``Q``), and ``scipy.linalg.eigh(H, S)``.

Cells, chosen for cost (cutoffs far below converged, ``nosym``, ``noinv``, the
3x1x1 whole grid of :data:`MESH`, every Hamiltonian at the starting density,
since the identities hold for any Hermitian ``H``):

* ``si-nc-mag``: Si2, the scalar-relativistic ``Si.pz-n-rrkjus_psl.0.1.UPF``,
  ``noncolin`` with a moment at ``angle1 = 45``, ``angle2 = 30``, 10/40 Ry:
  ``qq_so`` is uncoupled (``qq x 1``), ``nspin_mag = 4``;
* ``pt-soc``: fcc Pt, the fully relativistic ``Pt.rel-pz-n-rrkjus.UPF``,
  ``lspinorb``, 15/120 Ry: ``qq_so`` has off-diagonal spin blocks, so this cell
  is the one where the layout of ``Q`` can be wrong (on ``si-nc-mag`` every
  layout mutant is the true metric);
* ``pt-soc0``: ``pt-soc`` at ``soc_scale = 0``, uncoupled again;
* ``pt-paw-soc``: the PAW ``Pt.rel-pbe-n-kjpaw_psl.0.1.UPF``, slow.

The record and the harness are ``notes/incompat/kpm-spinor-us.md`` and
``notes/incompat/kpm-spinor-us-harness/``. Two cells are held at a time and the
compiled code is dropped after each test (``.claude/rules/memory-design.md``).
"""

from __future__ import annotations

import functools
import warnings
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import defuqumat  # noqa: F401
from defuqumat import Calculator
from defuqumat.kpm import kpm_moments
from defuqumat.kpm.bounds import spectral_interval
from defuqumat.workflows.nscf import fixed_density_hamiltonians

pytestmark = pytest.mark.unit

PSEUDO = Path(__file__).parents[1] / "data" / "pseudo"
N_MOMENTS = 40


@pytest.fixture(autouse=True)
def _drop_compiled_code():
    """Free the compiled programs after each test (``.claude/rules/memory-design.md``)."""
    yield
    jax.clear_caches()


PT = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 7.42, nat = 1, ntyp = 1,
  noncolin = .true., lspinorb = .true., nosym = .true., noinv = .true.,
  starting_magnetization(1) = 0.0, angle1(1) = 45.0, angle2(1) = 30.0,
  occupations = 'smearing', degauss = 0.02, smearing = 'mp',
  ecutwfc = 15.0, ecutrho = 120.0,
/
&electrons
/
ATOMIC_SPECIES
 Pt 195.08 {dataset}
ATOMIC_POSITIONS alat
 Pt 0.0 0.0 0.0
K_POINTS automatic
 {mesh}
"""

SI = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1,
  {spin}, nosym = .true., noinv = .true.,
  occupations = 'smearing', degauss = 0.02,
  ecutwfc = 10.0, ecutrho = 40.0,
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-n-rrkjus_psl.0.1.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 {mesh}
"""

#: Three k-points, chosen for cost: the exact trace of the plan's 2x2x2 grid took 7
#: to 10 s a cell, and the identities hold at any k-point. Not the shifted 2x1x1 of
#: the first version: its two points are k and -k, one spectrum twice, and their
#: spheres are full, so no padded plane wave was in the gate (the review of P205).
#: Gamma and the pair +-b1/3 hold spheres of different sizes, so ``_cell`` asserts
#: padding.
MESH = "3 1 1 0 0 0"


def cells(mesh: str = MESH) -> dict:
    """The inputs of the cells on ``mesh``; the harness takes them on the plan's 2x2x2 grid."""
    return {
        "si-nc-mag": SI.format(spin="noncolin = .true., starting_magnetization(1) = 0.5, "
                                    "angle1(1) = 45.0, angle2(1) = 30.0", mesh=mesh),
        "si-nc": SI.format(spin="noncolin = .true.", mesh=mesh),
        "si-collinear": SI.format(spin="nspin = 1", mesh=mesh),
        "pt-soc": PT.format(dataset="Pt.rel-pz-n-rrkjus.UPF", mesh=mesh),
        "pt-soc0": PT.format(dataset="Pt.rel-pz-n-rrkjus.UPF", mesh=mesh),
        "pt-paw-soc": PT.format(dataset="Pt.rel-pbe-n-kjpaw_psl.0.1.UPF", mesh=mesh),
    }


CELLS = cells()

SLOW_PAW = pytest.param("pt-paw-soc", marks=pytest.mark.slow)


@functools.lru_cache(maxsize=2)
def _cell(name: str):
    """``(calc, calculation, hamiltonian, density, becsum)`` at the starting density, no SCF."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(CELLS[name], PSEUDO, announce=False)
    calculation = calc.calculation
    if name == "pt-soc0":
        from defuqumat.scf.driver import Calculation

        calculation = Calculation(calc.system.with_soc_scale(0.0), calc.pseudos)
    becsum = calculation.starting_becsum() if calculation.is_paw else ()
    density = calculation.starting_density()
    hamiltonian = fixed_density_hamiltonians(calculation, density, becsum=becsum)[0]
    live = np.asarray(hamiltonian.mask).sum(axis=1)
    assert live.min() < hamiltonian.npwx, "no padded plane wave: the masks are not tested"
    return calc, calculation, hamiltonian, density, becsum


@functools.lru_cache(maxsize=2)
def _dense(name: str):
    """Per k-point ``(live, s, h, values, vectors)``: ``eigh(H, S)`` of the dense matrices.

    ``s`` is ``apply_s`` on the identity, unsymmetrised; ``live`` the ``2 npwx``
    mask of the state.
    """
    _, _, hamiltonian, _, _ = _cell(name)
    mask = np.asarray(hamiltonian.mask)
    out = []
    for ik in range(mask.shape[0]):
        live = np.concatenate([mask[ik], mask[ik]])
        eye = jnp.eye(hamiltonian.ndim, dtype=hamiltonian.dtype)
        s = np.asarray(hamiltonian.apply_s(eye, ik)).T[np.ix_(live, live)]
        h = np.asarray(hamiltonian.matrix(ik))[np.ix_(live, live)]
        values, vectors = scipy.linalg.eigh(h, s)
        out.append((live, s, h, values, vectors))
    return out


def _chebyshev(values, centre, half, n_moments=N_MOMENTS):
    """``(nvals, N)``: ``T_n(e')`` of each value."""
    n = np.arange(n_moments)
    return np.cos(np.arccos((np.asarray(values) - centre) / half)[:, None] * n[None, :])


def _exact_reference(name, centre, half):
    weights = np.asarray(_cell(name)[1].system.kpoints.weights)
    return sum(w * _chebyshev(d[3], centre, half).sum(axis=0)
               for d, w in zip(_dense(name), weights))


def _wrapped(hamiltonian):
    from defuqumat.kpm.overlap import symmetrized

    return symmetrized((hamiltonian,))


def _exact_moments(name, wrapped):
    """The exact moments of ``wrapped`` and the dense reference on its own interval."""
    weights = np.asarray(_cell(name)[1].system.kpoints.weights)
    centre, half, _ = spectral_interval(wrapped)
    dense = _dense(name)
    assert min(d[3].min() for d in dense) > centre - half
    assert max(d[3].max() for d in dense) < centre + half
    moments = kpm_moments(wrapped, weights, centre, half, N_MOMENTS, trace="exact")[0, 0]
    return moments, _exact_reference(name, centre, half)


@pytest.mark.parametrize("name", ["si-nc-mag", "pt-soc", SLOW_PAW])
def test_the_spinor_factors_rebuild_the_overlap(name):
    """``1 + U2 (M - 1) U2^dagger`` is ``apply_s`` to 1e-12, and ``S^(-1/2) S^(-1/2) S v = v`` to 1e-10.

    Read from the factors at ``p = 1`` against the unsymmetrised ``apply_s`` on
    the identity at every k-point (probe5-3x1x1 on these cells: 1.3e-16 and 7.6e-16),
    and the wrapper's ``half_inverse`` twice on ``S v`` (7.7e-16 and 1.8e-15).
    """
    from defuqumat.kpm.overlap import apply_spinor_power, spinor_overlap_powers

    _, _, hamiltonian, _, _ = _cell(name)
    wrapped = _wrapped(hamiltonian)[0]
    basis, shifted = spinor_overlap_powers(hamiltonian, 1.0)
    mask = np.asarray(hamiltonian.mask)
    rng = np.random.default_rng(0)
    for ik, (live, s, _, _, _) in enumerate(_dense(name)):
        eye = jnp.eye(hamiltonian.ndim, dtype=hamiltonian.dtype)
        rebuilt = np.asarray(apply_spinor_power(basis[ik], shifted[ik], eye, mask[ik])).T
        np.testing.assert_allclose(rebuilt[np.ix_(live, live)], s, rtol=0, atol=1e-12)
        v = np.where(live, rng.normal(size=live.size) + 1j * rng.normal(size=live.size), 0.0)
        sv = np.zeros_like(v)
        sv[live] = s @ v[live]
        back = wrapped.half_inverse(wrapped.half_inverse(jnp.asarray(sv), ik), ik)
        np.testing.assert_allclose(np.asarray(back), v, rtol=0, atol=1e-10 * np.abs(v).max())


@pytest.mark.parametrize("name", ["si-nc-mag", "pt-soc", SLOW_PAW])
def test_the_exact_trace_is_the_generalised_spectrum(name):
    """Every unit vector of ``S^(-1/2) H S^(-1/2)`` against ``sum_i T_n(e_i')`` of ``eigh(H, S)``, to 1e-9 of ``mu_0``.

    Probe5 read 4.8e-15 (``si-nc-mag``) and 7.2e-15 (``pt-soc``) on these
    cells. On ``pt-soc`` this is the test the layout of ``Q`` dies in: its spin
    indices swapped read 2.5e-2 of ``mu_0``, its channel indices swapped
    2.8e-2, ``projectors.qq`` for ``qq_so`` 1.0e-1, and ``qq_so`` reshaped
    without the transpose gives an ``M`` that is not positive definite
    (smallest eigenvalue -5.0), refused by name. On ``si-nc-mag`` all of them
    but the last are the true metric.
    """
    _, _, hamiltonian, _, _ = _cell(name)
    wrapped = _wrapped(hamiltonian)
    from defuqumat.kpm.overlap import SymmetrizedSpinorHamiltonian

    assert isinstance(wrapped[0], SymmetrizedSpinorHamiltonian)
    moments, exact = _exact_moments(name, wrapped)
    np.testing.assert_allclose(moments, exact, rtol=0, atol=1e-9 * exact[0])


@pytest.mark.parametrize("name", ["si-nc-mag", "pt-soc", SLOW_PAW])
def test_the_projected_moments_are_the_s_projections(name):
    """``run_kpm_pdos`` against ``sum_n w(a, n) T_n(e_n')``, ``w`` from ``atomic_projections`` on every state of ``eigh(H, S)``.

    ``atomic_projections`` is the route ``get_pdos`` uses, held to
    ``projwfc.x`` for a spinor by ``tests/regression/test_spinor_pdos.py``; it
    contracts ``<chi|x>`` with ``chi = S phi_L``. The start of the trace is
    ``S^(-1/2) chi`` with the spinor ``S^(-1/2)``. The second half is the sum
    rule: ``mu_0`` of a Loewdin or normalised orbital is ``sum_k w_k = 1``, with
    no dense matrix. Probe5 read 1.1e-14 and 2.7e-14 of the largest moment and
    the sum rule to 4e-15. The start ``S^(1/2) chi`` misses the reference by
    0.14 (``si-nc-mag``) and 2.1 (``pt-soc``) of the largest moment, its
    ``mu_0`` 0.89 to 3.1.
    """
    from defuqumat.kpm.traces import run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_projections

    calc, calculation, hamiltonian, density, becsum = _cell(name)
    dense = _dense(name)
    weights = np.asarray(calculation.system.kpoints.weights)
    nk = len(dense)
    nbnd = max(d[3].size for d in dense)
    padded = np.zeros((1, nk, nbnd, hamiltonian.ndim), dtype=hamiltonian.dtype)
    for ik, (live, _, _, _, vectors) in enumerate(dense):
        padded[0, ik, :vectors.shape[1]][:, live] = vectors.T
    for projectors in ("ortho-atomic", "norm-atomic"):
        pdos = run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calculation,
                            becsum=becsum, n_moments=N_MOMENTS, projectors=projectors)
        assert abs(weights.sum() - 1.0) < 1e-12
        np.testing.assert_allclose(pdos.moments[0][:, 0], weights.sum(), rtol=0, atol=1e-10)
        if projectors != "ortho-atomic":
            continue
        projected = np.asarray(atomic_projections(calculation, jnp.asarray(padded), projectors,
                                                  symmetrize=False))[0]  # (nk, r, nbnd)
        reference = 0.0
        for ik, (_, _, _, values, _) in enumerate(dense):
            reference = reference + weights[ik] * projected[ik][:, :values.size] @ _chebyshev(
                values, pdos.centre, pdos.half_width)
        np.testing.assert_allclose(pdos.moments[0], reference, rtol=0,
                                   atol=1e-9 * np.abs(reference).max())


def _with_qq(hamiltonian, qq):
    return eqx.tree_at(lambda h: h.qq, hamiltonian, jnp.asarray(qq, dtype=hamiltonian.qq.dtype))


@pytest.mark.parametrize("name", ["pt-soc", SLOW_PAW])
def test_the_off_diagonal_spin_blocks_are_seen(name):
    """The control of the trace: ``qq_so`` with its off-diagonal spin blocks zeroed misses by more than 1e-3 of ``mu_0``.

    The true metric is under 1e-9 in the test above (7.2e-15). Probe5 read the
    zeroed blocks at 1.2e-2 of ``mu_0`` on this three-k-point ``pt-soc`` (1.5e-2 on
    the plan's 2x2x2 grid), so the margin over the bound is 12; the blocks are
    nonzero there (3.5e-1 at most), which the first assertion keeps visible.
    """
    _, _, hamiltonian, _, _ = _cell(name)
    qq = np.asarray(hamiltonian.qq)
    assert np.abs(qq[0, 1]).max() > 1e-2
    zeroed = qq.copy()
    zeroed[0, 1] = zeroed[1, 0] = 0.0
    moments, exact = _exact_moments(name, _wrapped(_with_qq(hamiltonian, zeroed)))
    assert np.abs(moments - exact).max() > 1e-3 * exact[0]


@pytest.mark.slow  # 9.5 s, two cells built (2026-11-28); T2 on si-nc-mag is the uncoupled identity in the gate
def test_without_spin_orbit_the_trace_is_twice_the_collinear_one():
    """A nonmagnetic scalar-relativistic Si2: the spinor's exact moments are the collinear ones of P171, the weights halved.

    The collinear wrapper shares the QR of ``B`` with the spinor one but not
    ``M``, the layout of ``Q`` or the component split. Both at the starting
    density, which is the same superposition of atoms in both regimes. The
    scalar weights sum to 2 and carry the spin, the spinor's sum to 1.
    """
    _, _, spinor, _, _ = _cell("si-nc")
    _, collinear_calculation, collinear, _, _ = _cell("si-collinear")
    assert spinor.nspin_mag == 1
    scalar_wrapped = _wrapped(collinear)
    centre, half, _ = spectral_interval(scalar_wrapped)
    scalar = kpm_moments(scalar_wrapped, np.asarray(collinear_calculation.system.kpoints.weights),
                         centre, half, N_MOMENTS, trace="exact")[0, 0]
    spinor_weights = np.asarray(_cell("si-nc")[1].system.kpoints.weights)
    double = kpm_moments(_wrapped(spinor), spinor_weights, centre, half, N_MOMENTS,
                         trace="exact")[0, 0]
    np.testing.assert_allclose(double, scalar, rtol=0, atol=1e-10 * scalar[0])


SPIRAL = """
&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1,
  ecutwfc = 10.0, ecutrho = 40.0, noncolin = .true., nosym = .true.,
  starting_magnetization(1) = 0.5, angle1(1) = 90.0,
  spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pz-n-rrkjus_psl.0.1.UPF
ATOMIC_POSITIONS alat
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""


def test_symmetrized_refuses_an_augmented_spiral():
    """``symmetrized`` called directly on an augmented spiral refuses it as a spiral.

    ``kpm_setup``'s spiral pre-check covers the facade only, and a spiral's two
    components have their projectors on two spheres, so one QR from one table
    would be a wrong operator with no error. At the starting density.
    """
    from defuqumat.kpm.overlap import symmetrized

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(SPIRAL, PSEUDO, announce=False)
    calculation = calc.calculation
    assert calculation.spiral
    hamiltonians = fixed_density_hamiltonians(calculation, calculation.starting_density())
    assert hamiltonians[0].has_overlap and hamiltonians[0].spiral
    with pytest.raises(NotImplementedError, match="two spheres, k \\+ q/2 and k - q/2"):
        symmetrized(hamiltonians)
    from defuqumat.kpm.overlap import spinor_overlap_powers

    with pytest.raises(NotImplementedError, match="two spheres, k \\+ q/2 and k - q/2"):
        spinor_overlap_powers(hamiltonians[0], 1.0)


def test_an_overlap_that_is_not_positive_is_named():
    """An ``S`` that is not positive definite is refused where ``M`` is made, naming the overlap.

    No input reaches it (``M = U^dagger S U`` is positive for every dataset
    here), so the condition is set by hand: ``qq_so``, or a collinear ``qq``,
    scaled by 20, which turns the negative eigenvalue of silicon's ``qq`` into
    one of ``M`` at about -14 (``M`` is 0.22 at its smallest unscaled). Without
    the check ``M^(-1/2)`` is NaN and the first message is the guard's "the
    interval misses part of the spectrum".
    """
    from defuqumat.kpm.overlap import symmetrized

    _, _, spinor, _, _ = _cell("si-nc-mag")
    with pytest.raises(ValueError, match="not positive definite at k-point 0") as refused:
        symmetrized((_with_qq(spinor, 20.0 * np.asarray(spinor.qq)),))
    assert "qq_so is not a metric" in str(refused.value)
    from defuqumat.kpm.overlap import spinor_overlap_powers

    with pytest.raises(ValueError, match="qq_so is not a metric"):
        spinor_overlap_powers(_with_qq(spinor, 20.0 * np.asarray(spinor.qq)), -0.5)
    _, _, collinear, _, _ = _cell("si-collinear")
    broken = eqx.tree_at(lambda h: h.projectors.qq, collinear,
                         20.0 * collinear.projectors.qq)
    with pytest.raises(ValueError, match="matrix qq is not a metric"):
        symmetrized((broken,))


def _sigma(axis, vectors):
    """``sigma_axis`` on spinors restricted to their live components, up half then down half."""
    half = vectors.shape[0] // 2
    up, down = vectors[:half], vectors[half:]
    if axis == 0:
        return np.concatenate([down, up])
    if axis == 1:
        return np.concatenate([-1j * down, 1j * up])
    return np.concatenate([up, -down])


#: The spin trace runs one recursion of ``n_moments - 2`` steps (no doubling), so 20 here.
SPIN_MOMENTS = 20


def _dense_spin_moments(name, centre, half, with_overlap=True, n_moments=N_MOMENTS):
    """``(3, N)``: ``sum_k w_k sum_n <x_n|sigma_i S|x_n> T_n(e_n')`` (``S`` dropped for the control)."""
    weights = np.asarray(_cell(name)[1].system.kpoints.weights)
    out = np.zeros((3, n_moments))
    for w, (_, s, _, values, vectors) in zip(weights, _dense(name)):
        right = s @ vectors if with_overlap else vectors
        chebyshev = _chebyshev(values, centre, half, n_moments)
        for axis in range(3):
            spin = np.real(np.einsum("in,in->n", vectors.conj(), _sigma(axis, right)))
            out[axis] += w * spin @ chebyshev
    return out


def test_the_uncoupled_spin_dos_is_the_augmented_one():
    """``spin_resolved`` on ``si-nc-mag``: the exact spin moments are ``<x_n|sigma_i S|x_n>`` of ``eigh(H, S)``, to 1e-9.

    Without spin-orbit coupling ``S = S_s x 1`` commutes with ``sigma``, so
    ``Tr[sigma_i delta(E - H^)]`` on ``H^ = S^(-1/2) H S^(-1/2)`` is the
    augmented spin of each state, the integral of its magnetization density
    with the augmentation charge in it. The control is the spin without ``S``,
    ``<x_n|sigma_i|x_n>``, which the bound must tell apart: probe6 read it 0.22
    of the largest moment away, against 2.6e-14 for the right one (at 40 moments, probe6-3x1x1.log).
    """
    from defuqumat.kpm.dos import spin_resolved_dos

    _, calculation, hamiltonian, _, _ = _cell("si-nc-mag")
    wrapped = _wrapped(hamiltonian)
    weights = np.asarray(calculation.system.kpoints.weights)
    centre, half, _ = spectral_interval(wrapped)
    # the spin trace alone; run_kpm_dos' door and its whole-grid move are the refusal test's
    _, moments = spin_resolved_dos(wrapped, weights, centre, half, SPIN_MOMENTS, 1, 0, "jackson",
                                   np.zeros(3), None, trace="exact")
    reference = _dense_spin_moments("si-nc-mag", centre, half, n_moments=SPIN_MOMENTS)
    scale = np.abs(reference).max()
    # the moment at angle1 = 45, angle2 = 30: every axis carries spin
    assert np.abs(reference).max(axis=1).min() > 1e-1, np.abs(reference).max(axis=1)
    np.testing.assert_allclose(moments, reference, rtol=0, atol=1e-9 * scale)
    bare = _dense_spin_moments("si-nc-mag", centre, half, with_overlap=False,
                                n_moments=SPIN_MOMENTS)
    assert np.abs(bare - reference).max() > 1e-3 * scale


def test_the_variate_is_unbiased_on_the_spinor_operator():
    """The control variate on the spinor ``S^(-1/2) H S^(-1/2)``: 32 random vectors, the mean within 4.5 standard errors of the exact trace.

    The block is ``atomic_orbitals``' columns as they are, ``chi = S phi_L``,
    spinors of the uncoupled ``si-nc-mag``; the variate is unbiased for any
    orthonormal set, and the filter's block is orthonormalised by an SVD, so the
    spinor operator needs nothing new there and this is the check that the
    shapes are read right (``live_mask`` on ``2 npwx``). The spread of the
    samples' ``mu_0`` shows that the correction is applied. In probe6 (8 seeds of 32) the
    variate read a largest z of 2.3, and the projection subtracted without its mean
    added back, the biased control, 184.
    """
    from defuqumat.kpm.control import FILTER_CUT, FILTER_DEGREE
    from defuqumat.kpm.dos import variate_corrections

    _, calculation, hamiltonian, _, _ = _cell("si-nc-mag")
    wrapped = _wrapped(hamiltonian)
    weights = np.asarray(calculation.system.kpoints.weights)
    centre, half, _ = spectral_interval(wrapped)
    n_random = 32
    exact = _exact_reference("si-nc-mag", centre, half)  # eigh(H, S), the exact trace
    cut = max(d[3][7] for d in _dense("si-nc-mag")) + FILTER_CUT  # 8 electrons, 8 spinor bands
    samples = (kpm_moments(wrapped, weights, centre, half, N_MOMENTS, n_random=n_random, seed=3)
               + variate_corrections(calculation, wrapped, weights, centre, half, N_MOMENTS,
                                     n_random, 3, "stochastic", cut, FILTER_DEGREE))[0]
    assert samples[:, 0].std() > 1e-3 * exact[0], samples[:, 0]
    mean = samples.mean(axis=0)
    spread = samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])
    window = spread > 1e-9 * np.abs(exact).max()
    assert window.any()
    z = np.abs(mean - exact)[window] / spread[window]
    assert z.max() < 4.5, (z.max(), mean[0], spread[0], exact[0])


def test_the_spinor_overlap_does_not_depend_on_the_k_chunk():
    """``U`` and ``M^(-1/2) - 1`` of ``pt-soc`` with one and two k-points in flight equal the whole-axis ones.

    Read from the wrapper ``symmetrized`` builds (its setup), and from the public
    ``spinor_overlap_powers``; two in flight on three k-points is a ragged chunk.
    """
    from defuqumat.kpm.overlap import spinor_overlap_powers, symmetrized

    _, _, hamiltonian, _, _ = _cell("pt-soc")
    whole = symmetrized((hamiltonian,), k_batch=None)[0]
    assert whole.basis.shape[0] == 3
    for batch in (1, 2):
        chunked = symmetrized((hamiltonian,), k_batch=batch)[0]
        for a, b in ((whole.basis, chunked.basis), (whole.shifted, chunked.shifted)):
            assert a.shape == b.shape
            np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0, atol=1e-12)
    for a, b in zip(spinor_overlap_powers(hamiltonian, -0.5, k_batch=None),
                    spinor_overlap_powers(hamiltonian, -0.5, k_batch=1)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0, atol=1e-12)


def test_the_coupled_spin_dos_is_refused_at_the_door(monkeypatch):
    """``spin_resolved`` on ``pt-soc`` is refused before any Hamiltonian is built; ``pt-soc0`` passes the door.

    The refusal reads ``calculation.qq_so``, never ``lspinorb``: ``pt-soc0`` is
    the same fully relativistic dataset at ``soc_scale = 0``, ``lspinorb`` set
    and ``qq_so`` uncoupled, and it must reach the setup. ``kpm_setup`` is
    replaced by a function that fails, so the refusal costs no recursion. A
    direct call of ``spin_resolved_dos`` on the coupled wrapper is refused too.
    """
    import defuqumat.kpm.dos as dos_module

    class ReachedTheSetup(Exception):
        pass

    def no_setup(*args, **kwargs):
        raise ReachedTheSetup

    monkeypatch.setattr(dos_module, "kpm_setup", no_setup)
    calc, calculation, hamiltonian, density, _ = _cell("pt-soc")
    with pytest.raises(NotImplementedError, match="qq_so does not commute with sigma"):
        dos_module.run_kpm_dos(calc.system, calc.pseudos, density, calculation=calculation,
                               spin_resolved=True, n_moments=8, n_random=1)
    with pytest.raises(NotImplementedError, match="qq_so does not commute with sigma"):
        dos_module.spin_resolved_dos(_wrapped(hamiltonian), np.ones(2), 0.0, 1.0, 8, 1, 0,
                                     "jackson", np.zeros(3), None)
    calc, calculation, _, density, _ = _cell("pt-soc0")
    assert calculation.system.lspinorb
    with pytest.raises(ReachedTheSetup):
        dos_module.run_kpm_dos(calc.system, calc.pseudos, density, calculation=calculation,
                               spin_resolved=True, n_moments=8, n_random=1)


def test_the_exact_trace_at_soc_scale_zero():
    """V3 on ``pt-soc0``: the fully relativistic dataset at ``soc_scale = 0``, whose ``qq_so`` is the spin trace of the dressed matrix.

    A metric right for a scalar-relativistic and for a coupled dataset but wrong
    for the spin-traced ``qq_so`` would pass the other cells; ``projectors.qq``
    misses here by 1.0e-1 of ``mu_0`` (probe5, against 7.2e-15 for the true
    metric). Placed after the door test, which builds the same cell.
    """
    _, _, hamiltonian, _, _ = _cell("pt-soc0")
    qq = np.asarray(hamiltonian.qq)
    assert np.abs(qq[0, 1]).max() == 0.0
    assert np.abs(qq[0, 0] - np.asarray(hamiltonian.projectors.qq)).max() > 1e-1
    moments, exact = _exact_moments("pt-soc0", _wrapped(hamiltonian))
    np.testing.assert_allclose(moments, exact, rtol=0, atol=1e-9 * exact[0])


def test_an_augmented_spinor_ldos_is_refused():
    """The local DOS of an augmented spinor is refused by ``S^-1 H``: the augmentation charge at the point is not in a plane-wave start vector."""
    from defuqumat.kpm.traces import run_kpm_ldos

    calc, calculation, _, density, _ = _cell("si-nc-mag")
    with pytest.raises(NotImplementedError, match="S\\^-1 H"):
        run_kpm_ldos(calc.system, calc.pseudos, density, [(0.1, 0.1, 0.1)],
                     calculation=calculation, n_moments=8, fermi_energy=0.5)


def test_an_augmented_spinor_conductivity_is_refused():
    """The KPM conductivity of an augmented spinor is refused by ``S^-1 H``: its velocity carries ``dS/dk``."""
    from defuqumat.kpm.conductivity import run_kpm_conductivity

    calc, calculation, _, density, _ = _cell("si-nc-mag")
    with pytest.raises(NotImplementedError, match="S\\^-1 H"):
        run_kpm_conductivity(calc.system, calc.pseudos, density, calculation=calculation,
                             fermi_energy=0.5, n_moments=8, n_random=1)


def test_an_augmented_spinor_unfolding_is_refused():
    """The unfolded spectrum of an augmented spinor is refused by ``S^-1 H``: the plane-wave subset is not a projector in the ``S`` metric."""
    from defuqumat.kpm.traces import run_kpm_unfolded

    calc, calculation, _, density, _ = _cell("si-nc-mag")
    with pytest.raises(NotImplementedError, match="S\\^-1 H"):
        run_kpm_unfolded(calc.system, calc.pseudos, density,
                         np.asarray(calc.system.cell.at), np.array([[0.1, 0.2, 0.3]]),
                         calculation=calculation, n_moments=8, fermi_energy=0.5)


def test_an_unwrapped_augmented_spinor_is_refused_below_the_facade():
    """A direct caller that skips ``symmetrized`` is refused, not handed the moments of ``H`` alone.

    ``kpm_moments`` and ``spin_resolved_dos`` on the unwrapped ``si-nc-mag``
    returned ``Tr T_n(H)`` and ``Tr[sigma T_n(H)]``, another spectrum (2.2e-2 of
    ``mu_0`` and 0.29 of the largest spin moment, the review of P205), and the
    collinear ``overlap_powers`` on a spinor built ``diag(S_c, S_c)`` from
    ``projectors.qq`` (0.27 off ``apply_s`` on ``pt-soc``).
    """
    from defuqumat.kpm.dos import spin_resolved_dos
    from defuqumat.kpm.overlap import overlap_powers

    _, calculation, hamiltonian, _, _ = _cell("si-nc-mag")
    weights = np.asarray(calculation.system.kpoints.weights)
    with pytest.raises(ValueError, match="wrap them with kpm.overlap.symmetrized"):
        kpm_moments((hamiltonian,), weights, 0.0, 10.0, 8, n_random=1)
    with pytest.raises(ValueError, match="wrap them with kpm.overlap.symmetrized"):
        spin_resolved_dos((hamiltonian,), weights, 0.0, 10.0, 8, 1, 0, "jackson",
                          np.zeros(3), None)
    with pytest.raises(TypeError, match="use spinor_overlap_powers or symmetrized"):
        overlap_powers(hamiltonian, -0.5)


#: D5: two augmented spinor cells with a Hubbard U, from the committed inputs at low
#: cutoff on two k-points (chosen for cost; probe6 of the harness, 8 and 9 s a cell).
HUBBARD_CELLS = {
    "ni-ldau-noncol": ("ni-ldau-noncol.in", {
        "ecutwfc = 25.0": "ecutwfc = 15.0", "ecutrho = 200.0": "ecutrho = 120.0",
        "4 4 4 0 0 0": "2 1 1 1 1 1",
        "noncolin = .true.": "noncolin = .true., nosym = .true., noinv = .true.",
        "angle1(1) = 0.0": "angle1(1) = 60.0"}),
    "fe-kind1-noncol": ("fe-kind1-noncol.in", {
        "ecutwfc=35.0": "ecutwfc=15.0", "ecutrho=280.0": "ecutrho=120.0",
        "4 4 4 1 1 1": "2 1 1 1 1 1", "nosym=.true.": "nosym=.true., noinv=.true."}),
}


@pytest.mark.slow  # 8 to 9 s a cell (probe6), one cell built per parameter
@pytest.mark.parametrize("name", list(HUBBARD_CELLS))
def test_dft_u_on_an_augmented_spinor_is_the_generalised_spectrum(name):
    """D5, the wiring of DFT+U: the wrapper's exact moments against ``eigh(matrix_by_application, S)``, to 1e-9.

    The unfolded apply calls ``H``'s own ``apply``, the Hubbard term included,
    and the identity holds for any Hermitian ``H``, so this checks the wiring,
    at the starting density and ``starting_ns``. Probe6 read 8.4e-15 (Ni,
    scalar relativistic, ``nspin_mag = 4``) and 7.9e-15 (Fe, fully relativistic,
    ``lda_plus_u_kind = 1``, ``qq_so`` coupled); the same spectrum without the
    Hubbard term misses by 2.2e-2 and 1.6e-3 of ``mu_0``.
    """
    case, edits = HUBBARD_CELLS[name]
    text = (Path(__file__).parents[1] / "data" / "qe" / case).read_text()
    for old, new in edits.items():
        assert old in text, (case, old)
        text = text.replace(old, new)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(text, PSEUDO, announce=False)
    calculation = calc.calculation
    hamiltonian = fixed_density_hamiltonians(calculation, calculation.starting_density(),
                                             ns=calculation.starting_ns())[0]
    assert hamiltonian.hubbard is not None and hamiltonian.has_overlap
    no_u = eqx.tree_at(lambda h: h.hubbard, hamiltonian, None, is_leaf=lambda x: x is None)
    mask = np.asarray(hamiltonian.mask)
    spectra, bare = [], []
    for ik in range(mask.shape[0]):
        live = np.concatenate([mask[ik], mask[ik]])
        eye = jnp.eye(hamiltonian.ndim, dtype=hamiltonian.dtype)
        s = np.asarray(hamiltonian.apply_s(eye, ik)).T[np.ix_(live, live)]
        full = np.asarray(hamiltonian.matrix_by_application(ik))[np.ix_(live, live)]
        spectra.append(scipy.linalg.eigh(full, s, eigvals_only=True))
        plain = np.asarray(no_u.matrix(ik))[np.ix_(live, live)]
        bare.append(scipy.linalg.eigh(plain, s, eigvals_only=True))
    wrapped = _wrapped(hamiltonian)
    weights = np.asarray(calculation.system.kpoints.weights)
    centre, half, _ = spectral_interval(wrapped)
    moments = kpm_moments(wrapped, weights, centre, half, N_MOMENTS, trace="exact")[0, 0]
    exact = sum(w * _chebyshev(v, centre, half).sum(axis=0) for v, w in zip(spectra, weights))
    without = sum(w * _chebyshev(v, centre, half).sum(axis=0) for v, w in zip(bare, weights))
    np.testing.assert_allclose(moments, exact, rtol=0, atol=1e-9 * exact[0])
    assert np.abs(moments - without).max() > 1e-4 * exact[0]
