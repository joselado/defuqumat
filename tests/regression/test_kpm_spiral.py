"""The KPM traces of a spin spiral against identities too heavy for the fast gate (P206).

Written and marked, never run by the session that wrote them (the user's rule of
2026-10-16); the user runs them. Each bound is set from the number the harness
``notes/incompat/kpm-spiral-harness/`` measured, named beside it; a test whose
number was not measured says so in its docstring, and its bound is then the
plan's expectation with the margin stated.

The fast counterparts, the cells and the references are in
``tests/unit/test_kpm_spiral.py``; this file reuses its helpers.
"""

from __future__ import annotations

import functools
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import defuqumat  # noqa: F401

pytestmark = [pytest.mark.regression, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "unit"))
import test_kpm_spiral as fast  # noqa: E402

SUPERCELL_CHEAP = (("ecutwfc = 25.0, ecutrho = 100.0", "ecutwfc = 6.0, ecutrho = 24.0"),)
SILICON = (("H  1.008  H.pz-vbc.UPF", "Si 28.086 Si.pz-vbc.UPF"),)


@pytest.fixture(autouse=True)
def _clear_compiled():
    yield
    jax.clear_caches()


def _si(text):
    return text.replace(" H 0.", " Si 0.").replace(" H 3.", " Si 3.").replace(
        " H 5.", " Si 5.").replace(" H 8.", " Si 8.").replace(" H 11.", " Si 11.").replace(
        " H 13.", " Si 13.").replace(" H 16.", " Si 16.").replace(" H 19.", " Si 19.")


@functools.lru_cache(maxsize=1)
def _pair(dataset):
    """``(spiral, supercell, spiral density, supercell density)`` at 6/24 Ry, one density."""
    from defuqumat.workflows.spiral import unfold_spiral_density

    swaps = SUPERCELL_CHEAP + (SILICON if dataset == "si2" else ())
    sp_text = fast._text("h2-chain-spiral.in", swaps)
    sc_text = fast._text("h2-chain-4cell.in", swaps)
    if dataset == "si2":
        sp_text, sc_text = _si(sp_text), _si(sc_text)
    sp, sc = fast._from_text(sp_text), fast._from_text(sc_text)
    density = sp.starting_density()
    lab = unfold_spiral_density(np.asarray(density), sp.system.spiral_q, (1, 1, 4),
                                sc.basis.dense.grid)
    return sp, sc, density, jnp.asarray(lab)


@pytest.mark.parametrize("dataset", ["h2", "si2"])
def test_the_spiral_dos_is_its_supercell(dataset):
    """S1, V2: ``4 sum_k w_k Tr T_n(H'_k)`` of the spiral is the supercell's trace, exact, one interval.

    Measured 1.9e-11 of ``mu_0`` 848 on both cells (``probe_supercell-*.log``,
    the plan's probe with the guard bypassed; the same ``kpm_moments`` the lifted
    route calls). Bound 1e-8, about 500 times it. The arm, the up sphere's live
    mask on both halves, missed the dense spiral trace by 3.92 (h2) and 1.82
    (si2) of the spiral's own ``mu_0`` (``probe_guard-*.log``).
    """
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.dos import kpm_moments
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    sp, sc, density, lab = _pair(dataset)
    (hs,) = fixed_density_hamiltonians(sp, density)
    (hc,) = fixed_density_hamiltonians(sc, lab)
    centre, half, _ = spectral_interval((hs, hc), k_batch=1)
    ws = np.asarray(sp.system.kpoints.weights)
    spiral = kpm_moments((hs,), ws, centre, half, 32, trace="exact", k_batch=1)[0, 0]
    supercell = kpm_moments((hc,), np.ones(1), centre, half, 32, trace="exact", k_batch=1)[0, 0]
    assert np.max(np.abs(4.0 * spiral - supercell)) < 1e-8


def test_the_wedge_dos_of_a_spiral_is_the_whole_grid():
    """S2, V5: the exact DOS on the spin space group's wedge with its weights is the whole grid's.

    The zigzag chain at 7 Ry, where the two FFT boxes agree (P189). Measured
    7.9e-10 of ``mu_0`` 900.1 (``probe_regimes-wedge.log``, 375 s); the arm, equal
    weights on the 16 wedge points, 14.6. Bound 1e-7.
    """
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.dos import kpm_moments
    from defuqumat.workflows.nscf import fixed_density_hamiltonians
    from test_spiral_symmetry import ZIGZAG, _nosym

    text = ZIGZAG.replace("ecutwfc = 25.0", "ecutwfc = 7.0")
    wedge, whole = fast._from_text(text), fast._from_text(_nosym(text))
    assert wedge.basis.dense.grid == whole.basis.dense.grid
    density = whole.starting_density()
    (hw,) = fixed_density_hamiltonians(wedge, density)
    (hz,) = fixed_density_hamiltonians(whole, density)
    centre, half, _ = spectral_interval((hw, hz), k_batch=1)
    a = kpm_moments((hw,), np.asarray(wedge.system.kpoints.weights), centre, half, 24,
                    trace="exact", k_batch=1)[0, 0]
    b = kpm_moments((hz,), np.asarray(whole.system.kpoints.weights), centre, half, 24,
                    trace="exact", k_batch=1)[0, 0]
    assert np.max(np.abs(a - b)) < 1e-7
    flat = np.full(wedge.system.kpoints.nk, 1.0 / wedge.system.kpoints.nk)
    c = kpm_moments((hw,), flat, centre, half, 24, trace="exact", k_batch=1)[0, 0]
    assert np.max(np.abs(c - b)) > 1.0


def test_the_variate_is_unbiased_on_a_spiral():
    """S12, V4: 8 seeds at R = 4, N = 40, each seed its own interval; the mean within 4.5 standard errors.

    si2 at 6 Ry, the starting density. Not measured by the session that wrote
    it (it is P171's test on the spiral, which the fast stochastic F3 at q = 0
    runs through); the bound is P171's.
    """
    from defuqumat.kpm.dos import run_kpm_dos

    calc, density, h, _ = fast._cell("si2")
    exact = fast._exact_dos(calc, density, n_moments=40)
    means = []
    for seed in range(8):
        result = run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc,
                             n_moments=40, n_random=4, seed=seed, fermi_energy=-0.2,
                             control_variate=True)
        reference = fast._trace_reference(
            fast._dense(calc, h), np.asarray(calc.system.kpoints.weights), result.centre,
            result.half_width, 40)
        means.append(result.samples[0].mean(axis=0) - reference)
    means = np.asarray(means)
    error = means.std(axis=0, ddof=1) / np.sqrt(len(means))
    assert np.all(np.abs(means.mean(axis=0)) < 4.5 * error + 1e-9 * exact.samples[0, 0, 0])


def test_a_spiral_at_soc_scale_zero():
    """S13, V17: the NiI chain on a fully relativistic dataset at ``soc_scale = 0``, exact DOS moments.

    Measured 1.6e-12 of ``mu_0`` 963 (``probe_extra-nii.log``, 86 s, bypassed
    guard, the same ``kpm_moments``). Bound 1e-9.
    """
    from defuqumat.kpm.dos import kpm_moments
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    calc = fast._from_text(fast._text("nii-chain-spiral.in",
                                      (("ecutwfc = 34.0", "ecutwfc = 12.0"),)))
    assert calc.spiral and calc.system.lspinorb
    (h,) = fixed_density_hamiltonians(calc, calc.starting_density())
    weights = np.asarray(calc.system.kpoints.weights)
    spectra = fast._dense(calc, h)
    low = min(e[0] for e, _ in spectra)
    high = max(e[-1] for e, _ in spectra)
    centre, half = 0.5 * (low + high), 0.51 * (high - low)
    got = kpm_moments((h,), weights, centre, half, 24, trace="exact", k_batch=1)[0, 0]
    reference = fast._trace_reference(spectra, weights, centre, half, 24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.max(np.abs(got - reference)) < 1e-9 * reference[0]


@functools.lru_cache(maxsize=1)
def _chain_calculator():
    """``h-chain-spiral-offset.in`` (12 Ry, the atom at ``q . tau = 0.075``) and its SCF, as a Calculator.

    The atom of ``h-chain-spiral.in`` sits at the origin, where the turn by
    ``q . tau`` is a null; the Fable read of P206 moved it off the origin.
    """
    from defuqumat import Calculator

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_file(ROOT / "data" / "qe" / "h-chain-spiral-offset.in",
                                    ROOT / "data" / "pseudo", announce=False)
        calc.get_scf()
    return calc


def test_the_kpm_local_axes_are_get_pdos_axes():
    """S7, S8 (V8): ``get_kpm_pdos()``'s axes are ``get_pdos()``'s at the SCF, bit for bit.

    The facade end to end on a spiral at its SCF, the default ``spin_axis =
    "local"``, with ``result`` passed by ``get_kpm_pdos`` into ``local_axes``,
    the one computation ``get_pdos`` makes. Measured 0.0 on this cell by the
    Fable read (``review2/probe_scf_chain.log``, axes (0.890, -0.456, -5.3e-4),
    transverse part 1.0 of the axis); the bound is bit identity.
    """
    calc = _chain_calculator()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpm = calc.get_kpm_pdos(n_moments=64)
        bands = calc.get_pdos()
    assert kpm.spin_axis == "local" and bands.spin_axis == "local" and kpm.kept_z == ()
    np.testing.assert_array_equal(kpm.spin_axes, bands.spin_axes)
    assert np.linalg.norm(kpm.spin_axes[0, :2]) > 0.5  # a transverse axis, so the turn counts
    assert kpm.pdos.shape[:2] == (2, len(kpm.channels))


def test_the_kpm_charges_of_a_spiral_are_its_states_weights():
    """S5/S6 (V10): the KPM charge of each curve below a gap is P203's weight of the SCF states there.

    Along the local axis, the charge of the KPM PDOS below the gap at
    ``E* = -0.4426`` Ry (0.122 Ry wide, four levels below it) against
    ``sum_k w_k sum_{e_n < E*} W_+-`` with ``W_+-`` P203's route on the SCF's
    own states (``atomic_projections(components="spin")`` and
    ``resolve_spin_axis`` at the same axes). Measured by the Fable read at
    N = 4096 (``review2/probe_scf_chain.log``): 5.6e-6; the arms read the two
    rows exchanged 3.2e-3, the axes along z 1.6e-3, P203's other turn sign
    6.6e-4, no turn 1.7e-4, the laboratory axes as turned 1.7e-4. The bound
    5e-5 is nine times the agreement and below the weakest arm by more than
    three; the arm kept here is the rows exchanged.
    """
    from defuqumat.projwfc.projections import atomic_projections, calculation_channels
    from defuqumat.workflows.pdos import laboratory_to_turned, resolve_spin_axis

    calc = _chain_calculator()
    result = calc.get_scf()
    level = -0.4426
    eigenvalues = np.asarray(result.eigenvalues)
    assert np.min(np.abs(eigenvalues - level)) > 0.05  # a gap around the level
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpm = calc.get_kpm_pdos(n_moments=4096)
    charges = kpm.charges_at(level)  # (2, nproj)
    calculation = calc.calculation
    labels = [c for c in calculation_channels(calculation) if c.s_z > 0]
    below = (eigenvalues < level).astype(float)  # (nk, nbnd)
    k_weights = np.asarray(calculation.system.kpoints.weights)

    def charges_of(rule=None):
        components = atomic_projections(calculation, result.wavefunctions, components="spin",
                                        _wrong_rule=rule)
        weights, _, _ = resolve_spin_axis(
            components, labels, None, calculation.system.structure.nat, "local",
            spiral=True, axes=laboratory_to_turned(kpm.spin_axes, calculation))
        return np.einsum("k,skpb,kb->sp", k_weights, np.asarray(weights), below)

    reference = charges_of()
    assert np.max(np.abs(charges - reference)) < 5e-5
    assert np.max(np.abs(charges - reference[::-1])) > 1e-3
    # the rows exchanged would read the same at q . tau = 0, so it does not hold the turn;
    # P203's turn dropped does (the reviewer's 1.7e-4, the third Fable read of P206)
    assert np.max(np.abs(charges - charges_of("no-turn"))) > 1e-4


@pytest.mark.parametrize("dataset", ["h2", "si2"])
def test_the_spiral_pdos_is_its_supercell(dataset):
    """S9, V18: the z columns of every supercell atom are the spiral's, exact, one interval.

    Measured 1.4e-14 (h2) and 2.4e-14 (si2) of 1.0 (``probe_extra-pdos_supercell.log``,
    with the guard bypassed; the same ``atomic_orbitals`` and recursion the
    lifted route calls). Bound 1e-11. The other sense of the turn of the cross
    moment missed by 0.84 and 0.55 there; the cross moment is the fast V7.
    """
    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.traces import _given_moments
    from defuqumat.projwfc.projections import atomic_orbitals, calculation_channels
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    sp, sc, density, lab = _pair(dataset)
    (hs,) = fixed_density_hamiltonians(sp, density)
    (hc,) = fixed_density_hamiltonians(sc, lab)
    centre, half, _ = spectral_interval((hs, hc), k_batch=1)
    os_ = jnp.swapaxes(atomic_orbitals(sp), 1, 2)
    oc = jnp.swapaxes(atomic_orbitals(sc), 1, 2)
    spiral = _given_moments((hs,), os_, centre, half, 32,
                            np.asarray(sp.system.kpoints.weights), 1)[0]
    supercell = _given_moments((hc,), oc, centre, half, 32, np.ones(1), 1)[0]
    chs, chc = calculation_channels(sp), calculation_channels(sc)
    nat = sp.system.structure.nat
    worst = 0.0
    for index, c in enumerate(chc):
        home = next(i for i, d in enumerate(chs) if d.atom == c.atom % nat and d.wfc == c.wfc
                    and d.l == c.l and d.m == c.m and d.s_z == c.s_z)
        worst = max(worst, float(np.max(np.abs(supercell[index] - spiral[home]))))
    assert worst < 1e-11


def test_the_spiral_conductivity_moments_are_its_supercell():
    """S3, V13: exact two-index moments ``zz``, ``xx``, ``xz`` of si2 against its 4-cell, one interval.

    With projectors (Si.pz-vbc), so the projector velocity is in it and ``xx``
    sees ``q``. Measured 1.3e-10 (zz), 5.1e-11 (xx), 7.6e-13 (xz) of
    ``|mu_zz|`` 3.8e3 at N = 16 (``probe_supercell-si2.log``, the plan's probe
    with ``_kcart = spiral_kcart`` set by hand, which ``velocity_kcart`` now
    sets); both halves at ``k`` missed by 75.7 (zz) and 0.44 (xx), the halves
    exchanged by 303 and 1.75. Bound 1e-8 of ``|mu_zz|``, at ``k_batch = 1``.
    """
    import jax

    from defuqumat.kpm.bounds import spectral_interval
    from defuqumat.kpm.conductivity import conductivity_moments, velocity_tangents
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    sp, sc, density, lab = _pair("si2")
    (hs,) = fixed_density_hamiltonians(sp, density)
    (hc,) = fixed_density_hamiltonians(sc, lab)
    centre, half, _ = spectral_interval((hs, hc), k_batch=1)
    directions = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])]

    def moments_of(calc, h, weights):
        moving, tangents = velocity_tangents(calc, (h,), directions)
        mu, _, _ = conductivity_moments(h, moving[0], tuple(t[0] for t in tangents), centre,
                                        half, jax.random.PRNGKey(0), jnp.asarray(weights), 16,
                                        1, kind="exact", k_batch=1)
        return np.asarray(mu)

    ws = np.asarray(sp.system.kpoints.weights)
    spiral = 4.0 * moments_of(sp, hs, ws)
    supercell = moments_of(sc, hc, np.ones(1))
    scale = np.max(np.abs(supercell[0, 0]))
    assert np.max(np.abs(spiral - supercell)) < 1e-8 * scale


def test_the_conductivity_of_a_zero_spiral_is_the_plain_run():
    """S10, V14: ``run_kpm_conductivity`` at ``q = 0`` is the plain noncollinear run's, same seed.

    si2 at 6 Ry, the starting density. Not measured by the session that wrote
    it; expected bit-identical as the DOS and PDOS at ``q = 0`` are (V3, 0.0 in
    ``stage_checks-dos.log`` and ``-pdos.log``). A regression check, not a check
    of the spiral (at ``q = 0`` the rows coincide).
    """
    from defuqumat.kpm.conductivity import run_kpm_conductivity

    swaps = fast.CELLS["si2"][1]
    zero = fast._from_text(fast._text("h2-chain-spiral.in", swaps + (
        ("spiral_q(3) = 0.25", "spiral_q(3) = 0.0"),)))
    plain = fast._from_text(fast._text("h2-chain-spiral.in", swaps + (
        ("    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", ""),)))
    density = zero.starting_density()
    a, b = (run_kpm_conductivity(c.system, c.pseudos, density, calculation=c, n_moments=16,
                                 n_random=2, seed=1, fermi_energy=-0.2, control_variate=True)
            for c in (zero, plain))
    np.testing.assert_array_equal(a.moments, b.moments)
