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
