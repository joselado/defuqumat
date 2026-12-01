"""The chi0 check of the force theorem on FeO (Stage 5), run F of the design.

FeO a1g with its U under ``nosym`` and ``noinv``, 2x2x2, ``nbnd = 40``,
``ecut_response = 60`` Ry: the Goldstone residual of the ultrasoft response with the Hubbard
channel is the gate of the check (0.0156 against 0.02), the site energies of the two routes
agree (-927.40 and -930.41 mRy), and the row sum of the site field over the whole field is
``-M_a`` to the Goldstone residual (918.95 against 927.40 mRy). The numbers are
``notes/spin-orbital/stage5/runs/chi0_k2_n40_e60_r1.json`` (``run_chi0.py``, D22, one core).
The Wannier side runs at 2x2x2 with its bounds lifted: at this mesh its ``eta_2`` is 0.125 eV,
which the default bound refuses, and its bonds are not bonds of the crystal.

At ``q = (0, 0, 1/4)`` of a 4x4x4 mesh, with ``a != b``, ``exchange_from_response`` is pinned
against ``runs/chi0_k4_n40_e60_r1.json``: ``X_12 = 6.9172 - 6.9173i`` meV, the phase
``exp(-i pi/4)`` that inversion about Fe1 requires (``X_12(q) = exp(-2 pi i (q1 + q2 + q3))
conj(X_12(q))``, ``notes/spin-orbital/stage5/REVIEW.md``), and ``6.9172 + 6.9173i`` without
the conjugation. On the 2x2x2 mesh no point sees the conjugation: every ``X_12`` there is
real or a zero of symmetry.

Slow: one SCF, a 40-band solve, one static response at q = 0 and two Wannier runs, about 3
minutes on one D22 core; and the 4x4x4 point, one SCF (114 s), a 40-band solve and one
response (281 s) in the run file, about 8 minutes more on one D22 core. Its peak memory
was not recorded; the 2x2x2 state stays alive beside it.
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import defuqumat  # noqa: F401
from defuqumat.units import RY_TO_EV

pytestmark = [pytest.mark.slow, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
STAGE5 = ROOT / "notes" / "spin-orbital" / "stage5" / "runs"


@pytest.fixture(scope="module")
def feo_whole_grid():
    sys.path.insert(0, str(STAGE5))
    from feo5 import seeded

    calc, seed = seeded((2, 2, 2), state="b", nosym=True, noinv=True)
    result = calc.get_scf(starting_ns=seed, max_iterations=100)
    assert result.converged
    return calc, result


def test_the_gate_the_site_energies_and_the_row_sum(feo_whole_grid):
    from defuqumat.tddft.siteexchange import site_energies, site_vectors
    from defuqumat.tddft.spinchi0 import transverse_response
    from defuqumat.tddft.spinkernel import exchange_field, goldstone_residual, hubbard_field
    from defuqumat.workflows.nscf import fixed_density_states

    calc, result = feo_whole_grid
    calculation, _, eig, wfc = fixed_density_states(calc.system, calc.pseudos, result.density,
                                                    nbnd=40, ns=result.ns, conv_thr=1e-10)
    chi = transverse_response(calculation, wfc, eig, (0.0, 0.0, 0.0), np.array([0.0]),
                              ecut_response=60.0, broadening=0.0)
    density = jnp.asarray(result.density)
    ns = np.asarray(result.ns)
    assert goldstone_residual(chi, calculation, density, ns=ns) < 0.02

    sites = [2, 3]
    energies = site_energies(calculation, density, sites, ns=ns, chi0=chi)
    beta = site_vectors(calculation, density, chi, (0.0, 0.0, 0.0), sites, ns=ns)
    grid = np.asarray(calculation.basis.dense.grid)
    miller = np.asarray(chi.sphere.miller) % grid
    field = np.conj(np.fft.fftn(np.asarray(exchange_field(calculation, density)))
                    / float(np.prod(grid)))[miller[:, 0], miller[:, 1], miller[:, 2]]
    full = np.concatenate([field, np.asarray(hubbard_field(calculation, ns, chi))])
    volume = float(calculation.system.cell.volume)
    row = -volume * np.conj(np.conj(beta) @ np.asarray(chi.x[0]) @ full)
    assert np.all(np.abs(row.imag) < 1e-8)
    assert np.allclose(row.real, -energies, rtol=0.02)

    ef = float(result.fermi_energy) * RY_TO_EV
    w = calc.get_exchange(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], num_bands=24,
                          dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                          engine_options=dict(num_iter=0, dis_num_iter=0, guiding_centres=True),
                          band_check_points=0, max_band_distance=None, vertex="onsite")
    assert np.allclose(w.site_energy, energies, rtol=0.01)


@pytest.fixture(scope="module")
def feo_mesh4():
    sys.path.insert(0, str(STAGE5))
    from feo5 import seeded

    calc, seed = seeded((4, 4, 4), state="b", nosym=True, noinv=True)
    result = calc.get_scf(starting_ns=seed, max_iterations=300)
    assert result.converged
    return calc, result


def test_the_conjugation_and_the_site_phase_at_a_quarter(feo_mesh4):
    """``X_12`` at ``q = (0, 0, 1/4)``: the value of the run file, the phase ``exp(-i pi/4)``
    of inversion (6e-6 in the run file; without the site phase ``exp(i q.(tau_a + d_a))``
    the value turns by pi/4 and misses it), and the complex conjugate without the
    conjugation."""
    from defuqumat.tddft.siteexchange import exchange_from_response, site_vectors
    from defuqumat.tddft.spinchi0 import transverse_response
    from defuqumat.workflows.nscf import fixed_density_states

    calc, result = feo_mesh4
    calculation, _, eig, wfc = fixed_density_states(calc.system, calc.pseudos, result.density,
                                                    nbnd=40, ns=result.ns, conv_thr=1e-10)
    q = (0.0, 0.0, 0.25)
    chi = transverse_response(calculation, wfc, eig, q, np.array([0.0]), ecut_response=60.0,
                              broadening=0.0)
    beta = site_vectors(calculation, jnp.asarray(result.density), chi, q, [2, 3],
                        ns=np.asarray(result.ns))
    volume = float(calculation.system.cell.volume)
    mev = RY_TO_EV * 1e3
    x = exchange_from_response(chi, beta, volume)[0, 1] * mev
    plain = exchange_from_response(chi, beta, volume, conjugate=False)[0, 1] * mev
    assert abs(x - (6.917215 - 6.917254j)) < 0.05
    assert abs(x + 1j * np.conj(x)) < 1e-3 * abs(x)          # X_12 = -i conj(X_12)
    assert abs(plain - np.conj(x)) < 1e-12 * abs(x)
    assert abs(plain - x) > abs(x)
