"""Probe 7 of kpm-spinor-us (P205): V10, the platinum PDOS through the package, at two conv_thr.

Run through tools/local/py1.sh with PYTHONPATH=<worktree>. ``tests/data/qe/pt-soc-nosym.in``
(30/250 Ry, 2x2x2 whole grid, ``nosym``, ``Pt.rel-pz-n-rrkjus.UPF``, ``lspinorb``), whose
projections are held to ``projwfc.x`` by ``tests/regression/test_spinor_pdos.py``.
``calc.get_kpm_pdos(n_moments=N)`` against the SCF's own projections,
``sum_k w_k sum_{n <= nbnd} |<chi|psi_n>|^2 T_n(e_n')``, read through the same Jackson
factors (``kpm.dos._evaluate`` on both sets of moments), in the window below the lowest
empty band less five kernel widths, at N = 500 and 1000, for ``conv_thr`` 1e-8 (the file's)
and 1e-10. The control is the start ``S^(1/2) chi`` (P171 to P203's rule, here with the
spinor ``S^(1/2)``) on the same operator.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from defuqumat import Calculator  # noqa: E402
from defuqumat.kpm.dos import _evaluate  # noqa: E402
from defuqumat.kpm.kernels import get_kernel  # noqa: E402
from defuqumat.projwfc.projections import atomic_orbitals, atomic_projections  # noqa: E402

ROOT = Path(defuqumat.__file__).parents[1]


def measure(conv_thr):
    t0 = time.time()
    text = (ROOT / "tests/data/qe/pt-soc-nosym.in").read_text()
    assert "conv_thr = 1.0e-8" in text
    text = text.replace("conv_thr = 1.0e-8", f"conv_thr = {conv_thr:.1e}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_text(text, ROOT / "tests/data/pseudo", announce=False)
        scf = calc.get_scf()
    calculation = calc.calculation
    weights = np.asarray(calculation.system.kpoints.weights)
    states = np.asarray(scf.wavefunctions)
    states = states.reshape((1,) + states.shape[-3:])
    projections = np.asarray(atomic_projections(calculation, states, symmetrize=False))[0]
    eigenvalues = np.asarray(scf.eigenvalues).reshape(projections.shape[0], -1)
    occupations = np.asarray(scf.occupations).reshape(eigenvalues.shape)
    per_band = np.abs(occupations).max(axis=0)
    n_occ = int(np.count_nonzero(per_band > 1e-3 * per_band.max()))
    edge = float(eigenvalues[:, n_occ:].min())
    fermi = float(scf.fermi_energy)
    print(f"\nconv_thr {conv_thr:.0e}: SCF {time.time() - t0:.1f} s, E_F {fermi:.6f} Ry, lowest "
          f"empty band {edge:.4f} Ry, weights sum {weights.sum():.3f}", flush=True)
    for n_moments in (500, 1000):
        t1 = time.time()
        pdos = calc.get_kpm_pdos(n_moments=n_moments)
        wall = time.time() - t1
        centre, half = pdos.centre, pdos.half_width
        n = np.arange(n_moments)
        bands = sum(w * projections[ik] @ np.cos(
            n[None, :] * np.arccos(np.clip((eigenvalues[ik] - centre) / half, -1, 1))[:, None])
            for ik, w in enumerate(weights))
        width = float(half * get_kernel("jackson").width_at(n_moments, (fermi - centre) / half))
        energies = np.arange(pdos.energies[0], edge, 0.002)
        window = energies <= edge - 5 * width
        dk, ck = _evaluate(pdos.moments[0], "jackson", n_moments, centre, half, energies)
        db, cb = _evaluate(bands, "jackson", n_moments, centre, half, energies)
        peak = dk.sum(0)[window].max()
        ie = np.searchsorted(energies, fermi)
        line = (f"  N = {n_moments} (HWHM at E_F {width:.4f} Ry, window to {edge - 5 * width:.4f} "
                f"Ry, call {wall:.1f} s): mu_0 in [{pdos.moments[0][:, 0].min():.12f}, "
                f"{pdos.moments[0][:, 0].max():.12f}]; total curve against the SCF's projections "
                f"{np.abs(dk.sum(0) - db.sum(0))[window].max() / peak:.3e} of the peak; worst "
                f"orbital {np.abs(dk - db)[:, window].max() / np.abs(dk[:, window]).max():.3e} of "
                f"its peak; count below E_F {ck[:, ie].sum():.6f} against {cb[:, ie].sum():.6f}")
        if n_moments == 500 and conv_thr == 1e-8:
            from defuqumat.kpm.dos import kpm_setup
            from defuqumat.kpm.overlap import apply_spinor_power, spinor_overlap_powers
            from defuqumat.kpm.traces import _given_moments

            _, hamiltonians, batch = kpm_setup(calc.system, calc.pseudos, scf.density,
                                               calculation=calculation, becsum=scf.becsum,
                                               symmetrize=True)
            h = hamiltonians[0].hamiltonian
            chi = jnp.swapaxes(atomic_orbitals(calculation), 1, 2)
            up, shifted = spinor_overlap_powers(h, 0.5)
            mask = np.asarray(h.mask)
            raised = jnp.stack([apply_spinor_power(up[ik], shifted[ik], chi[ik], mask[ik])
                                for ik in range(mask.shape[0])])
            wrong = _given_moments(hamiltonians, raised, centre, half, n_moments, weights,
                                   batch)[0]
            dw, cw = _evaluate(wrong, "jackson", n_moments, centre, half, energies)
            line += (f"; control S^(1/2) chi: {np.abs(dw.sum(0) - db.sum(0))[window].max() / peak:.3e} "
                     f"of the peak, count {cw[:, ie].sum():.6f}")
        print(line, flush=True)
    jax.clear_caches()


if __name__ == "__main__":
    for conv_thr in (1e-8, 1e-10):
        measure(conv_thr)
