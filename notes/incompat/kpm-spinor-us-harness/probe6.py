"""Probe 6 of kpm-spinor-us (P205): the spin trace, the variate, the k chunk, and DFT+U (D5).

Run through tools/local/py1.sh with PYTHONPATH=<worktree>:

    probe6.py spin|variate|chunk|hubbard

* ``spin``: V7 on ``si-nc-mag`` (the test cell, two k-points): the exact spin
  moments of ``run_kpm_dos(spin_resolved=True)`` against ``<x_n|sigma_i S|x_n>`` of
  ``eigh(H, S)``, and the control ``<x_n|sigma_i|x_n>`` without ``S``; and on
  ``pt-soc`` the per-state gap between ``<y|sigma|y>`` and ``<x|sigma S|x>`` that D3
  refuses.
* ``variate``: V8, the control variate on the spinor operator, 8 seeds of 32 vectors,
  against the exact trace; the control is the correction drawn with another seed's
  key, which is biased.
* ``chunk``: V9, ``spinor_overlap_powers`` at ``k_batch = 1`` against ``None``, and the
  exact moments of the two.
* ``hubbard``: D5, the wiring of DFT+U: an augmented spinor with a Hubbard U at the
  starting density and ``starting_ns``, the wrapper's exact moments against
  ``eigh(matrix_by_application, S)``; ``matrix`` with the Hubbard term removed as the
  control. Two cells: ``ni-ldau-noncol.in`` (scalar relativistic) and
  ``fe-kind1-noncol.in`` (fully relativistic, ``lda_plus_u_kind = 1``), both at low
  cutoff and on two k-points, chosen for cost.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

ROOT = Path(defuqumat.__file__).parents[1]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
import test_kpm_spinor_augmented as t  # noqa: E402

from defuqumat.kpm import kpm_moments  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.overlap import spinor_overlap_powers, symmetrized  # noqa: E402


def spin():
    from defuqumat.kpm.dos import run_kpm_dos

    calc, calculation, _, density, becsum = t._cell("si-nc-mag")
    dos = run_kpm_dos(calc.system, calc.pseudos, density, calculation=calculation,
                      becsum=becsum, n_moments=t.N_MOMENTS, trace="exact",
                      spin_resolved=True, control_variate=False, fermi_energy=0.5)
    reference = t._dense_spin_moments("si-nc-mag", dos.centre, dos.half_width)
    bare = t._dense_spin_moments("si-nc-mag", dos.centre, dos.half_width, with_overlap=False)
    scale = np.abs(reference).max()
    print(f"V7 si-nc-mag: largest spin moment {scale:.3e}; spin_moments against "
          f"<x|sigma S|x> {np.abs(dos.spin_moments - reference).max() / scale:.2e}; control "
          f"<x|sigma|x> {np.abs(bare - reference).max() / scale:.2e}; per axis mu_0 "
          f"{reference[:, 0].round(6)}", flush=True)
    for name in ("pt-soc",):
        worst = 0.0
        for live, s, _, _, vectors in t._dense(name):
            values, basis = np.linalg.eigh(s)
            root = (basis * np.sqrt(values)) @ basis.conj().T
            y = root @ vectors
            for axis in range(3):
                a = np.real(np.einsum("in,in->n", y.conj(), t._sigma(axis, y)))
                b = np.real(np.einsum("in,in->n", vectors.conj(), t._sigma(axis, s @ vectors)))
                worst = max(worst, np.abs(a - b).max())
        print(f"   {name}: max_n,i |<y|sigma_i|y> - <x|sigma_i S|x>| {worst:.2e} (why D3 refuses)",
              flush=True)


def variate():
    """V8: four arms on the same random vectors, 8 seeds of 32: the plain trace, the variate,
    the variate's correction drawn on another seed's key (still unbiased, since the Ritz block
    does not depend on the key, but it no longer cancels this sample's noise), and the
    projection subtracted without its mean added back (biased: the control)."""
    from defuqumat.kpm.control import FILTER_CUT, FILTER_DEGREE, control_corrections
    from defuqumat.projwfc.projections import atomic_orbitals

    _, calculation, hamiltonian, _, _ = t._cell("si-nc-mag")
    wrapped = symmetrized((hamiltonian,))
    weights = np.asarray(calculation.system.kpoints.weights)
    centre, half, _ = spectral_interval(wrapped)
    exact = kpm_moments(wrapped, weights, centre, half, t.N_MOMENTS, trace="exact")[0, 0]
    cut = max(d[3][7] for d in t._dense("si-nc-mag")) + FILTER_CUT
    orbitals = jnp.swapaxes(atomic_orbitals(calculation), 1, 2)
    n = np.arange(t.N_MOMENTS)
    arms = {"plain": [], "variate": [], "variate on another seed's key": [],
            "control: mean not added back": []}
    for seed in range(8):
        plain = kpm_moments(wrapped, weights, centre, half, t.N_MOMENTS, n_random=32, seed=seed)[0]

        def correction(key_seed):
            key = jax.random.fold_in(jax.random.PRNGKey(key_seed), 0)
            return control_corrections(wrapped[0], orbitals, key, centre, half, t.N_MOMENTS, 32,
                                       weights, cut, FILTER_DEGREE)

        total, values = correction(seed)
        x = np.clip((values - centre) / half, -1.0, 1.0)  # (nk, r)
        mean = sum(w * np.cos(n[None, :] * np.arccos(xk)[:, None]).sum(axis=0)
                   for w, xk in zip(weights, x))
        arms["plain"].append(plain)
        arms["variate"].append(plain + total)
        arms["variate on another seed's key"].append(plain + correction(seed + 100)[0])
        arms["control: mean not added back"].append(plain + total - mean[None, :])
    reference_error = None
    for label, samples in arms.items():
        samples = np.concatenate(samples)
        spread = samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])
        window = spread > 1e-9 * np.abs(exact).max()
        z = np.abs(samples.mean(axis=0) - exact)[window] / spread[window]
        error = np.median(spread[window])
        reference_error = reference_error or error
        print(f"V8 {label}: {samples.shape[0]} samples, max z {z.max():.2f}, median standard "
              f"error {error:.3e} ({error / reference_error:.2f} of the plain trace's)", flush=True)


def chunk():
    _, calculation, hamiltonian, _, _ = t._cell("pt-soc")
    whole = spinor_overlap_powers(hamiltonian, -0.5, k_batch=None)
    chunked = spinor_overlap_powers(hamiltonian, -0.5, k_batch=1)
    gap = max(np.abs(np.asarray(a) - np.asarray(b)).max() for a, b in zip(whole, chunked))
    weights = np.asarray(calculation.system.kpoints.weights)
    a = symmetrized((hamiltonian,), k_batch=None)
    b = symmetrized((hamiltonian,), k_batch=1)
    centre, half, _ = spectral_interval(a)
    ma = kpm_moments(a, weights, centre, half, t.N_MOMENTS, trace="exact", k_batch=None)
    mb = kpm_moments(b, weights, centre, half, t.N_MOMENTS, trace="exact", k_batch=1)
    print(f"V9 pt-soc: factors k_batch=1 against None {gap:.2e}; exact moments "
          f"{np.abs(ma - mb).max() / ma[0, 0, 0]:.2e} of mu_0", flush=True)


HUBBARD_CELLS = {
    "ni-ldau-noncol": ("ni-ldau-noncol.in", {"ecutwfc = 25.0": "ecutwfc = 15.0",
                                             "ecutrho = 200.0": "ecutrho = 120.0",
                                             "4 4 4 0 0 0": "2 1 1 1 1 1",
                                             "noncolin = .true.":
                                                 "noncolin = .true., nosym = .true., noinv = .true.",
                                             "angle1(1) = 0.0": "angle1(1) = 60.0"}),
    "fe-kind1-noncol": ("fe-kind1-noncol.in", {"ecutwfc=35.0": "ecutwfc=15.0",
                                               "ecutrho=280.0": "ecutrho=120.0",
                                               "4 4 4 1 1 1": "2 1 1 1 1 1",
                                               "nosym=.true.": "nosym=.true., noinv=.true."}),
}


def hubbard():
    from defuqumat import Calculator
    from defuqumat.workflows.nscf import fixed_density_hamiltonians

    for name, (case, edits) in HUBBARD_CELLS.items():
        t0 = time.time()
        text = (ROOT / "tests" / "data" / "qe" / case).read_text()
        for old, new in edits.items():
            assert old in text, (case, old)
            text = text.replace(old, new)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = Calculator.from_text(text, t.PSEUDO, announce=False)
        calculation = calc.calculation
        density = calculation.starting_density()
        becsum = calculation.starting_becsum() if calculation.is_paw else ()
        h = fixed_density_hamiltonians(calculation, density, ns=calculation.starting_ns(),
                                       becsum=becsum)[0]
        assert h.hubbard is not None and h.has_overlap, name
        import equinox as eqx

        no_u = eqx.tree_at(lambda x: x.hubbard, h, None, is_leaf=lambda x: x is None)
        assert no_u.hubbard is None
        qq = np.asarray(h.qq)
        mask = np.asarray(h.mask)
        weights = np.asarray(calculation.system.kpoints.weights)
        spectra, bare_spectra = [], []
        for ik in range(mask.shape[0]):
            live = np.concatenate([mask[ik], mask[ik]])
            eye = jnp.eye(h.ndim, dtype=h.dtype)
            s = np.asarray(h.apply_s(eye, ik)).T[np.ix_(live, live)]
            full = np.asarray(h.matrix_by_application(ik))[np.ix_(live, live)]
            bare = np.asarray(no_u.matrix(ik))[np.ix_(live, live)]
            spectra.append(scipy.linalg.eigh(full, s, eigvals_only=True))
            bare_spectra.append(scipy.linalg.eigh(bare, s, eigvals_only=True))
        wrapped = symmetrized((h,))
        centre, half, _ = spectral_interval(wrapped)
        moments = kpm_moments(wrapped, weights, centre, half, t.N_MOMENTS, trace="exact")[0, 0]

        def reference(values_per_k):
            return sum(w * t._chebyshev(v, centre, half).sum(axis=0)
                       for v, w in zip(values_per_k, weights))

        exact, without = reference(spectra), reference(bare_spectra)
        print(f"V11 {name}: nk {mask.shape[0]}, npwx {h.npwx}, max|qq_so[0,1]| "
              f"{np.abs(qq[0, 1]).max():.2e}, nspin_mag {h.nspin_mag}: exact moments against "
              f"eigh(matrix_by_application, S) {np.abs(moments - exact).max() / exact[0]:.2e} of "
              f"mu_0; control, eigh(matrix, S) without the Hubbard term "
              f"{np.abs(moments - without).max() / exact[0]:.2e} ({time.time() - t0:.1f} s)",
              flush=True)


def twice():
    """V6: the nonmagnetic scalar-relativistic Si2 as a spinor against the collinear run of P171."""
    _, _, spinor, _, _ = t._cell("si-nc")
    _, collinear_calculation, collinear, _, _ = t._cell("si-collinear")
    scalar_wrapped = symmetrized((collinear,))
    centre, half, _ = spectral_interval(scalar_wrapped)
    scalar = kpm_moments(scalar_wrapped, np.asarray(collinear_calculation.system.kpoints.weights),
                         centre, half, t.N_MOMENTS, trace="exact")[0, 0]
    double = kpm_moments(symmetrized((spinor,)), np.asarray(t._cell("si-nc")[1].system.kpoints.weights),
                         centre, half, t.N_MOMENTS, trace="exact")[0, 0]
    print(f"V6 si-nc against si-collinear (the weights halved): "
          f"{np.abs(double - scalar).max() / scalar[0]:.2e} of mu_0", flush=True)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        {"spin": spin, "variate": variate, "chunk": chunk, "hubbard": hubbard,
         "twice": twice}[part]()
