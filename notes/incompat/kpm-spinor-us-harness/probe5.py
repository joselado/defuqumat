"""Probe 5 of kpm-spinor-us (P205): the numbers of the record, measured through the package.

Run through tools/local/py1.sh with PYTHONPATH=<worktree>:

    probe5.py <mesh> <cell> [<cell> ...]     mesh "2x2x2" (the plan's), "2x1x1" (the first tests') or "3x1x1" (the tests')

For each cell, at the starting density (no SCF): V1 (``S`` from the factors against
the unsymmetrised ``apply_s``), V2 (``S^(-1/2) S^(-1/2) S v = v``), the exact
moments of the wrapper against ``eigh(H, S)`` with the true ``qq_so`` and with every
wrong metric of the plan (each a ``qq_so`` put on the Hamiltonian with
``eqx.tree_at``, so the package builds it), ``S = 1``, and the PDOS moments of
``run_kpm_pdos`` against ``atomic_projections`` on the dense states, the sum rule,
and the control start ``S^(1/2) chi``. The cells are the test module's.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(defuqumat.__file__).parents[1] / "tests" / "unit"))
import test_kpm_spinor_augmented as t  # noqa: E402

from defuqumat.kpm import kpm_moments  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.kpm.overlap import (  # noqa: E402
    apply_spinor_power, spinor_overlap_powers, symmetrized,
)

MESHES = {"2x2x2": "2 2 2 0 0 0", "2x1x1": "2 1 1 1 1 1", "3x1x1": "3 1 1 0 0 0"}


def wrong_metrics(hamiltonian):
    """The controls of the plan, each as a ``qq_so`` the package takes as it is."""
    qq = np.asarray(hamiltonian.qq)
    nkb = qq.shape[-1]
    zero = np.zeros_like(qq[0, 0])
    trace = 0.5 * (qq[0, 0] + qq[1, 1])
    out = {
        "off-diagonal spin blocks zeroed (m2)": np.array([[qq[0, 0], zero], [zero, qq[1, 1]]]),
        "spin trace on both components": np.array([[trace, zero], [zero, trace]]),
        "spin indices swapped (m3b)": qq.transpose(1, 0, 2, 3),
        "channel indices swapped (m3c)": qq.transpose(0, 1, 3, 2),
        # Q = qq_so.reshape(2 nkb, 2 nkb), no transpose (m3), written back in the layout
        "Q without the transpose (m3)": qq.reshape(2 * nkb, 2 * nkb).reshape(
            2, nkb, 2, nkb).transpose(0, 2, 1, 3),
    }
    scalar = hamiltonian.projectors.qq
    if scalar is not None:
        scalar = np.asarray(scalar)
        out["projectors.qq on both components (m1)"] = np.array([[scalar, zero], [zero, scalar]])
    return out


def run(name):
    t0 = time.time()
    calc, calculation, hamiltonian, density, becsum = t._cell(name)
    dense = t._dense(name)
    qq = np.asarray(hamiltonian.qq)
    print(f"\n=== {name}: nk {len(dense)}, npwx {hamiltonian.npwx}, "
          f"nkb {qq.shape[-1]}, nspin_mag {hamiltonian.nspin_mag}", flush=True)
    print(f"  qq_so: max|[0,1]| {np.abs(qq[0, 1]).max():.3e}, "
          f"max|[0,0]-[1,1]| {np.abs(qq[0, 0] - qq[1, 1]).max():.3e}", flush=True)
    mask = np.asarray(hamiltonian.mask)
    basis, shifted = spinor_overlap_powers(hamiltonian, 1.0)
    wrapped = symmetrized((hamiltonian,))
    rng = np.random.default_rng(0)
    v1 = v2 = 0.0
    for ik, (live, s, _, _, _) in enumerate(dense):
        eye = jnp.eye(hamiltonian.ndim, dtype=hamiltonian.dtype)
        rebuilt = np.asarray(apply_spinor_power(basis[ik], shifted[ik], eye, mask[ik])).T
        v1 = max(v1, np.abs(rebuilt[np.ix_(live, live)] - s).max())
        v = np.where(live, rng.normal(size=live.size) + 1j * rng.normal(size=live.size), 0.0)
        sv = np.zeros_like(v)
        sv[live] = s @ v[live]
        back = wrapped[0].half_inverse(wrapped[0].half_inverse(jnp.asarray(sv), ik), ik)
        v2 = max(v2, np.abs(np.asarray(back) - v).max() / np.abs(v).max())
    print(f"  V1 S from the factors against apply_s: {v1:.2e}", flush=True)
    print(f"  V2 S^(-1/2) S^(-1/2) S v - v: {v2:.2e}", flush=True)

    weights = np.asarray(calculation.system.kpoints.weights)
    centre, half, _ = spectral_interval(wrapped)
    exact = t._exact_reference(name, centre, half)
    moments = kpm_moments(wrapped, weights, centre, half, t.N_MOMENTS, trace="exact")[0, 0]
    agreement = np.abs(moments - exact).max() / exact[0]
    print(f"  V3/V4 exact moments against eigh(H, S), true qq_so: {agreement:.2e} of mu_0",
          flush=True)
    for label, wrong in wrong_metrics(hamiltonian).items():
        try:
            other = symmetrized((t._with_qq(hamiltonian, wrong),))
        except ValueError as error:
            print(f"    control {label}: refused, {str(error)[:110]}", flush=True)
            continue
        if np.abs(wrong - qq).max() == 0.0:
            print(f"    control {label}: the true metric on this cell", flush=True)
            continue
        # on the wrong operator's own interval, since its spectrum can leave the true one
        own_centre, own_half, _ = spectral_interval(other)
        own_half = max(own_half, half + abs(own_centre - centre))
        own_exact = t._exact_reference(name, own_centre, own_half)
        miss = kpm_moments(other, weights, own_centre, own_half, t.N_MOMENTS, trace="exact")[0, 0]
        miss = np.abs(miss - own_exact).max() / own_exact[0]
        print(f"    control {label}: {miss:.2e} of mu_0 ({miss / agreement:.1e} times)",
              flush=True)
    # S = 1: the same H with qq removed (H itself does not read qq; kpm_moments refuses an
    # unwrapped augmented Hamiltonian since the review of P205)
    bare = eqx.tree_at(lambda h: h.qq, hamiltonian, None, is_leaf=lambda x: x is None)
    plain = kpm_moments((bare,), weights, centre, half, t.N_MOMENTS, trace="exact")[0, 0]
    print(f"    control S = 1: {np.abs(plain - exact).max() / exact[0]:.2e} of mu_0", flush=True)

    from defuqumat.kpm.traces import _given_moments, run_kpm_pdos
    from defuqumat.projwfc.projections import atomic_orbitals, atomic_projections

    nbnd = max(d[3].size for d in dense)
    padded = np.zeros((1, len(dense), nbnd, hamiltonian.ndim), dtype=hamiltonian.dtype)
    for ik, (live, _, _, _, vectors) in enumerate(dense):
        padded[0, ik, :vectors.shape[1]][:, live] = vectors.T
    for projectors in ("ortho-atomic", "norm-atomic", "atomic"):
        pdos = run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calculation,
                            becsum=becsum, n_moments=t.N_MOMENTS, projectors=projectors)
        projected = np.asarray(atomic_projections(calculation, jnp.asarray(padded), projectors,
                                                  symmetrize=False))[0]
        reference = 0.0
        for ik, (_, _, _, values, _) in enumerate(dense):
            reference = reference + weights[ik] * projected[ik][:, :values.size] @ t._chebyshev(
                values, pdos.centre, pdos.half_width)
        scale = np.abs(reference).max()
        line = (f"  V5 PDOS [{projectors}] ({pdos.moments.shape[1]} orbitals): moments against "
                f"atomic_projections {np.abs(pdos.moments[0] - reference).max() / scale:.2e} of "
                f"the largest; mu_0 - sum_k w_k in [{(pdos.moments[0][:, 0] - weights.sum()).min():.2e}, "
                f"{(pdos.moments[0][:, 0] - weights.sum()).max():.2e}]")
        if projectors == "ortho-atomic":
            chi = jnp.swapaxes(atomic_orbitals(calculation, projectors), 1, 2)
            up_basis, up_shifted = spinor_overlap_powers(hamiltonian, 0.5)
            raised = jnp.stack([apply_spinor_power(up_basis[ik], up_shifted[ik], chi[ik], mask[ik])
                                for ik in range(len(dense))])
            wrong = _given_moments(wrapped, raised, pdos.centre, pdos.half_width, t.N_MOMENTS,
                                   weights, None)[0]
            line += (f"; control start S^(1/2) chi {np.abs(wrong - reference).max() / scale:.2e}, "
                     f"its mu_0 in [{wrong[:, 0].min():.3f}, {wrong[:, 0].max():.3f}]")
        print(line, flush=True)
    print(f"  ({time.time() - t0:.1f} s)", flush=True)
    jax.clear_caches()


if __name__ == "__main__":
    mesh = sys.argv[1]
    t.CELLS = t.cells(MESHES[mesh])
    print(f"mesh {mesh}: K_POINTS automatic {MESHES[mesh]}", flush=True)
    for name in sys.argv[2:]:
        run(name)
