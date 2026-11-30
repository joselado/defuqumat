"""P207 executor harness, S3 (V9): the stochastic trace with the variate stays unbiased under the field.

Usage: exec_v9.py <worktree>

h2c at its starting density, the stand-in result the dense eigenvectors of H (as the fast
tests build it), at the lifted commit with no patch: ``run_kpm_dos(result=...)`` with
``control_variate="auto"``, R = 4, N = 40, for 8 seeds, each against
``run_kpm_dos(trace="exact")`` at the same seed, so on the same interval. Over the 32
samples, per moment n = 1..39: |mean - exact| / standard error. Times each seed's call.
"""
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

root = common.setup(sys.argv[1])

import jax.numpy as jnp  # noqa: E402

from defuqumat.kpm.dos import run_kpm_dos  # noqa: E402
from defuqumat.kpm.moments import live_mask  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

text = common.text_of(root, "h2-dimer-chain-lelfield.in")
calc, system, pseudos = common.calculation_of(root, text)
density = calc.starting_density()
(h,) = fixed_density_hamiltonians(calc, density)
nk = system.kpoints.nk
mask = np.asarray(live_mask(h))
states = np.zeros((1, nk, 4, h.ndim), complex)
for ik in range(nk):
    live = mask[ik]
    w, v = np.linalg.eigh(np.asarray(h.matrix(ik))[np.ix_(live, live)])
    states[0, ik][:, live] = v[:, :4].T
stand_in = types.SimpleNamespace(wavefunctions=jnp.asarray(states))
deviations = []
samples_all, exact_all = [], []
for seed in range(8):
    t0 = time.time()
    noisy = run_kpm_dos(system, pseudos, density, calculation=calc, result=stand_in, n_moments=40,
                        n_random=4, seed=seed, control_variate="auto", fermi_energy=0.0)
    took = time.time() - t0
    exact = run_kpm_dos(system, pseudos, density, calculation=calc, result=stand_in,
                        n_moments=40, trace="exact", seed=seed, control_variate=False,
                        fermi_energy=0.0)
    assert abs(noisy.centre - exact.centre) < 1e-14 and abs(noisy.half_width
                                                            - exact.half_width) < 1e-14
    samples_all.append(noisy.samples[0] - exact.samples[0, 0][None])
    print(common.stamp(), f"seed {seed}: stochastic call {took:.1f} s, mu_0 per sample "
          f"{np.round(noisy.samples[0, :, 0], 2).tolist()} against {exact.samples[0, 0, 0]:.2f}",
          flush=True)
d = np.concatenate(samples_all)  # (32, N)
mean = d.mean(axis=0)
se = d.std(axis=0, ddof=1) / np.sqrt(d.shape[0])
z = np.abs(mean[1:]) / se[1:]
print(common.stamp(), f"V9 over {d.shape[0]} samples: max |mean - exact| / se over n = 1..39 "
      f"{z.max():.2f} (at n = {int(np.argmax(z)) + 1}), mean {z.mean():.2f}; mu_0 deviation "
      f"{mean[0]:.2e} +- {se[0]:.2e}", flush=True)
print(common.stamp(), "done", flush=True)
