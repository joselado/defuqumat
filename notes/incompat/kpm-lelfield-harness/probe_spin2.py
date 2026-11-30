"""P207 probe 5: nspin = 2 with equal channels, one term per channel. No SCF.

Usage: probe_spin2.py <worktree>

The dimer chain at nspin = 2, tot_magnetization = 0 (so nelup = neldw = 1, the regime
``require_a_berry_field_regime`` admits), a starting magnetization of 0.5 on the first atom so
that the two channels' Hamiltonians and states differ at the starting density. Each channel's
term is ``berry_field.term(states, spin, calculation)`` from that channel's dense states, as the
SCF loop builds it (``h_epsi_her_set``'s ``is``).

  A  exact moments of each channel's H + H_E against the dense matrix(ik);
  C  arms: the terms exchanged between the channels, and H_E dropped.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])

import jax.numpy as jnp  # noqa: E402

import defuqumat.kpm.dos as kdos  # noqa: E402
from defuqumat.kpm.bounds import spectral_interval  # noqa: E402
from defuqumat.workflows.nscf import fixed_density_hamiltonians  # noqa: E402

text = common.text_of(root, "h2-dimer-chain-lelfield.in", (
    ("nosym = .true.", "nosym = .true.\n    nspin = 2, tot_magnetization = 0,"
                       " starting_magnetization(1) = 0.5"),))
calc, system, pseudos = common.calculation_of(root, text)
field = calc.berry_field
nk = system.kpoints.nk
weights = np.asarray(system.kpoints.weights)
density = calc.starting_density()
hs = fixed_density_hamiltonians(calc, density)
print(common.stamp(), "nspin", system.nspin, "channels", len(hs), "nocc", field.nocc,
      "weights", weights.tolist(), flush=True)
states = []
for h in hs:
    u, e = common.dense_states(common.dense_blocks(h, nk), 4, h.ndim)
    states.append(u[0])
    print(common.stamp(), "channel levels k=0", np.round(e[0], 6).tolist(), flush=True)
wavefunctions = jnp.asarray(np.stack(states))  # (2, nk, nbnd, npwx)
terms = [field.term(wavefunctions, spin, calc) for spin in range(2)]
right = tuple(common.attach(h, t) for h, t in zip(hs, terms))
swapped = tuple(common.attach(h, t) for h, t in zip(hs, terms[::-1]))
centre, half, _ = spectral_interval(right, k_batch=None)
half *= 1.05
N = 40
route = kdos.kpm_moments(right, weights, centre, half, N, trace="exact", k_batch=None)
for spin in range(2):
    ref = common.dense_dos_moments(common.dense_blocks(right[spin], nk), weights, centre, half, N)
    arm_s = common.dense_dos_moments(common.dense_blocks(swapped[spin], nk), weights, centre,
                                     half, N)
    arm_0 = common.dense_dos_moments(common.dense_blocks(hs[spin], nk), weights, centre, half, N)
    common.report(f"A channel {spin}: exact moments vs dense", route[spin, 0], ref,
                  arms=[("terms exchanged", arm_s), ("H_E dropped", arm_0)])
print(common.stamp(), "done", flush=True)
