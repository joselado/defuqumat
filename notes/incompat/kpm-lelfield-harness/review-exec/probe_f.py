"""Review probe F (P207, second read): two trap checks on the attachment.

Usage: probe_f.py <worktree>

1. A second call compiles nothing: ``run_kpm_pdos`` and ``run_kpm_dos`` (stochastic, with
   the control variate) on h2c with ``result=``, three times with different states of the
   same shapes; the count of JAX compilations logged in each call (``jax_log_compiles``).
2. Rule D4: ``H_E`` does not move when the occupied block is rotated by a random unitary
   at every k-point. Trigonal selenium with spin-orbit coupling, 18 occupied spinor bands.
"""
import logging
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(HERE))
import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(root) in defuqumat.__file__

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import fast_head as fast  # noqa: E402

fast.ROOT = root / "tests"
fast.PSEUDO = fast.ROOT / "data" / "pseudo"
fast.QE = fast.ROOT / "data" / "qe"

from defuqumat.kpm.dos import run_kpm_dos, with_berry_terms  # noqa: E402
from defuqumat.kpm.traces import run_kpm_pdos  # noqa: E402

T0 = time.time()


class Counter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if "ompil" in record.getMessage():
            self.count += 1


counter = Counter()
logging.getLogger("jax").addHandler(counter)
logging.getLogger("jax").setLevel(logging.WARNING)
jax.config.update("jax_log_compiles", True)

calc, density, (h,), stand_in = fast._cell("h2c")
rng = np.random.default_rng(0)
base = np.asarray(stand_in.wavefunctions)
for call in range(3):
    phases = np.exp(2j * np.pi * rng.random(base.shape[:3]))[..., None]
    given = types.SimpleNamespace(wavefunctions=jnp.asarray(base * phases))
    counter.count = 0
    run_kpm_pdos(calc.system, calc.pseudos, density, calculation=calc, result=given,
                 n_moments=40, fermi_energy=0.0)
    pdos = counter.count
    counter.count = 0
    run_kpm_dos(calc.system, calc.pseudos, density, calculation=calc, result=given,
                n_moments=40, n_random=2, seed=call, fermi_energy=0.0)
    print(f"[t={time.time() - T0:.0f}s] 1. call {call + 1}: compilations logged, run_kpm_pdos "
          f"{pdos}, run_kpm_dos (stochastic, variate) {counter.count}", flush=True)
jax.config.update("jax_log_compiles", False)

calc, density, h, stand_in = fast._selenium()
nocc = calc.berry_field.occupied()
states = np.asarray(stand_in.wavefunctions)
rotated = states.copy()
for ik in range(states.shape[1]):
    u, _ = np.linalg.qr(rng.normal(size=(nocc, nocc)) + 1j * rng.normal(size=(nocc, nocc)))
    rotated[0, ik, :nocc] = u @ states[0, ik, :nocc]
(a,) = with_berry_terms(calc, (h,), stand_in)
(b,) = with_berry_terms(calc, (h,), types.SimpleNamespace(wavefunctions=jnp.asarray(rotated)))
nk = calc.system.kpoints.nk
gap = max(fast._gap(a.berry.matrix(ik), b.berry.matrix(ik)) for ik in range(nk))
scale = max(float(np.abs(np.asarray(a.berry.matrix(ik))).max()) for ik in range(nk))
moved = fast._gap(states[0, :, :nocc], rotated[0, :, :nocc])
print(f"[t={time.time() - T0:.0f}s] 2. selenium, nocc {nocc}: |H_E(u U) - H_E(u)| {gap:.3e} of "
      f"max |H_E| {scale:.3e}, the states moved by {moved:.3e}", flush=True)
print("done", flush=True)
