"""Stage 5, the gate of the chi0 check: the Goldstone residual of FeO with its U.

    run_gate.py [--kmesh N] [--nbnd B] [--ecut E] [--order af|fm] [--state b|c]

The a1g state (b) under nosym and noinv, a fixed-density solve with B bands, the static
transverse response at q = 0 on a sphere of E Ry, and goldstone_residual with the Hubbard
channel (and the plane waves alone, for scale). Writes gate_<tag>.json beside itself.
"""
import sys
import time

import numpy as np

from feo5 import HERE, dump, seeded
import jax.numpy as jnp
from defuqumat.tddft.spinchi0 import transverse_response
from defuqumat.tddft.spinkernel import exchange_field, goldstone_residual
from defuqumat.workflows.nscf import fixed_density_states

args = sys.argv[1:]


def opt(name, default, kind):
    if name in args:
        return kind(args[args.index(name) + 1])
    return default


k = opt("--kmesh", 2, int)
nbnd = opt("--nbnd", 40, int)
ecut = opt("--ecut", 60.0, float)
order = opt("--order", "af", str)
state = opt("--state", "b", str)
tag = f"{state}_{order}_k{k}_n{nbnd}_e{ecut:g}"
out = {"kmesh": k, "nbnd": nbnd, "ecut_response": ecut, "order": order, "state": state}
calc, seed = seeded((k,) * 3, state=state, nosym=True, noinv=True, order=order)
t0 = time.time()
scf = calc.get_scf(starting_ns=seed, max_iterations=300)
out["scf"] = {"energy": float(scf.total_energy), "converged": bool(scf.converged),
              "iterations": int(scf.iterations), "fermi": float(scf.fermi_energy),
              "wall": time.time() - t0, "nk": int(calc.system.kpoints.nk)}
print(out["scf"], flush=True)
t0 = time.time()
calculation, _, eig, wfc = fixed_density_states(calc.system, calc.pseudos, scf.density,
                                                nbnd=nbnd, ns=scf.ns, conv_thr=1e-10)
out["nscf_wall"] = time.time() - t0
t0 = time.time()
chi = transverse_response(calculation, wfc, eig, (0.0, 0.0, 0.0), np.array([0.0]),
                          ecut_response=ecut, broadening=0.0)
out["chi_wall"] = time.time() - t0
out["nm"] = int(chi.sphere.nm)
out["hubbard_pairs"] = len(chi.hubbard)
density = jnp.asarray(scf.density)
out["goldstone"] = goldstone_residual(chi, calculation, density, ns=np.asarray(scf.ns))
grid = np.asarray(calculation.basis.dense.grid)
miller = np.asarray(chi.sphere.miller) % grid


def plus(f):
    c = np.fft.fftn(f) / float(np.prod(grid))
    return np.conj(c[miller[:, 0], miller[:, 1], miller[:, 2]])


rho = np.asarray(scf.density)
target = plus(rho[0] - rho[1])
bxc = np.asarray(exchange_field(calculation, density))
nm = chi.sphere.nm
out["goldstone_planewaves_alone"] = float(
    np.linalg.norm(np.asarray(chi.x[0])[:nm, :nm] @ plus(bxc) - target) / np.linalg.norm(target))
print(out, flush=True)
dump(f"{HERE}/gate_{tag}.json", out)
