"""Arms of the prototype solver against the dense reference: steps, error, residual, vector leak."""
from common import *
from functools import partial
import davidson_proto as dp

NS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "14,16,24").split(",")]
BS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,2,4,8").split(",")]
TAG = sys.argv[4] if len(sys.argv) > 4 else "b"
calc = calculator(NSCF)
density = np.load(HERE / f"density-{ECUT:g}.npy")
calculation, ham = path_hamiltonian(calc, density)
ref = np.load(HERE / f"exact-{ECUT:g}.npz") if (HERE / f"exact-{ECUT:g}.npz").exists() else None
nelec = calculation.nelec


@partial(jax.jit, static_argnames=("nbnd",))
def run(ham, ik, nbnd, ethr, decide, rthr):
    return dp.davidson_eigensolver(ham, ik, nbnd, None, ethr=ethr, return_steps=True,
                                   decide=decide, rthr=rthr, narrow=True)


@jax.jit
def residuals(ham, ik, e, psi):
    r = ham.apply(psi, ik) - e[:, None] * psi
    return jnp.sqrt(jnp.sum(jnp.abs(r) ** 2, axis=1))


def measure(ik, n, e, psi):
    rn = np.asarray(residuals(ham, ik, e, psi))[:n]
    out = dict(rmax=float(rn.max()))
    if ref is not None:
        lam, vec = ref["vals"][ik], ref["vecs"][ik]
        err = np.abs(np.asarray(e)[:n] - lam[:n])
        ov = np.abs(vec.conj() @ np.asarray(psi)[:n].T) ** 2      # (NREF, n)
        leak = np.array([1.0 - ov[np.abs(lam - lam[i]) < 1e-6, i].sum() for i in range(n)])
        out.update(err=float(err.max()), leak=float(np.sqrt(np.clip(leak, 0, None).max())),
                   ratio=float((err / np.maximum(rn ** 2, 1e-300)).max()))
    return out


import os
KRUN = [int(x) for x in os.environ.get("KRUN", "0,1,2,3").split(",")]
record = {}
t00 = time.time()
for n in NS:
    for b in BS:
        ns = n + b
        decide = jnp.arange(ns) < n
        for conv in (1e-6, 1e-10):
            ethr = fixed_density_ethr(conv, nelec)
            loose = max(5 * ethr, 1e-5)
            arms = {"de": (np.inf, np.inf)}                       # buffers at inf, |de| only
            arms["de+r(1e-2)"] = (np.inf, np.sqrt(ethr * 1e-2))   # + residual at the exit
            arms["de+r(1e-1)"] = (np.inf, np.sqrt(ethr * 1e-1))
            if b:
                arms["loose,de"] = (loose, np.inf)                # buffers expanded to loose, not deciding
            for name, (ebuf, rthr) in arms.items():
                if name not in os.environ.get("ARMS", name): continue
                vec = jnp.asarray([ethr] * n + [ebuf] * b)
                rows = []
                t = time.time()
                for ik in KRUN:
                    e, psi, steps, uns = run(ham, ik, ns, vec, decide, jnp.asarray(rthr))
                    m = measure(ik, n, e, psi)
                    m.update(steps=int(steps), uns=int(uns))
                    rows.append(m)
                key = f"N{n}+{b} c{conv:.0e} {name}"
                record[key] = rows
                def col(k, f="{:.0e}"):
                    return " ".join(f.format(r[k]) for r in rows) if k in rows[0] else "-"
                print(f"{key:28s} steps {col('steps','{:3d}')} | uns {col('uns','{:d}')} | err {col('err')} | "
                      f"rmax {col('rmax')} | leak {col('leak')} | {time.time()-t:5.1f}s", flush=True)
json.dump(record, open(HERE / f"stage_{TAG}-{ECUT:g}.json", "w"))
print("total", time.time() - t00)
