"""SCF at a low cutoff, its Davidson history, and the dense reference at four path points."""
from common import *
import scipy.linalg

t0 = time.time()
calc = calculator(NSCF)
scf = calc.get_scf()
print(f"SCF nbnd={NSCF} converged={scf.converged} it={scf.iterations} {time.time()-t0:.0f}s", flush=True)
hist = [(h.get("davidson_iterations"), h.get("davidson_unconverged")) for h in scf.history]
print("history (davidson steps, unconverged):", hist, flush=True)
np.save(HERE / f"density-{ECUT:g}.npy", np.asarray(scf.density))
calculation, ham = path_hamiltonian(calc, scf.density)
print("npwx", ham.npwx, "npw", np.asarray(calculation.basis.planewaves.npw), "nelec", calculation.nelec, flush=True)
vals, vecs = [], []
for ik in range(ham.nk):
    t = time.time()
    m = np.asarray(ham.matrix(ik))
    mask = np.asarray(ham.state_mask[ik])
    idx = np.flatnonzero(mask)
    w, v = scipy.linalg.eigh(m[np.ix_(idx, idx)], subset_by_index=[0, NREF - 1])
    full = np.zeros((NREF, m.shape[0]), complex)
    full[:, idx] = v.T
    vals.append(w); vecs.append(full)
    print(f"dense k{ik}: {time.time()-t:.1f}s  e[12:26] =", np.round(w[12:26], 5), flush=True)
np.savez(HERE / f"exact-{ECUT:g}.npz", vals=np.array(vals), vecs=np.array(vecs))
json.dump({"scf_history_nbnd24": hist}, open(HERE / f"scf-{ECUT:g}.json", "w"))
print("done", time.time() - t0)
