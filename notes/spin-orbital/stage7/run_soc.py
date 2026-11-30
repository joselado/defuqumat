"""Stage 7a: seeded spinor runs of FeO with spin-orbit coupling and U = 4.3 eV.

Usage: run_soc.py LABEL [--kmesh N] [--axis 111|1-10] [--from NPZ] [--ecut RY RHO]
       [--tag TAG] [--beta B] [--maxit N]

Labels (the minority electron of each Fe, along the atom's own spin axis):
  a1g     the a1g singlet (Stage 1 state b)
  egp     the real vector a of the t2g-derived doublet (Stage 1 state c)
  cplxP   tau^y of that doublet, the sign on each Fe chosen so that <L> of the
          seed is parallel to the atom's moment; the minority electron's spin is
          against the moment, so the shell's sum of l.s is -1/2 and the
          first-order spin-orbit energy lambda sum l.s is negative
  cplxA   the other sign on each Fe: <L> antiparallel to the moment
  cplxT   cplxP with phi turned by 10 degrees off tau^y (a tilted seed)
With --axis 1-10 the moment is along [1-10] and the cplx seeds take the tau^y
signs of the [111] run's cplxP, so <L> lies along the threefold axis, normal to
the moment. The orbital basis is always built on the [111] calculation (its
magnetic group keeps the threefold axis), and every run is read in it.
--from NPZ starts from the ns stored there (a warm start).
"""
import os
import resource
import sys
import time

import numpy as np

from so_common import (FE, HERE, feo_soc, orbital_basis, seed_vectors, minority_seed,
                       shell_moments, atom_axes, read_result, save_json)

args = sys.argv[1:]


def option(name, n=1, default=None):
    global args
    if name not in args:
        return default
    i = args.index(name)
    value = args[i + 1:i + 1 + n]
    args = args[:i] + args[i + 1 + n:]
    return value if n > 1 else value[0]


kmesh = int(option("--kmesh", default="2"))
axis = option("--axis", default="111")
start = option("--from")
ecut = option("--ecut", 2)
tag = option("--tag", default="")
beta = float(option("--beta", default="0.3"))
maxit = int(option("--maxit", default="300"))
label = args[0]
ecut_ry, ecutrho_ry = (30.0, 240.0) if ecut is None else (float(ecut[0]), float(ecut[1]))
name = f"k{kmesh}_{axis}_{label}{tag}"

t0 = time.time()
reference = feo_soc(kmesh=(1, 1, 1), axis="111", ecut_ry=ecut_ry, ecutrho_ry=ecutrho_ry)
basis = orbital_basis(reference)
ref_axes = atom_axes(reference)
print("basis multiplets Fe1:", [(m.index, m.dimension, m.name) for m in basis.multiplets[2]],
      "g_L:", basis.g_l[2], basis.g_l[3], flush=True)


def signs_parallel():
    """The tau^y sign on each Fe whose seed has <L> along the [111] run's own axis."""
    out = {}
    for atom in FE:
        dots = {}
        for s in (1, -1):
            vec = seed_vectors(basis, "cplx", sign_by_atom={a: s for a in FE})
            mom = shell_moments(minority_seed(reference, vec), reference.calculation.hubbard)
            dots[s] = float(np.dot(mom[atom]["L"], ref_axes[atom]))
        out[atom] = 1 if dots[1] > 0 else -1
        print(f"  Fe{atom - 1}: L.n of the seed for tau^y = +1: {dots[1]:+.4f}, "
              f"for -1: {dots[-1]:+.4f}", flush=True)
    return out


calc = feo_soc(kmesh=(kmesh,) * 3, axis=axis, ecut_ry=ecut_ry, ecutrho_ry=ecutrho_ry,
               beta=beta)
c = calc.calculation
assert not c.use_symmetry and abs(float(c.nelec) - 44.0) < 1e-9, (c.use_symmetry, c.nelec)
axes = atom_axes(calc)
setup = c.hubbard

if label.startswith("cplx"):
    par = signs_parallel()
    signs = par if label in ("cplxP", "cplxT") else {a: -s for a, s in par.items()}
else:
    signs = None

if start is not None:
    seed = np.load(start)["ns"]
    print(f"warm start from {start}", flush=True)
else:
    if label == "cplxT":
        from defuqumat.hubbard.orbitals import doublet_seed
        vec = {a: doublet_seed(basis, a, 0, np.pi / 2,
                               signs[a] * np.pi / 2 + np.radians(10.0)) for a in FE}
    else:
        vec = seed_vectors(basis, label[:4] if label.startswith("cplx") else label,
                           sign_by_atom=signs)
    seed = minority_seed(calc, vec)
seed_mom = shell_moments(seed, setup)
for atom in FE:
    n = axes[atom]
    print(f"seed Fe{atom - 1}: axis {np.round(n, 4).tolist()} L {np.round(seed_mom[atom]['L'], 4).tolist()} "
          f"L.n {np.dot(seed_mom[atom]['L'], n):+.4f} <L.S> {seed_mom[atom]['LdotS']:+.4f}",
          flush=True)
print(f"=== {name}: setup {time.time() - t0:.0f} s, nk {len(np.asarray(c.system.kpoints.weights))}, "
      f"cutoffs {ecut_ry}/{ecutrho_ry} Ry", flush=True)

t1 = time.time()
result = calc.get_scf(starting_ns=seed, max_iterations=maxit, verbose=True)
wall = time.time() - t1
rec = read_result(calc, result, basis, axes)
rec.update({"label": label, "kmesh": kmesh, "axis": axis, "from": start, "wall_s": wall,
            "cutoffs_Ry": [ecut_ry, ecutrho_ry], "mixing_beta": beta, "signs": signs,
            "seed_moments": seed_mom,
            "peak_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
print(f"{name}: E = {rec['energy_Ry']:.9f} Ry, {rec['iterations']} it, converged "
      f"{rec['converged']} ({rec['accuracy']:.1e}), gap {rec['gap']['gap_eV']:.3f} eV, "
      f"wall {wall:.0f} s, peak RSS {rec['peak_rss_MB']:.0f} MB", flush=True)
for atom in FE:
    r = rec["atoms"][atom]
    print(f"  Fe{atom - 1}: S {np.round(r['S'], 4).tolist()} L {np.round(r['L'], 4).tolist()} "
          f"L.n {r['L_along_own_axis']:+.4f} S.n {r['S_along_own_axis']:+.4f} "
          f"<L.S> {r['LdotS']:+.4f} Lz(tm) {r['Lz_from_tensor_moment']} "
          f"tau_min {np.round(r['minority']['tau_egp'], 4).tolist()} "
          f"fill_min {np.round(r['minority']['fillings'], 3).tolist()} "
          f"dist {rec['ns_distance_from_start'].get(atom)}", flush=True)
os.makedirs(f"{HERE}/runs", exist_ok=True)
save_json(f"{HERE}/runs/{name}.json", rec)
np.savez(f"{HERE}/runs/{name}.npz", ns=np.asarray(result.ns), seed=np.asarray(seed),
         eigenvalues=np.asarray(result.eigenvalues), energy=float(result.total_energy))
print("done", flush=True)
