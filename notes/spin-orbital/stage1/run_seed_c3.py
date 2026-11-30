"""Stage 1.0: the seed vectors used, against the convention read (CONVENTIONS.md
section iii), and the residual of each seed under the threefold rotations about
[111] and under the full group. No SCF."""
import numpy as np

from feo_common import (feo, seed_ns, d_matrices, site_operations, full_group_symmetrizer,
                        group_residual, load_orbitals)

np.set_printoptions(precision=5, suppress=True)
orb = load_orbitals()
conv = {"a1g": np.array([0, -1, -1, 0, 1]) / np.sqrt(3),
        "egp": np.array([0, 0.40825, 0.40825, 0, 0.81650]),
        "egp_b": np.array([0, 0.70711, -0.70711, 0, 0]),
        "eg": np.array([1.0, 0, 0, 0, 0]), "eg_b": np.array([0, 0, 0, 1.0, 0])}
for name, v in conv.items():
    print(f"{name:6s} used {orb[name]}  |<used|conventions>| = {abs(orb[name] @ v):.6f}")

calc = feo()
d, r = d_matrices(calc)
ops = site_operations(calc, calc.calculation.hubbard.atoms[0])
c3 = [s for s in ops if np.linalg.det(r[s]) > 0
      and abs(np.trace(r[s]) - 0.0) < 1e-8]          # proper rotation by 120 deg
print("C3 operations about [111]:", c3)
sym = full_group_symmetrizer(calc)
seeds = {"a none": np.asarray(calc.calculation.starting_ns()),
         "b a1g": seed_ns(calc, orb["a1g"]), "c eg'": seed_ns(calc, orb["egp"]),
         "d eg": seed_ns(calc, orb["eg"])}
for name, ns in seeds.items():
    res = []
    for s in c3:
        # every slot is fixed by the site operations; rotate both m indices
        turned = np.einsum("ik,zakl,jl->zaij", d[s], ns, d[s])
        res.append(float(np.linalg.norm(turned - ns)))
    print(f"seed {name:8s}: |C3 ns - ns| = {np.round(res, 15).tolist()}   "
          f"full-group residual per Fe = {np.round(group_residual(sym, ns), 6).tolist()}")
