"""Stage 7a, step 1: does a spinor FeO run with spin-orbit coupling, a U and a seeded
ns set up? No SCF. Prints the regime, the basis, the seeds and <L> of each seed."""
import resource
import sys
import time

import numpy as np

from so_common import (FE, NELEC, AXES, feo_soc, orbital_basis, seed_vectors, minority_seed,
                       shell_moments, atom_axes, angular_matrices)

t0 = time.time()
lmat = angular_matrices()
# CONVENTIONS.md (iv): (|xz> + i|yz>)/sqrt2 has L_z = +1; Y1 = -xz, Y2 = -yz.
v = -np.array([0, 1, 1j, 0, 0]) / np.sqrt(2)
rho_T = np.outer(np.conj(v), v)                   # ns_block_from_orbitals: conj(v) v^T
print("check L_z of (xz + i yz)/sqrt2 by the elementwise rule:",
      np.round(np.sum(rho_T * lmat[2]).real, 12), flush=True)

for axis in ("111", "1-10"):
    calc = feo_soc(axis=axis)
    c = calc.calculation
    print(f"=== axis {axis}: noncolin {c.noncolin}, lspinorb {getattr(c.system, 'lspinorb', None)}, "
          f"domag {c.system.domag}, use_symmetry {c.use_symmetry}, nelec {float(c.nelec)}, "
          f"nk {len(np.asarray(c.system.kpoints.weights))}, nbnd {c.nbnd}, "
          f"functional {c.functional.name}", flush=True)
    setup = c.hubbard
    print("hubbard atoms", setup.atoms, "ldims", setup.ldims, "noncolin", setup.noncolin,
          flush=True)
    print("ns symmetry in force:", c.hubbard_symmetry is not None, flush=True)
    axes = atom_axes(calc)
    print("atom axes from starting_ns:", {a: np.round(x, 6).tolist() for a, x in axes.items()},
          flush=True)
    basis = orbital_basis(calc)
    print("multiplets of Fe1:", [(m.index, m.dimension, m.name) for m in basis.multiplets[2]],
          flush=True)
    print("g_L of Fe1, Fe2 doublets:", basis.g_l[2], basis.g_l[3], flush=True)
    print("frame turn axis Fe1:", basis.frames[2].turn_axis, "Fe2:", basis.frames[3].turn_axis,
          flush=True)
    for kind, signs in (("a1g", None), ("egp", None), ("cplx", {2: 1, 3: 1}),
                        ("cplx", {2: -1, 3: -1}), ("cplx", {2: 1, 3: -1}),
                        ("cplx", {2: -1, 3: 1})):
        vec = seed_vectors(basis, kind, sign_by_atom=signs)
        ns = minority_seed(calc, vec)
        mom = shell_moments(ns, setup)
        from defuqumat.hubbard.orbitals import seed_residual
        line = []
        for a in FE:
            n = axes[a]
            line.append(f"Fe{a - 1}: L={np.round(mom[a]['L'], 4).tolist()} "
                        f"L.n={np.dot(mom[a]['L'], n):+.4f} S.n={np.dot(mom[a]['S'], n):+.4f} "
                        f"<L.S>={mom[a]['LdotS']:+.4f} n_d={mom[a]['n_d']:.3f}")
        print(f"seed {kind} {signs}: " + " | ".join(line)
              + f"  residual {seed_residual(c, ns):.2e}", flush=True)
    from defuqumat.hubbard.orbitals import orbital_order
    vec = seed_vectors(basis, "cplx", sign_by_atom={2: 1, 3: 1})
    ns = minority_seed(calc, vec)
    oo = orbital_order(ns, setup, basis)
    for a in FE:
        print(f"seed cplx(+,+) Fe{a - 1} minority tau_egp", np.round(oo[a]["minority"].tau[0], 6),
              "axis", np.round(oo[a]["minority"].axis, 6), flush=True)

print(f"setup and seeds: {time.time() - t0:.0f} s, peak RSS "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB", flush=True)
