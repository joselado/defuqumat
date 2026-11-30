"""The supercell check of the plan, on random models: the k-space formula against the mixed
second difference of the energy of the Born-von Karman supercell with two onsite exchange
blocks turned. The model has three atoms (3, 2 and 2 orbitals, the last a ligand), complex
H(R), onsite exchange blocks that are not multiples of the identity, and a small spin
splitting on the ligand and between the sites, which stay along z.

Cases: an insulator with step occupations; the same with a Gaussian smearing; a metal with
each smearing of the code (Gaussian, Methfessel-Paxton, cold, Fermi-Dirac); and a model where
the down channel is the up channel with two atoms exchanged, so that every pair (n, n) at
q = 0 is degenerate, as in an antiferromagnet.

Also printed: what the internal energy gives in place of the free energy, what the formula
gives without the df/de limit, J_ab(R) against J_ba(-R), and the imaginary part.
"""
import sys

import numpy as np

import defuqumat
from model import (exchange_q, exchange_r, fermi_level, free_energy, mesh_points,
                   mixed_second_difference, random_model, supercell, bloch)

print("defuqumat from", defuqumat.__file__)
rng = np.random.default_rng(20261130)
DIV = (3, 2, 2)
ATOMS = [3, 2, 2]


def run(label, h, slices, nelec, sigma, ngauss, pairs, thetas=(0.08, 0.04, 0.02)):
    kpts, grid = mesh_points(DIV)
    nk = len(kpts)
    hk = bloch(h, kpts)
    e_all = np.concatenate([np.linalg.eigvalsh(hk[0]).ravel(), np.linalg.eigvalsh(hk[1]).ravel()])
    mu = fermi_level(e_all, nelec * nk, sigma, ngauss)
    gap = np.sort(e_all)[int(nelec * nk)] - np.sort(e_all)[int(nelec * nk) - 1]
    x, kpts, grid = exchange_q(h, DIV, slices[:2], mu, sigma, ngauss)
    j = exchange_r(x, kpts, grid)
    x_nolimit, _, _ = exchange_q(h, DIV, slices[:2], mu, sigma, ngauss, degenerate=False)
    j_nolimit = exchange_r(x_nolimit, kpts, grid)
    hsc, grid = supercell(h, DIV)
    nw = sum(ATOMS)
    index = {tuple(g): i for i, g in enumerate(grid)}
    print(f"\n== {label}: nelec/cell {nelec}, sigma {sigma}, ngauss {ngauss}, mu {mu:.4f}, "
          f"gap at the count {gap:.4f}")
    print(f"   max |Im J(R)| {np.abs(j.imag).max():.2e}   max |J_ab(R) - J_ba(-R)| "
          f"{max(abs(j[index[tuple(g)], a, b] - j[index[tuple((-g) % np.array(DIV))], b, a]) for g in grid for a in range(2) for b in range(2)):.2e}")
    for (a, b, r) in pairs:
        ir = index[tuple(np.array(r) % np.array(DIV))]
        site1 = np.arange(slices[a].start, slices[a].stop)
        site2 = ir * nw + np.arange(slices[b].start, slices[b].stop)
        formula = j[ir, a, b].real
        row = [f"   J_{a}{b}{tuple(r)}: formula {formula:+.9f}"]
        for kind, tag in (("free", "F at fixed N"), ("internal", "internal at fixed N")):
            diffs = [-mixed_second_difference(
                hsc, site1, site2, th,
                lambda e, kind=kind: free_energy(e, nelec * nk, sigma, ngauss, kind=kind))
                for th in thetas]
            errs = [d - formula for d in diffs]
            row.append(f"\n      {tag:20s} " + "  ".join(f"{d:+.9f}" for d in diffs)
                       + "\n      " + " " * 20 + " errors " + "  ".join(f"{e:+.2e}" for e in errs)
                       + (f"  ratios {errs[0]/errs[1]:.2f} {errs[1]/errs[2]:.2f}"
                          if abs(errs[2]) > 1e-13 else ""))
        diffs = [-mixed_second_difference(
            hsc, site1, site2, th,
            lambda e: free_energy(e, nelec * nk, sigma, ngauss, mu=mu)) for th in thetas]
        row.append(f"\n      {'grand potential, mu':20s} " + "  ".join(f"{d:+.9f}" for d in diffs))
        row.append(f"\n      formula without the df/de limit {j_nolimit[ir, a, b].real:+.9f}")
        print("".join(row))
    sys.stdout.flush()


PAIRS = [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0)), (0, 1, (1, 1, 0)), (1, 1, (0, 0, 1)), (1, 0, (2, 1, 1))]

h, slices = random_model(rng, ATOMS, DIV, split=[3.0, 2.5, 0.2])
# 5 of the 14 spin-orbitals per cell filled: the up states of the two magnetic atoms
run("insulator, step occupations", h, slices, 5, None, 0, PAIRS)
run("insulator, Gaussian smearing", h, slices, 5, 0.05, 0, PAIRS[:2])
for ngauss, name in ((0, "Gaussian"), (1, "Methfessel-Paxton"), (-1, "cold"), (-99, "Fermi-Dirac")):
    run(f"metal, {name}", h, slices, 3.5, 0.15, ngauss, PAIRS[:3])

# The antiferromagnet-like model: two magnetic atoms of 2 orbitals, H_dn = P H_up P with P
# the exchange of the two atoms. Every eigenvalue of the up channel is one of the down channel.
ATOMS = [2, 2, 2]
hup, slices = random_model(rng, ATOMS, DIV, split=[3.0, -3.0, 0.0], offsite_split=0.0)
perm = np.array([2, 3, 0, 1, 4, 5])
h = [hup[0], {r: m[np.ix_(perm, perm)] for r, m in hup[0].items()}]
run("antiferromagnet-like metal, Gaussian", h, slices, 2.5, 0.2, 0, PAIRS[:3])
run("antiferromagnet-like metal, cold", h, slices, 2.5, 0.2, -1, PAIRS[:3])
