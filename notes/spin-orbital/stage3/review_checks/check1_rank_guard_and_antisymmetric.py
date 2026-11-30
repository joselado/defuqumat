"""Review check 1: a column that cancels to round-off, and the tau_i x tau_j claim.

Run from the worktree root with PYTHONPATH set to it:
    py1.sh notes/spin-orbital/stage3/review_checks/check1_rank_guard_and_antisymmetric.py
"""
import sys
import warnings

import numpy as np

import defuqumat
print("defuqumat:", defuqumat.__file__)
sys.path.insert(0, "tests/unit")
import test_mapping as T                                      # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis            # noqa: E402
from defuqumat.workflows.mapping import (BondTerm, MappingModel, MappingRankError,  # noqa: E402
                                         SpiralState, SupercellState, energy_mapping,
                                         suggest_states, supercell_cells)

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)

pair = T._system(T.PAIR)
basis = OrbitalBasis.build(pair, {0: 2, 1: 2}, {0: T.CUBIC, 1: T.CUBIC})
doublet = basis.doublets(0)[0]

print("\n== A. the in-plane A-A bond of the pair cell, bilinear orbital seeds ==")
bond = (0, 0, (1, -1, 0))
model = MappingModel(pair.cell, pair.structure, [0, 1], [BondTerm(bond, 0, (1, 1))],
                     basis=basis, doublet=doublet)
print("names     :", model.names)
print("vanishing :", model.vanishing)
print("dependent :", model.dependent)
print("star      :", model.invariants[0].bonds)


def column_table(model, states, label):
    a = model.design(states)
    print(f"  {label}: max |column| per invariant:",
          " ".join(f"{np.abs(a[:, k]).max():.3e}" for k in range(1, a.shape[1])))
    return a


# spirals: one label per sublattice, the same in every cell
spirals = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                       orbitals=rng.uniform(0, 6, 2), energy=rng.normal()) for _ in range(12)]
a_sp = column_table(model, spirals, "12 flat spirals")
# the antisymmetric combination cs - sc
names = list(model.names)
cs = next(k for k, n in enumerate(names) if "cos(th_i) sin(th_j)" in n)
sc = next((k for k, n in enumerate(names) if "sin(th_i) cos(th_j)" in n), None)
print("  kept cs index", cs, " kept sc index", sc)
if sc is not None:
    print("  cs - sc on spirals: max", np.abs(a_sp[:, cs] - a_sp[:, sc]).max(),
          " exact zeros:", int(np.sum(a_sp[:, cs] - a_sp[:, sc] == 0)), "of", len(spirals))

# period two along the bond direction (1,-1,0): supercell with vectors (1,-1,0)*2 ...
period2 = []
for m in ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 2, 0], [0, 0, 1]],
          [[1, 0, 0], [0, 1, 0], [0, 0, 2]], [[2, 0, 0], [1, 1, 0], [0, 0, 1]],
          [[2, 0, 0], [0, 2, 0], [0, 0, 1]], [[2, 0, 0], [0, 2, 0], [0, 0, 2]]):
    for _ in range(4):
        n = len(supercell_cells(m))
        period2.append(SupercellState(m, T._random_unit(rng, (n, 2)),
                                      orbitals=rng.uniform(0, 6, (n, 2)),
                                      energy=rng.normal() * n))
a_p2 = column_table(model, period2, "24 supercells of period <= 2 on every axis")
if sc is not None:
    diff = a_p2[:, cs] - a_p2[:, sc]
    print("  cs - sc on these: max", np.abs(diff).max(), " exact zeros:", int(np.sum(diff == 0)),
          "of", len(period2))

print("\n== B. does the rank guard fire when the antisymmetric direction is absent? ==")
for label, states in (("spirals only", spirals), ("period-2 supercells only", period2),
                      ("spirals + period-2", spirals + period2)):
    try:
        fit = energy_mapping(states, model=model)
        print(f"  {label}: NO refusal. condition = {fit.condition:.3e}; parameters =",
              np.array2string(fit.parameters, precision=3))
    except MappingRankError as e:
        print(f"  {label}: refused: {str(e)[:300]}")

print("\n== C. a model whose only orbital column is the antisymmetric one ==")
# keep order so that the antisymmetric seed is a single column: put ss, cc first (symmetric),
# then cs; sc is then dependent or kept.  Build the antisymmetric column by hand from two
# kept columns and test the singular values of the design.
for label, states in (("spirals only", spirals), ("period-2 supercells only", period2)):
    a = model.design(states)
    norms = np.linalg.norm(a, axis=0)
    s = np.linalg.svd(a / norms, compute_uv=False)
    print(f"  {label}: column norms", np.array2string(norms, precision=3),
          " singular values (scaled)", np.array2string(s, precision=3))

print("\n== D. tau_i x tau_j between two sublattices: pair 0-1 and FeO 2-3 ==")
for cellname, system, atoms, bonds in (
        ("pair", pair, (0, 1), [(0, 1, (0, 0, 0)), (0, 1, (-1, 0, 0))]),
        ("feo", T._system(T.FEO), (2, 3), [(2, 3, (0, 0, 0)), (2, 3, (-1, 0, 0))])):
    b = OrbitalBasis.build(system, {x: 2 for x in atoms}, {x: T.CUBIC for x in atoms})
    d = b.doublets(atoms[0])[0]
    for bnd in bonds:
        m = MappingModel(system.cell, system.structure, list(atoms),
                         [BondTerm(bnd, 0, (1, 1))], basis=b, doublet=d)
        sp = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                          orbitals=rng.uniform(0, 6, 2)) for _ in range(10)]
        a = m.design(sp)
        print(f"  {cellname} {bnd}: names {m.names[1:]}")
        print("     max |column| on 10 spirals:",
              " ".join(f"{np.abs(a[:, k]).max():.3e}" for k in range(1, a.shape[1])),
              " rank", np.linalg.matrix_rank(a), "of", a.shape[1])
        # antisymmetric part under exchange of the two labels: evaluate the row at swapped labels
        sw = [SpiralState(s.q, s.phases, orbitals=s.orbitals[::-1]) for s in sp]
        anti = a - m.design(sw)
        print("     row(labels) - row(labels swapped): max",
              " ".join(f"{np.abs(anti[:, k]).max():.3e}" for k in range(1, a.shape[1])))

print("\n== E. suggest_states with one orbital pattern per cell: is the antisymmetric column named? ==")
try:
    sug = suggest_states(model, max_cells=2, orbital_choices=(0.3, 1.9))
    print("  unreachable:", sug.unreachable)
    print("  picked", len(sug.states), "states; condition", sug.condition)
    rows = model.design(sug.states)
    print("  rank of picked rows:", np.linalg.matrix_rank(rows), "of", rows.shape[1],
          " singular values:", np.array2string(np.linalg.svd(rows, compute_uv=False), precision=3))
except Exception as e:                                         # noqa: BLE001
    print("  raised:", type(e).__name__, str(e)[:300])
