"""Review check 5: what a fit returns when a column is zero only to round-off.

FeO, collinear states of the primitive cell with one orbital angle per iron, energies from
a hand model E = E0 - J x n_b, with x = e_Fe1 . e_Fe2. The term (e.e) tau on the nearest
bonds sums to (e.e) sum_k cos(theta + 2 pi k / 3) = 0 on such states, to round-off.
"""
import sys
import warnings

import numpy as np

import defuqumat
print("defuqumat:", defuqumat.__file__)
sys.path.insert(0, "tests/unit")
import test_mapping as T                                      # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis            # noqa: E402
from defuqumat.workflows import mapping                        # noqa: E402
from defuqumat.workflows.mapping import (BondTerm, MappingModel, MappingRankError,  # noqa: E402
                                         SpiralState, SupercellState, energy_mapping,
                                         suggest_states)

warnings.simplefilter("ignore")
np.set_printoptions(linewidth=170)
rng = np.random.default_rng(4)
feo = T._system(T.FEO)
basis = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: T.CUBIC, 3: T.CUBIC})
doublet = basis.doublets(2)[0]
nn = (2, 3, (-1, 0, 0))
terms = [BondTerm(nn, 1), BondTerm(nn, 1, (1, 0)), BondTerm(nn, 1, (0, 1))]
model = MappingModel(feo.cell, feo.structure, [2, 3], terms, basis=basis, doublet=doublet)
print("columns:", model.names)
e0, j = -5.0, 0.004
states = []
for signs in ((1, 1), (1, -1)):
    for _ in range(4):
        th = rng.uniform(0, 2 * np.pi, 2)
        x = signs[0] * signs[1]
        states.append(SupercellState.collinear(np.eye(3), [signs], orbitals=[th],
                                               energy=e0 - 6 * j * x + 1e-6 * rng.normal()))
design = model.design(states)
print("design:\n", design)
fit = energy_mapping(states, model=model)
print("accepted. parameters:", fit.parameters)
print("errors    :", fit.errors)
print("condition :", fit.condition)
print("loo errors:", fit.loo_errors, " unpredictable:", fit.unpredictable)
print("column norms:", np.linalg.norm(design, axis=0))
print("what the fit should say: the two orbital columns are zero on every state")
# how large must the residue be to pass the cut of lstsq (eps * max(M, N) * largest s)?
y = np.array([s.energy for s in states])
for factor in (1, 10, 30, 100, 1000):
    scaled = design.copy()
    scaled[:, 2:] *= factor
    solution, _, rank, singular = np.linalg.lstsq(scaled, y, rcond=None)
    print(f"  residue x {factor:5d}: norms {np.linalg.norm(scaled[:, 2]):.1e}, "
          f"{np.linalg.norm(scaled[:, 3]):.1e}; lstsq rank {rank}; coefficients of the two "
          f"columns {solution[2]:+.3e}, {solution[3]:+.3e}")
exact = design.copy()
exact[:, 2:] = 0.0
print("the same design with the two columns set to exactly zero:",
      mapping._null_relations(exact, model.names))

# the same through suggest_states: one orbital pattern, primitive cell and doubled cells
sug = suggest_states(model, max_cells=2, orbitals=[0.4, 1.7])
print("\nsuggest_states(orbitals=[0.4, 1.7]): unreachable =", sug.unreachable)
print("   picked", len(sug.states), "states, condition", sug.condition)
rows = model.design(sug.states)
print("   their rows:\n", rows)

# spirals: tau_i tau_j on the in-plane bond, the relation that the refusal names
inplane = (2, 2, (1, -1, 0))
model2 = MappingModel(feo.cell, feo.structure, [2, 3], [BondTerm(inplane, 0, (1, 1))],
                      basis=basis, doublet=doublet)
spirals = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                       orbitals=rng.uniform(0, 6, 2), energy=rng.normal()) for _ in range(10)]
d2 = model2.design(spirals)
print("\ncolumns:", model2.names)
print("column norms on 10 spirals:", np.linalg.norm(d2, axis=0))
print("max |cc column + 3/2|:", np.abs(d2[:, 1] + 1.5).max(), " max |cs column|:",
      np.abs(d2[:, 2]).max())
for trial in range(3):
    sp = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                      orbitals=rng.uniform(0, 6, 2), energy=rng.normal()) for _ in range(10)]
    try:
        energy_mapping(sp, model=model2)
        print("  accepted")
    except MappingRankError as error:
        print("  refusal:", str(error)[:260])
