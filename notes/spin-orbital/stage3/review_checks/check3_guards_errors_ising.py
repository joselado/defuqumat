"""Review check 3: guards, errors, the Ising count, the cluster, closure.

A. a column that is zero only to round-off: does the refusal fire, and what does it name?
B. the parameter errors against a Monte Carlo, and slope_sigma given alone.
C. the four-state Ising count by hand, and the null relation of the four states.
D. unrelated Ising labels: the term (e_i.e_j)(s_i + s_j), J(++) != J(--).
E. the test cluster: repeated pairs, shell multiplicities against a larger reach.
F. a stated set of operations that is not a group.
G. tau_i x tau_j between two sublattices under a subgroup that allows it, on a flat spiral.
"""
import itertools
import sys
import warnings

import numpy as np

import defuqumat
print("defuqumat:", defuqumat.__file__)
sys.path.insert(0, "tests/unit")
import test_mapping as T                                      # noqa: E402
from defuqumat.hubbard.orbitals import OrbitalBasis            # noqa: E402
from defuqumat.system.symmetry import Symmetries               # noqa: E402
from defuqumat.workflows import mapping                        # noqa: E402
from defuqumat.workflows.mapping import (BondTerm, MappingModel, MappingRankError,  # noqa: E402
                                         SiteTerm, SpiralState, SupercellState,
                                         energy_mapping, suggest_states)

warnings.simplefilter("ignore")
rng = np.random.default_rng(1)
np.set_printoptions(linewidth=160)

# ------------------------------------------------------------------------------------
print("\n== A. columns that vanish to round-off ==")
a = np.column_stack([np.ones(8), rng.normal(size=8), 1e-16 * rng.normal(size=8)])
print("  _null_relations on [1, random, 1e-16 * random]:",
      mapping._null_relations(a, ("offset", "x", "noise")), " _condition:", mapping._condition(a))

for cellname in ("feo", "pair"):
    if cellname == "feo":
        system, atoms, inplane, nn = T._system(T.FEO), [2, 3], (2, 2, (1, -1, 0)), (2, 3, (-1, 0, 0))
    else:
        system, atoms, inplane, nn = T._system(T.PAIR), [0, 1], (0, 0, (1, -1, 0)), (0, 1, (-1, 0, 0))
    basis = OrbitalBasis.build(system, {x: 2 for x in atoms}, {x: T.CUBIC for x in atoms})
    doublet = basis.doublets(atoms[0])[0]
    # collinear states of the primitive cell (F and AF between the sublattices), each with
    # one orbital angle per atom: what a first set of DFT runs looks like.
    states = []
    for signs in ((1, 1), (1, -1)):
        for _ in range(6):
            th = rng.uniform(0, 2 * np.pi, 2)
            states.append(SupercellState.collinear(np.eye(3), [signs], orbitals=[th],
                                                   energy=rng.normal()))
    for label, terms in (
            ("J(nn) and (e.e) tau_i, (e.e) tau_j on the nn bond",
             [BondTerm(nn, 1), BondTerm(nn, 1, (1, 0)), BondTerm(nn, 1, (0, 1))]),
            ("J(in-plane) and (e.e) tau_i on the in-plane bond",
             [BondTerm(nn, 1), BondTerm(inplane, 1, (1, 0))]),
            ("J(nn) and tau_i tau_j on the in-plane bond",
             [BondTerm(nn, 1), BondTerm(inplane, 0, (1, 1))])):
        model = MappingModel(system.cell, system.structure, atoms, terms, basis=basis,
                             doublet=doublet)
        design = model.design(states)
        norms = np.linalg.norm(design, axis=0)
        print(f"  {cellname}: {label}")
        print("     columns:", model.names)
        print("     column norms on 12 collinear primitive states:",
              np.array2string(norms, precision=2))
        try:
            fit = energy_mapping(states, model=model)
            print(f"     NO refusal. condition {fit.condition:.3g}, max |parameter| "
                  f"{np.abs(fit.parameters).max():.3g}, max |residual| "
                  f"{np.abs(fit.residuals).max():.3g}")
        except MappingRankError as error:
            print("     refused:", str(error)[:400])

# ------------------------------------------------------------------------------------
print("\n== B. errors against a Monte Carlo ==")
diamond, cluster = T._diamond_cluster()
terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 0, (1, 0, 0)), 1)]
model = MappingModel(diamond.cell, diamond.structure, [0, 1], terms)
truth = np.array([-1.0, 0.003, -0.001])
geometry = [(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2)) for _ in range(9)]
design = np.array([model.rows(SpiralState(q, p))[0] for q, p in geometry])
sigma = 2e-4
fits, reported, stated = [], [], []
for _ in range(400):
    e = design @ truth + sigma * rng.normal(size=len(geometry))
    states = [SpiralState(q, p, energy=x) for (q, p), x in zip(geometry, e)]
    fit = energy_mapping(states, model=model)
    fits.append(fit.parameters)
    reported.append(fit.errors)
    stated.append(energy_mapping(states, model=model, energy_sigma=sigma).errors)
fits, reported, stated = np.array(fits), np.array(reported), np.array(stated)
print("  scatter of the fitted parameters (400 draws):", fits.std(axis=0))
print("  rms of errors from the residual           :", np.sqrt((reported**2).mean(axis=0)))
print("  errors with energy_sigma stated           :", stated[0])
print("  exact sigma sqrt(diag (A^T A)^-1)         :",
      sigma * np.sqrt(np.diag(np.linalg.inv(design.T @ design))))

# slopes: sigma given alone
j1, b1, j2, e0 = 0.003, 0.0009, -0.0011, -1.5
terms = [BondTerm((0, 1, (0, 0, 0)), 1), BondTerm((0, 1, (0, 0, 0)), 2),
         BondTerm((0, 0, (1, 0, 0)), 1)]
model = MappingModel(diamond.cell, diamond.structure, [0, 1], terms)
c = np.array([e0, j1, b1, j2])
states = []
for _ in range(3):
    q, p = rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2)
    row, slope = model.rows(SpiralState(q, p))
    states.append(SpiralState(q, p, energy=row @ c + 1e-4 * rng.normal(),
                              slopes=slope @ c + 1e-4 * rng.normal(size=3)))
for label, kw in (("neither sigma", {}), ("slope_sigma = 1e-4 alone", dict(slope_sigma=1e-4)),
                  ("energy_sigma = 1, slope_sigma = 1e-4", dict(energy_sigma=1.0, slope_sigma=1e-4)),
                  ("energy_sigma = 1e-4, slope_sigma = 1e-4", dict(energy_sigma=1e-4,
                                                                 slope_sigma=1e-4))):
    fit = energy_mapping(states, model=model, **kw)
    print(f"  {label:42s}: parameters - truth {np.array2string(fit.parameters - c, precision=2)}"
          f"  max |energy residual| {np.abs(fit.residuals).max():.2e}")

# ------------------------------------------------------------------------------------
print("\n== C. the four-state Ising count on diamond, by hand ==")
pos = np.asarray(diamond.structure.positions_crystal(diamond.cell))
at = np.asarray(diamond.cell.at) / diamond.cell.alat
nn_bonds = [r for r in itertools.product(range(-2, 3), repeat=3)
            if abs(np.linalg.norm((np.array(r) + pos[1] - pos[0]) @ at) - np.sqrt(3) / 4) < 1e-6]
print("  bonds per cell from atom 0 to atom 1:", len(nn_bonds), nn_bonds)
e0, j, k, d, h = -2.0, 0.003, 0.0011, -0.0004, 0.0023


def hand(spins, labels, jp=0.0):
    x, s = spins[0] * spins[1], labels[0] * labels[1]
    return (e0 - len(nn_bonds) * (j * x + k * s + d * x * s + jp * x * (labels[0] + labels[1]))
            - h * (labels[0] + labels[1]))


for spins in ((1, 1), (1, -1)):
    x = spins[0] * spins[1]
    print(f"  e.e = {x:+d}: E(++) - E(+-) = {hand(spins, (1, 1)) - hand(spins, (1, -1)):+.6f}; "
          f"-(8K + 8D e.e + 2h) = {-(8 * k + 8 * d * x + 2 * h):+.6f}; "
          f"E(++) - E(--) = {hand(spins, (1, 1)) - hand(spins, (-1, -1)):+.6f} = -4h = {-4 * h:+.6f}")
bond = (0, 1, (0, 0, 0))
ising_terms = [BondTerm(bond, 1), BondTerm(bond, 0, (1, 1)), BondTerm(bond, 1, (1, 1))]
model = MappingModel(diamond.cell, diamond.structure, [0, 1], ising_terms, ising=True)
print("  columns:", model.names, " notes:", len(model.notes))
states = [SupercellState.collinear(np.eye(3), [sp], orbitals=[lb], energy=hand(sp, lb))
          for sp, lb in itertools.product(((1, 1), (1, -1)), ((1, 1), (1, -1), (-1, -1)))]
print("  design of F/AF x (++, +-, --):\n", model.design(states))
print("  hand energies against the design row:",
      np.abs(model.design(states) @ np.array([e0, h, j, k, d])
             - np.array([s.energy for s in states])).max())
four = [s for s in states if not np.all(s.orbitals == -1)]
try:
    energy_mapping(four, model=model)
except MappingRankError as error:
    print("  four states:", str(error))
# the same four states with the single-ion term taken out by hand: an exact fit that reads K + h/4
plain = MappingModel(diamond.cell, diamond.structure, [0, 1], ising_terms, ising=True)
design4 = plain.design(four)[:, [0, 2, 3, 4]]
solution = np.linalg.solve(design4, np.array([s.energy for s in four]))
print("  four states without h: [E0, J, K, D] =", solution, " K + h/4 =", k + h / 4,
      " E0 - h =", e0 - h)

# ------------------------------------------------------------------------------------
print("\n== D. unrelated labels: J(++) != J(--) ==")
jp = 0.0006
states = [SupercellState.collinear(np.eye(3), [sp], orbitals=[lb], energy=hand(sp, lb, jp))
          for sp, lb in itertools.product(((1, 1), (1, -1)), ((1, 1), (1, -1), (-1, -1)))]
fit = energy_mapping(states, model=model)
print("  model with the automatic h only: parameters", fit.parameters)
print("     truth [E0, h, J, K, D] =", [e0, h, j, k, d], " J' =", jp)
print("     residuals", fit.residuals, " errors", fit.errors)
more = MappingModel(diamond.cell, diamond.structure, [0, 1],
                    ising_terms + [BondTerm(bond, 1, (1, 0)), BondTerm(bond, 1, (0, 1))], ising=True)
print("  with BondTerm(bond, 1, (1, 0)) and (0, 1): columns", more.names)
print("     dependent:", more.dependent)
fit = energy_mapping(states, model=more)
print("     parameters", fit.parameters, " max |residual|", np.abs(fit.residuals).max())
print("  notes of the model:", model.notes)

# ------------------------------------------------------------------------------------
print("\n== E. the cluster of the tests ==")
for name, text, atoms, cutoff in (("diamond", T._DIAMOND, [0, 1], 0.85),
                                  ("feo", T.FEO, [2, 3], 0.75), ("pair", T.PAIR, [0, 1], 0.75)):
    system = T._system(text)
    cl = T.Cluster(system, atoms, size=4, cutoff=cutoff)
    seen = {}
    for n1, n2, key, u in cl.pairs:
        seen[(n1, n2)] = seen.get((n1, n2), 0) + 1
    repeated = sum(1 for v in seen.values() if v > 1)
    self_pairs = sum(1 for (n1, n2) in seen if n1 == n2)
    # shell multiplicities per atom with a reach of 4 and no torus
    at = np.asarray(system.cell.at) / system.cell.alat
    tau = np.asarray(system.structure.positions_crystal(system.cell))
    wide = {}
    for a in atoms:
        for b in atoms:
            for r in itertools.product(range(-4, 5), repeat=3):
                length = float(np.linalg.norm((np.array(r) + tau[b] - tau[a]) @ at))
                if 1e-8 < length <= cutoff:
                    key = (round(length, 6),) + tuple(sorted((int(system.structure.types[a]),
                                                              int(system.structure.types[b]))))
                    wide[key] = wide.get(key, 0) + 1
    torus = {}
    for n1, n2, key, u in cl.pairs:
        torus[key] = torus.get(key, 0) + 1
    torus = {k: v / 4**3 for k, v in torus.items()}
    print(f"  {name}: {len(cl.pairs)} directed pairs, repeated (n1, n2): {repeated}, "
          f"self pairs: {self_pairs}")
    print("     shells (directed pairs per cell) torus:", dict(sorted(torus.items())))
    print("     the same from a reach of 4, no torus  :", dict(sorted(wide.items())))

# ------------------------------------------------------------------------------------
print("\n== F. a stated set that is not a group ==")
feo = T._system(T.FEO)
basis = OrbitalBasis.build(feo, {2: 2, 3: 2}, {2: T.CUBIC, 3: T.CUBIC})
doublet = basis.doublets(2)[0]
group = feo.symmetry_group()
cart = [np.asarray(feo.cell.at).T @ np.asarray(r).T @ np.linalg.inv(np.asarray(feo.cell.at).T)
        for r in group.rotation_array()]
identity = next(s for s, r in enumerate(cart) if np.allclose(r, np.eye(3)))
c3 = next(s for s, r in enumerate(cart) if np.linalg.det(r) > 0 and abs(np.trace(r)) < 1e-8)
c3s = [s for s, r in enumerate(cart) if np.linalg.det(r) > 0 and abs(np.trace(r)) < 1e-8]
inversion = next(s for s, r in enumerate(cart) if np.allclose(r, -np.eye(3)))
s6 = [s for s, r in enumerate(cart) if np.linalg.det(r) < 0 and abs(np.trace(r)) < 1e-8]


def subset(indices):
    return Symmetries(rotations=tuple(group.rotations[s] for s in indices),
                      translations=tuple(group.translations[s] for s in indices))


for label, kw in (("with a basis", dict(basis=basis, doublet=doublet)), ("without a basis", {})):
    try:
        m = MappingModel(feo.cell, feo.structure, [2, 3], [BondTerm((2, 2, (1, -1, 0)), 1)],
                         symmetries=subset([identity, c3]), **kw)
        print(f"  E and one threefold rotation, {label}: accepted; the star has "
              f"{len(m.invariants[0].bonds)} bonds (the group C3 gives 3)")
    except Exception as error:                                 # noqa: BLE001
        print(f"  {label}: refused: {error}")

# ------------------------------------------------------------------------------------
print("\n== G. tau_i x tau_j between Fe1 and Fe2 under S6 (E, 2 C3, i, 2 S6) ==")
sub = subset([identity] + c3s + [inversion] + s6)
print("  operations:", sub.nsym)
nn = (2, 3, (-1, 0, 0))
m = MappingModel(feo.cell, feo.structure, [2, 3], [BondTerm(nn, 0, (1, 1))], basis=basis,
                 doublet=doublet, symmetries=sub)
print("  columns:", m.names, " dependent:", m.dependent, " vanishing:", m.vanishing)
spirals = [SpiralState(rng.uniform(-0.5, 0.5, 3), rng.uniform(0, 6, 2),
                       orbitals=rng.uniform(0, 6, 2)) for _ in range(8)]
design = m.design(spirals)
names = list(m.names)
cs = names.index("2-3 R=(-1,0,0): cos(th_i) sin(th_j)") if "2-3 R=(-1,0,0): cos(th_i) sin(th_j)" in names else None
sc = names.index("2-3 R=(-1,0,0): sin(th_i) cos(th_j)") if "2-3 R=(-1,0,0): sin(th_i) cos(th_j)" in names else None
print("  design on 8 flat spirals (two labels):\n", np.array2string(design, precision=4))
if cs is not None and sc is not None:
    anti = design[:, cs] - design[:, sc]
    expected = np.array([-len(m.invariants[0].bonds) * np.sin(s.orbitals[1] - s.orbitals[0])
                         for s in spirals])
    print("  cs - sc on the spirals:", np.array2string(anti, precision=4))
    print("  -nbonds sin(th_j - th_i):", np.array2string(expected, precision=4))
