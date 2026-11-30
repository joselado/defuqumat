"""The snippets of the mapping section of spin-model.md, no SCF."""
import numpy as np

import defuqumat
print("# defuqumat from", defuqumat.__file__, flush=True)

print("# ---- snippet 1", flush=True)
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.mapping import BondTerm, SupercellState, energy_mapping, MappingRankError

bohr = 0.529177210903          # angstrom
chain = Calculator.from_keywords(
    lattice=bohr * np.diag([9.0, 9.0, 5.2]),
    atoms=[("O", (0.0, 0.0, 0.7 / 5.2)), ("O", (3.0 / 9.0, 1.0 / 9.0, 2.9 / 5.2))],
    pseudos={"O": "O.pbe-kjpaw.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=25.0 * RY_TO_EV, kmesh=(1, 1, 4))
cell, structure = chain.system.cell, chain.system.structure

double = np.diag([1, 1, 2])            # two cells along the chain
states = [                             # energies of the whole supercell, Ry
    SupercellState.collinear(np.eye(3), [[1, 1]], energy=-82.4435924660),
    SupercellState.collinear(np.eye(3), [[1, -1]], energy=-82.4667603447),
    SupercellState.collinear(double, [[1, 1], [-1, -1]], energy=2 * -82.4497529031),
    SupercellState.collinear(double, [[1, -1], [-1, 1]], energy=2 * -82.4672959985),
]
bonds = [(0, 1, (0, 0, 0)), (0, 1, (0, 0, -1)), (0, 0, (0, 0, 1)), (1, 1, (0, 0, 1))]
try:
    energy_mapping(states, cell, structure, [0, 1], [BondTerm(b) for b in bonds])
except MappingRankError as error:
    print(error)

print("# ---- snippet 2", flush=True)
fit = energy_mapping(states, cell, structure, [0, 1], [BondTerm(b) for b in bonds[:3]])
for name, value in zip(fit.names, fit.parameters):
    if name != "offset":
        print(f"{name:28s} {value * RY_TO_EV * 1e3:+8.2f} meV")
print(f"condition number {fit.condition:.2f}, states unpredictable without themselves "
      f"{list(fit.unpredictable)}")

print("# ---- snippet 3", flush=True)
from defuqumat.hubbard.orbitals import OrbitalBasis
from defuqumat.workflows.mapping import MappingModel, SiteTerm

a = 8.19 * bohr


def feo(hubbard, **system):
    """Antiferromagnetic FeO, with the Hubbard parameters in eV."""
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear", hubbard=hubbard,
        qe={"system": {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
                       "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, **system},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})


feo_u = feo({"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}})
eg = np.diag([1.0, 0, 0, 1.0, 0])
basis = OrbitalBasis.from_calculation(feo_u, reference={2: eg, 3: eg})

terms = [SiteTerm(2, 1), SiteTerm(2, 2), SiteTerm(2, 3),
         BondTerm((2, 2, (1, -1, 0)), spin=0, orbital=(1, 1))]
model = MappingModel(feo_u.system.cell, feo_u.system.structure, [2, 3], terms,
                     basis=basis, doublet=0)
print("kept:", [inv.name for inv in model.invariants])
print("zero by symmetry:", list(model.vanishing))
