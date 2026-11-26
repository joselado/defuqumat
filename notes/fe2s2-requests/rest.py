import numpy as np
from defuqumat import Calculator

# becsum_conv_thr
text = """&control
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1, ecutwfc = 15.0, ecutrho = 120.0
/
&electrons
/
ATOMIC_SPECIES
 Si 28.086 Si.pbe-n-kjpaw_psl.0.1.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 2 2 2 0 0 0
"""
silicon = Calculator.from_text(text, pseudo_dir="tests/data/pseudo", announce=False)
for options in ({}, {"becsum_conv_thr": 1e-7}):
    scf = silicon.get_scf(conv_thr=1e-6, **options)
    print(f"{options}: {scf.iterations} iterations, E = {scf.total_energy:.10f} Ry, "
          f"becsum change {scf.history[-1]['becsum_accuracy']:.1e}")
print("=====")
# seed_occupations
from defuqumat.hubbard import occupation_eigenvalues, seed_occupations
feo = Calculator.from_file("docs/figures/dft-plus-u_feo/feo.in", pseudo_dir="tests/data/pseudo", announce=False)
seed = seed_occupations(feo.calculation, {2: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0]),
                                          3: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0])})
for atom, values in occupation_eigenvalues(seed, feo.calculation.hubbard).items():
    print(f"atom {atom + 1}: {np.round(values, 3).tolist()}")
print("=====")
# sublattice_exchange on diamond with synthetic couplings
from defuqumat.workflows.spiral import sublattice_exchange
diamond = Calculator.from_keywords(
    lattice="fcc", a=3.567, atoms=[("C", (0, 0, 0)), ("C", (0.25, 0.25, 0.25))],
    pseudos={"C": "C.pbe-hgh.UPF"}, ecut=300.0, kmesh=(1, 1, 1), pseudo_dir="tests/data/pseudo",
    announce=False)
cell, structure = diamond.system.cell, diamond.system.structure
shells = [(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0))]
rng = np.random.default_rng(1)
q, phi = rng.uniform(-0.5, 0.5, (30, 3)), rng.uniform(0, 2 * np.pi, 30)
probe = sublattice_exchange(q, phi, np.zeros(30), cell, structure, shells, [0, 1])
energy = np.zeros(30)
for J, star in zip((4e-3, -1e-3), probe.bonds):
    for i, j, R in star:
        tau = np.asarray(structure.positions_crystal(cell))
        energy -= J * np.cos(phi * (j - i) - 2 * np.pi * q @ (np.array(R) + tau[j] - tau[i]))
fit = sublattice_exchange(q, phi, energy, cell, structure, shells, [0, 1])
print("bonds per shell", [len(star) for star in fit.bonds])
print("J (mRy)", np.round(fit.couplings * 1e3, 6), "residual", f"{fit.residual:.1e}")
