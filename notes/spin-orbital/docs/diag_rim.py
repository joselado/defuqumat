"""2x2x2: the walked states at 45 and 60 against a rim-seeded held run at 60 (diagnostic)."""
import time
import numpy as np
import defuqumat
print("# defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import OrbitalBasis, complete_orbitals, doublet_seed

feo = Calculator.from_keywords(
    lattice=8.19 * BOHR_TO_ANGSTROM * np.array([[0.5, 0.5, 1], [0.5, 1, 0.5], [1, 0.5, 0.5]]),
    atoms=[('O', (0.25,) * 3), ('O', (0.75,) * 3), ('Fe1', (0, 0, 0)), ('Fe2', (0.5,) * 3)],
    pseudos={'O': 'O.pz-rrkjus.UPF', 'Fe1': 'Fe.pz-nd-rrkjus.UPF', 'Fe2': 'Fe.pz-nd-rrkjus.UPF'},
    pseudo_dir='tests/data/pseudo', ecut=30 * RY_TO_EV, ecutrho=240 * RY_TO_EV, kmesh=(2, 2, 2),
    nbands=20, smearing=0.01 * RY_TO_EV, spin='collinear', hubbard={'U': {'Fe1-3d': 4.3, 'Fe2-3d': 4.3}},
    qe={'system': {'starting_magnetization(2)': 0.5, 'starting_magnetization(3)': -0.5,
                   'hubbard_occ(2,1)': 6.0, 'hubbard_occ(3,1)': 6.0},
        'electrons': {'mixing_mode': 'plain', 'mixing_beta': 0.3, 'conv_thr': 1e-9}})
eg = np.diag([1.0, 0, 0, 1.0, 0])
basis = OrbitalBasis.from_calculation(feo, reference={2: eg, 3: eg})


def seed(calc, orbital):
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(orbital(atom))) for atom in (2, 3)})


def at(theta):
    return lambda atom: np.real(doublet_seed(basis, atom, 0, np.radians(theta)))


def report(tag, scf, e0):
    r = scf.orbital_constraints[0] if scf.orbital_constraints else None
    o = scf.orbital_order(basis)[2]['minority']
    m = np.linalg.norm(o.blocks[(0, 2)])
    print(f"{tag}: E - E0 {(scf.total_energy - e0) * 1e3:+.4f} mRy, |m| {m:.4f}, |tau| "
          f"{np.hypot(o.tau[0][0], o.tau[0][2]):.4f}, theta "
          f"{None if r is None else round(np.degrees(r.theta), 3)}, slope "
          f"{None if r is None else round(r.slope_theta * 1e3, 4)} mRy/rad, {scf.iterations} it",
          flush=True)


walk = feo.with_seed_group(seed(feo, at(30)))
print("walk nsym", walk.calculation.symmetries.nsym, "nk", len(walk.calculation.system.kpoints.weights))
start = walk.get_scf(starting_ns=seed(walk, at(0)))
e0 = start.total_energy
report("start", start, e0)
state = walk
for target in (15, 30, 45, 50, 55, 60):
    state = state.with_orbital_constraint(basis, {2: (0, np.radians(target)), 3: (0, np.radians(target))}, penalty=1.0)
    report(f"walk {target}", state.get_scf(), e0)
rim = feo.with_seed_group(seed(feo, at(30))).with_orbital_constraint(
    basis, {2: (0, np.radians(60)), 3: (0, np.radians(60))}, penalty=1.0)
report("rim seeded 60", rim.get_scf(starting_ns=seed(rim, at(60))), e0)
