"""The snippets of the DFT+U page, section 'The orbital order of FeO', run in order."""
import time

import numpy as np

import defuqumat
print("# defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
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


t0 = time.time()
feo_u = feo({"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}})
scf = feo_u.get_scf()
print(f"# shared state {scf.total_energy:.8f} Ry, {scf.iterations} it, {time.time() - t0:.0f} s",
      flush=True)

print("# ---- snippet 1", flush=True)
from defuqumat.hubbard.orbitals import OrbitalBasis

eg = np.diag([1.0, 0, 0, 1.0, 0])      # the projector on 3z2-r2 and x2-y2
basis = OrbitalBasis.from_calculation(feo_u, reference={2: eg, 3: eg})
for m in basis.multiplets[2]:
    print(m.index, m.dimension, (np.round(basis.vectors[2][m.index].T, 3) + 0.0).tolist())

order = scf.orbital_order(basis)[2]["minority"]
print("fillings", np.round(order.fillings, 3).tolist())
print("tau of eg'", (np.round(order.tau[0], 3) + 0.0).tolist())

print("# ---- snippet 2", flush=True)
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals, doublet_seed


def minority_in(calc, orbital):
    """A seed with the minority electron of each iron in orbital(atom)."""
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(orbital(atom)))
        for atom in (2, 3)})


orbitals = {"a1g": lambda atom: basis.vectors[atom][2][:, 0],
            "eg'": lambda atom: np.real(doublet_seed(basis, atom, 0, 0.0))}
energy = {}
for name, orbital in orbitals.items():
    t1 = time.time()
    seeded = feo_u.with_seed_group(minority_in(feo_u, orbital))
    result = seeded.get_scf(starting_ns=minority_in(seeded, orbital))
    energy[name] = result.total_energy
    order = result.orbital_order(basis)[2]["minority"]
    print(f"{name}: {seeded.calculation.symmetries.nsym} operations, "
          f"E = {result.total_energy:.8f} Ry, fillings {np.round(order.fillings, 3).tolist()}, "
          f"a1g-eg' {order.blocks[(0, 2)][0, 0]:+.3f}")
    print(f"#   {result.iterations} it, {time.time() - t1:.0f} s", flush=True)
difference = (energy["eg'"] - energy["a1g"]) * 1e3
print(f"E(eg') - E(a1g) = {difference:.3f} mRy")


print("# ---- try: one iron held", flush=True)
feo_free = feo({"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}}, nosym=True)
free = feo_free.get_scf(starting_ns=minority_in(feo_free, orbitals["eg'"]))
one = feo_free.with_orbital_constraint(basis, {2: (0, np.radians(30.0))}, penalty=1.0)
r1 = one.get_scf()
o3 = r1.orbital_order(basis)[3]["minority"]
print(f"one iron: E - E(free) = {(r1.total_energy - free.total_energy) * 1e3:+.3f} mRy, "
      f"theta2 = {np.degrees(r1.orbital_constraints[0].theta):.3f}, theta3 = {np.degrees(o3.theta[0]) if o3.theta[0] is not None else None}", flush=True)

print("# ---- try: mapping under the seed group", flush=True)
from defuqumat.workflows.mapping import BondTerm, MappingModel
eg_seeded = feo_u.with_seed_group(minority_in(feo_u, orbitals["eg'"]))
terms = [BondTerm((2, 2, (1, -1, 0)), spin=0, orbital=(1, 1))]
full = MappingModel(feo_u.system.cell, feo_u.system.structure, [2, 3], terms, basis=basis, doublet=0)
split = MappingModel(feo_u.system.cell, feo_u.system.structure, [2, 3], terms, basis=basis, doublet=0,
                     symmetries=eg_seeded.calculation.symmetries)
print("full:", [inv.name for inv in full.invariants])
print("seed group:", len(split.operations), [inv.name for inv in split.invariants], flush=True)

print("# ---- try: minimised Wannier", flush=True)
a1g = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)
def minority_in_a1g(calc):
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(a1g)) for atom in (2, 3)})
feo_a1g = feo_u.with_seed_group(minority_in_a1g(feo_u))
scf = feo_a1g.get_scf(starting_ns=minority_in_a1g(feo_a1g))
ef = scf.fermi_energy * RY_TO_EV
for iters in ((0, 0), (200, 400)):
    w = feo_a1g.get_wannier(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], spin=1, num_bands=24,
                            dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                            engine_options=dict(num_iter=iters[0], dis_num_iter=iters[1], guiding_centres=True))
    print(iters, np.round(w.onsite(2).eigenvalues_ev - ef, 4).tolist(), flush=True)
