"""The snippet of the Wannier page, section on the onsite block, on FeO at 2x2x2."""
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
print("# ---- snippet 1", flush=True)
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals

a1g = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)        # -(xy + yz + zx)/sqrt3, the code's harmonics


def minority_in_a1g(calc):
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(a1g)) for atom in (2, 3)})


feo_a1g = feo_u.with_seed_group(minority_in_a1g(feo_u))
scf = feo_a1g.get_scf(starting_ns=minority_in_a1g(feo_a1g))
print(f"# scf {scf.total_energy:.9f} Ry, {scf.iterations} it, {time.time() - t0:.0f} s", flush=True)
ef = scf.fermi_energy * RY_TO_EV
blocks = {}
for spin in (0, 1):
    t1 = time.time()
    w = feo_a1g.get_wannier(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], spin=spin, num_bands=24,
                            dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                            engine_options=dict(num_iter=0, dis_num_iter=0,
                                                guiding_centres=True))
    blocks[spin] = w.onsite(2)               # the s and d functions of Fe1
    print(f"spin {spin}:", np.round(blocks[spin].eigenvalues_ev - ef, 3).tolist())
    print(f"#   wannier {time.time() - t1:.0f} s", flush=True)
    if spin == 0:
        w.write_hr("feo_up_hr.dat")
print("labels", list(blocks[0].labels))

print("# ---- snippet 2", flush=True)
frame = np.array([[1, -1, 0] / np.sqrt(2), [1, 1, -2] / np.sqrt(6), [1, 1, 1] / np.sqrt(3)])
local = blocks[1].rotated(frame)
h = local.matrix_ev - ef * np.eye(len(local.labels))    # eV from the Fermi level
for label, row in zip(local.labels, h.real):
    print(f"{label:12s}", " ".join(f"{x:+7.3f}" for x in row))
print(f"# total {time.time() - t0:.0f} s", flush=True)
