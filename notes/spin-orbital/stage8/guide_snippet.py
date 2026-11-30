"""The snippet of the guide's section on finite displacements (docs/guide/phonons.md),
run as it is printed there, from the repository root, with the timings."""
import time

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

print("defuqumat from", defuqumat.__file__, flush=True)
bohr = 0.529177210903          # angstrom

a = 10.20 * bohr               # the lattice constant of silicon
silicon = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, masses={"Si": 28.086},
    pseudo_dir="tests/data/pseudo",
    ecut=18.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"system": {"nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
t = time.time()
gamma = silicon.get_phonons()
print(f"# linear response {time.time() - t:.0f} s", flush=True)

# --- the snippet of the page ---
t = time.time()
finite = silicon.get_phonons(method="finite")
print(f"# finite {time.time() - t:.0f} s", flush=True)
print(np.round(finite.frequencies, 2), "cm^-1")
print(f"acoustic residue {finite.acoustic_residue:.2f} cm^-1")
print(f"{len(finite.runs)} displaced runs of {finite.displacement} bohr")
print(f"largest difference from get_phonons(): "
      f"{np.abs(finite.matrix - gamma.matrix).max():.1e} Ry/bohr^2")
