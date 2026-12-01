"""The snippet of the guide's spirals page, section "Walking a scan, and the frozen landscape".

Run from the repository root, so that ``tests/data/pseudo`` resolves.
"""
import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)

import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

def chain_with_u(q3):
    return Calculator.from_keywords(
        lattice="tetragonal", a=12.0 * bohr, c=5.0 * bohr,
        atoms=[("H", (0.1, 0.05, 0.3), (0.6, 0, 0))], pseudos={"H": "H.pz-vbc.UPF"},
        pseudo_dir="tests/data/pseudo",
        ecut=12.0 * RY_TO_EV, kmesh=(1, 1, 4), nbands=6, smearing=0.10 * RY_TO_EV,
        spin="noncollinear",
        hubbard={"U": {"H-1s": 3.0}}, hubbard_projectors="ortho-atomic",
        qe={"system": {"spiral_q(3)": q3, "nosym": True},
            "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.3}})

chain = chain_with_u(0.25)
qs = [(0.0, 0.0, q) for q in (0.25, 0.28, 0.31, 0.34)]
cold = chain.get_spiral_scan(qs)
warm = chain.get_spiral_scan(qs, warm_start=True)
frozen = chain.get_frozen_spiral_landscape(qs)
print("q3     cold it  warm it  ns moved   E_warm - E_cold   E(q) - E(0.25)   frozen")
for i, q in enumerate(qs):
    moved = warm.ns_distances[i]
    moved = "   -    " if moved is None else f"{moved[0]:.1e}"
    print(f"{q[2]:.2f}   {cold.iterations[i]:5d}   {warm.iterations[i]:6d}   {moved}   "
          f"{warm.energies[i] - cold.energies[i]:+.1e} Ry       "
          f"{cold.relative[i]:+.3f} mRy     {frozen.relative[i]:+.3f} mRy")
