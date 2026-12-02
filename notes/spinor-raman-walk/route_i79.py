"""The route of the two slow I79 tests, read with no SCF (the second read, finding 4)."""
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import defuqumat
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.response.efield import _streams
from defuqumat.response.phonon import _walk_lacks
from defuqumat.scf import Calculation
from defuqumat.system import build_system

print("defuqumat from", defuqumat.__file__)
root = Path(defuqumat.__file__).resolve().parents[1] / "tests"


def afm(namelist):
    namelist.pop("nspin")
    namelist["noncolin"] = True
    namelist["nbnd"] = 24


for case, edit in (("h-chain-afm", afm), ("h4-cycloid-90", None),
                   ("h4-cycloid-90-nosym", None)):
    parsed = read_pw_input(root / "data/qe" / f"{case}.in")
    if edit:
        edit(parsed.namelists["system"])
    system = build_system(parsed)
    pseudos = tuple(read_upf(root / "data/pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    for mode in ("default", "speed"):
        options = {} if mode == "default" else {"memory_mode": "speed"}
        calc = Calculation(system, pseudos, **options)
        nk = system.kpoints.nk
        states = jnp.zeros((1, nk, 2, 4))
        lacks = _walk_lacks(calc, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            walks = _streams(calc, states, False, whole_k=lacks)
        print(f"{case} [{mode}]: nspin_mag={calc.nspin_mag} nk={nk} "
              f"k_batch={calc.k_batch} {calc.memory_mode} lacks={lacks} "
              f"streams(device)={walks}")
