"""The functional PDOS entry handed the FILE's datasets (not the Calculator's), on I2."""
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.io.pwin import read_pw_input
from defuqumat.system.builder import build_system
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.workflows.pdos import run_pdos

S = Path(__file__).resolve().parent
W = Path(defuqumat.__file__).resolve().parents[1]
system = build_system(read_pw_input(S / "i2-rel-nosoc.in"))
raw = (read_upf(W / "tests/data/pseudo/I.rel-pbe-nc-dojo.UPF"),)
print("handed: nbeta", raw[0].nbeta, "has_so", raw[0].has_so, "norb", len(raw[0].orbitals))
scf = run_scf(system, raw, conv_thr=1e-10)
print("scf E", scf.total_energy)
pdos, states = run_pdos(system, raw, scf, grid=(1, 1, 1), conv_thr=1e-10)
ch = pdos.channels
print("columns", len(ch), [(c.atom, c.wfc, c.l, c.m) for c in ch][:8])
c = pdos.charges
print("Lowdin charges (atom, l):\n", np.array2string(np.asarray(c.charges), precision=5))
print("total per atom", np.asarray(c.total), "spilling", c.spilling)
