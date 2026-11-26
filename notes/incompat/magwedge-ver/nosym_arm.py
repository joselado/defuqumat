"""Verifier: the whole-grid arm as its own nosym/noinv SCF, against the magnetic wedge.

hcp Ni (Ni.rel-pbe-nc-dojo, 40 Ry, moment along x = a1, unshifted 3x3x3), the cell of
hcp.py hcpni-x-333. Arm one: the stored symmetric SCF (hcpni-x-333-scf.npz) and the
conductivity on its own magnetic wedge (8 of 27 points). Arm two: a separate SCF with
nosym = .true., noinv = .true. on the 27 points, and the conductivity on them. Both at
nbnd = 42, window 0.6 Ry, nw 61, broadening 0.02 Ry, each arm at its own Fermi level.
Two separate SCFs agree to their conv_thr, not to round-off.
"""
import pickle
import time
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
import jax.numpy as jnp

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
from defuqumat.workflows.conductivity import run_conductivity

ROOT = Path(defuqumat.__file__).resolve().parents[1]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
HERE = Path(__file__).resolve().parent
TEXT = """&control
   calculation = 'scf'
/
&system
   ibrav = 4, celldm(1) = 4.71, celldm(3) = 1.63, nat = 2, ntyp = 1,
   noncolin = .true., lspinorb = .true., ecutwfc = 40.0, nbnd = 56,{extra}
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.3, angle1(1) = 90.0, angle2(1) = 0.0
/
&electrons
   conv_thr = 1.0e-10, mixing_beta = 0.3
/
ATOMIC_SPECIES
Ni 58.69 Ni.rel-pbe-nc-dojo.UPF
ATOMIC_POSITIONS crystal
Ni 0.000000 0.000000 0.000000
Ni 0.333333333333 0.666666666667 0.500000
K_POINTS automatic
3 3 3 0 0 0
"""
opts = dict(nbnd=42, window=0.6, nw=61, broadening=0.02)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def hall(t):
    t = np.asarray(t)
    return 0.5 * (t - np.swapaxes(t, -1, -2))


symmetric = build_system(parse_pw_input(TEXT.format(extra="")))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in symmetric.structure.species)
stored = pickle.loads(np.load(HERE / "hcpni-x-333-scf.npz", allow_pickle=True)["scf"].item())
print(f"wedge arm: nk {symmetric.kpoints.nk}, stored SCF m {stored.magnetization_vector}, "
      f"eF {stored.fermi_energy}", flush=True)
t0 = time.time()
w = run_conductivity(symmetric, pseudos, jnp.asarray(stored.density),
                     fermi_energy=stored.fermi_energy, **opts)
print(f"  wedge conductivity {time.time() - t0:.0f} s", flush=True)

whole = build_system(parse_pw_input(TEXT.format(extra=" nosym = .true., noinv = .true.,")))
print(f"whole arm: nk {whole.kpoints.nk}", flush=True)
t0 = time.time()
scf = run_scf(whole, pseudos, conv_thr=1.0e-10, max_iterations=200)
print(f"  SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations {scf.iterations}, "
      f"E {scf.total_energy:.10f}, m {scf.magnetization_vector}, eF {scf.fermi_energy}",
      flush=True)
t0 = time.time()
h = run_conductivity(whole, pseudos, scf.density, fermi_energy=scf.fermi_energy, **opts)
print(f"  whole conductivity {time.time() - t0:.0f} s", flush=True)
print(f"  moment along x, wedge SCF against nosym SCF:{float(stored.magnetization_vector[0]):.6f} / "
      f"{float(scf.magnetization_vector[0]):.6f} mu_B")
print(f"sigma all {rel(w.sigma, h.sigma):.3e}; Hall (own scale) {rel(hall(w.sigma), hall(h.sigma)):.3e}")
print(f"hall_conductivity yz wedge {np.real(w.hall_conductivity[1, 2]):.4f} nosym "
      f"{np.real(h.hall_conductivity[1, 2]):.4f} S/cm")
print(f"plasma diagonal wedge {np.diag(w.plasma)} nosym {np.diag(h.plasma)}")
