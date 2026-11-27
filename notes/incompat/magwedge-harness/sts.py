"""STS on the magnetic wedge of fcc nickel (moment along z or [110]) against the whole grid.

usage: sts.py <ni-z|ni-110>
"""
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
import defuqumat.workflows.stm as stm
from defuqumat.workflows.stm import run_sts

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
cell = sys.argv[1] if len(sys.argv) > 1 else "ni-z"

text = (CASES / "ni-soc-nosym.in").read_text().replace(" nosym = .true.,", "")
if cell == "ni-110":
    text = text.replace("angle1(1) = 0.0", "angle1(1) = 90.0, angle2(1) = 45.0")
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
print(f"{cell}: wedge nk {system.kpoints.nk}, nspin_mag {system.nspin_mag}", flush=True)
t0 = time.time()
scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
print(f"SCF {time.time() - t0:.0f} s, m {scf.magnetization_vector}, eF {scf.fermi_energy}",
      flush=True)

captured = []
original = stm.sample_spectrum


def recording(*args, **kwargs):
    out = original(*args, **kwargs)
    captured.append(np.array(out[0]))
    return out


stm.sample_spectrum = recording
energies = float(scf.fermi_energy) + np.linspace(-0.04, 0.04, 3)
geometry = dict(height=0.35, axis=2, shape=(6, 6))
t0 = time.time()
whole = run_sts(system, pseudos, scf, energies=energies, grid=(4, 4, 4), nbnd=24,
                conv_thr=1.0e-12, **geometry)
t1 = time.time()
captured.clear()
wedge = run_sts(system, pseudos, scf, energies=energies, kpoints=system.kpoints,
                nbnd=24, conv_thr=1.0e-12, **geometry)
raw = captured[0]
print(f"whole {t1 - t0:.0f} s, wedge {time.time() - t1:.0f} s; raw wedge channels {raw.shape}")

W = np.asarray(wedge.values_by_spin).reshape(4, len(energies), -1)
H = np.asarray(whole.values_by_spin).reshape(4, len(energies), -1)


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


names = ("n", "m_x", "m_y", "m_z")
for c in range(4):
    print(f"  channel {names[c]}: wedge vs whole {rel(W[c], H[c]):.3e} of its own max "
          f"{np.max(np.abs(H[c])):.4e}")
print(f"  values (the charge image): {rel(np.asarray(wedge.values), np.asarray(whole.values)):.3e}")

# controls from the raw sampled wedge
group = stm._refuse_a_reduced_k_set(system)
keep = stm._spatial_operations(group)
nop = len(keep)
channels = raw.reshape(raw.shape[:2] + (nop, -1))
anti = np.asarray(group.antiunitary)[keep]
print(f"  group {group.order}, spatial operations {nop}, anti-unitary among them {int(anti.sum())}")
unitary_only = channels[:, :, ~anti].mean(axis=2)
print(f"  control charge, tip images of the unitary half only: {rel(unitary_only[0], H[0]):.3e}")
no_turn = channels.mean(axis=2)
for c in range(1, 4):
    print(f"  control {names[c]} not turned back: {rel(no_turn[c], H[c]):.3e}")
rotations = np.asarray(group.rotations)[keep]
signs = np.sign(np.linalg.det(rotations)) * np.where(anti, -1.0, 1.0)
forward = channels.copy()
forward[1:] = np.einsum("s,sij,jesp->iesp", signs, rotations, channels[1:])
forward = forward.mean(axis=2)
nosign = channels.copy()
nosign[1:] = np.einsum("s,sji,jesp->iesp", np.sign(np.linalg.det(rotations)), rotations, channels[1:])
nosign = nosign.mean(axis=2)
for c in range(1, 4):
    print(f"  control {names[c]} turned by R not R^T: {rel(forward[c], H[c]):.3e}; "
          f"without the time-reversal sign: {rel(nosign[c], H[c]):.3e}")
