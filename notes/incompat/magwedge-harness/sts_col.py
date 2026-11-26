"""STS on the collinear (nspin = 2) wedge of bcc iron against the whole grid.

The guard refuses a collinear wedge, so this harness opens it for the measurement only.
"""
import time
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system
from defuqumat.system.wedge import wedge_group
import defuqumat.workflows.stm as stm
from defuqumat.workflows.stm import run_sts

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"

text = (CASES / "h3-chain-lsda-fixed.in").read_text().replace("nosym = .true.", "").replace("noinv = .true.", "").replace(" 1 1 8 0 0 0", " 2 2 8 0 0 0").replace(
    "occupations = 'fixed'", "occupations = 'smearing', smearing = 'gaussian', degauss = 0.01").replace(
    "tot_magnetization = 1", "B_field(3) = 0.03")
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
print(f"h3-col 2x2x8: wedge nk {system.kpoints.nk}, nspin {system.nspin}", flush=True)
t0 = time.time()
scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
print(f"SCF {time.time() - t0:.0f} s, m {scf.magnetization}, eF {scf.fermi_energy}", flush=True)

stm._refuse_a_reduced_k_set = lambda s: wedge_group(s, quantity="a tunnelling spectrum",
                                                    magnetic=True)
captured = []
original = stm.sample_spectrum


def recording(*args, **kwargs):
    out = original(*args, **kwargs)
    captured.append(np.array(out[0]))
    return out


stm.sample_spectrum = recording
energies = float(scf.fermi_energy) + np.linspace(-0.04, 0.04, 3)
geometry = dict(height=0.5, axis=0, shape=(6, 6))
whole = run_sts(system, pseudos, scf, energies=energies, grid=(2, 2, 8), nbnd=12,
                conv_thr=1.0e-12, **geometry)
captured.clear()
wedge = run_sts(system, pseudos, scf, energies=energies, kpoints=system.kpoints,
                nbnd=12, conv_thr=1.0e-12, **geometry)
raw = captured[0]
W = np.asarray(wedge.values_by_spin).reshape(2, len(energies), -1)
H = np.asarray(whole.values_by_spin).reshape(2, len(energies), -1)


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


for c, name in enumerate(("up", "down")):
    print(f"  channel {name}: wedge vs whole {rel(W[c], H[c]):.3e} of its own max "
          f"{np.max(np.abs(H[c])):.4e}")
group = wedge_group(system, quantity="probe", magnetic=True)
nop = len(stm._spatial_operations(group))
channels = raw.reshape(raw.shape[:2] + (nop, -1))
print(f"  group {group.order}, spatial operations {nop}")
print(f"  control, the tip alone (uncompleted): up {rel(channels[0, :, 0], H[0]):.3e}, "
      f"down {rel(channels[1, :, 0], H[1]):.3e}")
print(f"  control, channels swapped: {rel(channels.mean(axis=2)[::-1], H):.3e}")
