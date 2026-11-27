"""Verifier: STS on a non-magnetic spinor wedge (still refused on nc/magwedge) against the whole grid.

usage: sts_spinor.py <cell> [height]
  cell: pt   pt-soc.in (fcc Pt, Pt.rel-pz-n-rrkjus, ultrasoft, smeared), unshifted 4x4x4
        se   se-trigonal-soc.in (Se.rel-pbe-nc-sg15, norm-conserving, insulator) without
             nosym/noinv, unshifted 3x3x3
  nb   bcc Nb, Nb.rel-pbe-nc-sg15 (norm-conserving, fully relativistic), 30 Ry, smeared
       metal with no moment, unshifted 4x4x4

The refusal of a non-magnetic spinor wedge is bypassed here, in this process only, by
replacing stm._refuse_a_reduced_k_set with the wedge_group call it ends in.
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
from defuqumat.system.wedge import wedge_group
import defuqumat.workflows.stm as stm
from defuqumat.workflows.stm import run_sts

ROOT = Path(defuqumat.__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
cell = sys.argv[1]
height = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35

if cell == "pt":
    grid, nbnd = (4, 4, 4), 16
    text = (CASES / "pt-soc.in").read_text().replace("2 2 2 0 0 0", "4 4 4 0 0 0")
elif cell == "se":
    grid, nbnd = (3, 3, 3), 30
    text = (CASES / "se-trigonal-soc.in").read_text().replace(
        "nosym = .true., noinv = .true.,", "").replace(" 2 2 2 0 0 0", " 3 3 3 0 0 0")
elif cell == "nb":
    grid, nbnd = (4, 4, 4), 22
    text = """&control
   calculation = 'scf'
/
&system
   ibrav = 3, celldm(1) = 6.24, nat = 1, ntyp = 1, ecutwfc = 30.0,
   noncolin = .true., lspinorb = .true.,
   occupations = 'smearing', smearing = 'mv', degauss = 0.02
/
&electrons
   conv_thr = 1.0e-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
Nb 92.906 Nb.rel-pbe-nc-sg15.UPF
ATOMIC_POSITIONS crystal
Nb 0.0 0.0 0.0
K_POINTS automatic
4 4 4 0 0 0
"""
else:
    raise SystemExit(cell)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
print(f"{cell}: wedge nk {system.kpoints.nk}, noncolin {system.noncolin}, nspin_mag "
      f"{system.nspin_mag}", flush=True)
try:
    stm._refuse_a_reduced_k_set(system)
    print("  the refusal did not fire", flush=True)
except NotImplementedError as error:
    print(f"  the refusal fires: {str(error)[:90]}...", flush=True)
stm._refuse_a_reduced_k_set = lambda s: wedge_group(s, quantity="a tunnelling spectrum",
                                                    magnetic=True)

t0 = time.time()
scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
print(f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, eF {scf.fermi_energy}, "
      f"homo {scf.homo}, lumo {scf.lumo}", flush=True)

captured = []
original = stm.sample_spectrum


def recording(*args, **kwargs):
    out = original(*args, **kwargs)
    captured.append(np.array(out[0]))
    return out


stm.sample_spectrum = recording
if scf.fermi_energy is not None:
    energies = float(scf.fermi_energy) + np.linspace(-0.04, 0.04, 3)
    width = None
else:
    energies = np.array([scf.homo - 0.04, scf.homo - 0.02, scf.homo])
    width = 0.01
geometry = dict(height=height, axis=2, shape=(6, 6))
t0 = time.time()
whole = run_sts(system, pseudos, scf, energies=energies, grid=grid, nbnd=nbnd,
                conv_thr=1.0e-12, width=width, **geometry)
t1 = time.time()
captured.clear()
wedge = run_sts(system, pseudos, scf, energies=energies, kpoints=system.kpoints, nbnd=nbnd,
                conv_thr=1.0e-12, width=width, **geometry)
raw = captured[0]
print(f"whole {t1 - t0:.0f} s, wedge {time.time() - t1:.0f} s; raw wedge channels {raw.shape}")
W, H = (np.asarray(s.values if s.values_by_spin is None else s.values_by_spin)
        for s in (wedge, whole))


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


print(f"  channels {W.shape}: wedge vs whole {rel(W, H):.3e} of max {np.max(np.abs(H)):.4e}")
print(f"  values: {rel(np.asarray(wedge.values), np.asarray(whole.values)):.3e}")
group = wedge_group(system, quantity="probe", magnetic=True)
keep = stm._spatial_operations(group)
nop = len(keep)
channels = raw.reshape(raw.shape[:2] + (nop, -1))
H0 = H.reshape(channels.shape[0], channels.shape[1], -1)
print(f"  group {group.order}, spatial operations {nop}")
print(f"  control: the tip alone (no images) {rel(channels[:, :, 0], H0):.3e}; the first half "
      f"of the images only {rel(channels[:, :, : max(1, nop // 2)].mean(axis=2), H0):.3e}")
