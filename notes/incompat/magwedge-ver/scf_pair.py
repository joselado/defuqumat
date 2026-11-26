"""Verifier: the symmetric SCF of a magnetic cell against its own nosym/noinv SCF.

usage: scf_pair.py <cell>
  hcpni-z   hcp Ni at 40 Ry, moment along c, 3x3x2 (24 operations, 12 with t = (1/3,2/3,1/2));
            the symmetric energy is hcpni-z-sts.log's -661.3493920249
  ni-z      fcc Ni (ni-soc-nosym.in as committed, nosym), moment along z, 4x4x4 (symmorphic);
            the symmetric energy is magwedge-harness/ni-z.log's -335.1671362307

Asked by nosym-arm.log, where on hcp Ni along x (3x3x3) the symmetric SCF and its nosym/noinv
twin differ by 6.9e-5 Ry: is that the nonsymmorphic group, or any magnetic group?
"""
import sys
import time
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system

ROOT = Path(defuqumat.__file__).resolve().parents[1]
PSEUDO = ROOT / "tests" / "data" / "pseudo"
cell = sys.argv[1]
if cell == "hcpni-z":
    text = """&control
   calculation = 'scf'
/
&system
   ibrav = 4, celldm(1) = 4.71, celldm(3) = 1.63, nat = 2, ntyp = 1,
   noncolin = .true., lspinorb = .true., ecutwfc = 40.0, nbnd = 56,
   nosym = .true., noinv = .true.,
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.3, angle1(1) = 0.0, angle2(1) = 0.0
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
3 3 2 0 0 0
"""
    reference = -661.3493920249
elif cell == "ni-z":
    text = (ROOT / "tests" / "data" / "qe" / "ni-soc-nosym.in").read_text().replace(
        "nosym = .true.,", "nosym = .true., noinv = .true.,")
    reference = -335.1671362307
else:
    raise SystemExit(cell)
system = build_system(parse_pw_input(text))
pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
print(f"{cell} nosym/noinv: nk {system.kpoints.nk}", flush=True)
t0 = time.time()
scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
print(f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations {scf.iterations}, "
      f"E {scf.total_energy:.10f}, m {scf.magnetization_vector}, eF {scf.fermi_energy}")
print(f"E(nosym) - E(symmetric) = {scf.total_energy - reference:.3e} Ry")
