"""Verifier: the same symmetric-against-nosym SCF pair on hcp Ni without a moment.

scf_pair.py found the symmetric SCF of hcp Ni (moment along c, 24 operations, 12 with the
translation (1/3, 2/3, 1/2)) 6.7e-5 Ry above its nosym/noinv twin, and fcc Ni (symmorphic)
equal to 2e-11. This pair is the same hcp cell, spin-orbit coupling on, no moment
(starting_magnetization = 0), so the group has the same translations and no t_rev: if it
agrees, the gap belongs to the magnetic symmetrisation with a translation.
"""
import time
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system

PSEUDO = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "pseudo"
TEXT = """&control
   calculation = 'scf'
/
&system
   ibrav = 4, celldm(1) = 4.71, celldm(3) = 1.63, nat = 2, ntyp = 1,
   noncolin = .true., lspinorb = .true., ecutwfc = 40.0, nbnd = 56,{extra}
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.0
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
energies = {}
for label, extra in (("symmetric", ""), ("nosym/noinv", " nosym = .true., noinv = .true.,")):
    system = build_system(parse_pw_input(TEXT.format(extra=extra)))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    nsym = len(system.symmetry_group(nosym=bool(extra)).t_rev_array())
    t0 = time.time()
    scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
    energies[label] = scf.total_energy
    print(f"{label}: nk {system.kpoints.nk}, nsym {nsym}, nspin_mag {system.nspin_mag}, "
          f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations "
          f"{scf.iterations}, E {scf.total_energy:.10f}, eF {scf.fermi_energy}", flush=True)
print(f"E(nosym) - E(symmetric) = {energies['nosym/noinv'] - energies['symmetric']:.3e} Ry")
