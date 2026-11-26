"""Verifier: symmetric against nosym/noinv SCF on hcp Ni with a moment, on ONE FFT grid.

At 40 Ry the two runs sit on (24, 24, 32) and (20, 20, 32) (fftgrids.log), because the
symmetric box is made commensurate with the translation (1/3, 2/3, 1/2) and a nosym box is
not; nr1..nr3 are refused, so the cutoff is lowered until both boxes coincide. If they do,
the two SCFs are run and compared: the only check here of the symmetric SCF density on a
nonsymmorphic magnetic group (the fixed-density identities share the density on both arms).

usage: scf_pair3.py <ecutwfc> [z|x]
"""
import sys
import time
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)

from defuqumat.basis.builder import build_basis
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo.upf import read_upf
from defuqumat.scf.driver import run_scf
from defuqumat.system.builder import build_system

PSEUDO = Path(defuqumat.__file__).resolve().parents[1] / "tests" / "data" / "pseudo"
ecut = float(sys.argv[1])
angles = {"z": "angle1(1) = 0.0, angle2(1) = 0.0",
          "x": "angle1(1) = 90.0, angle2(1) = 0.0"}[sys.argv[2] if len(sys.argv) > 2 else "z"]
TEXT = """&control
   calculation = 'scf'
/
&system
   ibrav = 4, celldm(1) = 4.71, celldm(3) = 1.63, nat = 2, ntyp = 1,
   noncolin = .true., lspinorb = .true., ecutwfc = {ecut}, nbnd = 56,{extra}
   occupations = 'smearing', smearing = 'mv', degauss = 0.02,
   starting_magnetization(1) = 0.3, {angles}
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
systems = {label: build_system(parse_pw_input(TEXT.format(ecut=ecut, extra=extra, angles=angles)))
           for label, extra in (("symmetric", ""),
                                ("nosym/noinv", " nosym = .true., noinv = .true.,"))}
grids = {label: tuple(build_basis(s).dense.grid) for label, s in systems.items()}
print(f"ecutwfc {ecut}: grids {grids}", flush=True)
if len(set(grids.values())) != 1:
    raise SystemExit("the two boxes differ at this cutoff; nothing run")
results = {}
for label, system in systems.items():
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    t0 = time.time()
    scf = run_scf(system, pseudos, conv_thr=1.0e-10, max_iterations=200)
    results[label] = scf
    print(f"{label}: nk {system.kpoints.nk}, nsym {len(system.symmetry_group(nosym=system.nosym).t_rev_array())}, "
          f"SCF {time.time() - t0:.0f} s, converged {scf.converged}, iterations {scf.iterations}, "
          f"E {scf.total_energy:.10f}, m {scf.magnetization_vector}, eF {scf.fermi_energy}",
          flush=True)
s, n = results["symmetric"], results["nosym/noinv"]
print(f"E(nosym) - E(symmetric) = {n.total_energy - s.total_energy:.3e} Ry; "
      f"|m| difference {abs(sum(n.magnetization_vector) - sum(s.magnetization_vector)):.3e}")
