import sys, warnings; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
W=Path(sys.argv[1]); D=Path(sys.argv[2])
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints
src=(W/"tests/data/qe/alas-ldau.in").read_text().replace("    nosym = .true.\n    noinv = .true.\n","    input_dft = 'tb09'\n    nbnd = 8\n    conv_thr = 1e-12\n") if False else (W/"tests/data/qe/alas-ldau.in").read_text().replace("    nosym = .true.\n    noinv = .true.\n","    input_dft = 'tb09'\n    nbnd = 8\n")
# PAW nspin=2
paw="""&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
  ecutwfc = 15.0, ecutrho = 120.0, nbnd = 8
  input_dft = 'tb09', nspin = 2, starting_magnetization(1) = 0.5
  occupations = 'smearing', smearing = 'gaussian', degauss = 0.02
/
&electrons
  conv_thr = 1e-12
/
ATOMIC_SPECIES
 Si 28.086 Si.pbe-n-kjpaw_psl.0.1.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 4 4 4 0 0 0
HUBBARD {atomic}
U Si-3p 3.0
"""
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.scf.driver import run_scf
from defuqumat.workflows.nscf import run_nscf
def sysof(t):
    s=build_system(parse_pw_input(t)); return s, tuple(read_upf(W/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
s,ps=sysof(paw); a=run_scf(s,ps,conv_thr=1e-12); b=a
m=np.asarray(a.density); print("PAW nspin=2: M =", float((m[0]-m[1]).sum()), "solvers dE", abs(a.total_energy-b.total_energy), "dns", np.abs(np.asarray(a.ns)-np.asarray(b.ns)).max(), flush=True)
n=run_nscf(s,ps,a.density,s.kpoints,ns=a.ns,tau=a.tau,becsum=a.becsum,conv_thr=1e-10); n0=run_nscf(s,ps,a.density,s.kpoints,ns=0*a.ns,tau=a.tau,becsum=a.becsum,conv_thr=1e-10)
e=np.asarray(a.eigenvalues)[...,:4]; print("PAW nspin=2 NSCF:", np.abs(np.asarray(n.eigenvalues)[...,:4]-e).max(), "ns=0:", np.abs(np.asarray(n0.eigenvalues)[...,:4]-e).max(), flush=True)
# fcc H nspin=2 U=0 identity
raw=(W/"tests/data/qe/h-fcc-magnon-ldau.in").read_text().replace("1.0d-10","1.0d-12").replace("    nspin = 2\n","    nspin = 2\n    input_dft = 'tb09'\n")
z=run_scf(*sysof(raw.replace("U H-1s 2.0","U H-1s 0.0")),conv_thr=1e-12); c=run_scf(*sysof(raw.split("HUBBARD")[0]),conv_thr=1e-12)
print("fcc H nspin=2 U=0 vs no U: dE", abs(z.total_energy-c.total_energy), "deig", np.abs(np.asarray(z.eigenvalues)-np.asarray(c.eigenvalues)).max(), flush=True)
