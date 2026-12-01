import sys, time, json, warnings
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import equinox as eqx
import defuqumat
from defuqumat import Calculator
from defuqumat.scf.driver import Calculation
from defuqumat.system.kpoints import KPoints
from defuqumat.workflows.nscf import fixed_density_hamiltonians, fixed_density_ethr

HERE = Path(__file__).parent
REPO = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
assert str(REPO) in defuqumat.__file__, defuqumat.__file__
ECUT = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
NSCF = 24
NREF = 48
KSEL = [0, 2, 4, 7]   # Gamma, mid Gamma-M, M, K of the 12-point path


def input_text(nbnd):
    return f"""
 &control
    calculation = 'scf'
    prefix = 'nbse2-probe'
 /
 &system
    ibrav = 4, celldm(1) = 6.5044373210, celldm(3) = 5.2295177223,
    nat = 3, ntyp = 2,
    ecutwfc = {ECUT},
    occupations = 'smearing', smearing = 'mv', degauss = 0.005,
    nbnd = {nbnd},
 /
 &electrons
    conv_thr = 1.0d-10
 /
ATOMIC_SPECIES
 Nb  92.906  Nb.pbe-nc-sg15.UPF
 Se  78.971  Se.pbe-nc-sg15.UPF
ATOMIC_POSITIONS (crystal)
 Nb  0.0000000000  0.0000000000  0.0000000000
 Se  0.3333333333  0.6666666667  0.0933533333
 Se  0.3333333333  0.6666666667  -0.0933533333
K_POINTS {{automatic}}
 3 3 1 0 0 0
"""


def calculator(nbnd=NSCF):
    f = HERE / f"nbse2-{nbnd}.in"
    f.write_text(input_text(nbnd))
    return Calculator.from_file(f, pseudo_dir=REPO / "tests/data/pseudo")


def path_hamiltonian(calc, density):
    verts = np.array([[0, 0, 0], [0.5, 0, 0], [1/3, 1/3, 0], [0, 0, 0]])
    kp = KPoints.band_path(verts, [4, 3, 4, 1], calc.system.cell, crystal=True)
    from defuqumat.scf.driver import _kpoints_rows
    kp = _kpoints_rows(kp, np.array(KSEL))
    system = eqx.tree_at(lambda s: s.kpoints, calc.system, kp)
    calculation = Calculation(system, calc.pseudos)
    (ham,) = fixed_density_hamiltonians(calculation, jnp.asarray(density))
    return calculation, ham
