"""Fire every refusal of the cutoff that the fast tests do not reach on its own. No SCF.

Usage: PYTHONPATH=<worktree> python guards.py <worktree>
Each line prints the guard, whether it fired, and the head of its message.
"""
import sys
from pathlib import Path

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.calculator import Calculator

DATA = Path(sys.argv[1]) / "tests" / "data"


def hbn(control="", cell=None):
    cell = cell or " 4.6895 0.0 0.0\n -2.34475 4.061227 0.0\n 0.0 0.0 28.137\n"
    return f"""
 &control
    calculation = 'scf'
    {control}
 /
 &system
    ibrav = 0, nat = 2, ntyp = 2, ecutwfc = 20, assume_isolated = '2D'
 /
 &electrons
 /
ATOMIC_SPECIES
 B 10.81 B-PBE.upf
 N 14.007 N-PBE.upf
ATOMIC_POSITIONS crystal
 B 0.0 0.0 0.0
 N 0.666666666667 0.333333333333 0.0
CELL_PARAMETERS bohr
{cell}K_POINTS automatic
 2 2 1 0 0 0
"""


def fire(name, call, match):
    try:
        call()
    except (NotImplementedError, ValueError) as error:
        text = str(error)
        print(f"{name}: fired={match in text} ({type(error).__name__}: {text[:110]})", flush=True)
        return
    except Exception as error:  # a guard that does not fire lands in the workflow itself
        print(f"{name}: NOT the guard ({type(error).__name__}: {str(error)[:110]})", flush=True)
        return
    print(f"{name}: did not fire", flush=True)


layer = Calculator.from_text(hbn(), pseudo_dir=DATA / "pseudo")
system, pseudos = layer.system, layer.pseudos
from defuqumat.workflows.magnons import run_magnon_dispersion, run_spin_susceptibility
from defuqumat.workflows.tddft import run_absorption
from defuqumat.ultracell.driver import run_ultracell

fire("run_absorption", lambda: run_absorption(system, pseudos, None, [0.1]), "2D Coulomb cutoff")
fire("run_ultracell", lambda: run_ultracell(system, pseudos, None, (2, 1, 1)), "2D Coulomb cutoff")
fire("run_spin_susceptibility",
     lambda: run_spin_susceptibility(system, pseudos, None, (0, 0, 0), [0.1]), "2D Coulomb cutoff")
fire("run_magnon_dispersion",
     lambda: run_magnon_dispersion(system, pseudos, None, [(0, 0, 0)], [0.1]), "2D Coulomb cutoff")
fire("dipfield", lambda: Calculator.from_text(hbn("dipfield = .true."),
                                              pseudo_dir=DATA / "pseudo"), "dipfield")
fire("a3 along -z", lambda: Calculator.from_text(
    hbn(cell=" 4.6895 0.0 0.0\n -2.34475 4.061227 0.0\n 0.0 0.0 -28.137\n"),
    pseudo_dir=DATA / "pseudo"), "+z")
fire("get_phonons(method='finite')", lambda: layer.get_phonons(method="finite"), "2D Coulomb cutoff")
