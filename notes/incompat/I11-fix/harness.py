"""Fix round of the I10/I11 re-land: the antiferromagnet guard's tolerance.

One arm per call, run from the worktree root under the one-python wrapper:

    py1.sh notes/incompat/I11-fix/harness.py floor     (Si started at 0.5: ratio, accuracy, guard)
    py1.sh notes/incompat/I11-fix/harness.py magnets   (O2, h3, the H-chain AFM: ratio, guard)
    py1.sh notes/incompat/I11-fix/harness.py front     (Calculator.get_elastic_constants on Si
                                                        started at 0.5, conv_thr 1e-6)

The cells and the started moment are the verifier's (``notes/incompat/I11-ver/harness.py``,
``arm_floor``, ``arm_afm``, ``arm_h3``, ``arm_o2``); here only the SCF runs, and the guard is
read on its density, so each arm takes seconds.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))

import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
assert str(Path(defuqumat.__file__).resolve()).startswith(str(WORKTREE.resolve())), "wrong package"

from defuqumat.io.pwin import read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

CASES = WORKTREE / "tests" / "data" / "qe"
PSEUDO = WORKTREE / "tests" / "data" / "pseudo"
UNPOLARIZED = {"nspin": 2, "tot_magnetization": 0.0,
               "starting_magnetization": {(1,): 0.0}}
WHOLE = {"memory_mode": "speed"}


def inputs(case, drop=(), **overrides):
    parsed = read_pw_input(CASES / f"{case}.in")
    for key in drop:
        parsed.namelists["system"].pop(key, None)
    parsed.namelists["system"].update(overrides)
    system = build_system(parsed)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def converged(system, pseudos, conv_thr):
    calculation = Calculation(system, pseudos, **WHOLE)
    t0 = time.time()
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=conv_thr,
                     max_iterations=300)
    print(f"  scf: converged={result.converged} accuracy={result.accuracy:.3e} "
          f"iterations={result.iterations} in {time.time() - t0:.1f} s", flush=True)
    assert result.converged
    return calculation, result


def ratio(density):
    d = np.asarray(density)
    return float(np.abs(d[0] - d[1]).max() / np.abs(d[0] + d[1]).max())


def guard_reads(calculation, result):
    """The density branch of the guard, as the entry point reaches it."""
    from defuqumat.response import elastic
    stop = getattr(result, "conv_thr", None)
    try:
        elastic._require_no_magnetization_density(calculation, result.density, stop)
        return f"passes (stop {stop})"
    except AttributeError:
        # Before the fix: the 1e-8 floor alone.
        try:
            elastic._require_a_measured_spin_state(
                _without_moment(calculation), result.density)
            return "passes (old rule, 1e-8)"
        except NotImplementedError as error:
            return "REFUSES, old rule (" + str(error)[:60] + "...)"
    except NotImplementedError as error:
        return "REFUSES (" + str(error)[:70] + "...)"


def _without_moment(calculation):
    """The calculation with ``tot_magnetization`` hidden, so only the density branch reads."""
    import types
    system = types.SimpleNamespace(occupations=calculation.system.occupations,
                                   tot_magnetization=0.0)
    return types.SimpleNamespace(nspin=calculation.nspin, noncolin=calculation.noncolin,
                                 system=system)


def arm_floor():
    for start, conv in [(0.0, 1e-12), (0.5, 1e-6), (0.5, 1e-8), (0.5, 1e-10),
                        (0.5, 1e-12), (0.5, 1e-14)]:
        system, pseudos = inputs("si-electrostriction", **{
            **UNPOLARIZED, "starting_magnetization": {(1,): start}})
        calculation, result = converged(system, pseudos, conv)
        r = ratio(result.density)
        acc = float(result.accuracy)
        print(f"floor si start={start} conv_thr={conv:g}: ratio {r:.3e}, "
              f"ratio/sqrt(conv_thr) {r / math.sqrt(conv):.3f}, accuracy {acc:.3e}, "
              f"ratio/sqrt(accuracy) {r / math.sqrt(acc) if acc > 0 else float('nan'):.3f} "
              f"-> guard {guard_reads(calculation, result)}", flush=True)


def arm_magnets():
    cells = {
        "o2": ("o2-fixed-lsda", (), {"nosym": True, "noinv": True}),
        "h3": ("h3-chain-lsda-fixed", (), {"nbnd": 4}),
        "afm": ("h-chain-afm", ("smearing", "degauss"),
                {"occupations": "fixed", "tot_magnetization": 0.0, "nbnd": 4}),
    }
    for name, (case, drop, overrides) in cells.items():
        for conv in (1e-6, 1e-12):
            system, pseudos = inputs(case, drop=drop, **overrides)
            calculation, result = converged(system, pseudos, conv)
            print(f"magnet {name} conv_thr={conv:g}: ratio {ratio(result.density):.3e} "
                  f"-> density branch {guard_reads(calculation, result)}", flush=True)


def arm_front():
    """The front door: the threshold of the cached state reaches the guard."""
    from defuqumat import Calculator
    for conv in (1e-6, 1e-10):
        system, pseudos = inputs("si-electrostriction", **{
            **UNPOLARIZED, "starting_magnetization": {(1,): 0.5}})
        calc = Calculator(system, pseudos, announce=False)
        t0 = time.time()
        scf = calc.get_scf(conv_thr=conv)
        print(f"front conv_thr={conv:g}: ratio {ratio(scf.density):.3e}, "
              f"recorded stop {getattr(scf, 'conv_thr', None)}", flush=True)
        try:
            constants = calc.get_elastic_constants()
            v = constants.voigt
            print(f"front conv_thr={conv:g}: ADMITTED, C11 {v[0, 0]:.6f} C12 {v[0, 1]:.6f} "
                  f"C44 {v[3, 3]:.6f} GPa in {time.time() - t0:.1f} s", flush=True)
        except NotImplementedError as error:
            print(f"front conv_thr={conv:g}: REFUSED ({str(error)[:90]}...)", flush=True)


def arm_front1():
    """The same door at nspin = 1 and the same stops: what the stop alone costs C_ij."""
    from defuqumat import Calculator
    for conv in (1e-6, 1e-10):
        system, pseudos = inputs("si-electrostriction")
        calc = Calculator(system, pseudos, announce=False)
        t0 = time.time()
        calc.get_scf(conv_thr=conv)
        v = calc.get_elastic_constants().voigt
        print(f"front1 nspin=1 conv_thr={conv:g}: C11 {v[0, 0]:.6f} C12 {v[0, 1]:.6f} "
              f"C44 {v[3, 3]:.6f} GPa in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    {"floor": arm_floor, "magnets": arm_magnets, "front": arm_front,
     "front1": arm_front1}[sys.argv[1]]()
