"""Silicon and a magnetic cell under 'atomic+random' and 'atomic': iterations and energy.

* ``test-suite/pw_scf/scf.in``: silicon, LDA, ecutwfc 12, two k-points, 8 atomic
  orbitals and 4 bands; at the input's own conv_thr (none, so 1e-6) and at 1e-10.
* ``docs/figures/bands_silicon/si.in``: the silicon of the guide's SCF snippet
  (it prints "converged in 7 iterations", -15.83929992 Ry).
* ``tests/data/qe/o2-fixed-lsda.in`` at ``nbnd = 8``: triplet O2, ultrasoft, nspin 2,
  fixed occupations, tot_magnetization 2; 8 atomic orbitals, so the factor applies
  (the input's own nbnd = 9 tops up and would leave both arms the same run).
"""
import os
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import defuqumat  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.pseudo.atomic import count_atomic_wavefunctions  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
QE = Path(os.environ["DEFUQUMAT_QE_ROOT"])
PSEUDO = REPO / "tests" / "data" / "pseudo"
CASES = [
    (QE / "test-suite" / "pw_scf" / "scf.in", {}),
    (QE / "test-suite" / "pw_scf" / "scf.in", {"conv_thr": 1e-10}),
    (REPO / "docs" / "figures" / "bands_silicon" / "si.in", {}),
    (REPO / "tests" / "data" / "qe" / "o2-fixed-lsda.in", {"nbnd": 8}),
]
for path, options in CASES:
    energies = {}
    for start in ("atomic+random", "atomic"):
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calc = Calculator.from_file(path, pseudo_dir=PSEUDO, announce=False,
                                        startingwfc=start, **options)
            scf = calc.get_scf()
        natomwfc = calc.calculation.npol * count_atomic_wavefunctions(
            calc.pseudos, calc.system.structure)
        energies[start] = scf.total_energy
        moment = scf.absolute_magnetization
        print(f"{path.name} {options} natomwfc {natomwfc} nbnd {scf.eigenvalues.shape[-1]} "
              f"nspin {calc.system.nspin} startingwfc {start}: "
              f"E = {scf.total_energy:.12f} Ry, {scf.iterations} it, "
              f"accuracy {scf.accuracy:.2e}"
              + ("" if moment is None else f", |m| = {float(moment):.6f}")
              + f", {time.time() - t0:.0f} s", flush=True)
        del calc, scf
    print(f"  difference {energies['atomic+random'] - energies['atomic']:.3e} Ry",
          flush=True)
