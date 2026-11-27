"""The two printed outputs of the guide that the new start can move, under both starts.

* ``docs/guide/performance.md``, "How many k-points at once": silicon of
  ``si.in`` at ``k_batch`` 1 and None (it prints -15.839299916940 Ry, 7 iterations).
* ``docs/guide/ground-state.md``, ``becsum_conv_thr``: two-atom PAW silicon
  (``Si.pbe-n-kjpaw_psl.0.1.UPF``, 15/120 Ry, 2x2x2) at ``conv_thr = 1e-6``, with
  and without ``becsum_conv_thr = 1e-7`` (it prints 5 iterations, -93.2574343738 Ry,
  and 11 iterations, -93.2574344511 Ry). The cell is rebuilt from the page's
  sentence, so the ``'atomic'`` arm is the check that it is the page's cell.
"""
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import defuqumat  # noqa: E402
from defuqumat import Calculator  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
PSEUDO = str(REPO / "tests" / "data" / "pseudo")
PAW = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 2, celldm(1) = 10.20, nat = 2, ntyp = 1,
    ecutwfc = 15.0, ecutrho = 120.0
 /
 &electrons
 /
ATOMIC_SPECIES
 Si  28.086  Si.pbe-n-kjpaw_psl.0.1.UPF
ATOMIC_POSITIONS (alat)
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS (automatic)
 2 2 2 0 0 0
"""
if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for start in ("atomic+random", "atomic"):
        print(f"== startingwfc {start}", flush=True)
        for k_batch in (1, None):
            calc = Calculator.from_file(REPO / "docs/figures/bands_silicon/si.in",
                                        pseudo_dir=PSEUDO, k_batch=k_batch,
                                        startingwfc=start, announce=False)
            scf = calc.get_scf()
            print(f"k_batch={k_batch}: {calc.system.kpoints.nk} k-points, "
                  f"{scf.iterations} iterations, E = {scf.total_energy:.12f} Ry",
                  flush=True)
        silicon = Calculator.from_text(PAW, PSEUDO, startingwfc=start, announce=False)
        for options in ({}, {"becsum_conv_thr": 1e-7}):
            scf = silicon.get_scf(conv_thr=1e-6, **options)
            print(f"{options}: {scf.iterations} iterations, E = {scf.total_energy:.10f} Ry, "
                  f"becsum change {scf.history[-1]['becsum_accuracy']:.1e}", flush=True)
