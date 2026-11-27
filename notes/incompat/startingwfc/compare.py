"""One input under startingwfc 'atomic+random' and 'atomic': iterations and energy.

Usage: compare.py INPUT [NBND] [KEY=VALUE ...]
Prints the atomic orbital count against nbnd (the factor applies only when the
first is at least the second), then one line per start.
"""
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

path = Path(sys.argv[1])
nbnd = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
extra = {}
for item in sys.argv[3:]:
    key, value = item.split("=")
    extra[key] = float(value) if key in ("conv_thr", "mixing_beta") else value
if nbnd is not None:
    extra["nbnd"] = nbnd
energies = {}
for start in ("atomic+random", "atomic"):
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc = Calculator.from_file(path, pseudo_dir=REPO / "tests" / "data" / "pseudo",
                                    announce=False, startingwfc=start, **extra)
        scf = calc.get_scf()
    natomwfc = calc.calculation.npol * count_atomic_wavefunctions(
        calc.pseudos, calc.system.structure)
    bands = scf.eigenvalues.shape[-1]
    energies[start] = scf.total_energy
    print(f"{path.name} natomwfc {natomwfc} nbnd {bands} nspin {calc.system.nspin} "
          f"startingwfc {start}: E = {scf.total_energy:.12f} Ry, "
          f"{scf.iterations} it, accuracy {scf.accuracy:.2e}, "
          f"{time.time() - t0:.0f} s", flush=True)
print(f"difference {energies['atomic+random'] - energies['atomic']:.3e} Ry", flush=True)
