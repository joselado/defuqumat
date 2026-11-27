"""P204 review: the per-orbital miss of the mid-gap charges, s against p, ultrasoft Si2 (P171's cell)."""
import warnings
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.projwfc.projections import atomic_projections

np.set_printoptions(linewidth=200, precision=3)
PSEUDO = Path(defuqumat.__file__).parents[1] / "tests" / "data" / "pseudo"
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    calc = Calculator.from_keywords(
        pseudo_dir=PSEUDO, announce=False, conv_thr=1e-10, lattice="fcc", a=5.398,
        pseudos={"Si": "Si.pz-n-rrkjus_psl.0.1.UPF"},
        atoms=[("Si", (0.0, 0.0, 0.0)), ("Si", (0.25, 0.25, 0.25))],
        ecut=163.3, ecutrho=4 * 163.3, kmesh=(2, 2, 2))
    result = calc.get_scf()
reference = np.einsum("kb,kab->a", np.asarray(result.occupations),
                      np.asarray(atomic_projections(calc.calculation, result.wavefunctions))[0])
mid = 0.49772  # b_branch.log, the dense mid-gap
for broadening in (0.02, 0.01, 0.005):
    q = calc.get_kpm_pdos(broadening=broadening, reference_energy=mid).charges_at(mid)[0]
    print(f"broadening {broadening}: miss per orbital (s, p, p, p, s, p, p, p) {q - reference}", flush=True)
