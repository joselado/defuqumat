"""The probe of probe_terms.py on any pw.x input: python probe_variant.py <input.in> <pseudo_dir>.

Writes <input stem>_ours.json beside itself: energy terms, raw analytic force terms,
the autodiff stress terms in kbar and the analytic core and xc stress terms.
"""
import json
import sys
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.calculator import Calculator
from defuqumat.forces.analytic import analytic_forces
from defuqumat.forces.energy import state_from_result
from defuqumat.stress import analytic_terms, compute_stress

RY_KBAR = 147105.078
path, pseudo = Path(sys.argv[1]), sys.argv[2]
calc = Calculator.from_file(path, pseudo_dir=pseudo)
result = calc.get_scf()
state = state_from_result(result)
_, terms = analytic_forces(calc.calculation, state)
st = compute_stress(calc.calculation, result, terms=True)
ana = analytic_terms(calc.calculation, state)
rec = {
    "total_energy": float(result.total_energy),
    "energy_terms": {k: float(v) for k, v in result.energy_terms.items()},
    "force_terms_raw": {k: np.asarray(v).tolist() for k, v in terms.items()},
    "stress": np.asarray(st.tensor).tolist(),
    "stress_terms_kbar": {k: (np.asarray(v) * RY_KBAR).tolist() for k, v in st.terms.items()},
    "analytic_terms_kbar": {k: (np.asarray(v) * RY_KBAR).tolist() for k, v in ana.items()},
}
out = Path(__file__).resolve().parent / f"{path.stem}_ours.json"
out.write_text(json.dumps(rec, indent=1))
print("E", rec["total_energy"], "core force", np.asarray(rec["force_terms_raw"]["core"]).round(8).tolist())
print("wrote", out)
