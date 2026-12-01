"""Term-by-term forces and stress of the tilted hBN layer, for the second read of iso-2d.

Usage: python probe_terms.py <cut|3d> <conv_thr> [<conv_thr> ...]

Prints, per conv_thr: the energy, the force terms per atom (analytic route, raw, before
the net-force subtraction), the final forces of both routes, the stress tensor and its
autodiff terms in kbar, and the analytic cut terms. Writes probe_<arm>.json beside itself.
The pw.x numbers to compare with are review/iso2d/pw/tilt-ref.out (cut) and tilt3d-ref.out
(3D) on D22, both at conv_thr = 1e-13, verbosity = 'high'.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat.calculator import Calculator
from defuqumat.forces.analytic import analytic_forces
from defuqumat.forces.energy import state_from_result
from defuqumat.stress import analytic_terms, compute_stress

HERE = Path(__file__).resolve().parent
ROOT = Path(defuqumat.__file__).resolve().parents[1]
TEXT = (ROOT / "tests" / "data" / "qe" / "hbn-tilt-2d.in").read_text()
RY_KBAR = 147105.078  # QE's ry_kbar to the digits that matter here

arm = sys.argv[1]
thrs = [float(x) for x in sys.argv[2:]]
out = {}
for thr in thrs:
    text = TEXT.replace("conv_thr = 1.0d-11", f"conv_thr = {thr:.1e}")
    if arm == "3d":
        text = text.replace("assume_isolated='2D',", "")
    t0 = time.time()
    calc = Calculator.from_text(text, pseudo_dir=ROOT / "tests" / "data" / "pseudo")
    result = calc.get_scf()
    t1 = time.time()
    state = state_from_result(result)
    total_a, terms_a = analytic_forces(calc.calculation, state)
    f_auto = calc.get_forces()
    f_ana = calc.get_forces(method="analytic")
    st = compute_stress(calc.calculation, result, terms=True)
    ana = analytic_terms(calc.calculation, state)
    rec = {
        "scf_seconds": t1 - t0,
        "converged": bool(result.converged),
        "iterations": int(getattr(result, "iterations", -1)),
        "total_energy": float(result.total_energy),
        "energy_terms": {k: float(v) for k, v in result.energy_terms.items()},
        "force_terms_raw": {k: np.asarray(v).tolist() for k, v in terms_a.items()},
        "force_analytic_raw_total": np.asarray(total_a).tolist(),
        "forces_autodiff": np.asarray(f_auto.forces).tolist(),
        "net_autodiff": np.asarray(f_auto.total_before_correction).tolist(),
        "forces_analytic": np.asarray(f_ana.forces).tolist(),
        "net_analytic": np.asarray(f_ana.total_before_correction).tolist(),
        "stress": np.asarray(st.tensor).tolist(),
        "stress_terms_kbar": {k: (np.asarray(v) * RY_KBAR).tolist() for k, v in st.terms.items()},
        "analytic_terms_kbar": {k: (np.asarray(v) * RY_KBAR).tolist() for k, v in ana.items()},
    }
    out[f"{thr:.0e}"] = rec
    print(f"== {arm} conv_thr {thr:.0e}: E {rec['total_energy']:.10f} "
          f"converged {rec['converged']} in {t1 - t0:.1f} s", flush=True)
    for k, v in rec["force_terms_raw"].items():
        print(f"  force {k:15s}", np.array2string(np.asarray(v), precision=8,
                                                   floatmode="fixed"), flush=True)
    print("  net autodiff", rec["net_autodiff"], "net analytic", rec["net_analytic"])
    print("  forces autodiff", np.array2string(np.asarray(rec["forces_autodiff"]), precision=8, floatmode="fixed"))
    print("  forces analytic", np.array2string(np.asarray(rec["forces_analytic"]), precision=8, floatmode="fixed"))
    print("  stress Ry/bohr^3\n", np.array2string(np.asarray(rec["stress"]), precision=8, floatmode="fixed"))
    for k, v in rec["stress_terms_kbar"].items():
        print(f"  stress {k:10s} kbar", np.array2string(np.asarray(v), precision=2, floatmode="fixed"))
    for k, v in rec["analytic_terms_kbar"].items():
        print(f"  analytic {k:10s} kbar", np.array2string(np.asarray(v), precision=2, floatmode="fixed"))
    (HERE / f"probe_{arm}.json").write_text(json.dumps(out, indent=1))
