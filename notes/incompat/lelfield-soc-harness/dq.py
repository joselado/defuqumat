"""lelfield with spin-orbit coupling on a norm-conserving dataset: the measurements.

Run from the worktree root with PYTHONPATH pointing at it, under py1.sh:

    PYTHONPATH=$PWD $PY1 notes/incompat/lelfield-soc-harness/dq.py <mode> <out.json> [case]

Modes (each writes its numbers to the JSON file and prints them):
  pwx      the pw_electric chain (0, 0.001 from 0, 0.002 from 0.001) and the forces
  control  the same chain at soc_scale = 0 (the coupling switched off, lspinorb kept)
  fields   el_pol at +-E for E = 0.001 and 0.0005, each from the zero-field state
  stern    epsilon_inf from the Sternheimer route on the same k-points, no field
"""

import json
import sys
import time
from pathlib import Path

import defuqumat

print("defuqumat from", defuqumat.__file__, flush=True)

import numpy as np

from defuqumat.forces import compute_forces
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf import Calculation, run_scf
from defuqumat.system import build_system

REPO = Path(__file__).resolve().parents[3]
CASES = REPO / "tests" / "data" / "qe"
PSEUDO = REPO / "tests" / "data" / "pseudo"
assert Path(defuqumat.__file__).resolve().is_relative_to(REPO), "not the worktree's defuqumat"


def load(case, efield, soc_scale=1.0, text=None):
    text = text or (CASES / f"{case}.in").read_text()
    text = text.replace("efield=0.001", f"efield={efield}")
    system = build_system(parse_pw_input(text))
    if soc_scale != 1.0:
        system = system.with_soc_scale(soc_scale)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos, Calculation(system, pseudos)


def run(case, efield, start=None, soc_scale=1.0):
    t0 = time.perf_counter()
    system, pseudos, calculation = load(case, efield, soc_scale)
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-11,
                     mixing_beta=0.5, max_iterations=100, starting_from=start)
    assert result.converged
    el, ion, acc = result.berry_dipoles
    print(f"  E = {efield:+.4f}: total {result.total_energy:.11f} Ry, el_pol {el:.10f}, "
          f"ion_pol {ion:.10f}, acc {acc}, {result.iterations} iterations, "
          f"{time.perf_counter() - t0:.1f} s", flush=True)
    return calculation, result


def record(result):
    el, ion, acc = result.berry_dipoles
    return {"total": float(result.total_energy), "el_pol": float(el), "ion_pol": float(ion),
            "acc": float(acc), "iterations": int(result.iterations)}


def chain(case, soc_scale=1.0, forces=True):
    out = {}
    _, zero = run(case, 0.0, soc_scale=soc_scale)
    out["zero"] = record(zero)
    calculation, field = run(case, 0.001, start=zero, soc_scale=soc_scale)
    out["field"] = record(field)
    if forces:
        t0 = time.perf_counter()
        f = np.asarray(compute_forces(calculation, field, method="autodiff").forces)
        out["field"]["forces"] = f.tolist()
        print(f"  forces (autodiff, {time.perf_counter() - t0:.1f} s):\n{f}", flush=True)
    _, double = run(case, 0.002, start=field, soc_scale=soc_scale)
    out["double"] = record(double)
    return out


def fields(case):
    out = {}
    _, zero = run(case, 0.0)
    out["zero"] = record(zero)
    calculation = None
    for e in (0.001, -0.001, 0.0005, -0.0005):
        calculation, r = run(case, e, start=zero)
        out[f"{e:+.4f}"] = record(r)
    out["volume"] = float(calculation.system.cell.volume)
    return out


def stern(case):
    """epsilon_inf on the same k-points with no field: the Sternheimer route refuses lelfield."""
    from defuqumat.response.efield import dielectric_tensor

    text = (CASES / f"{case}.in").read_text()
    text = text.replace("lelfield = .true., gdir = 3, nppstr = 4, nberrycyc = 3", "")
    text = text.replace("lelfield = .true., gdir = 3, nppstr = 8, nberrycyc = 3", "")
    control = text.split("&control", 1)[1].split("/", 1)[0]
    assert "lelfield" not in control, "the field is still on"
    system, pseudos, calculation = load(case, 0.0, text=text)
    t0 = time.perf_counter()
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-11,
                     mixing_beta=0.5, max_iterations=100)
    print(f"  ground state {result.total_energy:.11f} Ry, {time.perf_counter() - t0:.1f} s",
          flush=True)
    t0 = time.perf_counter()
    tensor = dielectric_tensor(calculation, result.wavefunctions, result.eigenvalues,
                               result.density, result.becsum, born_charges=False,
                               threshold=1e-12, tr2=1e-16)
    eps = np.asarray(tensor.epsilon)
    print(f"  epsilon_inf ({time.perf_counter() - t0:.1f} s):\n{eps}", flush=True)
    return {"total": float(result.total_energy), "epsilon": eps.tolist(),
            "volume": float(calculation.system.cell.volume)}


if __name__ == "__main__":
    mode, target = sys.argv[1], Path(sys.argv[2])
    case = sys.argv[3] if len(sys.argv) > 3 else "se-trigonal-soc-lelfield"
    print(f"{mode} on {case}", flush=True)
    if mode == "pwx":
        numbers = chain(case)
    elif mode == "control":
        numbers = chain(case, soc_scale=0.0, forces=False)
    elif mode == "fields":
        numbers = fields(case)
    elif mode == "stern":
        numbers = stern(case)
    else:
        raise SystemExit(f"unknown mode {mode}")
    target.write_text(json.dumps(numbers, indent=1))
    print("written", target)
