"""lelfield with spin-orbit coupling on a norm-conserving dataset: the measurements.

Run from the worktree root with PYTHONPATH pointing at it, under py1.sh:

    PYTHONPATH=$PWD $PY1 notes/incompat/lelfield-soc-harness/dq.py <mode> <out.json> [nppstr] [fields] [transverse]

Modes (each writes its numbers to the JSON file and prints them):
  pwx      the pw_electric chain (0, 0.001 from 0, 0.002 from 0.001) and the forces
  control  the same chain at soc_scale = 0 (the coupling switched off, lspinorb kept)
  fields   el_pol at +-E for each E of the comma-separated list, each from the zero-field state
  stern    epsilon_inf from the Sternheimer route on the same k-points, no field

``nppstr`` (default 4) rewrites the strings: nppstr points along z at the four
transverse points (kx, ky) in {0, 1/2}^2, or at kx = ky = 0 alone with transverse = 1.
"""

import json
import os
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
CASE = "se-trigonal-soc-lelfield"
#: The SCF stop; the pw.x references are at 1e-13 (the input says so).
CONV_THR = float(os.environ.get("DQ_CONV_THR", "1e-13"))
assert Path(defuqumat.__file__).resolve().is_relative_to(REPO), "not the worktree's defuqumat"


def strings_text(nppstr, transverse=2):
    """The case with strings of ``nppstr`` points along z at the four transverse points
    (kx, ky) in {0, 1/2}^2 (``transverse = 2``) or at kx = ky = 0 alone (1)."""
    text = (CASES / f"{CASE}.in").read_text()
    if nppstr == 4 and transverse == 2:
        return text
    text = text.replace("nppstr = 4", f"nppstr = {nppstr}")
    points = [f" {x} {y} {j / nppstr:.12f} 1" for x, y in
              ([(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)] if transverse == 2
               else [(0.0, 0.0)]) for j in range(nppstr)]
    head = text[: text.index("K_POINTS")]
    return head + f"K_POINTS crystal\n{len(points)}\n" + "\n".join(points) + "\n"


def load(text, efield, soc_scale=1.0):
    text = text.replace("efield=0.001", f"efield={efield}")
    system = build_system(parse_pw_input(text))
    if soc_scale != 1.0:
        system = system.with_soc_scale(soc_scale)
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos, Calculation(system, pseudos)


def run(text, efield, start=None, soc_scale=1.0):
    t0 = time.perf_counter()
    system, pseudos, calculation = load(text, efield, soc_scale)
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=CONV_THR,
                     mixing_beta=0.5, max_iterations=100, starting_from=start)
    assert result.converged
    el, ion, acc = result.berry_dipoles
    phases = calculation.berry_field.string_phases(result.wavefunctions, calculation)
    print(f"  E = {efield:+.5f}: total {result.total_energy:.11f} Ry, el_pol {el:.10f}, "
          f"ion_pol {ion:.10f}, acc {acc}, {result.iterations} iterations, "
          f"{time.perf_counter() - t0:.1f} s; string phases {np.round(phases, 6).tolist()}",
          flush=True)
    return calculation, result


def record(result):
    el, ion, acc = result.berry_dipoles
    return {"total": float(result.total_energy), "el_pol": float(el), "ion_pol": float(ion),
            "acc": float(acc), "iterations": int(result.iterations)}


def chain(text, soc_scale=1.0, forces=True):
    out = {}
    _, zero = run(text, 0.0, soc_scale=soc_scale)
    out["zero"] = record(zero)
    calculation, field = run(text, 0.001, start=zero, soc_scale=soc_scale)
    out["field"] = record(field)
    if forces:
        t0 = time.perf_counter()
        f = np.asarray(compute_forces(calculation, field, method="autodiff").forces)
        out["field"]["forces"] = f.tolist()
        print(f"  forces (autodiff, {time.perf_counter() - t0:.1f} s):\n{f}", flush=True)
    _, double = run(text, 0.002, start=field, soc_scale=soc_scale)
    out["double"] = record(double)
    return out


def fields(text, values):
    out = {}
    calculation, zero = run(text, 0.0)
    out["zero"] = record(zero)
    for e in values:
        for signed in (e, -e):
            _, r = run(text, signed, start=zero)
            out[f"{signed:+.6f}"] = record(r)
    out["volume"] = float(calculation.system.cell.volume)
    return out


def stern(text, nppstr, transverse=2):
    """epsilon_inf on the same k-points with no field: the Sternheimer route refuses lelfield."""
    from defuqumat.response.efield import dielectric_tensor

    strings = build_system(parse_pw_input(text))
    text = text.replace(f"lelfield = .true., gdir = 3, nppstr = {nppstr}, nberrycyc = 3", "")
    control = text.split("&control", 1)[1].split("/", 1)[0]
    assert "lelfield" not in control, "the field is still on"
    text = text[: text.index("K_POINTS")] + f"K_POINTS automatic\n{transverse} {transverse} {nppstr} 0 0 0\n"
    system, pseudos, calculation = load(text, 0.0)
    # the same points as the strings, as a set
    a = np.round(np.asarray(strings.kpoints.crystal(strings.cell)) % 1.0, 8) % 1.0
    b = np.round(np.asarray(system.kpoints.crystal(system.cell)) % 1.0, 8) % 1.0
    assert sorted(map(tuple, a)) == sorted(map(tuple, b)), "not the strings' k-points"
    t0 = time.perf_counter()
    result = run_scf(system, pseudos, calculation=calculation, conv_thr=CONV_THR,
                     mixing_beta=0.5, max_iterations=100)
    print(f"  ground state {result.total_energy:.11f} Ry, {time.perf_counter() - t0:.1f} s",
          flush=True)
    t0 = time.perf_counter()
    tensor = dielectric_tensor(calculation, result.wavefunctions, result.eigenvalues,
                               result.density, result.becsum, born_charges=False,
                               threshold=1e-12, tr2=1e-16)
    eps = np.asarray(tensor.epsilon)
    print(f"  epsilon_inf ({time.perf_counter() - t0:.1f} s, converged {tensor.converged}):"
          f"\n{eps}", flush=True)
    return {"total": float(result.total_energy), "epsilon": eps.tolist(),
            "volume": float(calculation.system.cell.volume)}


if __name__ == "__main__":
    mode, target = sys.argv[1], Path(sys.argv[2])
    nppstr = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    values = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.001, 0.0005]
    transverse = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    text = strings_text(nppstr, transverse)
    print(f"{mode} on {CASE}, nppstr = {nppstr}, transverse {transverse}x{transverse}", flush=True)
    if mode == "pwx":
        numbers = chain(text)
    elif mode == "control":
        numbers = chain(text, soc_scale=0.0, forces=False)
    elif mode == "fields":
        numbers = fields(text, values)
    elif mode == "stern":
        numbers = stern(text, nppstr, transverse)
    else:
        raise SystemExit(f"unknown mode {mode}")
    target.write_text(json.dumps(numbers, indent=1))
    print("written", target)
