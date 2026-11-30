"""Helpers of the Stage 6d measurement: the cells, the saved states, one arm.

Run from a worktree with PYTHONPATH at it. States and results go to the folder
given by the environment variable SOTURN_OUT (default: the current folder).
"""
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")

import defuqumat  # noqa: E402
from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402
from defuqumat.scf.driver import run_scf  # noqa: E402

ROOT = Path(defuqumat.__file__).resolve().parents[1]
OUT = Path(os.environ.get("SOTURN_OUT", "."))
print("defuqumat from", defuqumat.__file__, flush=True)

FE = (ROOT / "tests/data/qe/fe2-canted-nosoc.in").read_text()
FE_HELD = FE.replace("    nosym = .true.\n", "    nosym = .true.\n"
                     "    constrained_magnetization = 'atomic fsm direction'\n"
                     "    lambda = 0.02\n")
O2 = (ROOT / "tests/data/qe/o2-chain-spiral-us.in").read_text()
#: Cell C, the chain of Stage 0 (``notes/spin-orbital/stage0/chain.py``): PAW PBE
#: with ``U O-2p 4.0`` (ortho-atomic) at q = b3/4.
O2C = (O2.replace("O.pz-rrkjus.UPF", "O.pbe-kjpaw.UPF")
       + "HUBBARD {ortho-atomic}\nU O-2p 4.0\n")


def system_of(text, rows=None):
    if rows is not None:
        text = text + "STARTING_MOMENTS\n" + rows
    system = build_system(parse_pw_input(text))
    pseudos = tuple(read_upf(ROOT / "tests/data/pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    return system, pseudos


def fe_system(held=False):
    rows = "  1.868 0 0\n  0 1.868 0\n"
    return system_of(FE_HELD if held else FE, rows)


def o2_system():
    return system_of(O2)


def o2c_system():
    return system_of(O2C)


def phases(result_or_moments):
    m = np.asarray(getattr(result_or_moments, "site_moments", result_or_moments),
                   dtype=float)
    return np.degrees(np.arctan2(m[:, 1], m[:, 0]))


def save_state(name, result):
    arrays = {"density": np.asarray(result.density),
              "energy": np.array(result.total_energy)}
    for i, b in enumerate(result.becsum):
        if b is not None:
            arrays[f"becsum_{i}"] = np.asarray(b)
    if getattr(result, "ns", None) is not None:
        arrays["ns"] = np.asarray(result.ns)
    np.savez(OUT / f"{name}.npz", **arrays)


def load_state(name, nspecies=1):
    data = np.load(OUT / f"{name}.npz")
    becsum = tuple(data[f"becsum_{i}"] if f"becsum_{i}" in data else None
                   for i in range(nspecies))
    ns = data["ns"] if "ns" in data else None
    return data["density"], becsum, ns, float(data["energy"])


def angle_between(m):
    m = np.asarray(m, dtype=float)
    c = m[0] @ m[1] / np.linalg.norm(m[0]) / np.linalg.norm(m[1])
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def trace_of(result):
    rows = []
    for i, h in enumerate(result.history):
        row = {"iteration": i + 1,
               "energy": float(h["total_energy"]),
               "accuracy": float(h["accuracy"]),
               "davidson": float(np.sum(h.get("davidson_iterations", 0)))}
        if "site_moments" in h:
            row["site_moments"] = h["site_moments"]
        if "site_turn" in h:
            row["site_turn"] = np.asarray(h["site_turn"]).tolist()
        if "site_torque_max" in h:
            row["site_torque_max"] = float(h["site_torque_max"])
        rows.append(row)
    return rows


def count(trace, reference, tol=1.0e-8):
    """The first iteration after which the energy stays within ``tol`` of ``reference``."""
    if reference is None:
        return None
    energies = np.array([r["energy"] for r in trace])
    inside = np.abs(energies - reference) < tol
    if not inside[-1]:
        return None
    outside = np.nonzero(~inside)[0]
    return int(outside[-1] + 2) if len(outside) else 1


def first_below(trace, thr):
    for r in trace:
        if r["accuracy"] < thr:
            return r["iteration"]
    return None


def run_arm(label, system, pseudos, reference, conv_cell, **options):
    t = time.time()
    result = run_scf(system, pseudos, **options)
    wall = time.time() - t
    trace = trace_of(result)
    moments = np.asarray(result.site_moments)
    summary = {
        "label": label,
        "count_1e-8": count(trace, reference),
        "first_dr2_below_conv_thr": first_below(trace, conv_cell),
        "iterations": result.iterations,
        "converged": bool(result.converged),
        "turns": int(sum(1 for r in trace if "site_turn" in r)),
        "davidson_total": float(sum(r["davidson"] for r in trace)),
        "wall_s": wall,
        "final_energy": float(result.total_energy),
        "final_minus_reference": (None if reference is None
                                  else float(result.total_energy - reference)),
        "site_moments": moments.tolist(),
        "moment_lengths": np.linalg.norm(moments, axis=1).tolist(),
        "angle_deg": angle_between(moments),
        "relative_phase_deg": float((phases(moments)[1] - phases(moments)[0]) % 360.0),
    }
    eig = getattr(result, "hubbard_eigenvalues", None)
    if eig is not None:
        summary["hubbard_eigenvalues"] = {
            str(k): np.round(np.asarray(v, dtype=float), 4).tolist() for k, v in eig.items()}
    print(json.dumps(summary), flush=True)
    (OUT / f"{label}.json").write_text(json.dumps({"summary": summary, "trace": trace}))
    save_state(f"end_{label}", result)
    return result, summary
