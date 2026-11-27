"""Residual (Newton-Krylov) solver x spinor DFT+U: the complex ns in the packed state.

Modes (one cell each, ``spiral`` or ``canted``):

* ``mixfix <cell>``: the mixing loop to ``CONV_THR``, its converged state saved,
  then the residual's ``F`` at that state, ``accuracy_of(F(x*) - x*)`` split
  into the density part and the ``ns`` part, once with the complex packing
  (this branch) and once with the old real-part packing (the control,
  ``ns_complex = False``, which is the code before the fix line for line).
* ``newton <cell>``: ``run_scf`` with ``scf_solver = 'newton-krylov'`` from the
  same atomic start, compared with the saved mixing state.

Run from the worktree with PYTHONPATH pointing at it; the first line printed is
``defuqumat.__file__``.
"""

from __future__ import annotations

import dataclasses
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat:", defuqumat.__file__, flush=True)

from defuqumat.io.pwin import parse_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.scf.potential import scf_accuracy, scf_accuracy_split  # noqa: E402
from defuqumat.scf.residual import make_residual  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

ROOT = Path(defuqumat.__file__).resolve().parents[1]
QE = ROOT / "tests" / "data" / "qe"
PSEUDO = ROOT / "tests" / "data" / "pseudo"
OUT = Path(__file__).resolve().parent
CONV_THR = 1e-9


def cell_text(name: str) -> str:
    if name == "spiral":
        # I72's cell: the nickel-iodine chain as a spiral, U = 4 eV on Ni-3d.
        return (QE / "nii-chain-spiral.in").read_text() + "HUBBARD {atomic}\nU Ni-3d 4.0\n"
    if name == "canted":
        # The iron pair of I73 with U = 4 eV on Fe-3d. Both moments start along
        # (1, 1, 0)/sqrt(2) rather than along x, so that m_y is not zero and
        # the off-diagonal spin blocks of ns carry an imaginary part: with the
        # moment along x alone ns is real and the control would be a null.
        text = (QE / "fe2-canted-nosoc.in").read_text()
        text = text.replace("angle2(1) = 0.0", "angle2(1) = 45.0")
        assert "angle2(1) = 45.0" in text
        return text + "HUBBARD {atomic}\nU Fe-3d 4.0\n"
    if name == "chain":
        # The same nickel chain without the spiral: a norm-conserving
        # noncollinear run with U, the moment along (1, 1, 0)/sqrt(2) so that
        # ns has an imaginary part (with no coupling and the moment along x it
        # would be real).
        text = (QE / "nii-chain-spiral.in").read_text()
        text = text.replace(
            "    spiral_q(1) = 0.0, spiral_q(2) = 0.0, spiral_q(3) = 0.25\n", "")
        text = text.replace("angle1(1) = 90.0,", "angle1(1) = 90.0, angle2(1) = 45.0,")
        assert "spiral_q" not in text.split("&system")[1].split("/")[0]
        assert "angle2(1) = 45.0" in text
        return text + "HUBBARD {atomic}\nU Ni-3d 4.0\n"
    raise SystemExit(f"unknown cell {name!r}")


def system_of(name: str):
    system = build_system(parse_pw_input(cell_text(name)))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    return system, pseudos


def moments(result):
    return {
        "absolute_magnetization": float(result.absolute_magnetization),
        "magnetization_vector": np.asarray(result.magnetization_vector, dtype=float),
        "site_moments": np.asarray(result.site_moments, dtype=float),
    }


def fixed_point(residual, calculation, rho, becsum_, ns):
    """``accuracy_of(F(x) - x)``: the density part, the ns part, and the total."""
    x = residual.pack(rho, becsum_, ns, None)
    r, _ = residual.residual(x, None)
    r = np.asarray(r)
    size = int(np.prod(residual.shapes[0]))
    total, charge, magnetic = (float(v) for v in scf_accuracy_split(
        np.asarray(r[:size]).reshape(residual.shapes[0]),
        calculation.basis.dense, calculation.system.cell))
    ns_part = float(calculation.ns_accuracy(residual.unpack(r)[2]))
    return {"density": total, "charge": charge, "magnetic": magnetic,
            "ns": ns_part, "total": total + ns_part}


def mixfix(name: str) -> None:
    system, pseudos = system_of(name)
    calculation = Calculation(system, pseudos)
    print(f"cell {name}: spiral {calculation.spiral}, nspin_mag {calculation.nspin_mag}, "
          f"nbnd {system.nbnd}, grid {tuple(calculation.basis.dense.grid)}, "
          f"nk {len(system.kpoints.weights)}", flush=True)
    start = time.perf_counter()
    mixed = run_scf(system, pseudos, calculation=calculation, conv_thr=CONV_THR,
                    mixing_beta=0.3, max_iterations=200)
    wall = time.perf_counter() - start
    ns = np.asarray(mixed.ns)
    print(f"mixing: converged {mixed.converged}, iterations {mixed.iterations}, "
          f"accuracy {mixed.accuracy:.3e}, E {mixed.total_energy:.10f} Ry, "
          f"wall {wall:.1f} s (first call included)", flush=True)
    print(f"ns: dtype {ns.dtype}, shape {ns.shape}, max|Re| {np.max(np.abs(ns.real)):.3e}, "
          f"max|Im| {np.max(np.abs(ns.imag)):.3e}", flush=True)
    m = moments(mixed)
    print("moments:", m, flush=True)
    becsum_ = tuple(mixed.becsum)
    payload = {
        "density": np.asarray(mixed.density), "ns": ns,
        "energy": float(mixed.total_energy), "iterations": int(mixed.iterations),
        "accuracy": float(mixed.accuracy), "wall": wall,
        "becsum_present": np.array([b is not None for b in becsum_]),
        **m,
    }
    for i, b in enumerate(becsum_):
        if b is not None:
            payload[f"becsum_{i}"] = np.asarray(b)
    np.savez(OUT / f"state-{name}.npz", **payload)

    calculation = Calculation(system, pseudos)
    # The loop's own band count: ``system.nbnd`` is None when the input sets none.
    residual = make_residual(calculation, int(np.shape(mixed.eigenvalues)[-1]), 1e-13)
    print(f"residual: ns_shape {residual.ns_shape}, ns_complex {residual.ns_complex}, "
          f"size {residual.size}", flush=True)
    start = time.perf_counter()
    fixed = fixed_point(residual, calculation, mixed.density, becsum_, mixed.ns)
    print(f"fixed point, complex packing: {fixed} ({time.perf_counter() - start:.1f} s)",
          flush=True)
    # The control: the code before the fix, the real part of ns only.
    old = dataclasses.replace(
        residual, ns_complex=False,
        size=residual.size - int(np.prod(residual.ns_shape)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.perf_counter()
        control = fixed_point(old, calculation, mixed.density, becsum_, mixed.ns)
    names = sorted({type(w.message).__name__ for w in caught})
    print(f"fixed point, real-part packing (control): {control} "
          f"({time.perf_counter() - start:.1f} s, warnings {names})", flush=True)


def loopone(name: str) -> None:
    """The mixing loop's own ``F`` at the saved state: one iteration from it.

    The saved state is the loop's last *output*, ``x* = F(x_in)``, so
    ``F(x*) - x*`` is not the loop's last accuracy but the next one. One
    iteration of the loop from ``x*`` (density, ``becsum`` and ``ns`` together,
    every band at ``ethr = 1e-13``) evaluates that next accuracy with the loop's
    own code, which is the number ``accuracy_of(F(x*) - x*)`` of the residual
    has to equal if the two maps are one.
    """
    saved = np.load(OUT / f"state-{name}.npz")
    system, pseudos = system_of(name)
    calculation = Calculation(system, pseudos)
    becsum_ = tuple(
        saved[f"becsum_{i}"] if present else None
        for i, present in enumerate(saved["becsum_present"]))
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = run_scf(system, pseudos, calculation=calculation, conv_thr=1e-30,
                      mixing_beta=0.3, max_iterations=1, diago_thr_init=1e-13,
                      diago_full_acc=True,
                      starting_density=saved["density"], starting_becsum=becsum_,
                      starting_ns=saved["ns"])
    entry = one.history[0]
    keys = {k: v for k, v in entry.items() if isinstance(v, (float, int))}
    print(f"loop, one iteration from the saved state: {keys}, result accuracy "
          f"{one.accuracy:.3e} ({time.perf_counter() - start:.1f} s)", flush=True)


def newton(name: str) -> None:
    saved = np.load(OUT / f"state-{name}.npz")
    system, pseudos = system_of(name)
    start = time.perf_counter()
    result = run_scf(
        system, pseudos, calculation=Calculation(system, pseudos),
        conv_thr=CONV_THR, mixing_beta=0.3, max_iterations=200,
        scf_solver="newton-krylov",
        scf_solver_options={"forcing": 0.5, "warmup": 6},
    )
    wall = time.perf_counter() - start
    solver = result.solver
    print(f"newton: converged {result.converged}, solver converged {solver.converged}, "
          f"solver accuracy {solver.accuracy:.3e}, outer {solver.iterations}, "
          f"F evals {solver.steps}, JVPs {solver.jvps}, loop iterations after "
          f"hand-off {result.iterations}, wall {wall:.1f} s (first call included)",
          flush=True)
    calculation = Calculation(system, pseudos)
    d_e = float(result.total_energy) - float(saved["energy"])
    apart = scf_accuracy_split(
        np.asarray(result.density) - saved["density"], calculation.basis.dense,
        system.cell)
    dns = np.asarray(result.ns) - saved["ns"]
    m = moments(result)
    print(f"against mixing ({int(saved['iterations'])} iterations, "
          f"{float(saved['wall']):.1f} s): dE {d_e:.3e} Ry, dr2 apart "
          f"{tuple(float(v) for v in apart)}, max|dns| {np.max(np.abs(dns)):.3e}, "
          f"ns_ddot(dns) {float(calculation.ns_accuracy(dns)):.3e}", flush=True)
    print(f"d int|m| {m['absolute_magnetization'] - float(saved['absolute_magnetization']):.3e}, "
          f"d M {m['magnetization_vector'] - saved['magnetization_vector']}, "
          f"max d site moment {np.max(np.abs(m['site_moments'] - saved['site_moments'])):.3e}",
          flush=True)
    print("newton moments:", m, flush=True)
    # Kept so that the loop can be continued from it (``mixtightnewton``): on
    # the spiral this is the second self-consistent solution.
    _save(result, OUT / f"state-{name}-newton.npz")


def compare(result, saved, calculation, system, label, wall):
    """Energy, density, ns and moments of ``result`` against the saved loop state."""
    d_e = float(result.total_energy) - float(saved["energy"])
    apart = scf_accuracy_split(
        np.asarray(result.density) - saved["density"], calculation.basis.dense,
        system.cell)
    dns = np.asarray(result.ns) - saved["ns"]
    m = moments(result)
    print(f"{label}: converged {result.converged}, iterations {result.iterations}, "
          f"accuracy {result.accuracy:.3e}, E {result.total_energy:.10f} Ry, "
          f"wall {wall:.1f} s", flush=True)
    print(f"  against the saved loop state: dE {d_e:.3e} Ry, dr2 apart "
          f"{tuple(float(v) for v in apart)}, max|dns| {np.max(np.abs(dns)):.3e}, "
          f"ns_ddot(dns) {float(calculation.ns_accuracy(dns)):.3e}, d int|m| "
          f"{m['absolute_magnetization'] - float(saved['absolute_magnetization']):.3e}, "
          f"max d site moment "
          f"{np.max(np.abs(m['site_moments'] - saved['site_moments'])):.3e}", flush=True)
    print(f"  moments: {m}", flush=True)


def _from_saved(name, suffix=""):
    saved = np.load(OUT / f"state-{name}{suffix}.npz")
    becsum_ = tuple(
        saved[f"becsum_{i}"] if present else None
        for i, present in enumerate(saved["becsum_present"]))
    return saved, becsum_


def _save(result, path):
    becsum_ = tuple(result.becsum)
    payload = {"density": np.asarray(result.density), "ns": np.asarray(result.ns),
               "energy": float(result.total_energy),
               "becsum_present": np.array([b is not None for b in becsum_]),
               **moments(result)}
    for i, b in enumerate(becsum_):
        if b is not None:
            payload[f"becsum_{i}"] = np.asarray(b)
    np.savez(path, **payload)


def newtonnear(name: str) -> None:
    """Newton from the loop's saved state, no warm-up: does it stay there?"""
    saved, becsum_ = _from_saved(name)
    system, pseudos = system_of(name)
    calculation = Calculation(system, pseudos)
    start = time.perf_counter()
    result = run_scf(
        system, pseudos, calculation=Calculation(system, pseudos),
        conv_thr=CONV_THR, mixing_beta=0.3, max_iterations=200,
        starting_density=saved["density"], starting_becsum=becsum_,
        starting_ns=saved["ns"],
        scf_solver="newton-krylov",
        scf_solver_options={"forcing": 0.5, "warmup": 0},
    )
    wall = time.perf_counter() - start
    solver = result.solver
    print(f"newton from the loop's state: solver converged {solver.converged}, solver "
          f"accuracy {solver.accuracy:.3e}, outer {solver.iterations}, F evals "
          f"{solver.steps}, JVPs {solver.jvps}", flush=True)
    compare(result, saved, calculation, system, "newton-near (+ loop after hand-off)", wall)
    _save(result, OUT / f"state-{name}-newtonnear.npz")


def mixtight(name: str, suffix: str = "") -> None:
    """The mixing loop continued from a saved state at conv_thr = 1e-11.

    ``suffix`` ``""`` is the loop's own state, ``"-newton"`` the state Newton
    reached from the atoms (mode ``mixtightnewton``).
    """
    saved, becsum_ = _from_saved(name, suffix)
    system, pseudos = system_of(name)
    calculation = Calculation(system, pseudos)
    start = time.perf_counter()
    result = run_scf(
        system, pseudos, calculation=Calculation(system, pseudos),
        conv_thr=1e-11, mixing_beta=0.3, max_iterations=200,
        starting_density=saved["density"], starting_becsum=becsum_,
        starting_ns=saved["ns"])
    wall = time.perf_counter() - start
    compare(result, saved, calculation, system,
            f"mixing continued to 1e-11 from state-{name}{suffix}", wall)
    _save(result, OUT / f"state-{name}{suffix}-mixtight.npz")


if __name__ == "__main__":
    mode, name = sys.argv[1], sys.argv[2]
    {"mixfix": mixfix, "loopone": loopone, "newton": newton,
     "newtonnear": newtonnear, "mixtight": mixtight,
     "mixtightnewton": lambda cell: mixtight(cell, "-newton")}[mode](name)
