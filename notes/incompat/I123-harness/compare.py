"""defuqumat against pw.x on one averaged case; optional control and mutation.

usage: compare.py <case> <pw.out> [route] [conv_thr] [--derivatives]
route = averaged | unaveraged | swapped
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import defuqumat
print("defuqumat from", defuqumat.__file__, flush=True)
from defuqumat import Calculator
from defuqumat.io import read_qe_output
from defuqumat.units import RY_TO_EV
import defuqumat.pseudo.average as average
import defuqumat.calculator as calculator_module
import defuqumat.scf.driver as driver_module

W = Path(defuqumat.__file__).resolve().parents[1]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
case, out = args[0], Path(args[1])
route = args[2] if len(args) > 2 else "averaged"
conv_thr = float(args[3]) if len(args) > 3 else 1e-11


def raw_route(system, pseudos, **kw):
    """The old behaviour, forced: the file's j-resolved dataset used as it is."""
    return tuple(getattr(p, "averaged_from", None) or p for p in pseudos)


_swapped = {}


def swapped_route(system, pseudos, **kw):
    """average_pp with the (l+1) and l weights exchanged: a mutation near the answer."""
    result = []
    for p in pseudos:
        p = getattr(p, "averaged_from", None) or p
        if not p.has_so:
            result.append(p)
            continue
        if p not in _swapped:
            good = average.average_pp(p)
            dion = np.asarray(p.dij)
            projectors = list(good.projectors)
            d = np.array(good.dij)
            nbe, nb = 0, 0
            while nbe < len(p.projectors):
                q = p.projectors[nbe]
                if q.l == 0:
                    nbe += 1
                    nb += 1
                    continue
                l = q.l
                a, b = nbe, nbe + 1
                up, down = (a, b) if q.j > l else (b, a)
                v = (l * dion[up, up] + (l + 1) * dion[down, down]) / (2 * l + 1)
                beta = (l * np.sqrt(dion[up, up] / v) * p.projectors[up].beta
                        + (l + 1) * np.sqrt(dion[down, down] / v)
                        * p.projectors[down].beta) / (2 * l + 1)
                projectors[nb] = replace(projectors[nb], beta=beta)
                d[nb, nb] = v
                nbe += 2
                nb += 1
            _swapped[p] = replace(good, projectors=tuple(projectors), dij=d)
        result.append(_swapped[p])
    return tuple(result)


if route != "averaged":
    fn = raw_route if route == "unaveraged" else swapped_route
    calculator_module.datasets_for_run = fn
    driver_module.datasets_for_run = fn

ref = read_qe_output(out)
calc = Calculator.from_file(W / "tests" / "data" / "qe" / f"{case}.in",
                            pseudo_dir=W / "tests" / "data" / "pseudo", announce=False)
print("route", route, "nbeta", [p.nbeta for p in calc.pseudos],
      "nkb", calc.calculation.projectors.nkb, flush=True)
t0 = time.perf_counter()
scf = calc.get_scf(conv_thr=conv_thr, max_iterations=200)
print(f"scf {time.perf_counter() - t0:.1f} s, converged {scf.converged}, "
      f"iterations {getattr(scf, 'iterations', '?')}")
print(f"total energy   ours {scf.total_energy:.10f}  pw.x {ref.total_energy:.10f}  "
      f"diff {scf.total_energy - ref.total_energy:.3e} Ry")
ours = np.asarray(scf.eigenvalues_by_spin) * RY_TO_EV
theirs = np.asarray(ref.eigenvalues)
print("eig shapes", ours.shape, theirs.shape)
nb = min(ours.shape[-1], theirs.shape[-1])
d = np.abs(ours[..., :nb] - theirs[..., :nb])
print(f"eigenvalues max |diff| {d.max():.3e} eV over {nb} bands; "
      f"lowest {nb - 3}: {d[..., :nb - 3].max():.3e} eV")
if ref.magnetization is not None:
    print(f"magnetization ours {np.asarray(scf.magnetization)}  pw.x {ref.magnetization} "
          f"abs pw.x {ref.absolute_magnetization}")
if ref.fermi_energy is not None and scf.fermi_energy is not None:
    print(f"fermi ours {scf.fermi_energy * RY_TO_EV:.5f}  pw.x {ref.fermi_energy:.5f} eV")
if ref.lumo is not None and getattr(scf, "lumo", None) is not None:
    print(f"homo/lumo ours {scf.homo * RY_TO_EV:.5f} {scf.lumo * RY_TO_EV:.5f} "
          f"pw.x {ref.homo} {ref.lumo}")
if route == "averaged" or "--derivatives" in sys.argv:
    if ref.forces is not None:
        t0 = time.perf_counter()
        f = np.asarray(calc.get_forces().forces)
        print(f"forces ({time.perf_counter() - t0:.1f} s) max |diff| "
              f"{np.abs(f - ref.forces).max():.3e} Ry/bohr; max |F| {np.abs(ref.forces).max():.3e}")
        print(np.array2string(f, precision=8))
    if ref.stress is not None:
        t0 = time.perf_counter()
        s = np.asarray(calc.get_stress().tensor)
        print(f"stress ({time.perf_counter() - t0:.1f} s) max |diff| "
              f"{np.abs(s - ref.stress).max():.3e} Ry/bohr^3; max |s| {np.abs(ref.stress).max():.3e}")
        print(np.array2string(s, precision=9))
