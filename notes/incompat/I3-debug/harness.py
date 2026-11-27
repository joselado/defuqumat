"""I3 debug: the on-site force constant of bismuthene, DFPT against a finite difference.

The record (``notes/incompat/I3.md``) has, on ``bismuthene-epsilon-us-soc.in`` at
``tr2 = 1e-16``, D(0z,0z) = 0.03982 from the DFPT row and 0.04438 from a central
difference of this code's own forces (h = 0.01 bohr), while D(0z,1z) agrees to
0.5 per cent. This harness takes both sides again, on one cell variant ("arm") at a
time, so that the loop's stop, the finite difference's own error and the spinor can
be told apart:

* ``dfpt``: the whole Gamma matrix at each ``tr2`` (a subset ``atoms=(0,)`` is one
  atom of a two-atom orbit and is refused under symmetry), printing D(0z,0z),
  D(0z,1z), the in-plane pair, the rigid sums S_z = D(0z,0z) + D(0z,1z), the
  frequencies and the loop's whole history.
* ``fd``: the centre and atom 0 moved by +-h along each direction asked, each a
  fresh SCF at the frozen basis (``Calculator.with_positions``), the raw forces
  ``forces + total_before_correction / nat`` (as the record), and the energy
  curvature ``(E+ + E- - 2 E0) / h^2``, which does not go through the force code.
* ``gap``: the ground state with four empty bands, the direct gap at each k-point,
  so that ``occupations = 'fixed'`` can be trusted on a scalar arm.

Arms (all the committed cell, 20/160 Ry, 4x4x1, unless overridden):

* ``soc``: ``bismuthene-epsilon-us-soc.in`` as committed (fully relativistic, PBE);
* ``scalar``: the same cell with ``Bi.pbe-dn-rrkjus_psl.1.0.0.UPF``, collinear
  ``nspin = 1`` (ultrasoft, PBE, core charge, vacuum; the control of the record);
* ``soc-lda`` and ``scalar-lda``: ``soc`` and ``scalar`` with ``input_dft =
  'PZ'`` (the gradient correction off, ``OPEN.md`` Part XXVIII item 2). Not a
  control of the spin-orbit question, because their energy is not smooth in
  the atom's position: at 20/160 Ry (job 21893026, task 3) the energy curvature
  is 0.057 (z) and 0.045 (x) against force constants of 0.098 and 0.105, and
  ``pw.x`` gives the same energies to 1e-9 Ry and the same forces to 1e-7
  Ry/bohr, so this is the override and not this code. The smoke rows of their
  DFPT at 12/96 Ry (``smoke/smoke-soclda-12b.log``,
  ``smoke/smoke-scalarlda-12-nb22.log``) are **not** a finding: they stopped at
  ``tr2 = 1e-8``, and ``spinor-scalar`` stopped there too is as far off, while
  the same arm at 1e-14 meets its finite difference to 0.1 per cent
  (``smoke/smoke-spinorscalar-12*.log``);
* ``spinor-scalar``: the scalar file with ``noncolin = .true.`` and no
  ``lspinorb`` (the spinor identity on this cell; not scheduled).

``both`` runs the finite difference first and the loop second, and the
finite difference walks every step of one direction before the next, so a task
cut by its time limit keeps the cheaper half. ``--nbnd`` above the dataset's
atomic orbitals (18 scalar, 36 spinor) starts the SCF with random vectors
beside them, which is the check that a centre or a displaced geometry did not
converge into a wrong occupied manifold from the pure atomic start.

Every calculator is built with ``memory_mode = 'speed'``: on a CPU the default
memory mode walks the k axis, which refuses a spinor phonon and would put the
scalar arm through a different assembly (``response/chunked_phonon.py``).

Usage::

    harness.py ARM TASK OUT.json [--tr2 1e-16,1e-18,1e-20] [--h 0.01,0.005]
               [--dirs z] [--ecut 20,160] [--kmesh 4,4,1] [--conv-thr 1e-14]
               [--dfpt-maxit 200] [--scf-maxit 300] [--nbnd N]
"""
import argparse
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import defuqumat  # noqa: E402
from defuqumat import Calculator  # noqa: E402
from defuqumat.response import phonon  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)

CASE = REPO / "tests" / "data" / "qe" / "bismuthene-epsilon-us-soc.in"
PSEUDO = REPO / "tests" / "data" / "pseudo"
REL = "Bi.rel-pbe-dn-rrkjus_psl.1.0.0.UPF"
SCALAR = "Bi.pbe-dn-rrkjus_psl.1.0.0.UPF"
AXES = {"x": 0, "y": 1, "z": 2}
T0 = time.time()


def peak_gb() -> float:
    """This process's peak resident set, in GB (``ru_maxrss`` is in kB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def stamp() -> str:
    return f"[{time.time() - T0:7.0f} s, peak {peak_gb():.2f} GB]"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{old!r} occurs {text.count(old)} times in the input")
    return text.replace(old, new)


def input_text(arm: str, ecut, kmesh, zcrystal=None) -> str:
    text = CASE.read_text()
    if arm == "soc":
        pass
    elif arm == "scalar":
        text = replace_once(text, "noncolin = .true., lspinorb = .true.,", "")
        text = replace_once(text, "starting_magnetization = 0.0,", "")
        text = replace_once(text, REL, SCALAR)
    elif arm == "soc-lda":
        text = replace_once(text, "starting_magnetization = 0.0,",
                            "starting_magnetization = 0.0, input_dft = 'PZ',")
    elif arm == "scalar-lda":
        text = replace_once(text, "noncolin = .true., lspinorb = .true.,", "")
        text = replace_once(text, "starting_magnetization = 0.0,", "input_dft = 'PZ',")
        text = replace_once(text, REL, SCALAR)
    elif arm == "spinor-scalar":
        text = replace_once(text, "noncolin = .true., lspinorb = .true.,",
                            "noncolin = .true.,")
        text = replace_once(text, REL, SCALAR)
    else:
        raise SystemExit(f"unknown arm {arm!r}")
    if ecut is not None:
        text = replace_once(text, "ecutwfc = 20.0, ecutrho = 160.0,",
                            f"ecutwfc = {ecut[0]}, ecutrho = {ecut[1]},")
    if kmesh is not None:
        text = replace_once(text, " 4 4 1 0 0 0", " {} {} {} 0 0 0".format(*kmesh))
    if zcrystal is not None:
        # The sheet moved rigidly along z, both atoms in one plane. At z = 1/2
        # the mirror is still z -> -z with no fractional translation, and with 81
        # dense planes along c the sheet then sits halfway between two of them
        # instead of on one: the same crystal with the opposite phase of the
        # atom-against-grid (egg-box) energy.
        for xy in ("0.333333333333 0.666666666667", "0.666666666667 0.333333333333"):
            text = replace_once(text, f" Bi {xy} 0.0", f" Bi {xy} {zcrystal}")
    return text


def calculator(text: str, conv_thr: float, scf_maxit: int, **extra) -> Calculator:
    return Calculator.from_text(text, pseudo_dir=PSEUDO, memory_mode="speed",
                                conv_thr=conv_thr, max_iterations=scf_maxit,
                                announce=False, **extra)


def describe(calc: Calculator, label: str) -> dict:
    c = calc.calculation
    info = {
        "nsym": int(c.symmetries.nsym),
        "nk": int(calc.system.kpoints.nk),
        "grid": [int(n) for n in c.basis.dense.grid],
        "noncolin": bool(c.noncolin),
        "nspin_mag": int(c.nspin_mag),
        "memory_mode": str(c.memory_mode),
        "k_batch": None if c.k_batch is None else str(c.k_batch),
        "functional": str(getattr(getattr(c, "functional", None), "name", "?")),
    }
    print(f"{label}: {info}", flush=True)
    return info


def scf(calc: Calculator, label: str) -> dict:
    t = time.time()
    r = calc.get_scf()
    out = {
        "converged": bool(r.converged), "iterations": int(r.iterations),
        "accuracy": None if r.accuracy is None else float(r.accuracy),
        "total_energy": float(r.total_energy), "seconds": time.time() - t,
        "homo": None if r.homo is None else float(r.homo),
        "lumo": None if r.lumo is None else float(r.lumo),
    }
    print(f"{label} SCF: E = {r.total_energy:.12f} Ry, {r.iterations} iterations, "
          f"accuracy {out['accuracy']}, converged {r.converged}, "
          f"{out['seconds']:.0f} s {stamp()}", flush=True)
    return out


def raw_forces(calc: Calculator):
    f = calc.get_forces()
    nat = f.forces.shape[0]
    raw = np.asarray(f.forces) + np.asarray(f.total_before_correction) / nat
    return raw, np.asarray(f.forces), np.asarray(f.total_before_correction)


def displaced(calc: Calculator, positions):
    """The calculator at ``positions``, and which route built it.

    ``Calculator.with_positions`` hands the parent's basis on, **plane-wave
    spheres included**, while ``System.with_cell`` rebuilds the k-set for the
    lower symmetry. Moving atom 0 along x takes this cell's wedge from 4
    k-points to 10, and the frozen spheres then fail to broadcast in
    ``planewaves.kinetic`` (the x row the record could not take); a k-set of the
    same size at other points would pass silently with the wrong spheres. So the
    frozen basis is used only where the k-set is unchanged, and a fresh
    calculator otherwise, whose FFT grid is checked against the centre's by the
    caller.
    """
    system = calc.system.with_cell(calc.system.cell.at, positions)
    old, new = calc.system.kpoints, system.kpoints
    same = (old.coords.shape == new.coords.shape
            and np.allclose(np.asarray(old.coords), np.asarray(new.coords), atol=1e-12)
            and np.allclose(np.asarray(old.weights), np.asarray(new.weights), atol=1e-12))
    if same:
        return calc.with_positions(positions), "frozen basis (with_positions)"
    return (Calculator(system, calc.pseudos, announce=False, **calc.defaults),
            "fresh basis (the k-set changed)")


def mutate_overlap_qq() -> None:
    """The control of the spin-orbit shift: ``overlap_derivatives`` with a collinear metric.

    I3 put ``qq_so``, the 2x2 spin matrix of overlap coefficients, into
    ``phonon.overlap_derivatives``. This replaces it there, and only there, by
    the ``j``-averaged scalar ``qq`` on each spin block, which is what a
    collinear contraction would use, so a check of the spin-orbit shift can be
    seen to fail. The first call prints how much the metric changed, which is
    the proof that the patch fired.
    """
    import jax.numpy as jnp

    original = phonon.overlap_derivatives
    fired = []

    def mutated(calculation, solver, positions, atoms=None):
        bound = type(calculation).at_positions

        def at_positions(pos):
            moved = bound(calculation, pos)
            qq = jnp.asarray(moved.projectors.qq)
            collinear = jnp.einsum("ab,ij->abij", jnp.eye(2, dtype=qq.dtype), qq)
            if not fired:
                change = float(jnp.max(jnp.abs(jnp.asarray(moved.qq_so) - collinear)))
                print(f"MUTATION overlap-qq fired: max|qq_so - 1 x qq| = {change:.4e}",
                      flush=True)
                fired.append(change)
            moved.qq_so = collinear
            return moved

        calculation.at_positions = at_positions
        try:
            return original(calculation, solver, positions, atoms)
        finally:
            del calculation.at_positions

    phonon.overlap_derivatives = mutated


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float))
    tmp.replace(path)


def run_dfpt(calc, args, data, out):
    for tr2 in args.tr2:
        t = time.time()
        ph = calc.get_phonons(tr2=tr2, max_iterations=args.dfpt_maxit, verbose=True)
        d = np.asarray(ph.matrix)
        row = {
            "tr2": tr2, "seconds": time.time() - t, "converged": bool(ph.converged),
            "passes": len(ph.history), "history": [float(h) for h in ph.history],
            "average_iterations": float(ph.average_iterations),
            "asymmetry": float(ph.asymmetry),
            "D00zz": float(d[0, 2, 0, 2]), "D01zz": float(d[0, 2, 1, 2]),
            "D00xx": float(d[0, 0, 0, 0]), "D01xx": float(d[0, 0, 1, 0]),
            "Sz": float(d[0, 2, 0, 2] + d[0, 2, 1, 2]),
            "Sx": float(d[0, 0, 0, 0] + d[0, 0, 1, 0]),
            "frequencies": [float(w) for w in ph.frequencies],
            "matrix": d.reshape(6, 6).tolist(),
        }
        data["dfpt"].append(row)
        save(out, data)
        print(f"DFPT tr2={tr2:.0e}: D(0z,0z) = {row['D00zz']:.8f}  "
              f"D(0z,1z) = {row['D01zz']:.8f}  S_z = {row['Sz']:.4e}  "
              f"D(0x,0x) = {row['D00xx']:.8f}  D(0x,1x) = {row['D01xx']:.8f}  "
              f"S_x = {row['Sx']:.4e}", flush=True)
        print(f"   frequencies {np.array2string(ph.frequencies, precision=4)} cm^-1; "
              f"{row['passes']} passes, converged {row['converged']}, "
              f"asymmetry {row['asymmetry']:.2e}, {row['seconds']:.0f} s {stamp()}",
              flush=True)
        print(f"   history {np.array2string(np.asarray(row['history']), precision=2)}",
              flush=True)
        del ph


def run_fd(calc, args, data, out):
    centre = calc.system.structure.positions
    centre = np.asarray(centre, dtype=float)
    nat = centre.shape[0]
    raw0, _, total0 = raw_forces(calc)
    e0 = data["scf"]["total_energy"]
    data["fd_centre"] = {"raw_forces": raw0.tolist(), "total": total0.tolist()}
    print(f"centre raw forces {np.array2string(raw0, precision=3)} {stamp()}", flush=True)
    base_grid = [int(n) for n in calc.calculation.basis.dense.grid]
    # Every step of one direction before the next direction, so that a job cut
    # by its time limit has the z row at both steps.
    for axis in args.dirs:
        for h in args.h:
            a = AXES[axis]
            sides = {}
            for sign in (+1, -1):
                pos = centre.copy()
                pos[0, a] += sign * h
                moved, route = displaced(calc, pos)
                label = f"atom 0 {'+' if sign > 0 else '-'}{h} {axis}"
                print(f"{label}: {route}", flush=True)
                info = describe(moved, label)
                info["route"] = route
                if info["grid"] != base_grid:
                    print(f"WARNING: {label} grid {info['grid']} != {base_grid}",
                          flush=True)
                s = scf(moved, label)
                t = time.time()
                raw, corrected, total = raw_forces(moved)
                s["force_seconds"] = time.time() - t
                print(f"{label} raw forces {np.array2string(raw, precision=6)}, "
                      f"net {np.array2string(total, precision=3)}, "
                      f"{s['force_seconds']:.0f} s {stamp()}", flush=True)
                sides[sign] = {"info": info, "scf": s, "raw": raw,
                               "corrected": corrected, "total": total}
                del moved
            plus, minus = sides[+1], sides[-1]
            # D(0a, jb) = -dF_jb/du_0a, the raw (uncorrected) forces as the record.
            row = -(plus["raw"] - minus["raw"]) / (2 * h)
            row_corr = -(plus["corrected"] - minus["corrected"]) / (2 * h)
            ep, em = plus["scf"]["total_energy"], minus["scf"]["total_energy"]
            curvature = (ep + em - 2 * e0) / h**2
            entry = {
                "h": h, "axis": axis,
                "row_raw": row.tolist(), "row_corrected": row_corr.tolist(),
                "D00": float(row[0, a]), "D01": float(row[1, a]),
                "S": float(row[0, a] + row[1, a]),
                "D00_energy": float(curvature),
                "E_plus": ep, "E_minus": em, "E_centre": e0,
                "raw_plus": plus["raw"].tolist(), "raw_minus": minus["raw"].tolist(),
                "scf_plus": plus["scf"], "scf_minus": minus["scf"],
                "info": plus["info"],
            }
            data["fd"].append(entry)
            save(out, data)
            print(f"FD h={h} {axis}: D(0{axis},0{axis}) = {entry['D00']:.8f}  "
                  f"D(0{axis},1{axis}) = {entry['D01']:.8f}  S = {entry['S']:.4e}  "
                  f"energy curvature D(0{axis},0{axis}) = {curvature:.8f}  "
                  f"(E+ - E- = {ep - em:.3e}) {stamp()}", flush=True)
    by_axis = {}
    for e in data["fd"]:
        by_axis.setdefault(e["axis"], []).append(e)
    for axis, entries in by_axis.items():
        if len(entries) >= 2:
            e1, e2 = entries[0], entries[1]
            r = (e1["h"] / e2["h"]) ** 2
            for key in ("D00", "D01", "D00_energy"):
                extrap = (r * e2[key] - e1[key]) / (r - 1)
                print(f"Richardson {axis} {key}: h={e1['h']} {e1[key]:.8f}, "
                      f"h={e2['h']} {e2[key]:.8f} -> {extrap:.8f}", flush=True)
                data.setdefault("richardson", {})[f"{axis}:{key}"] = extrap
    save(out, data)


def run_gap(text, args, data, out):
    probe = calculator(text, args.conv_thr, args.scf_maxit)
    nelec = int(round(float(probe.calculation.nelec)))
    nocc = nelec if probe.calculation.noncolin else nelec // 2
    del probe
    calc = calculator(text, args.conv_thr, args.scf_maxit, nbnd=nocc + 4)
    describe(calc, "gap run")
    data["scf"] = scf(calc, "gap run")
    e = np.asarray(calc.get_scf().eigenvalues) * 13.605693123
    e = e.reshape(-1, e.shape[-1])
    direct = e[:, nocc] - e[:, nocc - 1]
    gap = e[:, nocc].min() - e[:, nocc - 1].max()
    data["gap"] = {"nocc": nocc, "direct_eV": direct.tolist(), "indirect_eV": float(gap)}
    save(out, data)
    print(f"nocc {nocc}: direct gaps at each k (eV) {np.array2string(direct, precision=4)}; "
          f"min over k of LUMO - max of HOMO {gap:.4f} eV", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["soc", "scalar", "soc-lda", "scalar-lda",
                                   "spinor-scalar"])
    p.add_argument("task", choices=["dfpt", "fd", "both", "gap"])
    p.add_argument("out")
    p.add_argument("--tr2", default="1e-16,1e-18,1e-20")
    p.add_argument("--h", default="0.01,0.005")
    p.add_argument("--dirs", default="z")
    p.add_argument("--ecut", default=None)
    p.add_argument("--kmesh", default=None)
    p.add_argument("--conv-thr", type=float, default=1e-14)
    p.add_argument("--dfpt-maxit", type=int, default=200)
    p.add_argument("--scf-maxit", type=int, default=300)
    # More bands than the dataset has atomic orbitals (18 scalar, 36 spinor) are
    # topped up with random vectors, which is what lets the start leave a
    # symmetry sector the atomic orbitals do not reach.
    p.add_argument("--nbnd", type=int, default=None)
    # The sheet's crystal z (both atoms); 0.5 puts it between two dense planes.
    p.add_argument("--zcrystal", type=float, default=None)
    # A deliberate error in one spinor term, for the control of a check.
    p.add_argument("--mutate", choices=["overlap-qq"], default=None)
    args = p.parse_args()
    args.tr2 = [float(x) for x in args.tr2.split(",")]
    args.h = [float(x) for x in args.h.split(",")]
    args.dirs = [d for d in args.dirs.split(",") if d]
    ecut = None if args.ecut is None else [float(x) for x in args.ecut.split(",")]
    kmesh = None if args.kmesh is None else [int(x) for x in args.kmesh.split(",")]

    # The refusal under study, switched off for the measurement (the record's
    # ``spinor_guard_bypassed``); the scalar arm never reaches it.
    phonon._require_no_spinor = lambda calculation: None
    if args.mutate == "overlap-qq":
        mutate_overlap_qq()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"arm": args.arm, "task": args.task, "argv": sys.argv,
            "ecut": ecut, "kmesh": kmesh, "conv_thr": args.conv_thr,
            "nbnd": args.nbnd, "zcrystal": args.zcrystal, "mutate": args.mutate,
            "threads": os.environ.get("DEFUQUMAT_THREADS"),
            "host": os.uname().nodename, "dfpt": [], "fd": []}
    text = input_text(args.arm, ecut, kmesh, args.zcrystal)
    print(f"arm {args.arm}, task {args.task}, ecut {ecut}, kmesh {kmesh}, "
          f"conv_thr {args.conv_thr}, tr2 {args.tr2}, h {args.h}, dirs {args.dirs}",
          flush=True)
    if args.task == "gap":
        run_gap(text, args, data, out)
        return
    extra = {} if args.nbnd is None else {"nbnd": args.nbnd}
    calc = calculator(text, args.conv_thr, args.scf_maxit, **extra)
    data["info"] = describe(calc, "centre")
    data["scf"] = scf(calc, "centre")
    if args.arm == "soc" and ecut is None and kmesh is None:
        # ``pw.x`` on the committed input (``PLAN.md`` P116's table): a centre
        # locked in a wrong occupied manifold would sit far above it.
        print(f"centre minus pw.x's -295.59282302 Ry: "
              f"{data['scf']['total_energy'] + 295.59282302:.2e} Ry", flush=True)
    save(out, data)
    # The finite difference first: it is the cheaper half, so a job cut by its
    # time limit in the tightest loop still has it.
    if args.task in ("fd", "both"):
        run_fd(calc, args, data, out)
    if args.task in ("dfpt", "both"):
        run_dfpt(calc, args, data, out)
    print(f"done {stamp()}", flush=True)


if __name__ == "__main__":
    main()
