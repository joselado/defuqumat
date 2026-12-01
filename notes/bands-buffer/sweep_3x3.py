"""The buffer sweep on the 27-atom 3x3 NbSe2 cell (plans/bands-robustness.md, "The run on the 3x3 cell").

What it measures, in this order, so that a job that runs out of time still leaves
the numbers that matter most:

1. The SCF from its checkpoint, and its Davidson history: mean steps and unsettled
   bands per iteration. Decision 3 of the plan reopens if an iteration reads 100 steps
   with bands unsettled.
2. Three path points (Gamma, the middle of Gamma-M, K of the primitive cell, folded),
   nbnd = 120, for nbnd_buffer 30, 15, 8 in this order, at conv_thr 1e-6 and 1e-9:
   18 solves, each with the residual check and without the second pass, so the
   first pass is what is read. One line per point as it ends (steps, unsettled,
   seconds), then the largest residual and the edge gap of the three.
3. nbnd_buffer = 0 at K at both thresholds, today's solve.
4. The Wannier route (review finding 1): DFTSource.states at the same three points
   with nbnd = 121 (the nsolve + 4 of run_wannier with 9 functions above 108
   excluded bands) at the SCF's conv_thr, which is what get_wannier inherits,
   nbnd_buffer 0 and 30. Three points, not the 36 of the Wannier mesh, for the cost.

Every line also goes to <out.json>, rewritten after each solve.

How to read it (the plan): if 15 buffers give steps within 1.2 times those of 30 at
both thresholds, the rule becomes max(8, nbnd // 8); if 30 still leaves a solve at
the budget, the fraction goes up and the second pass is the net; if a solve at
conv_thr 1e-9 sits at the budget with residuals already below the bound, the stall
is round-off in the |de| test at ethr 4.4e-13, and a floor under the fixed-density
ethr is a separate decision.

    python sweep_3x3.py <input.in> <checkpoint_dir> <out.json> [--n 3] [--nbnd 120]
        [--buffers 30,15,8] [--convs 1e-6,1e-9] [--scf-conv 1e-9] [--no-wannier]
    python sweep_3x3.py --smoke <outdir>

``--smoke`` runs the same code on the monolayer at ecutwfc 25 (nbnd 24, buffers 8,4,
conv_thr 1e-6,1e-9, a fresh SCF), in a few minutes under 4 GB: run it before the job.
The pseudopotentials are read from the input's own folder (--pseudo-dir moves it).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

import defuqumat
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints
from defuqumat.workflows import nscf
from defuqumat.workflows.topology import DFTSource

MONOLAYER = """
 &control
    calculation = 'scf'
 /
 &system
    ibrav = 4, celldm(1) = 6.5044373210, celldm(3) = 5.2295177223,
    nat = 3, ntyp = 2, ecutwfc = 25.0,
    occupations = 'smearing', smearing = 'mv', degauss = 0.005, nbnd = 24,
 /
 &electrons
    conv_thr = 1.0d-10
 /
ATOMIC_SPECIES
 Nb  92.906  Nb.pbe-nc-sg15.UPF
 Se  78.971  Se.pbe-nc-sg15.UPF
ATOMIC_POSITIONS (crystal)
 Nb  0.0000000000  0.0000000000  0.0000000000
 Se  0.3333333333  0.6666666667  0.0933533333
 Se  0.3333333333  0.6666666667  -0.0933533333
K_POINTS {automatic}
 3 3 1 0 0 0
"""

#: Gamma, the middle of Gamma-M and K of the primitive cell, in its crystal units.
PRIMITIVE_POINTS = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [1 / 3, 1 / 3, 0.0]])
NAMES = ("Gamma", "mid Gamma-M", "K")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", nargs="?")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--n", type=int, default=3, help="the supercell, n x n")
    parser.add_argument("--nbnd", type=int, default=120)
    parser.add_argument("--buffers", default="30,15,8")
    parser.add_argument("--convs", default="1e-6,1e-9")
    parser.add_argument("--scf-conv", type=float, default=1e-9)
    parser.add_argument("--pseudo-dir", default=None)
    parser.add_argument("--no-wannier", action="store_true")
    parser.add_argument("--smoke", metavar="OUTDIR", default=None)
    args = parser.parse_args()
    if args.smoke:
        out = Path(args.smoke)
        out.mkdir(parents=True, exist_ok=True)
        (out / "monolayer.in").write_text(MONOLAYER)
        pseudo = Path(defuqumat.__file__).parents[1] / "tests" / "data" / "pseudo"
        args.input, args.checkpoint = str(out / "monolayer.in"), str(out / "ckpt")
        args.out, args.pseudo_dir = str(out / "sweep-smoke.json"), str(pseudo)
        args.n, args.nbnd, args.buffers, args.convs = 1, 24, "8,4", "1e-6,1e-9"
    elif not (args.input and args.checkpoint and args.out):
        parser.error("give <input.in> <checkpoint_dir> <out.json>, or --smoke <outdir>")
    return args


class Record:
    """Lines printed as they come and a JSON rewritten after each solve."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = dict(solves=[], wannier=[])

    def say(self, text):
        print(text, flush=True)

    def save(self):
        self.path.write_text(json.dumps(self.data, indent=1))


def per_point(record, label):
    """A progress callable: one line per k-point as its solve ends."""
    clock = {"last": time.time()}

    def call(spin, rows, steps, unsettled):
        now = time.time()
        for row, taken, stuck in zip(rows, steps, unsettled):
            record.say(f"  {label}: {NAMES[int(row)]:12s} steps {int(taken):3d} "
                       f"unsettled {int(stuck)}  {now - clock['last']:7.1f} s")
        clock["last"] = now
    return call


def main():
    args = arguments()
    record = Record(args.out)
    record.say(f"defuqumat: {defuqumat.__file__}")
    pseudo_dir = args.pseudo_dir or str(Path(args.input).resolve().parent)
    calc = Calculator.from_file(args.input, pseudo_dir=pseudo_dir, announce=False)
    t = time.time()
    scf = calc.get_scf(conv_thr=args.scf_conv, checkpoint_dir=args.checkpoint)
    history = [(round(float(h.get("davidson_iterations", -1)), 2),
                int(h.get("davidson_unconverged", -1))) for h in scf.history]
    record.data["scf"] = dict(converged=bool(scf.converged), iterations=int(scf.iterations),
                              seconds=time.time() - t, history=history)
    record.say(f"SCF converged {scf.converged} in {scf.iterations} iterations, "
               f"{time.time() - t:.0f} s; (mean steps, unsettled) per iteration: {history}")
    record.save()

    crystal = PRIMITIVE_POINTS * np.array([args.n, args.n, 1])
    points = KPoints.from_crystal(crystal, np.ones(len(crystal)), calc.system.cell)
    calculation = calc.calculation.at_kpoints(
        nscf.kpoints_for_spin(points, calc.system.nspin))
    nelec = calculation.nelec
    convs = [float(c) for c in args.convs.split(",")]
    buffers = [int(b) for b in args.buffers.split(",")]

    def solve(buffer, conv, rows=None):
        target = calculation if rows is None else calc.calculation.at_kpoints(
            nscf.kpoints_for_spin(KPoints.from_crystal(
                crystal[rows], np.ones(len(rows)), calc.system.cell), calc.system.nspin))
        label = f"B {buffer:2d} conv_thr {conv:.0e}"
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solved = nscf.fixed_density_solve(
                calc.system, calc.pseudos, scf.density, None, args.nbnd, conv,
                calculation=target, keep_states=False, nbnd_buffer=buffer,
                second_pass=False, warn=False,
                progress=per_point(record, label) if rows is None else None)
        row = dict(buffer_asked=buffer, buffer_used=solved.nbnd_buffer, conv_thr=conv,
                   ethr=solved.ethr, points=[NAMES[r] for r in (rows or range(3))],
                   steps=solved.steps[0].tolist(), unsettled=solved.unsettled[0].tolist(),
                   residual=None if solved.residual is None else solved.residual[0].tolist(),
                   edge_gap=None if solved.edge_gap is None else solved.edge_gap[0].tolist(),
                   seconds=time.time() - t)
        record.data["solves"].append(row)
        record.save()
        record.say(f"{label}: steps {row['steps']} unsettled {row['unsettled']} residual "
                   f"{row['residual']} edge gap {row['edge_gap']} {row['seconds']:.0f} s "
                   f"(buffer used {row['buffer_used']}, ethr {row['ethr']:.1e})")

    record.say(f"--- {len(buffers) * len(convs)} buffered solves at {len(crystal)} points, "
               f"nbnd {args.nbnd}, nelec {nelec:g}")
    for buffer in buffers:
        for conv in convs:
            solve(buffer, conv)
    record.say("--- no buffer, K only")
    for conv in convs:
        solve(0, conv, rows=[2])

    if args.no_wannier:
        return
    # run_wannier with num_wann = n^2 functions above 12 n^2 excluded bands asks its
    # source for nsolve + 4 bands, nsolve = 13 n^2, at the calculator's conv_thr: a
    # calculator read from the input takes its &electrons value, the SCF's.
    nsolve = 13 * args.n * args.n
    record.say(f"--- the Wannier route: DFTSource.states, nbnd {nsolve + 4}")
    for buffer in (0, buffers[0]):
        t = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            source = DFTSource(system=calc.system, pseudos=calc.pseudos, density=scf.density,
                               nocc=nsolve, nbnd=nsolve + 4, conv_thr=args.scf_conv,
                               calculation=calc.calculation, gap_tol=0.0,
                               nbnd_buffer=buffer)
            source.states(crystal)
        said = [str(w.message)[:400] for w in caught if "did not converge" in str(w.message)]
        row = dict(buffer=buffer, conv_thr=args.scf_conv, seconds=time.time() - t,
                   warning=said)
        record.data["wannier"].append(row)
        record.save()
        record.say(f"Wannier source B {buffer}: {row['seconds']:.0f} s, "
                   f"{'settled' if not said else said[0]}")


if __name__ == "__main__":
    main()
