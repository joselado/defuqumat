import os, sys
ONE = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "DEFUQUMAT_THREADS": "1"}
if os.environ.get("PINNED") != "1":
    os.environ.update(ONE); os.environ["PINNED"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])
os.sched_setaffinity(0, {int(os.environ.get("CORE", "1"))})
import re, subprocess, tempfile, time, warnings
from pathlib import Path
warnings.simplefilter("ignore")
import jax
ROOT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat")
PW = ROOT / "quantum_espresso/qe-7.5-ReleasePack/qe-7.5/bin/pw.x"
PSEUDO = ROOT / "tests/data/pseudo"
REPEATS = 3

def qe(path):
    best = None
    for _ in range(REPEATS):
        with tempfile.TemporaryDirectory() as scratch:
            env = dict(os.environ, ESPRESSO_PSEUDO=str(PSEUDO), ESPRESSO_TMPDIR=scratch)
            text = path.read_text()
            start = time.perf_counter()
            out = subprocess.run([str(PW)], input=text, capture_output=True, text=True, cwd=scratch, env=env).stdout
            wall = time.perf_counter() - start
        m = re.search(r"electrons\s*:\s*([\d.]+)s CPU\s+([\d.]+)s WALL", out)
        it = len(re.findall(r"iteration #", out))
        rec = (float(m.group(2)), wall, it)
        best = rec if best is None or rec[0] < best[0] else best
    return best

def ours(path):
    from defuqumat.io.pwin import read_pw_input
    from defuqumat.pseudo import read_upf
    from defuqumat.scf.driver import Calculation, run_scf
    from defuqumat.system import build_system
    system = build_system(read_pw_input(path))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    calc = Calculation(system, pseudos)
    run_scf(system, pseudos, calculation=calc, conv_thr=1e-12)  # cold, not timed
    warm = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        r = run_scf(system, pseudos, calculation=calc, conv_thr=1e-12)
        warm = min(warm, time.perf_counter() - start)
    return warm, r.iterations, len(system.kpoints.weights)

src = (ROOT / "tests/data/qe/rutile-h-spinflip.in").read_text()
lab = (ROOT / "tests/data/qe/rutile-h-spinflip-labels.in").read_text()
d = Path(sys.argv[1])
for flip in ("true", "false"):
    p = d / f"t-ours-{flip}.in"; p.write_text(src.replace("use_spinflip = .true.", f"use_spinflip = .{flip}."))
    q = d / f"t-qe-{flip}.in"; q.write_text(lab.replace("use_spinflip = .true.", f"use_spinflip = .{flip}."))
    e_qe, wall_qe, it_qe = qe(q)
    w, it, nk = ours(p)
    print(f"use_spinflip={flip}: nk(both spins)={nk}  pw.x electrons {e_qe:.3f} s ({it_qe} it, process {wall_qe:.3f} s)  defuqumat warm SCF {w:.3f} s ({it} it)  ratio {w / e_qe:.2f}", flush=True)
