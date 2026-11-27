"""The force and stress of a spin spiral under two k-point pools, against one process.

Run from the worktree root, in one py1.sh call (the children share its 4 GB cap):
    PYTHONPATH=$PWD py1.sh notes/incompat/spiral-at-rows-harness/pools.py <cell> [control]

One process holds its states on the device and takes the single pass; two pools
each hold a ``PoolStore`` of their own rows and walk them through ``at_rows``,
all-reducing the raw sums and the pulled-back gradient. Both stop the SCF at the
same iteration count (``conv_thr = 1e-16``), as ``test_pools_reproduce_one_on_a_spin_spiral``
does, so the two states differ only by the order of the sums over k. ``control``
is ``up-for-down`` (the pools' ``at_rows`` takes the up rows for both
components) or ``no-reduce`` (the all-reduce dropped).
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

SCRIPT = textwrap.dedent("""
    import json, sys, warnings
    warnings.simplefilter("ignore")
    import numpy as np
    import defuqumat
    sys.path.insert(0, sys.argv[3])
    from identity import CELLS, PSEUDO, control
    from defuqumat.forces import compute_forces
    from defuqumat.io.pwin import parse_pw_input
    from defuqumat.parallel import Pools, current_pools
    from defuqumat.pseudo import read_upf
    from defuqumat.scf import Calculation, run_scf
    from defuqumat.stress import compute_stress
    from defuqumat.system import build_system
    name, kind, iterations = sys.argv[1], sys.argv[2], int(sys.argv[4])
    if kind == "no-reduce":
        Pools.allreduce_sum = lambda self, tree: tree
    elif kind != "none":
        control(kind)
    system = build_system(parse_pw_input(CELLS[name]))
    pseudos = tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)
    calculation = Calculation(system, pseudos)
    result = run_scf(system, pseudos, calculation=calculation,
                     max_iterations=iterations, conv_thr=1e-16)
    forces = compute_forces(calculation, result)
    stress = compute_stress(calculation, result)
    import resource
    print(json.dumps({"rank": current_pools().rank, "file": defuqumat.__file__,
                      "store": type(result.wavefunctions).__name__,
                      "energy": float(result.total_energy),
                      "forces": np.asarray(forces.forces).tolist(),
                      "stress": np.asarray(stress.tensor).tolist(),
                      "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))
""")


def _free_port():
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def run(size, name, kind, iterations):
    port = _free_port()
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("DEFUQUMAT_POOL", "DEFUQUMAT_COORDINATOR"))}
    base.update(JAX_PLATFORMS="cpu", DEFUQUMAT_THREADS="2",
                PYTHONPATH=str(ROOT) + os.pathsep + base.get("PYTHONPATH", ""))
    processes, files = [], []
    with tempfile.TemporaryDirectory() as scratch:
        for rank in range(size):
            env = dict(base)
            if size > 1:
                env.update(DEFUQUMAT_POOLS=str(size), DEFUQUMAT_POOL_RANK=str(rank),
                           DEFUQUMAT_COORDINATOR=f"localhost:{port}",
                           DEFUQUMAT_POOL_TIMEOUT="300")
            out = open(Path(scratch) / f"out{rank}", "w+")
            err = open(Path(scratch) / f"err{rank}", "w+")
            files.append((out, err))
            processes.append(subprocess.Popen(
                [sys.executable, "-c", SCRIPT, name, kind, str(HERE), str(iterations)],
                env=env, cwd=ROOT, stdout=out, stderr=err, text=True))
        results = []
        for process, (out, err) in zip(processes, files):
            process.wait(timeout=3000)
            out.seek(0)
            err.seek(0)
            text, error = out.read(), err.read()
            if process.returncode != 0:
                print(f"rank failed ({process.returncode}):\n{error[-3000:]}", flush=True)
                results.append(None)
            else:
                results.append(json.loads(text.strip().splitlines()[-1]))
        for out, err in files:
            out.close()
            err.close()
    return results


def main():
    import numpy as np

    name = sys.argv[1]
    kind = sys.argv[2] if len(sys.argv) > 2 else "none"
    iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    t0 = time.time()
    serial = run(1, name, "none", iterations)[0]
    print(f"[{name}] one process: store {serial['store']}, E = {serial['energy']:.12f}, "
          f"|F|max = {np.abs(serial['forces']).max():.3e}, |sigma|max = "
          f"{np.abs(serial['stress']).max():.3e}, rss {serial['rss_mb']:.0f} MB, "
          f"{time.time() - t0:.0f} s; {serial['file']}", flush=True)
    t0 = time.time()
    pooled = run(2, name, kind, iterations)
    for result in pooled:
        if result is None:
            continue
        df = np.abs(np.asarray(result["forces"]) - np.asarray(serial["forces"])).max()
        ds = np.abs(np.asarray(result["stress"]) - np.asarray(serial["stress"])).max()
        print(f"[{name}] two pools ({kind}), rank {result['rank']}: store {result['store']}, "
              f"dE = {result['energy'] - serial['energy']:.2e}, force - one process "
              f"{df:.3e}, stress - one process {ds:.3e}, rss {result['rss_mb']:.0f} MB, "
              f"{time.time() - t0:.0f} s; {result['file']}", flush=True)


if __name__ == "__main__":
    main()
