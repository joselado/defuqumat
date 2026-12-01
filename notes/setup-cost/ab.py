"""An A/B of two checkouts on one core, samples interleaved.

Launched once inside a ``slot.sh`` slot, so both arms run on the same CPU.
Each sample is its own process running ``profile_setup.py`` with
``PYTHONPATH`` set to the arm's checkout. One warm-up process per arm, then
``runs`` samples per arm in the order A B B A A B ..., so a drift in the load
of the machine falls on both arms alike.

    python ab.py <outdir> <runs> <tagA>=<checkoutA> <tagB>=<checkoutB> -- [profile_setup args...]

Writes ``<outdir>/<tag>-<n>.json`` and ``.log`` and the first sample's
``--energies`` file per arm (``<tag>.npz``), and prints the medians.
"""

import json
import os
import statistics
import subprocess
import sys
import time

split = sys.argv.index("--")
outdir, runs, *arms = sys.argv[1:split]
rest = sys.argv[split + 1:]
runs = int(runs)
arms = [arm.split("=", 1) for arm in arms]
os.makedirs(outdir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
print(f"# ab: cpu {sorted(os.sched_getaffinity(0))}, arms {arms}, args {rest}", flush=True)


def sample(tag, checkout, n, extra=()):
    out = os.path.join(outdir, f"{tag}-{n}.json")
    env = dict(os.environ, PYTHONPATH=checkout)
    start = time.perf_counter()
    with open(os.path.join(outdir, f"{tag}-{n}.log"), "w") as log:
        status = subprocess.call(
            [sys.executable, "-u", os.path.join(here, "profile_setup.py"), *rest,
             "--out", out, *extra], env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - start
    info = json.load(open(out)) if status == 0 and os.path.exists(out) else {}
    print(f"{tag}-{n}: exit {status}, process {wall:.1f} s, setup {info.get('setup_s')}, "
          f"to first iteration {info.get('to_first_iteration_s')}, "
          f"iterations {[round(x, 2) for x in info.get('iterations_s', [])]}, "
          f"E {info.get('energy')}", flush=True)
    return info


for tag, checkout in arms:
    sample(tag, checkout, "w", ("--energies", os.path.join(outdir, f"{tag}.npz")))
results = {tag: [] for tag, _ in arms}
for i in range(runs):
    order = arms if i % 2 == 0 else arms[::-1]
    for tag, checkout in order:
        results[tag].append(sample(tag, checkout, str(i + 1)))
for tag, infos in results.items():
    for key in ("setup_s", "to_first_iteration_s"):
        values = [x[key] for x in infos if x.get(key) is not None]
        if values:
            print(f"# {tag} {key}: median {statistics.median(values):.2f} s over "
                  f"{len(values)} ({', '.join(f'{v:.2f}' for v in values)})", flush=True)
