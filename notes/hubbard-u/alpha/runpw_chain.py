"""Run pw.x: the ground state, then each restart in its own copy of the ground state's outdir."""
import os
import shutil
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)


def run(name, tmp):
    env = dict(os.environ, OMP_NUM_THREADS="1", ESPRESSO_TMPDIR=tmp)
    t = time.time()
    with open(name + ".in") as fin, open(name + ".out", "w") as fout:
        status = subprocess.call(["/l/ladovj1/qe-7.5/bin/pw.x"], stdin=fin, stdout=fout, env=env)
    print(name, "status", status, "wall", round(time.time() - t, 2), "s", flush=True)


gs = sys.argv[1]
if not os.path.exists(f"tmp-{gs}/feo.save/data-file-schema.xml"):
    run(gs, f"tmp-{gs}")
for name in sys.argv[2:]:
    shutil.rmtree(f"tmp-{name}", ignore_errors=True)
    shutil.copytree(f"tmp-{gs}", f"tmp-{name}")
    run(name, f"tmp-{name}")
