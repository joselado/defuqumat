"""Run pw.x on inputs under slot.sh, three times each, and print the wall times."""
import os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
for name in sys.argv[1:]:
    for rep in range(3):
        env = dict(os.environ, OMP_NUM_THREADS="1", ESPRESSO_TMPDIR=f"./tmp-{name}",
                   ESPRESSO_PSEUDO="/l/ladovj1/w-setup1/tests/data/pseudo")
        t = time.time()
        with open(name + ".in") as fin, open(f"{name}-{rep}.out", "w") as fout:
            status = subprocess.call(["/l/ladovj1/qe-7.5/bin/pw.x"], stdin=fin, stdout=fout, env=env)
        print(name, rep, "status", status, "wall", round(time.time() - t, 2), "s", flush=True)
