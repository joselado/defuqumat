import subprocess, sys
R = "/l/ladovj1/review/setup"
W = "/l/ladovj1/w-setup1"
for sym in ("nosym", "sym"):
    subprocess.call([sys.executable, "-u", f"{R}/series.py", f"{R}/base", sym, W, "3",
                     "--sym", sym, "--profile", "x"])
