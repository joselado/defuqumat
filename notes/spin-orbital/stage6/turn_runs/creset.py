"""The plain control of arm C3: Anderson with its history reset where C3 turned.

C3 (turns, ``site_turn_history = 'drop'``) resets the Anderson history at every
turn, 660 of its 800 iterations. This run takes no turn and resets the history
after the mix of exactly the iterations at which C3 turned (read from
``results/C3.json.gz``), from the same start, so it separates the resets from the
turns (the second read, finding 4). Label ``C3reset``.
"""
import gzip
import json
from pathlib import Path

from common import load_state, o2c_system, run_arm
from defuqumat.scf.mixing import AndersonMixer

trace = json.loads(gzip.open(Path(__file__).parent / "results" / "C3.json.gz").read())["trace"]
resets = {row["iteration"] for row in trace if "site_turn" in row}
print(f"resetting after the mix of {len(resets)} iterations", flush=True)

mix = AndersonMixer.mix
calls = {"n": 0}


def mix_then_reset(self, *args, **kwargs):
    out = mix(self, *args, **kwargs)
    calls["n"] += 1
    if calls["n"] in resets:
        self.reset()
    return out


AndersonMixer.mix = mix_then_reset
system, pseudos = o2c_system()
rho, becsum, ns, _ = load_state("cstart")
run_arm("C3reset", system, pseudos, None, 1e-10, starting_density=rho,
        starting_becsum=becsum, starting_ns=ns, conv_thr=1e-13, max_iterations=800)
print("mix calls", calls["n"], flush=True)
