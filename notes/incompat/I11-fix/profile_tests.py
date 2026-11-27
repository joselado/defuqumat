"""Where the time of the new fast tests goes, step by step, on their one-k-point cells.

    py1.sh notes/incompat/I11-fix/profile_tests.py us|two|spinor [tr2]
"""

import sys
import time
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))

import defuqumat  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)

import jax.numpy as jnp  # noqa: E402

from defuqumat.io.pwin import Card, read_pw_input  # noqa: E402
from defuqumat.pseudo import read_upf  # noqa: E402
from defuqumat.response.elastic import elastic_constants  # noqa: E402
from defuqumat.response.strain import strain_response  # noqa: E402
from defuqumat.scf import Calculation, run_scf  # noqa: E402
from defuqumat.system import build_system  # noqa: E402

CASES = WORKTREE / "tests" / "data" / "qe"
PSEUDO = WORKTREE / "tests" / "data" / "pseudo"


def at_gamma(case, **overrides):
    parsed = read_pw_input(CASES / f"{case}.in")
    parsed.namelists["system"].update(overrides)
    card = parsed.cards["K_POINTS"]
    parsed.cards["K_POINTS"] = Card(card.name, card.option, (" 1 1 1 0 0 0",))
    system = build_system(parsed)
    return system, tuple(read_upf(PSEUDO / s.pseudo_file) for s in system.structure.species)


what = sys.argv[1]
tr2 = float(sys.argv[2]) if len(sys.argv) > 2 else None
case, overrides, conv = {
    "us": ("si-us-nosym", {}, 1e-8),
    "two": ("si-electrostriction", {"nspin": 2, "tot_magnetization": 0.0,
                                    "starting_magnetization": {(1,): 0.5}}, 1e-6),
    "spinor": ("si-electrostriction", {"noncolin": True}, 1e-8),
}[what]
system, pseudos = at_gamma(case, **overrides)
t = time.time()
calculation = Calculation(system, pseudos, memory_mode="speed")
print(f"{what}: calculation {time.time() - t:.1f} s", flush=True)
t = time.time()
result = run_scf(system, pseudos, calculation=calculation, conv_thr=conv)
print(f"{what}: scf {time.time() - t:.1f} s, {result.iterations} iterations", flush=True)
extra = {} if tr2 is None else {"tr2": tr2, "threshold": 1e-10}
t = time.time()
response = strain_response(calculation, result.wavefunctions, result.eigenvalues,
                           jnp.asarray(result.density), result.becsum, **extra)
print(f"{what}: strain response {time.time() - t:.1f} s, {len(response.history)} passes "
      f"(tr2 {tr2})", flush=True)
for attempt in range(2):
    t = time.time()
    constants = elastic_constants(calculation, result.wavefunctions, result.eigenvalues,
                                  result.density, response,
                                  ground_state_conv_thr=result.conv_thr)
    print(f"{what}: elastic constants {time.time() - t:.1f} s (call {attempt}), "
          f"C11 {constants.voigt[0, 0]:.6f} C44 {constants.voigt[3, 3]:.6f}", flush=True)
