"""Check 1, energies: three store paths, both starts, twice in one process."""
import sys
import warnings

WT = "/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a335000157a56bda4"
sys.path.insert(0, WT)
sys.path.insert(0, WT + "/tests/unit")
import defuqumat  # noqa: E402
from defuqumat.calculator import Calculator  # noqa: E402
from defuqumat.scf import driver, streaming  # noqa: E402
from test_startingwfc import SILICON_8K  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
warnings.simplefilter("ignore")
PSEUDO = WT + "/tests/data/pseudo"
paths = []
real_stream = streaming.stream_start


def stream_spy(*args, **kwargs):
    paths.append("stream")
    return real_stream(*args, **kwargs)


driver.stream_start = stream_spy


def scf(start, **opts):
    paths.clear()
    calc = Calculator.from_text(SILICON_8K, PSEUDO, announce=False, **opts)
    result = calc.get_scf(startingwfc=start) if start else calc.get_scf()
    return repr(float(result.total_energy)), result.iterations, calc.calculation.k_batch, list(paths)


ARMS = (("CPU default (k_batch=1, device)", {}),
        ("whole axis (k_batch=None)", dict(k_batch=None)),
        ("streamed k_batch=1", dict(k_batch=1, wfc_store="stream")),
        ("streamed k_batch=3", dict(k_batch=3, wfc_store="stream")))
for start in (None, "atomic"):
    for label, opts in ARMS:
        first = scf(start, **opts)
        second = scf(start, **opts)
        print(f"{start or 'default':8s} {label:32s} E={first[0]} it={first[1]} k_batch={first[2]} "
              f"path={first[3] or 'whole'} | again E={second[0]} it={second[1]} "
              f"same={first[:2] == second[:2]}", flush=True)
