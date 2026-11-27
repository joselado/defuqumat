"""Check 1: the start across chunks and k order (the energies are energies.py).

argv[1] == "start" runs the start comparison.
"""
import sys
import warnings

WT = "/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a335000157a56bda4"
sys.path.insert(0, WT)
sys.path.insert(0, WT + "/tests/unit")

import numpy as np  # noqa: E402

import defuqumat  # noqa: E402
from defuqumat.batching import k_chunks  # noqa: E402
from defuqumat.calculator import Calculator  # noqa: E402
from defuqumat.scf import driver  # noqa: E402
from test_startingwfc import SILICON_8K  # noqa: E402

print(f"defuqumat from {defuqumat.__file__}", flush=True)
warnings.simplefilter("ignore")
PSEUDO = WT + "/tests/data/pseudo"

if len(sys.argv) > 1 and sys.argv[1] == "start":
    calc = Calculator.from_text(SILICON_8K, PSEUDO, k_batch=1, announce=False)
    calculation = calc.calculation
    hams = calculation.hamiltonian(
        calculation.potential(calculation.starting_density()).v_scf)
    nk = calculation.system.kpoints.nk
    real_rotate = driver._rotate_all
    driver._rotate_all = lambda h, v, nbnd, kb, indices=None: (None, v[..., :nbnd, :])
    spans = {}
    for start in ("atomic", "atomic+random"):
        whole = np.asarray(calculation.starting_wavefunctions(hams, 8, startingwfc=start))
        spans[start] = whole
        worst1 = 0.0
        for ik in range(nk):
            one = np.asarray(calculation.starting_wavefunctions(
                hams, 8, rows=np.array([ik]), startingwfc=start))
            worst1 = max(worst1, float(np.abs(one[:, 0] - whole[:, ik]).max()))
        perm = np.array([7, 3, 0, 5])
        chunk = np.asarray(calculation.starting_wavefunctions(
            hams, 8, rows=perm, startingwfc=start))
        worstp = float(np.abs(chunk - whole[:, perm]).max())
        perm2 = np.array([5, 0, 3, 7])
        chunk2 = np.asarray(calculation.starting_wavefunctions(
            hams, 8, rows=perm2, startingwfc=start))
        worstp2 = float(np.abs(chunk2 - whole[:, perm2]).max())
        print(f"span {start}: chunks of 1 vs whole {worst1:.3e}; rows [7,3,0,5] vs whole "
              f"{worstp:.3e}; rows [5,0,3,7] vs whole {worstp2:.3e}", flush=True)
    # The ratio random/atomic, wherever atomic is nonzero, is one array at every k.
    a, r = spans["atomic"][0], spans["atomic+random"][0]
    npwx = calculation.basis.npwx
    own = int(np.asarray(calculation.basis.planewaves.mask).sum(-1).max())
    factor = np.asarray(driver.atomic_random_factor(8, 1, own, npwx, np.complex128))
    worst_ratio, nonzero = 0.0, 0
    for ik in range(nk):
        live = np.abs(a[ik]) > 1e-8
        nonzero += int(live.sum())
        ratio = r[ik][live] / a[ik][live]
        worst_ratio = max(worst_ratio, float(np.abs(ratio - factor[live]).max()))
    print(f"ratio random/atomic against the factor at every k: {worst_ratio:.3e} "
          f"over {nonzero} entries; npwx {npwx}, own {own}", flush=True)
    driver._rotate_all = real_rotate
    # The rotated starts too: chunk of one vs whole, under each start.
    for start in ("atomic", "atomic+random"):
        whole = np.asarray(calculation.starting_wavefunctions(hams, 8, startingwfc=start))
        worst = 0.0
        for rows, live in k_chunks(nk, 1):
            one = np.asarray(calculation.starting_wavefunctions(
                hams, 8, rows=rows, startingwfc=start))
            worst = max(worst, float(np.abs(one[:, :live] - whole[:, np.asarray(rows[:live])]).max()))
        print(f"rotated {start}: chunks of 1 vs whole {worst:.3e}", flush=True)



# The energy arms that stood here were dropped: on a CPU every memory mode runs
# k_batch = 1 with the device store, so "speed" was not the whole axis. The
# energy check is energies.py. The rotated "atomic" start differing by 1.28
# between a chunk and the whole set is rule D4: silicon's degenerate
# multiplets, the same span with other vectors; the factor splits them (9.5e-13).
