"""The sum and the result object of ``b6bfec66`` against those of the branch, bit for bit, on
a random model (the review of the fixes of Stage 5, 2026-11-30). No SCF.

The two modules of ``b6bfec66`` are read with ``git show`` and loaded beside the branch's.
The model is complex, with a ligand, antiparallel sites and a Methfessel-Paxton smearing, on
a 3x3x3 mesh; both vertices. ``fermi_level_for_count`` is compared too.

Run from the worktree root:
    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage5/review_fixes_checks/old_new_ab.py
"""

import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
ROOT = Path(__file__).resolve().parents[4]

import defuqumat.wannier.exchange as new_sum  # noqa: E402
import defuqumat.workflows.exchange as new_flow  # noqa: E402
from defuqumat.workflows.wannier import uniform_mesh  # noqa: E402


def old(path, name):
    text = subprocess.run(["git", "show", f"b6bfec66:{path}"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout
    module = types.ModuleType(name)
    module.__file__, module.__package__ = str(ROOT / path), name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(text, path, "exec"), module.__dict__)
    return module


old_sum = old("defuqumat/wannier/exchange.py", "defuqumat.wannier.exchange")
old_flow = old("defuqumat/workflows/exchange.py", "defuqumat.workflows.exchange")
sys.modules["defuqumat.wannier.exchange"] = new_sum
sys.modules["defuqumat.workflows.exchange"] = new_flow
assert old_sum is not new_sum and old_flow is not new_flow

rng = np.random.default_rng(11)
div, nw = (3, 3, 3), 7
k = uniform_mesh(div)
grid = np.rint(k * 3).astype(int)
hr = {tuple(r): 0.3 * (rng.normal(size=(2, nw, nw)) + 1j * rng.normal(size=(2, nw, nw)))
      for r in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0])}
h = np.zeros((2, len(k), nw, nw), dtype=complex)
for r, m in hr.items():
    phase = np.exp(2j * np.pi * (k @ np.array(r)))
    h += phase[None, :, None, None] * m[:, None]
h = h + np.conj(np.swapaxes(h, -1, -2))
split = np.diag([1.5, 1.5, 1.5, -1.5, -1.5, -1.5, 0.0])
hu, hd = h[0] + split, h[1] - split
blocks, ligands = [np.arange(3), np.arange(3, 6)], [np.array([6])]
worst = 0.0
for vertex in ("onsite", "bond"):
    results = []
    for s, f in ((old_sum, old_flow), (new_sum, new_flow)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = s.exchange_sum(hu, hd, k, div, blocks, 0.2, 0.05, 1, ligands=ligands,
                                   vertex=vertex)
            r = f.exchange_result(model, (0, 1), np.zeros((2, 3)), np.eye(3))
        results.append((model.x, r.couplings, r.jq_mesh, r.self_term, model.moments))
    for a, b in zip(*results):
        worst = max(worst, float(np.abs(np.asarray(a) - np.asarray(b)).max()))
    print(f"{vertex}: signs {np.sign(results[1][4]).tolist()}, max |J| "
          f"{np.abs(results[1][1]).max():.4e}")
e = np.stack([np.linalg.eigvalsh(hu), np.linalg.eigvalsh(hd)])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    levels = [m.fermi_level_for_count(e, 3.3, 0.05, n) for m in (old_sum, new_sum)
              for n in (0, 1, -1, -99)]
print("levels old:", levels[:4], "\nlevels new:", levels[4:])
print("largest difference of X, J(R), J(q), the self term, the moments:", worst,
      "; of the levels:", max(abs(a - b) for a, b in zip(levels[:4], levels[4:])))
