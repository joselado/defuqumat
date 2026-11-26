"""A positions-only relaxation of the two-oxygen ultrasoft spiral, through ``Calculator.get_relax``.

``tests/data/qe/o2-chain-spiral-us.in`` as committed, the tree's guards, QE's
default thresholds (``forc_conv_thr = 1e-3`` Ry/bohr, ``etot_conv_thr = 1e-4``
Ry). Afterwards a fresh ``Calculation`` at the final positions is converged and
its force recomputed, so the final force is not the relaxation's own number.

    PYTHONPATH=<worktree> py1.sh relax.py
"""
import time
from pathlib import Path

import numpy as np

import defuqumat

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
print("defuqumat from", defuqumat.__file__, flush=True)
assert defuqumat.__file__.startswith(str(WORKTREE))

from defuqumat import Calculator  # noqa: E402

t0 = time.time()
calc = Calculator.from_file(str(WORKTREE / "tests/data/qe/o2-chain-spiral-us.in"),
                            pseudo_dir=str(WORKTREE / "tests/data/pseudo"))


def on_step(step, result=None, forces=None):
    moment = (float(np.abs(np.asarray(result.density)[1:3]).max())
              if result is not None else float("nan"))
    print(f"step {step.index}: E = {step.total_energy:.10f} Ry, max force "
          f"{step.max_force:.3e} Ry/bohr, max |m_transverse| {moment:.3e}, "
          f"t={time.time() - t0:.0f}s", flush=True)


result = calc.get_relax(on_step=on_step)
positions = np.asarray(result.positions)
print(f"converged={result.converged} optimizer_failed={result.optimizer_failed} "
      f"steps={result.nsteps} E={result.total_energy:.10f} t={time.time() - t0:.0f}s",
      flush=True)
print(f"final positions (bohr)\n{positions}", flush=True)
print(f"distance between the two atoms {np.linalg.norm(positions[1] - positions[0]):.4f} bohr",
      flush=True)
print(f"relaxation's final forces\n{np.asarray(result.forces)}\nmax "
      f"{np.abs(np.asarray(result.forces)).max():.3e}", flush=True)
rho = np.asarray(result.scf.density)
print(f"final max |m_transverse| = {np.abs(rho[1:3]).max():.3e}, max |m_z| = "
      f"{np.abs(rho[3]).max():.3e}, |m| integrated per channel "
      f"{[float(np.abs(rho[i]).mean()) for i in range(1, 4)]}", flush=True)

try:
    calc.with_positions(positions).get_forces()
    print("Calculator.with_positions on the spiral: works", flush=True)
except Exception as error:  # recorded: the front door's displaced calculator
    print(f"Calculator.with_positions(...).get_forces() on the spiral: "
          f"{type(error).__name__}: {error}", flush=True)
text = (WORKTREE / "tests/data/qe/o2-chain-spiral-us.in").read_text()
start, end = text.index("ATOMIC_POSITIONS bohr"), text.index("K_POINTS")
text = (text[:start] + "ATOMIC_POSITIONS bohr\n"
        + "".join(f" O {x:.12f} {y:.12f} {z:.12f}\n" for x, y, z in positions) + text[end:])
fresh = Calculator.from_text(text, pseudo_dir=str(WORKTREE / "tests/data/pseudo"))
force = np.asarray(fresh.get_forces().forces)
scf = fresh.get_scf()
rho = np.asarray(scf.density)
print(f"fresh calculation at the final positions (the input's conv_thr 1e-10): forces\n"
      f"{force}\nmax {np.abs(force).max():.3e}, E {scf.total_energy:.10f}, "
      f"max |m_transverse| {np.abs(rho[1:3]).max():.3e} t={time.time() - t0:.0f}s",
      flush=True)
