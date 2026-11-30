"""P207 probe 3: the k-sets of a lelfield run, construction only (no SCF, no moments).

Usage: probe_kset.py <worktree>

For each committed lelfield input (cutoffs lowered: construction does not need a basis
that converges): the k-set's grid, ``is_reduced``, ``covers_a_whole_grid``, and what
``kpm/traces.py:whole_grid_calculation`` does with it (the PDOS, LDOS and conductivity
call it). Then, on the dimer chain, what ``at_kpoints`` does to ``berry_field`` (the
``kpoints=`` route of ``run_kpm_dos`` and the unfolding both go through it), and what
``run_kpm_dos(kpoints=another set)`` gives today.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import common  # noqa: E402

root = common.setup(sys.argv[1])

from defuqumat.kpm.traces import whole_grid_calculation  # noqa: E402
from defuqumat.system.kpoints import KPoints, covers_a_whole_grid, is_reduced  # noqa: E402

LOW = [("ecutwfc = 25.0", "ecutwfc = 6.0"), ("ecutwfc = 20.0, ecutrho = 160.0",
                                              "ecutwfc = 6.0, ecutrho = 48.0"),
       ("ecutwfc = 20.0", "ecutwfc = 6.0")]
FILES = ["h2-dimer-chain-lelfield.in", "h-chain-90deg-lelfield.in",
         "h-chain-spiral-lelfield.in", "si8-lelfield.in", "si8-lelfield-automatic.in",
         "si8-us-lelfield.in", "si8-paw-lelfield.in", "si8-paw-lelfield-y.in",
         "se-trigonal-soc-lelfield.in"]
for name in FILES:
    text = common.text_of(root, name)
    for old, new in LOW:
        if old in text:
            text = text.replace(old, new)
            break
    text = text.replace(", startingwfc = 'file', startingpot = 'file'", "")
    try:
        calc, system, _ = common.calculation_of(root, text)
    except Exception as error:  # noqa: BLE001
        print(common.stamp(), name, "does not build:", type(error).__name__, str(error)[:200])
        continue
    k = system.kpoints
    line = (f"{name}: nk {k.nk}, grid {k.grid}, reduced {is_reduced(k)}, whole grid "
            f"{covers_a_whole_grid(k, system.cell)}, nosym {system.nosym}, "
            f"use_symmetry {getattr(calc, 'use_symmetry', None)}, spiral {calc.spiral}")
    try:
        moved = whole_grid_calculation(calc)
        line += "; whole_grid_calculation: " + ("unchanged" if moved is calc else
                                                f"moved to nk {moved.system.kpoints.nk}")
    except Exception as error:  # noqa: BLE001
        line += f"; whole_grid_calculation raises {type(error).__name__}: {str(error)[:160]}"
    print(common.stamp(), line, flush=True)

# --- at_kpoints and the kpoints= route, on the dimer chain ---------------------------
text = common.text_of(root, "h2-dimer-chain-lelfield.in")
calc, system, pseudos = common.calculation_of(root, text)
other = KPoints.from_crystal(np.array([[0, 0, 0], [0, 0, 1 / 3], [0, 0, 2 / 3]]),
                             np.ones(3) / 3, system.cell) if hasattr(
    KPoints, "from_crystal") else None
if other is None:
    other = KPoints.automatic((1, 1, 3), (0, 0, 0), system.cell)
moved = calc.at_kpoints(other)
print(common.stamp(), "at_kpoints to nk", moved.system.kpoints.nk, ": berry_field carried",
      moved.berry_field is calc.berry_field, ", its strings", moved.berry_field.strings.tolist(),
      ", plus_index", moved.berry_field.plus_index.tolist(), flush=True)
import defuqumat.kpm.dos as kdos  # noqa: E402

density = calc.starting_density()
for label, kp in (("another set (1x1x3)", other), ("the SCF's own list", system.kpoints)):
    try:
        out = kdos.run_kpm_dos(system, pseudos, density, calculation=calc, kpoints=kp,
                               trace="exact", n_moments=8, control_variate=False)
        print(common.stamp(), f"run_kpm_dos(kpoints={label}) RUNS, mu_0 {out.samples[0, 0, 0]:.4f}",
              flush=True)
    except Exception as error:  # noqa: BLE001
        print(common.stamp(), f"run_kpm_dos(kpoints={label}) raises {type(error).__name__}: "
              f"{str(error)[:200]}", flush=True)
print(common.stamp(), "done", flush=True)
