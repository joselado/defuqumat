"""Which route moves the energy of the input_dft = 'PZ' arm: the seed, the frozen basis, or the geometry."""
import sys
from pathlib import Path

WT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a6745f7d0e72e47a8")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "notes" / "incompat" / "I3-debug"))
import numpy as np  # noqa: E402
import harness as H  # noqa: E402
from defuqumat import Calculator  # noqa: E402

arm = sys.argv[1] if len(sys.argv) > 1 else "scalar-lda"
text = H.input_text(arm, [12.0, 96.0], None)
nocc = 15 if arm.startswith("scalar") else 30
c = H.calculator(text, 1e-14, 300, nbnd=nocc + 4)


def report(label, calc):
    r = calc.get_scf()
    e = np.asarray(r.eigenvalues).reshape(-1, nocc + 4) * 13.605693123
    gap = e[:, nocc] - e[:, nocc - 1]
    print(f"{label}: E = {r.total_energy:.10f} Ry, {r.iterations} it, "
          f"direct gaps {np.array2string(gap, precision=3)} eV, "
          f"homo-lumo {e[:, nocc].min() - e[:, nocc - 1].max():.3f} eV, "
          f"cut_gap {r.cut_gap}", flush=True)
    return r.total_energy


e0 = report("centre", c)
pos = np.asarray(c.system.structure.positions, dtype=float)
report("with_positions, no move", c.with_positions(pos.copy()))
report("fresh calculator, no move",
       Calculator(c.system, c.pseudos, announce=False, **c.defaults))
moved = pos.copy()
moved[0, 2] += 0.01
report("with_positions, +0.01 z", c.with_positions(moved))
system = c.system.with_cell(c.system.cell.at, moved)
report("fresh calculator, +0.01 z", Calculator(system, c.pseudos, announce=False, **c.defaults))
