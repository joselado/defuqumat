"""The shipped path: a spinor phonon through the front door, default memory mode, no patch."""
import sys
from pathlib import Path

WT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a6745f7d0e72e47a8")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "notes" / "incompat" / "I3-debug"))
import numpy as np  # noqa: E402
import defuqumat  # noqa: E402
from defuqumat import Calculator  # noqa: E402
import harness as H  # noqa: E402

print("defuqumat from", defuqumat.__file__, flush=True)
text = H.input_text("soc", [12.0, 96.0], None)
calc = Calculator.from_text(text, pseudo_dir=H.PSEUDO, conv_thr=1e-14,
                            max_iterations=300, announce=False)
c = calc.calculation
print(f"memory_mode {c.memory_mode}, k_batch {c.k_batch}, nk {calc.system.kpoints.nk}",
      flush=True)
r = calc.get_scf()
print(f"SCF E = {r.total_energy:.12f} Ry, {r.iterations} iterations", flush=True)
ph = calc.get_phonons(tr2=1e-14)
d = np.asarray(ph.matrix)
print(f"front door: D(0z,0z) = {d[0, 2, 0, 2]:.8f}  D(0z,1z) = {d[0, 2, 1, 2]:.8f}  "
      f"D(0x,0x) = {d[0, 0, 0, 0]:.8f}  D(0x,1x) = {d[0, 0, 1, 0]:.8f}", flush=True)
print(f"frequencies {np.array2string(ph.frequencies, precision=4)}, "
      f"{len(ph.history)} passes, converged {ph.converged}", flush=True)
print("speed-mode smoke (smoke-soc-12.log): 0.10173126 -0.10811705 -0.42918465 0.42704968",
      flush=True)
