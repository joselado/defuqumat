"""Is the centre's ground state locked by its pure atomic start? nbnd = nocc against a random top-up."""
import sys
from pathlib import Path

WT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a6745f7d0e72e47a8")
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "notes" / "incompat" / "I3-debug"))
import numpy as np  # noqa: E402
import harness as H  # noqa: E402

ecut = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [12.0, 96.0]
for arm in sys.argv[1].split(","):
    text = H.input_text(arm, ecut, None)
    nocc = 15 if arm.startswith("scalar") else 30
    # 18 atomic orbitals for the scalar file, 36 spinor ones for the
    # relativistic one: more bands than that are topped up with random vectors.
    extra = 22 if arm.startswith("scalar") else 40
    for nbnd in (None, extra):
        kw = {} if nbnd is None else {"nbnd": nbnd}
        c = H.calculator(text, 1e-14, 300, **kw)
        r = c.get_scf()
        line = f"{arm} {ecut} nbnd {nbnd or 'default'}: E = {r.total_energy:.10f} Ry, {r.iterations} it"
        if nbnd is not None:
            e = np.asarray(r.eigenvalues).reshape(-1, nbnd) * 13.605693123
            line += (f", direct gaps {np.array2string(e[:, nocc] - e[:, nocc - 1], precision=3)} eV,"
                     f" HOMO-LUMO {e[:, nocc].min() - e[:, nocc - 1].max():.3f} eV")
        print(line, flush=True)
        del c, r
