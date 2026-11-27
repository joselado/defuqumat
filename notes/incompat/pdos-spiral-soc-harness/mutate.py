"""P203 wiring mutants: each is applied alone, its fast test is run, the file restored.

Usage: mutate.py <worktree> <py1.sh>. Prints one line per mutant: killed or survived.
"""
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
py1 = sys.argv[2]
P = "defuqumat/projwfc/projections.py"
W = "defuqumat/workflows/pdos.py"
A = "defuqumat/projwfc/angular_momentum.py"
T = "tests/unit/test_spiral_projections.py"
MUTANTS = [
    ("splice rows exchanged", P,
     "[orbitals[:nk, :npwx], orbitals[nk:, npwx:]]",
     "[orbitals[nk:, :npwx], orbitals[:nk, npwx:]]", "embedding and h2"),
    ("rotate table for a spiral", P,
     'spin_rule=("rotate" if _wrong_rule == "rotate" else "scalar")', 'spin_rule="rotate"',
     "scalar_table"),
    ("turning phase dropped", P,
     'if components == "spin" and spiral and _wrong_rule != "no-turn":',
     "if False:", "cross_block"),
    ("turning phase with the other sign", P,
     'sense = 1.0 if _wrong_rule == "minus" else -1.0', "sense = 1.0", "cross_block"),
    ("position folded into the cell", P,
     "        tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float)\n"
     "        sigma = ",
     "        tau = np.asarray(system.structure.positions_crystal(system.cell), dtype=float) % 1.0\n"
     "        sigma = ", "lattice_vector"),
    ("scalar table couples the spin halves", P,
     "weight = 1.0 if sigma1 == sigma else 0.0", "weight = 1.0", "collinear_table"),
    ("spiral default along z", W, '''    if getattr(calculation, "spiral", None):
        return "local"''', '''    if getattr(calculation, "spiral", None):
        return "z"''', "z_axis"),
    ("spin_axes left in the turned frame", W,
     "        axes = turned_to_laboratory(axes, calculation)\n",
     "        axes = axes\n", "twice_the_site_spin"),
    ("site spin of a block split at nk", A,
     "orbitals = conjugate[:count] if slot == 0 else conjugate[count:]",
     "orbitals = conjugate[:nk] if slot == 0 else conjugate[nk:]", "streamed_store"),
    ("site spin wedge by the axial rule", A,
     '    if getattr(calculation, "spiral", None):\n        # **The spin space group',
     '    if False:\n        # **The spin space group', "turned_frame"),
]
for name, path, old, new, selector in MUTANTS:
    file = root / path
    text = file.read_text()
    assert text.count(old) == 1, (name, text.count(old))
    file.write_text(text.replace(old, new))
    try:
        run = subprocess.run(
            [py1, "-m", "pytest", T, "-q", "-x", "-m", "not slow", "-k", selector,
             "-p", "no:cacheprovider"],
            cwd=root, capture_output=True, text=True,
            env={**__import__("os").environ, "PYTHONPATH": str(root), "PY1_WAIT": "3000"})
        tail = [l for l in run.stdout.splitlines() if "passed" in l or "failed" in l]
        verdict = "killed" if run.returncode != 0 else "SURVIVED"
        print(f"{name:40s} [{selector}] {verdict}: {tail[-1] if tail else run.stdout[-200:]}",
              flush=True)
    finally:
        file.write_text(text)
