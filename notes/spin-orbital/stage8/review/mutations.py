"""Review of Stage 8: which mutations of the new code do the fast tests kill?

Run on a scratch copy of the package (``git archive`` of the branch), never on
the worktree: ``mutations.py <copy>``. Each mutation is one exact replacement
in one file; the fast test file that covers that file is then run in a child
Python with the copy first on the path, and the file is restored.
"""
import os
import subprocess
import sys
import time

COPY = os.path.abspath(sys.argv[1])
ONLY = sys.argv[2:]
PH = "tests/unit/test_finite_phonons.py"
RX = "tests/unit/test_relax_carries_ns.py"
FP = "defuqumat/workflows/finite_phonons.py"
RL = "defuqumat/workflows/relax.py"
VC = "defuqumat/workflows/vc_relax.py"
CA = "defuqumat/calculator.py"
BU = "defuqumat/system/builder.py"

MUTATIONS = [
    ("F1 the sign of the difference", FP, PH,
     "row[direction] = -(pair[0] - pair[1]) / (2.0 * displacement)",
     "row[direction] = (pair[0] - pair[1]) / (2.0 * displacement)"),
    ("F3 no hermitisation", FP, PH,
     "    matrix = 0.5 * (matrix + matrix.transpose(2, 3, 0, 1))\n",
     "    matrix = matrix\n"),
    ("F4 no orbit weight", FP, PH,
     "matrix[atom] = np.asarray(row) * sizes[atom]", "matrix[atom] = np.asarray(row)"),
    ("F5 the ns guard ten times looser", FP, PH,
     "run.ns_distance > max_ns_distance:", "run.ns_distance > 10 * max_ns_distance:"),
    ("F6 the forces after sumfor", FP, PH,
     "+ np.asarray(computed.total_before_correction) / computed.forces.shape[0])",
     "+ 0.0 * np.asarray(computed.total_before_correction))"),
    ("F7 the centre not started from the reference ns", FP, PH,
     "starting_ns=reference.ns, verbose=verbose", "starting_ns=None, verbose=verbose"),
    ("F8 a displaced run not started from the centre ns", FP, PH,
     "starting_becsum=becsum, starting_ns=centre.ns,", "starting_becsum=becsum, starting_ns=None,"),
    ("F9 the sum rule never imposed", FP, PH,
     "    if acoustic_sum_rule:\n", "    if False:\n"),
    ("F11 a symmetric displaced_calculation accepted", FP, PH,
     "        if displaced_calculation.use_symmetry:\n", "        if False:\n"),
    ("F12 the asymmetry after the hermitisation", FP, PH,
     "    asymmetry = float(np.abs(matrix - matrix.transpose(2, 3, 0, 1)).max())\n"
     "    matrix = 0.5 * (matrix + matrix.transpose(2, 3, 0, 1))\n",
     "    matrix = 0.5 * (matrix + matrix.transpose(2, 3, 0, 1))\n"
     "    asymmetry = float(np.abs(matrix - matrix.transpose(2, 3, 0, 1)).max())\n"),
    ("B1 without_symmetry keeps the operation filter", BU, PH,
     "replaced = dataclasses.replace(self, nosym=True, kept_operations=())",
     "replaced = dataclasses.replace(self, nosym=True)"),
    ("R1 ns not carried to the next step", RL, RX,
     "        ns = result.ns\n        # **After** the extrapolation",
     "        ns = ns\n        # **After** the extrapolation"),
    ("R4 the caller's seed handed to every step", RL, RX,
     "            starting_ns=ns,\n", "            starting_ns=starting_ns,\n"),
    ("R2 a resumed run keeps the caller's seed", RL, RX,
     '        starting_ns = getattr(resumed_state, "ns", None)\n', "        pass\n"),
    ("R3 the orbital order never recorded", RL, RX,
     '        "orbital_order": (None if orbital_basis is None\n'
     "                          else result.orbital_order(orbital_basis)),\n",
     '        "orbital_order": None,\n'),
    ("R5 the distance not recorded on the step", RL, RX,
     '        "ns_distance_from_start": result.ns_distance_from_start,\n',
     '        "ns_distance_from_start": {0: 0.0},\n'),
    ("V1 the final SCF from init_ns", VC, RX,
     "mixing_beta=mixing_beta, starting_ns=result.ns,", "mixing_beta=mixing_beta,"),
    ("V2 ns not carried between vc steps", VC, RX,
     "        ns = result.ns\n        # ``_advance`` was the last reader",
     "        ns = ns\n        # ``_advance`` was the last reader"),
    ("C1 get_relax ignores the cached ns", CA, RX,
     '            start["starting_ns"] = self._scf.ns\n', "            pass\n"),
    ("C2 get_relax takes the ns of an unconverged cache", CA, RX,
     "                and self._scf.converged and self._scf.ns is not None):",
     "                and self._scf.ns is not None):"),
]

env = dict(os.environ, PYTHONPATH=COPY, JAX_PLATFORMS="cpu")
for name, path, test, old, new in MUTATIONS:
    if ONLY and name.split()[0] not in ONLY:
        continue
    full = os.path.join(COPY, path)
    text = open(full).read()
    if text.count(old) != 1:
        print(f"{name}: NOT APPLIED ({text.count(old)} matches)", flush=True)
        continue
    open(full, "w").write(text.replace(old, new))
    t = time.time()
    try:
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p",
                              "no:cacheprovider", test], cwd=COPY, env=env,
                             capture_output=True, text=True)
    finally:
        open(full, "w").write(text)
    last = [line for line in run.stdout.strip().splitlines() if line.strip()][-1]
    failed = [line.split(" ")[1] for line in run.stdout.splitlines() if line.startswith("FAILED")]
    print(f"{name}: {'KILLED' if run.returncode else 'SURVIVED'} ({time.time() - t:.0f} s) "
          f"{last}  {' '.join(failed)}", flush=True)
