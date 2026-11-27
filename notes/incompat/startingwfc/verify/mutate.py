"""Check 5: apply each mutation, run the fast tests, restore, and say which tests failed.

Run from the worktree under py1.sh; the children inherit the 4 GB scope.
argv[1:] picks mutations by name (all by default).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

WT = Path("/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a335000157a56bda4")
os.chdir(WT)
DRIVER = "defuqumat/scf/driver.py"
RELAX = "defuqumat/workflows/relax.py"
STREAM = "defuqumat/scf/streaming.py"
VC = "defuqumat/workflows/vc_relax.py"
SPIRAL = "defuqumat/workflows/spiral.py"

MUTATIONS = {
    "M0 no mutation (baseline)": [],
    "M1 amplitude 0": [(DRIVER, "ATOMIC_RANDOM_NOISE = 0.05", "ATOMIC_RANDOM_NOISE = 0.0")],
    "M2 factor also with a top-up": [
        (DRIVER, '        elif span is None and startingwfc == "atomic+random":',
                 '        if span is None and startingwfc == "atomic+random":')],
    "M3a draw shaped by the chunk (position in chunk)": [
        (DRIVER,
         "            atomic = atomic * atomic_random_factor(\n"
         "                atomic.shape[-2], self.npol, own, self.basis.npwx, atomic.dtype)",
         "            atomic = atomic * atomic_random_factor(\n"
         "                atomic.shape[-3] * atomic.shape[-2], self.npol, own, self.basis.npwx,"
         " atomic.dtype).reshape(atomic.shape)")],
    "M3b key folded with the global k row": [
        (DRIVER,
         "def atomic_random_factor(count: int, npol: int, width: int, padded: int, dtype):",
         "def atomic_random_factor(count: int, npol: int, width: int, padded: int, dtype,"
         " seed=ATOMIC_RANDOM_SEED):"),
        (DRIVER, "jax.random.split(jax.random.PRNGKey(ATOMIC_RANDOM_SEED))",
                 "jax.random.split(jax.random.PRNGKey(seed))"),
        (DRIVER,
         "            atomic = atomic * atomic_random_factor(\n"
         "                atomic.shape[-2], self.npol, own, self.basis.npwx, atomic.dtype)",
         "            _ks = range(atomic.shape[-3]) if rows is None else [int(r) for r in rows]\n"
         "            atomic = atomic * jnp.stack([atomic_random_factor(\n"
         "                atomic.shape[-2], self.npol, own, self.basis.npwx, atomic.dtype,"
         " seed=100 + k) for k in _ks])")],
    "M4a run_relax drops it from _scf_loop_options": [
        (RELAX, "        scf_solver=scf_solver, scf_solver_options=scf_solver_options,\n"
                "        startingwfc=startingwfc,\n    )\n    threshold = conv_thr",
                "        scf_solver=scf_solver, scf_solver_options=scf_solver_options,\n"
                "    )\n    threshold = conv_thr")],
    "M4b run_relax does not name it": [
        (RELAX, "    startingwfc: str | None = None,\n    **scf_options,\n) -> RelaxResult:",
                "    **scf_options,\n) -> RelaxResult:"),
        (RELAX, "        scf_solver=scf_solver, scf_solver_options=scf_solver_options,\n"
                "        startingwfc=startingwfc,\n    )\n    threshold = conv_thr",
                "        scf_solver=scf_solver, scf_solver_options=scf_solver_options,\n"
                "    )\n    threshold = conv_thr")],
    "M4c run_vc_relax drops it from _scf_loop_options": [
        (VC, "        startingwfc=startingwfc,\n    )\n    current = base",
             "    )\n    current = base")],
    "M4d run_vc_relax does not name it": [
        (VC, "    startingwfc: str | None = None,\n    **scf_options,\n) -> VCRelaxResult:",
             "    **scf_options,\n) -> VCRelaxResult:"),
        (VC, "        startingwfc=startingwfc,\n    )\n    current = base",
             "    )\n    current = base")],
    "M4e relax_spiral_q drops it from _scf_loop_options": [
        (SPIRAL, "        startingwfc=startingwfc,\n    )\n    free = np.asarray(free",
                 "    )\n    free = np.asarray(free")],
    "M4f relax_spiral_q does not name it": [
        (SPIRAL, "    startingwfc: str | None = None,\n    **scf_options,\n) -> SpiralRelaxResult:",
                 "    **scf_options,\n) -> SpiralRelaxResult:"),
        (SPIRAL, "        startingwfc=startingwfc,\n    )\n    free = np.asarray(free",
                 "    )\n    free = np.asarray(free")],
    "M5a leaf maps 'atomic' to the default": [
        (DRIVER, '        elif span is None and startingwfc == "atomic+random":',
                 '        elif span is None:')],
    "M5b run_scf whole-store call drops it": [
        (DRIVER, "                    hamiltonians, nbnd, span=starting_wavefunctions,\n"
                 "                    startingwfc=startingwfc,\n                )",
                 "                    hamiltonians, nbnd, span=starting_wavefunctions,\n"
                 "                )")],
    "M5c stream_start does not pass it on": [
        (STREAM, "span=span, rows=chunk_rows, startingwfc=startingwfc))",
                 "span=span, rows=chunk_rows))")],
    "M5d run_scf streamed call drops it": [
        (DRIVER, "rows=pool_rows if pooled else None, startingwfc=startingwfc)",
                 "rows=pool_rows if pooled else None)")],
    "M5e run_scf maps 'atomic' to the default": [
        (DRIVER, "    require_known_startingwfc(startingwfc)\n    pools = current_pools() if pools is None else pools",
                 "    require_known_startingwfc(startingwfc)\n    startingwfc = 'atomic+random'\n"
                 "    pools = current_pools() if pools is None else pools")],
}

NEW = ("test_the_factor_is_one_array_at_every_k", "test_run_scf_hands_startingwfc_to_the_start",
       "test_the_relaxations_hand_startingwfc_to_their_scf",
       "test_the_spiral_relaxation_hands_startingwfc_to_its_scf")

wanted = sys.argv[1:] or list(MUTATIONS)
env = dict(os.environ, PYTHONPATH=str(WT))
for name in wanted:
    edits = MUTATIONS[name]
    touched = sorted({path for path, _, _ in edits})
    for path, old, new in edits:
        text = (WT / path).read_text()
        assert text.count(old) == 1, (name, path, old[:60], text.count(old))
        (WT / path).write_text(text.replace(old, new))
    try:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-m", "not slow", "-q", "-rfEs", "-p", "no:cacheprovider",
             "tests/unit/test_startingwfc.py"],
            capture_output=True, text=True, env=env)
        out = run.stdout + run.stderr
        failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) \S+::(\S+)", out, re.M)))
        tail = [line for line in out.splitlines() if re.search(r"passed|failed|error", line)][-1:]
        old_caught = [f for f in failed if not f.startswith(NEW)]
        new_caught = [f for f in failed if f.startswith(NEW)]
        print(f"== {name}: {tail}", flush=True)
        print(f"   caught by the existing tests: {old_caught or 'NONE'}", flush=True)
        print(f"   caught by the new tests:      {new_caught or 'NONE'}", flush=True)
    finally:
        if not touched:
            continue
        subprocess.run(["git", "checkout", "--"] + touched, check=True)
        left = subprocess.run(["git", "diff", "--stat", "--"] + touched,
                              capture_output=True, text=True).stdout.strip()
        assert not left, left
