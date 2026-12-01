# Step 3c of the memory plan: the proposed record

Branch `checkpoint-scans` from master `69ebc394`. This file holds the text proposed for
`PLAN.md` (P224) and for `OPEN.md` Part XXXII item 7 (b), which this branch does not edit.

## Proposed `PLAN.md` P224

### P224 -- A folder per value for the scans, and a SIGTERM that writes the state (step 3c of `plans/memory-management.md`). DONE 2026-12-01 on branch `checkpoint-scans` from master `69ebc394`, not merged, not pushed (`defuqumat/scf/checkpoint.py` `system_fingerprint`, `SCAN_PREFIX`, `CheckpointedOnSignal`, `value_names`, `scan_root`, `scan_directories`, `point_options`; `defuqumat/scf/driver.py` `_SignalStop`, `run_scf(checkpoint_automatic=, resume_over_seed=)`, the SIGTERM stop of the loop; `workflows/spiral.py` `run_spiral_scan`; `workflows/anisotropy.py` `run_relaxed_anisotropy` (the refusal of one directory for several directions removed); `response/magnetoelectric.py` `magnetoelectric_tensor`; `calculator.py` the texts of `_inner_scf_options`, `_shared_scf_options`, `get_spiral_scan`, `get_relaxed_anisotropy`, `RUN_STATE_OPTIONS`; tests `tests/unit/test_checkpoint_scans.py` (6, fast); `test_checkpoint_auto.py`, `test_checkpoint_scope.py` and the slow `test_parallel.py` changed; the guide's performance, spirals and anisotropy pages; `OPEN.md` Part XXXII item 7)

**Step 3c of the memory plan: a folder per value for the scans, and a SIGTERM handler.**
`plans/memory-management.md` Phase 3, step 3c, `OPEN.md` Part XXXII item 7 (b).

**A folder per value.** `run_spiral_scan`, `run_relaxed_anisotropy` and
`magnetoelectric_tensor` take a root, the `checkpoint_dir` named in the call (in
`scf_options` for the tensor) or, with `auto_checkpoint` on, `checkpoint.auto_root()`
(`checkpoint.scan_root`). A computed start in the options (`AUTO_REFUSING_SEEDS`) takes no
automatic root, as for one SCF. Each inner SCF gets
`<root>/scan-<kind>-<digest>/<value>` as its `checkpoint_dir`, with `auto_checkpoint=False`
(`checkpoint.point_options`), so a point never shares the folder of a plain SCF. The value
names are `q_0.125_0_0`, `dir_0.70710678_0_0.70710678`, `B_0_0_0.025`: each component
rounded to 1e-8 and printed with eight significant digits, `-0` as `0`
(`checkpoint.value_names`). A value met again in the list gets `-2`, `-3`, since a second
visit of a walk out and back can land on another branch than the first.

**The walk is part of the name.** The digest (`checkpoint.scan_directories`) is of the base
system's fingerprint (`checkpoint.system_fingerprint`: every key of `run_fingerprint` but
`quantization_axis` and `fft_grid`, which the `Calculation` derives from the same system,
with the named seeds and the loop keys), the full ordered list of values, the `chain` choice
(`warm_start` of the scan, `chain` of the tensor, `False` for the anisotropy) and the options
that change the start of a point (`soc_scale`, `require_spin_orbit` for the anisotropy). A
warm walk carries each point's state into the next (P216), and with a U or several magnetic
minima the order can decide the branch; the run fingerprint of a point holds its value and
not its walk, so it cannot tell two walks apart. The point's own fingerprint check (P222)
stays the second guard. `run_fingerprint` now calls `system_fingerprint` and adds the two
keys; its output is unchanged.

**The chain and the resume.** `run_scf` lets `starting_from` win over a checkpoint, always.
A warm point is handed the walk's seed as `starting_from`, so without a change it would never
resume. `run_scf(resume_over_seed=True)`, set by `point_options` unless the caller named a
`starting_from` of its own (which is not in the digest): when the folder holds a state, the
seed is set aside, the resume branch runs as for any named directory (fingerprint, policy,
unreadable file, electron count), and the seed comes back when the state is not resumed. So
on a rerun the finished points resume their converged states and the walk continues from
them; the magnetoelectric `chain=True` keeps its physics the same way. A cold spiral scan
with a named directory used to start each point from the file of the point before (the
transported seed of P216 through one shared file), which made it a warm walk; it is cold now.
`run_scf(checkpoint_automatic=True)` makes a named folder behave as the automatic one (an old
file never resumes, another run's, an unreadable one or a failed electron count starts
fresh), for the points under the automatic root.

The refusal of `run_relaxed_anisotropy` for one `checkpoint_dir` and several directions
(audit 2026-11-20c #24) is removed: each direction has its own folder, so direction 2 cannot
resume direction 1's state. `get_relaxed_anisotropy(checkpoint_dir=...)` forwards it as the
root. The constructor's `checkpoint_dir` is still withheld from all three
(`RUN_STATE_OPTIONS`), with the warning's cure now naming the call's directory and
`auto_checkpoint`.

**A SIGTERM writes the state.** `driver._SignalStop`, one object per `run_scf`, held in its
local `signal_stop`. It is installed before the loop when a checkpoint is active (named or
automatic), on the main thread only, and not over a handler `signal.getsignal` cannot give
back (`None`). The handler sets `fired`. The loop reads it at the top of the next iteration
(`iteration > resumed_at + 1`, so a body has run), takes the `max_seconds` exit, the
unconverged exit writes the state and mixer pair (P222's writer), and then `run_scf`
restores the old handler and raises `checkpoint.CheckpointedOnSignal(directory, iterations)`,
a `BaseException` as `KeyboardInterrupt` is, so a workflow's `except Exception` does not
carry on to its next point. A signal in the last iteration or in the final write is caught
by a check after the write. If the write was refused (`checkpointing` false), the old handler
is restored and the signal raised again, so the process ends as without a checkpoint.

The handler is restored on every exit of the loop, but not on an exception inside it: a
`finally` would re-indent 1400 lines of the loop, and a wrapper around `run_scf` moved every
`stacklevel=2` warning of `run_scf` onto the wrapper's line (seen in the first version: the
`RuntimeWarning` of an unconverged run pointed at `return function(*args, **kwargs)` in
`driver.py`). So the handler asks, when called, whether its `run_scf` is still on the stack
(a frame named `run_scf` whose local `signal_stop` is this object, walked from the
interrupted frame). If not, it restores the old handler and raises the signal again, so the
signal reaches the old handler. No frame is held. `install` unwraps a stale handler to the one
it stood for.

**Under pools nothing is installed.** `jax.distributed.initialize` starts JAX's preemption
service, whose C++ handler `signal.getsignal` does not see, and a Python handler would
replace it for good. The pooled stop stays `poll_stop` (agreed by the protocol on every
pool), with rank 0's flag broadcast at the iteration boundary (`broadcast_flag`, as before),
so no pool waits in a collective. New: with a checkpoint every pool raises
`CheckpointedOnSignal` after the pooled write; without one a pooled run returns as before,
which `run_relax` reads through `stop_latched`. The scans themselves refuse pools
(`Calculator` guards), so a scan root is resolved on one process only.

Tests, `tests/unit/test_checkpoint_scans.py`, 6, none slow, 45 s together on this workstation (killed scan 10.9 s, SIGTERM subprocess 10.5 s, order and walk 8.2 s, automatic root 7.1 s, anisotropy 5.1 s, handler 2.5 s; the first test pays the compilation). The spiral cases run on
the hydrogen chain at 16 Ry and two k-points (at 12 Ry a converged point took two
iterations to stop again on a rerun, at 16 and 25 Ry one):

- a warm scan of three `q`, the third killed by an injected exception after two iterations
  (an unconverged exit that writes), resubmitted: the three folders exist, the first two
  files are converged, the third at iteration 2; the rerun takes one iteration on each of
  the first two and starts the third at iteration 3, all converged, and the energies agree
  with the uninterrupted walk within 1e-7 Ry at `conv_thr = 1e-8`. Measured at 25 Ry and four
  k-points: 1.3e-8 and 2.3e-8 Ry on the two resumed converged points (one more iteration from
  the output density) and 1.1e-16 Ry on the killed point, which continues its own path;
- another order of the same two `q` and the cold walk of them take two more scan folders and
  start at iteration 1; the same warm command again resumes each point in one iteration;
- the automatic root: `defuqumat-checkpoints/scan-spiral-<digest>/q_*`, nothing beside it,
  a rerun in one iteration a point, another order a second scan folder, and a plain SCF of the
  chain at its own `q` starts at iteration 1;
- the relaxed anisotropy on the chain without its spiral (`require_spin_orbit=False`, `x` and
  `z`): two folders `dir_1_0_0` and `dir_0_0_1`, and the rerun through
  `get_relaxed_anisotropy(checkpoint_dir=...)` takes one iteration a direction
  (`RelaxedDirection.iterations` is absolute, the first count plus one);
- SIGTERM: a subprocess SCF of the hydrogen atom with `checkpoint_every = 1000` and an
  unreachable `conv_thr`, sent SIGTERM from inside its first iteration (a patched
  `next_ethr`), exits with code 1 and `CheckpointedOnSignal` and the folder in its traceback,
  and leaves the pair of iteration 1 (converged false, one stamp); the same command resumes at
  iteration 2. The subprocess prints `defuqumat.__file__`, checked to be the tree under test;
- the handler: with a recorder installed as the caller's handler, an SCF without a directory
  sees the recorder inside its loop, one with a directory sees another handler, the recorder is
  back after the return, and after an exception in the loop a SIGTERM reaches the recorder and
  leaves it installed.

At master `69ebc394` (the file copied into a `git archive` of it) all six fail, each by what the run does: the three spiral tests find no scan folder (the points share `ck`), the anisotropy test meets the refusal of one `checkpoint_dir` for two directions, the SIGTERM child dies of the signal (return code -15, no traceback), and the handler test sees the recorder inside a loop with a directory.

Changed tests: `test_checkpoint_auto.py`'s scan test now asserts that a scan leaves no digest
folder of a plain SCF (it writes its scan folder); `test_checkpoint_scope.py`'s refusal of one
directory for two directions becomes a test that the two directions get two folders under it
and that another order gets another scan folder, and the magnetoelectric and the one-direction
tests read the folder under the root; the slow `test_parallel.py`
`test_a_sigterm_stops_every_pool_at_the_same_iteration` catches `CheckpointedOnSignal`
(not run).

Existing files run with `-m "not slow"`, one process each, all passing: `test_checkpoint_auto.py` (32 and 1 skipped, 82 s), `test_checkpoint_fingerprint.py` (17, 55 s), `test_checkpoint.py` (21, 98 s), `test_scf_restart.py` (42, 101 s, with the QE tree), `test_checkpoint_scope.py` (18, 5 s), `test_calculator.py` (55, 33 s), `test_spiral_transport.py` (13, 20 s), `test_magnetoelectric_machinery.py` (5, 2 s), `test_anisotropy_quantization_axis.py` (12, 5 s), `test_rotating_moments.py` (17, 4 s), `test_startingwfc.py` (17, 28 s), `test_sibling_refusals.py` (39, 10 s). `tools/check_guide.py` passes.

Slow files the change touches, for the user to run: `tests/unit/test_parallel.py` (the pooled
SIGTERM now raises), `tests/regression/test_relaxed_anisotropy.py`,
`tests/regression/test_spin_spirals.py`, `tests/regression/test_spiral_relaxation.py`,
`tests/regression/test_magnetoelectric.py`, `tests/unit/test_spiral_transport.py`,
`tests/unit/test_checkpoint.py`, `tests/unit/test_scf_restart.py`,
`tests/unit/test_calculator.py`, `tests/regression/test_noncollinear_hubbard_resume.py`.

Not done here: the check of `OPEN.md` item 7 (b) on `co-tetragonal-relaxed-mae.in` (a relaxed
anisotropy killed in its second direction and resubmitted, `E(z) - E(x)` against the
-0.422517 meV of the separate runs), which is two fully relativistic SCFs at `conv_thr =
1e-10` and belongs on D22 or Triton; a real Slurm time limit and the capped scope of this
workstation sending the SIGTERM (the subprocess test sends it by hand); a pooled run with a
checkpoint stopped by SIGTERM end to end (slow `test_parallel.py`).

## Proposed `OPEN.md` Part XXXII item 7

Heading: `[(a) done 2026-12-01, PLAN.md P222; (b) done 2026-12-01, PLAN.md P224]`.

Paragraph to add after "Done, (a)":

**Done, (b), 2026-12-01 (`PLAN.md` P224).** The spiral scan, the relaxed anisotropy and the
magnetoelectric tensor give each value a folder of its own,
`<root>/scan-<kind>-<digest>/<value>`, under the `checkpoint_dir` named in the call or the
automatic root, the digest holding the base system, the ordered values and the warm or cold
walk. A warm scan of three `q` on the hydrogen chain, killed in its third point and
resubmitted, resumed the first two in one iteration each and the third at its own iteration
3, within 1e-7 Ry of the uninterrupted walk. A SIGTERM during an SCF with a checkpoint writes
the state and raises `CheckpointedOnSignal`. The cobalt check of "How to know it worked" (b)
is not run; it is for D22 or Triton.
