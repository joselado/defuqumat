# Step 3c of the memory plan: the proposed record

Branch `checkpoint-scans` from master `69ebc394`. This file holds the text proposed for
`PLAN.md` (P224) and for `OPEN.md` Part XXXII item 7 (b), which this branch does not edit.

## Proposed `PLAN.md` P224

### P224 -- A folder per value for the scans, and a SIGTERM that writes the state (step 3c of `plans/memory-management.md`). DONE 2026-12-01 on branch `checkpoint-scans` from master `69ebc394` (`8bf51389` to `531f2e11`, the second read `6bc3ad31`, its record `58d62eac`, the origin of a point after them `21b66ea7`, and the third read `c0724793` with the record after it; `defuqumat/scf/continuation.py` `continued_state(resume=)`; `SCFResult.checkpoint_note`), not merged, not pushed (`defuqumat/scf/checkpoint.py` `system_fingerprint`, `SCAN_PREFIX`, `CheckpointedOnSignal`, `value_names`, `scan_root`, `scan_directories`, `point_options`, `walk_point_options`, `walk_restart_reason`; `defuqumat/scf/driver.py` `_SignalStop`, `run_scf(checkpoint_automatic=, resume_over_seed=, checkpoint_note=)`, `_write_checkpoint` and `_write_pooled_checkpoint` (now `"written"`, `"failed"` or `"refused"`), the SIGTERM stop of the loop; `workflows/spiral.py` `run_spiral_scan`; `workflows/anisotropy.py` `run_relaxed_anisotropy` (the refusal of one directory for several directions removed); `response/magnetoelectric.py` `magnetoelectric_tensor`; `calculator.py` the texts of `_inner_scf_options`, `_shared_scf_options`, `get_spiral_scan`, `get_relaxed_anisotropy`, `RUN_STATE_OPTIONS`; tests `tests/unit/test_checkpoint_scans.py` (20, fast, 88 s); `test_checkpoint_auto.py`, `test_checkpoint_scope.py` and the slow `test_parallel.py` changed; the guide's performance, spirals and anisotropy pages; `OPEN.md` Part XXXII item 7)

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

**A SIGTERM writes the state, then hands the signal on.** `driver._SignalStop`, one object
per `run_scf`, held in its local `signal_stop`. It is installed before the mixing loop when a
checkpoint is active (named or automatic), on the main thread only, and not over a handler
`signal.getsignal` cannot give back (`None`) nor over `SIG_IGN`. The handler sets `fired`.
The loop reads it at the top of the next iteration (`iteration > resumed_at + 1`, so a body
has run) and takes the `max_seconds` exit; a signal in the last iteration or in the final
write is caught by a check after the write. The unconverged exit writes the state and mixer
pair (P222's writer). The writers return `"written"`, `"failed"` (an `OSError`, the run goes
on and tries again at the next cadence) or `"refused"` (checkpointing off for the run). Only
after `"written"` is anything said about a state: a line on stderr names the folder. Then,
on one process, the old handler is put back and SIGTERM raised again, so a script with the
default handler dies of signal 15 (exit 143), as the sender expects, and a host that catches
exceptions per task (pytest) does not take it for one failed task.
`checkpoint.CheckpointedOnSignal(directory, iterations)`, a `BaseException` as
`KeyboardInterrupt` is, is raised only if that handler returns and the pair was written.
Without a written pair, once the handler returns, the run returns the iteration it stopped
at, unconverged, and nothing on stderr speaks of a state.

The handler is restored on every exit of the loop, but not on an exception inside it: a
`finally` would re-indent 1400 lines of the loop, and a wrapper around `run_scf` moved every
`stacklevel=2` warning of `run_scf` onto the wrapper's line (seen in the first version: the
`RuntimeWarning` of an unconverged run pointed at `return function(*args, **kwargs)` in
`driver.py`). So the handler asks, when called, whether its `run_scf` is still on the stack
(a frame named `run_scf` whose local `signal_stop` is this object, walked from the
interrupted frame). If not, it restores the old handler and raises the signal again, so the
signal reaches the old handler. No frame is held. `install` unwraps a stale handler to the one
it stood for, and keeps the handler of a `run_scf` that is still running (a nested one).

**Under pools nothing is installed.** `jax.distributed.initialize` starts JAX's preemption
service, whose C++ handler `signal.getsignal` does not see, and a Python handler would
replace it for good. The pooled stop stays `poll_stop` (agreed by the protocol on every
pool), with rank 0's flag broadcast at the iteration boundary (`broadcast_flag`, as before),
so no pool waits in a collective. New: with a written pair every pool raises
`CheckpointedOnSignal` after the pooled write, without raising the signal again; with a failed
write, or without a checkpoint, a pooled run returns as before, which `run_relax` reads
through `stop_latched`. The scans themselves refuse pools (`Calculator` guards), so a scan
root is resolved on one process only.

**`ns_distance_from_start` of a resumed warm point is measured from the walk's seed.** When
`resume_over_seed` sets the seed aside and the resume goes ahead, the seed's `ns`, carried to
this point without the states (`continued_state(..., wavefunctions=False)`, and only when the
seed has an `ns`), becomes `named_ns_start`, the mechanism P223 added for a named
`starting_ns`. Without it the distance is taken from the resumed matrix: on the hydrogen chain
with its atom off the origin and U = 3 eV on H 1s (12 Ry, 1x1x4), warm from `q = 0.25` to
`0.31` at `conv_thr = 1e-8`, the first run reads 3.777e-3 at the second point and the rerun
1.9e-5 with the line removed, 3.793e-3 with it (the carried state moves a little, since the
first point resumed one more iteration). One thing seen there and not changed: a resumed
**cold** point reports a distance from its resumed matrix (2.6e-6 at the first point) where
its first run reported `None`, because a resume arrives as a starting `ns`; this is the
behaviour of master for any resume.

**A point seeded from an unconverged point is not resumed over a converged seed** (second
read of `531f2e11`). The walk hands each point the state of the one before whether it
converged or not (as on master), and `resume_over_seed` let the point's own file win, so a
rerun after an unconverged first submission resumed point 2 from a state seeded by point 1 at
iteration 2. With a U or several minima that can be another branch than the walk from a
converged point 1. Now every state file of a walk's point carries `note = {"seed": <the
predecessor's folder name>, "seed_converged": <bool>}` (`run_scf(checkpoint_note=...)`,
written by `_state_payload`, built by `checkpoint.walk_point_options` for the spiral scan and
the magnetoelectric chain). When the file says its seed was unconverged and the seed handed
now is converged, the point starts from the seed with a `UserWarning`, and its first write
replaces the file (`checkpoint.walk_restart_reason`; where it is asked is in the third read
below). Measured with the reviewer's script
(`m1.py`, the chain at 16 Ry, two `q`, `max_iterations = 2` twice, then to convergence): at
`531f2e11` the third submission started the two points at iterations 5 and 5 and point 2 ended
2.5e-9 Ry from the uninterrupted walk; now at 5 and 1, and 2.2e-16 Ry. A foreign file at
point 2 (another starting moment) still starts it from the walk's seed with the mismatch
warning, as before.

**The points after a restarted point start again too.** The first form of the fix closed
point 2 only. With three `q` and the first point capped at five iterations (the whole walk
takes 9, 3 and 3 at `conv_thr = 1e-8`), the first submission leaves point 1 unconverged and
points 2 and 3 converged. The rerun started point 2 afresh but resumed point 3 at iteration 4
from the state seeded by the old point 2 (3.4e-10 Ry from the uninterrupted walk on this cell,
which has one solution; on a cell with two it can be the other branch). So `run_scf` now makes
an `origin` when a run with a `checkpoint_note` starts fresh and keeps it across its resumes,
and **a resume keeps the note of the file it resumes** (the first form wrote the seed of the
current submission, so a capped rerun could turn a converged seed into an unconverged one in
the file and cost the next run a restart). The walk records the predecessor's origin as
`seed_origin`, and a point whose file's `seed_origin` is not the predecessor's origin now
starts from its seed, with a warning that says the point before was started again. After: the rerun starts the three points at 6, 1
and 1, and a third submission resumes all three with their notes unchanged. This covers a
kill between the restarted point and the next as well, since the stored origin, not the
submission, decides. A file without the keys (written before this) is started again from the
seed, which costs iterations and not the answer.

**The `magnetization` option of `run_scf`** (how a seed's moment crosses into a point,
`'auto'`, `'seed'`, `'none'`) is in the scan digest, since every walk forwards it.

**The third read (Fable, of `531f2e11..21b66ea7`).**

- *The seed's origin is taken from memory.* It was read from the predecessor's file while the
  seed came from memory. With point 2's folder read-only on the rerun (every write of the
  restarted point 2 fails), point 3 compared with the old file of point 2 and resumed the
  state that the old point 2 had seeded: the reviewer's `s1.py` started 6, 1, 4 and left
  point 3's file converged with the stale `seed_origin`. `SCFResult.checkpoint_note` now
  carries the note of the run, `origin` included (in `checkpoint._DROPPED` for the arrays;
  the file has it in its metadata), and the walk hands the next point
  `previous.checkpoint_note["origin"]`. After: 6, 1, 1, and `checkpoint.state_origin` is
  gone.
- *A foreign file goes through the fingerprint first.* The walk's rule ran in
  `walk_point_options`, before `run_scf` read the file, so a file of another run at a seeded
  point was restarted with the wrong warning ("that point was started again", when point 1
  had resumed) and under `checkpoint_mismatch='raise'` did not raise and was overwritten
  (`s4.py`). The rule is now `checkpoint.walk_restart_reason`, asked in `run_scf` after
  `resume_allowed` has accepted the file, and only when the walk hands a seed. After: the
  warning names `starting_magnetization`, and `'raise'` raises `CheckpointMismatch`, as at
  `6bc3ad31`.
- *A noted SIGTERM is handed on when the run leaves by an exception.* The exception skipped
  the stop after the loop, so the flag stayed on a handler nobody read and the signal was
  lost until a second one (`s2.py`: received nothing). `_SignalStop.guard` gives `run_scf` a
  local token with a `weakref.finalize`: when the frame is freed (at the end of a plain
  `except`, or at the next garbage collection if the frame is in a cycle) the old handler is
  put back and a noted signal raised again. After: received `[15]` at once after the
  `except`, and the handler is the caller's.
- *A resume keeps the moment it has* (the reviewer's observation 7, `s3a.log`: a converged
  first point resumed with `max_iterations=1` and then uncapped took 11 iterations at
  `conv_thr = 1e-10`, as many as its cold start). The cause: the hydrogen chain at 16 Ry and
  1e-10 converges to `|m| = 0`, and the resume went through `continued_state(...,
  magnetization='auto')`, which seeds a moment-less source with the input's
  `starting_magnetization` (the rule for another run's state, P23). The first resumed
  iteration read `m = 0.48` and `accuracy = 3.9e-4` (a single SCF of the chain: converged in
  14, then 1 capped iteration unconverged, then 11 more). `continued_state(resume=True)`, set
  by the resume branch of `run_scf`, carries the state's own magnetization however small.
  After: the capped rerun converges in its one iteration at `accuracy = 1.8e-13`, the next in
  one at 9.2e-14, and the reviewer's `s3.py` reads lengths 1, 1, 1 on every rerun (11, 3, 5
  before). This is a defect of the resume path since P222 made converged runs write their
  state: before P222 only a mid-run state below `MAGNETIZATION_TOL` could meet it. It is also
  why a resumed converged point took two iterations at 1e-10 in the second read's
  measurement; it takes one, as at 1e-8.
- *Wording.* A failed write does not let the run "go on": it stops at that iteration and
  returns unconverged once the caller's handler returns. The test asserts that no line about
  a state is printed.
- *Tests added:* the failing-write sequence, the foreign file under `'fresh'` and `'raise'`,
  a capped rerun that keeps every note and lets the next submission resume each point at its
  file's iteration plus one with no restart warning (the reviewer's mutation `mut1` showed the
  note-keeping was tested for `origin` only), the noted signal after an exception, and the
  moment-less resume; the magnetoelectric stand-in returns a note with an `origin`, and the
  test reads each run's `seed`, `seed_converged` and `seed_origin`, so `point_options` in
  place of `walk_point_options` or a wrong index fails.

Tests, `tests/unit/test_checkpoint_scans.py`, 20, none slow, 88 s together on this
workstation (killed scan 12.7 s, SIGTERM subprocess 10.0 s, order and walk 8.6 s, anisotropy
8.0 s, `ns` distance 8.0 s, automatic root 7.6 s, capped rerun 5.3 s, foreign file 5.1 s,
points after a restarted point 5.0 s, failing writes 4.4 s, unconverged seed 3.2 s, handler
2.4 s, moment-less resume 2.0 s, signal after an exception 1.2 s, `SIG_IGN` 1.1 s, failed
write 0.8 s, returning handler 0.8 s, magnetoelectric stand-in 0.3 s, the digest of
`magnetization` and the nested install under 0.1 s; the first test pays the compilation). The
spiral and anisotropy cases run on the hydrogen chain at 16 Ry and two k-points. **The bound
on the energies is 1e-8 Ry at `conv_thr = 1e-10`** (second read: at 1e-8 the bound sat at the
floor of its own threshold, 1.3e-8 and 2.3e-8 Ry on the 25 Ry chain). Measured at 1e-10 on
the test cells after the third read: 1.3e-12 and 4.9e-12 Ry on the two resumed spiral points,
5.3e-13 Ry on the resumed direction `x` (3.1e-10 before the moment fix), and 3.3e-16 Ry on the
killed spiral point and on the killed direction `z`, which continue their own paths. **A
resumed converged point takes one iteration** at 1e-10 as at 1e-8 (whole walk 11, 10, 9; the
rerun starts at 12, 11, 3 and takes 1, 1, 7; direction `x` 12 then 13). It took two at 1e-10
before the moment fix of the third read. The tests assert one, and also the absolute
iteration a resume starts at, the first run's count plus one.

- a warm scan of three `q`, the third killed by an injected exception after two iterations
  (an unconverged exit that writes): the three folders exist, the first two files are
  converged, the third at iteration 2, and every point was handed `resume_over_seed` and no
  `checkpoint_automatic`; the rerun resumes the first two at their count plus one and starts
  the third at iteration 3;
- another order of the same two `q` and the cold walk of them take two more scan folders and
  start at iteration 1; the same warm command again resumes each point at its count plus one;
- the automatic root through the keyword `auto_checkpoint=True`, the first scan functional
  and the reruns through `Calculator.get_spiral_scan`: every point handed
  `checkpoint_automatic`, `defuqumat-checkpoints/scan-spiral-<digest>/q_*` and nothing beside
  it, a rerun that resumes each point, another order a second scan folder, and a plain SCF of
  the chain at its own `q` with the switch on starts at iteration 1;
- the small form of `OPEN.md` item 7 (b): the relaxed anisotropy on the chain without its
  spiral (`require_spin_orbit=False`, `x` and `z`), killed in `z` after two iterations: two
  folders `dir_1_0_0` and `dir_0_0_1`, `x` converged and `z` at iteration 2; the rerun through
  `get_relaxed_anisotropy(checkpoint_dir=...)` resumes `x` (one or two more iterations) and
  ends `z` at the uninterrupted run's own count, both energies within the bound;
- the `ns` distance above, with the guard that the walk moved `ns` by more than 1e-6;
- the magnetoelectric tensor with `run_scf` and `_phases` replaced by stand-ins: six fields,
  six folders `B_*` under one `scan-magnetoelectric-*`, `chain=True` hands each run after the
  first the result before it as `starting_from` with `resume_over_seed`, and `chain=False`
  hands no seed and is another scan folder;
- SIGTERM: a subprocess SCF of the hydrogen atom with `checkpoint_every = 1000` and an
  unreachable `conv_thr`, sent SIGTERM from inside its first iteration (a patched
  `next_ethr`), prints the folder on stderr and dies of the signal (return code -15), and
  leaves the pair of iteration 1 (converged false, one stamp); the same command resumes at
  iteration 2. The subprocess prints `defuqumat.__file__`, checked to be the tree under test;
- the handler: with a recorder installed as the caller's handler, an SCF without a directory
  sees the recorder inside its loop, one with a directory sees another handler, the recorder is
  back after the return, and after an exception in the loop a SIGTERM reaches the recorder and
  leaves it installed;
- a recorder as the caller's handler that returns: it receives SIGTERM once, then
  `CheckpointedOnSignal` names the folder, the file is at iteration 1 and stderr names it;
- a directory whose parent is a regular file: no `CheckpointedOnSignal`, the recorder receives
  SIGTERM, and the run returns at iteration 1;
- `SIG_IGN`: the loop sees `SIG_IGN`, the signal stays ignored and the run reaches its cap of 3;
- two stand-ins named `run_scf`, one inside the other: the inner `install` keeps the outer
  one's handler and gives it back;
- `magnetization='seed'` names another scan folder, `'auto'` the default one;
- the unconverged seed above, with the notes of the file before and after (a fresh start
  makes a new `origin`);
- three `q`, the first capped at five: the rerun starts them at 6, 1, 1, point 3's
  `seed_origin` is point 2's new `origin`, and a third submission resumes all three with the
  notes unchanged. It fails at `6bc3ad31` (starts 6, 1, 4) and at `531f2e11` (6, 6, 4).

At master `69ebc394` (the file copied into a `git archive` of it) the first eight fail, each
by what the run does: the killed scan finds no `resume_over_seed` handed to the points, the
order and automatic tests find no scan folder or no `checkpoint_automatic`, the anisotropy
test meets the refusal of one `checkpoint_dir` for two directions, the `ns` test finds no scan
folder, the magnetoelectric stand-in sees one folder `me` for all six fields, the SIGTERM
child dies of the signal (return code -15, no traceback, and no line naming the folder), and
the handler test sees the recorder inside a loop with a directory. At `531f2e11` (the same
way) seven fail and seven pass: the SIGTERM subprocess (return code 1 and a traceback), the
returning handler (the recorder never receives the signal), the failed write
(`CheckpointedOnSignal` naming a folder that does not exist), `SIG_IGN` (it raised
`CheckpointedOnSignal`), the nested install (the outer handler unwrapped to the caller's), the
`magnetization` digest (one folder) and the unconverged seed (`DID NOT WARN`). At `21b66ea7` (the 20 tests of the third read) nine fail and eleven pass: the
failing-write sequence (6, 1, 4), the foreign file (no `CheckpointMismatch` under `'raise'`),
the signal after an exception (nothing received), the moment-less resume (accuracy 3.9e-4),
the magnetoelectric stand-in (no `seed_origin` from memory), and the killed scan, the order and
walk, the automatic root and the anisotropy, which now assert one iteration for a resumed
converged point and took two there. The capped-rerun test passes at `21b66ea7`, as the
reviewer's mutation run said: it guards the note-keeping, which was already right there.

The reviewer's `m3.py` and `m5.py` after the change: an unmakeable directory returns at
iteration 1 and the caller's handler receives the signal (at `531f2e11`:
`CheckpointedOnSignal` naming `afile/ck`, nothing on disk, the caller's handler not called);
under `SIG_IGN` the run reaches its cap of 4 (it raised at 1); a signal in the last iteration
and one inside the final write each print the folder, reach the caller's handler, and raise
`CheckpointedOnSignal` at iteration 1 with the file at 1; a refused write returns at iteration
1 with the signal handed to the caller, as before.

Changed tests: `test_checkpoint_auto.py`'s scan test now asserts that a scan leaves no digest
folder of a plain SCF (it writes its scan folder); `test_checkpoint_scope.py`'s refusal of one
directory for two directions becomes a test that the two directions get two folders under it
and that another order gets another scan folder, and the magnetoelectric and the one-direction
tests read the folder under the root; the slow `test_parallel.py`
`test_a_sigterm_stops_every_pool_at_the_same_iteration` catches `CheckpointedOnSignal`
(not run; under pools the signal is not raised again, so the script still prints).

Existing files run with `-m "not slow"`, one process each, all passing: `test_checkpoint_auto.py` (32 and 1 skipped, 82 s), `test_checkpoint_fingerprint.py` (17, 55 s), `test_checkpoint.py` (21, 98 s), `test_scf_restart.py` (42, 101 s, with the QE tree), `test_checkpoint_scope.py` (18, 5 s), `test_calculator.py` (55, 33 s), `test_spiral_transport.py` (13, 20 s), `test_magnetoelectric_machinery.py` (5, 2 s), `test_anisotropy_quantization_axis.py` (12, 5 s), `test_rotating_moments.py` (17, 4 s), `test_startingwfc.py` (17, 28 s), `test_sibling_refusals.py` (39, 10 s). After the `ns` fix, again: `test_spiral_transport.py` (13, 19 s), `test_checkpoint_fingerprint.py` (17, 54 s), `test_magnetoelectric_machinery.py` (5, 2 s), `test_checkpoint_scope.py` (18). After the second read (`6bc3ad31`), all again: `test_checkpoint_scans.py` (14, 68 s), `test_checkpoint_scope.py` (18, 5 s), `test_magnetoelectric_machinery.py` (5, 2 s), `test_spiral_transport.py` (13, 19 s), `test_checkpoint_auto.py` (32 and 1 skipped, 76 s), `test_checkpoint_fingerprint.py` (17, 52 s), `test_checkpoint.py` (21, 95 s), `test_scf_restart.py` (42, 98 s), `test_calculator.py` (55, 32 s), `test_anisotropy_quantization_axis.py` (12, 5 s), `test_rotating_moments.py` (17, 4 s), `test_startingwfc.py` (17, 29 s), `test_sibling_refusals.py` (39, 8 s). After the third read (`c0724793` and the stand-in fix after it), all again, one process each: `test_checkpoint_scans.py` (20, 89 s), `test_checkpoint_scope.py` (18, 5 s), `test_magnetoelectric_machinery.py` (5, 2 s), `test_spiral_transport.py` (13, 20 s; its stand-in result has no `checkpoint_note`, so the walk reads it with `getattr`), `test_continuation_machinery.py` (76, 17 s, `continued_state` changed), `test_checkpoint_auto.py` (32 and 1 skipped, 76 s), `test_checkpoint_fingerprint.py` (17, 52 s), `test_checkpoint.py` (21, 94 s), `test_scf_restart.py` (42, 97 s), `test_calculator.py` (55, 32 s), `test_anisotropy_quantization_axis.py` (12, 5 s), `test_rotating_moments.py` (17, 4 s), `test_startingwfc.py` (17, 29 s), `test_sibling_refusals.py` (39, 8 s). `tools/check_guide.py` passes.

Slow files the change touches, for the user to run: `tests/unit/test_parallel.py` (the pooled
SIGTERM now raises, and the pooled writer returns `"written"` or `"failed"`), `tests/regression/test_relaxed_anisotropy.py`,
`tests/regression/test_spin_spirals.py`, `tests/regression/test_spiral_relaxation.py`,
`tests/regression/test_magnetoelectric.py`, `tests/unit/test_spiral_transport.py`,
`tests/unit/test_checkpoint.py`, `tests/unit/test_scf_restart.py`,
`tests/unit/test_calculator.py`, `tests/regression/test_noncollinear_hubbard_resume.py`, and, for the resume that keeps its moment (`continued_state(resume=True)`), the slow tests of `tests/unit/test_continuation_machinery.py` and `tests/unit/test_relax_carries_ns.py` and every slow file that resumes a checkpoint.

Not done here: the check of `OPEN.md` item 7 (b) on `co-tetragonal-relaxed-mae.in` (a relaxed
anisotropy killed in its second direction and resubmitted, `E(z) - E(x)` against the
-0.422517 meV of the separate runs), which is two fully relativistic SCFs at `conv_thr =
1e-10` and belongs on D22 or Triton; a real Slurm time limit and the capped scope of this
workstation sending the SIGTERM (the subprocess test sends it by hand); a pooled run with a
checkpoint stopped by SIGTERM end to end (slow `test_parallel.py`). The handler covers the
mixing loop only: a `scf_solver` solve (Newton-Krylov) before the loop is ended by a SIGTERM
as before.

## Proposed `OPEN.md` Part XXXII item 7

Heading, as built and not as accepted: `[(a) done 2026-12-01, PLAN.md P222; (b) built
2026-12-01, PLAN.md P224, its check on cobalt not run]`.

Paragraph to add after "Done, (a)":

**Built, (b), 2026-12-01 (`PLAN.md` P224).** The spiral scan, the relaxed anisotropy and the
magnetoelectric tensor give each value a folder of its own,
`<root>/scan-<kind>-<digest>/<value>`, under the `checkpoint_dir` named in the call or the
automatic root, the digest holding the base system, the ordered values, the warm or cold walk
and the `magnetization` option. A scan keeps one state per value and the code deletes none.
A warm scan of three `q` on the hydrogen chain at `conv_thr = 1e-10`, killed in its third
point and resubmitted, resumed the first two (one iteration each) and the third at its own
iteration 3, within 4.9e-12 Ry of the uninterrupted walk. The small form of the check below,
the chain without its spiral killed in its second direction, resumed `x` and ended `z` at the
uninterrupted count, within 5.3e-13 Ry. A point seeded from an unconverged point starts again
from a converged one on a rerun (second read of `531f2e11`: 2.5e-9 Ry off before, 2.2e-16
after), and so does every later point seeded from a state that was replaced, its origin
taken from memory; a file of another run at a seeded point goes through the mismatch policy
of P222. A resume carries the moment of its state, also a zero one (a converged nonmagnetic
state was resumed with the input's moment on top and took 11 iterations; now one). A SIGTERM during an SCF with a checkpoint finishes the iteration, writes the state,
names the folder on stderr and ends the process by the signal, or raises
`CheckpointedOnSignal` if the process's own handler returns. **The check below on cobalt is not run**
(two fully relativistic SCFs at `conv_thr = 1e-10`, for D22 or Triton): run
`calc.get_relaxed_anisotropy(directions="xz", checkpoint_dir="ck")` on
`Calculator.from_file("tests/data/qe/co-tetragonal-relaxed-mae.in", pseudo_dir="tests/data/pseudo")`,
stop it with `scancel --signal=TERM` (or `kill -TERM`) while it is in its second direction,
run the same line again, and compare `E(z) - E(x)` with -0.422517 meV.
