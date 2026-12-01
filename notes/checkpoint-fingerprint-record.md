# Phase 3 step 3a, the run fingerprint: proposed record text

This file holds the text proposed for `PLAN.md` section 3 and for `OPEN.md` Part XXXII
item 7, for whoever merges branch `checkpoint-fingerprint`. Neither file was edited on
the branch.

## For PLAN.md section 3

**Step 3a of the memory plan: only the run that wrote a checkpoint resumes it, and a
converged run is on disk (branch `checkpoint-fingerprint`).** `plans/memory-management.md`
Phase 3, review findings 1 and 7, `OPEN.md` Part XXXII item 7 (a).

The checkpoint carries a run fingerprint, `checkpoint.run_fingerprint(calculation)`, one
16-hex digest per key. It is built from the `Calculation` the run uses. The keys are every
field of `System` except ten named in `checkpoint.RUN_EXCLUDED`, plus `npol`,
`nspin_mag`, `datasets` (the content of each dataset, every array bit for bit, so a renamed
file is the same dataset), `quantization_axis` and `fft_grid`. So the positions, cell,
species, cutoffs, k-set and weights, spin regime, starting moments and angles, Hubbard
input with its orbital and tensor constraints, field and constraint with their parameters,
`spiral_q`, `soc_scale`, functional overrides, smearing, symmetry switches, electric fields
and the 2D cutoff are in. A new `System` field is in by default, and a test asserts that
the two lists cover `dataclasses.fields(System)`. Floats are rounded to twelve decimals
before the digest. Out, because each changes only the path to the same solution:
`conv_thr`, the mixer and its settings, the iteration cap, `max_seconds`, the dials,
`startingwfc`, `diago_thr_init` and the seeds. Out from `System`: `nbnd` (a resume may
change it, the driver drops the occupations), `calculation`, `tstress`, `berry`, `relax`,
and the five D2 fields (a pair sum outside `v_of_rho`).

The resume branch of `run_scf` reads the file's metadata and compares the fingerprint
before it loads anything (`checkpoint.resume_allowed`). `run_relax` reads its own state
with `load_state` and is not touched. On a mismatch `checkpoint_mismatch` decides:
`'fresh'` warns (`UserWarning`) naming the keys and starts from the seed, with the mixer
history and the supervisor of the directory not read, and its first write replaces the
file; `'raise'` raises `checkpoint.CheckpointMismatch`, a `ValueError` whose `keys` are the
differing keys. The default is `'fresh'`, the user's choice of 2026-12-01
(`checkpoint.DEFAULT_MISMATCH`, one line). `DEFUQUMAT_CHECKPOINT_MISMATCH` sets it from
the shell and the keyword beats it; the facade forwards the keyword (`SHARED_OPTIONS`,
`SCF_ONLY_OPTIONS`). `Calculator._seeded` asks the same function, so a derived calculator
whose directory holds another run's file keeps its inherited seed under `'fresh'`, and the
warning is given once there.

A file without the fingerprint (written before this change) resumes in a directory the
caller names, as before. `run_scf(checkpoint_requires_fingerprint=True)` treats it as
another run's; that flag is for the automatic directory of step 3b. A spiral checkpoint at
another `q` stays the transported seed of P216 under either policy, since `spiral_q` is
left to `written_at_another_q` when both sides are spirals; every other key is still
compared there.

A converged run now writes its state and mixer at the end, after the loop, as the
unconverged exit did. The state is the converged output density with the potential of it.
On the hydrogen atom of `h-atom-lsda.in` at `conv_thr = 1e-8` the first run takes 5
iterations and the same command again takes 1, with the energy 7.7e-11 Ry from the first.
`SCFResult.iterations` is absolute across a resume (`iterations=completed`, unchanged), so
it reads 6 there, and `len(history)` is the 1 of this submission. That is by design and
was not changed.

The state and the mixer are written as one pair (`checkpoint.save_state_and_mixer`): both
to scratch files, then both moved into place, with one random stamp in both metadata
blocks. A resume passes the state's stamp to `load_mixer(pair=...)`, and a history of
another pair is dropped with the warning of an unreadable mixer, the run continuing from
the state. An unstamped state (an old file) takes any history, as before. The pooled
writer uses the same pair.

Tests, `tests/unit/test_checkpoint_fingerprint.py`, eleven, none marked slow, 54 s
together on this workstation (the longest 10.6 s, the spiral). The mismatch tests drive the
policy through the environment variable, and each has its control, the same input resuming
at the next iteration on the same directory. Run at master `000c86c1` in a second
worktree: the two mismatch tests (one starting moment, one atom moved by 0.05 alat) fail
with `DID NOT RAISE`, which is master resuming the other run's state; the `with_moments`
test of `OPEN.md` item 7 fails because master leaves no file after a converged parent; the
history-pair test fails with `DID NOT WARN`; five fail on imports of the new names; the
spiral test and the `conv_thr` test pass on master, as they should (P216 already made a
checkpoint at another `q` a seed, and a tighter rerun already resumed).

Existing files run with `-m "not slow"`, one process each, all passing:
`test_checkpoint.py` (21), `test_scf_restart.py` (42, with the QE tree), `test_checkpoint_scope.py`
(18), `test_continuation_machinery.py` (76), `test_rho_ddot_fit.py` (22),
`test_relax_carries_ns.py` (4), `test_robust_mixing.py` (29), `test_mixing_space.py` (20),
`test_band_precision.py` (36), `test_spiral_transport.py` (13), `test_calculator.py` (55).
One fix came out of them: `test_checkpoint_scope.py` puts an empty file as a stand-in
state, and `Calculator._has_checkpoint` now leaves a file whose metadata cannot be read to
the driver, as before, instead of raising on it.

Slow files the change touches, for the user to run: `tests/unit/test_scf_restart.py`,
`tests/unit/test_checkpoint.py`, `tests/unit/test_mixing_space.py`,
`tests/unit/test_calculator.py`, `tests/unit/test_spiral_transport.py`,
`tests/unit/test_band_precision.py`, `tests/unit/test_parallel.py` (the pooled writer),
`tests/regression/test_noncollinear_hubbard_resume.py`.

What this costs: a converged run with `checkpoint_dir` writes the wavefunctions once more
at the end, a host copy of the store on a card (review finding 1, last bullet), which is
not measured. The fingerprint costs a hash of each dataset per run, negligible on the
cells here.

## For OPEN.md Part XXXII item 7

Proposed new status line: **[(a) done on branch `checkpoint-fingerprint`, (b) open]**.

Proposed text after "What to do": (a) is done. The checkpoint carries a run fingerprint
compared on the resume branch of `run_scf` only, and the example above now does not resume
the first run's state: under `checkpoint_mismatch = 'fresh'` (the default) the child warns
naming `starting_moments`, keeps its inherited seed and starts at iteration 1, and under
`'raise'` it stops naming the key (`test_the_derived_calculator_of_open_item_7_...`). A
killed run resubmitted with the same command still resumes
(`test_the_same_command_after_a_sigkill_resumes`, a subprocess killed with `SIGKILL` after
its first write). The record is the `PLAN.md` section of step 3a. (b) is open as sized
above.
