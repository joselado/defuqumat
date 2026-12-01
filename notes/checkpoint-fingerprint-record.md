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
file is the same dataset), `quantization_axis`, `fft_grid` and, since `d5a6ffc4`, `seeds`
(the start the caller named, see the second read below). So the positions, cell,
species, cutoffs, k-set and weights, spin regime, starting moments and angles, Hubbard
input with its orbital and tensor constraints, field and constraint with their parameters,
`spiral_q`, `soc_scale`, functional overrides, smearing, symmetry switches, electric fields
and the 2D cutoff are in. A new `System` field is in by default, and a test asserts that
the two lists cover `dataclasses.fields(System)`. Floats are rounded to twelve decimals
before the digest. Out, because each changes only the path to the same solution:
`conv_thr`, the mixer and its settings, the iteration cap, `max_seconds`, the dials,
`startingwfc` and `diago_thr_init`. The seeds were out at `ea0feef1`, which was wrong
(second read below). Out from `System`: `nbnd` (a resume may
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

Tests, `tests/unit/test_checkpoint_fingerprint.py`, seventeen since `d5a6ffc4` (twelve before), none marked slow, 58 s
together on this workstation (the longest 8.7 to 10.6 s, the spiral). The mismatch tests drive the
policy through the environment variable, and each has its control, the same input resuming
at the next iteration on the same directory. Run at master `000c86c1` in a second
worktree: the two mismatch tests (one starting moment, one atom moved by 0.05 alat) fail
with `DID NOT RAISE`, which is master resuming the other run's state; the `with_moments`
test of `OPEN.md` item 7 fails because master leaves no file after a converged parent; the
history-pair test fails with `DID NOT WARN`; five fail on imports of the new names, the
`SIGKILL` test among them, which is not a behaviour failure since master already resumes
after a kill; the spiral test and the `conv_thr` test pass on master, as they should (P216
already made a checkpoint at another `q` a seed, and a tighter rerun already resumed). The
digest test was added after the master run and fails there on its import too.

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

The digests were checked across processes: two runs of one script with
`PYTHONHASHSEED=random` gave the same 22.7 kB of digests on fourteen cases (`alas-ldau.in`,
`fe-fsm.in`, `co-helix4-nosoc.in` with its `STARTING_MOMENTS` card, `al2-metal-paw.in`,
`alas-epsilon-us-soc.in`, `h4-cycloid-90.in`, `bn-ldau-noncol.in`, FeO free, with a
doublet target of `with_orbital_constraint`, with a `TENSOR_MOMENTS` row, with the target
turned from 25 to 30 degrees, and FeO under its full group and under `with_kept_operations`
of the identity). U from 3.0 to 3.1 eV moves `hubbard` only, the doublet angle and the
tensor row move `hubbard` only, and the kept group moves `kept_operations` and `kpoints`.
A value whose `repr` is an address is refused by `_canonical` with a `TypeError`, and a set
is sorted, so neither can give each process its own digest.

The converged write records `converged = True` and the `conv_thr` the run met; a mid-run
write keeps `False` and `None`. Nothing on the resume path reads either.

Two workflows that share a directory on purpose change. `get_magnetoelectric_tensor` with
`scf_options={'checkpoint_dir': ...}` used to chain its six runs through the file. The field
is in the fingerprint, so each run now finds another field's file: under `'fresh'` it warns
and starts from its own start (what `chain=False` asks for), under `'raise'` the second run
stops. The docstring and the warning of `Calculator._inner_scf_options` say so. A
spiral scan with one `checkpoint_dir` still carries each `q` from the one before (P216), and
with the converged write the carried state is the converged one of the previous `q`, where
it used to be the last cadence write.

**The second read of `ea0feef1` (Fable) measured two wrong numbers, fixed at `d5a6ffc4`.**

- *A converged robust run left its line search behind.* The converged write saved the
  supervisor with the `hamiltonian_in` that the last iteration diagonalised, beside that
  iteration's output density. On `benchmarks/si-1k.in` with the bottom rung forced
  (`RUNGS = ("hamiltonian",)`, `Supervisor.stalled` true), a run at `conv_thr = 1e-5` and
  then the same at `1e-8` on its directory: the rerun diagonalised the same Hamiltonian
  again, read accuracy 6.0e-10 (eigensolver noise), stopped after one iteration and was
  2.508e-7 Ry from the reference (`-15.254448713014`, plain Anderson at 1e-11). A fresh run
  at 1e-8 is 1.455e-9 off. A converged exit now writes no supervisor and removes the last
  one, so a resume starts its line search from the output density. After the fix, the same
  pair takes 4 iterations and ends 2.531e-10 Ry from the reference; at `5e-7` the rerun is
  2.770e-8 off where it was 2.508e-7 (the reviewer's `robust_rerun2.py`, rerun on the
  branch). Test `test_a_converged_robust_run_leaves_no_line_search_behind`, 3.9 s.
- *A named seed was resumed over.* The seeds were out of the fingerprint, and the resume
  branch drops a named seed with a `RuntimeWarning`. With the converged write every run
  leaves a file. On `h-atom-lsda.in` a converged run at `m = +1` with a directory, then the
  same system and directory seeded with the density of the `m = -1` solution: it resumed
  at iteration 6 and returned `m = +1`, where without the directory it returns `-1`. The
  fingerprint has a `seeds` key now (`checkpoint.seed_digest`): the named
  `starting_density`, `starting_becsum`, `starting_ns`, `starting_wavefunctions`,
  `starting_tau` and `mixing_fixed_ns`, rounded to 1e-9 and hashed in blocks of 4M numbers,
  taken before the resume branch drops them. After the fix the same case warns naming
  `seeds`, starts at iteration 1 and returns `m = -1` (the reviewer's `ab.py`, part 0). The
  same seeded line run twice still resumes, in one iteration. The seed a derived calculator
  inherits goes in as `starting_from`, which the driver never resumes over, so it is not in
  the key. Test `test_a_seed_towards_the_other_solution_does_not_resume`, 5.2 s.

Smaller points of the same read:

- The supervisor file is written after the two moves of the pair, so it now carries the
  pair stamp, and `_restore_supervisor` drops a supervisor of another stamp with a warning
  (`test_a_supervisor_of_another_pair_is_not_poured_back`, the guard alone).
- Pool rows files are named by the iteration only. Each now carries `run_tag`, a digest of
  the run fingerprint, which the state file records too, and `_gather_pool_rows` reads only
  rows with that tag. A state file without a tag takes any rows of its iteration, as before
  (`test_pool_rows_of_another_run_are_not_read`, on a stand-in store, 0.01 s).
- `Calculator._seeded` looks at an explicit `starting_from` before the directory, since the
  driver never reads the directory then; it used to warn or raise about a file the run
  would not read (`test_an_explicit_starting_from_does_not_ask_about_the_directory`).
  `_has_checkpoint` takes the policy, `checkpoint_requires_fingerprint` and the named seeds
  from the same options the driver gets, and asks quietly when a seed is named, since the
  driver then reads the directory and says what it decides. `checkpoint_requires_fingerprint`
  is a facade option now (`SHARED_OPTIONS`, `SCF_ONLY_OPTIONS`).
- `RUN_EXCLUDED` is a `MappingProxyType`. The k-set key has `KPoints.reduced`, since a
  wedge is read off that flag. The coverage test says in its docstring what it can catch
  (a stale name in `RUN_EXCLUDED`, a dropped key) and what it cannot, and the spiral test
  checks that at another `q` a changed starting moment still stops the resume, naming
  `starting_magnetization` alone.
- `docs/guide/performance.md` said a checkpoint stores only shapes and that nothing is
  checked. It now says what is checked, the warn-and-start default and
  `checkpoint_mismatch='raise'`.

At `ea0feef1` six of the seventeen tests fail: the seed and robust tests by behaviour
(`DID NOT WARN`, the supervisor file present), the supervisor guard (`DID NOT WARN`), the
pool rows (`save_pool_rows` has no `run`), the explicit `starting_from` (it raised), and the
coverage test (no `seeds` key).

One existing test changed with the seeds key: `test_scf_restart.py`'s
`test_a_checkpoint_beats_a_seed_passed_on_the_same_line` wrote its checkpoint with no seed
and resubmitted with one, which is another line now. Its first submission carries the same
seed, as its docstring says a cluster line does, and it passes. The other files run with
`-m "not slow"` after `d5a6ffc4` pass: `test_checkpoint.py` (21), `test_scf_restart.py`
(42), `test_checkpoint_scope.py` (18), `test_continuation_machinery.py` (76),
`test_rho_ddot_fit.py` (22), `test_relax_carries_ns.py` (4), `test_robust_mixing.py` (29),
`test_mixing_space.py` (20), `test_band_precision.py` (36), `test_spiral_transport.py`
(13), `test_calculator.py` (55). The digests stayed equal across two processes with
`PYTHONHASHSEED=random` on the fourteen cases after the change.

Not exercised here: the pooled writer as a whole, whose tests are all slow
(`test_parallel.py`).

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
