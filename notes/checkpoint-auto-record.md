# Proposed record text for step 3b (branch `checkpoint-auto`)

Written on the branch because the branch does not edit `PLAN.md` or `OPEN.md`. The two
sections below are meant to be pasted into those files when the branch is merged.

## For `PLAN.md`, a new phase P223

### P223 -- The automatic checkpoint directory, off by default (step 3b of `plans/memory-management.md`). DONE 2026-12-01 on branch `checkpoint-auto`, not merged, not pushed (`defuqumat/scf/checkpoint.py` `resolve_auto`, `auto_root`, `automatic_directory`, `loop_keys`, `UnreadableCheckpoint`, `_scratch`, `DEFAULT_AUTO`, `AUTO_ENV`, `ROOT_ENV`, `AUTO_REFUSING_SEEDS`; `defuqumat/scf/continuation.py` `check_electron_count`, `ElectronCountMismatch`; `run_scf(auto_checkpoint=...)` and `driver._broadcast_directory`; `calculator.py` `_has_checkpoint`, `_seeded`, option `auto_checkpoint`; `auto_checkpoint=False` on the inner SCFs of every workflow that runs several; `tests/conftest.py`; `tools/export_notebooks.sh` and 59 scripts under `tools/`; `.gitignore`; tests `tests/unit/test_checkpoint_auto.py` (33, fast, 81 s); the guide's performance page; `OPEN.md` Part XXXII item 10)

**Step 3b of the memory plan: the automatic directory, built and left off.**
`plans/memory-management.md` Phase 3, review finding 1, the user's choices of 2026-12-01
("Decisions that are yours"), and the user's choice of the same day that a computed start
takes no automatic folder (`dd48f8a8`).

The switch is `run_scf(auto_checkpoint=...)`, `True`/`False` or `'on'`/`'off'`. `None`, the
default, reads `DEFUQUMAT_AUTO_CHECKPOINT` and then `checkpoint.DEFAULT_AUTO`, which is
`'off'` (one line). The keyword beats the variable. The facade forwards it
(`SHARED_OPTIONS`, `SCF_ONLY_OPTIONS`). It is not in `RUN_STATE_OPTIONS`: it names no state,
and every run that takes it names its own folder.

With the switch on and no `checkpoint_dir` named, `run_scf` resolves
`auto_root() / run_tag(run_fingerprint(calculation, seeds, loop))` before anything reads the
directory. `auto_root()` is `DEFUQUMAT_CHECKPOINT_ROOT` if set, else
`Path.cwd() / 'defuqumat-checkpoints'`, read at the start of the run and made absolute. The
digest is the 16-hex `run_tag` the state file already records, so the folder name is the
fingerprint of the file inside it. Nothing is created at resolution; the first write makes
the folder (`checkpoint._write_npz`). From there the folder is a directory like a named one,
with the cadence write and the converged write of P222, one state per folder, the newest
write replacing the older, and nothing deleted. A named `checkpoint_dir` always wins.
`defuqumat-checkpoints/` is in `.gitignore`.

In an automatic folder `checkpoint_requires_fingerprint` is forced on, so a file written
before P222 never resumes there, and the mismatch policy is forced to `'fresh'` in the
driver and in `Calculator._has_checkpoint`: a file of another run there (one put by hand)
warns and starts fresh even under `DEFUQUMAT_CHECKPOINT_MISMATCH=raise`, since the folder is
the code's and there is nothing for the caller to rename (review finding 1).

**A state that cannot be read starts fresh in an automatic folder.** A truncated file (a
`BadZipFile` at the open, before this change raised bare from `checkpoint_meta` with no path
in the message) and a file of another `FORMAT_VERSION` raise
`checkpoint.UnreadableCheckpoint`, a `ValueError` whose message names the file, from
`checkpoint_meta` and `load_state`. In a named directory that is the error, as before but
naming the file. In an automatic folder the run warns ("the checkpoint in the automatic
directory ... is not resumed", with the file's path) and starts fresh, and its first write
replaces the file; `_has_checkpoint` answers no resume for both. Under pools a failure on
any rank makes every rank start fresh together. Test
`test_an_unreadable_state_starts_fresh_when_automatic`, truncated 3.2 s and format 1.7 s, each
with the named-directory control and the rerun after the replacing write resuming at
iteration 2.

**The scratch files carry the process id and a random part**
(`<name>.<pid>-<8 hex>.partial.npz`, `checkpoint._scratch`, in the state, mixer, pool rows,
optimizer and supervisor writes). Two processes of one fingerprint in one folder (array tasks
that share a ground state) wrote the same `<name>.partial.npz` before, and one could move the
other's half-written file into place. Two writes still replace one state file, the last
one winning (`test_two_writes_never_share_a_scratch_name`, 0.0 s).

**A run handed another run's computed state takes no automatic folder, read or written**
(`checkpoint.AUTO_REFUSING_SEEDS`: `starting_from`, `starting_density`, `starting_becsum`,
`starting_wavefunctions`, `starting_tau`; the user's choice of 2026-12-01). Two reasons.
`starting_from` is not in the run fingerprint at all (P222 left it out because the driver
never resumes over it), so a run seeded by it would write into the folder of a cold start of
the same system, and the next cold start would resume a state reached from another start:
the wrong number of P222's second read, reached through `starting_from`. And a computed
density or set of states is reproducible only to round-off, so its digest (`seed_digest`,
rounded to 1e-9) would name a new folder after every resume of the run that computed it, and
the folders would pile up. The cost is that a derived calculator with an inherited seed and a
warm-started scan get no automatic resume until step 3c. Tested over all five names
(`test_a_computed_start_takes_no_automatic_folder`, 0.3 s each) and through the driver for a
density and a set of states (`test_a_computed_density_or_set_of_states_writes_no_folder`,
4.7 s). With `AUTO_REFUSING_SEEDS = ("starting_from",)` patched in, 5 of these 6 fail (the
`starting_from` case passes, as it should); at `fc16a8fe` only `starting_from` was pinned by a
test.

`starting_ns` and `mixing_fixed_ns` stay in the digest and do take a folder, since a seeded
occupation matrix (`seed_occupations`) is built from the input. On AlAs with a U at 2x2x2:
no seed, half the default `ns` and 0.6 of it name three folders, half plus 1e-11 names the
half's folder, and half with `mixing_fixed_ns = 3` a fourth
(`test_a_named_starting_ns_names_its_own_folder`, 0.1 s).

**A resume measures `ns_distance_from_start` from a named `starting_ns`.** The resume branch
drops the named seed in favour of the checkpoint, so the start the distance was taken from was
the resumed matrix. On AlAs at 2x2x2 from half the default `ns` with `conv_thr = 1e-9` and the
switch on, the same call twice read 1.187 and then 2.7e-6 at `fc16a8fe` (the reviewer's
`nsdist.py`); after the fix it reads 1.187, 1.187 and 1.187 (without a folder, first run,
rerun in one iteration, energy -16.6977052046 then -16.6977052051 Ry). The seed is in the
run fingerprint, so the resumed run is the one that started from it. It holds in a named
directory and in an automatic one alike. The same distance feeds `SpiralScan.ns_distances`.
Test `test_a_resume_measures_ns_distance_from_the_named_seed`, four iterations then a resume
at iteration 5, the distance after the resume above half the first run's: 5.4 s named, 0.6 s
automatic.

What this means for the facade. A derived calculator (`with_moments`, `with_positions`,
`with_spin`, ...) whose parent has run hands the inherited seed as `starting_from`, so it
takes no automatic folder. A child of a parent that never ran has no seed, is a cold start
and takes its own folder, as does a child given a `starting_ns` of its own.
`Calculator._has_checkpoint` resolves the folder through the same
`checkpoint.automatic_directory`, with `inherited=True` when the inherited seed will go in,
so the facade and the driver ask the same question about the same folder. Measured in
`test_the_facade_and_the_driver_agree_and_a_derived_run_takes_no_folder`: after a parent
`get_scf` with the switch on, `_has_checkpoint(None, calc.calculation, {})` is true, false
with `inherited=True` and false with `auto_checkpoint=False`; a second calculator from the
same input resumes in one iteration; a `with_moments([[0, 0, -0.3]])` child starts at
iteration 1, leaves the folder count at one, and ends at a negative moment against the
parent's positive one.

**The SCFs inside one workflow call take no automatic folder until step 3c.** Each passes
`auto_checkpoint=False`, whatever the caller or the environment says: the steps of
`run_relax`, `run_vc_relax` (and its final SCF) and `relax_spiral_q`; the points of
`run_spiral_scan`, cold or warm; the one-iteration points of `frozen_spiral_landscape`; the
directions of `run_relaxed_anisotropy` (a direct `run_relaxed_direction` is one SCF and keeps
the switch); the fields of `magnetoelectric_tensor`; the rungs of the piezoelectric ladder;
the centre and the displaced runs of the finite phonons; the ground state and the perturbed
runs of the linear-response U; the angles of the sublattice turn. A grep of
`defuqumat/workflows/` and `defuqumat/response/` finds no other `run_scf` call; `cli.py`
is a top-level run and keeps the switch. A workflow's own `checkpoint_dir` handling is
unchanged. Each step of an optimizer is at a new geometry or `q`, so each would leave a
folder of wavefunctions, and the first step has the fingerprint of a plain SCF of the input,
so it would resume that folder; with the forcing line of `run_relax` removed,
`test_a_relaxation_writes_no_automatic_folder` fails. Tests: a cold scan of two points on the
hydrogen chain leaves no folder where one SCF of the chain leaves one
(`test_a_workflow_scan_leaves_no_automatic_folder`, 9.1 s); a spy in place of `run_scf`
records `auto_checkpoint=False` at the first inner SCF of `run_relax`, `run_vc_relax`,
`relax_spiral_q` and `run_spiral_scan`, each called with `auto_checkpoint=True`
(`test_the_optimizers_hand_their_scfs_the_switch_off`, 0.7 s). The other workflows are
covered by reading only. Two runs of one workflow would still name different folders by
their fingerprints: two fields `+-0.01` Ry on the hydrogen atom name two folders and the same
field twice one; two `q` on the hydrogen chain name two and the same `q` one
(`test_runs_of_one_workflow_name_different_folders`, 2.2 s).

**`rotate_moments` and `turn_sites` are in the run fingerprint when they are set**
(`checkpoint.loop_keys`, passed by the driver to the fingerprint of its writes, to
`resume_allowed` and to `automatic_directory`, and by `_has_checkpoint`). They turn the
moments inside the loop, so a run with one of them could resume the converged state of the
same run without it (P222 left both out). At their defaults nothing is added, so the
fingerprint of every other run and of every file written since P222 is unchanged. Test
`test_rotate_moments_and_turn_sites_are_in_the_fingerprint` (2.0 s): the default loop gives
the same dictionary as none, a converged file of a plain run resumes under `'raise'`, and the
same file is refused naming `rotate_moments` alone and `turn_sites` alone. The 14-case digest
test of P222 (`test_a_digest_does_not_depend_on_the_process`) passes unchanged.

**A pooled run.** Every pool reads the switch itself (`resolve_auto`), so a misspelt value
raises on every rank before any collective, where at `fc16a8fe` only rank 0 read it and the
others waited in the broadcast (`test_a_misspelt_switch_is_refused_before_any_pool_work`,
0.3 s, a stand-in rank 1 whose collectives raise). Rank 0 then resolves the folder and sends
one `broadcast_flag` saying whether it has one; only then a fixed array of 4096 `int32`
follows with the path (`driver._broadcast_directory`, first entry 1 a path, 2 too long,
which every pool refuses with the same `ValueError`), so a pool started from another working
directory or environment takes rank 0's folder. With the switch off a pooled SCF makes one
`broadcast_flag` more than before and nothing else. `_refuse_under_pools` takes
`checkpointing` and does not read it, so the switch changes nothing a pooled run refuses. The
fast test is a stand-in pool (`test_every_pool_takes_rank_zeros_folder`, 0.0 s, which also
counts one collective on the off path); a pooled run as a whole is in the slow
`test_parallel.py`, not run.

**`OPEN.md` Part XXXII item 10, the fallback.** The electron count of the continuation is
`continuation.check_electron_count` now, raising `ElectronCountMismatch`, a `ValueError`,
with the same three messages; `_check_grid` calls it, so a named directory and every
`starting_from` refuse as before. On the resume branch of an automatic folder the count is
checked right after `load_state`, before the named seeds are dropped. A miss warns
(`UserWarning`, "the checkpoint in the automatic directory ... is not resumed") and starts
fresh: no mixer history, no supervisor, the first write replacing the file. Under pools rank
0's decision is broadcast. Test: a converged state of the hydrogen atom with its density
scaled by 1.001 (a miss of 1e-3 electrons against 1e-6). In a named directory it raises
`ElectronCountMismatch`, in the automatic folder it warns, starts at iteration 1, converges
to the first run's energy within 1e-7 Ry, and the next rerun resumes in one iteration. The
cause of the lost charge at a low `ecutrho` is not investigated.

**The test suite, the notebooks and the tools run with the switch off.** `tests/conftest.py`
sets `os.environ["DEFUQUMAT_AUTO_CHECKPOINT"] = "off"` at import, not with `setdefault`, and
`tools/export_notebooks.sh` exports it. A test that wants it on sets it with `monkeypatch`.
`test_the_conftest_forces_the_switch_off` starts pytest in a subprocess with the variable
`on` and a probe test reads `off` ("1 passed" asserted, so a skipped probe fails it). The 59
Python scripts under `tools/` that run an SCF, a relaxation or a `Calculator` set it `off` at
the top, before any run: `compare_qe.py`, `benchmark.py`, `compare_pwx.py`,
`compare_orientation.py`, `gauge_*.py`, `incompat_i7_probe.py`, and every such script under
`cluster/`, `gpu/` (with `replay/`), `parallel/`, `realtime/`, `robust_mixing/`, `stm/`,
`vacuum_sweep/` and `logo/` (`check_guide.py` reads text only). The shell wrappers there run
these scripts or pytest, so they inherit it.

Tests, `tests/unit/test_checkpoint_auto.py`, 33 (32 run, the probe skipped outside its
subprocess), none slow, each in its own working directory (`monkeypatch.chdir(tmp_path)`),
81 s together on this workstation, the longest 9.1 s (the scan). Times not given above: switch
off leaves no folder 5.4 s; keyword over environment 0.0 s; the keyword through `run_scf`
and through `get_scf` 3.4 and 4.0 s; converged rerun in one iteration 2.8 s; changed starting
moment, another folder 3.6 s; root variable 1.8 s; named directory wins, with its control
3.4 s; a file of another run under `raise` 2.8 s; old file in the automatic folder 2.9 s;
electron count fallback 4.2 s; facade and derived calculator 4.5 s; relaxation 4.3 s;
conftest subprocess 4.0 s.

Against older commits, the test file copied into a `git archive` of each. At master
`c5452319` all sixteen tests of the first version fail, by behaviour where they can (no folder
written; the subprocess probe reads `on`; the keyword is a `TypeError`), the others on
imports. At `fc16a8fe` ten of the 32 fail: the pool stand-in and the misspelt switch (no
`broadcast_flag`, a collective entered on rank 1), the `ns` distance named and automatic, the
scan (a folder written), the spy (`run_spiral_scan` passed `None`), the truncated and the
format cases, the scratch name and the fingerprint keys (imports); the 22 that pass there are
the behaviour of `fc16a8fe` that this change keeps.

Existing files run with `-m "not slow"`, one process each, all passing after the change:
`test_checkpoint_fingerprint.py` (17, 54 s), `test_checkpoint.py` (21, 95 s),
`test_checkpoint_scope.py` (18, 5 s), `test_scf_restart.py` (42, 99 s, with the QE tree),
`test_continuation_machinery.py` (76, 17 s), `test_spiral_transport.py` (13, 19 s),
`test_calculator.py` (55, 32 s), `test_robust_mixing.py` (29, 7 s), `test_startingwfc.py` (17, 29 s), `test_relax_carries_ns.py` (4, 24 s),
`test_relax_carries_states.py` (4, 22 s), `test_finite_phonons.py` (16, 43 s),
`test_hubbard_u.py` (18 and 1 skipped, 21 s), `test_sublattice_relaxation.py` (7, 2 s),
`test_piezo_machinery.py` (28, 38 s), `test_magnetoelectric_machinery.py` (5, 2 s),
`test_anisotropy_quantization_axis.py` (12, 5 s), `test_rotating_moments.py` (17, 4 s).
`tools/check_guide.py` passes.

Slow files the change touches, for the user to run: `tests/unit/test_scf_restart.py`,
`tests/unit/test_checkpoint.py`, `tests/unit/test_calculator.py`,
`tests/unit/test_spiral_transport.py`, `tests/unit/test_parallel.py` (the broadcast of the
folder, the pooled fallbacks), `tests/unit/test_startingwfc.py`,
`tests/unit/test_finite_phonons.py`, `tests/unit/test_hubbard_u.py`,
`tests/unit/test_sublattice_relaxation.py`, `tests/regression/test_relax.py`,
`tests/regression/test_vc_relax.py`, `tests/regression/test_spiral_relaxation.py`,
`tests/regression/test_relaxed_anisotropy.py`, `tests/regression/test_anisotropy.py`,
`tests/regression/test_noncollinear_hubbard_resume.py`, and the slow files of the
magnetoelectric tensor and the piezoelectric ladder. With the switch off, what these see is
the `auto_checkpoint=False` keyword in the inner calls, one `broadcast_flag` per pooled SCF,
the new scratch names, the path in the message of an unreadable file, and the `ns` distance
after a resume with a named `starting_ns`.

**What remains before the default can be `'on'`** (the user's flip, a one-line edit of
`checkpoint.DEFAULT_AUTO`):

- The slow files above, at the branch with the switch off, and once more with
  `DEFUQUMAT_AUTO_CHECKPOINT=on` exported and the `conftest.py` line removed in a scratch
  copy, to see which tests a resume would change.
- On a card: the host memory of a write. `save_state` does `np.asarray` on the whole
  wavefunction set, so a GPU job's resident set jumps by the store at every cadence write and
  at convergence. To be measured with `memory.peak` on D22 or Triton, on a cell whose store
  is a large part of `--mem` (the NiBr2 slab or NbSe2 3x3), with and without the switch.
- The time of a write on a large cell (1.7 GB for NbSe2 3x3) against the time of an
  iteration, to set `checkpoint_every` for the automatic case; the default of 10 has never
  been timed on a large cell.
- The disk: one folder per distinct top-level run, never deleted, on a 200 G scratch.
  Whether the user wants a warning above a size.
- The guide snippets are executed by hand, and a second execution with the switch on would
  print a resume.
- A pooled run end to end (`test_parallel.py`, slow): the flag, the path and the fallbacks
  are tested on stand-in pools only.
- Step 3c: a folder per value for the scans and the other workflows, and a SIGTERM handler.

## For `OPEN.md` Part XXXII item 10

Replace the status of the heading with
**[open 2026-11-21; the fallback done 2026-12-01, `PLAN.md` P223; the cause not investigated]**
and add after "How to know it worked":

**The fallback (2026-12-01, P223).** In the automatic checkpoint folder of step 3b a resume
whose state fails the electron count warns and starts fresh, so a killed low-cutoff run
reruns from the start instead of failing. The same holds there for a state that cannot be
read (a truncated file, another format). In a directory the caller names the refusal stays,
now raised as `continuation.ElectronCountMismatch` (a `ValueError`) with the same message.
Tested on a hand-built state (the hydrogen atom's converged density scaled by 1.001), not on
the Co cell. The question of this item, which term loses the charge at a low `ecutrho`, is
still open.
