# Proposed record text for step 3b (branch `checkpoint-auto`)

Written on the branch because the branch does not edit `PLAN.md` or `OPEN.md`. The two
sections below are meant to be pasted into those files when the branch is merged.

## For `PLAN.md`, a new phase P223

### P223 -- The automatic checkpoint directory, off by default (step 3b of `plans/memory-management.md`). DONE 2026-12-01 on branch `checkpoint-auto`, not merged, not pushed (`defuqumat/scf/checkpoint.py` `resolve_auto`, `auto_root`, `automatic_directory`, `DEFAULT_AUTO`, `AUTO_ENV`, `ROOT_ENV`, `AUTO_REFUSING_SEEDS`; `defuqumat/scf/continuation.py` `check_electron_count`, `ElectronCountMismatch`; `run_scf(auto_checkpoint=...)` and `driver._broadcast_directory`; `calculator.py` `_has_checkpoint`, `_seeded`, option `auto_checkpoint`; the inner SCFs of `run_relax`, `run_vc_relax`, `relax_spiral_q`; `tests/conftest.py`; `tools/export_notebooks.sh`; tests `tests/unit/test_checkpoint_auto.py` (17, fast, 48 s); the guide's performance page; `OPEN.md` Part XXXII item 10)

**Step 3b of the memory plan: the automatic directory, built and left off.**
`plans/memory-management.md` Phase 3, review finding 1, the user's choices of 2026-12-01
("Decisions that are yours").

The switch is `run_scf(auto_checkpoint=...)`, `True`/`False` or `'on'`/`'off'`. `None`, the
default, reads `DEFUQUMAT_AUTO_CHECKPOINT` and then `checkpoint.DEFAULT_AUTO`, which is
`'off'` (one line). The keyword beats the variable. The facade forwards it
(`SHARED_OPTIONS`, `SCF_ONLY_OPTIONS`). It is not in `RUN_STATE_OPTIONS`: it names no state,
and every run that takes it names its own folder.

With the switch on and no `checkpoint_dir` named, `run_scf` resolves
`auto_root() / run_tag(run_fingerprint(calculation, seeds))` before anything reads the
directory. `auto_root()` is `DEFUQUMAT_CHECKPOINT_ROOT` if set, else
`Path.cwd() / 'defuqumat-checkpoints'`, read at the start of the run and made absolute. The
digest is the 16-hex `run_tag` the state file already records, so the folder name is the
fingerprint of the file inside it. Nothing is created at resolution; the first write makes
the folder (`checkpoint._write_npz`). From there the folder is a directory like a named one,
with the cadence write and the converged write of P222, one state per folder, the newest
write replacing the older, and nothing deleted. A named `checkpoint_dir` always wins.

In an automatic folder `checkpoint_requires_fingerprint` is forced on, so a file written
before P222 never resumes there, and the mismatch policy is forced to `'fresh'` in the
driver and in `Calculator._has_checkpoint`: a file of another run there (one put by hand)
warns and starts fresh even under `DEFUQUMAT_CHECKPOINT_MISMATCH=raise`, since the folder is
the code's and there is nothing for the caller to rename (review finding 1).

**A run handed another run's computed state takes no automatic folder, read or written**
(`checkpoint.AUTO_REFUSING_SEEDS`: `starting_from`, `starting_density`, `starting_becsum`,
`starting_wavefunctions`, `starting_tau`). Two reasons. `starting_from` is not in the run
fingerprint at all (P222 left it out because the driver never resumes over it), so a run
seeded by it would write into the folder of a cold start of the same system, and the next
cold start would resume a state reached from another start: the wrong number of P222's
second read, reached through `starting_from`. And a computed density or set of states is
reproducible only to round-off, so its digest (`seed_digest`, rounded to 1e-9) would name a
new folder after every resume of the run that computed it, and the folders would pile up.
`starting_ns` and `mixing_fixed_ns` stay in the digest and do take a folder, since a seeded
occupation matrix (`seed_occupations`) is built from the input.

What this means for the facade. A derived calculator (`with_moments`, `with_positions`,
`with_spin`, ...) whose parent has run hands the inherited seed as `starting_from`, so it
takes no automatic folder. A child of a parent that never ran has no seed, is a cold start
and takes its own folder, as does a child given a `starting_ns` of its own. `Calculator._has_checkpoint` resolves the folder through the same
`checkpoint.automatic_directory`, with `inherited=True` when the inherited seed will go in,
so the facade and the driver ask the same question about the same folder. Measured in
`test_the_facade_and_the_driver_agree_and_a_derived_run_takes_no_folder`: after a parent
`get_scf` with the switch on, `_has_checkpoint(None, calc.calculation, {})` is true, false
with `inherited=True` and false with `auto_checkpoint=False`; a second calculator from the
same input resumes in one iteration; a `with_moments([[0, 0, -0.3]])` child starts at
iteration 1, leaves the folder count at one, and ends at a negative moment against the
parent's positive one.

**The inner SCFs of the three optimizers are forced off** (`run_relax`, `run_vc_relax`,
`relax_spiral_q`, `scf_options["auto_checkpoint"] = False` after `_scf_loop_options`). Each
step is at a new geometry or `q`, so each would leave a folder of wavefunctions, and the
first step has the fingerprint of a plain SCF of the input, so it would resume that folder.
Their own `checkpoint_dir` restart (`scf_state.npz`, `optimizer.npz`, `relax_step.json`) is
unchanged. With the forcing line removed, `test_a_relaxation_writes_no_automatic_folder`
fails (a folder appears after one ionic step), so the guard is real.

The other workflows that run several ground states were read, and two were checked by
building their `Calculation`s with no SCF (`test_runs_of_one_workflow_name_different_folders`,
2.2 s): two fields `+-0.01` Ry on the hydrogen atom (`with_b_field`) name two folders and the
same field twice one; two `q` on the hydrogen chain name two folders and the same `q` one.
The rest were read only. Each inner SCF
resolves its own folder from its own fingerprint, so none shares state:
`get_spiral_scan` (cold points differ by `spiral_q`; a warm start passes `starting_from` and
takes none; `frozen_spiral_landscape` passes `starting_from`), `get_relaxed_anisotropy`
(each direction has its own angles and quantization axis), `get_magnetoelectric_tensor`
(each field is a key; `chain=True` passes `starting_from` and takes none), the sublattice
turn (`starting_from`), the finite phonons (displaced runs pass a density and take none),
`get_hubbard_u` (the perturbed runs pass `starting_from`), the piezoelectric ladder (each
strain its own cell). Two can still add a folder on every rerun, because their only start is
a computed `ns`: the centre of the finite phonons on another k-set
(`starting_ns=reference.ns`, `finite_phonons._centre`) and the ground state of
`get_hubbard_u` if it is passed one. Neither is measured.

**A pooled run.** Rank 0 resolves the folder and broadcasts the path as a fixed array of
4096 `int32` (the integer type `Pools.broadcast_flag` already sends; a `uint8` array through
the transport was never run) (`driver._broadcast_directory`, first byte 0 none, 1 a path, 2 too long, which every
pool refuses with the same `ValueError`), so a pool started from another working directory
or with another environment takes rank 0's folder. The broadcast is made whenever the run is
pooled, names no directory and was not given `auto_checkpoint=False`, so with the switch off
a pooled SCF makes one more collective than before. `_refuse_under_pools` takes
`checkpointing` and does not read it, so the switch changes nothing a pooled run refuses.
The fast test is a stand-in pool
(`test_every_pool_takes_rank_zeros_folder`, 0.01 s); a pooled run as a whole is in the slow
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

**The test suite and the notebooks run with the switch off.** `tests/conftest.py` sets
`os.environ["DEFUQUMAT_AUTO_CHECKPOINT"] = "off"` at import, not with `setdefault`, and
`tools/export_notebooks.sh` exports it. A test that wants it on sets it with `monkeypatch`.
`test_the_conftest_forces_the_switch_off` starts pytest in a subprocess with the variable
`on` and a probe test reads `off` ("1 passed" asserted, so a skipped probe fails it).

Tests, `tests/unit/test_checkpoint_auto.py`, seventeen, none slow, each in its own working
directory (`monkeypatch.chdir(tmp_path)`), 48 s together on this workstation, the longest
5.4 s. Times: switch off leaves no folder 5.4 s; keyword over environment (`resolve_auto`)
0.0 s; the keyword through `run_scf` and through `get_scf` (environment on and keyword
False: no folder; off and True: a folder) 3.3 s each; converged rerun in one iteration
2.7 s; changed starting moment, another folder 3.2 s; root variable 1.6 s; named directory
wins, with the control that the same environment without it writes the folder 3.2 s; a file
of another run under `raise` starts fresh 2.6 s; two fields and two `q`, two folders 2.2 s;
old file in the automatic folder 2.4 s; electron count fallback 3.9 s; facade and derived
calculator 4.0 s; relaxation 4.0 s; pools 0.01 s; conftest subprocess 3.9 s; the probe is
skipped outside its subprocess. At master `c5452319` (the test file copied into a `git
archive` of it) all sixteen that run fail: by behaviour where they can (no folder written,
`assert 0 == 1`; the subprocess probe reads `on`; the keyword is a `TypeError`), the others
on imports of the new names.

Existing files run with `-m "not slow"`, one process each, all passing:
`test_checkpoint_fingerprint.py` (17, 56 s, rerun after the forced `'fresh'`), `test_checkpoint.py` (21, 98 s),
`test_checkpoint_scope.py` (18, 5 s), `test_scf_restart.py` (42, 100 s, with the QE tree),
`test_continuation_machinery.py` (76, 17 s), `test_spiral_transport.py` (13, 20 s),
`test_calculator.py` (55, 33 s), `test_robust_mixing.py` (29, 7 s),
`test_relax_carries_ns.py` (4, 24 s), `test_startingwfc.py` (17, 30 s),
`test_relax_carries_states.py` (4, 23 s). `tools/check_guide.py` passes.

Slow files the change touches, for the user to run: `tests/unit/test_scf_restart.py`,
`tests/unit/test_checkpoint.py`, `tests/unit/test_calculator.py`,
`tests/unit/test_spiral_transport.py`, `tests/unit/test_parallel.py` (the broadcast of the
folder and the pooled fallback), `tests/unit/test_startingwfc.py`,
`tests/regression/test_relax.py`, `tests/regression/test_vc_relax.py`,
`tests/regression/test_spiral_relaxation.py`,
`tests/regression/test_noncollinear_hubbard_resume.py`. With the switch off, the only change
these see is the `auto_checkpoint=False` keyword in the optimizers' inner calls and one
broadcast per pooled SCF.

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
- The disk: one folder per distinct run, never deleted, on a 200 G scratch. A scan of 20
  `q` on NbSe2 3x3 is about 34 GB. Whether the user wants a warning above a size.
- Other tools that rerun the same input and would become resumes with the switch on:
  `tools/compare_qe.py` and `tools/benchmark.py` time repeated `run_scf` calls on one input,
  so their second repeat would be a one-iteration resume. They need the switch off as the
  suite does. The guide snippets are executed by hand, and a second execution would print a
  resume.
- The two workflows whose only start is a computed `ns` (above), which can add a folder per
  rerun.
- Two processes with one fingerprint in one working directory (array tasks that share a
  ground state) write the same scratch file names (`scf-state.npz.partial`) in one folder.
  Not handled; a job array should give each task its own working directory or root.
- A change of `checkpoint.FORMAT_VERSION` makes `load_state` raise in an automatic folder,
  as in a named one. In an automatic folder it should probably start fresh, as the electron
  count does now.
- The user's choice: "a computed start takes no automatic folder". Its cost is that a
  derived calculator with an inherited seed and a warm-started scan get no automatic resume
  until step 3c. The alternative, a folder per start, piles up a folder per rerun.
- Step 3c, a folder per value for the scans and a SIGTERM handler, is separate.

## For `OPEN.md` Part XXXII item 10

Replace the status of the heading with
**[open 2026-11-21; the fallback done 2026-12-01, `PLAN.md` P223; the cause not investigated]**
and add after "How to know it worked":

**The fallback (2026-12-01, P223).** In the automatic checkpoint folder of step 3b a resume
whose state fails the electron count warns and starts fresh, so a killed low-cutoff run
reruns from the start instead of failing. In a directory the caller names the refusal stays,
now raised as `continuation.ElectronCountMismatch` (a `ValueError`) with the same message.
Tested on a hand-built state (the hydrogen atom's converged density scaled by 1.001), not on
the Co cell. The question of this item, which term loses the charge at a low `ecutrho`, is
still open.
