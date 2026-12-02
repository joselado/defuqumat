# Runs that die out of memory: a global plan

Written 2026-12-01 at master `0ca3b5e5`, from reading the code and the record only. Nothing
was run and no number here is new: every figure is quoted from the file named beside it. The
second read is `plans/memory-management-review.md`, of the same day. Its corrections are taken
into the text below, and where they changed a phase the phase says so. The order of the phases
is now 1, 3, 2, 4, 5 (review, "Phase order"). Phase 1 is built on branch `bands-robust`
(`1f17def4`, `f6279019`). Phase 3 is built and merged on master with the automatic folder
off: step 3a is `PLAN.md` P222, 3b is P223, 3c is P224. What is left of it is the switch to
on, after the measurements listed in P223. Phase 2 is built as a warning on every platform
(`PLAN.md` P225); its headroom waits for the Triton slope (`notes/memory-budget/slope.py`), and
whether to refuse is the user's choice. Phase 4 has its inventory (`notes/memory-inventory.md`,
`PLAN.md` P226): 83 `get_*`, 5 sized, 78 unsized since the KPM conductivity was walked and
sized (P227, branch `walk-kpm-sigma`); walking the other stacking routes is next. The
spinor's Raman tensors, vibrational spectrum and `Gamma` phonon walk since P229 (branch
`spinor-raman-walk`, `plans/spinor-raman-walk.md`): ranks 2 and 6 of the inventory walk for a
nonmagnetic spinor too, the whole-k route stays as `memory_mode='speed'`, and a fully
relativistic PAW spinor and a spinor metal keep it. They stay unsized.

The question is how to stop a run from being killed out of memory partway through, which
loses the hours before the kill. Today's case is the example. On Triton an 83 min SCF of the
27-atom NbSe2 3x3 cell converged, and the band step after it was killed at 32 GB.

## What kills the runs

Five patterns recur in the record. They are different problems, and the two memory modes
address only part of the first one.

**On a CPU nothing ever compares a size with the memory of the machine.** The three functions
that fit a run to a device, `speed_mode_fits`, `choose_k_batch` and `choose_band_batch`, read
the free memory of the card. On a CPU the client reports nothing, so each returns "fits"
(`sizing.py:1206`, `:1310`, `:1382`). `Calculation.for_bands` returns at once on a CPU
(`scf/driver.py:5007`), and `memory_preset` fixes `wfc_store = 'device'` there
(`batching.py:514`). No file under `defuqumat/` reads a host limit, a cgroup limit or a Slurm
limit. So on a CPU a memory decision is a fixed preset, and the kernel is the only check.
Today's kill and the 118 GiB band solve of the QPI run (`PERFORMANCE.md`, "Memory mode as the
CPU default") were both CPU runs. On a card the fit exists, but a fit that fails only warns:
`resolve_band_batch_for` says "does not fit even one band at a time" and the run starts
(`scf/driver.py`), and `choose_k_batch` hands back one k-point with `fits=False` unread.

**The whole-set route is the default and the walked route is the exception.** A route that
holds every k-point at once is what a new workflow gets, and the route that walks the k axis
is added later, one site at a time, after a kill. Today's case is the clean example:
`fixed_density_states` with `keep_states=False` discards the states, but it walks only when
`resolve_wfc_store` says `stream` (`workflows/nscf.py:281`), which on a CPU is never. The
stack is $181 \times 140$ states of about 88 000 plane waves, about 35 GB by the shapes. The
same pattern is behind `dE/dq` on the NiI2 spiral (133 GiB asked on an H200,
`notes/HANDOFF-nii2-spiral.local.md`), the orientation torque (`OPEN.md`, "`orientation_torque`
does not fit an H200"), the one-centre torque computed at every iteration and never read
(19.5 GiB, `OPEN.md`), the sum-over-states consumers that uploaded a streamed store whole
(`OPEN.md` Part XXIII item 24) and the whole-k Raman tensor of a PAW spinor (`OPEN.md`, exit
137 at 6 GB). `notes/GPU-MEMORY-NEXT.md` lists 26 such items and `notes/MEMORY-AUDIT.md` about
40.

**The estimate misses whole terms, and the peak comes late.** `sizing.py` says this about
itself. On the 45-atom NiBr2 slab it reported 49.5 GB against a measured 77.6 GB. The start
of that run (`wfcinit`) held 71 of 79 GB and had no line in the model
(`notes/MEMORY-AUDIT.md` D10). The eigensolver buffer read 20 per cent low at `david = 2`. A
reverse-mode tape is not in the model at all (76 GB for the augmentation table, audit A1),
and there is no estimator for the response (D6, open). The same slab ran twelve iterations
flat and died at iteration 13, when the threshold tightened and the allocator had no hole
left. On a CPU the resident set also holds the loaded executables, which no size model
counts (a 603 MB cache entry is worth 6.3 GB resident, `OPEN.md` Part I item 2). So an
estimate before the run is useful and is not a guarantee.

**The kill costs the work before it.** All twenty tasks of the first NiI2 array converged
their SCF in 40 min to 2 h 11 min, died in the gradient, and left nothing, because the result
was written after the gradient. Today the SCF survived only because the script had named a
checkpoint directory. A single SCF became restartable in P76, after a job was cancelled at
7 h 33 min with no iteration kept. `checkpoint_dir` is still an option the user must name,
and the multi-SCF workflows of `Calculator` say in their own messages that they "are not
checkpointed" (`calculator.py:2852`, `:2931`, `:3085`).

**A long process accumulates.** XLA keeps every compiled executable for the life of the
process, and a cache of converged states grows beside it. This is what killed the test files
`test_ten_site.py` and `test_spinor_forces.py` (`.claude/rules/memory-design.md`).
`tools/run_regression.sh` bounds it for tests with one capped process per file. In a
production process the same growth exists in a long scan and is not measured
(`notes/MEMORY-AUDIT.md` C6, open).

One more fact explains why the topic returns. The memory knobs are local. There are about
twenty byte budgets in the package (`PAIR_BUDGET_BYTES`, `KSET_BLOCK_BYTES`, `AUG_MAX_BYTES`,
`RADIAL_CHUNK_BYTES`, `MEMORY_LIMIT = 26e9` in `magnetic/blochgrid.py`, and others) and about
a dozen environment dials. Each was tuned at one site on one machine. None of them knows how
much memory the process has, and none knows about the others.

## The crash modes on record, and what removes each

| crash mode | where it is recorded | removed by |
|---|---|---|
| CPU job killed by Slurm or a cgroup in a fixed-density solve that stacks states the caller discards | NbSe2 3x3, 33.5 GB at a 32 GB limit (`notes/HANDOFF-nbse2-3x3-bands.local.md`); the bismuthene pair, "batched over all 19 k-points it was killed at 12.7 GB" (`PLAN.md`) | Phase 1 |
| CPU job filling the node with per-k tables | QPI band solve, 118 GiB (`PERFORMANCE.md`, 2026-10-21) | `vkb` by the default of 2026-10-21; refused by number in Phase 2; the projector core in Phase 4 |
| A card job that dies in setup or at the first diagonalisation | "six jobs died in setup and two more at the first diagonalisation" (`PLAN.md` P74) | not shown to be removed: P74 predates `memory_mode` and the choosers, so nothing says the estimate would have called those runs "does not fit" (review finding 10) |
| `RESOURCE_EXHAUSTED` in a derivative after a converged SCF | NiI2 `dE/dq`, 133 GiB; orientation torque; bismuthene spinor gradient (`PLAN.md` P46); oxygen chain at a 20 GB cap (`PLAN.md` P96) | Phase 3 keeps the SCF; Phase 4 walks or refuses the step |
| `RESOURCE_EXHAUSTED` late in an SCF | NiBr2 at iteration 13 (`sizing.py` docstring, `OPEN.md` Part VII) | not removed; Phase 3 makes it cost a restart from the last written iteration |
| A step whose object is too large even walked (states the caller keeps) | none recorded as such; today's case with `keep_states=True` would be one | Phase 2, refused by number before the step |
| A card shared with another process | D22 beside a render, two runs lost (`PLAN.md` P141, "The card was shared") | Phase 2 partly (the free memory is read before each step); not removed |
| Test file killed by accumulation | `test_ten_site.py`, `test_spinor_forces.py` | already bounded per file by `tools/run_regression.sh` and `tests/memwatch.py`; the one-process gate is outside this plan |

## Three global designs

Design A is one memory budget. One object answers "how many bytes may this process use", for
the host and for the device, and every chooser reads it. The host figure comes from an
explicit limit, then from the job's own limit, then from the free memory of the machine.
What is compared is one step's estimate against the limit minus the resident set read at that
step, since most of what a CPU process holds (the runtime, the loaded executables, the cached
SCF state beside a band step) is in no estimate. On a CPU the budget never picks a dial: the
choosers are not called there (`scf/driver.py:2711`, `:2761`, `:2817`, `:5007` return before
them) and given room they would return the whole block, which replaces QE's loop. So on a CPU
a checker evaluates `estimate_size` at the preset's own dials (`k_batch = 1`, `band_batch = 1`,
the store the step will use) and only compares, warns or refuses (review finding 3).

Design B is that the route follows what the caller keeps. This is a rule about structure,
with no number in it. Every walk over k goes in chunks of the mode's `k_batch`, and only what
the caller keeps is stacked: energies, a sum over k, or the states when they are asked for. On
a CPU this is QE's `k_loop`, one k-point at a time. On a card it keeps the user's defaults of
2026-10-02 (`'fit'` in memory mode, the whole axis in speed mode), since a streamed walk at
`k_batch = None` is one chunk (review finding 9). The stacking route becomes the
exception that has to be justified.

Design C is a size check before each step and durable state before a heavy one. Each `get_*`
has a size function, checked against the budget before the step starts, with three outcomes:
run, run in smaller chunks, or refuse by name with the number. The ground state is on disk
before any step that follows it. A walk also reads the resident set between chunks and
raises a named error at a soft limit. On a CPU this is the only "graceful" failure there is,
since a cgroup or Slurm kill is a `SIGKILL` and cannot be caught.

| | A, one budget | B, the route follows what is kept | C, check before the step, state on disk |
|---|---|---|---|
| what it buys | the CPU gets the fit logic of a card; the twenty local budgets get one parent; a refusal names a number and a dial | removes the most frequent crash class with no estimate that has to be right | a run that would die late is refused early; a run that dies anyway costs one step |
| what it costs | it is only as good as `sizing.py`, which misses tapes and unmodelled terms | the 83 `get_*` sorted by what they keep, and the stacking routes ported one by one; on a card a walk costs time when everything fits (1.9x on an H100) | a size function per workflow, and a file written by default |
| what it would break | chunk sizes chosen from a budget change the order of the sums over k, so recorded numbers move at round-off; on a card the held audit patch #23 already moves 14 bands to 11 on `h40-chain-lsda.in` (`OPEN.md` Part XXXII item 8) | a streamed and a stacked solve agree to the solver threshold, and bit identity between them is not established | a run that fits today under a pessimistic estimate is refused, so every refusal needs an override |
| the dials | `memory_mode` stays, as how to spend the budget (`'speed'` the largest chunk that fits, `'memory'` the smallest working set); the dials stay as overrides | `wfc_store` stops deciding whether a route stacks, and keeps its meaning for the SCF store on a card | none moves |

## What we recommend

We recommend the three as layers, in the order B, then the durable state of C, then A and
the size checks of C. The question that orders them is which one still works when
`sizing.py` is wrong, and the record says it is often wrong on the whole peak. B needs no
estimate and removes the crash that has recurred most. The durable state needs none either,
and it turns any late kill into a restart. A and the size checks are only as good as the
estimate, so they come after its slope against the measured peak is known, and on a CPU they
start as a warning.

Two things are deliberately left out. A retry with smaller chunks after an allocation
failure can only exist on a card, and whether the process is clean after a
`RESOURCE_EXHAUSTED` is not known, so it is the last, optional phase. And the design of the
Python and JAX caches is not part of this plan, except where a cache grows a process until
it is killed.

## The phases

**Phase 1, a fixed-density solve stacks only what the caller keeps. Merged at `744572c0`,
record `PLAN.md` P228; the 181-point 3x3 path peaked at 12.5 GB on Triton.** Two sites keyed the route on the store, which on a CPU is always
`device`. `1f17def4` sends a caller that keeps no states (`keep_states=False`) through
`stream_eigenvalues` on every platform and in every mode, as `c_bands_nscf` does; with
`k_batch = None` the walk is one chunk, so speed mode solves as before. `f6279019` keys
`kset_blocks` on the memory mode instead of the store, so a long path builds its per-k tables a
block at a time in memory mode on a CPU too (review finding 2). The gate test of the first
patches the stacking route to fail, so it is the deterministic form of the test that finding 5
asks for, and it fails on the old code; the walked energies match the stacked ones within
1e-9 Ry. The blocked tables on the two-atom silicon path, 7 points in blocks of 3, 3 and 1,
give bands identical to the whole path (0.0 Ry). The fast tests of the effective mass, which
walk a `kcart` solve on a CPU by the new route, pass (finding 6). Not yet done: the slow files
of the five consumers, which are the user's to run, and a timing of one band path on si8
against the old route. The test on Triton is `notes/bands-buffer/whole_path_3x3.py`: the NbSe2
3x3 path of 181 points and 140 bands in one call, with `conv_thr = 1e-6` and `nbnd_buffer =
'auto'`, which must end below 16 GB, half of the limit that killed it. Its job script also
prints the Slurm memory variables and the cgroup's `memory.max` and `memory.peak`, which
settles the first item of "What could not be determined from reading".

**Phase 2, the budget, and a refusal before the step.** A new `defuqumat/memory.py` holds the
budget. `sizing.py`'s three choosers and `Calculation.for_bands` take their `available` from
it, and a fit that fails stops the run where it now warns (`resolve_band_batch_for`,
`resolve_k_batch_for` in `scf/driver.py`). `estimate_size` already has the line for a stacked
solve (`solve_block`); it is evaluated at the step's own k-set and band count. Two more
sites move from the platform to the budget. `kset_blocks` (`nscf.py:577`) builds the per-k
tables of a long path in blocks only where the store streams, and it should do so wherever
the tables pass its byte budget. `DFTSource.streams` (`workflows/topology.py:228`) lets the
Chern number and the orbital magnetization walk their meshes only on a card, for a reason of
time on a CPU, and it should walk when the mesh of states does not fit. On a CPU the budget
refuses a step whose estimate passes the limit and decides whether kept states fit, and it
does nothing else: the default chunks stay QE's loop. The acceptance test here is light and
uses a committed cell, `calculations/nbse2-fermi-surface/nbse2.in` (43 k-points, 24 bands,
9804 plane waves, a stack of 162 MB): with an injected limit of 100 MB a kept-states solve
is refused by name, with the estimate in the message, before the solve starts, and the
energies-only solve passes. The test asserts that the guard fires. The test on Triton, yours
to launch, is the estimate against `MaxRSS` on four cells (si8, si16, NbSe2 1x1, NbSe2 3x3):
the estimate must not be low by more than the 20 per cent that `sizing.py` records as its
worst case, and the measured ratio sets the CPU headroom. What must not move is every result
at explicit dials, every CPU default chunk, and every recorded choice on a card; a choice
that would flip is listed first, and patch #23's 14 to 11 bands is the known one.

*Changed by the second read (findings 3, 4 and 10).* On a CPU the check is the one of Design A,
at the preset's dials, and it starts as a warning. The local test injects the step's
available bytes rather than a limit, reads a fake cgroup file and fake Slurm variables, and
asserts that no solve ran before the refusal. The Triton test fits RSS = baseline + slope x
estimate on cells where the estimate dominates (NbSe2 1x1, 3x3 and one larger), read from the
cgroup's `memory.peak` rather than `MaxRSS`, and the CPU headroom comes from that slope, not
from a fixed 20 per cent. With pools, several processes share one Slurm limit, so the budget is
divided among them and a refusal is collective.

**Phase 3, the ground state is on disk before the next step.** The user chose automatic
resume (last section): `Calculator` always writes a checkpoint and resumes the SCF from it,
and the saved state is only a starting point. The second read found that this is unsafe
today (finding 1). The checkpoint's fingerprint is shapes and counts only, so a directory
shared by two runs resumes the other run's state wherever the shapes agree, and for a magnet
or a DFT+U run the start decides which solution is reached, so that is a wrong number and not
a slow one. So the phase goes in three steps, and the automatic directory stays off until the
first two are in.

*Step 3a, the run fingerprint and a write at convergence, with nothing on by default.* This is
`OPEN.md` Part XXXII item 7 (a), widened. The fingerprint holds what decides which
self-consistent solution is reached: positions, cell, species and datasets, cutoffs, the
k-set, `nspin` and `npol`, starting moments and angles, the Hubbard input, field and
constraint, spiral `q`, quantization axis and `soc_scale`. It errs on the side of too much,
since a key too many costs a fresh start and a key missing is a wrong number. It leaves out
what only changes the path to the same solution: `conv_thr`, the mixer, the iteration cap and
the dials. It is checked on the resume branch of `run_scf` only (`run_relax` resumes from the
previous geometry on purpose). A file written before this step lacks the keys; in a directory
the caller names it resumes as today, and in an automatic directory it never resumes. A
mismatch in a directory the caller names either raises or warns and starts from the seed; that
is the user's choice, so it is built as one switch. A converged run now writes its state and
mixer at the end, so a rerun takes one iteration; today it writes only at the cadence and on
an unconverged exit (`driver.py:11639`, `:11668`). The two files are written as a pair, so a
kill between them cannot pair a new state with an old history.

*Step 3b, the automatic directory, off until the user flips it.* The directory is named from
the fingerprint, so two different runs cannot share it. A switch turns it off, and the test
suite and `tools/export_notebooks.sh` set that switch, or every rerun of a test or a notebook
becomes a resume and its digits move. A resume that is refused for the electron count at a low
cutoff (`OPEN.md` Part XXXII item 10) starts fresh with a warning in an automatic directory.
The directory follows `RUN_STATE_OPTIONS`, never inherited by a derived calculator or by the
SCFs inside one workflow call. It lives in `./defuqumat-checkpoints/<fingerprint>/` under the directory the process runs
from, which on Triton is the job's run folder on scratch, and it keeps one state per
fingerprint with nothing deleted by the code (the user's choice, "Decisions that are yours").
The files are the wavefunctions: 1.7 GB for the 27-atom NbSe2 3x3 cell, tens of GB on a
larger one. On a card `save_state` copies the whole set to the host at every
write, so a GPU job's host memory jumps by the store; this is measured before the flip.

*Step 3c, the multi-run workflows.* `OPEN.md` Part XXXII item 7 (b): a subdirectory per
direction, `q` or field, named by value, so a scan killed at its fifth point reruns from the
fifth. A SIGTERM handler that writes the state is added here, since Slurm's time limit and this
workstation's capped scope both send SIGTERM before the kill.

Files: `scf/checkpoint.py`, the resume branch of `run_scf` in `scf/driver.py`,
`calculator.py`, `tests/conftest.py`, `tools/export_notebooks.sh`. The acceptance tests
(finding 7): a rerun with one starting moment, one atom position or one `q` changed does not
resume, and this test fails on master; the same command, after the first run is killed with
`SIGKILL` in a subprocess after its first write, resumes; after a converged run, the rerun
takes one iteration of this submission (what `SCFResult.iterations` reads after a resume is
checked first); a resumed run does not peak higher than a fresh one (`MEMORY-AUDIT.md` A18).
What must not move is any number: a restart gives the result of the uninterrupted run to the
precision the checkpoint tests already assert, and with the switch off every result is
today's.

**Phase 4, every `get_*` has a size, and the routes that stack are ranked.** A table sorts the
83 `get_*` methods by what they keep (energies, states, a sum over k, a tape). Each gets a
size line, from `sizing.py` or from a compile-only `memory_analysis()` as
`tools/gpu/force_memory.py` does for a tape. A test fails when a `get_*` has no size line
and is not on a named "unsized" list, as `SPIN_FLIP_AWARE` does for the spin-flip refusals.
Then the stacked routes are walked in order of bytes, starting from the open items of
`notes/GPU-MEMORY-NEXT.md` and the spinor Raman tensor. The acceptance number is the count
of unsized `get_*`, which the inventory sets and each landing lowers; for each walked route
it is a peak that does not grow with `nk` and an identity against the whole-k route on a
small cell. What must not move is the whole-k route, which stays selectable and stays the
reference of the identity.

**Phase 5, optional, a card only.** The streamed walk catches an allocation failure at a chunk
boundary, halves the chunk and repeats the chunk. It needs one measurement first, whether
the allocator is usable after the failure.

## Decisions that are yours

- Taken on 2026-12-01: automatic resume (last section).
- Taken on 2026-12-01: a mismatch of the fingerprint in a directory you name warns, naming the
  keys, and starts from the seed ("Warn, start fresh"); raising stays selectable.
- Taken on 2026-12-01: the automatic directory is `./defuqumat-checkpoints/<fingerprint>/` in
  the directory the process runs from, movable by an environment variable, never under
  `~/.cache` or `$HOME` by default. It keeps one state per fingerprint, the newest write
  replacing the older one, and the state written at convergence stays. The code deletes
  nothing; the folder is removed by hand. A density-only automatic checkpoint (megabytes, no
  host copy of the states on a card) is a later option, since it needs a resume from a
  density without states whose cost is not measured. Scans get their own rule in step 3c.
- Taken on 2026-12-01: a run started from a computed state (`starting_from`, a density,
  `becsum`, states or `tau`) takes no automatic folder, read or written ("No folder"). Such a
  state is reproducible only to round-off and `starting_from` is not in the fingerprint, so
  its own folder would pile up and a shared one would resume the wrong state. Derived
  calculators and warm-started scans get their resume in step 3c.
- Phase 2: whether a step over the budget on a CPU is refused or only warned about. A refusal
  needs an override (`memory_limit=None`), since the estimate can be pessimistic. The plan
  starts with a warning, until the slope of the estimate against the measured peak is known.
- Phase 2: whether a fit that fails on a card stops the run, where today it warns. The
  estimate there reads up to 1.6x low (finding 10).
- Whether the budget may choose chunk sizes on a card beyond what `'fit'` does today, which
  would flip recorded choices.

## What could not be determined from reading

- Settled on 2026-12-01 (job 21982661, batch-csl, `--mem=32G`): `SLURM_MEM_PER_NODE=32768` (MB),
  no `SLURM_MEM_PER_CPU`, and the process's own cgroup v2 leaf reads `memory.max = max`, so the
  limit is on an ancestor and a reader must walk up to the first finite `memory.max` or take the
  Slurm variable. The leaf's `memory.peak` exists and gives the task's peak. An explicit
  `DEFUQUMAT_MEMORY_LIMIT` stays the first source.
- Whether a streamed and a stacked fixed-density solve are bit-identical on a CPU. The test
  on record (`test_an_eigenvalue_only_solve_streams_and_keeps_no_states`) asserts 1e-9 Ry.
- How far `sizing.py` is from `MaxRSS` on a CPU. Its checks on record are on cards, and the
  loaded executables are outside it.
- Which of the 83 `get_*` methods stack a whole set today. The last reconciliation of
  `notes/GPU-MEMORY-NEXT.md` is of 2026-10-03, and about eighty phases landed since.
- How many iterations a resume from a converged checkpoint takes; only its time on one cell
  is on record.
- Whether a JAX process can continue after `RESOURCE_EXHAUSTED`.
- What killed the two fast-gate arms on D22 at 60 per cent on 2026-11-27
  (`docs/triton-notes.local.md`), and whether executables accumulate enough in a production
  scan to matter.
- The exact `npwx` of the NbSe2 3x3 cell and its SCF resident set; the 35 GB is from the
  shapes given in the brief, and the 16 GB threshold of Phase 1 is half the limit, chosen
  with no model behind it.

## The user's decision on resume (2026-12-01)

Asked as a pick list in the session of 2026-12-01: "after a run is killed partway, what should the rerun do
with the saved ground state?" The user chose **automatic resume**: `Calculator` always writes a checkpoint
and resumes the SCF from it, the saved state being only a starting point (583 s against 5003 s from scratch
on the NbSe2 3x3 cell). Reusing a saved result as the answer, and the opt-in status quo, were not chosen.
