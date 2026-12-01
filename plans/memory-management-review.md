# Second read of the memory plan

A second read of `plans/memory-management.md`, done on 2026-12-01 at master `0ca3b5e5`. I read
the code and the records only. I ran nothing: no test, no SCF, no estimate. Every number below
is either quoted from a named file, read off a named line, or is arithmetic on shapes, and each
entry says which. The user's decision on resume (automatic resume, the saved state only a
starting point) is taken as fixed. Where I say Phase 3 needs something first, that is what the
decision needs to be safe, not a reason to revisit it.

## The claims with a file and line, checked

- `sizing.py:1206`, `:1310`, `:1382` return "fits" when the backend reports no statistics.
  **True as code**: each is `if not stats:` and the return is on the next line
  (`:1207`, `:1311`, `:1383`). **Misleading as a statement about a CPU**: no caller reaches
  them there. `_resolve_memory_mode_for` returns at `scf/driver.py:2711`
  (`mode != "speed" or batching._backend() == "cpu"`), `resolve_band_batch_for` at `:2761`,
  `resolve_k_batch_for` at `:2817`, and `for_bands` at `:5007`. So on a CPU there is no fit
  that answers "fits"; there is no fit at all. See finding 3.
- `Calculation.for_bands` returns at once on a CPU (`scf/driver.py:5007`). **True.**
- `memory_preset` sets `wfc_store = 'device'` on a CPU (`batching.py:514`). **True**
  (`:511` to `:514`).
- No file under `defuqumat/` reads a host, cgroup or Slurm limit. **True**: a grep for
  `SLURM_MEM`, `cgroup`, `memory.max`, `sysconf`, `psutil`, `meminfo`, `getrusage`,
  `ru_maxrss`, `VmRSS` finds only a docstring mention of `/proc/self/maps` in
  `workflows/polarization.py:18`.
- The multi-SCF workflows "are not checkpointed" (`calculator.py:2852`, `:2931`, `:3085`).
  **True**, and there are two more sites of the same sentence: the derived calculator
  (`:3498`) and the default of `_shared_scf_options` (`:3526`).
- `choose_k_batch` hands back one k-point with `fits=False` unread. **True**:
  `resolve_k_batch_for` returns only `.k_batch` (`scf/driver.py:2821` to `:2825`).
- `resolve_band_batch_for` warns and the run starts when not even one band fits. **True**
  (`scf/driver.py:2774` to `:2786`).
- The fixed-density solve streams only where the store resolves to `stream`
  (`workflows/nscf.py:281`), which on a CPU is never. **True by default only.** The argument
  `wfc_store="stream"` and the variable `DEFUQUMAT_WFC_STORE=stream` both reach it on a CPU,
  and `tests/unit/test_streaming.py:258` already runs that route on a CPU and compares it with
  the stacked one to 1e-9. That test is better evidence that the route runs on a CPU than the
  pooled branch at `:254`.
- `kset_blocks` builds the per-k tables in blocks only where the store streams
  (`nscf.py:577`). **True.**
- `DFTSource.streams` walks only on a card (`workflows/topology.py:228`). **True.**
- `estimate_size` has a line for a stacked solve (`solve_block`). **True, with a caveat**:
  `sizing.py:1083` sets it to `nk nbnd ndim zc` for one channel, and its comment
  (`sizing.py:330` to `:342`) describes the SCF's own slice of `psi0`, measured on an H100.
  It was not written for a fixed-density solve, and the estimate does not count the cached
  SCF state that sits beside a band step.
- The NbSe2 3x3 stack is about 35 GB. **Right by arithmetic**: the input
  (`nbse2_3x3_ideal.in` in the project folder) has `celldm(1) = 19.513`,
  `celldm(3) = 1.7432`, so the cell is 11,217 bohr^3 and `npw` at 60 Ry is about 88,000;
  181 x 140 x 88,000 x 16 B is 35.7 GB. The run is spinless.
- The resume took 583 s and 469 s against 5003 s. **True** as quoted from
  `notes/HANDOFF-nbse2-3x3-bands.local.md`.

## Findings, ranked

### 1. Automatic resume needs a run fingerprint first, and today it would resume the wrong run in silence

*Section: Phase 3, and the user's decision at the end. Read in code.*

The checkpoint's fingerprint is shapes and counts only: density and wavefunction shapes,
`nspin`, `nspin_mag`, `nbecsum`, atom types (`scf/checkpoint.py:200` to `:227`). It has no
positions, cell, moments, field, constraint or `soc_scale`. `calculator.py:263` to `:283`
says this outright, and that a directory shared by two runs "resumed the other run's state in
silence" wherever the shapes agreed: a `with_moments` child came back with the texture it was
told to leave, the second anisotropy direction with the first one's moment. Today this is held
off only because the caller names a directory per run (`calculator.py:964` to `:970`, "A
directory per run is the caller's to keep"). An automatic directory takes that discipline away.

"Only a starting point" does not make this harmless. A resume restores the loop's iteration
count, `ethr`, the accuracy and the Anderson history (`driver.py:9177` to `:9182`,
`:9429`), it drops any seed the caller passed (`:9404` to `:9425`), and it refuses a
`magnetization` argument (`:9457` to `:9473`). For a magnet or a DFT+U run the start decides
which self-consistent solution is reached, so a resume of a neighbour's state is a wrong
number, not a slow one. The same holds in `Calculator._seeded` (`calculator.py:1011` to
`:1025`): a checkpoint on disk withholds the inherited seed of `with_spin` and `with_moments`.

The fix is already sized in `OPEN.md` Part XXXII item 7: (a) a run fingerprint with
positions, cell, starting moments and angles, field and constraint, spiral `q`, quantization
axis and `soc_scale`, about 50 lines and six fast tests; (b) a subdirectory per direction,
`q` or field, named by value. **Correction**: make item 7 (a) and (b) the first step of
Phase 3. The automatic directory should be named from that fingerprint plus the input's
cutoffs, k-set and datasets, so two different runs cannot share it, and a fingerprint
mismatch in an automatic directory should start fresh with a warning rather than raise.

Four more things Phase 3 needs that the plan does not list, each read in code:

- **A converged run writes nothing.** The cadence write is at `iteration % checkpoint_every
  == 0` (`driver.py:11639`, default 10 at `:9034`), and the write at the end is only for an
  unconverged exit (`:11668`: "A converged run does not need one -- the caller has the
  result"). So an SCF that converges at iteration 8 leaves no state, and one that converges
  at 22 leaves iteration 20. "The ground state is on disk before the next step" needs a write
  at convergence. The 583 s on record is a resume from a mid-run state, not from the
  converged one.
- **A low-cutoff resume is refused today** (`OPEN.md` Part XXXII item 10): on tetragonal Co
  at 12/96 Ry the mid-run density misses the electron count and the resume stops on the
  `z_valence` check. With resume automatic, a killed test-sized run would fail on rerun
  instead of starting over. Either fix item 10 first or fall back to a fresh start there.
- **Every rerun becomes a resume.** The tests, the notebooks and the guide snippets call
  `get_scf` many times on the same cells with different `conv_thr` and options, and the
  fingerprint ignores `conv_thr` by design (`checkpoint.py:203` to `:207`). With a default
  directory, one test would resume another's state, an executed snippet would print
  "resuming from" on its second execution, and a re-executed notebook would differ from its
  committed output in the last digits. The default needs an off switch that the test suite
  and `tools/export_notebooks.sh` set, or a per-process directory.
- **The write is the wavefunctions, by default.** `save_state` does `np.asarray` on every
  array (`checkpoint.py:347` to `:364`); on a card that is a host copy of the whole set, so a
  GPU job's host RSS jumps by the store at every cadence, under its Slurm `--mem`. The file is
  "tens of gigabytes on a large cell" (`driver.py:9168`), and Triton scratch is 200 G. Where
  the default directory lives (never `$HOME` on Triton, `CLAUDE.local.md`) is undecided in the
  plan. Whether `np.asarray` of a CPU array copies I did not check; it should be measured
  before the write is on by default.

The atomic write is fine: `save_state` writes to `.partial` and renames
(`checkpoint.py:383` to `:388`). The state and the mixer are two files, so a kill between
them pairs a new state with the previous history; a resume still converges, but the pair
should be checked or written together.

### 2. Phase 1 alone may not get the NbSe2 path under 16 GB, and a zero-code version exists today

*Section: Phase 1. Read in code, then arithmetic on shapes.*

On a CPU `kset_blocks` returns `None` (`nscf.py:577`), so `at_kpoints` builds the per-k
tables of all 181 points even when the solve streams. By shapes: the projector core is
`(nk, npwx, 36)` real (`pseudo/projectors.py:289` to `:301`; 36 = 18 Nb + 18 Se channels,
which matches the 36 recorded for the monolayer in `PERFORMANCE.md`, "Memory mode as the CPU
default"), so 88,000 x 36 x 8 B = 25 MB a point, plus `k + G` at 2 MB and the indices. That
is roughly 5 GB for 181 points. Scaling the module's own "1.65 MB per point on the NbSe2
monolayer" (`nscf.py:561`) by the `npwx` ratio, about 9, gives 2.7 GB. The hand-chunked run
held 13 GB with a stack of 20 x 120 x 88,000 x 16 B = 3.4 GB, so the rest of that process was
about 9 GB. A streamed solve on the whole path is then roughly 9 GB, plus 3 to 5 GB of tables,
plus one k-point's Davidson block (about 1.2 GB by shapes), so 13 to 16 GB. The 16 GB target
is marginal.

**Correction**: put the `nscf.py:577` gate in Phase 1 too, keyed the same way (block the
tables wherever the caller does not keep the states and the tables pass
`KSET_BLOCK_BYTES`). Note that `kset_blocks` has run on cards and never on a CPU, so Phase 1
needs one CPU test of the blocked route.

**A first step with no code.** `resolve_wfc_store` reads `DEFUQUMAT_WFC_STORE` at every call
(`batching.py:1125` to `:1134`, `_envcompat.py:20` to `:24`, no cache). So in the NbSe2
driver, setting `os.environ["DEFUQUMAT_WFC_STORE"] = "stream"` just before `get_bands` and
removing it after takes both the streamed solve (`nscf.py:281`) and the blocked tables
(`nscf.py:577`) on a CPU, today. It must not be set for the SCF: there
`resolve_scf_wfc_store` treats the variable as "said" (`batching.py:1172` to `:1176`) and
would stream the SCF store too. I have not run this; the blocked route on a CPU is the
untested part.

### 3. Design A does not work on a CPU as written

*Sections: "Three global designs", Design A, and Phase 2. Read in code.*

The plan says "the existing choosers already take an `available` argument, so on a CPU they
would start to work". Three things are wrong with that:

- The choosers are never called on a CPU; the four gates in the first section return before
  them.
- `speed_mode_fits` has no `available` argument (`sizing.py:1191`); only `choose_k_batch` and
  `choose_band_batch` do.
- When given room, the choosers return the whole block or the whole mesh
  (`sizing.py:1328` to `:1330`, `:1392` to `:1395`). On a CPU that would replace QE's loop
  (`k_batch = 1`, `band_batch = 1`) by a batch, which the plan itself says Phase 2 must not
  do, and which moves results at round-off.

**Correction**: on a CPU, do not route through the choosers. Add a checker that evaluates
`estimate_size` at the preset's own dials (`k_batch = 1`, `band_batch = 1`, the store the step
will use) and only compares, refuses or warns. Say in Design A that the budget on a CPU never
picks a dial.

The budget's meaning also needs fixing. Design A takes "the free memory of the machine, minus
what the process already holds". On a CPU, what the process holds is mostly not in any
estimate: the Python and JAX runtime, the loaded executables, the compile's transient, and the
cached SCF state the `Calculator` keeps beside a later step (`notes/MEMORY-AUDIT.md` B2, open).
So the comparison has to be "this step's estimate against the limit minus the current RSS",
read at the step, and the plan should say which.

### 4. Phase 2's tests: the local one passes for the wrong reason, the Triton one fails by construction

*Section: Phase 2. Read in records, arithmetic.*

- **Local test.** With an injected limit of 100 MB, the energies-only solve on the NbSe2 1x1
  cell can pass only if the check ignores what is resident: the process's RSS is over 100 MB
  before the step, and the SCF store on that cell is itself about 162 MB. An injected limit
  also skips the new code that reads the cgroup and the Slurm variables, which is where the
  bugs will be. **Correction**: inject the step's available bytes, not a limit; add one test
  that feeds a fake cgroup file and fake `SLURM_MEM_PER_NODE` / `SLURM_MEM_PER_CPU` and checks
  what is read; and assert that no solve ran before the refusal (a counter or a mock on the
  eigensolver), since "before the solve starts" is the claim. The refusal arm needs no SCF at
  all: the estimate is arithmetic, so the test can stay in the fast gate. The 43 k-points I
  could not confirm from `calculations/nbse2-fermi-surface/nbse2.in`, which has a 12x12x1
  mesh; it should be read off the run.
- **Triton test.** "The estimate must not be low by more than 20 per cent" quotes the wrong
  number. The 20 per cent in `sizing.py:1163` is the eigensolver buffer on one shape. The
  whole peak on record is 1.57 to 1.61 times the estimate on a GTX 1060 (`sizing.py:1156` to
  `:1160`, the reason `SPEED_HEADROOM = 0.6`), 49.5 against 77.6 GB on the NiBr2 slab
  (`sizing.py:124`), and a solver temporary 41 per cent above its line (`OPEN.md` Part VII
  item 1). On a CPU, `MaxRSS` also holds the runtime and the executables, which on si8 and
  si16 are larger than the whole estimate, so the test fails there whatever the model does.
  `sacct`'s `MaxRSS` is also sampled and can miss a short peak. **Correction**: fit
  `RSS = baseline + slope x estimate` on cells where the estimate dominates (NbSe2 1x1, 3x3 and
  one larger), read the cgroup's `memory.peak` rather than `MaxRSS`, and set the CPU headroom
  from the measured slope, not from a fixed 20 per cent.

### 5. Phase 1's local acceptance test cannot see what it measures

*Section: Phase 1. Arithmetic on shapes.*

Eight-atom silicon at 20 Ry has `npw` about 1,600 (1,080 bohr^3). At 20 to 24 bands the stack
is about 0.6 MB a point, so going from 16 to 64 path points adds about 30 MB. Run-to-run RSS
on record moves by 50 to 150 MB on one file (`OPEN.md` near line 6378, `test_ldau.py` at 3,411
against 3,317 and 3,265 MB), and the per-k tables still grow with the points on a CPU. So a
passing slope would look the same as a failing one. **Correction**: make the signal large
(several hundred bands, or 16 against 400 points, so the stack is hundreds of MB), and run a
control arm with `wfc_store="device"` in the same test, which must show the predicted
`nbnd npwx 16` B per point. Without the control, a pass proves nothing. A cheaper and
deterministic alternative: assert that the energies-only call never holds a
`(nspin, nk, nbnd, ndim)` array, by `jax.live_arrays()` after each chunk or by patching
`Calculation.diagonalize` to fail if called.

### 6. Phase 1 moves five consumers on a CPU, not one

*Section: Phase 1, "what must not move". Read in code.*

`fixed_density_bands` is called from `workflows/bands.py:304` and `:328`, `workflows/nscf.py:713`
(`run_nscf`, and so the DOS), `workflows/exchange.py:894` (the Wannier band check),
`response/effmass.py:560` and `ultracell/driver.py:1520`. All of them change route on a CPU.
Two need care:

- The effective mass takes `kcart` (a frozen basis) and differentiates the eigenvalues by
  finite differences over `deltas`, so a round-off change is amplified by the inverse step
  squared. The pooled branch excludes `kcart` on purpose (`nscf.py:254`, `:264`); the stream
  branch does not, and I found no test of a streamed `kcart` solve on a CPU.
- The random start is the same on both routes: `davidson.py:1137` draws from `PRNGKey(0)`
  whatever the k index, so a streamed chunk starts from the vectors of the stacked solve.
  What differs is the compiled program (one `eigensolver` call per chunk against
  `map_k`), so bit identity is possible but not shown.

**Correction**: list the five consumers in Phase 1, compare each against its recorded
numbers, and time one band path on si8 against the old route, since each streamed chunk is a
host round trip.

### 7. Phase 3's acceptance test does not test a kill or the wrong-run case

*Section: Phase 3. Read in code.*

- A budget refusal is a Python exception, not a kill. The test should run the SCF in a
  subprocess and `SIGKILL` it after the first checkpoint, then rerun.
- "Less than a quarter of the first run's iterations" must count this submission's
  iterations. The loop runs `resumed_at + max_iterations` (`driver.py:9189` to `:9196`), and I
  did not check whether `SCFResult.iterations` reads the total; if it does, the test fails on a
  correct resume.
- Once a write at convergence exists, the rerun should take one iteration, and the test
  should say so. With the cadence write only, a 12-iteration test passes at 2 of 12 without
  any change.
- The test that matters most is the alternative hypothesis: a rerun with one atom moved, or
  another starting moment, or another `q`, must not resume. That is the case that gave a wrong
  number before (`calculator.py:274` to `:278`).
- A resumed run must not peak higher than a fresh one: `MEMORY-AUDIT.md` A18 found a resume
  that pinned a second wavefunction set for the whole run (fixed at `040cce0`). With every
  rerun a resume, a peak check on the resumed arm belongs in this phase.
- The last sentence of the Phase 3 text still offers "the second mechanism" and "a rerun with
  one option changed is refused", which belonged to the option the user did not choose. The
  phase should be rewritten to the decision.

### 8. Crash modes in the records that the plan misses

*Read in records.*

- **cuFFT plan scratch inside XLA's pool**: 43.26 GiB asked for a batched rank-2 plan in
  `fixed_density_states`' Davidson at `k_batch = 16`, `band_batch = 64` on an H200
  (`OPEN.md` near line 4551). It scales with the product of the two dials and is in no line of
  `sizing.py`.
- **Memory outside XLA's pool**: CUBIN loads failing at `XLA_PYTHON_CLIENT_MEM_FRACTION = 0.95`
  (`OPEN.md` near line 7823). A budget that reads `bytes_limit` cannot see it.
- **Holes, not bytes** (`MEMORY-AUDIT.md` A16): the NiBr2 deaths had 25.7 GB free and a
  14.9 GB largest hole against a 23 GB request. A byte budget passes these. The
  `XLA_PYTHON_CLIENT_ALLOCATOR=platform` arm is unmeasured on a fresh run.
- **Pools on one node share one limit.** With `DEFUQUMAT_POOLS`, several processes sit in one
  Slurm cgroup. A budget read per process as "the job's limit" gives each pool the whole node.
  A refusal under pools must also be collective, as the resume read is
  (`driver.py:9378` to `:9388`), or one pool raises and the others wait in a collective until
  the heartbeat aborts them.
- **The compile itself.** On a CPU the compile's transient is host memory: one test file peaked
  at 10.1 GB with the cache off (`OPEN.md` near line 228). It counts against a Slurm `--mem`
  on a GPU job too, and no estimate has it.
- **The checkpoint's own write**, finding 1.
- **The one-process fast gate.** The brief named killed test processes, and the plan puts the
  gate outside. `tools/test-fast.sh` runs one process (`.claude/rules/memory-design.md`), and
  the 2026-11-27 deaths of the gate on D22 are listed as unexplained. At least say that the
  gate is not covered.
- **"A cgroup or Slurm kill is a SIGKILL and cannot be caught"** is true for the kernel's OOM
  kill. On this workstation the capped scope stops with SIGTERM and exit 143
  (`CLAUDE.local.md`, 2026-11-27), and Slurm's time limit sends SIGTERM before SIGKILL. A
  SIGTERM handler that writes a checkpoint is a cheap addition for those two.

### 9. Design B as worded breaks the card defaults the user decided

*Sections: Design B, "What we recommend". Read in code and records.*

"Every walk over k goes one chunk at a time on every platform and in every mode" contradicts
the user's decisions of 2026-10-02 recorded in `batching.py:1157` to `:1170` and
`.claude/rules/memory-design.md`: memory mode on a card takes the largest chunk that fits
(`'fit'`), streams only when that chunk is smaller than the mesh (1.9x on an H100 otherwise),
and speed mode takes the whole axis. Phase 1 is safe because a streamed walk at
`k_batch = None` is one chunk (`streaming.py:324` to `:332`), so nothing moves on a card.
**Correction**: state Design B as "the chunk is the mode's `k_batch`, and only what the
caller keeps is stacked", which keeps every card default and still gives QE's loop on a CPU.

### 10. The card refusal in Phase 2 is a decision, and its crash-table row is not shown to be removed

*Section: Phase 2, crash table. Read in code and records.*

Turning the warning of `resolve_band_batch_for` and `fits=False` of `choose_k_batch` into a
refusal changes what a card run does, against an estimate that is a floor and reads up to 1.6x
low. A run that would have fitted is refused, while the runs the record lost were lost to
terms the estimate does not have. The crash table credits Phase 2 with the P74 row ("six jobs
died in setup"), but P74 (`PLAN.md` near line 14888, 2026-09-10) predates `memory_mode`
(2026-09-28) and the choosers, so nothing says the estimate would have called those runs
"does not fit". **Correction**: add the card refusal to the decisions for the user, beside the
CPU one, and drop the P74 credit or re-estimate those runs.

### 11. Facade and memory rules

*Read in `.claude/rules/calculator.md` and code.*

- The size check belongs in the functional entry point, not in a `get_*`: the facade is
  one-line delegations, and a test asserts it.
- `memory_limit` (or whatever the override is called) goes through `SHARED_OPTIONS` by named
  parameter, and stays out of the SCF cache key, as the `SETUP_ONLY_OPTIONS` are
  (`calculator.py:972` to `:1002`). Otherwise a `get_bands(memory_limit=...)` after a plain
  `get_scf()` reruns the SCF.
- The automatic checkpoint directory must follow `RUN_STATE_OPTIONS` (`calculator.py:263`
  to `:283`): never inherited by a derived calculator or by the SCFs inside one workflow call.
  An automatic directory per fingerprint satisfies this; one per calculator does not.
- The byte budgets are chunk sizes, not limits. `RADIAL_CHUNK_BYTES` is 8 MB by the user's
  choice (memory note of 2026-10-03), and a chunk size sets the order of a sum. Tying them to a
  process budget would make results depend on the machine. The plan only says "the dials stay
  as overrides"; it should say they stay fixed.

### 12. Loose quotes

*Read in records.*

- "About twenty byte budgets": I count twelve by name (`batching.py:842`, `:973`, `:1005`,
  `nscf.py:532`, `dos.py:185`, `projections.py:70`, `driver.py:1324`, `blochgrid.py:112`,
  `formfactors.py:86`, `augmentation.py:597`, `:640`, `symmetry.py:887`).
- The bismuthene row ("batched over all 19 k-points it was killed at 12.7 GB",
  `PLAN.md:1738`) was the SCF batched over k, which the `k_batch = 1` default of P10 fixed. It
  is not a fixed-density solve.
- "118 of 128 GiB": the cited section of `PERFORMANCE.md` (line 11337) has 118 GiB and no 128.
- "A 603 MB cache entry is worth 6.3 GB resident" is qualified later in the same file
  (`OPEN.md` near line 6378): on `test_ldau.py` the cache hit is the cheaper one.
- The pattern list (orientation torque, the one-centre torque, audit A1's 76 GB tape) quotes
  items that are closed (`OPEN.md` Part XXII items 1 and 2, `MEMORY-AUDIT.md` A1). Of the 26
  items of `notes/GPU-MEMORY-NEXT.md`, the reconciliation of 2026-10-03 lists 15 done and 3
  closed by verdict. The pattern is real for the fixed-density solve on a CPU; the list should
  say which items are still open.

## Phase order, and the smallest first step

The question that orders the phases is which one still works when `sizing.py` is wrong, and
the record says it is often wrong on the whole peak. Phase 1 needs no estimate. Phase 3 needs
none either and turns any late kill into a restart. Phase 2 is only as good as the estimate,
and its tests are the least ready. So I would order them 1, 3, 2, 4, 5:

1. **Today, with no code**: `DEFUQUMAT_WFC_STORE=stream` set around `get_bands` in the NbSe2
   driver (finding 2).
2. **Phase 1**, with the `nscf.py:577` gate in it, the five consumers checked, and a test with
   a control arm. This is the smallest change with the largest effect: it removes the one
   crash class that recurs on a CPU, and it is two conditions.
3. **Phase 3**, starting with `OPEN.md` Part XXXII item 7 (the fingerprint and the
   subdirectories), a write at convergence, an off switch for the tests and notebooks, and item
   10 or a fallback.
4. **Phase 2** as a warning first, on a CPU at the preset's dials, with the headroom set from
   a measured slope. The refusal comes after the slope is known.
5. **Phase 4**, then Phase 5.
