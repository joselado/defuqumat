# P225 (proposed): a memory budget, and a check before each step, as a warning

The text below is the proposed `PLAN.md` P225, for the user to move in. It records Phase 2 of
`plans/memory-management.md` on branch `memory-budget`, from master `2dc9e3a2`. Nothing in
`PLAN.md` or `OPEN.md` was edited.

## What was built

`defuqumat/memory.py` holds the budget. `memory_limit()` returns the bytes this process may use
and where they were read, as a frozen `MemoryLimit`. The order is `DEFUQUMAT_MEMORY_LIMIT` (bytes,
with K, M, G, T as powers of 1024), then the cgroup, then Slurm, then `MemAvailable` plus the
resident set. The cgroup v2 reader walks up from the process's own leaf to the first finite
`memory.max`, since on Triton the leaf reads `max` and the cap of `--mem` is on an ancestor (job
21982661). The v1 reader walks `memory.limit_in_bytes` the same way and ignores the "no limit"
sentinel. Slurm gives `SLURM_MEM_PER_NODE`, or `SLURM_MEM_PER_CPU` times `SLURM_CPUS_ON_NODE`
(per node), or times `SLURM_CPUS_PER_TASK` (per process). `resident_bytes()` reads `VmRSS` from
`/proc/self/status`, with no `psutil`. Every path is read under a `root` argument and every
variable from an `environ` argument, so the tests use fake trees. Nothing is cached.

Under pools (`DEFUQUMAT_POOLS > 1`) a node figure is divided by the pools of this node:
`SLURM_NTASKS_PER_NODE`, else `SLURM_TASKS_PER_NODE` at `SLURM_NODEID`, else the pools spread over
`SLURM_JOB_NUM_NODES`, else all of them. `DEFUQUMAT_MEMORY_LIMIT` and the per-task Slurm figure
are the process's own and are not divided.

`check_step` is the check. It runs at two sites, after the `Calculation` exists and before the
heavy work: `run_scf`, after the automatic checkpoint switch (which every pool must read before
any collective) and before the seed digest, the resume read, the start and the loop; and
`fixed_density_states`, after `for_bands` and before the Hamiltonians and the solve. On a CPU it
compares `step_estimate` times `CPU_HEADROOM` with `memory_limit() - resident_bytes()`.
`step_estimate` is `estimate_size` at the calculation's own k-set, `k_batch`, `band_batch`,
projector storage and `david`, at the step's `nbnd` and the store the step will use, with three
changes. The lines a built calculation already holds are dropped (projector core, stored `vkb`,
per-k basis tables, symmetry maps, `wfcU`, augmentation, PAW tables), since they are in the
resident set. The moment is the larger of the eigensolver buffer with the starting block and the
start (the setup transient is spent). The host lines are added, since on a CPU host is device:
the mixer history for the SCF, and a streamed store of the kept states (the pool's own rows under
pools). The choosers of `sizing.py` are never called on a CPU.

On a card the choosers now report what they said. `resolve_band_batch_for` and
`resolve_k_batch_for` take `verdicts=`, and `Calculation` keeps the pairs as `card_fits`
(constructor, `for_bands`, `at_kpoints` when it re-dials). The step check warns, or refuses,
where a verdict has `fits = False`. The choices are unchanged: the same function body returns the
same value, and the existing RuntimeWarning of the band batch stays.

The switch is `memory_check` (`'warn'`, `'off'`, `'refuse'`) on `run_scf`, `fixed_density_states`,
`run_nscf`, `run_bands`, `run_dos`, `run_pdos` and `run_band_projections`, and
`DEFUQUMAT_MEMORY_CHECK` for a process. It is in `SHARED_OPTIONS`, not in `SCF_ONLY_OPTIONS`, and
in the new `UNKEYED_OPTIONS`, which `get_scf` keeps out of its cache key. The defaults are two
policy constants, `CPU_MEMORY_CHECK = 'warn'` and `CARD_MEMORY_CHECK = 'warn'`, so the refusal is
one line each. `'refuse'` raises `MemoryBudgetExceeded` (a `MemoryError`) with the same message.
Under pools every pool computes the verdict, `pools.barrier` then `pools.broadcast_flag` gives
rank 0's to all, only rank 0 warns, and every pool raises under `'refuse'`. An estimate that
raises is no verdict: the step runs, silently under `'warn'`, with a warning under `'refuse'`.

`tests/conftest.py` sets `DEFUQUMAT_MEMORY_CHECK=off` with `setdefault`, since whether a step
warns depends on what one long pytest process already holds.

No byte budget was tied to the limit (`PAIR_BUDGET_BYTES`, `KSET_BLOCK_BYTES` and the rest are
chunk sizes and stay), and no dial, chunk or recorded choice moved on any platform.

## The numbers

- `tests/unit/test_memory_budget.py`, 21 tests in 4.4 s (one process, the 4 GB cap). With
  `check_step` returning at once, 8 fail. With `memory_check` kept in the SCF key, the cache test
  fails. At `2dc9e3a2` the file does not import; with only `defuqumat/memory.py` copied onto
  `2dc9e3a2`, 9 fail (every test of the wiring) and 12 pass (the reader, the estimate, the pool
  decision).
- The kept-states test: silicon, 2 atoms, 12 Ry, 40 path points, 16 bands. The available bytes
  are injected between the walked energies-only estimate and the stacked one (the test asserts
  a factor above 3 between them). The warning is in the record when `Calculation.diagonalize` is
  first called. With `wfc_store='stream'` and no kept states the same budget passes, and the
  recorded verdict says the check ran. Under `'refuse'` the solver is called 0 times.
- On a CPU at `2dc9e3a2` an energies-only solve still stacks the states (Phase 1, branch
  `bands-robust`, is not merged), so the check warns for it as for a kept-states solve, and names
  `wfc_store='stream'` (`DEFUQUMAT_WFC_STORE=stream`) as the dial. A test asserts this.
- The limit read here under `tools/local/py1.sh`: 4.00 GiB, `cgroup v2 memory.max` at the
  `systemd-run` scope; 0.19 GB resident at import.
- `notes/memory-budget/slope.py` on `tests/data/qe/si2-lda-gap.in` (30 Ry, 16 k-points, 10
  bands), 30 path points at 12 bands: SCF step estimate 11.9 MB (`peak_bytes` 13.5 MB) against
  a rise of `memory.peak` of 159 MB (307 to 466 MB) and of `ru_maxrss` of 161 MB; band step
  estimate 12.1 MB against a rise of 147 MB. On two atoms the compiled code dominates, as review
  finding 4 says, so this cell says nothing about the slope.
- On the guide's silicon path (100 points, 12 bands) the resident set grew by about 60 MB
  between setting the limit after the SCF and the check (at_kpoints and compiles).

## What is outstanding

- The slope on Triton: `notes/memory-budget/slope.py` on NbSe2 1x1, NbSe2 3x3 and one larger cell,
  fitting `memory.peak = baseline + slope x estimate`, then `CPU_HEADROOM` from the slope. Not
  submitted.
- The two decisions of the user: refuse on a CPU, refuse on a card (`CPU_MEMORY_CHECK`,
  `CARD_MEMORY_CHECK`).
- Sites not covered: the response stack, the derivatives (forces, stress, `dE/dq`, a tape is in
  no estimate), the sum-over-states consumers, KPM, the ultracell and the twenty other callers of
  `fixed_density_states` get the check through `fixed_density_states` with its default, but only
  the seven entry points above take the keyword. `estimate_size` has no line for a response or a
  tape (review finding 8, `MEMORY-AUDIT.md` D6), so no check was guessed for them.
- `speed_mode_fits` on a card is not recorded (a speed run that does not fit falls back to memory
  mode, so its verdict is followed by the two that are).
- On a GPU job the host RAM (a streamed store, the mixer) is not checked against the host limit.
- `kset_blocks` and `DFTSource.streams` still key on the platform (Phase 2's "two more sites").
  They would move dials, which this branch does not do.
- The pooled collective of the check has run only with a stand-in `Pools` object here. The slow
  pooled tests of `tests/unit/test_parallel.py` are the real check, and are the user's to run.
