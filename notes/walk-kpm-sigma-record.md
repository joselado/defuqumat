# The proposed record of P227: the KPM conductivity walked over k

This is the text proposed for `PLAN.md` P227. It sits on branch `walk-kpm-sigma` and is not in
`PLAN.md`, which the coordinator edits.

### P227 -- The KPM conductivity's velocity tables walked over k-chunks (the second part of Phase 4 of `plans/memory-management.md`). DONE 2026-12-01 on branch `walk-kpm-sigma` from master `bae3ff06` (`57984352`, `84742b59` and the record after them), not merged, not pushed (`defuqumat/kpm/conductivity.py` `walked_moments`, `table_chunk`, `chunk_tables`, `conductivity_sums`, `channel_variates`, `_table_parts`, `run_kpm_conductivity(walk_k=, memory_check=)`, `variate_block(row=)`; `defuqumat/memory.py` `kpm_conductivity_estimate`, `check_step(estimator=)`, `get_kpm_conductivity` moved to `SIZED_GET`; tests `tests/unit/test_kpm_sigma_walk.py` (10, fast, 63 s), one test added to `test_kpm_spiral.py`, one comparison added to `test_kpm_conductivity.py`, `test_memory_registry.py` at 78; probes `notes/walk-kpm-sigma/`)

What was built. The KPM conductivity built the moving projectors and one `jvp` tangent per
direction for every k-point of the whole grid at once (`velocity_tangents` on the whole-grid
calculation), `(1 + ndir) nk npwx nkb` complex numbers, 4.88 GB on the NbSe2 cell of the
inventory. `walked_moments` now walks the k axis in chunks of the run's own k dial
(`batching.k_chunks`, the last chunk padded at zero weight). Per chunk, `Calculation.at_rows`
slices the k-indexed arrays, `restricted_hamiltonians` puts them on the whole set's Hamiltonians,
and `chunk_tables` builds that chunk's tables. The chunk's moments are summed by `sum_k` inside
the jitted `conductivity_sums`, capped by `moment_chunk` as before. The variate's atomic orbitals,
the second whole-grid table (`atomic_orbitals`), are built per chunk too (`channel_variates`).

Why the outer loop is `k_chunks` and not `sum_k`. The table build needs the chunk's rows on the
host: which plane waves are in each sphere is a host decision, and `at_rows` selects by numpy
index. So the chunks are walked in Python, as `response/chunked.py` walks its Sternheimer chunks.
Inside a chunk the k-points go through `sum_k`.

Three things keep the walk equal to the whole route to round-off:

- The random vectors of a k-point are folded from its global row (`conductivity_sums(rows=)`,
  `variate_block(row=)`), not from its index in the chunk.
- `norms / norm0` is a ratio of two sums over k, so a chunk returns the raw sums and the ratio
  is taken once.
- The Ritz values are joined channel by channel across chunks, the order `ritz_gap_level`
  reads at `nspin = 2`.

The wedge trap does not apply: the conductivity moves any wedge to the whole grid before the walk
(`whole_grid_calculation`), so the sum is over the whole zone, of per-k traces linear in per-k
objects, and nothing is symmetrised.

The chunk follows the dial. It is one k-point on a CPU in both modes, and on a card the `'fit'`
chunk or the whole axis. `table_chunk` returns `None`, the whole route, for a dial of the whole
axis or at least `nk`, for `walk_k=False`, and for a calculation carrying a moved k-list
(`_kcart`, which `at_rows` drops). The whole route is the route of `bae3ff06`, refactored
(`conductivity_moments` goes through `_moment_sums`, `variate_block` takes `row=`, the variate
loop is `channel_variates`): on the card the `sigma_xx` checksum of `bae3ff06` and of the branch
agree in all 12 printed digits in every arm. A card in speed mode, or in memory mode where
`'fit'` gives the whole axis, takes it.

The table build is compiled (`84742b59`). Built eagerly, one k-point's tables cost about 90 ms of
dispatch on this workstation. The compile is paid once per owner: 1.45 s on Si2 at 12 Ry with
`DEFUQUMAT_CACHE_DIR=off`, three fresh owners alike, then 5 ms a chunk. A direct call without
`calculation`, a derived calculator and each copy of a calculation are new owners. `chunk_tables` is one `jax.jit` over the chunk's k-indexed
attributes (the `row_leaves` set put on the caller's calculation by `with_rows`), its k-points
and the directions. It is cached on the caller's calculation, keyed on its identity as
`response/chunked.py` keys its passes, so a second call compiles nothing. Under `jit` the
k-points are traced, so the radial transforms run on every `|k+G|` rather than once per distinct
value (`on_distinct`), which the eager primal does; the two agree to round-off.

The size line. `kpm_conductivity_estimate(calculation, ndir, n_moments, chunk, variate)` is,
with `c` the k-points whose tables are alive (`chunk`, or `nk` whole), `c_b` their basis rows
(`2c` on a spiral), `k` the k-points in one step of the recursion and `zc` the complex item
size: `(1 + ndir) c_b npwx nkb zc` for the tables, `(1 + ndir) c_b npwx` reals for `|k+G|^2`
and its tangents, `(ndir + 2) N ndim zc` per k in flight for the Chebyshev families,
`3 ndir^2 N^2 zc` per k in flight for the moment blocks, `c_b npwx nkb zc` for a stored chunk
of projectors when the walk runs in store mode, and `c natw ndim zc` for the variate's orbitals.
`check_step` takes it through a new `estimator` argument, and `run_kpm_conductivity` calls the
check after its setup, with `memory_check` forwarded by the facade as for the solves.
`get_kpm_conductivity` moved from `UNSIZED_GET` to `SIZED_GET`, and the unsized count is 78.
The registry test now accepts either size function (`SIZE_FUNCTIONS`).

The numbers:

- Identity against `walk_k=False`, silicon at 12 Ry on the 2x2x2 grid (8 points), stochastic
  trace, R = 2, the variate on, the level from the Ritz values: 1.4e-16 in the moments and
  7.1e-15 in sigma, relative to the largest entry, at chunks 1, 2 and 3 (3 leaves a padded tail).
  With a dial of the whole axis the result is the whole route's to 4.3e-18 (the inner sum is
  ordered differently than at a dial of one). The bound in the tests is 1e-12. A spinor at
  chunk 3: 1.4e-16 in the moments. The `si2` spin-spiral chain under `nosym` (4 points): 0 at
  chunk 1 and 4.3e-15 at chunks 2 and 3. A key folded from the local index misses by 3.8e-2
  (moments) and 8.3e-2 (sigma), and in the variate alone by 7.4e-4 and 5.3e-2, so the
  identity can tell a wrong key.
- The peak against nk, the cgroup `memory.peak` of the process's own leaf, one process per
  point under the 4 GB cap (`notes/walk-kpm-sigma/peak.py`): eight-atom cubic silicon at 30 Ry
  (`npwx` 2950, `nkb` 32), the starting density, three directions, N = 8, R = 1, the variate on.
  The step is the peak after the call minus the peak after the setup.

  | arm | 27 k-points | 125 k-points | change |
  |---|---|---|---|
  | walked, eager build (`57984352`), step | 465 MiB | 459 MiB | -6 MiB |
  | walked, eager build, process | 851 MiB | 948 MiB | +97 MiB |
  | walked, compiled build (`84742b59`), step | 463 MiB | 465 MiB | +2 MiB |
  | walked, compiled build, process | 826 MiB | 925 MiB | +99 MiB |
  | whole, step | 533 MiB | 1709 MiB | +1176 MiB |
  | whole, process | 898 MiB | 2170 MiB | +1272 MiB |

  The formula predicts 246 and 1141 MiB of tables on the whole route, a growth of 895 MiB; the
  measured growth is 1176 MiB, 1.31 times. The walked step does not grow: 462, 463 and 465 MiB
  at 8, 27 and 125 k-points (the 8-point run, `peak.py 2`, with the eager build). Its process peak still rises 97 MiB, from the whole-grid
  `Calculation` itself (its per-k basis tables and projector core), which both arms hold. The
  whole arm is the same code in both commits.
- The time on this workstation's CPU (`notes/walk-kpm-sigma/cpu_pair.py`): eight-atom silicon at
  12 Ry on 27 k-points, N = 48, R = 2, three directions, the variate on, the two arms alternating
  in one process, warm, median of 3. With the eager build: walked 12.49 s against 10.56 s whole,
  1.18. The breakdown (`route_cost.py`) put the difference in the tables, 2.45 s over 27 chunks
  against 1.07 s once. With the compiled build: walked 10.19 s against 10.53 s, 0.97.
- The card, D22's RTX A2000 12 GB, idle, cores 0-3, `bae3ff06` (worktree `w-walksig0`) against
  `84742b59` (`w-walksig2`), separate processes, five warm calls each, median; eight-atom silicon
  at 30 Ry on 27 k-points, N = 64, R = 2, three directions, the variate on. The `sigma_xx`
  checksum is equal to all 12 printed digits in every arm.

  | dial | `bae3ff06` | branch | ratio | device peak |
  |---|---|---|---|---|
  | memory mode (`'fit'`, resolved to the whole axis) | 6.13 s | 6.16 s | 1.00 | 938 / 938 MiB |
  | speed mode (the whole axis) | 5.34 s | 5.35 s | 1.00 | 952 / 952 MiB |
  | `k_batch = 4` forced | 6.41, 6.41 s | 6.47, 6.48 s (whole route 6.46 s) | 1.01 | 200 / 360 MiB |
  | `k_batch = 1` forced | 7.09 s | 9.72 s | 1.37 | 101 / 357 MiB |

  At both presets the table chunk is `None`, so both arms ran the whole route, the same code.
  With the eager build of `57984352` the forced `k_batch = 4` read 8.57 s against 6.44 s, 1.33;
  the compiled build took it to 1.01. What is left at `k_batch = 1` is about 0.1 s per chunk,
  mostly the launch of one recursion program per k-point: one chunk's call took 0.196 s against
  its 0.144 s share of the whole call, and at a chunk of four 0.484 against 0.477 s
  (`notes/walk-kpm-sigma/call_cost.py`). One k-point is not a card preset, but `'fit'` resolves
  to one when only one fits, and then the whole-table arm may not fit at all.
- The facade forwards both keywords: `calc.get_kpm_conductivity(memory_check="refuse")` under
  `DEFUQUMAT_MEMORY_LIMIT=1M` raises `MemoryBudgetExceeded`, `walk_k=False` reaches the whole
  route (`walked_moments` not called) and the default the walk, 2.8e-16 apart.
- The tests at `bae3ff06` (the tree unpacked, the new test files copied in, `PYTHONPATH` on it):
  all ten of `test_kpm_sigma_walk.py` fail and so does the new spiral test. The guard, called
  with the default arguments only, fails on the count, `{'orbitals': [8], 'tables': [8, 8, 8]}`;
  the other ten fail on a name the commit adds (`walk_k`, `conductivity_sums`,
  `kpm_conductivity_estimate`, `walked_moments`). `test_memory_registry.py` fails at collection
  (`memory.kpm_conductivity_estimate`).
- The tests on the branch, each file in its own process under the 4 GB cap, `-m "not slow"`:
  `test_kpm_sigma_walk` 10 in 63 s (the identity at chunk 1 and the spinor test take 11 and 12 s,
  each with its SCF and its whole-route reference), `test_kpm_conductivity` 19 in 232 s,
  `test_kpm_spiral` 18 in 74 s, `test_kpm` 14, `test_kpm_overlap` 6, `test_kpm_traces` 12,
  `test_kpm_control` 8, `test_kpm_augmented` 27, `test_kpm_spinor_augmented` 18,
  `test_kpm_lelfield` 22, `test_spiral_projections` 27, `test_notebook_conventions` 545,
  `test_memory_registry` 8, `test_memory_budget` 23, `test_sizing` 23,
  `test_facade_documentation` 6, `test_calculator` 55, all passed. `test_kpm_sigma_walk`,
  `test_kpm_conductivity`, `test_kpm_spiral`, `test_kpm_lelfield`, `test_kpm_augmented`,
  `test_kpm_spinor_augmented` and the four memory and facade files ran at `84742b59` or after
  (the conductivity appears in those two augmented files only as a refusal, in fast tests); the
  other KPM files, `test_spiral_projections`,
  `test_notebook_conventions` and `test_calculator` at `57984352`, before the build was compiled.

What is outstanding:

- On a card at an explicit `k_batch = 1` the walk is 1.37 times the whole route on this cell, from
  one recursion program per k-point. Grouping several chunks into one program needs the table build
  inside the recursion's `sum_k`, a traced `at_rows`, which does not exist.
- On a card, where `'fit'` gives a chunk below `nk`, the walk takes that chunk. Whether the
  tables should stay whole when they fit the card, a chunk chosen from a budget on a card, is
  the user's decision in the plan, and the measured pair is above.
- The variate's Ritz pairs are still a Python loop over k-points (`ritz_pairs` and
  `variate_block` per k), on both routes.
- `plans/memory-management.md` (its opening paragraph) still reads "4 sized, 79 unsized";
  `notes/memory-inventory.md` is updated on the branch.
- Not run: the NbSe2 reference cell in either arm, and the fast gate.
- The slow file `tests/regression/test_kpm_spiral.py` calls `conductivity_moments`, whose
  signature and values are unchanged; it was not run. Notebook 62 (`get_kpm_conductivity`) now
  walks on a CPU and was not executed again.
