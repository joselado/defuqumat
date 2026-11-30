# Spiral `at_rows`: the k-chunked force and stress of a spin spiral (2026-11-27, branch `nc/spiral-at-rows`)

**Measured.** The force and the stress of a spin spiral walked a k-chunk at a time
(`forces/chunked.py:chunked_gradient`, which slices every per-k table with
`Calculation.at_rows`) against the single pass on the device store of the same frozen
state (`autodiff_forces`, `autodiff_stress`). The identity is at one state, so the SCF
is stopped after six iterations and is not converged; both routes read the same
numbers. The walked route takes the states as a host store (a numpy array, what a
streamed SCF hands back) and is run at chunks of 1, 2 and 3 k-points (3 pads the last
chunk with a zero-weight repeat of one of its rows), and once more through the public
doors `compute_forces` and `compute_stress` at the calculation's own chunk (`k_batch = 1`,
memory mode on this CPU) against the same doors with the device store. Harness
`spiral-at-rows-harness/identity.py`, one log per cell.

The cells are the two-atom chains of P193 at `q = b3/4`, 1 x 1 x 4 k (`nk = 4`, eight
basis rows), Gaussian smearing 0.1 Ry, `nosym`, 25 Ry: `o2-chain-spiral-us.in` with
`O.pz-rrkjus.UPF` (200 Ry), the same geometry with the norm-conserving
`O.pbe-hgh.UPF` (100 Ry, which has projectors, so the pairing of `vkb` is in play on
the norm-conserving route, where `H.pz-vbc.UPF` has none) and with `O.pbe-kjpaw.UPF`
(200 Ry), and `h2-chain-spiral.in` (`H.pz-vbc.UPF`, 100 Ry). Both atoms are off the
axis and off each other's mirror plane, so every force component is away from zero (the
smallest is in the table) and the shear stress is not zero.

| cell | largest force | smallest force component | largest stress | `sigma_xz` | walked - single, force (chunks 1, 2, 3) | walked - single, stress (chunks 1, 2, 3) | doors, force / stress |
|---|---|---|---|---|---|---|---|
| norm-conserving `O.pbe-hgh` (PBE, `'grad_m'`) | 1.24e-1 | 2.9e-2 | 7.6e-3 | 5.5e-5 | 4.6e-15, 2.4e-15, 1.0e-15 | 9.9e-17, 1.8e-16, 1.8e-16 | 2.2e-15 / 9.9e-17 |
| ultrasoft `O.pz-rrkjus` | 7.54e-2 | 2.5e-2 | 1.17e-3 | 1.6e-4 | 2.6e-15, 2.9e-15, 4.0e-15 | 1.4e-16, 1.2e-16, 2.2e-16 | 1.7e-15 / 1.4e-16 |
| ultrasoft + U `atomic` (O-2p, 4 eV) | 9.31e-3 | 1.9e-3 | 7.0e-4 | 3.9e-5 | 3.8e-15, 2.9e-15, 1.6e-15 | 2.1e-16, 1.3e-16, 1.8e-16 | 2.1e-15 / 2.1e-16 |
| H + U `atomic` (H-1s, 4 eV) | 2.04e-2 | 1.0e-2 | 2.6e-4 | 6.5e-5 | 6.6e-17, 1.4e-16, 1.4e-17 | 4.9e-18, 7.4e-18, 4.4e-18 | 4.9e-17 / 4.9e-18 |
| PAW PBE + U `ortho-atomic` (O-2p, 4 eV; the regime of P187's project) | 7.70e-3 | 1.8e-3 | 6.5e-4 | 4.6e-5 | 2.3e-15, 2.2e-15, 2.8e-15 | 9.8e-17, 2.2e-16, 7.3e-16 | 1.3e-15 / 9.8e-17 |

Forces in Ry/bohr, stresses in Ry/bohr^3, maxima over atoms and components. The walk
equals the single pass to the last two or three digits of double precision on every
cell, at every chunk size, and through the doors. Peak RSS 1.4 GB (H + U) to 2.4 GB
(ultrasoft + U) and 3.5 GB (PAW + U) per process. Twice the PAW + U run stopped during
its third chunk size, with no traceback, and the driver around it got a SIGTERM (exit
143, `paw-pbe+U-ortho-terminated.log`, `-capped.log`). **That this was the 4 GB cap is
inferred, not confirmed**: the journal is not readable from this account, but the user
manager's `DefaultOOMPolicy=stop` means a kernel OOM kill of the child is followed by a
SIGTERM to the rest of the scope, which is what was seen, and with `jax.clear_caches()`
between chunk sizes the same run finished at a peak of 3.47 GB.

**The control: a wrong pairing fails by orders of magnitude.** `identity.py <cell>
<control>` patches `at_rows` one way at a time, the rest of the run unchanged:

| control | what `at_rows` takes wrongly | cell | walked - single, force (chunks 1, 2) | stress (chunks 1, 2) |
|---|---|---|---|---|
| `up-for-down` | the `k + q/2` basis rows for both components (spheres, `\|k+G\|^2`, FFT and stick indices, projector core, `basis_kpoints`) | ultrasoft | 4.27, 4.27 | 6.5e-3, 6.5e-3 |
| `up-for-down` | the same | norm-conserving `O.pbe-hgh` | 4.43, 4.43 | 1.3e-2, 1.3e-2 |
| `swap` | the `k - q/2` rows for the up component and the reverse | ultrasoft | 8.71, 8.71 | 1.3e-2, 1.3e-2 |
| `interleaved` | the rows paired as `r0, nk + r0, r1, nk + r1` | ultrasoft | 2.6e-15 (passes), 1.94 | 1.4e-16 (passes), 1.3e-2 |
| `kpoints-up-for-down` | only `basis_kpoints`, the `k + G` at which the chunk rebuilds `wfcU` | H + U | 1.3e-3, 1.3e-3 | 4.9e-18, 7.4e-18 (not read) |
| `kpoints-up-for-down` | the same | ultrasoft + U | 8.3e-4, 8.3e-4 | 2.1e-16, 1.3e-16 (not read) |
| `kcrystal-reversed` | `_kcrystal` at the state rows in reverse, the k-points `at_strain` doubles into the chunk's `kcart` | H + U | 6.6e-17, 1.4e-16 (not read) | 4.9e-18 (one row reversed is itself), 8.9e-4 |
| `wfcU-reversed` | `wfcU` at the state rows in reverse | H + U | 6.6e-17, 1.4e-16 (a null) | 4.9e-18, 7.4e-18 (a null) |

`interleaved` is the pairing a one-row chunk cannot tell from the right one (one row
gives `[r, nk + r]` either way): at one row a chunk it reproduces the identity to the
last digit, and at two it misses by 1.94. That is why the identity is taken at chunks of
2 and 3 as well. **`wfcU-reversed` is a null by construction, and it says something
about the walk rather than about `at_rows`**: inside each pass `at_positions` and
`at_strain` rebuild `wfcU` on the chunk (`_build_hubbard_projectors`, from the chunk's
`basis_kpoints` and spheres, split at the chunk's `nk`), so the `wfcU` that `at_rows`
slices is never read by the force or the stress. The rebuild is what the
`kpoints-up-for-down` control breaks, the force alone, since `at_strain` builds the
orbitals at its own `kcart`. The slice itself is held by the fast test
`test_a_spiral_row_subset_takes_wfcU_by_state_row`.

**Pools.** Two pools (`DEFUQUMAT_POOLS=2`, two processes on this workstation under
one 4 GB cap, two threads each, `spiral-at-rows-harness/pools.py`) against one process,
both stopping the SCF after five iterations (`conv_thr = 1e-16`, so neither stops early
and both take the same steps). The one process keeps its states on the device and takes
the single pass; each pool holds a `PoolStore` of its two k-points and walks them
through `at_rows`, all-reducing the raw sums and the pulled-back gradient. Numbers
through `compute_forces` and `compute_stress`, as a user gets them:

| cell | energy, two pools - one | force, two pools - one | stress, two pools - one | largest force / stress | RSS a pool |
|---|---|---|---|---|---|
| H + U `atomic`, 25/100 Ry | -8.9e-16 | 9.9e-17 | 5.9e-18 | 2.0e-2 / 2.6e-4 | 1.1 to 1.2 GB |
| ultrasoft + U `atomic`, 20/120 Ry | -5.0e-14 | 1.7e-15 | 2.7e-16 | 9.8e-3 / 2.3e-3 | 1.9 GB |
| control: H + U, the pools' `at_rows` takes the up rows for both components | -8.9e-16 | 4.3e-2 | 7.6e-4 | | |

Logs `h2+U-pools.log`, `us+U-small-pools.log`, `h2+U-up-for-down-pools.log`; every
rank prints the worktree's `defuqumat/__init__.py`. The ultrasoft + U cell runs at
20/120 Ry because two pools at 25/200 would pass the cap (2.4 GB a process above); the
identity between one process and two pools does not depend on the cutoff. **Not run:
the PAW PBE + U `ortho-atomic` cell under pools**, the regime of P187's project, since one process
of it peaks at 3.5 GB. `spiral-at-rows-harness/triton.sbatch` is prepared for it (one
job : that cell under pools, its `up-for-down` control under
pools, and the ultrasoft + U cell at 25/200 Ry; an estimated 12 to 20 minutes), and not submitted.

**What changed.**

- `Calculation.at_rows` (`scf/driver.py`) takes two index sets on a spiral. The k-point
  list, `_kcrystal` and `wfcU` are taken at the state rows: `wfcU` of a spiral is
  already one row per state, spliced from the up half of row `ik` and the down half of
  row `nk + ik` (`_build_hubbard_projectors`); an assertion holds its leading dimension
  to `nk`. The spheres, `|k+G|^2`, the FFT and stick indices, `kplusg`,
  `basis_kpoints` and the projector core are taken at `basis_rows(rows)`, the up block
  then the down block, so every consumer that splits at its own `nk`
  (`state_kinetic`, `state_fft_index`, `SpinorHamiltonian._rows`, the `wfcU` splice
  when `at_positions` rebuilds it, `at_strain`'s doubled `kcart`) reads the pairs the
  whole set reads. For a calculation that is not a spiral `basis_rows(rows)` is `rows`,
  so nothing moves there.
- `forces/chunked.py:row_leaves` refuses a spiral unless the caller passes
  `spiral = True`, and only `chunked_gradient` (the force and the stress) does. Every
  other walk built on `row_leaves` refuses a spiral at its own door already (below);
  this keeps one that forgets from running on a layout nobody checked it against.
- `walks_chunks`: a spiral with `lelfield` and a host store now refuses by name. It was
  refused before only by the `at_rows` raise, and the walk with the field's electrons on
  a spiral is not measured here.
- **Not changed, and a decision left open**: a spiral whose states are on the device
  keeps the single pass in memory mode (`walks_chunks` returns `False` for it), the
  route P193 and I20/I21 were measured on. The walk gives the same numbers to round-off,
  so sending a device store in memory mode down the walk (as every other regime is when
  `k_batch < nk`) is a change of default, not of physics; it is not made here.
- `dE/dq` (`forces/spiral.py:compute_spiral_gradient`) does not go through `at_rows`:
  its chunked routes build their own doubled rows (`np.concatenate([padded, nk +
  padded])`) and select the spheres themselves. Nothing changed there and nothing was
  measured for it.

**Every caller of `at_rows`, and what it does with a spiral now.**

| caller | how it reaches `at_rows` | a spiral |
|---|---|---|
| `forces/chunked.py:chunked_gradient` (force, stress, from a host store or a `PoolStore`) | `row_leaves(..., spiral=True)` | **admitted, measured** (above) |
| `forces/chunked.py:chunked_gradient_tangent` (elastic constants) | `row_leaves` | refused at `row_leaves`; the strain response refuses a spiral in `require_a_sternheimer_regime` before it |
| `response/chunked.py`, `chunked_phonon.py`, `chunked_strain.py`, `chunked_third.py` (dielectric, Born charges, phonons, strain response, third derivatives, walked) | `row_leaves` | refused at `require_a_sternheimer_regime` ("the Sternheimer response of a spin spiral"), and at `row_leaves` |
| `response/conductivity.py`, `geometry.py`, `photocurrent.py`, `shg.py` | `row_leaves` | refused at `require_a_conductivity_regime`, `_require_a_regime`, `require_a_velocity_sum_regime` (SHG through it), and at `row_leaves` |
| `tddft/chi0.py`, `tddft/spinchi0.py` | `row_leaves` | refused at `require_a_sum_over_states_regime`, `require_a_transverse_regime`, and at `row_leaves` |
| `realtime/propagate.py` (`_Chunk.build`) | `at_rows` directly | refused at `require_a_realtime_regime` |
| `realtime/dense.py:dense_hamiltonians` (the dense check of the hierarchy) | `at_rows([ik])` directly | every real-time entry refuses a spiral first; called by hand, `at_kcart` refuses the one-row list of a spiral (`ValueError`, it takes the doubled list) |
| `projwfc/projections.py:atomic_projections` | `at_rows` directly | refused before the block loop ("the atomic projections of a spin spiral") |
| `projwfc/angular_momentum.py` | `at_rows` in the block loop | never reached: a spiral takes one whole block, and a streamed store refuses by name |

The fast test `test_every_other_consumer_of_a_row_subset_refuses_a_spiral_at_its_door`
fires each of the seven regime guards above on a spiral calculation with no SCF, and
`test_only_the_force_and_stress_walk_a_spiral` fires the `row_leaves` refusal.

**Still refused**: every walk other than the force's and the stress's on a spiral (each
at its own door and at `row_leaves`); the force of a spiral with `lelfield` from a host
store; and what P193 left: `norm-atomic` Hubbard projectors on an ultrasoft or PAW
spiral, a fully-relativistic PAW spiral.

**Tests.** Fast, in `tests/unit/test_row_subset.py` (no SCF):
`test_a_spiral_row_subset_takes_both_spheres_of_each_k_point` (the ultrasoft oxygen
chain, rows `[3, 1]`, unsorted so that neither a sorted nor an interleaved selection
passes: the tables equal the whole set's at basis rows `[3, 1, 7, 5]`, the projectors,
the Hamiltonian, `S`, the restricted Hamiltonian, `becsum` and the smooth density
equal the whole set's at those k-points, and the strained `|k+G|^2` of the subset is
the whole set's strained table at the same rows),
`test_a_spiral_row_subset_takes_wfcU_by_state_row` (H + U: `wfcU` at the state rows,
and rebuilt by `at_positions` on the subset as on the whole set),
`test_only_the_force_and_stress_walk_a_spiral`,
`test_every_other_consumer_of_a_row_subset_refuses_a_spiral_at_its_door` (seven
guards), `test_the_force_with_lelfield_on_a_streamed_spiral_is_refused_by_name`. In
`tests/unit/test_spinor_refusals.py` the old refusal test is now
`test_the_k_chunked_stress_on_a_spiral_is_the_single_pass` (one SCF iteration of the
one-atom hydrogen chain, whose force is zero by translation: the walked stress against
the single pass to 1e-10 of its largest entry, and the walked force runs). The subset
tables, the Hamiltonian, `S`, `becsum`, the density, the strained `|k+G|^2` and the
rebuilt `wfcU` agree **bit for bit** on this CPU (`assert_same`). Run with `-m 'not slow' -rfEs` in six processes (`spiral-at-rows-harness/fast_tests.py`, `fast-tests.log`): `test_row_subset.py` with `test_spinor_refusals.py` 18 passed; `test_stress_machinery.py` with `test_moved_cell_routes.py` 23; `test_parallel.py` 13; `test_chunked_gradient.py`, `test_fft_layout.py`, `test_stream_chunk_views.py` 16; `test_magnetic_fields.py`, `test_response_route.py` 49; `test_walked_third_order.py`, `test_berryfield.py` 31. No failure, no skip. After the door tests were made to match each guard on its own phrase, `test_row_subset.py` alone: 12 passed. `tests/regression/test_berryfield.py`, `test_streamed_response.py` and `test_streamed_strain.py`, which also reach `walks_chunks` and `row_leaves`, hold only slow tests (24 deselected, none run). The two new slow tests import cleanly (`--collect-only`, 2 deselected), and the scripts they and `pools.py` hand to child processes compile.

Slow, written and not run:
`tests/regression/test_spiral_walk.py::test_the_walked_force_and_stress_of_an_ultrasoft_spiral_with_u_are_the_single_pass`
(the ultrasoft + U chain, the walk at chunks of 1, 2 and 3 against the single pass to
1e-13 and 1e-14, and the `up-for-down` control must miss by more than 1e-3; about two
and a half minutes);
`tests/unit/test_parallel.py::test_pooled_spiral_forces_and_stress_reproduce_one_process`
(two pools on the H + U chain against one process, and the pooled `up-for-down`
control).

**Trap check** (`.claude/skills/trap-check/traps.md`):

- *A method that could not have returned a surprise.* Chunks of one row cannot see the
  order of the basis rows; the identity is also taken at 2 and 3, and the interleaved
  control shows that those chunks fail where one-row chunks pass. The same holds for
  `kcrystal-reversed`.
- *A check whose null result cannot be told from a pass.* Each control breaks the
  identity by eleven to sixteen orders of magnitude (table above). One planned
  control, `wfcU-reversed`, was a null, and it was a null by construction: the walk
  rebuilds `wfcU` on the chunk and never reads the slice. It was replaced by
  `kpoints-up-for-down`, which breaks the rebuild, and the slice went to a fast test.
- *A quantity symmetry forces to zero is a residue.* Two-atom cells with the smallest
  force component printed (1.8e-3 to 2.9e-2) and a nonzero `sigma_xz`; the one-atom
  hydrogen chain of the fast test carries only the stress, and says so.
- *Index order in a transposed pair reads as a sign.* The `swap` control.
- *`np.asarray` on anything differentiated.* The new host arrays are the row indices,
  which are integers chosen on the host; nothing differentiated passes through them.
- *A wedge sum completes only for a linear quantity.* Not touched: the walk evaluates
  the global terms at the whole sums (all-reduced under pools) and only pulls their
  gradient back per chunk, as before.

**User guide.** `docs/guide/spirals.md` and `docs/guide/forces.md`, Limits: the forces
and the stress of a spiral work from a host store and with pools. `docs/guide/electric-field.md`,
Limits: the `lelfield` force of a spiral from a streamed store gives an error.
`docs/guide/performance.md` already said that the forces and the stress run with pools
"also for a spin spiral"; that was not true before this change and is now.

**For the integrator** (files this branch does not edit): `.claude/rules/scope.md`
names "the `at_rows` walk" among the spiral refusals; `PLAN.md` P193 lists "the
k-chunked (`at_rows`) force walk on a spiral" as still refused; `notes/INCOMPATIBILITIES.md`
lists it in the spiral force entry and lists `at_rows` among the internal API that
refuses a spiral.
