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
| PAW PBE + U `ortho-atomic` (the Fe2S2 regime) | PAW_F | PAW_FMIN | PAW_S | PAW_SXZ | PAW_DF | PAW_DS | PAW_DOORS |

Forces in Ry/bohr, stresses in Ry/bohr^3, maxima over atoms and components. The walk
equals the single pass to the last two or three digits of double precision on every
cell, at every chunk size, and through the doors. Peak RSS 1.4 GB (H + U) to 2.4 GB
(ultrasoft + U) per process.

**The control: a wrong pairing fails by orders of magnitude.** `identity.py <cell>
<control>` patches `at_rows` one way at a time, the rest of the run unchanged:

| control | what `at_rows` takes | cell | walked - single, force (chunks 1, 2) | stress (chunks 1, 2) |
|---|---|---|---|---|
CONTROL_ROWS

`interleaved` is the pairing a one-row chunk cannot tell from the right one (one row
gives `[r, nk + r]` either way), which is why the identity is also taken at chunks of 2
and 3. `wfcU-reversed` takes `wfcU` at the state rows in reverse order, the one table
taken by state row that the force reads (`_kcrystal` is the other: it sizes the strained
`kcart` in `at_strain`, which the stress reads, and the fast test below holds the
strained `|k+G|^2` of a subset against the whole set's).

**Pools.** POOLS_TEXT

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
the single pass to 1e-10 of its largest entry, and the walked force runs). FAST_RESULT

Slow, written and not run: SLOW_TEST

**Trap check** (`.claude/skills/trap-check/traps.md`):

- *A method that could not have returned a surprise.* Chunks of one row cannot see the
  order of the basis rows; the identity is also taken at 2 and 3, and the interleaved
  control shows that those chunks fail where one-row chunks pass.
- *A check whose null result cannot be told from a pass.* Each control breaks the
  identity by many orders of magnitude (table above).
- *A quantity symmetry forces to zero is a residue.* Two-atom cells with the smallest
  force component printed (1.9e-3 to 2.9e-2) and a nonzero `sigma_xz`; the one-atom
  hydrogen chain of the fast test carries only the stress, and says so.
- *Index order in a transposed pair reads as a sign.* The `swap` control.
- *`np.asarray` on anything differentiated.* The new host arrays are the row indices,
  which are integers chosen on the host; nothing differentiated passes through them.
- *A wedge sum completes only for a linear quantity.* Not touched: the walk evaluates
  the global terms at the whole sums (all-reduced under pools) and only pulls their
  gradient back per chunk, as before.
