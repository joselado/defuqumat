# Second read of `plans/bands-robustness.md`

Read on 2026-12-01 against branch `bands-robust` (worktree `defuqumat-bands`, two commits on
master `0ca3b5e5`: `1f17def4` and `f6279019`). Every line number below is in that worktree.
The reviewer is an Opus agent that was given the code, the probe files and the plan, and
read the code first. Three light runs were made under `tools/local/py1.sh` with the branch on
`PYTHONPATH`: the SCF of the probe monolayer at `ecutwfc = 60` (42 s), and two forward-mode
derivatives of the solver on two-atom silicon (finding 4), plus two checks of JAX behaviour in
a few lines each. No test was run and no tracked file was changed.

The measurements hold up. Every number in the two tables of "What was measured" matches
`stage_c1-40.json` and `stage_c2-40.json`, the means of 19.2 and 23.4 and the 68 s against
118 s match `probe60.log`, and the `pw.x` summaries say what the plan says they say. The
design is sound in its core: a passive buffer is the arm that was measured, and the residual
check is the right cure for the false exit. What follows are the places where the plan and
the code disagree, ranked by how much each one changes the build.

## Findings, ranked

### 1. The second pass does not reach the callers that keep the states, and the Wannier solve is not covered at all

Plan: Decision 4, "Files to change" (`scf/streaming.py`: "the second pass lives here"), and
the list of callers that keep `nbuffer = 0`.

On a CPU a caller that keeps the states does not stream. The branch keys the route at
`workflows/nscf.py:290` on `not keep_states or store == "stream"`, and on a CPU in memory
mode the store is `device`, so projections, STM, transport, optics, magnons, TDDFT and the
rest go to `calculation.diagonalize` at `nscf.py:302`. The branch's own test
(`tests/unit/test_streaming.py`, `test_a_solve_that_keeps_no_states_never_stacks_them`)
asserts exactly this. A second pass written in `streaming.py` therefore never runs for them.

The Wannier workflow, which is what the handoff's driver (`wannier_run.py`) runs, goes
through neither. `workflows/wannier.py:645` asks `_source` for `nsolve + 4` bands and
`workflows/topology.py:412` solves them with `calculation.diagonalize`, every band tested.
The four extra bands are the plan's B = 4 tested arm ("loose" in the tables, here not even
loose), and `topology.py` is on the plan's list of callers that keep `nbuffer = 0`. So the
3x3 Wannier step can stall the same way after this plan lands. There is a detail: Wannier
reads two bands above `nsolve`, band `top = n_cut + num_bands`, the first band above its window
(`wannier.py:705`), and the conduction minimum `nocc` when it lies there (`wannier.py:701`).
The other reads (`:661`, `:738`, `:767`) stay inside `nsolve`. So the bands up to
`max(top, nocc) + 1` must stay deciding rows and only the rest can be passive.

Correction. Put the second pass in `fixed_density_solve`, after whichever route ran, as a
call of `calculation.eigensolver` with `indices=` the unsettled k-points, and splice the
result into the eigenvalues (and, on the whole-set route, into the states, one k-point at a
time). Give `topology._source` the same keywords: deciding rows up to `nsolve + 1`, passive
rows above, and the rule for their count. Add `wannier.py` and `topology.py` to the files to
change, and the Wannier 3x3 step to "The run on the 3x3 cell".

### 2. The second pass from "fresh random vectors" is the first pass again

Plan: Decision 4.

`starting_vectors` draws with the fixed key `PRNGKey(0)` (`solvers/davidson.py:1137`), and
with `jax_threefry_partitionable` on (it is, in JAX 0.11.0) a draw of `(m + b, n)` begins with
the draw of `(m, n)`. I checked it: `uniform(key, (12, 50))[:8]` equals `uniform(key, (8, 50))`
exactly. So the second pass starts from the first pass's vectors with more rows added. Where
the clamp leaves the count where it was (a small space), the second pass is bit for bit the
first one and costs a whole solve for nothing.

Correction. Skip the second pass when the clamped count does not grow. Better, start it from
the first pass's own states at that k-point, with fresh rows only for the added buffers. That
is a warm restart with a larger block, which is not what failed in `pw.x` (a restart with the
same block). The states are in hand when the chunk returns; on the eigenvalue-only route keep
them for the unsettled k-points only. Measure both starts on the `nbnd_buffer = 2` arm of the
acceptance table before choosing. This fits finding 7, which slices the buffer rows away
inside the solve: the warm start takes the `nbnd` deciding rows the first pass returned, and
the buffer rows from the random draw. `starting_vectors` takes `psi0` for every row or for
none (`davidson.py:1115`), so the caller builds the full block, with the random rows drawn as
`starting_vectors(None, ...)` draws them.

### 3. The bit-identity check compares the new code with itself

Plan: Decision 1 ("Every new line sits under `if nbuffer:`"), step 1, and the first test.

The first test compares a call with `nbuffer = 0` against a call without the keyword. Both
run the new code, so the test cannot fail if the refactor moved today's program. Also, an
explicit keyword at its default value is a new trace. I checked it with a toy `jax.jit` that
has a static keyword-only `nbuffer=0` and a keyword `extra=None`: omitting both, passing
`nbuffer=0`, passing `extra=None` and passing both gave four traces. So if
`davidson_eigensolver_all` always forwards `nbuffer=` and `exit_residual=`, the SCF traces a
second executable whenever anything calls `_every_k` without them, which is what
`tests/unit/test_davidson_one_executable.py:44` guards against. It also breaks the stand-ins
of `test_solvers.py` (`clean(*arguments, robust=False, return_steps=False,
return_finite=False)`), which the plan answers with `**_others` while step 1 says "with no
test changed".

Correction. Forward the two keywords only when they are set, the way `chunk` forwards
`indices` (`davidson.py:1413`). Then no stand-in changes. Note that
`test_davidson_one_executable.py:44` would not catch the always-forwarded form, since every
production call goes through `davidson_eigensolver_all` and would trace once; the second trace
falls on the direct callers of `_every_k` (the stand-ins, `tools/benchmark.py`,
`tools/gpu/`). The verdict on bit-identity: with every new line under a static guard and the
keywords forwarded only when set, the SCF traces the program of today, so the claim can hold;
whether equal lowered text also gives the same key in the persistent cache
(`~/.cache/defuqumat/jax`) I did not check. Replace the first test by a check
that can fail: the lowered text of `_every_k` on the silicon Hamiltonian (`.lower(...).as_text()`)
is equal on master and on the branch, or the eigenvalues and steps of a stored master run
are reproduced. A bit comparison runs both arms on the same kind of core
(`CLAUDE.local.md`, 2026-10-03).

### 4. Two proposed tests are miscalibrated: one cannot fail, the other fails a correct implementation

Plan: "Tests, all fast", bullets 2 and 4.

Bullet 2 asks that "a solve stopped by `max_iterations` with only buffers unsettled reports
0". With `settled = where(deciding, test, isfinite(previous))` a buffer row is unsettled only
at the solve before the loop (`previous` is `inf`, `davidson.py:924`) and settled at every
step after it, when the deciding rows are unsettled too. The state the test describes cannot
be reached. What can be tested is that the buffer rows are passive: after a converged solve
their residual is far above the bound while the returned count is 0, and the step count is
below that of the same block with every row tested.

Bullet 4 asks that the `jvp` of the first `nbnd` eigenvalues through `nbuffer = 4` agrees with
the one at `nbuffer = 0` to 1e-8, and that it fails when `tangent_width` returns `inf`. I ran
both halves of that on the silicon cell of `test_one_shot_solves_report.py` (2x2x2 mesh, eight
k-points, `ethr` 1e-10, `davidson_eigensolver_all(..., robust_retry=False)`, the tangent of a
scale of the local potential):

- With `tangent_width` patched to `inf` the eigenvalue tangent moved by 1.8e-2 (on values of
  about 0.69), and a density-like sum over the four valence bands moved by 0.15. So the guard
  has power. The reason is that the correction vectors are normalised, and their tangent grows
  as one over the residual, so the residual-sized term of the eigenvalue tangent is not small.
- The same tangent of the six lowest eigenvalues at a block of 8 against a block of 12 (every
  row tested, no buffer code) differed by 2.6e-7, and each was within 1.8e-7 and 8e-8 of a
  central difference with step 1e-4 (whose own error is about 1e-6). So the derivative of the
  approximate solver moves with the block size by much more than 1e-8, and a correct
  implementation would fail the test as written.

Correction: set the bound from a measurement of the two arms, about 1e-5 on this cell, which
still separates the `inf` failure by three orders of magnitude, or compare each arm with a
central difference. Note also that in the plan's design `ethr` on the buffer rows is never
`inf`, so the test guards against an implementation the plan does not propose; it is still
worth keeping as a guard on `tangent_width`'s slice.

The "guard fires" bullet has the same weakness in a milder form. At `ecutwfc = 25`, with no
cluster, four buffers already halve the steps (`stage_b1-25.json`, 38 to 17), so "the scalar
solve takes 1.5 times the steps" passes whether or not there is a cut. A guard for the
residual exit that fires by construction: hand the solver a loose `ethr` (1e-2), at which
`|Δe|` passes on the first step with a large residual, and an `exit_residual` from 1e-10.
Without the check the error against the dense `eigh` is large, with it the error is below
1e-10.

### 5. The acceptance table hardly tests the exit check

Plan: "Acceptance numbers".

I read each bound against the arm without the residual check, `N24+8 ... de` in
`stage_c1-40.json`. At `ethr` 4e-9 it reads 23 and 24 steps (bound 35), errors 3e-9 and 2e-9
(bound 4e-9); at 4e-13, 32 and 29 steps (bound 40), errors 1e-14 and 2e-14 (bound 1e-12). So
every row but one passes with the buffer alone. Only the leak row at the loose threshold
separates the arms: 2e-4 and 1e-4 without the check, 3e-5 and 1e-5 with it, against a bound of
1e-4. If the exit check were silently off, the table would still pass. Correction: add a row
that only the check can meet, the error at the loose threshold at most `ethr / 10` (4e-10),
which the `de` arm misses at both points and the `+ r` arm (5e-11, 2e-11) meets, and keep the
B = 4 Gamma point (4e-8 without the check, 2e-10 with it) as the false exit the check removes.

### 6. A small buffer can be worse than none, and the clamp can produce one

Plan: Decision 1 (the clamp `2 (nbnd + nbnd_buffer) <= space`).

`probe60.log`, `c1e-10-buf2-inf`: k-point 9 ends with 7 unsettled bands where the scalar arm
has 0. So the effect of a buffer is not monotone at small counts. The clamp also protects the
refusal at `_refuse_a_space_too_small` (`davidson.py:1248`) and not the solve: with
`nvecx = min(david * nbnd, space)` (`davidson.py:676`) and a tight space, every buffer row
takes one row of expansion room from the deciding bands, and the `DAVID_NDIM` note
(`davidson.py:140`) records that a smaller workspace moved a one-shot number (the bismuthene
Kramers pairs). The ultracell is the caller that sits there (P88, `4 nbnd > npw`).

Correction. Clamp so that `david * (nbnd + B) <= space`, and when the clamp leaves fewer than
about 4 buffers use 0, today's block. Say in the plan which callers this turns off (the
ultracell basis solve, any `nbnd` close to `space / 4`).

Also, `resolve_nbnd_buffer(asked, nbnd, hamiltonian)` is placed "after `band_count` and
before `for_bands`" (`nscf.py:229` and `:233`), where no Hamiltonian exists yet. The number
it needs is `npol * calculation.hamiltonian_npw` (`scf/driver.py:4959`), the value
`Hamiltonian.space` holds (`hamiltonian/operator.py:279`). On a band path cut by
`kset_blocks` that property is the whole list's floor, so every block gets the same `B` and
shares one compilation; the plan should say so, since a per-block `B` would compile once per
block.

### 7. The memory section misses three pieces

Plan: Decision 1, the paragraph on `keep_bands`, and Decision 4.

The slice to `nbnd` is cheapest inside the compiled solve, as a static slice of the
returned `evc` and energies when `nbuffer` is set. Then `Calculation.diagonalize` stacks
`W` and the peak stays at today's `2W` (`driver.py:7420`), instead of the plan's `2.25W`, the
streamed routes never move a buffer row to the host, and `keep_bands` is not needed. The
edge gap leaves as one more `(nk,)` output beside the step counts.

The second pass solves `nbnd + max(2B, B + 8)` bands, and nothing re-dials it.
`for_bands` (`driver.py:4987`) is called once with `nbnd + B`. On a card the band batch chosen
for 150 bands is not checked for 180. The second pass should go through `for_bands` at its
own count, and Phase 2's check before the step should use it too.

The exit check under `lax.cond` forms `evc`, `hevc` and the residual at the end of a step.
On the unbatched route that is two band blocks while the correction block is already
written, so it is probably not a new peak, but it is not in the plan's formula and nothing
measured it. The docstring of `davidson_eigensolver_all` records that XLA gave each branch of a
`cond` its own band block ("The guard is a Python branch and not a `lax.cond`"). Size it with
`tools/gpu/davidson_memory` before the exit check is on by default on a card.

For the record the plan should carry, the per-k-point Davidson working set from the
docstring's formula, `2.18 nvecx npwx + 4.2 nbnd npwx` complex numbers, at the handoff's
`npwx` of about 88k (181 x 140 x 88k x 16 B is the 35.7 GB that was killed at 33.5 GB):
2.2 GB at 120 bands, 2.7 GB at 150 (B = 30), 3.3 GB at 180 (the second pass). With one
k-point in flight on a CPU this fits a 32 GB node. A caller that keeps states on the whole-set
route holds `W = 16 nk nbnd npwx` B, 7.1 GB at 36 k-points and 140 bands, so `2W` against
`2.25W` is 14.2 against 16.0 GB.

### 8. The order of the steps moves every number twice

Plan: "The order of the work".

Step 2 turns the buffer on by default with the fraction `nbnd // 4`, and step 4, the 3x3
run, is what sets the fraction. If it changes to `nbnd // 8`, every fixed-density number in
the gate and in the 40 slow files moves a second time, and the Triton gate runs twice.

Correction. Land the solver and the workflow with the knob at 0 (opt-in, so no number
moves and the gate is unchanged), including the second pass and the result fields; run the
monolayer harness and the 3x3 sweep through the knob; then flip the default once, with the
fraction the sweep chose, and run the gate once. The sweep needs only the knob, as the
exit-probe needed only the solver.

### 9. The exit check is turned on by a list of exclusions, not of the tested cases

Plan: Decision 2, "The check is on only where it was measured or is tested".

`exit_residual_for` is described as returning `None` for half-sphere, spiral, own
preconditioner and single or mixed precision, and a number otherwise. That turns it on for
PAW, DFT+U, meta-GGA, `nspin = 2`, noncollinear magnetism and applied fields, none of which
is measured or tested in this plan. Correction: make it a list of what is on (norm-conserving
scalar, ultrasoft, spinor), or add the dense test for each regime it covers.

For the ultrasoft case, the eigenvalue bound holds for the residual in the `S^-1` norm, and
the plan measures the plain norm. The two differ by the smallest eigenvalue of `S`, which can
be below one. The dense ultrasoft test will show whether it matters, so it is enough to say so
in the docstring. Under half-sphere storage the solver already has the right norm,
`planes_norm2`, in `expansion`, so turning the check on there is a small step and not a
separate design.

### 10. "One check per call" is not what the measurement implies

Plan: Decision 2, "A healthy solve on the unbatched routes pays one check per call".

A healthy exit has `|r|^2` of about 0.2 to 1.2 Ry times `ethr` (`rmax` in `stage_b1-25.json`,
for example 4e-5 at `ethr` 4e-9), and the check asks for 0.01. So the first candidate exit of
a healthy solve almost always fails the check, and the check then runs on every one of the 2
to 6 extra steps the tables show. The cost is still small, a few `ritz` calls, but the plan
should state it as one check per step over the last few steps. On the named `vmap` axis the
`cond` can stay a real branch if its predicate is reduced over `axis_name`, the way
`_at_width` does it; that is worth doing before the cost on a card is measured.

### 11. The warning changes category and advice, and two tests read it

Plan: Decision 4 ("One `RuntimeWarning` per call") and "Files to change"
(`_say_what_did_not_converge` takes the residual).

`tests/unit/test_solvers.py:596` calls `_say_what_did_not_converge` with five positional
arguments and catches it with `pytest.warns(UserWarning)`. A `RuntimeWarning` is not a
`UserWarning`, so that test fails. `tests/unit/test_one_shot_solves_report.py` asserts the
text "took 2 Davidson steps" and "default budget is 100" on the topology and `k + q` solves,
and steps added over two passes change the first. The advice in the message
(`nscf.py:513`, "Loosen conv_thr ... before raising the iteration budget") is what this plan's
own measurement contradicts. Correction: keep `UserWarning`, keep the five positional
arguments and add the residual as a keyword, rewrite the advice to name `nbnd_buffer` first,
and list the two test files as changed in step 2.

### 12. The fast tests are not all fast by the gate's rule

Plan: "Tests, all fast".

The gate takes a test above about five seconds only when it is a number against `pw.x`,
`projwfc.x` or Elk (`.claude/skills/test-runs/SKILL.md`, the rule of 2026-09-14). A comparison
with a dense `eigh` is an identity. The new file builds three cells (silicon, an ultrasoft
cell, a spinor cell), each with an SCF and at least two Davidson compilations at new band
counts, so the ultrasoft and spinor tests and the `get_bands` tests are likely above five
seconds. Correction: keep the solver-level tests on a module-scoped silicon Hamiltonian at its
starting density (as `test_one_shot_solves_report.py` does, no SCF), measure the rest with
`--durations` and mark what is over the line `slow`. Three cells in one file also take the
`jax.clear_caches()` autouse fixture (`.claude/rules/memory-design.md`).
`test_startingwfc.py` in the list of files to rerun has two slow tests (lines 441 and 465), so
it runs with `-m "not slow"`.

The second-pass test says "`monkeypatch` the budget". `max_iterations` is bound when
`davidson_eigensolver_all` is defined, so patching `davidson.MAX_ITERATIONS` changes nothing;
the existing tests do it with `functools.partial(davidson_eigensolver_all,
max_iterations=2)` on `calculation.eigensolver`. Two blocks need `KSET_BLOCK_BYTES` patched as
`test_kset_blocks.py` does.

### 13. Plumbing the plan leaves unsaid

Plan: Decisions 4 and 5, "Files to change".

- The pooled route gathers `(local, steps, notcnv)` at `nscf.py:277`. The edge gap and the
  largest residual have to join that tuple, and with `verbose` each pool would print its own
  lines; print on rank 0.
- How the largest residual leaves the compiled unit is not said. It has to pass through
  `wanted` and the robust merge `zip(fast, robust)` (`davidson.py:1495`), as one more
  `(nk,)` output when the check is on.
- In the `kset_blocks` loop of `run_bands` the new per-k arrays are cut to `live` like the
  eigenvalues, or the padded repeats enter the counts.
- `davidson_iterations` on the SCF history is a mean per iteration (it read 9.0, 2.67, ... in
  my run); on `BandStructure` it would be per k-point. The same name for two things is worth
  a sentence in the docstring.
- `edge_gap` is a second gap across a cut beside `SCFResult.cut_gap`
  (`warn_about_a_cut_shell`, `driver.py:2059`, P147's "one arithmetic for every cut"). It is
  a different cut (the block edge, not the filling) and a Ritz upper bound, so it should not
  be read in the units of `cut_gap`. Say so where it is defined.

### 14. Decision 3 holds at the cutoff where it was in doubt

Plan: Decision 3 and "What was measured".

The plan's SCF evidence is from `ecutwfc` 25 and 40, where the cluster is far above the
block. At 60 Ry the cluster sits inside `nbnd = 24`, and `pw.x`'s own SCF there prints
"c_bands: N eigenvalues not converged" at seven iterations (`pwx/scf.summary`). So I ran this
code's SCF on the same input at 60 Ry (the input of `probe_top_bands.py`, branch code): it
converged in 11 iterations and 42 s, and `davidson_unconverged` is 0 at every iteration, with
mean steps 9.0, 2.7, 2.0, 2.0, 17.7, 7.7, 5.3, 5.0, 3.0, 5.3, 5.0. That number could have read
otherwise, so it supports the decision. Put it in the record beside the 25 and 40 Ry
histories. Two small facts the plan should also carry: `pw.x` at `nbnd` 32 and 40
(`b6n32.summary`, `b6n40.summary`) stops with "S matrix not positive definite", so a larger
block alone does not save `pw.x` on this cell; and the 40 Ry files hold Gamma and K only, not
four points.

### 15. The ultracell basis moves, and its slow files are not named

Plan: Decision 1 ("on by default for every caller") and "Tests" (the slow files).

`ultracell/driver.py:1499` solves the basis of the ultracell with `fixed_density_states`, and
the comment above its second, wider solve (`:1502` to `:1517`) records that changing the
Davidson subspace of that basis "left 3 of 13 bands unconverged at two k-points after 100 steps
and moved the tiled null from one iteration to seven" on the magnetic silicon cell. With the
buffer on by default this basis solve changes. The wider solve at `:1520` asks for `kept + 1`
bands, so band `kept + 1` stays a deciding row and that read is safe. Name the ultracell in the
record and list its slow files for the user: `tests/regression/test_ultracell.py`,
`test_ultracell_regimes.py`, `test_ultracell_augmented.py`, `test_ultracell_sts.py`,
`test_ultracell_stm.py` and `test_magnetic_ultracell_slow.py`.

### 16. Smaller points

- Differentiability. No fixed-density caller is differentiated through the solve today.
  `fixed_density_states` returns `np.asarray(eigenvalues)` on every route (`nscf.py:280`
  on the pooled one and the last line of the function), so it cannot be traced;
  `response/velocity.py:928` takes the states and builds the velocity operator on them, with
  no derivative through the solve; `response/effmass.py` differences eigenvalues on the
  host. The only differentiated solve is `scf/residual.py:387` and `:483`, which calls
  `diagonalize` directly and keeps `nbuffer = 0`. So the buffers and the second pass are
  outside every `jvp`, and the second pass, a Python branch on a host count, is safe. The
  residual norm under `jvp` meets `abs` and `sqrt` at a zero residual, which only feeds a
  comparison; comparing `sum(real(r * conj(r)))` against the squared bound avoids both and
  costs nothing.
- Degeneracy tolerances. `SPLIT_PER_ETHR` is 5 (`davidson.py`, above
  `resolve_degeneracy_tol`), and the plan's own table has a solve that reported itself converged
  10 `ethr` off (B = 0 and B = 4 at Gamma, 4e-8 at `ethr` 4e-9). Where the exit check is `None`
  the buffer alone carries the promise: with B = 8 the error is 3e-9 and 2e-9 at that
  threshold, inside one `ethr`, on this one cell. So "the promise is better kept" holds for
  B >= 8 as measured, and not for a clamped B of 4 or less, which is one more reason for the
  floor of finding 6.
- Spirals and spin channels. On a spiral, `SpinorHamiltonian.space` is twice the smallest
  sphere over both components (`hamiltonian/noncollinear.py:199`), a lower bound, so the clamp
  is safe there. At `nspin = 2` each channel has its own Hamiltonian on the same spheres, so
  `B` is the same for both and the new per-k arrays are `(2, nk)` as the plan says. The streamed
  loop and the second pass run per channel. Nothing more to change.
- `residual_threshold` is used by two test files (`test_solvers.py`,
  `test_davidson_collapse_projection.py`), not three.
- `tangent_width` reads `ethr[:nbnd - nbuffer]` only for a vector; a direct call with a
  scalar `ethr` reaches the scalar branch and must not be sliced.
- The 3x3 time estimate rests on "20 points at 100 steps each ended inside 12 h". The handoff
  says the first chunk finished and that it is not known how many others did, so 36 min a
  solve is an upper bound, which is how the plan uses it.

## Code claims of the plan that hold

- The solver signature: `return_steps` and `return_finite` are keyword-only and last on
  `_every_k`, with the note about `tools/gpu` lowering by position (`davidson.py:1175`);
  `indices` is keyword-only too. Both `static_argnames` lists exist, on `_every_k` and
  `_every_k_donating`.
- The `nvecx` cap, `min(david * nbnd, space)` (`davidson.py:676`), and the two thresholds of
  `_refuse_a_space_too_small` (`nbnd > space` and `2 nbnd > space`, `davidson.py:1248`).
- `tangent_width` (`davidson.py:235`): a vector is read as already scaled, `max(max(ethr),
  1e-5)`, and every production solve takes the vector branch.
- The per-band threshold is broadcast to `(nk, nbnd)` on the host in
  `davidson_eigensolver_all`, so it is sized by the solved count.
- `Calculation.for_bands` returns `self` on a CPU and for a count no larger than the SCF's
  (`driver.py:4987`).
- The existing `residual_threshold` branch adds `s_correction` under `has_overlap`, and the
  half-sphere route has its own norm (`planes_norm2` in `expansion`).
- `get_bands` reads the cached ground state through `_ground_state` and does not rerun the SCF.
- `magnetic/fold.py` has its own buffer of 4 at `buffer_ethr = 1e-5`, with its residual test on
  the returned bands only (`fold.py:217` to `:229`).
- `verbose` is in `SHARED_OPTIONS` and not in `SCF_ONLY_OPTIONS`, so it reaches `run_bands`
  once that function names it; no notebook or guide page builds a calculator with
  `verbose=True`, so no export changes.

## What I could not verify

The gate time of the new tests (finding 12) is an estimate from the cells they build, not a
`--durations` run. Whether equal lowered text gives the same key in the persistent compile
cache (finding 3) was not checked. The block-size dependence of the derivative (finding 4) was
measured with every row tested, not with passive buffers, which do not exist yet. The memory of the exit check inside `lax.cond` (finding 7) is read from the
code and was not compiled. Whether a warm second pass beats a cold one (finding 2) is a
measurement still to make.
