# A fixed-density solve that does not stall: buffer bands, a residual check and a second pass

Written 2026-12-01 at master `0ca3b5e5`. The design was decided by a Fable agent, on the
user's request that robustness comes first. The implementation is for an Opus agent. The plan
has had no second read yet. The second read goes to an Opus agent that is given the code and
the probe files, and not the conclusions of this file.

The question is why `Calculator.get_bands` spent 12 h on the 27-atom NbSe2 3x3 cell
(`notes/HANDOFF-nbse2-3x3-bands.local.md`) and how to make the solve it shares with NSCF, DOS
and the consumers that keep the states converge without tuning. The memory failure of the same
report is `plans/memory-management.md` Phase 1 and is not planned here.

## What was measured for this plan

Two sets of numbers exist. The first is the session's probe at `ecutwfc = 60`
(`notes/bands-buffer/probe_top_bands.json`, `probe60.log`), whose reference is another Davidson
run. The second was taken for this plan against a dense `eigh` of the same Hamiltonian, which
shares no machinery with Davidson. Its files are in `notes/bands-buffer/exit-probe/`:
`make_proto.py` writes a copy of `solvers/davidson.py` with the two changes proposed below,
`stage_a.py` runs the SCF and the dense reference, `stage_b.py` runs the arms, and the
`stage_*.json` files hold every number quoted here. Each run took 2 to 3 min under the 4 GB cap
of `tools/local/py1.sh`.

The cell is monolayer 1H-NbSe2 (3 atoms, 25 electrons, SG15, 18 A of vacuum, the SCF on a
3x3x1 mesh at `conv_thr = 1e-10`), at `ecutwfc` 25 and 40, at four points of the path
($\Gamma$, the middle of $\Gamma$M, M and K). The two thresholds are `ethr` $= 4\times10^{-9}$
and $4\times10^{-13}$ Ry, from `conv_thr` 1e-6 and 1e-10.

**The states that stall the solve are not vacuum states.** They are a flat cluster of 10 states
per cell. At $\Gamma$ their degeneracies are 2, 2, 1, 1, 2, 2, which is the pattern of a $d$
shell on each of the two Se atoms. The dense spectrum has no such states below 1.5 Ry at
`ecutwfc = 25`, has them at 0.672 to 0.685 Ry at `ecutwfc = 40`, and the Davidson runs at
`ecutwfc = 60` have them at 0.375 to 0.386 Ry, flat over the whole path. A physical band does
not fall by 0.3 Ry between 40 and 60 Ry of cutoff. `pw.x` has the same states: its `paro` run
at `ecutwfc = 60` gives bands 19 to 24 at $\Gamma$ at 4.9688, 5.1012, 5.1012, 5.1586, 5.2165
and 5.2165 eV, which is 0.36520, 0.37493, 0.37493, 0.37915, 0.38341 and 0.38341 Ry, against
0.3652, 0.3749, 0.3749, 0.3792, 0.3834 and 0.3834 Ry here, and the seven flat values of the
third path point agree in the same way. So the states belong to the Hamiltonian of these
datasets in both codes and are not an error of this one. What they are is a reading and was not
measured: a strongly localized state with most of its weight at large $G$, most likely a ghost
state of the SG15 Se dataset. That `david` and `cg` of `pw.x` fail because of them is also a
reading, from the fact that both stop at the bands where the cluster sits. In the 3x3 cell
at `ecutwfc = 60` the cluster holds 90 states and starts near band 154, so `nbnd` 120 or 140
ends below it. The 3x3 failure is then the general mechanism (a block that ends inside a dense
set of bands), and the monolayer is only a model of it.

**The stall reproduces at `ecutwfc = 40` and the dense reference confirms the cure.** At K,
`nbnd = 24` ends with 4 states inside the cluster and 6 above. The columns are the Davidson
steps at $\Gamma$ and at K, the unsettled bands at K, and the largest error of the 24 returned
eigenvalues against the dense `eigh`. B is the number of buffer bands. "$|\Delta e|$" is today's
test and "+ r" adds the residual check of the next section with $E_0 = 0.1$ Ry.

| arm, `ethr` $4\times10^{-9}$ | steps $\Gamma$, K | unsettled at K | error $\Gamma$, K (Ry) |
|---|---|---|---|
| B = 0, $|\Delta e|$ (today) | 52, 100 | 3 | 4e-8, 6e-5 |
| B = 2, $|\Delta e|$ | 40, 65 | 0 | 1e-9, 3e-9 |
| B = 4, $|\Delta e|$ | 33, 50 | 0 | 4e-8, 1e-9 |
| B = 4, + r | 41, 53 | 0 | 2e-10, 5e-10 |
| B = 8, $|\Delta e|$ | 23, 24 | 0 | 3e-9, 2e-9 |
| B = 8, + r | 26, 27 | 0 | 9e-11, 2e-10 |
| B = 8, + r with $E_0 = 0.01$ | 29, 29 | 0 | 5e-11, 2e-11 |
| B = 16, + r | 17, 23 | 0 | 4e-11, 1e-10 |

| arm, `ethr` $4\times10^{-13}$ | steps $\Gamma$, K | unsettled at K | error $\Gamma$, K (Ry) |
|---|---|---|---|
| B = 0, $|\Delta e|$ (today) | 74, 100 | 4 | 2e-12, 4e-4 |
| B = 2, $|\Delta e|$ | 64, 100 | 2 | 3e-13, 2e-12 |
| B = 4, $|\Delta e|$ | 50, 65 | 0 | 3e-14, 3e-11 |
| B = 4, + r | 51, 83 | 0 | 2e-14, 1e-11 |
| B = 8, $|\Delta e|$ | 32, 29 | 0 | 1e-14, 2e-14 |
| B = 8, + r with $E_0 = 0.01$ | 33, 31 | 0 | 1e-14, 2e-14 |
| B = 8 held to $10^{-5}$, $|\Delta e|$ | 37, 44 | 0 | 3e-13, 1e-9 |
| B = 16, + r | 21, 25 | 0 | 1e-14, 3e-14 |

Three facts follow. With 8 buffers on 24 bands the solve is converged for real: 1e-14 Ry against
the dense reference at the tight threshold, in 29 to 32 steps where today's solve stops at 100
with an error of 4e-4 Ry. A solve that reports itself converged can still be wrong by 10
`ethr` (B = 0 and B = 4 at $\Gamma$, 4e-8 Ry), and the states are worse than the eigenvalues:
the weight of a returned state outside its exact eigenspace has an amplitude of 1e-3 there, and
0.2 to 0.6 for the unsettled solves. And the tight threshold costs little once the buffer is in
(32 against 23 steps), so the inherited `conv_thr` is not what breaks the solve.

At `ecutwfc = 25`, where the cluster is absent, every arm converges and nothing stalls
(`stage_b1-25.json`). Four buffers still halve the steps: 38, 29, 29, 27 become 17, 16, 17, 16
on 16 bands, and 46, 38, 40, 40 become 23, 23, 24, 21 at the tight threshold. So a buffer pays
for itself on a healthy solve as well. On a healthy exit the residual obeys
$|r|^2 \approx 0.4\ \mathrm{Ry} \times$ `ethr` at both thresholds (4e-5 and 4e-7), which is what
sets the scale $E_0$ below.

The SCF did not stall in any probe. Its history at `nbnd = 24` reads at most 8.3 mean Davidson
steps an iteration at `ecutwfc = 25`, and 14.0 and 10.3 at iterations 5 and 6 at
`ecutwfc = 40`, with no unsettled band at any iteration.

## Decision 1: buffer bands, on by default

A fixed-density solve asks Davidson for `nbnd + nbnd_buffer` bands and returns the first
`nbnd`. The top bands of a Davidson block converge at a rate set by the gap to the first state
outside the block, so the cure is to move the edge of the block away from the bands the caller
reads. This is what a `pw.x` user does by hand when asking for more `nbnd` than needed, and it
is ABINIT's `nbdbuf`.

**It is on by default for every caller of `fixed_density_states` and `fixed_density_bands`.**
These are bands, NSCF, DOS and the 16 other modules that call them (projections, STM,
transport, optics and the rest). The solve is shared, and so is the failure. The buffer is only
a larger block, so it is on in every regime the solve runs in (ultrasoft, PAW, spinors,
spirals, half-sphere storage).

**The count is `nbnd_buffer = max(8, nbnd // 4)`**, then clamped so that
`2 (nbnd + nbnd_buffer) <= hamiltonian.space`. At `nbnd = 24` this is the measured B = 8. The
count follows `nbnd` because the level spacing at the top of the block goes as one over the
size of the cell, so a fixed energy window above the block needs a fixed fraction of the bands.
At `nbnd` 120 and 140 the rule gives 30 and 35. The fraction is the one number of this plan
that the monolayer cannot set. The run that sets it is in "The run on the 3x3 cell".

**A buffer band is passive.** It is corrected once, at the first step, and after that it stays
in the subspace as a Ritz vector and is never tested. This is the arm measured as "inf".
Holding the buffers to $\max(5\,$`ethr`$, 10^{-5})$ costs the same steps within 15 per cent,
and it gave the one false exit of the tight table (1e-9 Ry at K), because the extra corrections
fill the subspace and force more collapses.

**The solver takes a static keyword `nbuffer: int = 0`**, keyword-only and last, on
`davidson_eigensolver`, `_every_k` (and in the `static_argnames` of both `_every_k` and
`_every_k_donating`) and `davidson_eigensolver_all`. The last `nbuffer` of the `nbnd` rows are
the buffers. Inside `solve`, with `deciding = arange(nbnd) < nbnd - nbuffer`, the flag is
`settled = where(deciding, test, isfinite(previous))`. Three things must hold. The carried
`notcnv` stays the count over all rows, since it sizes the expansion block, the collapse test
and the `active` mask. The count returned with `return_steps` is over the deciding rows.
`tangent_width` reads `ethr[:nbnd - nbuffer]`, so a buffer can never set `eta`. Every new line
sits under `if nbuffer:`, so with `nbuffer = 0` the traced program is the one of today. A
threshold of `inf` on the buffer rows is not used: it gives the same steps, and it sets
`eta = inf` and silently zeroes the tangent of a differentiated solve.

**The knob is `nbnd_buffer`**, an `int`, with `None` for the rule and 0 for today's block. It
joins `SHARED_OPTIONS` and is forwarded by name to `run_bands`, `run_nscf` and `run_dos`. The
other consumers do not name it, so they take the rule, and only `DEFUQUMAT_NBND_BUFFER` moves
it for them. A per-call `nbnd_buffer` or `conv_thr` does not rerun the SCF: `get_bands` reads
the cached ground state (`_ground_state`) and passes its options to `run_bands` only.

**What the caller gets is unchanged in shape**, the first `nbnd` eigenvalues and states.
`Calculation.for_bands` is called with `nbnd + nbnd_buffer`, so the dials are sized for the
solved block, and so is the Davidson working set $2.18\,n_{vecx} n_{pwx} + 4.2\,n_{bnd} n_{pwx}$
(25 per cent more). `_refuse_a_space_too_small` is checked on the caller's `nbnd` first, so the
clamp can never turn a request that runs today into a refusal. Any size function of this solve
takes `nbnd + nbnd_buffer`: the ones in `sizing.py`, and the check before the step of Phase 2
of `plans/memory-management.md`.

**The memory of a caller that keeps the states rises on the whole-set route, and the number
is this.** Let $W = 16\, n_k\, n_{bnd}\, n_{pwx}$ bytes be the kept store (times `nspin` and
`npol`) and $f$ the buffer fraction, 0.25. By the shapes (not measured), today the peak is
$2W$, at the `jnp.stack` of `Calculation.diagonalize`. With the buffer the stack would hold $2(1+f)W = 2.5W$. So
`diagonalize` takes a `keep_bands` keyword and slices each channel to `nbnd` before the stack,
dropping the unsliced block first. The peak is then $(1+f)W + W = 2.25W$. On the streamed
routes the slice is per chunk and the store never holds a buffer row, so the peak is $W$ plus
one chunk, as today.

**A multiplet cut by the returned set is cut today as well, at the same place.** What is new is
a number that says so: `edge_gap`, the first buffer eigenvalue minus the last returned one, per
k-point. The buffer value is a Ritz value and so an upper bound, meaning that a small
`edge_gap` proves a cut multiplet and a large one does not prove its absence. No consumer reads
it in this plan. `ethr` on the results and `resolve_degeneracy_tol` keep their meaning, and the
promise on the returned bands is better kept than today.

## Decision 2: the exit is checked with the residual; the threshold rule stays

The test on $|\Delta e|$ passes early when a band converges slowly, because the change per step
is then smaller than the error. The residual does not have this defect: an exact eigenvalue
lies within $|r|$ of the Ritz value, and within $|r|^2/\mathrm{gap}$ when the gap to the
unsolved spectrum is known.

**A returned band is settled when $|\Delta e| <$ `ethr` and
$|r| < \sqrt{\texttt{ethr} \times E_0}$, with $E_0 = 0.01$ Ry**, where $r = (H - eS)\psi$. The
eigenvalue error is then below `ethr` for any band at least $E_0$ away from the unsolved
spectrum, and below `ethr` $\times E_0/\mathrm{gap}$ otherwise. $E_0 = 0.01$ asks for a residual
6 times below that of a healthy exit. Against $E_0 = 0.1$ it costs 2 to 3 more steps in the
tables above, and it gives errors 2 to 10 times smaller. At the floor `ethr` $= 10^{-13}$ the
bound is 3e-8, far above the round-off of a residual.

**The residual is evaluated only at a candidate exit.** When every deciding band passes
$|\Delta e|$, the residual norms are formed (one call of `ritz`) under a `lax.cond`, and a band
that fails is marked unsettled and corrected again. A healthy solve on the unbatched routes
pays one check per call. Under a `vmap` over k the `cond` is a `select` and the check costs one
`ritz` per step, the same rule as `refresh`.

**The solver takes a traced keyword `exit_residual`** (a scalar, or `None` for no check and no
added operation), keyword-only and last, beside `nbuffer`. The existing `residual_threshold`
keeps its meaning (tested at every step), since `magnetic/fold.py` and three test files are
written against it.

**The check is on only where it was measured or is tested in this plan.** The probe ran a
norm-conserving scalar Hamiltonian on the whole sphere. The plan adds one fast test against
the dense reference for an ultrasoft dataset (the residual then needs `s_correction`, as the
existing `residual_threshold` code has it) and one for a spinor, and the check is on for these
three. It is `None` under half-sphere storage (`gamma_only`, whose norm is the planes' one), on
a spiral, for an operator with its own `precondition` (the orbital-field route), and under
`band_precision = 'single'` or `'mixed'`, where $\sqrt{\texttt{ethr}\,E_0}$ is within a factor
10 of the float32 residual floor. One function, `exit_residual_for(calculation, ethr)`, holds
this list. The SCF passes `None`.

**The threshold rule is unchanged.** `fixed_density_ethr` stays `setup.f90`'s, and `get_bands`
keeps taking `conv_thr` from the calculator, as `pw.x` does. The reason is the measurement:
with the buffer the tight threshold costs 32 against 23 steps, so the inherited value is not
the cause of the stall, and a second default would move every fixed-density number in the suite
for no gain in robustness. The guide says in one sentence that `get_bands(conv_thr=1e-6)` is
enough for a band plot.

## Decision 3: the SCF is not changed

The SCF of the 3x3 cell converged in 22 iterations, and no probe shows an SCF iteration with an
unsettled band. Its empty bands are already held at $\max(5\,$`ethr`$, 10^{-5})$. So there is no
measured failure to cure, and a change would move validated numbers for nothing.

What this plan does to the SCF is nothing, by construction: `nbuffer` and `exit_residual` are
static and off for it, so its executable is the same program. The check is in "Tests".

The condition to reopen it is a number: an SCF iteration of the 3x3 cell whose largest step
count is 100 with unsettled bands (`history[i]['davidson_unconverged'] > 0`), read in the run
below. The cure would then be the same flag, with the trailing empty bands as the buffer. The
held patch of audit 2026-11-20b #9 (QE's exit with up to five stragglers) is a different choice
and stays held.

## Decision 4: one loop of 100 steps, then one second pass with a larger buffer

A re-entry with a fresh subspace is not added. `pw.x` has exactly that (six calls of 20 steps),
and on this case it stops with "too many bands are not converged" at the first k-point at
`nbnd` 24 and 28. What cures the stall in the tables is the size of the buffer: B = 2 fails at
100 steps where B = 8 converges in 29.

**A k-point that ends the first pass with unsettled returned bands is solved again, once.** The
second pass starts from fresh random vectors with `max(2 B, B + 8)` buffers, clamped as before.
It is done per chunk, right after the chunk returns, through `indices=`. Its steps are added to
the count of that k-point.

**After the second pass the call warns and records, and does not raise.** One `RuntimeWarning`
per call (not per block) names the number of k-points, the worst count, the largest residual
and both knobs, and the counts are on the result. A band structure that took hours is returned
with its flag.

**The consumers that keep the states get the same warning and no flag**, since
`fixed_density_states` returns a tuple. Whether each of them should refuse unsettled states is
a follow-up, one decision per consumer, listed in "What is left open".

## Decision 5: what the result says, and a line per chunk

`BandStructure` and `NSCFResult` gain four fields, `None` by default: `davidson_iterations` and
`davidson_unconverged` (the names of the SCF history; `(nk,)`, or `(2, nk)` for `nspin = 2`),
`nbnd_buffer` (the count used) and `edge_gap` (Ry, same shape). A property `converged` is true
when no band is unsettled.

`verbose` (already a shared option, default `False`) is taken by `run_bands`, `run_nscf` and
`run_dos`. With it, each chunk prints one line in `pw.x`'s form, and the call ends with
`pw.x`'s summary line:

```
     Computing kpt #:    20 of   181  total time     412.3 s  avg # of iterations = 23.4, max 29
     ethr =  4.40E-13,  avg # of iterations = 23.6
```

The line is printed where a host loop over chunks exists: `_stream_from_scratch` (which Phase 1
of the memory plan makes the route of every eigenvalue-only solve) and the `kset_blocks` loop
of `run_bands`. The whole-set route prints the summary only. Nothing is printed without
`verbose`, so no notebook export changes.

## Files to change

- `defuqumat/solvers/davidson.py`: `nbuffer` and `exit_residual` in the three functions and
  the two `static_argnames`; `exit_residual_threshold(ethr)` with `EXIT_RESIDUAL_ENERGY = 1e-2`;
  the module docstring, the `MAX_ITERATIONS` docstring (the second pass) and
  `RESIDUAL_THRESHOLD`'s (how the two residual tests differ).
- `defuqumat/scf/driver.py`: `Calculation.diagonalize` forwards the two keywords and takes
  `keep_bands` (the slice before the stack of Decision 1); nothing else.
- `defuqumat/scf/streaming.py`: `_stream_from_scratch`, `stream_eigenvalues` and
  `stream_states` take `nbuffer`, `exit_residual` and a `progress` callable; they store
  `states[:, :nbnd]` and `energies[:, :nbnd]` per chunk, so the buffer rows never reach the host
  store; the second pass lives here.
- `defuqumat/sizing.py`: every estimate of a fixed-density solve takes `nbnd + nbnd_buffer`.
- `defuqumat/workflows/nscf.py`: `resolve_nbnd_buffer(asked, nbnd, hamiltonian)`;
  `exit_residual_for(calculation, ethr)`; a new
  `fixed_density_solve` that returns a dataclass (calculation, system, eigenvalues, states,
  steps, unsettled, edge gap, buffer count), with `fixed_density_states` and
  `fixed_density_bands` as thin wrappers that return the tuples of today; the buffer goes in
  after `band_count` and before `for_bands`, so the pooled, streamed and whole-set routes all
  see it; `_say_what_did_not_converge` takes the residual and is called once per call;
  `NSCFResult` and `run_nscf`.
- `defuqumat/workflows/bands.py`: the fields, the keywords, and one warning for all blocks of
  the `kset_blocks` loop. `defuqumat/workflows/dos.py`: forwards the keywords to `run_nscf`.
- `defuqumat/calculator.py`: `"nbnd_buffer"` in `SHARED_OPTIONS`.
- The record: `PLAN.md` section 3 under the next free phase number (P222 today) with the
  tables above, `README.md` (no new row; the
  bands row keeps its ticks), `docs/guide/bands.md` and `docs/guide/dos.md` (one short section
  on `nbnd_buffer`, the two result fields and `verbose`, with an executed snippet, and the
  ghost cluster in the "Limits" note), `PERFORMANCE.md` (the pair below), and
  `.claude/skills/trap-check/traps.md` if the second read finds a new trap.

This plan and Phase 1 of `plans/memory-management.md` both edit `fixed_density_states` and
`_stream_from_scratch`. Phase 1 lands first. The slice to `nbnd` is then inside the chunk walk
and no stacked array ever holds a buffer row. The whole-set route that remains (a caller that
keeps the states on a device store) has the peak of $2.25W$ written in Decision 1.

Callers that reach the solver without `fixed_density_states` keep `nbuffer = 0` in this plan:
`workflows/topology.py`, `response/phononq.py`, `response/electrostriction.py`,
`scf/residual.py`, `workflows/landau_ultracell.py`, `magnetic/blochgrid.py`. `magnetic/fold.py`
has its own buffer of 4 and stays as it is.

## The order of the work

1. **The solver, off by default.** The two keywords and their plumbing, with every default
   leaving today's program. Acceptance: the solver tests below and the named fast files, one
   file at a time through `tools/local/py1.sh`, with no test changed.
2. **The workflow, on by default.** `resolve_nbnd_buffer`, `fixed_density_solve`, the slicing,
   the result fields, the single warning, `verbose`. Acceptance: the harness numbers below, the
   named fast files here, and the fast gate (`tools/test-fast.sh`) as a job on Triton that the
   user submits, since a whole suite does not run on this workstation (the rule of
   2026-11-15; the `remote-runs` skill has the recipe and the five expected environment
   failures). Every test of the gate that moves is listed with its old and new value and its
   own `conv_thr`; a bound is loosened only if the old value was outside the promise of that
   `conv_thr` (the trap "a test asserting a tolerance its own `conv_thr` does not deliver").
3. **The second pass.**
4. **The run on the 3x3 cell**, submitted by the user, and the record.

A second read by an Opus agent comes after step 1 (the solver diff and the probe files) and
after step 3.

## Tests, all fast

New file `tests/unit/test_fixed_density_buffer.py`, on two-atom silicon at `ecutwfc = 12`
(180 plane waves) with `tests/exact_reference.py` as the reference. Two of its tests run a
second regime, on the smallest ultrasoft cell and the smallest spinor cell the fast suite
already converges, and they are what turns the exit check on there:

- `nbuffer = 0`, `exit_residual = None` gives eigenvalues and steps bit-identical to a call
  without the keywords.
- With `nbuffer = 4` the first `nbnd` eigenvalues agree with the dense ones to `ethr`, and the
  returned count of unsettled bands ignores a buffer row (a solve stopped by `max_iterations`
  with only buffers unsettled reports 0).
- The guard fires: a k-point a little off $\Gamma$ (start from `(0.02, 0, 0)` in crystal units)
  where `nbnd` cuts the split triplet. The scalar solve must take at least 1.5 times the steps
  of the buffered one, or report an error above `ethr` that the residual check removes. If the
  first choice of k and `nbnd` shows neither, the implementer scans a few and keeps the one
  that does; a test in which both arms pass has no power and is not kept.
- A forward-mode derivative (`jax.jvp`, as `scf/residual.py` takes it) of the first `nbnd`
  eigenvalues with respect to a scale of the local potential, through a solve with
  `nbuffer = 4`, agrees with the same derivative at `nbuffer = 0` to 1e-8. This shows that a
  buffer row does not reach `eta`. The test must fail when `tangent_width` is handed the whole
  row with `inf` on the buffers, and the implementer checks that it does.
- `get_bands` returns `(nk, nbnd)` whatever `nbnd_buffer` is, with the four fields filled. With
  `nbnd_buffer = 0` and `EXIT_RESIDUAL_ENERGY` patched to `None` it reproduces the eigenvalues
  of master to the bit, which is the way back if a number has to be compared with an old run.
- The second pass: `monkeypatch` the budget to a value the first pass cannot meet and check
  that the k-point is solved again, that the steps add, and that one warning is raised for two
  blocks.
- `get_bands(verbose=True)` prints the line (captured), and prints nothing without it.
- Ultrasoft and spinor, one test each: with the buffer and the exit check the first `nbnd`
  eigenvalues agree with the dense generalised `eigh` to `ethr`, and the residual formed
  outside the solver from `apply_projected` and `s_correction` is below the bound.
- `exit_residual_for` returns `None` for a half-sphere calculation, a spiral and a single
  precision band side, and a number for the three tested regimes.

Existing fast files that must pass unchanged: `tests/unit/test_davidson_one_executable.py`,
`test_solvers.py` (its stand-ins of `_every_k` need `**_others`),
`test_empty_band_threshold.py`, `test_davidson_collapse_projection.py`,
`test_gamma_davidson_real.py`, `test_startingwfc.py`, `test_degeneracy_tolerance.py`, and the
SCF totals of the benchmark cells in the gate, to the bit.

The harness that is not a test: `notes/bands-buffer/exit-probe/` rerun on the package's own
solver (no prototype copy), one run at a time through `tools/local/py1.sh`, about 3 min each.

Slow tests are not run. 40 slow test files call a fixed-density route (`grep -rlE
"get_bands|get_nscf|get_dos|run_bands|run_nscf|run_dos|fixed_density_(states|bands)" tests`,
then those with a `slow` mark). Their eigenvalues move by up to the error of today's solve,
since the start vectors and the exit change. The tables put that error at 10 `ethr` for a solve
that reported itself converged and at 1e-4 Ry for one that did not, so a slow test with a bound
at its own `ethr` can fail, and a failure there is to be read before the bound is touched. The
record lists the files for the user to run.

## Acceptance numbers

On the monolayer at `ecutwfc = 40`, `nbnd = 24`, at $\Gamma$ and K, with the default buffer
(8) and the residual check, against the dense `eigh`:

| quantity | today | required |
|---|---|---|
| steps at K, `ethr` $4\times10^{-9}$ | 100, 3 unsettled | at most 35, 0 unsettled |
| steps at K, `ethr` $4\times10^{-13}$ | 100, 4 unsettled | at most 40, 0 unsettled |
| error of the 24 eigenvalues, `ethr` $4\times10^{-9}$ | 6e-5 Ry | at most 4e-9 Ry |
| error of the 24 eigenvalues, `ethr` $4\times10^{-13}$ | 4e-4 Ry | at most 1e-12 Ry |
| weight of a state outside its eigenspace (amplitude) | 0.2 to 0.6 | at most 1e-4 |
| `nbnd_buffer = 2`, `ethr` $4\times10^{-13}$, K | 100, 2 unsettled | converged by the second pass |

At `ecutwfc = 60` on the 12-point path of `probe_top_bands.py` the mean steps must be at most
30 at both thresholds (the passive arm read 19.2 and 23.4 without the residual check, which adds
2 to 6 steps at `ecutwfc = 40`) with no unsettled band, where today
reads 68.4 and 99.6. At `ecutwfc = 25` the steps with the default buffer must be below those of
`nbnd_buffer = 0` at every point.

The pair for `PERFORMANCE.md` is not a timing against `pw.x`, because `pw.x` does not finish:
`david` and `cg` stop at the first k-point, and `paro` finishes with 128.8 iterations on
average (`notes/bands-buffer/pwx/`). The entry records that, and the wall time of `get_bands`
with and without the buffer on the same path (68 s against 118 s at `conv_thr = 1e-6` in the
session's probe).

## The run on the 3x3 cell

The fraction in the buffer rule and the three open questions below need the 27-atom cell. The
implementer writes `notes/bands-buffer/sweep_3x3.py` and proposes the `sbatch` line; the user
submits it (Triton, the run folder of the handoff, from the SCF checkpoint, 8 CPUs, or D22).

- Three path points ($\Gamma$, one inside $\Gamma$M, K), `nbnd = 120`.
- `nbnd_buffer` 30, 15, 8 in this order, at `conv_thr` 1e-6 and 1e-9, so 18 solves, then
  `nbnd_buffer = 0` at one point at both thresholds. Each solve prints its line as it ends
  (steps, unsettled, largest residual, seconds), so that a job that runs out of time still
  leaves the numbers that matter most.
- The SCF history of the cell (`davidson_iterations`, `davidson_unconverged` per iteration).

How to read it. If 15 buffers give steps within 1.2 times those of 30 at both thresholds, the
rule becomes `max(8, nbnd // 8)`. If 30 still leaves a solve at the budget, the fraction goes
up and the second pass is the net. If a solve at `conv_thr = 1e-9` sits at the budget with
residuals already below the bound, the stall is round-off in the $|\Delta e|$ test at
`ethr` $= 4.4\times10^{-13}$, and the cure is a floor under the fixed-density `ethr`, a
separate decision for the user. The size of the job follows from the handoff: 20 points at 100
steps each ended inside 12 h, so a solve of 120 bands at the budget takes at most 36 min on 8
CPUs. At about 30 steps and 25 per cent more bands the 18 buffered solves take about 4 h, the
two solves without a buffer at most 72 min more, and the worst case (every solve at the budget)
is about 15 h. A request of 12 h covers the expected case with a margin of two.

## What is left open

- The numbers of the 3x3 cell: none was measured here. That its failure is a block ending
  inside the folded Nb $d$ bands is an inference from the band count.
- The outcome of job 21979926 (`conv_thr = 1e-6`, no buffer).
- What the flat cluster is. Measured: 10 states per cell, the degeneracies of a $d$ shell on
  each Se atom, a fall of 0.3 Ry between 40 and 60 Ry of cutoff, and the same eigenvalues in
  `pw.x` at `ecutwfc = 60`. Not measured: that it is a ghost state of the Se dataset. A band
  structure with another Se dataset, or the logarithmic derivative of this one, would settle
  it. The fall with the cutoff was read in this code only (the `pw.x` runs are all at 60 Ry).
  If the reading holds, the bands of this cell above about 0.37 Ry at `ecutwfc = 60` are not
  converged in the cutoff, and a production `nbnd` is better ended below band 18 per formula
  unit; this is a suggestion to check and not a result.
- The exit check under half-sphere storage, on a spiral, on the orbital-field operator and in
  single precision. It is off there until each has a test against a dense reference.
- Whether the residual check at every step (the existing `residual_threshold`) takes fewer
  applications of $H$ than the check at the exit. Only the second was measured.
- The cost of the exit check on a card, where it runs at every step.
- Whether each of the consumers that keep the states should refuse a k-point that is still
  unsettled after the second pass.
- `fixed_density_ethr` does not read `Calculation.ethr_floor`, so under `band_precision =
  'single'` a fixed-density solve can be asked for a threshold below the float32 floor. Not
  changed here.
