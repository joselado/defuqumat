# Stage 2, the second read of the code (2026-11-30)

This note is the review of the Stage 2 code by a second model. The diff is
`git diff bb11a32e..HEAD -- defuqumat tests` at `8d546987`. The package did not change after
`6bb6dc04`, the commit the D22 numbers were measured at. The review read the code against
`DESIGN.md` and against `CONVENTIONS.md` of Stage 1, and it computed the points it doubted.
`RECORD.md` was read only after the findings were formed, and its claims are checked in the
last section.

The functional is implemented as designed, and no bug was found in it. The channel of an
atom whose majority is down, the index order of $\Gamma$, the potential
$\lambda (w - t)\,\Gamma$ added once and symmetric, the total without the penalty, the sign
of the slope and the guard on the target direction are right, each on a check that could
have failed. What the review found is of another kind. The verdict `'held'` says less than
its name. One arm of check 11 cannot fail, and nothing in the stage runs an SCF in which a
group does real work under an active penalty. The collinear card was lifted with no SCF
behind it. One number of the record, the residual of the identity between $\lambda = 1$
and 4 Ry, is not explained by the cause the record offers. The rest is about asserts that
cannot fail and about bounds.

## How the review was run

No SCF and no slow test was run. The scripts are in `review_checks/`, each run from the
worktree root as
`PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage2/review_checks/<script>`. The
ones that import the package print `defuqumat.__file__` first, and it was the worktree's.

- `a_guard_brute_force.py`: `require_kept_targets` against `NsSymmetry.apply` on every
  subgroup of FeO and of the cell "pair" under `use_spinflip`.
- `b_card_rows.py`: every card label of $l = 1, 2, 3$ through the collinear branch, a row
  against the spinor constraint, and the card under the group of FeO.
- `c_verdict.py`: what the verdict admits.
- `d_runs_table.py`, `e_bounds_and_identity.py`, `f_k4_fit.py`: the records of `runs/`,
  read from the JSON files alone.
- `g_padding_and_merge.py`: a short manifold beside a long one, the `'sum'` channel, the
  merge of the entries.
- `h_runs_proposed.py`: that the runs proposed in F2 are what they are said to be.
- `i_followups.py`: six numbers behind sentences of this note (a collapsed free run, a
  card row under `use_spinflip`, the equinox warning, the three pairs in $\lambda$, the
  sheet under the guard, check 9 at common angles).

Three fast files were run with `-m "not slow"`: `tests/unit/test_orbital_constraint.py`
(24 passed in 25 s), and `tests/unit/test_sibling_refusals.py` with
`tests/unit/test_realtime_hubbard.py` (49 passed in 52 s).

## What was checked and is right

- **The channel.** The entry of Fe2 (majority down, slot 1) has `spin = 0`, and the entry of
  Fe1 has `spin = 1`. In every record of `runs/` the held channel is the minority at the end
  (`is_minority` true, and the sheet read-out of the harness, which decides the channel from
  the final traces, gives the same $\boldsymbol\tau$).
- **The index order.** Every row is symmetric (`build_constraints` refuses an asymmetry
  above 1e-12), so the transposed layout of the packed `ns` cannot read as a sign.
  $\tau_\perp = \boldsymbol\tau\cdot\hat{\mathbf e}_\perp$ with
  $\hat{\mathbf e}_\perp = (-\sin\theta_0, \cos\theta_0)$ in $(\tau^z, \tau^x)$ is the same
  in the row (`_doublet_gammas`) and in the read-out (`orbital_constraint_records`), which
  do not share code.
- **Once, and no factor of 2.** `hubbard_potential` has one collinear return, after the new
  lines, for the simplified and for the full functional alike. The unit test compares the
  difference of two potentials with $\lambda w \Gamma$. The SCF pins the same number through
  the Hamiltonian: a potential applied twice would give a ratio of 0.5 in check 7, and the
  measured ratio is 0.997.
- **The total.** `deband` removes `sum(ns_out * v_ns)` with the one `v_ns`, and `eth` has
  no penalty. `frozen_energy` of the released calculation at the held states equals the
  total to 1.2e-12 Ry, where a leak would be 2.2e-4 Ry at $\lambda = 0.25$ Ry (the term
  $\sum n\,v^{pen}$ is twice the penalty). The forces, the stress and $dE/d\mathbf q$ refuse.
- **The unconverged total.** `harris -= sum((ns_in - ns_out) * v_ns)` (`scf/driver.py`
  lines 10764 to 10771) pairs the same `v_ns`, so an iteration's total and the total of a
  run that did not converge carry $-\lambda (w^{in} - t)(w^{in} - w^{out})$ per row on top
  of the usual first-order term. `harris` is `None` at convergence, so a converged total
  has none of it. The other reader, `_robust_merit`, takes the sum without it, and the
  robust mode is refused. Every check of the stage uses converged totals.
- **The slope.** `slope_theta` is $\mathbf g\cdot\hat{\mathbf e}_\theta\,|\tau|$, which is
  $-\lambda\tau_\perp\tau_\parallel$ in the convention $\theta = \mathrm{atan2}(\tau^x,
  \tau^z)$. A state behind its target has a positive slope, as the records show (target 30,
  $\theta = 29.57$, slope $+3.81$ mRy per radian, and the energy rises from 0 to 30).
- **The identity is a quadrature.** On the records at $\lambda = 0.25$ Ry the error of
  $\sum\tfrac12(\mathbf g_1 + \mathbf g_2)\cdot\Delta\boldsymbol\tau$ is 0.26 to 0.31 per
  cent at 5 degrees, 1.03 to 1.06 at 10, 2.3 at 15 and 4.1 at 20. The left and the right
  rule alone are off by 5 to 10 per cent with opposite signs. So the ratio 0.997 is the
  trapezoid rule on a right gradient, and a wrong sign, a factor of 2 or the target step
  would each read otherwise.
- **The guard.** On 2520 cases of FeO (16 subgroups, 168 pairs of targets, equal and
  unequal) and 4320 cases of "pair" under `use_spinflip`, the guard passes exactly when the
  average keeps $\boldsymbol\tau$ of a state built on the target, on the rim and on both
  sheets: no hole and no refusal of a kept target. With two penalties (1 and 2 Ry) the
  same. The row of the unit test, 30 degrees under the operations (0, 5, 6, 11), moves $D$
  by 1.15 and $Q$ by 7e-15, so it is the case that a guard on the penalty would pass, as
  its comment says. The guard keeps the direction and not the sheet: for the targets 60,
  180 and 300 degrees, and only for them, three subgroups each pass the guard and average
  the block between $a_{1g}$ and the doublet of a sheet state to zero (`i_followups.py`,
  part 5). These are the rim angles, where the mirror about the target forbids that block,
  so this is physics and not a hole, and `with_seed_group` is what keeps a sheet.
- **The card labels.** For $l = 2$: 16 held, 10 refused as zero, 74 refused for their
  spin-flip blocks, as the design counted. For $l = 1$: 7, 3, 26. For $l = 3$, which the
  design did not compute: 29, 21, 146. No passing label loses a part (the largest dropped
  imaginary or antisymmetric part is 1e-17). A collinear row equals the spinor constraint
  on the embedded `[n_up, 0, 0, n_down]` in value, energy and potential to 9e-16.
- **The fit at 4x4x4.** `analyse.py` fits at the measured angles. Refitted from the JSON
  files: $a = 0.9431$, $b = -1.0210$, $c = +0.0869$ mRy. See "The physics at 4x4x4".

## Findings, most severe first

The mark of each finding is in its title: bug, test that cannot fail, missing guard,
regression risk or nit.

### F1 (missing guard). `'held'` is a half plane, and nothing tests the miss or the channel

The code is `defuqumat/hubbard/ftm.py` lines 498 to 514. The docstring of
`OrbitalConstraintRecord` says that the verdict "says which of the three solutions of
`tau_perp = 0` the state is on".

The verdict is `'held'` whenever $|\tau| > 10^{-3}$ and $\tau_\parallel \ge 0$. It does not
test that $\tau_\perp$ is small. Computed (`c_verdict.py`), for the target 30 degrees:

| state | verdict |
|---|---|
| 89 degrees off the target, $|\tau| = 0.81$ | `'held'` |
| the stored state (c), which is at $\theta = 0$ | `'held'` |
| $|\tau| = 2\times10^{-3}$, 80 degrees off the target | `'held'` |
| the held channel has become the majority (`is_minority` false) | `'held'` |
| 91 degrees off the target | `'opposite ray'` |
| $|\tau| = 0.9\times10^{-3}$ | `'collapsed'` |

So a run cannot end on the opposite ray and be called held. But a run whose penalty was too
weak, and which slid most of the way back to its diagonal, is called held, and so is a
state that is nearly collapsed and has $\tau_\parallel > 0$ by chance. The threshold is
`THETA_THRESHOLD`, which was chosen to decide when an angle is printed, and the collapsed
state of the record has $|\tau| = 2.6\times10^{-7}$, so the exact collapse is caught with a
wide margin. `analyse.py` (`valley`) keeps a point for the fit on the verdict alone. In the
records nothing went wrong (the largest miss is 2.1 degrees, at the target 40 with 0.25 Ry), so this is a guard that is
missing and not a wrong number.

Correction: `'held'` only when $|\tau_\perp| \le$ a stated fraction of $\tau_\parallel$
(the miss), and a fourth verdict, for example `'off target'`, otherwise. A changed majority
is a verdict of its own or a warning, since the row then holds the other channel. The
slow test of check 6 asserts the miss beside the verdict, which is the right habit, and
`analyse.py` should filter on both.

### F2 (test that cannot fail). The group arm of check 11, and no SCF where a group acts under an active penalty

The test is `test_the_group_of_the_seed_and_the_threefold_image`
(`tests/regression/test_feo_held_orbital.py` lines 138 to 150), first half. `RECORD.md` says
"So the group route and the covariance hold at the floor of the free runs".

The group of the 30 degree seed is $\{E, i\}$. Both irons sit on inversion centres and a
$d$ shell is even, so `NsSymmetry.apply` is the identity on `ns`. The 2x2x2 mesh has only
points with $\mathbf k = -\mathbf k$, and the record has `nk = 8` for the group run, as for
`nosym`. So the group run is the `nosym` run with a density that is symmetrized by an
operation it already has. Its agreement to 4.75e-9 Ry is the noise of two runs of one
calculation. This arm could not have returned a surprise.

This is not an accident of the choice of target. On one site, an operation that keeps a
target direction either acts as $\pm1$ on the doublet (it does nothing to
$\boldsymbol\tau$), or it is a reflection about the target, which forces $\tau_\perp = 0$
and so a zero penalty. So in FeO of the guide, where no operation carries one iron onto the
other, no group can average `ns` in a way that matters while the direction penalty is
active. The guard is what protects the run there, and the guard is tested. What is never
run is the other half of the design's point 3: an operation that carries a held atom onto
another one (and, under `use_spinflip`, a channel onto the other) with $\tau_\perp \ne 0$,
where the wedge sum, the average and the covariance of $V^{pen}$ all act. The unit tests do
not reach that path of `require_kept_targets` either (`a_guard_brute_force.py` does, and it
is right there).

The second half of the test (the target 150 degrees as the threefold image) is a real
check: a wrong sense of the pair or a wrong $\Gamma(\theta_0)$ would put the "150" state
off the image, and 1 degree is 7e-5 Ry at this mesh, against a bound of 5e-8.

Correction: say in the test and in the record that the group arm checks that a run under
`with_seed_group` starts and converges, and nothing about the average. Two runs would make
it a test, both described here and not run:

- FeO at 2x2x2 with a length row, `with_orbital_constraint(basis, {2: (0, 0.0), 3: (0,
  0.0)}, length=0.8)`, under the group of four that keeps the target 0 (operations 0, 1,
  10, 11, from `with_seed_group` of the seed at 0) against `nosym`. The mirror acts on the
  doublet, the k-set is a wedge, and the length penalty is active ($|\tau|$ is 0.706
  free). The two totals must agree to the first-order noise, and `tau` to the noise.
- A cell where an operation exchanges two held atoms: hcp Co of
  `tests/data/qe/co-hcp-anisotropy-sr.in` with a $U$ on Co 3d (the cell of the Stage 1
  review), both Co in the minority channel. Twelve of its 24 operations exchange the two
  Co. The targets $(30, 30)$ are kept by subgroups that exchange them with $\det O = +1$
  (operations 4 and 19 of the code's list, 10 k-points of 18), and $(30, -30)$ by subgroups
  that exchange them with $\det O = -1$ (operations 16 and 19, 8 k-points). Each run
  against `nosym`: the average then mixes the two atoms, the k-set is a wedge and
  $\tau_\perp \ne 0$.

Both were checked without an SCF (`h_runs_proposed.py`): on FeO the group of four with the
length row passes the guard, its average moves a random symmetric `ns` by 0.95 and its
k-set has 6 points of 8, while $\{E, i\}$ moves `ns` by 1e-14 and keeps 8 points of 8.

### F3 (regression risk). The collinear `TENSOR_MOMENTS` card is open and no SCF has held a card row

The code is `_collinear_constraints` (`ftm.py` lines 273 to 303). The old refusal is gone,
and `docs/guide/dft-plus-u.md` line 459 still says that a fixed tensor moment in a collinear
run is an error. The record lists this as open. It is a finding all the same, because the
rule of the project is that a lifted refusal has a number.

What was computed without an SCF (`b_card_rows.py`): the rows, their values and their
potential are right against the spinor constraint, and the refusals of the design fire.
Three things a user will meet and no test covers:

- Under the 12 operations of FeO, every $(2,0,2)_t$ and $(4,0,4)_t$ row is refused by
  `require_kept_targets`, which is right (the penalty is not invariant). The text says "the
  targets of the orbital constraint" and sends the user to `with_seed_group(starting_ns)`
  "before `with_orbital_constraint`". A card has neither. $(0,0,0)$ and $(0,1,1)_0$ pass.
- $(0,1,1)_0$ is minus the spin moment of the shell: on $\mathrm{Tr}\,n_\uparrow -
  \mathrm{Tr}\,n_\downarrow = -2.044$ the row measures $+2.044$. This is the sign of
  CONVENTIONS.md (iv), and the guide does not say it.
- One card line names a species, so both members of a pair of like atoms get the same
  target. Under `use_spinflip` the guard then refuses a nonzero $(0,1,1)_0$ (on "pair",
  a target of 0.5 is refused and a target of 0 passes, `i_followups.py`, part 2), which is
  right and is not said in the text.

Correction: one SCF with an identity that shares no machinery. The cheapest is the cell of
`test_ldau_flavours.py` (`bn-ldau-noncol.in`): the same line `N-2p 2 0 2 0 value` in the
spinor run, which is the measured route, and in an `nspin = 2` run of the same cell. The
two must give the same moment and the same total. Then the guide row, `scope.md` and the
incompatibility list, as the `lift-a-refusal` skill has it, and a text of the guard that
names the card when the rows are card rows.

### F4 (test that cannot fail). `reversed_ratio < 0`, and the controls asserted as bounds

The asserts are in `test_the_slope_at_the_measured_tau_is_the_energy_difference` and
`test_two_irons_with_two_gradients` (`test_feo_held_orbital.py` lines 100 to 126). The
docstring says "The same sum with the target step and with the sign reversed is outside the
bound, so the bound tells them apart".

`reversed_ratio` is `-measured / d_e` (`held_orbital_checks.pair` returns `-measured`), so
it is minus the ratio. Once `abs(ratio - 1) < RATIO` holds, `reversed_ratio < 0` cannot
fail. It says nothing that the first assert did not say.

`abs(target_ratio - 1) > CONTROL` is an assert that a wrong formula stays wrong. It is
true, and it tests the physics of the miss and not the code: it fails if a later change
makes the penalty hold better, which would be an improvement. Its margin is the smallest of
the file, 0.0395 measured against 0.03 at the pair 35 to 40.

Correction: drop `reversed_ratio` from the asserts and keep it in the record. Keep the
target control as a number in the record, or assert it with a comment that it is a control
on the size of the miss and may be removed when the miss changes.

### F5 (nit). Check 11 subtracts $\mathbf g\cdot\Delta\boldsymbol\tau$: legitimate, and blind to one thing

The code is `held_orbital_checks.check_same_state` and the bounds `GROUP` and `GROUP_FIRST`.

The subtraction is right physics: two stationary states of $F$ on one branch obey
$\Delta E = \sum\mathbf g\cdot\Delta\boldsymbol\tau$ up to second order, which is check 7 at
a step the size of the noise. It does not make the test pass by construction as a test of
the gradient: with the sign reversed the remainder is 9.5e-9 Ry and with a factor of 2 it
is 4.8e-9, both far above `GROUP_FIRST = 2e-10`. Through the same function, two different
states of the chain give 2e-8 to 2e-6 and fail both bounds (`e_bounds_and_identity.py`,
part 3).

What `GROUP_FIRST` cannot see is whether the two runs are one state: any two stationary
states of one branch closer than about 5e-5 to 1e-4 in $\boldsymbol\tau$ pass it (the
remainders 2.2e-11 and 1.9e-11 Ry come with distances of 1.8e-5 and 3.0e-5). That rests on
`GROUP = 5e-8` alone, and on the turn of the angle for the image. So the sentence of the
record, that the gap "is exactly sum g . dtau", is evidence for the read-out of the
gradient at the level of 0.5 per cent, from noise. It is not more evidence for the group
route (F2).

### F6 (regression risk). The new branch of `Calculator._seeded` has never run

The code is `defuqumat/calculator.py` lines 985 to 995. The test is
`test_a_start_named_at_the_call_wins_over_the_inherited_seed`, which calls `_seeded` on a
dictionary.

What the change can and cannot do, read in the source:

- No call that worked before changes. Before, a start named at the call on a calculator
  with an inherited seed raised in `run_scf` ("two states at once"). The only test of that
  text calls `run_scf` directly (`test_continuation_machinery.py` line 732), and `run_scf`
  is unchanged.
- A start cannot come from the constructor: `SHARED_OPTIONS` has `startingwfc` and no
  `starting_ns`, `starting_density`, `starting_becsum` or `starting_wavefunctions`. So no
  run can lose the parent's state without naming a start at the call.
- What is new is silent: a named `starting_ns` drops the whole parent state, the density,
  `becsum` and the wavefunctions too, and the `magnetization` mode of a `with_moments`
  child. The run then starts from the atomic density with the named `ns`.
  `get_scf(starting_ns=..., magnetization='seed')` on a derived calculator now reaches
  the refusal "there is no continuation here" of `run_scf`, which reads as a wrong
  statement about that calculator (read in the two functions, not run).

No SCF has taken this branch: every D22 run came from a parent with no SCF, as the record
says. Correction: one run, `free.get_scf()`, then
`free.with_orbital_constraint(...).get_scf(starting_ns=seed)`, which must land on the
record `k2_held30_l1` to the first-order noise. And one sentence in the docstring of
`get_scf` that a named start replaces the whole inherited state.

### F7 (nit). The bounds against the rule of ten

Recomputed from `runs/*.json` (`e_bounds_and_identity.py`, part 1):

| constant | bound | measured | bound over measured |
|---|---|---|---|
| `THETA_FREE` | 3e-3 deg | 3.09e-4 | 9.7 |
| `MISS_HELD` | 1.0 deg | 0.433 | 2.3 |
| `ABOVE_FREE` | 1.5e-3 to 2.5e-3 Ry | 2.058e-3 | a window of 25 per cent |
| `RELEASE_DISTANCE` | above 0.1 | 0.286 | 2.9 below |
| `RELEASE_THETA` | 1e-2 deg | 1.49e-3 | 6.7 |
| `RELEASE_ENERGY` | 6e-11 Ry | 5.8e-12 | 10.3 |
| `RATIO` | 0.01 | 0.0026 to 0.0031 | 3.2 |
| `CONTROL` | above 0.03 | 0.0395 to 0.0547 | 1.3 above |
| `LAMBDA_TAU` | 0.05 | 0.0386 (and 0.0309 for the miss) | 1.3 |
| `LAMBDA_RATIO` | 0.01 | 1.4e-4, 2.3e-3 | 4.3 |
| `FROZEN` | 1e-10 Ry | 1.2e-12, 1.7e-13, 4.0e-13 | 82, 586, 251 |
| `GROUP` | 5e-8 Ry | 4.75e-9, 7.59e-9 | 10.5, 6.6 |
| `GROUP_FIRST` | 2e-10 Ry | 2.2e-11, 1.9e-11 | 9.0, 10.5 |
| `TURN` | 1e-3 deg | 1.6e-5 (Fe1), 8.5e-5 (Fe2) | 12 |
| `TWO_RATIO` | 0.015 | 0.0026, 0.0071 | 2.1 |
| `TWO_CONTROL` | above 0.03 | 0.0513 | 1.7 above |

Every assert passes on the records. Two lines are outside the stated rule:

- `FROZEN` is 82 to 586 times its measured value. It still rejects a leak by six orders, so
  the test is not weak, but "a floor is ten times the measured value" is not true of it.
  1e-11 would follow the rule.
- The comment of `TURN` says "measured 1e-5". The record gives 1.6e-5 on Fe1 and 8.5e-5 on
  Fe2, and the assert is on both.

`LAMBDA_TAU` is 1.3 times its measured value. The number is physics (the slope at three
slightly different measured angles) and not noise, so it does not flap, and it leaves no
room for a change of the mesh or of the cell.

The remainder after `GROUP_FIRST` is the second-order term of a soft radial mode: the two
runs differ by 1.8e-5 to 3.0e-5 along the target. Stage 1 measured that two converged
copies of one state can differ more than that. If another machine gives three times this
distance, the remainder is nine times larger, which is the bound. This is a risk for a slow
test that has been run on one machine, once, outside pytest.

### F8 (nit). The identity across $\lambda$ has a residual that is not explained

The numbers are those of check 8, and the bound is `LAMBDA_RATIO = 0.01`.

The three pairs at the target 30 degrees (`i_followups.py`, part 4):

| pair ($\lambda$ in Ry) | step in $\boldsymbol\tau$ | $\Delta E$ (Ry) | sum minus $\Delta E$ (Ry) |
|---|---|---|---|
| 0.25 to 1 | 0.0160 | 1.6401e-4 | $-2.4\times10^{-8}$ |
| 1 to 4 | 0.0042 | 4.3432e-5 | $-1.0\times10^{-7}$ |
| 0.25 to 4 | 0.0202 | 2.0744e-4 | $-3.0\times10^{-8}$ |

The smallest step has the largest residual. The first and the third are of the size that
the trapezoid rule gives when the error of the chain of check 7 (about $-1.8\times10^{-6}$
Ry at 4.8 degrees) is scaled with the cube of the step: $-3\times10^{-8}$ and
$-6\times10^{-8}$. The second should then be $-6\times10^{-10}$, and it is 150 times
that. The record names noise in $\mathbf g$ at $\lambda = 4$ as the
candidate. The two equivalent irons do differ there by 7.5e-6 in $\lambda\tau_\perp$,
against 1.4e-7 at 0.25 Ry and 1.8e-8 at 1 Ry, so the read-out is noisier at a stiff
penalty. But an error of $\mathbf g$ in the record at $\lambda = 4$ alone would grow with
the step, to about $-5\times10^{-7}$ Ry for the pair 0.25 to 4, which shares that record,
and that pair is clean. So the candidate does not explain the number on its own, and the
cause is not shown. The bound sits four times above a residual that nobody has explained.

One reason for the noise can be read in the code and was not measured. `ns_accuracy`
weighs the residual of `ns` with $U/2$ (0.16 Ry here) and knows nothing of $\lambda$, and
the potential is built from the input `ns` while the record reads $\tau_\perp$ from the
output. So the gradient that was applied is $-\lambda\tau_\perp^{in}$, and at a stiff
penalty `conv_thr` allows a larger difference between the two in units of the slope.
Correction: a run at $\lambda = 4$ Ry and `conv_thr = 1e-13`, to see whether the residual
of the pair 1 to 4 moves. If it does, add $\lambda\,\Delta w^2$ of the rows to the
accuracy, or say in the docstring of `with_orbital_constraint` that 0.25 to 1 Ry is the
range in which the slope was measured.

### F9 (nit). Small things in `orbital_constraint_entries` and `require_kept_targets`

- The merge (`same`, `ftm.py` lines 664 to 672) ignores the channel: a second call with
  `channel=1` on a doublet already held in channel 0 replaces the first entry.
  `build_constraints` accepts the two channels as two rows when they are given by hand
  (`g_padding_and_merge.py`). One of the two rules should say which is meant.
- `channel = np.int64(1)` is stored as a numpy integer in a static field, on which
  equinox warns "A JAX array is being set as static" (`i_followups.py`, part 3), and `channel = True` passes the test `in (..., 0, 1)`. `int(channel)` before the
  entry is built closes both.
- `require_kept_targets` builds $Q$ as a dense matrix of side `2 * nslot * ldmx**2`, once
  per operation. For FeO it is 100 by 100. For a supercell with 50 held or unheld correlated
  $d$ atoms it is 2500 by 2500 per operation, and with 200 atoms 800 MB. The same test can
  be made on Gram matrices of side `nfix`
  ($\lVert Q' - Q\rVert^2 = \sum_{cd}\lambda_c\lambda_d[(r'_c\cdot r'_d)^2 - 2 (r'_c\cdot
  r_d)^2 + (r_c\cdot r_d)^2]$). Stage 3 wants supercells, so this is worth a line now.
- A result read back with `load_state` takes `hubbard_setup` from the calculation it is
  loaded against. `orbital_constraints` and `ns_penalty_energy` of a reloaded held state are
  then those of the loader's target, or empty on a free calculation, and
  `_check_orbital_release` sees no release. The design accepts this for a warm start. It
  should be said in the docstring of the two properties.
- `build_hubbard_setup` without `nspin` (`sizing.py`, `piezo.py`) no longer refuses an
  `nspin = 1` input with a card, so `Calculator.estimate` sizes a run that `Calculation`
  then refuses.

### F10 (nit). The real-time guard is behind two older refusals

`HubbardMotion.build` refuses a constraint, and the unit test calls it directly on the held
FeO. Through the entry (`propagate.py` line 234, `_require_a_hubbard_regime`) a spinor run
and an ultrasoft run are refused before `build`, so neither the spinor card nor FeO reaches
the new lines. The guard is reachable only for a norm-conserving collinear run with a
constraint, and no test goes through the entry with one. The Newton and the robust guard do
fire for the spinor card (`test_newton_refuses_the_spinor_card_too`), and these two are the
only paths that worked before and are refused now. No test or guide snippet used them.

## Could each fast test fail

`tests/unit/test_orbital_constraint.py`, read test by test. The ones not listed compare a
number with a formula written by hand or match a text that only the new guard has, and
they could fail.

- `test_the_collinear_potential_is_not_zero_and_is_lambda_w_gamma` builds its expected
  array from `constraint.gamma`, so alone it would not see a wrong row. The rows are pinned
  elsewhere: `test_tau_perp_and_tau_par_are_sin_and_cos_on_doublet_seeds` compares the
  penalty energy with $\tfrac\lambda2\sin^2 + \tfrac\lambda2(\cos - 0.8)^2$ at five
  angles and three targets, which fixes the sign of the angle and both rows. The two tests
  together can fail.
- `test_newton_refuses_the_spinor_card_too`, lines 405 to 410: the arm "the same cell
  without the constraint passes the guard" is a `try` that accepts no error and any
  `NotImplementedError` without the new text. It fails only if the guard fires with no
  constraint. It is a weak check that the guard does not over-fire, and it says so.
- `require_kept_targets(constraint, None)` at line 346 cannot fail short of an exception:
  `None` returns on the first line.
- `test_the_result_reports_the_penalty_beside_the_total` compares the property with the
  function the property calls. It checks the wiring and the `None` case. That the total
  has no penalty is check 10 of the slow file, and nothing fast.
- `test_a_start_named_at_the_call_wins_over_the_inherited_seed` is on a dictionary (F6).
- No fast test has a manifold shorter than `ldmx`, the `'sum'` channel in a read-out, or
  an operation that moves an atom. `g_padding_and_merge.py` and `a_guard_brute_force.py`
  ran these, and the code is right there.

The slow helper has one trap that is harmless today. `held_orbital_checks.sheet` takes
`arctan2` of $\boldsymbol\tau$ and of $\mathbf m$ with no threshold, where
`feo_held.sheet` has one, so a collapsed state gets an angle made of noise. Check 6 would
still notice a free run that fell to $a_{1g}[111]$: state (b) of the Stage 1 record is
3.78 mRy below (c) at 2x2x2, so the held run would be 5.84 mRy above it, outside the window
of 1.5 to 2.5 mRy (`i_followups.py`, part 1), and a noise angle below 3e-3 degrees is
unlikely. A held run that collapsed is caught by the verdict.

## The physics at 4x4x4

**The fit is to the measured angles and the data support it** (`f_k4_fit.py`). With the
seven points on the diagonal:

| fit | $a$ | $b$ ($\cos3\theta$) | $c$ ($\cos6\theta$) | largest residual |
|---|---|---|---|---|
| energies and slopes | 0.9431 | $-1.0210$ | $+0.0869$ | 0.014 mRy, 0.128 mRy/rad |
| energies alone | 0.9430 | $-1.0224$ | $+0.0874$ | 0.014, 0.123 |
| slopes alone | none | $-1.0208$ | $+0.0868$ | 0.021, 0.128 |
| energies and slopes, without the rim | 0.9410 | $-1.0205$ | $+0.0868$ | 0.015, 0.129 |
| with $\cos9\theta$ ($-0.0118$) | 0.9431 | $-1.0206$ | $+0.0869$ | 0.002, 0.023 |

The energies and the slopes are two independent readings and they give the same $b$ to
0.2 per cent. The slopes of the six other points predict the energy of the rim to 0.02 mRy.
This matters because the rim run was seeded exactly on the mirror line, where the block
between $a_{1g}$ and the doublet along the occupied orbital is zero by symmetry, so that
run alone could not say whether the rim is the valley or a ridge above it. The fit and the
trend of $|m|$ (0.211, 0.122, 0.005 at 40, 50, 60) say that it is the valley, where the two
sheets meet. A run at the target 60 started from the converged state at 50 would settle it
directly.

**What the site group allows.** $(\tau^z, \tau^x)$ is an $E_g$ vector of $D_{3d}$. Its
invariants are $|\tau|^2$ and $\mathrm{Re}\,(\tau^z + i\tau^x)^3 = |\tau|^3\cos3\theta$, and
the imaginary part, $\sin3\theta$, is odd under the mirror because the first vector of the
doublet is the $+1$ eigenvector of the named reflection (S4), so $\theta \to -\theta$. So
the period of 120 degrees and the even harmonics $\cos3\theta$, $\cos6\theta$ are what the
group allows, and a fitted $\sin3\theta$ comes out at $-0.001$ mRy. The sign of $b$ is not
fixed by symmetry. $b < 0$ puts the minima at $\theta = 0, 120, 240$, where Stage 1 found
the self-consistent states (c) and (d), and the maxima on the rim. The measured slopes are
zero at 0 and at 60 (5e-6 Ry per radian), and $E(120, 120) = E(0, 0)$ to 4.5e-10 Ry.

**Off the diagonal.** The pairs that symmetry makes equal are equal: $(0, 120)$ and
$(0, 240)$ by the mirror to 3.4e-10 Ry, $(30, 150)$ and $(30, 270)$ by the threefold turn
and the exchange of the irons to 1.3e-9 Ry, with $|\tau|$ swapped between the irons. The
differences $E(\theta, \theta + 120) - E(\theta, \theta)$ have no single-ion part, by the
threefold axis, and they are $+0.369$, $-0.156$ and $-0.989$ mRy at $\theta = 0, 30, 60$.
So the data support the statement of the record that the coupling changes sign with the
angle. Two remarks for Stage 3:

- A sign change needs no change of sign of a coupling constant. The two lowest harmonics
  that the threefold axis and the exchange allow between two irons,
  $J\cos(\theta_A - \theta_B) + K[\cos(2\theta_A + \theta_B) + \cos(\theta_A +
  2\theta_B)]$, give $-\tfrac32 J - 3K\cos3\theta$ for this difference. From 0 and 60:
  $J = +0.21$, $K = -0.23$ mRy. This predicts $-0.31$ at 30 against $-0.156$ measured, so
  two terms are not enough, and $|\tau|$ and the sheet differ from point to point (the
  point $(60, 180)$ left the rim).
- The same $K$ enters the diagonal as $2K\cos3\theta = -0.45\cos3\theta$. So the
  $b = -1.02$ mRy of the diagonal is not a single-ion anisotropy, and "about 1.03 mRy per
  iron" for $E(60) - E(0)$ in the record is a division by two and not an energy of one
  iron. The diagonal alone cannot separate the two.

## The claims of RECORD.md

Checked against the code and against `runs/`. A claim not listed was not checked.

| claim | verdict |
|---|---|
| the seven points of "The review of the design" | Each is in the code as said. Point 2 is right that a spinor never reaches `HubbardMotion.build`; the same holds for FeO (F10) |
| "The `trap-check` skill on the diff found nothing" | The differentiated path is clean (no `abs`, norm, `atan2`, `np.asarray` on a traced value or literal dtype). The traps of F2 (a method that could not have returned a surprise) and F4 are in the tests, which that sentence covers too |
| 24 unit tests pass in 25.8 s | Reproduced: 24 passed in 25.4 s |
| `test_sibling_refusals.py` 39 and `test_realtime_hubbard.py` 10 | Reproduced: 49 passed together. The other files of the two tables were not rerun |
| "No test asserted the old blanket refusal" | Confirmed by `grep` in `tests`. `PLAN.md` line 12327 and the guide line 459 still state it |
| the table of the 15 runs at 2x2x2 | Every number agrees with the JSON files (`d_runs_table.py`) |
| check 6: free run at 3e-4 degrees, "state (c) of the Stage 1.0 record to 1e-10" | The energy differs from `stage1/four_k2_c.json` by 6.8e-10 Ry, not 1e-10. The Stage 1 run was at `conv_thr = 1e-9`, so this is its floor |
| check 7: ratios 0.99699 to 0.99738, 10 degree steps 0.9897 and 0.9894, 20 degrees 0.9595 | Reproduced. The third 10 degree pair (25 to 35) is 0.9895 |
| check 8: $\lambda\tau_\perp$ constant to 3.8 per cent, ratios 0.99986 and 0.99769 | Reproduced. On the 0.23 per cent see F8 |
| check 9: the ratios, and the two sentences on the physics | Reproduced. The comparison of $(30, 0)$ and $(30, -30)$ with $(30, 30)$ is at the targets, and the measured angles differ by up to 0.5 degrees between the runs. Moved to the angles of $(30, 30)$ with their own measured slopes, the two differences are $-1.090$ and $-0.568$ mRy in place of $-1.079$ and $-0.520$ (`i_followups.py`, part 6), so the statement that the irons couple stands |
| check 10: $-4.0\times10^{-13}$, $-1.2\times10^{-12}$, $-1.7\times10^{-13}$ Ry | Reproduced from the records |
| check 11: 4.75e-9 and 7.6e-9 Ry, remainders 2.2e-11 and 1.9e-11 | Reproduced. "So the group route and the covariance hold" is true of the image at 150 degrees and empty for the group arm (F2, F5) |
| "A floor is ten times the measured value" | True except `FROZEN` and, read on Fe2, the comment of `TURN` (F7) |
| the slow file "runs 13 of these SCFs" | Counted: 12 runs and one release. Every held run also builds its parent and the released calculation for its frozen energy, so one process builds 36 `Calculation` objects of FeO. It was never run through pytest, as the record says |
| 4x4x4: the table of the valley and the fit | Reproduced: $a = +0.9431$, $b = -1.0210$, $c = +0.0869$, largest residual 0.1279 |
| 4x4x4: "chi_m is theta/2 to 0.4 degrees up to 30, 0.8 at 40 and 2.1 at 50" | Reproduced |
| 4x4x4: (c) at $-174.572704801$ Ry, 1.9e-10 from the Stage 1 record | Reproduced from `stage1/four_k4_c.json` |
| 4x4x4: the six points off the diagonal and the two symmetry pairs | Reproduced. The relation $(30, 150) \to (150, 30) \to (30, 270)$ is right |
| "the coupling of the two iron orbital orders changes sign with the angle" | Supported by the data, with the two remarks of "The physics at 4x4x4" |
| "What is open": the card never run in an SCF, the guide row stale, `use_spinflip` not run with a constraint, the deliverables not built | All four are as said. The first is F3 and the third is part of F2. `a_guard_brute_force.py` now covers the guard under `use_spinflip`; the SCF is still missing |

## What to do, in order

1. F1: the verdict tests the miss, and `analyse.py` filters on it.
2. F2: the wording of check 11, and the two runs that would make the group route a test.
3. F3: one SCF of a collinear card row against the spinor run of the same line, then the
   guide row and the lists.
4. F4, F7: the two asserts and the two bounds.
5. F6: one run through the new branch of `_seeded`.
6. F8: the run at $\lambda = 4$ Ry and `conv_thr = 1e-13`.
7. The slow file through pytest once, in one process, with its peak memory read.
