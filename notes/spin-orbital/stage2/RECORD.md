# Stage 2: holding an orbital order in a collinear run, the record (2026-11-30)

This note records the code of Stage 2 of `plans/spin-orbital-model.md` and its checks.
The design is `DESIGN.md` beside it, written by a Fable agent. I read it against the
source as the second model before writing code. Every number below was computed or
measured, and its source is named. The FeO runs are `feo_held.py`, their records are in
`runs/`, and `analyse.py` makes the tables from them. The code is commit `6bb6dc04`. The
D22 worktree is `/l/ladovj1/w-spin-orbital-constraint` at that commit, and every run
printed `defuqumat from /l/ladovj1/w-spin-orbital-constraint/defuqumat/__init__.py`.

## The review of the design

I agree with the physics of the design. I read these in the source and they hold:

- The functional and its gradient.
- One `v_ns`: `Calculation.hubbard_terms` returns it, `run_scf` puts it into the
  Hamiltonian, and `deband -= sum(ns_out * v_ns)` removes it whole. `eth` comes from
  `hubbard_energy`, which has no penalty, so the total needs no new line.
- The guard on the direction modulo 2 pi.
- The channel, resolved once from `starting_ns()`.
- The list of card labels.

Seven points needed a correction, or a detail that the design left open. Each was
implemented in its corrected form. None changes a formula.

1. **The seed of a derived calculator and an explicit `starting_ns` collide.**
   `run_scf` raises `ValueError` when it gets both `starting_from` and `starting_ns`
   ("two states at once"). `Calculator._derived(seed=True)` injects `starting_from`
   whenever the parent has a converged SCF. So the design's snippet
   `held.get_scf(starting_ns=...)` failed whenever the parent had run, for example after
   the free control. This answers the design's open question of which start wins. The
   fix is in `Calculator._seeded`: a start named at the call wins over the inherited one.
   This applies to every derived calculator, and it turns a `ValueError` into a run from
   the start that was asked for.
2. **The real-time guard belongs in `HubbardMotion.build`.** `refuse_an_updated_hubbard`
   fires only for `potential != 'frozen'`, and it refuses every U there already. The
   penalty would enter on the frozen path, through the `vns` that
   `HubbardMotion.build` takes from `hubbard_terms`, and `build` is the one door of
   every frozen propagation with a U. So the guard is there. The design also said that
   real-time propagation is open today for the spinor card. That is not so:
   `scope.md` and the real-time driver refuse spinor DFT+U before this point. The new
   guard covers both anyway.
3. **The release is said by its own warning.** `_check_fields` in `scf/continuation.py`
   returns unless the magnetization is carried, and its text is about a magnetization.
   An orbital release is said by `_check_orbital_release`, whatever the magnetization
   does. A walk from one target to another, with the atoms still held, does not warn
   (unit test, and the D22 log of the release).
4. **`nspin` does not reach `build_constraints` in the design's call.**
   `build_hubbard_setup` knows only `noncolin`. It gains `nspin=None`. `Calculation`
   passes it. `sizing.py` and `piezo.py` pass nothing, and nothing is tested there.
5. **The constraint is an `eqx.Module`.** Collinear runs have only ever carried `None` in
   `coefficients["constraints"]`, and the spinor `TensorMomentConstraint` is a
   `__slots__` class that is not a pytree. The coefficients are closed over and never
   passed to `jit` (their `kind` is a Python integer), so a plain object would work. The
   rule of `CLAUDE.md` for any object that crosses `jit` or `grad` still asks for a
   frozen pytree. `CollinearConstraint` is an `eqx.Module` with `slot`, `labels` and
   `orbital` static. A unit test compiles `hubbard_potential` under `jax.jit` with it
   and compares it with the eager call to 1e-14.
6. **`require_kept_targets` tests only the collinear object.** The design computed it on
   FeO, collinear. The spinor card is not tested by it, as before. This is open (see
   "What is open").
7. **A held total is reproducible only to first order in the convergence of `ns`.** The
   design said that the unconverged total is first order in the residual under a
   penalty. On FeO this decides how two runs of one held state are compared. At
   `conv_thr = 1e-11`, two runs of one held state end with tau about 1.7e-5 apart
   along the target and 4e-7 to 1e-6 across it. Their totals differ by 5e-9 to 8e-9 Ry.
   That is exactly sum g . dtau, to 2e-11 Ry (check 11 below). Since g lies across the
   target, only the across part counts, at lambda tau_perp times 4e-7 to 1e-6, which is
   2.3e-9 to 5.3e-9 Ry per iron. The part along the target is radial and costs nothing
   at first order. A free total moves only at second order: the release lands 5.8e-12
   Ry from the free run. So check 11 subtracts the first-order term before it compares
   the energies.

The design's check 9 also changes. A step of 30 degrees on one iron is too large for
the trapezoid rule, and the ratio there is 0.92 (and 0.85 for 60 degrees), where the
same rule at 5 degrees gives 0.997. Check 9 is therefore two small steps, (30, 25) and
(35, 25) from (30, 30). The large steps stay in the table as the limit of the rule.

## What was built

- `defuqumat/hubbard/ftm.py` contains the following:
  - `CollinearConstraint` and `collinear_constraint_energy`.
  - The collinear branch of `build_constraints`, with the orbital entries and the card
    labels a collinear `ns` holds: the `p = 0` moments of even `k` and `(0,1,1)_0`.
    Odd `k` is refused as identically zero, any spin-flip block as not a collinear
    potential, and a repeated doublet as well. `nspin = 1` and a spinor orbital entry
    are refused by name.
  - The dispatch in `constraint_energy`, and `measured_moments` for the collinear
    object.
  - `OrbitalConstraintRecord` and `orbital_constraint_records`, with the verdict
    `held`, `opposite ray` or `collapsed`.
  - `require_kept_targets` on the arrays D, L and Q of DESIGN.md point 3.
  - `orbital_constraint_entries`.
- `hubbard/energy.py`: the collinear branch of `hubbard_potential` adds `jax.grad` of the
  penalty.
- `hubbard/manifold.py`: `HubbardInput.orbital_constraints`, and `nspin` passed to
  `build_constraints`. `system/builder.py`: `System.with_orbital_constraints`.
- `scf/driver.py` contains the following:
  - `require_kept_targets` in `_setup_hubbard`.
  - A reason in `_refuse_robust` for any constraint on `ns`.
  - `SCFResult.ns_penalty_energy` and `SCFResult.orbital_constraints`.
- The Newton solver refuses any constraint on `ns`, collinear or spinor, in the first
  lines of `make_residual` (`scf/residual.py`). This is the guard the `TENSOR_MOMENTS`
  card lacked.
- These texts now name the orbital constraint as well: the forces and stress refusal
  (`forces/energy.py`), the ultracell (`ultracell/driver.py`, on the input field) and
  the transverse susceptibility (`tddft/spinchi0.py`).
- `realtime/hubbard.py`: `HubbardMotion.build` refuses a held state.
  `scf/continuation.py`: `_check_orbital_release`.
- `calculator.py` contains `Calculator.with_orbital_constraint` and
  `without_orbital_constraints`, one delegation each, and the precedence of point 1.

The penalty is differentiable end to end: no `abs`, norm or `atan2` in the function
that is differentiated. `gamma` takes the dtype of `ns`. No Python branch depends on a
traced value. The `trap-check` skill on the diff found nothing. The penalty is evaluated
on the group-averaged `ns`, after the wedge sum is complete. `Gamma` is symmetric, so the
transposed layout of the packed `ns` cannot read as a sign. The `abs`, `hypot` and
`arctan2` calls are in the host read-out only.

## The unit checks (no SCF)

`tests/unit/test_orbital_constraint.py`: 24 tests, 25.8 s under `py1.sh`, all passing.
FeO of the guide is built as a `Calculation` and never run, and the stored `ns` of the
Stage 1.0 record is read.

- **The potential is not zero.** On a random symmetric `ns`, `w` is above 0.1. The
  difference with and without the constraint equals `lambda w Gamma` at
  `[spin, slot]` to 1e-14. Its norm per block is `sqrt(2) lambda |w|` to 1e-13 relative,
  and it is exactly zero in the other channel. It reaches `HubbardTerm.vns` (moved by
  more than 0.05), which stays real and symmetric to 1e-14. `eth` is equal with and
  without the constraint. An `ns` on the target gives a zero potential (below 1e-14).
- **The gradient.** `jax.grad` is symmetric to 1e-14 and float64, and a finite
  difference along a symmetric direction matches it to 1e-8 relative. The form `2 N01`
  gives the same tau^x and a gradient whose antisymmetric part has norm `sqrt(2)` to
  1e-13.
- **The channel.** The minority channel resolves to `spin = 1` for Fe1 and `spin = 0` for
  Fe2. The slots are (0, 1).
- **The values.** On doublet seeds at five angles against three targets, `tau_perp`,
  `tau_par`, the penalty energy and the gradient match `sin`, `cos` and the formulas to
  1e-14, with a length row too. The stored (c) gives tau = (0.7057, 0) and `held` for
  the target 0, and `opposite ray` for 180. The stored (b) gives `collapsed`, with no
  angle and a penalty below 1e-8.
- **The guards**, each matched on a text only that guard has, beside the case that
  passes:
  - The card labels (1,0,1,0) are refused as zero and (2,1,2,0) for its spin-flip
    blocks. (2,0,2,0) builds with Gamma_up = Gamma_down, and (0,1,1,0) with
    Gamma_up = -Gamma_down.
  - `nspin = 1`, a spinor setup and a repeated doublet are refused. A non-doublet is
    refused by `doublet_vectors`, and an atom without a U by name.
  - The target 30 degrees is refused under the full group and under the group of four
    {0, 5, 6, 11}, which keeps its penalty and reverses its direction. It is accepted
    under {E, i}. The target 0 is accepted under {0, 1, 10, 11} and refused under
    {0, 5, 6, 11}.
  - The kept-target guard fires when a `Calculation` with symmetry is built.
  - These refuse the held FeO calculation: the Newton solver, `mixing_mode = 'robust'`
    (the free FeO passes), the forces (`autodiff` and `analytic`), the stress and
    `HubbardMotion.build`.
  - The Newton solver and robust mixing refuse the spinor DFT+U cell of
    `test_sibling_refusals.py` with
    `TENSOR_MOMENTS`. The same cell without the constraint passes the Newton guard.
  - The release warns, and a walk or a held-to-held continuation does not.
  - `SCFResult.ns_penalty_energy` equals `collinear_constraint_energy` and the sum over
    its records to 1e-13. It is `None`, with no records, without a constraint.
  - The ultracell (on the input field) and the transverse susceptibility refuse the held
    FeO by the new text. The free FeO's ultracell refusal does not name an orbital
    constraint, and the free FeO passes the transverse guard.
  - `Calculator._seeded` passes the parent's state when the call names no start, and
    drops it when the call names `starting_ns`, a density, `becsum` or wavefunctions
    (point 1 of the review). The D22 runs never exercised this, because each held run
    came from a parent with no SCF.

The existing files of the functions touched, each alone with `-m "not slow"` under
`py1.sh`, all pass:

| file | passed |
|---|---|
| `test_hubbard.py` | 35 |
| `test_hubbard_full.py` | 39 |
| `test_hubbard_spinor.py` | 19 |
| `test_keywords.py` | 42 |
| `test_realtime_hubbard.py` | 10 |
| `test_sibling_refusals.py` (with the spinor `TENSOR_MOMENTS` refusal test, whose match `TENSOR_MOMENTS` the new text keeps) | 39 |
| `test_tensor_moments.py` | 19 |
| `test_orbital_basis.py` | 34 |
| `test_calculator.py` | 52 |

The files that reach `_seeded`, `continued_state` and `make_residual` were run the same
way, and they pass too:

| file | passed | skipped |
|---|---|---|
| `test_continuation_machinery.py` | 21 | 53, all because the worktree has no QE tree |
| `test_residual_solver_refusals.py` | 3 | |
| `test_residual_spinor_u.py` | 9 | |
| `test_residual_fields.py` | 38 | |
| `test_scf_restart.py` | 36 | 6 |
| `test_textured_seeding.py` | 2 | |
| `test_unreachable_combinations.py` | 21 | |
| `test_checkpoint_scope.py` | 18 | |
| `test_hubbard_seed.py` | 6 | |
| `test_seed_symmetry.py` | 4 | |

No test asserted the old blanket refusal of a collinear `TENSOR_MOMENTS` card.

## The protocol at 2x2x2 (D22)

The protocol is FeO of the guide at 2x2x2 under `nosym` (one run under the group of its
seed), plain mixing at beta 0.3 and `conv_thr = 1e-11`. Each run took one D22 core
through `slot.sh`, three at a time. The seed is on the sheet of state (c): beta0 = 64
degrees, with chi the one of theta/2 and theta/2 + 180 nearest to 0, 120 or 240. There
are 15 SCFs: the 13 of the design, plus the two small steps of check 9.

The 15 runs follow. The energy is measured from the free run, -174.533636707 Ry, and chi_m is given in -180 to 180 degrees.
The seed of each run is on the sheet chi_m = theta/2 (the 150 degree run on chi = 255, that is -105). Every run stays on its seed's sheet: chi_m is theta/2 to 0.1 degrees,
or theta/2 - 180 for 150. Every run is an insulator, with a gap of 1.50 to 1.53 eV on the mesh.

| run | targets (deg) | lambda (Ry) | theta, Fe1 / Fe2 (deg) | abs tau | chi_m (deg) | E - E(free) (mRy) | penalty (Ry) | verdicts | it |
|---|---|---|---|---|---|---|---|---|---|
| free30 | free | - | 0.000 / 0.000 | 0.7057 | 0.00 / 0.00 | +0.0000 | - | - | 36 |
| held30_l1 | 30,30 | 1.0 | 29.567 / 29.567 | 0.7101 | 14.85 / 14.85 | +2.0580 | 2.88e-05 | held, held | 33 |
| held30_l1_release | free | - | 0.001 / 0.001 | 0.7057 | 0.00 / 0.00 | +0.0000 | - | - | 24 |
| held20_l025 | 20,20 | 0.25 | 18.822 / 18.822 | 0.7059 | 9.43 / 9.43 | +0.8556 | 5.26e-05 | held, held | 29 |
| held25_l025 | 25,25 | 0.25 | 23.555 / 23.555 | 0.7060 | 11.81 / 11.81 | +1.3273 | 7.92e-05 | held, held | 27 |
| held30_l025 | 30,30 | 0.25 | 28.307 / 28.308 | 0.7063 | 14.20 / 14.20 | +1.8939 | 1.09e-04 | held, held | 29 |
| held35_l025 | 35,35 | 0.25 | 33.084 / 33.084 | 0.7068 | 16.60 / 16.60 | +2.5498 | 1.40e-04 | held, held | 30 |
| held40_l025 | 40,40 | 0.25 | 37.891 / 37.891 | 0.7080 | 19.03 / 19.03 | +3.2871 | 1.70e-04 | held, held | 30 |
| held30_l4 | 30,30 | 4.0 | 29.891 / 29.891 | 0.7112 | 15.02 / 15.02 | +2.1014 | 7.34e-06 | held, held | 49 |
| held30_25_l025 | 30,25 | 0.25 | 28.346 / 23.516 | 0.7059 | 14.22 / 11.78 | +1.6070 | 9.37e-05 | held, held | 28 |
| held35_25_l025 | 35,25 | 0.25 | 33.158 / 23.479 | 0.7058 | 16.64 / 11.76 | +1.9243 | 1.08e-04 | held, held | 30 |
| held30_0_l025 | 30,0 | 0.25 | 28.560 / -0.256 | 0.7075 | 14.36 / -0.17 | +0.8154 | 4.08e-05 | held, held | 34 |
| held30_m30_l025 | 30,-30 | 0.25 | 28.826 / -28.826 | 0.7162 | 14.56 / -14.56 | +1.3738 | 5.38e-05 | held, held | 33 |
| group30_l1 (group E, i) | 30,30 | 1.0 | 29.567 / 29.567 | 0.7102 | 14.85 / 14.85 | +2.0580 | 2.88e-05 | held, held | 30 |
| held150_l1 | 150,150 | 1.0 | 149.567 / 149.567 | 0.7102 | -105.15 / -105.15 | +2.0579 | 2.89e-05 | held, held | 30 |

### Check 6: the constraint moves the state

The free run from the 30 degree seed goes back to the diagonal at 0. It ends at theta =
3e-4 degrees and E = -174.533636707 Ry, which is state (c) of the Stage 1.0 record to
6.8e-10 Ry, the floor of that record at `conv_thr = 1e-9`. The run held at 30 degrees with lambda = 1 Ry ends `held` at theta = 29.567
degrees on both irons, a miss of 0.433 degrees. Its chi_m is 14.85 degrees, so it stays
on the sheet of its seed (theta/2 = 14.78). It is 2.058 mRy above the free run, with a
penalty of 2.88e-5 Ry. Released, it moves 0.286 per iron (`ns_distance_from_start`).
Two converged copies of one state differ by 1e-4 to 9e-4 in the Stage 1.0 record, so
this is far above them. The released run returns to theta = 1.5e-3 degrees and to the
free energy within 5.8e-12 Ry. The release warning was printed.

The measured slope at 30 degrees is -lambda tau_perp tau_par = 3.81 mRy per radian per
iron, and the miss is 0.43 degrees. DESIGN.md point 5 estimated about 5 mRy per radian and 0.6
degrees.

### Check 7: the slope at the measured tau is the energy

These are the targets 20, 25, 30, 35 and 40 degrees at lambda = 0.25 Ry. The measured
angles are 18.82, 23.56, 28.31, 33.08 and 37.89 degrees.

| pair | dE (Ry) | sum (g1+g2)/2 . dtau | ratio | the same with the target step | sign reversed |
|---|---|---|---|---|---|
| 20 to 25 | +4.7173e-04 | +4.7031e-04 | 0.99699 | 1.05471 | -0.99699 |
| 25 to 30 | +5.6664e-04 | +5.6509e-04 | 0.99727 | 1.05081 | -0.99727 |
| 30 to 35 | +6.5588e-04 | +6.5384e-04 | 0.99689 | 1.04529 | -0.99689 |
| 35 to 40 | +7.3729e-04 | +7.3536e-04 | 0.99738 | 1.03952 | -0.99738 |

So the identity holds to 0.26 to 0.31 per cent over steps of about 4.7 degrees. The
model of the design gave 0.15 per cent at 4 degrees. The target step is off by 4 to 5.5
per cent, so the bound of 1 per cent tells the two apart. The remaining 0.3 per cent is
the trapezoid rule, and this was measured: on the same records, steps of 10 degrees
(20, 30, 40) give 0.9897 and 0.9894, and one step of 20 degrees gives 0.9595. So the
error grows by 3.5 and then 3.9 when the step doubles, close to the square of the step.

### Check 8: lambda

This is lambda = 0.25, 1 and 4 Ry at the target 30 degrees.

| lambda (Ry) | lambda tau_perp | miss (deg) | iterations | wall (s) |
|---|---|---|---|---|
| 0.25 | -0.005215 | -1.693 | 29 | 43 |
| 1 | -0.005371 | -0.433 | 33 | 49 |
| 4 | -0.005421, -0.005414 | -0.109 | 49 | 76 |

So lambda tau_perp is constant to 3.8 per cent over a factor of 16, and the miss falls
as 1/lambda (ratios 3.91 and 3.97). The energy differences match the sum to a ratio of
0.99986 (0.25 to 1) and 0.99769 (1 to 4). The second step is 0.32 degrees, so its
0.23 per cent is not the trapezoid rule. Noise in E cannot cause it either: check 11 shows
that E follows the measured tau to 2e-11 Ry. The candidate is noise in g itself, which
is lambda times the noise of tau_perp, and that grows with lambda. At lambda = 4 the two
irons, which are equivalent, differ by 1.9e-6 in tau_perp. That is 0.14 per cent of g,
which is consistent in size with the 0.23 per cent residual. It is not shown to be its
cause. Plain mixing at beta 0.3 converges at all
three. The iterations grow from 29 to 49, which is the cost of a stiff penalty. The
design's model diverged at lambda = 2 under linear mixing, and the Broyden loop of the
code does not.

### Check 9: two irons with two gradients

All pairs start from (30, 30) at lambda = 0.25 Ry.

| to | dE (Ry) | ratio | the same with the target step |
|---|---|---|---|
| (30, 25) | -2.8692e-04 | 0.99742 | 1.05125 |
| (35, 25) | +3.0325e-05 | 0.99292 | 0.98195 |
| (30, 0), a step of 30 degrees on one iron | -1.0786e-03 | 0.92273 | 1.02963 |
| (30, -30), a step of 60 degrees | -5.2010e-04 | 0.84726 | 1.06277 |

At (35, 25) the two irons move in opposite senses, and dE is the difference of two
terms of about 3e-4. The identity still holds to 0.7 per cent of it, which is 2e-7 Ry.
The target control does not separate there, since both irons carry the same relative
error and it cancels. The large steps fail as a trapezoid fails.

They also say some physics. At lambda = 0.25, holding both irons at 30 costs 1.894 mRy
against the free run, so a single-ion energy would put (30, 0) 0.947 mRy below (30, 30).
It is 1.079 mRy below. And (30, -30) is 0.520 mRy below (30, 30), where a single-ion
energy gives zero, because -30 is the mirror image of 30 on one iron (the operation
C2'[1-10] keeps each iron and turns theta into -theta). So the orbital orders of the two irons couple, and opposite
angles are favoured at 2x2x2. This coupling belongs to Stage 3, and its size is not
converged in k.

### Check 10: no penalty in the total

`frozen_energy` of the free calculation (`without_orbital_constraints().calculation`) at
the final states, minus `result.total_energy`:

| run | frozen - total (Ry) | penalty (Ry) |
|---|---|---|
| free | -4.0e-13 | none |
| held, lambda 0.25 | -1.2e-12 | 1.09e-4 |
| held, lambda 1 | -1.7e-13 | 2.88e-5 |

A penalty that leaked into the total would show at 1e-4. The frozen energy is a route
with no eigenvalue sum, and it reaches the ultrasoft collinear U run at a floor of
1e-12.

### Check 11: the group route and the threefold image

The run held at 30 degrees with lambda = 1 under the group of its seed (E and i, two
operations) ends at theta = 29.5667 degrees, as the nosym run does. Its total is
4.75e-9 Ry above. The target 150 degrees with the seed of the rule (chi = 255, the sheet
of a1g[1-11]) ends at theta = 149.5666 and chi_m = 254.85 degrees, which is the turn by
120 degrees of the 30 degree state, 7.6e-9 Ry below.

Both gaps are the first-order term of point 7 of the review. Each pair of runs differs
in tau by 1e-5 to 3e-5, and sum (g1+g2)/2 . dtau (with the tau of the 150 degree run
turned back by 120 degrees) is 4.77e-9 and -7.57e-9 Ry. What is left is 2.2e-11 and
1.9e-11 Ry. So the covariance holds at the floor of the free runs. The group arm says
only that a run under `with_seed_group` starts and converges: E and i average nothing
here (see "After the second read", F2).

### Cost

A new target is a new `Calculation`, built in 2.0 to 3.7 s on a D22 core, against 4 to
7.5 s for the setup of the parent. The compiled kernels come from the cache. So a scan
over targets costs no setup worth moving into arrays, and the open point of DESIGN.md
on this question is closed. A held run takes as many iterations as the free one from
the same seed: 33 at lambda = 1 against 36. Only lambda = 4 needs more (49).

### The slow file

`tests/regression/test_feo_held_orbital.py` (6 tests) runs 13 of these SCFs: 12 runs and
one release, all but (30, 0) and (30, -30). It asserts the bounds. Each bound sits beside its measured number. A floor is ten times the measured
value. A ratio bound lies between the measured ratio and the control it must reject.
Its six functions were called on the D22 records above, with `_run` replaced by a
loader, and they pass. Its runner, `held_orbital_checks.run`, is a copy of the harness,
so it was run once as a plain script on D22 from a second worktree at `94bebdb9`
(`/l/ladovj1/w-spin-orbital-constraint-v2`). For the held run at 30 degrees with its
release and frozen energy, it reproduces the harness records bit for bit: energy, tau,
release energy and release distance equal, and frozen minus total -1.7e-13 Ry.
The group route (E and i) reproduces its record bit for bit too, with nsym = 2, and
its check against the nosym record gives the same 4.75e-9 and -2.2e-11 Ry.
The file was collected with `--collect-only` (6 tests) and not run through
pytest. The user runs it.

## E(theta) at 4x4x4 (D22)

These are the 14 runs of DESIGN.md point 6. FeO is at 4x4x4 (64 k-points) under
`nosym`, with lambda = 1 Ry, `conv_thr = 1e-10`, plain mixing at beta 0.3, and one D22
core per run, three at a time. The seed of each angle is on the sheet of the rule, and
on the rim (60, 180 degrees) it is `doublet_seed`. The energy is measured from the run
held at 0, which is state (c) of the Stage 1.0 record at 4x4x4. That run gives
-174.572704801 Ry, 1.9e-10 Ry from the record's (c) at `conv_thr = 1e-9`. |m| is the norm of
the block between a1g and the doublet. It is zero on the rim, where the two sheets meet
and chi_m has no meaning.

### Along the valley, both irons at one angle

| target (deg) | theta measured, Fe1 / Fe2 (deg) | abs tau | abs m | E - E(0) (mRy) | dE/dtheta, both irons (mRy/rad) | lambda tau_perp | verdict | chi_m (deg) | gap (eV) | it | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.000 / -0.000 | 0.7661 | 0.3087 | +0.0000 | +0.0054 | -3.62e-06 | held, held | 360.0 / 360.0 | 1.659 | 33 | 170 |
| 10 | 9.944 / 9.944 | 0.7706 | 0.3045 | +0.1019 | +1.1611 | -7.56e-04 | held, held | 5.1 / 5.1 | 1.663 | 32 | 298 |
| 20 | 19.897 / 19.897 | 0.7838 | 0.2913 | +0.3965 | +2.2081 | -1.41e-03 | held, held | 10.1 / 10.1 | 1.650 | 35 | 329 |
| 30 | 29.870 / 29.870 | 0.8082 | 0.2636 | +0.8508 | +2.9530 | -1.83e-03 | held, held | 15.3 / 15.3 | 1.637 | 45 | 272 |
| 40 | 39.876 / 39.876 | 0.8442 | 0.2112 | +1.3899 | +3.0847 | -1.83e-03 | held, held | 20.8 / 20.8 | 1.641 | 45 | 467 |
| 50 | 49.922 / 49.922 | 0.8835 | 0.1223 | +1.8654 | +2.1237 | -1.20e-03 | held, held | 27.1 / 27.1 | 1.585 | 71 | 678 |
| 60 | 60.000 / 60.000 | 0.9021 | 0.0053 | +2.0629 | -0.0011 | +2.32e-07 | held, held | 119.9 / 120.3 | 1.550 | 19 | 90 |
| 120 | 120.000 / 120.000 | 0.7663 | 0.3085 | -0.0000 | -0.0000 | -1.49e-06 | held, held | 240.0 / 240.0 | 1.660 | 33 | 307 |

What this says:

- **Every point is `held` on both irons, and on the sheet of its seed.** The miss is at
  most 0.13 degrees. chi_m is theta/2 to 0.4 degrees up to 30, 0.8 at 40 and 2.1 at 50,
  where |m| has fallen to 0.12. The run at 60 is on the rim (|m| = 0.005), so it enters
  the fit: there the two sheets are one point.
- **The state does not slide to a1g[111].** |tau| grows from 0.766 at the diagonal to
  0.902 at the rim, and the a1g filling of the minority channel falls from 0.222 to
  0.097. A direction alone holds a state that keeps a valley in |tau|, as the cubic
  picture of the design expected.
- **E(theta, theta) has its minimum on the diagonal and its maximum on the rim.** E(60)
  - E(0) = 2.063 mRy for the two irons. Half of it is not the energy of one iron: the
  coupling of the irons enters the diagonal too (REVIEW.md, "The physics at 4x4x4"). E(120) = E(0) to
  4.5e-10 Ry (the period). The slope is zero at 0 and at 60 to 5e-6 Ry/rad, as the mirror
  through each of them requires. It is largest near 35 degrees, at 3.1 mRy per radian
  for the two irons.
- **The fit.** Fitted to the seven energies and the seven slopes at once,
  E = a + b cos 3 theta + c cos 6 theta gives:

  `fit E = a + b cos 3theta + c cos 6theta to 7 energies and slopes: a = +0.9431, b = -1.0210, c = +0.0869 mRy; largest residual 0.1279 (mRy or mRy/rad)`

  `the same fitted to the energies alone: a = +0.9430, b = -1.0224, c = +0.0874 mRy; its slopes against the measured ones: largest gap 0.1232 mRy/rad`

  So the cos 3 theta of the plan carries the curve, with a cos 6 theta of 8.5 per cent
  of it. The fit to the energies alone predicts the measured slopes to 0.12 mRy per
  radian, against slopes of up to 3.1. So the energies and the slopes are consistent
  with each other at that level.
- **The slope identity at 10 degree steps.** The ratio of sum (g1+g2)/2 . dtau to dE is
  0.983, 0.983, 0.980, 0.972, 0.964 and 0.960 from 0 to 60. That is the size of the trapezoid error
  on a curve that turns over within 60 degrees, about (3h)^2/12 = 2.3 per cent for h = 10
  degrees. At lambda = 1 the miss is 0.05 to 0.13 degrees, so the target step gives
  nearly the same number (0.94 to 1.00). This mesh does not test the identity, and the
  2x2x2 protocol does.
- **The cost of a point** is 170 to 680 s on one D22 core, for 19 to 71 iterations. The
  run at 50 degrees, near the rim, is the slowest.

### Off the diagonal: the two irons at two angles

| targets (deg) | theta measured, Fe1 / Fe2 | abs tau, Fe1 / Fe2 | abs m | E - E(0) (mRy) | slope_theta per iron (mRy/rad) | verdicts | chi_m | gap (eV) | it |
|---|---|---|---|---|---|---|---|---|---|
| (0, 120) | -0.004 / 120.004 | 0.7903 / 0.7903 | 0.2822 / 0.2822 | +0.3692 | +0.0394 / -0.0394 | held, held | 0.0 / 240.0 | 1.688 | 41 |
| (0, 240) | 0.004 / -120.004 | 0.7904 / 0.7904 | 0.2820 / 0.2820 | +0.3692 | -0.0397 / +0.0398 | held, held | 360.0 / 120.0 | 1.688 | 37 |
| (0, 60) | -0.068 / 59.975 | 0.7420 / 0.9014 | 0.3313 / 0.0268 | +0.8220 | +0.6559 / +0.3583 | held, held | 360.0 / 40.4 | 1.547 | 41 |
| (60, 180) | 60.023 / 179.977 | 0.8890 / 0.8890 | 0.1037 / 0.1037 | +1.0743 | -0.3127 / +0.3155 | held, held | 207.6 / 272.4 | 1.548 | 34 |
| (30, 150) | 29.965 / 149.948 | 0.8681 / 0.7994 | 0.1569 / 0.2746 | +0.6953 | +0.4640 / +0.5791 | held, held | 16.0 / 255.3 | 1.623 | 101 |
| (30, 270) | 29.948 / -90.035 | 0.7992 / 0.8684 | 0.2748 / 0.1563 | +0.6953 | +0.5805 / +0.4647 | held, held | 15.3 / 136.0 | 1.623 | 87 |

What this says:

- **The two iron orbital orders couple.** With a single-ion energy, (0, 120) and
  (0, 240) would equal (0, 0), since 120 and 240 are diagonals as 0 is. They are 0.369
  mRy above it. So two irons on different diagonals cost 0.37 mRy at 4x4x4, and the
  ferro-orbital diagonal order is the lower one. The two points agree with each other
  to 3.4e-10 Ry, as the mirror C2'[1-10] that takes 120 to 240 on one iron requires.
- (0, 60) is 0.822 mRy above (0, 0), where half of (60, 60) would be 1.031. So moving
  one iron to the rim costs 0.21 mRy less when the other stays on the diagonal.
- At (60, 180) both irons sit on the rim. The run left the rim on both irons
  (|m| = 0.10, |tau| = 0.889) and took the sheets chi = 210 and 270. Its energy, 1.074
  mRy, is far below (60, 60) at 2.063. A rim seed is on no sheet, so this point is
  recorded and not compared along a sheet.
- (30, 150) and (30, 270) are 0.695 mRy above (0, 0), and they equal each other to
  1.3e-9 Ry with |tau| swapped between the irons (0.868 and 0.799). The two are related
  by the translation that swaps the irons and their spins, followed by the turn of 240
  degrees: (30, 150) goes to (150, 30) and then to (30, 270). Under nosym the code uses
  no such operation, so this is an independent check of two held runs. Both stay on the
  sheets of their seeds (chi_m 16.0 and 255.3 against 15 and 255, 15.3 and 136.0
  against 15 and 135). A single-ion energy puts them at the energy of (30, 30), since
  150 is the threefold image of 30, and they are 0.156 mRy below it. With (0, 120)
  above (0, 0) by 0.369, the coupling of the two iron orbital orders changes sign with
  the angle, and a model of Stage 3 needs more than one term for it.
- (30, 150) and (30, 270) took 101 and 87 iterations, against 33 to 45 for the
  diagonal points. Plain mixing at beta 0.3 hovered near an accuracy of 5e-7 for about
  30 iterations before it went down.

These numbers are the input of Stage 3, which maps E(theta_A, theta_B) at fixed spins
onto one model. They are at one spin pattern, the antiferromagnet of the guide, and at
one mesh. 4x4x4 and 6x6x6 agree to 0.012 mRy for (c) minus (b) in the Stage 1.0 record,
and the valley was not repeated at 6x6x6.

## After the second read

A Fable agent read the code and the bounds (`REVIEW.md`, `review_checks/`, commit
`d3f4bf43`). It found no bug in the functional, the potential, the reported total, the
slope or `require_kept_targets` (6840 cases against the group average). The findings and
what was done, in the commits after `d3f4bf43`:

- **F1, the verdict.** `'held'` was every state with |tau| above 1e-3 and tau_par >= 0.
  It now also needs the miss below `HELD_ANGLE` (5 degrees, 2.4 times the largest miss
  measured), the polarization of the doublet |tau| / Tr N above `COLLAPSED_POLARIZATION`
  (0.05) in place of the print threshold of tau, and the held channel still the one the
  entry asked for. Two verdicts were added: `'off target'` and `'channel flipped'`. An
  entry stores the channel it asked for as an eighth field. The verdicts of all 27 held
  runs were recomputed from their stored `ns` with the new code, after checking that
  tau matches the JSON to 4e-16. None changes. The largest miss is 2.1 degrees at
  2x2x2 and 0.13 at 4x4x4, and the polarization is 0.77 to 0.83 (the a1g state of
  Stage 1, which holds nothing, has 1e-6). So the 4x4x4 fit, which now filters on the
  recomputed verdict, is unchanged: a = 0.9431, b = -1.0210, c = +0.0869 mRy. Unit
  tests cover each verdict: (c) against a target of 30 is off target, 89 degrees off
  target, 91 opposite ray, |tau| = 2e-3 collapsed, a flipped trace channel flipped.
- **F2, a group that acts under an active penalty.** The group arm of check 11 (E and i
  on the 30 degree seed) averages nothing, since both irons sit on inversion centres. It
  is now described as a check that the run starts and converges. The cheaper of the two
  runs the reviewer proposed was made on D22. That is FeO at 2x2x2 with a length row
  (target 0, |tau| held at 0.8, lambda = 1 Ry) under the group of its seed (four
  operations, with the mirror C2'[1-10] acting on the doublet, and 6 k-points of 8),
  against `nosym`. Both end `held` at |tau| = 0.79294, so the length penalty pulls
  (lambda (|tau| - 0.8) = -0.0071). The totals differ by 1.92e-8 Ry, and after
  sum g . dtau by 4.4e-12 Ry. The slow file asserts 2e-7 and 5e-11. A fast unit test now
  runs the guard on the cell "pair" under `use_spinflip`, where operations carry one held
  atom and its channel onto the other. Over 7 x 7 targets and every subgroup of one or
  two generators, the guard passes exactly when the group average keeps tau on the rim
  and on both sheets. The hcp Co run, with two Co exchanged in an SCF, was not made.
- **F3, the collinear card.**
  - A row of it was held in an SCF on D22: (2,0,2)_0 of Fe1, FeO at 2x2x2 under `nosym`,
    seeded at state (c), `tensor_moment_penalty = 20`, target the free value plus 0.05
    (card units). The moment went from -0.14906 to -0.09937 against a target of -0.09906,
    which is 99.4 per cent of the shift, in 37 iterations. Both irons stayed on (c). The
    total rose by 1.58e-5 Ry, and the trapezoid from the free state (slope 0) to the held
    one (slope lambda (w - t)) gives 1.54e-5.
  - A first try with a shift of 0.3, which flips the sign of the quadrupole, reached
    99.9 per cent of its target but did not converge in 300 iterations (6.5e-10). The
    unheld Fe2 moved to tau = -0.30, and the state lies 123 mRy above. It is recorded in
    `runs/after_card_0.3.json`, and the slow file uses 0.05.
  - The guard now names the card when the rows are card rows. It says that a card line
    sets one target on every atom of its species, and it gives nosym or separate
    species as the ways out. A unit test matches that text on (2,0,2)_0 under the group
    of FeO. The guide says which moments a collinear run holds and the sign of
    (0,1,1)_0 (minus the spin moment, now pinned by a unit test). Its Limits row no
    longer calls every collinear card an error.
  - `scope.md` and the incompatibility list were not touched.
- **F4, tests that could not fail.** `reversed_ratio` (minus the ratio) is gone. Checks
  7 and 9 now assert three estimates against dE:
  - the record's gradient;
  - a gradient rebuilt in the helper from tau, theta_0 and lambda, which does not read
    the record's gradient;
  - the slope at fixed length times the step of the measured angle. Its sign comes from
    tau_perp alone, and it reads 0.9984 to 1.0045. A potential that pushed the wrong way
    would read negative.

  The target control is still asserted, with a comment that it measures the miss and not
  the code. `require_kept_targets(constraint, None)` is gone from the unit file.
- **F6, the new branch of `_seeded`.** A named start that drops the inherited state now
  warns, and `get_scf` says so. On D22, `run_named_start` ran the free run, derived a
  held calculator from it and passed `starting_ns`. The warning was printed, and the run
  landed on `k2_held30_l1` bit for bit (dE 0.0). The slow file runs it.
- **F7, the bounds.** `FROZEN` is now 1e-11, and the comment of `TURN` gives 1.6e-5 and
  8.5e-5.
- **F8, the lambda residual.** It is not explained, and two causes are now excluded.
  - Convergence: the pair at 1 and 4 Ry rerun at `conv_thr = 1e-13` gives a residual of
    -1.30e-7 Ry, against -1.00e-7 at 1e-11.
  - Noise in g: at 1e-13 the two irons agree in tau_perp to 1.6e-7.
  - A route that shares no gradient was tried: Hellmann-Feynman in lambda,
    dF/dlambda = sum tau_perp^2 / 2. It misses by -1.8e-7 Ry, a size set by
    interpolating lambda tau_perp across the interval, so it does not decide.
  - The docstring of `with_orbital_constraint` now says that 0.25 to 1 Ry is the range
    where the slope was measured clean.
- **F9.**
  - The merge of entries now respects the channel: the same doublet in the other channel
    is a second row, and a `'sum'` row replaces both.
  - A numpy channel is stored as an `int`, and a boolean one is refused.
  - Q is compared on the span of the rows and their images (side at most 2 nfix) and
    not as a dense matrix.
  - `sizing.py` and `piezo.py` pass `nspin`.
  - The two read-outs say how `load_state` treats them.
- **F10.** The real-time door (`_require_a_hubbard_regime`) refuses a held state first,
  and a unit test reaches it through `require_a_realtime_regime` on the ultrasoft FeO.
- **F5.** As the reviewer says, `GROUP_FIRST` cannot tell two nearby states of one
  branch apart. The record no longer claims the group route from it.

- **One more fix, found while rerunning.** Entries built by hand with numpy scalars put an
  array into a static field (equinox warned). `build_constraints` now stores every entry
  in plain Python values.

The fast files were rerun after these fixes, each alone with `-m "not slow"` under
`py1.sh`, and all pass:

| file | passed |
|---|---|
| `test_orbital_constraint.py` | 27, with no warning |
| `test_hubbard.py` | 35 |
| `test_hubbard_full.py` | 39 |
| `test_hubbard_spinor.py` | 19 |
| `test_keywords.py` | 42 |
| `test_realtime_hubbard.py` | 10 |
| `test_sibling_refusals.py` | 39 |
| `test_tensor_moments.py` | 19 |
| `test_orbital_basis.py` | 34 |
| `test_calculator.py` | 52 |
| `test_continuation_machinery.py` | 21, with 53 skipped for the missing QE tree |
| `test_residual_solver_refusals.py` | 3 |
| `test_scf_restart.py` | 36 |
| `test_hubbard_seed.py` | 6 |
| `test_seed_symmetry.py` | 4 |
| `test_sizing.py` | 23 |

The slow file now runs 19 SCFs: the 13 before, the two length runs, a free run from the
seed at 0 and the card run, and the named start (two SCFs). Its functions were called on the
D22 records and pass. The card test was checked by hand, since the old free record has no
`ns` field (records now carry it). It was not run through pytest.

## What is open

- **The second read by Fable** was done afterwards (`REVIEW.md`). F8 is still open
  (see "After the second read"), and so is the hcp Co run of F2.
- **The deliverables of DESIGN.md step 8** were not built in this stage: the `PLAN.md`
  section, the README row with its `QE` and `Elk` ticks, the guide section in
  `docs/guide/dft-plus-u.md` with an executed snippet and its Limits rows, the notebook
  and the timing. The task did not ask for them. The numbers for them are here.
- **`require_kept_targets` does not test the spinor `TENSOR_MOMENTS` card.** A spinor
  run under a group that does not keep its moment is not refused, as before this stage.
- **The channel swap of `NsSymmetry.images` under `use_spinflip`** is tested by the guard
  on the cell "pair" without an SCF. No SCF ran with it under a constraint, because FeO
  has no operation that swaps the channels.
- **The large-step limit of check 9** says that E(theta_A, theta_B) has to be sampled at
  steps of about 5 degrees for the identity to hold to 1 per cent at 2x2x2.
- **A held total is reproducible to about lambda tau_perp times the noise of tau_perp.**
  At lambda = 1 and conv_thr = 1e-11 that noise is 4e-7 to 1e-6, so the total moves by
  2e-9 to 5e-9 Ry per iron. An energy difference below 1e-7 Ry between held states needs
  the first-order term, as check 11 does.
- **The collinear `TENSOR_MOMENTS` card has one SCF behind it**: the quadrupole of Fe1,
  moved to its target (see F3). It has no identity against the spinor route of the same
  line, which the reviewer proposed on the spinor test cell. `.claude/rules/scope.md`
  and the incompatibility list are not updated. The guide's Limits row is.
- **The slow file never ran several targets in one process.** Each D22 run was its own
  process, and the slow file builds about 40 calculations in one. The fast gate
  (`tools/test-fast.sh`) was not run. The touched files were run alone, as listed above.
- **The guide shows `with_seed_group`** (`docs/guide/dft-plus-u.md`). The two new
  calculator methods are not in the guide, which is part of the deliverables above.
- **E(theta_A, theta_B) at 4x4x4 is one spin pattern and one mesh.** The valley was not
  repeated at 6x6x6. The off-diagonal points say that the coupling of the two iron
  orbital orders changes sign with the angle: +0.369 mRy at (0, 120) and -0.156 mRy at
  (30, 150). How to map it is Stage 3.
- **DESIGN.md said the 4x4x4 runs were to be proposed and not started.** The task asked
  for them on D22, so they were run (14 runs, 90 to 914 s each).
- **The slow file is listed for the user**, below.

## The slow files this stage touches

- `tests/regression/test_feo_held_orbital.py` is new: 13 FeO SCFs at 2x2x2, about 12
  minutes on one core.
- `tests/regression/test_ldau_flavours.py` uses `hubbard_potential`. Its collinear path
  is unchanged without a constraint.
- `tests/regression/test_orbital_seed_scf.py` is Stage 1's. `Calculator._seeded`
  changed, and it uses `with_seed_group` with an explicit `starting_ns`.
- These are the slow tests in the unit files that reach `make_residual`, `_seeded` or
  `continued_state`, deselected in the runs above:
  - `tests/unit/test_residual_spinor_u.py`: the 4 Newton-Krylov tests with a spinor U.
    They have no `TENSOR_MOMENTS` card, so the new guard should pass them.
  - `tests/unit/test_scf_restart.py`: 6 resumes.
  - `tests/unit/test_textured_seeding.py`: 6 seeds.

  No slow test asserts the old `ValueError` of a start next to an inherited seed
  (`grep "two states at once"`). No slow test runs a `TENSOR_MOMENTS` card under Newton,
  robust mixing or real time.
