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
   `conv_thr = 1e-11`, two runs of one held state end with tau 1.5e-5 apart, and their
   totals 5e-9 to 8e-9 Ry apart. That is exactly sum g . dtau, to 2e-11 Ry (check 11
   below). A free total moves only at second order: the release lands 5.8e-12 Ry from
   the free run. So check 11 subtracts that term before it compares the energies.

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

`tests/unit/test_orbital_constraint.py`: 22 tests, 30.6 s under `py1.sh`, all passing.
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
  - The Newton solver and robust mixing refuse the spinor BN cell with
    `TENSOR_MOMENTS`. The same cell without the constraint passes the Newton guard.
  - The release warns, and a walk or a held-to-held continuation does not.
  - `SCFResult.ns_penalty_energy` equals `collinear_constraint_energy` and the sum over
    its records to 1e-13. It is `None`, with no records, without a constraint.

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
1e-10. The run held at 30 degrees with lambda = 1 Ry ends `held` at theta = 29.567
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
0.23 per cent is not the trapezoid rule. It is 1.0e-7 Ry of a dE of 4.3e-5, and it equals
the first-order noise of point 7 of the review at lambda = 4: |g| times 1e-5 on two
irons is 1.1e-7 Ry. The two irons also differ by 7.5e-6 in lambda tau_perp there. Plain mixing at beta 0.3 converges at all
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
1.9e-11 Ry. So the group route and the covariance hold at the floor of the free runs.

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
loader, and they pass. It was collected with `--collect-only` (6 tests) and not run
through pytest. The user runs it.

{{K4}}

## What is open

- **The second read by Fable** of the physics code and of the bounds (DESIGN.md step
  6) was not done in this session.
- **The deliverables of DESIGN.md step 8** were not built in this stage: the `PLAN.md`
  section, the README row with its `QE` and `Elk` ticks, the guide section in
  `docs/guide/dft-plus-u.md` with an executed snippet and its Limits rows, the notebook
  and the timing. The task did not ask for them. The numbers for them are here.
- **`require_kept_targets` does not test the spinor `TENSOR_MOMENTS` card.** A spinor
  run under a group that does not keep its moment is not refused, as before this stage.
- **The channel swap of `NsSymmetry.images` under `use_spinflip`** was not run with a
  constraint. FeO has no operation that swaps the channels.
- **The large-step limit of check 9** says that E(theta_A, theta_B) has to be sampled at
  steps of about 5 degrees for the identity to hold to 1 per cent at 2x2x2.
- **A held total is reproducible to about lambda tau_perp times 1e-5.** That is 5e-9 Ry
  at lambda = 1 and conv_thr = 1e-11. An energy difference below 1e-7 Ry between held
  states needs the first-order term, as check 11 does.
- **The slow file and the 4x4x4 runs are listed for the user**, below.

## The slow files this stage touches

- `tests/regression/test_feo_held_orbital.py` is new: 13 FeO SCFs at 2x2x2, about 12
  minutes on one core.
- `tests/regression/test_ldau_flavours.py` uses `hubbard_potential`. Its collinear path
  is unchanged without a constraint.
- `tests/regression/test_orbital_seed_scf.py` is Stage 1's. `Calculator._seeded`
  changed, and it uses `with_seed_group` with an explicit `starting_ns`.
