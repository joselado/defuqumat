# Stage 6d: the second read of the per-atom turn (2026-12-01)

This is an independent read of the code of piece 6d on branch `spin-orbital-turn`, the diff
`b6bfec66..49275554` of `defuqumat/` and `tests/`, against `TURN-DESIGN.md`. I read the code
first and the record `TURN-RECORD.md` and `PLAN.md` P214 only after. I changed no code. The
scripts and their logs are in `review_turn/`, each run locally, one Python at a time, with the
package of the worktree (`defuqumat.__file__` printed first).

The short answer. The code does what the design says, and I found no error in the physics or in
the wiring: the torque, the turn, the history and the stepper each check out, several of them
to round-off by a route that shares no code with the test that already covers them. The fast
gate is the weak point: it never reaches `SiteTurn` or `_turn_sites`, so 11 of the 28
mutations I ran survive it, among them the history not turned at all. A script without an SCF,
about 12 s, kills all eight of those I ran against it. Nothing blocks the merge: a plain run is
bit-identical to the base commit, and the torque in cell C's own regime is 1.2 per cent off the
energy's derivative (on one state six iterations from atoms, not on the ordered branch). The verdict "measured not to win" is right in substance and too strong in
wording: cells A and B could not have shown a factor of three, so the verdict rests on cell C
alone.

## What I checked and found right

Each line is a statement of the code with its evidence.

- **The torque and its sign.** `site_torques` is `(Omega/n) sum_r w_a (m_out - m_in) x B_in`
  with `B_in` the components 1 to 3 of the input `v_scf` (`site_turn.py:227-240`), and the
  driver calls it with `rho`, `rho_out`, `potential.v_scf` before the mix, where all three are
  still the input's and the output's (`driver.py:10830-10848`; `potential` is rebuilt from
  `rho` only at the top of the next iteration, `:10292`). It is the derivative at zero of
  `<B, turn_density(dm)>`, which the fast test holds to 1e-12. The stepper gets
  `dE/domega = -TURN_SIGN T` (`projected_gradient`), so the step is along `+T`, down the
  Harris-Foulkes energy, as the design derives.
- **Zero at self-consistency for every functional, weight and mask.** The three blocks are
  linear in `m_out - m_in`, `becsum_out - becsum_in` and `ns_out - ns_in`, with nothing else
  read from the output. A zero residual gives exactly zero (`assert ... == 0.0` in the fast test,
  for a field not parallel to `m`). The mask only freezes rows of the step, so it cannot make a
  zero torque nonzero.
- **The PAW and Hubbard shares go through `at_atoms` to the right atom.** `wiring.py`, sections
  2 and 3: the PAW share of `SiteTurn.torques` on the PAW oxygen spiral and the Hubbard share on
  the hydrogen spiral with a U, against a central difference of the pairing of the quantity
  turned by `SiteTurn.turn` itself, every atom and axis: 1.7e-9 relative for both (h = 1e-4, so
  this is the truncation). With one turned atom, so that the second atom is a ligand with
  `w_0(tau_1) = 1`, the PAW share of the ligand lands on atom 0, 1.7e-9 again. The Hubbard
  pairing `Re sum(spin_turned_ns(dN) v_ns)` is the global turn's `_hubbard_torque` on the
  residual, the same convention.
- **The pointwise turn keeps `n` and `|m|`.** `turn_vectors` is Rodrigues with `sin t / t` and
  `(1 - cos t)/t^2` as functions of `t^2`, the series below 1e-8 under `jnp.where` with a safe
  argument (`site_turn.py:143-168`), so no norm is taken at zero. The charge channel is copied.
  Equal steps of every atom are the global `rotate_texture` (fast test, 1e-13).
- **The band limit.** `SiteTurn.turn_grid` adds the projected change to the unprojected input,
  so a part of the input outside the sphere is left as it was. A one-atom turn of 0.3 rad of a
  band-limited density leaves 3.2e-16 of its change outside the dense list (`wiring.py`,
  section 1). On a spiral the pair is projected on `_spiral_pair_index`, and an equal turn
  about `z` of a pair on the displaced list is the global rotation to 1.2e-15 (section 4).
- **`becsum` and `ns` turn rigidly at `Omega(tau_b)`.** `omega_at` is `at_atoms.T @ omegas`,
  `turn_becsum` rotates channels 1 to 3 per atom, `turn_ns` applies `rotate_ns` per slot at the
  slot's atom (`calculation.hubbard.atoms`). The fast test holds both against `rotate_texture`
  and `rotate_ns`.
- **The history, under the default fit, in cell C's own layout.** `wiring.py` builds an
  Anderson history with `_mix` itself, under `_rho_ddot_metric`, on the iron pair (density and
  ultrasoft `becsum`) and on the PAW PBE chain with `ortho-atomic` U (density, PAW `becsum` and a
  complex `ns`). A zero step through `_turn_sites` keeps every entry and recomputes each fit
  vector bit for bit equal to the one `_mix` stored (0.0 on both cells), which holds the
  driver's unpacking against `_mix`'s packing, the `ns` view included. Equal steps turn every
  block of every stored input and residual by the global rotation (7e-16; 1.2e-15 on the
  chain) and every `ns` block by `rotate_ns` (0.0), and each fit vector is the metric of its
  turned residual (0.0). The Gram matrix is dropped (`isometry=False`). `'drop'` empties the
  history. Elk's mixer keeps `_betas` and turns `_previous` (5.6e-17).
- **The joint stepper.** One BFGS inverse Hessian in `3 N_t`; the gradient and the step are
  projected on the complement of orthonormal rows (every component of a masked atom, the turn
  about each atom's own site moment, the common rotations of the active atoms; on a spiral `x`
  and `y` of every atom and the common phase), and a dependent row is dropped by the diagonal
  of the QR. The three changed rules are in `propose`: the bound on the largest per-atom
  `|omega_a|`, halving to half the last step on `g . s > 0` with a floor of `trust / 1024`, and
  the fallback along `-g` growing by 1.5 a step. A change of the active set forgets the
  curvature; the mask has the 1.25 hysteresis.
- **The turn acts on the next input only.** The torque and `accuracy` are read before the mix,
  the stop is decided on them, a converged iteration breaks with `rho = rho_out` before the mix
  (`driver.py:11162`), and the turn sits after the mix and the field steps and before the
  checkpoint (`:11512-11528`). The history's `site_moments` are of `rho_out`
  (`calculation.site_moments(rho_out)`, `:11014`), so the angle traces of the record are of the
  outputs and are not touched by the turn.
- **No traced branch, no dtype, no `np.asarray` on a derivative.** Everything in `site_turn.py`
  runs eagerly on the host or op by op; the only branch on an array value is the `jnp.where` of
  the series. Real dtypes come from `cell.precision.real` or from the arrays (`astype` of the
  rotation matrices to `becsum`'s, of `omega` to the field's, `spin_turned_ns` in `ns`'s); the
  float64 of `site_frozen_rows`, `projected_gradient` and the stepper is host-side state. The
  `np.asarray` calls are on results, after `jax.jacfwd` has returned.
- **The guards.** Every refusal of the design's list is in `refuse_turning_sites`, plus
  `lelfield`, and each fires in `test_every_refusal_fires_by_name` (18 cases and the history
  name); `run_scf` reaches the guard before the loop (`test_run_scf_reaches_the_guard_before_the_loop`).
  That test calls the guard on a `SimpleNamespace`, and several guards read with a default
  (`getattr(system, "nosource", False)`, `getattr(hubbard, "constraints", None)`,
  `getattr(pools, "size", 1)`), which would pass silently on a wrong name. So
  `review_turn/guards.py` calls the guard on real `Calculation`s built from inputs that carry
  each regime (`guards.log`): `'atomic fsm direction'`, `nosource`, symmetry on, a real
  `Pools` of size 2, PBE under `'kubler'` from a parallel start, spin-orbit coupling
  (`fe2-canted-soc.in`), and `TENSOR_MOMENTS` on the spinor BN + U at `soc_scale = 0` and on the
  oxygen spiral + U all fire with their own message; the plain pair, PBE on the default branch
  from a parallel start, and both U cells without the card are admitted. The checks of
  `site_turn_width <= 0` and `site_turn_trust <= 0` raise and have no test.
- **Off by default.** `turn_sites=False` leaves `site_turn = None`, so no line of the new loop
  code runs, and the new keywords of `rotate_history` default to the old behaviour on both
  mixers. Measured: five iterations of the iron pair from atoms, with Anderson and with
  Elk's mixer, give the same `total_energy` and `accuracy` to the bit with the package of
  `b6bfec66` and with the branch, both on cores 0 to 3 (`review_turn/offpath.py`,
  `offpath.log`).

## Findings, ranked

- **The fast gate never reaches the driver half of the turn** (medium). `SiteTurn` is not
  instantiated and `_turn_sites` is not called by any fast test, so the projection, `omega_at`,
  the shares through `at_atoms`, the packed history and its `refit`, the plan's form in place of
  the residual and the stop condition are held only by `test_site_turn_scf.py`, which is slow.
  Of 28 mutations (`review_turn/mutate.log`), 11 survive the gate: the bound on the whole
  vector (the finding on the per-atom bound below), the projection removed, the PAW share off,
  the Hubbard share off, the ligand share dropped, `omega_at` set to zero, the plan's form in the driver, the stop
  condition dropped, the history not turned, `refit=None` (so the history is dropped at every
  turn), and the `becsum` blocks of the history left unturned. `review_turn/wiring.py` needs no
  SCF (four `Calculation` setups, about 12 s, and under a second of work) and kills all eight of
  those I ran against it (`mutate_wiring.log`). The two driver mutations of the torque's input
  and of the stop are killed by no fast check, and need one or two iterations of the iron pair.
  Correction: move the checks of `wiring.py` into a fast test file with the iron pair and the
  hydrogen spiral as module fixtures (2.7 s and 1.2 s to build), and the PAW chain (3.9 s) only
  if the gate's budget allows it.
- **The stop on an absolute torque silently tightens the run by orders of magnitude** (medium,
  usability). `T_a` is linear in the residual, so it goes as `sqrt(dr2)`: in the arms' traces
  (`review_turn/traces.py`, `traces.log`, part 2) the median of `T / sqrt(dr2)` is 0.19 on the iron pair (A2, A4), 0.07 to 0.15 on the ultrasoft spiral, 0.01
  on the PAW + U chain. With `site_torque_conv_thr = 1e-6` the iron pair stops only at `dr2`
  of 4e-12 to 1e-11 (A2 from iteration 29, A4 from 33), whatever `conv_thr` the caller gave. At
  `pw.x`'s default `conv_thr = 1e-6` that is five orders tighter than the plain run, and on
  cell C the threshold sits at the level the SCF reaches, so the turns never stop. The record's
  counts are not affected, since they are read on the energy. Correction: stop on an angle, the
  largest per-atom length of the step the stepper would take (`|H g|`), against a tolerance in
  degrees as `FSM_ANGLE_TOLERANCE` does for the constraint, or resolve the default threshold
  from `conv_thr`.
- **The verdict's wording claims more than cells A and B can carry** (medium, record).
  With the arms' start threshold, `dr2 < site_turn_start = 1e-3` (no arm had a larger one),
  the first turn on cell A is at iteration 7 of plain Anderson's 19 (`traces.log`, part 1), so
  even a turn that closed the angle at once could not count fewer than 7, a ceiling of
  19/7 = 2.7. On cell B the turn closes the angle by iteration 3 (energy 3e-5 above the
  reference, against iteration 10 plain), and plain Anderson needs five more iterations from
  the same 3e-5 to 1e-8. If the turn arm needed no fewer, its count is near 8 and the ratio near
  15/8 = 1.9; this is an estimate from plain's tail, not a bound. Neither cell could have
  read 3, so their ratios (0.73, 1.25) say nothing for or against the rule. The record does say
  that they do not show the slow turn, but its decision table and P214 file them as "does not
  win". Correction: write "A cannot show a factor of three with the arms' start threshold
  (ceiling 2.7), and B is not expected to (about 1.9); the verdict rests on C", and keep the energy count of B beside the iteration at which the angle
  closes (3 against about 12), which is what the turn changes there.
- **Cell C has no plain control for the arm that drops the history** (low, record). C3 turns at
  660 of 800 iterations and resets Anderson at each, which makes it nearly a linear mixer with
  turns. "Dropping the history takes Anderson out of the cycle it is stuck in, which is the
  mixer, not the angle" is a hypothesis that a plain Anderson arm reset at the same iterations,
  or plain linear mixing at 0.3, would test. Correction: run that arm before the sentence stays.
- **The milestone ratio on C is 1.5 to 1.6 on energy levels** (low, record). C5 passes 150 and
  180 degrees at the same iteration, one hop, so the 1.76 is read at a jump. The iteration at
  which each arm first reaches a common energy (`traces.log`, part 3; whether it stays below was
  not checked) gives 157 against 235 (-82.455 Ry), 177 against 273
  (-82.465), 208 against 325 (-82.4675) and 421 against 675 (-82.468) for C5 against plain Elk
  at 0.2, ratios 1.50 to 1.60. Correction: quote the energy levels beside the phase, and the
  verdict does not change.
- **A turn of the history costs a fifth of an iteration on the iron pair** (low, performance).
  `_turn_sites` with eight entries takes 0.21 s here (median of three, `wiring.log`), against
  about one second an iteration on this cell after compiling (`test_site_turn_scf.py`'s
  docstring); the grid torque and the site moments take 4 ms. The design says a turn is "small
  beside an iteration". The cost is 16 eager calls of `SiteTurn.turn`, each with its transform
  pair, and eight eager `metric` calls. Correction: one `jit` of `turn_grid` per grid, mapped
  over the stored entries, or say the number in the record's cost section.
- **The per-atom bound is not held by its test** (low, test). The mutation that clips the norm
  of the whole vector survives, because `test_the_step_is_bounded_per_atom_and_halves_after_a_sign_change`
  asserts `<= 0.3`, which both forms satisfy. Correction: after the radius has grown, assert that
  the largest per-atom step equals the trust, which a bound on the whole vector of three unequal
  atoms makes smaller.
- **Two guards are behind the argument, not the state** (low). `refuse_turning_sites` reads the
  `mixing_space` argument, not the resolved space; it is safe while
  `DEFAULT_MIXING_SPACE = 'r'`, and the backstop in `_turn_sites` fires only under `'rotate'` and
  has no test. `atoms=True` reads `system.local_moments`, so a run seeded by `starting_density`
  on a system without starting moments is refused as having fewer than two atoms. Correction:
  pass `resolve_mixing_space(mixing_space, mixer)` to the guard; say the second in the docstring.
- **The design's PAW setup warning is not in the code** (low). The smallest `w_a` on each
  augmentation sphere, with a warning below 0.9, was measured once by hand (0.995 on cell C).
  The record says so. Correction: add the four lines at setup, or drop the sentence from the
  design.

## The bounds of the tests against what they measure

Every bound in the two new test files is set from a measured value written beside it, and where
the miss of the mutation it names is recorded, the bound sits far below it. I read these and
did not run the slow file. The one-shot gradient on the iron pair is
bounded at 2e-5 of the torque against a measured 2e-6; the spiral phase at 1e-5 against 4.2e-7;
the Hubbard share at 1e-5 against 3.2e-7, with 36 per cent off without it; the PAW share at
1e-4 against 1.4e-5, with 72 per cent off without it; `REMOVED_BOUND` and `MOVED_BOUND` are
about three times their measurements (6.2e-5 and 2.1e-6). The fast stepper tests bound the
closing of the cosine at 1e-3 degrees after 20 steps, where the prototype takes 6 to 11.

The tight one is `test_a_converged_state_takes_no_turn_and_gives_the_plain_numbers`: it asserts
the projected torque at the ferromagnet below 1e-6, on a measured 3.8e-7 to 4.1e-7. That is a
margin of 2.5 on a noise level set by `diago_thr_init = 1e-10`, and 1e-6 is also the default
stop threshold, so a change of the eigensolver's floor can make this test, and every run with
turns from a converged state, turn when it should not. Correction: state the dependence on
`diago_thr_init` in the test, and see the finding on the absolute threshold.

## The torque in cell C's own regime

Cell C carries the verdict, and no test checked the torque there: PBE under `'grad_m'`, the
PAW share under a gradient functional and an `ortho-atomic` U together. `review_turn/ctorque.py`
takes the chain six iterations from atoms (site moments 1.685 and 1.688 mu_B), turns the second
atom by 25 degrees about the spiral axis, and compares the phase torque with the central
difference of the one-shot Harris-Foulkes energy (h = 1e-3 rad):

| torque | -T_1z (Ry/rad) | miss against dE/dphi_1 = 9.722e-3 |
|---|---|---|
| all shares | 9.606e-3 | 1.16e-4, 1.2 per cent |
| without the PAW share | 9.948e-3 | 2.26e-4, 2.3 per cent |
| without the Hubbard share | 5.987e-3 | 3.74e-3, 38 per cent |

So the search direction of C is the gradient to about one per cent, the Hubbard share is
needed and right in sign and size, and the PAW share under PBE helps by half of what is left. C
judges the method and not a broken torque. This is one state on the symmetric side of the
chain; the ordered branch of the record's start was not reproduced here.

## My view of the verdict

"Not kept" is right. "Measured not to win" is right in substance for the one cell that could
show a win, and I would word it as "not shown to win". On cell A and B the plain Anderson
run has no slow turn to cure, and by the ceilings above neither cell could have read 3 whatever
the turn did, so their ratios carry no evidence. On cell C a factor of three was possible
(plain Elk crosses 180 degrees at 289, so 96 would have been needed) and the best arm reached
164 on the phase and 1.5 to 1.6 on energy levels, so there the rule is measured and not met.
One thing on C is unfair to the turn and one to the plain run, and I do not expect either to
move the ratio to 3:

- Against the turn: the secant of the stepper is taken on the step alone, while the mixer also
  moves the angles, so `g . s > 0` and the halving fire on the mixer's motion. On C2 the 786
  turns are mostly below 0.01 rad. The record names this as the first thing to try.
- Not against the turn, as I first suspected: the torque under `'grad_m'` with the PAW and
  Hubbard shares is within 1.2 per cent of the gradient in C's regime (section above).
- Against the plain run: plain Anderson on C was run at the file's `mixing_beta = 0.3` only, and
  C3's crossing has no plain arm with the same resets.

One more reading of the setup. The slow turn the design cites on the iron pair, P187's 59
degrees after 100 iterations, was a run with atom 0 held by `'atomic fsm direction'` and atom 1
free (the record's cell A paragraph), and `turn_sites` refuses any constraint (`guards.log`). So
on iron the option was measured on the free release, where the effect is absent, and refuses
the regime where it was seen; the design lists turning the free rows of a held run as an open
point. The other evidence, Stage 0's chain, is cell C, and that one was measured.

Beside the verdict, the clearest gain in the data is under Elk's mixer (B 164 to 21), and on B
with Anderson the turn closes the angle in 3 iterations where plain takes about 12; the energy
count hides that, because the rest of the state still needs its own iterations.

## What was not verified

- No slow test was run, by the rule. `tests/regression/test_site_turn_iron.py` has never been
  executed (P214 says so), and its bound of 40 iterations rests on arm A2's 26 on D22.
- No SCF arm was rerun; the traces read are the record's own JSON files.
- The stop-condition mutation and the plan's-form mutation in the driver are killed by no fast
  check, and I did not run the slow file to confirm that it kills them. The slow closing test
  converges with or without the torque stop, so I expect the stop mutation to survive it too.
- The history turn on Elk's mixer with `ns` and PAW `becsum` is checked only on the iron pair's
  layout; the per-component step lengths are kept across a turn that mixes the components,
  which the design accepts and I did not measure.
- `'grad_m'` and the PAW share under a gradient functional are search directions by the
  design; the size of the miss is measured on the ultrasoft chain (record) and on cell C's
  regime here, not on the iron pair.
