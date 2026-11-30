# Stage 6d: the per-atom turn during the SCF, measured (2026-11-30)

This is the record of piece 6d of `plans/spin-orbital-model.md`, implemented from
`TURN-DESIGN.md` with the changes of its section "Opus review", on branch
`spin-orbital-turn`. The code is `defuqumat/scf/site_turn.py`, `run_scf(turn_sites=...)`
in `defuqumat/scf/driver.py` (`_turn_sites`, the torque block, the stop, the turn after the
mix) and `rotate_history(..., refit=, isometry=, keep_steps=)` in `defuqumat/scf/mixing.py`.
The runs are the scripts of `turn_runs/`, on D22, one core each through `slot.sh`.

## The outcome in short

**Measured not to win, and left off by default** (`turn_sites=False`), as P85 was recorded.
The plan keeps the piece if the better plain arm over the best turn arm is at least 3 on the
cells that show the slow turn. On the iron pair (A) and the ultrasoft spiral (B) plain Anderson
reaches the reference in 19 and 15 iterations, so neither cell shows the slow turn, and the
best turn arms take 26 and 12 (ratios 0.73 and 1.25). On the PAW + U chain (C), the one cell
that does show it, none of the seven runs reaches a stationary state in 800 iterations, so
there is no count; on the one milestone the arms that cross reach, the relative phase passing
180 degrees, the best turn arm is 1.76 times faster than the better plain arm (164 against
289). Plain Anderson never leaves 92 degrees there, and of the Anderson arms with turns only
the one that drops the history at every turn crosses (at 232) and comes near a stationary state.

What the turn does do, beside the verdict: **under Elk's mixer it is a large gain** (A 87 to 55,
1.6 times; B 164 to 21, 7.8 times; C to 180 degrees 289 to 164, 1.76 times), but plain Anderson
is still faster than Elk's mixer with turns on A and B. The torque is the gradient of the
Harris-Foulkes energy to 2e-6 where the design says it should be, the fixed point does not move
(no turn and the plain numbers to 1e-12 Ry from a converged state), the off path is unchanged
(A0 and B0 rerun on the final code give the same energies and `dr2` to the bit), and every arm
of A and B ends on its reference to 3e-11 Ry.

## What the tests hold

The torque is the derivative of the one-shot Harris-Foulkes energy wherever the design says
it is, and each piece of the operation is checked against its own definition.

| check | number |
|---|---|
| grid torque against `jax.jacfwd` of `<B, turn_density(dm)>` on random smooth fields | 1e-12 of the largest component |
| iron pair, 20 degrees off the ferromagnet, `T_a` against the central difference (h = 1e-3 rad) | 1.2e-8 and 1.0e-8 Ry/rad on 6.17e-3 (2e-6 of it); 1.6e-9 on an axis along x where the torque is 8e-7 |
| ultrasoft oxygen chain at q = b3/4, the phase of the second atom, LDA | 6.5e-10 on 1.57e-3 (4.2e-7) |
| hydrogen spiral with `U H-1s 4.0`, the Hubbard share | 1.7e-9 on 5.38e-3 (3.2e-7); without the share 1.92e-3 off (36 per cent) |
| PAW oxygen chain (`O.pz-kjpaw.UPF`), the PAW share | 1.4e-8 on 9.70e-4 (1.4e-5); without the share 6.95e-4 off (72 per cent) |
| the same ultrasoft chain on `O.pbe-rrkjus.UPF` under `'grad_m'` (recorded, not bounded; `turn_runs/gradm.py`, `gradm.log`) | 9.1e-5 on 1.91e-3, **4.8 per cent**: the cross product misses the term of the field that does not turn rigidly under a rotation that varies in space |
| projected torque at the ferromagnet, a first diagonalisation at 1e-10 | 3.8e-7 to 4.1e-7 Ry/rad, below `site_torque_conv_thr = 1e-6`, so no turn is taken and the run is the plain run to 1e-12 Ry |
| the projection on a density of the code (iron ferromagnet) | the identity to 1e-12 of the largest `|m|` |
| a turn of 0.3 rad of one iron atom | 2.6e-7 of the raw change lies outside the dense list and 1.2e-19 after the projection; the projection removes 6.2e-5 of the largest `|m|` and moves a site moment by 2.1e-6 mu_B |

So the partition, a smoothed Voronoi cell 0.42 bohr wide across the iron bond (the review),
costs nothing measurable: the change a turn makes on the iron pair is band-limited to 3e-7.

**The guards fire, one assertion each** (`tests/unit/test_site_turn.py`,
`test_every_refusal_fires_by_name`, 18 cases): a collinear run or `nspin_mag != 4`, fewer than
two turned atoms (from the moments or from the list), an atom index outside the cell,
`rotate_moments`, spin-orbit coupling, a magnetic field or any constraint, a constraint on `ns`,
`nosource`, a meta-GGA, a gradient functional under `'kubler'` with a signed axis (and a
parallel start under LSDA, `'grad_m'` with an axis, are admitted), a run with symmetry,
`lelfield`, `mixing_mode = 'robust'`, a residual solver, `mixing_space = 'g'`, and k-point
pools; and `site_turn_history` outside `'rotate'`, `'drop'`.

**Each test fails on its mutation** (patch, run, `git checkout`):

| mutation | tests that failed |
|---|---|
| the torque's cross product reversed (`B x dm`) | 2 of 2: the jvp test, the one-shot gradient |
| the step's sign reversed in the driver | 2 of 2: the sign in a run, the closing of the displaced pair |
| the mask dropped in the driver (every atom active) | 1 of 1: the masked run against the plain run |
| the masked atom's rows dropped from the frozen set | 1 of 1: the stepper's mask test |
| another atom's weight on the PAW share (`at_atoms[::-1]`) | 1 of 1: the PAW share against the difference |
| `refit` dropped from the history's turn | 1 of 1: the wiring of the fit vectors |
| the projection dropped | 1 of 1: the change on the dense sphere |
| the step's sign reversed in `projected_gradient`, after the driver's block moved there (`8ee41cca`) | 1 of 44 of the gate's file: the step closes an exchange pair |
| the mask dropped in `projected_gradient` | 1 of 44 of the gate's file: a small moment is masked |

The first seven ran on `371124f4`, where the sign and the mask of the driver were caught only by
the SCF tests, now slow; the last two put both in the gate. After each, `git checkout` of the
mutated file, and `git diff --stat` of the mutated files was empty after all nine.
The calculator's neighbours (`test_calculator.py`, `test_empty_band_threshold.py`,
`test_degeneracy_tolerance.py`, `test_startingwfc.py`, `test_state_across_boundaries.py`,
`test_robust_mixing.py`, `test_orbital_constraint.py`, not slow) pass, 172, with the seven new
options in `SHARED_OPTIONS`; `test_rotating_moments.py` and `test_rho_ddot_fit.py` pass unchanged
(81 with `test_site_turn.py`).

## The measurement

Every arm runs to `conv_thr = 1e-13` or to its cap (600 iterations, 800 on cell C), so that
no arm stops at the cell's `conv_thr` with its angle still moving (the review). The count is
the first iteration after which `history[i]['total_energy']` stays within 1e-8 Ry of the
reference; beside it the first iteration with `dr2` below the cell's `conv_thr` (1e-9 on A,
1e-10 on B and C). Davidson steps are `history[i]['davidson_iterations']` summed over the run.
The arms: 0 plain Anderson at the file's 0.3; 1 plain Elk's mixer at 0.05; 2 turns, Anderson,
the defaults (`'rotate'`, start 1e-3, trust 0.3 rad, width 0.7 bohr, `site_torque_conv_thr =
1e-6`); 3 as 2 with `site_turn_history = 'drop'`; 4 as 2 with `site_turn_start = 1e-5`;
5 turns with Elk's mixer at 0.05.

### Cell A, the iron pair released from 90 degrees

`fe2-canted-nosoc.in`. The reference is the ferromagnet along y at `conv_thr = 1e-11`,
-111.1918049301 Ry in 16 iterations, 1.86824 and 1.86837 mu_B (`ref.py fm`; P187 has
-111.1918049294). The start is the state held at 90 degrees by `'atomic fsm direction'` under
Elk's mixer, -111.1444926915 Ry in 71 iterations at 89.9997 degrees with 2.13567 and 2.13617
mu_B (`ref.py held`; P187's arm A had -111.1444926752 in 72), passed as `starting_density` and
`starting_becsum` into the free system.

| arm | count to 1e-8 | `dr2` below `conv_thr` | iterations | turns | Davidson steps | wall s | final E (Ry) | E - E_ref | angle or relative phase | lengths (mu_B) |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 plain Anderson | **19** | 19 | 25 | 0 | 69 | 16 | -111.1918049301 | -2.1e-11 | 0.000 deg | 1.8682, 1.8684 |
| A1 plain Elk 0.05 | 87 | 88 | 148 | 0 | 264 | 55 | -111.1918049301 | -2.0e-11 | 0.001 deg | 1.8682, 1.8684 |
| A2 turns, Anderson | **26** | 26 | 36 | 22 | 89 | 36 | -111.1918049301 | -2.1e-11 | 0.000 deg | 1.8682, 1.8684 |
| A3 turns, `'drop'` | 84 | 90 | 97 | 36 | 401 | 48 | -111.1918049301 | -2.1e-11 | 0.000 deg | 1.8682, 1.8684 |
| A4 turns, start 1e-5 | 28 | 30 | 35 | 12 | 100 | 18 | -111.1918049301 | -2.1e-11 | 0.000 deg | 1.8682, 1.8684 |
| A5 turns, Elk 0.05 | 55 | 60 | 104 | 44 | 184 | 31 | -111.1918049301 | -2.0e-11 | 0.001 deg | 1.8682, 1.8684 |

**Cell A does not show the slow turn.** Plain Anderson takes the pair from 90 degrees to the
ferromagnet in 19 iterations. The design's evidence of a slow turn on this cell was another
run: P187's "59 degrees after 100" (`notes/sublattice-requests/free3.py`) held atom 0 along x
by the constraint at `lambda = 0.02`, with atom 1 free, and started from an Anderson-held state
that had not converged in 100 iterations (84 degrees). So the constraint's feedback field was
in that run, and a free pair released from a converged held state turns fast. Under Elk's mixer the plain run takes 87, and the turn takes it to 55.
The best turn arm (A2, 26) is 1.4 times slower than plain Anderson.

### Cell B, the oxygen spiral with its second phase moved by 40 degrees

`o2-chain-spiral-us.in` at q = b3/4. The reference is the free spiral at `conv_thr = 1e-11`,
-63.0586983785 Ry in 53 iterations, 1.1331 and 1.1330 mu_B, a relative phase of 96.99 degrees
in the turning frame (`ref.py o2`). The start is the reference with the second atom turned by
40 degrees about the spiral axis (`bstart.py`, which reads 39.97 degrees from the site moments
of `Calculation.site_moments`).

| arm | count to 1e-8 | `dr2` below `conv_thr` | iterations | turns | Davidson steps | wall s | final E (Ry) | E - E_ref | angle or relative phase | lengths (mu_B) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 plain Anderson | **15** | 18 | 20 | 0 | 53 | 17 | -63.0586983786 | -2.4e-11 | 96.995 deg | 1.1331, 1.1330 |
| B1 plain Elk 0.05 | 164 | 188 | 284 | 0 | 427 | 68 | -63.0586983786 | -2.6e-11 | 96.991 deg | 1.1331, 1.1330 |
| B2 turns, Anderson | **12** | 13 | 21 | 11 | 52 | 14 | -63.0586983786 | -2.1e-11 | 96.993 deg | 1.1331, 1.1330 |
| B3 turns, `'drop'` | 80 | 84 | 92 | 50 | 294 | 37 | -63.0586983786 | -2.2e-11 | 96.996 deg | 1.1331, 1.1330 |
| B4 turns, start 1e-5 | 21 | 24 | 26 | 7 | 68 | 17 | -63.0586983786 | -2.5e-11 | 96.995 deg | 1.1331, 1.1330 |
| B5 turns, Elk 0.05 | 21 | 34 | 116 | 17 | 158 | 38 | -63.0586983786 | -2.3e-11 | 96.991 deg | 1.1331, 1.1330 |

**Cell B does not show the slow turn either**: plain Anderson reaches the reference in 15
iterations, below the 60 of the design's branch, so the spiral half of the decision moves to
cell C. Under Elk's mixer the turn is the largest gain measured (164 to 21, 7.8 times), and with
Anderson it is 15 to 12. Every arm ends on the reference to 3e-11 Ry and at its phase to 0.005
degrees.

### Cell C, the PAW + U chain on its ordered branch

The chain of Stage 0, `o2-chain-spiral-us.in` with `O.pbe-kjpaw.UPF` and `HUBBARD
{ortho-atomic}` / `U O-2p 4.0` at q = b3/4, PBE under `'grad_m'` (so the PAW share is a search
direction, and the cross product misses 4.8 per cent on the ultrasoft PBE chain). The start
(`cprep.py`): the free spiral under Anderson converges on the symmetric branch in 122 iterations
(-82.4263653708 Ry, relative phase 3.76 degrees, occupation eigenvalues 0.021, 0.483, 0.512 on
both oxygens, as Stage 0 has it); from it 300 iterations of Elk's mixer at 0.2 leave the
symmetric branch for the ordered one (-82.4510961626 Ry, `dr2` 1.2e-5, relative phase 56.60
degrees, lengths 1.6986 and 1.5843 mu_B, third eigenvalue 0.8805 and 0.9356), still turning.
Arm 1 runs twice, at Elk's 0.05 of the design and at the 0.2 that made the start (the review
of the advisor: the plain arm must not be weaker than the one that made the start).

**No arm reaches a stationary state in 800 iterations**, so the cell has no reference and gives
no count to 1e-8 Ry. What can be compared is how fast each arm turns (`cphase.py`): the first
iteration at which the relative phase passes a level, and the energy and phase at fixed
iterations.

| arm (800 iterations each, none converged) | phase 120 at | 150 at | 180 at | 200 at | E(200) | phase(200) | E(400) | phase(400) | E(800) | phase(800) | lengths at 800 | smallest dr2 | turns | Davidson |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 plain Anderson | - | - | - | - | -82.452227 | 88.3 | -82.452078 | 83.4 | -82.451689 | 77.7 | 1.681, 1.571 | 2.3e-06 | 0 | 2247 |
| C1 plain Elk 0.05 | 247 | 268 | 297 | 382 | -82.452473 | 92.2 | -82.467906 | 201.6 | -82.468108 | 208.4 | 1.549, 1.539 | 7.8e-08 | 0 | 1617 |
| C1 plain Elk 0.2 | 240 | 260 | 289 | 373 | -82.452617 | 94.4 | -82.467919 | 202.3 | -82.468140 | 208.8 | 1.549, 1.539 | 8.4e-08 | 0 | 1672 |
| C2 turns, Anderson | 696 | - | - | - | -82.451959 | 78.9 | -82.452054 | 87.7 | -82.452537 | 99.8 | 1.634, 1.565 | 2.4e-06 | 786 | 2211 |
| C3 turns, `'drop'` | 204 | 221 | 232 | 290 | -82.453392 | 112.7 | -82.467952 | 205.5 | -82.467946 | 205.6 | 1.544, 1.542 | 9.5e-09 | 660 | 1442 |
| C4 turns, start 1e-5 | 256 | - | - | - | -82.451032 | 115.0 | -82.451069 | 120.2 | -82.452123 | 88.6 | 1.659, 1.570 | 2.4e-06 | 107 | 2121 |
| C5 turns, Elk 0.05 | 153 | 164 | 164 | 242 | -82.467337 | 193.6 | -82.467991 | 206.6 | -82.470555 | 229.7 | 1.580, 1.536 | 1.6e-07 | 783 | 1827 |

The reading:

- **Anderson does not converge on the ordered branch, with or without turns.** C0 wanders
  between 77 and 92 degrees with `dr2` never below 2.3e-6, C2 between 79 and 100 degrees
  (786 turns, the largest 0.05 rad, most below 0.01), and C4 (turns from `dr2` 1e-5, 107 of
  them) between 86 and 120. The turn does not cure what keeps
  Anderson there, which is not the angle.
- **The one Anderson arm that leaves 100 degrees is the one with the history dropped** (C3): it
  passes 180 degrees at iteration 232 and settles near 205.6 degrees, -82.4679455 Ry, with
  `dr2` 9.6e-9 at 800 and still falling; it is the only arm of the cell near a stationary state,
  and its energy rose by 3.6e-5 Ry over its last 200 iterations. Dropping the history at every
  turn takes Anderson out of the cycle it is stuck in, which is the mixer, not the angle. Its
  turns do not stop: 82 of the 147 iterations from 651 to 797 take one, at projected torques of
  1e-7 to 4e-6 Ry/rad around `site_torque_conv_thr = 1e-6`, and each drops the history again.
  The torque is linear in the residual, and at `dr2` near 1e-8 this cell's residual torque is
  still at the threshold, so on this cell the threshold sits at the level the SCF itself has
  reached, not at a noise floor (the ferromagnet of cell A has 4e-7 at self-consistency).
- **Under Elk's mixer the turn crosses the barrier earlier**: the phase passes 180 degrees at
  iteration 164 with turns (C5) against 289 and 297 plain (C1 at 0.2 and 0.05), a factor of
  1.76. Both plain arms cross it in a burst (C1 at 0.2: 94 degrees at 200, 186 at 300, with the
  lengths falling from 1.64 to 1.53 mu_B), so the gain is when the burst comes, not a steady
  slow turn sped up.
- **After the crossing every Elk arm keeps moving.** C1 at 0.2 goes from 202.3 to 208.8 degrees
  between iterations 400 and 800 with the energy falling 0.22 mRy and `dr2` rising from 9e-8 to
  1.8e-6; C5 goes from 206.6 to 229.7 degrees with the lengths growing from 1.546 to 1.580 mu_B
  and the energy falling 2.6 mRy, to -82.4705555 Ry, 2.4 mRy below every plain arm at 800. So
  at least one slow mode here is not the relative angle (the lengths and the occupations move
  with it), and C5 may be heading for a lower state than the plain arms. Which state is the
  ordered stationary one at q = b3/4 is not settled by 800 iterations of any arm.

## The decision

| cell | shows the slow turn | better plain arm | best turn arm | ratio | by the rule |
|---|---|---|---|---|---|
| A | no (plain Anderson 19) | 19 (A0) | 26 (A2) | 0.73 | does not win |
| B | no (plain Anderson 15, below the design's 60) | 15 (B0) | 12 (B2) | 1.25 | does not win |
| C | yes (no arm stationary in 800) | no count; 289 to pass 180 degrees (C1 at 0.2) | no count; 164 (C5) | 1.76 on the milestone | does not win |

So the piece is recorded as measured not to win and stays off by default. Its code stays, as
an option with its tests, because the Elk-mixer gain on B is real and the next pieces of Stage
6 may change cell C. Nothing in the README, the guide or `.claude/rules/scope.md` is added for
it, since the task asks for those only if it is kept.

What would change the verdict, in the order I would try it:

- **A cell whose plain Anderson run is slow in the angle alone.** Neither stand-in here is: the
  iron pair and the ultrasoft spiral close fast, and the PAW + U chain is slow in a mode that is
  not the angle (the lengths and the occupations keep moving after the crossing).
- **The secant on the measured motion** of the site moments between two inputs, which includes
  the mixer's own step, in place of the step alone (the section below).
- **The states turned** with the density, four transforms per band, if a cell shows the cold
  start in its Davidson count, which A and B do not.

## What the turn costs, and what is left out

- **The states are not turned** (the design), and the cold start does not show: Davidson steps
  per iteration are 2.47 with turns against 2.76 plain on cell A (A2, A0) and 2.48 against 2.65
  on cell B (B2, B0). Dropping the history costs them instead (4.1 per iteration on A3, 3.2 on
  B3), since the mixer then restarts from a linear step.
- **The design's setup line for PAW**, the smallest `w_a` on each augmentation sphere with a
  warning below 0.9, is not in the code. Measured on cell C instead (`turn_runs/pawweights.py`,
  `pawweights.log`): 0.9953 and 0.9951 on the two oxygens inside `cutoff_r = 1.3` bohr, 3.85
  bohr apart. Cells A and B are ultrasoft, where nothing reads the input `becsum` on the
  real-space layout.
- **`'grad_m'`**: the cross product misses the exact gradient by 4.8 per cent on the oxygen
  chain (the table of the tests). The exact form is one vector-Jacobian product of `v_of_rho`
  per iteration, not written.
- **The stepper's secant is measured on the step alone**, not on the motion of the site moments
  between two inputs, which includes the mixer's own step. Near convergence this gives steps
  too long for the torque: on the iron pair from an atomic seed (a local smoke run, not an arm)
  a step of 9e-4 rad at a torque of 1.1e-6 Ry/rad took `dr2` from 4e-11 to 1.2e-8 at iteration
  38, where the curvature of the relative angle, about 0.05 Ry/rad^2 from the 47 mRy between
  90 degrees and the ferromagnet, asks for 2e-5 rad. The arms of cells A and B ended on their
  references to 3e-11 Ry all the same.
- `turn_runs/` keeps every script; the logs and the JSON traces of the arms (gzipped; `gunzip`
  them into a folder named by `SOTURN_OUT` before `summary.py` or `cphase.py`) are in
  `turn_runs/results/`, and on D22 with the saved states in `/l/ladovj1/review/soturn/`. The
  reruns of A0 and B0 on the final code are `A0_verbose=False` and `B0_verbose=False`.
