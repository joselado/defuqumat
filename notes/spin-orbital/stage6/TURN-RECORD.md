# Stage 6d: the per-atom turn during the SCF, measured (2026-11-30)

This is the record of piece 6d of `plans/spin-orbital-model.md`, implemented from
`TURN-DESIGN.md` with the changes of its section "Opus review", on branch
`spin-orbital-turn`. The code is `defuqumat/scf/site_turn.py`, `run_scf(turn_sites=...)`
in `defuqumat/scf/driver.py` (`_turn_sites`, the torque block, the stop, the turn after the
mix) and `rotate_history(..., refit=, isometry=, keep_steps=)` in `defuqumat/scf/mixing.py`.
The runs are the scripts of `turn_runs/`, on D22, one core each through `slot.sh`.

## The outcome in short

VERDICT_PLACEHOLDER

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

**Each test fails on its mutation** (`patch, run, git checkout`, `git diff` of the mutated files
empty after the seven):

| mutation | tests that failed |
|---|---|
| the torque's cross product reversed (`B x dm`) | 2 of 2: the jvp test, the one-shot gradient |
| the step's sign reversed in the driver | 2 of 2: the sign in a run, the closing of the displaced pair |
| the mask dropped in the driver (every atom active) | 1 of 1: the masked run against the plain run |
| the masked atom's rows dropped from the frozen set | 1 of 1: the stepper's mask test |
| another atom's weight on the PAW share (`at_atoms[::-1]`) | 1 of 1: the PAW share against the difference |
| `refit` dropped from the history's turn | 1 of 1: the wiring of the fit vectors |
| the projection dropped | 1 of 1: the change on the dense sphere |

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

CELL_C

## The decision

DECISION

## What the turn costs, and what is left out

- The states are not turned (the design). TO_FILL
- The PAW check of the design's setup line, the smallest `w_a` on each augmentation sphere with
  a warning below 0.9, is not written. On cells A and B no dataset is PAW; on cell C the two
  oxygens are 3.9 bohr apart with an augmentation radius well inside half of it.
- `turn_runs/` keeps every script; the JSON traces of the arms are on D22 in
  `/l/ladovj1/review/soturn/` and copied in `turn_runs/results/`.
