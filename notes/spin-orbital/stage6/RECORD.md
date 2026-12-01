# Stage 6a and 6b: the walking scan and the frozen landscape, the record

This file is the record of the code of Stage 6 (the transport, 6a, 6b) of
`plans/spin-orbital-model.md`. The convention it implements is
`notes/spin-orbital/stage6/TRANSPORT.md`.

## The acceptance of 6b, fixed before the first curvature run (2026-11-30, 23:00)

The check is the ratio

    R = [E_frozen(q + dq) + E_frozen(q - dq) - 2 E(q)] / [E(q + dq) + E(q - dq) - 2 E(q)]

of the frozen curvature to the converged one, the symmetric form of the plan's
`[E_frozen(q') - E(q) - grad E.(q' - q)] / |q' - q|^2` (the linear term cancels, so no
`dE/dq` is needed; the step-free form below does use `compute_spiral_gradient`, which has
the Hubbard and the augmentation terms, so the parenthesis of the first version, which said
it does not give them, was wrong; second read, finding 8). It is taken on a cell with one magnetic atom per cell, so that the free
reference has no relative angle to relax, at two values of `dq`.

**6b counts as working if 0.5 <= R <= 2 at both `dq`, and if the copy arm (no transport)
gives an R outside that range or at least twice as far from 1.** Otherwise 6b is recorded
as measured not to work and `J(q)` of Stage 5 is the route.

The ratio on a two-atom cell is recorded too, labelled as contaminated by the relaxed angle
between the atoms (11.4 degrees for dq = 0.06 on the oxygen chain, TRANSPORT.md).

## What was built

- `defuqumat/scf/spiral_transport.py`: `SpiralTransport` (dq, stored crystal positions, lattice,
  width), `site_angles`, `transport_factor`, `transport_density`, `transport_becsum`,
  `transport_ns`, `transport_spiral_state`. The table of TRANSPORT.md, once. `F` is the
  Gaussian-weighted average (width 1 bohr) of `exp(+i dq.d)` over every atom and image, the
  weights taken relative to the nearest image at each point as a running log-sum-exp, so `F` is
  defined in a vacuum. A first version with an absolute cut on the weight changed `F` by 0.15
  between two images of the same atom far from the chain; the test of the stored position caught
  it. Cost: 0.06 s on the hydrogen chain's grid (24, 24, 10), 0.63 s on the oxygen chain's
  (45, 45, 24), after the images whose centre is farther than the reach from the whole cell are
  skipped (5.6 s before).
- `scf/continuation.py`: `_spiral_transport`, `_SpinTransfer.transport`,
  `ContinuedState.transport`; `promote_density`, `promote_becsum`, `promote_ns` apply it after the
  magnetization decision, in `'carry'` mode only; at the same q it is `None` and nothing is
  touched (the checkpoint resume). `carried_tau` drops `tau` across a transport. The wavefunction
  span is not carried across a transport.
- `workflows/spiral.py`: `run_spiral_scan(warm_start=...)`, with `SpiralScan.iterations`,
  `.ns_distances`, `.warm_start`; `FrozenSpiralLandscape`, `frozen_spiral_landscape` (one
  iteration at `diago_thr_init = 1e-10`, `conv_thr = 1e-300`, the Harris term asserted, refused
  under a field or a constraint and for the `'robust'` modes). `Calculator.get_frozen_spiral_landscape`.
- `paw/gradient.py:281`: the docstring said `e^{+i q.tau}`; it is `e^{-i q.tau}` on `M_+`.

## The tests and what they kill

`tests/unit/test_spiral_transport.py`: seven fast tests, 8 s on this workstation (the synthetic
maps of `becsum` and `ns`, the identity at dq = 0, the properties of `F`, the isolated atom,
`continued_state` on a stand-in result, the guards of the frozen landscape), and four slow ones that
run an SCF of the hydrogen chain with a U (`starting_from` against the converged state at q', the
frozen energy under a common translation, the walking scan, the frozen energy at q' = q), 56 s
together when they were first run, each passed once. Mutants run by hand on the fast set (`sed` on
the module, the fast tests run, the module restored):

| mutant | fast tests that fail |
|---|---|
| `ns[1]` times `exp(+i theta)` | the synthetic `ns` test, `continued_state` on a stand-in |
| `becsum` turned by `+theta` | the synthetic `becsum` test |
| `continued_state` copies (no transport) | `continued_state` on a stand-in |
| the density not transported in `continued_state` | `continued_state` on a stand-in |
| `F` conjugate (`sign = -1` by default) | the isolated atom |
| the phase of `F` from the origin, not the atom | the factor, the isolated atom |

On the first form of the file, with all eleven in the gate, the same mutants also failed the SCF
tests (`starting_from`, the translation). The `becsum` path through `continued_state` on an SCF is
the slow file `tests/regression/test_spiral_transport_augmented.py`, written and not run.

## Which energy `run_scf(max_iterations=1)` returns (the open point of TRANSPORT.md)

The Harris-Weinert-Foulkes functional of the input, by the docstring of `SCFResult.total_energy`
and measured (`runs/harris_order.py`, `.log`): the converged state of the hydrogen chain with a
U at q = 0.25 moved toward the converged state of 0.31 by a fraction eps, one iteration. When eps
doubles, `E - E_scf` grows by 3.98, 3.97, 3.96, 3.95 (second order, 4) and the total without
`harris_correction` by 1.96, 1.92, 1.83, 1.62 (first order, 2). A first version scaled the
transverse density by `1 + eps` instead: that pushes `|m|` past `n` in the tail of a nearly
polarized atom, the exchange-correlation clamps the polarization there, and the ratios ran 4.07,
4.16, 4.38, 5.54 and then 39.8 for eps from 0.004 to 0.01. A perturbation of a spin density must
keep `|m| <= n`; `|F| <= 1` keeps it for the transport.

## 6a, the walking scan

**Hydrogen chain with a U** (`runs/walk.py h`, `local_walk_h2.log`, this workstation), q = 0.25
to 0.43 in steps of 0.03, `conv_thr = 1e-11`, moments 0.928 to 0.823:

| arm | iterations | total | max \|E - E_cold\| (Ry) |
|---|---|---|---|
| cold | 10, 10, 10, 9, 10, 10, 10 | 69 | 0 |
| warm up, transport | 10, 6, 6, 6, 6, 5, 6 | 45 | 3.6e-12 |
| copy walk up | 10, 6, 6, 6, 6, 6, 6 | 46 | 3.3e-12 |
| warm down, transport | 6, 6, 6, 6, 5, 6, 10 | 45 | 3.5e-12 |
| cold, `starting_magnetization = 0.2` | 10, 11, 11, 11, 10, 10, 11 | 74 | 6.4e-12 |

One solution in this range: the walks up and down and the second seed give the cold energies to
6.4e-12 Ry, inside the stop of `conv_thr = 1e-11` (the `scan_widths` docstring has 1.75e-10 at
1e-11 between two widths). `ns_distance_from_start` is 1.2e-3 to 2.0e-3 per point. The gain in
iterations is the warm start's, not the transport's: the copy walk takes 46. What the transport
changes is the first `dr2`: `runs/start_from.py h_u` from q = 0.25 to 0.31, 4.59e-6 against
2.65e-4 for the copy, 6 against 7 iterations, both at the cold energy to 3e-12 Ry. On the oxygen
PAW chain (`start_from.py o2_paw`, D22, `start_o2_paw2.log`) the same: 19 iterations from the
transport and 20 from the copy against 42 cold, the first `dr2` 6.8e-6 against 4.65e-5, both at the
cold energy to 1e-9 Ry (the first try of that script failed on a key name, `start_o2_paw.log`).

**Oxygen PAW chain, two solutions** (`walk.py o2`, D22, `walk_o2.log`), q = 0.25 to 0.37, five
points, `conv_thr = 1e-10`: cold 212 iterations, warm up 109, copy up 110, warm down 114. The
walk up stays on the solution of the cold start to 1.5e-10 Ry for four points, and at q = 0.37 the
cold start lands on another solution 2.61 mRy lower, which the walk up does not reach. The walk
down from that cold point of 0.37 stays on it and finds states 2.3 to 2.5 mRy below the cold
ones at q = 0.25 to 0.34. So on a cell with two solutions a walk follows the branch it starts on,
in either direction, and a cold scan can jump between branches. The record of a walk is the order
of `wavevectors`.

**Timing** (the deliverable): the oxygen walk on one D22 core, the cold scan 167.4 s, the warm
91.4 s (1.83 times faster), the copy walk 74.9 s; the difference of 16.5 s between the warm walk
and the copy is the old `F`, 5.6 s per point measured, now 0.63 s. On the hydrogen chain on this
workstation, after the speed-up, cold 8.1 s and warm 6.8 s (1.19). Neither QE nor Elk has the
transport; Elk's batch spin-spiral walk (`batchdv.f90`, a copy of `STATE.OUT`) was not timed.

## 6b, the frozen landscape: the three checks

**1. One magnetic atom in a large cell** (`frozen.py box`, one H atom at crystal (0.1, 0.05, 0.3)
of a 12 bohr cube, Gamma only, from q = 0.25). The converged E(q) is not flat at the level of
these numbers: it moves by 6.4e-4 Ry at 12 Ry and by 2.8e-4 Ry at 40 Ry over q = 0.15 to 0.5,
basis steps at 12 Ry and, at 40 Ry, a smooth rise that we did not take apart (the images 12 bohr
away, or the basis at this cutoff). So
the bound is on the frozen energy against the converged one, both in the basis of q':

| q' | 40 Ry: E_frozen - E_conv | E_copy - E_conv | 12 Ry: E_frozen - E_conv | E_copy - E_conv |
|---|---|---|---|---|
| 0.15 | 2.1e-7 | 1.24e-4 | 1.8e-6 | 1.30e-4 |
| 0.21 | 5e-8 | 1.98e-5 | 9e-7 | 2.16e-5 |
| 0.29 | 5e-8 | 1.99e-5 | 1.0e-6 | 2.14e-5 |
| 0.35 | 2.6e-7 | 1.24e-4 | 2.8e-6 | 1.33e-4 |
| 0.50 | 1.7e-6 | 7.79e-4 | 7.1e-6 | 8.24e-4 |

**The frozen energy follows the converged one to 1.7e-6 Ry for |dq| up to 0.25 at 40 Ry (7.1e-6 at
12 Ry), and the copy has a spurious curvature: 1.24e-4 Ry at dq = 0.1 and 7.8e-4 at 0.25, that is
`E_copy - E_conv = C dq^2` with C = 1.25e-2 Ry at both cutoffs**, the cost of twisting the moment
inside the atom. The transport removes it by a factor of 450 at dq = 0.25.

**2. A common translation of all atoms** (`frozen.py translate`, D22). Through
`frozen_spiral_landscape`, from q = 0.25 to 0.31, the cell moved by the grid vector
t = (3/45, 0, 10/24), 2 pi dq.t = 9 degrees:

| cell | transported: E_moved - E_home (Ry) | copied |
|---|---|---|
| oxygen PAW | 1.1e-13 | 2.5e-4 |
| oxygen PAW with U | not run through `frozen_spiral_landscape` (no free D22 slot in 33 min, `trans_o2_paw_u.log`) | |

The script of TRANSPORT.md on the oxygen PAW chain with a U (`transport_checks/check_o2_paw_u.log`,
D22, its own transport, not the facade): transported 1.4e-14, all copied 7.4e-3, `ns` copied 7.6e-3 Ry, `ns` with the other sign
3.0e-2, for 2 pi dq.t = 9 degrees. The same script's site identity on two atoms of the
`ortho-atomic` U: `arg tr ns[1]` minus the turning-frame angle at the atom is -12.038 and -50.271
degrees against -2 pi q.x_a = -12.115 and -50.192 (0.08 degrees off), and the moved state at the
same q with `ns` turned is the converged state to 1.0e-10 Ry, with `ns` copied 4.9e-2 Ry above.
So the rule for `ns` holds where the Löwdin orthogonalization mixes the two atoms, which
TRANSPORT.md had left open.

**3. The curvature ratio** (`frozen.py curvature`). The ratio fixed above uses the second
differences of the energies. They carry the steps of the plane-wave basis, built again at each q,
and on these cells the steps are as large as the curvature: on the hydrogen chain with a U at
12 Ry the converged second difference is 0.524 at dq = 0.02 and 0.141 at dq = 0.04 against 0.041
from the gradients, and on the oxygen chain at 25 Ry 4.60 and 0.48. So the literal ratio is
pulled to 1 by construction and could not fail. **The ratio that could fail** takes the converged
curvature K from the gradients dE/dq at the converged states of q0 +- dq (a frozen sphere, no
steps), and the frozen one as K + D(+) + D(-), with D = [E_frozen - E_conv](q')/dq^2, in which the
steps cancel because both are in the basis of q'. It was written into `frozen.py` after the
oxygen log of the literal ratio and before any hydrogen curvature log existed (it is in commit
`c15ff767` at 23:31; the first hydrogen log is of 23:36); the acceptance is the one fixed above,
for both.
Checked at 40 Ry, where the steps are smaller: the literal ratio comes to the step-free one.

| cell, q0 | dq | K_conv (gradients) | R step-free, transport | R step-free, copy | R literal, transport | R literal, copy |
|---|---|---|---|---|---|---|
| H + U, 0.31, 12 Ry | 0.02 | 0.0408 | 1.451 | 9.25 | 1.035 | 1.64 |
| H + U, 0.31, 12 Ry | 0.04 | 0.0395 | 1.458 | 9.47 | 1.129 | 3.38 |
| H + U, 0.31, 40 Ry | 0.04 | 0.0324 | 1.481 | 11.47 | 1.722 | 16.70 |
| H + U, 0.31, 40 Ry | 0.08 | 0.0313 | 1.487 | 11.83 | 1.539 | 12.98 |
| H, no U, 0.43, 12 Ry | 0.02 | 0.0473 | 1.214 | 1.71 | 0.970 | 0.90 |
| H, no U, 0.43, 12 Ry | 0.04 | 0.0414 | 1.306 | 1.87 | 0.437 | -0.60 |
| O2 PAW, 0.31, 25 Ry (two atoms, contaminated) | 0.02 | -0.0018 | 4.37 | 10.6 | 0.999 | 0.996 |
| O2 PAW, 0.31, 25 Ry (two atoms, contaminated) | 0.04 | +0.0147 | 0.57 | -0.21 | 0.987 | 0.963 |

K in Ry per (reciprocal lattice unit)^2 along b3. On the oxygen chain the converged curvature
from the gradients changes sign between the two dq (`curv_o2_paw2.log`), and the energies step by
1.5 mRy between q = 0.31 and 0.33 where the gradients say 0.09 mRy, so q0 = 0.31 sits near an
inflection on a coarse basis and the ratio is not defined there. What is defined is D: the
transport's second-order error is -0.0030 and -0.0032 (mean of the two sides, at dq = 0.02 and
0.04), the copy's -0.0086 and -0.0089, a third of it, with two atoms whose relative angle relaxes
in the converged reference. The energy slope agrees with the gradients
(H + U at 40 Ry: -0.01401 against a mean of -0.01383; at 12 Ry -0.01746 against -0.01635, the 7
per cent being the steps).

**Verdict: 6b works on the cell with one magnetic atom, by the acceptance fixed in advance.**
On the hydrogen chain with a U the step-free ratio is 1.45 to 1.49 at two dq and two cutoffs, inside
0.5 to 2, and the copy is 9 to 12, outside. The literal ratio passes too (1.035 to 1.72, the copy
1.64 to 16.7), for the reason given above. The frozen curvature is above the converged one there.
The excess is D = 0.0090 Ry per (r.l.u.)^2 (mean of 0.0093 and 0.0088 at 12 Ry, dq = 0.04;
0.0084 and 0.0072 at 40 Ry), and D is the stable number to quote: R divides by a converged
curvature that is small near an inflection (K = 0.040 at q0 = 0.31 and 0.114 at q0 = 0.5 on the
same chain, R = 1.46 and 1.09 for D = 0.0090 and 0.0051; second read, finding 4). The length of
the converged moment, int |m|, goes from 0.957 to 0.915 mu_B between q = 0.25 and 0.43
(`review/moments.log`); the 0.93 to 0.82 of the first version was the cell integral of the
turning-frame pair, which carries the form factor at q (second read, finding 3). The split of D
point by point into the directions and the lengths of the carried state (`review/stiffness2.py`):
with the U at q0 = 0.31, 0.986 and 0.959 of D are the frozen lengths and charge and 0.016 and
0.045 the directions; without the U at 0.43, 0.950 and 0.764 the lengths and 0.048 and 0.231 the
directions; at q0 = 1/2 with the U, 0.097 the lengths and 0.973 the directions (finding 5). So
away from q = 1/2 the excess is the rigid length of the frozen-magnon picture, not a defect. Without the U the
step-free ratio is 1.21 and 1.31 and the copy 1.71 and 1.87, inside the range but three times
farther from 1; **the literal ratio of that cell fails at dq = 0.04 (0.437)**, where the energies at
12 Ry step by more than the curvature, and it was not rerun at 40 Ry. The copy's error is not a property of the copy
alone: it depends on the position of the atom (the translation check), so the numbers above are for
the atom at crystal (0.1, 0.05, 0.3). The Harris total is not a bound, and on the oxygen chain the
frozen energy is below the converged one (D = -0.003).

## The starting `ns` and `becsum` of a spiral (the open point of TRANSPORT.md)

`runs/start_turn.py`, the start passed explicitly, three arms: the driver's start, `ns[1]` and
`M_+` turned by -2 pi q.x_a, and the other sign.

| cell | default | turned | other sign |
|---|---|---|---|
| H + U (TRANSPORT.md, one atom) | 11 it, angle +12.2 deg | 10 it, angle 0.000 | 9 it, +33.3 |
| O2 PAW, two atoms (D22) | 35 it, E = -80.6845291010, between 40.41 deg | 29 it, -80.6845291001, 40.46 | 37 it, -80.6845290999, 40.49 |
| O2 PAW + U, two atoms (D22, default mixing) | 122 it, E = -82.4263653708, between 3.76 deg | 124 it, -82.4263653810, 3.76 | 234 it, **-82.4203108507, between 13.10 deg: another solution, 6.05 mRy higher** |

On the PAW chain the three starts reach one solution (the energies agree to 1.1e-9 Ry at
`conv_thr = 1e-10` and the angle between the atoms to 0.08 degrees), and the turned start saves 6
iterations of 35. With the turned start the two atoms end at -20.23 and +20.23 degrees, symmetric
about the input direction, where the default ends at -23.0 and +17.4. On the chain with a U the
turned start and the default reach the same solution (1e-8 Ry, 3.76 degrees between the atoms) in
124 and 122 iterations, and the start with the other sign, whose site objects are off by twice the
angle of the default's (24 and 100 degrees against 12 and 50), reaches another solution 6.05 mRy
higher with the atoms 13.1 degrees apart. (The first attempt at `mixing_beta = 0.3` converged
neither of the first two arms in 400 iterations, `d22_turn_o2_paw_u_beta03.log`.)

**The default is now the turned start** (after the second read, decision 1, its own commit).
`Calculation.starting_ns` and `starting_becsum` of a spiral apply the transport from q = 0 to q
(`Calculation._spiral_site_turn`). The measurement that decided it is the second read's
(`review/start_far.log`): the hydrogen chain with a U at q = 0.25, the atom stored at crystal
z = 0.3, 1.3 and 1.8 (one crystal, 2 pi q.x_a = 27, 117 and 162 degrees). The old default took 10,
11 and 18 iterations, and at 162 degrees it converged to the state without a moment, 43.4 mRy above
the magnetic one, with no warning; the turned start took 9 at each position. With the new default
(`runs/start_far_default_turned.log`, this tree): 9, 9 and 10 iterations, the magnetic state at
every position, the first `dr2` 2.00e-3 at all three, so the start no longer depends on which
image of the atom is stored. (The "turned" arm of that script now turns twice, and takes 9, 10
and 15.) On the ultrasoft oxygen chain the second read found the two starts identical to the last
digit, since a starting `becsum` is not read without one-centre terms, so the change reaches PAW
and DFT+U spirals only. `tests/unit/test_calculator.py::test_a_moved_spiral_has_the_forces_of_a_fresh_calculator`
passes with it (18 s). The slow files it can move are listed in `PLAN.md` P216 for the user.

## What is not done

- The driver's starting `ns` and `becsum` of a spiral: changed after the second read (above). The
  6a tables of this record were measured with the old start; the guide's snippet and notebook 68
  were rerun with the new one (the cold points take 9 iterations where they took 9 or 10).
- A fast SCF test of `becsum` through `continued_state` (about 40 s); the slow file
  `tests/regression/test_spiral_transport_augmented.py` is written and was not run.
- The wavefunctions, the `tau` of a meta-GGA and the cut of `F m'_+` to the sphere of q' (TRANSPORT.md).
- The ratio on a cell with two magnetic atoms held along the same turning-frame rows
  (`check_o2_paw_u.py held`, 12 to 31 minutes per constrained SCF).
- Elk's batch walk was not timed against the walk here.
- **A scan with one `checkpoint_dir` for all its points copied the state between two q**, and
  continued the loop counter (10, then 19 iterations; `runs/checkpoint_walk.log`): `load_state`
  attached the caller's system to a checkpoint that did not record its `spiral_q`. Fixed after the
  second read (decision 2): `save_state` writes `spiral_q` in the metadata, outside the fingerprint,
  and `run_scf` reads a file of another q (`checkpoint.written_at_another_q`) as a seed of the run
  at that q, carried by the transport, without the loop counter, `ethr` or the mixer history. A
  file without the key is a resume, as before. The test needs no SCF
  (`test_a_checkpoint_records_its_wavevector_and_another_one_is_a_seed`).
- The whole fast gate was not run (it does not fit the 4 GB cap here); the files run were
  `test_spiral_transport.py`, `test_continuation_machinery.py` (with `DEFUQUMAT_QE_ROOT`),
  `test_notebook_conventions.py`, `test_spin_flip_symmetry.py`, `test_checkpoint_scope.py`: 636
  passed and one failure that is not this branch's,
  `test_spin_flip_symmetry.py::test_every_entry_point_behind_a_refused_method_refuses_a_direct_call`
  on `workflows.exchange.run_exchange` (P213), which reads its `pseudos` before the spin-flip guard.
  It passes in the main checkout at `0adb9318` (the merge of `spin-orbital-review5`, the fixed P213),
  and `frozen_spiral_landscape` called with the spin-flip system of that test refuses by name.

## After the second read (`REVIEW-TRANSPORT.md`), 2026-12-01

- Finding 1: five fast tests without an SCF (F of two atoms and of a small cube against the direct
  sum over images, `between` and the stored position, `continued_state` on a two-species PAW chain
  with a U on one atom, the frozen guards on each side with `checkpoint_dir` and the one Harris
  iteration through stand-ins, the warm scan's hand-over and its guard), and the checkpoint test.
  The second read's `review/mutations.py`, rerun on a scratch copy of the branch: **all nineteen
  mutations and both controls are killed by the fast tests** (`review/mutations_after.log`, 17 of
  19; `mutations_after_rerun.log`, the last three after the tests were tightened). The fast file is
  13 tests, about 20 s.
- Finding 2: `reject_potential_only` in `frozen_spiral_landscape`, a line in the guard test.
- Findings 3, 4, 5, 8: the length of the moment, D beside R, the split of the excess, the Limits line
  on overlapping atoms, and the parenthesis on `compute_spiral_gradient` (above, and the guide).
- Finding 6 and decision 2: the checkpoint records `spiral_q` (above).
- Finding 7: `FrozenSpiralLandscape.unsettled`, the Davidson rows of each diagonalisation that did
  not settle, with a warning when any did.
- Finding 9: two wavevectors closer than `SAME_Q = 1e-10` are one (`is_identity`), so q written as
  0.25 + 0.06 and as 0.31 are not transported. A source and a target with different positions are
  in the two-species test (atom B stored a lattice vector apart).
- Decision 1: the turned start is the default (above).
