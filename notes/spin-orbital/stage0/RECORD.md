# Stage 0: the existing pieces on a PAW spiral with a U

Stage 0 of `plans/spin-orbital-model.md`, run on 2026-11-30 at commit `fef7481b`. All SCF
runs ran on D22 (`/l/ladovj1/w-spin-orbital`, one CPU and one thread each, through
`slot.sh`). One fit and the NiO size estimate ran on this workstation under `py1.sh`.
Nothing in `defuqumat/` was changed (`git status --short` shows only this folder).

## The outcome in short

On the oxygen chain with PAW and a U, the per-atom direction constraint at P187's gain
(`lambda = 0.02`) does not converge whenever it must apply a field. At q = b3/2 it fails
even where the field it must find is zero. The free spiral under Elk's mixer converged at
q = b3/2 (dr2 3.7e-12). At q = b3/4 it was still turning its angle after 800 iterations, and
Anderson at q = b3/2 stopped at 200 iterations with dr2 8.6e-7. At `lambda = 0.2`, five of
six held runs at q = b3/4 converged, and there the torque of `relax_sublattice_angle`
matches the centred difference of the energy to 0.4%. The failures at q = b3/2 and at q = 0, phi = 45
were not rerun at 0.2. So the relaxation of the angle and the held spirals of measurement 3
were not run.

What was measured on the way:

- the chain with a U has two DFT+U solutions. One is symmetric (the minority electron of each
  oxygen shared over two orbitals) and one is orbitally ordered and 17.6 mRy lower at q = 0.
  Anderson converges onto the first and Elk's mixer falls into the second;
- the free row behaves as a free row (no field on B, B follows A), but the run does not stop
  in 800 iterations. In that run B turns slowly toward the antiparallel phase, the run changes
  branch, and A is held at the soft gain, three causes that this one run cannot separate;
- `relax_sublattice_angle` at its own defaults raises its own error at its first angle. At
  `lambda = 0.2` and q = b3/4, the torque at 90 degrees is -0.0071332 Ry/rad, and the centred
  finite difference of the energy over +-2 degrees is -0.0071038 Ry/rad, a ratio of 1.0041.
  Five of six constrained SCFs converged, in 468 to 1060 iterations each;
- `sublattice_exchange` on the four collinear cells of the ordered branch gives J1 = -138.48,
  J2 = -19.13 and J3 = -22.78 meV, and it predicts a separate free spiral at q = b3/2 to
  0.0074 meV, against -224.7 meV with the opposite sense of the angle;
- on the ordered branch the free spiral at q = b3/2 equals the collinear doubled cell to
  6.5e-7 Ry;
- NiO: the spiral at q = L equals the noncollinear doubled cell to 2e-10 Ry per cell, at
  `soc_scale = 0` with a U.

## The cell

It is the two-oxygen chain of P193 and P195, the cell that
`notes/incompat/spiral-at-rows-harness/identity.py` calls `paw-pbe+U-ortho`:
`tests/data/qe/o2-chain-spiral-us.in` with `O.pbe-kjpaw.UPF` in place of `O.pz-rrkjus.UPF`,
and the card `HUBBARD {ortho-atomic}` / `U O-2p 4.0` appended. Atom A sits at (0, 0, 0.7)
bohr and atom B at (3, 1, 2.9) bohr. The chain period is 5.2 bohr, the k-grid is `1 1 4`,
and `conv_thr` is 1e-10. `chain.py` builds every input from that file. Stage 0 adds:

- `spiral_q(3)` moved to the wavevector of each run;
- `constrained_magnetization = 'atomic fsm direction'`, `lambda = 0.02` (P187's value unless
  said otherwise), and a `STARTING_MOMENTS` card, for the held runs;
- Elk's mixer (`mixing_mode = 'adaptive'`, `mixing_beta = 0.05`) and up to 800 iterations
  for the held runs (`chain.HELD`);
- the collinear cells of measurement 3: the same atoms at `nspin = 2`, one species per atom,
  U on each, in the primitive cell (`1 1 4`) and in the cell doubled along the chain (four
  atoms, `1 1 2`).

## This cell has two DFT+U solutions

Let us start with the finding that every measurement below depends on.

The free spiral (Anderson, 0.3) converges in 50 iterations at q = 0, to -82.4260100642 Ry
with 1.7336 mu_B on each oxygen. When the two atoms are then held parallel under Elk's mixer,
where the constraint needs no field at all, the run leaves that state. The becsum change
grows from 3e-5 to 0.12 by iteration 51. The run then settles in another solution at
-82.4435926285 Ry, 17.6 mRy lower, with lengths 1.6847 and 1.7406 mu_B. So the two
inversion-related atoms are no longer equal. Two arms give this state to the last printed
digit: Elk's mixer at 0.05 and at 0.2 (`diag_adaptive.log`, `diag_adaptive02.log`). The
same held run without the U stays on the free state: it converges at -82.6310080149 Ry,
the free energy to 1e-10, with equal lengths (`diag_noU.log`).

The occupation eigenvalues of the O-2p shell say what the two solutions are. On the
symmetric branch the minority electron of each oxygen is shared over two orbitals: the free
q = b3/4 spiral has spinor eigenvalues 0.021, 0.483, 0.512 and three near 1. On the lower
branch the minority electron fills one orbital. The collinear cell with both moments up has
minority eigenvalues 0.017, 0.139, 0.883 on A and 0.027, 0.091, 0.857 on B. So the lower
branch is an orbitally ordered solution, the situation that `plans/spin-orbital-model.md` is
about, and it appears here on the stand-in cell by itself. The third smallest spinor
eigenvalue, near 0.5 on the symmetric branch and near 0.9 on the ordered one, labels each
state below.

**The ordered branch is a free solution.** The collinear `nspin = 2` primitive cell with
both moments up, unconstrained, under Elk's mixer at 0.2, converges in 408 iterations to
-82.4435924660 Ry with moments 1.68468 and 1.74063. That is the held noncollinear q = 0
state (-82.4435926285, 1.68467 and 1.74064) to 1.6e-7 Ry. Under Anderson the same input
converges in 63 iterations to the symmetric -82.4260100055 Ry. This check could have failed:
had the ordered state needed the constraint, the free collinear run would have stayed
symmetric.

**Which branch a run ends on depends on its stop test.** Started on the converged symmetric
state, a held run at q = 0, phi = 0 stops at iteration 2 there (`m3_q0.log`). Only my extra
becsum stop kept the first runs going long enough to fall into the ordered branch. So a
symmetric DFT+U state that `conv_thr` accepts can be a saddle. Plan Stage 1 says the same
about a seed.

Three more facts from the same runs:

- **With the U, `becsum_conv_thr = 1e-8` cannot be met** at Elk's mixer 0.05. On the ordered
  branch the becsum change stalls between 4e-6 and 6e-6 (1.1e-6 and still falling at 0.2),
  while dr2 is 1e-12. Without the U it reaches 8.6e-9. I had added this stop. Together with
  the 400-iteration cap and the branch change, it made every first-round held run "not
  converged" (`round1-*.log`). The later runs use `conv_thr = 1e-10` alone. The state after
  400 iterations and the state after 600 differ by 1.1e-8 Ry.
- **A continuation from an unconverged held state was refused by the charge guard.** At q =
  b3/2 the second phase stopped with `ValueError: the source density integrates to 11.999959
  electrons and this run wants 12.0. The cell and the grid match, so what differs is the
  pseudopotential` (`round1-m3_q05.log`). The datasets were the same, so the message names
  the wrong cause. The stored densities of other unconverged held runs integrate to
  12.0000052, 11.9999994 and 11.9996990 electrons. Every converged one gives 12.00000000. The
  first step of a fix is to print the charge of the density at each iteration of such a run,
  and see whether the mixer or the stored array loses it. After that, the guard should name
  an unconverged source as a possible cause.
- **The k-set alone moves the energy by 6 mRy.** The collinear cell with both moments up
  (symmetric branch) gives -82.4320449447 Ry on the shifted grid `1 1 4 0 0 1`, against
  -82.4260100055 Ry on the unshifted one. A spiral at q = b3/4 puts its two spinor components
  on k +- 1/8, the shifted set, while q = 0 and q = b3/2 sample the unshifted one. So on this
  grid an energy at q = b3/4 carries a sampling offset of 6 mRy, far above any exchange, and
  must not enter one fit with q = 0 and q = b3/2.

## Held runs: the direction constraint does not converge with the U

| run | mixer | lambda | iterations | last dr2 | what it does |
|---|---|---|---|---|---|
| q = 0, phi = 0, from the free state | Elk 0.05 | 0.02 | ~430 to dr2 < 1e-10 | 3.5e-12 | converges (no field needed) |
| q = 0, phi = 45 (`m3_q0.log`) | Elk 0.05 | 0.02 | 800 | 6.2e-6 | stalls, falls into the ordered branch |
| q = 0, phi = 45 (`diag_q0_anderson45.log`) | Anderson 0.3 | 0.02 | 600 | 1.06 | runs away: moments at -172.8 and -114.3 degrees, m_z -0.62 on A |
| q = b3/4, phi = 90 (`m2_torque.log`) | Elk 0.05 | 0.02 | 800 | 4.0e-5 | stalls, ordered |
| q = b3/4, phi = 90 (`m2b_defaults.log`) | Elk 0.05 | 0.005 | 800 | 4.1e-3 | A swings +-30 degrees around its target, period 150 to 225 iterations |
| q = b3/4, phi = 90 (`m2c_gain008.log`) | Elk 0.05 | 0.08 | 800 | 8.7e-7 | angles held to 0.005 degrees, dr2 flat near 1e-6, lengths drift |
| q = b3/4, phi = 90 (`m2c_gain02.log`) | Elk 0.05 | 0.2 | 800 | 1.2e-9 | angles held to 1e-4 degrees, dr2 falls steadily (2.7e-7 at 151, 2.4e-9 at 751) |
| q = b3/2, phi = 76.15 (`m3_q05.log`) | Elk 0.05 | 0.02 | 800 | 3.5e-5 | stalls 3.6e-5 Ry above the collinear cell, same occupations |
| q = b3/2, phi = 76.15 (`diag_q05_adaptive02.log`) | Elk 0.2 | 0.02 | 600 | 5.7e-7 | dr2 bursts between 1e-7 and 3e-3, angles swing ~10 degrees |
| q = b3/2, free (`diag_q05_freeelk.log`) | Elk 0.2 | none | 600 | 3.7e-12 | converges (dr2 < 1e-10 near 480) |

Phase 76.15 at q = b3/2 is collinear in the laboratory frame, so the field it needs is zero,
and the free control relaxes to 75.875 by itself. So the spiral with the U converges, and
the held q = 0 cell converges where no field is needed. What fails is the per-atom feedback
field on this cell with the U. The alternative, that the spiral SCF itself cannot converge,
would have made the free control stall too.

**The gain matters, and P187's `lambda = 0.02` is too soft for this cell at q = b3/4.** At
q = b3/4, phi = 90, from the same converged free state, the feedback gain was scanned:

- at 0.005, A swings by about 30 degrees around its target;
- at 0.02 (P187), dr2 stalls near 4e-5;
- at 0.08, the angles hold to 0.005 degrees but dr2 stays near 1e-6;
- at 0.2, the angles hold to 1e-4 degrees and dr2 falls steadily to 1.2e-9 by the 800
  cap, while the energy settles at -82.45279872 Ry (3e-7 Ry of change over the last 50
  iterations).

A softer gain makes the field lag the moment more, so it oscillates. A stiffer one holds the
direction while the density, the becsum and the occupation matrix relax underneath. P187
chose 0.02 on the iron pair without a U, where it converged in 51 to 128 iterations. With a
U, the occupation matrix of the ordered branch moves slowly, and a soft field leaves the
direction free to follow it. That is my reading of the trend, not a measured mechanism. The
first step of a fix is to recommend a gain near 0.2 for a DFT+U run, in the docstring of
`relax_sublattice_angle` and in its error message, and to test whether the iron pair still
converges at 0.2. The held runs at q = b3/2 and at q = 0, phi = 45 were not rerun at 0.2, so
the gain is shown to matter at one q, not to be the whole cause. Measurement 2 was then
repeated at 0.2.

## Measurement 1: the free row of `'atomic fsm direction'`

**Named failure: the run does not stop in 800 iterations.** Run `m1b_freerow.log` starts from
the converged free Anderson spiral at q = b3/4 (B - A = 3.76 degrees, symmetric branch). A is
held at its own angle plus 30 degrees, and B has a zero row. Under Elk's mixer at 0.05:

- A overshoots to 38.2 degrees near iteration 276, against a target of 33.91. It is within
  1.2 degrees of the target only after iteration 400, and it ends at 34.16. The field on B is
  zero (`torque_B = 0.0`), and the torque of A's field is 0.0086 Ry/rad at the end.
- For the first 200 iterations B follows A's turn: B - A stays between 2.6 and 6.7 degrees.
  The alternative reading, B staying where it was, would have given B - A = -26.
- The run then falls into the ordered branch. B - A grows steadily from 6 to 123.5 degrees
  while the energy falls from -82.4481 to -82.4574 Ry. It turns 15 degrees in the last 24
  iterations, and dr2 is 8.0e-5 at the cap.

The stationary angle of this q is likely near the per-cell antiparallel phase, 218 degrees in
the turning frame, which J1 = -138 meV favours. The free spiral under Elk's mixer had reached
205.4 degrees when it too hit 800 iterations (`m1_freerow.log`, dr2 9.1e-8). B moves 0.17
degrees per iteration between iterations 301 and 701, and faster at the end. In the same run
the state changes branch and A is held at the soft gain of the table above. So three causes
are entangled here: the slow soft mode, the branch change, and the soft gain on A. What the
run does show is that the zero row puts no field on B and that B follows A. Only one start was
run. The planned check, two starts on either side of the stationary angle ending at the same
angle, needs a stationary angle first.

This run used P187's `lambda = 0.02`, which is too soft for this cell (see the held runs).
The first step of a fix is to rerun it at `lambda = 0.2`, from a converged ordered state near
its stationary angle. That needs the free spiral at q = b3/4 converged first, with more than
800 iterations under Elk's mixer, and then two starts on either side of that angle.

## Measurement 2: `relax_sublattice_angle` on the spiral

**At its own defaults the workflow fails.** At `conv_thr = 1e-9`, 200 iterations, Elk's mixer
at 0.05 and `lambda = 0.02`, started from the converged free Anderson spiral at q = b3/4,
it raises at its first angle after 319 s (`m2b_defaults.log`):

```
RuntimeError: relax_sublattice_angle: the constrained SCF at phi = 90.0000 degrees did not
converge, so its torque is not a derivative of the energy; raise max_iterations, or use
mixing_mode = 'adaptive' with mixing_beta = 0.05
```

The message advises Elk's mixer at 0.05, which is already the setting it ran with. Given 800
iterations, the same SCF stalls at dr2 4e-5 (table above).

**At `lambda = 0.2` the torque is the derivative of the energy.** Two sets of runs, all at
q = b3/4, `lambda = 0.2`, Elk's mixer at 0.05, `conv_thr = 1e-10`, up to 1500 iterations,
each starting from the converged free Anderson spiral:

- `m2d.py`: one cold process per angle, through the workflow itself
  (`relax_sublattice_angle` with `max_steps = 1`), so the torque is the workflow's own number;
- `m2e.py`: one warm chain, 90 first, then 92 and 88 from the converged 90 state, as the
  workflow steps between angles. Each step is a plain `run_scf`, with the torque read by the
  workflow's formula `(m_B x B_B)_z`, so that a failure still prints its history.

| phi | run | iterations | E (Ry) | torque (Ry/rad) | lengths A, B | minority eigenvalue A, B |
|---|---|---|---|---|---|---|
| 88 | cold | 468 | -82.4525737835 | -0.0058296 | 1.6191, 1.5837 | 0.9075, 0.9476 |
| 88 | warm from 90 | 644 | -82.4525737417 | -0.0058389 | 1.6190, 1.5840 | 0.9076, 0.9475 |
| 90 | cold | 1056 | -82.4527990190 | -0.0071338 | 1.6078, 1.5857 | 0.9133, 0.9450 |
| 90 | warm chain start | 1060 | -82.4527990141 | -0.0071332 | 1.6078, 1.5857 | 0.9133, 0.9450 |
| 92 | cold | 1500, not converged | | | | |
| 92 | warm from 90 | 1016 | -82.4530697220 | -0.0083556 | 1.5982, 1.5868 | 0.9199 on A |

The two runs at 90 agree to 4.9e-9 Ry in the energy and 6e-7 Ry/rad in the torque. So my
formula reads the workflow's torque. The warm 88 reproduces the cold 88 to 4.2e-8 Ry and
9e-6 Ry/rad (0.16%), with the same occupations to the fourth digit. So the cold points, which
changed branch inside the held SCF, reached the same state as the warm path. The alternative,
two different solutions, would have shown here as a jump in energy or torque.
The measured angles sit within 3e-5 degrees of their targets.

The numbers the brief asks for, at phi0 = 90 and a step of +-2 degrees:

- torque at 90: **-0.0071332 Ry/rad** (workflow: -0.0071338);
- centred finite difference, (E(92) - E(88)) / 4 degrees, on the warm chain: **-0.0071043
  Ry/rad** (with the measured angles in the denominator; -0.0071038 with the cold 88);
- ratio of torque to finite difference: **1.0041**;
- constrained SCFs: six in all. Five converged, in 468 to 1060 iterations (12 to 31 minutes
  each on one core), and the cold run at 92 did not converge in 1500.

Over each half step, the trapezoid of the two end torques matches the energy difference:
-0.0064817 against -0.0064525 Ry/rad on 88 to 90 (ratio 0.9955), and -0.0077444 against
-0.0077551 on 90 to 92 (ratio 0.9986). This is the check P187 made on the iron pair (0.4%
over 2 degrees there). It could have failed: with the field's Zeeman term left in the energy,
or a sign error in the torque, the two would differ by a term of the size of the torque or by
a sign.

A check that shares nothing with the held runs gives the sign and the size: the four-state
couplings of measurement 3 give dE/dphi = J1 sin(90 - 38.08) + J2 sin(90 + 51.92) = -0.00888
Ry/rad at q = b3/4, phi = 90, against the measured -0.00713. Note, though, that the q = b3/4
energies sit on another k-set (see the k-set fact above).

The torque changes by -0.0362 Ry/rad^2 across the 4 degrees (-0.0058, -0.0071, -0.0084). The
four-state model's second derivative there is -0.0052 Ry/rad^2, seven times smaller, while
its slope is within 25%. In the same runs the lengths and the occupations move steadily with
the angle (A: 1.6191, 1.6078, 1.5982 mu_B and 0.9075, 0.9133, 0.9199). So along the angle the
order of the minority electron relaxes, and the curvature in the angle is not the one of the
four-state cosines.

**The relaxation of the angle was not run.** Each constrained SCF costs 12 to 31 minutes on
one core even when started warm 2 degrees away (the warm 92 took 1016 iterations). The secant
of `relax_sublattice_angle` would then need many of them to reach the stationary angle, which
is likely near the per-cell antiparallel phase (218 degrees in the turning frame) but was not
measured. The workflow's default of 200 iterations is five times too short at any
gain. The first step of a fix is to raise the default gain of the per-atom direction scheme
for a DFT+U run (or to name the gain in the workflow's error message), and to raise its
default `max_iterations`. Then the relaxation should run on D22 as one long job.

## Measurement 3: `sublattice_exchange` against the collinear cells

**Named failure for the spiral side.** The fit was to be trained on held spirals at q = 0
and q = b3/2 at phases that are not collinear (45, 90 and 135 degrees), and tested on the
collinear cells. None of those held runs converged: at q = 0, phi = 45 the run stopped at 800
iterations with dr2 6.2e-6, and at q = b3/2 even the collinear phase did not converge. So
`sublattice_exchange` could not be tested on held spiral energies.

**What converged, and what it gives.** The four collinear cells of the ordered branch
(`m3_collinear_lower.log`, Elk's mixer at 0.2, unconstrained), per primitive cell:

| cell | q | phi, turning frame | E (Ry) | iterations | moments (mu_B) |
|---|---|---|---|---|---|
| primitive ++ | 0 | 0 | -82.4435924660 | 408 | 1.6847, 1.7406 |
| primitive +- | 0 | 180 | -82.4667603447 | 205 | 1.5735, -1.5734 |
| doubled ++-- | 1/2 | 76.1538 | -82.4497529031 | 571 | 1.7201, 1.5934 |
| doubled +--+ | 1/2 | 256.1538 | -82.4672959985 | 753 | 1.5649, -1.6270 |

The turning-frame phase of a collinear state at q = b3/2 is 2 pi q (tau_B - tau_A)_z = 76.15
degrees, plus 0 or 180. `m3_fit_collinear.py` passes these four energies to
`sublattice_exchange` (frame `'turning'`) with three shells: A-B in one cell (3.85 bohr),
A-B across the cell boundary (4.36 bohr), and the chain bond (5.2 bohr). Four energies and
four unknowns make the solve exact (residual 1.7e-14 Ry), so the fit itself checks nothing.
For H = -sum over pairs of J e_i.e_j, it gives (`m3_fit_collinear.log`):

- J1 (A-B, 3.85 bohr) = -138.48 meV
- J2 (A-B, 4.36 bohr) = -19.13 meV
- J3 (chain, 5.2 bohr) = -22.78 meV
- E0 = -82.4568504281 Ry

Each star holds one bond. So the group that `find_symmetries` returns for this cell does not
map A onto B, and J3 is the A-A and the B-B chain couplings together. Their columns are
identical (-cos 2 pi q), so the fit cannot split them. With q along the chain only, every
A-B bond with the same R_z gives the same column, so J1 and J2 also hold their transverse
images.

**The one test that could fail.** The free spiral at q = b3/2 (`diag_q05_freeelk.log`) is a
separate SCF, which relaxed its own phase to 75.875 degrees in the turning frame and gave
-82.4497535494 Ry. The four-state fit predicts that energy to +0.0074 meV with the sense of
the angle the code uses, theta_i(R) = phi_i - 2 pi q.(R + tau_i). With the opposite sense the
same angle maps to another per-cell angle, and the prediction misses by -224.74 meV. Since
the spiral sits 0.28 degrees from a fit point, this tests the frame and the sense at q = b3/2,
not the Heisenberg form. The 0.0074 meV is of the size of the gap between the noncollinear
spiral and the collinear cell on this branch.

**On the ordered branch the spiral at q = b3/2 is the doubled cell.** The free spiral gives
-82.4497535494 Ry and the collinear doubled cell (++--) -82.4497529031 Ry per primitive cell,
6.5e-7 Ry (0.009 meV) apart, with the same occupation eigenvalues (0.0301, 0.0421, 0.8905
on A, 0.0223, 0.1178, 0.9593 on B). The spiral sits 0.28 degrees from the exactly collinear
phase, and the two runs are noncollinear and collinear PBE, so 6.5e-7 Ry bounds what this
identity leaves on this branch. On the symmetric branch the same gap between the free q = 0
spiral and the collinear cell is 5.9e-8 Ry (-82.4260100642 against -82.4260100055).

The first step to the measurement as planned is converged held spirals, which is the fix of
the held runs. With them, the fit needs at least two phases at q = 0 and two at q = b3/2 that
are not collinear. Each J pair is identifiable only as a sum and a difference: J1 + J2 from
q = 0, J1 - J2 from q = b3/2.

## NiO

No NiO cell with the nickel PAW file exists in the repository, so `nio.py` writes one: rock
salt NiO, a = 7.88 bohr, in the fcc primitive cell (`ibrav = 2`), with
`Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF` at `lspinorb = .true., soc_scale = 0` and
`O.pbe-kjpaw.UPF`. The U is `U Ni-3d 4.6` on `ortho-atomic` projectors, at 40/320 Ry with
Gaussian smearing 0.02 Ry. The spiral is at q = b2/2, the L point of the type-II order, on a
`2 4 2` grid. The reference is the cell doubled along a2 on `2 2 2`, with the two nickels
along +x and -x by `angle2`. It is noncollinear with the same dataset, so it shares the
machinery with the spiral. A collinear `nspin = 2` cell with this fully relativistic dataset
was not tried.

| run | iterations | E per cell (Ry) | E - E_ewald per cell (Ry) | Ni moment (mu_B) | time, peak |
|---|---|---|---|---|---|
| spiral, q = L | 12 | -470.2483196253 | -230.9167650811 | 1.4746 | 114 s, 3.6 GB |
| doubled cell | 14 | -470.2483196251 | -230.9167650809 | +-1.5701 | 191 s, 4.4 GB |

The two agree to 2e-10 Ry per cell. This is the weak form of the check: L equals -L, so a
sign error in the displaced table would not show at this q (the header of
`o-chain-90deg-paw.in` says the same about b3/2). The quarter turn would be the sharp form.
NiO went no further, since the measurements it was to repeat are blocked on the chain.

The site moment reads 1.4746 on the spiral and 1.5701 on the doubled cell, at the same energy
to 2e-10 Ry. `get_locals` integrates the stored density as it is, and P187 states that
`site_moments` of a spiral are in the turning frame. My reading is that the spiral integrates
a magnetization that turns by q.r inside the sphere, so its length comes out shorter. The
0.0047 mu_B on the spiral's oxygen, zero by symmetry in the doubled cell, fits that reading.
The same reduction shows on the chain: 1.613 and 1.470 on the q = b3/2 spiral against 1.720
and 1.593 in the doubled cell, at the same state.

## Files

- `chain.py`: the cell, the inputs, the summary line (with occupation eigenvalues and the
  charge of the stored density), `chain.HELD`;
- `diag.py` and `diag_*.log`: the held-run diagnostics, with the history per iteration;
- `m12.py`, `m12b.py` and `m1_freerow.log`, `m1b_freerow.log`, `m2_gain005.log`,
  `m2b_defaults.log`, `m2c_gain*.log`: measurements 1 and 2 and the gain arms;
- `m2d.py`, `m2d_88.log`, `m2d_90.log`, `m2d_92.log`, `m2d.jsonl` (cold) and `m2e.py`,
  `m2e.log`, `m2e.jsonl` (warm chain): the torque against the energy at `lambda = 0.2`;
- `m2_torque.py` and `m2_torque.log`: the measurement 2 harness as planned; it stopped at the
  branch run;
- `m3_spiral.py`, `m3_q0.log`, `m3_q05.log`, `m3_points.jsonl`: the held spirals of
  measurement 3;
- `m3_collinear.py`, `m3_collinear_lower.py` and their logs and `.jsonl`: the collinear cells
  on the symmetric and the ordered branch;
- `m3_fit_collinear.py` and its log: the fit; `m3_fit.py` is the planned fit on held
  spirals, not run;
- `nio.py`, `nio_spiral.log`, `nio_supercell.log`;
- `round1-*.log`: the first round, held back by my becsum stop;
- `launch.sh`, `status.sh`: launch and monitoring helpers for D22.

No slow test was run or touched.

The notes on running this on D22 are in the local notes file of that machine.
