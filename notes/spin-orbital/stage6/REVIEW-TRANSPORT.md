# The second read of the Stage 6 transport

This is the second read of the code of Stage 6 (the transport of a spiral state, the
walking scan and the frozen landscape), made by another model than the author's, at commit
`29013979` of branch `spin-orbital-transport`. Nothing under `defuqumat/` or `tests/` was
changed. The scripts and their logs are in `notes/spin-orbital/stage6/review/`. All runs
were made on the workstation through `tools/local/py1.sh`, one at a time, on the stand-in
cells of `runs/stage6.py`. No slow test was run.

The read found no error in the phases, in the factor $F$ or in the frozen energy. The
excess of the frozen stiffness is the physics of rigid moments and not a defect, and it is
taken apart below. The findings are about what the fast tests do not see, one missing
refusal, and two sentences of the record and of the guide that read a number wrongly.

No finding is an error of the transport, so the code can merge. Two corrections go in
before the merge, because both are small and both are in what a user meets: the refusal of
finding 2, and the sentence about the moment of finding 3 in the guide and in notebook 67.
The tests of finding 1, the two decisions and the other findings can follow the merge.
The first decision should not wait long: the driver's start loses the moment of an atom
stored far from the origin (see the decision).

## What was checked and found right

- **The phases and the signs.** The table of `TRANSPORT.md` was read against the source:
  the up component on $\mathbf k+\mathbf q/2$, the structure factor
  $e^{-i(\mathbf k+\mathbf G)\cdot\boldsymbol\tau}$, `ns[1]` as $\sum w\,p_\uparrow^*
  p_\downarrow$, and $M_+ = b_1 + i\,b_2$. The code applies $F$ with $e^{+i\,\delta\mathbf
  q\cdot\mathbf d}$, turns $(b_1, b_2)$ by $-\theta_a$ and multiplies `ns[1]` by
  $e^{-i\theta_a}$ and `ns[2]` by the conjugate, with $\theta_a = 2\pi\,\delta\mathbf
  q\cdot\mathbf x_a$ from the stored position. The slot map is `HubbardSetup.atoms` and the
  rows of `becsum` follow `species_atoms`. `positions_crystal` does not fold.
- **The frozen energy has the rotation symmetry it must have.** A global rotation of the
  carried state (the pair and `ns[1]` by one angle, `ns[2]` by the opposite) moves the
  one-iteration energy by $10^{-15}$ Ry. That the held angle is the turning-frame one is
  not shown by this read: with one atom the global angle is a zero mode, and our converged
  references started from the carried state. The evidence for it is the author's site
  identity of `ns` against the density (`TRANSPORT.md`).
- **The twist inside the atom has the right size.** With $F$ built from $\lambda\,\delta
  \mathbf q$, the frozen energy is a parabola in $\lambda$ with its minimum at $\lambda =
  0.99$, $1.02$ and $1.03$ (hydrogen chain with a $U$ at $q' = 0.27$, $0.35$ and $0.46$).
  The copy is $\lambda = 0$.
- **The factor $F$.** It is periodic by construction, and the weights relative to the
  nearest image keep it defined in a vacuum. The cut of the images is safe: an image is
  skipped only when its centre is farther than the reach from every point of the cell.
  On the hydrogen chain's cell it is the direct sum over the images to $10^{-15}$, and it
  is $\cos(\pi\,\delta q)$ on the mid plane between the atom and its image
  (`factor_midplane.log`). Between $0.5$ and $1.4$ bohr the width changes the second-order
  part of the frozen energy by at most 7 per cent at $q_0 = 0.31$, and $F/|F|$ by 3 per
  cent.
- **The identity at $\delta\mathbf q = 0$.** `_spiral_transport` returns `None`, the three
  `transport_*` functions return their argument, and the span and `tau` cross as before.
- **The frozen energy is the Harris-Foulkes functional of the carried input, and it is
  stationary.** At the converged state the one-iteration total is the converged total to
  $6\times10^{-14}$ to $2\times10^{-12}$ Ry (six states). The author measured the second
  order for the density and `ns` together. Here `becsum` alone on the PAW oxygen chain:
  when the displacement halves, the total falls by 3.98 and 4.00, and the total without
  `harris_correction` by 1.95 and 1.96 (`becsum_order.log`). The density alone gives 3.92
  and 3.97.
- **The one diagonalization settles.** Every one-iteration run of this read that printed
  it (the converged and the carried arms of `stiffness.py`, and `becsum_order.py`) reports
  zero Davidson rows not settled at `diago_thr_init = 1e-10`.
- **The sphere.** The carried pair $F\,m'_+$ has $1.4$ to $4.0\times10^{-4}$ of its norm
  outside the density sphere. Cutting it moves the frozen energy by at most
  $3.6\times10^{-8}$ Ry, against a second-order part of $1.4\times10^{-5}$ Ry. So the
  open point of `TRANSPORT.md` about the cut does not touch the numbers of 6b.
- **The k-set and the spheres.** Nothing crosses on a sphere. The density is on the FFT
  grid, which does not depend on $\mathbf q$, and `becsum` and `ns` are site objects. The
  span is dropped across a transport, which costs Davidson steps and cannot be wrong.
  `at_spiral_q` refuses a symmetric calculation, so a scan and a frozen landscape always
  run on the full k-set.

## Findings, ranked

1. **The fast tests do not see the wiring.** Nineteen mutations of the three files all pass
   the seven fast tests (`mutations.py`, `mutations.log`; the two controls are killed). By
   reading, five of them are killed by slow tests (the `becsum` path by the regression
   file, the walking scan and its guard, the diagonalization threshold, and a reachable
   `conv_thr` through the assert of the Harris term). The other fourteen pass every test
   as written:
   the slot index read as the atom index in `promote_ns`, folded positions in
   `SpiralTransport.between`, the geometry of the target instead of the source, the span
   carried across a transport, `tau` carried across a transport, $F/|F|$, the width, the
   image reach, either half of `_constraints(source) or _constraints(system)`, the Harris
   term not asserted, the transport applied to a
   seeded magnetization, `checkpoint_dir` not refused, and only the first atom weighing in
   $F$. *Correction*: five tests without an SCF. $F$ on two atoms (near each atom its own
   plane wave, and $|F| = \cos(\pi\,\delta\mathbf q\cdot\mathbf a)$ halfway to the image, on a
   grid that holds the mid plane: `factor_midplane.py` has grids that do, and the grid of
   the SCF at 12 Ry does not, its smallest $|F|$ is 0.99579 against 0.99211).
   `continued_state` on a stand-in with two correlated atoms, one stored a lattice vector
   away, and with a `becsum` on an augmented `Calculation`. `wavefunctions=True` across a
   transport gives no span, and `carried_tau` gives `None`. The frozen guards with only the
   source held and with only the system held, and with a `checkpoint_dir`. The guard of
   `warm_start` moved out of the slow test, since it fires before any SCF.
2. **The frozen landscape runs under a potential-only functional.** `input_dft = 'tb09'`
   with `noncollinear_gga = 'kubler'` on the plain hydrogen chain passes every guard of
   `frozen_spiral_landscape` (`guards.log`). The total of that run is not the value of a
   functional, so the one-iteration total is not stationary, and `tau` is dropped across the
   transport. `dE/dq` refuses this case by name. *Correction*: call
   `reject_potential_only(calculation)` beside the refusal of a field, with a line in the
   test of the guards. (`nosource` on a spiral is refused upstream.)
3. **Two sentences read the moment wrongly.** The guide, notebook 67 and `RECORD.md` say
   that the converged moment goes from 0.93 to 0.82 $\mu_B$ along the scan. That number is
   the cell integral of the turning-frame pair, which is the moment times its form factor
   at $\mathbf q$. It is 0.804 at $q = 0.46$ and 0.754 at $q = 0.54$, two wavevectors that
   are one state seen from two sides (equal energies to $10^{-10}$ Ry). The length
   $\int|\mathbf m|$ is 0.9108 at both, and goes from 0.957 to 0.915 between $q = 0.25$ and
   $0.43$ (`moments.log`). The site moment of a spiral has the same form factor (0.679 and
   0.652 at the pair). The inference of the record, that a softer moment without the $U$
   has a ratio closer to 1 and so the length is "not the whole account", does not hold
   either, see the stiffness below. *Correction*: quote $\int|\mathbf m|$, and replace "we
   have not taken the excess apart" by the split below.
4. **The ratio is a poor number to quote, the difference is the stable one.** $R = 1 +
   [D(-) + D(+)]/K$ divides by the converged curvature, which is small near an inflection
   of $E(\mathbf q)$: $K = 0.040$ at $q_0 = 0.31$ and $0.114$ at $q_0 = 0.5$ on the same
   chain. So $R = 1.46$ and $1.09$ for excesses $D = 0.0090$ and $0.0051$ Ry per (r.l.u.)$^2$
   that differ by less than a factor of two. *Correction*: quote $D$ beside $R$ in the
   record and in the guide's table.
5. **A product with $F$ cannot turn two overlapping atoms separately.** At $q_0 = 0.5$,
   where neighbours are antiparallel, 97 per cent of the excess is in the directions of
   the carried state and 10 per cent in its lengths, and the excess grows with the width
   (0.0043, 0.0051, 0.0066, 0.0106 for 0.5, 1, 1.4 and 2 bohr). At $q_0 = 0.31$ the
   directions are 2 to 5 per cent of it. A likely reason is that where the tails of two
   atoms cancel, the sum of two tails each with its own phase is not the sum times an
   average phase. This was not measured separately. It is a limit of the method, not an
   error of the code. *Correction*: one line in the Limits of the guide.
6. **The checkpoint route**, see the second decision. With one `checkpoint_dir` for a scan,
   `SpiralScan.iterations` is also cumulative (10, 19 in `runs/checkpoint_walk.log`),
   because the loop counter is resumed.
7. **The frozen landscape does not say whether its one diagonalization settled.** It did on
   every cell here. On a large cell a Davidson that stops at its budget would give a total
   that is too high, with no sign of it. *Correction*: carry `davidson_unconverged` of the
   iteration in `FrozenSpiralLandscape`, or raise when it is not zero.
8. **A stale sentence in the record.** The acceptance paragraph says that
   `compute_spiral_gradient` does not give $dE/dq$ with a $U$. It does (`forces/spiral.py`
   has the Hubbard term), and the step-free ratio of the record uses it.
9. **Two edges of `_spiral_transport`.** `is_identity` is an exact comparison, so two
   wavevectors that differ in the last digit are transported and lose the span. The
   geometry is the source's by the docstring, and no test has a source and a target with
   different positions.
10. **What has never been executed.** `tests/regression/test_spiral_transport_augmented.py`
    was written and not run, and the four slow tests of the unit file passed once. They
    are for the user to run.

## The bounds of the tests

Every bound below is in a slow test, so none was exercised by this read. They were read
against the numbers of the author's logs and of ours.

| assert | bound | measured | nearest wrong arm |
|---|---|---|---|
| distance of the carried pair to the converged one, length scaled out | $2\times10^{-2}$, and the copy and the conjugate twice farther | $8.4\times10^{-3}$ | copy $4.3\times10^{-2}$ |
| `ns[1]` in the gauge of the carried density | $10^{-2}$, and the two arms three times farther | $2.7\times10^{-3}$ | copy $5.5\times10^{-2}$ |
| frozen energy, home against moved cell, hydrogen with $U$ | $10^{-9}$ Ry, the copy 100 times more | $10^{-14}$ Ry | `ns` copied, not printed for this cell |
| the same on the PAW oxygen chain | $10^{-9}$ Ry, the copy above $10^{-5}$ | $1.1\times10^{-13}$ Ry | copy $2.5\times10^{-4}$ Ry |
| first `dr2` of the carried state, PAW oxygen chain | $3\times10^{-5}$ | $6.8\times10^{-6}$ | copy $4.65\times10^{-5}$ |
| warm against cold energies at `conv_thr = 1e-12` | $10^{-9}$ Ry | $10^{-13}$ Ry | |
| frozen energy at $\mathbf q' = \mathbf q$ | $10^{-9}$ Ry | $6\times10^{-14}$ to $2\times10^{-12}$ Ry here | |
| warm iterations at the second point | fewer than cold | 6 against 11 | the copy walk takes 6 or 7 too |

The bounds sit between the measured value and the wrong arm, and none is tighter than its
`conv_thr` gives. Two remarks. The iteration assert does not test the transport, since the
copy walk gains the same (the record says so); it would also move by one with the new
default start. And the two distance bounds are a factor of 2.4 and 3.7 above the measured
values, which the width 2 bohr (1.11e-2) and $F/|F|$ pass, so these tests do not fix the
shape of $F$.

## The two decisions

**The starting `ns` and `becsum` of a spiral: make the turned start the default.** The
driver lays the site objects along the input direction as a laboratory angle, while its
own starting density lays the same direction in the turning frame. The two disagree by
$2\pi\,\mathbf q\cdot\mathbf x_a$, an angle that has no bound: it is 12 and 50 degrees on
the oxygen chain, and it is 180 degrees for an atom at $\mathbf q\cdot\mathbf x_a = 1/2$.
The arm that was off by 24 and 100 degrees reached another solution, 6.05 mRy higher. So
the default is safe on the cells of the record because their angles are small, and nothing
keeps it safe elsewhere: at 162 degrees it loses the moment (below). The code already
states the rule for the collinear case (`_becsum_split`: the two guesses must agree, or
the first iteration contradicts itself).

Three things were measured for this decision (`start_far.py`, `start_translation.py`).

- **The driver's start loses the moment when the angle is large.** The hydrogen chain with
  a $U$ at $q = 0.25$, the atom stored at crystal $z = 0.3$, $1.3$ and $1.8$, which is one
  crystal up to a translation. The angle $2\pi\,\mathbf q\cdot\mathbf x_a$ is 27, 117 and
  162 degrees. The driver's start takes 10, 11 and 18 iterations, and at 162 degrees it
  converges to the state without a moment, 43.4 mRy above the magnetic one, with no
  warning. The turned start takes 9 iterations at each position, with the same first `dr2`
  ($2.23\times10^{-3}$) and the same energy. So this is not a matter of a few iterations.
  An atom inside the cell reaches the same angle at a larger wavevector ($z = 0.99$ at
  $q = 0.45$ by arithmetic, not run).
- On the ultrasoft oxygen chain the default and the turned start give the same run to the
  last digit (49 and 49 iterations, equal energies). A starting `becsum` is not read
  without one-centre terms, so the change touches PAW and DFT+U spirals only.
- The turned start does not make a cold run independent of the origin, and we expected
  that it would. On the PAW chain moved by a grid vector, the default takes 35 and 46
  iterations (home, moved) and the turned start 29 and 44, all four at one energy to
  $10^{-9}$ Ry. On the ultrasoft chain the moved cell lands on the other solution, 3.08 mRy
  lower, with both starts. So a cold run of a cell with two solutions already depends on
  the origin for another reason, and the turned start is not a cure for that.

The change is small: in `Calculation.starting_ns` and `starting_becsum`, when the run is a
spiral, apply `transport_ns` and `transport_becsum` with `SpiralTransport.between(system,
0, q)`. It goes in as its own commit, so that it can be taken back alone. What it can move
is listed here for the user, from a search by reading (the guide's snippets were not
opened). Almost all of these tests are identities at one state, and what is exposed is the
asserts that a moment survives and the iteration counts.

- In the fast gate: `tests/unit/test_calculator.py::test_a_moved_spiral_has_the_forces_of_a_fresh_calculator`
  (two hydrogens with a $U$). Run it by name with the change.
- Slow, for the user: `tests/regression/test_spiral_forces_augmented.py` (the PAW cases
  and every case with a $U$), `tests/regression/test_spin_spirals_augmented.py::test_moving_the_atom_does_not_move_the_energy[paw]`,
  `tests/regression/test_spiral_walk.py`, `tests/regression/test_spiral_transport_augmented.py`,
  `tests/regression/test_spiral_pdos.py` (`o2-paw`), `tests/regression/test_spiral_relaxation.py`
  (the PAW silicon cases), the four slow tests of `tests/unit/test_spiral_transport.py`,
  and `tests/unit/test_parallel.py::test_pooled_spiral_forces_and_stress_reproduce_one_process`.
- Notebook 67 stores iteration counts of the hydrogen chain with a $U$.

**The checkpoint: record `spiral_q`, a small fix.** A checkpoint read at another
wavevector is not a resume. Today it is treated as one. The state is copied and the loop
counter continues (measured, `runs/checkpoint_walk.log`). By reading `run_scf`, the span is carried to
spheres centred elsewhere, the mixer history of the other wavevector is read, and `ethr`
continues. Also by reading: with `warm_start=True` and a `checkpoint_dir` together, the
explicit start wins after the first point, and the first point of a resubmitted scan reads
a file that another wavevector left. The energies are right (6.5e-13 Ry), and the
point takes 9 iterations where the warm walk takes 6 and the cold run 10, so the route
gains nothing. The site objects are off by $2\pi\,\delta\mathbf q\cdot\mathbf x_a$, the
same kind of error as in the first decision. The fix has three parts. `save_state` writes
`spiral_q` of the result's system in the metadata (not in the fingerprint, so old files
still load). When the recorded wavevector differs from the run's, `run_scf` treats the
file as a seed of another run: the source system is the run's system at the recorded
wavevector, `continued_state` transports it, and the loop state and the mixer history are
not taken. A file without the key behaves as today. Its test needs no SCF. Until it is
done the line in the Limits of the guide is true and stays. This does not block the merge.

## The stiffness: rigid lengths, not a defect

Is a frozen curvature 1.2 to 1.5 times the converged one a defect, or what rigid moments
give? It is what rigid moments give. The frozen state keeps the lengths and the charge of
the state at $\mathbf q_0$, and that is where the excess is.

**The form of the error.** Let us write the state (density, `becsum`, `ns`) as $x$, the
kernel as $K = \delta^2E_{\rm Hxc}/\delta x^2$, and the response of the output to the
potential as $\chi_0$. The one-iteration total is $E_{\rm HF}[x] = \sum f\varepsilon[v(x)]
- x\cdot v(x) + E_{\rm Hxc}[x]$, so $dE_{\rm HF}/dx = K\,(x_{\rm out} - x)$, which is zero
at the converged state $C$, and

$$
E_{\rm HF}[x] = E[C] - \tfrac12\,(x - C)\,K\,(1 - \chi_0 K)\,(x - C) + \dots
$$

meaning that the frozen energy at $\mathbf q'$ is the converged one plus a quadratic form
$Q$ of the distance between the carried state $T$ and the converged state. The second
derivative of the Kohn-Sham energy of the same deviation is $-\chi_0^{-1}(1 - \chi_0 K)$,
so $Q$ is $K\chi_0$ times the true cost. Two consequences follow. In a magnetic channel
$K$ is negative and $Q$ is positive, a fraction $K\chi_0$ between 0 and 1 of the true cost
for a stable state. In the charge channel $K$ is positive (Hartree) and $Q$ is negative. So
the frozen energy is not a bound, which is what the record found on the oxygen chain. The
slope is exact for any carried state, and the excess of the curvature on one side is $D =
Q(T - C)/\delta q^2$.

**No universal size.** For one coordinate $M$ that relaxes, $K_{\rm frozen} - K_{\rm conv}
= (K\chi_0)\,E_{MM}\,(dM/dq)^2 = (K\chi_0)\,E_{qM}^2/E_{MM}$. A soft moment has a small
$E_{MM}$ and a large $dM/dq$, so softness does not decide the excess. The measured chains
say the same: with the $U$ the pair is stiff and changes little (0.4 per cent per $\delta
q = 0.04$; shrinking the pair by 2 and by 4 per cent costs 0.320 and 0.259 Ry per unit
relative change squared, so this is not yet the quadratic range), without the
$U$ it is soft and changes much (2.7 and 6.9 per cent, 0.0026 and 0.0025 Ry), and the two excesses
are of the same order.

**The split, measured** (`stiffness2.py`). Two states are built point by point from $C$
and $T$. One has the charge, $m_z$, $|m'_+(\mathbf r)|$ and the moduli of `ns` of $C$ with
the phases of $T$ (the directions of the carried state). The other has the lengths of $T$
with the phases of $C$. Both keep $|\mathbf m|\le n$. The cross term is what the sum
leaves from 1.

| cell, $q_0$, $q'$ | $D$ (Ry per r.l.u.$^2$) | directions of $T$ | lengths of $T$ | sum |
|---|---|---|---|---|
| H + U, 0.31, 0.27 | 0.00932 | 0.016 | 0.986 | 1.002 |
| H + U, 0.31, 0.35 | 0.00878 | 0.045 | 0.959 | 1.004 |
| H, no U, 0.43, 0.39 | 0.00954 | 0.048 | 0.950 | 0.998 |
| H, no U, 0.43, 0.47 | 0.00314 | 0.231 | 0.764 | 0.996 |
| H + U, 0.50, 0.46 | 0.00510 | 0.973 | 0.097 | 1.071 |

So away from $q = 1/2$ the excess is the frozen lengths and charge, 76 to 99 per cent of
it, and the directions that the transport lays cost 2 to 23 per cent. The share of the
directions grows toward $q = 1/2$: it is 2 to 5 per cent at $q' = 0.27$ to $0.39$, 23 per
cent at $0.47$ and 97 per cent at $q_0 = 1/2$. The frozen lengths are the rigid moment of
the frozen-magnon picture. At $q_0 = 1/2$ the common factor of the pair moves only at
second order ($c - 1 = -0.0005$ on both sides), the lengths are 10 per cent of an excess
that is half as large, and the rest is in the directions (finding 5). The ratios
are $R = 1.458$ ($K = 0.0395$), $1.306$ ($K = 0.0414$) and $1.090$ ($K = 0.1140$), all at
12 Ry and $\delta q = 0.04$; the first two repeat the record's.

**What rules out a defect.** The fixed point is exact ($10^{-13}$ Ry). The total is second
order in each channel. The global rotation costs nothing. The twist has its minimum at
$\lambda = 1$. The cut to the sphere is 400 times below $D\,\delta q^2$. A common factor on
the pair does not separate the excess (`stiffness.py`: with the $U$ the pair is saturated
near the nucleus and changes in the tails), which is why the split above is point by point.

## What was not verified

- No slow test was run, and the regression file has still never run.
- The numbers of this read are at 12 Ry and $\delta q = 0.04$. The record has $D$ at 40 Ry
  (0.0084 and 0.0072 against 0.0092 at 12 Ry).
- The fraction $K\chi_0$ of the true cost was not measured, and the split was not made on a
  cell with two magnetic atoms or with a `becsum`.
- The reason given for the cost of the directions at $q_0 = 1/2$ is an argument.
- Which slow tests kill a mutation was decided by reading them.
- The list of tests that the new default can move comes from a search by reading.
- The origin dependence of a cold run on the ultrasoft oxygen chain was not traced to its
  cause.

## Files

- `review/mutations.py`, `mutations.log`: the nineteen mutations and two controls.
- `review/stiffness.py` with `stiffness_h_u_031.log`, `stiffness_h_u_050.log`,
  `stiffness_h_plain_043.log`: the fixed point, the rotation, the common factor, the width,
  the twist and the sphere.
- `review/stiffness2.py` with `stiffness2_h_u_031.log`, `stiffness2_h_u_050.log`,
  `stiffness2_h_plain_043.log`: directions against lengths, $F/|F|$ and the widths.
- `review/becsum_order.py`, `becsum_order.log`: the order of the total in `becsum` alone.
- `review/guards.py`, `guards.log`: what the frozen landscape refuses.
- `review/factor_midplane.py`, `factor_midplane.log`: $F$ against a direct sum.
- `review/start_far.py`, `start_far.log`: the two starts with the atom stored far away.
- `review/start_translation.py` with `start_translation_o2_us.log`,
  `start_translation_o2_paw.log`: the two starts in the home and the moved cell.
- `review/moments.py`, `moments.log`: three measures of the moment along $\mathbf q$.
