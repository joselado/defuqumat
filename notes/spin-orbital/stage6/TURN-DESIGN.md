# Stage 6d: turning each magnetic atom during the SCF. Design (2026-11-30)

This is the design of piece 6d of `plans/spin-orbital-model.md`, written before any code.
It is read-only on `defuqumat/` and `tests/`. An implementer should be able to work from it
without coming back. The checks behind it are in `turn_checks/` beside this file: a small
mean-field Hubbard chain used as a stand-in SCF map, run with the code's own mixer classes.
Every number from that chain is a number of a toy. It ranks options and tests signs. It
does not replace the measurement on the iron pair and on the oxygen chain, which is the
last section but one.

## What the review found, in the order the plan asks

**The mixer history.** A per-atom turn must turn the stored inputs and residuals with the
same rotation field, and under the default fit it must rebuild the fit vectors from the
turned residuals. Dropping the history is the control arm. Keeping it unturned is the
slowest of the three in every Anderson row of the toy, and slower than the plain run in
three rows of ten. The fixed point is the same for the three options, so
the choice is only about the rate. On the toy the turned history with a turn at every
iteration took 10 to 37 iterations where the plain Anderson run took 36 to 249.

**The torque.** As the plan writes it, $\int w_a\,\mathbf m_{\rm out}\times\mathbf B[\rho_{\rm in}]$,
it is the gradient of the Harris-Foulkes energy only where $\mathbf B[\rho_{\rm in}]$ is
parallel to $\mathbf m_{\rm in}$ at every point, meaning LSDA and the `'kubler'` gradient
correction. The default of a noncollinear gradient functional here is `'grad_m'`
(`scf/potential.py:726`), whose field is not parallel to $\mathbf m$. There the plan's
integral is not zero per atom at self-consistency, so the stepper would never stop. The
design uses the same integral on the residual, $\mathbf m_{\rm out}-\mathbf m_{\rm in}$,
which is identical for LSDA and vanishes at self-consistency for every functional, every
weight and every mask.

**The fixed point.** With the residual form the torque is linear in
$\rho_{\rm out}-\rho_{\rm in}$, so it is zero at self-consistency, no step is proposed and
the turn is the identity. This holds with overlapping weights and with masked atoms.

**The step.** One joint quasi-Newton step over all atoms, bounded per atom. Three changes
against `OrientationStepper`: the trust radius is halved when the gradient changes sign
along the last step (the rule "halve when the torque did not fall" stalls on a cosine past
90 degrees), the step grows where no curvature is known, and the start threshold is
looser, since the slow turn is itself the residual.

**The guards.** Refused by name: a collinear run, fewer than two turned atoms, spin-orbit
coupling (allowed by the physics, not checked in this version), turns of a spiral about an
axis other than the spiral axis, any field or constraint, a meta-GGA, a run with symmetry,
`mixing_space='g'`, `mixing_mode='robust'`, a residual solver, k-point pools.

**The measurement.** Iterations until the energy stays within $10^{-8}$ Ry of the reference
state, on `fe2-canted-nosoc.in` released from 90 degrees and on `o2-chain-spiral-us.in`
with one atom's phase displaced by 40 degrees. Six arms per cell. The runs are named below.

## What the code does today

Let us collect the facts the design rests on, each with its place in the source.

- The global stepper. `OrientationStepper` (`scf/orientation.py:175`) holds a 3x3 BFGS
  inverse Hessian in the rotation vector. It takes no step while `accuracy > start`
  (`:207`, default $10^{-5}$), halves its radius when the torque norm did not fall and
  grows it by 1.5 otherwise (`:215-218`), takes `first_step` along $-G$ before it has a
  curvature (`:249`), and clips the step to the radius (`:252-254`).
- Its torque. `exchange_torque` integrates $\mathbf m\times\mathbf B$
  (`scf/spin_torque.py:133`) of the output density with the input potential
  (`scf/driver.py:10634-10636`). On PAW the one-centre share is added (`:10647-10651`), with
  a Hubbard U the share of `v_ns` (`:10652-10655`, `_hubbard_torque` at `:8137`), and the
  share of an applied field is taken out (`:10665-10666`). The gradient is minus this
  torque (`:11211`).
- Its refusal without the coupling. `_refuse_rotating_moments` (`scf/driver.py:8294-8303`):
  without spin-orbit coupling every orientation has the same energy and the torque is the
  eigensolver's noise. A spiral is not tracked at all (`:9734-9737`).
- The turn of the input. After the mix (`scf/driver.py:11203`) the density is turned by
  `rotate_texture`, `becsum` per species the same way, `ns` by `rotate_ns`
  ($N\to U^*NU^{T}$ in the spin indices, `scf/orientation.py:126`), and the states by
  `rotate_spinors`. On PAW with the coupling `becsum` is not a vector, and a shift is
  measured on the turned states (`:11226-11262`).
- The mixers. The registry (`scf/mixing.py:870-888`) has three classes: `LinearMixer`,
  `AndersonMixer` under every Quantum ESPRESSO name and under `'ldos'`, and `AdaptiveMixer`
  (Elk's). The base `rotate_history` resets (`:204-217`). `AndersonMixer.rotate_history`
  turns the stored inputs and residuals on the flat fit and drops the whole history when
  it holds fit vectors (`:330-349`). The default fit is `rho_ddot` (`RHO_DDOT_FIT = True`,
  `scf/driver.py:772`; the metric is installed at `:9705`), so every global turn is a reset
  today (`notes/AUDIT-2026-11-20b.md`, finding 3). `AdaptiveMixer` has no `rotate_history`,
  so a turn resets its step lengths to `beta`.
- The held patch. `notes/audit-1120/round2-3-rotate-fit-vectors.patch` turns the fit
  vectors of a global turn block by block and keeps the Gram matrix. On the oblique cobalt
  it moved the count from 59 to 48 on one arithmetic order and from 53 to 60 on another, so
  it was not applied.
- The per-atom regions. `LocalRegions` under the default scheme `'qe'` are disjoint
  tapered spheres (`scf/locals.py:16-21`, `system/builder.py:277`), and nothing outside
  them belongs to an atom.
- The evidence of the slow turn. On the iron pair started 90 degrees apart, with one atom
  held and the other free, Anderson left 59 degrees after 100 iterations, and under Elk's
  mixer the free atom trailed the held one by 0.15 degrees when `conv_thr` was met
  (`PLAN.md` P187, `notes/sublattice-requests/results-2026-11-26.log`). A free run of the
  pair from 90 degrees with no atom held is not recorded, and arm A0 below is that run. On the two-oxygen PAW chain with a U
  at $\mathbf q = \mathbf b_3/4$, one sublattice moved 0.17 degrees per iteration between
  iterations 301 and 701 with `dr2` near $10^{-7}$ (`notes/spin-orbital/stage0/RECORD.md`,
  "Measurement 1").

## The turn: what one step does to the next input

We first say what the operation is, since the torque is its derivative.

**The rotation field.** We choose the turned atoms $a = 1,\dots,N_t$ at setup: the atoms
with a nonzero starting moment, or the list the caller gives. Each gets a rotation vector
$\boldsymbol\omega_a$ and a smooth weight on the dense grid,

$$w_a(\mathbf r) = \frac{e^{-d_a(\mathbf r)^2/2s^2}}{\sum_{b} e^{-d_b(\mathbf r)^2/2s^2}},$$

with $d_a$ the minimum-image distance to atom $a$ and $s$ a width, 0.7 bohr by default. The
weights sum to one at every point. The magnetization at $\mathbf r$ is rotated by the
vector

$$\boldsymbol\Omega(\mathbf r) = \sum_a w_a(\mathbf r)\,\boldsymbol\omega_a ,\qquad
\mathbf m'(\mathbf r) = e^{[\boldsymbol\Omega(\mathbf r)]_\times}\,\mathbf m(\mathbf r),\qquad
n'(\mathbf r) = n(\mathbf r).$$

This is a rotation at every point, so it keeps $n$ and $|\mathbf m|$ pointwise, and with
them the Hartree energy and the exchange-correlation energy of LSDA exactly. Where two
weights overlap the rotation vector is interpolated, and the result does not depend on an
order of the atoms. With every $\boldsymbol\omega_a$ equal it is the global rotation of
`rotate_texture`, because the weights sum to one. To first order it changes the input by
$\delta\mathbf m = w_a\,\delta\boldsymbol\omega_a\times\mathbf m$.

We do not use the blend $\mathbf m + w_a(R_a - 1)\mathbf m$. It has the same derivative,
but it shortens $|\mathbf m|$ in the taper: at $w_a = 1/2$ and a turn of 180 degrees it
gives zero.

**Why these weights and not the spheres of `LocalRegions`.** With disjoint spheres the tail
of an atom's magnetization and the induced moments of the ligands stay behind when the atom
turns, and the common rotation of all spheres is not the global rotation. With a partition
of unity over the turned atoms every point follows the nearest magnetic atoms, and the
common rotation is exactly the zero mode that must be projected out. The cost is
$N_t\times n_{\rm grid}\times 8$ bytes on the host, which is the dense layout of
`LocalRegions` (`scf/locals.py:129-161` sizes it). On the toy pair the two choices gave
the same counts, since its ligands carry no moment.

**The band limit.** A product of a smooth weight and a density has Fourier components
outside the dense sphere. The stopping test reads the dense list only (`scf_accuracy_split`
transforms the residual with `gvectors.fft_index`, `scf/potential.py:211`, called with
`basis.dense` at `scf/driver.py:10393`), and so does the default fit. So such a component
of the input would be invisible to both and would decay as $(1-\beta)^n$. The turned
magnetization is therefore projected on the sphere it lives on before it is used. The
charge is not touched by a turn and is not projected. After the projection $|\mathbf m|$
is kept to the size of the removed part, which the test below bounds.

Which sphere depends on the run. Away from a spiral the three components are real fields
on the resident dense list. On a spiral only the transverse pair changes under a phase
turn, $m'_+\to e^{i\Phi(\mathbf r)}m'_+$ with $\Phi = \sum_aw_a\phi_a$, and the pair
$m'_+ = m'_x + i\,m'_y$ is cut on the displaced sphere $\{\mathbf G: |\mathbf G-\mathbf
q| < G_\rho\}$ where the run has one (`Calculation.spiral_dense`,
`scf/driver.py:3155-3166`, built for an augmented run or a double grid). So the pair is
transformed as one complex field and kept on the indices that `_spiral_pair_index`
returns (`scf/driver.py:867-880`). Where the run has no displaced list that function
returns the whole box, the pair is not cut anywhere, and nothing is projected.

**`becsum` and `ns`.** These are quantities of one atom, so they turn rigidly. Atom $b$ of
any species takes the rotation $R_b = e^{[\boldsymbol\Omega(\boldsymbol\tau_b)]_\times}$,
the field read at its own position. For a turned atom this is $\boldsymbol\omega_a$ to
$e^{-R^2/2s^2}$, and a ligand between two magnetic atoms takes the interpolated vector.

- `becsum` of species $t$ is `(nspin_mag, nat_t, nh, nh)` (`scf/density.py:403`). Channels
  1 to 3 of atom $b$ are multiplied by $R_b$, as `rotate_texture` does for all atoms at
  once.
- `ns` is `(4, nslot, ldmx, ldmx)`. The slot of atom $b$ becomes `rotate_ns(ns[:, slot],
  Omega(tau_b))`.

Inside the augmentation sphere the grid density turns by $\boldsymbol\Omega(\mathbf r)$ and
`becsum` by $\boldsymbol\Omega(\boldsymbol\tau_b)$. These differ where the sphere reaches
the taper between two atoms. The mismatch is first order in the step, so it vanishes at the
fixed point, and it is of the kind the mixer already makes when it combines `becsum` with
the density's coefficients. On an ultrasoft run in the real-space layout nothing reads the
input `becsum` (`onecenter` returns before it without PAW, `scf/driver.py:10147-10151`). On
PAW it enters `ddd_paw`. The setup prints the smallest $w_a$ on each atom's augmentation
sphere, and warns below 0.9.

**What is not turned.** The states that start the next diagonalization. A rotation that
depends on position is not a 2x2 matrix on a spinor of plane waves, it is a product in real
space (four transforms per band). The first version leaves the states alone, and the
measurement counts Davidson steps so that the cost is seen. The meta-GGA's `tau` is not
turned either, and a meta-GGA is refused as for the global turn.

**On a spiral.** The density of a spiral is kept in the frame that turns with $\mathbf q$
(`scf/continuation.py:449`). A rotation about the spiral axis $z$ by $\phi_a$ commutes with
that frame, so the same formulas hold with $\boldsymbol\omega_a = \phi_a\hat{\mathbf z}$:
the turning-frame density is rotated about $z$ by $\sum_a w_a\phi_a$, and the blocks of
`becsum` and `ns` of atom $b$ by $R_z(\sum_a w_a(\boldsymbol\tau_b)\phi_a)$. No phase
$\mathbf q\cdot\boldsymbol\tau_a$ enters. A turn about a transverse axis changes the cone
angle and does need the frame conversion with $\mathbf q\cdot\boldsymbol\tau_a$, which is
the sign question of the transport of Stage 6. It is frozen in this version.

## The torque and the Harris-Foulkes energy

We ask whether the plan's torque is the gradient of the energy that each iteration
evaluates. The answer is yes for a field parallel to $\mathbf m$, and no in general, and
one identity gives both.

**The identity.** The total of one iteration is the Harris-Foulkes functional of the input
(`scf/driver.py:2140-2149`),
$E_{\rm HF}[x_{\rm in}] = \sum_n f_n\epsilon_n[V_{\rm in}] - \langle V_{\rm in}, x_{\rm in}\rangle + E_{\rm Hxc}[x_{\rm in}]$,
where $x$ stands for the density with `becsum` and `ns`, and $V$ for the potential with
`ddd_paw` and `v_ns`. The band sum is stationary in the states and the occupations, so its
variation is $\langle\delta V_{\rm in}, x_{\rm out}\rangle$, and the other two terms give
$-\langle\delta V_{\rm in}, x_{\rm in}\rangle$. So

$$\delta E_{\rm HF} = \big\langle\, \delta V_{\rm in}\,,\; x_{\rm out} - x_{\rm in}\,\big\rangle ,
\qquad \delta V_{\rm in} = \frac{\delta V}{\delta x}\,\delta x_{\rm in}.$$

With a smearing $E$ is the free energy and the identity is the same.

**Under the turn.** The turn changes the input by
$\delta\mathbf m_{\rm in} = w_a\,\boldsymbol\omega_a\times\mathbf m_{\rm in}$. If the
functional reads the magnetization through $|\mathbf m(\mathbf r)|$ alone, the field turns
with the magnetization at every point, for any rotation field:
$\delta\mathbf B_{\rm in} = w_a\,\boldsymbol\omega_a\times\mathbf B_{\rm in}$ and
$\delta v_0 = 0$. This holds for LSDA and for `'kubler'`, whose gradient term reads
$\nabla|\mathbf m|$. Then

$$\frac{\partial E_{\rm HF}}{\partial\boldsymbol\omega_a}
 = \int w_a\,\mathbf B_{\rm in}\times(\mathbf m_{\rm out}-\mathbf m_{\rm in})\,d^3r
 \equiv -\mathbf T_a ,\qquad
 \mathbf T_a = \int w_a\,(\mathbf m_{\rm out}-\mathbf m_{\rm in})\times\mathbf B_{\rm in}\,d^3r .$$

For these functionals $\mathbf B_{\rm in}\parallel\mathbf m_{\rm in}$ at every point, so
$\mathbf T_a = \int w_a\,\mathbf m_{\rm out}\times\mathbf B_{\rm in}$, which is the plan's
integral with the order of `exchange_torque`. So the plan's statement is exact there, with
overlapping weights too, since the argument is pointwise. `turn_checks/check_gradient.py`
holds a central difference of the one-shot energy against $-\mathbf T_a$ on the toy, at an
input with a residual of 0.28: they agree to $2\times10^{-11}$ on $9\times10^{-3}$, for
disjoint weights, for a partition and for weights that overlap without summing to one.

**Where the plan's form fails.** The cancellation $\int w_a\,\mathbf m_{\rm in}\times\mathbf
B_{\rm in} = 0$ is pointwise only for a parallel field. For any functional the integral
over the whole cell vanishes by rotation invariance, but a weight makes it local, and the
integral over one atom does not. `scf/spin_torque.py` says this of its own `sites` and
measures $1.6\times10^{-4}$ Ry on one site of nickel under a source-free field. Three
fields of this code are not parallel to $\mathbf m$: `'grad_m'`, which is the default of a
noncollinear gradient functional, `nosource`, and an applied or constraining field inside
`v_scf`. With the plan's form the per-atom torque of such a run is finite at
self-consistency. `turn_checks/check_step.py` shows it on the toy with a fixed field added.

**What the design uses.** The residual form above, for every functional, and with the
exchange-correlation field alone as $\mathbf B_{\rm in}$. It is the derivative of one
pairing,

$$\mathbf T_a = \frac{\partial}{\partial\boldsymbol\omega_a}
\Big\langle V_{\rm in}\,,\; \mathcal R(\boldsymbol\omega)\,(x_{\rm out}-x_{\rm in})\Big\rangle\Big|_{\boldsymbol\omega=0},$$

with $\mathcal R(\boldsymbol\omega)$ the turn of the section above applied to the residual.
Block by block:

- The grid: $\frac{\Omega}{n_{\rm grid}}\sum_{\mathbf r} w_a\,(\mathbf m_{\rm out}-\mathbf
  m_{\rm in})\times\mathbf B_{\rm in}$, with $\mathbf B_{\rm in}$ the components 1 to 3 of
  the input `v_scf`.
- PAW: $\sum_b w_a(\boldsymbol\tau_b)\sum_{ij}\,\Delta\mathbf b^{\,b}_{ij}\times\mathbf
  D^{\,b}_{ij}$, with $\Delta\mathbf b$ the three magnetization channels of
  `becsum_out - becsum_in` of atom $b$ and $\mathbf D$ those of the input `ddd_paw` block
  of the same atom, read as `_paw_deband` reads it (`scf/driver.py:690`).
- DFT+U: $\sum_b w_a(\boldsymbol\tau_b)\,\partial_{\boldsymbol\omega}\,{\rm Re}\sum
  \texttt{spin\_turned\_ns}(\Delta N^{b},\boldsymbol\omega)\,v_{ns}^{b}$ with
  $\Delta N = $ `ns_out - ns_in` of the slot of atom $b$, which is `_hubbard_torque`
  (`scf/driver.py:8137`) per slot and on the residual.

**What it is, per functional.** For LSDA and `'kubler'`, for the onsite Hubbard energy and
for a one-centre energy that is invariant under a spin rotation of its own atom, it is the
exact gradient $-\partial E_{\rm HF}/\partial\boldsymbol\omega_a$. The one-centre
energy of a gradient functional on the PAW spheres is not of that kind: it reads a fixed
axis that does not turn (`_onecenter_torque`, `scf/driver.py:7989-7999`), so `ddd_paw` does
not turn as a vector and the PAW share is a search direction there. Cell C below is of
this kind. For `'grad_m'` the field
does not turn rigidly under a rotation that varies in space, and the exact gradient differs
by a term of the order of $|\nabla w_a|$ times the residual. There $\mathbf T_a$ is a search
direction that vanishes with the residual. The exact gradient is one vector-Jacobian
product of `v_of_rho` per iteration, $\mathbf g = (\delta V/\delta x)^{T}(x_{\rm
out}-x_{\rm in})$ contracted with $w_a\,\hat{\mathbf e}_c\times\mathbf m_{\rm in}$. It is
not in this version, and the gradient test below records how far the cross product is from
it under `'grad_m'`.

**The sign.** $\mathbf T_a$ is minus the gradient, so the first step is along
$+\mathbf T_a$. For a field antiparallel to $\mathbf m$, as the exchange field is,
$\boldsymbol\omega\propto\mathbf m_{\rm in}\times\mathbf m_{\rm out}$ and the input moment
turns towards the output moment. On the toy a step of 0.057 degrees along $+\mathbf T_a$
took the angle between input and output moment from 0.211 to 0.154 degrees. With the sign
reversed, the run of the soft pair climbs to the parallel state, the maximum in the angle,
and converges there $2.8\times10^{-3}$ above (`check_step.py`, part 3). Note how small
that angle is: the pair was 80 degrees from its fixed point and the output leaned 0.2
degrees off the input. This is the slow turn. The transverse response of a rigid moment
follows the field it is given, so the residual along a relative angle is the exchange
between the atoms over the onsite splitting.

**Why descending is right.** $E_{\rm HF}$ is stationary at self-consistency and is not a
minimum in every direction. Its second variation is $\delta x\,K(\chi_0K-1)\,\delta x$. In
a transverse magnetic direction the kernel $K$ is negative and $1-\chi_0K$ is positive for
a stable state, so the energy is a minimum there, and it is a maximum in the Hartree
directions. The stepper moves only along the angles.

## The fixed point cannot move

We need three statements, and each holds by construction.

**At self-consistency no step is taken.** $\mathbf T_a$ is linear in $x_{\rm out}-x_{\rm
in}$, so it is zero when they are equal, whatever the weights are and whether they overlap.
The stepper returns nothing for a zero gradient, and the driver takes no step below
`site_torque_conv_thr`. So the next input is the mixed one, untouched.

**A state that is not self-consistent cannot be accepted.** The turn acts after the mix, on
the next input only. The stopping test of an iteration reads the input and the output of
that iteration, before any turn. The run is converged when `accuracy < conv_thr` as today
and, in addition, when every active $|\mathbf T_a|$ is below `site_torque_conv_thr`. The
second condition only delays the stop. It is also what a plain run lacks: with a soft
angle, `dr2` goes as the square of the lean, and a run can meet `conv_thr` with the angle
still moving (0.15 degrees on the iron pair of P187).

**Masking removes coordinates and nothing else.** An atom whose input site moment
$|\mathbf M_a| = |\int w_a\mathbf m_{\rm in}|$ is below `site_moment_min` gets
$\boldsymbol\omega_a = 0$ and its torque is left out of the stopping test. This changes
which directions the stepper moves along, and the statement above does not use them. The
mask is needed for the reason the global turn is refused without the coupling
(`scf/orientation.py:39-43`): the curvature along the rotation of an atom goes as its
moment squared, the noise of its torque goes as its moment, and a step is their ratio. The
toy does not show this: with a third weight on a ligand and noise of $10^{-7}$ or
$10^{-5}$ added to the output, the runs with and without the mask take 8 to 12 iterations
(`check_step.py`, part 3). Its ligand has almost no exchange field. So the mask rests on
the argument, and the test that it acts is the one of the stepper below.

With some atoms masked, the common rotation of the active ones is no longer the global
rotation, and it is gapped only by the region of the masked atoms. We project it out all
the same, for the same reason.

## The mixer history

The question is what the stored pairs mean after a turn. A stored pair is an input $x_i$
and its residual $r_i = F(x_i) - x_i$. Three things can be done at a turn
$\mathcal R$: forget the pairs, replace them by $(\mathcal Rx_i, \mathcal Rr_i)$, or leave
them.

**The fixed point is safe in all three.** At a fixed point no turn is taken, so the history
is not touched. Before it, the stopping test reads the newest pair, which is always an
exact evaluation. So a wrong history can slow the run or make a bad step, and it cannot
make the run stop at a state that is not self-consistent. What differs is the rate.

**Which pairs stay closest to the map.** Let $J = \partial F/\partial x$. A turned pair is
an exact pair of the map where $F$ commutes with the turn. The onsite part of $J$, the
response of an atom to its own exchange field and to the charge, commutes with the rotation
of that atom exactly for LSDA. What does not commute is the part that couples the
directions of different atoms, which is the exchange between them over the onsite
splitting, a small number and the very reason the turn is slow. So a turned pair is wrong
by this small ratio times the angle. A kept pair is an exact pair, but of a point at another
orientation, and the linear model of Anderson then interpolates between two frames: the
chord of a rotation shortens the moment, and the error is of the order of the angle itself
on the stiff part of the map. A kept history also undoes the turn: the next input is
$\sum_ic_ix_i + \beta\sum_ic_ir_i$ with $\sum_ic_i = 1$, so its angle is an average over
the stored angles, and the fit cannot prefer the new frame because the residual along a
soft angle is small. This is the sentence of `notes/ORIENTATION-NEXT.md` ("a density turned
under an unturned history is pulled back") and it holds here for the same reason.

**The numbers of the toy.** Iterations to `dr2` $<10^{-14}$ and a torque below $10^{-8}$,
with a turn at every iteration (`turn_checks/check_history.log`; the log also has the two
other start rules, the counts of turns, and the pair started at 30 degrees). All converged
runs of a row end at the same energy to $10^{-14}$.

| cell of the toy | mixer | plain | drop | rotate | keep |
|---|---|---|---|---|---|
| pair with ligands, from 90 degrees | Anderson 0.3 | 75 | 30 | 13 | 159 |
| | Anderson 0.7 | 78 | 16 | 11 | 47 |
| | Elk's, 0.05 | 2256 | 94 | 22 | 22 |
| the same pair, U doubled (softer angle) | Anderson 0.3 | 249 | 25 | 11 | 341 |
| | Anderson 0.7 | 228 | 14 | 10 | 369 |
| | Elk's, 0.05 | not in 8000 | 75 | 21 | 21 |
| ring of three unequal sites (ends collinear) | Anderson 0.3 | 77 | 22 | 33 | 45 |
| | Anderson 0.7 | 111 | 25 | 37 | 49 |
| | Elk's, 0.05 | 1660 | 34 | 21 | 21 |
| molecule of three sites (ends at 144, 131, 85 degrees) | Anderson 0.3 | 55 | 44 | 28 | 45 |
| | Anderson 0.7 | 36 | 20 | 19 | 29 |
| | Elk's, 0.05 | 451 | 141 | 28 | 28 |
| the same molecule, U doubled | Anderson 0.3 | 114 | 32 | 21 | 39 |
| | Anderson 0.7 | 100 | 20 | 26 | 53 |
| | Elk's, 0.05 | 1253 | 119 | 20 | 23 |

For Elk's mixer "rotate" turns the last residual and keeps the step lengths, and "keep"
leaves both.

The reading. With Anderson a turned history is the fastest in seven of the ten rows and
dropping in three, and both beat the plain run in every row, by 1.2 to 23. With Elk's
mixer dropping resets every step length to its floor and costs a factor of 1.6 to 6
against keeping them. A kept Anderson history is the slowest of the three in all ten rows, and slower than the
plain run in three of the four rows of the pair.
The softer the angle, the larger the gain: the pair with U doubled goes from 249 to 11. The turned
history is sensitive to when the turns are taken: with turns held back until the residual
is small it has outliers (128 and 479 iterations in the log), and dropping does not. So the
turned history goes with a turn at every admitted iteration.

A fourth option was tried and is rejected: putting the angles in the mixed vector, with
each stored input carrying its angle relative to the current frame, so that Anderson
extrapolates the angles too. It stepped past the minimum onto another stationary state in
the pair and did not converge on the ring (the rows `joint` of the log).

**The decision.** `site_turn_history='rotate'` is the default: the stored inputs and
residuals take the turn of the section "The turn", `becsum` and `ns` blocks included.
`'drop'` is the other value and is the control arm of the measurement. There is no
`'keep'`.

**Under the default fit.** The fit vectors are Fourier coefficients on the dense sphere
(`_rho_ddot_metric`, `scf/driver.py:797`), and a rotation that depends on position is a
convolution there. So they cannot be turned block by block as the held patch does for a
global turn. They are recomputed: `fit_i = metric(turned residual_i)`, one transform of
each stored residual per turn, which is small beside an iteration. A turn followed by the
projection is not an isometry of `rho_ddot`, so the cached Gram matrix is dropped and
`_extend_gram` rebuilds it at the next mix (it does when `_gram` is `None`,
`scf/mixing.py:667-673`).

**Elk's mixer.** `AdaptiveMixer` stores no inputs, only a step length per component and the
last residual. Its step lengths are any numbers between `beta` and `beta_max`, so keeping
them cannot move a fixed point, and resetting them costs the iterations they took to grow
(22 against 94 on the toy pair, 21 against 75 on the soft pair). So a turn keeps `_betas`
and turns `_previous`, whose sign against the next residual is the rule.

**The global path is not changed.** `rotate_moments` keeps today's behaviour, reset under
the default fit included, because the counts of I78, I112 and I113 were recorded with it.
The new argument below is used by the per-atom turn only.

## The step

**The coordinates.** One rotation vector per turned atom, $3N_t$ numbers, and one stepper
for all of them. The gradient is $\mathbf g = -(\mathbf T_1,\dots,\mathbf T_{N_t})$.

**Why one joint stepper.** Take two atoms with $E = -J\cos(\phi_1-\phi_2)$. A Newton step
of each atom with the other held uses the curvature $J\cos\phi$ and moves each by
$\tan\phi$, so the relative angle goes from 60 degrees to 138 degrees on the other side,
then to 240, 42 and 61, and never settles (`check_step.py`, part 1). The curvature of the relative angle is twice that of either
atom. A quasi-Newton step in the joint vector learns it from the first secant, since the
first step is already along the relative direction.

**The directions that are not moved along.** They are projected out of the gradient and of
the step, as orthonormal rows in the $3N_t$ space, rebuilt at every iteration from the
input site moments:

- every component of a masked atom;
- for each active atom, the rotation about its own moment $\hat{\mathbf M}_a$, which moves
  nothing;
- the three common rotations of the active atoms. Without spin-orbit coupling they are the
  zero modes the global turn is refused for. Their gradient, $\sum_a\mathbf T_a$, is the
  total torque, zero up to the solver's noise. Without this projection the soft pair of
  the toy takes 17 iterations in place of 11;
- on a spiral, the $x$ and $y$ components of every atom, and the common phase.

**The rules carried over from `OrientationStepper`.** The first step along $-\mathbf g$,
`first_step` (0.05 rad) for the atom with the largest gradient. The BFGS update of the
inverse Hessian with its three conditions (`scf/orientation.py:226-228`). The fall back to
the first-step form when the quasi-Newton step is not a descent direction. No step when the
largest $|\mathbf T_a|$ is below `site_torque_conv_thr`. The previous pair kept across the
iterations in which no step is taken.

**What changes.**

- The bound is per atom: the largest $|\boldsymbol\omega_a|$ is clipped to the radius. A
  bound on the norm of the whole vector would shrink each atom's step as $1/\sqrt{N_t}$.
- The trust radius is `site_turn_trust`, 0.3 rad by default. The iron pair has 90 degrees
  to cover and a turn keeps $n$ and $|\mathbf m|$, so it disturbs the density less than the
  global turn with the coupling, for which 0.1 was chosen on PAW nickel. The soft pair of
  the toy takes 12, 11 and 10 iterations at 0.1, 0.3 and 1.0.
- The radius is halved when the gradient has changed sign along the last step,
  $\mathbf g_{\rm new}\cdot\mathbf s_{\rm prev} > 0$, and then set to half the largest
  per-atom length of that step. Otherwise it grows by 1.5 up to the trust. The rule of
  `OrientationStepper`, halve when the torque did not fall, stalls on a cosine started past
  90 degrees, where the torque grows along the descent. On $-J\cos(\phi_1-\phi_2)$ started
  at 170 degrees it has not arrived after 60 steps at a trust of 0.1 or of 0.3, and from 120
  degrees at 0.1 it is 97 degrees away after 60. The new rule arrives in 14 to 33 steps
  (`check_step.py`, part 2).
- Where no curvature is known, or the quasi-Newton step is not a descent direction, the
  step is along $-\mathbf g$ with a largest per-atom turn that starts at `first_step` and
  grows by 1.5 at each step, up to the radius. Past 90 degrees every secant has
  $\mathbf s\cdot\mathbf y < 0$ and is skipped, so without the growth that stretch is
  crossed 0.05 rad at a time. With it the same starts take 9 to 19 steps.
- The start threshold `site_turn_start` is $10^{-3}$ by default, and a step is taken at
  every iteration below it. The global rule waits for `dr2` $\le 10^{-5}$ and for the
  density to recover after each step. Here the slow turn is itself the residual: the oxygen
  chain sat near $10^{-7}$ while turning 0.17 degrees per iteration, and a run turning
  faster sits higher, so a tight threshold may never be met. On the toy the wait also costs
  most of the gain (71 to 86 iterations on the pair against 11 to 30).

**The bound against an oscillation between two sublattices.** An oscillation is a sequence
of steps in which the gradient changes sign along each step. By the rule above each such
step is at most half as long as the one before, so the total path of an oscillation is at
most twice its first step, and its amplitude falls at least as $2^{-k}$. The secant of an
overshoot has $\mathbf s\cdot\mathbf y > 0$, so it also corrects the curvature, and the
halving is only the bound that holds when the update is skipped. The floor of the radius is
`trust / 1024`, below any angle that matters and above the secant floor of $10^{-8}$ rad.

**When the set of active atoms changes**, the inverse Hessian and the previous pair are
forgotten and the radius goes back to the trust. An atom is masked below `site_moment_min`
and active again above 1.25 times it, so a moment at the threshold does not flip the mask
at every iteration.

## Guards

Each line is refused by name in `_refuse_turning_sites`, with the reason in the message.

- A collinear run (`nspin = 2`), or `noncolin` without a magnetization: one axis, nothing
  to turn. A noncollinear run whose moments happen to be parallel is accepted, and its
  torque is zero by symmetry.
- Fewer than two turned atoms: the turn of one atom is the global rotation.
- Together with `rotate_moments`: two steppers on the same coordinates.
- Spin-orbit coupling (`lspinorb` with `soc_scale` not zero). The physics allows it. A
  relative angle is never a zero mode, and with the coupling the common rotations are not
  zero modes either, so they would simply not be projected out, and the per-atom turn would
  contain the global one. What is missing is the machinery and its check: on a fully
  relativistic ultrasoft or PAW dataset `becsum` is not a vector under a spin rotation
  ($4.6\times10^{-2}$, `scf/driver.py:8001-8008`), the global turn corrects it with a shift
  measured on the turned states, and a turn per atom has no turned states. On a
  norm-conserving dataset every piece is exact (`rotate_ns`, `scf/orientation.py:135`), but
  no canted magnetic cell with such a dataset is committed (`fe2-canted-soc.in` is
  ultrasoft). So it is refused as not checked, and its lift is Stage 7's.
- A spiral: accepted for the phases about the spiral axis only, as said above. The
  torque of a spiral is new, since `track_orientation` leaves spirals out. Its $z$
  component, $(\Delta\mathbf m'\times\mathbf B')_z$, is the same in the turning frame and
  in the laboratory.
- A magnetic field or a constraint of any kind, `reducebf` included, and a constraint on
  `ns`. A constraining field is not parallel to $\mathbf m$ and changes between iterations.
  The useful case, turning the free rows of `'atomic fsm direction'` while the held rows
  stay masked, is an open point.
- `nosource`: the field has no energy, so the argument of the gradient does not apply.
- A meta-GGA: `tau` has a vector part that is not turned (the refusal of the global turn,
  `scf/driver.py:8315-8321`).
- A gradient functional under `'kubler'` with a signed axis: the axis is static and is
  right only for a texture that stays collinear. `Calculation.quantization_axis` is set
  whenever the starting moments are all parallel (`scf/driver.py:3351-3362`), also for
  LSDA, which never reads it, so the guard tests the functional and the branch and not
  the axis alone. A parallel start under LSDA is accepted.
- A run with symmetry: `nosym = .true.` is required. The turning group of the global turn
  keeps the inversion, which maps one atom on another and would tie their turns.
- `mixing_space = 'g'`: the stored density is the smooth sphere and the shell is rebuilt
  from `becsum`, and a turn in real space of that layout is not written.
- `mixing_mode = 'robust'` and any `scf_solver` other than the mixing loop, as for the
  global turn (`scf/driver.py:8701-8702`).
- K-point pools: not measured.

Not refused, and said in the docstring: `'grad_m'` (a search direction, see above), a
Hubbard U on any dataset without the coupling, PAW without the coupling. The refusal of
the global turn for a U on PAW (`scf/driver.py:8330-8336`) belongs to the shift under the
coupling, which this version never takes.

## What is added, file by file

**`defuqumat/scf/site_turn.py`, new.**

- `SiteWeights`, an `equinox.Module`: `weights` `(N_t, n1, n2, n3)`, `at_atoms`
  `(N_t, nat)` holding $w_a(\boldsymbol\tau_b)$, and static `atoms`, `width`.
- `build_site_weights(cell, structure, grid, atoms, width=0.7)`: the formula of "The
  turn", on the host with `_grid_points` and `_minimum_image_distances` of `scf/locals.py`,
  the exponent shifted by its smallest value at each point. Dtypes from `config`.
- `rotation_field(weights, omegas)`: $\boldsymbol\Omega(\mathbf r)$, `(3, n1, n2, n3)`.
- `turn_density(rho, omega_field)`: Rodrigues at every point, written as
  $\mathbf m + a\,\boldsymbol\Omega\times\mathbf m + b\,\boldsymbol\Omega\times(\boldsymbol
  \Omega\times\mathbf m)$ with $a = \sin\theta/\theta$ and $b = (1-\cos\theta)/\theta^2$ as
  functions of $\theta^2$, their series below $\theta^2 = 10^{-8}$ under a `jnp.where` with
  a safe argument in the branch not taken. No norm of $\boldsymbol\Omega$ appears, since
  the tests differentiate through $\boldsymbol\omega = 0$ (the trap of `abs` at a forced
  zero).
- `project_turned(calculation, rho)`: the projection of "The band limit". The three
  magnetization components on `basis.dense.fft_index` away from a spiral; on a spiral the
  complex pair on the first return value of `_spiral_pair_index(calculation)`, and the
  charge and $m_z$ left as they are.
- `turn_becsum(becsum, species_atoms, omega_at_atoms)` and `turn_ns(ns, slot_atoms,
  omega_at_atoms)`: per atom, with `rotate_texture` and `rotate_ns`.
- `site_torques(weights, rho_in, rho_out, v_in, volume)`, `becsum_site_torques(...)`,
  `ns_site_torques(...)`: the three blocks of $\mathbf T_a$, `(N_t, 3)` in Ry per radian.
  The last two are written as `jax.jvp` of the pairing through `turn_becsum` and
  `spin_turned_ns`, so that the formula and the operation cannot drift apart.
- `site_frozen_rows(moments, active, common=True, phase_only=False)`: the orthonormal rows
  of "The step".
- `SiteStepper(n_sites, trust=0.3, first_step=0.05, start=1e-3)` with
  `propose(gradient, accuracy, frozen, active)` returning `(N_t, 3)` or `None`. The
  prototype is `SiteStepper` in `turn_checks/toy.py` with `halve_on='overshoot'`,
  `start_rule='accuracy'` and `grow=True`. Its `steady` rule is not carried over. The
  table of the mixer history was made with `grow=False`, whose first steps are 0.05 rad in
  the norm of the whole vector. Where the prototype and this text differ, the text wins:
  the prototype's radius floor is `trust / 64`, it has no reset when the set of active
  atoms changes and no hysteresis of the mask, and it normalizes the fallback step by the
  whole vector unless `grow` is set.
- `turned_start(calculation, result, omegas)`: the turn applied to a result's density,
  `becsum` and `ns`, returned as the `starting_density`, `starting_becsum` and
  `starting_ns` of `run_scf`. It builds the displaced starts of the tests and of the
  measurement, and it is the seed tool for a chosen relative angle.
- `TURN_SIGN = 1.0`, a module constant kept so that the test of the sign can be run with
  the other value, as `HUBBARD_TORQUE` is kept.

**`defuqumat/scf/mixing.py`.**

- `Mixer.rotate_history(transform, residual_transform=None, refit=None, isometry=True)`:
  the base still resets.
- `AndersonMixer.rotate_history`: without `refit`, as today (a history with fit vectors is
  dropped). With `refit`, the inputs and residuals are transformed, `_fits[:] = [refit(r)
  for r in _residuals]`, and `_drop_gram()` when `isometry` is false.
- `AdaptiveMixer.rotate_history`: `_betas` kept, `_previous = residual_transform(_previous)`.

**`defuqumat/scf/driver.py`.**

- `run_scf` options: `turn_sites` (`False`, `True` or a list of atom indices),
  `site_torque_conv_thr = 1e-6` (Ry per radian, the largest per-atom norm),
  `site_turn_trust = 0.3`, `site_turn_start = 1e-3`, `site_moment_min = 0.1` ($\mu_B$),
  `site_turn_width = 0.7` (bohr), `site_turn_history = 'rotate'`.
- `_refuse_turning_sites(calculation, field, mixer, ...)`, called where
  `_refuse_rotating_moments` is (`:9763`), and the new flag in `_refuse_robust` (`:8669`),
  `_refuse_under_pools` (`:8578`) and the residual-solver branch.
- In the loop: the torques where the global one is recorded (after `:10630`), with
  `potential` and `v_ns` still the input's; the stopping condition beside the global one
  (`:10708`); the turn after the mix and after the field steps (`:11203`), which turns
  `rho`, `becsum_state`, `ns_state` and calls `mixer.rotate_history` with the packed turn
  and a `refit` that unpacks a residual and calls `mixer.metric`, or `mixer.reset()` under
  `'drop'`.
- The record: `history[i]['site_torques']`, `history[i]['site_turn']` (the step taken, or
  absent), `SCFResult.site_torques`, and the verbose line with the largest $|\mathbf T_a|$
  and the turn in degrees.

**`defuqumat/calculator.py`.** The options are forwarded as `becsum_conv_thr` is (`:133`,
`:227`), following `.claude/rules/calculator.md`.

## Tests

All fast. Each line says what it fails on.

Without an SCF, in `tests/unit/test_site_turn.py`:

- The weights sum to one to $10^{-12}$, $w_a(\boldsymbol\tau_a) > 1-10^{-6}$, and they are
  periodic. Fails on a missing image or a missing normalization.
- The turn keeps $n$ and $|\mathbf m|$ at every point to $10^{-13}$ before the projection,
  and the blend $\mathbf m + w(R-1)\mathbf m$ does not (zero at $w = 1/2$ and 180 degrees),
  which is the control.
- Equal turns of every atom are `rotate_texture` with `rotation_matrix`, to $10^{-13}$.
  Fails if the weights do not sum to one or if the rotation vectors are composed in an
  order.
- The projection: the turned and projected magnetization has no coefficient outside the
  dense list, and the site moments move by less than a stated bound for a turn of 0.3 rad.
  On a spiral with a displaced list the pair has no coefficient outside that list, and the
  projection on the centred list, which is the wrong one, removes a part that the test
  measures as the control.
- Each block of the torque is the derivative of its pairing under the actual operation:
  `site_torques` against `jax.jvp` of $\boldsymbol\omega\mapsto\langle\mathbf B, $
  `turn_density`$(\Delta\mathbf m)\rangle$, and the same for `becsum` and `ns`, on random
  smooth fields, to $10^{-12}$. Fails on a wrong sign (twice the value), on the weight of
  another atom, and on a ligand's share given to one atom instead of split by
  $w_a(\boldsymbol\tau_b)$.
- The torque is exactly zero when the output equals the input, for a field that is not
  parallel to $\mathbf m$, and $\int w_a\,\mathbf m\times\mathbf B$ is not. This is the
  test that fails on the plan's form.
- The stepper on $E = -J\cos(\phi_1-\phi_2)$: converges from 60, 120, 170 and 179 degrees
  within 20 steps (the prototype takes 6, 9, 11 and 10 at a trust of 0.3), and with the
  rule "halve when the torque did not fall" the start at 170 degrees does not, which is the
  control; the per-atom bound holds; after a sign change of the
  gradient the next step is at most half the last; a masked atom gets a zero step even with
  the largest entry of the gradient, and with the mask dropped it moves; the common
  rotation and the rotation about each moment are absent from every step; a gradient below
  the threshold gives `None`. The control is part 1 of `check_step.py`, two separate Newton
  steps, which does not settle.
- The mixers: with fit vectors and a `refit`, the history keeps its length, every fit
  vector equals the metric of its turned residual, and the next Gram matrix is that of the
  new fit vectors; without `refit` the history is dropped as today, so
  `test_rotating_moments.py` passes unchanged. `AdaptiveMixer` keeps `_betas` and turns
  `_previous`.
- Every refusal of "Guards" fires, one assertion each.

With an SCF of a few iterations, in `tests/unit/test_site_turn_scf.py`:

- **The gradient.** On `fe2-canted-nosoc.in` with the two moments seeded 90 degrees apart
  (`System.with_moments`, `system/builder.py:717`), three iterations give an input that is not
  self-consistent. From it, one iteration with `diago_thr_init = 1e-11` gives
  $\mathbf T_a$, and one iteration from each of `turned_start` at $\pm10^{-3}$ rad gives
  `history[0]['total_energy']`, the Harris-Foulkes total. Every one-shot run passes
  `starting_density`, `starting_becsum` and, with a U, `starting_ns`, and leaves
  `mixing_fixed_ns` at zero: the first iteration replaces the input `ns` by `ns_adj` only
  when neither a density nor an `ns` was given (`scf/driver.py:10562`), and with them the
  total is the functional of the input that was passed. The central difference equals
  $-T_{a,c}$ for the two atoms and the two axes normal to the moment, to a bound set after
  the first run and expected near $10^{-4}$ of the torque. Fails on the sign, on the weight
  and on `m_out` used with a non-parallel field. The same test runs once under PBE with
  `'kubler'` and once with `'grad_m'` on the cheapest noncollinear gradient cell, and the
  second number is recorded, not bounded: it is the size of what the cross product misses.
- **The spiral phase.** On `h2-chain-spiral.in` at its own $\mathbf q$: the difference of
  the one-shot energy under a phase turn of the second atom against $-T_{a,z}$.
- **The Hubbard and the PAW share.** The same phase difference on `h2-chain-spiral.in`
  with `U H-1s 4.0` (its header gives the card) and on `o2-chain-spiral-us.in` with
  `O.pz-kjpaw.UPF`: the total matches, and with the share switched off it misses by a
  recorded amount, as I112 measured for the global torque. The $x$ and $y$ components of
  the two shares are held by the tests without an SCF.
- **The fixed point.** From a converged state of the cheapest two-atom cell, a run with
  `turn_sites=True` takes no turn and returns the same energy to $10^{-12}$ Ry. From
  `turned_start` with the second atom displaced by 20 degrees, the run with turns and a
  plain run at a tight `conv_thr` end at the same energy and the same relative angle. With
  `site_moment_min` above every moment the run is the plain run, with equal `dr2` at every
  iteration.
- **The sign in a run.** With `TURN_SIGN = -1` the relative angle of the displaced start
  moves away from the reference over the first three turns.
- **The wiring of the history.** After each turn of a six-iteration run, every stored fit
  vector equals the metric of its stored residual to $10^{-12}$, and the history has kept
  its length.

Slow, written and not run, listed for the user: the iron pair released from 90 degrees
reaches the ferromagnet's energy with `turn_sites=True` within a stated number of
iterations.

## The measurement that decides

The plan keeps the piece only if it wins by a factor of three. The runs go to D22, one
core each, as scripts under `notes/spin-orbital/stage6/turn_runs/`.

**What is counted.** For each arm, the first iteration after which
`history[i]['total_energy']` stays within $10^{-8}$ Ry of the reference energy. This does
not depend on the stop rule of the arm, which matters because a plain run can meet
`conv_thr` with its angle still moving. Beside it: the iteration at which the run stopped,
the number of turns, the sum of `history[i]['davidson_iterations']`, the wall time, the
final relative angle, both site moments, and the largest $|\mathbf T_a|$ at the end (for a
plain arm, from one more iteration with `turn_sites=True`).

**Cell A, the canted iron pair of P187.** `tests/data/qe/fe2-canted-nosoc.in`: ultrasoft
iron, LDA, eight k-points, no coupling. The reference is the free ferromagnet,
$-111.1918049294$ Ry with 1.868 $\mu_B$ on each atom (P187), converged again with Anderson
at `conv_thr = 1e-11`. The start is the state held at 90 degrees by `'atomic fsm
direction'` under Elk's mixer (arm A of `notes/sublattice-requests/adaptive.py`, 72
iterations, $-111.1444926752$ Ry), released by `starting_from` into the same system without
the constraint. A continuation from a held state into a free run is not a checked route
(P212 records a refusal by the charge guard on one), so if it is refused the held result's
density and `becsum` are passed as `starting_density` and `starting_becsum`. The script
prints the angle of the start, which must read 90 degrees, before any arm runs. All arms:
`conv_thr = 1e-9`, at most 600 iterations.

- A0: plain, Anderson with the file's `mixing_beta = 0.3`. No count of this run is
  recorded. The file's header says the pair turns parallel, or loses its moment from a
  seed of 1 $\mu_B$.
- A1: plain, `mixing_mode='adaptive'`, `mixing_beta=0.05`.
- A2: `turn_sites=True`, Anderson, the defaults (`'rotate'`, start $10^{-3}$).
- A3: as A2 with `site_turn_history='drop'`.
- A4: as A2 with `site_turn_start=1e-5`.
- A5: `turn_sites=True` with Elk's mixer at 0.05.

A run that ends on the branch with 2.58 and 1.34 $\mu_B$, 7.5 mRy above the ferromagnet
(P187), or without a moment, has not reached the reference and counts as 600.

**Cell B, a two-sublattice spiral away from a symmetric phase.**
`tests/data/qe/o2-chain-spiral-us.in`: two oxygen atoms per cell at positions with no
symmetry between them, ultrasoft, LDA, $\mathbf q = \mathbf b_3/4$, `1 1 4`. Without a U
this chain has one solution (`notes/spin-orbital/stage0/RECORD.md`: the held run without
the U stays on the free state). The reference is the free spiral converged with Anderson
at `conv_thr = 1e-11`, with its relative phase $\phi^*$ in the turning frame. The start is
`turned_start` of the reference with the phase of the second atom moved by 40 degrees. The
script reads the relative phase of the start from its site moments and stops unless it is
40 degrees from $\phi^*$. Arms B0 to B5 as A0 to A5, with `conv_thr = 1e-10`. The final relative phase is compared with
$\phi^*$.

**The decision.** For each cell, $n_{\rm plain}$ is the smaller count of the two plain arms
and $n_{\rm turn}$ the smallest of the four arms with turns. The piece is kept if
$n_{\rm plain}/n_{\rm turn}\ge 3$ on both cells, with the final energies within $10^{-8}$
Ry of the reference. The best arm then sets the defaults. If it does not win, it is
recorded in `PLAN.md` as measured not to win, with the table, as P85 was.

Three outcomes need a sentence each in the record. If the better plain arm of cell B
reaches the reference in fewer than 60 iterations, the cell does not show the slow turn
without a U and cannot show a factor of three. The spiral half of the decision then moves
to cell C below, and until C has run the piece is recorded as kept on cell A alone, with
the spiral open. Whether that is enough to merge it is the user's decision. If the ratio is above three in
iterations and below it in Davidson steps, the cold start of the states is the cost, and
turning the states is the next piece. If an arm with turns ends below the plain run's
energy by more than $10^{-7}$ Ry, the plain run stopped on another stationary state and the
two counts are not of the same task (see the first open point).

**Cell C, after A and B, part of the decision only in the case above.** The same chain with
`O.pbe-kjpaw.UPF`, `HUBBARD {ortho-atomic}`, `U O-2p 4.0`, at $\mathbf q = \mathbf b_3/4$ on
its ordered branch, where Stage 0 measured 0.17 degrees per iteration and no converged free
state in 800 iterations. It needs the PAW and the Hubbard share on a spiral, and the branch
is identified by the two lengths and the occupation eigenvalues.

## Open points

- **A run with turns follows the energy in the angles, and a plain run does not.** On the
  toy pair started 30 degrees apart, plain Anderson converged on the parallel state, which
  is a maximum of the energy in the relative angle, and every run with a dropped or a
  turned history went to the antiparallel state, 0.014 lower in units of the hopping. A
  kept history at `beta = 0.3` ended on the parallel state, as the plain run. So "the final energy against the
  plain run" can differ because the plain run stopped on a saddle. This is the situation of
  Stage 1.0. It is an observation of the toy and is not yet measured in the code.
- The history: `'rotate'` against `'drop'` on the two cells. The toy does not settle it
  for Anderson (the turned history wins seven rows of ten), and the held patch for the global
  turn moved the cobalt both ways.
- `site_turn_start`: $10^{-3}$ is a choice from two recorded residual levels and from the
  toy. Arms A4 and B4 are its measurement. Above the threshold the torque also carries the
  eigensolver's noise of a loose `ethr`, which the toy does not have.
- `site_turn_trust = 0.3` and `site_turn_width = 0.7`: not measured in the code. A wider
  weight is smoother on the grid and leaves a larger mismatch between the grid and `becsum`
  inside a PAW sphere.
- The states are not turned. If the Davidson count per iteration rises after each turn, the
  states take the rotation in real space, four transforms per band.
- `'grad_m'`: the cross product is a search direction. If runs under it converge badly, the
  exact gradient is one vector-Jacobian product of `v_of_rho` per iteration.
- Turning the free rows of `'atomic fsm direction'`, with the held rows masked. This is the
  case of P187's free atom, which trailed by 0.15 degrees. It needs the constraining field
  taken out of $\mathbf B_{\rm in}$ and a field that is not being driven while the stepper
  measures a secant.
- Spin-orbit coupling: refused here, lifted in Stage 7 on a norm-conserving cell first.
- The cone angle of a spiral: after the transport of Stage 6 has fixed the sign of
  $\mathbf q\cdot\boldsymbol\tau_a$ on `h-chain-spiral-offset.in`.
- Symmetry: `nosym` is required. A group whose operations map each turned atom on itself
  could be kept, and this is not looked at.
- The weights are dense, $N_t\times n_{\rm grid}\times 8$ bytes. A layout with the two
  nearest atoms per point would cost what the packed `LocalRegions` costs.
- The stepper's state is not written to a checkpoint. A resumed run starts it afresh.

## What the implementation leaves behind

The five deliverables of a phase, as the plan's rules say: the table of the measurement in
`PLAN.md`; a README row, with the `QE` and `Elk` ticks read in the sources by the
`reference-source` agent (neither is expected to have a per-atom turn); a section of the
guide's noncollinear page with an executed snippet built by `Calculator.from_keywords` and
its limits; the notebook that holds the sublattice angle extended by one cell; and the
timing, which is the wall time column of the measurement. The slow files the change
reaches are listed for the user and not run: `tests/regression/test_anisotropy.py` and
`test_pools_reproduce_one_when_the_moments_are_turned` in `tests/unit/test_parallel.py`
(they call `rotate_history`), and the new slow test of the iron pair.

## Opus review

I read the design against the code at `a501dce5` before writing any of it. I agree with the
residual form of the torque, the partition of unity, the turned history with the fit vectors
recomputed and the Gram matrix dropped, the kept step lengths of Elk's mixer, the joint
stepper with its three changed rules, and the list of guards. Where the code says otherwise,
or where the plan of the measurement could give a ratio for free, I change the following.

- **The torque needs its own block.** The global torque is computed only under
  `record_orientation` (`scf/driver.py:9750-9752`), which is false on a spiral
  (`track_orientation` leaves spirals out, `:9734-9736`) and on PAW without
  `rotate_moments`. The site torque is computed in its own block after `accuracy` is
  final (`:10627`), with `potential` and `v_ns` still those of the input.
- **The stop and the step read the projected gradient.** The global path steps and stops on
  `acting_torque`, the torque with the frozen directions taken out (`:10686-10694`, `:10708`).
  The raw $|\mathbf T_a|$ carries the common rotation and the turn about each moment, which
  without the coupling are the solver's noise and which no step can remove. So the stop
  condition is the largest per-atom norm of the projected gradient, not of $\mathbf T_a$.
- **The partition is sharper than its width says.** The logit difference of two atoms a
  distance $L$ apart grows as $Lx/s^2$ across their bisector, so $w$ goes from 0.12 to 0.88
  over $4s^2/L$: 0.42 bohr on the iron pair ($L = 4.69$ bohr, grid step 0.22 bohr) and 0.50
  bohr on the oxygen chain ($L = 3.9$ bohr). It is a smoothed Voronoi cell, two grid steps
  wide, and not a Gaussian of width 0.7. I keep the default and the test of the projection
  measures what it removes on a density of the code.
- **The plain arms do not stop at `conv_thr`.** A plain run on this cell stopped at
  iteration 128 with $+1.8\times10^{-8}$ Ry against the ferromagnet (P187, `free10.py`).
  Such an arm never stays within $10^{-8}$, counts as 600, and the ratio passes for free. So
  every arm runs to `conv_thr = 1e-13` or 600 iterations, the count is read on the energy
  trace, and the iteration at which `dr2` first fell below the cell's `conv_thr` is a second
  column.
- **The noise floor of $\mathbf T_a$ is measured first.** One iteration with turns from each
  converged reference gives the projected torque at self-consistency. If it is above
  `site_torque_conv_thr = 1e-6` the turn arms would kick forever, as the cobalt helix did for
  the global turn (`:11203-11209`).
- **Cell C has no reference.** Stage 0 found no converged free state in 800 iterations. If C
  runs, its reference is the tightest turn arm, shown stationary by 50 plain iterations
  continued from it and by its projected site torques.
- **The test cells.** `h2-texture-120.in` carries $2\times10^{-4}\,\mu_B$ unconstrained,
  so every atom there is masked and a "no turn taken" test would pass without testing
  anything. The SCF tests use the iron pair, which costs 2.8 s for three iterations here
  after compiling, and the spiral tests `h2-chain-spiral.in` (0.9 s); each asserts that a
  turn was taken where one is expected.
- **The decision rule is the task's**: kept if the better plain arm over the best turn arm
  is at least 3 on the cells that show the slow turn. No notebook is made for a solver
  option, and the README row only if it is kept.
- **The flat fit loses its Gram matrix too.** The turn followed by the projection is not an
  isometry of the flat inner product either, so `isometry=False` drops the cache on both fits.
