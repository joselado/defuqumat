# The per-atom feedback field (`'atomic fsm'`, `'atomic fsm direction'`) x `lspinorb`

Branch `nc/atomic-fsm-soc` from master `e016e739`. Every number on this workstation (Core
Ultra 5 225U), one python at a time under the 4 GB wrapper of the 2026-11-26 session, harness
`notes/incompat/atomic-fsm-soc-harness/harness.py`, logs in that session's scratchpad
(`afsm/*.log`; their RESULT lines and every 50th iteration are committed as
`notes/incompat/atomic-fsm-soc-harness/results-2026-11-27.log`), one sample each. The method is I111's (`notes/incompat/I111.md`), applied per
atom.

## The cell

Two iron atoms in the simple cubic cell of bcc iron, at 0 and (1/2, 1/2, 1/2), `celldm(1) =
5.217` (I111's compressed bcc cell, doubled), `Fe.rel-pbe-spn-rrkjus_psl.0.2.1` (fully
relativistic ultrasoft PBE), `ecutwfc = 25`, `ecutrho = 200`, Marzari-Vanderbilt 0.05, `noncolin`,
`lspinorb`, `nosym`, `noinv`, shifted 2x2x2 mesh (8 k-points), `mixing_mode = 'adaptive'`,
`mixing_beta = 0.05`, gain `lambda = 0.02` (the default), `conv_thr = 1e-10`, the stop tolerances
tightened as I111's `fsm-tight` did: `FSM_TOLERANCE = 1e-5` mu_B and `FSM_ANGLE_TOLERANCE = 1e-3`
degrees (the defaults are 1e-3 mu_B and 0.1 degrees, which on 2 mu_B is 3.5e-3 mu_B). Peak RSS
1.3 GB, about 1 s an iteration.

**The cell of the guide's example, `celldm(1) = 5.42`, does not converge with the coupling,
with or without a constraint** (`free.log`, `free2.log`, `D.log`, `A10-14.log`): the free SOC run
reaches `dr2` 9.5e-9 at iteration 99 and is back at 5.8e-6 at 200 (bursts of the adaptive mixer
in the charge and `becsum`); under `'atomic fsm direction'` the SOC leg reaches 1.6e-7 at
iteration 88 and then bursts up to 2e-3, where the same constraint at `soc_scale = 0` converges
in 121 iterations. So nothing there is about the controller (I111 met the same on its first
cells), and the cell moved to 5.217, where the free SOC run converges in 42 iterations
(`free2.log`, moments 2.0077 mu_B each, orientation torque 2.6e-8 Ry/rad at (30, 20) degrees).

## `'atomic fsm direction'` (`D-a5217.log`)

Targets: atom 0 at (theta, phi) = (30, 20) degrees, atom 1 at (75, 20), so the pair is canted by
45 degrees and the plane of the two targets (the vertical plane at 20 degrees) is not a mirror of
the cubic cell.

- **SOC leg**: converged in 102 iterations (102 s), `dr2` 8.0e-11, angles to the targets 6.6e-6
  and 7.6e-6 degrees, lengths 2.14315 and 2.14313 mu_B. Fields (Ry):
  `B_0 = (-0.0178123881, -0.0064832088, 0.0109439963)`,
  `B_1 = (0.0053234379, 0.0019376333, -0.0211424593)`, `|B| = 0.0218880` and `0.0218883`, the
  component along each target 1e-16 (the scheme orthogonalises), the component normal to the
  plane of the targets -2.8e-8 and 5.7e-8 Ry. Total -507.6950409999 Ry.
- **The identity**: the two fields as a `LOCAL_MAGNETIC_FIELDS` card, no constraint, started from
  the SOC leg (the card reached `System.atomic_b_field` bit for bit, and the run's
  `magnetic_field.atomic` equals it): first `dr2` **1.06e-10**, converged at iteration 2 with
  `dr2` 9.8e-11, total -507.6950409961 Ry, **3.8e-9 Ry** from the feedback run; angles to the
  targets 9.5e-6 and 1.6e-5 degrees. The 3.8e-9 Ry is inside the feedback run's own scatter: its
  last three totals are -507.69503897, -507.69503906 and -507.69504100 Ry at `dr2` 1.2e-10 to
  8e-11, because `becsum` (residual 8.5e-5, outside `dr2`) still moves the printed total by 2e-6
  Ry there. The first-iteration total of the held run is 4e-6 Ry off, as I111 saw.
- **The coupling switched off** (`soc_scale = 0`, same targets): converged in 83 iterations,
  `|B| = 0.0219051` and `0.0219056` Ry, normal component -7.3e-9 and -3.1e-9 Ry, lengths 2.1453
  mu_B. So the coupling changes each field by `|B_soc - B_soc0|` = **1.71e-5** and **1.74e-5 Ry**.
- **The control that reads differently because of the coupling** (`hold0`): the `soc_scale = 0`
  fields held fixed under the coupling, from the SOC leg: first `dr2` **4.1e-9**, 39 times the
  whole field's 1.06e-10 (and 7 times the `soc_scale = 0` identity's 6.0e-10 below), angles 6.2e-4
  and 6.5e-4 degrees off. So a controller that missed the
  coupling's 1.7e-5 Ry per atom would fail the identity.
- **The part normal to the plane is a null here**: dropping it (`holdplane`, 2.8e-8 and 5.7e-8
  Ry) gives first `dr2` 1.0630e-10 against 1.0631e-10, so on this cell the coupling's share is in
  the plane of the targets, and the normal part is below what the identity resolves (about 2e-6
  Ry, from I111's 1.55e-4 Ry giving 5.8e-7).
- **The rows swapped** (`holdswap`): first `dr2` 2.5e-2. This tests the atom labels, not the
  coupling.
- **`soc_scale = 0` identity**: first `dr2` 6.0e-10 (the leg ended at 4.9e-11).

**What this covers, and what it does not.** The direction scheme was measured where the coupling's
torque on the moments is small: the orientation torque of the SOC leg ended at 3.1e-8 Ry/rad, and
the coupling's share of each field is 1.7e-5 Ry of 0.0219 Ry. The two vector legs below failed
where that torque was near 1e-4 Ry/rad (1.2e-4 and 8.4e-5), and the direction scheme was not
measured in that regime. The energy agreement, 3.8e-9 Ry, is short of I111's 2.2e-10 Ry and of
the 1e-10 Ry asked for: at `dr2` 1e-10 the printed total of either run still moves by about 2e-6
Ry from one iteration to the next, because `becsum` (residual 8.5e-5) is outside `dr2`. A rerun
of the D leg and its hold with `becsum_conv_thr` (P187) was not made.


## `'atomic fsm'`

**Targets 1.0 and 1.4 mu_B, both along 30 degrees from z in the xz plane** (`A10-14-a5217.log`;
the free moment of the cell is 2.008 mu_B):

- `soc_scale = 0`: converged in 308 iterations (351 s), with a bounce from 6.8e-7 at iteration 69
  up to 3.3e-4 at 99 on the way. Fields along the targets -0.021316 and -0.013598 Ry, transverse
  4.2e-7 and 1.5e-7 Ry.
- **With the coupling: not converged in 700 iterations** (781 s). `dr2` reached 7.8e-8 at
  iteration 199 and then sat on a plateau of 4e-8 to 6e-8 (almost all in the magnetic half, with
  the `becsum` residual at 2.8e-3 against 7e-5 in the converged `soc_scale = 0` leg and the
  printed total moving by 2e-4 Ry from one iteration to the next), with bursts to 1e-5 every
  130 to 150 iterations, and it ended at 4.4e-3 with bursts to 1e-2. The orientation torque on
  the plateau was 1.2e-4 Ry/rad, against 2.6e-8 Ry/rad for the free state at 2.0 mu_B: at these
  reduced moments the coupling ties the moments to the lattice 5000 times harder. At the cap (not
  a converged state, so only a size) the fields along the targets were -0.01967 and -0.00999 Ry
  and the transverse parts 5.0e-5 and 6.6e-5 Ry.
- Same cell, targets, gain and mixer, so the failure is the coupling's, and there was no fixed
  point to hold. `run_scf` reports it as not converged, so it is not a silent wrong answer, but
  no number says the per-atom vector controller reaches its fixed point under the coupling.
  (The hold after it raised: the unconverged density integrates to 31.99943 electrons, which
  `starting_from` refuses.)
- At `celldm(1) = 5.42` the same targets limit-cycled too (`A10-14.log`, `dr2` between 1e-6 and
  5e-4 with a period of about 110 iterations), but there the free SOC run fails as well.

**Targets 1.5 and 1.8 mu_B, the same direction** (`A15-18.log`, the one more attempt): `dr2`
reached 3.0e-8 at iteration 239 and sat there to 289 while the orientation torque grew steadily
from 1e-7 (iteration 19) to 8.4e-5 Ry/rad (299); then bursts to 2.4e-5 (299) and to 5.2e-4
(409), with the torque swinging back to 1e-5. Stopped by hand at iteration 477 (`dr2` 3e-6), so the
`soc_scale = 0` twin of these targets was not run; the 1.0/1.4 pair is the twin evidence that the
failure is the coupling's.

So `'atomic fsm'` under the coupling **stays refused**. A reading of the two attempts, not
tested: the transverse field the coupling needs (5e-5 to 7e-5 Ry at the cap of the 1.0/1.4 pair) is
built by the integrator from a transverse error of order `FSM_TOLERANCE`, so at the gain 0.02 it
takes hundreds of iterations (the growing torque), and the adaptive mixer's bursts (every 130 to
150 iterations here) undo it before it is done. Not tried: a larger gain (I111's cell-wide scheme converged faster at
0.04), another mixer, or a transverse gain of its own.

## `relax_sublattice_angle` with the coupling

`notes/incompat/atomic-fsm-soc-harness/relax_soc.py 1.0 8` (`relax-soc.log`): the pair at
`celldm(1) = 5.217`, `STARTING_MOMENTS` rows (2, 0, 0) and (0, 2, 0), atom 1 turned about z, step 20
degrees, `conv_thr = 1e-9`, the default 0.1-degree angle test, at most 400 iterations an SCF. It
is now reachable with the coupling, and it stopped with its own error at the first angle: the
constrained SCF at 90 degrees did not converge in 400 iterations (peak RSS 1.28 GB),
so no torque was read.

**The 90-degree start fails without the coupling as well** (`D90.log`, the same pair and rows as a
harness case, the tight angle test, `conv_thr = 1e-9`): at `soc_scale = 0` the constrained SCF
reached `dr2` 7.7e-7 at iteration 119 with both moments at 1.64 mu_B, then ran away (`dr2` 2.7e-2
at 159) and ended unconverged after 400 iterations (513 s) at `dr2` 1.6e-3, with the moments
collapsed to 0.79 and 0.73 mu_B. The SOC leg was then stopped by hand. So the failure at the
relaxation's first angle is the configuration's (a 90-degree pair at this compressed lattice
constant, with the adaptive mixer), not the coupling's, and from that start `relax_sublattice_angle` under the
coupling was not taken past its first angle. The relaxation of P187 ran on
`fe2-canted-nosoc.in` (`celldm(1) = 5.42`, the scalar-relativistic LDA dataset), where with this
fully relativistic dataset the free SOC run does not converge; a cell on which both the free SOC
run and a canted 90-degree pair converge was not found in this session.

**From the converged 45-degree pair of case D it runs** (`relax_soc.py 1.0 3 d45 10`,
`relax-d45.log`; rows of 2 mu_B along the two D directions, atom 1 turned about the normal of
their plane, first step 10 degrees, three SCFs, `conv_thr = 1e-9` and the default 0.1-degree
test): each constrained SCF converged (74, 95 and 90 iterations, 322 s in all), with

| phi (deg) | E (Ry) | dE/dphi (Ry/rad) | site lengths (mu_B) |
|---|---|---|---|
| 0 | -507.6950407666 | +0.046911 | 2.1431, 2.1432 |
| -10 | -507.7019529689 | +0.034520 | 2.1471, 2.0529 |
| -30 | -507.7093032433 | +0.013642 | 2.1515, 1.9123 |

The energy difference of the first two points is -6.9122e-3 Ry, and the mean torque times the step
is -7.1063e-3 Ry, **2.8 per cent apart**; a quadratic through the three torques gives -7.087e-3
for the first interval and -8.25e-3 against the measured -7.35e-3 for the second (12 per cent).
**The same run at `soc_scale = 0`** (`relax-d45-soc0.log`, 234 s) gives torques +0.046993, +0.034571
and +0.013672 (0.2 per cent from the coupled ones), the same lengths to 2e-3 mu_B (1.9141 at the
end), and the same mismatch: -6.9227e-3 against -7.1178e-3 Ry, 2.7 per cent. So the coupling does
not change the relaxation's torque here beyond 0.2 per cent, and the mismatch between the torque
and the energy differences is not the coupling's. It is larger than P187's 0.4 per cent over 2
degrees. One candidate, not tested: the turned atom's length falls from 2.143 to 1.912 mu_B along
the path (the scheme leaves the lengths free, P187). Not followed further: a
smaller step, or the same path with the lengths held by `'atomic'`.

## What changed

- `defuqumat/system/builder.py:_refuse_feedback_spin_orbit`: `'atomic fsm direction'` with
  `fsm_update = 'elk'` is admitted under `lspinorb` (it reaches the mixing loop and
  `relax_sublattice_angle`). Still refused by name, each with a fast test in
  `tests/unit/test_magnetic_fields.py`:
  - `'atomic fsm'` with `'elk'` (`test_the_per_atom_vector_field_still_refuses_spin_orbit_coupling`):
    no fixed point reached under the coupling on two target pairs.
  - The per-atom secant, `fsm_update = 'secant'` with either per-atom scheme
    (`test_the_per_atom_secant_refuses_spin_orbit_coupling`): diagonal in atom and component, and
    not measured under the coupling.
  - The same through `System.with_spin(4, lspinorb=True)`
    (`test_with_spin_cannot_switch_spin_orbit_on_under_a_refused_feedback_field`, which now also
    asserts that `'atomic fsm direction'` passes there).
- `defuqumat/scf/residual.py:_refuse_unmeasured_feedback`: either per-atom scheme with `lspinorb`
  under a residual solver is refused by name (the field rows of I73 were measured on the canted
  pair without the coupling), `tests/unit/test_residual_fields.py::test_a_per_atom_feedback_field_under_spin_orbit_coupling_is_refused`.
  For `'atomic fsm'` the builder refuses first; the residual guard is for a system built another
  way.
- Unchanged and checked: `rotate_moments` refuses any constraint (`_refuse_rotating_moments`), and
  the ultracell refuses both per-atom schemes whatever the coupling.
- Not measured under the coupling, and not given guards of their own (I111 keyed the guard on the
  scheme and the update only): a PAW dataset, DFT+U, and a free (zero) row of
  `'atomic fsm direction'`.

## Tests

- Fast, `-m 'not slow' -rfEs` under the wrapper: see "Fast-test run" below. The new fast ones:
  `test_the_per_atom_direction_field_runs_under_spin_orbit_coupling`,
  `test_the_per_atom_vector_field_still_refuses_spin_orbit_coupling`,
  `test_the_per_atom_secant_refuses_spin_orbit_coupling[2 cases]`, the extended
  `test_with_spin_cannot_switch_spin_orbit_on_under_a_refused_feedback_field`, and
  `test_a_per_atom_feedback_field_under_spin_orbit_coupling_is_refused[2 cases]`; none is among the
  fifteen slowest of the first run of these files (`afsm/fast1.log`, the fifteenth took 0.53 s).
- Slow, written and not run:
  `tests/regression/test_magnetic_constraints.py::test_atomic_fsm_direction_under_spin_orbit_is_a_fixed_field_fixed_point`
  (the D cell: SOC leg, the held fields, the `soc_scale = 0` leg and its fields held under the
  coupling; about 4 minutes on this workstation from the harness timings).

## Elk

Not run. Elk's `mommtfix` with `spinorb` (`bfieldfsm.f90`) is the counterpart, but a comparison of
constraining fields between an all-electron muffin-tin and a pseudopotential sphere would agree
only in size, and the identity above shares no machinery with the controller already.

## Trap check

The library change is two guards; nothing traced or differentiated is touched. "A check whose
null result cannot be told from a pass": the identity of the direction scheme is paired with the
`soc_scale = 0` fields (first `dr2` 4.1e-9 against 1.06e-10) and with the swapped rows (2.5e-2);
the out-of-plane part, below resolution, is reported as the null it is. "A confirming number
counts only if the alternative would have read differently": the `hold0` field differs from the
SOC field by the coupling's 1.7e-5 Ry per atom alone, and it reads 39 times higher.

## Fast-test run

This workstation, under the 4 GB wrapper, `-m 'not slow' -rfEs`, over
`tests/unit/test_magnetic_fields.py`, `test_residual_fields.py`, `test_rotating_moments.py`,
`test_sublattice_relaxation.py`, `test_scf_restart.py`, `test_checkpoint.py`,
`test_sibling_refusals.py`, `test_unreachable_combinations.py` and
`tests/regression/test_holding_a_texture.py`, `test_scf_solvers.py`, `test_ultracell_regimes.py`,
`test_magnetic_constraints.py` (every file that names `atomic fsm`, the files touched, and I111's
two): **257 passed, 69 deselected, no skips, no failures**, in 352 s (`afsm/fast2.log`). The four
warnings are existing tests' (TB09 and PBE on PZ datasets, and the hand-over warning that
`test_residual_fields.py` asserts). The new slow test is collected and deselected.
After the last text fixes (the residual guard's message and the test docstring),
`test_magnetic_fields.py` and `test_residual_fields.py` again: 87 passed in 28 s.
