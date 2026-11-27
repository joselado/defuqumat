# The per-atom feedback field (`'atomic fsm'`, `'atomic fsm direction'`) x `lspinorb`

Branch `nc/atomic-fsm-soc` from master `e016e739`. Every number on this workstation (Core
Ultra 5 225U), one python at a time under the 4 GB wrapper of the 2026-11-26 session, harness
`notes/incompat/atomic-fsm-soc-harness/harness.py`, logs in that session's scratchpad
(`afsm/*.log`), one sample each. The method is I111's (`notes/incompat/I111.md`), applied per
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
  whole field's 1.06e-10, angles 6.2e-4 and 6.5e-4 degrees off. So a controller that missed the
  coupling's 1.7e-5 Ry per atom would fail the identity.
- **The part normal to the plane is a null here**: dropping it (`holdplane`, 2.8e-8 and 5.7e-8
  Ry) gives first `dr2` 1.0630e-10 against 1.0631e-10, so on this cell the coupling's share is in
  the plane of the targets, and the normal part is below what the identity resolves (about 2e-6
  Ry, from I111's 1.55e-4 Ry giving 5.8e-7).
- **The rows swapped** (`holdswap`): first `dr2` 2.5e-2. This tests the atom labels, not the
  coupling.
- **`soc_scale = 0` identity**: first `dr2` 6.0e-10 (the leg ended at 4.9e-11).

(the `'atomic fsm'` section, the relaxation and what changed follow)
