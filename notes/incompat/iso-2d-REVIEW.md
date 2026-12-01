# `assume_isolated = '2D'`: the second read

Read of branch `iso-2d` (code `fb594a34`, tests `d0a1757b`, merge `9dec6827`, docs up to
`9510b2c4`) on 2026-12-01, against `PW/src/Coul_cut_2D.f90` and every use of `do_cutoff_2D` in
`PW/src/`, `upflib/vloc_mod.f90` and `LR_Modules/`. The code was read first and the record
`notes/incompat/iso-2d.md` and `PLAN.md` P217 after. Scripts and logs are in
`notes/incompat/iso-2d-review/`. Runs: `pw.x` 7.5 and this code on D22 through `slot.sh`
(worktree `/l/ladovj1/w-iso2d2`, `7034c0fc`, whose `defuqumat/` equals the branch head), the fast
tests and the mutants on this workstation through `py1.sh`.

**The answer on the open stress number.** It is not the cutoff. The whole gap of the tilted layer
is in one term, the core-correction stress, and it has the same size without the cutoff. It
appears under PBE only: with `input_dft = 'pz'` on the same datasets, the same cell with the
cutoff meets `pw.x` to 5e-9 Ry/bohr^3 in every component of the stress and to 7e-8 Ry/bohr in
every force. The "2.5e-7, 1.5e-7 without the cutoff" of the record is a run at the default
`conv_thr`, not at 1e-13. The z force gap of the record is the same term on N, and there a central
difference of the energy says that `pw.x`'s force is the one that is off (finding 1).

Nothing found blocks the merge of the code. The record and `PLAN.md` P217 state a wrong cause
for two numbers and must be corrected before the merge (finding 1). The test findings (2 to 5)
are cheap and should go in with it. A merge with today's master (`6f8d08a1`) conflicts in
`PLAN.md` only.

## What was checked and found right

Each line is a statement about the code, with the evidence.

- `cutoff_factor` is `cutoff_fact`: `1 - exp(-|G_par| lz) cos(G_z lz)` with `lz = at(3,3) alat/2`
  (`cutoff_lz_of`), read line by line. At `G = 0` it is 0, and `hartree`, the Ewald sum and the
  local tail drop `G = 0` anyway, as `cutoff_hartree`, `cutoff_ewald` and `cutoff_lr_Vloc` do.
- `hartree(cutoff_lz)` is `cutoff_hartree`: `v(G)/G^2` for `G != 0`, the same prefactor as the 3D
  branch. `scf_accuracy` keeps `1/G^2`, as `rho_ddot` does (no `do_cutoff_2D` in `scf_mod.f90`).
- `_vloc_kernel_2d` is `vloc_of_g(modified_coulomb)` plus `cutoff_lr_Vloc`: the short-range
  integrand `r vloc + Z e2 erf(r)` with no analytic tail re-added, its `G = 0` value the `q -> 0`
  limit `int r (r vloc + Z e2 erf r)` (`tab_vloc(0) = tab_vloc(1)` in `init_tab_vloc`), and the
  tail `-4 pi Z e2 v(G) exp(-G^2/4)/(Omega G^2)` added per species and zero at `G = 0`.
- `_reciprocal_kernel_2d` is `cutoff_ewald`: `v(G)` in the reciprocal sum, no `-Q^2/(4 alpha)`,
  the self term and the real-space sum unchanged, the `gamma_only` factor applied, `alpha` chosen
  before the branch as in `ewald.f90`.
- `_force_ew` with the cutoff is `cutoff_force_ew`. `_force_lc` reads `vloc_species`, which
  carries the cut tail, so it is `force_lc(modified_coulomb) + cutoff_force_lc`. On the tilted
  layer the ionic force term equals `pw.x`'s to 8e-9 Ry/bohr and the local term to 3e-7 (PBE) and
  1e-6 (LDA, where the SCF correction moves by the opposite amount and the final force agrees to
  7e-8), `logs/compare_force_terms.txt`.
- `_hartree_2d`, `_local_2d` (with `_dvloc_short_of_g2`) and the cut branch of `_ewald_kernel`
  are `cutoff_stres_sigmahar`, `_sigmaloc` plus `_evloc`, and `_sigmaewa`: the factor `1 - beta`
  on the in-plane pairs only, `beta = 0` for `|G_par| < eps8`, `sdewald` without its `G = 0`
  term (`cutoff_stres_sigmaewa` sets `sdewald = 0` before its loop). I derived
  `-G_l d/dG_m [v(G) f(G^2)]` at fixed `lz` and get QE's `(1 + G^2/4 - beta)` and `(1 - beta)`,
  with no `beta` on `zz` because `sin(G_z lz) = sin(pi n) = 0`.
- Units, signs and the `lz` convention are confirmed by numbers rather than by reading: the
  autodiff stress terms (strain at fixed `lz`, through `at_strain`) equal the transcribed ones to
  3e-9 kbar (2e-14 Ry/bohr^3) for Hartree, local and Ewald, in both arms and at both `conv_thr`;
  and every one of the five terms the cutoff touches or feeds (kinetic, local, nonlocal, Hartree,
  Ewald) equals `pw.x`'s printed term to 0.008 kbar (5e-8 Ry/bohr^3), `logs/compare_terms.txt`.
- The `xz` question of the plan (QE's `sigma31` has no `beta`, the exact derivative has half of
  one after symmetrising) does not show: `xz` equals `pw.x` to 2.5e-9 Ry/bohr^3. This agrees with
  the record's bound `exp(-|b1| lz)` = 4e-10.
- `lz` is a Python float fixed in `Calculation.__init__`, carried by `at_positions` (which reuses
  `ewald_sum` and `vloc_species`) and by `at_strain` (which rebuilds `vloc_species` with
  `self.cutoff_lz` and keeps `ewald_sum.cutoff_lz` through `eqx.tree_at`). `at_cell` refuses
  before it builds the uncut `build_ewald` of line 4416.
- The autodiff force has no `force_corr`, by design and not because of the cutoff: it is the
  derivative of `energy_at` at frozen states, which is stationary only at self-consistency, and
  `force_corr` (`V_out - V_in` against the moving atomic charge) is not a term of that energy. Here
  it is 1e-6 Ry/bohr at `conv_thr` 1e-13 (N, z), and the two routes' final forces differ by
  2.6e-7. On the trilayer the record's 3.3e-6 against 1.5e-7 is the same effect at 1e-10.
- No `do_cutoff_2D` site of `PW/src` is missing. The two not ported are `pw_restart_new.f90`
  (the XML flag, not read here) and `LR_Modules/dv_of_drho.f90` (`cutoff_dv_of_drho`, the
  response), which the Sternheimer guard refuses.
- Every place that builds a Coulomb kernel or a local potential either carries `cutoff_lz` or sits
  behind a refusal (grep of `v_of_rho(`, `hartree(`, `species_local_potential(`,
  `local_potential_of_g(`, `local_potential_at_q(`, `build_ewald(`): `tddft/kernels.py` (TDDFT,
  refused in `run_absorption` and at the facade), `response/efield.py` and `response/phononq.py`
  (Sternheimer guard), `realtime/dense.py`, `hierarchy.py`, `selfconsistent.py` (refused in
  `_kset_with_storage`, which `run_realtime`, `run_hhg`, `run_harmonic_orders`,
  `run_third_harmonic` and `run_nonlinear_spectrum` all reach), `driver.py:4416` (`at_cell`,
  refused). `tddft/spinkernel.py:196` and `scf/potential.py:222` (`scf_accuracy`) do not need it:
  the first takes the difference of two spin channels, where Hartree cancels, and the second is
  `rho_ddot`. `CUTOFF_2D_AWARE` is therefore complete in the sense asked: every facade method
  outside it refuses, and those inside it reach the potential only through `Calculation`.
- The three datasets are what the record says. `B-PBE.upf` and `N-PBE.upf` have the MD5 sums
  `8d3529416d991d290d09c9d3752026a1` and `ff7f9f91e4136e6855b4906c31c1cc72`, equal to QE 7.5's
  `pseudo/` files and to the sums printed in `ph_2d/benchmark.out.git.inp=scf.in.args=1`. The
  Wannier90 3.1.0 `C.pbe-rrkjus.UPF` has MD5 `00fb224312de0c5b6853bd333518df6f`, the sum printed in
  `pw_dipole/benchmark.out.git.inp=2dcutoff.in`; the committed file is a UPF v2 conversion of it
  (`upfconv.x` header, `nqf = 0`, `q_with_l = false`), MD5 `49fcc6e494aaaa361298520de2320b6d`.
- The fast tests pass: 24 passed, 3 deselected, 25 s (`tests/unit/test_cutoff_2d.py`).

- A run without `assume_isolated` is bit-identical to master `7c69ec00` (the master the branch
  merged). Master is now `6f8d08a1` (P218); its later commits touch `calculator.py` and
  `scf/driver.py` too, `git merge-tree` merges both without a conflict (only `PLAN.md` conflicts),
  and its new `scf/site_turn.py` builds no potential of its own. Both arms
  on CPU 2 of this workstation, `bitwise.py` with `PYTHONPATH` on a scratch worktree of `7c69ec00`
  and on the branch: the tilted hBN layer without the cutoff (PBE, NLCC, vacuum) and silicon,
  density, energy terms, autodiff and analytic forces and stress, every array equal bit for bit
  (`logs/bitwise_compare.txt`). That is what the code says too: every new branch is behind
  `cutoff_lz is not None`, and the new static argument of `_potential_of_rho` is `None`.
- Every guard fires, including the ones no test reaches on its own (`guards.py`, no SCF,
  `logs/guards.log`): `run_absorption`, `run_ultracell`, `run_spin_susceptibility` and
  `run_magnon_dispersion` called directly on the layer's `System`, `dipfield` alone, `a3` along
  `-z`, and `get_phonons(method='finite')` at the facade. `tests/unit/test_pwin.py` and the
  `pw_dipole` cases of `test_input_sweep.py` pass (87 and 2 tests).

## Findings, ranked

**1. The record gives the wrong cause for the stress gap and for the z force gap of the tilted
layer.** The record says the cutoff adds 3e-7 to 8e-7 Ry/bohr^3 to the stress gap, because the 3D
control misses `pw.x` by only 2.5e-7 (xx) and 1.5e-7 (zz). Measured here at `conv_thr` 1e-11 and
1e-13, both arms (`logs/compare_terms.txt`):

| arm | xx gap | zz gap | core-correction term, xx and zz | the five other terms |
|---|---|---|---|---|
| cut | -4.6e-7 | -9.5e-7 | -0.079, -0.155 kbar | at most 0.008 kbar |
| 3D | -4.6e-7 | -9.5e-7 | -0.082, -0.158 kbar | at most 0.004 kbar |

The gap is the same with and without the cutoff, and it is all in the `corecor` term. The
record's 3D numbers (-9.1794e-4, -1.29976e-3) are reproduced exactly by
`rebuilt_calculator.py`: `Calculator(first.system, pseudo_dir=...)`, the way `fd_tilt.py` builds
its runs, drops the `&electrons` `conv_thr` of the input (`defaults conv_thr None`), and the SCF
then stops at the default. The same script with `Calculator.from_text` gives -9.18654e-4,
-1.30056e-3, which is the 3D row above. So every number of `fd_tilt.py` (both arms of the
"Finite differences" section, the forces and the stresses) was taken at the default `conv_thr`,
not at the 1e-13 the script writes into the text.

The z force gap has the same origin. The raw force terms against `pw.x`
(`logs/compare_force_terms.txt`): the core-correction force on N along z is 9.6e-5 Ry/bohr off
(8.8e-5 in 3D), every other term of either atom at most 2.2e-6. After `sumfor` the 9.6e-5 is
shared by the two atoms, which is the 4.9e-5 of the record. It is not "a 30 Ry cell with a large
net force": the net force differs between the codes because one term on one atom differs.

The A/B that could have read otherwise is `input_dft = 'pz'` on the same datasets, same cell,
with the cutoff, `conv_thr` 1e-13 in both codes (`inputs/rv-lda.in`, `logs/compare_variants.txt`):
core force 6e-9, `corecor` 0.002 kbar, final forces 7e-8, stress xx, zz, xz 5e-9, 3e-9, 4e-9
Ry/bohr^3. Moving N onto a z grid point under PBE (`rv-ngrid`) shrinks the N z core force gap to
4.0e-5 and leaves the `corecor` stress gap at 0.078 and 0.116 kbar; under LDA it is again 1e-8.
What is measured is this: PBE only, in the `corecor` stress and in N's core-correction force, the
same with and without the cutoff, in master's 3D code as well. That it comes from the model core
charge of `N-PBE.upf` (ONCVPSP `icmod 3`, `fcfact 4`; `pw.x` reports a negative core charge of
-1.1e-4 on the grid) is a hypothesis.

**Which code is off, for the force.** The two codes' energies agree to 3e-9 Ry at both N heights,
so the central difference of `pw.x`'s energy (`etot` of the XML, conv_thr 1e-13) in N's z
coordinate is the derivative both forces should equal (`fd_n_pwx.py`, `logs/fd_n.txt`):
0.12132171, 0.12132293, 0.12132598, 0.12134271 Ry/bohr at h = 0.0025, 0.005, 0.01, 0.02 bohr, and
our own energies give the same to 3e-8 at 0.01 and 0.02 (`logs/fd_n_ours.log`; the eight `pw.x` energies in `logs/fd_n_pwx_etot.txt`). The difference
tests the total raw N z force (every term, before `sumfor`): 0.12131316 here and 0.12141016 in
`pw.x`. Ours is 8.5e-6 below the h = 0.0025 difference, `pw.x`'s 8.9e-5 above it. The term table
above puts the 9.6e-5 between the codes in the core-correction term, so, to 9 parts in 10, it is
`pw.x`'s PBE core-correction force on N that is not the derivative of `pw.x`'s own energy on this
cell. The 8.5e-6 left on our side is not explained; it is a candidate `OPEN.md` item beside the `pw.x` one (measured with the cutoff only). For the stress no such check was made:
a strain moves the G sphere, so a finite difference carries the Pulay stress of 30 Ry (6e-4 to
1e-3 here, the record), much larger than the 1e-6 in question.

*Correction.* In `notes/incompat/iso-2d.md` and in `PLAN.md` P217: replace the 3D control row
(-9.1794e-4, -1.29976e-3) by -9.18654e-4, -1.30056e-3; replace "Not resolved" by the cause above;
rewrite trap (1) as "the N core-correction force under PBE, 9.6e-5, the same in 3D, gone under
LDA"; mark the `fd_tilt.py` numbers as taken at the default `conv_thr` (or rerun them with the
`conv_thr` passed to `Calculator(...)`). Open a new `OPEN.md` item for the GGA core-correction gap
on `N-PBE.upf` (below, "Not verified").

**2. The fast tests do not reach the transcribed routes or any nonzero force with the cutoff.**
The flat hBN of the fast test has zero force by symmetry, and the analytic stress terms are not
called. Mutants A1 to A4 and A13 survive (next section). The slow
`test_tilted_layer_analytic_terms_agree_with_autodiff` would kill them by construction (not run),
but it is not in the gate. *Correction.* One fast test with no SCF and no new
data: the dipole layer of the existing identity test, with `jax.grad` of
`EwaldSum.energy` in the positions against `_force_ew`, and the strain derivative of the same
energy (at fixed `lz`, through `at_strain` or by straining the cell by hand) against the cut
branch of `_ewald_kernel`. That kills A1 and A4. For A2 and A3, a tilted layer at 15 to 20 Ry and
2x2x1 (a few seconds here) comparing `analytic_terms` with `autodiff_stress_terms` for Hartree and
local; the identity holds at any density, so `conv_thr` can be loose.

**3. The slow tilted test checks the components that are clean under PBE only.** It asserts the
x and y forces at 2e-6 and the `xz` stress at 2e-7, and leaves out the z forces and the diagonal
stress because of finding 1. The `xz` bound is 80 times the measured 2.5e-9.
`test_tilted_layer_analytic_terms_agree_with_autodiff` bounds a measured 2e-14 Ry/bohr^3 at 1e-8.
*Correction.* Take the reference under LDA (`inputs/rv-lda.in`, `pw.x` output
`logs/pw-rv-lda.out`, conv_thr 1e-13, 2 s on D22) and assert every component: forces at 2e-7
with `method='analytic'` (measured 7.0e-8) or at 5e-7 on the default autodiff route (measured
1.9e-7, which has no `force_corr`; `lda_autodiff.py`, `logs/lda_autodiff.log`), stress at 2e-8; bound the analytic-autodiff identity at 1e-11. The PBE file can stay as the
documented case of finding 1.

**4. The guards in the workflow modules are shadowed by the facade guard in the tests.**
`test_the_facade_refuses_what_is_not_measured` calls `Calculator.get_absorption` and
`get_ultracell`, where the facade guard fires before `run_absorption` or `run_ultracell` is
reached, so removing either module guard survives (A9, A12). *Correction.* Call
`run_absorption`, `run_ultracell`, `run_spin_susceptibility` and `run_magnon_dispersion` directly
on the layer's `System`, as `test_the_real_time_route_refuses_on_its_own` already does for the
real-time route.

**5. Nothing runs the cutoff with `gamma_only`.** Dropping the factor 2 of the half sphere from
the cut Ewald sum survives every test (A8), and no `K_POINTS gamma` run with the cutoff was
compared with `pw.x`. *Correction.* Either a fast test of `_reciprocal_kernel_2d` with and without
`gamma_only` on the dipole layer (the half-sphere sum doubled must equal the full sum), or a refusal
of `gamma_only` with the cutoff until it is measured.

**6. `System.cutoff_2d_lz` has no upper bound.** A value above `c/2` makes the truncation reach
the images, and nothing refuses it. It exists for a held-`lz` finite difference, where a
compressed cell has `lz` slightly above `c'/2`. *Correction.* Refuse `lz > 0.51 c` (or a bound
the finite difference needs), with the reason.

**7. `Calculator(system)` drops the input's `&electrons` options.** Not this branch's code, and
by design (`from_file`/`from_text` adopt them as defaults), but it is what made finding 1, and
the script read like it ran at 1e-13. *Correction.* A line in the trap list, or a warning when a
`Calculator` is built from a `System` whose source had a `conv_thr`.

## Mutants

`mutants.py` applies one exact replacement in a scratch worktree of the branch, runs the fast tests
of `tests/unit/test_cutoff_2d.py` there (`PYTHONPATH` and working directory on the scratch tree),
and restores the file. A5 is the positive control that shows the mutant is what imports.
`logs/mutants.log`.

| mutant | fast tests |
|---|---|
| A1 analytic Ewald stress keeps the `G = 0` term of `sdewald` | survives |
| A2 analytic Hartree stress without `v(G)` | survives |
| A3 analytic local stress, long-range tail without `v(G)` | survives |
| A4 analytic `force_ew` without `v(G)` | survives |
| A5 `v(G)` without the cosine (control) | killed, dipole-layer identity |
| A6 `lz = c` instead of `c/2` | killed, `ph_2d` benchmark |
| A7 `at_strain` builds an uncut `vloc` | killed, `ph_2d` stress |
| A8 the cut Ewald energy drops the `gamma_only` factor | survives |
| A9 the guard in `run_absorption` removed | survives |
| A10 the facade allowlist switched off | killed |
| A11 the Sternheimer guard switched off | killed |
| A12 the guard in `run_ultracell` removed | survives |
| A13 analytic local stress keeps the 3D tail in `dvloc` | survives |
| A14 `beta` on every pair of the analytic stress | survives |

A1 to A4 and A13 change the transcribed routes only, which no fast test calls (finding 2). The slow
`test_tilted_layer_analytic_terms_agree_with_autodiff` would kill them by construction, since each
changes a term by far more than its 1e-8 bound; I did not run it. A14 is an equivalent mutant at
every admitted `lz`: it changes the `xz` and `zz` terms by `beta`, at most 4e-10 relative here,
and no test, fast or slow, can see it. A8 is killed by no test, fast or slow (finding 5). A9 and
A12 are finding 4.

## Not verified

- Why `pw.x`'s PBE core-correction force on N is 8.9e-5 from the derivative of its own energy,
  and whether its `corecor` stress is off by the same mechanism. The next measurements: the same
  central difference on a bulk cell with `N-PBE.upf` (no vacuum, so no low-density region), and
  the stress by a finite difference at a frozen G sphere (both codes), which removes the Pulay
  term. The 8.5e-6 between our raw N force and the derivative is not explained either.
- `gamma_only` with the cutoff: the factor is applied in `_reciprocal_kernel_2d` and `hartree`
  takes the gamma sphere as the 3D branch does, but no gamma-trick run was compared with `pw.x`.
- Bands, NSCF, DOS and PDOS with the cutoff are in `CUTOFF_2D_AWARE` and take the converged
  potential through `Calculation`; no number was compared.
- The trilayer and the `ph_2d` numbers of the record were not rerun; I read the committed
  `pw.x` output and the record. No slow test was run.
- The guide page, the README row and notebook 69 were not read for physics.
