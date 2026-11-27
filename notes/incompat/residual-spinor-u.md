# Residual (Newton-Krylov) solver x spinor DFT+U: the complex `ns` carried as pairs; lifted for a norm-conserving spiral and an ultrasoft non-spiral run, the rest refused by name (2026-11-27)

**The defect** (`notes/incompat/I72.md`, "Under a Hubbard U"). A spinor `ns` is complex, `(4, nslot,
ldmx, ldmx)`, all four spin blocks stored (`new_ns_nc`'s layout, the two off-diagonal blocks each other's
conjugate transpose). The mixing loop packs it with `driver._pack_ns`, a view of the complex array as its
own real type, so each entry's real part is followed by its imaginary part, and Anderson acts on both.
`ScfResidual.pack` cast it with `dtype=float` and `ScfResidual.flatten` took `jnp.real(ns)`, so the
residual's state kept the real part only and its `F` was not the loop's map. Both former guards in
`make_residual` (a spiral with a U, and any noncollinear run with a U) existed for this.

**The fix** (`defuqumat/scf/residual.py`). `ScfResidual.ns_complex`, set in `make_residual` from the
dtype of `starting_ns()`, puts `2 prod(ns_shape)` numbers in the state: `pack` calls `driver._pack_ns`
itself (a real `ns` handed to a spinor state is promoted to complex first), `flatten` stacks
`(real, imag)` on a last axis, which is the same order, and `unpack` rebuilds the complex number with
`jax.lax.complex` in the precision of `x`. Same degrees of freedom as the loop: all four blocks, so the
off-diagonal content counts twice in the Euclidean norm GMRES uses, exactly as it does in the loop's
packed vector. The Kerker preconditioner passes the tail of the state through at `beta = 1`, so the `ns`
block is not preconditioned in either form. A collinear `ns` is real and keeps its old packing.

**The fixed point, and why it is not at the loop's last accuracy.** Harness
`notes/incompat/residual-spinor-u-harness/harness.py` on this workstation (CPU, the session's py1.sh
wrapper, worktree at the branch tip, one sample each, logs beside it). The mixing loop to `conv_thr = 1e-9`
(`mixing_beta = 0.3`, the default Anderson), then `accuracy_of(F(x*) - x*)` of the residual at the loop's
returned state, with `make_residual(calculation, nbnd, 1e-13)` and a cold start (`psi0 = None`). The ns
part is `ns_ddot`, the density part `scf_accuracy_split` (charge, magnetic).

`nii-chain-spiral.in` with `HUBBARD {atomic}` U Ni-3d 4.0 (norm-conserving fully-relativistic datasets at
`soc_scale = 0`, spiral `q = b3/4`, 34 Ry, 1x1x8, grid (50, 45, 18), nbnd 34, log
`mixfix-spiral.log`): the loop takes 29 iterations to 8.90e-10, E = -351.9855993558 Ry, 124 s with the
first call. `ns` is complex128 (4, 1, 5, 5), max abs(Re) 0.941, max abs(Im) 4.48e-2.

| packing | total | density (charge, magnetic) | ns |
|---|---|---|---|
| complex pairs (this branch) | 2.5139e-8 | 2.3105e-8 (2.2550e-8, 5.547e-10) | 2.034e-9 |
| real part only (the code before, the control) | 2.4928e-4 | 2.3368e-4 (6.405e-5, 1.696e-4) | 1.560e-5 |
| the loop's own iteration from `x*` (`loopone-spiral.log`) | 2.5138e-8 | (2.2550e-8, 5.547e-10) | in the total |

The control reproduces I72's 2.34e-4 (ns part 1.56e-5), and the complex packing reproduces I72's
hand-built check (2.3e-8, ns part 2.0e-9). **The 2.5e-8 is not a defect of the map, and it is not "the
loop's own level" either.** `run_scf` returns, at convergence, the *output* of its last iteration
(`rho = rho_out`, `ns_state = ns_out`, `driver.py` after `if converged:`), so `x* = F(x_in)` and
`F(x*) - x*` is the loop's *next* residual, about `dF` times the last one. The charge part carries the
amplification (2.26e-8 against a last total of 8.9e-10; why the charge, not analysed). The identity that tests the map is therefore not a bound but an equality: one
iteration of the mixing loop itself from `x*` (`starting_density`, `starting_ns` the saved state,
`diago_thr_init = 1e-13`, `diago_full_acc = True`, `max_iterations = 1`) computes the same number with the
loop's own code, from the complex `ns` as the loop holds it. It reads **2.5138374e-8** against the
residual's **2.5138776e-8**, 1.6e-5 relative, with the charge and magnetic halves equal to five digits; the
old packing is 1e4 away. Without a U, on the three other chains of I72 (`fixpoint-N.log`), the same
quantity was below the loop's last accuracy; the nickel chain without a U was not run, so whether the
amplification belongs to the U or to this cell is not settled here.

(**Explained on 2026-11-27, `PLAN.md` P200, `OPEN.md` Part XXXIII item 4.** The loop's iteration from
`x*` reported `total_energy` -351.9825217870 Ry, 3.1e-3 Ry above the converged total, and on the iron
pair below -110.7828222569 Ry, 7.1e-5 Ry below it. This paragraph used to say that the input-potential
convention of an unconverged iteration's Hartree and XC terms could not account for millirydbergs at a
residual of 2.5e-8. It does: the old total held `eband + deband` at the output and the Hartree and XC
energies at the input, which is first order in the residual, its Hartree part bounded by `2 sqrt(dr2 E_H)`,
4.7e-3 Ry here with `E_H` = 224.5 Ry. Neither `starting_density`, `diago_thr_init` nor the U is involved. On a
second saved state of the same cell the difference was 1.697e-3 Ry, of which Hartree 1.800e-3, XC
-1.03e-4 and Hubbard -3e-7; with the first-order term the loop adds since P200 the same iteration reads
8.1e-10 Ry from the saved state's energy. The numbers of this record that were read from such an
iteration are residuals and not totals, so none of them moves.)

**The non-spiral noncollinear cell: the iron pair of `fe2-canted-nosoc.in` with U Fe-3d 4.0 eV.** It is
*not* canted here: the file has one species, so `angle2(1) = 45` (changed from 0) turns both starting
moments to (1, 1, 0)/sqrt(2), and the state is a ferromagnet along that axis with no spin-orbit coupling
and `nosym`. The 45 degrees are there so that `m_y` is not zero: with the moment along x alone the
off-diagonal spin blocks of `ns` are real and the control would be a null. Ultrasoft
(`Fe.pz-nd-rrkjus.UPF`), 25/200 Ry, 2x2x2 shifted (8 k-points), grid (25, 25, 25), the default nbnd.
The loop: 19 iterations to 9.545e-10, E = -110.7827511837 Ry, 16 s. `ns` complex128 (4, 2, 5, 5), max
abs(Re) 0.756, **max abs(Im) 0.208**; site moments (2.150, 2.150, 0) on both atoms. Logs
`mixfix-canted.log`, `loopone-canted.log` (two runs of the loop gave the same state to the printed digits).

| packing | total | density (charge, magnetic) | ns |
|---|---|---|---|
| complex pairs (this branch) | 9.4187e-9 | 8.5716e-9 (8.3093e-9, 2.623e-10) | 8.471e-10 |
| real part only (the control) | 2.7918e-2 | 2.5509e-2 (1.681e-4, 2.5341e-2) | 2.409e-3 |
| the loop's own iteration from `x*` | 9.4183e-9 | (8.3089e-9, 2.6231e-10) | in the total |

The residual and the loop agree to 3.8e-5 relative (9.418679e-9 against 9.418323e-9); the old packing is
3e6 times larger, here mostly in the magnetization, which is what one expects when the imaginary part
it drops is the `m_y` half of the off-diagonal blocks (not analysed further).

**What still refuses, each by name and each with a fast test.** `make_residual` calls
`_refuse_unmeasured_spinor_hubbard` for every noncollinear run with a U, in this order:

- a magnetic field or a constraint beside the U (the noncollinear penalties `atomic`, `atomic direction`
  and `total` pass `make_residual` without a U since I73, and were refused with one only by the old packing
  guard; a feedback scheme with a U is refused earlier, in `_refuse_unmeasured_feedback`):
  `test_residual_fields.py::test_a_noncollinear_hubbard_u_runs_without_a_field_and_is_refused_with_one`;
- a PAW dataset (no measured cell is PAW): `test_residual_spinor_u.py::test_an_unmeasured_spinor_hubbard_regime_is_refused[paw]`,
  on `o-chain-spiral-paw.in` with U O-2p;
- spin-orbit coupling switched on, `lspinorb` with `soc_scale != 0` (the measured cells have no coupling
  or a fully-relativistic dataset at `soc_scale = 0`): `[spin-orbit]`, on `bn-ldau-noncol.in`;
- a spiral on an ultrasoft dataset (the measured spiral is norm-conserving; the ultrasoft spiral with a U
  builds `wfcU = O^{-1/2} S phi` on two spheres, P184, which no cell here measured):
  `test_residual_spiral.py::test_a_spiral_with_a_hubbard_u_on_an_ultrasoft_dataset_is_refused`;
- a norm-conserving run without a spiral: `[norm-conserving]`. The cell tried for it, the nickel chain
  of the spiral with `spiral_q` removed and `angle2(1) = 45` (so that `ns` has an imaginary part; harness
  cell `chain`, `mixfix-chain.log`), did not converge in the mixing loop: 2.144e-4 after 200 iterations
  (857 s), max abs(Im ns) 0.180, so there was no fixed point to test the map at (one loop iteration
  from its last state, `loopone-chain.log`, read 1.553e-4, which says only that the state is not
  converged). The step was stopped by the harness's 900 s limit before the residual's `F` was
  evaluated. Not pursued further: whether the loop is in a limit cycle or only
  slow was not looked at, and a different norm-conserving cell whose loop converges is the next step.

Two more paths the old blanket guard covered and that were not measured are refused where they are
chosen: `jvp = 'autodiff'` with a complex `ns` (`solvers.newton_krylov`; the forward derivative through
`lax.complex` backs no number here, every number above is the central difference),
`test_the_autodiff_jacobian_is_refused_with_a_spinor_u`; and k-point pools (`PooledScfResidual.of`; the
pooled evaluation flattens with the same pairs but was not run), `test_k_point_pools_are_refused_with_a_spinor_u`.
`jvp = 'sternheimer'` refuses any U as before (`_refuse_sternheimer`),
`test_the_sternheimer_jacobian_still_refuses_a_spinor_u`. Left as they were, and not touched by this
change: every field and constraint refusal of the residual solver (`reducebf < 1`, the secant controller,
`total direction`, `atomic texture`, a local-field card, a uniform noncollinear field, a collinear
penalty, a feedback scheme with a U), the spiral under a field and the spiral under a meta-GGA.
`starting_ns_eigenvalue` with a residual solver is refused at input as before.

So what runs is exactly what was measured: a norm-conserving spiral with a U (no coupling, or a
fully-relativistic dataset at `soc_scale = 0`), and an ultrasoft noncollinear run with a U and no spiral
(no coupling), each without a field, in one process, with the central-difference Jacobian.

**Newton against the mixing loop.** `run_scf(..., scf_solver = 'newton-krylov', scf_solver_options =
{'forcing': 0.5, 'warmup': 6})` from the same atomic start, `conv_thr = 1e-9`, `mixing_beta = 0.3` (I72's
settings), against the saved mixing state (harness mode `newton`, one sample, first calls included in the
times, so not a timing claim).

The iron pair (`newton-canted.log`): Newton converged on its own, `solver.accuracy` 2.15e-10, in 4 outer
steps, 37 evaluations of `F` (six of them the warm-up) and 13 JVPs, and the mixing loop then took **1**
iteration after the hand-off; 42 s against the loop's 16 s and 19 iterations. Against the mixing state: dE
= **4.7e-10 Ry**; dr2 of the density difference 1.86e-9 (charge 1.32e-9, magnetic 5.4e-10); max abs(d ns)
5.3e-5, `ns_ddot(d ns)` 3.9e-9; d int abs(m) = -2.6e-6, total moment apart by 4.4e-6 in x and y, the site
moments by at most 9.0e-6 mu_B. Both states are converged only to `conv_thr = 1e-9` in dr2, so the density
and `ns` differences are the two stopping errors, not a different state; the energy is inside the 1e-8 Ry
asked.

The nickel spiral (`newton-spiral.log`, 959 s on this workstation, which is why it is not rerun here):
Newton converged on its own, `solver.accuracy` 4.32e-11, in 10 outer steps, 145 evaluations of `F` and
64 JVPs, and the mixing loop then took **1** iteration after the hand-off. **But it is not the loop's
state**: E = -351.99294 Ry, dE = **-7.343e-3 Ry** below the loop's, dr2 of the density difference
3.2e-2 (charge 2.04e-2, magnetic 1.17e-2), max abs(d ns) 0.20, `ns_ddot(d ns)` 4.7e-2, int abs(m) 0.969
against 1.074 (d = -0.105), the Ni site moment 0.793 against 0.903 mu_B, still along x. Since the loop's
first iteration from Newton's state was already below `conv_thr`, that state satisfies the loop's own map
too: it is a self-consistent solution of the loop, 7.3 mRy lower, with another occupation matrix.

**This corrects the premise of the brief, and I72's reading.** I72's verifier ran Newton on this cell with
the *old* packing and recorded "dE = -7.3e-3 Ry, dr2 3.2e-2 and d int abs(m) = -0.11 from the mixer, the
fixed point of a different map". The same three numbers come back here with the complex packing, so they
were never a symptom of the packing: what `run_scf` returned in that run was the end of the mixing loop
after the hand-off, which iterates with the loop's own map whatever Newton solved. The packing defect is
measured by the fixed-point identity above (2.5e-4 against 2.5e-8), not by where Newton lands from the
atomic start. `I72.md` is left as it is; this record is where the correction lives.

**Is the loop's state a root too, or did the loop stop at a dip of its residual?** Its output carries
2.5e-8, 28 times `conv_thr`, so it was checked twice from the saved state, the reading fixed before the
runs (both near the loop's energy: two solutions; either drifting to -351.9929: the loop stopped at a
non-root). (1) The mixing loop continued from it at `conv_thr = 1e-11` (`mixtight-spiral.log`): 22
iterations to 6.2e-12, E = -351.9855993192 Ry, 3.7e-8 from the saved state, d int abs(m) -5.9e-5. (2) Newton
from it with no warm-up (`newtonnear-spiral.log`): converged on its own in 2 outer steps (25 evaluations
of `F`, 11 JVPs, 130 s), `solver.accuracy` 7.4e-11, one loop iteration after the hand-off, E =
-351.9855993258 Ry, so **6.6e-9 Ry from the loop continued to 1e-11** and 3.0e-8 from the 1e-9 loop;
`ns_ddot(d ns)` 1.5e-9, max abs(d ns) 4.0e-5, d int abs(m) -5.0e-5 against the saved state. On D22, from
D22's own loop state (`d22/newtonnear-spiral.log`): 1 outer step, 10 evaluations of `F`, 4 JVPs, 28 s,
`solver.accuracy` 7.4e-10, one loop iteration after the hand-off, dE 2.2e-8 Ry against that state and
2.4e-8 against D22's loop continued to 1e-11, `ns_ddot(d ns)` 8.8e-10, d int abs(m) 3.1e-5. So the cell has
**two self-consistent solutions** with U = 4 eV: the loop's from the atomic start (E -351.98560 Ry, Ni
moment 0.903 mu_B) and one 7.3 mRy lower (E -351.99294 Ry, 0.793 mu_B, `ns` apart by 0.20), which Newton
from the atomic start with six Kerker warm-up steps finds. Newton started at the loop's solution stays
there, and the loop accepts Newton's in one iteration. Which one the solver finds is a property of the
start and of the warm-up, as on bcc iron (`_solve_residual_body`'s docstring), and not of the packing.

**The second solution, on a second machine and to 1e-11** (D22, CPU, 12 GB scope, cores 0-11, the branch at
460153c3, logs in `residual-spinor-u-harness/d22/`, the reading fixed before the logs were opened: Newton
near -351.9929 and the loop holding it to 1e-11 means a root). The loop from the atoms took 65 iterations
there (29 here) to the same state, E = -351.9855993686 Ry, and the residual's `F` at its output read
1.09e-8 against the control's 2.51e-4. Newton from the atoms converged on its own (`solver.accuracy`
1.12e-10, 9 outer steps, but **960** evaluations of `F` and 472 JVPs, 2496 s, against 145 and 64 here) to
the same second solution: dE = -7.343e-3 Ry, d int abs(m) = -0.1049, max abs(d ns) 0.2015, one loop
iteration after the hand-off. The mixing loop continued from that state to `conv_thr = 1e-11`
(`mixtightnewton-spiral.log`): 23 iterations to 7.4e-12, **E = -351.9929420931 Ry**, 6.5e-9 Ry from
Newton's state, max abs(d ns) 9.3e-7, d int abs(m) 5.4e-6. So the second solution is a root of the loop's
map to 1e-11, as the loop's own is (-351.9855993192 Ry at 6.2e-12 here, -351.9855993223 Ry at 3.9e-12 on
D22, `mixtight-spiral.log` there), 7.343e-3 Ry apart, and Newton from the atoms finds it on both machines.

**The iron pair, second sample on D22** (the branch at f3d5c572, `d22/*-canted.log`). The loop took 31
iterations (19 here) to 9.24e-10, E = -110.7827511862 Ry. The residual's `F` at its output read 5.8054e-9
against the loop's own iteration 5.8066e-9, **1.1e-12 apart, 2.0e-4 relative** (3.6e-13 and 3.8e-5 here),
and the control 2.79e-2. Newton from the atoms: converged on its own (2.15e-10, 4 outer steps, 37
evaluations of `F`, 13 JVPs, 14 s), one loop iteration after the hand-off, dE = **3.0e-9 Ry**, dr2 apart
9.5e-9, `ns_ddot(d ns)` 1.28e-8 (the slow test allows 1e-7), d int abs(m) 6.2e-6; the total moment differs
by (7.8e-5, -8.0e-5, -2.8e-4), a turn of about 5e-5 rad of a 6.2 mu_B ferromagnet with no coupling and
`nosym`, whose direction is a zero mode of both maps and is held only by the stopping threshold.

**Traps, read against the diff.** "A check whose null result cannot be told from a pass": the iron pair
with its moment along x, as committed, has a real `ns` (no `m_y`, no coupling), so the old packing would
have passed on it; the moment was turned to (1, 1, 0) and max abs(Im ns) is 0.21 there, and the control
is measured on both cells. "A method that could not have returned a surprise proves nothing": `run_scf`
hands the Newton state to the mixing loop, so the final states agree whatever map Newton solved (I72); what
is asserted is `solver.converged` and one loop iteration after the hand-off, and the map itself is tested
at a fixed point by the loop's own iteration. "The forecast sentence under a verified table": the brief
expected `accuracy_of(F(x*) - x*)` "at the loop's own level, about 1e-9"; it is not (2.5e-8 on the
spiral), for the reason given above, and the bound in the slow test is the equality with the loop, not a
level. "Inherit a refusal only after checking which machine it belongs to", in reverse: the old blanket
guard also covered the noncollinear penalties with a U, k-point pools and `jvp = 'autodiff'`, which the
packing fix does not reach, so each keeps a refusal of its own. No differentiated path gains an
`np.asarray` (`pack` is host-side as before; `unpack` and `flatten`, which `F` calls, are `jnp`); no dtype
is hardcoded (`np.result_type(ns.dtype, np.complex64)` is a promotion floor that keeps float32 at
complex64, and `lax.complex` takes the precision of `x`); no k loop is touched.

**Tests.** `tests/unit/test_residual_spinor_u.py`, fast: the packing round trip (a complex spinor-shaped
`ns` with `tau` after it: `pack`, `unpack` and `flatten` agree bit for bit, the packed block is
`driver._pack_ns`'s vector, a real `ns` is promoted, and the control, `ns_complex = False`, gives back the
real part with a `ComplexWarning`); `make_residual` sets the pairs from `starting_ns` on the nickel spiral
(size `4 grid + 2 x 100`) and keeps a collinear `ns` real (`fe-fsm.in` with U); and one test per refusal
listed above. Slow, written and not run (the session's rule):
`test_the_residual_is_the_mixing_loop_s_map_with_a_spinor_u[nickel-spiral|iron-pair]` (the equality with
the loop's own iteration to `abs = 1e-10`, measured 4.0e-13, 3.6e-13 and 1.1e-12 on D22, which reads as an absolute floor rather than a fraction of the value, and the control above `1e3` times
it, measured 1e4 and 3e6) and
`test_newton_krylov_finds_the_mixer_s_state_with_a_spinor_u[nickel-spiral-from-the-loop|iron-pair-from-atoms]`
(Newton converged, one loop iteration after the hand-off, the energy at `TOTAL_ENERGY_RY`, `ns_ddot(d ns)`
below 100 `conv_thr` as I72 bounds its dr2, the moment within 1e-3; measured above). The fast tests
changed in `test_residual_fields.py` (the noncollinear U without a field builds a residual, with the
`atomic` penalty it refuses) and `test_residual_spiral.py` (the ultrasoft spiral with a U refuses). The
fast runs and their counts are at the end of this record.

**Not verified here.** Whether `pw.x` finds either solution of the spiral, and which is the lower one
there; why Newton from the atoms took 960 evaluations of `F` on D22 and 145 here; a norm-conserving non-spiral cell,
an ultrasoft spiral, PAW, spin-orbit coupling switched on, pools and `jvp = 'autodiff'` with a spinor U
(all refused). The loop's 3.1e-3 Ry total of an unconverged iteration from a converged spiral state was
in this list and is explained since (above, `PLAN.md` P200). Timings are single samples with the first call included, on a workstation shared with other
agents' runs, so no timing claim is made.

**Fast runs** (`-m 'not slow' -rfEs`, under py1.sh, one file per process, at the branch rebased on
`nc-compat` at bec6cc00, logs `residual-spinor-u-harness/tests-NN.log`): `test_residual_spinor_u.py` 9
passed (4 slow deselected), `test_residual_spiral.py` 5 passed, `test_residual_fields.py` 38,
`test_residual_split.py` 15, `test_scf_solvers.py` 17 (27 deselected), `test_residual_solver_refusals.py` 3,
`test_unreachable_combinations.py` 21, `test_becsum_stop.py` 2, `test_hubbard.py` 35,
`test_meta_hubbard.py` 4, `test_lmbj.py` 27, `test_mgga.py` 30, `test_ldos_mixing.py` 23,
`test_robust_mixing.py` 29; `test_lsda.py`, `test_magnetic_constraints.py` and `test_response.py` have
no fast test (all deselected). `test_parallel.py` failed three cases of
`test_a_pooled_residual_refuses_tetrahedra_before_any_collective`, whose last block asserted the old
blanket refusal of a spiral with a U on a stand-in without `noncolin`; it now asserts the ultrasoft spiral's
refusal, and the rerun reads 13 passed (`steps-8.log`). These are the files that name the residual solver (`scf_solver`, `make_residual`,
`ScfResidual`, `newton_krylov`, `newton-krylov`). The other 88 test files in which the word "residual"
appears, with `test_sibling_refusals.py` and `test_two_sphere_refusals.py` (90 files, six processes), ran
on D22 at f3d5c572 with the QE tree present (`d22/tests-o0.log` to `tests-o5.log`): **904 passed, 0
failed, 0 skipped**, 544 deselected as slow. Eight of these files in one process stopped with a bare `Terminated` at the
same test three times: most likely the 4 GB cap, since the user manager's `DefaultOOMPolicy=stop` stops
the whole scope with SIGTERM after an OOM kill, so the wrapper's exit-137 message never prints.
