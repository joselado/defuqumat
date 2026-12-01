# Second read of P219, the linear-response U

Branch `hubbard-u-lr` at `490f508f`, read against master `6f8d08a1`. The code, the tests and
the QE sources were read first, and the record (P219) only after. Everything run for this read
is in `notes/hubbard-u/review/`: the scripts, their logs and the mutation driver. One FeO
1x1x1 set was run here, at shifts of 0.02 and 0.05 eV; the other FeO numbers below come from
the traces the author stored, refitted.

## What was checked and is right

- **`ALPHA` in the energy and the potential.** The shift is the term `alpha Tr n^{Is}` of
  `E_U` in `hubbard/energy.py` (the `linear` coefficient), so its potential is `jax.grad` like
  the rest. The card is in eV and converted to Ry at the input boundary, the shifts are in eV,
  the slopes in 1/eV and U in eV. The sign is right: a positive shift empties the shell, so
  both slopes are negative and U is positive.
- **The refusal against `hub_pot_fix`.** `pw.x` 7.5 sets `hub_pot_fix` when any
  `Hubbard_alpha` is nonzero (`ldaU.f90:344-356`), refuses a start from atoms
  (`potinit.f90:162`), resets `rho%ns = rhoin%ns` after every `sum_band`
  (`electrons.f90:776-786`) and recomputes `ns` at convergence (`:1074`). So the whole Hubbard
  potential is frozen at the starting `ns`, and with a finite `U` the two codes would measure
  different responses. With the marker `U` of 1e-8 eV they differ by 1e-8 eV times the change
  of `ns`, which is nothing. The refusal is global over species, as `hub_pot_fix` is. It does
  refuse something that ran before (a card with `ALPHA` and a finite `U` ran on master with a
  potential that follows `ns`), but no test, notebook or guide page used it (grep of master),
  and `test_hubbard.py` sets `alpha` on the setup directly and does not pass through the card.
- **The bare response is read where it should be.** `history[0]['hubbard_traces']` is
  `ns_out` of the first iteration (`scf/driver.py:10781` and `:11155`), the occupation of the
  first diagonalisation before any mixing, in the potential built from the ground state's
  density, `becsum` and `ns` plus the shift. The Hubbard potential of that iteration is taken
  at the ground state's `ns`, so it is frozen for the bare response as the paper wants. The
  Fermi level is found again, so the electron count is kept, as in `pw.x`. This holds for the
  default mixing and for `mixing_mode = 'robust'` (probe below). It does not hold for two
  options the workflow forwards (finding 1).
- **The supercell.** The split of each perturbed atom into its own species, with the
  per-species variables (`starting_magnetization`, `hubbard_occ`, `starting_ns_eigenvalue`)
  copied to the new species, the mesh divided by the supercell, `nbnd`, `tot_charge` and
  `tot_magnetization` scaled, and the orbit guard. The ground state is computed on the same
  split, so the ground state and the perturbed runs share their group and their k-set.
- **The fill by translation.** `chi[(a,c),(b,d)] = slope[a, (b, d-c)]` is the right relation
  on a periodic ground state, and the symmetrisation is harmless. A 3x1x1 chain with two
  sublattices and a response that is not even in `R` reproduces the full matrix exactly
  (`test_review_candidates.py`).
- **The neutral background.** `hubbard_matrix` is `background_correction` of
  `HP/src/hp_postproc.f90:624-694` line by line: the last column is minus the row sums, the
  last row its copy, the corner the sum of all elements, then 0.01 is added to every element
  of both matrices before the inversion (`:686`) and the difference is taken (`:711`). The
  result does not depend on the constant. Note that `hp.x`'s own default is
  `background = 'no'` (`hp_readin.f90:73`); this code's default is the paper's.
- **The sum rule of the tiling, independently.** With the bare slopes extrapolated to zero
  shift (below), the 2x2x2 rows summed over a sublattice give the 1x1x1 slopes to 2.9e-4 per eV
  here and 1.7e-4 per eV in `pw.x`, where the least-squares slopes miss by 1.6e-2 in both codes.
  So the author's reading of the miss as the cubic term of the first iteration is right, and
  the plan, the mesh folding, the fill and the ground state all pass a check that shares no
  machinery with `pw.x`.

## Findings, ranked

1. **Two forwarded SCF options make the bare response wrong, and U comes back as a number
   without an error.** `get_hubbard_u` forwards the calculator's shared options and the call's
   own to every `run_scf` (`_shared_scf_options`, then `scf_options={**shared, **options}`).
   Measured on AlAs 1x1x1 (`review/probe_options.py`, log beside it):
   - `mixing_fixed_ns = 2` resets `ns_out` to the starting `ns` at iteration 1
     (`driver.py:10796`), so every bare point is the ground state, the bare slope is exactly
     zero, and `u('no')` returns 1.1e16 eV. `Calculator.from_file` and `from_text` adopt
     `mixing_fixed_ns` from `&electrons` (`calculator.py:511`), and the same happens with the
     variable written in the input and no keyword (`review/probe_input.py`, same 1.1e16 eV).
     It is a common variable in DFT+U inputs.
   - `scf_solver = 'newton-krylov'` solves the fixed point before the mixing loop, so
     `history[0]` is already self-consistent: bare equals screened and U = -3e-14 eV.
   - `mixing_mode = 'robust'` is fine: 3.6344 against 3.6335 eV.

   Correction: in `hubbard_u_response`, withhold both from the perturbed runs, that is run
   them with `mixing_fixed_ns = 0` and `scf_solver = 'mixing'` and say so, while the ground
   state keeps what the input asks. A refusal would make every input that sets them unusable
   for the workflow, which is not needed: the ground state is the only run they help. Add
   one guard on the result as well: refuse when the first-iteration traces of a perturbed run
   equal the ground state's or its own converged ones to round-off, which is what both
   failures look like and what the next option that moves `history[0]` will look like too. A
   warning when `|chi0_II| <= |chi_II|` (a negative U) is a cheap third check.

2. **No fast test runs the workflow itself.** The gate tests the plan, the fill, the
   inversion and the `pw.x` reader, but `hubbard_u_response` is executed only by the slow
   `test_hubbard_u_feo.py`, which was never run. So the chain from the SCF to the slopes is
   unguarded in the gate: the mutations that swap bare and screened, read `history[-1]`, drop
   the factor 2 of `nspin = 1` or flip the default background of `get_hubbard_u` all survive
   it (table below). Correction: add the AlAs 1x1x1 end-to-end test of
   `review/test_review_candidates.py::test_alas_end_to_end` (about 10 s with compilation; its
   bounds are the record's numbers here and in `pw.x`). It kills all four (M3e through
   `r.background == 'neutral'`). The guard of
   finding 1 belongs in the same file, as an AlAs run with `mixing_fixed_ns = 2` whose bare
   slope must be the default one.

3. **The bare slope at the default shifts is 1.9 per cent below its linear limit, and the
   reported residual does not show it.** The odd secants `D(a) = [N(+a) - N(-a)]/2a` of FeO
   1x1x1 are -1.14626 at 0.05 eV and -1.12684 at 0.1 eV, a cubic coefficient of +2.59 per eV^3
   (2.61 and 2.35 from the author's three logged slopes). The screened secants are flat to
   7e-5. The least-squares slope over symmetric shifts carries `c (x1^4 + x2^4)/(x1^2 + x2^2)`,
   so the bias is 1.8 per cent at (0.05, 0.1), 0.5 per cent at (0.02, 0.05) and 0.07 per cent
   at (0.01, 0.02) eV. The residual of the line is 9.5e-4 electrons, 0.4 per cent of the span,
   which understates the slope error by a factor of five. AlAs is the control: an insulator
   with fixed occupations, whose secants are -0.10014 at 0.05 eV and -0.10021 at 0.1 eV
   (`review/probe_options.log`), a cubic term below 0.1 per cent, while its bare residual
   (7.7e-5 electrons) is the same 0.4 per cent of the span as on FeO. So the residual follows
   the even part of the response, and the cubic part is what the metal adds. The bend is set by the smearing
   (`degauss` = 0.01 Ry = 0.136 eV in `feo.in`): the bare shift moves states at the Fermi level
   by a sizeable fraction of the broadening, while the screened shift is about seven times
   smaller and stays linear. Correction: fit the bare line with an odd cubic term, which for
   the default pair is `chi0 = (4 D(0.05) - D(0.1))/3`, and keep the straight line for the
   screened one. From the stored traces this gives -1.15274 (here) and -1.15265 (`pw.x`)
   against -1.15206 from the author's run at 0.01 and 0.02 eV, U(neutral) = 2.2364 eV against
   2.2368, U(no background) = 3.3399 against 3.3401, and it closes the sum rule of the tiling
   to 3e-4 (`review/shifts.py`). The bare traces are precise to about 3e-7 electrons and the
   constant offset cancels in a secant, so the extrapolation costs no precision on the bare
   side. Report `D(a1) - D(a2)` as the linearity diagnostic in place of the residual.

4. **The fill test cannot see `R'-R` written `R-R'`.** The chain of the gate has one site and
   `n = 2`, where `R` and `-R` are the same image, so that mutation survives. The code is
   right. Correction: the 3x1x1 two-sublattice test of `review/test_review_candidates.py`.

5. **The neutral background with one Hubbard site returns a quarter of U, silently.** On AlAs
   0.9084 against 3.6335 eV. The guide's Limits table says so, but the default arguments
   produce it on any primitive cell with one Hubbard atom. Correction: `u()` refuses (or
   warns) for `background = 'neutral'` with one site in the supercell, naming
   `background = 'no'` and a larger supercell.

6. **The refusal of `ALPHA` with `BETA` is stricter than it needs to be.** The `beta` term is
   linear in `ns`, so its potential does not depend on `ns` and `hub_pot_fix` changes nothing
   for it. With the marker `U`, `ALPHA` and `BETA` together would give the same response in
   both codes. Correction: refuse only a `U` above the marker and a `J0`. No user of the
   workflow needs it now, so this is low.

7. **Smaller points.**
   - A shifted k-mesh is refused even at `supercell = (1, 1, 1)`, where nothing is folded.
     Correction: allow any mesh at (1, 1, 1).
   - Shifts that are not symmetric about zero are accepted, and then the even part of the bare
     response (an offset of about 0.05 per eV^2 times the mean of `alpha^2` on FeO) leaks into
     the slope. Correction: warn when the shifts are not symmetric.
   - The default shifts are written twice, in `Calculator.get_hubbard_u`'s signature and in
     `DEFAULT_ALPHAS`. Correction: the signature takes `DEFAULT_ALPHAS`.
   - The fill by translation assumes the ground state keeps the period of the primitive cell.
     Nothing checks it, while `ground` holds what is needed. Correction: report the spread of
     `ground` over the images of each primitive atom and warn above a tolerance tied to
     `conv_thr`. On FeO 2x2x2 the record gives 5e-6.

## The tests' bounds against what they measure

- `test_alpha_on_alas_is_a_shift_whose_energy_slope_is_the_occupation` (fast): the restart at
  `alpha = 0` within 1e-6 of the ground state (measured 1.7e-7), `dE/dalpha` within 2e-5 of
  `N` = 5.53 (measured 1.8e-6, the `alpha^2` term of a central difference), the cold start
  within 1e-9 Ry of the restart (measured 3.6e-13) and its `ns` within 1e-6. Each bound is 5 to
  10 times the measured value, except the cold start, which is loose by 3e3 and would still
  catch any different state. A shift in Ry read as eV would move the slope by a factor 13.6, a
  shift counted twice by a factor 2, so the bounds can tell the alternatives apart.
- `test_the_pw_runs_of_feo_give_their_u` (fast): slopes and U to 1e-5 of the numbers the same
  code gets from the committed `pw.x` outputs. It is a regression of the fit and the inversion
  on fixed data, so a tight bound is right. It pins the least-squares numbers, so finding 3
  moves it (and the guide's table and notebook 70) when it lands.
- `test_feo_u_against_pw` (slow, never run): `chi0` within 2e-4 of `pw.x` (measured 1e-5 to
  3e-5), `chi` within 1e-4 (2e-5 to 4e-5), the off-diagonals within 2e-4 (3e-5, 6e-5), U neutral
  within 2e-3 eV (2.3e-4, 4.7e-4), U without the background within 3e-3 eV (7.9e-4, 1.5e-3).
  These are 2 to 10 times the measured gaps, which `pw.x`'s five decimals set, and are fair.
  The two linearity bounds are not what they say: the screened residual below 2e-5 (measured
  7.3e-6) is fine, but the bare residual below 2e-3 (measured 9.5e-4) passes with the bare
  slope 1.9 per cent off its linear limit (finding 3), so it is not a check of the slope.
  Replace it with a bound on the secant spread or on the extrapolated slope.

## The default shifts

One FeO 1x1x1 run at (±0.02, ±0.05) eV and the default `conv_thr = 1e-10` was made for this
read, on this workstation under the 4 GB cap (`review/feo_mid_shifts.py`, 2 minutes). U in eV,
neutral and without the background, atom 3:

| shifts (eV), `conv_thr` | bare slope | U neutral | U no background |
|---|---|---|---|
| (0.05, 0.1), 1e-10, straight lines (the default) | -1.13073 | 2.2310 | 3.3307 |
| (0.05, 0.1), 1e-10, bare extrapolated (`review/shifts.py`) | -1.15274 | 2.2364 | 3.3399 |
| (0.02, 0.05), 1e-10, straight lines (this read) | -1.14704 | 2.2364 | 3.3392 |
| (0.02, 0.05), 1e-10, bare extrapolated (this read) | -1.15297 | 2.2379 | 3.3417 |
| (0.01, 0.02), 1e-12, straight lines (the author's) | -1.15206 | 2.2368 | 3.3401 |

The bare limit is -1.1529 to within 2e-4 per eV in every row that removes or shrinks the cubic
term. What scatters after that is the screened slope: its secant is -0.16986 at 0.02 eV and
-0.16997 at 0.05 eV, a scatter of about 1e-4 per eV at `conv_thr = 1e-10`, which is 1e-3 to
2e-3 eV in U. So at 1e-10 the floor of U on this cell is about 2e-3 eV, and the default
straight-line fit is 6e-3 eV below it.

The view of this read: keep (-0.1, -0.05, 0.05, 0.1) eV and extrapolate the bare slope with the
cubic term (finding 3). The large shifts keep the screened scatter small, and they are what
`pw.x`'s five decimals need, so the comparison with `pw.x` stays as it is. The extrapolation
also follows the cell: a smaller smearing gives a larger cubic term, which a fixed smaller set
of shifts would not track. If the fit is to stay a straight line, (±0.02, ±0.05) is the better
default, measured at 2.2364 eV against 2.2368, and it costs nothing more. Shifts of 0.01 and
0.02 eV need `conv_thr = 1e-12`, since at 1e-10 the screened scatter would be about 3e-4 per eV
and U would move by 1e-2 eV. All of this is far below the size dependence, 2.23 to 4.01 eV
between 2 and 16 irons.

## Mutations

`review/mutate.sh` applies each mutation to a throwaway worktree of the branch and runs the
gate's `tests/unit/test_hubbard_u.py` (the AlAs SCF test only for M1a, the one mutation that
reaches it) and the two candidate tests. Logs: `review/mutate.log`, `review/mutate-M3e.log`.
Unmutated, 13 and 2 pass.

| mutation | gate | candidates |
|---|---|---|
| M1a, sign of `alpha` in `E_U` | killed (AlAs) | killed |
| M1b, sign of `alpha` on the card | killed | killed |
| M2a, `chi^-1 - chi0^-1` | killed | killed |
| M2b, `chi0` and `chi` swapped in the properties | killed | killed |
| M2c, bare and screened traces swapped in the workflow | **survives** | killed |
| M3a, background corner dropped | killed | killed |
| M3b, background column dropped | killed | killed |
| M3c, `'neutral'` read as `'no'` | killed | killed |
| M3d, default background of `HubbardResponse` | survives | survives, equivalent on the workflow path: `hubbard_u_response` always passes its own |
| M3e, default background of `get_hubbard_u` | **survives** | killed |
| M4a, fill with `R - R'` in place of `R' - R` | **survives** | killed (3x1x1 chain) |
| M4b, fill written into `chi[j, i]` | survives | survives, equivalent: the symmetrisation undoes it |
| M5, factor 2 of `nspin = 1` dropped | **survives** | killed |
| M6, `history[-1]` for the bare traces | **survives** | killed |
| M7, orbit guard dropped from the workflow | survives | survives (the split species makes it unreachable from the workflow) |
| M8, bare slope through the ground state | survives | survives, equivalent for shifts symmetric about zero (the author's own mutation changed the residual too, and that one the planted-offset test kills) |
| M9, `ALPHA` refusal dropped | killed | not reached |
| M10, no species split | killed | not reached |
| M11, k-mesh not divided | killed | not reached |

So the gate misses every mutation of the SCF chain (M2c, M3e, M5, M6) and the `R` sign of
the fill (M4a). The two candidate tests kill all five. M7 needs a test that calls
`hubbard_u_response` on a plan built without the split; it is a guard on a path the workflow
does not take.

## What was not verified

- One SCF set of FeO was run for this read, 1x1x1 at (±0.02, ±0.05) eV. Everything else on
  FeO is the author's stored traces, refitted (`review/shifts.py`). The 2x2x2 cell was not
  rerun, and the sum rule with extrapolated slopes rests on the stored 2x2x2 traces.
- `pw.x` was not run. Whether `pw.x` under `mixing_fixed_ns` prints the reset `ns` at its
  first iteration was not read.
- The slow test `tests/regression/test_hubbard_u_feo.py` and the fast gate were not run, by
  the rules on slow tests and on this workstation.
- The orbit guard was not shown to be needed in the workflow: no cell was found here on which
  dropping it changes a fast-test number.
- The scaling of the bare offset with the supercell (3.5e-4 at 1x1x1, 3.9e-3 at 2x2x2) was
  not separated into the ground state's residual and the even part of the response.

## Whether it merges

The physics is right and matches `pw.x` and `hp.x` where they overlap. One thing should be
fixed before the merge: finding 1, because an ordinary DFT+U input with `mixing_fixed_ns` in
`&electrons` returns a U of 1e16 eV without an error, and `scf_solver = 'newton-krylov'`
returns zero. The fix is two refusals by name and one guard on the traces, and its test is the
AlAs end-to-end test of finding 2, which should go in with it. Findings 3 to 7 can follow the
merge; finding 3 changes the reported numbers by 0.3 per cent of U on FeO, so if it lands
later the guide's table and notebook 70 move with it.
