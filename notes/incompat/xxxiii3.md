# OPEN.md Part XXXIII item 3: a magnetic spin-orbit state against `pw.x`

Status: **closed, 2026-11-27** (branch `nc/xxxiii-3`, `PLAN.md` P201). The gap was this code's default
`noncollinear_gga = 'grad_m'` against `pw.x`'s Kubler form, not a defect of either SCF. Under
`noncollinear_gga = 'kubler'` both cells meet `pw.x` to the precision their own convergence allows.

## What was measured

All runs on D22-0161, one core each through `review/guide/slot.sh`, `pw.x` 7.5 serial
(`/l/ladovj1/qe-7.5/bin/pw.x`), this code at `nc/xxxiii-3` (master dac51654 plus the harness). Harness
`notes/incompat/xxxiii3-harness/harness.py`; runs and logs `/l/ladovj1/review/xxxiii3/`. `pw.x`'s
eigenvalues are read from its XML (full precision), so the comparison is not limited by the four printed
decimals. Each code reduces the grid with its own magnetic group; 19 of the 30 nickel points carry the
same coordinates in both wedges, all 6 of the cobalt points. The other 11 nickel points are other members
of the same stars: none is a k+G copy, and each maps onto a point of this code's wedge under a cubic
point operation, where the eigenvalues agree to 1.7e-6 eV or better under
`'kubler'` at 1e-13 (`xxxiii3-harness/fold.py`, on the saved states, no SCF). So all 30 points
agree. Statistics are over the shared points and the lowest 22 bands.

**fcc Ni**, `tests/data/wannier/ni-soc/ni.scf` (`Ni.rel-pbe-nc-dojo`, 45 Ry, mv 0.02, 6x6x6, the moment
along z):

| arm | `conv_thr` | iterations | E (Ry) | dE to `pw.x` | m_z (mu_B) | max \|d eps\| (eV) | median (eV) |
|---|---|---|---|---|---|---|---|
| `pw.x` | 1e-12 | 20 | -332.7342303462 | | 0.6200786 | | |
| `'grad_m'` (default) | 1e-12 | 16 | -332.7342303869 | -4.1e-8 | 0.6201140 | 3.9e-4 | 4.8e-5 |
| `'kubler'` | 1e-12 | 17 | -332.7342303570 | -1.1e-8 | 0.6200785 | 1.6e-5 | 1.6e-6 |
| `pw.x` | 1e-13 | 21 | -332.7342303462 | | 0.62007836 | | |
| `'kubler'` | 1e-13 | 18 | -332.7342303570 | -1.1e-8 | 0.62007856 | 1.8e-6 | 4.1e-7 |
| LDA (`input_dft = 'pz'`), `pw.x` against `'kubler'` | 1e-12 | 17 | -332.1484805430 | -1.1e-8 | 0.5527502 against 0.5527463 | 1.2e-5 | 2.4e-6 |

The record's 4.4e-4 eV (`wannier-spinor.md`, on the nscf mesh) is the `'grad_m'` row. The LDA row has no
gradient term, so it is the control that the rest of the spinor SCF agrees: its gap is the `'kubler'` gap.

**hcp Co**, `tests/data/qe/co-hcp-soc-z.in` (`Co.rel-pbe-nd-rrkjus`, ultrasoft, 25/200 Ry, 3x3x2, the
moment along c):

| arm | `conv_thr` | iterations | E (Ry) | dE to `pw.x` | m_z (mu_B) | max \|d eps\| (eV) | median (eV) |
|---|---|---|---|---|---|---|---|
| `pw.x` | 1e-10 | 17 | -149.0472701812 | | 4.4118525 | | |
| `'grad_m'` (default) | 1e-10 | 15 | -149.0472787794 | -8.6e-6 | 4.4047225 | 1.36e-2 | 2.13e-3 |
| `'kubler'` | 1e-10 | 30 | -149.0472701613 | +2.0e-8 | 4.4119321 | 1.7e-4 | 2.0e-5 |
| `pw.x` | 1e-13 | not converged in 100 | -149.0472711201 | | 4.4119214 | | |
| `'kubler'` | 1e-13 | not converged in 200 | -149.0472573346 | (unconverged) | 4.4119279 | 1.4e-5 | 2.3e-6 |
| `'grad_m'` | 1e-13 | 19 | -149.0472787796 | | 4.4046716 | 1.38e-2 | 2.14e-3 |

I17's numbers (median 2e-3 to 3e-3 eV, at most 1.4e-2 eV, totals 8.6e-6 Ry apart) are the `'grad_m'` row.

## What it means

`pw.x` evaluates the gradient correction of a noncollinear GGA on `n +- |m|` with the sign of `m . ux`
(Kubler, `compute_rho` with `lsign`), and `'grad_m'` writes the energy in the invariants of `grad n` and
`grad m_k` (P142, P143). For a collinear texture they are one functional; spin-orbit coupling always turns
`m` a little in space, and there they differ. Nickel's moment is 0.6 mu_B and its gap 27 times the
`'kubler'` one; cobalt's is 4.4 mu_B and its gap 80 times. Nothing in the SCF, the symmetrisation or the
magnetic group is involved: the LDA arm, which has no gradient term, agrees as `'kubler'` does.

**The Kubler form has a convergence floor on cobalt, in both codes.** At `conv_thr = 1e-13` `pw.x`'s
estimated accuracy stalls between 6.1e-11 and 3.9e-9 Ry from iteration 16 on and stops at 100; this code
stalls the same way and stops at 200, while `'grad_m'` reaches 1e-13 in 19 iterations. The committed
`conv_thr = 1e-10` of `co-hcp-soc-z.in` sits on that floor, which is why `'kubler'` took 30 iterations
there against `pw.x`'s 17 (a reading, not measured: each code meets 1e-10 when its own bounce dips below it). The
reported total of the unconverged run is 1.4e-5 Ry from `pw.x`'s unconverged one, a first-order
quantity in an unconverged state (`OPEN.md` Part XXXIII item 4); its eigenvalues are 1.4e-5 eV apart. A
floor at a non-differentiable point of `|m|`, where `m` changes sign or vanishes, would read this way;
the mechanism was not measured.

## What is pinned

`tests/regression/test_magnetic_soc_against_pwx.py` (fast, 78 s here on four threads): the nickel cell
under `'kubler'` against `reference.ni-soc-z-kubler.json` (`pw.x` at 1e-13, from its XML, written by
`xxxiii3-harness/reference.py`), eigenvalues within 5e-5 eV at the shared points, `m_z` within 2e-6, the
total within 1e-7 Ry. The `'grad_m'` control (slow, not run by me: measured by the harness above at
3.9e-4 eV and 3.5e-5 mu_B) asserts that the same bounds fail by a factor of four or more.

## Not done

The cobalt cell is not pinned in a test (it would carry the floor above). Whether the default for a
magnetic spin-orbit run should be `'kubler'`, which is `pw.x`'s, or stay `'grad_m'` (P143's choice, which
converges where Kubler stalls) is the user's; the numbers above are the input to that choice.

## The sweep: the `projwfc.x` comparisons of I17 under `'kubler'`

`tests/regression/test_spinor_projection_symmetry.py::test_the_magnetic_spin_orbit_wedge_matches_projwfcs_own`
compared six magnetic spin-orbit wedges with `projwfc.x` under the default `'grad_m'`, at bounds of 1e-3
(nickel) and 5e-3 (cobalt) set to absorb the gap above. The same quantity, each column's occupied sum per k
against `projwfc.x` with QE's rule, was rerun on D22 under both functionals with
`xxxiii3-harness/compare_qe.py` (a copy of `I17-mag-harness/compare_qe.py` that takes the functional; logs
`/l/ladovj1/review/xxxiii3/projwfc/`, 20 to 61 s each):

| cell | `'grad_m'` | `'kubler'` | wrong rules under `'kubler'` (unitary, drop, irt, raw) | occupied eigenvalues against `projwfc.x`'s print, `'grad_m'` / `'kubler'` (eV) |
|---|---|---|---|---|
| ni-soc-z | 5.4e-4 | 1.3e-5 | 0.37, -, -, - | 6.8e-4 / 2.8e-5 |
| ni-soc-111 | 4.9e-4 | 1.5e-6 | 0.15, -, -, 0.13 | 5.7e-4 / 3.7e-5 |
| ni-soc-120 | 1.1e-4 | 1.3e-6 | 7.9e-2, 7.9e-2, -, 7.9e-2 | 6.4e-4 / 3.1e-5 |
| ni-soc-111-us | 7.6e-5 | 1.3e-6 | 0.16, -, -, 0.13 | 2.3e-4 / 2.4e-5 |
| ni-soc-111-paw | 1.6e-4 | 2.0e-6 | 0.16, -, -, 0.13 | 2.3e-4 / 3.3e-5 |
| co-hcp-soc-z | 1.9e-3 | 2.3e-6 | 0.39, -, 9.5e-2, 0.19 | 1.4e-2 / 4.4e-5 |

(a dash: a rule the test does not assert a miss for on that cell.) The `'kubler'` eigenvalue column sits at
the 5e-5 eV rounding of `projwfc.x`'s four printed decimals. The test now builds its state with `_converged_as_pwx` (the input plus
`noncollinear_gga = 'kubler'`) and holds every cell at 1e-4, 8 to 80 times the measured floor, while the
wrong rules still miss by 7.9e-2 or more. The slow file was not run (the user's rule); the harness is the
same computation. The PDOS curve check keeps its 2e-2 of the largest curve, which is set by the three
digits the file prints.

## Corrections of 2026-11-27, read by `tools/compare_pwx.py`

The tool rebuilt all eight rows above from the saved runs and agrees with each. Two readings change:
`pw.x`'s accuracy on cobalt at 1e-13 sits between 6.1e-11 and 3.9e-9 Ry from iteration 16 on (it said 7e-11
to 5e-10 from iteration 14), and the 11 unshared nickel points fold by the four-fold axis along the moment,
so none needs `k -> -k` (with inversion in the group, a time-reversed operation with `k -> -k` reaches the
same point as a unitary one; "for most" was the order in which `fold.py` tried the operations).
