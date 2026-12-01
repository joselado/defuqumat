# `assume_isolated = '2D'`: the 2D Coulomb cutoff of `pw.x`

Plan of 2026-12-01 (branch `iso-2d`, Stage 9c of `plans/spin-orbital-model.md`). The
record of what was measured is appended below the plan as it lands.

## What `pw.x` does (QE 7.5, read in the source)

`PW/src/Coul_cut_2D.f90` (Sohier, Calandra and Mauri, PRB 96, 075448). With
`lz = at(3,3) alat / 2`, half the height of the cell along z, every Coulomb kernel
`4 pi e2 / G^2` is multiplied by

    v(G) = 1 - exp(-|G_par| lz) cos(G_z lz),

which is the Fourier transform of `1/r` truncated at `|z| > lz`. On the cell's own G set
`G_z lz = pi n`, so `cos = (-1)^n`. Where it enters:

| term | QE | what changes |
|---|---|---|
| Hartree potential and energy | `v_h` -> `cutoff_hartree` | `1/G^2 -> v(G)/G^2`, G = 0 still dropped |
| local pseudopotential | `vloc_of_g(modified_coulomb)`, `cutoff_lr_Vloc`, `cutoff_local` | the radial table keeps only the short-range part (`vloc + Z e2 erf(r)/r`); its G = 0 is the `q -> 0` limit of that part (`r (r vloc + Z e2 erf r)`), not the 3D `alpha Z` term; the long-range part `-4 pi Z e2 e^{-G^2/4} v(G)/(Omega G^2)` is added back per species, zero at G = 0 |
| Ewald | `cutoff_ewald` | reciprocal sum times `v(G)`, the G = 0 term `-Q^2/(4 alpha)` dropped, the real-space sum and the self term unchanged |
| forces | `cutoff_force_ew`, `cutoff_force_lc` | the same kernels in the derivative |
| stress | `cutoff_stres_sigmahar`, `_sigmaloc`, `_sigmaewa`, `_evloc` | the derivative of `v(G)/G^2` at **fixed lz**: the in-plane components gain the factor `1 - beta`, `beta = G^2 lz (1-v)/(2 |G_par| v)` |
| `dr2` (`rho_ddot`) | not touched | stays `1/G^2` |

`pw.x` checks (`cutoff_fact`) that `a1`, `a2` have no z component, but only prints a
warning; it stops (`init_vloc`) when the pseudopotential mesh radius `r(msh)` (10 bohr) is
larger than `lz`; it refuses GTH and pure-Coulomb datasets (`init_tab_vloc`).

## What is missing here, as found in the code

- `defuqumat/scf/potential.py:hartree` has `1/G^2` only, called from `v_of_rho`.
- `defuqumat/pseudo/formfactors.py:local_potential_of_g` returns the 3D table (erf tail
  subtracted analytically, 3D `alpha Z` at G = 0), through
  `pseudo/potentials.py:species_local_potential`, which `Calculation.__init__` and
  `at_strain` call. `at_positions` reuses `vloc_species`, so the factor must live there.
- `defuqumat/scf/ewald.py:_reciprocal_kernel` keeps the G = 0 term and no factor.
- `defuqumat/forces/analytic.py:_force_ew` has the bare kernel; `_force_lc` reads
  `vloc_species` and so follows.
- Forces and stress are autodiff of `forces/energy.py:energy_at` by default, so they follow
  the three terms once those are written. The stress strain is applied by
  `Calculation.at_strain`, which recomputes `vloc_species` and the Ewald sum at the strained
  G set: `lz` must be a constant there (QE's convention, the one its stress formulas are the
  derivative of).

## Design

- `System.assume_isolated` (static, `'none'` or `'2d'`), read from `&system` (QE's spelling
  `'2D'`), and the keyword through `Calculator.from_keywords`. The other values
  (`makov-payne`, `martyna-tuckerman`, `esm`) stay refused by name.
- `System.cutoff_2d_lz`: `None` means `pw.x`'s `at(3,3)/2`. Exists so that a re-converged
  finite difference of the stress can hold `lz` fixed as the derivative does.
- One module `defuqumat/scf/cutoff2d.py`: `cutoff_factor(gcart, lz)` (differentiable, the
  in-plane modulus through `basis.gvectors.modulus` so that `|G_par| = 0` gives a zero
  derivative, which is QE's `beta = 0` there), `require_a_2d_cell`, `refuse_cutoff_2d`.
- `hartree(..., lz=None)`, `v_of_rho(..., cutoff_lz=None)`; `scf_accuracy` keeps `lz=None`.
- `species_local_potential(..., lz=None)` and `local_potential_of_g(..., gcart, lz)`.
- `EwaldSum.cutoff_lz` (static); `_force_ew` takes it.
- `Calculation.cutoff_lz`: a Python float from the System, fixed at construction, carried
  unchanged by `at_positions` and `at_strain`.

## Stress convention, derived

`d/d eps_ab [v(G)/G^2]` at fixed `lz` with `G -> (1 - eps)^T G`:
in-plane `a, b`: `(2 G_a G_b / G^4) v (1 - beta)`, QE's factor. `zz`: the `cos` term has
derivative `sin(G_z lz) = sin(pi n) = 0`, so no extra term, QE's factor. `xz`, `yz`: the
shear changes `|G_par|` by `-G_x G_z/|G_par|`, a term QE's `sigma31`, `sigma32` do not have.
It is odd under `z -> -z` and zero for a cell with a z mirror or a threefold axis along z.
Autodiff gives the exact derivative; on a cell without either symmetry it differs from
`pw.x` in `xz`, `yz` by this term. To be measured (`hbn-tilt.in`).

## Checks that could fail

1. `test-suite/pw_dipole/2dcutoff.in` (ABA carbon trilayer, ultrasoft PBE, 35/300 Ry):
   total energy, the four printed terms, forces, stress against the committed benchmark
   (D22). `test-suite/ph_2d/scf.in` (hBN, norm-conserving, 40 Ry): energy, terms, stress
   against its committed benchmark; smaller, a candidate fast test.
2. A low-symmetry hBN (`hbn-tilt.in`, B and N moved in x and z) against `pw.x` run on D22:
   forces nonzero in x and z, stress with nonzero `xz`.
3. Forces and stress against central differences of the re-converged SCF energy at two
   steps, `lz` held fixed (`cutoff_2d_lz`), on the low-symmetry hBN.
4. Control arm: the same with the cutoff off (3D kernels) misses `pw.x` by a stated
   amount; a factor in the Hartree term alone (vloc or Ewald left 3D) gives a total energy
   off by the G = 0 constants, measured.
5. Physics: hBN at two vacuum sizes (c = 20 and 30 bohr or similar) with and without the
   cutoff: the energy with the cutoff changes less with the vacuum.
6. Every guard fires.

## Stays refused, by name

- Other `assume_isolated` values.
- A cell whose `a1`, `a2` have a z component or whose `a3` is not along z.
- `lz` smaller than the mesh radius of a dataset (QE's own stop).
- `tefield`, `dipfield`, `gate`, `lelfield` with the cutoff.
- Every linear response (the Sternheimer stack: phonons, dielectric, Born, Raman, piezo,
  elastic), TDDFT and magnons, real-time propagation, the ultracell: their kernels
  (`hartree_at_q`, the TDDFT Coulomb kernel, the ultracell's own) are not cut.
- `vc-relax` (`at_cell`): `lz` is a property of the starting cell, not measured.
- The analytic stress terms (`stress.analytic_terms`) unless the cutoff terms are
  transcribed.

## Record (2026-12-01, `PLAN.md` P217)

The plan above was reviewed by the advisor (a stronger model) before code, not by a separate
Fable agent; its seven points are taken up below. Runs: this workstation through
`tools/local/py1.sh`, and D22 (`/l/ladovj1/w-iso2d1` at `fb594a34`, `/l/ladovj1/w-iso2d2` at
`7034c0fc`, logs and inputs in `/l/ladovj1/review/iso2d/`, `pw.x` 7.5 serial on a `slot.sh` core).

### Where the datasets come from

- `tests/data/pseudo/B-PBE.upf`, `N-PBE.upf`: QE 7.5's `pseudo/` directory, the files of
  `test-suite/ph_2d/scf.in`; MD5 `8d3529416d991d290d09c9d3752026a1` and
  `ff7f9f91e4136e6855b4906c31c1cc72`, the check sums printed in that benchmark. Used by the fast
  benchmark test only through the QE tree; committed for the tilted layer (slow test), the guards,
  the figure and notebook 69.
- `tests/data/pseudo/C.pbe-rrkjus.UPF`: the UPF v1 file of `test-suite/pw_dipole/2dcutoff.in`
  (MD5 `00fb224312de0c5b6853bd333518df6f` in the benchmark), taken from the Wannier90 3.1.0 tree
  (`wannierpy/wannier90-3.1.0/pseudo/`, same MD5) and converted to UPF v2 with QE 7.5's
  `upflib/upfconv.x -u`, since this code reads v2 only (as `C.pz-rrkjus.UPF` was). `pw.x` on the
  v1 file at the default `conv_thr` gives -68.25616839 Ry, on the converted file at 1e-10
  -68.25616862, with the same Ewald term; a run of both at one `conv_thr` was not made. Used by
  the slow trilayer test only.

### Numbers against `pw.x`

| cell | quantity | defuqumat | `pw.x` 7.5 (D22) | committed benchmark |
|---|---|---|---|---|
| hBN `ph_2d/scf.in` (NC, 40 Ry) | total energy (Ry) | -26.70549012 | -26.70549012 | -26.70549263 (another build) |
| | Ewald (Ry) | 170.72840705 | 170.72840705 | 170.72840705 |
| | stress xx, zz (Ry/bohr^3) | -2.8946e-4, -4.5253e-4 | -2.8946e-4, -4.5249e-4 | -2.8946e-4 (P = -50.57 kbar) |
| C trilayer `2dcutoff.in` (US, 35/300 Ry, `conv_thr` 1e-10) | total energy | -68.25616862 | -68.25616862 | -68.25616850 (default `conv_thr`) |
| | Ewald | 1655.28917588 | 1655.28917588 | 1655.28917588 |
| | forces, analytic route (Ry/bohr) | max gap 1.5e-7 | | |
| | forces, autodiff route | max gap 3.3e-6 (no `force_corr`; `pw.x`'s SCF correction is 3.0e-5) | | |
| | stress xx, zz | 4.044e-5, -2.640e-5 | 4.044e-5, -2.640e-5 | |
| tilted hBN `hbn-tilt-2d.in` (NC, 30 Ry, no symmetry) | total energy | -26.45557368 | -26.45557368 | |
| | Ewald | 107.53028082 | 107.53028082 | |
| | B force terms z: local, ionic, nonlocal, core | -2.90503768, 2.77577858, 0.01406333, -0.00615861 | -2.90503776, 2.77577857, 0.01406296, -0.00615859 | |
| | B force x (final) | -0.07854176 | -0.07854186 | |
| | stress xz | -6.820e-5 | -6.820e-5 | |
| | stress xx, zz | -9.1841e-4, -1.30051e-3 | -9.1794e-4, -1.29956e-3 | |
| same, 3D control (`conv_thr` 1e-13; corrected by the second read) | stress xx, zz | -9.18654e-4, -1.30056e-3 | -9.1819e-4, -1.29961e-3 | |

**The z force gap (4.9e-5) and the xx, zz stress gaps (4.6e-7, 9.5e-7 Ry/bohr^3) of the tilted
layer are PBE's core-correction term on `N-PBE.upf`, the same with and without the cutoff**
(corrected 2026-12-01 by the second read, `notes/incompat/iso-2d-REVIEW.md`, finding 1). This
record first said the cutoff added 3e-7 to 8e-7 to the stress gap; its 3D row had been run at the
default `conv_thr` (`Calculator(system)` does not take the input's `&electrons`), and at 1e-13 the
3D gap is the cut one. Term by term against `pw.x`, both arms: the core-correction force on N
along z is 9.6e-5 Ry/bohr off (8.8e-5 in 3D), every other force term of either atom at most
2.2e-6, and `sumfor` shares the 9.6e-5 between the two atoms, which is the 4.9e-5; the `corecor`
stress is 0.079 and 0.155 kbar off (xx, zz), the five other terms at most 0.008 kbar. Under LDA
(`input_dft = 'pz'`, same datasets and cell, with the cutoff, `conv_thr` 1e-13 in both codes,
`tests/data/qe/hbn-tilt-2d-lda.in`) the core force agrees to 6e-9, the final forces to 7e-8
(analytic route; 1.9e-7 autodiff) and every stress component to 5e-9 Ry/bohr^3. A central
difference of `pw.x`'s own energy in N's z coordinate (0.12132171 at h = 0.0025 bohr) sits 8.5e-6
from our raw N force and 8.9e-5 from `pw.x`'s, so on this cell it is `pw.x`'s PBE core force that
is not the derivative of its energy; the 8.5e-6 on our side is not explained. Both are
`OPEN.md` Part XXXIX item 1.

**`K_POINTS gamma` with the cutoff** (`hbn-gamma.in`: flat hBN with B moved 0.047 bohr in x and
0.4 bohr in z, `nosym`, 40 Ry, PBE), our run on the half sphere against `pw.x`'s gamma tricks:
total energy -26.20548126 Ry and Ewald 170.19926179, both equal; stress within 5e-8 Ry/bohr^3;
forces 1.1e-5 (x) and 8e-6 (z), the size of the PBE core-correction gap above. The cut Ewald sum
on the half sphere equals the full sphere's to 1e-12 (a fast test).

### Identities

- **The cut stress terms against QE's own formulas.** `stress/analytic.py` carries
  `cutoff_stres_sigmahar`, `_sigmaloc` (with `_evloc`) and `_sigmaewa`, transcribed, which share
  no derivative with the autodiff route. On the tilted layer (no z mirror, no threefold axis):
  equal term by term to the nine printed decimals, all nine components. The analytic force with
  `cutoff_force_ew` equals the autodiff force to 1.1e-7 Ry/bohr.
- **`beta` is exponentially small.** The `1 - beta` factor of QE's in-plane stress and the
  shear dependence of `|G_par|` that QE's `sigma31`, `sigma32` leave out are both proportional
  to `exp(-|G_par| lz)`, whose largest value is `exp(-|b1| lz)`: 4e-10 on the tilted layer
  (`lz` = 14.07), 4e-14 on the flat one. For `G_par = 0` the factor is `1 - cos(pi n)` and its
  strain derivative is zero whether `lz` is held or follows the cell (`sin(pi n) = 0`). So the
  convention for `lz` under strain, and the asymmetric shear term the advisor flagged, are below
  1e-9 in every cell this code admits (`lz >= 10` bohr). Measured: the raw autodiff tensor is
  symmetric to 4.8e-17 on the tilted layer.
- **A dipole layer with no SCF** (fast test): charges +1 and -1 at z = +-0.3 bohr on the hBN
  lattice at c = 20, 25, 30, 40, 60, 80 bohr. Cut: -1.060448037266 Ry at every height (300 Ry).
  3D: differs from it by exactly `e2 2 pi p^2/(A c)`, 1.1877e-2 Ry at c = 20 and half at 40.
- **Ewald independent of `alpha`** with the cutoff: 107.5302808 at `alpha` = 1.6, 1.0, 0.5, 0.3
  (spread 4e-11 Ry), the same z force to 1e-8. So QE's choice of another `alpha` in `force_ew`
  does not matter.

### Finite differences

- PBE, re-converged SCF with its own basis at each geometry, both arms (`fd_tilt.py`). **Every
  number of this run is at the default `conv_thr`, not the 1e-13 the script writes into the input**:
  `Calculator(system)` drops the input's `&electrons` (the second read, finding 7).
  - Forces: the gap HF minus FD is the same with and without the cutoff (z: -2.5e-5, -1.9e-5
    cut; -2.8e-5, -3.5e-5 3D; x: -4.5e-6, +1.4e-6 cut; -1.2e-5, -1.8e-5 3D), the net-force term
    above.
  - Stress: the gaps are the Pulay stress of 30 Ry (6.2e-4 to 9.8e-4), and gap(cut) minus
    gap(3D) is 2.2e-7, 2.4e-7 (xx), -2.7e-7, -4e-8 (zz), -1e-8 (xy) at h = 0.002, 0.004. This is
    against a cutoff effect on the stress of about 5e-7, so it is not decisive.
- LDA (`input_dft = 'pz'` on the PBE datasets), the sphere frozen under strain (`fd2.py`, also at
  the default `conv_thr` for the same reason, which is the noise): the
  force differences were erratic in both arms (3D z: -3.3e-5 at h = 0.005, +5.6e-4 at 0.01),
  so this run has a noise not understood and is not used. Its stress gaps: cut xx 1.1e-6, zz
  2.1e-6; 3D xx -1.6e-7, zz -1.0e-6.

### The vacuum

PBE, buckled hBN (B at +0.3, N at -0.3 bohr, a dipole along z), 4x4x1. At 25 Ry the energy moves
by 3 mRy between c = 36 and 48 bohr in both arms, and `pw.x` gives the same numbers to 1e-8 for
all eight runs (-26.23769133 cut and -26.23825248 3D at c = 22, ...): the basis of 25 Ry, not the
electrostatics. At 60 Ry (`pw.x`):

| c (bohr) | 22 | 28 | 36 | 48 |
|---|---|---|---|---|
| F_z(B) cut (Ry/bohr) | -0.18336129 | -0.18342665 | -0.18342119 | (not run) |
| F_z(B) 3D | -0.18182157 | -0.18228388 | -0.18256905 | -0.18278120 |
| E cut (Ry) | -26.75435103 | -26.75435461 | -26.75429103 | |
| E 3D | -26.75495043 | -26.75480119 | -26.75462490 | -26.75460401 |

With the cutoff the force is converged to 5e-6 Ry/bohr at c = 28; without it it is still 6.4e-4
off at c = 48 and moves as 1/c. The energy with the cutoff varies by 6e-5 Ry (the basis), the 3D
one by 3.5e-4 Ry. Our own runs of the same cells, the figure of the guide
(`docs/figures/ground-state_cutoff2d/`, `ecut = 816` eV, which is 59.975 Ry, so the numbers are
6e-5 Ry from the `pw.x` ones at 60 Ry): F_z(B) cut -0.18334723, -0.18340156, -0.18344130,
-0.18339655 (spread 9e-5); 3D -0.18180396, -0.18226019, -0.18258344, -0.18277491 (9.7e-4, monotonic
in 1/c). Notebook 69 at exactly 60 Ry: cut -182.8974, -182.8441, -182.8714, -182.8589 mRy/bohr
(spread 5.3e-5 Ry/bohr), 3D -181.3478 to -182.2413 (8.9e-4). The first code cell of the notebook
was shortened after the run (the two lines building `qe` merged into one, same dictionary) to meet
the twelve-line rule of `test_notebook_conventions.py`; its outputs are those of the run.

### Guards (each a fast test that fires)

The other `assume_isolated` values and an unknown one; `a1`, `a2` with a z component; `a3` not
along z; `lz` below the 10 bohr mesh radius (`init_vloc`'s stop); `tefield`, `lelfield`,
`vc-relax`; `at_cell`; the facade's allowlist `CUTOFF_2D_AWARE` (`get_phonons`,
`get_dielectric_tensor`, `get_absorption`, `get_realtime`, `get_ultracell`, `get_wannier`
tested); `require_a_sternheimer_regime` on its own (the SCF residual's Jacobian passes with
`cutoff_2d_ok`); the real-time route on its own. Five wiring mutants on the hBN benchmark test
each fail it: Hartree uncut (69.5 Ry off), vloc 3D (no convergence), Ewald 3D (70.4 Ry), vloc
G = 0 set to zero (0.347 Ry), the Ewald G = 0 term kept (0.126 Ry).

### After the second read (2026-12-01)

The reviewer's mutant harness with two more mutants (`notes/incompat/iso-2d-review/mutants_after.py`,
`logs/mutants_after.log`), on the fast tests of `tests/unit/test_cutoff_2d.py` at `5a9b510c`
(33 fast tests, 45 s): 15 of 16 mutants are killed. A1 to A3 and A13 (the transcribed Hartree,
local and Ewald stress) by the small tilted identity, A4 (the transcribed `force_ew`) by the
gradient identity of the dipole layer, A8 (the half-sphere factor) by the half-sphere test, A9,
A12 and A16 (the workflow guards) by the direct calls, A15 (the `lz` bound) by its own test. A14,
`beta` on every pair, survives: it changes the analytic stress by at most `exp(-|b1| lz)`,
4e-10 relative, and no test can see it. The cut Ewald stress test does not see A1 itself,
because the dipole layer is neutral and the dropped `G = 0` term is proportional to the total
charge; the tilted identity does.
