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
