# Stage 1.0: the orbital solutions of FeO, measured (2026-11-30)

This note records Stage 1.0 of `plans/spin-orbital-model.md`. It is a measurement, and
nothing in `defuqumat/` was changed. The cell is FeO of the guide
(`docs/figures/dft-plus-u_feo/feo.in`): ultrasoft, rhombohedral antiferromagnetic, U = 4.3 eV
on Fe 3d, `ecutwfc = 30`, `ecutrho = 240`, `nbnd = 20`, Gaussian smearing 0.01 Ry, plain
mixing at beta 0.3, `conv_thr = 1e-9`. Every run is collinear, `nspin = 2` and `nosym`.

## The setup, checked

- **`nosym` is in force.** `Calculation.use_symmetry` is `False` in every run. The 2x2x2
  mesh has nk = 8 with weight 1/8 each, the 3x3x3 mesh nk = 27, the 4x4x4 mesh nk = 64.
  So the whole mesh is used, with no reduction by k to -k.
- **The full group of the cell** has 12 operations (`Calculation.symmetries`, kept beside
  `nosym`). Both Fe atoms are fixed by all 12, so the site group is the whole group: E, i,
  two C3 and two S6 about [111], three C2' (along [1-10], [01-1], [-101]) and three
  mirrors. This is D3d. The group residual below is `||ns - <ns>_G||`, the Frobenius norm
  over both spins of one Fe, with `<ns>_G` from `build_ns_symmetry` on this group
  (`feo_common.full_group_symmetrizer`).
- **The code's d harmonics carry signs.** Fitted on 400 directions (error 7e-16), they
  are (3z2-r2, -zx, -yz, x2-y2, xy) in QE's order. This agrees with `CONVENTIONS.md`.
- **The trigonal orbitals come from the D matrices** (`run_probe.py`). The projector on
  the identity representation, the average of `D^T` over the 12 operations, has one
  eigenvalue 1 and four eigenvalues 0. Its eigenvector is a1g = (0, -1, -1, 0, +1)/sqrt3 in
  the code's order, which is (xy+yz+zx)/sqrt3. Its overlap with the formula is 1.0000. Both
  C3 rotations leave it invariant to 5.6e-15 and 5.8e-15.
- **The two Eg copies and their representatives.** The site operations keep the
  t2g-derived pair (e_g') and the eg pair (3z2-r2, x2-y2) apart in this cell. Under no
  operation does either leak into the other (to 1e-8), because the geometry is cubic and
  only the magnetic order lowers the group. In each pair we take the representative that
  is even under the C2' along [1-10], with the odd one as partner:

  | name | vector in the code's order | C2'[1-10] |
  |---|---|---|
  | a1g | (0, -0.57735, -0.57735, 0, 0.57735) | +1 |
  | eg'+ = (2xy-yz-zx)/sqrt6 | (0, 0.40825, 0.40825, 0, 0.81650) | +1 |
  | eg'- = (zx-yz)/sqrt2 | (0, -0.70711, 0.70711, 0, 0) | -1 |
  | eg+ = 3z2-r2 | (1, 0, 0, 0, 0) | +1 |
  | eg- = x2-y2 | (0, 0, 0, 1, 0) | -1 |

  These are the vectors of `CONVENTIONS.md` section (iii). The only difference is the
  overall sign of eg'-, which no seed sees. `run_seed_c3.log` gives the overlaps.

- **The seeds** (`feo_common.seed_ns`). We take `seed_occupations` with the majority shell
  full and the one minority electron in harmonic 0. Then we turn the minority block by the
  real orthogonal U whose first column is the chosen vector, as n -> U n U^T. So the
  minority block is v v^T. It is real, and it is the same on both Fe, each along its own
  spin axis (minority is down on Fe1 and up on Fe2). Run (a) starts from `starting_ns()`:
  majority 1 and minority 0.2 in every orbital. The residual of each seed under the two C3
  about [111] (`run_seed_c3.log`) is 1.7e-14 for (a) and 2.1e-14 for (b). For (c) and (d)
  it is 1.732, summed over the two Fe. The full-group residual is 0 for (a) and (b), and
  0.707 per Fe for (c) and (d).

## The four runs, 2x2x2

E is the total energy. dE is measured from run (b). The gap is from the band edges around
the Fermi level on the mesh, and an insulator has no fractional occupation. The ns
eigenvalues are those of Fe1. Fe2 has the same numbers with the two channels swapped, to
1e-4.

| run | seed | E (Ry) | dE (mRy) | iterations | gap | Fe1 minority ns eigenvalues | Fe1 majority | group residual (Fe1, Fe2) |
|---|---|---|---|---|---|---|---|---|
| a | none | -174.471560690 | +65.856 | 300, **not converged** (8.4e-9) | metal: 20 fractional occupations | 0.133, 0.262, 0.262, 0.594, 0.594 | 0.993 to 1.003 | 2.9e-4, 6.8e-4 |
| b | a1g | -174.537416923 | 0 | 12 | 1.705 eV | 0.102, 0.102, 0.293, 0.293, **0.984** | 0.994 to 1.002 | 8.8e-5, 8.3e-5 |
| c | eg'+ | -174.533636707 | +3.780 | 27 | 1.525 eV | 0.103, 0.103, 0.290, 0.298, **0.978** | 0.994 to 1.003 | 0.697, 0.697 |
| d | eg+ (3z2-r2) | -174.518666875 | +18.750 | 59 | 1.406 eV | 0.084, 0.086, 0.264, 0.314, **1.000** | 0.992 to 1.004 | 0.742, 0.742 |

The pairwise ns distances per Fe are 0.75 to 1.12 (`run_compare.py`). So no two of the
four runs are the same state.

**What each state is.** The minority block of Fe1 in the basis (a1g, eg'+, eg'-, eg+, eg-)
reads as follows (`run_table_k2.log`). The doublet pseudospin is taken on (eg'+, eg'-).

- (a) is the symmetric solution of the guide. Its energy agrees with the guide's wedge run
  (`docs/figures/dft-plus-u_feo/data.npz`) to 1.4e-8 Ry, and its eigenvalues agree to 1e-4. The minority electron is shared over a degenerate pair (0.594 twice),
  and the pair is mostly e_g': eg' fills 0.543 + 0.543, eg 0.314 + 0.314, and a1g 0.133.
  The block between the two Eg copies is large here, 0.120 on each row (norm 0.170). The
  run did not reach `conv_thr` in 300 iterations. What was measured: the accuracy stays
  between 8e-9 and 6e-8 from iteration 80 on, the energy is fixed to 2e-8 Ry from
  iteration 100, and the group residual is below 7e-4. So the run stays in the symmetric
  state. Why it stalls was not tested.
- (b) is a1g. The minority electron is in a1g (0.984, top-orbital overlap with the seed
  1.0000), and the a1g-E block is 1e-4. It keeps the full group to 9e-5, and it is an
  insulator with a gap of 1.70 eV. So, as the plan says, it is not a pseudospin state.
- (c) is the ordered state seeded in eg'+. Its occupied minority orbital is
  -0.437 a1g + 0.897 eg'+ - 0.061 eg+ (eigenvalue 0.978). The doublet pseudospin is
  tau_z = +0.706 and tau_x = 0. The order sits in the a1g-eg'+ element, -0.342
  (|a1g-E| = 0.344), and the block between the Eg copies is small, 0.031.
- (d) is seeded in 3z2-r2, the eg copy, and **it did not stay there**. Its occupied
  minority orbital is 0.500 a1g + 0.866 eg'+ (overlap with the seed 5e-5). This is close to
  the cubic xy orbital, with overlap 0.995. The doublet pseudospin is again tau_z = +0.687
  and tau_x = 0, the same as (c). What separates (c) from (d) is the **sign of the a1g-eg'+
  element**: -0.342 in (c) and +0.396 in (d). This costs 15.0 mRy at 2x2x2. At 4x4x4 the
  same seed does something else (see the mesh check): it stays in 3z2-r2, metallic and
  unconverged, about 143 mRy above a1g. So the eg copy holds no converged solution of its
  own in FeO.

**What the ordered states are, in cubic terms** (`run_cubic.py`/`.log`). Let us write
a1g[n] = (n1 n2 xy + n2 n3 yz + n3 n1 zx)/sqrt3, the a1g-type orbital of the body
diagonal n. The occupied minority orbital of (c) overlaps a1g[11-1] by 0.992 at 2x2x2,
0.997 at 3x3x3 and 0.999 at 4x4x4. So (c) is the same kind of orbital as (b), pointing
along another cubic body diagonal than the axis [111] of the magnetic order. (d) is the
cubic xy orbital (overlap 0.996). Inside t2g you can think of the real orbital as a point
on a sphere with a1g[111] at the pole. The three other a1g[n] sit at the polar angle
arccos(1/3) = 70.5 deg. The three cubic orbitals xy, yz, zx sit at 54.7 deg, at azimuths
opposite to them. The C3 about [111] cycles each set of three. So (c) and (d) lie on one
C2'-even meridian, on the two sides of the pole, and this is the cos 3theta of the plan in
the amplitude of the orbital. The doublet pseudospin tau is quadratic in that amplitude
and gives both the same theta. The cell is cubic in its geometry, and only the magnetic
order singles out [111]. So E(c) - E(b) measures how much the magnetic order alone prefers
a1g along its own axis over the other diagonals.

**Which is lowest.** The a1g state (b) is lowest on every mesh tried. The ordered state
(c) is above it by 3.78 mRy at 2x2x2, 0.390 mRy at 3x3x3, 0.323 mRy at 4x4x4 and 0.335 mRy
at 6x6x6 (see the mesh check). So the ordered Eg state is **not** below the a1g one, and
the a1g state is insulating. In both ordered states, (c) and (d), tau_x = 0 and every
element that couples a C2'-even orbital to a C2'-odd one is zero to 1e-4. So they keep the
C2' along [1-10] and break only the threefold axis.

## Holding a seeded solution

Iterations of the mixing loop from the same seed, with and without `mixing_fixed_ns`. dE
and |ns - plain| are measured from the converged plain run of the same seed (2x2x2,
`run_hold.py`, on D22).

| seed | plain | `mixing_fixed_ns = 5` | `mixing_fixed_ns = 10` |
|---|---|---|---|
| b, a1g | 12 it | 30 it, dE 4e-9 Ry, \|dns\| 4e-4 | 22 it, dE -1e-10, \|dns\| 9e-5 |
| c, eg'+ | 27 it | 38 it, dE 1.2e-8, \|dns\| 9e-4 | 39 it, dE 5e-11, \|dns\| 1e-4 |
| d, eg+ | 59 it, ends in the xy-like state | 135 it, ends in **another state**: dE -16.39 mRy, \|dns\| 1.10 | 169 it, back to the plain (d) state, dE -4e-9 |

- The plain mixing loop holds (b) and (c) from the seed with no help. The top minority
  orbital overlaps the seed by 1.000 and 0.897, and the iteration count is 12 and 27.
- `mixing_fixed_ns` does not help here. It costs 10 to 18 more iterations on (b) and (c)
  and lands on the same state, to `conv_thr`. On (d) it changes the outcome. Neither
  setting keeps the 3z2-r2 orbital.
- The state that (d) reaches with `mixing_fixed_ns = 5` has **different orbitals on the
  two Fe**. Fe1 holds the (c)-type orbital (-0.499 a1g + 0.865 eg'+, a1g-eg'+ element
  -0.378, group residual 0.711). Fe2 holds a1g (0.983, residual 0.024). Its energy is
  -174.535060362 Ry. That is 2.36 mRy above (b) and 1.42 mRy below (c), and 0.47 mRy above
  the mean of (b) and (c). Read as a two-site energy, E(b,c) - [E(b,b) + E(c,c)]/2 =
  +0.47 mRy, so uniform orbital states are favoured over the mixed one at this mesh. This
  is one number at 2x2x2. It is not converged in the mesh and is not a fit.

**The Newton-Krylov solver** (`scf_solver = 'newton-krylov'`, `max_iterations = 40`) was
started from the same seed. Nothing was refused in this collinear ultrasoft regime.

| seed | outer steps | F evaluations | JVPs | where it ends |
|---|---|---|---|---|
| b, a1g | 5 | 48 | 21 | stays: dE 8e-10 Ry, \|dns\| 3e-4 from the plain (b) |
| c, eg'+ | 21 | 444 | 194 | **leaves (c)**: it ends in the (d) state, \|dns\| 2.4e-4 and dE 2e-10 Ry from the plain (d), 14.97 mRy above (c) |
| d, eg+ | 16 | 460 | 216 | the (d) state of the mixing loop, dE 3e-10 Ry, \|dns\| 2e-4 |

An F evaluation is one diagonalisation, so it is the unit to compare with the mixing
loop's iterations. Newton costs 48 against 12 on the a1g state, and about 450
against 27 to 59 on the ordered ones. It does not stay in the lower ordered state (c): it
walks to the (d) state, which has the opposite sign of the a1g-eg'+ element. So Newton
from a raw seed is not a way to hold an orbital order in this cell.

## The mesh check

The two lowest states, (b) and (c), from the same seeds, with no warm start from 2x2x2
(`run_four.py --kmesh N`, on D22).

| mesh | nk | E(b) (Ry) | E(c) (Ry) | E(c) - E(b) (mRy) | gap b / c (eV) | iterations b / c | c: \|a1g-E\|, \|eg'-eg\| |
|---|---|---|---|---|---|---|---|
| 2x2x2 | 8 | -174.537416923 | -174.533636707 | +3.780 | 1.705 / 1.525 | 12 / 27 | 0.344, 0.031 |
| 3x3x3 | 27 | -174.571031705 | -174.570641251 | +0.390 | 1.763 / 1.686 | 12 / 39 | 0.323, 0.018 |
| 4x4x4 | 64 | -174.573027533 | -174.572704802 | +0.323 | 1.771 / 1.660 | 12 / 60 | 0.309, 0.015 |
| 6x6x6 | 216 | -174.573921457 | -174.573586911 | +0.335 | 1.771 / 1.664 | 12 / 45 | 0.305, 0.014 |

The order does not move: a1g stays lowest. The difference falls by a factor of 10 from
2x2x2 to 3x3x3, and then settles at 0.32 to 0.39 mRy. 4x4x4 and 6x6x6 agree to 0.012 mRy,
so 2x2x2 is far too coarse for any orbital energy here. The total energy itself moves by
36.5 mRy from 2x2x2 to 6x6x6. On every mesh (c) is the same state: the a1g-eg'+ element
keeps its negative sign, and the overlap of the occupied orbital with the seed is 0.897,
0.919, 0.927 and 0.930. As the mesh grows, (c) moves closer to a1g[11-1]: the overlap is
0.992 at 2x2x2, 0.999 at 4x4x4 and 0.9992 at 6x6x6.

**The seed (d) at 4x4x4** (`run_four_k4.log`, `four_k4_d.json`) did not repeat the 2x2x2
result. It did not go to xy. The occupied minority orbital stays 3z2-r2 (overlap with the
seed 0.999, eg pair filling 1.29). The run did not converge in 300 iterations: the
accuracy never went below 7.3e-5, and from iteration 50 on the energy wanders between
-174.4339 and -174.4242 Ry. That is 139 to 149 mRy above the a1g state on the same mesh.
At iteration 300 it is a metal with 20 fractional occupations. So at 4x4x4 the seed in the
eg copy gives no converged state, and the 15.0 mRy split between (c) and the xy state is
measured at 2x2x2 only. The xy state was not reseeded on a finer mesh.

## Which doublet the later stages should use

The later stages should use the **t2g-derived pair e_g'**, eg'+ = (2xy-yz-zx)/sqrt6 and
eg'- = (zx-yz)/sqrt2, together with a1g, so in practice the t2g triplet. The reason is that
in every ordered state the minority electron sits in t2g. The seed in the eg copy (3z2-r2)
went to t2g at 2x2x2, and at 4x4x4 it stayed in eg without converging, 139 to 149 mRy
above a1g. The second Eg
copy exists. In the ordered solution (c) the block between the two copies is small: its
norm is 0.031 at 2x2x2, 0.018 at 3x3x3, 0.015 at 4x4x4 and 0.014 at 6x6x6, against 0.170
in the shared solution (a). The block that matters is another one, between a1g and eg'.
Its norm is 0.305 to 0.344 in (c), ten to twenty times the block between the copies. The doublet
pseudospin alone cannot see it. (c) and (d) have the same tau (tau_z of about +0.7,
tau_x = 0) and differ only in the sign of that element: (c) is a1g[11-1] and (d) is xy,
15.0 mRy apart at 2x2x2. This split was not measured on a finer mesh, because the seed
of (d) gives another state there. So Stage 1b should report the a1g-E block,
with its sign along a named C2'-even direction, beside tau and beside the block between
the copies. A run in FeO does not test a pure doublet state, because the ordered orbital
here is an a1g orbital of another body diagonal. For FeO the natural description of the
order is the choice among the four diagonals. Last, among the states tried here (the same
orbital on both Fe, plus one mixed state, all in the undistorted cell), the insulating
a1g[111] state is the lowest. The ordered state lies above it by 0.390 mRy at 3x3x3,
0.323 mRy at 4x4x4 and 0.335 mRy at 6x6x6.

## Files

- `feo_common.py`: the cell, the trigonal orbitals, the seeds and the analysis. It is
  shared by every script.
- `run_probe.py`/`.log`: the group, the site operations, the harmonics and the a1g check.
- `run_seed_c3.py`/`.log`: the seed vectors against `CONVENTIONS.md`, and the C3 and group
  residuals of each seed.
- `run_four.py`: the four runs. Its logs are `run_four.log` (2x2x2, local, with the
  per-iteration output), `run_four_k3.log`, `run_four_k4.log` and `run_four_k6b.log`,
  `run_four_k6c.log` (D22). The JSON and the arrays are in `four_k<N>_<run>.json`/`.npz`.
- `run_hold.py`: the `mixing_fixed_ns` and Newton runs. Its logs are `run_hold_fixed.log`
  and `run_hold_newton.log` (D22), and its outputs are `hold_<run>_<mode>.json`/`.npz`.
- `run_table.py` and `run_table_k{2,3,4,6}.log`: the tables above, in the trigonal basis.
  `run_compare.py`/`run_compare_k2.log` give the pairwise distances and the comparison with
  the guide's run.
- `run_cubic.py`/`.log`: the occupied orbital of every state against a1g[n] of the four
  body diagonals and xy, yz, zx, and the ns distance from Newton (c) to plain (d).
- `orbitals.npz`: the five vectors.

The 2x2x2 runs of the four seeds ran here under `py1.sh`. Everything after them ran on D22
through `slot.sh`, with one thread per run.
