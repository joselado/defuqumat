# Stage 4: the local Hamiltonian of the correlated shell (2026-11-30)

This note records Stage 4 of `plans/spin-orbital-model.md`. It says what was built, the
number of each check, what the FeO measurement found, and which recipe the later stages
should use. The notebook, the guide section, the README row and the `PLAN.md` record come
in a later pass.

## What was built

- **`WannierFunctions.onsite(atom)`** (`defuqumat/workflows/wannier.py`). It gives the
  `R = 0` block of `H` on the functions whose trial orbitals sit on one atom (0-based), as
  an `OnsiteBlock`, in Ry. A site given in another cell (`f=-0.75,0.25,0.25`) belongs to
  its atom, and the block takes `H_mn(R)` at `R = t_m - t_n`. At `nspin = 2` a set of
  Wannier functions is one channel, so the block is the block of that channel
  (`block.spin`), and the other channel is the other run.
- **New fields on `WannierFunctions`**: `trial` (the trial orbitals), `function_atoms`,
  `function_cells` and `atom_symbols`. SCDM functions have no trial orbitals, and `onsite`
  refuses them by name.
- **`OnsiteBlock`** (`defuqumat/wannier/onsite.py`). It holds the labels, the matrix
  (`matrix_ev` in eV), the levels (`eigenvalues_ev`), and `angular`, the expansion of each
  function on the code's real harmonics. So `angular[:, 4:9].T @ h @ angular[:, 4:9]` is
  the d block in the basis of `ns` and of `OrbitalBasis`, with no table of signs.
- **`OnsiteBlock.rotated(frame)`**. It gives the block on Wannier90's functions of the
  same shells in local axes (the rows of `frame` are the local x, y, z). The change of
  basis goes through the code's harmonic rotations, as `OrbitalBasis` does.
  `harmonic_rotation_matrices(rotations, lmax)` (`defuqumat/paw/symmetry.py`) is the fit of
  `harmonic_rotations` for any rotation, and `harmonic_rotations` now calls it. Refused by
  name: a shell that is not whole (t2g alone), a left-handed frame, and spinors.
- **`WannierFunctions.write_hr(path)`**, with `files.write_hr` and `files.read_hr`
  (`defuqumat/wannier/files.py`). It writes Wannier90's `_hr.dat` in eV, in the layout of
  `hamiltonian_write_hr`. It does not write `_wsvec.dat`.
- `Calculator.get_wannier`'s docstring names the three new calls.

## The checks, with their numbers

The fast file is `tests/unit/test_wannier_onsite.py`. It has 9 tests, which pass in 40 s
here. The longest test takes 25 s with its fixture.

- **`rotated` against a quadrature.** The reference is written in the test as explicit
  polynomials, Wannier90's Table 3.1. It is integrated by Gauss-Legendre in cos(theta)
  times a uniform phi. It shares nothing with `trial.py` or with the code's harmonics.
  We take a generic rotation (Euler angles 0.3, 1.1, -0.7) and a random Hermitian block.
  The d shell in the cartesian frame, the d shell in a trigonal frame (z along [111]) and
  sp3 hybrids all agree below 1e-12. With the transposed rotation the difference is above
  0.1, so the check can fail. The identity frame gives the block back to 1e-13.
- **`_hr.dat` against `wannier90.x`.** We ran Wannier90 3.1.0 with `write_hr = true` on
  the silicon matrices of the tests. Its file is kept as `tests/data/wannier/si/si_hr.dat.gz`.
  Our engine on the same matrices, written by `write_hr`, has the same 5962 lines. The
  R-vectors, the degeneracy line and the index columns are identical line by line. The
  values agree to 7.0e-6 eV, which is the distance between the two minimisations (their
  spreads are 1.3e-7 A^2 apart). The bound is 3e-5 eV. The most asymmetric element is
  `H_28(-1,1,0) = -2.224463 eV`, against `H_82 = 0.096 eV`, and ours reads -2.224461. Our
  file against Wannier90's transposed differs by 2.32 eV, so the index order is pinned.
- **`_hr.dat` read back.** It reads back within half the last printed digit (5e-7 eV) on
  the real and on the imaginary part. The R-vectors and the degeneracies are exact. The
  method `WannierFunctions.write_hr` (Ry to eV) is read back the same way on the silicon
  magnet, against `hoppings` times `RY_TO_EV`.
- **`get_wannier` at `nspin = 2` with a U.** The cell is silicon held at a moment of 0.4 by
  `tot_magnetization`, with U = 2 eV on 3p, `nosym` and a 3x3x3 mesh.
  - The states of the Wannier step match the SCF eigenvalues, k-point by k-point, to
    2.1e-6 Ry (channel 0) and 3.1e-6 Ry (channel 1). The bound is 2e-5 Ry. With a zero
    `ns` passed instead, the same check reads 0.28 Ry, so the occupation matrix of the
    run reaches the fixed-density solve.
  - The onsite sp3 blocks of the two channels differ by 0.25 eV.
  - The band distance `eta_2` off the mesh is 0.191 eV (channel 0) and 0.190 eV
    (channel 1). It is taken on the four valence bands with bond-centred s functions,
    against `get_bands` at 6 random points of the same channel. The bound is 0.25 eV.
    This is the Fourier cut of the 3x3x3 mesh: on the mesh the interpolation is exact
    to 8e-14 eV, and at 4x4x4 the same cell gives 0.077 eV, in 50 s.
  - Against the other channel's bands the distance is 0.36 and 0.35 eV (the bound is
    above 0.3). So a set built on the wrong channel fails.
- **`onsite` against a direct projection.** We take a projection-only isolated set
  (`num_bands = num_wann`, `num_iter = 0`). From `A` and the eigenvalues we build
  `(1/N_k) sum_k O^H diag(e) O`, with `O = A (A^H A)^(-1/2)` by Newton's polar iteration.
  That is not the SVD the engine uses. On the silicon magnet the two agree to 1.1e-13 and
  9.3e-14 Ry (bound 1e-10 Ry since the review, see the last section). Forming `A^H A` and
  taking its inverse root disagreed by 5.6e-8 Ry, because that route loses eps times the
  square of the condition number. `A` has a singular value of 7.8e-6 at k = (0, 2/3, 1/3),
  and one below 1e-3 at 12 of the 27 points. This is not a crossing at a mesh point (bands
  8 and 9 are 0.33 eV apart there): the eight lowest bands, taken by index, do not carry
  one combination of the hybrids at those points. So this set is an identity between two
  routes on the same states, and its block should not be read as a crystal field. An SVD
  reference agrees bit for bit, so it could not fail.
- **The same on FeO** (D22, from `run_onsite.py`). The difference is 7e-14 to 4.5e-12 eV
  in the ordered state under `nosym`, where the smallest singular value of `A` is 1e-7 to
  3e-7. It is 1.8e-11 to 1.5e-9 eV where that singular value is 2e-10 to 1e-9. That
  happens at Gamma, where an Fe 4s state lies inside bands 3 to 18. Locally at 2x2x2 the
  polar route gives 7e-11 and 1e-10 eV, and an SVD gives 4e-15 eV. The Wannier states of
  FeO match the SCF's to 3.8e-6 Ry in both channels.
- **A site in another cell** gives the same block as `Si:sp3` to 1.0e-12 eV. An atom
  with no function is refused by name. With the s of one atom at the origin and its p one
  cell away, the block equals the one of `s;p` together (bound 1e-9 eV). So the s-p
  elements are read at `R = t_m - t_n`, and that branch is tested.
- The existing Wannier files pass, each alone with `-m "not slow"`: `test_wannier.py` 21,
  `test_wannier_auto.py` 16, `test_wannier_sitesym.py` 23, `test_wannier_scdm.py` 8,
  `test_wannier_projection_units.py` 3. Because of the refactor of `harmonic_rotations`,
  `test_orbital_basis.py` (25) and `test_facade_documentation.py` (6) pass too.

## The measurement that chooses the recipe

The cell is FeO of Stage 1.0: ultrasoft, U = 4.3 eV, a 4x4x4 mesh. Each Wannier set holds
Fe d and O p for each channel, from `num_bands = 24`, with the outer window starting
15 eV below E_F, which leaves out the O 2s bands. "proj" is projection only
(`num_iter = dis_num_iter = 0`). "min" is minimised (`num_iter = 200`,
`dis_num_iter = 400`). "sym" imposes the site symmetry and "free" does not.

The residual is `max_g |D_g h D_g^T - h|` over the 12 site operations, through `rotated`.
It is taken in eV, as the largest over both channels and both Fe. The SCF of the a1g state
ran under its seed's group (12 operations). Its energy is the Stage 1.0 number to 1e-9 Ry
(-174.573027534 Ry).

### The a1g state (seed b, the ground state)

| recipe | proj, sym | proj, free | min, sym | min, free | eta_2 off the mesh (proj, min) |
|---|---|---|---|---|---|
| d + p, frozen to E_F + 2 eV, sites as given | refused | 4.2e-3 (majority Fe), 4.1e-2 (minority) | refused | 1.3e-2 to 0.77 | 0.18, 0.20 to 0.23 eV |
| d + p, frozen to E_F + 0.5 eV, sites as given | 1.7e-10 | 7.8e-10 | 2.0e-12 | 6.0e-3, 5.4e-2 | 0.20 to 0.22, 0.18 to 0.22 eV |
| d + p, frozen to E_F + 0.5 eV, nearest images | 1.7e-10 | 7.8e-10 | 2.0e-12 | 4.3e-3, 3.6e-2 | 0.087, 0.054 eV |
| **s + d + p, frozen to E_F + 2 eV, nearest images** | **1.4e-10** | **2.8e-10** | **4.8e-12** | **2.2e-2, 2.1e-2** | **0.0135, 0.0134 eV** |

What each row says:

- **Frozen to E_F + 2 eV without Fe s, the symmetric route refuses** at Gamma. The reason
  it gives is that the frozen set carries an irrep the trial orbitals do not (rank 14 of
  15). An Fe 4s state lies below E_F + 2 eV there. The free route takes it into the d + p
  set without a word, and the d blocks then break D3d by 4 to 41 meV even with no
  minimisation. Under D3d the symmetric route caught it. **Under a smaller group it does
  not**: the ordered state with its 4 operations ran the same d + p set frozen to
  E_F + 2 eV with no refusal (`onsite_c_sym_k4_f2`). So the symmetric route is a guard
  only where the group is large enough to separate the irreps, and a null from it is not
  a pass.
- **The trial site matters through Wannier90's spread formula.** With `O:p` the second O
  is at (3/4, 3/4, 3/4). Its three p functions then have a spread of 24.4 A^2 (at 4x4x4)
  against 0.89 A^2 for the first O, with Omega_D = 70 A^2 and a centre at an image of Fe2.
  At (-1/4, -1/4, 3/4), the image nearest the origin, it is 0.89 A^2. The cause is that
  Im ln M wraps for a centre far from the origin. `wannier90.x` on our matrices prints the
  same spreads (6.604 and 0.727 A^2 at 2x2x2, Omega_D 46.979 in both codes), so this is
  Wannier90's behaviour, not a defect of the port. It changes the centres, so it changes
  `use_ws_distance` and the interpolation. At E_F + 0.5 eV, eta_2 falls from 0.20 to
  0.087 eV with the nearest images, and the spread objective of the minimisation is then
  the right one. The onsite block of a projection-only set does not depend on it: rounds 2
  and 3 give the same blocks to 7e-15 eV. The minimised blocks move by 15 to 32 meV.
- **Projection only keeps the representation, with or without the group** (1e-10 eV and
  below). A free minimisation breaks it by 4 to 54 meV. With the group imposed it keeps it
  (5e-12 eV). It also moves the levels by up to 0.25 eV (the majority A1g level, 6.472 to
  6.721 eV).
- **Fe s makes the frozen window possible up to E_F + 2 eV.** eta_2 then falls to
  0.0135 eV (5e-3 eV at mesh points), against 0.087 eV with the window stopped in the gap.
  Between d + p frozen to E_F + 0.5 eV and s + d + p frozen to E_F + 2 eV the d block moves
  by 0.027 eV (majority Fe) and 0.131 eV (minority Fe). That holds the Fe s functions and
  the change of the window together, and no pair of runs separates the two. It is the size
  of the recipe dependence of these levels.

**The degeneracies against Stage 1a.** In the recommended recipe the levels are as
follows. The majority Fe has 4.8911 twice, 6.0405 twice and 6.4720 (A1g) eV. The minority
Fe has 8.8561 (A1g, the occupied a1g electron), 12.1883 twice and 12.9335 twice eV. So the
pattern is A1g + 2Eg, the multiplets of Stage 1a (compared through the vectors of
`notes/spin-orbital/stage1/orbitals.npz`, Stage 1.0's, not through `OrbitalBasis`), and each doublet is degenerate to 3.1e-10
eV. The block of the Stage 1 a1g vector with the other four functions is below 2.2e-10
eV, so the singlet is that vector. The two Eg copies mix through a block whose two
singular values are equal (0.2894 and 0.2894 eV majority, 0.3654 and 0.3654 eV minority),
which symmetry allows. So the doublets of `h` are mixtures of eg' and eg, and the
comparison with Stage 1 is made on blocks, not on eigenvectors (rule D4). Fe1 in one
channel equals Fe2 in the other to 1.9e-5 eV, as the antiferromagnetic order requires.

### The ordered state (seed c)

The ordered state was run twice: under `nosym` (60 iterations, -174.572704802 Ry), and
under its seed's group of 4 operations (42 iterations, the same energy to 1e-9 Ry). The
recipe is d + p, frozen to E_F + 0.5 eV, at the nearest images.

- **The block keeps the 4-operation group and breaks D3d.** Under its own group the
  residual is 3e-10 eV (proj) and 2e-5 eV (`nosym`, proj, with no group imposed). Under
  the 12 operations of D3d it is 0.99 eV for the majority Fe and 2.59 eV for the minority
  Fe.
- **Where the order sits.** The minority block in the trigonal basis (a1g, eg'+, eg'-,
  eg+, eg-) has these diagonal entries: a1g 12.166, eg'+ 9.376, eg'- 12.674, eg+ 12.665
  and eg- 12.604 eV. The a1g-eg'+ element is +1.327 eV, and the blocks between the copies
  are -0.072 (eg'+, eg+) and -0.332 eV (eg'-, eg-). So the eg' doublet is split by 3.30 eV
  and mixed with a1g. The lowest level, 8.845 eV, is about -0.37 a1g + 0.93 eg'+, the
  form of the occupied orbital that Stage 1 found in `ns` (-0.437 a1g + 0.897 eg'+). The
  majority block has the eg' pair at 4.952 and 6.208 eV (split by 1.26 eV) and an
  a1g-eg'+ element of -0.509 eV.
- **The empty minority levels stay nearly paired**: 12.306 and 12.313, then 12.973 and
  13.050 eV (7 and 78 meV). The order shows in the occupied orbital and in its mixing with
  a1g, more than in the empty levels.
- The minimisation of this state did not reach `conv_tol` in 200 steps. It still keeps
  the 4-operation group to 2e-10 eV.
- **With the recommended recipe** (Fe s + d and O p, frozen to E_F + 2 eV, nearest images,
  `onsite_c_sym_k4_f2_fes`), the same state gives eta_2 = 0.0140 eV (projection only) and
  0.0126 eV (minimised). The block keeps the 4 operations to 3e-10 eV and breaks D3d by
  1.0 and 2.4 eV. The minority block reads a1g 11.998, eg'+ 9.372, eg'- 12.486, eg+ 12.659
  and eg- 12.596 eV, with the a1g-eg'+ element +1.254 eV. Its levels are 8.868, then 12.182
  and 12.188, then 12.900 and 12.972 eV. So the picture is the one above, and the levels
  move by up to 0.128 eV against d + p. Fe1 in one channel equals Fe2 in the other to
  3.2e-5 eV. Here the minimisation converged.

## The recommended recipe

For an onsite block that is read as a crystal field, and for Stage 5. It was measured on
both orbital states, the a1g state (b) and the ordered state (c):

```python
ef = result.fermi_energy * RY_TO_EV
w = calc.get_wannier(18, ["Fe1:s;d", "Fe2:s;d", "O:p"],
                     spin=s, num_bands=24, dis_win=(ef - 15.0, None),
                     dis_froz=(ef - 15.0, ef + 2.0),
                     engine_options=dict(num_iter=0, dis_num_iter=0, guiding_centres=True))
block = w.onsite(2)                      # Fe1, s and d; .rotated(frame) for local axes
```

- **Projection only.** It keeps the site representation with or without the group. It
  gives the same trial orbitals in both channels, which Stage 5 needs. A minimisation
  turns the two channels apart, and without the group it breaks the site symmetry by
  tens of meV.
- **`guiding_centres=True`.** A trial site far from the origin otherwise puts the
  centres at the wrong image, and the spreads, `use_ws_distance` and any minimisation are
  wrong, in Wannier90 as here. The guiding centres take the branch of Im ln M around each
  trial site. On FeO with the sites as given and the site symmetry on, they give the
  spreads of the sites moved by hand to 3e-13 A^2, the same d blocks to 9e-15 eV and the
  same eta_2 (0.0135 eV), where the same sites without them give 0.233 and 0.197 eV and a
  spread of 24.25 A^2 (`onsite_b_sym_k4_f2_fes_given_guide`, `_given`). Moving the sites
  to their images nearest the origin is the other cure, but it is not sufficient on a
  coarse mesh: what must hold is |b . tau| < pi for every neighbour b, and the run now
  warns when it does not.
- **The metal's s functions beside its d, and the ligand p**, so that the frozen window
  can reach E_F + 2 eV without freezing a state the set cannot carry. The outer window
  starts above the ligand s bands. This departs from the d + p of the plan's Stage 5. The cost is two
  functions per metal, and the gain is eta_2 = 0.0135 eV against 0.087 eV with d + p
  frozen in the gap. The exchange field of Stage 5 then has an s block too.
- **Leave the site symmetry on** (the default imposes it whenever the SCF has a group). It
  costs nothing here. For the projection-only recipe it buys a factor of two on the
  largest residual (1.4e-10 eV with the group, 2.8e-10 eV without), and 1e-12 eV only on
  the majority atom and on minimised sets. Under D3d it also refused a frozen set the trial orbitals cannot carry, which the free route accepted
  silently; under the 4 operations of the ordered state it did not. So in a state of
  reduced symmetry the Fe s functions (or a frozen window that stops in the gap) are
  required by construction, not checked by anything.

The levels of the block depend on the recipe by 0.03 to 0.25 eV (Fe s, minimisation).
A model built on them should state the recipe beside them.

## The Slater integrals

`hubbard_slater = 'yukawa'` computes them from the all-electron partial wave, which only a
PAW dataset carries. For the ultrasoft FeO of the tests it refuses by name. That refusal
already has a test (`tests/unit/test_hubbard_slater.py`). The tests hold no scalar PAW
file for Fe or Ni: the only Ni PAW file is fully relativistic, and a run without
spin-orbit coupling refuses it. Two forms work, measured here:

```python
from defuqumat.hubbard.yukawa import manifold_radial, screening_length, slater_set
r = manifold_radial(read_upf("Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF"), 3, 2)
F = slater_set(r, 2, screening_length(r, 6.0 / RY_TO_EV))     # Ry: F0 6.000, F2 8.624, F4 6.296 eV
F = [s for s in calc.calculation.hubbard.species if s is not None][0].slater   # from a run's setup
```

The second form is a one-liner beside the onsite block, for a run with a scalar PAW
dataset and `hubbard_slater = 'yukawa'`. It was checked on a scalar PAW d-shell dataset of
the tests (U = 3 eV: F0 3.000, F2 5.264, F4 4.188 eV).

## Files

- `run_onsite.py`: the harness. Its options are `b sym`, `c sym`, `c nosym`, `--froz`,
  `--fes` and `--sites given`. Its outputs are `onsite_<state>_<mode>_k4_f<froz>[_fes].json`
  and `.npz`, with their logs. The `_f2` files without `_fes` are round 1 (sites as
  given, the `A^H A` reference that gave NaN at a near-singular `A`).
  `onsite_b_sym_k4_f0.5` is round 3 (nearest images), and so are `onsite_c_*_k4_f0.5`
  and `onsite_b_sym_k4_f2_fes`. Round 2 (sites as given, frozen to E_F + 0.5 eV) had
  the same name for the a1g state; its files are in commit `853f6e14`.
- `summarize.py`: prints the tables from the JSON files.
- Everything on FeO ran on D22 through `slot.sh`, one thread per run, at most three at a
  time. The silicon checks and the 2x2x2 probes ran here under `py1.sh`.

## Slow file, not run

`tests/regression/test_wannier_onsite_feo.py` asserts the recommended recipe (since the
review, with `guiding_centres=True` and the sites as given) on the a1g state: the residual and the doublets below 1e-6 eV, with and without the group; the a1g
singlet; the antiferromagnetic partner below 2e-4 eV; eta_2 below 0.03 eV. It makes one
SCF and five Wannier runs. It was not run through pytest, by the rule on slow tests. The
same calls ran in `run_onsite.py b sym --fes --froz 2.0`. The assertions on arrays (the
doublets, the a1g singlet, the partner) were called on the saved blocks of that run with
no SCF, and they hold: 3.1e-10, 2.2e-10 and 1.9e-5 eV. The residual through `rotated` and
the band distance ran in the harness, not as assertions.

## What is open

- `_wsvec.dat` is not written, so a reader of our `_hr.dat` alone interpolates without
  `use_ws_distance`, as with Wannier90's own `_hr.dat`.
- `guiding_centres` was measured on FeO with projection only. Together with a
  minimisation it was not run on FeO.
- `rotated` refuses spinors. The spinor form needs an SU(2) matrix beside `D`.
- `onsite` takes one channel per call. Stage 5 builds `H_up - H_dn` from two calls with
  the same projections.
- The fast test takes its band distance at 3x3x3 (0.19 eV), where the mesh dominates.
  The FeO number (0.0135 eV) is only in the slow file and in the harness.

## After the review

A second model read the code (`REVIEW.md`, with `review_checks/`). It found the main path
right and ten points at the edges. This is what was done with each, on the coordinator's
instructions.

1. **`onsite(-1)` returned the functions on no atom under the last atom's name.** An index
   that is not an atom of the cell (negative, too large, or not an integer) is now refused
   by name, before the comparison. The test fires it for -1 and for 5, and still fires
   "no Wannier function ... on atom 0" for a set of bond-centred functions, whose atoms
   are all -1.
2. **`rotated` sorted the shells by `l` and kept `indices`.** The shells now keep the place
   of their first function in the input, inside each radial part. So `"X:d"` then `"X:s"`
   comes back unchanged from the identity frame (a new test, which read 5.2 before). The
   docstrings say that `indices` of a rotated block names the functions it is made from,
   not the rows.
3. **Guards that no test fired.** Each now fires in a fast test: "not a whole shell" (five
   d functions with `dz2` taken twice), the spinor refusal of `rotated`, a frame that is
   not orthonormal, a frame of the wrong shape, the SCDM refusal of `onsite`, and the
   `F12.6` refusal of `write_hr` (new). `_FIT_TOL` is deleted, since every Wannier90
   function has l <= 3 and the fit cannot miss. The refusal "R not among the R-vectors"
   is gone too: see point 6.
4. **No test read `angular` of a rotated block.** A new test takes d functions in a
   trigonal frame, where `angular` is not diagonal. It checks that `c.T @ h @ c` equals the
   block on the code's harmonics built by quadrature, with the two minus signs written in
   the test, below 1e-12. It checks that `c @ h @ c.T` misses by more than 0.1, and that
   the same block comes out of a rotated block's `angular`.
5. **Two channels with `"auto"` can keep different orbitals.** `WannierFunctions.
   same_functions_as(other)` compares the two lists function by function (atom, cell,
   `l`, `mr`, frame, radial part, site) and refuses with the first that differs. At
   `nspin = 2` with `"auto"` and a semicore candidate under `semicore = "auto"`, the run
   warns that the cut was decided on this channel alone. Tested: projection lines and
   `"auto"` on the silicon magnet give the same lists in both channels, and two different
   lists are refused. The `"auto"` path of `onsite` (labels `3S:s`, `3P:pz`, the prefix
   kept by `rotated`) now has a fast test.
6. **A vector between two sites of one atom was looked up exactly.** It is now read modulo
   the mesh. The hoppings are the discrete transform `(1/N_k) sum_k e^{-ik.R} H(k)`, which
   is periodic in R with the supercell, so every image holds the same number, and it is
   the onsite element of the functions as the mesh defines them. Tested: the p of an atom
   two cells away on a mesh of 3 (R = -2 a1, not a Wigner-Seitz vector) gives the block of
   `s;p` together, below 1e-9 eV.
7. **The Loewdin bound.** It is now 1e-10 Ry. The measured value is 1.1e-13 Ry; two
   algorithms for one polar factor agree to about eps / sigma_min = 2.8e-11 per point
   and 5e-13 Ry after the mean; and a wrong block reads 0.1 Ry. The small singular value
   is explained in the checks above (12 of the 27 points, not a crossing), and in the
   docstring of `_polar`.
8. **The other-channel bound.** `ETA_BOUND = 0.25` eV against 0.191 and 0.190 eV
   measured (30 per cent above). `CROSS_BOUND = 0.27` eV against 0.362 and 0.346 eV
   (22 per cent below). The sharp form is added on the mesh: the interpolated bands are
   within 1e-3 eV of their own channel's SCF (2.8e-5 and 4.3e-5 eV measured by the
   review) and more than 0.1 eV from the other one (0.35 eV).
9. **Labels.** A spinor component now ends in `(u)` or `(d)`. Two hydrogenic shells of one
   `l` still share a name, and `radial` tells them apart (in the docstring). The `d` part
   in the harness and the slow file is picked on the name after the colon, so it works on
   pseudo-atomic labels.
10. **Smaller points.** `write_hr` refuses a value that does not fit `F12.6`. A fast test
    writes Wannier90's own file back and checks that the text is the same from the second
    line on. The docstring of `OnsiteBlock` gives the side of `angular` and its two
    conditions (one radial part per `l`; `ns` is the transpose, so a complex block is
    compared transposed). `_standard` is cached. The 1e-5 tolerance in crystal
    coordinates for a site on an atom is left as it is: a hexagonal site typed to four
    decimals is on no atom, and `onsite` then says the atom has no function.

**A trial site far from the origin** (the coordinator's decision: warn, and name
`guiding_centres` if it works on FeO). `run_wannier` now warns when `|b . tau|` reaches pi
for a neighbour b of the mesh and `guiding_centres` is off, and it names
`engine_options=dict(guiding_centres=True)` as the cure. On the FeO sites the threshold
separates cleanly: every site that went wrong has `max |b . tau|` between 1.125 pi and
2.25 pi, and every site that worked is at 0.75 pi or below. On D22, with FeO in the a1g
state, the sites as given (`Fe1:s;d`, `Fe2:s;d`, `O:p`), projection only and the site
symmetry on (12 operations), `guiding_centres=True` gives the spreads of the sites moved
by hand to 3e-13 A^2, the same d blocks to 9e-15 eV, and eta_2 = 0.0135 eV in both
channels. Without it the same run gives 0.233 and 0.197 eV and a spread of 24.25 A^2. So
the recipe now uses it, with the sites as given. In the existing fast files the warning
fires once, in `test_wannier_sitesym.py::test_the_default_falls_back_to_the_free_run_and_says_why[rank, the free bands]`,
whose trial sites at 0.5 and 0.75 are far on its mesh. That test passes as before.

**R2, R4 and R5** are corrected above. Site symmetry buys a factor of two on the
projection-only residual (1.4e-10 against 2.8e-10 eV), not 1e-12. The 0.027 and 0.131 eV
shift holds Fe s and the window together. The eta_2 range of the minimised sets in
round 2 is 0.18 to 0.22 eV. The partner differences of the two `_fes` runs (1.94e-5 and
3.19e-5 eV) were computed from their saved blocks, since the harness saved its JSON
before computing them; it now saves after.

**Tests after the review**, each file alone with `-m "not slow"`:
`test_wannier_onsite.py` 17 passed (72 s, no test above 25 s with its fixture),
`test_wannier.py` 21, `test_wannier_auto.py` 16, `test_wannier_sitesym.py` 23,
`test_wannier_scdm.py` 8, `test_wannier_projection_units.py` 3. The slow file
`tests/regression/test_wannier_onsite_feo.py` now uses `guiding_centres` and the sites
as given. It was not run.
