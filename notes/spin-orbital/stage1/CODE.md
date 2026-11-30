# Stage 1, the code (2026-11-30)

This note records the code of Stage 1 of `plans/spin-orbital-model.md` (pieces 1a to 1e),
written to the specification S1 to S9 of `CONVENTIONS.md`. It says what each new name does,
which guard fires and where, the number of each check, and what is left. The commits are
`f588df2f` (1a to 1e) and `c285f398` (the blocks between multiplets, the report of a broken
symmetry, the SCF-level checks), with the slow test and this note after them.

## What each new name does

- **`OrbitalBasis`** (`defuqumat/hubbard/orbitals.py`). A frozen object with the multiplets of
  every correlated site, the vectors of each multiplet, and `O_g` of every doublet for every
  operation and site.
  - `OrbitalBasis.build(system, {atom: l}, reference, gap=1e-3, group=None)` takes a `System`.
    `OrbitalBasis.from_calculation(calc, ns=..., reference=...)` reads the atoms and `l` from
    the `HUBBARD` card, and takes the spin sum of a stated `ns` as the reference (S3).
  - The group is `system.symmetry_group(parent=True)` (S1). The reference is averaged over
    it, and the norm the average removed is kept in `reference_residual`.
  - The multiplets come from the symmetrised class sums of the site's own `D` matrices (S2).
    `Multiplet` carries the part (the representation), the copy, the number of copies, the
    dimension, the kind (`'real'` or `'conjugate pair'`) and the reference eigenvalue.
  - The parts are found at one site of each orbit and carried to the others by `D_g P D_g^T`,
    so the index of a multiplet is the same on every site of an orbit. The constructor checks
    this for every operation.
  - The vectors of a doublet follow S4. `frames[atom]` holds the named reflection and the
    named rotation, with their axes. `g_l[atom]` holds `<L . n_g0> / tau^y` per doublet.
  - Methods: `doublets`, `doublet_vectors`, `pseudospin` (S6), `operation` and `turn` (S5),
    `transform_tau` (S7), `has_circle(atom, doublet, group=None)`, `fillings`,
    `between_copies` and `blocks`.
- **`orbital_order(ns, setup, basis)`** and **`SCFResult.orbital_order(basis)`**. They give
  `{atom: {channel: ChannelOrder}}`, with the channels along the atom's own axis:
  `majority`/`minority`, or `each` at `nspin = 1`. A `ChannelOrder` holds the fillings, `tau`
  and `theta` per doublet, `between_copies` (norms) and `blocks`.
  - `blocks[(k1, k2)]` is the block itself between any two multiplets. It was added after the
    Stage 1.0 record: there the two ordered states (c) and (d) have the same `tau` and differ
    only in the sign of the element between a1g and `a` of the t2g-derived doublet.
  - The a1g vector of the basis is `-(xy+yz+zx)/sqrt3`, the opposite sign of the record's, so
    that element reads +0.342 for (c) and -0.396 for (d). The record has -0.342 and +0.396.
  - `theta` is `None` below `THETA_THRESHOLD = 1e-3`, and `tau^y` is set to 0 for a collinear
    `ns`.
- **`tensor_moments(ns, setup)`** (`tensormoments.py`) and **`SCFResult.tensor_moments`**.
  They work for collinear and spinor runs, with the layout of S6.
  - The module docstring now says that a collinear matrix carries `p = 1` at even `k`, and
    gives the signs of `w(0 1 1)` and `w(1 0 1)`.
  - The key `(2, 0, 0)` of `MomentLabel.NAMES` is now `(2, 0, 2)`. A grep found no other use
    of the old key.
- **Seeds.**
  - `seed_occupations` also takes `(majority, minority, vectors)`, with `vectors` an
    orthonormal `(ldim, norb)` set.
  - `ns_block_from_orbitals(vectors, fillings)` (`occupations.py`) is the one place where the
    orbital transpose `conj(v) v^T` is written.
  - `doublet_seed(basis, atom, doublet, theta, phi)` gives the seed vector.
  - `complete_orbitals(v)` completes a set to the whole shell.
- **The group of a seed.**
  - `seed_operations(calc, ns, threshold=1e-6)` keeps the operations of the parent group with
    `||g n0 - n0|| <= threshold` and returns them as keys. A key holds the crystal rotation,
    the folded translation, `t_rev` and the spin flip.
  - `System.with_kept_operations(keys)` adds a static field `kept_operations`, which filters
    `symmetry_group()` and `_respin_kpoints` as `turning_moments` does. It also rebuilds the
    k-points. `symmetry_group(parent=True)` gives the group without the filter.
  - `Calculator.with_seed_group(ns, threshold)` returns a new calculator through `_derived`.
    No converged seed crosses to it.
  - `NsSymmetry.images(ns)` applies one operation to a whole `ns`. It shares the gather, the
    channel swap and the `t_rev` transpose with `_spatial_average` through `_gathered`. The
    einsum of the average is unchanged.
  - `seed_residual(calc, ns)` is the largest per-atom norm that `finish_occupation_matrix`
    removes.
  - `broken_symmetry(calc, ns)` reads the `ns` of a `nosym` run under the kept group.
- **`SCFResult.ns_distance_from_start`** and **`ns_distances`**. When `starting_ns` reaches
  `run_scf` (given directly, through `starting_from`, at a scan point or at a checkpoint
  resume), a host copy is taken where the matrix enters. The per-atom Frobenius distance is
  set on the result, and it is `None` on a cold start. A checkpoint drops the field
  (`_DROPPED`). On the Newton path the field is the final `ns`, since the mixing loop takes
  over the residual solver's `ns_state` and ends with it.

## The guards, and where they fire

| guard | where | test |
|---|---|---|
| two copies of one representation closer than `gap` | `orbitals._site_multiplets` | `test_two_copies_closer_than_the_gap_are_refused` |
| a repeated representation and no reference | the same | the same |
| a pseudospin of a multiplet that is not a doublet | `OrbitalBasis.doublet_vectors` (also `doublet_seed`) | `test_a_pseudospin_of_a_multiplet_that_is_not_a_doublet_is_refused` |
| a reference that is not invariant (degeneracy, transport, `O_g` off orthogonal) | `_site_multiplets`, `build` | not shown to fire: the average makes any reference invariant |
| no operation that names the sense of the doublets | `_name_vectors` | not met on D3d, C3v, D4h, D3h |
| a complex orbital in a collinear run, `seed_occupations` | `seed_occupations` (on the imaginary part of the block, above 1e-12) | `test_a_complex_seed_in_a_collinear_run_is_refused_at_both_doors` |
| the same, at `run_scf` | `driver._real_collinear_ns`, before the shape check of `starting_ns` (it covers `starting_from` too) | the same test, through `run_scf` itself |
| a seed that the group in force does not keep | `driver._warn_if_the_ns_seed_is_not_symmetric`, before iteration 1, above `NS_SEED_RESIDUAL = 1e-3` | `test_a_seed_that_the_group_does_not_keep_warns_and_its_group_keeps_it` |
| kept operations on a `nosym` system | `System.with_kept_operations` | the same test |

The warning names `with_seed_group`. That does not cure the Kramers average of a
nonmagnetic spinor run, which takes the part of `tau^y` that is even in spin out of any seed.
CONVENTIONS.md (v) already says this, and the message does not repeat it.

## The numbers of the checks (`tests/unit/test_orbital_basis.py`, 23 tests)

- **The sign of `tau^y`** (tetragonal Co, D4h). `(|xz> + i|yz>)/sqrt2` in spin up goes
  through the spinor `occupation_matrix`. It gives `tau = (0, +1, 0)`, `<L_z> = +1` and
  `g_L = +1`, and `w(1 0 1)_0 = -1/sqrt20`, all to 1e-12. The same state through the
  collinear `occupation_matrix` gives a real `ns` with `tau^y = 0`, and `theta` is `None`.
- **`tau^z`, `tau^x` against the quadrupole** (the eg-derived doublet of FeO). A Gauss-Legendre
  quadrature of `|psi|^2` on the sphere gives `(<3z^2-1>, -sqrt3 <x^2-y^2>)`. Normalised, this
  is `(tau^z, tau^x)` to 1e-10 at nine angles, and the radius is constant to 1e-12. So
  `tau^z = +1` is elongated along z, and `tau^x = +1` has more weight along y than along x.
- **`O_g` against the orbital turned in space**. `psi(R^-1 r)` is projected on the harmonics
  by quadrature, with no D matrix, for the 12 operations of FeO, both doublets and a complex
  orbital. It agrees with `transform_tau` to 1e-12. With `R` in place of `R^-1` the test fails.
- **`O_g` against the images of `NsSymmetry`**, on a random `ns`, for every operation, site,
  channel and doublet:

  | cell | group | worst error of S7 | wrong laws of (ii) |
  |---|---|---|---|
  | FeO | 12 operations | 1.3e-13 | not separable: the matrix is collinear |
  | hcp Co | 24 operations, site D3h | 1.5e-13 | not separable: the matrix is collinear |
  | pair, spinor, moments along +-[111] | 12 operations, 6 with `t_rev` | 7.4e-15 | 5.84 and 5.84 |
  | pair, collinear, `use_spinflip` | 12 operations, 6 flipped | 8.3e-14 | not separable |

  The mean of `images` against `apply` is 2.2e-15.
- **The multiplets of FeO** with the cubic reference. They are A1g + 2Eg, with the vectors of
  CONVENTIONS.md (iii) to 1e-12. The named reflection is the twofold axis [1-10] and the named
  rotation is the threefold rotation counterclockwise about [111]. `alpha = +120` degrees on
  both pairs, `g_L = (-1, 0)`, and `det O` is +1 on E, i and the four threefold operations
  and -1 on the six reflections. The norm removed by the average is 2.7e-15.
- **The round-off stability.** With `X_cubic +- 1e-5 T`, where `T` is `P2(n . r)` about
  [111], `b` of the upper copy moves by 3.3e-6, and the `tau` of a fixed state moves by less
  than 1e-4.
- **hcp Co (D3h).** E'' = (xz, yz) and E' = (x2-y2, xy) are named by S3 about z (the proper
  part turns by 60 degrees), with `g_L = (1, 2)` and a circle on each. This is the first run
  of the naming rule on a hexagonal site, and it met no tie.
- **The tetragonal site** has `(a, b)` = code indices (1, 2) and no circle: the fourfold axis
  turns `theta` by 180 degrees.
- **The group of a seed.** The minority electron in `d_z2` on both irons gives a residual of
  0.707 under the 12 operations, and the warning fires. Four operations keep the seed (E, i,
  the twofold axis [1-10] and its mirror). The k-set grows from 4 to 6 points, and the
  residual under the kept group is 0. The basis of the child equals the parent's to 1e-14,
  and no doublet has a circle under the kept group. The eg'+ seed of the record also keeps 4
  operations, with a residual of 0.707.
- **The distance of a warm start** (AlAs with a U, `nspin = 1`). It is `None` on a cold
  start, below 1e-4 on a restart from the converged `ns`, larger for a pushed start, and
  equal to the norm of the difference to 1e-12.
- **The distance from a raw seed** (from the saved arrays of the record, read only, at
  2x2x2). It is not a test of whether a run stayed in its solution:

  | run | distance per iron |
  |---|---|
  | (a), no seed | 0.569 |
  | (b), a1g, stayed | 0.439 |
  | (c), eg'+, stayed | 0.729 |
  | (d), 3z2-r2, left | 1.247 |

  The field comment says so. The orbital order tells (c) from (d): both have
  `tau_z` = 0.706 and 0.687 with `tau_x = 0`, the block between the copies is 0.031 and
  0.014, and the a1g-eg' element is +0.342 against -0.396 in the sign of this basis.

## The SCF-level checks (D22, commit `c285f398`)

The runs were made on FeO of the guide at 2x2x2 with `conv_thr = 1e-9`, on one core each
through `slot.sh`. The functions are `tests/regression/orbital_seed_checks.py`, and the
script is `code_checks/run_seed_scf.py`.

| run | E (Ry) | iterations | nsym, nk | time |
|---|---|---|---|---|
| c, eg'+ under `nosym` | -174.5336367066 | 27 | 1, 8 | 34 s |
| c3, the image of the seed under C3 about [111], `nosym` | -174.5336367070 | 28 | 1, 8 | 58 s |
| kept, the seed of c under the group that keeps it | -174.5336367064 | 27 | 4, 6 | 40 s |

- Run c reproduces the record's -174.533636707 to 4.2e-10 Ry.
- **Two seeds related by a site operation.** The image seed is built by the cyclic
  permutation of the Cartesian d functions, with no D matrix.
  - The energies agree to 4.1e-10 Ry.
  - `O_g` of the rotation has `det = +1` and `alpha = 120` degrees. `theta` of the t2g pair is
    2.4e-5 rad for c and -120 degrees, that is 240 degrees, for c3, to 4.8e-6 rad.
  - The law of S7 holds to 7.8e-5 on both channels and both irons.
  - The whole `ns` of c3 equals the image under C3 of the `ns` of c to 9.7e-5.
- **The group of the seed against `nosym`.**
  - The seeded run on 4 operations reaches the `nosym` energy to 1.6e-10 Ry and its `ns` to
    9.5e-5.
  - The residual of the converged `nosym` `ns` under the kept group is 1.4e-5, so the verdict
    is "the state keeps the group of its seed".
  - The report fires on a synthetic case: the C3 image of that `ns` has a residual of 0.604,
    and the verdict there is "the state broke more symmetry than its seed".
- The slow file `tests/regression/test_orbital_seed_scf.py` asserts these numbers. Each bound
  is ten to twenty-five times the measured number. It was **not run through pytest**, because
  of the rule on slow tests. Its three test functions were called on the D22 outputs through
  `compare`, with no SCF, and all three passed.

## Tests run

All were run here through `py1.sh`, one file at a time, with `-m "not slow"`:

| file | passed |
|---|---|
| `test_orbital_basis.py` | 23 |
| `test_hubbard_seed.py` | 6 |
| `test_tensor_moments.py` | 19 |
| `test_hubbard_spinor.py` | 19 |
| `test_checkpoint.py` | 21 (3 slow deselected) |
| `test_checkpoint_scope.py` | 18 |
| `test_torque_wedge.py` | 7 |
| `test_rotating_moments.py` | 17 |

These are the slow files that the change touches, for the user to run:

- `tests/regression/test_orbital_seed_scf.py` (new);
- the slow tests of `tests/unit/test_checkpoint.py` (the field list changed);
- `tests/regression/test_spinor_hubbard_symmetry.py` (`NsSymmetry._spatial_average` was
  refactored around `_gathered`);
- the DFT+U tests of `tests/regression/test_anisotropy.py`.

The fast gate was not run.

## The trap check

The review walked the diff against the twelve items.

- **Rule D4.** Only projectors on eigenspaces are used. The vectors inside a triplet enter
  only traces and norms, and the docstring of `blocks` says that its entries between
  multiplets larger than two depend on the basis.
- **`abs` or a norm at a forced zero.** `theta` is gated by a threshold, and every norm is
  NumPy on the host, outside any differentiated path.
- **Index order.** The packed `ns` is read as `rho^T` everywhere. The checks go through
  `occupation_matrix` (the sign of `tau^y`, the seed), not through the seed helper read back.
- **The dtype literals** (`1j`, `complex`) are in host-side seed and read-out code. A seed
  enters `run_scf` through the precision policy, as before.
- **The k-set and the group.** The kept filter is applied in `symmetry_group()`,
  `_respin_kpoints`, `_recelled_kpoints` and `grid_symmetry` alike, so the wedge and the
  symmetrisation agree. The FFT grid is sized from the crystal group and does not move.

No real hit.

## What is left

- **`get_pdos(orbital_basis=...)` is not done.** It is not small: the projected density of
  states sums `|<phi_m|psi>|^2` channel by channel, completed over the wedge by the D matrices.
  A rotated orbital needs the cross terms `<phi_m|psi><psi|phi_m'>` per k-point and their
  completion on a reduced k-set, which is a change inside `projwfc/projections.py` and the
  wedge completion, not a read-out.
- **The five deliverables** (a number in `PLAN.md`, a README row, a guide section, a
  notebook, a timing or the statement that neither `pw.x` nor Elk has this) are not written.
  Neither reference code has an orbital pseudospin basis.
- **Not tested:** `OrbitalBasis.from_calculation` with `ns=` on a spinor result, a site with
  three copies of one representation, a shell of odd `l`, and a cubic site.
  `Calculator.with_seed_group` is not in `CHILDREN` of `test_checkpoint_scope.py`, because that
  parent has no U.
