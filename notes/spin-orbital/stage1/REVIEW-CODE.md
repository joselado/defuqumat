# Stage 1, the second read of the code (2026-11-30)

This note is the review of the Stage 1 code by a second model. The diff is
`git diff fef7481b..HEAD -- defuqumat tests` at `e576aeaf`. The review read the code against
`plans/spin-orbital-model.md` (1a to 1e) and against the specification S1 to S9 of
`CONVENTIONS.md`, and it computed the points it doubted. `CODE.md` was read only after the
findings were formed, and its claims are checked in the last section.

The conventions are implemented as specified. The index order of the packed `ns`, $O_g$, the
turn of $\theta$, the sign of $\tau^y$ and the class sums are right, each to round-off on a
check that could have failed. One bug was found, in the test that a kept set is a group: it
refuses the full group of hcp Co, of graphene and of trigonal Se, so `with_seed_group`
cannot be used on those cells. It fails loudly. Three other findings give a plausible wrong
reading with no error: a complex seed in a nonmagnetic spinor run that the new calculator
does not keep, the index of a copy that changes between two states of one cell, and the sign
of the block between a singlet and a doublet on sites related by an operation. The rest is
about tests that cannot see the defect they are named for.

## How the review was run

The scripts of the review ran no SCF, and no slow test was run. The scripts are in
`review_checks/`, each run from the worktree root as
`PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/review_checks/<script> $PWD`.
Each prints `defuqumat.__file__` first, and it was the worktree's. The fast tests of
`tests/unit/test_orbital_basis.py` and `tests/unit/test_hubbard_seed.py` were run once, 31
passed in 39 s (they hold the three short AlAs runs of the file).

The cells are those of the repository: FeO of the guide, hcp Co and the tetragonal Co of
`tests/data/qe/`, fcc Ni of `notes/qe-writer/inputs/ni-ldau-noncol.in`, and the toy cells
"pair" and "four" of `CONVENTIONS.md`. The recorded occupation matrices of the Stage 1.0
runs (`four_k2_{a,b,c,d}.npz`) were read, not recomputed.

## Findings, most severe first

The mark of each finding is in its title: bug, test that cannot fail, missing guard,
regression risk or nit.

### F1 (bug). The closure test refuses a true group when a translation is a third

The code is `defuqumat/hubbard/orbitals.py`: `_operation_key` (lines 759 to 763), `_compose`
(952 to 962) and `_require_closed` (965 to 974), reached from `seed_operations` (948) and so
from `Calculator.with_seed_group` (`calculator.py:3163`). Its docstring says that "with an
exact seed the stabiliser is always one", and the error says that the set "is not a group".

A key holds the translation rounded to six decimals, and `_compose` adds two rounded
translations and rounds again. With a translation of one third this gives
`0.333333 + 0.333333 = 0.666666`, and the group has `0.666667`. So the product is "not among
them", and the full group is refused. The composition law itself is right: a position moves
as $c' = cM + f$, so the product has $M_2M_1$ and $f_2M_1 + f_1$, which is how `atom_mapping`
applies an operation.

Measured (`a_closure_of_full_groups.py`, `a2_missing_products.py`, `e_hcp_seed_group.py`): of
292 cells of `tests/data/qe/`, the full group of 11 is refused. They are the four hcp Co
inputs and `graphene-monolayer.in` (24 operations, 192 of 576 products missing), the five
trigonal Se inputs (6 operations, 8 products missing) and `al-elph-nosym.in` (48 operations,
1376 missing). On hcp Co a product has the translation `(0, 1e-06, 0)` where the group has
`(0, 0, 0)`. End to end, on `co-hcp-anisotropy-sr.in` with `U Co-3d 3.0` and the run's own
`starting_ns()`, whose residual under the 24 operations is 1.0e-15, both `seed_operations`
and `Calculator.with_seed_group` raise "the 24 operations kept are not a group".

Suggested correction: do not compare rounded sums. Look the product up by its rotation and
its two flags, and accept it when its translation agrees with the stored one modulo 1 to the
tolerance of the symmetry search (`_POSITION_TOLERANCE = 1e-5`, the difference folded to
$[-1/2, 1/2)$). The same tolerance, not a rounding, should match `kept_operations` in
`System._keep_operations`.

### F2 (missing guard). `with_seed_group` does not keep a complex seed in a nonmagnetic spinor run

The code is `defuqumat/calculator.py:3143` to `3164`, `orbitals.seed_operations` (line 939,
which builds the average with `kramers=False`), and the message of
`driver._warn_if_the_ns_seed_is_not_symmetric` (`driver.py:1635` to `1646`). The docstring
promises "a calculator whose group keeps the starting occupation matrix `ns`", and the
warning says "build the calculator whose group keeps the seed with
`Calculator.with_seed_group(ns)`".

A nonmagnetic spinor run on a reduced k-set averages `ns` with its Kramers partner
(`driver.py:3774`). This average is not an operation of the group, so the kept set does not
see it, and the new calculator still has it. A seed with $\tau^y$ in the charge channel is
removed at the first iteration on the new calculator too. The warning then fires again and
names the same remedy.

Measured (`c_spinor_seed_and_kramers.py`): fcc Ni of `ni-ldau-noncol.in` with
`starting_magnetization = 0`, the orbital $(d_{xz} + i\,d_{yz})/\sqrt2$ filled in both spin
channels. The parent has 48 operations and `kramers = True`. `seed_operations` keeps 8. The
child has 8 operations, 14 k-points and `kramers = True`. The residual of the seed under the
child's average is 1.000 electrons, the warning fires on the child, and after the average
$\tau$ of both channels is $(0, 0, 0)$. `CODE.md` knows this ("that does not cure the Kramers
average") and leaves it to a sentence of `CONVENTIONS.md`, which a user does not read.

Suggested correction: `with_seed_group` ends with `seed_residual(child.calculation, ns)` and
refuses above the threshold. The refusal names the Kramers average and the two regimes that
keep such a seed: `nosym`, where the k-set is whole and the average is off, and `noinv`. The
warning takes a second sentence when `hubbard_symmetry.kramers` is set. It also prints
`calculation.symmetries.nsym`, which is not the count in force when only the Kramers average
acts.

### F3 (test that cannot fail). The test of the closure runs on a symmorphic group only

The test is `tests/unit/test_orbital_basis.py:601`,
`test_a_kept_set_that_is_not_a_group_is_refused`. FeO has no fractional translation, so the
translation half of `_compose` and the rounding of the keys are never exercised, and the test
gives the same result with any translation law. This is how F1 passed. The same file already
loads hcp Co (`HCP`), whose full group fails `_require_closed`.

Suggested correction: `_require_closed(_operation_keys(group))` on hcp Co and on
`se-trigonal.in`, and `seed_operations` on hcp Co with a U and the symmetric `starting_ns()`,
which must return 24 keys.

### F4 (missing guard). With a run's own `ns` as the reference, the index of a copy changes between states of one cell

The code is `orbitals.py`: `from_calculation` (427 to 455, the default for an `SCFResult`),
the order of the copies in `_site_multiplets` (647 to 668), and every reader of
`doublets(atom)[n]`. S3 orders the copies by the eigenvalue of the reference, lowest first,
and the code does this.

The default reference of `from_calculation(result)` is that result's `ns`. So two results of
the same cell get two bases, and the same index names different orbitals. Nothing in
`orbital_order` or in `ChannelOrder` says which basis a $\tau$ was read in.

Measured (`d_readout_of_the_record.py`, the recorded `ns` at 2x2x2): the overlap of the first
vector of copy 0 with `a` of the t2g-derived pair of the cubic reference is 0.994 for the a1g
state (b), and 0.105, $-0.072$ and 0.384 for (c), (d) and (a). So copy 0 is the t2g-derived
pair in (b) and the eg-derived pair in the three others. In (a) the copies are strongly mixed,
0.384 and 0.924 on the two cubic pairs. The average removes 0.697 and 0.744 electrons from
the reference of (c) and (d). This number is stored in `reference_residual` and reported
nowhere.

Suggested correction: a comparison between runs needs one stated basis. Either
`from_calculation(result)` asks for the reference by name, with no silent default, or
`ChannelOrder` carries the reference eigenvalue of each doublet and `orbital_order` warns when
`reference_residual` is large. An optional second key that orders the copies by a fixed
matrix (the cubic projector) would make the index a label.

### F5 (missing guard). The block between a singlet and a doublet has a sign per site, and the object does not store how it moves

The code is `orbitals.py`: `OrbitalBasis.blocks` (535 to 551), the sign of a singlet in
`_name_vectors` (734 to 736), and `operations` (400 to 415), which holds $O_g$ of the doublets
only. The docstring of `blocks` says that a block "transforms as `O1 N O2^T`, with the `O` of
each multiplet (`+-1` on a singlet)".

The $\pm1$ of a singlet is not stored and has no method. The sign rule of a singlet reads the
components at each site, so between two sites of one orbit the sign is whatever the rule
gives. The a1g-E element is the one number that separates the states (c) and (d) of the
record. With what the object holds it cannot be carried from one site to another.

Measured (`b_threefold_orbit_singlets_mirrorless.py`, the cell "four", 24 operations, 14 of
them with a permutation that is not an involution): the sign of the singlet is $-1$ on 48 of
the 96 pairs of an operation and a site, and $+1$ on every operation of a site group. The law
of the a1-E block holds to 6.7e-14 with that sign and fails by 9.16 without it. On FeO both
irons are kept by all operations, so the defect is not visible there.

No test asserts a block. `blocks` and a nonzero `between_copies` are read by no fast test,
and `order_summary` of `orbital_seed_checks.py` is called by no test. The read-out itself is
right on the record: $+0.342$ for (c) and $-0.396$ for (d), with $\tau_z = 0.706$ and $0.687$,
a block between the copies of 0.031 and 0.013, and 0.170 for (a).

Suggested correction: store the sign of every one-dimensional multiplet for every operation
and site beside `operations`, and give the blocks a law method as `transform_tau`. Add a fast
test on the recorded `ns` of (c) and (d) with the two signs, and the norm 0.170 of (a).

### F6 (bug in the rule S4, which the code follows). On a site with no mirror the origin of $\theta$ jumps by 120 degrees with a mixing of $10^{-6}$

The code is `orbitals.py:725` to `726`: the first vector is the column of "the first harmonic
whose column has a norm above 1e-6". S9 claims that the sense of a pair does not move with a
mixing of $10^{-5}$ in the reference. This holds for the sense. The first vector of a
mirrorless site is not covered by it.

The column of $d_{z^2}$ in the projector of the t2g-derived copy has a norm equal to the
mixing. So it is below the threshold for a pure cubic reference and above it for any
reference from a run, and the first vector changes to one related by the threefold axis.

Measured (the same script, the FeO site under its subgroup of order 6 with no reflection,
reference $X_{cubic} + \lambda T$): `a` is $(0, 0.8165, -0.4082, 0, 0.4082)$ for
$\lambda \le 10^{-7}$ and $(0, 0.4082, 0.4082, 0, 0.8165)$ for $\lambda \ge 10^{-5}$, a step of
0.816, and $\theta$ of a fixed state goes from $-1.146$ to $118.854$ degrees.

Suggested correction, tested in `g_guide_seed_and_first_vector.py`: take the column of the
largest norm, the first in harmonic order within 1e-8. The columns that a threefold axis
permutes have equal norms exactly, so the choice does not move. The step of `a` is then 0.000
from $\lambda = 10^{-8}$ to $10^{-3}$ for both copies, against 0.816 with the rule of the code.

### F7 (test that cannot fail). Checks whose null result cannot be told from a pass

- `test_a_seed_that_the_group_does_not_keep_warns_and_its_group_keeps_it` (line 554) calls the
  private `_warn_if_the_ns_seed_is_not_symmetric` directly. No test of the diff, fast or slow,
  shows that `run_scf` warns: the kind `full` of `orbital_seed_checks.run` is not among the
  three runs of the slow file, and `warned` of the kept run is not asserted. So the call at
  `driver.py:9433` is covered by no assertion of these files (read, not run). The same holds
  for "no warning" in the AlAs test (line 721, a comment only).
- The orbital seed of a spinor run, the only door for a seed with $\tau^y$, is called by no
  test: every `seed_occupations` call of the new tests is collinear. The review ran it
  (`c_spinor_seed_and_kramers.py`): 4.4e-16 against `occupation_matrix` of the explicit
  states, 1.0 against the conjugated orbital, $\tau^y = +1$ and $\mathrm{Tr}(L_z\rho) = +1$ in
  the minority channel. So the code is right and the test is missing.
- The direction of the atom map. In every cell of the tests the permutation of an operation is
  the identity or a two-cycle (FeO, hcp Co, "pair"), so `mapping[s, i]` and its inverse cannot
  be told apart. On "four" the law of $\tau$ holds to 1.4e-13. The cell belongs in the test
  file.
- `test_the_order_of_a_seeded_feo_matrix` (line 646) reads a seed back in the basis it was
  built in. `between_copies == 0` holds by construction, so it does not test that method.
- `test_the_same_orbital_in_a_collinear_run_has_a_real_ns_and_no_tau_y` (line 345): the
  assertion "set, not computed" passes when $\tau^y$ is computed, since the matrix is real.
- `test_the_law_of_tau_with_time_reversal_and_its_two_wrong_forms` runs on an averaged `ns`,
  so every image equals the matrix. It tests the constraint, which is what S7 claims for a
  spinor, and the two wrong laws fail there. It is not a test of a general map.

### F8 (missing guard). Guards whose firing is not shown

- `System.with_kept_operations`: "not operations of this system's group" (`builder.py:818`).
- `seed_operations` and `OrbitalBasis.from_calculation` without a U.
- `seed_occupations`: a seed of another length than 2 or 3, orbitals that are not orthonormal,
  orbitals of the wrong length (`occupations.py:859`, `864`, `945`).
- `complete_orbitals`: vectors that are not orthonormal.
- `OrbitalBasis.build`: an atom carried outside the basis, an atom of another `l`, a reference
  with a missing atom or of the wrong shape.
- The three refusals for a reference that is not invariant. They cannot fire through `build`,
  since the reference is averaged first. S9 lists this guard. What a user needs in its place
  is the report of F4, when the average removed a large part.

### F9 (missing guard). A kept set is not checked where it is used

The code is `builder.py:829` to `845`, `System._keep_operations`, and `with_kept_operations`
(790 to 827).

The filter keeps the keys it finds in the group of the moment, and says nothing about the
others. Measured (`h_kept_set_carried_and_not_a_group.py`): FeO with the four operations that
keep a seed in $d_{z^2}$ has 4 operations and 6 k-points. After `with_spin(4)` the system
still carries the 4 keys. Its own parent group has 4 operations, 2 of them with `t_rev`, and
the group in force has 2, with 8 k-points and no warning. The same spinor system without a
kept set has 4 operations and 6 k-points. The intersection of two groups is a group, so the
run stays consistent, but it is not the run that was asked for.

Also, `with_kept_operations` takes any subset of the parent group, since the closure is
tested in `seed_operations` only. Measured: the identity and one threefold rotation, which
`_require_closed` refuses, are accepted, and the system has 2 operations and 6 k-points. The
cyclic group of order 3 gives 4. A k-set reduced with a set that is not a group is not a
wedge, and a sum over it is not completed by any average.

Suggested correction: `_keep_operations` warns when a kept key has no partner, and
`with_kept_operations` runs the closure test itself, after F1.

### F10 (regression risk). Changes that existing runs will see

- A new `RuntimeWarning` on every run that hands in an `ns` the group does not keep. The guide
  is the first case. `docs/guide/dft-plus-u.md` builds `feo_u` with symmetry on (lines 142 to
  159, the cell of `feo.in`), seeds the minority electron in harmonic 1 (line 240) and tells
  the reader to pass it as `feo_u.get_scf(starting_ns=seed)` (lines 253 and 486). On `feo.in`
  the residual of that seed is 0.816 electrons and 4 of the 12 operations keep it
  (`g_guide_seed_and_first_vector.py`). So a reader who follows the page gets the warning, and
  the seed is averaged at the first iteration (read, not run; the page prints no seeded
  result). The page needs `with_seed_group`. The same paragraph gives the order
  "$z^2, xz, yz, x^2-y^2, xy$" without the two minus signs.
- A complex `starting_ns` of a collinear run is now refused above 1e-12 and made real below it
  (`driver.py:9407`). Before, it entered as a complex matrix. The paths that were opened do
  not build one: the demotion of a spinor `ns` takes the real part (`continuation.py:989`),
  and `io/qe_density.py` refuses a complex `occup.txt` for a collinear run. The `starting_ns`
  of `hubbard/manifold.py:589` is the eigenvalue card, not the matrix.
- `ns_distance_from_start` of a run with `rotate_moments` includes the turn of `ns` by the
  stepper (`driver.py:11238`), so a run that kept its orbital state and turned its moments
  reads as far from its start. The field comment does not say it (read, not run).
- `NsSymmetry._spatial_average` after the split into `_gathered` is the same expression, read
  line by line. `seed_occupations` with two entries gives the same matrix as before, since the
  fillings pass through an `einsum` with the identity.
- `calculator.py:3008` (`_frozen_basis`) reads `fft_factors` of the group in force, which a
  kept set makes smaller, while `basis/builder.py:153` reads the crystal's group. The check can
  only pass more often. It was already so for a magnetic group.

### F11 (nit)

- `tests/regression/test_orbital_seed_scf.py` says that "each bound is ten to twenty-five times
  the measured number". Four are not: `BOUND_THETA` is 42 times the number of (c) and 208 times
  that of (c3), `BOUND_DE_KEPT` 62 times, and the bound 1e-3 on the residual of the `nosym`
  state 71 times the measured 1.4e-5. The last one is the threshold of the verdict, which is a
  reason. The others have none.
- The numbers of that file were measured at `c285f398`. The closure test (`05680bb9`) is now on
  the path of `with_seed_group`, so the kept run was not measured at the code it tests.
- `NsSymmetry.images` writes with a complex `.at[...].set` (`occupations.py:298`).
  `_spatial_average`, a few lines below, uses `put_unique` for the reason its comment gives.
  The call is made once per seed, so this costs little.
- `System` imports `_operation_keys` from `defuqumat.hubbard.orbitals` (`builder.py:805`,
  `833`). The key of an operation belongs in `system/symmetry.py`.
- `OrbitalBasis` is a frozen dataclass whose fields are dictionaries and arrays, so "frozen"
  does not protect its content.
- `get_pdos(orbital_basis=...)` of the plan is not in the diff. `CODE.md` says so.
- The unit file builds three FeO setups and runs three AlAs SCFs in one process with no
  `jax.clear_caches()` fixture, and its docstring does not state its peak.

## What was checked and found right

- The index order. `seed_occupations` with a complex orbital in a spinor run against
  `occupation_matrix` of the explicit states gives 4.4e-16, and 1.0 for the conjugate. So the
  packed `ns` is read as $\rho^T$ in the seed and in the read-out.
- $O_g$, the turn and the sign of $\tau^y$. On "four", over 24 operations and 4 sites with
  three-cycles, the law of S7 holds to 1.4e-13. The images of a random spinor `ns` under a
  group with 6 `t_rev` operations average to `apply` to 1.6e-15, the identity returns the
  matrix to 3.2e-14, and each image of an averaged matrix is the matrix to 1.2e-14
  (`f_spinor_images.py`). On magnetic Ni a seed with $L_z = +1$ has a residual of 6.4e-15 under
  the 16 operations, 8 of them with `t_rev`, and all 16 are kept. So a mirror with time
  reversal keeps $\tau^y$, as S7 says.
- The class sums. FeO site: $l = 1$ gives $2 + 1$, $l = 2$ gives two copies of a doublet and a
  singlet, $l = 3$ gives two copies of a doublet, one singlet and two copies of another
  singlet. Nonmagnetic Ni: $3 + 2$. Magnetic Ni: $2 + 1 + 1 + 1$. The subgroup of order 6 of
  the FeO site: two copies of a conjugate pair and a singlet.
- Rule D4. Only projectors on eigenspaces are used for the copies, the frame and the first
  vector, and the determinant and the trace of a block do not depend on the basis that `eigh`
  returns. The vectors and the two axes of FeO did not change under 12 random orders of the
  operation list.
- The k-set and the group. `symmetry_group()`, `_respin_kpoints`, `_recelled_kpoints` and
  `grid_symmetry` all take the filter, and `Calculation.symmetries` (density, `becsum`, `ns`,
  forces) is `system.symmetry_group()`. The occupation matrix of a kept run is a wedge sum of a
  covariant object, averaged with the same group, and the reference of a basis is averaged
  before it is diagonalised. So no nonlinear quantity is completed over a wedge, as long as
  the kept set is a group (F9). `with_seed_group` builds a new calculator through `_derived`
  and changes nothing on the old one. The rebuilt k-set ends in `kpoints_for_spin`.
- No `abs` or norm enters a differentiated path. The module is NumPy on the host, and $\theta$
  is gated by a threshold.
- `np.asarray` in a differentiated path. The new host reads in `run_scf` are `ns_start` before
  the loop, `seed_residual` once before iteration 1 and `ns_distances` after the loop. None is
  inside the compiled iteration or a gradient.
- The dtype. The literals `complex` and `1j` are in host-side seed and read-out code
  (`orbitals.py`, `tensor_moments`, the spinor branch of `seed_occupations`). A seed enters
  `run_scf` through the precision policy (`driver.py:9409`), and `images` takes its dtype from
  its argument.

## The claims of CODE.md against the code

- "25 tests" of `test_orbital_basis.py`: yes, 31 with the 6 of `test_hubbard_seed.py`.
- "The kept filter is applied in `symmetry_group()`, `_respin_kpoints`, `_recelled_kpoints` and
  `grid_symmetry` alike": yes, the last two through `symmetry_group()`.
- "The kept set must be a group ... or it refuses": it also refuses true groups (F1).
- The trap check, "No real hit": F1 with F3 is a hit of "a check whose null result cannot be
  told from a pass", and F6 is the instability that `CONVENTIONS.md` (iii) found for the second
  vector, now in the first vector of a mirrorless site.
- "That does not cure the Kramers average": true and measured (F2). It is recorded as known
  and has no guard.
- "The order of the copies follows the reference": true, and on the record it changes between
  the a1g state and the ordered states (F4).
- The read-out of the record, $+0.342$ and $-0.396$, $\tau_z = 0.706$ and $0.687$, 0.031
  between the copies of (c): reproduced. For (d) the review reads 0.013 where the note has
  0.014.
- "`run_scf` warned before iteration 1" in the run under the full group: the call is at
  `driver.py:9433`, read and not run. No test asserts it (F7).
- "Each bound is ten to twenty-five times the measured number": not for four bounds (F11).
- "hcp Co ... the first run of the naming rule on a hexagonal site, and it met no tie": the
  basis builds, and the same cell is where `seed_operations` fails (F1).
- "Not tested: ... a shell of odd `l`, and a cubic site": the review built a basis on cubic Ni
  and ran the class sums for $l = 1$ and $l = 3$. No basis was built for an odd $l$.
- The distances from raw seeds, the Newton path of `ns_distance_from_start` and the timings
  were not rechecked.

## Runs proposed, not made

- After F1 is fixed: the slow file `tests/regression/test_orbital_seed_scf.py` at the new
  commit, since its kept run passes through the closure test.
- For F2: nonmagnetic spinor Ni with the seed of `c_spinor_seed_and_kramers.py`, once on the
  calculator of `with_seed_group` and once under `nosym`, at 2x2x2 and for a few iterations.
  The first should lose $\tau^y$ at iteration 1 and the second should keep it. This is what the
  refusal of F2 would state.
- For F7: one FeO run of the kind `full` inside the slow file, with `warned` asserted true, and
  `warned` asserted false for the kept run.
