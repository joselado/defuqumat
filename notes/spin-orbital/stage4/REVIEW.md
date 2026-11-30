# Second read of Stage 4: the onsite block, its rotation and `_hr.dat`

This is the review of `git diff e576aeaf..HEAD -- defuqumat tests` on branch
`spin-orbital-local-h`, by a second model. The code was read first, and the findings were
drafted before `RECORD.md` was opened. After it was opened, the numbers of `check_d` were
added to the findings (the 12 k-points of finding 7, the FeO rows of the table of bounds,
the 0.545 eV of finding 4), and the last sections were written. Each claim says how it was
obtained: computed here, recomputed from the saved arrays of the FeO runs, or read in the
source only.

The main path is right. No wrong number was found in `onsite`, in `rotated`, in `write_hr`
or in `read_hr`. What is wrong is at the edges: one guard that does not fire
(`onsite(-1)`), one field that goes stale under `rotated` (`indices`), and several guards
and one attribute that no test exercises. The record's numbers reproduce. Its recipe moves
the trial sites by hand where the engine's `guiding_centres` does the same, which is point
R1 of the section on the record.

## How the checks were run

The scripts are in `review_checks/`, each with its log beside it. They are run from the
worktree root as `PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage4/review_checks/<script>`
and print `defuqumat.__file__` first.

- `check_a_no_scf.py` (`check_a.log`): the refactor of `harmonic_rotations` against the
  parent commit, the signs of `angular_expansion`, three flips of the signs of the code's
  harmonics, the $p$ and $f$ shells against a quadrature, the order of the rows of a
  rotated block, every guard, `onsite` on a hand-built `WannierFunctions`, and `_hr.dat`
  byte for byte.
- `check_b_magnet.py` (`check_b.log`): the cell of the fixture `magnet` of
  `tests/unit/test_wannier_onsite.py`, one SCF of 10 s. It gives the measured number behind
  each bound of that file, and what a wrong lookup in `onsite` would have read.
- `check_c_frames_and_pao.py` (`check_c.log`): `rotated(R)` in terms of the code's $D(R)$,
  and `onsite` and `rotated` on pseudo-atomic orbitals built by hand.
- `check_d_record.py` (`check_d.log`): the claims of `RECORD.md` that can be recomputed
  here. The `_hr.dat` numbers, the saved FeO blocks of `onsite_*_fes.npz` (no SCF), the
  Slater integrals, where the small singular value of the magnet sits, and a trial site far
  from the origin with and without `guiding_centres`.
- `tests/unit/test_wannier_onsite.py` was run once with `-m "not slow"`: 9 passed in 37 s.
  `tests/unit/test_wannier.py` was run once the same way: 21 passed in 50 s
  (`test_wannier_fast.log`). No slow test was run, so nothing in
  `tests/regression/test_wannier_onsite_feo.py` was executed here. Its assertions on arrays
  were recomputed from the saved blocks.

## Findings, ranked

Each finding has one mark: bug, test that cannot fail, missing guard, regression risk, or
nit. No regression risk was found, see "Regression risk".

### 1. `onsite(-1)` returns the functions that are on no atom, under the last atom's name (missing guard)

- Where: `defuqumat/workflows/wannier.py:245` and `:264`.
- The claim: `function_atoms` marks a site that is not an atom with $-1$, and `onsite`
  refuses an atom with no function by name.
- What is wrong: `atoms == int(atom)` matches the marker itself, and
  `self.atom_symbols[int(atom)]` then reads the last atom of the cell.
- Evidence: `check_b` section 4, on the bond-centred set of the fast test:
  `onsite(-1)` returns a block with `symbol = 'Si'`, labels `('s', 's', 's', 's')` and
  indices `(0, 1, 2, 3)`. `check_a` section G shows the same on a hand-built set, with the
  symbol of the other species.
- Correction: refuse `atom` outside `0 .. len(atom_symbols) - 1` before the comparison, and
  add the case to the refusal test.

### 2. `rotated` reorders the rows and keeps `indices` (bug)

- Where: `defuqumat/wannier/onsite.py:217` (`indices=self.indices`) and `:233` to `:259`.
- The claim: the docstring of `OnsiteBlock` says that `indices` are "the functions'
  positions in the full set".
- What is wrong: the rows of a rotated block are ordered by radial part in order of first
  appearance and, inside one radial part, by ascending $l$. When the input is not in that
  order the rows move and `indices` does not.
- Evidence: `check_a` section E. For the functions `(dz2, dxz, dyz, dx2-y2, dxy, s)` with
  one radial key, `rotated(np.eye(3))` has labels `(s, dz2, ...)` and the same `indices` as
  before. Its matrix differs from the input by 5.2 and agrees with the permuted input to
  2e-14. So "the identity frame gives the block back" holds only for an ascending order,
  which is the only one that `test_the_identity_frame_gives_the_block_back` tries.
- How far it reaches: a line `"Fe:s;d"` is sorted by the parser, so the FeO recipe is not
  hit. Two lines, `"Fe:d"` then `"Fe:s"`, are. A caller that uses `indices` of a rotated
  block to place $\Delta_i$ in the full matrix would then pair wrong rows.
- Correction: keep the input order of the shells (order the groups and the shells by the
  first row of each), or carry the permutation, and say in the docstring that on a rotated
  block `indices` names the set and not the rows. Add the case `d` before `s` to the
  identity test.

### 3. Six guards are fired by no test (test that cannot fail)

`tests/unit/test_wannier_onsite.py:135` fires "whole shells" and "left-handed", and `:339`
fires "no Wannier function has its trial orbital on atom 5". No test would fail if one of
the others stopped firing. Each of them does fire today, `check_a` sections F and G:

| guard | where | fired in the check by | result |
|---|---|---|---|
| `_SPAN_TOL`, "not a whole shell" | `onsite.py:253` | five $d$ functions with $d_{z^2}$ along $z$ and along $x$ | raises, $\lvert MM^T - 1\rvert = 0.30$ |
| the same | | $d$ functions of two frames mixed | raises, 0.70 |
| spinors in `rotated` | `onsite.py:223` | a block with `spinors=True` | `NotImplementedError` |
| frame not orthonormal, wrong shape | `onsite.py:142` | `diag(1, 1, 1.1)`, a `(2, 3)` array | raises |
| no trial orbitals (SCDM) | `wannier.py:241` | a set with `trial=()` | raises |
| $\mathbf R$ not among the R-vectors | `wannier.py:257` | `s` at the origin, `p` two cells away, mesh 3 | raises |
| `_FIT_TOL` | `onsite.py:90` | nothing | cannot fire: every Wannier90 function has $l \le 3$ |

- Correction: five more lines in the refusal test. `_FIT_TOL` is dead code as long as
  `angular_parts` has no $l > 3$; it can stay, with a comment that says so.

### 4. No test reads `angular` of a rotated block, and the slow $a_{1g}$ line cannot tell its side (test that cannot fail)

- Where: `defuqumat/wannier/onsite.py:215` (`angular = m[0] @ self.angular`) and `:170`
  (the docstring formula); `tests/regression/test_wannier_onsite_feo.py:92` to `:95`.
- What is pinned, and by which test. `angular` is the bridge from the Wannier90 functions
  $(d_{z^2}, d_{xz}, d_{yz}, d_{x^2-y^2}, d_{xy})$ to the code's
  $(d_{z^2}, -d_{xz}, -d_{yz}, d_{x^2-y^2}, d_{xy})$, the basis of `ns` and of
  `OrbitalBasis`. The fast quadrature test pins its signs against $D$: with the sign of the
  code's $m = 1$ pair wrong in `angular_expansion` only, or in the fit of $D$ only, the
  rotated matrix moves by 6.9 (`check_a` section C). So the sentence in the docstring of
  `test_a_d_shell_turned_is_the_quadrature` is true. With the sign changed in both places,
  which is a change of convention, the rotated matrix moves by exactly 0.0, as it must.
  The slow $a_{1g}$ line guards the signs too: on the saved blocks it reads 2.2e-10 eV, and
  0.545 eV with the signs forgotten (`check_d` section C).
- What is not pinned. First, the `angular` that `rotated` returns: no test, fast or slow,
  reads it. The FeO file takes `angular` before any rotation. Second, the side of the
  formula `angular[:, s].T @ matrix @ angular[:, s]`: the one place that uses it has
  cartesian $d$ functions, where `angular` is $\mathrm{diag}(1, -1, -1, 1, 1)$ and
  $c^T h\,c = c\,h\,c^T$. For a trigonal $d$ shell the two differ by 6.3 on a random block
  (`check_a` section C).
- Both are right today: the block on the code's harmonics is the same before and after
  `rotated` to 3e-14, for a cartesian and for a trigonal shell (`check_c` section B), and
  `rotated(R).matrix` is $c\,D(R)\,h_{code}\,D(R)^T c^T$ to 2e-14, against 6.9 with $D^T$
  and 7.1 with the signs forgotten (`check_c` section A). `angular` of the cartesian
  $(p_z, p_x, p_y)$ is $\mathrm{diag}(1, -1, -1)$ and of the $f$ shell
  $\mathrm{diag}(1, -1, -1, 1, 1, -1, -1)$.
- Why it matters: Stage 5 contracts $\Delta_i$, possibly in a local frame, with vectors of
  `OrbitalBasis`, and this is the line it will write.
- Correction: two fast assertions on the trigonal shell that the test already builds. The
  block on the code's harmonics is the same before and after `rotated`, and it equals
  $M_q^T H M_q$ with $M_q$ the quadrature of the trial functions against the explicit
  polynomials of the code's harmonics, with the two minus signs written in the test.

### 5. At `nspin = 2` with `projections="auto"`, nothing checks that the two channels keep the same orbitals (missing guard)

- Where: `defuqumat/workflows/wannier.py`, the `auto` branch of `run_wannier`
  (`semicore_cut` on the energies and the projections of the channel in hand).
- For given projection lines the two channels have the same trial list in the same order
  (`check_b` section 2: `True`), so $H^\uparrow - H^\downarrow$ pairs like with like.
- For `"auto"` the semicore cut is decided per channel. A shell that is cut in one channel
  and kept in the other gives two blocks of different size, which fails loudly on the
  subtraction. This was read and not run.
- Correction: the helper of Stage 5 that forms $\Delta_i$ asserts that `labels`, `indices`
  and `radial` of the two blocks are equal.

### 6. A vector between two sites of one atom is refused when it is outside the Wigner-Seitz set (nit)

- Where: `defuqumat/workflows/wannier.py:255` to `:259`.
- The claim: `onsite` reads $H_{mn}(\mathbf R)$ at $\mathbf R = \mathbf t_m - \mathbf t_n$.
- What is wrong: $H(\mathbf R)$ of the mesh is defined modulo `divisions`, and the lookup
  is not. A vector whose image is in the set is refused.
- Evidence: `check_a` section G. Mesh $(3,3,3)$ with the `p` two cells from the `s`: refused.
  Mesh $(4,4,1)$ with the `p` one cell along the third axis (a layer): refused. Mesh
  $(2,2,2)$ one cell away: found, with `ndegen = 2`, and the raw value is the right one,
  since every image of the supercell holds the same $H$.
- It is a refusal by name and never a wrong number. Correction: reduce
  $\mathbf t_m - \mathbf t_n$ to the image that is in `rvectors` before the lookup.

### 7. The bound of the Loewdin identity is at the edge of what the conditioning gives (nit)

- Where: `tests/unit/test_wannier_onsite.py:293`, bound 1e-12 Ry.
- Measured here: 1.1e-13 and 9.3e-14 Ry (`check_b` section 2). The smallest singular value
  of $A$ is 7.8e-6, as the docstring of `_polar` says.
- What is wrong: the two polar factors are computed by two algorithms from one $A$, so
  they agree to about $\epsilon/\sigma_{min} = 1.4\times10^{-11}$ at the worst k-point, and
  to about $5\times10^{-13}$ Ry after the mean over 27 points. The bound is a factor 2
  above that estimate and a factor 10 above the measured number.
- The small singular value is not one accident. 12 of the 27 mesh points have a singular
  value below 1e-3 (`check_d` section B). The smallest is at $\mathbf k = (0, 2/3, 1/3)$,
  where the next one is 0.50 and bands 8 and 9 are 0.33 eV apart, so it is not a crossing
  at a mesh point: the eight lowest bands there do not carry one combination of the
  hybrids. The value of $\sigma_{min}$ is then set by how far the run is from exact
  symmetry, and it moves with the machine: this workstation gives last-bit differences
  between its two kinds of core.
- A wrong block reads 0.1 Ry or more, so nothing is lost by a looser bound. Correction:
  bound 1e-9 Ry, or the bound written as `100 * eps / smin` with `smin` computed in the
  test.

### 8. The band distance against the other channel has a margin of 13 per cent (nit)

- Where: `tests/unit/test_wannier_onsite.py:314` and `:315`, `ETA_BOUND = 0.25`,
  `CROSS_BOUND = 0.3`.
- Measured here (`check_b` section 4): $\eta_2 = 0.1910$ and $0.1900$ eV against the own
  channel, $0.3615$ and $0.3463$ eV against the other one. The rms difference of the two
  channels on those bands is 0.298 eV.
- What is wrong: nothing is wrong, the two assertions can fail. But the Fourier error of a
  $3\times3\times3$ mesh (0.19 eV) is of the order of the splitting it has to tell apart
  (0.30 eV), so the lower bound holds by 0.046 eV.
- Correction: keep $\eta_2$ as the number the plan asks for, and add the comparison on the
  mesh, which is sharp: the interpolated bands at the mesh points are 2.8e-5 and 4.3e-5 eV
  from the SCF eigenvalues of the own channel and 0.350 eV from the other one.

### 9. Labels that do not tell two functions apart (nit)

- A spinor set has each orbital twice, and the labels of its onsite block are
  `('pz', 'pz', 'px', 'px', 'py', 'py')` (`check_a` section G). The spin is in
  `trial[n].spin` and not in the label.
- Two hydrogenic shells of one $l$ (`r=1` and `r=2`) are both `'s'`.
- The FeO test and `run_onsite.py` pick the $d$ functions by `name.startswith("d")`. On
  pseudo-atomic labels (`'3D:dz2'`) that finds nothing (`check_c` section D), so the helper
  `_d_part` works for given lines only.
- The path through `projections="auto"` (labels `'3D:dxz'`, the prefix kept by `rotated`,
  the `hasattr(p, "atom")` branch of `_function_sites`) has no test, fast or slow. It works
  on a hand-built set: `check_c` section D.

### 10. Smaller points (nit)

- `defuqumat/wannier/files.py:226`: the format `12.6f` has no room for a value below
  $-9999.999999$ eV. Python then widens the field, it touches the index before it, and
  `read_hr` stops with `invalid literal for int() with base 10: '1-12345.678901'`
  (`check_a` section I). Fortran prints stars there. A valence Hamiltonian does not reach
  it.
- `tests/unit/test_wannier_onsite.py:184` and `:185` compare the lines through `.split()`,
  so the column widths are not pinned. They are right: Wannier90's file read by `read_hr`
  and written back by `write_hr` is the same text in all 5962 lines but the header
  (`check_a` section I). One assertion on the text would pin it.
- `defuqumat/workflows/wannier.py:775`: a site is on an atom when it is within 1e-5 of it
  in crystal coordinates. A hexagonal site typed as `0.3333,0.6667` is on no atom
  (`check_a` section H). `onsite` then says that the atom has no function, which names the
  problem.
- `defuqumat/wannier/onsite.py:170`: the formula `angular[:, s].T @ matrix @ angular[:, s]`
  for the block on the code's harmonics holds when the block has one radial part for that
  $l$. With a 3s beside a 4s it adds the two shells and their cross block.
- `defuqumat/wannier/onsite.py:111`: `_standard(l)` fits 302 directions again in every call
  of `rotated`, once per shell. A call costs about 30 ms. A cache would remove it.
- Not of this diff: `projections._LABELS` maps `fxyz` to `mr = 4` and `fz(x2-y2)` to
  `mr = 5`, while `trial._COMBINATIONS` builds $f_{z(x^2-y^2)}$ for `mr = 4`. This is
  Wannier90 3.1.0's own parser (`parameters.F90:5393`), so the port is faithful. The label
  of `onsite` follows `mr`, meaning that it names the function that was built.

## What was checked and holds

**`onsite`.**

- The element is `hoppings[R, m, n]` at $\mathbf R = \mathbf t_m - \mathbf t_n$, with
  $H_{mn}(\mathbf R) = \langle w_{m\mathbf 0}|H|w_{n\mathbf R}\rangle$ as
  `wannier_hamiltonian` builds it. `check_b` section 3 measures it on four hybrids of one
  atom given in four cells: the block equals the one of `"Si:sp3"` to 2e-12 eV, where its
  off-diagonal elements are 1.14 eV. With $\mathbf R = \mathbf t_n - \mathbf t_m$ the
  difference is 1.14 eV and with $\mathbf R = 0$ it is 1.26 eV.
- There is no weight to apply. `hoppings` is the raw transform, $1/\mathrm{ndegen}$ enters
  only in the interpolation, and `ndegen` is 1 at $\mathbf R = 0$.
- A site at a lattice image of an atom is assigned to that atom with the right cell
  (`check_a` sections G and H).
- The labels are Wannier90's names in the order of `mr`. For $p$, $d$ and $f$ this is the
  order of the code's harmonics, and the signs differ on the pairs of odd $m$. The block
  itself is on the Wannier90 functions, so it must go through `angular` before it meets
  `ns` or an `OrbitalBasis` vector.
- At `nspin = 2` with given lines the two channels have the same functions in the same
  order. On the magnet $H^\uparrow - H^\downarrow$ of the hybrids is $-0.25$ eV on the
  diagonal and 0.008 eV off it, real and symmetric.
- The block is not exactly real: its imaginary part is 2e-7 Ry on the magnet, the accuracy
  of the states. Stage 5 should take the Hermitian part or bound it.

**`rotated`.**

- The rows of the frame are the local axes. With $z_{local}$ along $[111]$, the row of
  `rotation(frame)` for $d_{z^2}$ is the expansion of the lobe along $[111]$ to 2e-15
  (`check_a` section D). The $p$, $d$ and $f$ shells agree with a quadrature of explicit
  polynomials to 5e-15, 2e-14 and 3e-14, and differ from the transposed frame by 1.2, 4.0
  and 5.0.
- In the language of `NsSymmetry`: with $R$ the cartesian matrix of an operation on column
  vectors, `rotated(R).matrix` is $D(R)\,h\,D(R)^T$ written on Wannier90's functions, the
  law $n' = D_g\,n\,D_g^T$ (`check_c` section A). So `rotated(R_g)` is the block carried by
  $g$, and the block on the orbitals carried by $g$ is `rotated(R_g.T)`. A caller with a
  local frame passes the axes as rows. The residual over a site group, which the FeO test
  uses, cannot tell the two apart, since the group holds the inverse of each operation;
  only the assertion on `frame.T` in the fast test does.
- `harmonic_rotations` is bit-identical to the parent commit, $l \le 3$, `np.array_equal`
  true in every case (`check_a` section A): FeO (12 operations), silicon (48) and the
  8-atom silicon cell (24), each for the group in force and the parent group. The
  hexagonal cell of the check has 1 and 2 operations only, so it adds little. The
  structural reason covers every cell: `cartesian_rotations` returns a NumPy `float64`
  array, so the new `np.asarray(rotations, dtype=float)` changes nothing, and the rest of
  the function is the old body.

**`write_hr` and `read_hr`.**

- The layout is `hamiltonian_write_hr` of Wannier90 3.1.0, read in its source: the header,
  `num_wann`, `nrpts`, the degeneracies `15I5`, then `irvec, j, i, ham_r(j, i, irpt)` with
  `5I5,2F12.6` and the row index fastest. The text is identical to Wannier90's from the
  second line on.
- The row is the first index, $H_{mn}(\mathbf R) = \langle w_{m\mathbf 0}|H|w_{n\mathbf R}\rangle$.
  The test pins it on an element that is $-2.224$ eV one way and $0.096$ eV the other.
- The method converts with `RY_TO_EV`, and the round trip is exact to the printed digits.

**The magnet.** The eigenvalues of the Wannier step are 2.1e-6 and 3.2e-6 Ry from the
SCF's in the own channel and 2.6e-2 Ry in the other one. With `ns = 0` passed by hand the
same number is 0.279 Ry, so the 0.28 Ry of the docstring is reproduced and the check can
fail (`check_b` section 5).

**The split atom.** The $s$-$p$ elements that
`test_a_site_given_in_another_cell_is_its_atom` compares are 2.6e-3 eV, a residue that the
site symmetry of silicon would forbid. The test still guards: a lookup with the wrong
sign, with the pair swapped, or with no shift reads 0.098, 0.098 and 0.096 eV there. The
variant with four hybrids in four cells compares elements of 1.14 eV and is the stronger
form.

**What the eight-function set of the magnet is.** It is the eight lowest bands taken by
index, and at 12 of the 27 points they do not carry all eight hybrids (finding 7). Its
onsite block therefore breaks the site symmetry: the three $p$ levels of one atom read
6.9391, 6.9583 and 6.9601 eV (`check_d` section E), and the $s$-$p$ elements are the
2.6e-3 eV above. Every assertion on this set is an identity between two routes on the same
states, so none of them is hurt. The set should not be read as a crystal field, and the
comment of `_polar` ("at a band crossing") should say what it is.

## The bounds of the tests against the measured numbers

| assertion | bound | measured | what a wrong code reads |
|---|---|---|---|
| $d$ and $sp^3$ against the quadrature | 1e-12 | 2e-14 | 4 (transposed frame) |
| `_hr.dat` values against Wannier90 | 3e-5 eV | 6.8e-6 eV | 2.32 eV (indices swapped) |
| eigenvalues of the Wannier step | 2e-5 Ry | 2.1e-6, 3.2e-6 Ry | 2.6e-2 Ry (other channel), 0.279 Ry (`ns = 0`) |
| onsite against the Loewdin projection | 1e-12 Ry | 1.1e-13, 9.3e-14 Ry | 0.1 Ry; see finding 7 |
| $\eta_2$, own channel | 0.25 eV | 0.1910, 0.1900 eV | 0.35 eV; see finding 8 |
| $\eta_2$, other channel | above 0.3 eV | 0.3615, 0.3463 eV | 0.19 eV |
| a site in another cell | 1e-9 eV | 5e-13 eV (2e-12 on four cells) | 0.096 eV |
| FeO, residual under the site group | 1e-6 eV | 1.4e-10 (group imposed), 2.8e-10 eV (free) | 2.4 eV (the ordered state under $D_{3d}$) |
| FeO, splitting inside a doublet | 1e-6 eV | 3.1e-10 eV | 0.07 eV (the ordered state) |
| FeO, the $a_{1g}$ vector is the singlet | 1e-6 eV | 2.2e-10 eV | 0.545 eV (signs forgotten) |
| FeO, Fe1 in one channel against Fe2 in the other | 2e-4 eV | 1.94e-5 eV | of the order of 1 eV |
| FeO, $\eta_2$ | 0.03 eV | 0.0135 eV (the JSON of the run) | 0.087 eV (the window stopped in the gap) |

The FeO rows are slow and were not run. Their measured numbers were recomputed here from
the saved blocks of `onsite_b_sym_k4_f2_fes.npz` with the site group of the cell, through
`rotated` (`check_d` section C), except $\eta_2$. The three bounds at 1e-6 eV are 3000
times the measured numbers. They are still far below what a wrong block gives, but a
symmetry breaking of 1e-7 eV would pass them.

## Regression risk

- `harmonic_rotations`: none, bit-identical (above). Its other callers
  (`projwfc/projections.py`, `hubbard/occupations.py`, `hubbard/orbitals.py`,
  `paw/symmetry.py:411`) see the same arrays.
- `run_wannier`: the new fields of `WannierFunctions` have defaults and it is built in one
  place. `_function_sites` cannot raise on a trial list that the run accepted. `hoppings`,
  the site symmetry and the spinor sets are not touched by the diff.
- `tests/unit/test_wannier.py -m "not slow"`: 21 passed in 50 s. The other files that the
  record lists (`test_wannier_auto.py`, `test_wannier_sitesym.py`, `test_wannier_scdm.py`,
  `test_wannier_projection_units.py`, `test_orbital_basis.py`,
  `test_facade_documentation.py`) were not run again.

## The claims of `RECORD.md`

The record was opened after the findings were drafted. Its numbers hold wherever they
could be recomputed. Three of its sentences do not follow from its own tables, and
its recipe misses an option that the engine already has.

### What does not hold, or is missing

**R1. The recipe moves the trial sites by hand, and `guiding_centres` does it (the recipe,
and "What is open").** The record says that a site far from the origin gives wrong
centres and spreads "in Wannier90 as here", recommends "every trial site at the lattice
image of its atom nearest the origin", and leaves a warning as a decision for the user.
The reason it gives is right, and it reproduces on silicon. The option that chooses the
branch of $\mathrm{Im}\ln M$ around the projection site is Wannier90's
`guiding_centres`, which the engine has (`EngineOptions.guiding_centres`,
`wannierise.py:327`) and which acts at `num_iter = 0` too. Measured on the magnet with the
second atom given at `f=1.25,1.25,1.25` (`check_d` section E):

| trial site of atom 1 | spreads of its hybrids, angstrom squared | centre of the first one, crystal |
|---|---|---|
| its own site | 2.80, 2.79, 2.80, 2.80 | (0.185, 0.446, 0.185) |
| the far image | 22.70, 19.28, 22.69, 22.71 | (0.601, 0.196, 0.601) |
| the far image, `guiding_centres=True` | 2.80, 2.79, 2.80, 2.80 | (1.185, 1.446, 1.185) |

The onsite levels are the same in the three runs, as the record says. So the recipe can
keep `Fe1:s;d` and `O:p` as written and pass `engine_options=dict(guiding_centres=True)`.
What this measurement does not cover: the cell is `nosym` and the run is projection only
with no disentanglement, so `guiding_centres` together with the site symmetry, with a
frozen window, and its effect on the band distance were not run.

"Nearest the origin" is also not a sufficient rule on a coarse mesh: what must hold is
$|\mathbf b\cdot\boldsymbol\tau| < \pi$ for every $\mathbf b$ of the shell, and at
$2\times2\times2$ a site at $(-1/2, -1/2, 1/2)$ gives $3\pi/2$ for a neighbour
$\mathbf b = (1, 1, -1)/2$, when the shell holds one. This was measured on silicon only.
It should be run once on FeO at $4\times4\times4$ with the sites as given before the
recipe goes into the guide.

**R2. "It takes the residual from 1e-10 to 1e-12 eV" (the recipe, on the site symmetry).**
The recipe is projection only. For projection only the largest residual is 1.4e-10 eV with
the group and 2.8e-10 eV without it, in the record's own table and in the JSON
(`s0_proj_sym`, atom 3: 1.41e-10). The figure 1e-12 is the majority atom alone (1.0e-12
and 1.6e-12), or the minimised set with the group (4.8e-12). So for the recipe the group
buys a factor 2 on the largest residual and nothing more. Its other use, the refusal of a
frozen set that the trial orbitals cannot carry, is stated correctly, with its limit.

**R3. "`A` has a singular value of 7.8e-6 at the crossing of bands 8 and 9".** The value
is right. The reason is not what the mesh shows: see finding 7. The same sentence is in
the docstring of `_polar` in the test.

**R4. "Adding Fe s moves the d block by 0.027 eV and 0.131 eV".** The two numbers
reproduce (0.0269 and 0.1306 eV). They are the difference between $d + p$ frozen to
$E_F + 0.5$ eV and $s + d + p$ frozen to $E_F + 2$ eV, so they hold the Fe $s$ functions
and the change of the window together. No pair of saved runs separates the two.

**R5. Small slips.** The row "sites as given, frozen to $E_F + 0.5$ eV" gives $\eta_2$ of
the minimised sets as "0.19 to 0.21"; the file of commit `853f6e14` has 0.178 to 0.215.
The JSON files of the two `_fes` runs have no `afm_partner_difference_eV`; the 1.9e-5 and
3.2e-5 eV of the record are right (1.94e-5 and 3.19e-5 from the saved blocks), and the
record says where they came from only for the first.

**R6. Not in the record.** Findings 1 and 2 (`onsite(-1)`, `indices` after `rotated`) are
not in "What is open". The sentence "`angular[:, 4:9].T @ h @ angular[:, 4:9]` is the d
block in the basis of `ns`" is right for a real block; for a complex one, `ns` is the
transpose (`CONVENTIONS.md`, point (i)), and the imaginary part measured here is 2e-7 Ry
on silicon and 1e-10 eV on FeO.

### What was recomputed and holds

| claim of the record | recomputed here |
|---|---|
| 9 tests in 40 s, the longest 25 s | 9 passed in 37 s, the longest 23 s with its fixture |
| `_hr.dat`: 7.0e-6 eV, ours $-2.224461$, 2.32 eV transposed, 5962 lines | 6.8e-6 eV, $-2.224461$, 2.32 eV, 5962 lines, identical text but the header |
| states of the Wannier step: 2.1e-6 and 3.1e-6 Ry; 0.28 Ry with `ns = 0` | 2.08e-6 and 3.15e-6 Ry; 0.279 Ry |
| the two channels' blocks differ by 0.25 eV | 0.254 eV |
| $\eta_2$ 0.191 and 0.190 eV; other channel 0.36 and 0.35 eV | 0.1910, 0.1900; 0.3615, 0.3463 eV |
| on the mesh the interpolation is exact to 8e-14 eV | 9.6e-14 eV |
| onsite against the Loewdin projection below 1e-12 Ry | 1.1e-13 and 9.3e-14 Ry |
| a site in another cell, 1.0e-12 eV | 5e-13 eV (split atom), 2e-12 eV (four cells) |
| FeO, recommended recipe: residuals 1.4e-10, 2.8e-10, 4.8e-12, 2.2e-2 and 2.1e-2 eV | the same in the JSON; 1.41e-10 and 2.79e-10 eV again from the saved blocks through `rotated` |
| FeO: levels 4.8911, 6.0405, 6.4720 and 8.8561, 12.1883, 12.9335 eV; doublets to 3.1e-10 eV | the same; 3.1e-10 eV |
| FeO: the $a_{1g}$ block below 2.2e-10 eV; partner 1.9e-5 eV | 2.2e-10 eV; 1.94e-5 eV |
| FeO: the minimisation moves a level by up to 0.25 eV (6.472 to 6.721) | 0.249 eV |
| FeO, the other rows of the table, and the ordered state (residuals, $\eta_2$, energies, iterations) | read in the JSON files, all as written, with the slip of R5 |
| FeO: onsite against the direct projection, the singular values, 3.8e-6 Ry | read in the JSON files, as written |
| rounds 2 and 3 give the same projection-only blocks to 7e-15 eV; the minimised ones move by 15 to 32 meV | 5e-15 and 7e-15 eV; 22 and 32 meV |
| Slater integrals $F^0, F^2, F^4$ = 6.000, 8.624, 6.296 eV | the same |
| `test_wannier.py`: 21 pass | 21 passed |

Not recomputed: every FeO run itself (they are slow), the $4\times4\times4$ band distance
of silicon (0.077 eV), the comparison of the spreads with `wannier90.x`, the second Slater
form, and the other six test files of the record's list.

## The traps of `trap-check/traps.md` that apply

- **A check whose null result cannot be told from a pass; test that the guard fires.**
  Finding 3: six guards with no test. The record itself names one more case and names it
  correctly: the symmetric route refused a frozen set under 12 operations and said nothing
  under 4.
- **Index order in a transposed pair reads as a sign.** Three places were checked for it.
  `hoppings[R, m, n]` against `[R, n, m]` and $\mathbf R$ against $-\mathbf R$ in `onsite`
  (1.14 eV on four hybrids in four cells). `write_hr` against Wannier90 ($-2.224$ against
  $0.096$ eV). $D$ against $D^T$ in `rotated` (4 on the fast test). The side of `angular`
  is the one that no test sees (finding 4). A complex block against `ns`, which is the
  transpose, is point R6.
- **A quantity symmetry forces to zero is a residue.** The $s$-$p$ elements of the split
  atom are 2.6e-3 eV on a site whose symmetry forbids them. The comparison still guards,
  since a wrong lookup reads 0.098 eV, and the variant on four hybrids compares 1.14 eV.
  The FeO residual over the site group cannot tell `rotated(R)` from `rotated(R.T)`.
- **Rule D4.** The eight-function set of the magnet takes eight bands by index. Bands 8 and
  9 are 0.33 eV apart at least on the mesh in both channels (`check_b` section 1), so it
  cuts no multiplet, and the comparison of two separate runs does not rest on the
  eigensolver's choice inside one. The FeO test compares blocks and projectors, not
  eigenvectors of a doublet, as the record says.
- **A test asserting a tolerance its own `conv_thr` does not deliver.** Finding 7, in the
  form of a condition number: 1e-12 Ry asked of a matrix with a singular value of 7.8e-6.
- **The forecast sentence under a verified table.** R2: the sentence on what the site
  symmetry buys the recipe quotes the figure of another column of the table.
- **A confirming number counts only if the alternative would have read differently.** The
  eigenvalue check of the magnet does: 2e-6 Ry against 2.6e-2 Ry in the other channel and
  0.279 Ry with `ns = 0`. The band distance against the other channel does by a thin
  margin (finding 8). R4 does not: the shift of the $d$ block when Fe $s$ is added changes
  two things at once.
- **A loop over a closure, called outside any `jit`.** `rotated` evaluates the harmonics
  eagerly on fixed shapes, 30 ms a call after the first (0.95 s). It does not compile again
  at each call. The cache of finding 10 is a convenience.
- Not applicable: the traps on differentiated paths (`abs`, clamps, `np.asarray`, the
  energy against its derivative), on wedges and reduced k-sets (the Wannier step solves the
  whole mesh), and on timings. The new code is host-side NumPy on a finished run.
