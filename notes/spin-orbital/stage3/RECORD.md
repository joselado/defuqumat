# Stage 3: one energy mapping for spins and orbitals (2026-11-30)

This note records Stage 3 of `plans/spin-orbital-model.md`. The code is
`defuqumat/workflows/mapping.py`, and the tests are `tests/unit/test_mapping.py`. No SCF was
run, and nothing outside these two files changed. The notebook, the guide section, the README
row and the `PLAN.md` entry come later, in one pass for all stages.

## What the module does

- **A state** is a `SupercellState` or a `SpiralState`.
  - A `SupercellState` is a supercell matrix `M` (rows in units of the primitive vectors) with
    one unit vector per magnetic atom and per cell. Its energy is that of the whole supercell.
  - A `SpiralState` is `(q, phi_i)` in the turning frame of the spiral code. Atom `i` of cell
    `R` points at `phi_i - 2 pi q . (R + tau_i)`, as in `sublattice_exchange`. Its energy is
    per primitive cell, with optional slopes `dE/dq` in lattice coordinates.
  - Each state has an optional orbital label per atom. It is an angle `theta` of an
    `OrbitalBasis` doublet, in the frame of its site, or an Ising label `+-1`.
  - The fit divides every energy by the number of primitive cells, so the offset means the
    same for both kinds.
- **A term** is a `BondTerm(bond, spin=p, orbital=(n_i, n_j))` or a `SiteTerm(atom, n)`.
  - Its seeds are `(e_i . e_j)^p` times `{cos n theta, sin n theta}` at each end, every
    product.
  - Each seed is summed over the group, `F = (1/|stab|) sum_g f(g^-1 X)`.
  - Operation `g` takes the ordered bond `(i, j, R)` to the bond from `g(i)` to `g(j)`, and
    `g(i)` is always the first argument. The orbital at `g(i)` is pulled back by `W^T`,
    where `W` is the turn of `(tau^z, tau^x)` from `OrbitalBasis.transform_tau`. So a bond
    mapped onto its reverse swaps the arguments with no branch.
  - The stabiliser is counted on the undirected bond, so a symmetric seed counts each pair
    once.
- **The reduction.** The summed seeds are evaluated on random periodic states, on a torus of
  `2 * reach + 3` cells per direction. Each seed is kept when it is independent of the ones
  before it (a greedy Gram-Schmidt in the order of the terms). A seed with a zero sum is
  named in `vanishing`. A combination of earlier seeds is named in `dependent`, with the
  combination.
  - The states are periodic and not local clusters, on purpose. A one-site seed on a bond,
    such as `cos theta_i` summed over a star, equals a single-ion term only after the sum
    over translations. On a finite cluster it would read as a new invariant.
- **The sign.** The model is `E = E_0 - sum_k c_k I_k` for every term. So the coefficient of
  `(e_i . e_j)` is the `J` of `sublattice_exchange` (ferromagnetic positive, each pair once,
  unit vectors).
- **The fit**, `energy_mapping(states, ...)`, returns:
  - the parameters and their errors; the errors are `None` when the states are as many as the
    parameters and no `energy_sigma` is given;
  - the residual of each state, and of each slope;
  - the prediction of each state from a refit without its rows (`loo`), with the states the
    others cannot predict listed in `unpredictable`;
  - the condition number of the weighted design matrix, with each column scaled to unit norm.
- **The guard.** A design matrix without full rank raises `MappingRankError`. Its message
  writes each null combination with the names of its columns.
- **`suggest_states`** lists every collinear pattern (one spin fixed up) of every Hermite
  normal form supercell up to `max_cells`, optionally along chosen `axes` only. It keeps equal
  rows once and names the parameters no candidate fixes in `unreachable`. Then it picks
  greedily for `log det` of the information matrix in the reachable parameters, the smaller
  cell first on a tie.
- **Ising labels.** With `ising=True` the labels are scalars that move with their site. With
  `ising={atom: (theta_plus, theta_minus)}` and a basis, the code reads the action of every
  operation on the two angles.
  - An operation that sends a label to a third orbital state is dropped, and the stars use
    the subgroup that keeps the pair. A warning says so.
  - When no operation of a site exchanges its two labels, or no relation is given, the model
    adds `SiteTerm(atom, 1)` on that orbit. A warning says that the state with both labels
    reversed is needed.
- **Refused by name**: a complex orbital label (a `tau^y` label has no term here), Ising
  angles without a basis, an orbital order above 1 for an Ising label, a constant term, a
  group operation that the `OrbitalBasis` does not have, and a group that maps a magnetic
  atom onto a non-magnetic one.
- **No `Calculator` method.** The fit takes energies of many runs and no state of one run.
  `heisenberg_exchange` and `sublattice_exchange` have no facade method either. A
  `get_energy_mapping` would only forward `cell` and `structure`.

## The checks, with their numbers

All 23 tests of `tests/unit/test_mapping.py` pass in 27 s through `py1.sh`.

- **The design row against a brute-force cluster** (diamond, two H sites, `L = 4` torus).
  - The cluster finds its pairs by Cartesian distance, with no group. There are three shells
    within 0.85 alat (0.433, 0.707 and 0.829), with a biquadratic term on the first.
  - The row times the couplings equals the cluster sum to below 1e-13 Ry on 16 random
    noncollinear supercells (four supercell shapes, one of them not diagonal) and 8
    commensurate spirals.
  - The fit on the cluster energies returns the couplings to 1e-12. The residual and the
    leave-one-out error are below 1e-12.
- **A commensurate spiral and its supercell** (`q = (1/2, 0, 1/4)` against the `2 x 1 x 4`
  supercell) have the same row to 1e-13.
- **The slopes** match a central difference of the spiral row to 1e-8.
- **The same `J` as `sublattice_exchange`** on the inputs of its own test: diamond, three
  shells, 40 random spirals. The couplings agree to 1e-13, the offset to 1e-13, and the stars
  are the same sets.
- **The same `J` as `heisenberg_exchange` times `m^2`**: fcc, two shells, `m = 2.3`, 13 spirals.
  The agreement is 1e-13. The two differ by more than 1e-3 without the factor, so the test
  sees it.
- **The number of invariants against a character count.** The count is
  `(1/|stab|) sum_g` of `chi(g)^2` for a non-reversing operation and `chi(g^2)` for a
  reversing one, with `chi` of E typed by hand. It uses no `D` matrix and no `O_g`. Bilinear
  `tau_i tau_j` with the t2g-derived doublet (cubic reference):

  | cell | bond | stabiliser | hand | code | dropped seeds |
  |---|---|---|---|---|---|
  | pair | 0-1 on the threefold axis | 12 | 1 | 1 | `cos_i sin_j`, `sin_i cos_j` vanish; `sin_i sin_j` equals `cos_i cos_j` |
  | pair | 0-0 in the plane, R = (1,-1,0) | 2 | 3 | 3 | `sin_i sin_j` depends |
  | FeO | Fe1-Fe1 in the plane, R = (1,-1,0) | 4 (C2h) | 2 | 2 | `sin_i cos_j` and `sin_i sin_j` depend |
  | FeO | Fe1-Fe2 on the threefold axis | 6 | 1 | 1 | two vanish, one depends |
  | FeO | Fe1-Fe2 nearest neighbours, R = (-1,0,0) | 2 (E and one mirror) | 2 | 2 | two |

  So the two invariants of the FeO in-plane bond are `tau_i . tau_j` and one bond-dependent
  form. The antisymmetric form is killed by the inversion, which reverses the bond.
- **The single-ion terms of the D3d doublet** (FeO): orders 1 and 2 vanish, and of order 3
  only `cos 3 theta` survives. The test computes the character count from the same table,
  `2 T_n(chi/2)` on an operation of determinant +1 on the doublet and 0 on a reflection,
  and gets (0, 0, 1). It is the cosine because the named reflection sends `theta` to
  `-theta`.
- **A bond-dependent orbital model in a cluster.** The hand model of the cluster is the
  quadrupole of each site's orbital along the bond, `w_i(u) = psi_i^T Q_u psi_i`. Here
  `Q_u` is `P2(u . r)` on the code's harmonics from a Gauss-Legendre quadrature, and
  `psi_i = B_i (cos theta/2, sin theta/2)`. Per pair it gives `-J e.e - B (e.e)^2 - K w_i w_j
  - D (e.e) w_i w_j`, and per site `-h sum_c w(c)^3` over `x, y, z`. It uses no `O_g` and no
  star. Random noncollinear supercells and commensurate spirals with random `theta`, 16 more
  states than parameters:

  | cell | shells | seeds | invariants | vanish, depend | max residual | max leave-one-out error | condition | residual with `W` in place of `W^T` |
  |---|---|---|---|---|---|---|---|---|
  | FeO | 3 (Fe1-Fe1, Fe1-Fe2, Fe2-Fe2 at 0.707) | 66 | 24 + offset | 22, 20 | 1.1e-14 Ry | 8.9e-15 | 24.2 | 1.4e-5 |
  | pair | 2 (0.507, 0.707) | 48 | 18 + offset | 18, 12 | 4.1e-14 Ry | 7.9e-14 | 28.5 | 2.9e-5 |

  The energies spread over 3.6e-3 and 6.7e-3 Ry. On the pair the inversion and the twofold
  axes swap the two sites, so both the frames of two sites and a reversal that swaps them
  enter.
  - `B` comes back to 1e-11.
  - `J` comes back as `J + D c0_i c0_j`, with `c0 = Tr(B^T Q_u B)/2` the constant part of
    the quadrupole. This is right: the hand term `D (e.e) w_i w_j` holds a Heisenberg part,
    and the seed `(e_i . e_j)` takes it. So the name of a fitted coefficient is that of its
    seed, and a physical model maps onto the seeds only after such a split.
- **Slopes inside a fit** (diamond, offset, J1, B1 and J2). The energies and `dE/dq` of two
  spirals are written in the test from the bonds found by length, with a derivative written
  by hand. The 2 + 6 rows give the four parameters to 1e-12 and the slopes to 1e-12, and with
  `energy_sigma = 1e-5` the errors are finite. The same two states without slopes are refused.
  With the opposite sign on the slopes, the slope residual is above 1e-3. The slope rows also
  match a central difference of the row to 1e-8. That the slope of `SpiralGradient` is taken
  at fixed turning-frame phases was read in `forces/spiral.py`, and not run against an SCF.
- **A stated subgroup** (FeO, the four operations E, i, the twofold axis [1-10] and the mirror
  of the same normal, which keep a `d_z2` minority seed).
  - Under the 12 operations the three Fe1-Fe1 bonds in the (111) plane are one star, and the
    seed of `R = (0,-1,1)` is named dependent on that of `R = (1,-1,0)`.
  - Under the four the star splits into 2 (`R = (1,-1,0)` and its partner) and 1 (along
    [1-10]).
  - The bilinear orbital seeds keep 3 invariants on the star of 2 (stabiliser {E, i}, with i
    reversing: (4 + 2)/2) and 2 on the star of 1 (C2h: (4 + 0 + 2 + 2)/4). Both are the hand
    counts.
  - An operation that the `OrbitalBasis` does not have is refused by name.
- **The guard, biquadratic against bilinear at 2R** (simple cubic, flat spirals). The message
  is
  `-1 [offset] -0.6667 [0-0 R=(1,0,0): (e_i.e_j)^2] +0.3333 [0-0 R=(2,0,0): (e_i.e_j)] = 0`.
  These are the three columns of `(e.e)^2 = (1 + cos 2x)/2` summed over the star of three
  bonds. Twelve random noncollinear supercells separate them.
- **The guard, the four-state Ising form** (diamond, nearest-neighbour bond, labels with no
  stated relation).
  - The first version carried `h` only, and its claim "with the two (--) states added, the
    fit is exact" held only for energies built without the odd bond term. The version after
    the review is in "After the review", finding 3.
- **Ising labels related by a site mirror** (the pair, `theta_- = 2 alpha - theta_+` for the
  named mirror of site 0).
  - 8 of 12 operations send a label to a third state, so 4 are kept: E, the mirror, the
    inversion and the twofold axis.
  - The single-ion seed is named as vanishing, and there is no warning about `h`.
  - With two unrelated angles, only E and the inversion are kept. The model carries `h` and
    warns twice.
- **`suggest_states` with its options** (diamond, Ising labels, J, K and D with the `h` it adds).
  With `axes=(2,)`, `orbital_choices=(1, -1)` and the ferro (++) state in `existing`, it
  picks five states. Every one keeps the first two primitive vectors, and with the existing
  state the rows have full rank in the five parameters (offset, h, J, K, D). With one orbital pattern
  (`orbitals=[1, -1]`) in one cell, it names an unreachable combination.
- **The refusals** fire with their names: a constant term, an orbital term without labels,
  Ising angles without a basis, `sigma^2`, a group that maps a magnetic atom onto one that is
  not, an operation outside the basis, and a complex label.
- **`suggest_states`** (diamond, J1, B1, J2, J3, up to two cells). It finds 5 distinct rows.
  It names `-1 [offset] -0.25 [0-1 R=(0,0,0): (e_i.e_j)^2] = 0` as unreachable, since
  `(e.e)^2 = 1` on a collinear state. It picks four states of full rank in the other
  parameters, with a condition of 1.05.
- **Leave-one-out against the hat matrix**: `y - r/(1 - h_ii)` equals the explicit refit to
  1e-10 on 8 spirals. With three states for three parameters, the errors are `None` and every
  state is unpredictable.
- **A complex orbital label is refused** by name.

## What the checks found

- **On a bond from an atom to its own image, an antisymmetric orbital bond term needs a
  period of at least three along the bond.** The term is `tau_i x tau_j` on a bond `(i, i, R)`
  that no operation reverses, which is the case of the pair's in-plane A-A bond (count 3). It
  sums to zero on every flat spiral, since both ends carry the same label and are pulled back
  with the same matrix. It also sums to zero on a supercell whose period along the bond is
  two. Between two sublattices this is not true: under the subgroup S6 of FeO the nearest
  Fe1-Fe2 bond keeps all four bilinear seeds, and a flat spiral with two labels fixes the
  antisymmetric one (the review, finding 7). The first version of the cluster test used period-two supercells and spirals, and the
  guard refused the fit, naming the two antisymmetric seeds (with and without `e.e`). Period
  four along the in-plane bonds fixes them.
- **The nearest-neighbour `J` of a spin-orbital fit is not the `J` of a physical model.** It
  is the coefficient of the seed `(e_i . e_j)`, which absorbs the constant part of any
  `(e.e) x orbital` coupling (see the cluster test above).
- One test representative was wrong at first. The third shell of diamond is `(0, 1, (-1, 0,
  0))` at 0.829 alat, not `(0, 1, (1, 1, -1))` at 1.299. Only the incommensurate spirals of
  the cluster test saw it: on the small supercells the two bonds coincide modulo the cell.

## The trap check

The twelve items were walked over the diff. This was a self-review, and the second read by
another model is open.

- **Index order (item 9).** This is the trap this stage walks into. It was re-derived from
  `F(X) = sum_g f(g^-1 X)`, with `(g^-1 X)_i = W(g, i)^T tau_{g(i)}`. In the code `pa` and
  `pb` are the pull-backs of `i` and `j` under `g`, and they are applied at `g(i)` and
  `g(j)`. The cluster test with `W` in place of `W^T` fails by 1.4e-5 (FeO) and 2.9e-5 (the
  pair), against 1e-14 when right. The spiral angle difference is
  `phi_b - phi_a - 2 pi q . (d + tau_b - tau_a)`, and it agrees with `sublattice_exchange`
  and with the supercell row.
- The rest is clean. Everything is host NumPy with no gradient, no k-set and no band
  diagonal. The `1j` in `_factor` is host arithmetic for `cos n theta` and `sin n theta`, as
  in the Stage 1 read-out code.

## What is open

- **No SCF energies.** The four-state demonstration on FeO is in the notebook item of the
  plan, so it was not run here. The D22 runs were optional and were not made.
- **The model is isotropic in spin.** There is no spin-orbit term, no single-ion spin
  anisotropy and no Dzyaloshinskii-Moriya term, and time reversal and spin flips of the group
  are not used. A `tau^y` label is refused.
- **The rank reduction is numerical.** It uses random periodic states, with tolerances of
  1e-9 (vanishing) and 1e-7 (dependent) relative to the seed. A near-dependence below them
  would be read as a dependence. Nothing measured came near.
- **The names of the invariants depend on the order of the terms**, because the reduction
  keeps the first independent seed. The span does not depend on it.
- **`suggest_states` enumerates by brute force.** For `nmag` magnetic atoms it makes
  `2^(ncell nmag - 1)` patterns per supercell, times the orbital choices, and refuses above
  `max_candidates`. Spirals are not candidates.
- **The slopes and the energies are weighted** by `slope_sigma` and `energy_sigma`.
  `slope_sigma` defaults to `energy_sigma`, and both to 1 (Ry per unit of `q` and Ry) when
  neither is given; `slope_sigma` alone is refused. A fit with slopes should state both.
- **The sign convention is a choice for the caller to confirm.** Every term carries the minus
  sign of `J`. So the plan's `2K + 2h` reads `-(8K + 2h)` here at `D = 0`, with four bonds
  per cell.
- **Not checked:**
  - a cell with more than one doublet per site used at once (the model takes one doublet per
    atom);
  - Ising labels with a basis on a cell with spin-flip operations;
  - a hexagonal or cubic site;
  - a mixed fit of supercells, spirals and slopes with noise.

## After the review (2026-11-30)

The second read is `REVIEW.md` (commit `8c74e4d4`). First `spin-orbital-model` was merged in,
with the Stage 1 fixes (`operation_key`, `find_operation`, `require_group` and `subgroup` in
`system/symmetry.py`), and the 23 tests passed unchanged. Each finding, fixed or not:

1. **The rank guard: fixed.** A column whose norm is below `1e-10` of the largest column norm
   is named "is zero on every state" before the singular value decomposition, in the guard,
   in the condition number and in `suggest_states` (`_column_scale`). The other relations come
   from the reduced row-echelon form of the null space, one pivot with coefficient 1 per
   relation (`_reduced_null_space`).
   - The reviewer's FeO case (eight collinear states, `J` and `(e.e) tau` on the nearest
     bonds, column norms below 1e-14) is now refused, and both orbital columns are named zero.
     It was fitted with errors of 2.9e9 Ry before.
   - On three draws of ten spirals, `tau_i tau_j` on the in-plane Fe1-Fe1 bond gives the same
     message: `[cos(th_i) sin(th_j)] is zero on every state; +1 [offset] +0.6667 [cos(th_i)
     cos(th_j)] = 0`. Before the fix it gave three different relations.
2. **The test of the pull-back: fixed.** A new test moves a supercell state on the cell
   "four" by each of its 24 operations with `D` alone (no `transform_tau`, no `O_g`). In
   "four", 14 atom maps are not their own inverse and the two ends of a bond turn
   differently. The model has 33 columns over three bonds, orders up to `(2, 1)`, and three
   site orders.
   - Every row stays the same to 7.2e-15.
   - With `pa` and `pb` exchanged (through the new helper `_end_pullbacks`) a row moves by
     0.55, and with `W` in place of `W^T` by 1.09.
3. **Unrelated Ising labels: fixed.** On an orbit whose two labels no site operation
   exchanges, the model now adds `(e_i.e_j)^p sigma_i` and `sigma_j` beside every
   `sigma_i sigma_j` bond term, as well as `h`. These are named in `ising_added`, and the
   note says that the exchange of a `(++)` bond may differ from that of a `(--)` bond.
   - Diamond with `J' = 0.0006` in the hand energies:
     `E(++) - E(+-) = -(8K + 8D (e.e) + 2h + 8J' (e.e))`.
   - The four states are refused with two relations, asserted as the whole message:
     `+1 [offset] +1 [site 0: s] -0.25 [s_i s_j] = 0` and
     `+1 [(e_i.e_j)] +1 [(e_i.e_j) s_i s_j] -2 [(e_i.e_j) s_i] = 0`.
   - The six states fix the six numbers exactly, with the odd coefficient `2 J'`, and leave
     no degree of freedom.
   - The record's earlier "with the two (--) states the fit is exact" held only without `J'`,
     and it is replaced.
4. **The errors: fixed.**
   - With a stated `energy_sigma` the errors equal `sigma sqrt(diag (A^T A)^-1)` to 1e-12.
   - Over 300 draws of noise on eight spirals, the scatter of the parameters and the rms of
     the errors from the residual both equal it within 15 per cent.
   - The leave-one-out with slopes equals a refit by hand without the rows of the state, to
     1e-14, with noise on one slope so that the slope rows matter.
   - `energy_sigma = 1e-3` and `slope_sigma = 1e-2` give the parameters of a weighted
     least squares written in the test.
5. **A stated set that is not a group: fixed.** `_group` matches operations with
   `find_operation` (rotation and translation; the flags do not act on these terms) and calls
   `require_group`. The identity with one threefold rotation of FeO is refused, with and
   without a basis.
6. **`ising=True` with the full crystal group: fixed by a note and a warning.** They say that
   the labels are taken as invariant under every operation, and that a bond-dependent model
   needs `symmetries=` (the group that keeps the orbital pattern) or the angles with a basis.
   On diamond the warning names the 48 operations.
7. **The claim on `tau_i x tau_j`: corrected** in "What the checks found" and in the comment
   of the test. It holds for a bond from an atom to its own image, and not between two
   sublattices.
8. **`slope_sigma` alone: refused**, and the docstring states the defaults.
9. **The four-state test: fixed.** The hint about the reversed state is added only when a
   column odd in the labels is in a relation, and the test asserts the whole message.
10. **The orbital coefficients: fixed by a test.** On "four", the column of
    `(e_i.e_j) cos(th_i) cos(th_j)` equals `-|star|` times the average over the 24 operations
    of the seed written through `psi`, with `D` alone, to 1e-13 on three states.

The remarks of the review on the record:

- **The default `count` of `suggest_states`: fixed.** It now subtracts the rank of
  `existing`: the Ising suggestion with one existing state picks the parameters minus one.
- **The cell "four": added.** It is the cell that sees the order of `pa` and `pb`.
- **The trap check: corrected.** It said "the rest is clean". The residue trap did apply to
  the rank guard (finding 1), and the index-order item rested on a test that did not see `pa`
  and `pb` exchanged (finding 2). Both are now covered.

Also changed: `BondTerm` stores its bond as `(int, int, tuple)`, so a term built from a list
can be compared and hashed.

`tests/unit/test_mapping.py` has 30 tests, all passing alone through `py1.sh` (76 s; the test
on "four" is the longest, now one draw).
