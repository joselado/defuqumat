# I17, the magnetic half. Symmetrised projected DOS of a magnetic spin-orbit run

Status: done, for norm-conserving, ultrasoft and PAW datasets. The refusal in
`defuqumat/projwfc/projections.py:atomic_projections` (`lspinorb and domag` with the group in use)
is removed; `_spin_orbit_symmetry` no longer refuses an operation with `t_rev = 1`. Measured on
fcc nickel along z, (1,1,1) and (1,2,0) and on hcp cobalt along c (two atoms, time-reversed
operations that exchange them), each wedge against its closed grid and against `projwfc.x`'s own
symmetrised wedge. Branch `nc/I17-mag`.

## What was missing

`sym_proj_so`'s `domag` branch (`PP/src/projections_mod.f90:319-421`). A magnetic run makes no
Kramers average, and under an operation with `t_rev = 1` the output column `ind0` is contracted
with column `ind = 2 jj + 2 - ind0` of `d_matrix_so`'s `D^j`, which is the row of `-m_j`. Nothing
else changes: no conjugation of `proj0`, no phase, and `D^j` is the plain rotation of the spatial
operation for every operation (`d_matrix_so.f90` imports `nsym, sr` and calls `find_u(sr)`; it
never reads `t_rev`).

Why this is right: `T |j m_j> = eta |j, -m_j>` with `|eta| = 1`, and `T` commutes with every
rotation, so for `theta = R T` the column is carried to `eta R^{-1} |j, -m_j>` and the phase
drops out of the modulus.

The code (`_spin_orbit_symmetry`): the `D^j` tables are built from the **unitary** SU(2) of each
operation (`spin_rotations` on the group with `t_rev` stripped), and a time-reversed operation
takes the row `size - 1 - m` of its block. The trap this avoids: `spin_rotations` already carries
`i sigma_y U*` for a time-reversed operation, and pushing that through the unitary formula
`conj(M_j) A M_j^T` gives neither QE's operator nor a unitary one, because an antiunitary
operation needs the same conjugation on both `M_j` factors (`M_j A' M_j^T`). That variant is the
"naive" control below; it loses 4.6 of 17.7 electrons. The controls are reached through a
private `_time_reversed` argument of `build_projection_symmetry` (`"flip"` is QE's rule and the
default; `"unitary"`, `"naive"`, `"drop"` exist only for the measurement and the slow test).

## The cells

fcc nickel, one atom, `ecutwfc = 60`, unshifted 4x4x4, `conv_thr = 1e-10`, `mv` smearing 0.02 Ry,
`mixing_beta = 0.3`, `Ni.rel-pbe-nc-dojo.UPF` (norm-conserving, fully relativistic):

- `ni-soc-z.in`, moment along z: 16 operations, 8 time-reversed (the two-fold axes in the xy
  plane and their products with inversion), 13 points;
- `ni-soc-111.in`, along (1,1,1): 12 operations, 6 time-reversed, 13 points;
- `ni-soc-120.in`, along (1,2,0): 4 operations, 2 time-reversed (`C2z T` and `sigma_z T`),
  24 points;
- `ni-soc-111-us.in` and `ni-soc-111-paw.in`, the (1,1,1) cell with
  `Ni.rel-pbe-spn-rrkjus_psl.1.0.0.UPF` and `Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF` at 35/280 Ry
  (under the suggested 75/478: these checks are identities between runs of one input);
- `co-hcp-soc-z.in`, hcp cobalt with the moment along c, `Co.rel-pbe-nd-rrkjus.UPF` (ultrasoft),
  25/200 Ry, unshifted 3x3x2: 24 operations, 12 time-reversed (the in-plane two-fold axes and
  their products with inversion), 6 points. **Two atoms**, and 6 of the 12 time-reversed
  operations exchange them, so this is the cell where the atom index of the gather (`irt`) is
  exercised under `t_rev = 1`. An antiferromagnet cannot be this cell in `pw.x`: two opposite
  moments need two species there, and `sgam_at` never maps an atom onto another species.

Each has a `-nosym` twin with `nosym` and `noinv` (the whole grid: 64 points for nickel, 18 for
cobalt), except the ultrasoft nickel one (below). All runs on this workstation under the
session's one-python 4 GB cap, 2026-11-26 and 27; the nickel numbers at `b5ea5f89` with the
ultrasoft/PAW guard switched off in the working tree, which computes what the final commit
computes (the later commits change docstrings, tests, the guard and one `ValueError`), the cobalt
numbers at `f8238603` plus that `ValueError`. The harnesses are in
`notes/incompat/I17-mag-harness/` (`run_cell.py` runs one SCF and saves the projections under
every rule, `compare.py` the wedge against its closed grid, `perk.py` the rules point by point,
`compare_qe.py` the wedge against `projwfc.x`, `shapes.py` the symmetry count and FFT grid
against the references), run with `PYTHONPATH` at the worktree. Wedge SCF 30 to 60 s, closed
grid 35 to 260 s.

Ground states. The wedge and its closed grid agree in energy to 4.5e-13 Ry (the three
norm-conserving directions) and 5.0e-9 Ry (PAW), and in moment to 1.3e-5 Bohr mag (nothing holds
the closed grid's moment on the axis, and it drifts that far). `|m|` is 0.617 Bohr mag/cell
(norm-conserving), 0.633 (ultrasoft), 0.658 (PAW). `pw.x` 7.5 on the wedges: -335.16713595 Ry
against this code's -335.16713623 (norm-conserving, all three directions), -338.10958700 against
-338.10958705 (ultrasoft), -427.70054238 against -427.70054245 (PAW).

## The identity: the symmetrised wedge against the closed grid

The occupation-weighted charge of each `|j m_j>` column, `sum_k sum_n f_nk |<phi_c|S|psi_nk>|^2`,
largest difference over the 20 columns, in electrons. The first row is the scale: the closed
grid's largest `q(m_j) - q(-m_j)`.

| | z | (1,1,1) | (1,2,0) | (1,1,1) PAW | Co, c |
|---|---|---|---|---|---|
| scale, closed grid `max |q(m_j) - q(-m_j)|` | 0.137 | 0.079 | 2.8e-6 | 0.082 | 0.457 |
| **QE's rule (the `-m_j` row)** | **3.7e-8** | **1.2e-6** | **1.4e-6** | **1.7e-6** | **1.6e-6** |
| time-reversed operations treated as unitary | 6.8e-2 | 4.0e-2 | 6.5e-3 | 4.1e-2 | 0.23 |
| `i sigma_y U*` through the unitary formula ("naive") | 0.44 | 0.44 | 0.44 | 0.44 | 0.43 |
| time-reversed operations dropped | 3.7e-8 (null) | 1.2e-6 (null) | 6.5e-3 | 1.7e-6 (null) | 1.6e-6 (null) |
| QE's row, but the column's own atom gathered ("irt") | (one atom) | (one atom) | (one atom) | (one atom) | 1.3e-2 |
| no symmetrisation | 3.7e-8 (null) | 1.6e-2 | 6.5e-3 | 1.8e-2 | 2.5e-2 |

The ground states: wedge and closed grid 3.3e-8 Ry apart on cobalt, moment 4.405 Bohr mag/cell
on both to 1.5e-5. The shell sums (over `m_j` in each `(n, l, j)` shell) agree to 2e-8 to 8e-8
under every rule on the one-atom cells, as they must, so the rule lives entirely in how the
weight is split among the `m_j`; on cobalt they agree to 7e-7 under QE's rule and the unitary one,
and the unsymmetrised wedge misses them by 6.3e-3, the atoms' share. The "irt" mutation misses by
half of the unsymmetrised wedge. That is the expected ratio here: every operation is diagonal in
`m_j` (moment along c), the time-reversed half of the average carries half the weight, and half
of the time-reversed operations move the atom, so gathering the own atom there leaves a quarter
of `|p_A|^2 - |p_B|^2` where no symmetrisation leaves a half.
We read the 1e-6 floor off z as the closed grid's moment drift (1e-5 off the axis), which moves
the weights of columns quantized along z at first order for a moment off z and at second order
for a moment on z, where the floor is 3.7e-8; this reading was not measured separately.

The ultrasoft nickel cell has no closed grid. Its `nosym`/`noinv` twin (written, run, and not
committed) did not converge in 100 iterations at `ecutrho = 280`, in `pw.x` 7.5 (estimated SCF
accuracy 2.4e4 Ry at the end; from the second iteration on, the second number of `pw.x`'s
"negative rho (up, down)" line reads 0.97, and at `nspin = 4` that number is the fraction of grid
points where `|m| > n`, `v_of_rho.f90:585`, so the closed-grid run sits in an unphysical
magnetization from the start, where the wedge never prints the line) and in this code (100
iterations, not converged, 0.35 Ry below the wedge, moment off (1,1,1)). A `pw.x` run at
`ecutrho = 480` showed the same line (0.85 to 0.99) and estimated accuracies of 1.7e3 to 2.4e4 Ry
over its first 10 iterations and was stopped there; this code was not run at 480. The wedges converge in both codes in 16 or 17
iterations. So the ultrasoft nickel check is `projwfc.x`, below; the ultrasoft closed-grid
identity is cobalt's, which converges.

**Which controls are nulls, and why.** Along z every operation is diagonal in `m_j` once the
time-reversed ones take the `-m_j` row, so the average changes no column: dropping the
time-reversed operations and not symmetrising at all agree with QE's rule to 1e-15 at every k,
and only the row tells the rules apart. Along (1,1,1) the matrices are dense, but dropping the
time-reversed operations is still an exact null at every k (2e-16): the two-fold axis (1,-1,0)
with time reversal is in the group and sends z to -z, the part of the average the time-reversed
operations carry is odd under every time-reversed operation, and an operator odd under one that
reverses z has no diagonal element in a basis quantized along z (its `q = 0` multipole
components are the values of its angular function at the pole). The (1,2,0) cell was added for
this: its only time-reversed rotation is about z itself, and there every wrong rule misses. On
that cell the closed grid has no `m_j` asymmetry at all (in-plane moment), so what it tests is
that the wedge's unequal `m_j` and `-m_j` weights are averaged by the time-reversed operation and
by nothing else; at single k-points the wrong rules miss by up to 0.2.

## Against `projwfc.x` on the same wedge

`lsym = .true.` and `filproj` for ten decimals (`tests/data/qe/reference.<stem>.projwfc_up`,
`reference.projwfc.<stem>` and the `pdos_*` files, generated by `tools/generate_reference.py
ni-soc-z ni-soc-111 ni-soc-120`, `... ni-soc-111-us ni-soc-111-paw` and `... co-hcp-soc-z`,
with `PW_X` and `PROJWFC_X` set to the local 7.5 binaries). `projwfc.x` prints
"ngauss,degauss= -1 0.020000", the run's cold smearing, and symmetrises with the run's magnetic
group: our time-reversed-as-unitary rule misses its numbers by 0.08 to 0.37 where QE's row agrees
to the codes' floor.

**The two codes reduce a magnetic grid to the same stars and weights but not to the same
representatives or order** (point by point the lists differ by up to 2.0 in units of 2 pi/a; the
same representative at 10 of 13 points along z, 8 of 13 along (1,1,1), 11 of 24 along (1,2,0),
6 of 6 on cobalt). This is a finding beyond this item: anything that compares a magnetic
noncollinear wedge with `pw.x` point by point by index (eigenvalues, per-k projections) would
misread it; no fast test does that today. Here each `projwfc.x` point is matched to the wedge
point of its star, since a symmetrised projection is the same everywhere on a star.

The quantity is each column's occupied sum at each k, `sum_n f_nk |<phi_c|psi_nk>|^2` with the
filling `f` between 0 and 1, largest difference over columns and points:

| | z | (1,1,1) | (1,2,0) | (1,1,1) US | (1,1,1) PAW | Co, c |
|---|---|---|---|---|---|---|
| occupied eigenvalues, largest difference (eV) | 6.8e-4 | 5.7e-4 | 6.4e-4 | 2.3e-4 | 2.3e-4 | 1.4e-2 |
| **occupied sum per k, QE's rule** | **5.4e-4** | **4.9e-4** | **1.1e-4** | **7.6e-5** | **1.6e-4** | **1.9e-3** |
| time-reversed treated as unitary | 0.37 | 0.15 | 7.9e-2 | 0.16 | 0.16 | 0.39 |
| naive | 0.48 | 0.44 | 0.44 | 0.44 | 0.44 | 0.48 |
| time-reversed dropped | 5.4e-4 (null) | 4.9e-4 (null) | 7.9e-2 | 7.6e-5 (null) | 1.6e-4 (null) | 1.9e-3 (null) |
| own atom under time reversal ("irt") | | | | | | 9.5e-2 |
| no symmetrisation | 5.4e-4 (null) | 0.13 | 7.9e-2 | 0.13 | 0.13 | 0.19 |
| per band, degenerate groups (1e-5 Ry) summed, QE's rule | 1.8e-3 | 3.8e-3 | 2.7e-3 | 2.6e-4 | 4.4e-4 | 5.8e-3 |
| Loewdin charges, spilling | every printed digit | every printed digit | every printed digit | every printed digit | every printed digit | p and d 3e-4 off |
| PDOS, `m_j` columns, largest difference / the cell's largest curve | 2.7e-3 | 2.6e-3 | 2.7e-3 | 3.3e-3 | 3.0e-3 | 7.0e-3 |

On cobalt the floor is the two ground states, not the projection: the occupied eigenvalues of the
two codes differ by a median 2e-3 to 3e-3 eV at every point, deep bands included (7.5e-3 at a
band 6.3 eV below the Fermi level), the total energies by 8.6e-6 Ry (pw.x -149.04727018,
here -149.04727878), and the Loewdin p and d charges by 3e-4 (0.9756 against 0.975316, 7.6900
against 7.690345). Its cause is not known and was not chased. **Found 2026-11-27 (P201, `notes/incompat/xxxiii3.md`): the cause is the default `noncollinear_gga = 'grad_m'` against `pw.x`'s Kubler form.** Under `'kubler'` the eigenvalues of this cell meet `pw.x` to 1.7e-4 eV at `conv_thr` 1e-10 (1.4e-5 at 1e-13, where both codes stall on the Kubler form's floor) and the totals to 2.0e-8 Ry. What is known: it is not the
symmetry and not the grid. `pw.x`'s own wedge and closed grid agree to 1e-8 Ry (-149.04727018
and -149.04727019), as this code's do to 3.3e-8, and both codes take the same 24 operations and
the same 24x24x36 FFT grid. It is in the eigenvalues, which no symmetrisation of a projection
touches, and the wrong rules are still a factor 50 or more above QE's on this cell.

The symmetry count and the FFT grid of all six new references agree with this code's (16, 12, 4,
12, 12, 24 operations; 24^3, 24^3, 24^3, 25^3, 25^3, 24x24x36), checked without an SCF by
`I17-mag-harness/shapes.py`, which is what the slow `tests/regression/test_shapes_against_qe.py`
will assert on them.

The floor here is the two codes, not the symmetrisation: along z the symmetrisation changes
nothing (the unsymmetrised wedge gives the same 5.4e-4), and with the dojo dataset the occupied
eigenvalues of the two codes are 6e-4 eV apart where the psl ones are 2e-4 eV apart. Band by band
it is a few 1e-3 on the norm-conserving cells: the worst band sits 1.4 to 2.2 eV below the Fermi
level (on the (1,2,0) cell its neighbours are 3e-3 and 4e-2 Ry away), so the two Hamiltonians mix
it with its neighbours differently, and the occupied sum per k is blind to that. The Loewdin charges are blind to the `m_j` rule on one atom
(they agree under every rule); the `m_j` columns of the PDOS files are not, and they agree to the
three significant digits the file prints.

## What still refuses

Nothing of this item. One new error, for a caller rather than a user:
`build_projection_symmetry` with a group that has time-reversed operations and `domag=False`
raises `ValueError` ("pass domag=True"), because it would otherwise hand back the `-m_j` row and
the nonmagnetic Kramers average together. `atomic_projections` always passes the run's `domag`,
and `magnetic_symmetries` builds such a group only under `domag`, so no input reaches it.

What was not exercised: the ultrasoft closed grid on nickel (it diverges in both codes, above;
the ultrasoft dataset is checked against `projwfc.x` on the wedge, and on cobalt against its
closed grid, which converges); an antiferromagnet whose sublattices are one species
(`STARTING_MOMENTS`, this code only), where the time-reversed operations would swap atoms of
opposite moment, has no `pw.x` counterpart and was not run.

## Tests

- `tests/unit/test_projwfc.py::test_a_time_reversed_operation_takes_the_m_j_partners_row`
  (fast, no SCF, under 0.8 s): on the (1,1,1) group, QE's flipped row against the antiunitary
  operator built on the product basis, `M_j (D^l x conj(i sigma_y U*)) M_j^T`, row by row up to
  a phase, to 1e-12; the antiunitary operator keeps each `j` shell to 1e-12; the unflipped row
  and the naive formula miss; `build_projection_symmetry`'s tables are QE's rows; and the
  `ValueError` above fires.
- `tests/unit/test_projwfc.py::test_a_symmetrised_magnetic_spin_orbit_projection_is_not_refused`
  (`nc`, `us-paw`): the old refusal does not fire (it replaces `..._is_refused_by_name`).
- Slow, written and not run: `tests/regression/test_spinor_projection_symmetry.py::
  test_the_magnetic_spin_orbit_wedge_reproduces_the_closed_grid` (z, (1,1,1), (1,2,0), PAW,
  cobalt, every control the cell can see, 1 to 6 minutes each) and
  `::test_the_magnetic_spin_orbit_wedge_matches_projwfcs_own` (the six wedges, about one minute
  each). The slow `tests/regression/test_shapes_against_qe.py` now also reads the six new
  `reference.out.*` files (symmetry count and FFT grid); it was not run either.

## User guide

`docs/guide/dos.md`, the "Limits" note: the sentence "A magnetic spin-orbit run with symmetry
gives an error ..." is replaced by what is done and checked.

## README

No cell changes: the row "**Projected density of states**, by atom, $l$, $m$ and $j$" already
carries QE's tick, and the symmetrised magnetic projection is `projwfc.x`'s default too.

## Correction, 2026-11-27 (P201, `notes/incompat/xxxiii3.md`)

The floor called "the two codes" above, on every magnetic cell of the `projwfc.x` table, is the default
`noncollinear_gga = 'grad_m'` against `pw.x`'s Kubler form. Rerun under `'kubler'`, the occupied sum per k
with QE's rule is 1.3e-5 (z), 1.5e-6 (1,1,1), 1.3e-6 (1,2,0), 1.3e-6 (ultrasoft), 2.0e-6 (PAW) and 2.3e-6
(cobalt), and the occupied eigenvalues meet `projwfc.x`'s print to its 5e-5 eV rounding. The test's
`projwfc.x` comparison now runs under `'kubler'` at 1e-4 on all six cells.
