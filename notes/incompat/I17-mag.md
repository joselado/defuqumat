# I17, the magnetic half. Symmetrised projected DOS of a magnetic spin-orbit run

Status: done for norm-conserving and PAW datasets; an ultrasoft dataset stays refused (see
"What still refuses"). Branch `nc/I17-mag`.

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

The code (`defuqumat/projwfc/projections.py:_spin_orbit_symmetry`): the `D^j` tables are built
from the **unitary** SU(2) of each operation (`spin_rotations` on the group with `t_rev`
stripped), and a time-reversed operation takes the row `size - 1 - m` of its block. The trap
this avoids: `spin_rotations` already carries `i sigma_y U*` for a time-reversed operation, and
pushing that through the unitary formula `conj(M_j) A M_j^T` gives neither QE's operator nor a
unitary one, because an antiunitary operation needs the same conjugation on both `M_j` factors
(`M_j A' M_j^T`). That variant is the "naive" control below; it loses 4.6 of 17.7 electrons.

## The numbers

Cells: fcc nickel, one atom, `Ni.rel-pbe-nc-dojo.UPF` (norm-conserving, fully relativistic),
60 Ry, unshifted 4x4x4, `conv_thr = 1e-10`, `mv` smearing 0.02 Ry, `mixing_beta = 0.3`; the
moment along z (`ni-soc-z.in`, 16 operations, 8 time-reversed, 13 points), along (1,1,1)
(`ni-soc-111.in`, 12 and 6, 13 points) and along (1,2,0) (`ni-soc-120.in`, 4 and 2, 24 points).
PAW: `ni-soc-111-paw.in`, `Ni.rel-pbe-spn-kjpaw_psl.1.0.0.UPF` at 35/280 Ry, otherwise the
(1,1,1) cell. Each has a `-nosym` twin with `nosym` and `noinv` on the whole grid (64 points).
All runs on this workstation, one python under a 4 GB cap, 2026-11-26/27, at commit `b5ea5f89`
plus the measurement switch (the harness is `I17mag/run_cell.py` in the session scratchpad).

Ground states. The wedge and its closed grid agree in energy to 4.5e-13 Ry (z, (1,1,1),
(1,2,0)) and 5.0e-9 Ry (PAW), and in moment to 1.3e-5 Bohr mag (the closed grid's moment is
held by nothing, and drifts that far off the axis). The moments are 0.617 (NC) and 0.658
(PAW). `pw.x` 7.5 on the wedges: -335.16713595 Ry against this code's -335.16713623 (NC, all
three directions) and -427.70054238 against -427.70054245 (PAW).

**The identity: the symmetrised wedge against the closed grid**, the occupation-weighted charge
of each `|j m_j>` column, `sum_k sum_n f_nk |<phi_c|S|psi_nk>|^2`, largest difference in
electrons. The scale is the closed grid's largest `q(m_j) - q(-m_j)`.

| | z | (1,1,1) | (1,2,0) | (1,1,1) PAW |
|---|---|---|---|---|
| scale, closed grid `max |q(m_j) - q(-m_j)|` | 0.137 | 0.079 | 2.8e-6 | 0.082 |
| **QE's rule (the `-m_j` row)** | **3.7e-8** | **1.2e-6** | **1.4e-6** | **1.7e-6** |
| time-reversed operations treated as unitary | 6.8e-2 | 4.0e-2 | 6.5e-3 | 4.1e-2 |
| `i sigma_y U*` through the unitary formula ("naive") | 0.44 | 0.44 | 0.44 | 0.44 |
| time-reversed operations dropped | 3.7e-8 (null) | 1.2e-6 (null) | 6.5e-3 | 1.7e-6 (null) |
| no symmetrisation | 3.7e-8 (null) | 1.6e-2 | 6.5e-3 | 1.8e-2 |

The shell sums (over `m_j` in each `(n, l, j)` shell) agree to 2e-8 to 8e-8 under every rule, as
they must on a one-atom cell; the rule lives entirely in how the weight is split among `m_j`.

**Which controls are nulls, and why.** Along z every operation is diagonal in `m_j` once the
time-reversed ones (the two-fold axes in the xy plane) take the `-m_j` row, so the average
changes no column: dropping the time-reversed operations and not symmetrising at all agree with
QE's rule to 1e-15 at every k, and only the row tells the rules apart. Along (1,1,1) the
matrices are dense, but dropping the time-reversed operations is still an exact null at every k
(2e-16): the two-fold axis (1,-1,0) with time reversal is in the group and sends z to -z, the
part of the average the time-reversed operations carry is odd under it, and an operator odd
under a rotation that reverses z has no diagonal element in a basis quantized along z (its
`q = 0` multipole components are the values of its angular function at the pole). The (1,2,0)
cell was added for this: its only time-reversed rotation is about z itself, and there every
wrong rule misses. On that cell the closed grid has no `m_j` asymmetry at all (in-plane moment),
so what it tests is that the wedge's unequal `m_j` and `-m_j` weights are averaged by the
time-reversed operation and by nothing else.

**Against `projwfc.x` on the same wedge** (`lsym = .true.`, `filproj` for ten decimals;
`tests/data/qe/reference.<stem>.projwfc_up`, generated by `tools/generate_reference.py
ni-soc-z ni-soc-111 ni-soc-120`). The two codes reduce the grid to the same stars and weights
but not always to the same representatives or order (z: 10 of 13 points the same, (1,1,1): 8 of
13, (1,2,0): 11 of 24), so each `projwfc.x` point is matched to the wedge point of its star.

| | z | (1,1,1) | (1,2,0) |
|---|---|---|---|
| occupied eigenvalues, largest difference | TBD | TBD | TBD |
| per band (degenerate groups summed), QE's rule | 1.8e-3 | 3.8e-3 | 2.7e-3 |
| per band, time-reversed as unitary | 0.50 | 0.29 | 0.20 |
| per band, no symmetrisation | 1.8e-3 (null) | 0.18 | 0.20 |
| occupied sum per k, QE's rule | TBD | TBD | 1.1e-4 |
| occupied sum per k, time-reversed as unitary | TBD | TBD | 7.9e-2 |
| Loewdin charges (s, p, d, total, spilling) | every printed digit | every printed digit | every printed digit |
| PDOS, every `m_j` column, largest difference / peak | 7.4e-3 / 2.72 | 6.0e-3 / 2.32 | 5.3e-3 / 2.00 states/eV |

The per-band agreement is a few 1e-3 and it is the two codes, not the symmetrisation: along z
the symmetrisation changes nothing (the unsymmetrised wedge gives the same 1.8e-3), and the worst
band sits 2.2 eV below the Fermi level with neighbours 3e-3 and 4e-2 Ry away, so the two
Hamiltonians mix it differently. The occupied sum at each k is blind to that mixing. The
Loewdin charges are blind to the `m_j` rule on one atom; the per-`m_j` PDOS columns are not, and
they agree to the three significant digits the file prints.

## What still refuses

- **An ultrasoft dataset**, magnetic spin-orbit with symmetry, by name
  (`atomic_projections`, `test_a_symmetrised_magnetic_spin_orbit_projection_is_refused_by_name`).
  The PAW case reaches the same tables through the same `S` with `qq_so`; the ultrasoft one was
  not measured, because its closed grid did not converge (TBD).
- One atom per cell: no time-reversed operation here maps an atom onto another, so the atom
  index of the gather (`irt`) is not exercised under `t_rev = 1`.

## Tests

- `tests/unit/test_projwfc.py::test_a_time_reversed_operation_takes_the_m_j_partners_row`
  (fast, no SCF): on the (1,1,1) group, QE's flipped row against the antiunitary operator built
  on the product basis, `M_j (D^l x conj(i sigma_y U*)) M_j^T`, row by row up to a phase, to
  1e-12; the antiunitary operator keeps each `j` shell; the unflipped row and the naive formula
  fail; and `build_projection_symmetry`'s tables are QE's rows.
- `tests/unit/test_projwfc.py::test_a_symmetrised_magnetic_spin_orbit_projection_is_refused_by_name`
  (the remaining guard fires) and `..._magnetic_norm_conserving_projection_is_not_refused`.
- Slow, written and not run: `tests/regression/test_spinor_projection_symmetry.py::
  test_the_magnetic_spin_orbit_wedge_reproduces_the_closed_grid` (the table above, every
  control a cell can see) and `::test_the_magnetic_spin_orbit_wedge_matches_projwfcs_own`.
