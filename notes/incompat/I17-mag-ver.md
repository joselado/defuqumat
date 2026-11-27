# I17 magnetic, the adversarial verification

Verifier's record of branch `nc/I17-mag` at `5b5c11e4`, on branch `nc/I17-mag-ver`. The
implementer's record is `notes/incompat/I17-mag.md`; this file only says what was checked again,
how, and with which numbers. Harnesses and logs are in `notes/incompat/I17-mag-ver/`.

## 1. The rule, derived before reading theirs

The question is what the symmetrised column `|<phi_{a j m_j}|psi>|^2` needs for an operation
`A = T S` of a magnetic group, with `S = {R|f}` the spatial part and `T` time reversal.

For an antiunitary `A`, `<A x|A y> = conj(<x|y>)`, so `<phi|A psi> = conj(<A^{-1} phi|psi>)` and
the modulus is `|<A^{-1} phi|psi>|`. `A^{-1} = S^{-1} T^{-1}`. `T` commutes with `J^2`, `L^2` and
every rotation, and reverses `J_z`, so `T^{-1} |l j m_j> = eta(m_j) |l j, -m_j>` with
`|eta| = 1` (the radial part is real, and the `i^l` of the Bloch sum turns into `(-i)^l`, one
phase per shell). `T` does not move an atom, so the centre goes where `S^{-1}` sends it, and that
is the same `irt` as for the unitary `S`. Then
`A^{-1} phi_{a, m_j} = eta(m_j) e^{i theta} sum_m' D^j(R^{-1})_{m', -m_j} phi_{b, m'}`, with
`b = irt(S, a)` and `e^{i theta}` the Bloch phase of the lattice vector and the fractional
translation. So

    |<phi_{a,m_j}|A psi>|^2 = | sum_m' D^j(R)_{-m_j, m'} <phi_{b,m'}|psi> |^2

where the unitary operation `S` gives the same expression with `m_j` in place of `-m_j`. The rule
is: the unitary `D^j` of the spatial rotation (built from `R` alone), its row of `-m_j`, no
conjugation, the same atom map. What the modulus kills is only what is constant across the sum
over `m'`: `eta(m_j)` (it depends on the output column, which is fixed), the Bloch and
fractional-translation phase (every `m'` sits on the one image atom `b`), the SU(2) sign of
`D^{1/2}` (an overall sign of `D^j` for half-integer `j`), and `(-1)^l` of an improper operation.
The relative phases inside the row of `D^j` do not drop, and they are the physics. A magnetic
group has no `T` alone, so there is no Kramers average.

This agrees with `sym_proj_so` (`PP/src/projections_mod.f90:346-351`, `ind = 2 jj + 2 - ind0`
under `t_rev = 1`; `d_matrix_so.f90` imports `nsym, sr` and calls `find_u(sr)`, it never reads
`t_rev`) and with the code: `_spin_orbit_symmetry` rebuilds the SU(2) from the group with `t_rev`
stripped and takes row `size - 1 - m`; `_spin_angle_matrix` builds the columns in increasing
`m_j = m + 1/2`, so that row is the `-m_j` one. `atom_mapping`, `cartesian_rotations` and so
`harmonic_rotations` never read `t_rev`, so the `irt` of `T S` is the one of `S`, as derived.

What a one- or two-atom cell cannot tell: `irt(S)` against `irt(S^{-1})`, since every swap of
two atoms is its own inverse. That choice is inherited unchanged from the unitary branch (measured
on many-atom cells before), and it is not touched by this change.

## 2. One row measured again: nickel along (1,2,0)

`tests/data/qe/ni-soc-120.in` and its `-nosym` twin as committed (60 Ry, unshifted 4x4x4,
`conv_thr = 1e-10`, `Ni.rel-pbe-nc-dojo`), with this verifier's harness (`I17-mag-ver/run.py`
saves the raw amplitudes `proj0`, `compare.py` contracts every rule in numpy from them). Group
2'/m', 4 operations, 2 time-reversed; 24 points against 64. Wedge SCF 45 s, closed grid 107 s.

| | this check | the record |
|---|---|---|
| energy, wedge minus closed grid | -4.5e-13 Ry | 4.5e-13 |
| moment, largest component difference | 1.3e-5 (closed grid `m_z` = 1.26e-5) | 1.3e-5 |
| closed grid's `max |q(m_j) - q(-m_j)|` | 2.80e-6 | 2.8e-6 |
| **the code's tables** | **1.40e-6** | **1.4e-6** |
| time-reversed operations as unitary | 6.52e-3 | 6.5e-3 |
| no symmetrisation | 6.52e-3 | 6.5e-3 |
| own atom under `t_rev` | 1.40e-6 (one atom, a null) | |
| Kramers average left on | 1.40e-6 (a null here) | |

The code's tables equal the hand-flipped unitary ones exactly (0.0), and the public
`atomic_projections` equals the numpy contraction of them to 2.1e-15. The floor is the closed
grid's drift: the flipped rule makes the wedge's `q(m_j) = q(-m_j)` on this cell, to 1.1e-16 (which is why
the Kramers average is a null), the closed grid has 2.80e-6 of asymmetry from its `m_z` of
1.26e-5, and 1.40e-6 is exactly half of it. The wrong rule misses by 4600 times the floor.

## 5. What else changed, read line by line

- **Callers.** `_spin_orbit_symmetry` has one caller, `build_projection_symmetry`. That has two
  in the package: `atomic_projections`, which passes the run's `domag`, and the P1 Kramers path,
  which passes `symmetries=None` (the identity, no `t_rev`). `atomic_projections` is reached only
  through `workflows/pdos.project_states`, so through `run_pdos` (`Calculator.get_pdos`, the
  CLI). `spin_rotations`, `harmonic_rotations` and `atom_mapping` are not changed. Nothing else
  now meets a time-reversed operation it did not meet before.
- **Downstream of the lifted refusal.** `run_pdos` goes on to `_projection_tetrahedra`, which
  folds the corners with `folded_grid(..., t_rev)`; that path was already live for a magnetic
  noncollinear run without spin-orbit coupling (`sym_proj_nc`, never refused), so it is not new
  code for this regime.
- **`tools/generate_reference.py`.** `filproj` adds `filproj = 'proj'` to a symmetrised
  `projwfc.x` run for the six stems, and only there (the `lsym = .false.` branch already had it,
  and the two branches are exclusive). The file lands as `reference.<stem>.projwfc_up` because
  `name[len('pdos.'):]` strips five characters and `proj.` is also five long: correct, by
  coincidence of length. A bare run of the tool (no stems) globs every `*.in` and skips each one
  whose `reference.out.<stem>` exists (`main()`, without `--force`), so it now also runs `pw.x`
  on the five new `-nosym` twins, which have none, and writes their `reference.out`; the six with
  a committed reference are skipped, and so are the `projwfc.x` cases. Nothing reads a twin's
  `reference.out`. A cost for whoever runs the tool bare, not a defect.
- **`test_shapes_against_qe.py`.** A hyphenated stem such as `ni-soc-111-paw` does not match the
  `reference.out.pw_<dir>-<stem>` pattern (it needs the `pw_` prefix), so it resolves to
  `tests/data/qe/ni-soc-111-paw.in`, which exists for all six new `reference.out.*` files.
  The other consumers of reference files glob by one stem; no fast test globs `reference.out.*`.
- **The 11 inputs** are physics as the record says (fcc nickel at 6.65 bohr, 60 Ry NC or 35/280
  augmented, hcp cobalt 4.74 bohr, c/a 1.62, 25/200), each `-nosym` twin differs only by
  `nosym`/`noinv`. They enter the fast sweep `test_collinear_symmetry.py::
  test_the_filter_changes_nothing_on_the_committed_collinear_inputs` (it parses every `*.in`);
  run below.
- **The guide's Limits note** (`docs/guide/dos.md`) says what the record measured (2e-6 electrons
  against the closed grid, `projwfc.x` on the same wedge, three kinds of dataset), in the simple
  register.

## 3. An antiferromagnet whose time-reversed operations swap the sublattices

Built in this code, which states a per-atom moment with a `STARTING_MOMENTS` card (`pw.x` cannot
put two opposite moments on one species). `I17-mag-ver/ni2-afm111.in`: fcc nickel with the
type-II order (NiO's without the oxygen), the rhombohedral cell that doubles fcc along (1,1,1),
expanded to a = 7.2 bohr, the two atoms at `±(1/4,1/4,1/4)` so that the operations that swap
them are point operations (the supercell rule switches the fractional translations off here),
moments `±(0.866, 0.866, 0.866)`, `Ni.rel-pbe-nc-dojo`, 40 Ry, unshifted 3x3x3, `mv` 0.02 Ry,
`conv_thr = 1e-10`; the twin adds `nosym` and `noinv` (27 points). The group was checked
before any SCF (`group.py`, `group.log`): -3'm', 12 operations, 6 time-reversed, and the
inversion and the two S6 among them exchange the atoms (`irt = [1, 0]`), with no fractional
translation. Since the quantization axis is z and the moment is along (1,1,1), the S6 `D^j`
are dense. Wedge 7 points, SCF 86 s; closed grid 27 points, 255 s.

The test is live: the closed grid's projected `<J_z>` (`sum_c m_j q_c` over an atom's columns)
is +0.2940 on one atom and -0.2940 on the other, its largest `|q(m_j) - q(-m_j)|` is 0.121, and
it holds `q_A(m_j) = q_B(-m_j)` to 9.7e-6 by itself, where `q_A(m_j) = q_B(m_j)` misses by
0.121.

| quantity, column charges in electrons | value |
|---|---|
| energy, wedge minus closed grid | 3.1e-11 Ry |
| net moment, closed grid (wedge: 0 by symmetry) | 1.4e-4 |
| **the code's tables against the closed grid** | **1.23e-5** |
| time-reversed operations as unitary | 6.05e-2 |
| own atom under `t_rev` | 3.02e-2 |
| Kramers average left on | 6.05e-2 |
| no symmetrisation | 7.46e-2 |
| a random phase per (operation, column) on the code's tables | 1.23e-5 (moves the projections by 1.7e-16) |

The floor follows the closed grid's moment drift on all three cells measured here, at about a
tenth of it: 1.3e-5 of drift gives 1.4e-6 (nickel along (1,2,0)), 1.5e-5 gives 1.6e-6 (cobalt),
and the antiferromagnet's 1.4e-4 gives 1.23e-5, with its closed grid off `q_A(m_j) = q_B(-m_j)`
by 9.7e-6 by itself, which the symmetric wedge cannot be. That reading is a correlation over three
cells, not a separate measurement. Every wrong rule misses by 2500 to 6000 times the floor, and
gathering from the own atom is wrong by half of the unitary rule. So the rule holds on a
compensated magnet whose sublattices are exchanged by time-reversed operations, including dense
ones, with no new case in the code. Note that 1.23e-5 is above the ferromagnets' `floor < 5e-6`.

**Promoted to a slow test** (the coordinator's choice, 2026-11-27): the inputs are
`tests/data/qe/ni2-afm-soc-111.in` and `ni2-afm-soc-111-nosym.in` (the same cell as
`I17-mag-ver/ni2-afm111*.in`), and the test is `tests/regression/test_spinor_projection_symmetry.py::
test_the_antiferromagnets_wedge_reproduces_the_closed_grid`, written and not run. It asserts the
group (12, 6 time-reversed, 3 of them swapping), that the cell is live (projected `<J_z>` above
0.1 in modulus and opposite on the two atoms, closed-grid `max |q(m_j) - q(-m_j)| > 5e-2`), the
floor below 3e-5, and the unitary rule, the own atom and no symmetrisation above 1e-2. The file
collects (17 tests); the fast sweeps that parse every committed input
(`test_collinear_symmetry.py`, `test_symmetry.py::test_the_position_tolerance_has_room_on_every_committed_cell`)
pass, 7 tests in 9.1 s. `tools/generate_reference.py` skips the two inputs (`STARTING_MOMENTS`
is in `NOT_PW_X_INPUT`).

## 6. Cobalt: this code's wedge against its own closed grid

`tests/data/qe/co-hcp-soc-z.in` and its `-nosym` twin as committed (25/200 Ry, unshifted 3x3x2,
`Co.rel-pbe-nd-rrkjus`). Wedge -149.04727878 Ry (13 iterations, 18 s), closed grid -149.04727881
(15 iterations, 28 s): **3.3e-8 Ry apart**, moments 4.40464 and 4.40465 Bohr mag. `pw.x`'s own
pair is 1e-8 apart (the record), so this code's pair is three times looser, not the same. What
decides is that both sit 260 times or more below the 8.6e-6 Ry between the two codes, so that gap
is a ground-state difference against `pw.x` and not the projection; it was not chased further.

The same two runs give the two-atom row of the identity, with this verifier's harness:

| column charges against the closed grid | this check | the record |
|---|---|---|
| **the code's tables** | **1.63e-6** | **1.6e-6** |
| time-reversed operations as unitary | 0.228 | 0.23 |
| own atom under `t_rev` | 1.25e-2 | 1.3e-2 |
| no symmetrisation | 2.51e-2 | 2.5e-2 |
| Kramers average left on | 0.228 | |
| a random phase per (operation, column) | 1.63e-6 (projections moved by 2.2e-16) | |

The group has 24 operations, and the 12 that exchange the atoms all carry the fractional
translation (1/3, 2/3, 1/2) (`group.log`), 6 of them time-reversed, so this is the cell where a
fractional-translation phase would have shown if it were needed. It is not needed, as derived.

## 4. Mutations against the fast tests

`I17-mag-ver/mutate.sh` (log `mutations.log`): a one-line `sed` on
`defuqumat/projwfc/projections.py`, the fast tests of `tests/unit/test_projwfc.py` and
`tests/unit/test_projection_kramers_p1.py` (24 tests, about 10 s; the unmutated baseline passes
all 24, no skips), then `git checkout` of the file. Nothing mutated was committed.

| mutation | caught by |
|---|---|
| the `-m_j` row taken as `m_j` (time-reversed operations as unitary) | `test_a_time_reversed_operation_takes_the_m_j_partners_row` |
| the Kramers average left on in a magnetic run | the same (`tables.partner is None`) |
| the `irt` of a time-reversed operation taken as the identity | **only the new** `test_a_time_reversed_operation_gathers_from_the_image_atom`; it survives the implementer's tests, which are on one atom |
| the fractional-translation phase dropped or doubled | nothing, and correctly: the code has no such phase to drop. A first try, `exp(4 pi i sum f)`, was the identity on every cell (`sum f = 3/2` on cobalt, `f = 0` on nickel) and is not evidence. `exp(2 pi i f_x)`, which is `exp(2 pi i/3)` on cobalt's 12 swapping operations, passes all 24, the cobalt test included. A random phase per (operation, column) moves the projections by 1.7e-16 to 3.3e-16 on nickel, cobalt and the antiferromagnet (sections 2, 3 and 6): a null by construction |
| the new `ValueError` removed | `test_a_time_reversed_operation_takes_the_m_j_partners_row` |
| `i sigma_y U*` through the unitary formula (the spins not rebuilt) | both tests |

The new test (0.92 s, no SCF) puts amplitudes on atom A of hcp cobalt along c and checks that
each B shell receives exactly the fraction of operations that send B to A (1/2), A keeping the
rest; the mutation gives 1/4. It asserts first that 6 time-reversed and 6 unitary operations
exchange the atoms, so it cannot pass as a null. The fast sweep
`tests/unit/test_collinear_symmetry.py` (which parses the 11 new inputs) passes, 8 tests in
7.7 s with the two time-reversal tests (`fast.log`).

## What could not be verified

- `irt(S)` against `irt(S^{-1})`: no one- or two-atom cell can tell them apart (section 1).
  Inherited from the unitary branch, untouched here.
- The `projwfc.x` rows (the second table of the record) were not re-measured; the six
  `reference.*` files were not regenerated. Only wedge-against-closed-grid identities were run.
- The slow tests were not run (`tests/regression/test_spinor_projection_symmetry.py`, the two
  magnetic tests, and `tests/regression/test_shapes_against_qe.py` with the six new references;
  `tests/regression/test_spinor_pdos.py` changed in a docstring only).
- `get_pdos(grid=...)` on a magnetic spin-orbit run: the old refusal covered it too, and no run
  here or in the record exercised it. It shares its k-set handling with the `sym_proj_nc` route.
- The antiferromagnet has no `pw.x` counterpart (one species, opposite moments), so its check is
  the identity alone.
- `notes/incompat/I17.md` (the nonmagnetic half) still says the magnetic run is refused; it is
  a dated record, and `notes/INCOMPATIBILITIES.md:646` says the same; both are the integrator's.

## A note about running in a worktree

A plain script started inside a worktree imports the main checkout's `defuqumat` (the editable
install), not the worktree's, unless `PYTHONPATH` points at the worktree; the first wedge run of
this check did exactly that and met the old refusal. pytest is safe here because `tests/` has an
`__init__.py`, which puts the worktree root first. Every harness prints `defuqumat.__file__`.
