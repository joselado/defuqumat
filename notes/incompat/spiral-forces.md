# Spiral forces and stress: ultrasoft, PAW and DFT+U (2026-11-26, branch `nc/spiral-forces`)

**Measured.** The force and the stress of a spin spiral at `q = b3/4` against its
four-cell supercell, both diagonalised at one input (I20's method): the spiral's SCF
density unfolded onto the supercell, and for PAW its `becsum` and for DFT+U its `ns`
turned onto each cell (`m_+` and the `ud` block times `e^{-i q.R_j}`). The supercell
is never converged on its own, so the comparison is of the derivative and not of two
SCF convergences. Both sides at `conv_thr = 1e-10` (the SCF and both fixed-density
solves), 1 x 1 x 4 k against the supercell's single point `kz = 1/2`, Gaussian
smearing 0.1 Ry, top-band occupations below 1e-13.

The cells are new, because every committed augmented spiral has one atom per cell
and its force is a zero of symmetry: two atoms per chain period of 5.2 bohr, at
(0, 0, 0.7) and (3.0, 1.0, 2.9) bohr in a 9 bohr box, so every component of both
forces and every entry of the stress is away from zero
(`tests/data/qe/o2-chain-spiral-us.in`, `o2-chain-4cell-us.in`, `h2-chain-spiral.in`,
`h2-chain-4cell.in`). Oxygen `O.pz-rrkjus.UPF` / `O.pz-kjpaw.UPF` at 25/200 Ry;
hydrogen `H.pz-vbc.UPF` (no projectors) at 25/100 Ry for the Hubbard term alone.
`U = 4 eV` on O-2p or H-1s. Two things about the geometry were found by measuring:
at 2.7 bohr apart the two oxygens bond and the transverse magnetization collapses
to 3e-6 (the first try, a null), and with the second atom at `z = 3.3` it sits on
the mirror plane `z -> 1.4 - z` of the first and `F_z` is 5e-7, a residue
(`spiral-forces-harness/us-none-mirror.log`).

| cell | force: supercell - spiral | largest force | stress: supercell - spiral | largest stress | control, force | control, stress |
|---|---|---|---|---|---|---|
| ultrasoft | 8.7e-9 | 8.5e-2 | 1.0e-9 | 1.1e-3 | 2.9e-3 | 1.6e-4 |
| ultrasoft, tabulated tables | 8.7e-9 | | 1.0e-9 | | | |
| ultrasoft, `memory_mode = 'speed'` (stored table under the strain) | 8.7e-9 | | 1.0e-9 | | 2.9e-3 | 1.6e-4 |
| PAW | 1.5e-8 | 1.0e-1 | 9.7e-10 | 1.4e-3 | 2.0e-3 | 8.8e-5 |
| PAW, tabulated tables | 1.5e-8 | | 9.5e-10 | | | |
| H + U `atomic` | 7.2e-9 | 2.1e-2 | 5.5e-10 | 2.6e-4 | 1.1e-3 | 8.8e-5 |
| H + U `ortho-atomic` | 6.1e-9 | 1.9e-2 | 5.4e-10 | 1.4e-4 | 1.3e-3 | 1.6e-5 |
| ultrasoft + U `atomic` | 2.2e-8 | 6.4e-3 | 1.0e-9 | 6.8e-4 | 7.7e-3 | 6.7e-4 |
| ultrasoft + U `ortho-atomic` | 2.0e-8 | 6.6e-3 | 1.0e-9 | 6.0e-4 | 1.4e-3 | 5.9e-4 |
| PAW + U `atomic` | 1.5e-8 | 6.5e-3 | 9.6e-10 | 8.9e-4 | 7.2e-3 | 6.9e-4 |
| PAW + U `ortho-atomic` | 1.7e-8 | 6.5e-3 | 9.6e-10 | 8.0e-4 | 1.1e-3 | 5.9e-4 |
| ultrasoft + U and J `atomic` (`lda_plus_u_kind = 1`) | 1.4e-8 | 1.6e-2 | 1.0e-9 | 7.3e-4 | 4.4e-3 | 4.5e-4 |
| ultrasoft PBE, `'grad_m'` | 1.2e-8 | 5.8e-2 | 1.0e-9 | 8.9e-4 | 4.8e-3 * | 2.5e-4 * |
| PAW PBE, `'grad_m'` | 1.7e-8 | 6.8e-2 | 9.8e-10 | 1.2e-3 | 4.2e-3 | 1.6e-4 |
| fully-relativistic ultrasoft PBE at `soc_scale = 0` (`O.rel-pbe-n-rrkjus_psl.1.0.0.UPF`) | 5.4e-8 | 1.1e-1 | 9.5e-10 | 1.2e-2 | 1.1e-3 | 4.0e-5 |
| PAW PBE + U `ortho-atomic` (the regime of P187's project) ** | 1.7e-8 | 1.5e-2 | 9.6e-10 | 6.3e-4 | 2.2e-3 | killed |

Forces in Ry/bohr, stresses in Ry/bohr^3, all maxima over components and atoms.
The controls keep the energy at the reference geometry to the last bit and break
only the derivative: for the augmented rows the displaced table `cross_augmentation`
left at the reference geometry by `at_positions` and `at_strain` (what `copy.copy`
carried before this change, for the strain); for the Hubbard rows `wfcU` left at
the reference geometry by both movers. Dropping `E_U` from the functional instead
gives the same miss on the hydrogen chain (its only position dependence is
through `wfcU`). Each control misses by four and a half to six orders more than the identity.

What else each run checks (`spiral-forces-harness/*.log`): the frozen functional
equals the spiral SCF total to 1e-14 Ry (the augmented spiral's `energy_at` had
never been evaluated, only `spiral_energy`); the lowest levels of the supercell are
the folded spiral levels to 3e-14 Ry; the `becsum` and `ns` the supercell states
measure are the turned spiral ones to 2e-8 to 6e-8 and 4e-11 to 4e-10, where the
opposite sense of the turn misses by 0.7 to 2 (this is what fixes the sense of the
`becsum` turn, `m_+ -> e^{-i q.R} m_+`, the density's). The transverse
magnetization peaks at 0.16 (hydrogen) to 0.45.

**What was missing.** For the force, nothing: `at_positions` already moved the
displaced table and `wfcU`, and `_spinor_projector_energies(spiral=True)` already
paired each spinor component with its own sphere's projectors. The guard was the
whole of it. For the stress, `at_strain` carried the unstrained displaced table
(`copy.copy`), so the energy at zero strain was right and its derivative missed
`d Q_ij(G - q)/d epsilon`; it now rebuilds the table on the frozen laboratory
sphere at `G - q` of the strained cell, `q` read off the traced strained `bg`
(never `spiral_qcart`, the unstrained wavevector on the host), scanned in memory
mode and stored in speed mode like the resident table. `build_augmentation`'s
scanned route now forwards `shift_extent`, without which a traced shift crashed it
(`TracerArrayConversionError` reading `|shift|` on the host, the first stress run).
The fast test `tests/unit/test_stress_machinery.py::test_an_augmented_spiral_strains_its_displaced_table`
holds the strained table against a fresh calculation at the scaled cell (both
cutoffs scaled, same Miller indices), with no SCF.

**`norm-atomic` cannot be checked this way, and that is not a spiral matter.** On
the hydrogen chain with `norm-atomic` projectors the spiral and its supercell
differ already at the SCF: 4.2e-2 Ry in the levels and 5.4e-3 in `ns`
(`nc-norm-atomic.log`). The reason is in the definition: each Bloch-summed
orbital is divided by the diagonal of its overlap, which in one cell sums the
orbital's overlap with its own images and in a larger cell with the orbitals of
other atoms. A collinear hydrogen chain with no spiral, unit cell against the
doubled cell, both converged at 1e-12: `atomic` 1.6e-12 Ry per cell,
`ortho-atomic` 4.9e-13, `norm-atomic` **4.0e-4** (`norm-atomic-cell.log`). The local
`pw.x` 7.5 on the same six inputs (`pwx-norm-atomic/`, `conv_thr = 1e-12`) gives the
same: per cell, doubled minus unit, `atomic` 2e-8 and `ortho-atomic` 1.5e-8 Ry (the
printed precision and Ewald), `norm-atomic` **3.976e-4** Ry, with `E_U` 5.150e-3 in
the unit cell against 2.708e-3 per cell in the doubled one, a difference of
-2.442e-3 that defuqumat also gives to the last printed digit. So the gap is QE's
definition and not a defect here: the same crystal has two `norm-atomic`
energies, and the supercell identity cannot check the spiral's.

**`norm-atomic` on a norm-conserving spiral, against finite differences** (`fd.py`,
`fdstress.py`). The hydrogen spiral with `U = 4` eV, every SCF from scratch at
`conv_thr = 1e-13`. The force on the off-axis atom against `-(E(x + h) - E(x - h))/2h`:

| projectors | component | h = 0.01 bohr | h = 0.005 bohr | force |
|---|---|---|---|---|
| `norm-atomic` | x | -1.7e-7 | -4.1e-8 | 2.0e-2 |
| `norm-atomic` | z | -3.4e-7 | -9.9e-8 | 1.1e-2 |
| `atomic` (floor) | x | 4.5e-8 | 7.2e-9 | 2.1e-2 |
| `atomic` (floor) | z | -4.2e-7 | -1.0e-7 | 1.2e-2 |

and `sigma_zz` against `-(1/V) (E(1 + h) - E(1 - h))/2h`, the chain stretched by
`at_cell` so both energies are in the stress's own frozen basis: `norm-atomic`
-8.0e-10 at `h = 0.002` and -1.5e-10 at 0.001 on 7.2e-5 Ry/bohr^3, `atomic`
5.0e-11 and -1.1e-11 on 1.1e-4. Both fall as `h^2`, `norm-atomic` like the
`atomic` floor, so neither has a missing term above the difference's own
error. What this covers is narrow and is stated so: on a norm-conserving dataset
the diagonal of the overlap is a sum over the orbital's own images, which does
not depend on the positions at all, so the force check meets the normalisation
as a constant and only the stress check meets its derivative (in the strain).
On an ultrasoft or PAW dataset `S` moves with every atom and so does the
normalisation, which no difference has checked; `norm-atomic` is lifted on a
norm-conserving spiral and refused on an augmented one.

**The PBE rows** are `O.pbe-rrkjus.UPF` and `O.pbe-kjpaw.UPF` under the default
`noncollinear_gga = 'grad_m'`, on both sides (read off both calculations in the
later runs, `us-rel-none.log` and `paw-pbe-ortho.log`, which print it; the LDA runs
print `'kubler'`, which an LDA does not read). The ultrasoft PBE spiral did not
converge at `mixing_beta = 0.3` (300 iterations, accuracy 7.5e-4 Ry, the frozen
functional 7.9e-2 Ry from its reported total, `us-pbe-none-beta03.log`); at
`mixing_beta = 0.1` it converged in 115 iterations and the row is that run
(`us-pbe-none.log`). The identity does not need a converged SCF, being taken at one
input: the unconverged run gave 1.4e-8 and 1.0e-9 on the same cell, and its
control (marked *) is the one quoted. The supercell's fixed-density solve warns
that its gradient correction takes the sign of `m` along a fixed axis (`lsign`,
all its starting moments parallel, and the moments of the unfolded density turn
through the plane perpendicular to it). The identity holds to 1.2e-8 with that
warning standing; whether the convention is the right one for a texture is a
question about the noncollinear GGA, not about this derivative, and is not
answered here.

** The PAW PBE spiral with `U` `ortho-atomic` did not converge at `mixing_beta =
0.3` in 300 iterations (accuracy 1.3e-8 Ry, 592 s, the frozen functional 7.1e-6 Ry
from the reported total); the identity is taken at that one input, which it does
not need converged, as above. Its stress control was killed by the 4 GB cap: it is
the third stress gradient compiled in one process on the heaviest cell, after the
identity numbers were printed (`paw-pbe-ortho.log`). The force control misses by
2.2e-3.

**A moving cell (`at_cell`), measured.** `at_cell` refused a spiral, because it
rebuilt the projector core for a moving cell on the shifted list and then reset
`basis_kpoints` to the unshifted one, from which the next `at_positions` builds
`wfcU`, and it kept `spiral_qcart` and the displaced table at the old cell. It now
takes the doubled `kcart` for the core, `|k+G|^2` and `wfcU` (as `at_strain`
already did), builds the displaced table the constructor's way at the new cell,
and sets `basis_kpoints = spiral_kpoints(...)` and `spiral_qcart` at the new cell.
The check (`atcell.py`, `atcell-us-ortho.log`): the ultrasoft two-oxygen spiral
with `U = 4` eV `ortho-atomic`, the cell scaled by 1.02 with both cutoffs divided
by 1.02^2, so every sphere keeps its Miller indices (their order differs where two
moduli tie, so the states are carried over by box index), moved as a vc-relax step
moves it (`at_cell` then `at_positions`), against a fresh spiral `Calculation`
built at the new cell, at the fresh SCF's own state: every term of the frozen
energy agrees to below 1e-13 Ry except Ewald, which differs by 4.2e-8 Ry (inside
`ewald_alpha`'s 1e-7 bound; a property of `at_cell`, not of the spiral). The
cause is inferred, not printed for this run: `ewald_alpha` steps `alpha` on
`ecutrho` in Ry, which the fresh calculation scales by 1.02^-2. On the hydrogen
chain below, where both picked `alpha = 1.5` (printed), Ewald agrees to round-off. With the fresh calculation's Ewald sum on the moved one the energy agrees
exactly, the force to 2.2e-15 Ry/bohr and the stress to 1.4e-16 Ry/bohr^3; with
its own, 9.6e-9 and 1.2e-9. An SCF from scratch on the moved calculation lands
3.4e-8 Ry from the fresh one at `conv_thr = 1e-10`, the Ewald term less 7.5e-9.
The same check on the PAW PBE spiral under `'grad_m'` (`atcell-paw-pbe.log`), which
adds PAW's one-centre terms and the laboratory gradient: again only Ewald differs
(4.2e-8 Ry); with one Ewald sum the force agrees to 4e-16 and the stress to 2e-16;
the two Hamiltonians diagonalised at the fresh run's `(rho, becsum)` give levels
that agree to 8e-15 Ry, which is the part only the SCF reads; and an SCF from
scratch on the moved calculation lands on the fresh energy exactly. And with a
Hubbard U, on the hydrogen spiral with `ortho-atomic` projectors
(`atcell-nc-ortho.log`): both calculations pick `alpha = 1.5` and the same 47
Ewald images, and the frozen energy agrees to 2.2e-16 Ry, the force to 0, the
stress to 4e-19, the fixed-density levels at the fresh `(rho, ns)` to 4.7e-15 Ry,
and an SCF from scratch on the moved calculation to 6.7e-16 Ry. So the 7.5e-9 of
the ultrasoft run with U, whose frozen energy, force and stress agree exactly at
one state, reads as the path of that SCF; its levels were not compared.
The fast test `test_stress_machinery.py::test_a_moved_spiral_cell_keeps_both_spheres`
holds the shifted list, `spiral_qcart` and `|k +- q/2 + G|^2` of the moved
calculation against the fresh one, with no SCF.

**A variable-cell relaxation of a spiral, run** (`vcrelax.py`, `vcrelax.log`): the
one-oxygen ultrasoft chain at `q = b3/4` (`o-chain-spiral-us.in`, where the force
is zero by symmetry and the stress along the chain is not), `cell_dofree = 'z'`,
`conv_thr = 1e-9`, `press_conv_thr = 0.2` kbar. It converged in 16 steps, `c` from
5.200 to 2.966 bohr with `spiral_q` still (0, 0, 0.25), the cell error in the
frozen basis 0.0033 kbar at the last step. The final SCF, a fresh spiral at the
relaxed cell, reads `sigma_zz = -27.4` kbar and a Pulay error of 1.09e-2 Ry: the
cell shrank by 43 per cent at 25 Ry, and the frozen basis of the starting cell is
that far from the fresh one's, as it would be for any crystal (`pw.x`'s own final
SCF shows the same kind of gap; the cure is a second relaxation from the relaxed
cell, not run here). So this is a run that
completes, not a number; the `at_cell` identity above is the number.
`get_relax()` (positions only) on a spiral with non-zero forces was not run.

**The k-chunked walk.** A host store of states (a streamed SCF in memory mode on a
card, or k-point pools) sends the force and the stress down the k-chunked walk,
which refuses a spiral in `at_rows` by name ("at_rows on a spin spiral is not
implemented"), measured on the hydrogen chain. On a CPU the store is on the device
and the single pass is taken. Not changed here.

**Still refused**: the force and the stress of an ultrasoft or PAW spiral with
`norm-atomic` Hubbard projectors (`forces/energy.py:reject_spinor_spiral`,
`SPIRAL_FORCE_HUBBARD_PROJECTORS`); the k-chunked walk on a spiral (`at_rows`).
Fast tests: `tests/unit/test_spinor_refusals.py::test_the_spiral_force_refuses_only_augmented_norm_atomic_projectors`
(the regimes measured pass the guard, ultrasoft `norm-atomic` fires at
`reject_spinor_spiral` and at `require_a_differentiable_cell`),
`tests/unit/test_row_subset.py` (the `at_rows` refusal, unchanged).

**Tests.** Slow, written and not run: `tests/regression/test_spiral_forces_augmented.py`
(the twelve measured cases, force and stress, 3 to 5 minutes each);
`tests/regression/test_stress.py::test_an_input_asking_for_an_impossible_stress_warns_rather_than_raising`
now uses the ultrasoft oxygen spiral with `norm-atomic` projectors as its
refused regime.

**Trap check of the diff** (`.claude/skills/trap-check/traps.md`):

- *The energy can be right while its derivative is wrong.* This is what the stress
  guard was holding back: `copy.copy` carried the unstrained displaced table, so
  the energy at zero strain was exact and the stress missed `dQ_ij(G - q)/d eps`.
  Every control in the table keeps the energy to the last bit and misses the
  derivative by 1e-5 to 7e-3.
- *`np.asarray` on anything differentiated.* The strained shift is
  `-(q @ cell.bg)` on the traced strained cell; the only host arrays in the new
  code are `system.spiral_q` (a static tuple) and `spiral_qcart`, read for a host
  float that sizes a tabulated table's knots and never differentiated. Using
  `spiral_qcart` for the shift itself would have been the trap; the fast test
  against a fresh calculation at the scaled cell fails it.
- *A quantity symmetry forces to zero is a residue.* The first geometry had the
  second oxygen on the mirror plane of the first and `F_z = 5e-7`; it was moved.
- *A check whose null result cannot be told from a pass.* The first cell's
  transverse moment had collapsed to 3e-6; the harness now stops below 1e-2 and the
  slow test asserts more than 0.1, and asserts every force component and a shear
  stress above a floor.
- *Index order in a transposed pair reads as a sign.* The sense of the `becsum`
  and `ns` turns is fixed by measuring both senses, not by argument.
- *A test asserting a tolerance its own `conv_thr` does not deliver.* The
  identities are at one input and do not depend on where the SCF stopped (two of
  the spiral SCFs did not converge and give the same identity); the slow test's
  bounds sit 2 to 10 times above the largest measured value, with its own bound
  for the fully-relativistic dataset.
- No literal dtype (`jnp.asarray(..., dtype=cell.bg.dtype)`), no new walk over k.

**User guide.** `docs/guide/spirals.md` and `docs/guide/forces.md`, Limits.

**README feature table.** No tick changes (no QE or Elk spiral force).

## Fix round (2026-11-27, branch `nc/spiral-forces-fix`)

The verifier's material is `spiral-forces-verify/` (its harness `videntity.py`,
`vcells.py`, the logs and the mutation table); the fix round's is
`spiral-forces-fix/`. The decisions are the main session's, on the verifier's
findings.

**1. `Calculator.with_positions(p).get_forces()` on a spiral raised**
(`ValueError: a spin spiral builds its own plane-wave basis on the shifted
k-points; pass basis = None`, `spiral-forces-verify/relax.log` and the traceback in `relax-with-positions-error.log`, which is the old code's answer to the fast test below): `_frozen_basis`
handed the derived calculator the parent's basis, and the spiral's constructor
refuses any. It now returns `None` for a spiral, so the child builds its own.
What it builds is the parent's set, measured with no SCF (`withpos.py`,
`withpos-o2-u-basis.log`, `withpos-h2-u.log`), the second atom moved by
(0.05, -0.03, 0.04) bohr: on the ultrasoft two-oxygen chain with U = 4 eV
`ortho-atomic` and on the two-hydrogen chain with U = 4 eV, the dense and smooth
grids and Miller sets, both wavefunction spheres (8 rows of `k +- q/2`, `npwx`
904, Miller index by Miller index and mask by mask), the shifted list and the
laboratory sphere (20163 members on the oxygen chain, none on the single-grid
hydrogen one) are identical. On the hydrogen chain at 25 Ry, `conv_thr = 1e-10`,
transverse moment 0.157: the child of a parent with no SCF against a fresh
calculator at the moved positions, both 17 iterations, energy and forces
identical to the last bit (0.0 on forces of 2.0e-2 Ry/bohr); the child of a
converged parent, now seeded by its density for the first time on a spiral, 12
iterations against 17, energy 4.0e-12 Ry and forces 1.7e-6 Ry/bohr from the
fresh run, the SCF stop. Without U the hydrogen chain is not magnetic
(transverse moment 1.7e-6, `withpos-h2-noU.log`), so the check and the fast test
carry the U.

The grid is the one set that can move, and only with symmetry on: `_fft_factors`
reads the crystal's group when `nosym` is false, so a norm-conserving spiral run
with symmetry whose move changes the group's `fft_factors` gets a new grid, and
a converged parent's seed is then refused by `_check_grid`, as for any rebuilt
grid (read, not run; every ultrasoft, PAW and DFT+U spiral runs under `nosym`,
where it cannot happen). `with_cell` passes no basis and seeds nothing, so a
spiral builds its own there already. `relaxed()` passes no basis either; it
carries the relaxation's last SCF, which `run_relax` ran through `at_positions`
on the parent's basis, and that is the set the rebuilt `Calculation` has under
`nosym` (the measurement above), so neither needs the line (both read, not
run on a spiral). Fast test:
`tests/unit/test_calculator.py::test_a_moved_spiral_has_the_forces_of_a_fresh_calculator`
(the hydrogen chain with U at 10/40 Ry, `nbnd = 6`, unseeded to 1e-10 and seeded
to 2e-5 Ry/bohr; four SCFs and three forces, 15 s with the compile cache warm
and 24 s with it empty, against 15 s and 26 s at 12/48 Ry and `nbnd = 8`, so
the cost is not the cutoff).

**2. The four regimes the guard admitted with no row, measured; all four stay
admitted.** The verifier's triclinic three-oxygen cell (`vcells.py` `tri`,
`q = b3/3`, which has a transverse cartesian component, three cells in the
supercell), `videntity.py` with two additions: `vcells.py` writes the
`&system` lines a dataset needs on both sides (`EXTRA`), and each log prints
what both `Calculation`s resolved (`noncollinear_gga`, `lspinorb`, `soc_scale`,
the Hubbard projectors and `lda_plus_u_kind`, the sign axis). 25/200 Ry,
`conv_thr = 1e-10` for the SCF and both fixed-density solves, Gaussian 0.1 Ry,
`U = 4` eV and `J = 1` eV on O-2p; force, stress and each control a process of
its own (`spiral-forces-fix/fixchain.sh`, `fixchain2.sh`, the logs beside them):

| regime | SCF | transverse m | levels | force: supercell - spiral | largest force | stress: supercell - spiral | largest stress | control, displaced table frozen (F / S) | control, `wfcU` frozen (F / S) |
|---|---|---|---|---|---|---|---|---|---|
| PAW + U and J `atomic` (`O.pz-kjpaw.UPF`, `lda_plus_u_kind = 1`) | 49 it. | 0.43 | 1.3e-14 | 8.3e-9 | 2.5e-2 | 4.1e-10 | 1.0e-3 | 9.3e-3 / 4.0e-4 | 2.3e-3 / 5.0e-4 |
| ultrasoft + U and J `ortho-atomic` (`lda_plus_u_kind = 1`) | 43 it. | 0.44 | 8.9e-15 | 8.6e-9 | 2.2e-2 | 4.6e-10 | 7.6e-4 | 7.7e-3 / 4.2e-4 | 2.4e-3 / 4.5e-4 |
| fully-relativistic ultrasoft + U `atomic` (`O.rel-pbe-n-rrkjus_psl.1.0.0.UPF`, `soc_scale = 0`, `'grad_m'`) | 129 it. | 0.44 | 1.6e-14 | 4.3e-8; **1.5e-8** at a 1e-13 solve | 3.6e-2 | 3.6e-10 | 1.3e-2 | 7.7e-3 / 2.3e-4 | 2.3e-3 / 8.3e-4 |
| PBE ultrasoft, explicit `noncollinear_gga = 'kubler'` (`O.pbe-rrkjus.UPF`), supercell started along the texture | not converged (200 it., beta 0.1, 1.0e-3 Ry) | 0.33 | 1.7e-14 | 1.0e-8 | 3.9e-2 | 4.5e-10 | 8.0e-4 | 5.4e-3 / 2.8e-4 | |
| the same, supercell started with parallel moments | | | **1.9e-3** | 8.3e-3 | | 4.4e-6 | | | |

Forces in Ry/bohr, stresses in Ry/bohr^3, levels in Ry (the lowest 24 of the
supercell against the folded spiral ones). Every control keeps the energy at the
reference to the last bit. The `becsum` turn misses by 7e-9 to 4e-8 and the
`ns` turn by 3e-11 to 1e-10, where the opposite sense misses by 0.66 to 7.4. The
fully-relativistic row is the iron precedent (`spiral-forces-verify/fe-us-atomic-solve1e-13.log`):
4.3e-8 at the 1e-10 solve with its `becsum` turn at 1.9e-8, and 1.5e-8 at
`VERIFY_SOLVE = 1e-13` (`rel-u-force-solve1e-13.log`), so the gap was the
eigensolver; the implementer's fully-relativistic row without U read 5.4e-8 at
the 1e-10 solve. The PBE `'kubler'` SCF did not converge at `mixing_beta = 0.1`
(inferred, not measured: the kink of `|m|` at the nodes, the guide's own account of `'kubler'`); the
identity is at one input and does not need it, as for the implementer's
unconverged PBE rows.

**What the `'kubler'` row found is a convention of the supercell, not of the
spiral.** A spiral never takes a sign axis (`driver.py`: `quantization_axis` is
`None` for a spiral), so its `'kubler'` correction is the collinear functional of
`(n +- |m|)/2`. The supercell with every starting moment parallel takes
`compute_ux`'s axis (`pw.x`'s `lsign`) and resolves `(n +- s |m|)/2` with `s` the
sign of `m` along `x`, which jumps where the turned moment crosses the plane
perpendicular to `x`. For a turning moment these are two functionals of one
density: the levels differ by 1.9e-3 Ry and the force by 8.3e-3
(`pbe-kubler-*-parallel-start.log`). **The fixed-density solve's warning for
exactly this (`workflows/nscf.py:_warn_if_the_sign_axis_cuts_the_texture`) did
not fire on that supercell**: it looks for a grid point with `|m|` over 0.1 of
its largest and within 0.1 (as `|m . x|/|m|`) of perpendicular, and this
density has none, while the fully-relativistic density of the same cell has 217
and warns under `'grad_m'`, where the axis changes nothing measured. A finding, not changed
here. Started
along the texture (`vcells.supercell(texture=True)`, a `STARTING_MOMENTS` card
with cell `j` turned by `-2 pi j / 3`), the supercell takes `|m|` (sign axis
`None` in the log) and the identity holds to 1.0e-8 and 4.5e-10. The `'grad_m'`
row is not changed by the axis on this cell: the fully-relativistic supercell carries it,
with the same warning, and its levels agree to 1.6e-14. So a comparison of a
`'kubler'` spiral with a supercell, here or in `pw.x`, needs the supercell's
moments started along the texture; this is in the guide's Limits.

**The same three regimes with U on the implementer's two-oxygen chain**
(`spiral-forces-harness/identity.py` with the tree's guards, `o2chain.sh`,
`o2-*.log`), the cell of the slow test, so that its new cases have a number on
their own cell: PAW + U and J force 1.6e-8 on 1.9e-2 and stress 9.9e-10 on
9.5e-4 (levels 3.3e-14, transverse moment 0.41); ultrasoft `ortho-atomic` + U
and J 1.5e-8 on 1.3e-2 and 1.0e-9 on 6.8e-4 (2.6e-14, 0.40); the
fully-relativistic dataset with U 2.6e-8 on 1.3e-2 and 9.4e-10 on 1.2e-2
(2.7e-14, 0.44), all at the 1e-10 solve, each SCF converged (31, 29 and 66
iterations at `mixing_beta = 0.3`), every force component above 3.3e-4 and the
shear `sigma_xz` above 1.7e-6, which are the floors the slow test asserts. They
are three new cases of `tests/regression/test_spiral_forces_augmented.py`
(slow, written and not run as a test), under its existing bounds 1e-7 (3e-7 for
the fully-relativistic dataset) and 1e-8. The PBE `'kubler'` case is not in the
slow test: its SCF does not converge, `_pair` asserts a converged one, and its
supercell would need the texture start.

No regime failed, none could not be built and none lost its moment, so the
guard is unchanged and no refusal was added. The fast test
`tests/unit/test_spinor_refusals.py::test_the_four_regimes_measured_in_the_fix_round_pass_the_guard`
builds each on the two-oxygen chain (no SCF) and holds that both doors admit
it, beside the ultrasoft `norm-atomic` twin that must still fire.

**3. The displaced-table route on the `at_cell` path, mutated.** The verifier's
table (`spiral-forces-verify/mutations/`) did not touch `scanned =
self.memory_mode == "memory" and not _moving` on `at_strain`'s displaced table.
Two mutations, written by pattern (`spiral-forces-fix/M9-*.patch`, `M10-*.patch`,
`run_mutations.sh`, `mutations.log`): M9 drops `and not _moving`, so a moved cell
in memory mode (`at_cell`, every variable-cell step) keeps the scanned table and
evaluates the radial transforms of `Q_ij` inside every `charge()` and
`integrals()` of every SCF iteration, the defect `OPEN.md` Part XXIII item 15
fixed for the resident table; M10 inverts it, so the moved cell is scanned and
the strain derivative stored. The scanned and stored tables agree to round-off,
so neither moves an energy, a force or a stress, and each passed all 28 fast
tests of `test_stress_machinery.py`, `test_spinor_refusals.py` and
`test_moved_cell_routes.py` (95 s each). The new fast test
`tests/unit/test_moved_cell_routes.py::test_a_moved_spiral_cell_stores_its_displaced_table`
(12 s, no SCF) counts executions of the radial kernel, as the resident-table test
beside it does, on the one-oxygen ultrasoft spiral in memory mode moved to the
cell scaled by 1.02 (both cutoffs scaled): none in the moved table's `charge()`
and `integrals()`, some in the strain derivative's table at the moved cell, the
two equal within the bounds 1e-13 (charge) and 1e-12 (integrals) relative, and the moved
table's charge equal to a fresh calculation's at the scaled cell within 1e-10
relative, compared by box index. Both mutations fail it at its first assertion
(18 executions in the moved table's `charge()` and `integrals()`); the second,
that the strain derivative stays scanned, was not mutated on its own.

**4. Two weak points, as they are.** *The positions-only relaxation lost its
spiral.* `get_relax()` on `o2-chain-spiral-us.in` at `pw.x`'s default thresholds
(`spiral-forces-verify/relax.py`, `relax.log`) converged in 18 steps, with the
two oxygens pulled to 2.31 bohr: the transverse moment fell from 0.24 at the
first step to 9e-5 at the third and 3.4e-7 at the end, so the run ends as a
nonmagnetic O2 molecule. Its last force (5.7e-4 Ry/bohr) is a fresh calculation's
at the final positions (5.6e-4), so the relaxation is right about the geometry it
reached, but no relaxed spiral has been shown. *PAW coverage is oxygen only.*
Every PAW number on a spiral force or stress is `O.pz-kjpaw.UPF`, on the
two-oxygen chain (the implementer's rows and the slow test) and on the triclinic
three-oxygen cell (the verifier's row and the fix round's U and J row), plus
`O.pbe-kjpaw.UPF` on the chain. The verifier's silicon
(`Si.pz-n-kjpaw_psl.0.1.UPF`) and arsenic (`As.pbe-n-kjpaw_psl.1.0.0.UPF`) PAW
chains lost their moment (3.1e-6 and 6.2e-6, `si-paw-atomic-scf.log`,
`as-paw-none-scf.log`), so they would have been nulls and were not run; a PAW
dataset of another element, with its own one-centre terms, has no check. Both
points are in the guide's Limits (`docs/guide/spirals.md`, and the relaxation
also in `docs/guide/forces.md`).

**Tests of the fix round.** Fast, new:
`test_calculator.py::test_a_moved_spiral_has_the_forces_of_a_fresh_calculator`,
`test_moved_cell_routes.py::test_a_moved_spiral_cell_stores_its_displaced_table`,
`test_spinor_refusals.py::test_the_four_regimes_measured_in_the_fix_round_pass_the_guard`.
Slow, written and not run: the three new cases of
`tests/regression/test_spiral_forces_augmented.py`. No refusal was added, so no
refusal test.
