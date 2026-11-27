# The third derivatives of a nonmagnetic spinor: Raman, electrostriction, piezoelectric (P202)

Branch `spinor-third`, from master `85dd2403`. Harness `notes/incompat/spinor-third-harness/`.

## 1. The plan (2026-11-27, before any code)

### 1.1 What refuses today, and where

Three entry points call `require_a_sternheimer_regime(calculation)` without `noncollinear=True`
(`response/sternheimer.py:1528`): `electrostriction()` (`electrostriction.py:1027`),
`require_a_piezoelectric_tensor()` (`piezo.py:755`) and `raman_tensors()` (`nonlinear.py:468`).
The second derivatives below them run on a spinor with `nspin_mag = 1`: the dielectric tensor and
the Born charges (P83, P98), the strain response and `C_ijkl` on a norm-conserving dataset (P191),
the `Gamma` displacement response and dynamical matrix on the whole-k route (P192).

### 1.2 The probe (guard bypassed, package untouched)

`probe.py`, norm-conserving AlAs (`alas-raman.in` at `2 2 2`, 8 k-points, `nosym`) as a spinor
without spin-orbit coupling, `tr2 = 1e-24`, CG threshold 1e-12, this workstation.

| quantity | whole-k route (`memory_mode='speed'`) | walked route (memory mode, `k_batch = 1`) |
|---|---|---|
| Raman | fails, `Incompatible types for broadcasting: complex128[338] and complex128[169]` in `sum_band` | runs, 19.06518427 |
| electrostriction (`elastic=False`) | same site (not run, same function) | runs, 51.72688937 |
| piezo, `method='autodiff'` | `reject_spinors` in `forces/energy.py:427`, called from `piezo.py:788` | runs, 2.254953194e-2 |
| piezo, `method='zstar_eu'` | runs, 2.254953194e-2 | (whole only) |

So the walked route already carries a spinor (`chunked_third.raw` uses `Calculation.smooth_density`
and `Calculation.becsum(symmetrize=False)`, both with a `noncolin` branch; `chunked.py:709` has the
spinor energies), and the whole-k route fails at two sites.

Against the `nspin = 1` run of the same cell the walked spinor read 1.4e-6 (Raman), 1.8e-6
(electrostriction) and 5.6e-7 (piezo), where `nspin = 1` walked against `nspin = 1` whole reads
7.9e-15, 2.1e-13 and 1.6e-14. **This is the ground state, not the response** (`probe_state.py`):
the two SCFs stop at densities 2.6e-7 apart at `conv_thr = 1e-12` (energies 1.9e-13 Ry apart),
and a third derivative is first order in that. With the scalar ground state written as a spinor
(`common.as_spinor`: band `2n` is `(psi_n, 0)`, band `2n+1` is `(0, psi_n)`, the density the
scalar one) the walked piezo reads 6.2e-11 from `nspin = 1`, and the same with every spinor turned
by one global SU(2) (`a = 0.6 e^{0.7i}`, `b = 0.8 e^{-1.9i}`). So **every identity below is taken
on one ground state, embedded**, and the two-SCF number is reported beside it as what the SCF's
stop costs.

### 1.3 The sites to change

1. **`electrostriction._second_order_energy_at`** (the functional `F` both third derivatives
   differentiate): `raw_density` calls the collinear `sum_band`, and `mixed_becsum`
   (`strain.py:276`) calls the collinear `becsum_of`. Replace by `strain._smooth_density`
   (already the spinor branch of `SternheimerSolver.density_parts` at the moved cell) and a
   spinor branch in `mixed_becsum` (`moved._noncollinear_becsum(states, weights)`, which is what
   `born._raw_mixed_state` and `SternheimerSolver._raw_becsum` take). `mixed_becsum` is also
   called in `_position_response.operators` and in `strain._frozen_density_response`, so one
   branch reaches all of them. The `nspin = 1` numbers must not move (same cores, bit identity
   or 1e-14).
2. **Nothing else in `F` reads a spin shape**, to be confirmed by the identity:
   `second_order_band_terms`, `position_residual`, `_project_conduction`, `_apply_overlap` index
   `hamiltonians[spin]` with `spin in range(psi.shape[0])`, and a spinor has one channel of
   `2 npwx`-long bands; `apply_s` is the spinor Hamiltonian's (`qq_so`); the PAW one-centre block
   loops over `nspin_mag = 1`; `measure` reads `rho.shape[0] = 1`; the weights are the solver's
   `wg` (1 per spinor band, 2 per scalar band), so no explicit spin factor appears and
   `eps = 1 - 16 pi F / Omega` holds for both.
3. **`piezo._frozen_energy_of` and `_shifted_frozen_energy_of`** call `energy_at` without
   `spinors=`; pass `spinors=bool(calculation.noncolin)` as `born.py:226` and `elastic.py:298` do.
   `_raw_mixed_state`, `_full_zone_field_response`, `_multiplier_response` and
   `constraint_strain_term` are the Born charges' and have their `noncolin` branches.
4. **Routes.**
   - Raman: the walked displacement response (`chunked_phonon`) contracts the collinear `qq` and
     `dynamical_matrix(response=walked)` refuses a spinor, so `vibrational_spectrum` would break.
     Take the whole-k route for a spinor by name (`_streams(..., whole_k=...)`, as
     `phonon._walk_lacks`). For a norm-conserving spinor the walked route ran in the probe; it is
     not offered, so that one rule covers the dynamical matrix and the Raman tensor.
   - Electrostriction: the walked strain response of a norm-conserving spinor is measured
     (P191). Measure the walked third derivative against the whole one and keep the walk if it is
     an identity; `elastic=True` follows `elastic._walk_lacks`.
   - Piezo: measure walked against whole for norm-conserving, ultrasoft and PAW spinors; route a
     regime that does not agree to the whole-k route by name.
5. **Guards, each fired before any state is read.**
   - A magnetized spinor (`nspin_mag = 4`): refused by name at each of the three doors
     (a new `require_a_nonmagnetic_spinor(calculation, what)` beside the Sternheimer guard, which
     with `noncollinear=True` lets it through). `piezo._Regime` has no `nspin_mag`; add it from
     `System.nspin_mag` so the input-only guard can refuse.
   - Electrostriction of an ultrasoft or PAW spinor: the strain response refuses it
     (`strain.require_a_measured_spin_regime`). Fire that at the door, unless 1.5 lifts it.
   - `method='zstar_eu'` of the piezo on an augmented spinor reaches `strain.overlap_derivatives`
     (collinear `qq` on `npwx`): refused by name, unless 1.5 lifts it.
   - Everything the Sternheimer guard still refuses stays: `nspin = 2`, a spiral, DFT+U, a
     magnetic field, a metal, a potential-only meta-GGA.
6. **Callers**: `Calculator.get_raman_tensors`, `get_electrostriction`, `get_piezoelectric_tensor`
   (input-only guard), `workflows/piezo_ladder.py` (same guard on its first rung),
   `spectra.vibrational_spectrum` (Raman with `keep_internals`, then the dynamical matrix).

### 1.4 What the identity cannot see, and the check for it

A spinor without spin-orbit coupling has `fcoef = 1`, `qq_so = 1 x qq`, a `dvan_so` diagonal in
spin, and states that are pure up or down. The SU(2) arm removes the last. The rest needs
spin-orbit coupling, and a reference that shares no assembly with the third derivative:

- **Raman**: a central difference of the spinor dielectric tensor (validated against `ph.x`
  with spin-orbit coupling, P83 and P98) over re-converged displaced geometries, steps `h` and
  `h/2`, Richardson. `test_nonlinear.py::_epsilon_displaced` is the scalar form.
- **Electrostriction**: the same in a strain at the frozen sphere (`at_strain`), `dielec.f90`'s
  sum without the average, as `test_the_third_derivative_matches_a_finite_difference` does.
- **Piezo**: on a coarse mesh a Berry-phase difference is 14 per cent from the response route
  (the mesh), so it cannot see a small defect. Exact on the mesh instead: (a) the interchanged
  contraction `piezoelectric_from_strain_response` (the strain's `dpsi` against the field's
  `b`), which puts the validated spinor strain response on the screened side; (b) a finite
  difference of the occupied projector of re-converged strained cells,
  `-(2/Omega) sum w Re <b_k| [P_occ(+h) - P_occ(-h)]/2h |psi>`, gauge invariant, sharing only `b`
  with the route under test; (c) the same assembly in the position coordinate
  (`born_charges_from_stress_route`) against the spinor Born charges; (d) `autodiff` against
  `zstar_eu`.
- **The control of each**: the same analytic number at `soc_scale = 0`, which must sit from the
  reference by far more than the agreement.

Cells: `se-trigonal-soc.in` (norm-conserving, `lspinorb`, no inversion, 3 atoms, `2 2 2`, 20 Ry;
P191's cell; class 32, so `e_11`, `e_14`, Raman-active modes and `d(eps)/dx` all nonzero, to be
verified first). For the augmented spinor with spin-orbit coupling: AlAs with the fully
relativistic ultrasoft pair of `alas-epsilon-us-soc.in` on an unshifted `2 2 2` with `nosym`
(zincblende, `e_14` and the Raman tensor nonzero), at a cutoff low enough for a 6 GB slot.

### 1.5 The scope question for the reviewer

The electrostriction of an **ultrasoft or PAW** spinor needs I11's remaining lift: the strain
response of an augmented spinor (`strain.overlap_derivatives` with `qq_so` on the `(2, npwx)`
spinor, as `phonon.py:1300` has it for a displacement, and the spinor `mixed_becsum` of 1.3).
Options: (A) lift it here on the whole-k route, checked by the embedded identity on ultrasoft and
PAW silicon and by a finite difference with spin-orbit coupling on the fully relativistic AlAs
pair, with `C_ijkl` of an augmented spinor either measured (I87's multipliers with
`spinors=True`) or kept refused; (B) keep it refused by name at the electrostriction's door and
record it as what is left. Raman and the autodiff piezo do not need it.

### 1.6 Sizes

The whole-route piezo holds a forward-over-reverse tape: 4.2 GB for norm-conserving AlAs at 64
k-points and `ecutwfc = 10`, 10.1 GiB for the ultrasoft tiny cell at 8 k-points (10/44 Ry). A
spinor doubles the band length and the band count, so the augmented whole-route piezo does not fit
5 or 6 GB at those sizes; it is measured walked (one chunk's tape) and whole only on a cell that
fits, and what could not be taken whole is said.

### 1.7 `ph.x`

`PHonon/PH/phq_readin.f90:817-818`: `IF (noncolin.and.(lraman.or.elop)) CALL errore('phq_readin',
'lraman, elop, and noncolin not programmed',1)`. Also `:811-815` refuse `lraman` with PAW and with
ultrasoft, and `phq_setup.f90:124` with a GGA. `ph.x` has no electrostriction and `pw.x` no
piezoelectric tensor. So there is no reference code for any of the three on a spinor.

## 2. The review of the plan (fable, read-only, 2026-11-27) and what was taken from it

- **No reference saw spin-orbit coupling on an augmented piezoelectric tensor** (the interchanged
  contraction, the projector difference and the stress-route Born charges all assume `S = 1`).
  Taken: the spinor branch of `strain.overlap_derivatives`, so that the transcribed route
  (`method='zstar_eu'`) runs on an ultrasoft spinor and stands against the differentiated one; a
  mutation of `constraint_strain_term`; a fully relativistic PAW dataset refused by name.
- **Every arm of the plan was `nosym` on a non-polar cell**, so the averages were not under test.
  Taken: wedge arms, one of them polar.
- **The `soc_scale = 0` control is global.** Taken: one mutation per spinor term that can fail
  silently (section 3.5).
- **Scope (1.5): option B**, the electrostriction of an augmented spinor stays refused, at the
  door and before any state is read. Option A needs a route rule in three places
  (`chunked_strain.py:344` contracts the collinear `qq`), opens `get_strain_response` and the
  augmented `C_ijkl` of a spinor, and its only spin-orbit check would not fit a 6 GB slot.
- **A random U(2) per Kramers pair** in place of one global SU(2) (rule D4), and `P_c` applied to
  `b` in the projector difference.
- Not taken: a guard before the implicit SCF in `Calculator.get_raman_tensors` and
  `get_electrostriction`. Both refuse after the SCF for every regime they refuse, as before.

## 3. What was done, and the numbers

### 3.1 The code

- `strain.mixed_becsum`: a spinor branch (`Calculation._noncollinear_becsum`).
- `electrostriction._second_order_energy_at`: the density through `strain._smooth_density`.
- `piezo._frozen_energy_of`, `_shifted_frozen_energy_of`: `spinors=bool(calculation.noncolin)`.
- `strain.overlap_derivatives`: the `qq_so` branch (the transcribed piezo route's only reader on a
  spinor; the strain response of an augmented spinor is refused before it).
- `nonlinear.raman_tensors`: a spinor takes the whole-k route by name.
- `piezo._symmetric_in_the_strain`: the differentiated tensor of a spinor symmetrised in its
  strain pair (3.4, a defect the spin-orbit check found).
- `electrostriction.require_a_measured_spinor_third_derivative`, called at the three doors after
  `require_a_sternheimer_regime(..., noncollinear=True)`; `piezo._Regime.nspin_mag`.

`nspin = 1` did not move: before and after the change, the same 13 printed digits on the
norm-conserving cell (Raman 19.06515721258, `d(eps)/dx` 51.72679589383, `e_14` 2.254952175923e-2)
and on ultrasoft and PAW silicon (Raman 68.60662601400 and 68.60403365521, `d(eps)/dx`
214.2549799346 and 214.1171107589), whole and walked (`logs/probe0-nc-one.log`, D22
`base-si-*.log` against `after-si-*.log`).

### 3.2 The identity, on one ground state

`identity.py`. The scalar ground state written as a spinor, plain ("embedded") and with each
Kramers pair at each k-point turned by its own random U(2) ("turned"); `tr2 = 1e-24`, CG
threshold 1e-12, SCF `conv_thr = 1e-12`; relative to the largest element of each tensor. The
control is the embedded state with the spinor occupations halved.

Norm-conserving AlAs (`alas-raman.in` on `2 2 2`, `nosym`):

| quantity | whole-k | walked | walked against whole (spinor) | control |
|---|---|---|---|---|
| Raman | 7.0e-11 | (whole by rule) | | 0.45 |
| `d(eps)/dx` (`elastic=False`) | 3.2e-10 | 3.2e-10 | 9.9e-14 | 0.29 |
| `d(eps)/dx`, `C_ijkl` and `M` together (`elastic=True`) | 3.8e-10 | 3.8e-10 | 1.0e-13 | 2.9 |
| piezo, differentiated | 6.2e-11 | 6.2e-11 | 4.2e-15 | 0.41 |
| piezo, `zstar_eu` | 6.2e-11 | | | 0.41 |
| frequencies and Raman activities (`vibrational_spectrum`) | 5.0e-10 | | | |

The turned arm reads the same as the embedded one to the digits given. On the spinor's own
SCF the three read 1.4e-6, 1.8e-6 and 5.6e-7 (the densities 2.6e-7 apart).

On a symmetry-reduced k-set, no spin-orbit coupling: `alas-raman-wedge.in` (8 of 64 points)
Raman 5.7e-14, `d(eps)/dx` 9.2e-10, piezo 5.5e-15; the polar `mm2` cell
`alas-raman-polar-wedge.in` (18 points, the branch `_polar_norm_conserving`) piezo 1.3e-14 whole
and 2.4e-15 walked.

Ultrasoft and PAW (D22):

| cell | quantity | embedded | turned | control |
|---|---|---|---|---|
| `si-us-nosym.in` | Raman | 2.2e-14 | 2.2e-14 | 0.41 |
| `si-paw-nosym.in` | Raman | 4.9e-11 | 4.9e-11 | |
| `alas-piezo-tiny.in` (US, 10/44 Ry, 8 k) | piezo, walked | 6.2e-9 | 3.1e-9 | 0.42 |
| the same | piezo, `zstar_eu` | 6.1e-11 | 6.2e-9 | |
| the same on one k-point | piezo, whole | 5.8e-14 | 6.0e-14 | |

**The 6.2e-9 of the ultrasoft cell is the scalar SCF's stop.** The piezoelectric tensor is first
order in the ground state's error, and the embedded and the turned state are re-diagonalised
from different starts. With the scalar SCF at `conv_thr = 1e-16` the walked differentiated route
reads 7.5e-11 embedded and turned, and `zstar_eu` 6.1e-11 both (`id-alas-us-*tightscf.log`);
with the CG threshold at 1e-18 instead, nothing moves (6.128e-11 and 6.174e-9,
`id-alas-us-z-tight.log`). `alas-piezo-tiny-paw.in` (PAW), walked: 4.7e-11 embedded and turned.

**The whole-k differentiated route of an augmented spinor is measured on one k-point only.** Its
tape is 10 GiB at `nspin = 1` on the eight-point cell (`piezo.py`), four times that for a spinor,
so on eight points it was taken walked, and whole on `1 1 1` (5.8e-14).

### 3.3 With spin-orbit coupling, trigonal Se (norm-conserving)

`soc.py`, `se-trigonal-soc.in` (`Se.rel-pbe-nc-sg15.UPF`, `lspinorb`, `nosym`, `2 2 2`
unshifted, 20 Ry), SCF `conv_thr = 1e-13`, `tr2 = 1e-24`, CG 1e-12, the whole-k route, D22.
Each analytic column against a central difference at two steps and their Richardson
extrapolation, relative to the column's largest element. The control is the same analytic column
at `soc_scale = 0`.

| column | analytic (largest element) | `h` | `h/2` | Richardson | `soc_scale = 0` differs by |
|---|---|---|---|---|---|
| Raman, atom 0 along x (`h = 0.02` bohr) | 16.1202450 | 6.5e-4 | 1.5e-4 | 1.7e-5 | 2.3e-2 |
| Raman, atom 0 along z | 24.9747483 | 1.7e-3 | 4.2e-4 | 5.7e-6 | 2.1e-2 |
| `d(eps)/dx_xx` (`h = 4e-3`) | 107.267568 | 1.05e-4 | 3.2e-5 | 4.3e-5 | 1.5e-2 |
| `d(eps)/dx_yz` | 25.0602662 | 1.67e-4 | 7.7e-5 | 1.07e-4 | 1.8e-2 |
| piezo `e_k,xx` | 1.05299497e-2 | 8.6e-5 | 4.9e-5 | 6.7e-5 | 3.2e-3 |
| piezo `e_k,yz` (`zstar_eu`) | 2.88738914e-3 | 1.98e-4 | 3.8e-5 | 5.5e-5 | 1.2e-2 |

The Raman differences fall as `h^2` (ratios 4.2 and 4.0) and extrapolate onto the analytic
value. The strain differences do not (ratios 3.3 to 1.8): they sit on a floor of about 5e-5,
the size P100 measured for the norm-conserving scalar control of the same method (2.5e-5). The
reference of the dielectric tensor is the spinor `epsilon` at displaced and at strained cells
(`at_strain`, the frozen sphere). The reference of the piezoelectric tensor is
`-(2/Omega) d/dh sum w Re <P_c b_k| P_occ(h) |psi>`, the occupied projector of each strained
cell against the field's bare perturbation at the unstrained one.

The three piezoelectric routes on this cell: differentiated against `zstar_eu` 5.1e-14 (after
3.4), against the interchanged contraction (`piezoelectric_from_strain_response`, the strain's
`dpsi` against the field's `b`) 4.6e-8. The same assembly in the position coordinate
(`born_charges_from_stress_route`) plus the Born charges is `Z_valence` times the identity
exactly: it is the Born charges' own assembly, so this fixes the sign and the scale and no more.

On the symmetry-reduced k-set (`sewedge`, the group of class 32 on, a second SCF) against the
closed grid: `epsilon` 1.6e-7, `d(eps)/dx` 3.8e-7, piezo 4.5e-7 on both routes, Raman 2.0e-6.
These are two ground states, so the floor is the SCF's, as in 1.2; an average left out reads
1e-2 or more (`nonlinear.py`, 2.5 per cent).

### 3.4 What the spin-orbit check found: the differentiated piezoelectric tensor was not symmetric in its strain pair

On Se the differentiated route and `zstar_eu` were 6.3e-4 apart, and the whole gap is the part of
`e[k, i, j]` antisymmetric in `(i, j)`: 6.3e-4 of the largest element on `e[z, x, y]`, 2.5e-5 on
`e[x, y, z]` and `e[y, z, x]`, with the symmetric part 6.9e-14 from `zstar_eu`. The
differentiated route takes the gradient in all nine components of the deformation, and the
antisymmetric three are a rotation of the lattice. At frozen plane-wave coefficients the scalar
energy does not change under it. With spin-orbit coupling the spinor components are frozen too,
so the lattice turns against the spin frame, and the response of that torque to the field is a
rank-2 pseudotensor, which class 32 allows in the form `diag(g, g, g')` that was read. It is zero
at `soc_scale = 0` on the same cell (2.6e-14) and on zincblende AlAs with spin-orbit coupling
(8.4e-10, not a chiral class). `to_voigt` reads one ordering of each pair, so the Voigt `e_36`
of Se carried it. `piezo._symmetric_in_the_strain` removes it for a spinor; after it the two
routes read 5.1e-14 (Se, whole-k) and 3.0e-10 (ultrasoft AlAs, walked against `zstar_eu`). The
elastic constants already symmetrise each column (`elastic.py:362`, `:478`).

### 3.5 With spin-orbit coupling, zincblende AlAs (fully relativistic ultrasoft)

`alas-epsilon-us-soc.in`'s pair (`Al/As.rel-pbe-n-rrkjus_psl.1.0.0`) on an unshifted `2 2 2`,
`nosym`, 20/160 Ry, D22.

| check | result |
|---|---|
| Raman, atom 0 along x, against the displaced `epsilon` (`h` = 0.02, 0.01, Richardson) | 1.39e-4, 3.3e-5, 4.1e-6 (analytic 31.0030279) |
| Raman, atom 1 along z | 1.40e-4, 3.4e-5, 1.1e-6 |
| piezo, walked differentiated against whole-k `zstar_eu` | 3.0e-10 (`e_14` 2.5100e-2 e/bohr^2) |
| the wedge against the closed grid (two SCFs) | `epsilon` 1.6e-7, Raman 1.9e-7, piezo 4.0e-7 |

The walked differentiated route has its own copy of the constraint sandwich
(`born.constraint_sandwich_at`, the Born charges', validated against `ph.x` on this dataset
pair in the position coordinate), and `zstar_eu` and the whole-k route have
`piezo.constraint_strain_term`. So their agreement checks one against the other, and **the
mutation** says it would have read differently: with `1 x qq` for `qq_so` in
`constraint_strain_term`, `zstar_eu` moves by 2.5e-2 and the two routes split by 2.5e-2, where
they agree to 3.0e-10.

The control of the Raman difference: the analytic tensor at `soc_scale = 0` is 1.0e-2 away, so
the difference sees the coupling by more than three orders. **One mutation did not
discriminate**: with the `becsum` inside the second-order energy built at `soc_scale = 0`
(`fcoef` dropped), the Raman tensor moves by 4.6e-7, below the extrapolated difference. That
term is not resolved on this cell. The piezoelectric tensor's own spin-orbit shift here is
1.9e-4 (`e_14` 2.51048e-2 at `soc_scale = 0`).

### 3.6 Routes, and what is open

- **Raman**: whole-k for every spinor, by name. The Raman tensor of `alas-piezo-tiny-paw.in` as a
  spinor did not fit a 6 GB slot (exit 137, `id-alas-paw-walk.log`), so PAW is measured on
  silicon only (`OPEN.md` Part XXXIV item 2). On the ultrasoft AlAs cell the Raman identity
  reads 5.7e-11 embedded and 1.3e-9 turned at `conv_thr = 1e-12` (control 0.44).
- **Piezo**: walks. Se with spin-orbit coupling, walked against whole-k on one ground state:
  1.5e-14.
- **Electrostriction**: whole-k for every spinor, by name, **because the walked one is 4.5e-7
  from it with spin-orbit coupling** (Se, one ground state: 163.78720555 against 163.78719344;
  `se-walk.log`, `se-base-es.log`), where the spinor without spin-orbit coupling reads 9.9e-14.
  Not located (`OPEN.md` Part XXXIV item 1). The rule was added after the measurements of 3.2,
  whose walked `d(eps)/dx` column is therefore of a route that is no longer offered.

### 3.7 Still refused, each with a fast test (`tests/regression/test_spinor_third.py`)

- a spinor with a magnetization, at the three doors and the input-only piezo guard;
- a fully relativistic PAW dataset;
- the electrostriction of an ultrasoft or PAW spinor, before any state is read;
- `nspin = 2`, a spinor metal, a spiral, a spinor with a Hubbard U, a spinor under a magnetic
  field: the last three used to stop at the `noncolin` line of the Sternheimer guard and now
  rest on their own lines.

Fast tests, one pytest process per file through the lock wrapper, `-m 'not slow'`: the 30 files
that name a touched function, 682 passed, none failed, 168 deselected
(`spinor-third-harness/logs/fast-tests.log`, taken before the last five fast tests and the
electrostriction's route rule were added); `test_spinor_third.py` and `test_strain_spin.py`
again at the end, 28 passed, 30 deselected. `tools/check_guide.py` passes.

Slow, written and not run (the user's rule): the 18 slow tests of `test_spinor_third.py`. Their
bounds are the harness's numbers above with a margin, each at the `conv_thr` it was measured
at.

### 3.8 Where the runs are

This workstation: `spinor-third-harness/logs/` (the probe, the norm-conserving identities, the
wedge identities, the fast tests). D22: `/l/ladovj1/review/spinor-third/*.log` and `out*/`,
the logs copied to `spinor-third-harness/logs/d22/`. The code of each D22 run is the worktree
named in its log's first line (`w-spinor-third` to `w-spinor-third-g`, refs `spinor-third-a` to
`-g`); the package code is the same from `-e` on, and before `-e` it lacks the strain-pair
symmetrisation only. The electrostriction's whole-k rule for a spinor came after every D22 run.
