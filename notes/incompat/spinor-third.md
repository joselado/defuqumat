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
