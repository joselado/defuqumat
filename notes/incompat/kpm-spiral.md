# The KPM traces of a spin spiral: inventory and plan (2026-11-27, branch `kpm-spiral` from `b6366810`)

**Status 2026-11-28: executed as `PLAN.md` P206 on branch `kpm-spiral` (rebased on master
`155070ef`), stages 1 to 4 committed, not merged, not pushed. The measured numbers and what changed
from the plan are in section 14, the fix log; the numbers tagged "expected" above are the plan's and
are superseded there.** The status of the plan as written:

**Status: inventory and plan only, no code in `defuqumat/` or `tests/`. Reviewed by Fable on
2026-11-27: "proceed after plan changes"; the changes are applied (section 13).** This is `OPEN.md` Part
XXXVI item 1. An agent that has only this file can carry the plan out; a `PLAN.md` P number is
taken when it lands. The plan goes to a Fable reviewer before any code (section 11 holds the
questions, each with the recommended answer).

Everything in section 3 was measured on this workstation by the harness
`kpm-spiral-harness/` (three scripts, a log beside each run), with no SCF: the starting density of
the spiral, which carries the moments by construction, and the guard bypassed by a copy of
`require_a_kpm_regime` without its spiral branch. Every other number in this file is tagged
**expected** and is the executor's to measure.

The central claim, in three sentences. The Chebyshev engine already runs on the doubled layout
of a spiral, because `live_mask` reads `SpinorHamiltonian.state_mask`, which concatenates the
rows `ik` and `nk + ik`; with the guard bypassed, the exact DOS and PDOS moments of the spiral
meet the dense matrix to 5e-13 and 9e-15, and the supercell to 1.9e-11 of 848 (DOS) and 2.4e-14
(each supercell atom's PDOS columns), also with DFT+U (2.8e-13) and a fully relativistic dataset
at `soc_scale = 0` (1.6e-12). What is missing
is wiring at four places: the point vector of the LDOS and the velocity's k-list must be taken
on the two spheres (both then meet their reference to round-off, 6e-16 and 1.3e-10 of 4e3, with
arms that miss by 1e-2 and 3e2), the PDOS along the local moment needs the axis of each atom, taken from the SCF's own states as
`get_pdos` takes it, and then two start vectors per spatial orbital along that axis (the cross
moment `<phi_dn|T_n|phi_up>`, 3.7e-15 by the doubling trick, is the test-side reference),
and the spin-resolved trace, the unfolding, the augmented datasets and the symmetry-reduced
k-set of the per-orbital traces keep a refusal by name. So the lift is a phase of stages, each
small, and none needs a new operator. The spiral refusal becomes per trace, so that each
intermediate commit refuses by name what it has not yet measured.

Sections: 1 inventory, 2 the physics, 3 what the probes measured, 4 decisions, 5 stages,
6 validation, 7 tests, 8 record entries, 9 guide text, 10 rules for the executor, 11 questions
as the review decided them, 12 the overlap with branch `kpm-spinor-us`, 13 the review and what it
changed.

---

## 1. Inventory

Read from the code at `b6366810` with grep and sed; the rows marked *run* were executed by the
probes of section 3. Line numbers are of `b6366810`: grep the function name.

### 1.1 Every guard and wrong path a spiral meets on the KPM route

| # | where | what it does on a spiral today | what it would do with K1 lifted (measured) | in this plan |
|---|---|---|---|---|
| K1 | `kpm/dos.py:228-239`, `require_a_kpm_regime` | refuses every trace: "does not run on a spin spiral, whose two spinor components live on different spheres" | nothing more: the DOS and the PDOS run and are right (section 3) | lifted for the regimes of section 4 |
| K2 | `kpm/dos.py:425`, `kpm_setup`'s pre-check `if gamma_only or calculation.spiral: require_a_kpm_regime(...)` before `symmetrized` | puts an augmented spiral on K1 rather than on the overlap | an augmented spiral gets the norm-conserving message "The total and projected density of states (get_kpm_dos, get_kpm_pdos) run on S^(-1/2) H S^(-1/2)", which contradicts the call (*run*, `probe_regimes-augmented.log`) | a refusal of its own, K3' |
| K3 | `kpm/overlap.py:260-264`, `symmetrized` | not reached (K1) | "qq_so couples the two spin blocks of S": **false for a spiral**, whose `qq_so[0,1]` is exactly 0 and `qq_so[0,0] = qq_so[1,1]` exactly (*run*, ultrasoft and PAW oxygen chain) | stays refused, message K3' names the two spheres; section 12 |
| K4 | `kpm/moments.py:47-51`, `live_mask` | correct already (`state_mask` = `_as_state(mask)`, rows `ik` and `nk + ik`); the comment "both components share the sphere" is wrong for a spiral | as now (*run*: the mutant "up mask on both halves" misses the dense trace by 3.92 of 313 (h2) and 1.82 of 212 (si2)) | comment only |
| K5 | `kpm/moments.py:167-177, 180-209`, `pauli`, `spin_moments` (`run_kpm_dos(spin_resolved=True)`) | not reached | **wrong with no error**: `pauli` pairs the up and down entries of one index, which sit on two spheres (different plane waves). `s_x` moments up to 3.84 and 3.17, `s_y` 0.38 and 1.20 (h2, si2), where the laboratory trace is exactly 0 at each k; `s_z` is right (2.9e-13) | refused by name, D6 |
| K6 | `kpm/traces.py:236-259`, `point_vectors` (`run_kpm_ldos`) | not reached | crashes: `ValueError: operands could not be broadcast together with shapes (8,161,3) (4,1,3)` (it reads `fft_index` and `mask` with `2 nk` rows against `nk` k-points) | fixed, stage 3 |
| K7 | `kpm/traces.py:337-353`, `primitive_subset`, and `:393` `run_kpm_unfolded`'s `at_kpoints` | not reached | `NotImplementedError: at_kpoints on a spin spiral is not implemented ...`: a message about the basis, not about the unfolding | refused by name, D7 |
| K8 | `kpm/traces.py:124-151`, `whole_grid_calculation` (the PDOS, LDOS, spin DOS through `dos.py:480` `_on_the_whole_grid`, conductivity) | not reached | on a symmetry-reduced spiral (P155, norm-conserving only) it calls `at_kpoints`, which a spiral refuses with the basis message (*run* on the zigzag chain, section 3); on a `nosym` spiral it returns the calculation unchanged (an automatic grid, not reduced) | refused by name for the per-orbital, per-point and velocity traces on a wedge, D5 |
| K9 | `kpm/conductivity.py:129-168`, `velocity_tangents` | not reached | `ValueError: at_kcart on a spin spiral takes the doubled basis list ... got 4 rows for nk = 4`: it passes `kpoints.cartesian` (`nk` rows) where `at_kcart` wants `spiral_kcart` (`2 nk` rows) | fixed, stage 4 |
| K10 | `kpm/conductivity.py:114-126`, `require_a_velocity` | refuses DFT+U and `lelfield` on the conductivity, for every regime | unchanged: it refuses a spiral with either for the same reason as any run | stays |
| K15 | nothing: K1 is the only guard between a spiral and the DOS, PDOS and LDOS with DFT+U, with `lelfield` (`h-chain-spiral-lelfield.in`), with a fully relativistic dataset at `soc_scale = 0` (the NiI chain) and with a norm-conserving meta-GGA (the SCF admits it; only PAW's one-centre `tau` on a spiral is refused, `scf/driver.py:3509-3540`) | not reached | DFT+U and `soc_scale = 0` probed, section 3 (`probe_extra-*.log`); `lelfield` and meta-GGA not probed | the probed ones run; `lelfield` and meta-GGA on a spiral are refused by name in K1 (D11) |
| K11 | `kpm/control.py` (`ritz_pairs`, `sample_overlaps`, `control_corrections`) and `kpm/dos.py:500-520` `variate_corrections` | not reached | runs: `live_mask` and the spliced `atomic_orbitals` (P203) have the state's shape `(nk, 2 npwx, natw)` (*run*, `probe_guard-*.log` D) | stage 1 measures its unbiasedness |
| K12 | `kpm/traces.py:191-233`, `run_kpm_pdos` | not reached | runs on the up/down columns, so along `z` only: moments against the dense spectrum 8.7e-15 (h2) and 1.3e-14 (si2) | stage 2 adds the local axis, D3 |
| K13 | `calculator.py:3467-3490`, the pools guard | every `get_kpm_*` refuses under `DEFUQUMAT_POOLS`, for every regime | unchanged | stays (a pool holds its own rows only) |
| K14 | `system/symmetry.py:require_no_spin_flip` at each `run_kpm_*` | collinear only, cannot meet a spiral | unchanged | stays |

| K16 | `kpm/dos.py:run_kpm_dos(kpoints=...)` on a spiral: `threaded_calculation` returns a spiral unthreaded (`workflows/nscf.py:606-607`), so `kpm_setup` builds a fresh `Calculation` on the given set (`kpm/dos.py:417-420`) | not reached | a route no probe ran | one check (the SCF's own set passed as `kpoints=` gives the same exact moments to round-off, F17) or, if it does not, a refusal by name |

The routes behind K1, so that lifting it exposes nothing in silence:

- **The chunked k axis.** `chebyshev_moments` walks `ik` in `[0, nk)` by `map_k`, and the
  Hamiltonian indexes rows `ik` and `ik + nk` itself (`SpinorHamiltonian._rows`). Measured:
  `k_batch = 1` against the whole axis 3.6e-14 (h2) and 3.2e-14 (si2).
- **Memory mode** is the CPU default; every probe ran in it (lazy projectors on the doubled
  list), so nothing else is routed.
- **Entry points below the facade**: `run_kpm_dos`, `run_kpm_pdos`, `run_kpm_ldos`,
  `run_kpm_unfolded`, `run_kpm_conductivity`, `kpm_setup`, `kpm_moments`. Each keeps or gains its
  refusal at the function, not at `Calculator`.

### 1.2 Tests that assert the refusal today, and must be retargeted

- `tests/unit/test_spiral_projections.py::test_what_a_spiral_projection_still_refuses`, lines
  330-340: `run_kpm_pdos` on the h2 spiral must raise "spin spiral" before `atomic_orbitals`
  is called. Retarget: the KPM PDOS of the h2 spiral runs and calls the spliced orbitals; the
  order assertion moves to the augmented spiral (K3' fires before `atomic_orbitals`).
- `tests/unit/test_kpm_augmented.py::test_a_spin_spiral_is_refused_as_a_spiral`, lines 214-261,
  two parameters. `Si.pz-vbc.UPF` (norm-conserving): becomes a positive call, `run_kpm_dos` runs
  on the Si2 spiral at the starting density. The ultrasoft parameter: matches K3' ("ultrasoft
  or PAW spin spiral"), and keeps `"S^-1 H" not in` the message.
- Nothing else: `grep -rn 'match="spin spiral"' tests/` lists 25 assertions; the two above are
  the only KPM ones (the others are real-time, Sternheimer, STM, Wannier, TDDFT, ...).

### 1.3 What QE and Elk do

Neither has a kernel polynomial method, so there is no reference code and every check is an
identity. Checked on 2026-11-27: `grep -rli "kernel polynomial|\bkpm\b|jackson kernel"` over
`quantum_espresso/qe-7.5-ReleasePack/qe-7.5` (`*.f90`, `*.f`) finds one file,
`CPV/src/exx_vofr.f90`, where `kpm` is a stencil index; `grep -rli chebyshev` over the whole QE
tree and over Elk (`/u/40/ladovj1/data/Documents/programs/elkpy/build/elk/`) finds nothing. Elk has
the spiral DOS and PDOS by diagonalisation (`dos.f90`, `spinsprl`, P203), `pw.x` has no spiral.
So the README row keeps empty `QE` and `Elk` ticks, and the timing deliverable is against
`get_dos`/`get_pdos` by diagonalisation on the same spiral, not against a reference code.

---

## 2. The physics

### 2.1 Why the engine already fits

A spiral state at `k` is `(u_up(G) at k + q/2 + G, u_dn(G) at k - q/2 + G)`, stored as one
vector of `2 npwx`: the up component on the sphere of row `ik`, the down one on row `nk + ik`.
`H(k)` maps that space to itself, because the transverse potential `m'_+` is lattice periodic in
the frame turned by `q . r` and so couples `k + q/2 + G` to `k - q/2 + G'`. The trace
`Tr delta(E - H_k)` is a trace over that space, so the random-phase vector on its live
components, `exp(2 pi i u) / sqrt(n_live)` with `n_live = npw(k + q/2) + npw(k - q/2)`, is a
random vector of the basis, and nothing in the recursion needs to know that the space has two
spheres. The interval is the same statement: Lanczos on `H(k)` sees the doubled space.

What does need to know is everything that writes a vector by hand: a point vector (the LDOS),
the Pauli matrices (the spin DOS), the plane-wave subset of a primitive cell (the unfolding),
and the velocity, which is `dH/dk` with both spheres moved by the same `dk`.

### 2.2 The PDOS along an axis, and the cross moment

`run_kpm_pdos` starts one recursion from each Löwdin orbital `phi_{a,sigma}` of the spliced set
(P203, `atomic_orbitals`). The diagonal moments of the up and down columns are the curves along
`z`, `|c_up|^2` and `|c_dn|^2`, which are the same in every cell. The default of a spiral's PDOS
is the local axis (the user, 2026-11-27, P203), and it needs the four components
`(n, s_x, s_y, s_z)` of each spatial orbital: the transverse pair is
`2 e^{2 pi i q . tau_a} sum_n conj(u_n) d_n delta(E - e_n)`, with `u_n = <phi_up|psi_n>`,
`d_n = <phi_dn|psi_n>` and `tau_a` the stored position (P203, section 2.1 of its plan). In moment
form that is `c_n = <phi_dn|T_n(H')|phi_up>`.

The doubling trick gives `c_n` with no new application of `H`. With `a_m = T_m(H') phi_up` and
`b_m = T_m(H') phi_dn`, both already computed by the recursion, `T_m T_n = (T_{m+n} +
T_{|m-n|}) / 2` gives

    c_2m   = 2 <b_m|a_m> - c_0,      c_2m+1 = 2 <b_m+1|a_m> - c_1,

so the cross moments of a spatial orbital are two inner products per step between rows of the
same block. Measured against the dense spectrum: 3.7e-15 and 3.2e-15 (h2), 2.3e-15 and 2.0e-15
(si2), section 3. Then `(n +- a . s)/2` for an axis `a` is a host-side combination of the four
moments, exactly as `resolve_spin_axis` combines the four components of `get_pdos`; it is also
the diagonal moment of the start vector `phi (x) chi_+-(a)`, which is the identity of stage 2's
fast test.

### 2.3 The local axis from moments

`get_pdos` takes the local axis of an atom from its Löwdin moment `M_a = sum_{k,n} wg s_a`, with
the occupations of the run. The KPM route has no states, but `M_a` is
`sum_n f((E_F - e_n)/sigma) s_a(e_n)` with `f` the run's own smearing (`wgauss`), and that is
`sum_n c_n[f] mu_n^{s}` with `c_n[f]` the Chebyshev coefficients of `f` on the interval. `f` is
smooth, so the series converges with no kernel. Measured on the h2 chain at 6 Ry (half width
3.35 Ry, `degauss = 0.1`): `|M - M_exact|` 1.6e-4 at N = 64, 1.6e-8 at 128, 3.5e-16 at 256, with
the reference the dense spectrum, all states. **With the Jackson kernel the moment is off by
2.1e-4 even at N = 1024** (0.035 degrees), because the kernel broadens a function that needs no
broadening. So the axis uses the undamped series of `f`, at a moment count set by `degauss`
(section 4, D3) and not by the broadening of the curves. On this cell the `nbnd` lowest states
give the same moment as all of them to 0.0 (the band above `nbnd` holds 2.1e-15), so
`get_pdos`' axis and the KPM axis agree.

With `occupations = 'fixed'` there is no `sigma`. Any smooth function that is 1 below the gap
and 0 above it gives the same `M_a` exactly, so the plan takes `f` an `erfc` centred mid-gap
with a width of a twelfth of the gap, the gap read from the control variate's Ritz values
(`ritz_gap_level`, P172) or from the HOMO and LUMO the caller passes.

### 2.4 The LDOS at a point

The start vector at `r0` is `exp(-i (k +- q/2 + G) . r0) / sqrt(Omega)` on each component's
sphere, `G` from that row's `fft_index`. The trace sums the up and down vectors, so the
`exp(-+ i pi q . r0)` part of the phase is a global phase of each vector and drops out: measured,
the vector with `k` on both halves meets the reference to 6.0e-16 as the one with `k +- q/2`
does to 6.2e-16 (h2). Only the rows matter: both halves on the up rows misses by 1.15e-2 of 0.50
(h2) and 3.3e-2 (si2). The plan writes `k +- q/2` anyway (one line), and says that no test can see
it, so that it is not counted as a check (the trap "a check whose null result cannot be told
from a pass").

The integral of the LDOS to the Fermi level is the density at `r0`, the check P168 used
(3.4e-4 at 0.005 Ry and 2.9e-5 at 0.0025 on silicon across a gap). On a spiral the charge density
is lattice periodic, so the same check holds against `SCFResult.density[0]` at a grid point.
`h-chain-spiral-fixed.in` is gapped (0.156 Ry in `pw.x`, I85), so it is the cell for it.

### 2.5 The conductivity

`v_a = dH/dk_a` at a frozen sphere. For a spiral the kinetic term of the up component is
`|k + q/2 + G|^2` and of the down one `|k - q/2 + G|^2`, the projectors sit on the two spheres,
and `q` does not move with `k`, so the velocity is the `jvp` of `H` along the doubled list with the
same tangent on both halves. That is what `VelocityOperator` already does
(`response/velocity.py:306-322`, held against the NiI supercell, P19 family), and
`velocity_tangents` reads `calculation._kcart` before `kpoints.cartesian`, so in the probe
setting `_kcart = spiral_kcart(...)` was the whole change. Measured against the four-cell
supercell (exact two-index moments, `N = 16`, directions `z` and `x`): 1.3e-10 of `|mu_zz|` 3.8e3
on the Si2 chain with projectors; both halves at `k` misses by 75.7 (`zz`) and 0.44 (`xx`), the
halves exchanged by 303 and 1.75. On the hydrogen chain (no projectors) `xx` is blind to both arms
(4.9e-11 against 4.9e-11): the kinetic velocity across the chain does not carry `q`, so the cell of
the conductivity check must have projectors.

**So the conductivity is in scope** (section 11 asks it, with this recommendation). The missing
term the OPEN item names, "the velocity operator on two spheres", is the doubled list, which
`VelocityOperator` holds and the probe measured; it costs no new operator. It stays refused for a
spiral with DFT+U (K10, for every regime) and with an augmented dataset (K3', and
`VelocityOperator` refuses an ultrasoft or PAW spiral too, `velocity.py:248-256`).

### 2.6 What stays refused, each with its missing term

- **The spin-resolved DOS** (`spin_resolved=True`). In the laboratory frame
  `Tr[sigma_x delta(E - H_k)]` is exactly 0 at each `k` (`sigma_x` has no element between
  `k + q/2 + G` and `k - q/2 + G'` unless `q` is a reciprocal vector), so the laboratory spin DOS of
  a spiral is `(0, 0, s_z)` and says nothing. The quantity a user wants is in the turned frame:
  `sigma'_+ = sum_G |k + q/2 + G, up><k - q/2 + G, dn|`, which pairs the two spheres **by Miller
  index** (the trap "neighbouring k-points do not share a G-sphere; align by Miller index"): the
  same `G` sits at different positions of rows `ik` and `nk + ik`, and is on one sphere and not the
  other near the cutoff. That alignment is the missing term. Its check exists (the integral to
  `E_F` is the turned-frame moment of the cell, `SCFResult.density[1:]` integrated), and it is a
  follow-up (section 11, question 3).
- **The unfolding.** Its subset is "the plane waves `k_p + G_p` of the primitive cell"; for a
  spiral each component carries `k_p +- q/2`, so the subset, and what `A(k_p, E)` means, need a
  convention per component, and there is no reference or identity for it. Refused with that
  sentence before `at_kpoints` is reached.
- **An ultrasoft or PAW spiral, every trace.** `S` of a spiral is block diagonal,
  `diag(S_{k+q/2}, S_{k-q/2})`, each the collinear `1 + B Q B^dagger` with `Q = qq_so[0,0]`
  (exact, section 3), so `S^(-1/2)` is the collinear one of P171 per sphere. It is not built: the
  `SymmetrizedHamiltonian` holds one `U` per k-point, and the spinor form is item 2's
  (`kpm-spinor-us`, section 12). Refused with that sentence (K3').
- **The per-orbital, per-point and velocity traces on a symmetry-reduced spiral** (PDOS, LDOS,
  conductivity). They need the whole grid, and a spiral's calculation is not moved to another
  k-set (`at_kpoints` refuses it). Refused with "pass a `nosym` run" (D5). The DOS, a scalar trace,
  runs on the wedge (D5).
- **The conductivity with DFT+U or `lelfield`**, as for every regime (K10).
- **`lelfield` and meta-GGA on a spiral, every trace** (D11). Neither was probed. `lelfield`'s
  `H_E` couples neighbouring k-points through the frozen states, and on a spiral its strings run
  over the doubled list; a meta-GGA adds `div(v_tau grad)` on two spheres. Each is a Hamiltonian
  term the dense `matrix(ik)` also carries (`berry.matrix`), so lifting either is one V1-form probe;
  until then each refuses by name in K1, with a sibling test.

---

## 3. What the probes measured

All on this workstation, through `tools/local/py1.sh`, at the starting density, the guard
bypassed. Cells chosen for cost: an identity of the route holds at any cutoff. `h2` is
`h2-chain-spiral.in` (two H, both off the origin, `H.pz-vbc`, no projectors), `si2` the same file
with `Si.pz-vbc.UPF` (3s 3p, `PP_CHI`, eight projectors), both at `q = b3/4` on 1 x 1 x 4. The
supercell side is `h2-chain-4cell.in` (with the same swap), an ordinary noncollinear run, at the
spiral's starting density unfolded (`unfold_spiral_density`), at 6/24 Ry, the cutoff where the
dense grid quadruples exactly (`(15, 15, 9)` to `(15, 15, 36)`; at 32 Ry it is 9 to 40, scanned
from 16 to 100 Ry).

**`probe_guard.py`** (`probe_guard-h2.log` at 8 Ry, `probe_guard-si2.log` at 6 Ry; 36 s and 50 s
with compilation), against the dense `SpinorHamiltonian.matrix(ik)` on the live block:

| check | h2 | si2 | arm, and what it reads |
|---|---|---|---|
| interval holds the dense spectrum | [-0.756, 7.718] holds [-0.593, 7.557] | [-0.946, 6.036] holds [-0.812, 5.902] | |
| exact DOS moments, N = 40 | 5.1e-13 of `mu_0` 313 | 3.3e-13 of 212 | up mask on both halves: 3.92 and 1.82 |
| `k_batch = 1` against the whole axis | 3.6e-14 | 3.2e-14 | |
| stochastic DOS, R = 4, variate `"auto"` | runs; `mu_0` per sample 312.1 to 313.6 against 313 | runs; 211.9 to 214.8 against 212 | (the variate makes `mu_0` exact on average only, P170) |
| PDOS moments, z columns (`run_kpm_pdos`) | 8.7e-15 of 1.0 | 1.3e-14 of 1.0 | orbitals of `k + q/2` on both halves: 0.486 and 0.351 |
| cross moment `<phi_dn|T_n|phi_up>` by doubling | 3.7e-15, 3.2e-15 of 0.47 | 2.3e-15, 2.0e-15 of 0.28, 0.14 | |
| `pauli` spin trace, `s_x` / `s_y` (the laboratory value is 0, derived in section 2.6, not measured) | 3.84 / 0.377 | 3.17 / 1.20 | this is K5: wrong, no error |
| `pauli`, `s_z` against the dense | 2.9e-13 | 1.3e-13 | |
| `run_kpm_ldos` | `ValueError` broadcast `(8,161,3)` against `(4,1,3)` | the same, `(8,108,3)` | K6 |
| `run_kpm_unfolded` | `at_kpoints` refusal | the same | K7 |
| `run_kpm_conductivity` | `at_kcart` wants `2 nk` rows | the same | K9 |

**`probe_supercell.py`** (`probe_supercell-h2.log`, `probe_supercell-si2.log`; 62 s and 85 s),
one interval for both cells; the spiral's `4 sum_k w_k` against the supercell's one point:

| check | h2 | si2 | arms |
|---|---|---|---|
| exact DOS moments, N = 32 | 1.9e-11 of `mu_0` 848 | 1.9e-11 of 848 | |
| exact conductivity moments, N = 16, `z` and `x`; supercell 22 s / 31 s, spiral about 6 s / 11 s | `zz` 1.3e-10, `xx` 4.9e-11, `xz` 1.5e-12 of `|mu|` 4.0e3, 4.1e3 | 1.3e-10, 5.1e-11, 7.6e-13 of 3.8e3, 4.0e3 | both halves at `k`: `zz` 77.4 (h2), 75.7 (si2); `xx` 4.9e-11 (h2, blind) and 0.44 (si2). Halves exchanged: `zz` 310, 303; `xx` 4.9e-11 (h2), 1.75 (si2) |
| LDOS moments at `(0.1, 0.2, 0.3)`, rows `ik`, `nk + ik`, `k +- q/2` | 6.2e-16 of 0.503 | 5.7e-16 | both halves on the up rows: 1.15e-2 (h2), 3.3e-2 (si2) |
| the same with `k` on both halves (the phase alone) | 6.0e-16 | 6.8e-16 | a null, as section 2.4 says |

**`probe_regimes.py`** (`probe_regimes-*.log`):

| mode | measured |
|---|---|
| `zero`: `h2` at `spiral_q = 0` against the file without `spiral_q` (6 Ry) | still a spiral (`calc.spiral` True), live masks equal; stochastic DOS samples at one seed 0.0 without and 0.0 with the variate, PDOS moments 0.0: **bit-identical**. It cannot see a swap of the rows (at `q = 0` they are equal), so it is a regression check of the variate and the splice, not of the spiral |
| `augmented`: `o2-chain-spiral-us.in` at 15/120 Ry, and the PAW swap | with K1 lifted: the norm-conserving message of K2 (wrong reason); `max |qq_so[0,1]|` 0.0 and `|qq_so[0,0] - qq_so[1,1]|` 0.0 on both |
| `axis`: `h2`, 6 Ry, `degauss = 0.1` Gaussian | `E_F` -0.2865 Ry; moments per spatial orbital (turned frame) `(0.2072, 0.0299, 0)` and `(0.2072, -0.0299, 0)`; series of `f` without kernel: 1.6e-4 (N 64), 1.6e-8 (128), 3.5e-16 (256), 3.8e-15 (512); with Jackson: 2.0e-2, 9.6e-3, 3.0e-3, 8.3e-4, 2.1e-4 (N 64 to 1024) |
| `wedge`: the zigzag chain (`ZIGZAG`), 7 Ry, the cutoff where the wedge's box and `nosym`'s agree (`(24, 24, 18)`; at 5 and 6 Ry they are 16 against 15 along `z`, P189's trap) | wedge 16 k of 36, 4 operations; starting densities equal to 0.0. Exact DOS moments, N = 24, wedge with its weights against the whole grid: 7.9e-10 of `mu_0` 900.1 (8.7e-13 relative, the round-off of a sum over 36 x 800 terms); the arm, equal weights on the 16 wedge points: 14.6. `whole_grid_calculation` on the wedge raises the `at_kpoints` basis message (K8). Cost: 375 s for the whole grid's exact trace, so this identity is slow |

**`probe_extra.py`** and **`probe_fixed.py`** (`probe_extra-*.log`, `probe_fixed.log`), added after
the advisor's read of the first draft:

| mode | measured |
|---|---|
| `hubbard`: h2 at 8 Ry with `HUBBARD {ortho-atomic}`, `U H-1s 4.0`, the starting `ns` | the Hubbard term is in `H`; interval holds the dense spectrum; exact DOS moments against the dense `matrix(ik)` (which adds `hubbard.matrix`) 2.8e-13 of 313; PDOS moments 8.8e-15 of 1.0 (12 s with compilation) |
| `nii`: `nii-chain-spiral.in`, fully relativistic dojo at `soc_scale = 0`, 12 Ry, 8 k, `nkb` 68 | interval holds [-7.50, 11.89]; exact DOS moments 1.6e-12 of 963; PDOS moments on the 28 j-averaged spliced columns 1.1e-14 (86 s: slow) |
| `sign`: h2 at 8 Ry, exact DOS moments at `spiral_q(3) = -0.25` against `+0.25` | planar (`angle1 = 90`) 7.1e-14, **conical (`angle1 = 60`) 1.4e-13**, of 313: the k-summed spectrum does not see the handedness on either cell, so the wrong sign of `q` is not an arm of any trace check here (section 10) |
| `pdos_supercell`: h2 and si2 at 6/24 Ry, the paired doubling on both sides, one interval | z columns of every supercell atom against the spiral's 1.4e-14 (h2), 2.4e-14 (si2) of 1.0; the cross moment turned by `q . tau` on both sides 2.3e-14 of 0.43 (h2), 2.7e-14 of 0.28 (si2); the other sense of the turn 0.84 and 0.55 (15 s per cell) |
| `fixed`: `h-chain-spiral-fixed.in`, construction only | explicit list of 12 points, `grid` None, not reduced, `covers_a_whole_grid` True: `whole_grid_calculation` returns the calculation itself, so V9, V10 and V12 can rest on it |

Timings with compilation are in the logs. The fast tests of section 7 are sized from them.

---

## 4. Decisions

**D1. The DOS of a spiral needs no new code beyond the guard.** `kpm_moments`, the interval, the
guard on the moments and the control variate run on the doubled vector as they are (section 3).
K1 loses its spiral branch; K4's comment is corrected ("for a spiral, rows `ik` and `nk + ik`").

**D2. The PDOS along `z` is `run_kpm_pdos` as it is**, on the spliced orbitals. Its channels are
the up/down labels of `calculation_channels`, and each column's moments are the curves along the
rotation axis.

**D3. The PDOS of a spiral defaults to the local axis, as `get_pdos` does, and the axis comes
from the SCF's own states** (decided by the Fable review of 2026-11-27, section 13; this replaces
the undamped series of the first draft). `spin_axis=None` reads `default_spin_axis`: `"local"` on
a spiral, `"z"` on another noncollinear run without spin-orbit coupling, which keeps its validated
default. `run_kpm_pdos(spin_axis=..., axes=None, result=None)` takes `"z"`, `"local"` or an array
with the rules of `resolve_spin_axis` (on a spiral only `+z` and `-z`).

- **The axis.** `"local"` on a spiral takes each atom's axis from the Löwdin moment of the SCF's
  own states and occupations, exactly as `run_band_projections` does today
  (`workflows/pdos.py:1113-1146`: `atomic_projections(components="spin")` on
  `result.wavefunctions`, `resolve_spin_axis(..., "local")`, `turned_to_laboratory`). That block is
  factored out into one helper, `local_axes(calculation, result, projectors)`, and called by both,
  so the KPM axis and `get_pdos`' axis are one computation. `axes=` (per-atom unit vectors in the
  laboratory frame of the home cell, turned by `laboratory_to_turned`) is for a caller with no
  states. **A direct `run_kpm_pdos` on a spiral with `"local"` and neither `result` nor `axes` is
  refused by name**, naming the two ways out (pass `result=scf_result`, or pass `axes=`, or ask for
  `spin_axis="z"`). `Calculator.get_kpm_pdos` passes `result` by one line of delegation
  (`.claude/rules/calculator.md`: the facade forwards, it computes nothing).
- **The curves.** With the axis `a_a` of each atom known before the recursion, the two curves of a
  spatial orbital are the diagonal moments of two start vectors,
  `v_+- = alpha_+- e^{+i pi q . tau_a} phi_up + beta_+- e^{-i pi q . tau_a} phi_dn`, with
  `(alpha, beta)_+-` the spinor `chi_+-(a_a)` and `tau_a` the stored position, not folded
  (`<v|psi>` is then `conj(alpha) u' + conj(beta) d'` with P203's turned amplitudes
  `u' = e^{-i pi q . tau} u`, `d' = e^{+i pi q . tau} d`, so `|<v|psi>|^2 = (n +- a . s)/2`). That is
  two diagonal recursions per spatial orbital on today's kernel (`chebyshev_moments(kind="given")`,
  with doubling), the same count as the up and down columns of `"z"`, and the curves are
  non-negative by construction. No new kernel: the paired doubling of section 2.2 stays on the
  test side, as the independent reference of V6.
- An atom below `LOCAL_AXIS_FLOOR` keeps `z`, as in `get_pdos`, with the same warning.
  `KPMProjectedDOS` gains `spin_axis`, `spin_axes` (laboratory frame of the home cell, the user's
  choice for `ProjectedDOS`), `kept_z`, and for a non-`z` axis the layout of `ProjectedDOS`:
  `pdos` `(2, nproj, nE)` with spatial labels (`s_z = None`), `nspin = 2`.

**The undamped series of the occupation function is a recorded follow-up**, not this phase: it
gives `M_a` from the moments alone to 3.5e-16 at N = 256 on the h2 chain (section 3). Its count
rule must use the **envelope** of the coefficients, not the last one: at `x_F = 0` the even
coefficients of a symmetric `f` vanish, so "the first `N` with `|c_N| < 1e-12 |c_0|`" stops too
early. The reviewer measured N(1e-12) = 314, 1179 and 11121 at `half / degauss` = 33.5, 130 and
1300 (Gaussian `f`; Fermi-Dirac 275, 1021, 9254), and the curves at a 0.01 Ry broadening at 25 Ry
need `moment_count` = 4810, not the 2.7e3 the first draft wrote.

**D4. The LDOS on a spiral** builds the up vector on rows `[:nk]` with `k + q/2` and the down vector
on rows `[nk:]` with `k - q/2` (`point_vectors`, one branch on `hamiltonian.spiral`). Its sum over
the two is the charge LDOS; no spin LDOS is offered (as for any spinor today).

**D5. The wedge.** The DOS runs on the spin space group's wedge with its weights: the operations
are unitary (no `t_rev`, P155), so `Tr delta(E - H_k)` is the same at `k` and `S k`. Every
per-orbital, per-point and velocity trace on a reduced spiral k-set is refused at
`whole_grid_calculation` with "a spin spiral's projected, local and velocity traces need the whole
grid, and a spiral's calculation is not moved to another k-set; run it with `nosym`". Building a
fresh `Calculation` on the whole grid instead (as `run_pdos(grid=)` does for a spiral) is question
2 of section 11.

**D6. `spin_resolved=True` on a spiral is refused** at the door of `run_kpm_dos`, before any
recursion, with the sentence of section 2.6. `spin_resolved_dos` and `spin_moments` get the same
check (they are public).

**D7. The unfolding of a spiral is refused** at the door of `run_kpm_unfolded`, before
`at_kpoints`, with the sentence of section 2.6.

**D8. An augmented spiral is refused for every trace** by K3': in `require_a_kpm_regime`, after the
`gamma_only` test and before the overlap test, `if calculation.spiral and any(h.has_overlap ...)`:
"the KPM traces of an ultrasoft or PAW spin spiral are not implemented: its overlap is block
diagonal, S(k + q/2) on the up component and S(k - q/2) on the down one, and S^(-1/2) on two
spheres is not built". `kpm_setup`'s pre-check at `:425` keeps calling the guard for a spiral, so
the message is the spiral's and not the norm-conserving one. This is the order P171's addendum
asked for, kept.

**D9. The conductivity** sets the doubled list in `velocity_tangents`: `kcart = spiral_kcart(...)`
when `calculation.spiral` and no `_kcart` is recorded, the same rule as `VelocityOperator`
(`velocity.py:306-322`), and asserts `2 nk` rows. The tangent is broadcast over every row, so both
spheres move by the same `dk`. The variate (`variate_corrections` of the conductivity) reads the
same `moving` and `tangents`, so it needs nothing else; it is measured (stage 4).

**D11. What K1 also hid.** DFT+U (norm-conserving) and a fully relativistic dataset at
`soc_scale = 0` run with the lift: V16 and V17 measure them. `lelfield` and a meta-GGA on a spiral
were not probed, so K1 keeps a refusal of each on a spiral by name, with a sibling test, until a
V1-form probe lifts it (section 2.6).

**D10. Memory.** A state is `2 npwx` per k, as for any spinor: the recursion holds three
`(R, 2 npwx)` blocks per k-point in flight, unchanged. What a spiral adds is in the tables: the
projectors and the kinetic energies have `2 nk` rows (already held by the SCF), the orbital build
holds `2 nk x 2 npwx x natw` complex before the splice and `nk x 2 npwx x natw` after it (twice
the spliced set, P203), and the paired moments add `(nk, nproj, N)` complex, one more array of the
size of the moments. The conductivity's tangents are `2 nk npwx nkb` per direction, twice a plain
spinor's at the same `nk`. The module docstrings of `kpm/traces.py` and `kpm/conductivity.py`
state these.

---

## 5. Stages

Each stage ends with its fast tests green and one commit. If a stage's acceptance cannot be met,
stop at the last green stage, keep the refusal of the rest with the measured miss in its text, and
record it.

### Stage 1. The DOS, and the refusals that must exist before the guard goes

- `kpm/dos.py`: `require_a_kpm_regime(calculation, hamiltonians, trace)` and `kpm_setup(...,
  trace)` take the name of the trace **with no default**, so a caller that forgets it fails closed
  (a `TypeError`); `_common` (`kpm/traces.py:160`) passes its caller's name, and every `run_kpm_*`
  its own, and **the spiral refusal becomes per trace**: `"dos"` runs from this stage; `"pdos"`,
  `"ldos"` and `"conductivity"` keep a refusal by name, each removed in its own stage, so that
  every intermediate commit refuses what it has not yet measured (at this stage the LDOS would
  otherwise crash on the broadcast error, the conductivity give the `at_kcart` message, and the
  PDOS run along `z` against D3's default). It gains D8 (augmented spiral), D11 (`lelfield`,
  meta-GGA), and a `spiral_wedge` refusal for the callers that need the whole grid (D5). `run_kpm_dos`: D6 at the door, before `_on_the_whole_grid`.
  `spin_resolved_dos` and `kpm/moments.py:spin_moments`: the same check, on the Hamiltonian's
  `spiral` flag. `run_kpm_unfolded` (`kpm/traces.py`): D7 before `at_kpoints`.
- `kpm/moments.py:live_mask`: the comment (K4).
- Module docstring of `kpm/dos.py`: the regimes paragraph.
- Acceptance: F1, F2, F3, F4, F5, F11, F15 (section 7). F4 asserts, at every stage, that each
  trace not yet lifted refuses by its phrase.

### Stage 2. The PDOS, along `z` and along the local axis

- `workflows/pdos.py`: `local_axes(calculation, result, projectors)`, the block of
  `run_band_projections` (`:1113-1146`) factored out, and `run_band_projections` calling it (its
  tests must not move, bit for bit).
- `kpm/traces.py:run_kpm_pdos(spin_axis=None, axes=None, result=None)`: D3. For an axis other
  than `z`, the start block is the two vectors `v_+-` per spatial orbital (host-side, from the
  spliced orbitals, the phases `e^{-+ i pi q . tau_a}` in `cell.precision.complex`, the stored
  positions); the moments go through `_given_moments` as now. The refusal of a spiral with
  `"local"` and neither `result` nor `axes`.
- `KPMProjectedDOS`: the fields of D3, and `select` on spatial labels.
- `whole_grid_calculation` callers: D5's refusal on a reduced spiral k-set.
- `calculator.py:get_kpm_pdos`: passes `result` (one line).
- `require_a_kpm_regime`: the `"pdos"` refusal of a spiral goes.
- Acceptance: F6, F7, F9, F12; V8 and V18 are slow.

### Stage 3. The LDOS

- `kpm/traces.py:point_vectors`: D4. `run_kpm_ldos`: D5's refusal on a wedge.
  `require_a_kpm_regime`: the `"ldos"` refusal of a spiral goes.
- Acceptance: F10.

### Stage 4. The conductivity

- `kpm/conductivity.py:velocity_tangents`: D9. `run_kpm_conductivity`: D5's refusal.
  `require_a_kpm_regime`: the `"conductivity"` refusal of a spiral goes.
- Acceptance: F13, F14, and the harness form of V9 on the supercell (slow, S3).

### Stage 5. Record (section 8), guide (section 9), notebook.

---

## 6. Validation

**Rule D4 and the window.** Curves of the KPM PDOS against `get_pdos` are compared on a window
below the lowest top band of the diagonalisation, `min_k e(nbnd, k)`, minus six widths of the
kernel there, since the KPM trace holds every state up to the cutoff and `get_pdos` holds `nbnd`.
**One density**: every pair is at one density, never two SCFs.

| # | identity | cell | how | control arm, and what it must read | expected |
|---|---|---|---|---|---|
| V1 | exact DOS moments against `sum_i T_n(e_i')` of the dense `matrix(ik)` (which shares `_rows`, `mask`, `live_mask` with the route) | `c2` at 6 Ry, and h2, si2; starting density | `kpm_moments(trace="exact")` | the live mask of the up sphere on both halves: 3.92 of 313 (h2), 1.82 of 212 (si2), measured; the exchanged spheres (sign of `q`): 0.44 of 212 on `c2`, 6.9e-13 on the planar h2 (a null there), the reviewer's | measured 5.1e-13, 3.3e-13 |
| V2 | the spiral is its supercell, exact DOS moments, `4 sum_k w_k Tr = Tr_K` | h2, si2 at 6/24 Ry against `h2-chain-4cell.in` (swap) at the unfolded density | one interval | as V1's arm on the spiral side, and the sign of `q` on `c2` (a null on the one-`angle2` h2 and si2 cells, section 10) | measured 1.9e-11 of 848 |
| V3 | `q = 0` is the plain noncollinear run, stochastic DOS at one seed, with and without the variate, and the PDOS moments | h2 at 6 Ry | same seed | none can exist (at `q = 0` the rows coincide): recorded as a regression check, not counted | measured 0.0 (bit-identical) |
| V4 | the variate is unbiased on a spiral: 8 seeds at R = 4, N = 40, the mean of each moment within 4.5 standard errors of the exact trace | si2 at 6 Ry | P171's test on the spiral | each seed with its own interval, as `PLAN.md` P171 (`:28394`) and P169 (`:28192`) do; the rms error of the DOS against the exact trace at the same seed, with the variate on the spliced orbitals and, as the arm, on the unspliced ones (still unbiased, so the arm reads as a larger error, not a bias; the factor is the executor's to measure and state) | expected within 2 standard errors, and the spliced error below the unspliced |
| V5 | the wedge DOS is the whole grid's, exact trace | the zigzag chain at 7 Ry | wedge and `nosym` at one density and one box | equal weights on the wedge points: 14.6, measured | measured 7.9e-10 of 900.1 (375 s: slow) |
| V6 | the two curves of each spatial orbital along a given axis: the KPM moments of `v_+-` against the reference built by P203's own route on the dense eigenvectors, `atomic_projections(components="spin")` and `resolve_spin_axis` with the same axes, then `sum_n W_+- T_n(e_n')` (this fixes the sense of the turn to P203's) | the conical two-species cell `c2` (section 13), si2 | `run_kpm_pdos(spin_axis=axes)` | the other sense of the turn, expected 0.80 of 0.40, and an extra `q . tau` turn, expected 0.34 (the reviewer's lab-frame numbers on the supercell); the unspliced orbitals 0.35 to 0.49 (measured on the diagonal) | round-off, expected 1e-14 |
| V7 | the route's `v_+-` moments equal `(n +- a . s)/2` from the paired doubling (the four moments `n`, `s`, test side), for a random unit `a` per atom | `c2` | two independent recursions | `a` and `-a` exchanged must miss by `|a . s|`, expected 0.28 (the reviewer's `max |mu_up - mu_dn|` on `c2`; the executor states the measured factor) | round-off, expected 1e-14 |
| V8 | the KPM local axes are `get_pdos`' to the bit (one helper, `local_axes`), and `run_band_projections` did not move | `h-chain-spiral.in` at its SCF (slow) | `get_kpm_pdos().spin_axes` against `get_pdos().spin_axes` | the axis from the moments' series (the follow-up) would read 3.5e-16 against the dense spectrum and the Jackson-kernel series 2.1e-4 at N = 1024: recorded, not tested | bit-identical |
| V9 | the KPM PDOS of the spiral against `get_pdos` of the spiral: curves in the window, along `z` and along `local`, the axes passed from one to the other first, then each its own | `h-chain-spiral-fixed.in` (gapped, one atom at the origin, so the phase is idle there) and h2 (two atoms off the origin, at the starting density, metal) | `get_pdos` broadened with the KPM kernel: the curve `sum_{k,n} w W_{a,kn} delta_KPM(E - e_kn)` built from the same `(centre, half, N, kernel)`, not a Gaussian | the orbitals unspliced on the KPM side (0.35 to 0.49 in moments, above) | the eigensolver's floor in the window, expected 1e-8 relative |
| V10 | the charge of each orbital below the gap against the Löwdin charges of `get_pdos`, at two broadenings | `h-chain-spiral-fixed.in` at its SCF | `charges_at(mid-gap)` | the orbitals unspliced on the KPM side: the charges of the two atoms' columns move by the 0.35 to 0.49 the moments move by; factor measured and stated | the kernel's tail across the 0.156 Ry gap, expected below P168's 3.7e-4 at 0.005 Ry and falling with the broadening |
| V11 | the LDOS moments against `sum_n (|psi_up(r0)|^2 + |psi_dn(r0)|^2) T_n(e_n')` with `psi(r0)` from `kplusg`, not from `fft_index` | h2, si2 | at one point | both halves on the up rows: 1.15e-2 (h2), 3.3e-2 (si2) of 0.50, measured. The `q/2` phase: a null, not counted | measured 6.2e-16, 5.7e-16 |
| V12 | the LDOS integrated to mid-gap is the SCF density at three grid points | `h-chain-spiral-fixed.in` | P168's check | the point vector with both halves on the up rows (1.2e-2 to 3.3e-2 of 0.50 in moments, section 3); factor in the density measured and stated | expected P168's scale, 3e-4 at 0.005 Ry |
| V13 | the conductivity moments of the spiral are the supercell's, exact trace, `zz`, `xx`, `xz`, at `k_batch = 1` (memory, section 13) | si2 against its 4-cell, 6/24 Ry, and the `c2` form for the sign of `q` | one interval | both halves at `k`: 75.7 (`zz`), 0.44 (`xx`); halves exchanged: 303, 1.75, measured; on h2 `xx` is blind to both. The exchange is not the sign of `q` (which the spectrum does not see): it moves each component to the other's sphere at fixed potential | measured 1.3e-10 of 3.8e3 |
| V14 | `get_kpm_conductivity` of the spiral at `q = 0` is the plain run's, same seed | si2 at 6 Ry | | as V3 | expected bit-identical |
| V16 | a spiral with DFT+U: exact DOS and PDOS moments against the dense matrix with `hubbard.matrix` | h2 with `U H-1s 4.0`, starting `ns`, 6 Ry | as V1, V6 | the Hubbard term dropped on the reference side (`matrix(ik) - hubbard.matrix(ik)`) must miss; the factor is measured before the bound is set and is stated beside it | measured 2.8e-13 of 313 and 8.8e-15 |
| V17 | a fully relativistic dataset at `soc_scale = 0`: the same | `nii-chain-spiral.in` at 12 Ry | as V1, V6 | on the reference side, the orbitals of the `|l j m_j>` set (`spinor_basis="jmj"`, spliced by hand) in place of the averaged ones must miss; factor measured and stated | measured 1.6e-12 of 963 and 1.1e-14 (86 s: slow) |
| V19 (slow) | the stochastic conductivity with the variate on a spiral: the error of `sigma_zz` against the exact trace at the same interval, at R = 1 and 4, with and without the variate | si2 at 6 Ry | a harness row first | without the variate, the error must be larger by the factor P169 measured on Si2 (28 to 38 per cent off at one vector against about one); the factor here is measured and stated | expected about one per cent with the variate at R = 4 |
| V18 (slow) | the spiral's PDOS moments are the supercell's: the z columns of every supercell atom equal the spiral's, the cross moment turned by `q . tau` on both sides equal | h2, si2 at 6/24 Ry against the 4-cell at the unfolded density | the paired doubling on both sides, one interval | the other sense of the turn: 0.84 of 0.43 (h2), 0.55 of 0.28 (si2), measured | measured 1.4e-14, 2.3e-14 (h2); 2.4e-14, 2.7e-14 (si2) |
| V15 | each refusal fires, and fires first: spin-resolved, unfolding, augmented (before `atomic_orbitals` and before `symmetrized`), a wedge for PDOS, LDOS and conductivity | h2, si2, the oxygen chain, the zigzag chain | `pytest.raises` with the phrase, and a patched `kpm_moments` that fails, so a refused call costs no recursion | | |

The wrong rules of V6 and V13 are switched by a private argument (`_wrong_rule`, as
`atomic_projections` has) or by `monkeypatch` in the test, and each is a fast assertion that it
misses, beside the one that it agrees.

---

## 7. Tests

**Fast, `tests/unit/test_kpm_spiral.py`** (new, `pytestmark = pytest.mark.unit`,
`jax.clear_caches()` in an autouse fixture, calculations behind `lru_cache(maxsize=2)`, **the tests
ordered by cell** so that the six cells (`c2`, `h2`, `si2`, `h-chain-spiral-fixed`, the zigzag
chain, the oxygen chain) are each built once). Each is timed and moved to the slow file if it
exceeds about 5 s (`test-runs`). By the probe logs (with compilation), F1 with its arm, F3, F11,
the V14 half of F13, F14, F15, F16 and F4 at the oxygen chain's 15/120 Ry are over 5 s as first
written. The remedies, applied to every test: the arm built on the **reference** side (the dense
matrix or the hand-built reference mutated, never a second compile of the route), 6 Ry, N = 16,
and the refusal cells at the lowest cutoff that builds (a refusal needs no converged basis).

- F1 `test_the_exact_dos_of_a_spiral_is_its_dense_spectrum[c2]`: V1. Arms on the reference side:
  the up sphere's mask on both halves, and the exchanged spheres (the sign of `q`, 0.44 of 212 on
  `c2`). Note that the dense `matrix(ik)` shares `_rows`, `mask` and `live_mask` with the route, so
  V1 checks the recursion and the doubled vector, not the rows; the rows are held by V2 and by the
  reviewer's hand-built `H(k)` (`review/run_a.py`, own G enumeration at `k +- q/2`, own kinetic
  term, own `V_ab(G - G')`; 6.2e-13 of 212).
- F2 `test_the_k_chunk_does_not_show[c2]`: `k_batch = 1` against `None`, exact moments.
- F3 `test_a_zero_spiral_is_the_plain_noncollinear_run`: V3 at 6 Ry and N = 16, one seed,
  bit-identical. Weak by construction (at `q = 0` the rows coincide), kept as a regression check.
- F4 `test_what_a_spiral_kpm_trace_still_refuses`: V15, each phrase, the order (augmented before
  `atomic_orbitals`, a refused call before any recursion), and the fail-closed signature (a call of
  `require_a_kpm_regime` or `kpm_setup` without a trace name is a `TypeError`).
- F5 `test_the_augmented_spiral_is_told_about_two_spheres`: the retargeted
  `test_kpm_augmented.py` parameter (it stays in that file), at the lowest cutoff that builds.
- F6 `test_the_axis_curves_are_p203_s_on_the_dense_states[c2]`: V6 with its arms.
- F7 `test_an_axis_start_is_the_moment_of_its_components[c2]`: V7.
- F9 `test_the_z_columns_of_the_spiral_pdos_did_not_move`: the `"z"` path gives today's
  `run_kpm_pdos` moments to the bit (D2).
- F10 `test_the_ldos_point_vector_sits_on_each_sphere[c2]`: V11 with its arm.
- F12 `test_a_spiral_wedge_refuses_the_projected_trace`: construction only, the zigzag chain. The
  wedge DOS (V5) has no fast test that can fail: it is a scalar trace on the wedge's weights, with
  no new code in this phase (the route is today's `kpm_moments`), and its one identity takes 375 s.
  That is acceptable because nothing in the lift touches it; it is the slow S2.
- F13 `test_the_spiral_velocity_takes_the_doubled_list`: construction only, the tangents' `kcart`
  has `2 nk` rows and equals `spiral_kcart`. V14 moves to the slow file.
- F14 `test_the_kinetic_velocity_of_a_spiral_sees_q[c2]`: a fast identity that sees `q` on a cell
  without projectors: the `zz` two-index exact moments against the reference built on the dense
  eigenpairs with `v_z = 2 (k +- q/2 + G)_z` on each sphere (written by hand from `kplusg`), and the
  `(k, k)` and exchanged arms must miss (expected 77 and 310 of 4e3, the h2 numbers of section 3).
  `zz`, not `xx`: across the chain the kinetic velocity does not carry `q` (blind, section 3). The
  `VelocityOperator` pair sum on si2 (projector derivatives) goes slow.
- F15 `test_a_spiral_with_dftu[h2]`: V16 at 6 Ry and N = 16, the arm on the reference side.
- F17 `test_the_kpoints_route_of_a_spiral` (section 13, item 5): construction and one exact trace
  at 6 Ry, N = 16, or the refusal.

Moved to slow (each with its harness number): F8 (V8, needs an SCF), F11 (V4), F16 (V18), V14.

**Retargeted** (section 1.2): `test_spiral_projections.py::test_what_a_spiral_projection_still_refuses`
and `test_kpm_augmented.py::test_a_spin_spiral_is_refused_as_a_spiral`.

**Slow, written and marked, never run by the executor; listed for the user:**
`tests/regression/test_kpm_spiral.py` (new, `[regression, slow]`): S1 V2 on h2 and si2; S2 V5 on
the zigzag chain; S3 V13 on si2; S4 V8 against Davidson states; S5 V9 on both cells; S6 V10 and V12
on `h-chain-spiral-fixed.in` at its SCF; S7 the Calculator end to end, `get_kpm_pdos()` on
`h-chain-spiral.in` (magnetic at every `q`, `test_spiral_symmetry.py`'s note) at its SCF against
`get_pdos()`; S8 V8 (the axes, bit for bit); S9 V18 on h2 and si2; S10 V14 and the
`VelocityOperator` pair sum on si2; S11 V19; S12 V4; S13 V17 on the NiI chain. Each slow number is first measured by a harness under `kpm-spiral-harness/`, on
D22 if it does not fit 4 GB here, and the bound is that number with its margin stated.

---

## 8. Record entries

- **`PLAN.md`**, a P entry after the last one, in the form of P193 or P198: header (date, branch,
  files, tests), why, what was missing (the four places of the central claim), the tables of
  section 3 and V1 to V15 measured with a control column, "Still refused, by name" (section 2.6),
  the tests, the timing (KPM against `get_dos`/`get_pdos` by diagonalisation on the same spiral,
  single core, `reference-timing`; no reference code has a KPM), the deliverables not done. And a
  dated line under P168, P169 and P171 ("the spiral refusal they inherit is lifted in P<n>").
- **`.claude/rules/scope.md`**, the spiral bullet (line 88): "the KPM traces of a spiral (scheduled
  after P203)" becomes what runs (DOS with or without symmetry, PDOS along `z` and the local axis,
  LDOS and conductivity under `nosym`, norm-conserving) and what is refused (spin-resolved DOS,
  unfolding, ultrasoft and PAW, the per-orbital traces on a wedge).
- **`OPEN.md`** Part XXXVI item 1: `[closed <date> in P<n>: ...]` and a fix log after it; the
  follow-ups (the turned-frame spin DOS, the augmented spiral after item 2) as new items with their
  missing terms.
- **`notes/INCOMPATIBILITIES.md`**: a dated line under the P203 entry (line 816) and in "Closed
  since the notes were written".
- **`README.md`**: lines 201-230 (the KPM bullets) one clause each on a spiral; the feature table
  rows 822-823 unchanged in ticks (no reference code).
- **Notebook**: extend `notebooks/60_kpm_density_of_states.ipynb` or `12_spin_spirals.ipynb`
  (P203 extended 12) with one cell, the KPM PDOS of `h-chain-spiral.in` along the local moment
  beside `get_pdos`, one figure, under ten minutes.
- **This file**: the measured numbers in place of "expected", and a fix log at the end.

## 9. Guide text for the coordinator to apply

Not applied by the executor while the guide agents run; applied after the stages are merged.

- `docs/guide/spirals.md:640`, the row "The projected density of states by KPM,
  `get_kpm_pdos()` | Error, scheduled | ...", becomes:
  > | The density of states and the projected density of states by KPM, `get_kpm_dos()`, `get_kpm_pdos()` | Works, norm-conserving | The Chebyshev recursion runs on the two spheres of a spiral. The projected curves are along the moment of each atom by default, as for `get_pdos()`. An ultrasoft or PAW spiral gives an error. |
  > | The local DOS and the conductivity by KPM | Works, norm-conserving, with `nosym` | The point vector and the velocity are taken on each spinor component's own sphere. |
  > | The spin-resolved KPM DOS, and the KPM unfolding | Error | The spin of a spiral is defined in the frame that turns with $\mathbf q$, and the two spheres are not aligned for it yet. The unfolding has no convention for the momentum of each component. |
- `docs/guide/dos.md:762`, the row "A KPM trace on a spin spiral | Error, scheduled | ...": the
  same split, with the numbers in the folded "What we checked" note: the supercell to [1.9e-11]
  of 848 states, the conductivity to [1.3e-10] of 3.8e3, the dense spectrum to [5e-13].
- `docs/guide/optics.md:724` concerns the band-sum conductivity (`response/conductivity.py`), which
  stays refused for a spiral; add one sentence there that `get_kpm_conductivity` runs on a
  norm-conserving spiral under `nosym`.

## 10. Rules for the executor

- Start from branch `kpm-spiral` or master once this file is merged. Read `CLAUDE.md`,
  `.claude/rules/scope.md`, `.claude/skills/trap-check/traps.md`; the `lift-a-refusal` skill is the
  procedure, its steps 1 and 2 are this file.
- **Every new test fails with its change reverted** (a worktree of `b6366810`), and the wiring is
  mutated and each mutant dies in a fast test: the live mask of one sphere (V1), the orbitals
  unspliced (V6), the turn phase dropped and flipped (V6), `a` and `-a` swapped (V7), the kernel on
  the axis series (V8), the point vector on the up rows (V10), the velocity list `(k, k)` and
  exchanged (F14), each refusal removed (F4).
- The traps that bind: "a check whose null result cannot be told from a pass" (the `q/2` phase of
  the LDOS, `xx` of the conductivity on a cell without projectors, `q = 0`); "a confirming number
  counts only if the alternative would have read differently" (the sign of `q`: **the first draft's
  "invisible to any trace" was wrong as a general statement**. It is a property of cells with
  `m'_y = 0` everywhere: `conj H(k; q, B_x, B_y) = H(-k; -q, B_x, -B_y)`, so with `B'_y = 0` the
  k-summed spectrum at `-q` is the one at `+q`. The h2 chain at one `angle2` is such a cell, planar
  (7.1e-14) and conical (1.4e-13). On a two-species cell with `angle2(2) = 50`
  (`max |B'_y|` 0.123) the exchanged spheres, which are `-q` at the same `m'`, miss the DOS moments
  by 0.44 of 212, against 6.9e-13 on the planar cell (`review/run_a.log`; `c2` adds the cone on
  atom 1, section 13 item 3). So V1, V2 and V13 run on `c2` and carry a sign-of-`q` arm); "neighbouring k-points do not share a G-sphere" (the
  spin DOS, refused for that reason); rule D4 (the window of section 6); "a wedge sum completes
  only for a quantity linear in a covariant per-k object" (only the scalar DOS on a wedge); the
  FFT box of a wedge (P189: compare at a cutoff where both boxes agree, 7 Ry on the zigzag chain);
  `np.asarray` on a differentiated path (the recursion is not differentiated today, but it is
  `jax` code and stays so), no dtype literal, `map_k` for the k walk, a closure called outside
  `jit` compiles at each call (`paired_moments` is a module-level `jit` like
  `chebyshev_moments`).
- One Python at a time here through `py1.sh`, 4 GB, `PYTHONPATH=<worktree>`, print
  `defuqumat.__file__` once. Slow tests are written and marked, never run. No push, no merge.
- Physics code and test bounds written by Opus are read a second time by Fable before the record.

## 11. The questions, as the Fable review decided them (2026-11-27)

1. **The conductivity is in**, as the last stage, with the fast kinetic-velocity identity (F14) and
   a stochastic harness row (V19); the supercell identity V13 and the `VelocityOperator` pair sum
   on si2 are slow.
2. **A spiral on a symmetry-reduced k-set**: the PDOS, LDOS and conductivity are refused ("run it
   with `nosym`"); the DOS runs on the wedge.
3. **The spin-resolved DOS of a spiral is refused whole**, the missing term the Miller-index
   alignment of the two spheres for the turned-frame `sigma'_+`. The reviewer measured `pauli` on
   the spiral at 11.1 in `Tr[sigma_x T_n]` against 6.5e-14 for the supercell's laboratory trace,
   and `s_z` equal to 2.9e-12 (`review/run_b.log`).
4. **The local axis comes from the SCF states** (`result=`, through `local_axes` factored out of
   `run_band_projections`), with `axes=` for other callers and a refusal by name for a direct call
   with neither. The undamped series is a recorded follow-up with its envelope count rule (D3).
5. **The curves along an axis come from two diagonal recursions per spatial orbital on the start
   vectors `v_+-`**, on today's kernel, non-negative by construction. The paired doubling stays on
   the test side (V6, V7).
6. **An augmented spiral stays refused** (D8). The spinor branch merges first.
7. **The cells**: `c2` (section 13) the main fast cell; si2 for the projector checks;
   `h-chain-spiral-fixed.in` for the gapped checks; `h-chain-spiral.in` end to end, slow; the
   oxygen chains only for the refusals, at low cutoff.

## 12. The overlap with branch `kpm-spinor-us` (OPEN Part XXXVI item 2)

The coordinator's note of 2026-11-27: the `kpm-spinor-us` planner reports, not yet independently
verified, that `get_kpm_pdos` is wrong on every ultrasoft or PAW run, collinear included:
`atomic_orbitals` returns `chi = S phi_L` (the `wfcU` convention, `hubbard/projectors.py:357`) and
`run_kpm_pdos` raises it with `S^(1/2)`, so the start is `S^(3/2) phi_L` and not `S^(-1/2) chi`
(1.27e-1 of the largest moment on P171's Si2 cells; each orbital's weight 1.80 and 1.85 where it is
2). Its stage 0 fixes it, and the proposed merge order is that branch first. This plan does not
depend on it: **every PDOS check here is on a norm-conserving cell**, where `S = 1` and the start is
`phi` itself, and an augmented spiral stays refused (D8). When item 2 lands, the augmented spiral
of section 2.6 rests on its stage 0 as well.

Functions both branches touch, so the second to merge rebases on the first:
`kpm/dos.py:require_a_kpm_regime` (this plan removes the spiral branch and adds D8; item 2 changes
the overlap branch), `kpm/dos.py:kpm_setup`'s pre-check at `:425`, `kpm/moments.py:live_mask`
through `SpinorHamiltonian._as_state` (the comment here; item 2 may read it for the spinor `S`),
`kpm/overlap.py:symmetrized` (the spinor refusal K3, which D8 keeps from being reached by a
spiral), and the PDOS start in `kpm/traces.py:run_kpm_pdos` (`raised_vectors`, item 2's stage 0;
this plan adds the paired moments and the axis around it). The tests `test_kpm_augmented.py` and
`test_spiral_projections.py` are edited by both.

---

## 13. The review of 2026-11-27, and what it changed

A Fable agent reviewed the plan at `1aba7ee8` with the code and the plan, and said to proceed
after the changes below. Its two scripts and logs are in `kpm-spiral-harness/review/` (`run_a.py`,
`run_b.py`, `.log`), copied from its scratchpad.

**What it reproduced, by machinery of its own.** `run_a.py` builds `H(k)` by hand (its own G
enumeration at `k +- q/2`, its own kinetic term, its own `V_ab(G - G')` gathered by Miller index;
it shares only `h.potential` with the route): the engine's exact DOS moments meet it to 6.2e-13 of
212 (planar h2) and 7.4e-13 (`c2`); both components at `k + q/2` misses by 3.28 and 2.78; the
exchanged spheres, which are `-q` at the same `m'`, miss by 6.9e-13 on the planar cell (a null)
and 0.44 on `c2`. `run_b.py` against a dense four-cell supercell in the laboratory frame: the DOS
2.3e-11 of 848; the paired doubling against the dense spiral 6.0e-15; the cross moment of the
supercell against `exp(-2 pi i q . R_j)` times the spiral's 1.3e-14 of 0.40, the other sense 0.80,
an extra `q . tau` turn 0.34; the z columns 1.4e-14; `max |mu_up - mu_dn|` 0.28 on the conical
atom; `pauli` 11.1 against the laboratory 6.5e-14 (`s_y` 3.4 against 6.4e-14, `s_z` 2.9e-12).
It also measured that the Löwdin moment and the sphere moment of the density differ in direction by
12 and 15 degrees on `c2`, so "the moment of the site" depends on which moment, and the KPM must
take `get_pdos`' (D3).

**The changes, each applied above.**

1. *The local axis* comes from the SCF's own states through `local_axes`, factored out of
   `run_band_projections` (D3, stage 2); `run_kpm_pdos(result=)`, `axes=`, and a refusal by name
   with neither. The undamped series is a follow-up, with its envelope count rule and the
   reviewer's counts (314, 1179, 11121 at `half / degauss` 33.5, 130, 1300; the curves at 0.01 Ry
   and 25 Ry need 4810 moments, which corrects the first draft's 2.7e3).
2. *The curves along an axis* come from the start vectors
   `v_+- = alpha e^{+i pi q . tau} phi_up + beta e^{-i pi q . tau} phi_dn`, two diagonal recursions
   per spatial orbital on today's kernel; the paired doubling stays on the test side (D3, V6, V7).
3. *The main fast cell is `c2`*: `h2-chain-spiral.in` with two species of the same dataset
   (`H1` on atom 1, `H2` on atom 2, `ntyp = 2`), `angle1(1) = 60.0` (conical) and
   `angle1(2) = 90.0`, `angle2(2) = 50.0`: the cell of `review/run_b.py`. The executor commits it as
   `tests/data/qe/h2-chain-spiral-cone.in` with a header saying it is chosen for cost and for
   `B'_y != 0`. **Two numbers above come from a sibling cell**: `review/run_a.py`'s two-species cell
   keeps `angle1 = 90` on both atoms and only `angle2(2) = 50`, and it is there that `max |B'_y|`
   reads 0.123 and the exchanged spheres miss by 0.44 of 212. On `c2` itself the reviewer measured
   the cross moments, `max |mu_up - mu_dn|` 0.28 and the 12 and 15 degree axis difference; the
   executor measures the sign-of-`q` arm on `c2` first (expected nonzero, since `B'_y != 0` there
   too) and states it beside V1. V1, V2 and V13
   gain the sign-of-`q` arm; section 10's sentence on the sign is corrected (a property of
   `m'_y = 0` cells, `conj H(k; q, B_x, B_y) = H(-k; -q, B_x, -B_y)`).
4. *V6's reference* is P203's own route (`atomic_projections(components="spin")` and
   `resolve_spin_axis`) on the dense eigenvectors, which fixes the sense of the turn to P203's;
   V18 (the supercell) is slow.
5. *The `kpoints=` route* of `run_kpm_dos` on a spiral (K16): one check or a refusal (F17).
6. *Fast tests over 5 s* by the logs are remedied or moved (section 7): arms on the reference
   side, 6 Ry, N = 16, refusal cells at low cutoff; stage 4 keeps only the construction half of F13
   fast and gains F14, a kinetic-velocity identity on `c2` that sees `q` in `zz`.
7. *Arms with factors*: V4 (each seed's own interval, the rms error against the exact trace, the
   unspliced orbitals as the arm), V7, V10, V12, V16, V17 and the new V19 (the stochastic
   conductivity with the variate) each name their arm, and the executor states each factor
   measured. The wedge DOS has no fast test that can fail, and section 7 says why that is
   acceptable. V1's dense matrix shares `_rows`, `mask` and `live_mask` with the route, which V1
   now says, and the rows are held by V2 and by the reviewer's hand-built `H`.
8. *Fail closed*: `require_a_kpm_regime(..., trace)` and `kpm_setup(..., trace)` take the trace
   name with no default; `_common` passes it (stage 1, F4).
9. *Memory.* The exact trace at `k_batch = None` holds `nk x ndim^2 x 3` complex numbers (the unit
   vectors, the recursion's two blocks), 1.1 GB on the zigzag chain's 36 points: the wedge
   harness and S2 run at `k_batch = 1`, as does the conductivity's exact trace (V13). The fast file
   orders its tests by cell, with `lru_cache(maxsize=2)`, so that six cells are not held at once.

**Merge order** (the coordinator, 2026-11-27): P204 first (the KPM PDOS start fix, branch
`kpm-pdos-start`), then `kpm-spinor-us`, then this branch rebased on both. The functions all three
touch are listed in section 12; `run_kpm_pdos`' start block is where P204 and stage 2 of this plan
meet, so stage 2 is written on P204's start (`S^(-1/2) chi`, the identity on the norm-conserving
cells used here).

---

## 14. Fix log: the execution, 2026-11-28 (`PLAN.md` P206)

Branch `kpm-spiral`, rebased on master `155070ef` (P203 to P205). One commit per stage, each with
the fast file green: stage 1 `7e2d85e6` (the DOS and the refusals), stage 2 `fa12043b` (the PDOS),
stage 3 `97935c1a` (the LDOS), stage 4 `35d6161d` (the conductivity). The numbers, through the lifted
route and with no guard bypassed, are `kpm-spiral-harness/stage_checks.py` and its four logs; the
table is in `PLAN.md` P206, and the plan's "expected" entries are superseded by it:

- V1 on `c2` 1.2e-13 of 212 (the one-sphere mask 1.96, the spheres exchanged 1.5e-2 at N = 16 and
  0.38 at N = 40, which is the sign-of-`q` arm section 13 item 3 asked to measure on `c2`: nonzero,
  as expected from `B'_y != 0`); on `si2` 1.1e-13.
- V3 0.0 for the DOS with and without the variate and for the PDOS along `z`; V16 6.4e-14 of 111
  (the Hubbard term dropped 1.04).
- V6 3.0e-15 (`c2`), 2.8e-15 (`si2`) against P203's route on every dense state; the arms are P203's
  own controls, `_wrong_rule="minus"` (5.6e-2, 0.24) and `"no-turn"` (7.7e-2, 7.6e-2), and the
  laboratory axes used unturned (0.17, 7.8e-2), in place of the reviewer's supercell numbers 0.80
  and 0.34 (a different normalisation and cell, not comparable).
- V7 1.3e-15 (`c2`) and 2.2e-15 (`si2`); its arm, `a` and `-a` exchanged, misses by 0.396 (`c2`), against the reviewer's 0.28 for
  `max |mu_up - mu_dn|` along `z`: the axes of the test are not `z`.
- V11 3.3e-16 and 4.4e-16 of 0.503 (the down plane waves from the up row 9.7e-3 and 3.6e-2).
- F14 1.8e-12 of 1.0e3 at N = 8 (both components at `k` 19.4, exchanged 77.4).
- F2 1.4e-14, F17 0.0, F9 8.3e-16 and 1.3e-15.

**What changed from the plan, and why.**

1. *D8's message* is the overlap module's `SPIRAL_OVERLAP_REFUSED` (P205) behind the prefix "the KPM
   traces of an ultrasoft or PAW spin spiral are not implemented", not a second wording. The
   pre-check before `symmetrized` is kept, now with the trace name.
2. *The wedge refusal (D5)* lives in `whole_grid_calculation`, the one function every per-orbital,
   per-point and velocity trace calls, from stage 1 rather than at each caller in stages 2 to 4.
3. *The argument checks of the PDOS come first.* A direct `run_kpm_pdos` on a spiral with the
   default `spin_axis` and neither `result` nor `axes` is refused before the regime checks, so an
   augmented or reduced spiral called that way is first told to pass `result=` or `axes=`.
4. *A new refusal*: an axis other than `z` in the KPM PDOS of a noncollinear run that is not a
   spiral (the advisor's point; P203 measured that case for `get_pdos` under `nosym` only, the KPM
   route not at all). Sibling assertion in `test_a_zero_spiral_is_the_plain_noncollinear_run`.
5. *Cells cheaper than the plan*: the h2 cells of the fast file at 4/16 Ry, the ultrasoft oxygen
   chain at 5/40 Ry, the zigzag chain at 4 Ry (construction only), F14 at N = 8. Every fast test is
   at or below 5.6 s.
6. *F1's reference mask is built by hand* from `calc.basis.planewaves.mask` rows `ik` and `nk + ik`,
   so the mutant of `live_mask` does not move the reference.
7. *F15 calls `kpm_moments`* with the dense interval rather than `run_kpm_dos` (cost); F3 runs the
   stochastic DOS with the variate only (its samples hold the plain trace plus the corrections; the
   harness measured both at 0.0).
8. *The mutant "the kernel on the axis series" has no code*: the review replaced the series by the
   SCF's states (D3). Its place is taken by m6, the laboratory axes passed unturned.
9. *`lelfield` and the meta-GGA refusals are tested with the condition set by hand* (a namespace
   for the calculation), since neither cell exists cheaply.
10. *V7 was folded into a helper* (`_paired_expected`) that the harness also calls.
11. *Not done*: the notebook; V9, V10, V12 and V19 as measured numbers (S5/S6 are written for the
    charges only); the timing pair. See `PLAN.md` P206, "Not done".

**Mutants** (`kpm-spiral-harness/mutants/`, the patches, one log each, `summary.log`): 20 mutants
of section 10's list and of each refusal. 18 die in a fast test of `test_kpm_spiral.py` (m2, P203's
splice, also in 9 tests of `test_spiral_projections.py`). m11, the check inside `spin_resolved_dos`,
survived because `spin_moments` refuses too; F4 now patches `spin_moments` to fail before the call,
and m11 dies there in the rerun (`summary-rerun.log`). m20, the per-trace allowlist removed, is equivalent once all four traces are
lifted, since the unfolding has its own door. The kill list of each is in `PLAN.md` P206.

**After the advisor's read** (`26da7b13`): `test_the_default_axes_are_the_states_local_axes`
holds the default path from a result (a stand-in built from the dense states of `c2`): the axes
equal `local_axes` of it bit for bit and the moments meet P203's route at them to 3.0e-15, the axes
along `z` 0.24 (`stage_checks-default.log`); its mutant m21 dies there. The comparison with
`get_pdos` after an SCF is **not measured** and is `OPEN.md` Part XXXVI item 5, as are the
supercell identities at the lifted commit (harness modes `scf` and `super`, written, not run: the
session's permission classifier refused the run).

**The Fable read of the diff, 2026-11-28** (its scripts and logs are `kpm-spiral-harness/review2/`;
the full list with numbers is the addendum of `PLAN.md` P206). A blocker: the spiral `lelfield`
refusal keyed on `h.berry`, which no fixed-density Hamiltonian carries, so every KPM trace of `c2`
with a field ran on `H` without `H_E`; the guard now reads `Calculation.berry_field.active`, for the
conductivity of every run too, with a test on real cells. The slow charges test moved to
`h-chain-spiral-offset.in` (`q . tau = 0.075`): 5.6e-6 at N = 4096 against the SCF states' weights,
rows exchanged 3.2e-3, bound 5e-5. A fast test of the axis curves on p orbitals with projectors
(`c2-si`: 2.8e-15, arms 5.5e-2 to 0.62; LDOS 2.2e-16, arm 3.5e-2). F4's dead loop replaced by
`kpm_setup(trace="unfolded")`. Four argument checks moved before the build. A k-set halved by time
reversal (0.31 of 212 off on `c2`) is refused on the KPM `kpoints=` route of a spiral. Recorded in
`OPEN.md` Part XXXVI items 6 to 8: the plain `lelfield` DOS, PDOS and LDOS; the constructor's
reduced k-set on a spiral; the unwrapped ultrasoft spiral below the facade. The variate checks are
weak (less than 5 per cent change of the noise here) and no fast test runs the projector velocity
at `q != 0`.

**The third read (Fable, of `85ff0fa2`; `review3/`).** The reduced-set refusal of the KPM
`kpoints=` route refused a symmetrised spiral's own wedge (the zigzag at 4 Ry, 16 of 36 points),
and the whole grid it advised is refused by the constructor, so `kpoints=` could not run on a
symmetrised spiral; with the guard off the own wedge gives the run's trace to 0.0 and meets the
whole grid to 1.8e-10. The refusal now applies under `nosym` only, after the `Calculation` is
built; a fast assertion runs the own wedge through `kpm_setup`. The slow charges test also asserts
the no-turn arm (1.7e-4, `> 1e-4`), since the rows exchanged would read the same at
`q . tau = 0`.

**The new tests on master `155070ef`** (`mutants/master-155070ef.log`, a throwaway worktree): 13 of
the 14 fast tests and both retargeted tests fail; F2 passes there, since it calls `kpm_moments` below
the guard.

**Fast files at the end** (`e80b808d`, one capped process each, `-m 'not slow'`,
`kpm-spiral-harness/fast/*.log`): `test_kpm_spiral.py` 14 passed (49 s); `test_kpm.py` 14 (51 s);
`test_kpm_traces.py` 12 passed, 1 deselected (90 s); `test_kpm_augmented.py` 27 passed, 4 deselected
(203 s); `test_kpm_spinor_augmented.py` 18 passed, 7 deselected (65 s); `test_kpm_overlap.py` 6
(28 s); `test_kpm_control.py` 8 (214 s); `test_kpm_conductivity.py` 19 (226 s);
`test_spiral_projections.py` 27 passed, 5 deselected (79 s); `test_sibling_refusals.py` 39 (8 s);
`test_check_guide.py` 2; `test_guide_facts_diff.py` 6. `tools/check_guide.py` passes and
`tools/guide_facts_diff.py` loses nothing on `dos.md`, `spirals.md` and `optics.md` against
`155070ef`. The slow file `tests/regression/test_kpm_spiral.py` collects 11 tests and was not run.
The fast gate `tools/test-fast.sh` was not run.
