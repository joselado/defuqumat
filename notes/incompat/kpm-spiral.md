# The KPM traces of a spin spiral: inventory and plan (2026-11-27, branch `kpm-spiral` from `b6366810`)

**Status: inventory and plan only, no code in `defuqumat/` or `tests/`.** This is `OPEN.md` Part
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
arms that miss by 1e-2 and 3e2), the PDOS along the local moment needs the cross moment
`<phi_dn|T_n|phi_up>`, which two Chebyshev families give for free by the doubling trick (3.7e-15),
and the spin-resolved trace, the unfolding, the augmented datasets and the symmetry-reduced
k-set of the per-orbital traces keep a refusal by name. So the lift is a phase of stages, each
small, and none needs a new operator. The spiral refusal becomes per trace, so that each
intermediate commit refuses by name what it has not yet measured.

Sections: 1 inventory, 2 the physics, 3 what the probes measured, 4 decisions, 5 stages,
6 validation, 7 tests, 8 record entries, 9 guide text, 10 rules for the executor, 11 questions
for the reviewer, 12 the overlap with branch `kpm-spinor-us`.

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

**D3. The PDOS of a spiral defaults to the local axis, as `get_pdos` does** (`spin_axis=None` reads
`default_spin_axis`: `"local"` on a spiral, `"z"` on another noncollinear run without spin-orbit
coupling, which keeps its validated default). `run_kpm_pdos(spin_axis=...)` takes `"z"`, `"local"`
or an array with the rules of `resolve_spin_axis` (on a spiral only `+z` and `-z`), and `axes=`
(per-atom unit vectors in the laboratory frame of the home cell, turned to the frame of
`q . tau` by `laboratory_to_turned`) for a caller who has them. The moments of each spatial orbital
are `(n, s_x, s_y, s_z)`:

- `n = mu_up + mu_dn`, `s_z = mu_up - mu_dn` from the diagonal recursions as now;
- the transverse pair of P203 is `2 conj(u) d` after the phases `e^{-+ i pi q . tau_a}` on the
  up and down amplitudes, and `sum_n conj(u_n) d_n T_n(e_n') = <phi_dn|T_n|phi_up> = c_n`, so
  `s_x + i s_y = 2 e^{2 pi i q . tau_a} c_n`, `tau_a` the stored position, not folded;
- `c_n` from the paired doubling of section 2.2, a new `paired_moments` beside `recursion` in
  `kpm/moments.py`, inside the same `lax.scan` (no second recursion, two inner products a step).

The local axis is the direction of `M_a = sum_n c_n[f] (s_x, s_y, s_z)_n` summed over the atom's
orbitals, `f` the run's `wgauss` at `fermi_energy` and `degauss`, evaluated as the **undamped**
Chebyshev series (no kernel; section 2.3). The count `N_axis` is the smallest `N` at which
`|c_N[f]|` is below 1e-12 of `|c_0[f]|`, computed on the host before the recursion, and the run
takes `max(N_broadening, N_axis)` moments (raising `N`, rather than refusing, is question 4 of
section 11). Measured: 256 at `half / degauss = 33.5`, so `N_axis` is about 7.6 `half / degauss`.
**What that costs**: at 25 Ry (`half` about 13 Ry) and `degauss = 0.01` it is about 1e4 moments,
against about 2.7e3 for a 0.01 Ry broadening at the band centre (`N ~ 1.18 pi half / delta`), so
the default axis of a cold-smeared metal can cost four times the curves. At `degauss = 0.1`
(the committed spiral inputs) it is about 1e3, below the curves' count. Fixed occupations use the
`erfc` of section 2.3. An atom below `LOCAL_AXIS_FLOOR` keeps `z`, as in `get_pdos`, with the same
warning. `KPMProjectedDOS` gains `spin_axis`, `spin_axes` (laboratory frame of the home cell, the
user's choice for `ProjectedDOS`), `kept_z`, and for a non-`z` axis the layout of `ProjectedDOS`:
`pdos` `(2, nproj, nE)` with spatial labels (`s_z = None`), `nspin = 2`.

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

- `kpm/dos.py`: `require_a_kpm_regime(calculation, hamiltonians, trace)` gains the name of the
  trace, and **the spiral refusal becomes per trace**: `"dos"` runs from this stage; `"pdos"`,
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

- `kpm/moments.py`: `paired_moments(hamiltonian, centre, half, starts, pairs, n_steps, k_batch)`,
  or a `pairs` argument of `chebyshev_moments(kind="given")`: inside the scan, for each pair
  `(i, j)` of rows of the start block, `<a_m^j|a_m^i>` and `<a_{m+1}^j|a_m^i>`, then the doubling
  of section 2.2. Complex, `(nk, npairs, N)`. `map_k`, no hand-rolled `vmap`, no dtype literal.
- `kpm/traces.py:run_kpm_pdos(spin_axis=None, axes=None)`: D3. The pairs are read off
  `spin_columns` (the order `split_spin_columns` checks). The phase `exp(2 pi i q . tau_a)` is
  built on the host from the stored positions, in `cell.precision.complex`. The axis from
  `M_a` (section 2.3), and `resolve_spin_axis`'s rules for the arrays; `turned_to_laboratory`
  for the reported `spin_axes`.
- `KPMProjectedDOS`: the fields of D3, and `select` on spatial labels.
- `whole_grid_calculation` callers: D5's refusal on a reduced spiral k-set.
- `calculator.py:get_kpm_pdos`: nothing (forwards by name; `spin_axis` is the function's own
  parameter, so `_call_options` passes it).
- `require_a_kpm_regime`: the `"pdos"` refusal of a spiral goes.
- Acceptance: F6, F7, F8, F9, F12, F16.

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
| V1 | exact DOS moments against `sum_i T_n(e_i')` of the dense `matrix(ik)` | h2 at 8 Ry, si2 at 6 Ry, starting density | `kpm_moments(trace="exact")` | the live mask of the up sphere on both halves: misses by 3.92 of 313 (h2), 1.82 of 212 (si2), measured | measured 5.1e-13, 3.3e-13 |
| V2 | the spiral is its supercell, exact DOS moments, `4 sum_k w_k Tr = Tr_K` | h2, si2 at 6/24 Ry against `h2-chain-4cell.in` (swap) at the unfolded density | one interval | as V1's arm on the spiral side. Not the sign of `q`: a null on these cells, planar and conical (section 3) | measured 1.9e-11 of 848 |
| V3 | `q = 0` is the plain noncollinear run, stochastic DOS at one seed, with and without the variate, and the PDOS moments | h2 at 6 Ry | same seed | none can exist (at `q = 0` the rows coincide): recorded as a regression check, not counted | measured 0.0 (bit-identical) |
| V4 | the variate is unbiased on a spiral: 8 seeds at R = 4, N = 40, the mean of each moment within 4.5 standard errors of the exact trace | si2 at 6 Ry | P171's test on the spiral | none: any orthonormal set leaves the variate unbiased, so there is no arm. Recorded instead: the rms error against the exact trace with and without the variate at R = 4 | expected within 2 standard errors, and the error with the variate below the error without |
| V5 | the wedge DOS is the whole grid's, exact trace | the zigzag chain at 7 Ry | wedge and `nosym` at one density and one box | equal weights on the wedge points: 14.6, measured | measured 7.9e-10 of 900.1 (375 s: slow) |
| V6 | PDOS moments, all four components, against the dense spectrum projected on the spliced orbitals: `n`, `s_z` from the columns, `s_x + i s_y` from the paired doubling with the turn phase | h2, si2 | `run_kpm_pdos(spin_axis="local")` internals | orbitals of `k + q/2` on both halves: 0.486 and 0.351 (measured on the diagonal); the turn phase with the other sign, and none, must miss in `s_x`, `s_y` on h2 (both atoms off the origin, `q . tau != 0`); to be measured | measured 8.7e-15 (diagonal), 3.7e-15 (cross) |
| V7 | `(n +- a . s)/2` from the four moments is the diagonal moment of the start vector `phi (x) chi_+-(a)`, for a random unit `a` per atom | h2 | two recursions | `a` and `-a` exchanged must miss by `|a . s|` | round-off, expected 1e-14 |
| V8 | the KPM local axis is `get_pdos`'s: `M_a` from the undamped series against `site_moments` on the states of the same Hamiltonian | h2 at 6 Ry, starting density, the states by `fixed_density_states(conv_thr=1e-10)` | `N` from D3 | the Jackson kernel on the series: 2.1e-4 at N = 1024, 3.0e-3 at 256 (measured on the dense) | measured 3.5e-16 on the dense spectrum at N = 256; against Davidson states, the eigensolver's floor, expected 1e-9 |
| V9 | the KPM PDOS of the spiral against `get_pdos` of the spiral: curves in the window, along `z` and along `local`, the axes passed from one to the other first, then each its own | `h-chain-spiral-fixed.in` (gapped, one atom at the origin, so the phase is idle there) and h2 (two atoms off the origin, at the starting density, metal) | `get_pdos` broadened with the KPM kernel: the curve `sum_{k,n} w W_{a,kn} delta_KPM(E - e_kn)` built from the same `(centre, half, N, kernel)`, not a Gaussian | the orbitals unspliced on the KPM side (0.35 to 0.49 in moments, above) | the eigensolver's floor in the window, expected 1e-8 relative |
| V10 | the charge of each orbital below the gap against the Löwdin charges of `get_pdos`, at two broadenings | `h-chain-spiral-fixed.in` at its SCF | `charges_at(mid-gap)` | | the kernel's tail across the 0.156 Ry gap, expected below P168's 3.7e-4 at 0.005 Ry and falling with the broadening |
| V11 | the LDOS moments against `sum_n (|psi_up(r0)|^2 + |psi_dn(r0)|^2) T_n(e_n')` with `psi(r0)` from `kplusg`, not from `fft_index` | h2, si2 | at one point | both halves on the up rows: 1.15e-2 (h2), 3.3e-2 (si2) of 0.50, measured. The `q/2` phase: a null, not counted | measured 6.2e-16, 5.7e-16 |
| V12 | the LDOS integrated to mid-gap is the SCF density at three grid points | `h-chain-spiral-fixed.in` | P168's check | | expected P168's scale, 3e-4 at 0.005 Ry |
| V13 | the conductivity moments of the spiral are the supercell's, exact trace, `zz`, `xx`, `xz` | si2 against its 4-cell, 6/24 Ry | one interval | both halves at `k`: 75.7 (`zz`), 0.44 (`xx`); halves exchanged: 303, 1.75, measured; on h2 `xx` is blind to both. The exchange is not the sign of `q` (which the spectrum does not see): it moves each component to the other's sphere at fixed potential | measured 1.3e-10 of 3.8e3 |
| V14 | `get_kpm_conductivity` of the spiral at `q = 0` is the plain run's, same seed | si2 at 6 Ry | | as V3 | expected bit-identical |
| V16 | a spiral with DFT+U: exact DOS and PDOS moments against the dense matrix with `hubbard.matrix` | h2 with `U H-1s 4.0`, starting `ns`, 8 Ry | as V1, V6 | the Hubbard term dropped from `H` (the dense side keeps it) must miss; to be measured | measured 2.8e-13 of 313 and 8.8e-15 |
| V17 | a fully relativistic dataset at `soc_scale = 0`: the same | `nii-chain-spiral.in` at 12 Ry | as V1, V6 | the `|l j m_j>` set in place of the averaged one must miss (or is refused, P203) | measured 1.6e-12 of 963 and 1.1e-14 (86 s: slow) |
| V18 | the spiral's PDOS moments are the supercell's: the z columns of every supercell atom equal the spiral's, the cross moment turned by `q . tau` on both sides equal | h2, si2 at 6/24 Ry against the 4-cell at the unfolded density | the paired doubling on both sides, one interval | the other sense of the turn: 0.84 of 0.43 (h2), 0.55 of 0.28 (si2), measured | measured 1.4e-14, 2.3e-14 (h2); 2.4e-14, 2.7e-14 (si2) |
| V15 | each refusal fires, and fires first: spin-resolved, unfolding, augmented (before `atomic_orbitals` and before `symmetrized`), a wedge for PDOS, LDOS and conductivity | h2, si2, the oxygen chain, the zigzag chain | `pytest.raises` with the phrase, and a patched `kpm_moments` that fails, so a refused call costs no recursion | | |

The wrong rules of V6 and V13 are switched by a private argument (`_wrong_rule`, as
`atomic_projections` has) or by `monkeypatch` in the test, and each is a fast assertion that it
misses, beside the one that it agrees.

---

## 7. Tests

**Fast, `tests/unit/test_kpm_spiral.py`** (new, `pytestmark = pytest.mark.unit`,
`jax.clear_caches()` in an autouse fixture, calculations behind `lru_cache(maxsize=2)`). Each is
timed and moved to the slow file if it exceeds about 5 s (`test-runs`). The probe timings with
compilation: V1 about 4 s per cell, a PDOS call 0.5 to 2.8 s, the LDOS under 1 s; V2 11 s (slow).

- F1 `test_the_exact_dos_of_a_spiral_is_its_dense_spectrum[h2]`: V1 with its arm.
- F2 `test_the_k_chunk_does_not_show[h2]`: `k_batch = 1` against `None`, exact moments.
- F3 `test_a_zero_spiral_is_the_plain_noncollinear_run`: V3 (DOS with and without the variate,
  PDOS moments), bit-identical.
- F4 `test_what_a_spiral_kpm_trace_still_refuses`: V15, each phrase, and the order (augmented
  before `atomic_orbitals`, a refused call before any recursion).
- F5 `test_the_augmented_spiral_is_told_about_two_spheres`: the retargeted
  `test_kpm_augmented.py` parameter (it stays in that file).
- F6 `test_the_four_pdos_moments_are_the_dense_projections[h2]`: V6 with its three arms.
- F7 `test_an_axis_is_the_moment_of_its_spinor_start`: V7.
- F8 `test_the_local_axis_from_moments`: V8 on the dense spectrum (the Davidson form goes slow).
- F9 `test_the_z_columns_of_the_spiral_pdos_did_not_move`: the `"z"` path gives today's
  `run_kpm_pdos` moments to the bit (D2).
- F10 `test_the_ldos_point_vector_sits_on_each_sphere[h2]`: V11 with its arm.
- F11 `test_the_variate_is_unbiased_on_a_spiral`: V4, if it fits 5 s at si2 6 Ry; slow otherwise.
- F12 `test_a_spiral_wedge_refuses_the_projected_trace`: construction only, the zigzag chain.
- F13 `test_the_spiral_velocity_takes_the_doubled_list`: the tangents' `kcart` has `2 nk` rows and
  equals `spiral_kcart`, construction only; and V14.
- F14 `test_the_spiral_conductivity_is_its_pair_sum`: on si2 at 4 to 6 Ry, the exact two-index
  moments against P169's pair-sum form on the dense eigenpairs, `sum_{ij} <i|v_a|j><j|v_b|i>
  T_n(e_i') T_m(e_j')`, with the velocity matrix elements from `VelocityOperator` (the band
  sum's operator, held against the NiI supercell), and the two mutants (`(k, k)`, exchanged) must
  miss. The supercell identity V13 is slow.
- F15 `test_a_spiral_with_dftu`: V16 (12 s with compilation in the probe; at 6 Ry it should fit,
  slow otherwise). V17 is slow (86 s).
- F16 `test_the_spiral_pdos_is_its_supercell_s[h2]`: V18 with its arm (15 s in the probe, with
  the paired doubling written in numpy; through the jitted `paired_moments` it is expected
  under 5 s at N = 16, slow otherwise).

**Retargeted** (section 1.2): `test_spiral_projections.py::test_what_a_spiral_projection_still_refuses`
and `test_kpm_augmented.py::test_a_spin_spiral_is_refused_as_a_spiral`.

**Slow, written and marked, never run by the executor; listed for the user:**
`tests/regression/test_kpm_spiral.py` (new, `[regression, slow]`): S1 V2 on h2 and si2; S2 V5 on
the zigzag chain; S3 V13 on si2; S4 V8 against Davidson states; S5 V9 on both cells; S6 V10 and V12
on `h-chain-spiral-fixed.in` at its SCF; S7 the Calculator end to end, `get_kpm_pdos()` on
`h-chain-spiral.in` (magnetic at every `q`, `test_spiral_symmetry.py`'s note) at its SCF against
`get_pdos()`. Each slow number is first measured by a harness under `kpm-spiral-harness/`, on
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
  counts only if the alternative would have read differently" (the sign of `q`: measured, the exact DOS
  moments at `-q` and `+q` agree to 7.1e-14 planar and 1.4e-13 conical on the h2 chain, so no
  k-summed spectrum tells the handedness on these cells and the wrong sign is not an arm of V1,
  V2 or V13; it is seen only where a phase carries it, the turn of the cross moment, V6 and V18); "neighbouring k-points do not share a G-sphere" (the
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

## 11. Questions for the reviewer, each with the recommended answer

1. **Is the conductivity in this phase?** Recommended: yes. The two-sphere velocity is the doubled
   list `VelocityOperator` already differentiates; with it the exact moments meet the supercell to
   1.3e-10 of 3.8e3 and both mutants miss by 0.44 to 303 (section 3). Out would leave a guard
   whose missing term is one line.
2. **A spiral on a symmetry-reduced k-set, PDOS, LDOS and conductivity.** Recommended: refuse
   ("run it with `nosym`") in this phase. The alternative is a fresh `Calculation` on the whole
   grid with `nosym` (the route `run_pdos(grid=)` takes for a spiral), which is a new route with its
   own identity (the wedge run moved to the whole grid against a `nosym` run at one density); it is
   a small follow-up. The DOS runs on the wedge (D5).
3. **The spin-resolved DOS of a spiral.** Recommended: refuse now, with the missing term (the
   Miller alignment of the two spheres for the turned-frame `sigma'_+`); a follow-up item in
   `OPEN.md`, whose check is the turned-frame moment of `SCFResult.density`. Offering the
   laboratory frame would return `(0, 0, s_z)`, correct and useless.
4. **The local axis: from the moments, or from the SCF states?** Recommended: from the moments,
   through the undamped series of the run's own occupation function (section 2.3, 3.5e-16 at
   N = 256 on the h2 chain), with `axes=` for a caller who has them. The alternative, projecting the
   SCF states in `Calculator.get_kpm_pdos`, makes the KPM route depend on the states it exists to
   avoid, and `run_kpm_pdos` has none. A related choice: when `N` of the broadening is below the
   axis's `N`, raise the moment count (recommended, the recursion is the same) or refuse.
5. **The cross moment: paired doubling, or four diagonal recursions on `phi (x) chi`?**
   Recommended: paired doubling (no extra application of `H`; 3.7e-15 measured). Four
   recursions cost twice the applications and need no new kernel; V7 checks one against the other.
6. **The augmented spiral.** Recommended: keep it refused here (D8) and write item 2's spinor
   `S^(-1/2)` on the two rows `_rows(ik)` of `SpinorHamiltonian`, so that a spiral is its special
   case with `qq_so[0,1] = 0` (measured exactly 0). See section 12.
7. **The test cells.** Recommended: h2 and si2 at 6 to 8 Ry for the fast identities (both off the
   origin, si2 with projectors), `h-chain-spiral-fixed.in` for the gapped checks against
   `get_pdos`, `h-chain-spiral.in` for the end-to-end slow test (magnetic at SCF; `h2-chain-spiral.in`
   is not, P203). No oxygen chain, since both are augmented.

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
