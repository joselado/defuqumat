# The KPM traces of a run with `lelfield`: inventory and plan (2026-11-30, branch `kpm-lelfield` from `9a0416fb`)

**Status (2026-11-30, the executor): done on branch `kpm-lelfield`, stages 1 to 4; section 14 is
the fix log, `PLAN.md` P207 the record. Below, the plan as it was executed.**

**Status of the plan: inventory, probes and plan, no code in `defuqumat/` or `tests/`. Reviewed by a Fable
agent on 2026-11-30 (sections 12 and 13): sections 2 and 4 to 10 are the corrected plan, and an
executor reads them as they stand. Sections 1 and 3 are the planner's record, with the review's
additions marked.** This is `OPEN.md` Part
XXXVI item 6, option 3 of the brief (`notes/incompat/kpm-lelfield-brief.md`): build `H_E` into the
fixed-density Hamiltonians of the KPM traces. Every number in section 3 was measured on this
workstation by the harness `kpm-lelfield-harness/` (nine scripts and `common.py`, a log beside each
run, `runall.sh` the queue); numbers
tagged **expected** are the executor's to measure.

The central claim, in four sentences. The KPM engine already carries `H_E` once it is attached:
with `h.berry` set from the SCF's states, the exact DOS, PDOS, LDOS and spin moments meet the dense
`matrix(ik)` and a hand-built term that shares only the states to round-off, on `nspin = 1`, `2`, a
magnetized spinor, an ultrasoft and a PAW dataset inside `S^(-1/2) H S^(-1/2)` (where `_foldable`
already keeps the fold off) and a spin spiral. What is missing is one attachment in `kpm_setup` from
`result=`, which the facade passes, and three refusals that today are silent paths: a direct call
without states, another k-set, and the unfolding; the conductivity stays refused, since `H_E` has no
velocity at one k. The one reference that shares no machinery with `matrix` is the charge of each
orbital below the gap against `get_pdos()` on the SCF's own states: 1.5e-7 with `H_E`, and 4.5e-2
without it, with the field-induced charge transfer of the wrong sign. The DOS alone is a weak check,
since `Tr H_E = 0` and its moments move at second order in the field (the arm grows by 3.9 to 4.0
when the field doubles).

What the review changed in that claim (section 13). The attachment needs more than one line to be
safe: a k-set recorded on the field setup, and the refusals at the door of each entry point, since
three routes move the calculation or ask for `result=` before `kpm_setup` can refuse. The
conductivity stays refused for another reason than the one above: the field adds no velocity, and
what is missing is on the side of the empty states. The exact DOS on the fast tests' stand-in
states is blind to the sign and the phase of the term at every order, so the sign is held by the
PDOS and the LDOS and by a second reference with no code of `berryfield.py`: at the SCF's fixed
point `H + H_E = P H P + Q H Q`, with `P` the projector on the SCF's occupied states.

Sections: 1 inventory, 2 the physics, 3 what the probes measured, 4 decisions, 5 stages,
6 validation, 7 tests, 8 record entries, 9 guide text, 10 rules for the executor, 11 the planner's
questions, 12 the questions as decided, 13 the review.

---

## 1. Inventory

Read from the code at `7f80e6df` (= master `9a0416fb` plus the brief). Line numbers are of that
commit: grep the function name.

### 1.1 Where `H_E` lives, and who attaches it

| # | where | what it is |
|---|---|---|
| B1 | `scf/berryfield.py:160`, `BerryTerm` | `H_E = sum_n |a_n><u_n| + |u_n><a_n|` per k; `apply(psi, ik)`, `matrix(ik)`, `diagonal` (zero). `u, a` are `(nk, nocc, npol npwx)`; `rows` maps a global `ik` to a chunk's row |
| B2 | `scf/berryfield.py:572`, `BerryFieldSetup.term(wavefunctions, spin, calculation)` | builds `BerryTerm` from the occupied block of **every** k of the run's own k-set (`plus_index`, `minus_index`, the Miller gathers are of that set, built once in `build`, `:330`); on an augmented dataset `u` is `S u` (`_augment`, `:234`) |
| B3 | `scf/berryfield.py:532`, `:551`, `host_term`, `chunk_term` | the same from a host store a chunk at a time; refuses an augmented dataset (`_no_augmented_host_store`, `:480`) and spin-orbit coupling |
| B4 | `scf/driver.py:10084-10107` (streamed) and `:10111-10127` (in memory) | the **only** places `h.berry` is set: `nberrycyc` times per SCF iteration the term is rebuilt from the current states and frozen for one diagonalisation |
| B5 | `hamiltonian/operator.py:528`, `:739` | `_applied` adds `berry.apply`, `matrix` adds `berry.matrix`; `diagonal` does not (QE's `h_diag`) |
| B6 | `hamiltonian/noncollinear.py:305`, `:583` | the same for `SpinorHamiltonian`, spirals included |
| B7 | `scf/berryfield.py:671`, `require_a_berry_field_regime` | the SCF's regimes: refused are an augmented dataset at `nspin != 1` or on a spiral, `nspin = 2` with `nelup != neldw`, `nspin = 4` with SOC and a magnetization, any smearing, DFT+U, `tefield`, `gamma_only`, `a_gdir` not along Cartesian `gdir`. So the KPM meets: NC at `nspin = 1` and `2` (equal channels), the spinor (magnetized, or with SOC), the NC spiral, and US/PAW at `nspin = 1` |
| B8 | `system/builder.py:1512-1515` | `lelfield` sets `nosym` always, and an automatic grid becomes an explicit list of strings (`_berry_strings_as_a_list`). So a `lelfield` k-set is never a symmetry wedge |

### 1.2 Every KPM entry point and what it does under an active field today

| # | where | today (measured in section 3 where marked *run*) | in this plan |
|---|---|---|---|
| K1 | `workflows/nscf.py:305`, `fixed_density_hamiltonians` | builds `H` at the density; never attaches `h.berry` | unchanged (the sibling, section 1.4); the KPM attaches after it |
| K2 | `kpm/dos.py:532`, `kpm_setup` | calls K1, then `symmetrized`, then `require_a_kpm_regime`; no `H_E` | gains the attachment, between K1 and `symmetrized` |
| K3 | `kpm/dos.py:398`, `run_kpm_dos` (and `Calculator.get_kpm_dos`, `calculator.py:1181`) | **silent**: the spectrum of `H` without `H_E` (*run*) | carries `H_E` |
| K4 | `kpm/dos.py:604`, `spin_resolved_dos`; `kpm/moments.py:183`, `spin_moments` | **silent**, the same on a spinor (*run*, h4) | carries `H_E` through K3 |
| K5 | `kpm/traces.py:236`, `run_kpm_pdos` (`calculator.py:1200`) | **silent** (*run*) | carries `H_E` |
| K6 | `kpm/traces.py:499`, `run_kpm_ldos` (`calculator.py:1218`) | **silent** (*run*) | carries `H_E` |
| K7 | `kpm/traces.py:595`, `run_kpm_unfolded` (`calculator.py:1234`) | **silent**: moves the calculation to the primitive points with `at_kpoints`, which keeps the old `berry_field` (a `copy.copy`), and returns the spectrum of `H` (*run*) | refused by name |
| K8 | `kpm/conductivity.py:121`, `require_a_velocity` | refuses (`carries_a_berry_field`, P206) | stays refused |
| K9 | `kpm/dos.py:309`, `require_a_kpm_regime` | refuses a spiral with `lelfield` (`SPIRAL_LELFIELD_REFUSED`, `:273`) | per the decision of section 4 |
| K10 | `kpm/dos.py:293`, `carries_a_berry_field` | reads `Calculation.berry_field.active` or `h.berry` | kept, and used by the new refusals |
| K11 | `kpm/dos.py:532-560`, the `kpoints=` route of `kpm_setup` (`threaded_calculation`, `nscf.py:590`, then `at_kpoints`) | **silent** on another k-set (*run*, probe_kset) | refused by name unless the set is the run's own |
| K12 | `kpm/traces.py:167`, `whole_grid_calculation` (PDOS, LDOS, conductivity) and `kpm/dos.py:636`, `_on_the_whole_grid` (`spin_resolved`) | returns the calculation when the list is a whole grid; raises `ValueError` ("pass the whole grid as kpoints") on a list that is not; a `lelfield` list is never reduced (B8) | measured per committed list, section 3 |
| K13 | `kpm/dos.py:210`, `kpm_moments`; `kpm/moments.py:104`, `chebyshev_moments`; `kpm/bounds.py:91`, `spectral_interval`; `kpm/control.py:137`, `control_corrections` | take Hamiltonians, not a calculation: they apply whatever `h` carries, so a Hamiltonian with `h.berry` set runs through them unchanged (*run*) | unchanged; no guard there can see the field (section 4) |
| K14 | `kpm/overlap.py:469`, `_foldable` | already returns `False` when `h.berry` is set, so `symmetrized(fold=True)` builds the unfolded `S^(-1/2) H S^(-1/2)` around `H + H_E` | unchanged (*run*, section 3) |
| K15 | `calculator.py` pools guard on every `get_kpm_*` | refuses under `DEFUQUMAT_POOLS` | unchanged; `lelfield` refuses pools in the SCF already (`scf/driver.py:9878`) |

**Added by the review of 2026-11-30** (read at `d23393d6`; section 13 has the change each row
required):

| # | where | what the plan had missed |
|---|---|---|
| K16 | `kpm/conductivity.py:783-789` | the order is `whole_grid_calculation`, `kpm_setup`, `require_a_velocity`. With the attachment in `kpm_setup`, a field run reads "pass result=" on an entry point that has no `result`, and a two-string list reads "pass the whole grid as kpoints" before that |
| K17 | `kpm/dos.py:485-486` with `:652-659` | `spin_resolved=True` moves the calculation with `at_kpoints` inside `_on_the_whole_grid` and hands `kpoints=None` to `kpm_setup`, so a `kpoints=` refusal in `kpm_setup` never sees the set |
| K18 | `kpm/traces.py:226`, `kpm/dos.py:658`, `kpm/conductivity.py:783` | `whole_grid_calculation` runs before `kpm_setup` in all three callers, so the decision about a list that is not a whole grid lives there |
| K19 | `scf/driver.py:4588` | a moved calculation handed in directly (`calculation=calc.at_kpoints(...)`) keeps the old `berry_field`, and no `kpoints=` argument exists to refuse |
| K20 | `kpm/dos.py:532`, `kpm_setup(trace=...)` | a direct call with `trace="conductivity"` or `"unfolded"` and a result would attach the term and return |
| K21 | `scf/streaming.py:152`, `batching.py:1266-1281` | a streamed SCF returns `result.wavefunctions` as a numpy array (measured), so the host branch of the term is live on a CPU with `wfc_store = 'stream'` |
| K22 | `tests/data/qe/se-trigonal-soc-lelfield.in`, B7 | a norm-conserving spinor with spin-orbit coupling is admitted by the SCF and is in no probe |
| K23 | `scf/driver.py:3438-3439` | `band_precision` refuses a Berry field, so the states and the Hamiltonian are double in every admitted run |
| K24 | `scf/driver.py:3345-3347` | every `Calculation` with `lelfield` has passed `require_a_berry_field_regime` in its constructor, so the KPM meets no regime the SCF refuses |
| K25 | `docs/guide/dos.md:785` | the only row of the guide that names the field with a KPM trace is the spiral's |

### 1.3 Tests that assert today's behaviour

- `tests/unit/test_kpm_spiral.py:478`, `test_lelfield_and_a_meta_gga_are_refused_on_real_cells`: the
  DOS, PDOS and LDOS of the conical spiral `c2` with `lelfield` raise "spin spiral with lelfield",
  and the conductivity of the plain chain raises "does not carry lelfield's H_E". Retargeted by the
  spiral decision (section 4).
- No test asserts the silent path of K3 to K7 (that is the defect).

### 1.4 The sibling: bands, NSCF, DOS and PDOS of a `lelfield` run

No file under `defuqumat/workflows/` mentions `berry`. `run_bands`, `run_nscf` and `run_dos` (always an
NSCF, `workflows/dos.py:466`) build their Hamiltonians through K1; `run_pdos` without `grid` or
`kpoints` projects the SCF's own states (`workflows/pdos.py:1045`), which are eigenstates of
`H + H_E`. Measured in section 3 (probe_scf).

### 1.5 What QE and Elk do

Neither has a kernel polynomial method (P206's check, section 1.3 of `kpm-spiral.md`), so there is no
reference code and every check is an identity.

---

## 2. The physics

### 2.1 Which operator the trace is of

Under `lelfield` the SCF minimises the electric enthalpy `F = E_KS - E . P`, with `P` the Berry phase
of the occupied manifold on discrete strings. Its stationary states solve

    (H + H_E[u]) u_n = e_n u_n,      H_E[u] = sum_n |a_n><u_n| + |u_n><a_n|,   a = fact (e- - e+),

with `e+-` the duals of the occupied block at `k +- dk` on the string. So `H_E` is a self-consistent
term like the Hartree potential, with one difference: it is nonlocal in `k`, because at each `k` it is
built from the occupied states of the two neighbours. At a converged state it is a fixed Hermitian
operator per `k`, and the Kohn-Sham spectrum of the polarized crystal is the spectrum of `H + H_E` at
that fixed term. This is the operator whose lowest `nocc` eigenvectors are the SCF's states and whose
eigenvalues `pw.x` prints under `lelfield`. The KPM traces of a field run are then traces of
`H + H_E`, and the trace of `H` alone is the spectrum of another operator: the Hamiltonian of the
polarized density without the field's own term.

`H_E` is invariant under a unitary rotation of the occupied block at each `k`: with `u -> u U`,
`M+ -> U^dagger M+ U'` and `e+ -> e+ U`, so `a -> a U` and `sum_n |a_n><u_n|` does not move. The term
built from `SCFResult.wavefunctions` is therefore the same operator whatever gauge the eigensolver
left, as long as the block is the occupied manifold of the whole string set.

**At the fixed point the operator is block diagonal** (added by the review). Since
`<u_j|a_m> = 0` for every pair, `H_E` has no occupied-occupied and no empty-empty block, and
`H_E u_n = a_n`. The SCF's stationarity, `(H + H_E) u_n = e_n u_n`, then reads `a_n = -Q H u_n`,
with `P` the projector on the occupied states at that `k` and `Q = 1 - P`. So

    H_E = -(Q H P + P H Q),      H + H_E = P H P + Q H Q.

The field's term is exactly what removes the coupling of `H` between the polarized occupied
manifold and the rest. Measured on h2c at its SCF with `H` the dense fixed-density matrix and `P`
from `result.wavefunctions`: `|T' + Q H P + P H Q|` is 7.5e-6 at `conv_thr = 1e-8` and 1.6e-7 at
1e-11, of `max |T'|` 1.07e-2 (`review/run_a.log`). Two things follow.

- Below the gap the spectrum is that of `P H P`, the bands of the polarized crystal. **Above the
  gap it is that of `Q H Q`**: `H` in the space orthogonal to the polarized occupied states. The
  field does not act on the empty states themselves; they feel it only through that
  orthogonality. This is the operator the SCF solves for its empty bands (`BerryTerm.apply` acts
  on every band), and a finite-field calculation defines nothing else for them.
- This form is a reference for the attachment that uses no code of `scf/berryfield.py`: the
  moments of `P H P + Q H Q` against the route's (V12).

### 2.2 Why a trace sees the field only at second order, and a projection at first

Two facts fix the size of every arm in this plan.

- `Tr H_E = 2 Re sum_n <u_n|a_n> = 0` exactly, since `<u|a> = 0` (the duals satisfy `<u_j|e_m> =
  delta_jm`). So `mu_0` and `mu_1` of the DOS are blind to `H_E` on any cell, whatever states it is
  built from.
- If the `u` are eigenvectors of the operator the term is added to (dense states of `H`, or the
  converged SCF states of `H + H_E`), the first-order change of `Tr f(H + H_E)` is
  `sum_i f'(e_i) <i|H_E|i>`, and every diagonal element vanishes: `<u_n|H_E|u_n> = 0`, and an empty
  state `j` has `<u|j> = 0`. So the DOS moments move at second order in the field. Measured: the arm
  "H_E dropped" grows by 3.908 (h2c) and 4.000 (h4) when the field doubles.

The projected and local traces are not traces over the whole space, so they can move at first
order. Measured by the field-doubling ratio of their arms on the reference side
(`probe_extra.py ratios`): the PDOS 1.999 and the LDOS 2.014 on h2c, 1.997 and 2.020 on h2c-nc, the
LDOS 1.998 on hsp, so first order; but **the PDOS of hsp is 4.000, second order**, since there the
one atom sits on the chain's axis and the field is across it, so an orbital's weight is even in the
field. The PDOS arm on h2c is 5.2e-2 of 2 where the DOS arm is 1.0e-2 of 366. So a PDOS check is
first order only on a cell whose orbitals the field polarizes at first order; F11 uses `c2` with the
field along the chain for that reason (section 3). This is the physics one expects: the field polarizes the
charge at first order (the LDOS and the orbital weights move) and shifts the levels at second order
(the Stark shift, 1.4e-3 Ry on the occupied level of h2c at `efield = 0.01`).

**With stand-in states that are eigenvectors of `H`, the exact DOS is blind to the sign and the
phase of the term at every order** (added by the review). Such states span an invariant subspace
of `H`, so `H` commutes with `P - Q`, while `H_E` has only occupied-empty blocks and
anticommutes with it: `(P - Q)(H + H_E)(P - Q) = H - H_E`, a unitary similarity. In the same way
`P + e^{i phi} Q` turns `a` into `e^{i phi} a`. So the mutants "the other sign", "`e+` and `e-`
exchanged" and "another phase of `fact`" leave every exact DOS moment where it is: measured
7.0e-13 and 5.4e-13 of 366.5 on h2c for `H - H_E` and `a -> i a`, where the PDOS moments read
1.08e-1 and 5.4e-2 of 2 and the LDOS 7.0e-4 and 3.5e-4 of 1.43 (`review/run_a.log`). At the SCF
`H` is not block diagonal and the DOS does read the sign, at second order: 6.0e-2 against 1.5e-2
for no term. Turning the stand-in states out of the eigenbasis does not help on h2c (the sign arm
reads 1.3e-5, and the dropped arm keeps a ratio of 3.936).

So **a DOS check of the attachment is weak by construction**: its arm is second order, its first
two moments are blind, and on the fast tests' states it cannot read the sign. The checks that
discriminate are the PDOS and the LDOS, and a DOS check counts only at a field and a moment order
where the arm is many orders above round-off (section 6).

### 2.3 What each trace needs

- **The DOS, the PDOS, the LDOS and `spin_resolved`** apply `H` and read the result. With `h.berry`
  set, `apply` and `matrix` both carry `H_E` (B5, B6), the chunked k walk reads `u[ik]` and `a[ik]`
  by the global index (K13), and the control variate's Ritz pairs are of `H + H_E`. So the whole
  lift is to build the term once from the SCF's states and attach it in `kpm_setup`.
- **The conductivity** needs `v = dH/dk` at one `k` and the states on both sides of the gap.
  (Corrected by the review. The first form of this plan said that `dH_E/dk` is not defined, since
  off the string there are no neighbours. That is not the reason: `H_E` exists at the neighbouring
  mesh points along `gdir` and on the neighbouring strings, so a finite difference exists, and it
  would be the wrong object.) The field's own term is `E . r`, which commutes with `r`, so the
  velocity `i [H, r]` of the crystal in the field is the velocity of `H` alone. The code agrees
  by construction: its velocity is a `jvp` in the kinetic term, the projectors and the Hubbard
  term (`kpm/conductivity.py:185-221`), and `h.berry` is not among them. A `k` derivative of
  `P H P + Q H Q` would add `dP/dk`, which is a property of the projector and not a velocity. What
  is missing is on the side of the states (section 2.1): the empty states of `H + H_E` are those
  of `Q H Q`, not polarized by the field, so the Kubo-Greenwood sum between the polarized occupied
  states and them lacks the field's first-order change of the empty states (their mixing among
  themselves), and no reference for that sum was computed (whether `pw.x` or Elk has an optical
  response under a finite field was not looked up). It stays refused (K8), with that reason.
- **The unfolding** takes the supercell Hamiltonian at primitive points `k_p` that are not on the
  run's strings (`at_kpoints`). `H_E(k_p)` would need the occupied states at `k_p` and at
  `k_p +- dk`, which the run does not have; building them is an SCF at those points under the field.
  Refused by name.
- **Another k-set** (`kpoints=`), for the same reason: the term is of the run's own strings.
- **A symmetry wedge** cannot arise: `lelfield` sets `nosym` at input (B8), and an automatic grid is
  written out as strings.

---

## 3. What the probes measured

All on this workstation through `tools/local/py1.sh` (4 GB cap), `PYTHONPATH` the worktree, every log
beside its script in `kpm-lelfield-harness/`. Nothing under `defuqumat/` was changed: the term is
attached with `eqx.tree_at` in the probe, and "patched" means `workflows/nscf.py:
fixed_density_hamiltonians` replaced in the probe by a wrapper that attaches it, so the entry
points run as a stage-1 `kpm_setup` would. The cells, chosen for cost (a route identity holds at any
cutoff):

- **h2c**, `kpm-lelfield-harness/h2-dimer-chain-lelfield.in` (new): a dimerized hydrogen chain along
  `z`, bonds 1.5 and 2.5 bohr, `nspin = 1`, one occupied band, gapped (0.382 Ry at its SCF), the
  field `efield = 0.01` along the chain on one string of 4 points, 12 Ry, `npwx` 196, no projectors.
- **h2c-nc**: the same chain as a magnetized spinor (`noncolin`, `starting_magnetization(1) = 0.5`,
  `angle1 = 90`), two occupied spinor bands, `ndim` 392.
- **h2c, nspin = 2**: the same chain with `tot_magnetization = 0` (equal channels, the regime B7
  admits) and a starting moment, so the two channels differ at the starting density.
- **h4**, `tests/data/qe/h-chain-90deg-lelfield.in` at 8 Ry (the `startingwfc/pot = 'file'` dropped):
  the magnetized 90-degree supercell of I85, field across the chain, `efield = 0.001`, `ndim` 2212.
- **si1-us**, **si1-paw**: the cell of `tests/unit/test_berryfield.py:_augmented_calculation`, one Si
  atom in a 10 bohr cube at 12 Ry, moved off the origin to `(0.3, -0.2, 0.7)` bohr so the cross
  phase `e^{-i dk . tau}` is not one, one string of 3 along `z`, `efield = 0.002`, `nkb` 8.
- **hsp**, `tests/data/qe/h-chain-spiral-lelfield.in` at 8 Ry: the spiral of I85.

No SCF in `probe_route.py`, `probe_spin2.py`, `probe_augmented.py`: the starting density, and the
frozen states the dense eigenvectors of `H` (generalised, `S`-orthonormal, on an augmented dataset)
at that density, so the term is built from eigenstates of the operator it is added to and the
H_E-dropped arm is second order (section 2.2).

**`probe_route.py`**, against the dense `matrix(ik)` (which adds `berry.matrix`) and against the
hand-built `H_E` of `common.hand_term` (own string neighbours, own Miller matching from
`planewaves.indices`, own `M`, inverse, duals and `fact`; shares only the states):

| check | h2c (`nspin = 1`) | h2c-nc (spinor) | h4 (spinor, 8 Ry) | arm, and what it reads |
|---|---|---|---|---|
| T: `run_kpm_dos` today, against the dense `H` alone | 1.0e-12 of 366.5 | 9.1e-13 | 1.2e-10 of 2191 | against `H + H_E`: 1.07e-2, 7.4e-3, 3.8e-4. **Today's trace is of `H` without `H_E`, with no error** |
| A: exact DOS moments of `H + H_E`, N = 40 | 8.5e-13 | 1.1e-12 | 1.2e-10 | `H_E` dropped: 1.0e-2, 7.3e-3, 2.6e-4; `mu_0` 0.0 and `mu_1` <= 6e-14 in every cell (blind, section 2.2) |
| B: the same against the hand-built `H_E` | 7.9e-13 | 1.1e-12 | 1.2e-10 | |
| B: `berry.matrix(ik)` against the hand-built matrix, elementwise | 7.8e-18 of 9.2e-3 | 1.1e-17 of 9.3e-3 | 9.8e-19 of 8.7e-4 | |
| C: the arm at twice the field over the arm at the field | 3.908 | 3.924 | 4.000 | 4 is second order, 2 would be first |
| C: occupied levels of `H + H_E` against `H` | 1.4e-3 Ry | 1.5e-3 Ry | 8.5e-6 Ry | |
| D: `k_batch = 1` against the whole axis, with the term | 2.8e-14 | 0.0 | 0.0 | |
| E: `run_kpm_dos(trace="exact")`, patched | 1.6e-12 | 9.9e-13 | 1.2e-10 | `H_E` dropped 1.07e-2, 7.4e-3, 3.8e-4 |
| E: stochastic, `R = 4`, the variate on `"auto"`, patched | runs; `mu_0` per sample 365.6 to 368.2 against 366.5 | runs; 364.7 to 367.5 | runs; 2188.3 to 2191.0 against 2190.7 | (the variate is unbiased on average only, P170) |
| E: `run_kpm_pdos`, patched, against `sum_n |<phi|psi_n>|^2 T_n` of the dense states of `H + H_E` | 1.5e-14 of 2 | 8.6e-15 of 1 | 1.5e-14 of 1 | `H_E` dropped: **5.2e-2**, 2.5e-2, 3.5e-5 (first order) |
| E: `run_kpm_ldos` at `(0.1, 0.2, 0.3)`, patched | 5.3e-15 of 1.43 | 3.7e-15 | not reached | `H_E` dropped: 3.4e-4, 3.3e-4, with `mu_1` 2.7e-5 (first order) |
| E: `spin_resolved` `(x, y, z)`, patched, against `<psi_n|sigma|psi_n>` of the dense states | | 3.8e-13 of 8.9 | not reached | `H_E` dropped: 8.2e-3 |
| F: `run_kpm_conductivity` | refuses ("does not carry lelfield's H_E term") | the same | | |
| F: `run_kpm_unfolded` (the cell as its own primitive, `k_p = 0`) | **runs, no `H_E`, no error** | the same | | |

The h4 run ended at about 1520 s with exit 143, when the Bash tool's time limit stopped the command,
before its LDOS and spin rows. The LDOS row needs about a minute after the PDOS row and had not printed
in the ten minutes before, so the 4 GB cap may have been slowing it; the cause is not verified. h2c-nc
carries the LDOS and spin rows for a spinor.

**`probe_spin2.py`** (h2c at `nspin = 2`, one term per channel from that channel's states):

| check | channel 0 | channel 1 | arms |
|---|---|---|---|
| exact DOS moments against the dense matrix | 3.0e-13 of 183.2 | 3.2e-13 | the two channels' terms exchanged: 2.8e-4 and 3.6e-4; `H_E` dropped: 4.5e-3 and 5.8e-3 |

**`probe_augmented.py`** (si1-us and si1-paw, `nspin = 1`):

| check | si1-us | si1-paw | arms |
|---|---|---|---|
| W: what `symmetrized(fold=True)` builds | with the term: unfolded (`_foldable` is `False`); without: folded | the same | |
| A: exact moments of `S^(-1/2) (H + H_E) S^(-1/2)` against `eigh(H + H_E, S)` | 2.0e-11 of 1409 | 2.0e-11 | the wrapper built before the term: 2.97e-2; **the fold forced on with the term attached** (`_foldable` patched): 2.97e-2, the same as no term, so the fold drops `H_E` and `_foldable`'s test is what keeps it; `H_E` dropped on the dense side: 2.97e-2 |
| C: the arm at twice the field over the arm | 3.978 | 3.978 | |
| C: occupied levels with and without `H_E` | 3.5e-3 Ry | 3.5e-3 Ry | |
| E: `run_kpm_dos(trace="exact")`, patched | 2.0e-11 | 2.0e-11 | `H_E` dropped: 4.1e-2 |
| E: `run_kpm_pdos`, patched, against `|<chi|x_n>|^2` of the generalised states (P204) | 5.4e-14 of 2 | 3.0e-14 | `H_E` dropped: 2.3e-2 |

The two Si datasets (`psl 0.1`, rrkjus and kjpaw) give the same generalised spectrum on this cell
to every printed digit, while their projector tables differ (`check_paw.log`: `sum |D|` 23.19 against
18.35, `sum |qq|` 2.66 against 2.06). The PAW one-centre path is live there: with `becsum` zeroed the
lowest PAW level at `k = 0` moves from -0.676896 to -0.688735 Ry (1.2e-2). So the PAW row checks that
the attachment survives the PAW Hamiltonian, and it does not add an independent number on the term:
the two rows would agree even if PAW took a different code path that gave the same spectrum. The 2.0e-11
is the `mu_0` of the generalised dense count (the arms' `n = 0` entries carry it), not the term.

**`probe_scf.py`** (h2c, an SCF through the `Calculator`, `nberrycyc = 3`; `T_last` the last term the
loop built, recorded by wrapping `BerryFieldSetup.term`; `T'` the term rebuilt from
`result.wavefunctions`):

| check | `conv_thr = 1e-8` (6 iterations) | `1e-11` (8 iterations) | `efield = 0` control, `1e-11` |
|---|---|---|---|
| `|T' - T_last|`, elementwise, of `max |T'|` 1.07e-2 | 1.1e-8 | 5.5e-11 | (no term) |
| dense eigenvalues of `H + T'` at `result.density` against `result.eigenvalues` | 3.0e-5 Ry | 4.9e-7 Ry | 9.1e-7 Ry (with no term: the floor of the fixed-density operator against the SCF's last one) |
| the same with `T_last` | 3.0e-5 | 4.9e-7 | |
| the same with no term (the arm) | 1.85e-3 | 1.82e-3 | |
| residual of the SCF's occupied states under `H + T'` | 3.3e-5 | 6.2e-7 | 9.9e-7 (under `H`) |

So the SCF's eigenvalues are eigenvalues of `H + H_E` at the converged term to the SCF's own floor,
which falls with `conv_thr` (3.0e-5 to 4.9e-7) and is the floor the field-free run has at the same
`conv_thr` (9.1e-7); without the term they miss by 1.8e-3 at both thresholds, 3700 times the floor at
1e-11. `T'` and `T_last` are the same operator below that floor (5.5e-11 of 1.1e-2), so the term built
from the result is the converged one.

**The sibling** (`probe_scf.py`, S3, h2c at the same SCF), each against `result.eigenvalues` and against
the dense eigenvalues of `H` alone:

| route | `conv_thr = 1e-11` | `1e-8` | `efield = 0` | reads |
|---|---|---|---|---|
| `get_nscf()` (the SCF's own k-list) | 1.8e-3 / 1.4e-13 | 1.9e-3 / 5.8e-11 | 9.1e-7 / 1.6e-13 | drops `H_E` |
| `get_dos()` (`dos_states`, always an NSCF) | 1.8e-3 / 1.4e-13 | 1.9e-3 / 5.8e-11 | 9.1e-7 / 1.6e-13 | drops `H_E` |
| `get_bands(the SCF's own list)` | 1.8e-3 / 1.4e-13 | 1.9e-3 / 5.8e-11 | 9.1e-7 / 1.6e-13 | drops `H_E` |
| `get_pdos()` without `grid` (the SCF's own states, `workflows/pdos.py:1045`) | 0.0 / 1.8e-3 | 0.0 / 1.9e-3 | 0.0 / 9.1e-7 | carries `H_E` (it diagonalises nothing) |

So `get_nscf`, `get_dos` and `get_bands` of a `lelfield` run solve `H` without the field's term, with no
error and no warning: on h2c every level moves by 1.8e-3 Ry, which is the size of the whole Stark
effect on the occupied band here. `get_pdos()` on the SCF's own states is right; `get_pdos(grid=...)`
goes through `run_nscf` and so drops it as well (not run, read from `workflows/pdos.py`). A band path
cannot carry `H_E` at all (no strings through its points), so the honest outcome for a path is a
refusal or a warning, not an attachment. Recorded as a finding for a separate item (section 8); not
fixed here.

**`probe_kset.py`** (construction only):

| input | `grid` | reduced | whole grid | `whole_grid_calculation` |
|---|---|---|---|---|
| h2c, `h-chain-90deg-lelfield`, `h-chain-spiral-lelfield`, `si8-lelfield`, `si8-lelfield-automatic`, `se-trigonal-soc-lelfield` | `None` | no | yes | returns the calculation |
| `si8-us-lelfield`, `si8-paw-lelfield`, `si8-paw-lelfield-y` (two strings of 5 at `(0, 0)` and `(1/2, 1/2)`) | `None` | no | **no** | raises `ValueError`: "... is an explicit list that is not a whole grid ... pass the whole grid as kpoints", advice a field run cannot follow |

Every one is `nosym` with `use_symmetry` False (B8). `at_kpoints` (h2c to a 1x1x3 set) keeps the
**same** `berry_field` object, with the old strings `[[0, 1, 2, 3]]` and `plus_index [1, 2, 3, 0]` on a
k-set of 3. `run_kpm_dos(kpoints=1x1x3)` runs (`mu_0` 352.67) with no error and no `H_E`.

**`probe_charges.py`**, the second reference that shares no machinery with `matrix(ik)` nor with a
dense solve: h2c at its SCF, the charge of each H 1s orbital below mid-gap from the KPM PDOS against
the Löwdin charges of `get_pdos()`, which projects the SCF's own states (eigenstates of `H + H_E`,
probe_scf S3). The two atoms are related by inversion at zero field, so their charges split only
through the field.

| `conv_thr` | N (broadening) | KPM with `H_E` against Löwdin | KPM today (no `H_E`) against Löwdin | the split `q_1 - q_2`: Löwdin / with / without |
|---|---|---|---|---|
| 1e-11 | 1024 (0.012 Ry) | 1.1e-6 | 4.50e-2 | 7.527e-2 / 7.527e-2 / **-1.471e-2** |
| 1e-11 | 2048 (0.006 Ry) | 1.5e-7 | 4.50e-2 | |
| 1e-11 | 4096 (0.003 Ry) | 1.5e-7 | 4.50e-2 | |
| 1e-8 | 1024 to 4096 | 6.9e-6 to 7.0e-6 | 4.50e-2 | 7.528e-2 / 7.527e-2 / -1.472e-2 |

The agreement stops at a floor that follows `conv_thr` (1.5e-7 at 1e-11, 7.0e-6 at 1e-8), not the
kernel, so it is the SCF's floor. Without `H_E` the KPM gives the field-induced charge transfer with
the **wrong sign**: at the polarized density without the field's own term the charge flows back.
This is the clearest statement of what the attachment buys, and it is the end-to-end test of
section 7 (S1).

**`probe_route.py hsp`**, the spiral with `lelfield` (I85), the spiral branch of
`require_a_kpm_regime` bypassed:

| check | hsp (12 k, `ndim` 568, `efield = 0.001`) | arm |
|---|---|---|
| T: today | refused, `SPIRAL_LELFIELD_REFUSED` | |
| A: exact DOS moments of `H + H_E` against the dense `SpinorHamiltonian.matrix` | 3.0e-11 of 547.7 | `H_E` dropped 5.7e-5, ratio at twice the field 4.000 |
| B: against the hand-built `H_E` (each component gathered on its own rows, `ik` and `nk + ik`) | 3.0e-11 | |
| B: `berry.matrix` against the hand-built matrix | 4.3e-19 of 6.8e-4 | **both components gathered on the up rows** (the I85 control, `probe_spiral_rows.py`): 5.1e-4 elementwise, 3.8e-6 in the dense DOS moments against 2.9e-13 |
| D: `k_batch = 1` | 2.1e-14 | |
| E: `run_kpm_dos` exact, patched; stochastic with the variate | 3.0e-11; runs, `mu_0` 547.3 to 547.6 against 547.7 | `H_E` dropped 8.9e-5 |
| E: `run_kpm_pdos(spin_axis="z")`, patched | 9.3e-15 of 1 | 3.8e-5 |
| E: `run_kpm_ldos`, patched (the doubled point vector of P206) | 6.5e-16 of 0.76 | 1.1e-5 |
| F: conductivity, unfolding | refused (the field's message; the spiral's unfolding message) | |

The hsp field is across the chain (`gdir = 1`, as in I85). The field **along `q`** is the case of
`tests/unit/test_kpm_spiral.py:478`, the conical chain `c2` with `efield_cart(3)` on its 1 x 1 x 4
grid, so one string of 4 along `z` with `dk = b3/4 = q` (`probe_extra.py c2field`, at
`efield_cart(3) = 0.01`, fixed occupations, the starting density):

| check | c2field | arm |
|---|---|---|
| `berry.matrix` against the hand-built term, own rows | 3.0e-17 of 6.4e-2 | both components on the up rows: **1.1e-1** |
| `run_kpm_pdos(spin_axis="z")`, patched, guard bypassed, against the dense states of `H + H_E` | 6.8e-15 of 1 | `H_E` dropped: 3.3e-1 |
| `run_kpm_pdos(spin_axis="local", axes=...)` (two given axes, P206's start vectors `v_+-`) | 5.6e-15 of 1 | `H_E` dropped: 3.1e-1 |

So on a norm-conserving spiral the attachment is the same one line, the term's per-component gather
is already right (I85) with the field across and along `q`, and the trace meets both references to
round-off. Not run: the spiral's `local` axes taken from an SCF result (`local_axes(calculation,
result, ...)`), which is OPEN XXXVI.5's path and was never run for any spiral.

**`probe_extra.py v9`** (h2c, `H_E` attached, the variate on `"auto"`, 8 seeds at R = 4, N = 40, each
seed against the exact moments at its own interval): over the 32 samples the largest
`|mean deviation| / standard error` over `n = 1 .. 39` is 2.65 (at `n = 15`) and the mean of the 39 is
0.98; `mu_0` deviates by 3.4e-2 +- 1.8e-1. So the variate stays unbiased with the term attached at
this sample size.

**`probe_scf.py h2c-nc`** (the spinor at its SCF, `conv_thr = 1e-10`, which converged nonmagnetic):
`|T' - T_last|` 1.9e-9 of 1.1e-2; the dense `H + T'` against the SCF's eigenvalues 3.7e-6 Ry, with no
term 1.8e-3; `get_nscf`, `get_dos` and `get_bands` 1.8e-3 off the SCF and 1.0e-12 from `H` alone,
`get_pdos()` 0.0. So the spinor result's states give the converged term as the collinear ones do.

---

## 4. Decisions

Corrected by the review of 2026-11-30 (section 13). D8 and D9 are new, and D1 to D7 are changed
where section 13 says so.

**D1. The term is built once, in `kpm_setup`, from the SCF's own states, and attached before
`symmetrized`.** After `fixed_density_hamiltonians`, when `calculation.berry_field` is active:
`h_s = eqx.tree_at(lambda h: h.berry, h_s, term_s, is_leaf=lambda x: x is None)` for each channel
`s`, exactly the SCF loop's attachment (`scf/driver.py:10117-10124`). Before `symmetrized`, so an
augmented run's wrapper is `S^(-1/2) (H + H_E) S^(-1/2)`; `_foldable` already sends it to the
unfolded apply (K14, measured). Two new helpers in `kpm/dos.py` hold it, so `kpm_setup` gains two
calls and one keyword. `require_field_states(calculation, result, trace)` is steps 1 to 5 below
and runs right after the `Calculation` exists, before `fixed_density_hamiltonians`: it needs only
the calculation and the result's shape, so a refused call builds no potential.
`with_berry_terms(calculation, hamiltonians, result)` is steps 6 and 7 and runs after
`fixed_density_hamiltonians`. All of it is on the host:

1. No field, or `efield` below `NO_FIELD`: nothing is checked and nothing is attached, as in
   the SCF loop, and `result` is not needed.
2. **Fail closed by trace.** `FIELD_TRACES = frozenset({"dos", "pdos", "ldos"})` (the spin DOS
   rides on `"dos"`). Any other trace name raises the refusal of that trace (D4), so a direct
   `kpm_setup(trace="conductivity")` or `(trace="unfolded")` under a field cannot attach a term
   and run (K20).
3. In stages 1 and 2 a spiral raises `SPIRAL_LELFIELD_REFUSED` here, before step 5, so that the
   test of section 1.3 keeps its message until stage 3 removes the branch.
4. **The k-set is the field's own** (D8).
5. `result is None` raises D2's message. Then the shape check of D2.
6. The term of each channel (D3), and a check that `term.u.dtype == h.dtype`. The two are always
   equal today, since `band_precision` refuses a Berry field (`scf/driver.py:3438-3439`), so a
   mismatch raises a `ValueError` and is not cast away.
7. The attachment.

**D2. The states come from `result=`**, on `run_kpm_dos`, `run_kpm_pdos` (it has `result=`
already, for a spiral's axes), `run_kpm_ldos` and `kpm_setup`. `Calculator.get_kpm_dos` and
`get_kpm_ldos` gain `options.setdefault("result", result)`, the line `get_kpm_pdos` already has.
`result` is read for `.wavefunctions` only, `(nspin, nk, nbnd, npol npwx)`, so a caller with
states and no `SCFResult` passes any object with that attribute. **A direct call under an active
field without `result` is refused by name**, before any recursion:

> the KPM traces of a run with lelfield carry the field's term H_E, which is built from the SCF's
> occupied states on the strings: pass result=scf_result (Calculator.get_kpm_dos, get_kpm_pdos
> and get_kpm_ldos do). The spectrum without the field's term is a different operator; for the
> zero-field spectrum run with efield = 0

The check that `result` belongs to the calculation is by shape: `wavefunctions.shape ==
(nchannel, nk, nbnd, npol npwx)`, `nchannel` 2 at `nspin = 2` and 1 otherwise, with
`nbnd >= berry_field.occupied(s)` for every channel, else a `ValueError` that names the two
shapes. What it cannot see is a result of the same shapes from another density or another field
value. That is the caller's boundary, as D6, and the docstring of `require_field_states` says so.
(The residual `|Q H u_n + a_n|` of D3 would see it, but its size at a weak field and a loose
`conv_thr` is not separated from the term itself, so it is a diagnostic and not a guard.)

**D3. The term is the converged one, rebuilt from `result.wavefunctions`.** `T'` (rebuilt) and
`T_last` (the loop's last) agree to 5.5e-11 of 1.1e-2 at `conv_thr = 1e-11` and 1.1e-8 at 1e-8,
and both reproduce the SCF's eigenvalues to its own floor (4.9e-7 and 3.0e-5 Ry, section 3). The
review measured the same statement with no code of `scf/berryfield.py` on the reference side
(section 2.1, `review/run_a.log`): `T' = -(Q H P + P H Q)` to 7.5e-6 at `conv_thr = 1e-8` and
1.6e-7 at 1e-11, of 1.07e-2. So no term is stored on `SCFResult`.

The store has two types, and both are live. A streamed SCF (`wfc_store = 'stream'`) returns
`result.wavefunctions` as a numpy array (`scf/streaming.py:152`, `batching.py:1266-1281`; measured
on h2c with `k_batch = 1`, `review/run_a.log` R4). So:

- a device array takes `berry_field.term(result.wavefunctions, s, calculation)`, with no
  `np.asarray` and no `jnp.asarray` around it;
- a host store (`scf/streaming.py:is_host_store`, not an `isinstance` test) takes
  `host_term(result.wavefunctions, s)` and one whole `BerryTerm(jnp.asarray(u), jnp.asarray(a))`
  with no `rows`, since the KPM walks the global `ik`. `term()` also takes a host store as it is
  and gives the same arrays (`|a - a|` and `|u - u|` 0.0 on h2c), so the host branch is a choice
  of device peak, not of result. An augmented or spin-orbit host store is refused there already
  (B3), and the SCF never produces one (B3, B7).

**D4. Each trace.**

- **DOS** (exact, stochastic, the variate): in. The variate's Ritz pairs are of `H + H_E` (it
  applies the same Hamiltonian); unbiased with the term attached at 8 seeds x 4 vectors (V9, 2.65
  standard errors at worst over 39 moments).
- **PDOS** (`z`, and on a spiral `local`): in.
- **LDOS**: in (norm-conserving, as for every run).
- **`spin_resolved`**: in, on a spinor (measured on h2c-nc).
- **`nspin = 2`** (equal channels): one term per channel from that channel's states, in.
- **Ultrasoft and PAW at `nspin = 1`**: in, through D1's order; the fold is off with the term
  (`_foldable`), so these traces run on the unfolded apply. The fold forced on drops `H_E` exactly
  (2.97e-2, the same miss as no term), which is why D1's order and `_foldable` are both
  load-bearing and both get a test.
- **A norm-conserving spinor with spin-orbit coupling** (B7 admits it, `se-trigonal-soc-lelfield.in`):
  **not measured by any probe**. The executor measures it (F12: selenium on one string at a low
  cutoff, given vectors). If F12 is not measured, `require_field_states` refuses
  `berry_field.spin_orbit` by name, "not checked against the dense matrix", and the record says so.
- **The conductivity**: stays refused, and the refusal moves to the door of
  `run_kpm_conductivity` (D9). The reason is corrected (section 2.3): the field's own term `E . r`
  commutes with `r` and adds no velocity, and what is missing is on the side of the states. The
  message:

  > the KPM conductivity of a run with lelfield is not implemented: the field's term E . r
  > commutes with r and adds no velocity, but H_E at one k-point is built from the occupied states
  > only, so the empty states of H + H_E are those of H projected off the polarized occupied
  > bands and are not polarized by the field themselves. The Kubo-Greenwood sum between the two
  > is not the response of the polarized crystal to first order in the field, and no reference
  > for it was computed

  It keeps the words "lelfield" and "is not implemented"; the retargeted test matches on
  "conductivity of a run with lelfield".
- **The unfolding**: refused by name at the door of `run_kpm_unfolded`, before `at_kpoints`:
  "the KPM unfolding of a run with lelfield is not implemented: the primitive points k_p are not on
  the run's strings, and H_E(k_p) needs the occupied states at k_p and k_p +- dk, which only an SCF
  under the field at those points gives". Today it runs and silently drops `H_E` (section 3).
- **`kpoints=`, any set**: refused by name under an active field (question 5, section 12), at
  the door of `run_kpm_dos` before the `spin_resolved` block and again in `kpm_setup` before
  `threaded_calculation` (D9): "the KPM traces of a run with lelfield run on the k-points of the
  SCF only: H_E is built from the occupied states on the run's own strings, so another k-set has
  no term. Pass no kpoints". The run's own list passed as `kpoints=` is refused too: it buys
  nothing, and it would rebuild the basis. With an inactive field (`efield = 0`) `kpoints=` runs
  as today.
- **A k-set that is not a whole grid** (question 2, section 12): `whole_grid_calculation` gains
  a field branch at its top. Under an active field a set that `is_reduced` reads as reduced
  (unequal weights) is refused by name for the PDOS, the LDOS and the spin DOS: "a run with
  lelfield traces its own strings, and these have unequal weights, so a per-orbital, per-point or
  spin trace summed with them is not the zone sum; give every string the same weight". Any other
  field k-set comes back as it is, whole grid or not: it is `nosym` by force (B8), it is the
  sampling the SCF used, and it is the sampling `get_pdos()` on the SCF's states sums over. The
  branch lives in `whole_grid_calculation` because all three callers run it before `kpm_setup`
  (`kpm/traces.py:226`, `kpm/dos.py:658`, `kpm/conductivity.py:783`). So the PDOS of the committed
  Si8 ultrasoft and PAW inputs runs, on their two strings. The weight test here is not a wedge
  detector (the trap "a wedge is detected by `KPoints.reduced`, never by a spread in the
  weights" still holds): under a field there is no wedge to detect, since no group reduced the
  list. A list of equal weights that samples part of the zone is traced as the SCF sampled it,
  and the per-orbital sum has the symmetry of that sampling, as the SCF's density has. The
  result's docstring says that the k-points are the run's own strings.

**D5. The spiral** (I85): lifted for the traces a norm-conserving spiral runs (P206's
`SPIRAL_TRACES` minus the conductivity, which the field refuses anyway), by removing the
`SPIRAL_LELFIELD_REFUSED` branch of `require_a_kpm_regime` and step 3 of D1; the meta-GGA refusal
on a spiral stays. Measured at round-off against the dense matrix and against a hand-built term
whose own per-component gather is not the code's (section 3), with the field across the chain
(hsp) and along `q` (`c2`), and with the I85 control (both components on the up rows) at 5.1e-4
(hsp) and 1.1e-1 (`c2`) on the matrix. The PDOS along given axes is measured (`c2`, 5.6e-15).
**The lift has one condition** (question 1, section 12): the executor runs S5's computation in a
harness at the lifted commit (`h-chain-spiral-lelfield.in` at 8 Ry at its SCF, `get_kpm_pdos`
with `spin_axis="z"` and with the default against `get_pdos` with the same axis). If it does not
read the SCF's floor, or does not fit this workstation, stage 3 is not merged: the spiral stays
refused, with the number or the cost in the message's record. The supercell identity at the KPM
level is not required and is recorded as not done.

**D6. What no guard can see.** `kpm_moments`, `chebyshev_moments`, `spectral_interval` and
`control_corrections` take Hamiltonians, not a calculation, so a direct caller who hands them `H`
without `h.berry` gets the trace of `H`. That is the same boundary as P206's item 8 (an unwrapped
augmented Hamiltonian below the facade) and is recorded in their docstrings, not guarded. The
foreign result of D2 is the same kind of boundary.

**D7. Memory.** The term holds `u` and `a`, `2 nk nocc npol npwx` complex, resident on the device
for the whole trace; the build holds the gathered neighbours and the duals beside them, about
`6 nk nocc npol npwx` at its peak (`term`, `:572-584`). On `si8-lelfield.in` at its 20 Ry that is
about 2 x 63 x 16 x npwx complex; the executor states the number from `npwx` in `kpm/dos.py`'s
module docstring. With the store on the device this is the occupied block the SCF already held.
**With a streamed store on a card it is a new scale on the device**: the SCF held `k_batch` rows
of `u` and `a` there (`chunk_term`) and the KPM holds all `nk`, since `chebyshev_moments` takes
the whole Hamiltonian as one argument. With fixed occupations and `nbnd = nocc` that is twice the
store that the stream kept off the card. The host branch of D3 keeps the build's peak at one
chunk; the resident `2 nk nocc npol npwx` is stated in the module docstring as a deviation, and a
term handed to the recursion a k-chunk at a time is recorded as not built (section 8). On a CPU
host and device are one memory and nothing changes. The unfolded apply on an augmented run costs
more than the folded one (P171's fold); the executor times it on `si8-paw-lelfield.in` against
the field-free trace (`reference-timing`), single core.

**D8. One guard for a stale field setup: the k-set is recorded on it.** `BerryFieldSetup` gains
one field, `kcrystal: np.ndarray | None = None`, set in `build` from the array it already
computes (`scf/berryfield.py:336`). `require_field_states` compares it with
`calculation.system.kpoints.crystal(cell)`: another shape, or a difference above 1e-10, raises the
`kpoints=` message of D4; `None` raises too (a setup that does not say which k-set it was built
on). This is the only guard that sees a moved calculation handed in directly
(`calculation=calc.at_kpoints(...)`: `scf/driver.py:4588` is a `copy.copy`, so the copy keeps the
old strings and the old Miller gathers, K19), and it also covers a route that moves the
calculation before `kpm_setup` and hands it `kpoints=None` (K17). D2's `shape[1] == nk` passes
any set of the same size. `at_kpoints` itself is not changed: rebuilding or dropping the setup
there would turn the sibling's silent drop into an error, which the user declined for this phase
(question 7).

**D9. The refusals at the door, and their order.** Each is before any `at_kpoints`, any
`whole_grid_calculation` and any Hamiltonian. "Active" is read from the calculation when there is
one and from `system.berry_field` (`abs(efield) >= NO_FIELD`) when there is not; one helper
beside `carries_a_berry_field` does both.

| entry point | where today | under an active field |
|---|---|---|
| `run_kpm_conductivity` | `kpm/conductivity.py:783-789`: `whole_grid_calculation`, then `kpm_setup`, then `require_a_velocity` | the field's refusal right after the `Calculation` exists (`:781`), before `:783`. Without this a field run reads D2's "pass result=" on an entry point that has no `result` (the facade's `get_kpm_conductivity` passes none), and the two-string lists read "pass the whole grid as kpoints". `require_a_velocity` keeps its field branch for a caller below the entry point |
| `run_kpm_unfolded` | `kpm/traces.py:626-634` | the refusal beside the spiral's at `:626`, before `at_kpoints` at `:634` |
| `run_kpm_dos` | `kpm/dos.py:477-489`: `spin_resolved` calls `_on_the_whole_grid`, which moves the calculation (`:652-658`) and returns `kpoints=None` | the `kpoints=` refusal before `:477` |
| `kpm_setup` | `kpm/dos.py:556` | the `kpoints=` refusal before `threaded_calculation`, for a direct caller |
| `run_kpm_pdos`, `run_kpm_ldos` | `_common`, `kpm/traces.py:219-229` | no `kpoints` argument; `whole_grid_calculation`'s field branch (D4), then D1 in `kpm_setup` |

---

## 5. Stages

Each stage ends with its fast tests green and one commit. If a stage's acceptance cannot be met, stop
at the last green stage, keep the refusal of the rest with the measured miss in its text, and record
it.

### Stage 1. The attachment and its refusals, norm-conserving, not a spiral

- `scf/berryfield.py`: the `kcrystal` field of `BerryFieldSetup`, set in `build` (D8). Nothing
  else in that file changes.
- `kpm/dos.py`: `FIELD_TRACES`, `require_field_states` (D1, D2, D8), called by `kpm_setup`
  before `fixed_density_hamiltonians`, and `with_berry_terms` (D1, D3), called after it and
  before `symmetrized`; `kpm_setup(..., result=None)`; the
  `kpoints=` refusal in `kpm_setup` and at the door of `run_kpm_dos` (D9).
- `run_kpm_dos`, `run_kpm_ldos`: `result=None`, passed to `kpm_setup` (`_common` for the LDOS);
  `run_kpm_pdos` passes the `result` it already takes. `spin_resolved` rides on `run_kpm_dos`.
- `kpm/traces.py`: the field branch of `whole_grid_calculation` (D4); the refusal at the door of
  `run_kpm_unfolded` (D9).
- `kpm/conductivity.py`: the refusal at the door of `run_kpm_conductivity` (D9) and the corrected
  message there and in `require_a_velocity` (D4).
- `calculator.py`: `get_kpm_dos` and `get_kpm_ldos` set `result` (one line each).
- Module docstring of `kpm/dos.py`: the regimes paragraph (what runs under a field, what the
  spectrum above the gap is, D7's memory).
- The conductivity half of `tests/unit/test_kpm_spiral.py:478` matches the new message.
- Acceptance: F0 to F8, F13, F14 (section 7), and the harness rows of section 10 that belong to
  this stage: S1, V10 and V12 on h2c, the `nspin = 2` chain, and `h-chain-90deg-lelfield.in`.
  The Si8 row belongs to stage 2 and the spiral's to stage 3.

### Stage 2. Ultrasoft and PAW at `nspin = 1`, and spin-orbit coupling

- No new code if D1's order holds; the stage is the tests F9, F10 and the guard that the order is
  kept (F10's mutant: the term attached after `symmetrized`).
- F12, the spinor with spin-orbit coupling, or its refusal by name (D4).
- Acceptance: F9, F10, F12.

### Stage 3. The spiral

- `require_a_kpm_regime`: the `SPIRAL_LELFIELD_REFUSED` branch goes, with step 3 of D1;
  `SPIRAL_META_REFUSED` stays.
- `tests/unit/test_kpm_spiral.py:478` retargeted (section 1.3): the three traces of `c2` with
  `lelfield` run with `result=` (a stand-in result from the dense states) and meet the dense matrix,
  and without `result` they raise D2's message; the meta-GGA part stays.
- Acceptance: F11, the retargeted test, and D5's condition (the harness row at the spiral's SCF).

### Stage 4. Record (section 8), guide (section 9), notebook

---

## 6. Validation

**What the exact DOS can see, measured** (section 2.2, `review/run_a.log`). With stand-in states
that are eigenvectors of `H`, the exact DOS moments are blind to the sign and to the phase of the
term at every order: 7.0e-13 and 5.4e-13 of 366.5 for `H - H_E` and for `a -> i a`, where the PDOS
reads 1.08e-1 and 5.4e-2 of 2 and the LDOS 7.0e-4 and 3.5e-4 of 1.43. So a DOS row holds that a
term of the right size is attached, on the right channel and the right k-points (arm "dropped",
second order), and nothing about its sign, its phase or which neighbour is which. Those arms are
on the PDOS and LDOS rows, and at the SCF (V12), where `H` is not block diagonal and the DOS
reads the other sign at 6.0e-2.

**What each reference shares with the route.** The dense `matrix(ik)` shares the arrays `u` and
`a` of the term (it differs in code: `berry.matrix` against `berry.apply`). The hand-built term
shares the states, the basis layout (`planewaves.indices`, `mask`, `smooth.miller`) and the
formula with its `fact`, written a second time; it does not share the string neighbours, the
Miller gathers, `M`, the inverse or the duals. On an augmented dataset there is no hand-built
term, so V7 shares `S u` and `a` with the route and holds the wrapper and the order only. **V12
and V8 share no code of `scf/berryfield.py`**: their references are `H` at the SCF's density and
the SCF's own states. They hold that the attached term is the one the SCF converged under. The
sign of the field itself is `berryfield.py`'s own validation against `pw.x`, and this phase
inherits it.

| # | identity | cell | arm, and what it reads (measured) | measured |
|---|---|---|---|---|
| V1 | exact DOS moments of `H + H_E` against the dense `matrix(ik)` | h2c, h2c-nc, nspin 2 | `H_E` dropped 1.0e-2, 7.3e-3, 4.5e-3; ratio at twice the field 3.908, 3.924. Blind to the sign and the phase of the term (7.0e-13, 5.4e-13 on h2c) | 8.5e-13, 1.1e-12, 3.0e-13 |
| V2 | the same against a hand-built `H_E`, and the matrices elementwise | h2c, h2c-nc, hsp | for hsp both components on the up rows: 5.1e-4 on the matrix | 7.9e-13 / 7.8e-18; 1.1e-12 / 1.1e-17; 3.0e-11 / 4.3e-19 |
| V3 | PDOS moments against `|<phi|psi_n>|^2` of the dense states of `H + H_E` (along given axes on `c2`) | h2c, h2c-nc, hsp, `c2` with the field along `q` | `H_E` dropped 5.2e-2, 2.5e-2, 3.8e-5 (second order on hsp), 3.3e-1 (`z`) and 3.1e-1 (axes); on h2c the other sign 1.08e-1 and `a -> i a` 5.4e-2 | 1.5e-14, 8.6e-15, 9.3e-15, 6.8e-15, 5.6e-15 |
| V4 | LDOS moments at one point | h2c, h2c-nc, hsp | 3.4e-4, 3.3e-4, 1.1e-5 (`mu_1` nonzero); on h2c the other sign 7.0e-4 and `a -> i a` 3.5e-4 | 5.3e-15, 3.7e-15, 6.5e-16 |
| V5 | `spin_resolved` against `<psi_n|sigma|psi_n>` | h2c-nc | 8.2e-3 | 3.8e-13 |
| V6 | one term per channel | h2c, `nspin = 2` | terms exchanged 2.8e-4, 3.6e-4 | 3.0e-13, 3.2e-13 |
| V7 | `S^(-1/2) (H + H_E) S^(-1/2)` against `eigh(H + H_E, S)`; the PDOS against `|<chi|x_n>|^2` | si1-us, si1-paw | the wrapper before the term 2.97e-2; the fold forced 2.97e-2; PDOS `H_E` dropped 2.3e-2 | 2.0e-11 (the generalised count's `mu_0`), PDOS 5.4e-14, 3.0e-14 |
| V8 | **the charges below the gap against the Löwdin charges of `get_pdos()` at the SCF** (no `matrix`, no dense solve, no `berryfield.py` on the reference side) | h2c at its SCF | no `H_E`: 4.5e-2, and the field-induced split with the wrong sign (-1.47e-2 against 7.53e-2) | at `conv_thr = 1e-11`: 1.1e-6 at N = 1024, 1.5e-7 at N = 2048 and 4096; at 1e-8: 6.9e-6 to 7.0e-6 at every N (the SCF's floor) |
| V9 | the stochastic trace with the variate is unbiased under the field: 8 seeds at R = 4, N = 40, the mean of each moment within 4.5 standard errors of the exact trace (P171's form) | h2c | each seed with its own interval | measured 2.65 se at worst, mean 0.98 |
| V10 | the SCF's eigenvalues are eigenvalues of `H + T'` at the converged term | h2c at two `conv_thr` | no term: 1.8e-3 Ry at both | 3.0e-5, 4.9e-7 (the field-free floor 9.1e-7). The spinor row (h2c-nc, 3.7e-6 at 1e-10) converged **nonmagnetic**, so a magnetized spinor at its SCF is not measured: the executor's harness row on h4 (section 10) |
| V11 | each refusal fires, and fires first: no `result`, a foreign `result`, `kpoints=` any set (also with `spin_resolved=True`), a moved calculation, the unfolding, the conductivity (its own message, with no `result` and on a two-string list), unequal weights for a per-orbital trace | h2c, h2c-nc, h2c with two strings | `kpm_moments`, `chebyshev_moments`, `Calculation.at_kpoints` and `fixed_density_hamiltonians` patched to fail, so a refused call costs no move, no Hamiltonian and no recursion | |
| V12 | **at the SCF, `H + T' = P H P + Q H Q`**, `P` the projector on `result.wavefunctions`, `H` the dense fixed-density matrix with no `h.berry`: elementwise `T' + Q H P + P H Q`, and the DOS, PDOS and LDOS moments (N = 40) of the two operators | h2c at `conv_thr = 1e-8` and 1e-11 | no term: 1.07e-2 (matrix), 1.5e-2 (DOS), 6.4e-2 (PDOS), 4.3e-4 (LDOS); the other sign: 2.13e-2, 6.0e-2, 1.26e-1, 8.6e-4 | matrix 7.5e-6 and 1.6e-7; DOS 1.6e-9 and 1.1e-12 of 366.5; PDOS 8.8e-6 and 1.9e-7 of 2; LDOS 1.5e-7 and 2.9e-9 of 1.43 (`review/run_a.log`, `run_b.log`) |
| V13 | a host store gives the device store's term | h2c, `wfc_store = 'stream'`, `k_batch = 1` | | `term(host)` against `host_term`: 0.0 in `u` and in `a` (`review/run_a.log` R4); the stand-in form of F13 is **expected** |
| V14 | a spinor with spin-orbit coupling: V1 and V3 | selenium, one string, low cutoff | | **expected** (F12), or refused by name |
| V15 | the PDOS and the LDOS on a field k-set that is not a whole grid, against the dense states on the same k-points | h2c with two strings, at `(0, 0)` and `(1/2, 1/2)` | `H_E` dropped | **expected** (F14) |

---

## 7. Tests

**Fast, `tests/unit/test_kpm_lelfield.py`** (new, `pytestmark = pytest.mark.unit`,
`jax.clear_caches()` in an autouse fixture, the calculations behind `lru_cache(maxsize=2)`, the
tests ordered by cell). The cells are h2c (its input moves from the harness to `tests/data/qe/`), its
spinor and `nspin = 2` forms, h2c with two strings, the Si cube of `test_berryfield.py` (US and
PAW), selenium on one string, and the spiral at a low cutoff. Each is timed and moved to the slow
file if it is over about 5 s (`test-runs`), and a test that moves is then measured by the harness
(section 10). By the probe logs h2c builds and gives its dense states in about 7 s and one exact
trace at N = 40 in about 5 s with compilation, so the h2c tests share one module-scoped
cell; the Si cube's unfolded exact trace took 15 s and the spiral's 40 s, so those two take
N = 16, a few given start vectors (`kind="given"`) in place of the exact trace, and the lowest
cutoff that keeps the arm above 1e6 times the agreement.

**One SCF runs in the fast file**, h2c at `conv_thr = 1e-8` through the `Calculator`, in a
module-scoped fixture: 4.2 s the first time in a process with a warm kernel cache and 0.4 s the
second (`review/run_b.log`). On it `get_kpm_dos(trace="exact", n_moments=40)` took 2.2 s,
`get_kpm_pdos` 0.9 s (N = 40) and 0.6 s (N = 1024), `get_kpm_ldos` 1.1 s, `get_pdos` 0.2 s, each
without the term. **These times are with a warm kernel cache, and the fixture's 4.2 s falls on the
first test that uses it**, which then reads 6 s or more. The executor times F0a to F0d with the
term, warm and with `DEFUQUMAT_CACHE_DIR=off`, and a test over the line moves to the slow file
with its harness row (section 10). They are the only tests that go through a real `SCFResult`:
the stand-in tests below cannot see a result of another shape convention or a term that is not
the SCF's. F0e has no SCF and stays fast whatever F0a to F0d cost, so the facade mutant dies in
the fast file either way.

- F0a `test_the_facade_traces_the_scf_operator` (h2c at its SCF): V12 through
  `calc.get_kpm_dos(trace="exact", n_moments=40, control_variate=False)`, against the dense
  moments of `P H P + Q H Q` on the result's own interval. Bound 2e-8, absolute, on moments of
  scale 366.5 (measured 1.6e-9 at this `conv_thr` and 1.1e-12 at 1e-11, on an interval 5 per cent
  wider than the Lanczos one; the executor restates both on the facade's interval, and the bound
  is tied to `conv_thr = 1e-8`). Arms asserted on the
  reference side: no term above 5e-3 (1.5e-2), the other sign above 2e-2 (6.0e-2).
- F0b `test_the_attached_term_is_the_scf_fixed_point` (the same SCF): the `berry.matrix(ik)` of
  `kpm_setup(..., result=result, trace="dos")` against `-(Q H P + P H Q)`, bound 5e-5 (7.5e-6;
  1.6e-7 at 1e-11), with `max |T'|` above 5e-3 (1.07e-2) as the no-term arm.
- F0c `test_the_facade_projected_and_local_traces_at_the_scf`: `get_kpm_pdos(n_moments=40)`
  against the projected moments of `P H P + Q H Q`, bound 5e-5 of 2 (8.8e-6; 1.9e-7 at 1e-11),
  arms above 2e-2 (6.4e-2) and, for the other sign, above 5e-2 (1.26e-1); `get_kpm_ldos` at
  `(0.1, 0.2, 0.3)`, bound 1e-6 of 1.43 (1.5e-7; 2.9e-9), arms above 1e-4 (4.3e-4) and 3e-4 (8.6e-4).
- F0d `test_the_kpm_charges_are_the_loewdin_charges_under_the_field` (V8, the same SCF):
  `get_kpm_pdos(n_moments=1024).charges_at(mid-gap)` against `get_pdos().charges`, bound 5e-5
  (6.9e-6 at `conv_thr = 1e-8`, the SCF's floor at every N), the no-`H_E` arm above 1e-2 (4.5e-2,
  from a call with `with_berry_terms` patched to hand the Hamiltonians back bare), and the sign
  of the split.
- F0e `test_the_facade_hands_the_result_to_every_field_trace` (h2c, no SCF, no recursion): the
  cached ground state is a stub (`require_converged` returns it; it holds a density, a `homo` and
  stand-in `wavefunctions`), and `run_kpm_dos`, `run_kpm_pdos`, `run_kpm_ldos`,
  `run_kpm_conductivity` and `run_kpm_unfolded` are replaced on their modules by recorders (the
  facade imports each inside its method). `get_kpm_dos`, `get_kpm_pdos` and `get_kpm_ldos` pass
  `result=` the cached object; the other two pass none. Then, with the entry points restored,
  `get_kpm_dos` on the stub runs, and `run_kpm_dos` called as the facade calls it but without
  `result` raises D2's message.
- F1 `test_the_kpm_dos_carries_h_e` (h2c): V1 through `run_kpm_dos(result=stand_in)`, with the
  arm (`H_E` dropped) on the reference side and the field-doubling ratio between 3.5 and 4.5. Its
  docstring says what the row cannot see (the sign and the phase, section 6).
- F2 `test_h_e_is_the_hand_built_term` (h2c, h2c-nc): V2, the matrix elementwise.
- F3 `test_the_projected_and_local_traces_carry_h_e` (h2c): V3, V4 with three arms each on the
  reference side: `H_E` dropped, the other sign, `a -> i a`.
- F4 `test_the_spin_trace_carries_h_e` (h2c-nc): V5.
- F5 `test_each_channel_takes_its_own_term` (nspin 2): V6 with the exchanged arm.
- F6 `test_a_direct_call_without_states_is_refused` (h2c): D2's message from `run_kpm_dos`,
  `run_kpm_pdos`, `run_kpm_ldos` and `kpm_setup`, before any recursion; a result of another shape
  raises the `ValueError`; `efield = 0` runs without `result`; `kpm_setup(trace="conductivity")`
  and `(trace="unfolded")` with a result raise their trace's refusal (D1, step 2).
- F7 `test_another_k_set_a_moved_calculation_and_the_unfolding_are_refused` (h2c, h2c-nc): V11.
  `kpoints=` another set and the run's own list, on `run_kpm_dos`, on `run_kpm_dos(
  spin_resolved=True)` and on `kpm_setup`; `calculation=calculation.at_kpoints(a set of the same
  size)` with a result (D8, where D2's shape check passes); the unfolding. With `efield = 0`,
  `kpoints=` runs.
- F8 `test_the_conductivity_refuses_a_field_at_its_door` (h2c, h2c with two strings): the
  conductivity's own message, without `result`, and not "pass result=" nor "pass the whole grid".
- F9 `test_an_augmented_run_takes_h_e_inside_the_symmetrized_operator[us, paw]` (si1): V7 on given
  vectors, with both arms.
- F10 `test_the_fold_stays_off_with_h_e` (si1-us): `symmetrized(fold=True)` of `H + H_E` is unfolded,
  and the mutant order (term attached after `symmetrized`) misses by the 2.97e-2 of V7.
- F11 `test_a_spiral_with_lelfield` (`c2` with `efield_cart(3) = 0.01`, the cell of the retargeted
  test, 6 Ry): V2 (the matrix, with the up-rows control at 1.1e-1) and V3 along `z` and along given
  axes (arms 3.3e-1, 3.1e-1). Not hsp: its PDOS arm is second order (section 2.2).
- F12 `test_a_spinor_with_spin_orbit_coupling_carries_h_e` (selenium, one string of 4, low
  cutoff): V14 on given vectors with the dropped arm; or, if not measured,
  `test_spin_orbit_coupling_under_a_field_is_refused` on the refusal of D4.
- F13 `test_a_host_store_gives_the_same_term[numpy, jax]` (h2c): the stand-in result holds a
  numpy array (the streamed store's type) or a JAX one; the two attached terms agree to round-off
  and F1's identity holds for both (V13).
- F14 `test_a_field_run_traces_its_own_strings` (h2c with two strings): `run_kpm_pdos` and
  `run_kpm_ldos` run and meet the dense states on the same k-points (V15); the same list with
  unequal weights is refused by name; the DOS runs on both.

The stand-in result of F1 to F14 is a small dataclass with `wavefunctions` from the dense states
(P206's form for its axes, `test_kpm_spiral.py`). A stand-in is an invariant subspace of `H`,
which is what makes F1 blind to the sign; F0 is the test on states that are not.

**Retargeted**: `tests/unit/test_kpm_spiral.py:478` (its conductivity half in stage 1, its spiral
half in stage 3).

**Slow, written and marked, never run by the executor; listed for the user**,
`tests/regression/test_kpm_lelfield.py` (`[regression, slow]`). The computation of each is run
once by the harness at the lifted commit (section 10), and its bound comes from that log.

- S1 V8 on h2c at `conv_thr = 1e-11` and N = 2048 through the `Calculator`, bound 1e-6 (the
  measured 1.5e-7 with a margin of 7). The count is part of the bound: at N = 1024 the same run
  reads 1.1e-6. The no-`H_E` arm asserted above 1e-2.
- S2 V10 and V12's matrix row on `h-chain-90deg-lelfield.in` (the magnetized spinor at its SCF,
  **expected**), and V10 on h2c at 1e-11.
- S3 V9, the variate's unbiasedness under the field, at 8 seeds (measured 8 s here, so it may be
  fast; the executor times it).
- S4 `get_kpm_dos` and `get_kpm_pdos` of `si8-paw-lelfield.in` at its SCF end to end, with the
  timing of D7: the charges against `get_pdos()` (V8's form) and the residual
  `|(H + T') u_n - e_n S u_n|` of the SCF's states. **Expected**: no augmented check of this plan
  is at an SCF. The Si cube cannot be that cell, since its two occupied bands cut the `p` shell
  (generalised levels -0.15359, -0.15353, -0.15347 Ry at `k = 0`, `probe_augmented-us.log`).
- S5 the spiral end to end: `get_kpm_pdos()` of `h-chain-spiral-lelfield.in` at its SCF, its charges
  against `get_pdos()`'s (V8's form), **expected**: it rests on the `local` axes from a result, OPEN
  XXXVI.5's unrun path. Its harness run is the condition of D5.

---

## 8. Record entries

- **`PLAN.md`**, P207 after P206, in the form of P206: header, why (OPEN XXXVI.6, the user's option
  3), what was missing (one attachment in `kpm_setup`, `result=` on three entry points, the k-set
  recorded on the field setup, the refusals at the doors), the tables of section 3 and V1 to V15
  with the arm column, what the exact DOS cannot see, "Still refused, by name" (the conductivity
  with its reason, the unfolding, `kpoints=`, a direct call without states, unequal weights for a
  per-orbital trace, and the spinor with spin-orbit coupling or the spiral if either was not
  measured), the tests, the timing, the deliverables not done. A dated line under P167, P171 and
  P206.
- **`OPEN.md`** XXXVI.6: `[closed <date> in P207: option 3 ...]` with a fix log.
- **`OPEN.md`, one new item for the sibling, and nothing else about it** (the user's decision of
  2026-11-30, question 7 of section 12). P207 does not fix, warn or refuse on these routes: no
  change under `defuqumat/workflows/`, none in `fixed_density_hamiltonians`, none in
  `Calculation.at_kpoints`, no warning, no test that asserts their behaviour. The item says what
  was measured: `get_nscf`, `get_dos` and `get_bands` of a `lelfield` run solve `H` without `H_E`,
  1.8e-3 Ry on every level of h2c with no error (`probe_scf` logs); `get_pdos()` on the SCF's own
  states is right; `get_pdos(grid=)` goes through `run_nscf` (read, not run). It says what was not
  inventoried: every other consumer of a fixed-density Hamiltonian that does not call
  `refuse_berry_field` (the response, the real-time propagation, the ultracell and the transport
  refuse already; `get_band_projections`, the band-sum conductivity, the Wannier and topology
  workflows were not read). And it leaves the choice (attach on the run's own list, refuse
  elsewhere, or warn) to the user as a pick list.
- **`OPEN.md`, recorded follow-ups** of this phase, one line each under the fix log: the fold with
  `S^(-1/2) H_E S^(-1/2)` as a low-rank term (question 4), with the timing of D7; the term handed
  to the recursion a k-chunk at a time for a streamed store on a card (D7); the KPM supercell
  identity of a spiral with a field (question 1); the conductivity under a field, with the
  reference it needs (D4).
- **`.claude/rules/scope.md`**, the KPM bullet: "`lelfield` read from `Calculation.berry_field`"
  becomes what runs (DOS, PDOS, LDOS, `spin_resolved`, NC `nspin = 1, 2`, spinor, US/PAW at
  `nspin = 1`, the NC spiral; `H_E` built from the SCF's states and attached before the overlap;
  the run's own k-points only, the k-set recorded on the field setup) and what is refused.
- **`notes/INCOMPATIBILITIES.md`**: a dated line in "Closed since the notes were written", and under
  I85 for the spiral.
- **`README.md`**: the KPM bullets, one clause on the field; the feature table ticks unchanged (no
  reference code has a KPM).
- **Notebook**: one cell in `notebooks/60_kpm_density_of_states.ipynb` or in the electric-field
  notebook: the KPM PDOS of h2c at `efield = 0` and at 0.01, the two orbitals' curves splitting, and
  the charges against `get_pdos()`. One figure, under ten minutes.
- **This file**: the measured numbers in place of the expected ones, and a fix log.

## 9. Guide text for the coordinator to apply

- `docs/guide/dos.md`, the table of limits. There is no row for a KPM trace of a plain `lelfield`
  run today; the only row that names the field is `:785`, "A KPM trace of an ultrasoft or PAW spin
  spiral, or of a spiral with `lelfield` or a meta-GGA". If stage 3 is merged that row loses
  "`lelfield` or". The new row:
  > | A KPM trace of a run with `lelfield` | Works for the DOS, PDOS, LDOS and the spin DOS | The field's term `H_E` is built from the SCF's own states and added to the Hamiltonian. Below the gap the curves are of the polarized crystal. Above the gap they are the bands of `H` in the space orthogonal to the polarized occupied states, as the SCF gives its empty bands under a field: the field does not act on the empty states themselves. The trace runs on the k-points of the SCF only, so `kpoints=` gives an error. A call below the `Calculator` passes `result=`. The conductivity and the unfolding give an error. |
- `docs/guide/electric-field.md`, the "Limits" note of `lelfield`: one sentence that the KPM traces
  carry the field. A second sentence, that `get_nscf`, `get_dos` and `get_bands` do not, is for
  the coordinator and the user to decide: the user's decision of 2026-11-30 is about the code, and
  the executor does not write it.

## 10. Rules for the executor

- Start from branch `kpm-lelfield` once this file is reviewed. Read `CLAUDE.md`,
  `.claude/rules/scope.md`, `.claude/skills/trap-check/traps.md`; `lift-a-refusal` is the procedure.
- **The sibling is one OPEN item and nothing else** (the user, 2026-11-30): the executor writes
  the item of section 8 and changes nothing about `get_nscf`, `get_dos`, `get_bands` or
  `get_pdos(grid=)`, in code, in a warning, in a test or in the guide.
- **Every new test fails with its change reverted** (a worktree of `7f80e6df`), and each wiring
  mutant dies in a fast test: the term not attached (F0a, F1, F3), attached after `symmetrized`
  (F10), the channels' terms exchanged (F5), the term from `result.wavefunctions[0]` for every
  channel (F5), the fold forced on (F10), the spiral's gather on the up rows (F11, on the
  reference side), each refusal removed (F6 to F8), `get_kpm_dos` or `get_kpm_ldos` not passing
  `result` (F0e, which has no SCF and stays fast; also F0a and F0c, where the call then
  raises), the term with the other sign (F0a to F0c, F3), the term built from the empty bands'
  rows or from all `nbnd` rows in place of the occupied block (F0b), the `kpoints=` refusal left only in `kpm_setup` (F7, the `spin_resolved` call), the k-set
  comparison of D8 removed (F7, the moved calculation), the host branch returning the term of
  another channel or of no states (F13), the field refusal of the conductivity left after
  `kpm_setup` (F8).
- **Each slow test's computation is run once by a harness at the lifted commit**, through the
  entry point as a user calls it, with no patch and no bypass, and its log is committed under
  `kpm-lelfield-harness/`. P206 left this undone (OPEN XXXVI.5: the harness mode was written and
  not run). The rows: S1 and S2 on h2c; V10 and V12's matrix row on `h-chain-90deg-lelfield.in`
  at 8 Ry (the magnetized spinor; the planner's h2c-nc run converged nonmagnetic); S4's two
  numbers on `si8-us-lelfield.in` or `si8-paw-lelfield.in` at the lowest cutoff where the SCF
  converges; S5 on the spiral (D5's condition); the `nspin = 2` chain at its SCF, V12's matrix row
  per channel. Each is light (one Python, 4 GB); a row that does not fit is recorded as not
  measured, with what stopped it.
- The traps that bind: "a confirming number counts only if the alternative would have read
  differently" (the exact DOS on eigenvector stand-ins cannot read the sign or the phase of the
  term at any order, its `mu_0` and `mu_1` cannot read the term at all, and its dropped arm is
  second order: carry a PDOS or LDOS row with the sign arm, and F0); "a method that could not have
  returned a surprise proves nothing" (a reference that shares `u` and `a` with the route says
  nothing about them); "a check whose null result cannot be told from a pass"; "inherit a refusal
  only after checking which machine it belongs to" (the conductivity's refusal is about the empty
  states, not about a velocity of `H_E`); "a test asserting a tolerance its own `conv_thr` does
  not deliver" (F0's bounds are tied to `conv_thr = 1e-8`, S1's to 1e-11 and to N = 2048);
  `np.asarray` on a differentiated path (the device branch of D3 hands `result.wavefunctions` to
  `term` as it is), no dtype literal (the term takes the states' dtype, checked against the
  Hamiltonian's), `map_k` for the k walk (`with_berry_terms` walks no k itself; `_augment` and the
  recursion already use it), and the term passed as part of the Hamiltonian pytree, never closed
  over by an eager loop.
- One Python at a time here through `py1.sh`, 4 GB, `PYTHONPATH=<worktree>`, print
  `defuqumat.__file__`. Slow tests are written and marked, never run. No push, no merge.
- Physics code and test bounds written by Opus are read a second time by Fable before the record.

## 11. Questions for the Fable review

Each with the options and what each changes in the calculation; the recommendation is the
planner's.

1. **The spiral with `lelfield`: lift on the dense identity, or wait for a supercell identity?**
   (a) Lift now (D5): the spiral's KPM trace with `H_E` meets the dense spiral matrix and a
   hand-built term whose per-component gather is its own, to 3.0e-11 (DOS) and 9.3e-15 (PDOS) with
   the field across the chain, and 6.8e-15 and 5.6e-15 (PDOS along `z` and along given axes) with the
   field along `q` on `c2`; the I85 control misses the matrix by 5.1e-4 and 1.1e-1; the SCF-level supercell identity of I85 (8.3e-12 Ry
   in `E(E) - E(0)`) already holds the term itself. (b) Lift, plus a slow KPM supercell identity: the
   spiral's PDOS moments with `H_E` against the 90-degree supercell's with its own `H_E`, at one set
   of states (the spiral's unfolded and turned, the supercell's term built from them); this checks
   that the strings of the two cells give the same operator, which (a) assumes from I85. (c) Keep
   refused. Recommended: (a), with (b) as a slow test if its states can be unfolded cheaply. In all
   three the default `local` axes of a spiral's KPM PDOS taken from an SCF result stay unmeasured
   (OPEN XXXVI.5); with the field that path also builds the term from the same result, so S5 measures
   both at once or neither.
2. **The two-string lists of the Si8 US and PAW inputs** are not whole grids, so the PDOS, the LDOS
   and `spin_resolved` raise `whole_grid_calculation`'s `ValueError`, whose advice ("pass the whole
   grid as kpoints") a field run cannot follow (D4 refuses another k-set). (a) Keep the error, with a
   field-specific sentence: "a run with lelfield traces its own strings; for a per-orbital trace they
   must cover a whole grid". (b) Accept a field run's own list as it is: it is `nosym` by force (B8),
   so it cannot be a symmetry wedge, and a list with unequal weights is still caught by
   `is_reduced`; the trace is then the sampling the SCF itself used, as `get_pdos()` on the SCF's
   states is. (c) Refuse every per-orbital trace on a list that is not a grid, by name. (b) changes
   which k-points a PDOS sums over (the strings, not a mesh), and is what `get_pdos()` already does
   for the same run. Recommended: (b), with the weights test kept.
3. **Where the term comes from.** (a) Rebuilt from `result.wavefunctions` (D3; equal to the loop's
   last term to 5.5e-11 of 1.1e-2 at `conv_thr = 1e-11`). (b) The loop's last term stored on
   `SCFResult` (exact by construction; one more field on the result and `2 nk nocc npol npwx` held
   for the life of the result). (c) Also an explicit `berry_terms=` argument for a caller with states
   and no result. Recommended: (a); (c) only if a consumer asks.
4. **The fold with `H_E` on an augmented run.** (a) Unfolded, as `_foldable` already chooses
   (measured right; slower by the fold's factor, to be timed). (b) The fold plus `S^(-1/2) H_E
   S^(-1/2)` added as an explicit low-rank term (`H_E` has rank `2 nocc` per k, and the wrapper holds
   `U` and `M^(-1/2) - 1`), which keeps the fold's speed and needs its own identity and arm.
   Recommended: (a) in this phase, (b) recorded with the timing that would justify it.
5. **`kpoints=` equal to the run's own list.** (a) Run it (the moved calculation's `berry_field` is
   still true, D4). (b) Refuse every `kpoints=` under a field, which is simpler and loses nothing a
   caller needs. Recommended: (b) if the equality test needs a tolerance on coordinates, else (a).
6. **The DOS check's strength.** The DOS arm is second order and its first two moments are blind
   (section 2.2). (a) Keep the DOS rows at `efield = 0.01` on h2c, where the arm is 1e10 above the
   agreement, beside the PDOS and LDOS rows. (b) Drop the DOS identity from the fast set and keep only
   the first-order traces. Recommended: (a), asserting on the moment order of the largest arm.
7. **The sibling** (`get_nscf`, `get_dos`, `get_bands` drop `H_E`, 1.8e-3 Ry on h2c): is a new OPEN
   item with a pick list for the user right, or should this phase at least warn there? (a) A new item
   only (this phase stays inside `kpm/`). (b) A warning in `fixed_density_hamiltonians` under an
   active field, now. (c) A refusal there, now. (b) and (c) change user-visible behaviour of three
   validated workflows, so the plan leaves them to the user. Recommended: (a).

---

## 12. The questions, as the Fable review decided them (2026-11-30)

Questions 1 to 6 are the reviewer's. Question 7 is the user's, relayed by the coordinator on
2026-11-30.

1. **The spiral with `lelfield` is lifted on the dense identity, option (a), with one
   condition.** The term on a spiral is I85's and the recursion on a spiral is P206's; what this
   phase adds is their sum in `apply`, and that is what the dense matrix and the hand-built term
   hold, with the field across and along `q` and the up-rows control at 5.1e-4 and 1.1e-1. A KPM
   supercell identity, option (b), would check I85's strings again and not the attachment, so it
   is not required and is recorded as not done. The condition is the path nobody ran: the default
   `local` axes from an SCF result, where the same result also gives the term. The executor runs
   S5's computation in a harness at the lifted commit; if it does not read the SCF's floor or
   does not fit, stage 3 is not merged and the spiral stays refused (D5).
2. **A field run's own k-list is accepted as it is, option (b)**, for the PDOS, the LDOS and the
   spin DOS. The reason is the identity itself: the KPM charges equal the Löwdin charges of
   `get_pdos()` only on the k-points of the SCF, the list is `nosym` by force, and no other k-set
   has a term. A list with unequal weights is refused by name. The branch goes into
   `whole_grid_calculation`, since its three callers run it before `kpm_setup` (D4).
3. **The term is rebuilt from `result.wavefunctions`, option (a).** It is the SCF's operator to
   7.5e-6 at `conv_thr = 1e-8` and 1.6e-7 at 1e-11 of 1.07e-2, measured against `-(Q H P + P H Q)`
   with no code of `berryfield.py` (V12). Nothing is stored on `SCFResult`, and there is no
   `berry_terms=` argument: `result` is read for `.wavefunctions` only, which serves a caller
   with states and no result (D2).
4. **The fold stays off under a field, option (a).** The low-rank form (b) is recorded with the
   timing that would justify it (section 8).
5. **Every `kpoints=` is refused under an active field, option (b)**, the run's own list
   included, at the door of `run_kpm_dos` and in `kpm_setup`. An equality test on coordinates is
   still needed, but in one place and for another reason: the k-set recorded on the field setup
   (D8) is what sees a moved calculation handed in directly, which no `kpoints=` test can.
6. **The DOS rows stay, option (a), with what they hold stated.** On eigenvector stand-ins the
   exact DOS cannot read the sign or the phase of the term at any order (7.0e-13 and 5.4e-13 of
   366.5, where the PDOS reads 1.08e-1 and 5.4e-2). So the DOS rows hold "a term of the right
   size, on the right channel and k-points", the sign arms go on the PDOS and LDOS rows (F3), and
   the fast file gains F0, four tests at an SCF through the facade against `P H P + Q H Q`, where
   the DOS does read the other sign (6.0e-2), and one wiring test with no SCF. Stand-in states turned out of the eigenbasis do not
   help on h2c: the dropped arm stays second order (ratio 3.936) and the sign arm reads 1.3e-5.
7. **The sibling: a new OPEN item only (the user's decision, 2026-11-30).** P207 does not fix,
   warn or refuse on `get_nscf`, `get_dos`, `get_bands` or `get_pdos(grid=)`. The executor writes
   the OPEN item of section 8 and nothing else about it (section 10). This is option (a) of the
   question, which was also the planner's recommendation.

## 13. The review of 2026-11-30, and what it changed

A Fable agent reviewed the plan at `d23393d6` against the code, and said the design holds and
the plan is ready for an executor after the changes below, all applied in sections 2 and 4 to 10.
Its two scripts and logs are in `kpm-lelfield-harness/review/` (`run_a.py`, `run_b.py`, `.log`),
run through `tools/local/py1.sh` with `PYTHONPATH` the worktree.

**What it measured, by machinery of its own** (h2c).

- `run_a.py` R1: with the plan's stand-in states (dense eigenvectors of `H`) the dense DOS
  moments of `H - T` and of `H + T_phi` (`a -> i a`) meet those of `H + T` to 7.0e-13 and 5.4e-13
  of 366.5. The PDOS moments read 1.08e-1 and 5.4e-2 of 2, the LDOS 7.0e-4 and 3.5e-4 of 1.43
  (dropped: 1.0e-2, 5.4e-2, 3.5e-4).
- R2: stand-in states with the occupied band mixed with the first empty one (angle 0.3): the
  engine still meets the dense matrix (6.8e-13); the DOS arm "dropped" is 9.1e-3 with a ratio of
  3.936 at twice the field, and the sign arm is 1.3e-5.
- R3: at the SCF, `|T' + Q H P + P H Q|` is 7.5e-6 (`conv_thr = 1e-8`) and 1.6e-7 (1e-11) of
  1.07e-2, and the DOS moments of `P H P + Q H Q` meet those of `H + T'` to 1.6e-9 and 1.1e-12 of
  366.5; no term 1.5e-2, the other sign 6.0e-2.
- R4: after an SCF with `wfc_store = 'stream'`, `k_batch = 1`, `result.wavefunctions` is a numpy
  array `(1, 4, 4, 196)`; `term()` takes it, and equals `host_term` to 0.0 in `u` and `a`.
- `run_b.py` B1: at the same SCFs the PDOS moments of the two operators differ by 8.8e-6 and
  1.9e-7 of 2 (no term 6.4e-2, the other sign 1.26e-1), the LDOS by 1.5e-7 and 2.9e-9 of 1.43
  (4.3e-4, 8.6e-4). B2: the SCF takes 4.2 s the first time in a process and 0.4 s the second, and
  today's `get_kpm_dos(trace="exact", n_moments=40)` 2.2 s, `get_kpm_pdos` 0.9 s and 0.6 s
  (N = 1024), `get_kpm_ldos` 1.1 s, `get_pdos` 0.2 s, with a warm kernel cache.

**The findings, ranked, each with the change it required.**

*A plan that would have given a wrong message or kept a silent path.*

1. **The conductivity would have asked for `result=`** (K16). `kpm/conductivity.py:783-789`
   calls `whole_grid_calculation`, then `kpm_setup`, then `require_a_velocity`. With D1 and D2
   inside `kpm_setup`, a field run stops on "pass result=scf_result (Calculator.get_kpm_* does)"
   on an entry point with no `result`, which `Calculator.get_kpm_conductivity`
   (`calculator.py:1251-1277`) cannot pass; on the two-string lists it stops even earlier, on
   "pass the whole grid as kpoints". F8 and the conductivity half of `test_kpm_spiral.py:503`
   would have read the wrong message. Change: the field refusal at the door (D9), F8 rewritten.
2. **`spin_resolved=True` with `kpoints=` bypassed the planned refusal** (K17).
   `kpm/dos.py:485-486` calls `_on_the_whole_grid`, which moves the calculation with
   `at_kpoints` (`:652-653`) and returns `kpoints=None` (`:659`), so a refusal placed in
   `kpm_setup` at `:556` never sees the set, and D2's `shape[1] == nk` passes any set of the same
   size: the old strings and gathers on new spheres, with no error. Change: the `kpoints=`
   refusal at the door of `run_kpm_dos` before `:477` (D9), and D8.
3. **A moved calculation handed in directly has no guard** (K19).
   `calculation=calc.at_kpoints(other)` carries the old `berry_field` (`scf/driver.py:4588`, a
   `copy.copy`), and there is no `kpoints=` argument to refuse. Change: `BerryFieldSetup.kcrystal`
   recorded in `build` (`scf/berryfield.py:336`) and compared in `require_field_states` (D8, F7).
   One guard then covers items 2 and 3 and the unfolding, whatever route moved the calculation.
4. **Question 2 could not be placed where the plan implied** (K18). `whole_grid_calculation`
   runs before `kpm_setup` in all three callers (`kpm/traces.py:226`, `kpm/dos.py:658`,
   `kpm/conductivity.py:783`), so a decision taken inside the attachment helper comes after the
   `ValueError`. Change: the field branch inside `whole_grid_calculation` (D4, F14, V15).
5. **`kpm_setup` did not fail closed by trace** (K20). A direct `kpm_setup(trace=
   "conductivity")` or `("unfolded")` with a result would attach the term and return. Change:
   `FIELD_TRACES`, step 2 of D1, F6.
6. **A refused call built the potential first.** D1 put every check after
   `fixed_density_hamiltonians`. Change: `require_field_states` before it and `with_berry_terms`
   after it (D1), and V11 patches `fixed_density_hamiltonians` and `at_kpoints` to fail.
7. **Stage 1 would have broken a green test.** With D2's refusal ahead of
   `require_a_kpm_regime`, the spiral calls of `test_kpm_spiral.py:499` (no `result`) read "pass
   result=" in stages 1 and 2. Change: step 3 of D1, removed in stage 3.

*The identity.*

8. **The exact DOS identity of the fast tests is blind to the sign and the phase of the term at
   every order**, not only weak at second order. Since `<u|a> = 0`, `H_E` has only
   occupied-empty blocks; the stand-in `u` spans an invariant subspace of `H`, so
   `(P - Q)(H + H_E)(P - Q) = H - H_E` and the two spectra are equal (R1). The mutants "the other
   sign", "`e+` and `e-` exchanged" and "a wrong phase of `fact`" would have passed F1, V1 and the
   DOS half of every row. Change: section 2.2, the first paragraph of section 6, the sign and
   phase arms on F3, and F0.
9. **No fast test went through the facade or a real `SCFResult`**, and S1 was placed by a time
   the review did not reproduce. The plan gave 15 to 30 s for S1; the SCF of h2c is 4.2 s and one
   KPM PDOS 0.6 to 0.9 s (B2). The mutant "`get_kpm_dos` does not pass `result`" died nowhere
   fast, and the claim "the term rebuilt from the result is the converged one" rested on the
   planner's probes alone. Change: F0a to F0d on one module-scoped SCF, with the reference of
   item 10, and F0e, a wiring test with no SCF, since the fixture's 4.2 s (warm) may put the
   first of F0a to F0d over the line; S1 keeps the tight row.
10. **A reference with no code of `berryfield.py`.** At the SCF's fixed point
    `H_E u_n = a_n = -Q H u_n`, so `H + H_E = P H P + Q H Q` (section 2.1). The hand-built term
    writes the same formula and the same `fact` a second time; this reference needs `H` and the
    states only. Change: V12 and F0a to F0c, with bounds from R3 and B1 at two `conv_thr`.
11. **What each reference shares is now stated** (section 6): `matrix(ik)` shares `u` and `a`;
    the hand-built term shares the formula; V7 has no hand-built term at all; V8 and V12 hold the
    attachment against the SCF, and the sign of the field itself is inherited from
    `berryfield.py`'s validation against `pw.x`.
12. **S1's bound did not say its moment count.** At `conv_thr = 1e-11` the measured gap is
    1.1e-6 at N = 1024 and 1.5e-7 at N = 2048 (`probe_charges.log`), so the bound of 1e-6 fails
    at the smaller count. Change: S1 fixes N = 2048; F0d uses N = 1024 at 1e-8, where the SCF's
    floor (6.9e-6) is above the kernel's.

*The physics.*

13. **What the spectrum above the gap is** was not said. At the fixed point the empty block of
    `H + H_E` is `Q H Q`: the field acts on the empty states only by keeping them orthogonal to
    the polarized occupied ones. The sentence "the curves are of the polarized crystal" is true
    below the gap. Change: section 2.1, the guide row of section 9, the module docstring
    (stage 1).
14. **The reason of the conductivity refusal was not the right one.** "`dH_E/dk` is not
    defined, since off the string there are no neighbours" fails on its own terms: along `gdir`
    and between strings `H_E` exists at the neighbouring mesh points, so a finite difference
    exists. And it names the wrong missing term: `E . r` commutes with `r`, so the field adds no
    velocity, and the code's velocity (`kpm/conductivity.py:185-221`, a `jvp` in the kinetic
    term, the projectors and the Hubbard term) would not differentiate `h.berry` anyway. What is
    missing is on the side of the states (item 13) and a reference. The refusal stays. Change:
    section 2.3 and the message of D4.
15. **The term at the fixed point, the augmented `H_E` and the spiral** were checked and stand:
    the gauge argument of section 2.1 is right; `Tr[S^-1 H_E] = 2 Re sum <u_n|a_n> = 0` on an
    augmented dataset as well, so `mu_1` is blind there too; D1's order is what puts `H_E` inside
    `S^(-1/2) . S^(-1/2)`; the spiral's term is indexed by `ik` in `0 .. nk - 1` in
    `SpinorHamiltonian._applied` (`hamiltonian/noncollinear.py:305-306`).

*Coverage.*

16. **The host store is live and had no test** (K21, R4). A streamed SCF hands back a numpy
    array (`batching.py:1266-1281` returns an unsharded array untouched), so D3's host branch
    runs on a CPU with `wfc_store = 'stream'`, and no fast test or mutant reached it. Change: D3
    (use `is_host_store`), F13, V13.
17. **A norm-conserving spinor with spin-orbit coupling was in no probe** (K22), while B7
    admits it and `se-trigonal-soc-lelfield.in` is committed. Change: F12 and V14, or a refusal
    by name (D4).
18. **A magnetized spinor at its SCF is not measured.** The planner's h2c-nc SCF converged
    nonmagnetic (section 3), and the h4 SCF probe of `runall.sh` has no log. Change: V10's row
    says so, S2, and the harness row of section 10.
19. **No augmented check is at an SCF**, and the Si cube cannot be the cell for one: its two
    occupied bands cut the `p` shell (-0.15359, -0.15353, -0.15347 Ry at `k = 0`). Change: S4
    says so, and the harness row on a committed Si8 input.
20. **D7's "not a new scale" is false for a streamed store on a card**, where the SCF held
    `k_batch` rows of the term and the KPM holds `nk`. Change: D7, and a follow-up in section 8.
21. **The slow tests' computations were not required to run anywhere.** `lift-a-refusal`
    step 5 asks for a harness run of each, and P206 left it undone (OPEN XXXVI.5). Change:
    section 10.
22. **The guide row the plan edits does not exist**; the one row that names the field is
    `docs/guide/dos.md:785`. Change: section 9.
23. **The sibling's inventory is four routes of more.** Every consumer of a fixed-density
    Hamiltonian that does not call `refuse_berry_field` is a candidate, and they were not read.
    Change: the OPEN item says which were measured and which were not read (section 8). No code.

*Checked, with nothing to change.* `with_berry_terms` and the JAX rules: `term()` is `jnp`
throughout and takes the store as it is; the term's arrays are leaves of the Hamiltonian pytree,
and `chebyshev_moments`, `lanczos_coefficients`, `ritz_pairs` and `spin_moments` take the
Hamiltonian as an argument (`kpm/moments.py:104`, `kpm/bounds.py:44`, `kpm/control.py:96`,
`kpm/moments.py:183`), so nothing is closed over and one new program is compiled per regime; the
k walk is `map_k` with the global `ik` (`BerryTerm._at`, `rows = None`), measured at
`k_batch = 1` by the planner (2.8e-14); the dtype is double in every admitted run, since
`band_precision` refuses a Berry field (`scf/driver.py:3438-3439`); every `Calculation` with
`lelfield` has passed `require_a_berry_field_regime` in its constructor (`scf/driver.py:3345-3347`),
so the KPM meets no regime the SCF refuses; outside `defuqumat/kpm/` only `calculator.py` calls
`kpm_setup` or a `run_kpm_*` entry point (`grep` over `defuqumat/`; `magnetic/peierls.py:39`
names `kpm.moments.recursion` in a docstring, for a Wannier tight-binding torus that has no
`lelfield`). Of `traps.md`, the entry "a loop over a closure, called outside any `jit`, compiles
again at every call" names the Berry-phase string loop as a past site: `term` and `host_term`
go through the module-level `_duals` and `_augment`, with the states as arguments, so a KPM
call adds no eager loop. The other traps were checked against the list in `CLAUDE.md`.

## 14. Fix log (the executor, 2026-11-30)

Commits on `kpm-lelfield`: `30c5d98a` stage 1, `ca83ed1c` stage 2, `64eab681` stage 3 (the spiral
lifted), `15847cf4` (refused again, on a misread number), `af7577af` (lifted again), and the record
commit after them. Harness: `kpm-lelfield-harness/exec_*.py` with their logs; the Fable read's
probes are `kpm-lelfield-harness/review-exec/`.

**Stage 1, as planned (D1 to D4, D8, D9), plus one field.** `kpm/dos.py`: `FIELD_TRACES`,
`field_is_active` (the calculation's setup, or `System.berry_field[2]` at a door with no
calculation), `require_field_states` (before `fixed_density_hamiltonians`: the trace, the spiral
in stages 1 and 2, `kcrystal`, `result`, the shape) and `with_berry_terms` (after it, before
`symmetrized`; `term` on a device store, `host_term` and one whole `BerryTerm` on a host store; the
dtype checked, not cast). The `kpoints=` refusal is at the door of `run_kpm_dos` and in `kpm_setup`,
both before `threaded_calculation` and any constructor. `whole_grid_calculation` returns a field
run's strings as they are and refuses unequal weights; the conductivity and the unfolding refuse at
their doors; `get_kpm_dos` and `get_kpm_ldos` pass `result`. `BerryFieldSetup.kcrystal` is set in
`build`. **Added after the Fable read**: `BerryFieldSetup.spiral_q` and a check of it and of
`|a_gdir|` against the calculation (`FIELD_MOVED_REFUSED`), since `at_spiral_q`, `at_cell` and
`at_strain` keep the setup and the k-set (the reviewer: the kept setup's term misses the hand-built
one on a moved spiral basis by 5.9e-2 of 4.7e-2, and it passed `kcrystal`).

**The numbers** are `PLAN.md` P207's table. The ones that share no code of `scf/berryfield.py`: at
h2c's SCF, `H + T' = P H P + Q H Q` to 7.5e-6 (`conv_thr = 1e-8`) and 1.6e-7 (1e-11) of 1.07e-2, the
DOS, PDOS and LDOS of the facade against it to 1.5e-9, 8.8e-6 and 1.5e-7 at 1e-8, and the KPM
charges against `get_pdos()` to 6.9e-6 at 1e-8 (N = 1024) and 1.5e-7 at 1e-11 (N = 2048), with no
`H_E` 4.5e-2 and the split of the wrong sign. These reproduce the planner's numbers at the lifted
commit, with no patch (`exec_scf_rows-h2c-*.log`).

**Stage 2.** No code. The PDOS of the Si cube (US, PAW) at 8 Ry and N = 16 meets `eigh(H + H_E, S)`
to 1.9e-14 and 1.4e-14 (dropped 2.9e-3); the fold forced on equals the term dropped to 3.0e-14 and
misses by 3.4e-3. **F12 was measured**, so spin-orbit coupling stays admitted: trigonal selenium on
one string at 6 Ry (18 occupied spinor bands), the term against the hand-built one 2.3e-18 of
2.1e-3, the exact DOS 2.3e-13 (dropped 1.1e-3), the LDOS 2.4e-16 with its three arms (8.2e-5,
1.6e-4, 7.9e-5). The SG15 dataset has no `PP_CHI`, so the first-order row is the LDOS, not the
PDOS. S4 at an SCF: `si8-paw-lelfield.in` at 12/96 Ry, residual 7.9e-6 (no term 3.8e-3), charges
per atom 3.2e-5 at N = 4096 (no `H_E` 1.3e-3); the unfolded trace costs 1.41x the folded one.

**Stage 3, and the number that was misread.** D5's harness (`exec_spiral.py`) first compared the
KPM `z` charges, shape `(1, 2)`, with the reference, `(2, 1)`; numpy broadcast them, and the 7e-6
"at both `conv_thr`" and 4.5e-5 "with no field" were the up/down split of the orbital. On those
numbers `15847cf4` restored `SPIRAL_LELFIELD_REFUSED` with them in its message. The Fable read found
the broadcast (`review-exec/probe_c*.log`); the harness now puts the columns on rows by `s_z` and
asserts the shapes (`exec_spiral-*.log`, the old logs kept as `*-broadcast.log`). Read correctly,
at `conv_thr = 1e-11` and N = 1024, 2048, 4096: `z` 7.7e-7, 3.8e-7, 2.6e-7 against 3.4e-6, 3.0e-6,
2.9e-6 with no `H_E`; local 1.2e-5, 5.9e-7, 1.9e-6 against 1.2e-5, 6.6e-6, 8.0e-6; at 1e-8 the local
row is the SCF's floor (5.8e-6 to 7.2e-6, the reference itself moving by 7.1e-6). So D5 holds and
`af7577af` lifts the spiral again. **The arm is thin** (the field across the chain moves the on-axis
charge at second order, 4x to 11x), and what holds the spiral at its SCF strongly is V12 (5.6e-7
against the I85 control's 4.1e-4, of 5.0e-4) and, in the reviewer's probe, the occupied state
against the dense eigenvector (9.5e-11 with `T'`, 6.9e-6 without). A cell with a first-order arm at
an SCF (`c2` with the field along `q`) was not run. **This is the decision most open to the
coordinator**: keeping the spiral refused is `git revert af7577af` plus the record.

**The review's other findings, and what was done.** F0's bounds had a margin of 1.5 to 2.5 at the
worst stop `conv_thr = 1e-8` admits (seven `mixing_beta`, `review-exec/probe_a.log`): loosened to
5e-8, 1e-4, 1e-4, 2e-6 and 1e-4, all far below their arms; S1 to 2e-6 and S2's h2c row to 2e-6 by
the same scaling (arithmetic, not measured at 1e-11). V10 over all bands read the top empty band
(1.1e-4 with and without the term on the spiral): V10 is now on the occupied bands
(`exec_scf_rows-*-occ.log`), and on the magnetized spinor (3.1e-6 against 6.9e-6) its arm is too
thin to assert, so V12 holds that row. S5's local bound sits on a crossing: 5e-6 with no arm, the
`z` row and V12 with the I85 control asserted. F12's arms are absolute floors. Not done: a test of
`spin_resolved=True` on strings of unequal weights (refused by name before any build, measured by
the reviewer); spin-orbit coupling and an ultrasoft dataset at an SCF.

**Departures from the plan.** (1) F9, F12, the axes/DOS/LDOS half of F11, S3 (V9, 16 s) are slow
tests, each over 5 s; their computations are in `exec_numbers*.log` and `exec_v9.log`. (2) F10
stays fast at 7.5 to 8.8 s warm: it is the one fast test where the two fold mutants die. (3) The
magnetized spinor at an SCF is `h-chain-90deg-lelfield.in` at 12 Ry (3.71 bohr magnetons): at 8 Ry
it converges nonmagnetic. (4) The revert check ran the new fast file in a scratch worktree of
`90effbd9` (the same code as `7f80e6df`): 21 of 22 fail, the one that passes asserts that nothing
changes at `efield = 0`. (5) The S4 cell is PAW only. (6) The notebook section uses
`Calculator.from_keywords` with `efield_cart` on an automatic 1x1x4 grid, and the zero-field chain
without `lelfield` (an automatic grid with a zero field is refused by the builder).
