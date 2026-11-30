# The KPM traces of a run with `lelfield`: inventory and plan (2026-11-30, branch `kpm-lelfield` from `9a0416fb`)

**Status: inventory, probes and plan, no code in `defuqumat/` or `tests/`. Not reviewed: the plan
goes to a Fable reviewer before any code (section 11 holds the questions).** This is `OPEN.md` Part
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

Sections: 1 inventory, 2 the physics, 3 what the probes measured, 4 decisions, 5 stages,
6 validation, 7 tests, 8 record entries, 9 guide text, 10 rules for the executor, 11 questions for
the Fable review.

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

So **a DOS check of the attachment is weak by construction**: its arm is second order and its first
two moments are blind. The checks that discriminate are the PDOS and the LDOS, and a DOS check counts
only at a field and a moment order where the arm is many orders above round-off (section 6).

### 2.3 What each trace needs

- **The DOS, the PDOS, the LDOS and `spin_resolved`** apply `H` and read the result. With `h.berry`
  set, `apply` and `matrix` both carry `H_E` (B5, B6), the chunked k walk reads `u[ik]` and `a[ik]`
  by the global index (K13), and the control variate's Ritz pairs are of `H + H_E`. So the whole
  lift is to build the term once from the SCF's states and attach it in `kpm_setup`.
- **The conductivity** needs `v = dH/dk` at one `k`. `H_E(k)` is built from the occupied states at
  `k +- dk` on a discrete string, with `dk = b_gdir / nppstr` fixed by the mesh, so `dH_E/dk` is not
  defined: moving `k` by an infinitesimal step moves it off the string, where there are no
  neighbours. The missing term is the velocity of the field term, which would need the states of a
  string through every `k + dk'`. It stays refused (K8).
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

**D1. The term is built once, in `kpm_setup`, from the SCF's own states, and attached before
`symmetrized`.** After `fixed_density_hamiltonians`, when `calculation.berry_field` is active:
`h_s = eqx.tree_at(lambda h: h.berry, h_s, berry_field.term(result.wavefunctions, s, calculation),
is_leaf=lambda x: x is None)` for each channel `s`, exactly the SCF loop's attachment
(`scf/driver.py:10117-10124`). Before `symmetrized`, so an augmented run's wrapper is
`S^(-1/2) (H + H_E) S^(-1/2)`; `_foldable` already sends it to the unfolded apply (K14, measured). A
new helper `with_berry_terms(calculation, hamiltonians, result, trace)` in `kpm/dos.py` holds it, so
`kpm_setup` gains one call and one keyword. `efield = 0` (an inactive field) attaches nothing, as the
SCF loop does.

**D2. The states come from `result=`**, the `SCFResult`, on `run_kpm_dos`, `run_kpm_pdos` (it has
`result=` already, for a spiral's axes), `run_kpm_ldos` and `kpm_setup`. `Calculator.get_kpm_dos` and
`get_kpm_ldos` gain `options.setdefault("result", result)`, the line `get_kpm_pdos` already has. **A
direct call under an active field without `result` is refused by name**, before any recursion:

> the KPM traces of a run with lelfield carry the field's term H_E, which is built from the SCF's
> occupied states on the strings: pass result=scf_result (Calculator.get_kpm_* does). The spectrum
> without the field's term is a different operator; for the zero-field spectrum run with efield = 0

The check that `result` belongs to the calculation: `result.wavefunctions.shape[1] == nk` and the
occupied count `berry_field.occupied(s)` within `nbnd`, else a `ValueError` naming both.

**D3. The term is the converged one, rebuilt from `result.wavefunctions`.** `T'` (rebuilt) and
`T_last` (the loop's last) agree to 5.5e-11 of 1.1e-2 at `conv_thr = 1e-11` and 1.1e-8 at 1e-8, and
both reproduce the SCF's eigenvalues to its own floor (4.9e-7 and 3.0e-5 Ry, section 3). So no term
is stored on `SCFResult`. A streamed store (`result.wavefunctions` a host array) takes
`host_term` and one whole `BerryTerm(u, a)` on the device (no `rows`), since the KPM walks the global
`ik`; an augmented or spin-orbit host store is refused there already (B3), and the SCF never
produces one (B3, B7).

**D4. Each trace.**

- **DOS** (exact, stochastic, the variate): in. The variate's Ritz pairs are of `H + H_E` (it applies
  the same Hamiltonian); unbiased with the term attached at 8 seeds x 4 vectors (V9, 2.65 standard
  errors at worst over 39 moments).
- **PDOS** (`z`, and on a spiral `local`): in.
- **LDOS**: in (norm-conserving, as for every run).
- **`spin_resolved`**: in, on a spinor (measured on h2c-nc).
- **`nspin = 2`** (equal channels): one term per channel from that channel's states, in.
- **Ultrasoft and PAW at `nspin = 1`**: in, through D1's order; the fold is off with the term
  (`_foldable`), so these traces run on the unfolded apply. The fold forced on drops `H_E` exactly
  (2.97e-2, the same miss as no term), which is why D1's order and `_foldable` are both load-bearing
  and both get a test.
- **The conductivity**: stays refused (K8). The missing term is `dH_E/dk`: `H_E(k)` is built from
  the occupied states at `k +- dk` on a discrete string, with `dk` fixed by `nppstr`, and moving `k`
  off the string leaves it with no neighbours. The message gains that sentence.
- **The unfolding**: refused by name at the door of `run_kpm_unfolded`, before `at_kpoints`:
  "the KPM unfolding of a run with lelfield is not implemented: the primitive points k_p are not on
  the run's strings, and H_E(k_p) needs the occupied states at k_p and k_p +- dk, which only an SCF
  under the field at those points gives". Today it runs and silently drops `H_E` (section 3).
- **`kpoints=` another set**: refused by name in `kpm_setup` before `threaded_calculation`, with the
  same reason; the run's own list passed as `kpoints=` (equal crystal coordinates and weights) runs,
  since `at_kpoints` then keeps a `berry_field` that is still true. Today another set runs silently,
  with the old strings on the new k-set (section 3).
- **A wedge**: none can arise (B8). `whole_grid_calculation` returns the calculation for every
  whole-grid string list and raises its `ValueError` on the two-string lists of the Si8 US and PAW
  inputs; question 2 of section 11. **So on every committed ultrasoft or PAW `lelfield` input only
  the DOS runs unless question 2 goes to (b)**, and the DOS is the second-order trace (section 2.2):
  the end-to-end augmented check S4 is then a weak one, and the strong augmented checks are V7 on the
  Si cube.

**D5. The spiral** (I85): lifted for the traces a norm-conserving spiral runs (P206's
`SPIRAL_TRACES` minus the conductivity, which the field refuses anyway), by removing the
`SPIRAL_LELFIELD_REFUSED` branch of `require_a_kpm_regime`; the meta-GGA refusal on a spiral stays.
Measured at round-off against the dense matrix and against a hand-built term whose own per-component
gather is not the code's (section 3), with the field across the chain (hsp) and along `q` (`c2`), and
with the I85 control (both components on the up rows) at 5.1e-4 (hsp) and 1.1e-1 (`c2`) on the matrix.
The PDOS along given axes is measured (`c2`, 5.6e-15); the default `local` axes from an SCF result are
not, since that path (OPEN XXXVI.5) has never been run for any spiral, so S5 is **expected**. The supercell identity at the KPM level (the spiral's trace with `H_E` against
the 90-degree supercell's with its own `H_E`, at one set of states) is not measured; question 1 of
section 11.

**D6. What no guard can see.** `kpm_moments`, `chebyshev_moments`, `spectral_interval` and
`control_corrections` take Hamiltonians, not a calculation, so a direct caller who hands them `H`
without `h.berry` gets the trace of `H`. That is the same boundary as P206's item 8 (an unwrapped
augmented Hamiltonian below the facade) and is recorded in their docstrings, not guarded.

**D7. Memory.** The term holds `u` and `a`, `2 nk nocc npol npwx` complex, resident for the whole
trace; the build holds the gathered neighbours and the duals beside them, about `6 nk nocc npol npwx`
at its peak (`term`, `:572-584`). On `si8-lelfield.in` at its 20 Ry that is about 2 x 63 x 16 x
npwx complex; the executor states the number from `npwx` in `kpm/dos.py`'s module docstring. It is
the occupied block the SCF already held, so it is not a new scale. The unfolded apply on an augmented
run costs more than the folded one (P171's fold); the executor times it on `si8-paw-lelfield.in`
against the field-free trace (`reference-timing`), single core.

---

## 5. Stages

Each stage ends with its fast tests green and one commit. If a stage's acceptance cannot be met, stop
at the last green stage, keep the refusal of the rest with the measured miss in its text, and record
it.

### Stage 1. The attachment and its refusals, norm-conserving, not a spiral

- `kpm/dos.py`: `with_berry_terms` (D1, D3), called by `kpm_setup` after
  `fixed_density_hamiltonians` and before `symmetrized`; `kpm_setup(..., result=None)`; the refusals
  of D2 (no `result`, a foreign `result`) and of `kpoints=` another set (D4), all before any
  Hamiltonian is applied; the conductivity sentence of D4 in `require_a_velocity`'s message.
- `run_kpm_dos`, `run_kpm_ldos`: `result=None`, passed to `kpm_setup` (`_common` for the LDOS);
  `run_kpm_pdos` passes the `result` it already takes. `spin_resolved` rides on `run_kpm_dos`.
- `kpm/traces.py:run_kpm_unfolded`: the refusal of D4 at the door, before `at_kpoints`.
- `calculator.py`: `get_kpm_dos` and `get_kpm_ldos` set `result` (one line each).
- Module docstring of `kpm/dos.py`: the regimes paragraph (what runs under a field, D7's memory).
- Acceptance: F1 to F8 (section 7).

### Stage 2. Ultrasoft and PAW at `nspin = 1`

- No new code if D1's order holds; the stage is the tests F9, F10 and the guard that the order is
  kept (F10's mutant: the term attached after `symmetrized`).
- Acceptance: F9, F10.

### Stage 3. The spiral

- `require_a_kpm_regime`: the `SPIRAL_LELFIELD_REFUSED` branch goes; `SPIRAL_META_REFUSED` stays.
- `tests/unit/test_kpm_spiral.py:478` retargeted (section 1.3): the three traces of `c2` with
  `lelfield` run with `result=` (a stand-in result from the dense states) and meet the dense matrix,
  and without `result` they raise D2's message; the meta-GGA and the conductivity parts stay.
- Acceptance: F11, and the retargeted test.

### Stage 4. Record (section 8), guide (section 9), notebook

---

## 6. Validation

**The DOS is weak by construction** (section 2.2): its first two moments are blind and its arm is
second order. Every DOS row below is at a field and a moment order where the arm is above round-off
by at least 1e7 (h2c at `efield = 0.01`: 1.0e-2 against 8.5e-13), and each identity also has a PDOS
or LDOS row, whose arm is first order.

| # | identity | cell | arm, and what it reads (measured) | measured |
|---|---|---|---|---|
| V1 | exact DOS moments of `H + H_E` against the dense `matrix(ik)` | h2c, h2c-nc, nspin 2 | `H_E` dropped 1.0e-2, 7.3e-3, 4.5e-3; ratio at twice the field 3.908, 3.924 | 8.5e-13, 1.1e-12, 3.0e-13 |
| V2 | the same against a hand-built `H_E` (shares the states only), and the matrices elementwise | h2c, h2c-nc, hsp | for hsp both components on the up rows: 5.1e-4 on the matrix | 7.9e-13 / 7.8e-18; 1.1e-12 / 1.1e-17; 3.0e-11 / 4.3e-19 |
| V3 | PDOS moments against `|<phi|psi_n>|^2` of the dense states of `H + H_E` (along given axes on `c2`) | h2c, h2c-nc, hsp, `c2` with the field along `q` | `H_E` dropped 5.2e-2, 2.5e-2, 3.8e-5 (second order on hsp), 3.3e-1 (`z`) and 3.1e-1 (axes) | 1.5e-14, 8.6e-15, 9.3e-15, 6.8e-15, 5.6e-15 |
| V4 | LDOS moments at one point | h2c, h2c-nc, hsp | 3.4e-4, 3.3e-4, 1.1e-5 (`mu_1` nonzero) | 5.3e-15, 3.7e-15, 6.5e-16 |
| V5 | `spin_resolved` against `<psi_n|sigma|psi_n>` | h2c-nc | 8.2e-3 | 3.8e-13 |
| V6 | one term per channel | h2c, `nspin = 2` | terms exchanged 2.8e-4, 3.6e-4 | 3.0e-13, 3.2e-13 |
| V7 | `S^(-1/2) (H + H_E) S^(-1/2)` against `eigh(H + H_E, S)`; the PDOS against `|<chi|x_n>|^2` | si1-us, si1-paw | the wrapper before the term 2.97e-2; the fold forced 2.97e-2; PDOS `H_E` dropped 2.3e-2 | 2.0e-11 (the generalised count's `mu_0`), PDOS 5.4e-14, 3.0e-14 |
| V8 | **the charges below the gap against the Löwdin charges of `get_pdos()` at the SCF** (shares no machinery with `matrix` or a dense solve) | h2c at its SCF | no `H_E`: 4.5e-2, and the field-induced split with the wrong sign (-1.47e-2 against 7.53e-2) | 1.5e-7 at `conv_thr = 1e-11`, 7.0e-6 at 1e-8 (the SCF's floor) |
| V9 | the stochastic trace with the variate is unbiased under the field: 8 seeds at R = 4, N = 40, the mean of each moment within 4.5 standard errors of the exact trace (P171's form) | h2c | each seed with its own interval | measured 2.65 se at worst, mean 0.98 |
| V10 | the SCF's eigenvalues are eigenvalues of `H + T'` at the converged term | h2c at two `conv_thr`, h2c-nc | no term: 1.8e-3 Ry at both | 3.0e-5, 4.9e-7 (the field-free floor 9.1e-7); spinor 3.7e-6 at 1e-10 |
| V11 | each refusal fires, and fires first: no `result`, a foreign `result`, `kpoints=` another set, the unfolding, the conductivity; and `kpoints=` the run's own list runs | h2c | a patched `kpm_moments` that fails, so a refused call costs no recursion | |

---

## 7. Tests

**Fast, `tests/unit/test_kpm_lelfield.py`** (new, `pytestmark = pytest.mark.unit`,
`jax.clear_caches()` in an autouse fixture, the calculations behind `lru_cache(maxsize=2)`, the
tests ordered by cell). The cells are h2c (its input moves from the harness to `tests/data/qe/`), its
spinor and `nspin = 2` forms, the Si cube of `test_berryfield.py` (US and PAW), and the spiral at a
low cutoff. Each is timed and moved to the slow file if it is over about 5 s (`test-runs`). By the
probe logs h2c builds and gives its dense states in about 7 s and one exact trace at N = 40 in about
5 s with compilation, so the h2c tests share one module-scoped cell; the Si cube's unfolded exact trace took 15 s and the spiral's 40 s, so those
two take N = 16, a few given start vectors (`kind="given"`) in place of the exact trace, and the
lowest cutoff that keeps the arm above 1e6 times the agreement.

- F1 `test_the_kpm_dos_carries_h_e` (h2c): V1 through `run_kpm_dos(result=stand_in)`, with the
  arm (`H_E` dropped) on the reference side and the field-doubling ratio between 3.5 and 4.5.
- F2 `test_h_e_is_the_hand_built_term` (h2c, h2c-nc): V2, the matrix elementwise.
- F3 `test_the_projected_and_local_traces_carry_h_e` (h2c): V3, V4 with arms.
- F4 `test_the_spin_trace_carries_h_e` (h2c-nc): V5.
- F5 `test_each_channel_takes_its_own_term` (nspin 2): V6 with the exchanged arm.
- F6 `test_a_direct_call_without_states_is_refused` (h2c): D2's message, before any recursion; and
  `efield = 0` runs without `result`.
- F7 `test_another_k_set_and_the_unfolding_are_refused` (h2c): V11; the run's own list as
  `kpoints=` runs and gives the moments of F1 to round-off.
- F8 `test_the_conductivity_names_the_missing_velocity` (h2c): the message.
- F9 `test_an_augmented_run_takes_h_e_inside_the_symmetrized_operator[us, paw]` (si1): V7 on given
  vectors, with both arms.
- F10 `test_the_fold_stays_off_with_h_e` (si1-us): `symmetrized(fold=True)` of `H + H_E` is unfolded,
  and the mutant order (term attached after `symmetrized`) misses by the 2.97e-2 of V7.
- F11 `test_a_spiral_with_lelfield` (`c2` with `efield_cart(3) = 0.01`, the cell of the retargeted
  test, 6 Ry): V2 (the matrix, with the up-rows control at 1.1e-1) and V3 along `z` and along given
  axes (arms 3.3e-1, 3.1e-1). Not hsp: its PDOS arm is second order (section 2.2).

The stand-in result of F1 to F11 is a small dataclass with `wavefunctions` from the dense states
(P206's form for its axes, `test_kpm_spiral.py`), so no fast test runs an SCF.

**Retargeted**: `tests/unit/test_kpm_spiral.py:478` (stage 3).

**Slow, written and marked, never run by the executor; listed for the user**,
`tests/regression/test_kpm_lelfield.py` (`[regression, slow]`):

- S1 V8 on h2c at its SCF through the `Calculator` (`get_kpm_pdos().charges_at(mid-gap)` against
  `get_pdos().charges`), bound 1e-6 at `conv_thr = 1e-11` (the measured 1.5e-7 with a margin of 7;
  the floor moves to 7e-6 at 1e-8, so the bound is tied to the test's `conv_thr`), and the
  no-`H_E` arm asserted above 1e-2. Measured 30 s here with three moment counts; one count is about
  15 s, so it may fit the fast set; the executor times it.
- S2 V10 on h2c and on `h-chain-90deg-lelfield.in` (the SCF's eigenvalues and the dense `H + T'`).
- S3 V9, the variate's unbiasedness under the field, at 8 seeds (measured 8 s here, so it may be
  fast; the executor times it).
- S4 `get_kpm_dos` and `get_kpm_pdos` of `si8-paw-lelfield.in` at its SCF end to end (subject to
  question 2), with the timing of D7.
- S5 the spiral end to end: `get_kpm_pdos()` of `h-chain-spiral-lelfield.in` at its SCF, its charges
  against `get_pdos()`'s (V8's form), **expected**: it rests on the `local` axes from a result, OPEN
  XXXVI.5's unrun path.

---

## 8. Record entries

- **`PLAN.md`**, P207 after P206, in the form of P206: header, why (OPEN XXXVI.6, the user's option
  3), what was missing (one attachment in `kpm_setup`, `result=` on three entry points, three new
  refusals), the tables of section 3 and V1 to V11 with the arm column, "Still refused, by name"
  (the conductivity with its missing velocity, the unfolding, another k-set, a direct call without
  states), the tests, the timing, the deliverables not done. A dated line under P167, P171 and P206.
- **`OPEN.md`** XXXVI.6: `[closed <date> in P207: option 3 ...]` with a fix log. **A new item for the
  sibling** (section 3): `get_nscf`, `get_dos` and `get_bands` of a `lelfield` run solve `H` without
  `H_E`, 1.8e-3 Ry on every level of h2c with no error; `get_pdos()` on the SCF's own states is right,
  `get_pdos(grid=)` is not. The choice (attach on the run's own list, refuse elsewhere, or warn) is
  the user's.
- **`.claude/rules/scope.md`**, the KPM bullet: "`lelfield` read from `Calculation.berry_field`"
  becomes what runs (DOS, PDOS, LDOS, `spin_resolved`, NC `nspin = 1, 2`, spinor, US/PAW at
  `nspin = 1`, the NC spiral; `H_E` built from the SCF's states and attached before the overlap) and
  what is refused.
- **`notes/INCOMPATIBILITIES.md`**: a dated line in "Closed since the notes were written", and under
  I85 for the spiral.
- **`README.md`**: the KPM bullets, one clause on the field; the feature table ticks unchanged (no
  reference code has a KPM).
- **Notebook**: one cell in `notebooks/60_kpm_density_of_states.ipynb` or in the electric-field
  notebook: the KPM PDOS of h2c at `efield = 0` and at 0.01, the two orbitals' curves splitting, and
  the charges against `get_pdos()`. One figure, under ten minutes.
- **This file**: the measured numbers in place of the expected ones, and a fix log.

## 9. Guide text for the coordinator to apply

- `docs/guide/dos.md`, the table of limits: the row of a KPM trace under `lelfield` becomes
  > | A KPM trace of a run with `lelfield` | Works for the DOS, PDOS, LDOS and the spin DOS | The field's term `H_E` is built from the SCF's own states and added to the Hamiltonian, so the curves are of the polarized crystal. A call below the `Calculator` passes `result=`. The conductivity and the unfolding give an error: `H_E` has no velocity at one k-point, and it is defined only on the run's own strings. |
- `docs/guide/electric-field.md`, the "Limits" note of `lelfield`: one sentence that the KPM traces
  carry the field, and one that `get_nscf`, `get_dos` and `get_bands` do not (the new OPEN item),
  until that item is decided.

## 10. Rules for the executor

- Start from branch `kpm-lelfield` once this file is reviewed. Read `CLAUDE.md`,
  `.claude/rules/scope.md`, `.claude/skills/trap-check/traps.md`; `lift-a-refusal` is the procedure.
- **Every new test fails with its change reverted** (a worktree of `7f80e6df`), and each wiring
  mutant dies in a fast test: the term not attached (F1, F3), attached after `symmetrized` (F10), the
  channels' terms exchanged (F5), the term from `result.wavefunctions[0]` for every channel (F5), the
  fold forced on (F10), the spiral's gather on the up rows (F11, on the reference side), each refusal
  removed (F6 to F8).
- The traps that bind: "a confirming number counts only if the alternative would have read
  differently" (the DOS's `mu_0` and `mu_1` cannot, and its arm is second order: assert on a moment
  order and a field where the arm is large, and carry a PDOS or LDOS row); "a check whose null result
  cannot be told from a pass"; "inherit a refusal only after checking which machine it belongs to"
  (the conductivity's refusal is the velocity's, not the trace's); "a test asserting a tolerance its
  own `conv_thr` does not deliver" (S1's bound is tied to its `conv_thr`); `np.asarray` on a
  differentiated path, no dtype literal (the term takes the states' dtype), `map_k` for the k walk,
  and the term passed as part of the Hamiltonian pytree, never closed over by an eager loop.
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
