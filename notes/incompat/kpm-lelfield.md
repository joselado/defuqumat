# The KPM traces of a run with `lelfield`: inventory and plan (2026-11-30, branch `kpm-lelfield` from `9a0416fb`)

**Status: inventory written, probes running. Not reviewed.** This is `OPEN.md` Part XXXVI item 6,
option 3 of the brief (`notes/incompat/kpm-lelfield-brief.md`): build `H_E` into the fixed-density
Hamiltonians of the KPM traces.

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

The projected and local traces are not traces over the whole space, so they move at first order: the
PDOS arm is 5.2e-2 of 2 on h2c where the DOS arm is 1.0e-2 of 366, and the LDOS arm has a nonzero
`mu_1` (2.7e-5), which the DOS cannot have. This is the physics one expects: the field polarizes the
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
