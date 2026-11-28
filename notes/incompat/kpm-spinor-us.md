# The KPM traces of a spinor on an ultrasoft or PAW dataset: inventory and plan (2026-11-27, branch `kpm-spinor-us` from `b6366810`)

**Status (2026-11-28): executed as P205, see the fix log at the end and `PLAN.md` P205.** The plan below is kept as written. **Earlier status: inventory and plan only, not executed; revised 2026-11-27 after the Fable review (section 5). Depends on P204 (branch `kpm-pdos-start`), which fixes the PDOS start vector of section 2.5 for every augmented run.** This is `OPEN.md` Part XXXVI item 2. No code
under `defuqumat/` or `tests/` was changed. The numbers of section 3 come from four probes in
`kpm-spinor-us-harness/` (`probe1.py` to `probe4.py`, logs beside them), run on this workstation
through `tools/local/py1.sh` with `PYTHONPATH` on this worktree (each log prints
`defuqumat.__file__`). Every other number is tagged **expected** and is for the executor to
measure. The plan goes to a Fable reviewer before any code (section 12 lists the questions).

The central claim, measured: the spinor overlap of an augmented dataset, `qq_so` included, is
`S = 1 + U2 (M - 1) U2^dagger` with `U2 = diag(U, U)` built from the **same** per-k thin QR
`B = U R` that P171 uses, and `M = 1 + (R x 1) Q (R x 1)^dagger` a `2 nkb x 2 nkb` matrix with
`Q[(a,i),(b,j)] = qq_so[a,b,i,j]`. So P171's Löwdin form `S^p = 1 + U2 (M^p - 1) U2^dagger` holds
on the `2 npwx` vector with one QR per k-point and a matrix of twice the side. On fcc platinum
with a fully relativistic ultrasoft and a PAW dataset, the exact moments of
`S^(-1/2) H S^(-1/2)` meet `eigh(H, S)` to 1.8e-15 to 2.6e-15 of `mu_0`, where dropping the
off-diagonal spin blocks of `qq_so` misses by 1.3e-2 to 2.4e-2 and `S = 1` by 7.6e-2 to 1.6e-1.

**The probes also found a defect in the shipped collinear route (P171), fixed separately as P204
(section 5, D0), on which this plan depends.** `atomic_orbitals` returns `chi = S phi_L` (the Löwdin orbitals with `S` applied,
QE's `wfcU` convention, so that `atomic_projections` contracts `<chi|psi> = <phi_L|S|psi>` with no
`S`), and `run_kpm_pdos` raises that `chi` with `S^(1/2)`, so its start vector is `S^(3/2) phi_L`
where `S^(1/2) phi_L = S^(-1/2) chi` is right. On P171's own cell (Si2, ultrasoft and PAW, 12 Ry,
2x2x2) the shipped `get_kpm_pdos` moments miss the correct ones by 1.27e-1 of the largest, and the
total weight of an orbital over the whole spectrum, which is exactly `sum_k w_k = 2` for a Löwdin
orbital, reads 1.798 and 1.849. P171's test passes because its dense reference uses the same
`chi` in `<chi|S|x>` (7.4e-15 against the shipped moments). Started from `S^(-1/2) chi`, the same
wrapper meets the correct reference to 1.0e-14, and on platinum with spin-orbit coupling the
prototype meets the SCF's own projections (held to `projwfc.x`) to 1.6e-4 to 3.6e-4 of the peak
through one kernel, where the shipped rule misses by 0.70 (section 3.2).

Sections: 1 inventory, 2 the physics, 3 what the probes measured, 4 what QE and Elk do,
5 decisions, 6 stages, 7 validation, 8 tests and memory, 9 record entries, 10 guide text,
11 where the spiral plan touches the same functions, 12 questions for the reviewer, 13 rules
for the executor.

---

## 1. Inventory

Read from the code at `b6366810` with grep and sed. A row marked *read* was not executed; a
row marked *run* was executed by `probe1.py guard` or by a probe case.

### 1.1 The guards an augmented spinor meets on the KPM path

| # | where | what it does to an augmented spinor | machine it belongs to | in this plan |
|---|---|---|---|---|
| G0 | `kpm/traces.py:217-221`, `run_kpm_pdos`; `kpm/overlap.py:212-235`, `_raised`, `raised_vectors` | not a guard: a wrong start vector on every augmented dataset, collinear included. `atomic_orbitals` (`projwfc/projections.py:449`, through `hubbard/projectors.py:build_atomic_projectors`, which returns `_apply_transform(transform, sphi)`, line 357) is `chi = S phi_L`, and `raised_vectors` applies `S^(1/2)` to it | the PDOS of P171 | P204 (D0); this plan uses its kernel |
| G1 | `kpm/overlap.py:260-264`, `symmetrized` | `NotImplementedError("the KPM trace of a spinor with an ultrasoft or PAW dataset is not implemented: qq_so couples ...")`, reached from `kpm_setup(symmetrize=True)` (`kpm/dos.py:422-427`), so from `run_kpm_dos` and `run_kpm_pdos` only, and from any direct call of `symmetrized` | the symmetrised operator of P171 | narrowed to `hamiltonian.spiral` (D6), lifted for every other spinor in stage 1 |
| G2 | `kpm/dos.py:246-258`, `require_a_kpm_regime` | `NotImplementedError("... S^-1 H ...")` for every trace that calls `kpm_setup` without `symmetrize`: `run_kpm_ldos`, `run_kpm_unfolded`, `run_kpm_conductivity`. Applies to a spinor exactly as to a collinear run, since a `SpinorHamiltonian` with `qq` has `has_overlap = True` | the start vectors (LDOS, unfolding) and the velocity `dH/dk - e dS/dk` (conductivity), not the spinor | kept; sibling tests added for the spinor (T-R1 to T-R3) |
| G3 | `kpm/dos.py:233-245` | the spiral and `gamma_only` refusals, tested before G2. A spinor is never `gamma_only` (`SpinorHamiltonian.gamma_only` is `False` always) | the spiral (Part XXXVI item 1) | untouched; see section 11 |
| G4 | `kpm/dos.py:464-466`, `spin_resolved_dos` | `hasattr(hamiltonians[0], "_as_state")`, else `ValueError(SPIN_RESOLVED_NEEDS_A_SPINOR)`. Today unreachable for an augmented spinor (G1 fires first). After a naive lift the wrapper has no `_as_state` and the message would say "needs a spinor (noncollinear) run" on a spinor run | the spin trace | changed: see D3 |
| G5 | `kpm/dos.py:347-353`, `run_kpm_dos` | the door check of audit 2026-11-20 #27 (`spin_resolved` on a run that is not noncollinear). Passes a spinor | the spin trace | a second door check is added beside it for D3 |
| G6 | `kpm/conductivity.py:114-127`, `require_a_velocity` | `lelfield` and Hubbard refusals. Never reached by an augmented run, G2 fires first in `kpm_setup` | the velocity | untouched |
| G7 | `kpm/control.py:resolve_variate` | `control_variate="auto"` is on whenever a dataset has `PP_CHI`, so the variate is in the default path of `get_kpm_dos` for platinum | the variate | runs on the new wrapper; a test (T6) |

**No test asserts G1.** `grep -rn "qq_so couples\|has only been built" tests/` finds nothing, and
no `pytest.raises` in `tests/unit/test_kpm*.py` or `tests/unit/test_spiral_projections.py` reaches it.
So nothing has to be retargeted for G1, and nothing would have failed had it been removed. The
G2 test, `tests/unit/test_kpm_augmented.py::test_the_other_traces_still_refuse_an_augmented_dataset`
(line 197), is collinear silicon only; it stays, and the spinor gets its own sibling (T-R1).

### 1.2 What the lift exposes: the duck-typing on `_as_state` and the shapes

The KPM package tells a spinor from a collinear operator by `hasattr(h, "_as_state")`, and the
wrapper `SymmetrizedHamiltonian` has no such attribute. Every row below reads the wrapper.

| # | where | what it reads | what a lift that only removes G1 gives |
|---|---|---|---|
| D-1 | `kpm/overlap.py:100, 111`, `overlap_powers`, `_overlap_setup` | `hamiltonian.projectors.qq`, the scalar (undressed) `qq`, not the spinor's own `hamiltonian.qq` (`qq_so`) | *run*: builds `U (8, 113, 26)` and `W (8, 26, 26)` from the scalar `qq` on platinum without complaint |
| D-2 | `kpm/overlap.py:164`, `SymmetrizedHamiltonian.mask` | `hamiltonian.mask`, `(nk, npwx)` | *run*: the mask is `(8, 113)` against a state of 226 |
| D-3 | `kpm/moments.py:47-51`, `live_mask` | `hasattr(_as_state)` | *run*: false on the wrapper, so the random phases are drawn on `npwx`, and `SpinorHamiltonian._split` fails: `TypeError: cannot reshape array of shape (1, 113) (size 113) into shape (1, 2, 113)` from `spectral_interval`. **A crash, not a silent number.** `bounds.py:52`, `control.py:107, 132`, `dos.py:365, 476` read the same function |
| D-4 | `kpm/overlap.py:141-145`, `apply_power`; `:187-193`, `half_inverse`; `:212-220`, `_raised`; `:223-235`, `raised_vectors` | `(npwx, nkb)` `U` against a `(..., npwx)` vector, `m[None, :]` from the component mask | shape error on a `2 npwx` vector (*read*); `_raised` and `raised_vectors` are deleted in P204 |
| D-5 | `kpm/overlap.py:120-138`, `_fold`; `:238-242`, `_foldable` | `hamiltonian.coefficients` and the collinear `_local(u.T, ik)`. A `SpinorHamiltonian` has `deeq`, not `coefficients`, and its `_local` takes `(..., 2, npwx)` | `AttributeError` with `fold=True`, the default (*read*) |
| D-6 | `kpm/dos.py:465`, `spin_resolved_dos`; `kpm/moments.py:167-177`, `pauli` | `_as_state` on the wrapper; `pauli` on the vectors of `H^ = S^(-1/2) H S^(-1/2)` | a wrong message today (G4); after a lift that delegates `_as_state`, the trace `Tr[sigma_i delta(E - H^)]`, which is not the spin DOS of `(H, S)` once `[sigma, S] != 0` (section 2.3) |
| D-7 | `kpm/traces.py:255`, `point_vectors`; `:351`, `primitive_subset` | `_as_state` | not reached by an augmented run (G2 fires first in `kpm_setup`, `symmetrize=False`) |

The conclusion of this table is that the case without spin-orbit coupling is **not** a guard
lift: D-1 to D-5 are needed for it as for the fully relativistic case, and D-1 is the one a
lift with only the shapes fixed would get wrong silently. With a scalar-relativistic dataset
`projectors.qq` is exact (0.0 from `qq_so[0,0]`, section 3), so that case would even pass its
check; with a fully relativistic dataset at `soc_scale = 0` it misses by 9.3e-2 of `mu_0`, and on
the PAW dataset its `M` is not positive definite (smallest eigenvalue -0.54).

### 1.3 The routes behind the guard

- **Every entry point.** `Calculator.get_kpm_dos`, `get_kpm_pdos` (`calculator.py:1181-1215`) call
  `run_kpm_dos`, `run_kpm_pdos`, which call `kpm_setup(symmetrize=True)`. `kpm_moments`,
  `chebyshev_moments`, `spectral_interval`, `variate_corrections`, `spin_resolved_dos` take the
  wrapped tuple. A caller of `symmetrized` directly (the tests do) meets the same wrapper.
- **The k chunk.** `_overlap_setup` and `_raised` go through `map_k`; the new setup must too, and a
  `k_batch=1` against `None` check (T8) is P171's.
- **The unfolded and the folded apply.** The fold (P174) is collinear only (D-5). The spinor runs
  unfolded in this plan (D2).
- **The terms of `H`.** The unfolded form applies `H`'s own `apply`, so it carries whatever
  `SpinorHamiltonian._applied` carries from `fixed_density_hamiltonians`: the 2x2 local potential
  (`nspin_mag = 4`), `deeq_nc` with PAW's `ddd_paw` through `becsum`, and DFT+U (`hubbard`). The
  identity of section 3 holds for any Hermitian `H`; the dense reference `SpinorHamiltonian.matrix`
  holds the kinetic, local and nonlocal terms only, so a DFT+U run needs `matrix_by_application` as its
  reference, a wiring check (D5). `lelfield` (`berry`) is set only inside the SCF loop
  (`scf/driver.py` near line 10092), not by `fixed_density_hamiltonians`, so no KPM trace reaches it.
- **Memory mode and the walk.** The KPM traces build the Hamiltonians whole through
  `fixed_density_hamiltonians`; no walked route exists on this path (*read*).

### 1.4 Stale text found by the sweep

| where | what it says | what changes |
|---|---|---|
| `kpm/dos.py:29-32` (module docstring) | "Refused by name: a spinor with an augmented dataset" | the spinor runs; `spin_resolved` with spin-orbit coupling on an augmented dataset is refused |
| `kpm/overlap.py:1-58` (module docstring), `SymmetrizedHamiltonian` docstring "of a collinear augmented Hamiltonian" | collinear only | the spinor form of section 2.1 |
| `kpm/traces.py:7-18` | the augmented PDOS on `S^(1/2) phi`, no spinor statement, and "`phi_a`" for what is `S phi_a` | the start is `S^(-1/2) chi = S^(1/2) phi_L`; the same on a spinor, with `qq_so` |
| `kpm/overlap.py:223-235`, `raised_vectors` docstring | "``S^(1/2) v`` ... for start vectors of ``H^``" fed with `chi` | deleted in P204 |
| `tests/unit/test_kpm_augmented.py:169-194`, `test_the_projected_moments_are_the_s_projections` | reference `orbitals[ik][live].conj().T @ s @ vectors`, `<chi|S|x>`, the same wrong object as the route | P204's |
| `PLAN.md` P171, "the PDOS moments against `sum_n |<phi|S|x_n>|^2 T_n(e_n')` ... to 1e-9" and its addendum's "`run_kpm_pdos` runs there to 8e-15" | a confirming number whose alternative read the same | P204's correction |
| `docs/guide/dos.md:546-548` | "`calc.get_kpm_pdos()` works too, with the orbitals multiplied by $S^{1/2}$, so its projections are the ones of `projwfc.x`" | true after P204 only; the row of line 786 is P204's to correct (section 10) |
| `docs/guide/dos.md:759` | "The same with a spinor: Error, scheduled" | "Works" (section 10) |
| `docs/guide/dos.md:713-716` (visible Limits) | "The total and the projected KPM density of states work with ultrasoft and PAW datasets." | add "also for a spinor, with and without spin-orbit coupling" |
| `README.md:208-211` | "It works with norm-conserving, ultrasoft and PAW datasets." | add the spinor (section 10) |
| `PLAN.md` P171 "Refused, still" and "What is outstanding" | the spinor | a dated pointer to the new P entry |
| `.claude/rules/scope.md` | the KPM bullet (grep `S^(-1/2)`) | the spinor moves out of the refused list |
| `OPEN.md:10161-10171` | item 2 open | closed, with the fix log |

---

## 2. The physics

### 2.1 What `S^(-1/2)` is for a spinor

An augmented spinor state solves `H x = e S x` on the `2 npwx` vector, with (`s_psi_nc`,
`scf/driver.py:2441`, `SpinorHamiltonian.apply_s`)

    S = 1 + sum_{a,b,i,j} |beta_i, a> qq_so[a,b,i,j] <beta_j, b|,

`a, b` the spinor components and `i, j` the projector channels of the cell. Without spin-orbit
coupling `qq_so[a,b] = delta_ab qq`, so `S` is the scalar overlap on each component. A fully
relativistic dataset dresses `qq` with `fcoef` (`transform_qq_so`, `pseudo/spinorbit.py:423`), and
`qq_so` gets off-diagonal spin blocks; this is what tells the two `j` channels of a shell apart in
the metric.

For a state that is not a spin spiral the two components share one sphere and one projector
table `B` (`npwx x nkb`). On the `2 npwx` vector the table is `B2 = diag(B, B)` (`2 npwx x 2 nkb`),
and its thin QR is `diag(U, U) diag(R, R)` with P171's own `B = U R`. So

    S   = 1 + U2 [M - 1] U2^dagger,   U2 = diag(U, U),
    M   = 1 + R2 Q R2^dagger,          R2 = diag(R, R),  Q[(a,i),(b,j)] = qq_so[a,b,i,j],
    S^p = 1 + U2 [M^p - 1] U2^dagger,

meaning that the whole change from P171 is the side of the small matrix, `2 nkb` instead of
`nkb`, and the index layout of `Q` (spin outer, channel inner). `U` is the collinear one, one QR
per k-point, shared by the two components, and `M` is positive definite because `S` is
(`M = U2^dagger S U2`). The fold of the module docstring (`H^ psi = A psi + (A U)(W c) + U [F c + W
a]`) carries over with `A` the 2x2 local operator, but `A U2` then has four spin blocks on a
magnetic run; it is not part of the first stages (D2).

Without spin-orbit coupling `M = diag(M_s, M_s)`, `M_s` the collinear one, so `S^(-1/2)` is the
collinear `S^(-1/2)` on each component. This is the case of a scalar-relativistic dataset with
`noncolin` and of a fully relativistic dataset at `soc_scale = 0` (where `qq_so` is the spin trace
of the dressed matrix, not `projectors.qq`). It is the same code and the same `M`; what makes it a
cheaper first stage is only its validation, which has a second identity (2.4).

A fully relativistic ultrasoft or PAW dataset with `lspinorb = .false.` never reaches the KPM:
`pseudo/average.py:359` (`datasets_for_run`) refuses it when the `Calculation` is built, as QE's
`average_pp.f90:33` does (*run*, `probe1-pt-nosoc.log`). So "without spin-orbit coupling" means the
two cases above.

### 2.2 The traces in scope and the ones that stay refused

| trace | entry | in this plan | why |
|---|---|---|---|
| total DOS, random and exact trace | `get_kpm_dos` | runs | a trace of the spectrum of `S^-1 H`, which `H^` has |
| total DOS with the control variate (default `"auto"`) | `get_kpm_dos` | runs | unbiased whatever the Ritz block (P170), so the spinor orbitals on `H^` are a valid block |
| projected DOS | `get_kpm_pdos` | runs | `<phi_L|S|x> = <S^(1/2) phi_L|S^(1/2) x>` holds for any positive `S`, so the start vectors are `S^(1/2) phi_L = S^(-1/2) chi` with the spinor `S^(-1/2)` (section 2.5); `atomic_orbitals` is already Löwdin-orthonormal in the spinor metric with `qq_so` (`projwfc/projections.py:490-496`) |
| spin-resolved DOS, `qq_so = Q x 1` (no spin-orbit coupling) | `get_kpm_dos(spin_resolved=True)` | runs | `[sigma_i, S] = 0`, so `<S^(1/2) x|sigma|S^(1/2) x> = <x|sigma S|x>`, the augmented spin of the state (2.3) |
| spin-resolved DOS with spin-orbit coupling | same | **refused by name** (D3) | `[sigma, S] != 0` |
| local DOS | `get_kpm_ldos` | refused, G2 | the augmentation charge at the point is not in a plane-wave start vector; this is P171's refusal and does not fall out of `S^(-1/2)` |
| unfolding | `get_kpm_unfolded` | refused, G2 | the plane-wave subset is not a projector in the `S` metric |
| conductivity | `get_kpm_conductivity` | refused, G2 | `dH/dk - e dS/dk`, the `S` metric in the velocity |

The LDOS refusal at `kpm/dos.py:247` is not lifted by this work for any dataset: what it misses is
`sum_ij Q_ij(r0) <x|beta_i><beta_j|x>`, a new start vector, not the metric.

### 2.3 The spin DOS and the metric

The spin DOS of `(H, S)` is `sum_n <x_n|Sigma_i|x_n> delta(E - e_n)`, `Sigma_i` the spin operator in
the augmented metric. Without spin-orbit coupling `Sigma_i = sigma_i S`, which is the integral of
the augmented magnetization density of the state (`becsum` carries `Q_ij` times the spin density
matrix of the projections), and `sigma_i` commutes with `S = S_s x 1`. Then
`<x|sigma S|x> = <y|sigma|y>` with `y = S^(1/2) x`, the eigenvector of `H^`, so
`Tr[sigma_i delta(E - H^)]`, which `spin_moments` computes, is exactly the spin DOS. Measured on
`si-nc-mag` and `pt-soc0`: `[sigma_z, S] = 0.0`, and the two numbers per state agree to 9.1e-15 and
3.8e-14.

With spin-orbit coupling `sigma` does not commute with `S` (`|[sigma_z, S]|` 2.3e-2 on the
ultrasoft platinum, 1.4e-2 on PAW), `<y|sigma_z|y>` and `Re <x|sigma_z S|x>` differ by up to 5.1e-3
per state, and neither is shown to be the spin that `pw.x`'s magnetization integrates, which runs
through `add_becsum_so` and its `fcoef` sandwich. Building `Sigma_i` for a fully relativistic
dataset is a derivation of its own, with the SCF's total magnetization as its check. So the plan
refuses it by name (D3).

### 2.4 The identities, sharing no machinery with the new route

1. **The dense generalized eigenproblem.** `scipy.linalg.eigh(H, S)` with `H = SpinorHamiltonian.matrix(ik)`
   (assembled block by block, not by application) and `S` from `apply_s` on the identity,
   **unsymmetrised** (the dense `overlap_matrix` hermitises with `0.5 (X + X^dagger)`, which would hide
   a transposed index of `Q`; measured, the two agree to 8.9e-16 and the unsymmetrised one is
   Hermitian to 9.4e-16). Then `sum_k w_k sum_i T_n(e_i')` against the exact trace, and
   `sum_k w_k sum_n |<chi|x_n>|^2 T_n(e_n')` (note: `<chi|x>`, not `<chi|S|x>`, section 2.5) against
   the PDOS moments. P171's bound, 1e-9 of `mu_0`. The PDOS form checks the operator for a given
   start block and the start block itself only through `<chi|x>`; the sum rule of 2.5 checks the
   start block alone.
2. **The spinor without spin-orbit coupling against the collinear run (stage 1 only).** On a
   nonmagnetic scalar-relativistic cell, the spinor's exact moments are twice the collinear
   augmented ones of P171 at the same density (the norm-conserving form is
   `tests/unit/test_kpm.py::test_the_spinor_trace_is_twice_the_scalar_one`). It shares the QR of `B`
   with the new route but not `M`, `Q`'s layout or the component split. **Expected** round-off.
3. **Platinum against `get_pdos`.** `tests/data/qe/pt-soc-nosym.in` (30/250 Ry, 2x2x2 whole grid,
   `nosym`, `Pt.rel-pz-n-rrkjus.UPF`), whose `atomic_projections` and `get_pdos` are held to
   `projwfc.x` by `tests/regression/test_spinor_pdos.py`. A KPM curve and a gaussian or
   Methfessel-Paxton curve differ by the kernel shape at any broadening, so the comparison is made
   with **one kernel on both sides**: the moments of the SCF's projections,
   `sum_k w_k sum_{n <= nbnd} |<phi|S|psi_n>|^2 T_n(e_n')`, read through the same Jackson factors, in
   the window below the lowest empty band less five kernel widths, where both hold every state.
   What separates them there is the Jackson tail of the states above `nbnd` and the eigensolver's
   stop. Section 3.2 has the numbers.
4. **The control arm.** Four wrong metrics, each built and run by `probe1.py`: `qq_so` with its
   off-diagonal spin blocks zeroed; the spin trace of `qq_so` on both components (the metric of
   `soc_scale = 0` used on a coupled run); `projectors.qq` on both components (what D-1 would build);
   and `S = 1`. For the PDOS start vector, the shipped `S^(1/2) chi` (`probe2.py`, `probe4.py`).

### 2.5 The start vector of the projected DOS, and the defect of P171

The Löwdin orbitals `phi_L` are orthonormal in the metric, `<phi_L,a|S|phi_L,b> = delta_ab`. What
`atomic_orbitals` returns is not `phi_L` but `chi = S phi_L`: `build_atomic_projectors` computes
`sphi = apply_s(phi)`, the overlap `O = phi^dagger sphi`, and returns `sphi O^(-1/2)`
(`hubbard/projectors.py:338-357`). This is QE's convention for `wfcU` and for `projwave`'s
`swfcatom`, and it is why `atomic_projections` contracts `<chi|psi>` with no `S`
(`projwfc/projections.py:702`). So `chi` is a dual vector, with `<chi_a|S^(-1)|chi_b> = delta_ab`.

The projected weight of a state is `|<phi_L|S|x>|^2 = |<chi|x>|^2 = |<S^(-1/2) chi|y>|^2`, with
`y = S^(1/2) x` the eigenvector of `H^`. So the start vector of the trace on `H^` is
`S^(-1/2) chi`, which the wrapper already holds (`half_inverse`), and the moments of an orbital obey
the sum rule

    mu_0(a) = sum_k w_k <S^(-1/2) chi_a|S^(-1/2) chi_a> = sum_k w_k <phi_L,a|S|phi_L,a> = sum_k w_k,

exactly, meaning that every Löwdin orbital is counted once over the whole spectrum. The shipped code
starts from `S^(1/2) chi = S^(3/2) phi_L`, whose `mu_0` is `<phi_L|S^3|phi_L>`, and the check P171
made compared it with `sum_n |<chi|S|x_n>|^2 T_n`, which is the same wrong quantity written
densely. With a norm-conserving dataset `S = 1` and the two coincide, which is why P168's charge
checks on silicon passed. The sum rule and the comparison with `atomic_projections` are the two
checks that would have read differently.

---

## 3. What the probes measured

### 3.1 `probe1.py`: the structure, the identity and the controls

No SCF: each Hamiltonian is at `calculation.starting_density()` (and `starting_becsum()` for PAW),
since the identity holds for any Hermitian `H`. 2x2x2 whole grid, `nosym`, `noinv`, eight k-points.
Exact trace, N = 40, the interval from the dense spectrum with a 2 per cent margin. Cells chosen for
cost (the cutoffs are far below converged):

- `pt-soc`: fcc Pt, `Pt.rel-pz-n-rrkjus.UPF`, `lspinorb`, 15/120 Ry, `npwx` 113, `nkb` 26;
- `pt-soc-mag`: the same with `starting_magnetization = 0.5` at `angle1 = 45`, `angle2 = 30` (`nspin_mag = 4`);
- `pt-soc0`: `pt-soc` at `soc_scale = 0` (`System.with_soc_scale(0.0)`);
- `si-nc-mag`: Si2, `Si.pz-n-rrkjus_psl.0.1.UPF` (scalar relativistic), `noncolin`, moment at
  `angle1 = 90`, 10/40 Ry, `npwx` 150, `nkb` 16, `nspin_mag = 4`;
- `pt-paw-soc`: `Pt.rel-pbe-n-kjpaw_psl.0.1.UPF`, `lspinorb`, 15/120 Ry, `nkb` 34.

The structure of `qq_so`, largest absolute entries:

| cell | `[0,1]` block | `[0,0] - [1,1]` | `[0,0] - projectors.qq` |
|---|---|---|---|
| `pt-soc`, `pt-soc-mag` | 3.5e-1 | 8.2e-1 | 7.5e-1 |
| `pt-soc0` | 0.0 | 0.0 | 7.5e-1 |
| `si-nc-mag` | 0.0 | 0.0 | 0.0 |
| `pt-paw-soc` | 9.0e-2 | 2.1e-1 | 2.4e-1 |

The operator (relative to `|v|` or to `mu_0`):

| check | `pt-soc` | `pt-soc-mag` | `pt-soc0` | `si-nc-mag` | `pt-paw-soc` |
|---|---|---|---|---|---|
| `S` by `apply_s` against `1 + U2 (M - 1) U2^dagger` | 1.1e-15 | 1.1e-15 | 1.1e-15 | 3.3e-16 | 1.1e-15 |
| `S^(-1/2) S^(-1/2) S v - v` | 2.3e-15 | 2.3e-15 | 1.7e-15 | 8.2e-16 | 1.8e-15 |
| smallest eigenvalue of `M` | 0.977 | 0.977 | 1.000 | 0.218 | 0.553 |
| **exact moments against `eigh(H, S)`** | **2.0e-15** | **2.6e-15** | **3.4e-15** | **8.7e-16** | **1.8e-15** |
| control: off-diagonal spin blocks zeroed | 1.4e-2 | 1.3e-2 | (same as `qq_so`) | (same) | 2.4e-2 |
| control: spin trace of `qq_so` on both components | 1.7e-2 | 1.7e-2 | (same) | (same) | 2.7e-2 |
| control: `projectors.qq` on both components | 9.5e-2 | 8.3e-2 | 9.3e-2 | (same) | `M` not positive definite, smallest eigenvalue -0.54 |
| control: `S = 1` | 1.0e-1 | 7.6e-2 | 1.1e-1 | 1.1e-1 | 1.6e-1 |
| PDOS moments of a given start block `S^(1/2) chi` against `sum_n |<chi|S|x_n>|^2 T_n` (the operator only; the block is the shipped, wrong one, section 2.5) | 1.2e-14 | 1.4e-14 | 4.6e-15 | 1.1e-14 | 1.4e-14 |
| the same block unraised, `chi` against the same reference | 0.46 | 0.46 | 0.44 | 5.9e-2 | 0.33 |
| `max |[sigma_z, S]|` | 2.3e-2 | 2.3e-2 | 0.0 | 0.0 | 1.4e-2 |
| `max_n |<y|sigma_z|y> - Re <x|sigma_z S|x>|` | 5.1e-3 | 3.8e-3 | 3.8e-14 | 9.1e-15 | 3.6e-3 |

The two PDOS rows were written before the defect of section 2.5 was found: they check that the
spinor operator propagates a given block correctly (the identity holds for any block), not that the
block is the right one; section 3.2 checks the block. The PDOS errors are relative to the largest
reference moment; there are 12 orbitals on the ultrasoft platinum (`|l j m_j>`: 6S, 5D 3/2, 5D 5/2), 18 on PAW, 16 on Si2. "(same)" marks a control
that is the true metric on that cell, so it reads as the agreement does; that is why the no-SOC cells
have `S = 1` as their only metric control.

Reading. The agreement is at round-off on every cell, the controls with spin-orbit coupling miss by
1e13 times the agreement or more, and the PAW dataset shows the trap of D-1 as a non-positive `M`.
The guard lifted alone is a crash (`TypeError`, D-3), so the failure that matters is the one a fix of
the shapes alone would ship: `projectors.qq`, 8.3e-2 to 9.5e-2 of `mu_0`.

Cost of a probe case: 67 to 94 s in Python loops over the k-points, the dense `eigh` included; it is
not a timing of the route.

### 3.2 `probe2.py`, `probe3.py`, `probe4.py`: the start vector, on silicon and on platinum

**`probe2.py`** ran first, with the rule the shipped collinear code uses (start `S^(1/2) chi`), on
`tests/data/qe/pt-soc-nosym.in` as committed (30/250 Ry, `npwx` 286, `nkb` 26, 12 orbitals, 18
bands, SCF 8.6 s, `E_F` 1.336646 Ry; the SCF eigenvalues meet `eigh(H, S)` to 1.1e-5 Ry at the first
k-point). The prototype's moments meet the dense ones on the same block to 6.7e-13 at N = 2000, and
the curve misses the SCF's projections through one Jackson kernel by **0.70 of the peak** below the
lowest empty band; the count of the 12 orbitals below `E_F` reads 24.77 against 8.93 (N = 1000).

**`probe3.py`** found why: `<chi|S|chi>` on the SCF's own `S` is 3.07 to 3.45 for the `5d` columns
and 1.00 to 1.22 for `6s`, off-diagonal up to 0.43, for both `"ortho-atomic"` and `"atomic"`, while
`atomic_projections` gives band sums of 0.99 to 1.00 per band. `calculation._spinor_overlap` and
`h.apply_s` are the same operator (0.0) and `h.qq` is `calculation.qq_so` (0.0), so the metric is
not the cause; the code read of section 2.5 is.

**`probe4.py`**, the measurement of section 2.5:

| part | cell | what | reads |
|---|---|---|---|
| A | Si2 US (P171's cell, 12/48 Ry, 2x2x2, SCF) | `mu_0` per orbital, correct (`sum_n |<chi|x_n>|^2`) against the shipped `get_kpm_pdos` | 2.000 (all 8) against 1.798 (s) and 1.849 (p) |
| A | same | shipped `get_kpm_pdos` moments (N = 30) against the correct reference | **1.27e-1** of the largest |
| A | same | shipped moments against P171's test reference `<chi|S|x>` | 7.4e-15 (the test passes) |
| B | same | the shipped wrapper started from `half_inverse(chi) = S^(-1/2) chi` against the correct reference | **1.0e-14** |
| A, B | Si2 PAW, same | the same three | 1.27e-1; 7.8e-15; **6.2e-15** |
| C | platinum, `pt-soc-nosym.in` | the spinor prototype started from `S^(-1/2) chi`: `mu_0` per orbital | 1.000000 (all 12, weights summing to 1) |
| C | same | its moments against the dense ones, N = 1000 | 9.5e-13 |
| C | same, N = 500 (HWHM 0.0425 Ry at `E_F`) | total curve against the SCF's projections through the same kernel, window up to 1.514 Ry (lowest empty band 1.7265 Ry, less five widths); worst orbital; count of the 12 below `E_F` | 1.6e-4 of the peak; 1.9e-4; 8.70798 against 8.70833 |
| C | same, N = 1000 (HWHM 0.0212 Ry) | the same, window up to 1.621 Ry | 3.6e-4; 3.6e-4; 8.93117 against 8.93152 |

Reading. The corrected start meets the SCF's projections to a few 1e-4 of the peak at both
broadenings, and the gap does not fall with N: the KPM side meets the dense eigenpairs to 1e-12, so
what is left is the SCF states' own error (eigenvalues 1.1e-5 Ry off the dense ones at
`conv_thr = 1e-8`) and the kernel tail of the states above `nbnd`. The bound for S2 is therefore set
by the SCF's convergence. It grew from 1.6e-4 to 3.6e-4 when the kernel narrowed by two, which is
the shape of an eigenvalue error over the width (1.1e-5 Ry over 0.021 Ry), so a bound without N is
not a bound: the proposal is 2e-3 of the peak **at N = 1000** (HWHM 0.021 Ry at `E_F`), five times
the reading, and a narrower kernel reads worse until `conv_thr` is tightened. The executor shows the
gap at two `conv_thr` (1e-8 and 1e-10, **expected** to fall) before fixing the bound. The shipped
rule misses by 0.70, more than 1e3 times the agreement.

---

## 4. What QE and Elk do

Neither has a kernel polynomial trace, with or without spin-orbit coupling. Grep over the whole
vendored tree `quantum_espresso/qe-7.5-ReleasePack/qe-7.5/`, every file type: `chebyshev` matches 0
files and `kernel polynomial` 0; the whole word `kpm` matches one file, `CPV/src/exx_vofr.f90:427`,
where it is a finite-difference index (the `EPW/src/*` hits of a substring grep are k-point names
such as `kpmq`). The Elk source at `/u/40/ladovj1/data/Documents/programs/elkpy/build/elk/src/` holds
422 entries, 103 of which match `spinorb` or `spinpol`, so the grep reads real source; none matches
`kernel polynomial`, `chebyshev` or `kpm`. So the `QE` and `Elk` ticks of
the README row stay empty, and the check is the identity of section 2.4. The PDOS the KPM is compared
against in 2.4.3 is `projwfc.x`'s through `test_spinor_pdos.py`.

---

## 5. Decisions (taken by the Fable review of 2026-11-27, through the coordinator)

The review confirmed the central claim on its own run (moments of `S^(-1/2) H S^(-1/2)` against
`eigh(H, S)` on fcc Pt with spin-orbit coupling: 3.6e-15 ultrasoft, 5.6e-15 PAW; `S` from the factors
against `apply_s`: 7.6e-16 and 2.0e-15) and the defect of section 2.5 (`mu_0` 1.798 and 1.849, moments
1.273e-1 off, corrected 1.0e-14). Verdict: proceed after the changes below, which this section and the
ones after it carry.

**D0. The start vector is P204, not this plan.** Stage 0 of the first version is its own phase,
P204, on branch `kpm-pdos-start` from master `1dfaa376` (P203 merged), implemented by another agent:
`raised_vectors` and `_raised` deleted, a jitted `map_k` kernel for `S^(-1/2) chi`,
`test_kpm_overlap.py` retargeted to `p = -1/2`, the variate block untouched, the convention
`chi = S phi_L` documented in `atomic_orbitals`. **This plan depends on P204 and rebases on it**;
the spinor PDOS start is P204's kernel applied with the spinor `S^(-1/2)`. P204's charge check
(the T0c of the first version) carries its own bound; for the record of this plan: on the
ultrasoft and PAW Si2 cells the gap is 0.0286 Ry, and the corrected KPM charges meet the Löwdin
charges of `get_pdos` to 6.2e-4 at 0.005 Ry and 5.3e-5 at 0.0025 Ry.

**D1. One phase, one stage of code.** The spinor `M` is one code path for an uncoupled and a coupled
`qq_so`, and an uncoupled cell cannot test the layout of `Q`: on `si-nc-mag` the spin-swapped and
the channel-swapped `Q`, the zeroed off-diagonal blocks (m2) and `projectors.qq` (m1) are all the true
metric. So the gate of the code stage includes a coupled cell in a fast test, which kills the layout
mutants: the spin indices of `Q` swapped read 2.7e-2 and 3.1e-2 of `mu_0` (US, PAW), the channel
indices swapped 5.3e-2 and 5.2e-2, and `qq_so.reshape(2 nkb, 2 nkb)` without the transpose gives an
`M` that is not positive definite (the reviewer's numbers). No guard on the structure of `qq_so` is
needed for the operator.

**D2. Unfolded only.** The spinor wrapper uses `S^(-1/2) (H (S^(-1/2) psi))`, about three times the
nonlocal cost of `H` alone. `fold=True` on a spinor takes the unfolded form, as `_foldable` already
routes DFT+U. The spinor fold (`A U2` with four spin blocks on a magnetic run, one more
`(nk, 2 npwx, 2 nkb)` table) is a later item with its own timing, recorded as outstanding.

**D3. `spin_resolved=True` runs on an uncoupled `qq_so` and is refused on a coupled one.** The
refusal sits at the door of `run_kpm_dos` beside the #27 check, reads `calculation.qq_so` (coupled
means `max |qq_so[0,1]| > 0` or `max |qq_so[0,0] - qq_so[1,1]| > 0`), never `lspinorb`, and costs no
recursion. Message: "spin_resolved on an ultrasoft or PAW dataset with spin-orbit coupling is not
implemented: qq_so does not commute with sigma, so the spin of a state is <x|Sigma|x> with the
augmented spin operator of the fully relativistic dataset (the fcoef sandwich of qq with sigma),
which is not built; the total and projected DOS run". The uncoupled run is checked with a control
(T7).

**D4. A subclass.** `SymmetrizedSpinorHamiltonian(SymmetrizedHamiltonian)` exposes `_as_state`,
`state_mask`, `state_kinetic`, `ndim` and `npol` by delegation, so `live_mask`, `spin_resolved_dos`,
`point_vectors` and `primitive_subset` read it as a spinor, and every
`isinstance(..., SymmetrizedHamiltonian)` check still holds. A static `npol` on the one class would
make `hasattr(_as_state)` true for a collinear wrapper too. `basis` is `(nk, npwx, nkb)`, one QR per
k-point shared by the two components, and `shifted` is `(nk, 2 nkb, 2 nkb)`.

**D5. DFT+U: a wiring check in the harness.** One spinor DFT+U cell on an augmented dataset, the
moments of the wrapper against `eigh(matrix_by_application, S)`. This is a wiring check (the
unfolded apply calls `H`'s own `apply`, and the identity holds for any `H`), not an identity of the
route. If it is not measured, DFT+U on an augmented spinor KPM is refused by name. The collinear
augmented KPM with DFT+U, which runs today with no check, goes to `OPEN.md` as a finding.
**`lelfield` is not reached**: `h.berry` is set only inside the SCF loop (`scf/driver.py` near line
10092), not by `fixed_density_hamiltonians`, which every KPM trace uses. The first version's "the
unfolded apply carries `lelfield`" is therefore plausibly unreachable, and no `berry` refusal is
added unless a facade input is shown to reach it.

**D6. The spiral keeps a refusal inside `symmetrized`, and no spiral generality is written.** G1 is
the only refusal in `symmetrized`, and `kpm_setup`'s spiral pre-check covers the facade only, so a
direct call of `symmetrized` with an augmented spiral would build one QR from one sphere and give a
wrong operator with no error. So G1 is narrowed, not removed: it refuses `hamiltonian.spiral`
("the KPM overlap of a spin spiral is not implemented: its two spinor components have their projector
tables on two spheres, k + q/2 and k - q/2"), with a sibling test that calls `symmetrized` directly
(T-R5). The setup is written for one table per k-point; the `_rows` generality of the first version is
dropped, since it would be code for a regime with no test. The spiral item adds it with its own check.

**D7. A non-positive `M` is refused where it is made.** A wrong `qq_so` layout or a broken dataset
gives `M` with an eigenvalue at or below zero, `values ** -0.5` gives NaN, and the first message the
user sees is `check_moments`' "the interval misses part of the spectrum", which names the wrong
cause. A host-side check after the setup (outside any jit: the smallest eigenvalue of `M` over the
k-points, which `eigh` inside `_spinor_overlap_factors` already computes and can return) raises
naming the overlap: "the overlap S of this run is not positive definite at k-point ik (smallest
eigenvalue of M ...): the augmentation matrix qq_so is not a metric". Added for the collinear
setup too, since it shares the form. A test sets the condition by hand (a `qq_so` scaled so that `M`
has a negative eigenvalue) and asserts the message (T-R6).

**Merge order.** P204, then this branch rebased on P204, then the spiral.

---

## 6. Stages

Each stage ends with its gating fast test passing, run as one file under `py1.sh` with
`-m 'not slow'`. Before stage 1, rebase `kpm-spinor-us` on the branch of P204 (or on master once
P204 is merged) and read its `kpm/overlap.py` and `kpm/traces.py`, since the PDOS start lives there.

### Stage 1. The spinor `S^(-1/2)`, every `qq_so`, the DOS and the PDOS

- `kpm/overlap.py`: `_spinor_overlap_factors(table, qq_so, exponent)` returning `(U, R, M^p - 1)` and
  the smallest eigenvalue of `M`, with `Q[(a,i),(b,j)] = qq_so[a,b,i,j]`
  (`qq_so.transpose(0, 2, 1, 3).reshape(2 nkb, 2 nkb)`) and one QR of the masked table per k-point;
  `_spinor_overlap_setup(hamiltonian, k_batch)` through `map_k`, reading `hamiltonian.qq` (never
  `projectors.qq`); `apply_spinor_power(basis, shifted, psi, mask)` on `(..., 2 npwx)`, split into
  components and masked; the subclass of D4 with `half_inverse` and the unfolded `apply`.
- `symmetrized`: G1 narrowed to `hamiltonian.spiral` (D6); a spinor that is not a spiral gets the
  subclass.
- D7's host-side check, for the spinor and the collinear setup.
- The PDOS start: P204's `S^(-1/2) chi` kernel, given the spinor wrapper's `basis` and `shifted`.
- Dtypes from the policy (`hamiltonian.dtype`), no literal; no `np.asarray` in the jitted paths.
- **Gate**: T1, T2 (uncoupled and coupled ultrasoft cells), T3, T4, T5, T-R5, T-R6.

### Stage 2. The rest of the default path and the refusals

- The control variate on the spinor wrapper (T6), the chunk (T8), `spin_resolved` (D3: T7 runs
  uncoupled with its control, T-R4 refuses coupled).
- The sibling refusals of G2 for an augmented spinor (T-R1 to T-R3), and D5's wiring check or its
  refusal.
- Docstrings of section 1.4 that P204 did not already change.
- **Gate**: T6, T7, T8, T-R1 to T-R4.

### Stage 3. The record, the slow tests, the notebook and the timing

Sections 9 and 10. The slow tests (S1, S2) are written and listed for the user, not run.

---

## 7. Validation

| # | what | cell | against (no shared machinery) | measured | bound | control and what it reads |
|---|---|---|---|---|---|---|
| V1 | `S` from the spinor factors | all five of probe1 | `apply_s` on the identity, unsymmetrised | 3.3e-16 to 1.1e-15 (probe1); 7.6e-16 and 2.0e-15 (review, Pt US and PAW) | 1e-12 | none needed |
| V2 | `S^(-1/2) S^(-1/2) S v = v` | all five | the dense `S` | 8.2e-16 to 2.3e-15 | 1e-10 (P171) | none needed |
| V3 | exact moments, uncoupled | `si-nc-mag`, `pt-soc0` | `eigh(H, S)` | 8.7e-16, 3.4e-15 | 1e-9 of `mu_0` | `S = 1`: 1.1e-1; on `pt-soc0`, `projectors.qq`: 9.3e-2 |
| V4 | exact moments, coupled | `pt-soc`, `pt-soc-mag`, `pt-paw-soc` | `eigh(H, S)` | 2.0e-15, 2.6e-15, 1.8e-15 (probe1); 3.6e-15 and 5.6e-15 (review) | 1e-9 of `mu_0` | off-diagonal blocks zeroed: 1.4e-2, 1.3e-2, 2.4e-2 at 15/120 Ry, 5.7e-3 on `pt-soc` at 10/80 Ry (`npwx` 59); spin indices of `Q` swapped 2.7e-2 and 3.1e-2, channel indices swapped 5.3e-2 and 5.2e-2, `Q` without the transpose: `M` not positive definite (review); `S = 1`: 1.0e-1, 7.6e-2, 1.6e-1 |
| V5 | spinor PDOS moments | `si-nc-mag`, `pt-soc`; `pt-paw-soc` slow | `atomic_projections(calculation, dense eigenvectors, symmetrize=False)`, the route held to `projwfc.x`, through `T_n(e_n')`; and the sum rule `mu_0(a) = sum_k w_k` for `"ortho-atomic"` and `"norm-atomic"` | the reference equals `|<chi|x>|^2` to 3e-15 on Pt (review); with the right start on platinum at 30 Ry, moments against the dense ones 9.5e-13 at N = 1000 and `mu_0` 1.000000 per orbital (probe4 C) | 1e-9 of the largest; `mu_0` to 1e-10 | the dense `<chi|S|x>` reference (P171's form) misses `atomic_projections` by 1.47 on US Pt and 0.81 on PAW Pt (review); the start `S^(1/2) chi`: 0.70 of the peak through the curve (probe2). The sum rule does not hold for `"atomic"` (1.994 and 1.952, review), which is not orthonormal |
| V6 | twice the collinear moments | nonmagnetic Si2, scalar US, `noncolin` against `nspin = 1` | P171's collinear route at the same density | **expected** round-off | 1e-10 of `mu_0` | none (the collinear route is the reference) |
| V7 | spin moments, uncoupled | `si-nc-mag` | `sum_n <x_n|sigma_i S|x_n> T_n` from `eigh(H, S)` | per state 9.1e-15 (`sigma_z`, dense only, probe1) | 1e-9 | `sum_n <x_n|sigma_i|x_n> T_n`, the spin without `S`: **expected** to miss by the augmentation part of the moment (not measured); on `pt-soc` the `sigma S` pair differs by 5.1e-3 per state, the reason for D3 |
| V8 | the variate unbiased | `si-nc-mag` | the exact trace, 8 seeds at R = 4, N = 40 | **expected** within 4.5 standard errors (P171 addendum) | 4.5 standard errors on every moment | the correction drawn on another k's key: **expected** a miss of several standard errors |
| V9 | the chunk | `pt-soc` | `k_batch=1` against `None` | **expected** 0.0 | 1e-12 | none |
| V10 | platinum PDOS, slow | `pt-soc-nosym.in` as committed | the SCF's `atomic_projections` through the same Jackson kernel, below the lowest empty band less five widths (2.4.3) | 1.6e-4 (N = 500) and 3.6e-4 (N = 1000) of the peak; counts below `E_F` 3.5e-4 apart (probe4 C) | 2e-3 of the peak at N = 1000, after the reading at two `conv_thr` (section 3.2) | the start `S^(1/2) chi`: 0.70 of the peak, count 24.77 against 8.93 (probe2) |
| V11 | the DFT+U wiring (D5) | one spinor DFT+U cell, augmented | `eigh(matrix_by_application, S)` | not measured | 1e-9 of `mu_0` | U = 0 against the plain run, **expected** equal |

---

## 8. Tests and memory

### 8.1 Fast tests, each under about 5 s (**expected**; the executor measures and moves a test to slow if it is above)

A new file `tests/unit/test_kpm_spinor_augmented.py`, with `jax.clear_caches()` in an autouse
fixture and the cells behind `lru_cache(maxsize=2)`. The cells at the starting density, no SCF, on
2x2x2 `nosym`, N = 40: `si-nc-mag` at 10/40 Ry and `pt-soc` (ultrasoft, coupled) at **15/120 Ry**,
probe1's cell, where the off-diagonal control reads 1.4e-2 against the 1e-3 of T5, a margin of 14.
At 10/80 Ry (`npwx` 59) the same control reads 5.7e-3, a margin of 5.7 only; the lower cutoff is
taken only if 15/120 Ry is above 5 s, and then the margin is stated in the test.

| # | test | asserts |
|---|---|---|
| T1 | `test_the_spinor_factors_rebuild_the_overlap` | V1 and V2, both cells |
| T2 | `test_the_exact_trace_is_the_generalised_spectrum` | V3 on `si-nc-mag`, V4 on `pt-soc`; on `pt-soc` it kills the layout mutants of D1 |
| T3 | `test_without_spin_orbit_the_trace_is_twice_the_collinear_one` | V6 |
| T4 | `test_the_projected_moments_are_the_s_projections` | V5 on both cells: the reference is `atomic_projections(calculation, states, symmetrize=False)` with `states` the dense `eigh(H, S)` eigenvectors at every k-point, padded to `ndim` and laid out `(1, nk, nbnd, 2 npwx)` with `nbnd` the largest live count (a padded column has zero weight); plus the sum rule for `"ortho-atomic"` and `"norm-atomic"` |
| T5 | `test_the_off_diagonal_spin_blocks_are_seen` | the control of V4 on `pt-soc`: the off-diagonal blocks zeroed miss by more than 1e-3 of `mu_0` while the true metric is under 1e-9 |
| T6 | `test_the_variate_is_unbiased_on_the_spinor_operator` | V8 |
| T7 | `test_the_uncoupled_spin_dos_is_the_augmented_one` | V7, and its control: the moments of `<x|sigma_i|x>` without `S` miss by more than a stated factor of the agreement |
| T8 | `test_the_spinor_overlap_does_not_depend_on_the_k_chunk` | V9 |
| T-R1 | `test_an_augmented_spinor_ldos_is_refused` | G2 for `get_kpm_ldos`, message has `S^-1 H` |
| T-R2 | `test_an_augmented_spinor_conductivity_is_refused` | G2 for `get_kpm_conductivity` |
| T-R3 | `test_an_augmented_spinor_unfolding_is_refused` | G2 for `get_kpm_unfolded` |
| T-R4 | `test_the_coupled_spin_dos_is_refused_at_the_door` | D3, with `kpm_moments` replaced by a function that fails, so the refusal costs no recursion; a `soc_scale = 0` run passes the door |
| T-R5 | `test_symmetrized_refuses_an_augmented_spiral` | D6: `symmetrized` called directly on the Hamiltonian of an augmented spiral (the `SPIRAL` input of `test_kpm_augmented.py`, starting density) raises the spiral message |
| T-R6 | `test_an_overlap_that_is_not_positive_is_named` | D7, the condition set by hand, the message names the overlap and not the interval |

### 8.2 Slow tests, written, marked `slow`, never run here

| # | test | what |
|---|---|---|
| S1 | T2, T4 and T5 on `pt-paw-soc` (probe1's cell), in the new file, `pytest.param(..., marks=pytest.mark.slow)` | V4 and V5 on PAW |
| S2 | `tests/regression/test_spinor_pdos.py::test_the_kpm_pdos_meets_the_projections`, on the module fixture `_projection` (its `projections` and `scf`; US, with PAW slow-marked as the file does), marked `slow` itself (probe4 C took 41 s) | V10 at the bound of section 3.2 |

The slow files to list for the user: the new file (S1) and `tests/regression/test_spinor_pdos.py`.

### 8.3 Memory

The spinor wrapper holds `U`, `(nk, npwx, nkb)` complex, the same table as P171, and `M^(-1/2) - 1`,
`(nk, 2 nkb, 2 nkb)`, four times P171's. In all `nk (npwx nkb + 4 nkb^2)` complex numbers, against
the state's `nk npwx 2` per random vector. Platinum at 30 Ry, `npwx = 286`, `nkb = 26`:
8 x (286 x 26 + 2704) x 16 B = 1.3 MB. On a 64-atom PAW cell with 8 channels an atom (`nkb = 512`,
P171) the small matrix is `4 x 512^2 x 16 B = 16.8 MB` per k-point, against `npwx nkb x 16 B` for `U`.
No deviation from QE's memory choices (QE has no such trace); the unfolded form holds no fold table
(D2).

---

## 9. Record entries (the executor writes them; grep each before stopping)

- **`PLAN.md` §3, a new P entry** (the next free number after P204), header with date, branch, files,
  tests. Why (OPEN Part XXXVI item 2); what was missing (D-1 to D-6); the numbers table of section 7
  with its control column, the probe numbers re-measured through the package; "Still refused, by
  name": the LDOS, the unfolding and the conductivity of any augmented run, `spin_resolved` on a
  coupled `qq_so` (D3), the spinor fold (D2), an augmented spiral (D6, item 1), and DFT+U if D5 was
  not measured; the tests, fast and slow (for the user); the timing; the deliverables not done.
- **P171**: a dated line under "Refused, still": the spinor runs since the new P entry. (Its
  correction for the start vector is P204's.)
- **`notes/incompat/kpm-spinor-us.md`** (this file): a fix log at the end.
- **`notes/INCOMPATIBILITIES.md`**: a line in "Closed since the notes were written" (there is no
  `I<n>` entry for this pair; the item came from `OPEN.md`).
- **`.claude/rules/scope.md`**: the KPM bullet; check with `grep -n P<n> .claude/rules/scope.md`.
- **`OPEN.md`**: item 2's heading `[closed <date> in P<n>: ...]` and a fix log after it; the collinear
  DFT+U KPM finding of D5 as a new open line.
- **`README.md`**: the KPM bullet (section 10); the `QE` and `Elk` ticks stay empty (section 4).
- **The guide**, `docs/guide/dos.md` (section 10), and `tools/check_guide.py` passing.
- **The notebook**: extend notebook 60 (`notebooks/60_kpm_density_of_states.ipynb`) with one cell:
  `get_kpm_pdos` of platinum with spin-orbit coupling beside `get_pdos`, the `5d` shells of the two
  `j`, one figure, the notebook under ten minutes (`.claude/rules/notebooks.md`).
- **The timing**: KPM against this code's own Davidson route (QE has no KPM, so there is no `pw.x`
  pair), on a spinor PAW cell large enough that the nonlocal products dominate, for instance a
  32-atom Pt supercell; too heavy here, so on D22 through the `remote-runs` skill, and
  `PERFORMANCE.md` gets the pair. Until then the P entry lists it under what is not done.

---

## 10. Guide text (simple English, for the executor to apply)

`docs/guide/dos.md`, the table "The density of states by KPM", replace the row

    | The same with a spinor | Error, scheduled | The overlap couples the two spin components and we have not checked that case. The diagonalisation route, `get_pdos()`, works for it. |

by

    | The same with a spinor, with and without spin-orbit coupling | Works | With spin-orbit coupling the overlap $S$ couples the two spin components. The code takes $S^{-1/2}$ of the whole spinor. |
    | `spin_resolved=True` with an ultrasoft or PAW dataset and spin-orbit coupling | Error | Here the overlap does not commute with the spin, and the code does not build the spin operator in this metric. Without spin-orbit coupling it works. |

the visible Limits bullet "KPM and the kind of dataset" by

    - **KPM and the kind of dataset.** The total and the projected KPM density
      of states work with ultrasoft and PAW datasets, also for a spinor with
      spin-orbit coupling. The local DOS, the unfolding and the conductivity by
      KPM need norm-conserving pseudopotentials.

and in "What we checked, and the numbers" add the row (with the executor's numbers):

    | The moments of the total and the projected KPM density of states of platinum with spin-orbit coupling, with an ultrasoft and with a PAW dataset | The dense generalized eigenproblem, and the projections of `get_pdos` | 1e-9. Without the spin-mixing part of the overlap they are wrong by 1 to 3 per cent. |

The correction of the silicon row at line 786 is P204's; if P204 did not write it, its text is:
"Before P204 the projected DOS of these datasets was wrong by 6 to 10 per cent."

`README.md:208-211`: "It works with norm-conserving, ultrasoft and PAW datasets, also for spinors
with spin-orbit coupling."

---

## 11. Where the spiral plan (`kpm-spiral`, Part XXXVI item 1) touches the same functions

| function | this plan | the spiral plan |
|---|---|---|
| `kpm/dos.py:require_a_kpm_regime` (233-237) | untouched | lifts the spiral refusal |
| `kpm/dos.py:kpm_setup` (422-427), the spiral pre-check before `symmetrized` | untouched | removes or narrows it |
| `kpm/overlap.py:symmetrized`, G1 | narrowed to `hamiltonian.spiral` (D6), with T-R5 | lifts it for an augmented spiral, with its own check: `diag(B(k + q/2), B(k - q/2))`, two QRs per k-point, a spin-diagonal `M` (the reader refuses spin-orbit coupling on a spiral) |
| `kpm/overlap.py`, the spinor setup | written for one table per k-point | adds the second table |
| `kpm/moments.py:live_mask` | untouched; the subclass delegates `_as_state` and `state_mask` | `SpinorHamiltonian.state_mask` already concatenates the spiral's two row blocks |
| the PDOS start (P204's kernel) | applied with the spinor `S^(-1/2)` | the spiral's spliced orbitals are `chi = S phi_L` too, so they start from `S^(-1/2) chi` |

Order (the review): P204, then this branch rebased on P204, then the spiral, which rebases on both.

---

## 12. The questions, as decided

The questions of the first version went to the Fable reviewer, whose answers the coordinator relayed
on 2026-11-27:

1. The `2 nkb` form is exact for any `qq_so`: yes (confirmed at 3.6e-15 US and 5.6e-15 PAW).
2. One phase (D1).
3. Unfolded only (D2).
4. `spin_resolved` refused on a coupled `qq_so`, keyed on `calculation.qq_so`, run uncoupled with the
   control of T7 (D3).
5. The subclass (D4).
6. One spinor DFT+U cell measured in the harness as a wiring check, refused by name if not measured;
   the collinear gap to `OPEN.md` (D5).
7. V10 slow; the fast gate is T4 with the `atomic_projections` reference.
8. P204, then this branch rebased on it, then the spiral.
9. Done as P204 (D0).
10. Keep `chi = S phi_L`, documented in P204.

Nothing is left for the user in this plan; P204 is the change a user sees, and its record says so.

---

## 13. Rules for the executor

- Read this file, `CLAUDE.md`, `.claude/skills/lift-a-refusal/SKILL.md` steps 3 to 8 and the
  trap list before code. P171, P174 and P204 are the model entries. Rebase on P204 first.
- Any Python through `/u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh`
  with `PYTHONPATH=<worktree>`, `defuqumat.__file__` printed once.
- Never run a test marked `slow`, `-m slow`, or a whole file without `-m 'not slow'`; never
  `tools/run_regression.sh`. The slow tests S1, S2 are written, marked and listed.
- Re-measure every probe number through the package; a number in section 3 is the prototype's.
- The new tests fail with the change reverted (check in a worktree of the P204 base), and each mutant
  dies in a fast test, the layout mutants on the coupled `pt-soc` cell (on `si-nc-mag` they are the
  true metric): (m1) `projectors.qq` for `hamiltonian.qq`; (m2) the off-diagonal spin blocks dropped;
  (m3) `Q` laid out without the transpose (dies in T-R6's check, `M` not positive); (m3b) the spin
  indices of `Q` swapped; (m3c) the channel indices swapped; (m4) the wrapper's live mask the
  component mask; (m5) the PDOS start `S^(1/2) chi`; (m6) the D3 door check keyed on `lspinorb`
  instead of `qq_so` (a `soc_scale = 0` run must pass it); (m7) G1 removed (T-R5).
- Trap check on the diff (`trap-check` skill): no `np.asarray` in a jitted path, no hardcoded dtype,
  the k axis through `map_k`, a refusal that fires is tested (T-R1 to T-R6).
- The diff is read a second time by a Fable agent (physics code and test bounds).
- No push, no merge, no ssh without the coordinator.

---

## Fix log, 2026-11-28 (P205, executed on branch `kpm-spinor-us` rebased on master `e0008cd1`)

**Stage 1, `c68ec4dd`.** `kpm/overlap.py`: `spinor_q` (the layout of `Q`), `_spinor_overlap_factors`
(one QR of the masked table, `M` of side `2 nkb` from `hamiltonian.qq`, its smallest eigenvalue),
`spinor_overlap_powers`, `_spinor_overlap_setup` (through `map_k`), `apply_spinor_power`,
`SymmetrizedSpinorHamiltonian` (D4, always unfolded, D2), `half_inverse_vectors` on the spinor
`S^(-1/2)` (the PDOS start of P204), G1 narrowed to `hamiltonian.spiral` (D6), and `require_a_metric`
(D7), which the collinear setup calls too (`_overlap_factors(smallest=True)`; the public returns of
`overlap_power`, `overlap_powers` and `_fold` are unchanged). **Stage 2, `a1b3d1c4`.** `kpm/dos.py`:
`couples_spin`, the D3 refusal at the door of `run_kpm_dos` (after `_on_the_whole_grid`, so the
`Calculation` exists, and before `kpm_setup`) and inside `spin_resolved_dos` for a direct call; the
module docstrings of `dos.py` and `traces.py`. **Stage 3** is the record: `PLAN.md` P205 and a dated
line under P171, `OPEN.md` Part XXXVI item 2 closed and Part XXXVII item 2 opened (the collinear
augmented KPM with DFT+U, D5), `notes/INCOMPATIBILITIES.md`, a new KPM bullet in
`.claude/rules/scope.md` (the plan's section 9 named a KPM bullet that did not exist), the README's KPM
row, the DOS and spin-orbit pages of the guide.

**Every number of section 3 was measured again through the package** (`probe5.py` on the 2x2x2 grid of
the plan and on the two shifted k-points of the tests, `probe5-2x2x2.log`, `probe5-2x1x1.log`,
`probe5-2x1x1-paw.log`; `probe6.py`, `probe6.log`, `probe6-twice.log`; `probe7.py`, `probe7.log`). The
table is in `PLAN.md` P205. Three readings differ from the plan:

- **The tests run on two shifted k-points (`2 1 1 1 1 1`), not on the 2x2x2 grid.** The exact trace took
  7 to 10 s a cell there, above the 5 s line of a fast test. The identities hold at any k-point (3.6e-15
  on `pt-soc` with two k-points), but the off-diagonal control of T5 reads 6.1e-3 there against 1.5e-2
  on 2x2x2, so its margin over the bound 1e-3 is 6, not 14, and the test says so.
- **The control of V8 in the plan is not a control.** A correction drawn on another seed's key stays
  unbiased (z 2.3 against 2.1), since the Ritz block does not depend on the key; only the variance
  reduction is lost. The biased control is the projection subtracted without its mean added back
  (z = 191).
- **V10 falls with `conv_thr` as the plan expected**: 3.1e-4 of the peak at `conv_thr = 1e-8` and
  1.0e-5 at 1e-10 (N = 1000), so the bound of S2, 2e-3 at N = 1000, is set by the committed `conv_thr`.

**D5 was measured, so DFT+U is not refused**: 8.4e-15 (Ni, scalar US, `nspin_mag = 4`) and 7.9e-15 (Fe,
fully relativistic, `lda_plus_u_kind = 1`) of `mu_0` against `eigh(matrix_by_application, S)`, the
Hubbard term worth 2.2e-2 and 1.6e-3 (the first harness run used `matrix`, which already holds the
Hubbard term, as its control; it read 7.5e-15 and was replaced by the Hamiltonian with `hubbard = None`).

**Questions decided inside the work, each with the safer option.** (1) `spin_resolved_dos` called
directly on a coupled wrapper refuses as the door does (otherwise it returned the wrong spin trace
with no error). (2) T3 (V6, the spinor against the collinear run) is slow (9.5 s, two cells built; it
passed once when it was fast, and the harness reads 3.7e-16); T2 on `si-nc-mag` is the uncoupled
identity in the gate. (3) T7 calls `spin_resolved_dos` with 20 moments, and the door path of
`run_kpm_dos(spin_resolved=True)` is covered by T-R4 and by `probe6.log` (40 moments, 3.5e-14).

**Mutants**, all applied to the committed code and each killed by a fast test (`mutants/*.log`): m1
(T1, T2, T4 on `pt-soc`, T-R6), m2 (T1, T2, T4 on `pt-soc`), m3 (T1, T2, T4, T5, through the D7
refusal), m3b and m3c (T1, T2, T4 on `pt-soc`), m4 (T2, T4, T5), m5 (T4), m6 (T-R4), m7 (T-R5), m8 the
metric check removed (T-R6), m9 the check inside `spin_resolved_dos` removed (T-R4), m10 G2 skipped for
a spinor (T-R1 to T-R3). On master `e0008cd1` 13 of the 16 fast tests fail and T-R1 to T-R3 pass, as
they assert a refusal master already had (`mutants/master-e0008cd1.log`).

**Not done.** The timing pair against the Davidson route on D22 (no ssh in this session). The
notebook 60 cell: a platinum spin-orbit PDOS beside `get_pdos` needs a comparison in a metal, where the
kernel's tail at the Fermi level sets the difference, and that comparison and the re-execution of the
notebook under the 4 GB cap were not measured; it is listed in P205 as a debt.

**After the Fable read (2026-11-28, `d3b16498`).** The second read found no wrong number on the facade.
It found that the two shifted k-points of the first test mesh were `k` and `-k` with full spheres (so no
mask in the gate), that `sigma_z` was zero against zero in T7, and four direct callers that returned a
wrong number with no error (`kpm_moments` and `spin_resolved_dos` on an unwrapped augmented
Hamiltonian, `spinor_overlap_powers` on a spiral or a non-positive `M`, the collinear `overlap_powers`
on a spinor). All are fixed, the tests run on `3 1 1 0 0 0` with padding asserted, the silicon moment
is at `angle1 = 45`, and `pt-soc0` has its own identity. The numbers on the new cells are
`probe5-3x1x1.log` and `probe6-3x1x1.log`; the addendum of `PLAN.md` P205 has them. Mutant m11 (the new
guard removed) dies in the new test; m12 and m13 (the masks of `apply_spinor_power` and of the table
removed) are equivalent, since the projector table is already zero on the padding.

**Closing runs (`d3b2a176`).** The ten fast files pass, one per capped process (`fast/*.log`, numbers
in `PLAN.md` P205). The layout mutants m1, m2, m3, m3b, m3c were run again on the committed tests and
each dies (`mutants/head-*.log`).
