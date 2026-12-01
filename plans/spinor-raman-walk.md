# The Raman tensors of a spinor, walked over k

Status: a plan, with no code under `defuqumat/` or `tests/` written. Written on 2026-12-01
against master `2f0d9027`. It is one piece of Phase 4 of `plans/memory-management.md`.
The probes and their logs are in `notes/spinor-raman-walk/`, and every number below names
its log. This plan wants a second read by another agent before any code, given the code and
the logs and not the conclusions (`CLAUDE.md`, "Which model runs an agent").

## The question, and the short answer

Can `get_raman_tensors` and `get_vibrational_spectrum` of a noncollinear run without a
magnetization (a spinor, `npol = 2`, with or without spin-orbit coupling) walk the k axis a
chunk at a time, as a collinear run does?

Yes, and less is missing than the guards say. We measured it with the package untouched.

- For a norm-conserving spinor nothing is missing. With the two routing rules bypassed from
  a probe, the walked Raman tensors and the walked dynamical matrix are the whole-k ones to
  between 1e-15 and 1.5e-13, at one k-point a chunk and at a chunk that pads.
- For an ultrasoft or PAW spinor exactly two passes of `response/chunked_phonon.py` contract
  the collinear `qq`. Today a spinor that reaches them stops on a shape error, so it cannot
  give a wrong number silently. With these two passes given their spinor form in a
  prototype, the walked route is the whole-k one to the same level, and each of four
  wrong rules misses by 5e-6 or more on the force constants.
- With spin-orbit coupling the same holds: 1.6e-14 on the Raman tensors of trigonal Se,
  on the cell where the walked strain derivative is 4.5e-7 off (`OPEN.md` Part XXXIV
  item 1). That defect is the strain coordinate's and does not touch this phase.

So the work is two small branches, three routing rules, the tests, and the record. The
whole-k route does not change and stays selectable with `memory_mode='speed'`.

## Where a spinor stops today

Three rules send a spinor to the route that holds every k-point at once.

- `response/nonlinear.py:502-510`: `raman_tensors` asks `_streams` with `whole_k="the
  spinor's overlap qq_so in the walked displacement response"` for every `noncolin` run.
- `response/phonon.py:2459-2466`: `_walk_lacks` names "the spinor's overlap qq_so and its
  spinor energy" for `noncolin` with `nspin_mag == 1`. Then `dynamical_matrix` drops a
  walked response it was handed and solves again whole-k (`phonon.py:439-444`). This is
  the branch `vibrational_spectrum` reaches (`response/spectra.py:677-685`).
- `response/phonon.py:494-506`: a `noncolin` run that would be solved on the walk raises
  "the chunked route ... has the collinear overlap qq and no spinor energy".

On a CPU the first two are silent (`response/efield.py:615-632` warns only for a host store
or a card). The cost is on record: the Raman tensors of `alas-piezo-tiny-paw.in` as a
spinor, two atoms and 8 k-points, died at the 6 GB cap of a D22 slot (`OPEN.md` Part XXXIV
item 2, `notes/incompat/spinor-third-harness/logs/d22/id-alas-paw-walk.log`). That process
had run three piezoelectric arms and a scalar Raman arm before it, as its log shows. In a
fresh process with nothing in the kernel cache the same whole-k step peaks at 5.1 GB,
and the walked one at 4.1 GB (the section on memory). The stores of that cell are 9 MB,
so both peaks are working sets and compiled code. On a cell this small the walk buys a
fifth of the peak. What it buys on a larger sphere is the part that grows with `nk`.

## What the walked route does with a spinor, pass by pass

We read every pass of the walked route as the code is now. "Carries a spinor" means that
the pass takes its spin structure from an object that already has a spinor branch.

| stage | pass, file:line | what it contracts | spinor today |
|---|---|---|---|
| states | `refined_states(stream=True)`, `response/electrostriction.py:363-371` | the Hamiltonian's own `apply` | carries a spinor |
| field walk | `response/chunked.py` `bare`, `respond` (the solver on a chunk) | `SternheimerSolver` (noncolin branches at `sternheimer.py:1008`, `:1097`, `:1290`) | carries a spinor |
| field walk | Born split, `response/chunked.py:706-719` | `dvan_so`, `qq_so`, the spinor constraint | carries a spinor (the model for the fix) |
| displacements | `bare`, `chunked_phonon.py:546-562` | `moved.hamiltonian`, `apply_s` (`qq_so`, `scf/driver.py:3947-3965`) | carries a spinor |
| displacements | `mixed`, `overlap_matrix`, `chunked_phonon.py:570-575` | the scalar `qq` on an `npwx` long band | **collinear** |
| displacements | `orthogonal`, `embed`, `:531-539` | `-1/2 psi S'`, shape free | carries a spinor |
| displacements | `sums`, `:541-544`; `forward`, `:666-672` | `Calculation.becsum(rows=)`, `smooth_density(rows=)` (`driver.py:5731-5762`, `:6527-6551`) | carries a spinor |
| displacements | `moved_density`, `:591-598` | `augmented` at `nspin_mag = 1` | carries a spinor |
| displacements | `respond`, `chunked_phonon.py:281-314` | the field's `respond` pass | carries a spinor |
| displacements | `multipliers`, `:614-630` | `born._multiplier_response`, `local_perturbation` | carries a spinor |
| matrix, norm-conserving | `global_nc`, `:640-646` | the density alone | carries a spinor |
| matrix, norm-conserving | `pull_nc`, `:648-661` | `forces.chunked._separable` (noncolin branch at `forces/chunked.py:165-168`) | carries a spinor |
| matrix, augmented | `global_us`, `:674-714` | `augmented`, `onecenter`, `potential` | carries a spinor |
| matrix, augmented | `separable_us` in `pull_us`, `:716-724` | `moved.kinetic`, `dij`, `qq`, the scalar constraint | **collinear** |
| third derivative | `raw`, `forward`, `global_`, `chunk`, `chunked_third.py:183-309` | the Hamiltonians, `becsum`, `smooth_density`, `block_matrix` over `nspin_mag` | carries a spinor (P202's probe, `notes/incompat/spinor-third.md` section 1.2) |
| metal | `ldos`, `shift`, `chunked_phonon.py:600-612` | the solver | not measured for a spinor |

So two passes are collinear, and both belong to an ultrasoft or PAW dataset only.

**The overlap derivative `S'_mn = <psi_m|dS/du|psi_n>`** (`chunked_phonon.py:570-575`). The
spinor form is the whole-k one, `phonon.overlap_derivatives` (`phonon.py:1316-1332`): the
band of length `2 npwx` is cut in its two components, both are projected on the same
`vkb`, and the metric is `qq_so`:

```python
pair = occupied.reshape(occupied.shape[:-1] + (2, npwx))
becp = jnp.einsum("kgc,sknag->sknac", vkb.conj(), pair)
return jnp.einsum("skmai,abij,sknbj->skmn", becp.conj(), qq_so, becp)
```

**The frozen energy of the pull-back, `kinetic + nonlocal - Tr[Lambda (S - 1)]`**
(`chunked_phonon.py:716-724`). The walked Born charges already have the same function with
its spinor branch (`response/chunked.py:706-719`): `state_kinetic` for `kinetic`,
`_spinor_projector_energies` with the bare `dvan_so` and `qq_so`
(`forces/energy.py:1072-1127`), `_spinor_constraint_energy` with `qq_so`
(`forces/energy.py:1040-1069`). The collinear branches of the two copies are the same
text. So we do not write a second spinor copy. We move the function of `chunked.py` to
module level and call it from both.

In QE the same objects are `s_psi_nc` (`PW/src/s_psi.f90:345-350`), `compute_deff_nc`
(`PW/src/compute_deff.f90`) in `dvqpsi_us_only.f90:101-178` and `drhodvnl.f90:87-138`, and
the `int1_nc`, `int4_nc`, `int5_so` terms of `addusdynmat.f90:54-172`. We do not
transcribe them, since the perturbations here are `jvp` through `at_positions`. They are
the reference for the index order below. `ph.x` has the dynamical matrix of a spinor and
refuses its Raman tensor (`phq_readin.f90:817-818`), so for the Raman tensor the only
reference is our own whole-k route.

## The conventions, and the number that pins each

The whole-k spinor route is the measured one (I3: the relativistic ultrasoft AlAs triplet
at 376.7178 against `ph.x`'s 376.7141 cm^-1, and the control `1 x qq` moving bismuthene's
`E_2g` from 118.18 to 174.29 cm^-1, `phonon.py:2192-2250`; P202 for the Raman tensor). So
every convention is pinned by asking that the walked pass gives the whole-k number, and by
a wrong rule that must not.

| question | the convention | where it is written | the number that pins it |
|---|---|---|---|
| layout of a spinor band | one vector of length `2 npwx`, up first, both components on the same `vkb` | `forces/energy.py:1061-1063`, QE's `evc(1:npw)`, `evc(npwx+1:npwx+npw)` | a collinear contraction fails to broadcast: `ValueError: Size of label 'g' for operand 1 (190) does not match previous terms (380)` at `chunked_phonon.py:574` (`d22/logs/sius-walk1-bare.log`) |
| layout of `becp` | `becp[s, k, n, a, i] = <beta_i|psi_n^a>` | `phonon.py:1326-1329`, QE's `becp%nc(ikb, ipol, ibnd)` | S' walked against whole-k: 0.0 on 2.2e-2 (`logs/pass-level-alasfr.log`) |
| which spin index of `qq_so` is the row | `qq_so[a, b, i, j]`, `a` with the bra, as `(S psi)^a = sum_b qq_so[a, b] becp^b` | `scf/driver.py:2637`; QE's `ijs = 2 (a - 1) + b`, `s_psi.f90:345-350` | spin pair transposed: S' moves by 1.4e-4 on 2.2e-2 (6.3e-3 relative), the same log |
| `qq_so` or `1 x qq` | `qq_so`; the scalar `qq` on each component is the j-averaged operator | `phonon.py:1306-1315` | `1 x qq`: S' moves by 4.5e-2 on 2.2e-2, the same log |
| `dvan_so`, bare or screened | the bare `dvan_so`, as the collinear branch takes `dij` | `forces/energy.py:1087-1094` | frozen energy over chunks against `energy_at(spinors=True)`: 3.6e-15 on 21.8; `dvan_so` transposed: 3.6e-5 (the same log) |
| the constraint's metric | `qq_so` inside the Gram matrix, `Lambda` with no spin index | `forces/energy.py:1040-1069` | `qq_so` transposed: 6.3e-6 on a constraint term of 0.62; `1 x qq`: 0.115 (the same log) |
| the signs | `ort = -1/2 psi S'`; `kinetic + nonlocal - norm`; `+1/2 (eps_n - eps_m) S'_mn w_n` in `dLambda` | `chunked_phonon.py:535-539`, `:724`, `:627-630` | not spin dependent; the collinear walk already carries them, and the route identity below would read them at order one |
| `becsum` | `sum_bec`, then `add_becsum_so` with `fcoef`, to `nspin_mag` real components | `scf/driver.py:5800-5828` | already the walk's (`Calculation.becsum(rows=)`); the route identity on the relativistic cell reads it |

The pass-level numbers are on random bands, on the fully relativistic ultrasoft AlAs pair
of `alas-epsilon-us-soc.in` at 12/48 Ry on `2 2 2`, where the spin off-diagonal block of
`qq_so` is 11 per cent of its largest element. They take 16 s here with no SCF.

## What we measured while planning

Every run is on D22, one core, master's package (worktree at `b8573f65`, which has no
difference from `2f0d9027` under `defuqumat/`). Each pair of routes reads one saved ground
state, so the difference is the route's. The stops are `tr2 = 1e-24` and a CG threshold of
1e-12 unless said. "Walked" is memory mode with a host store. The probe is
`notes/spinor-raman-walk/probe.py`. The differences are relative to the largest element.

| row | cell | walked arm | Raman tensors | force constants | frequencies, cm^-1 |
|---|---|---|---|---|---|
| 1 | AlAs, norm-conserving, no spin-orbit (`alas-raman.in`, 10 Ry, `2 2 2`) | 1 k-point a chunk | 3.4e-14 | 1.8e-14 | 6.5e-12 |
| 2 | the same | 3 a chunk (3, 3, 2 and a padded row) | 4.1e-14 | 6.4e-14 | 2.5e-10 |
| 3 | the same with its point group (`alas-raman-wedge.in`, 8 of 64 points) | 3 a chunk | 4.0e-14 | 8.7e-14 | 1.5e-9 |
| 4 | row 1's cell, the matrix solved by `dynamical_matrix` itself | 1, and 3 | | 2.7e-14, 1.8e-14 | 1.5e-10, 1.4e-10 |
| 5 | Se with spin-orbit coupling at 12 Ry (`se-trigonal-soc.in`, norm-conserving) | 1 | 1.3e-14 | 8.4e-14 | 1.1e-10 |
| 6 | the same | 3 | 1.0e-15 | 1.0e-13 | 1.3e-10 |
| 7 | Se at the committed 20 Ry, the cell of `OPEN.md` XXXIV item 1 | 1 | 1.6e-14 | 1.5e-13 | 1.1e-10 |
| 8 | Si, ultrasoft, no spin-orbit (`si-us-nosym.in`), prototype | 1 | 4.0e-14 | 2.6e-14 | 1.3e-10 |
| 9 | the same | 3 | 4.3e-14 | 3.8e-14 | 4.2e-11 |
| 10 | Si, PAW, no spin-orbit (`si-paw-nosym.in`), prototype | 1 | 8.8e-15 | 3.2e-15 | 1.1e-11 |
| 11 | the same | 3 | 3.1e-14 | 7.9e-15 | 4.6e-11 |
| 12 | AlAs, ultrasoft, fully relativistic (`alas-epsilon-us-soc.in` on `2 2 2`, 20/160 Ry), prototype | 1 | 2.1e-14 | 1.8e-14 | 1.6e-10 |
| 13 | the same | 3 | 9.5e-14 | 6.7e-15 | 3.9e-11 |
| 14 | AlAs, PAW, no spin-orbit (`alas-piezo-tiny-paw.in`), the cell of the kill, prototype | 1, and 3 | 2.6e-14, 2.8e-14 | 8.0e-14, 1.8e-14 | 1.1e-10, 7.5e-12 |
| 15 | row 8's cell, the matrix solved by `dynamical_matrix` itself, prototype | 3 | | 4.0e-15 | 1.9e-11 |
| 16 | row 12's cell, the same | 1 | | 1.1e-14 | 9.0e-11 |
| 17 | row 12's cell with its point group (3 of 8 points), prototype | 2 a chunk (2, 1 and a padded row) | 1.8e-15 | 4.7e-15 | 4.6e-11 |
| 18 | row 14's cell at one k-point (`1 1 1`), prototype | one chunk | 3.7e-14 | 2.2e-14 | 6.1e-12 |
| 19 | Si, PAW, no spin-orbit, with its point group (`si-epsilon-paw.in` as a spinor, 10 points of a shifted grid), the matrix solved by `dynamical_matrix` itself, prototype | 3 (3, 3, 3, 1 and two padded rows) | | 1.6e-15 | 2.7e-11 |

Each number is `max|walked - whole| / max|whole|`, and the frequencies are absolute. The
largest elements are 3.1 to 68.6 for the Raman tensors and 0.19 to 0.37 Ry/bohr^2 for the
force constants. The logs are `d22/logs/<tag>-whole.log` and `<tag>-walk<n>.log` with the
tags `alas`, `alasw`, `se12`, `se20`, `sius`, `sipaw`, `sipaww`, `alasfr`, `alasfrw`,
`alaspawk1`, `alaspaw`
(its whole-k arm is `alaspaw-whole-10g-tight.log`, under a 10 GB scope), and
`d22/logs/compare.log` holds every difference.

`vibrational_spectrum` asks for the Born charges by default (`infrared=True`,
`spectra.py:607`), and the walked field response computes them with its own spinor branch
(`chunked.py:709-719`). Inside the same Raman call, walked at 3 a chunk against whole-k:
1.0e-14 on the Born charges of row 1's cell, 4.9e-14 on row 8's and 2.6e-14 on row 12's
(`d22/logs/alas-born-*.log`, `sius-born-*.log`, `alasfr-born-*.log`).

Three things the table does not say by itself.

- **The prototype is the plan's code.** `probe.prototype` takes the source of
  `chunked_phonon._phonon_passes`, replaces the two collinear blocks by the spinor forms
  above, and executes it in the module. Rows 8 to 19 are that code. Without it the walk of
  row 8 stops at `chunked_phonon.py:574` with the `ValueError` quoted above.
- **The wrong rules, on the relativistic cell of row 12** (one k-point a chunk, against
  the same whole-k arm, `d22/logs/alasfr-walk1-<rule>.log`):

  | wrong rule | Raman tensors | force constants | frequencies, cm^-1 |
  |---|---|---|---|
  | `1 x qq` for `qq_so` in `S'` | 0.17 | 0.11 | 60.4 |
  | the spin pair of `qq_so` transposed in `S'` | 2.1e-5 | 5.3e-6 | 4.8e-2 |
  | `1 x qq` for `qq_so` in the frozen energy | 2.1e-14 | 1.8e-2 | 0.86 |
  | the spin pairs of `dvan_so` and `qq_so` transposed in the frozen energy | 2.1e-14 | 5.2e-4 | 2.9e-2 |

  The right rule reads 2.1e-14 and 1.8e-14 (row 12). So the smallest wrong rule is 5.3e-6
  on the force constants, eight orders above the identity. The last two rows also say that
  **the Raman tensors do not read the frozen energy at all**: only the dynamical matrix
  does. A test of the Raman tensors alone would pass with that pass wrong, so the matrix
  identity is part of the acceptance and not an extra.
- **The stops matter.** At `tr2 = 1e-14` and a CG threshold of 1e-10 the same two routes
  are 3.8e-12 apart on the Raman tensors of AlAs at 25 Ry with 8 k-points, and 9.1e-9 with
  27 (2.7e-8 on the force constants, 1.9e-4 cm^-1). A band's CG stops a step apart on the
  two routes, as `tests/regression/test_streamed_third.py:72-76` already says for a
  collinear run. So the identity is taken at `tr2 = 1e-24` and 1e-12.

Row 7 also says something about `OPEN.md` Part XXXIV item 1. The three passes of
`chunked_third.py` are the same for a displacement and for a strain. On the cell where the
walked strain derivative is 4.5e-7 from the whole-k one, the walked displacement
derivative is 1.6e-14 from it. So that defect is in what the strain coordinate adds.

## Which regimes the walk takes

A regime walks only where the walked route was put against the whole-k one. Everything
else keeps the route or the error it has today, by name.

| regime | Raman tensors and spectrum | dynamical matrix | the guard, and why |
|---|---|---|---|
| norm-conserving spinor, no spin-orbit coupling | walks | walks | measured, rows 1 to 3 |
| norm-conserving spinor with spin-orbit coupling | walks | walks | measured on Se, rows 5 to 7 |
| ultrasoft spinor, scalar relativistic | walks | walks | measured with the prototype, rows 8 and 9 |
| PAW spinor, scalar relativistic | walks | walks | measured with the prototype, rows 10, 11, 14, 18 and 19 |
| ultrasoft spinor, fully relativistic | walks | walks | measured with the prototype, rows 12, 13 and 16, and by the wrong rules |
| spinor on a symmetry-reduced k-set | walks (a PAW wedge is refused at the Raman door for every regime, `electrostriction.py:1021`) | walks | measured on a norm-conserving wedge (row 3), a relativistic ultrasoft one (row 17) and a PAW one (row 19, the matrix) |
| PAW spinor, fully relativistic | error, as today | whole-k, by a new line of `_walk_lacks` | `electrostriction.py:998-1007` refuses it at the Raman door before any state is read. No committed insulator has such a dataset, so the walked matrix cannot be put against the whole-k one |
| spinor metal | no Raman tensor (an insulator's quantity) | whole-k, by a new line of `_walk_lacks` | the walked `ldos` and `shift` passes and the pair weights were never run on a spinor |
| spinor with a magnetization (`nspin_mag = 4`) | error, as today | error, as today | `require_a_measured_spinor_third_derivative`, `_require_no_spinor` (`phonon.py:2285-2300`). The backstop at `phonon.py:494` stays, narrowed to this regime |
| electrostriction of a spinor | whole-k, as today | | not this phase: the walked strain derivative is 4.5e-7 from the whole-k one with spin-orbit coupling (`OPEN.md` Part XXXIV item 1, `electrostriction.py:1150-1158`) |
| `nspin = 2`, a sawtooth field, an ultrasoft or PAW metal, a symmetrised subset of the atoms | as today | whole-k, as today | the other lines of `_walk_lacks` (`phonon.py:2451-2458`) do not move |
| a spinor with a Hubbard U, a spiral, a magnetic field | error, as today | error, as today | the Sternheimer gate |

Two points about the guards.

- The route must be decided by one rule for the Raman tensors and for the dynamical matrix.
  Otherwise `vibrational_spectrum` walks the Raman tensors and then solves the displacement
  response a second time whole-k (`phonon.py:439-444`), which is today's peak again. So
  `raman_tensors` asks `phonon._walk_lacks(calculation, None)` for its `whole_k` reason,
  in place of its own `noncolin` test (`nonlinear.py:507-510`). For a collinear run that
  reaches this line the answer is `None`, as today: the other reasons `_walk_lacks` names
  (`nspin = 2`, a sawtooth, a metal) are refused by the Raman door before it.
- A regime that `_walk_lacks` names takes the whole-k route without a word on a CPU. That
  is the behaviour of 2026-10-21 and this plan does not change it.

## The tests

The route identity is a full Raman calculation, 41 to 111 s on the smallest cells
(table above). By the gate's rule an identity above about five seconds is a slow test
(`.claude/skills/test-runs/SKILL.md`), and every existing walked-against-whole test is
slow already (`tests/regression/test_streamed_third.py:47`,
`test_streamed_phonons.py:49`). So the plan has three layers: fast tests of the two
passes and of every door, slow tests of the routes that are written and not run, and the
harness that measured the slow tests' numbers.

**Fast, new** (with no SCF, on random bands, on the fully relativistic ultrasoft AlAs pair
at 12/48 Ry on `2 2 2`; measured in `notes/spinor-raman-walk/pass_level.py`, 16 s for
all arms in one process):

- The walked `S'` of a spinor is the whole-k one. The `mixed` pass on each chunk against
  `phonon.overlap_derivatives`, at one k-point a chunk and at three, where the last chunk
  pads (rows 6, 7, 6). Measured 0.0 on 2.2e-2. Bound: 1e-12 relative.
- The same check can fail. With `qq_so` replaced by its spin transpose the difference
  must be above 1e-4 relative (measured 6.3e-3), and with `1 x qq` above 0.1 (measured
  2.1). This is the test that the first one is not a null.
- The frozen energy with multipliers, summed over chunks, is the functional's. The
  nonlocal term and the constraint term, each against `energy_at(terms=True,
  multipliers=..., spinors=True)`, with a random Hermitian `Lambda` and the padded rows
  at zero weight. Measured 3.6e-15 on a sum of 21.8. Bound: 1e-12 relative, on each
  term and not on the sum, since the kinetic energy is 96 per cent of the sum.
- Its control: `dvan_so` transposed moves the nonlocal term by 3.6e-5 on 0.27, and
  `qq_so` transposed moves the constraint by 6.3e-6 on 0.62. Bound: above 1e-6 relative.
- The door, with a sentinel in place of `refined_states`
  (`tests/regression/test_spinor_third.py:190-231`): a norm-conserving spinor with and
  without spin-orbit coupling, and an ultrasoft spinor, reach it with `stream=True` from a
  host store in memory mode. The electrostriction of the same runs still reads
  `stream=False`.
- `_walk_lacks` returns `None` for the admitted spinors and a name for a fully
  relativistic PAW spinor and for a spinor metal.
- A walked response of a spinor handed to `dynamical_matrix` is assembled by
  `StreamedDisplacements.force_constants` and not solved again (a stand-in response, as
  `tests/unit/test_partial_walked_phonons.py:107-118` does for a subset).
- The collinear door did not move: `test_a_scalar_run_still_walks_both` stays as it is.

The two pass tests are to be timed in step 1 and kept under five seconds each, by one
rule and one control a test and a lower cutoff if needed. The whole of `pass_level.py`
is 16 s for eight arms, of which the setup is 3 s.

**Fast, to retarget** (each asserts today's routing):

- `tests/regression/test_spinor_third.py:204-231`,
  `test_a_nonmagnetic_spinor_passes_every_door`: the Raman half asserts
  `sentinel["stream"] is False`.
- `tests/unit/test_partial_walked_phonons.py:129-155`: the parameter
  `alas-epsilon-us-soc` asserts that the walk lacks a term for a spinor.
- `tests/regression/test_spinor_phonons.py:270-300`: `assert phonon._walk_lacks(plain,
  None) is not None`.
- `tests/regression/test_spinor_phonons.py:360-380`: the backstop for a magnetized
  spinor past the front guard. It stays, and its message keeps "walked a k-chunk at a
  time".

**The guards that fire**, each with a fast test: a magnetization at the Raman door
(`test_spinor_third.py:265`, exists), a fully relativistic PAW dataset at the Raman
door (`:284`, exists), the same two and a spinor metal in `_walk_lacks` (new), the
backstop (exists). The trap "a check whose null result cannot be told from a pass" has
two faces here. The identity must be able to fail, which the controls above and the
mutants of the table show. And the walked arm must have walked: on a CPU the fallback to
the whole-k route is silent, so a comparison of the whole route with itself passes at
zero. Every slow test below asserts `raman.displacement.walked is not None`, and the
matrix test spies `StreamedDisplacements.force_constants`.

**Slow, written and not run** (the user's rule of 2026-10-16), beside their collinear
twins:

- `tests/regression/test_streamed_third.py`: the walked Raman tensors and the walked
  vibrational spectrum of a spinor against the whole route, on one ground state, at
  `tr2 = 1e-24` and a CG threshold of 1e-12. Cases: `alas-raman.in` on `2 2 2` as a
  spinor at `k_batch` 1 and 3, `si-us-nosym.in` and `si-paw-nosym.in` as spinors at 3,
  `se-trigonal-soc.in` at 12 Ry at 1, the relativistic ultrasoft AlAs pair at 1. Se is
  taken at 12 Ry for its cost, 380 s an arm against 700 to 830 s at the committed 20 Ry,
  since a route identity holds at any cutoff; row 7 is the 20 Ry number.
  Bounds: 1e-10 relative on the Raman tensors and on the force constants, 1e-6 cm^-1 on
  the frequencies. The measured floor is 1e-15 to 1.5e-13 and 7e-12 to 1.5e-9 cm^-1
  (rows 1 to 19). The smallest wrong rule reads 5.3e-6 on the force constants, 2.1e-5 on
  the Raman tensors and 2.9e-2 cm^-1. So each bound is about 700 times its floor, and a
  wrong rule is at least 20 000 times above it.
- `tests/regression/test_streamed_phonons.py`: the dynamical matrix of a spinor solved
  on the walk against the whole-k one (decision 1 below), same bounds.

**Slow files a change of this plan can move**, for you to run: the two above, and
`tests/regression/test_spinor_phonons.py`. Its slow tests build `Calculation(system,
pseudos)` with the defaults (`:95`, `:113-116`), which is memory mode on a CPU, so under
decision 1 they change from the whole-k route to the walk. Their bounds are 1e-8 and
looser, and the walk is 1e-13 from the whole route, so they should hold. The slow tests
of `test_spinor_third.py` ask for `memory_mode='speed'` in their Raman cases and do not
change route.

## The memory number

What a walk can and cannot make flat must be said first. The walked route keeps its
stores in host memory, and they grow with `nk`: the refined states `S`
(`electrostriction.py:368`), the field's six sets, the displacements' `6 nat` sets
(`chunked_phonon.py:137-140`), and for an augmented dataset `3 nat` sets of `ort`, which
`_walked_raman` builds for every tangent at once (`nonlinear.py:655-664`). A spinor
set is four times the scalar one, twice the bands and twice the length. On a CPU the
whole-k route holds the same stores. So the acceptance rule of
`plans/memory-management.md` reads here: **the walked peak minus the stores does not grow
with `nk`**, and the stores are counted by the formula `S + (6 + 6 nat) O`, plus
`3 nat O` for an augmented dataset.

The measurement is P227's (`notes/walk-kpm-sigma/peak.py`): one process per point, the
cgroup's `memory.peak` read after the setup and after the step, under a
`systemd-run --scope`. One thing is added: the compiled kernel cache is off
(`DEFUQUMAT_CACHE_DIR=off`), since a peak says what the cache held (`CLAUDE.md`,
"Performance"). `slot.sh` on D22 turns the shared cache on by itself, so these arms run
under their own scope (`d22/clean-arm.sh`), one at a time, on one performance core.

**The cell of the recorded kill, cache off.** `alas-piezo-tiny-paw.in` as a spinor, the
Raman step alone, the prototype walk at one k-point a chunk, `tr2 = 1e-14` and a CG
threshold of 1e-10 in every arm. In MiB:

| k-points | after the setup | walked, after the Raman tensors | whole-k, after the Raman tensors |
|---|---|---|---|
| 8 | 827 to 829 | 4090 | 5094 |
| 27 | 829 to 833 | 4116 | 5205 |

The walked peak moves by 26 MiB for 3.4 times the k-points, and the stores of this cell
move by 20 MiB (25 sets of `nk x 8 x 338` complex numbers, 9 MB at 8 k-points and 29 MB
at 27). So the walked working set does not grow with `nk`, which is the acceptance rule.
The whole-k peak moves by 111 MiB. What the walk buys here is 1.0 GB at both sizes, a
fifth of the peak, and most of it is not the k axis: this sphere has 169 plane waves, so
the k axis is a small part of either route (the last table has the same cell at one
k-point).

**A larger sphere, cache off.** Norm-conserving AlAs as a spinor at 25 Ry (634 plane
waves), the same four arms, with no prototype since nothing is missing there:

| k-points | after the setup | walked, after the Raman tensors | whole-k, after the Raman tensors |
|---|---|---|---|
| 8 | 425 to 429 | 1094 | 1106 |
| 27 | 434 to 442 | 1163 | 1442 |

The walked peak moves by 69 MiB, of which 56 are its stores (19 sets of `nk x 8 x 1268`).
The whole-k peak moves by 336 MiB, six times the stores. This is the number the walk is
about: per k-point the whole-k route adds 18 MiB here and the walk adds its stores, 3 MiB.
The logs are `d22/logs/clean-*.log`.

**The other arms, with the shared kernel cache on.** These are the peaks that the probes
of the identity printed, in 6 GB slots. They are not like for like. An arm that was the
first of its kind compiled its programs and wrote them, and a later one loaded them. On
the cell above that alone is worth a gigabyte: the walked arm at 8 k-points reads 2860
here and 4090 with the cache off, and two whole-k arms read 5212 and 4193. So read each
pair below as two probes and not as a measurement.

| cell | k-points | walked, after the Raman tensors (after the matrix) | whole-k, the same |
|---|---|---|---|
| AlAs, PAW spinor, the cell of the kill | 1 | 2813 (2813) | 5127 |
| | 8 | 2860 (3140) at 1 a chunk, 2972 (2972) at 3 | 5212 at the loose stops, 4193 (4193) at the tight ones, each under a 10 GB scope |
| | 27 | 2927 (2927) | |
| AlAs, norm-conserving spinor at 25 Ry | 8 | 1086 | 1098 |
| | 27 | 1163 | 1452 |
| AlAs, ultrasoft, fully relativistic | 8 | 1920 | 2623 |
| Si, PAW spinor | 8 | 1455 (1489) | 1941 (2200) |
| Si, ultrasoft spinor | 8 | 1279 | 1394 (1523) |
| Se, 20 Ry, spin-orbit | 8 | 1348 | 1500 |

One thing in this table is worth a second look in step 5. On the cell of the kill the
whole-k route is 2.3 GB above the walk already at one k-point. So most of the gap on that
cell is not the k axis. Where it is in the whole-k passes is not located.

The probes cost 41 s to 14 min an arm on a D22 core. They ran beside a fast gate and
other sessions' jobs, so these are costs and not timings. The time pair for
`PERFORMANCE.md` is taken in step 5, alone on the machine.

For the record of the phase the eight cache-off arms are repeated on the code itself
(`--real` in place of the prototype), with the matrix step as well. A whole-k arm runs
only after `free -m` on D22 shows room for its cap.

## The steps, in order

Each step names its test and what must not move. Two things must not move in any step:
every collinear result, to the bit, and the whole-k route of a spinor.

**Step 0. Baselines, before any edit.** The walked and the whole-k Raman tensors and
dynamical matrix of the three collinear cells of `test_streamed_third.py`
(`si-electrostriction.in`, `si-us-nosym.in`, `si-paw-nosym.in`, `k_batch = 3`) are saved
as `.npz` on D22 from master's package (`out/base-<case>-walk3.npz` and `-whole.npz`,
taken on 2026-12-01 through the same probe, which changes no route of a collinear run;
the two routes are 1.2e-14, 5.3e-14 and 7.7e-15 apart on the Raman tensors). The whole-k spinor arms of the table are the second half of the baseline. A bit
comparison needs the same kind of core on both sides (`CLAUDE.local.md`, 2026-10-03). The
D22 pool is CPUs 4 to 8 and 10, all on performance cores, and the null is measured: the same
walked arm run twice, on CPUs 4 and 6, reads 0.0 on every array, and so does the whole-k
arm (`d22/logs/null-alas-*.log`). So "to the bit" below means `probe.py compare` printing
0.0, and each baseline arm is run twice first to see that it does.

**Step 1. One frozen energy with multipliers for both walks.** Move `separable` of
`response/chunked.py:706-719` to module level and call it from
`chunked_phonon.py:716-724` in place of `separable_us`. The collinear branch is the
same text in both, so the collinear programs do not change. Test: the two fast tests of
the frozen energy. Must not move: the collinear walked phonon of `si-us-nosym.in` and
`si-paw-nosym.in` against step 0, to the bit (`probe.py compare`, 0.0 on every array),
and the walked Born charges' fast tests.

**Step 2. The spinor branch of `S'`.** In `mixed.overlap_matrix`
(`chunked_phonon.py:570-575`), branch on the static `moved.noncolin` at trace time and
contract `qq_so` as `phonon.py:1316-1332` does. Test: the two fast tests of `S'`. Must
not move: the same collinear arms, to the bit.

**Step 3. The routing.** (a) `phonon._walk_lacks` (`phonon.py:2459-2466`) returns `None`
for a nonmagnetic spinor, except the two regimes of the table, which get their own
names. (b) `raman_tensors` takes its `whole_k` from `_walk_lacks`
(`nonlinear.py:502-510`). (c) The raise at `phonon.py:494-506` is narrowed to
`nspin_mag != 1`. (d) The docstrings that state the old rule: `chunked_phonon.py`
(module), `phonon.py:2192-2250` (`_require_no_spinor`), `nonlinear.py:88-96`,
`efield.py:573-581`. Test: the doors, the retargeted tests, the guards. Must not move:
the whole-k spinor arms of step 0 with `memory_mode='speed'`, to the bit.

**Step 4. The route identities on the code.** Run the chains of
`notes/spinor-raman-walk/d22/` again with `--real` in place of `--proto` and of the
bypass, on a worktree of the branch. Each walked arm must reproduce the prototype's
number in the table. Write the slow tests with these numbers.

**Step 5. The memory number**, as the section above says, on the code, with the
kernel cache off (`d22/clean-arm.sh`).

**Step 6. The second read and the trap check.** A different agent reads the diff with the
code and the logs, reverts each of the two branches and sees the fast tests fail, and
runs the `trap-check` skill. The traps that apply: a check whose null cannot be told
from a pass (the route assertions), index order in a transposed pair (the spin pair of
`qq_so`), and a padded chunk (the multipliers of a padded row are zero,
`chunked_phonon.py:469-477`).

**Step 7. The record.** `PLAN.md` gets a P entry with the table. `OPEN.md` Part XXXIV
item 2 is closed with a fix log. `.claude/rules/scope.md` ("Linear response": "the
`Gamma` dynamical matrix on the whole-k route", "the Raman tensors (whole-k)").
`notes/memory-inventory.md` rows `get_phonons`, `get_raman_tensors`,
`get_vibrational_spectrum`. `docs/guide/raman.md:533` and `docs/guide/phonons.md:790`
("A spinor run holds every k-point in memory for this step"). `PERFORMANCE.md` gets the
peak pair and the time pair. No notebook and no README row: the feature exists, and this
is a route. The fast gate is the push gate. It does not fit this workstation, so its
`sbatch` on Triton is proposed to you and not run.

Steps 1 and 2 are independent and small. Step 3 is the one that changes what a user
gets, so it lands only after steps 1 and 2 pass. By the tiers of `CLAUDE.md`, steps 0 to
5 and 7 are Opus work (code, tests, harness runs, the record). Step 6 is a Fable read,
since the code is physics code written by Opus.

**Not in this phase.** The stores themselves. `ort` for every tangent could be rebuilt a
chunk at a time from the small `S'` matrices, as `chunked_phonon.py` already does inside
its own passes, which would take `3 nat O` off the peak of an augmented run. It changes
the memory of the collinear route too, so it is its own step with its own baseline.

## Decisions that are yours

1. **Does `get_phonons` of a spinor walk too?** *Taken on 2026-12-01: "Walk it".* After step 3 a walked response handed to
   `dynamical_matrix` is assembled on the walk. The open choice is the matrix solved by
   `dynamical_matrix` itself, which on a CPU in memory mode (the default) takes the
   whole-k route today.
   - "Walk it": one rule for the Raman tensors and the phonon, the peak falls for both,
     and `tests/regression/test_spinor_phonons.py` changes route (slow, yours to run).
     Measured: the matrix solved on the walk is 2.7e-14, 4.0e-15 and 1.1e-14 from the
     whole-k one on a norm-conserving, an ultrasoft and a relativistic ultrasoft spinor
     (rows 4, 15 and 16). This is what the plan assumes.
   - "Keep it whole-k": only the response of the Raman tensors is assembled on the walk.
     `get_phonons` of a spinor keeps today's peak and no slow test changes route.

## What could not be determined

- The walked route of a fully relativistic PAW spinor. No committed cell is an insulator
  with such a dataset, so it stays on the whole-k route.
- The walked dynamical matrix of a spinor metal. Not run.
- Why the walked strain derivative of a spin-orbit spinor is 4.5e-7 from the whole-k one
  (`OPEN.md` Part XXXIV item 1). Row 7 says where it is not: the passes of
  `chunked_third.py` shared with a displacement. What is left is what `kind='strain'`
  adds, the strained row subset (`at_strain`, its `_kcart`, the strained spin-orbit
  projectors) and the walked strain response's tangents.
- The peak of a second, warm call (P227 also reads it, by resetting `memory.peak`). The
  numbers above are cold: they hold the compiled programs of one process.
- A card. Every number here is a CPU number. On a card in memory mode the route rule
  always walks (`efield.py:608-611`), so after step 3 a spinor on a card walks, where
  today it puts the whole set on the device with a warning. Step 4 should add one walked
  arm on D22's card against the CPU whole-k arm. Until then the record says that the card
  is not measured.
- Why two whole-k arms of the cell of the kill read 5212 and 4193 MiB (the section on
  memory). They differ in their stops and in what the kernel cache held.

## Where the runs are

This workstation: `notes/spinor-raman-walk/probe.py` (the route probe and the prototype of
the two passes), `pass_level.py` and `logs/pass-level-alasfr.log` (the two passes on
random bands, through `tools/local/py1.sh`).

D22: run folder `/l/ladovj1/review/sraman/` (logs, `out/`, `out-clean/` and `out-null/`
with the `.npz` of every arm, `compare.log`, the chain scripts, which are copies of
`notes/spinor-raman-walk/d22/`), worktree `/l/ladovj1/w-sramanwalk1` detached at
`b8573f65`. The logs are copied to `notes/spinor-raman-walk/d22/logs/`. Six chains and
three single arms were stopped by hand on the way, when D22 ran out of memory beside
other sessions' runs, and their arms were run again one at a time. Four logs are of arms
stopped and not run again: `se20-walk3.log`, which just stops, and three that end with
`exit 143`, `alaspaw-whole.log` (the 6 GB slot arm) and the two whose names say so.
Nothing of this plan is left running there. To remove, on your word:

```bash
git -C /l/ladovj1/defumat worktree remove /l/ladovj1/w-sramanwalk1
rm -r /l/ladovj1/review/sraman
```
