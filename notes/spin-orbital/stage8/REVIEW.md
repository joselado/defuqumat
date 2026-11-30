# Stage 8: the second read of the lattice code (2026-12-01)

This note is the second read of the Stage 8 code by another model (Fable), read-only on the
code. It covers `defuqumat/workflows/finite_phonons.py`, the changes of
`defuqumat/workflows/relax.py`, `defuqumat/workflows/vc_relax.py`, `defuqumat/calculator.py`
and `defuqumat/system/builder.py`, and the three test files, at `53ce5765` on
`spin-orbital-lattice` (the diff from `b6bfec66`). It also holds three decisions that were
left open, and what I found about the rough part of the energy of the displaced runs
(`OPEN.md` Part XXXVIII item 9 after the merge).

The outcome. The central difference, its sign, the orbit weight, the fill of an orbit by the
group, the forces before `sumfor` and the hand-over of `ns` in a relaxation are right. There
is one error that gives a wrong number with no message, and it should hold the merge: the
displaced runs of the finite route do not sum the k-points that the reference run sums when
the grid is shifted or given as a list. On silicon with the shifted 2x2x2 grid the optical
mode comes out at 527.55 cm$^{-1}$ where the linear response of the same input reads 525.76,
and with the two special points given as a list at 529.75. The other findings are a missing
guard on the centre of the displacements, one sentence about `pw.x` that the source
contradicts (in five places), and tests that do not run the real path of the new route. The
rough part of $E(h)$ has a cause, and it is not in the forces: it is the branch of the
Perdew-Zunger correlation at $r_s = 1$, where the energy per electron jumps by 6.41e-5 Ry
(the section "The rough part of the energy").

How the read was sequenced. I read the code, the plan and the QE sources first. The list
half of finding 1, findings 2 and 4 and the answer to decision 1 were formed then, before I
opened `PLAN.md` P214 and `OPEN.md`. Every run came after I had read the record, and so did
the shifted-grid half of finding 1, which the first run showed. The section on the rough
part of the energy uses the author's scan. The slow files were not run.

The scripts and their logs are in `review/` and `review/logs/`:

- `explicit_klist.py`, `explicit_klist_control.py`, `shifted_grid.py`: finding 1, the two
  routes on silicon for six k-sets.
- `sumfor_arm.py`: the silicon run that finding 4 proposes as a fast test, on the branch
  and on a copy with the forces taken after `sumfor`.
- `relaxed_key.py`: findings 5 and 9, executed.
- `mutations.py`: 20 textual mutations of the new code, each run against the fast file that
  covers its module, on a scratch copy of the package.
- `relax_distance.py`: the numbers behind the bounds of `test_relax_carries_ns.py`, and the
  opt-out of the cached start.
- `slow_test_seed.py`: whether the slow test seeds the state that the harness measured.
- `pz_branch_scan.py`, `analyse_scan.py`, `force_against_fit.py`: the rough part of the
  energy. `force_terms.py`: the pattern force of state m term by term.

They run with `PYTHONPATH=<worktree>` through `tools/local/py1.sh`. The silicon and AlAs
scripts ran on the workstation (two-atom cells of the size of the fast tests), the FeO scans
on D22 and, while its pool was full, on the workstation.

## What I checked and found right

- **The formula and its sign** (`finite_phonons.py:304`). `row[i] = -(F(+h) - F(-h)) / 2h`
  is $\Phi_{(a i)(b j)} = -\partial F_{b j}/\partial u_{a i}$, with $F = -\partial E/\partial
  u$ as `compute_forces` returns it. The mutation with the other sign is killed. The cubic
  term of the unit test's model checks that the difference is central.
- **One atom per orbit, and the fill.** With $M$ the matrix whose only rows are those of the
  representative $r$, times the size of its orbit, the group average of
  `symmetrize_atom_pair_tensor` gives $(1/N)\sum_{S: S(a) = r} |{\rm orbit}|\, R\,\Phi(r,
  S(b))\,R^T$. There are $N/|{\rm orbit}|$ such operations, and each term equals $\Phi(a,
  b)$ when $\Phi$ is invariant under the group. So the fill is exact **if the displaced
  runs sample a k-set that the group maps onto itself**. This is the condition that finding
  1 is about. On silicon with the unshifted 2x2x2 grid, one atom moved and 6 runs, the
  matrix meets the linear response to 2.6e-5 Ry/bohr$^2$ (`explicit_klist_control.log`).
  The mutation without the orbit weight is killed.
- **The forces before `sumfor`** (`finite_phonons.py:390-391`). `compute_forces` returns
  `raw - total/nat` and, on the `nosym` twin, no symmetrisation, so `forces +
  total_before_correction/nat` is the raw force. The reason in the docstring is right:
  forces that sum to zero give $\sum_b \Phi_{(a i)(b j)} = 0$ for every displaced row, which
  is the sum rule applied with no option.
- **The acoustic sum rule as an option.** `_impose_acoustic_sum_rule` is the linear
  response's own, on the diagonal block, after the hermitisation. The mutation that never
  imposes it is killed.
- **The FFT grid and the start of each displaced run.** Every displaced run is
  `twin.at_positions(...)` of one `Calculation`, so the sphere and the FFT grid are frozen,
  and each run starts from the centre (not from the run before it), with the density moved
  by the atomic extrapolation, `becsum`, `ns` and the states.
- **The spin boundary of the k-set.** `System.without_symmetry` goes through
  `_respin_kpoints`, which ends in `kpoints_for_spin`, so the twin of a collinear run has
  the doubled set. What it does not do is complete a set (finding 1).
- **The hand-over of `ns` in `run_relax`, against `pw.x`.** `update_pot.f90` does not touch
  `rho%ns` (no line of it names `ns`), its `v_of_rho` (line 593) rebuilds `v%ns` from the
  last converged matrix, `hinit1.f90:130` rebuilds the projectors, and `potinit` with its
  `init_ns` runs once. So a later ionic step of `pw.x` builds its first Hamiltonian from the
  last converged `ns`, which is what `relax.py:638` and `:759` now do. The mutations that
  drop the carry or hand the seed to every step are killed.
- **The seed of the slow test.** `tests/regression/test_finite_phonons.py` was written from
  the runs and not run. Its seed of state m (`seed_occupations` with `complete_orbitals` of
  the two vectors it writes out) is the harness's `seed_per_iron` to 9e-16
  (`slow_test_seed.log`), and notebook 67 executes the same construction and prints the
  numbers of the record.
- **The checkpoint holds `ns`** (`scf/checkpoint.py:103`), so `relax.py:597` reads the last
  converged matrix on a resume, as the docstring says. No fast test runs a resume.
- **The opt-out of the cached start.** `get_relax(starting_ns=None)` starts step 1 from
  `init_ns`, and `get_relax()` after a `get_scf` starts it from the cached `ns`
  (`relax_distance.log`).

## Findings, ranked, with a correction each

### 1. The displaced runs do not sum the k-points of the reference run when the grid is shifted or listed (wrong number, no message)

`System.without_symmetry` (`system/builder.py:830`) rebuilds an automatic grid with no
rotations and keeps a list as written. A run with symmetry does something else: it sums the
wedge and symmetrises, which is the sum over the **star** of the wedge. The two are the same
set only when the group maps the raw grid onto itself. This holds for an unshifted
$n \times n \times n$ grid (every case of the record) and fails for the shifted grid of an
fcc lattice, whose 8 points have a star of 32, and for a list of special points. The module
docstring says the two choices are "the same sum on a symmetric grid in exact arithmetic",
and the condition "symmetric grid" is not tested anywhere.

Measured on silicon, both routes on the same calculator (`explicit_klist.py`,
`explicit_klist_control.py`, `shifted_grid.py`; 12 Ry and 10.20 bohr for the first four
rows, 16 Ry and 5.43 angstrom for the last two):

| k-set of the input | k-points with symmetry | k-points of the displaced runs | linear optical (cm$^{-1}$) | finite optical (cm$^{-1}$) | max abs($\Phi - \Phi_{\rm linear}$) (Ry/bohr$^2$) | max force at the centre (Ry/bohr) |
|---|---|---|---|---|---|---|
| the two special points, as a list | 2 | 2 | 525.760 | 529.747 | 4.5e-3 | 9.0e-3 |
| 2x2x2 shifted | 2 | 8 | 525.760 | 527.545 | 2.0e-3 | 2.0e-3 |
| 2x2x2 unshifted | 3 | 8 | 589.459 | 589.449 | 2.6e-5 | 2.2e-8 |
| `nosym`, the 32 points of the star | 32 | 32 | 525.762 | 525.72 to 525.73 | 7.0e-5 | 4.8e-9 |
| 4x4x4 shifted | 10 | 64 | 506.692 | 506.724 | 4.7e-5 | 9.3e-4 |
| 4x4x4 unshifted | 8 | 64 | 516.851 | 516.821 | 4.1e-5 | 2.8e-8 |

The force at the centre is the signature: silicon at its symmetric positions has a force of
2.0e-3 Ry/bohr on the twin, so the twin is a crystal with less symmetry than the input, and
the group average then fills the matrix from rows that are not invariant. The fourth row is
the control that could have read otherwise: on the star the finite route meets the linear
response of the symmetric run. The error falls with the mesh (0.03 cm$^{-1}$ at 4x4x4,
inside the noise of the route), so it is a different sampling and not a wrong formula. It is
largest on the coarse meshes that a DFT+U cell is run on.

Correction. Build the twin's k-set as the star of the reference run's own k-points under the
reference run's group (the rotations of `calculation.symmetries`, with time reversal as that
run used it), then `kpoints_for_spin`. For a grid that the group maps onto itself this is
the raw grid, so nothing of the record moves. The smaller correction, enough for the merge:
refuse by name when the twin's set is not mapped onto itself by the group (a test on the
k-points, no SCF), and for a list. A test for either: the count of the twin's points for the
list (2 today) and for the shifted grid (8 today, 32 for the star), and the fourth row above
as a slow check.

### 2. The centre of the displacements is not compared with the reference state

When the reference run uses symmetry, `_centre` (`finite_phonons.py:337-362`) converges the
undisplaced crystal again on the twin, from the reference's `ns`, and from an atomic density
when the FFT grids differ. Only `require_converged` is asked of it. Its
`ns_distance_from_start` is not read, so a centre that left the reference's DFT+U solution
passes, every displaced run is then measured from that other state (their own distances are
small), and the matrix is filled with the group of a state that the twin no longer has. A
symmetric state that only the symmetry held is the case where this can happen. I have no
cell where it does: the symmetric metal of FeO is reached under `nosym` too (the record's
A/B), so this is read from the code and not measured.

Correction. Apply `max_ns_distance` to the centre's distance from `reference.ns`, with the
same message. And compare the centre's forces with the reference's: a difference above about
1e-5 Ry/bohr says that the twin is not the reference crystal, which also catches finding 1
at run time (2.0e-3 on the shifted grid).

### 3. `pw.x` does not call `init_ns` for the final SCF of a vc-relax: it reads the last `ns`

The docstring of `run_vc_relax`, `.claude/rules/scope.md`, `PLAN.md` P214 (twice), `OPEN.md`
item 10 and the docstring of `test_relax_carries_ns.py` say that the final SCF of `pw.x`
starts from `init_ns`, and that carrying `ns` there is a deliberate difference. The source
says otherwise. `run_pwscf.f90:294-298`, in the branch `ions_status == 1`:

```fortran
           CALL reset_gvectors( )
           !
           ! ... read atomic occupations for DFT+U(+V)
           !
           IF ( lda_plus_u ) CALL read_ns()
```

`reset_gvectors` does run `init_run`, `potinit` and `init_ns`. Then `read_ns`
(`write_ns.f90:785`) overwrites `rho%ns` with the file `occup.txt` and rebuilds `v%ns` from
it. Its header says that it "was written for the final SCF after vc-relax", because the
state "might be different ... from that simply obtained from the superposition of free
ions". The file is written at the end of every SCF (`electrons.f90:1259`, `write_scf`,
`io_rho_xml.f90:82`) unless `disk_io` is `'minimal'` or `'none'`, and `close_files` does
not delete it. So
the final SCF of `pw.x` starts from the last converged `ns`, as this branch now does. The
one place where `pw.x` restarts from `init_ns` is a step with the basis rebuilt
(`treinit_gvecs`, `run_pwscf.f90:313`), which has no `read_ns`.

Correction. Rewrite the sentence in the five places: the final SCF follows `pw.x`
(`read_ns`), and the deliberate difference is only the `treinit_gvecs` step. The open point
of `OPEN.md` item 10 ("not compared with `pw.x` on a DFT+U vc-relax") stays, with the
expectation reversed: the two codes should now agree in the state of the final SCF.

### 4. No fast test runs the real path of the finite route

`tests/unit/test_finite_phonons.py` replaces the SCF by a model (`forces_at`), so `_centre`,
`_displaced_forces`, `_twin_calculation` and `Calculator._finite_phonons` are not executed
by the gate. Of the 20 mutations (`review/logs/mutations.log`), 9 are killed and 11 survive:

| mutation | fast tests |
|---|---|
| the sign of the difference | killed |
| no orbit weight | killed |
| the `ns` guard ten times looser | killed |
| the sum rule never imposed | killed |
| `ns` not carried to the next ionic step | killed |
| the caller's seed handed to every ionic step (the old behaviour) | killed |
| the distance not recorded on the step | killed |
| the final SCF of a vc-relax from `init_ns` | killed |
| `get_relax` ignores the cached `ns` | killed |
| the forces after `sumfor` (the silent sum rule back) | survives |
| the centre not started from the reference's `ns` | survives |
| a displaced run not started from the centre's `ns` | survives |
| a `displaced_calculation` with symmetry accepted | survives |
| no hermitisation | survives |
| the asymmetry taken after the hermitisation (always zero) | survives |
| `without_symmetry` keeps the operation filter | survives |
| a resumed relaxation keeps the caller's seed | survives |
| the orbital order never recorded on a step | survives |
| `ns` not carried between the steps of a vc-relax | survives |
| `get_relax` takes the `ns` of an unconverged cache | survives |

The bounds of the slow file do not kill the first survivor either. I ran both arms on the
silicon of row three of finding 1 (`sumfor_arm.py`): with the forces after `sumfor` the
matrix is 4.3e-5 Ry/bohr$^2$ from the linear response (2.6e-5 on the branch), inside the
slow file's 1e-4, and the optical mode does not move. This is one cell at 12 Ry, and not
the slow file itself. What does separate the arms is the sum of the matrix over the force
index, 8.4e-5 Ry/bohr$^2$ on the branch and 5.6e-17 with the mutation.

Correction. One fast test with real SCFs on that silicon (12 Ry, unshifted 2x2x2, with
symmetry; the finite route takes 6 s there): `displaced_atoms == (0,)`, `nks == 8`, the
centre force below 1e-6 (2.2e-8 measured), the matrix within 1e-4 of `get_phonons()`, and
`abs(matrix.sum(axis=2)).max() > 1e-7`. One on the AlAs + U cell of
`test_relax_carries_ns.py` with `run_scf` watched, as that file does: the centre starts
from the reference's `ns` and every displaced run from the centre's. A refusal test for a
`displaced_calculation` with symmetry. In the model: a small antisymmetric part added to the
forces, so that the hermitisation and `asymmetry` are read. For the relaxation: an
`orbital_basis` on the two-step test (its docstring says the order is asserted, and the
test only asserts `None`), `nstep=2` on the vc-relax test, and a resume.

### 5. `Calculator.relaxed()` does not see the start of the relaxation in its cache key

`get_relax` now depends on the cached ground state (decision 2), and the key that
`relaxed()` compares is `merged` alone (`calculator.py:1398`). So `relaxed()`, then
`get_scf(starting_ns=seed)`, then `relaxed()` again returns the relaxation of the first
state, while `get_relax()` at that point would follow the seeded one. Executed on the AlAs
+ U cell (`relaxed_key.log`): the second `relaxed()` runs no SCF, and `get_relax()` at the
same point starts from the cached `ns`.

Correction. Put the start into the key (the `ns` handed to step 1, or `None`), and compare
it by value.

### 6. An input's tighter `conv_thr` is replaced by the route's 1e-11

`_finite_phonons` withholds `conv_thr`, so an input with `conv_thr = 1e-12` runs its
displaced SCFs at 1e-11. Correction: the smaller of the two. (The numbers of the record and
of the slow test were both taken this way, so they are consistent with each other.)

### 7. Bounds that are looser than what they measure

`test_relax_carries_ns.py` bounds the second step's distance by 0.02, and it measures
1.2e-4 (`relax_distance.log`; the first step, from the scaled seed, 0.84). The assertions
that carry the test are the two `assert_array_equal`, and they are tight. A bound of 1e-3
would say what the comment says ("started next to its answer"). The bounds of the slow
phonon file are 0.1 cm$^{-1}$ against a measured 0.03, and 1e-4 Ry/bohr$^2$ against 4.1e-5
and 4.3e-5, which is a fair margin. Both of its cells use an unshifted grid, so it cannot
see finding 1.

### 8. The check of 8a can be ten times sharper, and its control is not a check

The bound of state m in the slow file (3e-5 Ry/bohr at $h = 0.02$, measured 4.4e-6) is
honest for these datasets, where the central difference scatters by up to 1.6e-5 from step
to step. The scatter is the branch of the Perdew-Zunger correlation (the section "The rough
part of the energy"). With `functional="sla+pw"` on the same cell the central difference
meets the force to 1.0e-6 to 1.4e-6 Ry/bohr at every step, so the same test with that
keyword can carry a bound of about 5e-6. Three things change with it. The pattern force is
$-8.0575$e-3 Ry/bohr and not $-7.98$e-3. My numbers are at `conv_thr = 1e-12`, and the test
runs at 1e-11, so the bound has to be measured at the threshold the test uses, or the test
moved to 1e-12. And the run warns that the datasets were made with another functional
(a `UserWarning`, which the suite does not turn into an error). The control on state b
cannot fail as a check of "the force is the derivative of the energy": both sides are zero
by symmetry, so it says only that b kept its symmetry, and the test should name it as
that.

### 9. Smaller points

- `scan_terms.json` and `logs/scan.log`, which `OPEN.md` item 8 and P214 cite, are not in
  the commit. They were on D22 only (the machine's notes file says where). A copy of the
  json is `review/scan_terms_author.json`, and `pz_branch_scan.py pz` repeats the scan.
- `ns_adj`: in `pw.x` the condition is `first .AND. starting_pot == 'atomic'`
  (`electrons.f90:799`), with `first = (iter == 1)`, so `starting_ns_eigenvalue` is imposed
  again at the first iteration of every ionic step. Here it is imposed on a cold start
  only, and never on a step that is handed an `ns`. This was so before P214, and it is the
  behaviour one wants, but it is a difference from `pw.x` that the relaxation docstring
  could name.
- A `starting_ns` passed to `get_phonons(method='finite')` collides with the keyword of the
  inner `run_scf` and gives `TypeError: run_scf() got multiple values for keyword argument
  'starting_ns'` (`relaxed_key.log`).
- With no U nothing checks that a displaced run of a magnet stayed in its magnetic
  solution. The site moments of each run could be recorded beside `ns_distance`.

## The three decisions

### Decision 1: the final SCF of a vc-relax starts from the last `ns`. Keep it, with no option.

The reason is finding 3: this is what `pw.x` 7.5 does (`read_ns` after `reset_gvectors`),
so keeping it and going back to `pw.x` are the same choice. An option to restart from
`init_ns` would buy a test of whether the relaxed cell has another ground state, and a fresh
calculator at the relaxed geometry already gives that. The step with the basis rebuilt
(`treinit_gvectors`) also keeps the carry. There `pw.x` does restart from `init_ns`, and I
keep the difference on purpose: the reason that `read_ns` gives for the final SCF holds for
that step too, and a relaxation that changes its state between two steps follows two
energy surfaces. The text has to be corrected as finding 3 says.

### Decision 2: `get_relax` starts step 1 from the cached converged `ns`. Keep it, with two conditions.

Reasons. First, the other choice is measured: on FeO the flow `get_scf(starting_ns=seed)`
then `get_relax()` relaxed the symmetric metal, 63.5 mRy above the seeded state, with
nothing saying so (the A/B of P214). Second, it is the rule the facade already has:
`with_positions` hands a child the parent's density, `becsum`, `ns` and states, and every
`get_*` reads the cached ground state. A relaxation that ignores a state the caller just
converged is the exception. Third, the caller can opt out, and it works:
`get_relax(starting_ns=None)` starts from `init_ns` (`relax_distance.log`).

Conditions. The cache key of `relaxed()` has to see the start (finding 5). And the guide
should say in one sentence that `starting_ns=None` gives the cold start of `pw.x`. With an
`announce` calculator a line on stderr that the relaxation starts from the cached state
would cost nothing.

### Decision 3: the argument about b and c is right, and m is an honest check

The argument. Take the inversion at Fe1 followed by the translation $t = (1/2, 1/2, 1/2)$
that carries Fe1 to Fe2: $\mathbf r \to -\mathbf r + t$. In crystal coordinates it sends
the oxygen at $(1/4, 1/4, 1/4)$ to itself and the one at $(3/4, 3/4, 3/4)$ to $(-1/4, -1/4,
-1/4)$, which is the same site. So both oxygens are centres of this inversion. It exchanges
Fe1 and Fe2, whose moments are opposite, so it is a symmetry of the state together with the
exchange of the two spin channels, and only if the two irons hold the same orbital (a $d$
orbital is even, so the inversion does not change it). This is the case in b and in c. A
collinear run with no spin-orbit coupling has the same energy with the channels exchanged,
so the force, a polar vector at a centre of inversion, vanishes on every oxygen, and on the
irons by their own inversion. The threefold axis plays no role in this: c has lost it and
still has no force. The code's group cannot see the operation, since Fe1 and Fe2 are two
species.

So the check that the plan wrote for Stage 8a ("on the ordered state of Stage 1.0, the force
that the symmetric structure forbids is not zero") could not be made: in c the order couples
to a strain. The honest form of that check on c is a stress, the shear that the trigonal
cell forbids against a finite difference of the energy in the strain. It was not made, and
it is the natural next check of this stage.

Is m honest? Yes, with one limit. In m the two irons hold different orbitals, so the
inversion at the oxygens is lost, and the site group of an oxygen is the mirror normal to
$[1\bar 1 0]$ alone. Two force components are allowed and one is not, and the run shows
exactly this: $[111]$ at 2.27e-3, $[11\bar 2]$ at 3.99e-3, $[1\bar 1 0]$ below 2.5e-8
Ry/bohr, opposite on the two oxygens, zero on the irons. Both nonzero components are
forbidden in the symmetric state b and exist only because of the order, and the
$[11\bar 2]$ one needs the broken threefold axis. The comparison with the central
difference of the energy is a check that could have failed, since m is a self-consistent
state and the displaced runs stayed in it (`ns` moved by 0.009 to 0.08). The limit is its
sharpness. With these datasets the energy has a rough part, so the check of the record
excludes an error of the force above about 1.6e-5 Ry/bohr, 0.2 per cent of it. The next
section removes the rough part. Over the scan the force then equals the slope of the energy
to about 1e-7 Ry/bohr on average, 1e-5 of it, with a scatter of 7e-7 from point to point.

What the check does not test is the Hubbard term of the force by itself. The derivative of
each term of the frozen energy along the pattern (`force_terms.py`, `review/logs/
force_terms.log`, state m, Ry/bohr): Hartree +2.814e-2, local $-4.415$e-2, nonlocal
+2.918e-2, XC $-1.415$e-2, the overlap term $-7.14$e-3, Hubbard +1.32e-4, Ewald zero (4.8e-14,
by the symmetry of the pattern), and their sum $-7.979385$e-3, the pattern force of
`get_forces`. So the force of the order on an oxygen is carried by the electrostatic and
nonlocal terms, which follow the density of the ordered orbital. The Hubbard term, which
is there only because the ultrasoft overlap of the oxygen acts on the iron's atomic
orbital, is 1.7 per cent of it. The check of the record would not see an error of 10 per
cent in that term (1.3e-5). The Perdew-Wang scan would see an error of that term that is
the same at every point above about 0.1 per cent, and one that changes from point to point
above about 1 per cent.
The Hubbard force on the correlated atom itself is not tested here at all, since the
irons have no force in m. It belongs to the phase that validated the DFT+U forces, which I
did not read again.

## The rough part of the energy (`OPEN.md` Part XXXVIII item 9)

The question. The energies of the displaced runs of state m miss the integral of the pattern
force by up to 1.5e-6 Ry between neighbouring points, with no pattern in $h$, and the same
energies come back at a tighter threshold and from another start. So $E(h)$ has a part that
the force does not see. Is a term of the force missing, with a $U$ on ultrasoft datasets?

No. The cause is the correlation of these datasets. `pz_correlation` (`xc/lda.py`, QE's
`pz`) is two expressions that meet at $r_s = 1$, an expansion for high density and a Pade
form for low density, and they do not have the same value there. For an unpolarised density
the energy per electron is $-0.1192000$ Ry just inside and $-0.1192641$ Ry just outside, a
jump of 6.41e-5 Ry, and it is smaller for a polarised one. $r_s = 1$ is a density of
$n_1 = 3/4\pi = 0.2387$ bohr$^{-3}$. The total density of FeO, with the core charge, is
above it near every atom: 16262 of the 125000 points of the dense grid at the centre. When
the atoms move, grid points cross this surface, and each crossing moves the energy by
$n_1 \times$ jump $\times\, dV$, about 3.4e-8 Ry with $dV = 2.2\times 10^{-3}$ bohr$^3$. So
$E(h)$ is a staircase. The force is a derivative at a fixed set of points and has no term
for a step, and the SCF has none either, since the potential is the derivative of each
expression. `pw.x` has the same two expressions and the same test `rs < 1`
(`XClib/qe_funct_corr_lda_lsda.f90:49`), so this is a property of the functional on a grid,
and not of this code or of its forces.

Three measurements. Each could have read otherwise.

**Which term is rough** (`review/logs/analyse_scan_author.log`, no SCF). A polynomial of
degree 4 through the eleven points of the author's scan leaves 2.8e-12 Ry in the Ewald
term, 3.6e-7 to 1.1e-6 Ry in each of the one-electron, Hartree, XC and Hubbard terms, and
6.1e-7 Ry in their sum. The rough parts of the terms do not cancel in the sum. A state that
is a little off its minimum would move the terms at first order and the sum at second
order, so this is not a state effect: the functional itself has the steps.

**The same scan with a correlation that is one expression** (`pz_branch_scan.py pw`,
`review/logs/analyse_scan_pw_local.log`; `functional="sla+pw"`, Perdew-Wang, on the same
datasets; seven points from $-0.02$ to $0.02$ bohr, `conv_thr = 1e-12`, on the workstation).
State m is found again ($E = -174.5807688554$ Ry). The energy steps miss the trapezoid of
the forces by at most 6.0e-9 Ry, where the Perdew-Zunger scan misses by 2.4e-7 to 1.5e-6 Ry
on the same six intervals. The total energy fits a polynomial of degree 4 to 1.1e-10 Ry.

| $h$ (bohr) | central difference minus the force at the centre, Perdew-Zunger (Ry/bohr) | the same, Perdew-Wang |
|---|---|---|
| 0.005 | +2.6e-6 | +1.02e-6 |
| 0.01 | +1.52e-5 | +1.11e-6 |
| 0.02 | $-5.0$e-6 | +1.35e-6 |
| 0.03 | +1.40e-5 | not run |
| 0.04 | +3.6e-6 | not run |

**The count of the points, with no parameter** (`pz_branch_scan.py pz` on D22,
`review/logs/analyse_scan_pz.log`; the eleven points of the author's scan, whose energies
it repeats to every printed digit). At each $h$ the script takes the grid points that are
inside $r_s = 1$ now and were not at the centre, and the ones that left, and adds $n_1\,dV$
times the jump at each, at its own polarisation, with a plus for the first and a minus for
the second. If the branch is the cause, this number is $E(h) - E(0)$ minus the integral of
the pattern force.

| $h$ (bohr) | $E(h) - E(0) - \int F$ (Ry) | the points that crossed (Ry) | points in, out | left over (Ry) |
|---|---|---|---|---|
| $-0.04$ | $-8.71$e-7 | $-9.03$e-7 | 142, 168 | +3.1e-8 |
| $-0.03$ | $-1.391$e-6 | $-1.417$e-6 | 90, 132 | +2.6e-8 |
| $-0.02$ | $-2.89$e-7 | $-3.01$e-7 | 64, 72 | +1.1e-8 |
| $-0.01$ | +6.43e-7 | +6.43e-7 | 36, 16 | +1.3e-10 |
| $-0.005$ | +2.38e-7 | +2.39e-7 | 8, 0 | $-7.5$e-10 |
| 0.005 | +2.60e-7 | +2.64e-7 | 12, 4 | $-4.0$e-9 |
| 0.01 | +9.31e-7 | +9.40e-7 | 48, 20 | $-9.0$e-9 |
| 0.02 | $-5.47$e-7 | $-5.40$e-7 | 64, 80 | $-7.7$e-9 |
| 0.03 | $-6.69$e-7 | $-6.73$e-7 | 100, 120 | +4.3e-9 |
| 0.04 | $-7.23$e-7 | $-7.46$e-7 | 158, 180 | +2.3e-8 |

The two columns agree at every point to less than the energy of one grid point. With the
crossed points taken out, the ten energy steps miss the trapezoid of the forces by at most
1.9e-8 Ry, where they missed by up to 1.5e-6.

The bottom line. The force of the orbital order is the derivative of the energy. Is the
1.0e-6 Ry/bohr that is left in the Perdew-Wang column a term that the force misses? No. The
three rows subtract the same force, the one at the centre, so they are one sample of it.
`force_against_fit.py` compares the force at each of the seven points with the derivative
of a polynomial through the energies (`review/logs/force_against_fit_pw.log`): the
difference is +1.7e-7, $-7.2$e-7, +5.5e-7, +1.02e-6, +4.4e-7, +2.0e-7 and $-1.26$e-6
Ry/bohr, of both signs, with a mean of +6e-8 and a scatter of 7e-7. The six step residues
sum to $-3.7$e-10 Ry over 0.04 bohr, and the trapezoid rule itself misses $-2.7$e-9 there
(the force has a second derivative of 1.28e-2 Ry/bohr$^3$), which gives the same +6e-8
Ry/bohr. So the mean of the force over the scan equals the slope of the energy to better
than 1e-7 Ry/bohr, which is 1e-5 of the pattern force. A missing term would have one sign
at every point. What the scatter shows is the accuracy of one force at `conv_thr = 1e-12`,
7e-7 Ry/bohr, and the centre, converged from the raw seed, is the largest of the interior
points. The same
combination reads 2.0e-6 to 2.7e-6 in state b, where the symmetry makes it zero (the
record and notebook 67, at 1e-11). The next measurement, if this number matters: the centre
at `conv_thr = 1e-14` with Perdew-Wang, where the +1.0e-6 should fall.

What follows from it.

- `OPEN.md` item 8 can be closed with this cause. The two runs it asks for (state b, a
  cell without a $U$) are not needed: the staircase is there for any cell whose density
  crosses $n_1$, with or without a $U$. Silicon's valence density should stay below it (it
  has no core charge in this dataset), which I did not measure.
- The finite phonons are not touched, since they take differences of forces.
- A finite difference of the energy on a Perdew-Zunger dataset has a floor of about
  $10^{-6}$ Ry over $2h$ in a cell of this size. A check that needs less should set
  `functional="sla+pw"` (finding 8), or take a PBE dataset, whose correlation is built on
  Perdew-Wang. This is worth a line in `.claude/skills/trap-check/traps.md`: a rough energy
  under a smooth force is the branch of a functional, before it is a missing force term.
- The staircase also has a mean slope in principle (the surface $r_s = 1$ moves with the
  atoms), which no force holds, here or in `pw.x`. In this scan it is not visible: the
  crossed points give no trend over $\pm 0.04$ bohr beyond their scatter.

## What was not verified

- **The slow files.** None was run, by the rule: `tests/regression/test_finite_phonons.py`
  and the relaxation files that P214 lists.
- **Finding 2 has no measured case.** I have no cell where the centre on the twin leaves the
  reference's solution. It is read from the code.
- **The fill of an orbit of more than two atoms, with real forces.** Every measured fill is
  an orbit of two (silicon, the oxygens of FeO), where an operation and its inverse map the
  pair the same way. The model of the unit test is made symmetric with the same routine
  that fills, so it cannot see a wrong convention of the atom map. A cell with an orbit of
  three or more on a closed grid, against its own `nosym` run with every atom moved, is the
  check.
- **The vc-relax with a $U$ against `pw.x`.** Decision 1 is read in the source of `pw.x`
  7.5. No pair of runs was made.
- **A resumed relaxation with a $U$.** Read in the code (`checkpoint.py` stores `ns`), not
  run.
- **The FeO spectra of the record**, their acoustic modes at $-17$ to $-3$ cm$^{-1}$, and
  the timing pair. Not repeated, and the cause of the acoustic modes was not looked for.
  The grid of those runs is unshifted, so finding 1 does not touch them, and their centre
  forces are 6.6e-7 and 1.8e-6 Ry/bohr.
- **A spinor, a spiral, PAW, `lelfield`** through the finite route: not run, as the record
  says.
- **The guide section and notebook 67** were read once and not checked line by line. They
  do not hold the sentence of finding 3.
- **The accuracy of one force.** The 7e-7 Ry/bohr of scatter with Perdew-Wang is read as
  the SCF threshold reaching the force. No run at a tighter threshold was made to show it.
- **The Perdew-Wang scan beyond $\pm 0.02$ bohr.** The seven points ran on the workstation.
- The D22 worktree that the FeO scans ran on (`w-solat3`) is at `394607f7`, not at the head.
  The difference in `defuqumat/` is the facade helper, the spin-flip guard and comments.
