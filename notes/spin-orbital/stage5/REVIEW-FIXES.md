# Stage 5: the second read of the fixes (2026-11-30)

This note is the read of the fixes of `REVIEW.md` by another model than their author (Fable
reading Opus), read-only on the code. It covers `git diff b6bfec66..spin-orbital-review5` at
`75e4ce11`: `defuqumat/workflows/exchange.py`, `defuqumat/wannier/exchange.py`,
`defuqumat/calculator.py` and the four test files. `defuqumat/tddft/siteexchange.py` has no
change in the diff.

The outcome. Each fix does what its finding asks, with two reservations (the basis of the
new test of finding 2, and `_gap_middle`), and no number of record moves. I found nothing
that should block the merge. The open question of the fix log has an answer: the
antisymmetric part on held silicon under `exclude_bands` is noise of the eigensolver. The
projection matrix of that basis lacks rank at every mesh point, and the Löwdin step takes
the missing directions from the noise. It is not a defect of `exclude_bands`, and the bound
is right to refuse that basis. The findings are that test (its basis is noise, and a basis
that the bound accepts exists), `_gap_middle` (it can take occupations that are not the
run's, with no message), the level that the Methfessel-Paxton bisection keeps after it
warns, four mutations that the new tests do not see, and smaller points.

What I would do with them. Before the merge, and cheap: move the test of finding 2 to the
basis measured here, without the monkeypatch, and correct the three texts that say the
cause was not established (the comment of the test, the fix log, `PLAN.md` P213). After
the merge: the guard on the rank of the projection, `_gap_middle` with the counts of each
channel, the level by the routine of the SCF, and a stand-in test of the columns. For the
user: the two slow files, `tests/regression/test_exchange_chi0.py` and
`tests/regression/test_exchange_feo.py`, which were edited and never run.

How the read was sequenced. I read the findings of `REVIEW.md` and the diff first, and
formed the list of checks and the hypotheses on the antisymmetric part before I opened the
fix log. I opened the fix log after the first probe of the antisymmetric part and after the
probes of `_gap_middle` were written. The fix log says "the cause is not the cut triplet at
Gamma", which agrees with what the probe had found.

The scripts and their logs are in `review_fixes_checks/`. They run with
`PYTHONPATH=<worktree>` through `tools/local/py1.sh`.

- `antisym_probe.py` (`.log`): held silicon, seven band selections. For each channel and mesh
  point it gives $\max|\mathrm{Im}\,H(\mathbf k)|$, the gaps across the two cuts of the kept
  set, the singular values of the projection matrix, and $\max|\mathrm{Im}\,J|/\max|J|$.
- `antisym_lowdin.py` (`.log`): the Löwdin step alone, on the arrays of the probe. A
  perturbation of $10^{-9}$ of $A(\mathbf k)$, and how far $H(\mathbf k)$ moves.
- `finding2_wellposed.py` (`.log`): a basis under `exclude_bands` that the bound accepts, with
  $\eta_2$ for the columns of the fix and for the old offset.
- `gap_middle_probe.py` (`.log`): `_gap_middle` on four stand-in sets, no SCF.
- `warning_probe.py` (`.log`): the Methfessel-Paxton warning on an insulator, on a dense
  metal, at a small width, and its cost.
- `refusal_probe.py` (`.log`): the guard on calculators that are built and never run.
- `old_new_ab.py` (`.log`): the sum, the result object and the level of `b6bfec66` against
  the branch, bit for bit, on a random model.
- `eta_offmesh.py` (`.log`): $\eta_2$ at 12 random points for bands 5 to 12 and for the
  control, and the guard on fixed occupations with a held moment.
- `mutations_fixes2.py` (`mutations_fixes2_unit.log`, `_workflow.log`, `_whole.log`,
  `_group.log`): 25 mutations that the fix log did not run, `defuqumat/calculator.py`
  included, and one mutant that changes a comment only, as a baseline.
- `fast_workflow.log`, `fast_unit.log`: the two fast files with their durations.
- `chunk1.sh` to `chunk4.sh`: how the mutations and the fast files were grouped, each
  group under one acquisition of the lock.

`antisym_lowdin.py` reads `antisym_probe.npz`, which the probe writes and which is not
committed (400 kB). The lines of the lock wrapper were removed from two logs.

## What I checked and found right

Each line is a statement of the code with its evidence.

- **The numbers of record do not move.** The diff touches three things on the way of an FeO
  run. The columns of the band check are `_kept_bands(w)[below:below + num_wann]`, which is
  `range(below, below + num_wann)` when no band is excluded, the old slice (the runs of
  record exclude none). The band check forwards `k_batch`, which sets a chunk size only.
  `fermi_level_for_count` returns the same `0.5 * (lo + hi)` and then scans. On a random
  complex model (a ligand, antiparallel sites, Methfessel-Paxton, a 3x3x3 mesh, both
  vertices) `exchange_sum`, `exchange_result` and the level of `b6bfec66` and of the branch
  agree bit for bit: the largest difference of $X$, $J(\mathbf R)$, $J(\mathbf q)$, the self
  term, the moments and four levels is 0.0 (`old_new_ab.log`). FeO itself was not run again.
- **The columns of the band check** (`workflows/exchange.py:670-674`). On silicon with the
  four valence bands excluded and a basis that the bound accepts (finding 1), $\eta_2$ at the
  mesh points reads $8.0\times10^{-15}$ and $4.9\times10^{-15}$ eV with the columns of the
  fix, and 6.81 and 7.09 eV with the old offset (`finding2_wellposed.log`). The mutation
  back to the old offset is killed.
- **The refusal of a held state reads a real attribute** (`workflows/exchange.py:509`).
  `calculation.hubbard.constraints` is what the forces, the stress and the Newton solver
  read (`scf/driver.py:8338`, `:8707`, with the same `getattr` chain). On calculators that
  are built and never run (`refusal_probe.log`): FeO with its `U` passes, the same held by
  `with_orbital_constraint` is refused, and the held one after
  `without_orbital_constraints()` has `constraints = None` and passes. The four recipes of
  the runs of record (`feo5.seeded`, states b and c, with the seed group, under `nosym`,
  under `nosym` and `noinv`) pass with the recipe options. So no run of record is refused.
- **Of the four new refusals, two fire before the SCF: a held orbital order and `num_iter >
  0`.** Three mutations of `Calculator.get_exchange` are each killed: the guard after the
  ground state (by both new tests), `engine_options` not handed to the guard, and
  `accept_minimisation` not handed to it. Three mutations of the guard are killed too: the
  refusal of a held state dropped, the `num_iter` refusal dropped, and
  `accept_minimisation` ignored (`mutations_fixes2_workflow.log`). The other two are not
  before the SCF. The smearing name is refused in `exchange_from_wannier`, which a direct
  caller reaches with sets in hand; the facade cannot reach it (next line). An excluded
  band among the kept ones is refused in `_gap_middle`, after the SCF and after the two
  Wannier runs (finding 2).
- **A width with no smearing name refuses nothing that ran.** `System.smearing` defaults to
  `"gaussian"` (`system/builder.py:130`), so `run_exchange` never passes `None` with a
  width. A direct call with `smearing=None` died before with an `AttributeError`. The
  refusal dropped is killed by `test_a_smearing_width_with_no_name_is_refused`.
- **The smaller fixes of findings 7 and 8.** The warning of the ligand share
  (`workflows/exchange.py:755-773`) now has the share, the bonds and the vertex of the run
  and no number of FeO, and `test_the_ligand_share_warns` still passes (the unit file, 35
  passed). `vertex` is `None` with no model, and the mutation back to `"onsite"` is killed.
  The memory line holds by arithmetic: $64\times28\times760$ complex numbers are 21.8 MB
  a set, 43.6 MB for the two, and 40 MB of projectors a set is 52 projectors
  ($64\times760\times52\times16$ bytes $= 40.5$ MB); I did not count the projectors of
  the two datasets. `_EV_WINDOW` is gone from the package and `_WIDTHS_ABOVE_LEVEL` is
  used once (`:534`).
- **The band check accepts `k_batch`.** `fixed_density_states` has `k_batch` in its
  signature with the default `"default"` (`workflows/nscf.py:109`), which is also the default
  of `run_exchange`, and with no calculation given it builds its own at that value
  (`:225`).
- **The group check at the top of `run_exchange`** is killed by
  `test_spin_flip_symmetry.py::test_every_entry_point_behind_a_refused_method_refuses_a_direct_call`
  when dropped, and the same selection passes under a mutant that changes a comment only
  (`mutations_fixes2_group.log`).
- **The test of the signs can fail on each half.** Without $s_a s_b$ on $J(\mathbf R)$ only,
  and on $J(\mathbf q)$ only, both cases of
  `test_the_result_object_carries_the_signs_of_an_antiparallel_pair` fail. Its bound of
  $10^{-7}$ stands against a measured $2\times10^{-9}$ to $6\times10^{-9}$, and
  $J_{01}(0)$, 0.0247 (onsite) and 0.2735 (bond), changes sign under the mutation, so it
  is a test of the sign and of the size.
- **The test of `_gap_middle` can fail on each of its four statements.** Every excluded
  band counted as occupied, the refusal of a band among the kept ones dropped, one electron
  per excluded band, and the refusal of a degenerate cut dropped are each killed. What the
  function does outside these four is finding 2.
- **The test of the warning** is killed by four mutations: no scan, a tolerance of 0.1
  electrons, one point per two widths, and a threshold of more than three crossings.
- **The warning is quiet where the count is monotonic near the level, and fires where it is
  not** (`warning_probe.log`). On a dense metal (18 functions on 512 points, the level
  inside the bands, width 0.01 Ry) it is quiet for Methfessel-Paxton and for cold
  occupations. On an insulator with a gap of 0.5 Ry at a width of 0.02 Ry it fires for
  Methfessel-Paxton ("at 3 levels") and is quiet for cold and for Gaussian occupations. The
  three levels are real: the count overshoots above the valence edge, is flat in the gap,
  and dips below the conduction edge. What the bisection does then is finding 3.
- **The bounds of the other new fast tests are tests.** The turned blocks: $10^{-12}$ of
  $\max|\Delta|$ against a measured $7\times10^{-15}$, where a wrong gauge misses by the
  size of $\Delta$ (the author's mutation, killed). The chi0 contraction: $10^{-12}$
  relative, and the conjugate misses by more than 0.1. The band check: $10^{-4}$ eV against
  $10^{-14}$ measured and 6.8 eV for the old columns, so it separates the two by ten orders
  on one side and five on the other.
- **The new slow tests call what the harness called.**
  `test_the_conjugation_and_the_site_phase_at_a_quarter` has the arguments of
  `runs/run_chi0.py` (`seeded((4, 4, 4), state="b", nosym=True, noinv=True)`,
  `max_iterations=300`, `nbnd=40`, `conv_thr=1e-10`, `ecut_response=60.0`, sites 2 and 3),
  `jnp` is imported, and the value $6.917215 - 6.917254i$ meV is `x_meV[0][1]` of the row
  with $\mathbf q = (0, 0, 1/4)$ of `chi0_k4_n40_e60_r1.json`. The phase follows from
  inversion about Fe1 with $J(\mathbf q) = \sum_{\mathbf R} e^{2\pi i\mathbf q\cdot\mathbf
  R}J(\mathbf R)$: it sends Fe2 in the cell $\mathbf R$ to the cell $-\mathbf R - (1,1,1)$,
  so $X_{12}(\mathbf q) = e^{-2\pi i(q_1+q_2+q_3)}\,\overline{X_{12}(\mathbf q)}$, which is
  $-i\,\overline{X_{12}}$ at this point, and the run file value has it to $6\times10^{-6}$.
  In the FeO file, $(3,0,1)$ is $-\mathbf a_1 + \mathbf a_3 = a\,(0.5, 0, -0.5)$, a first
  neighbour of the same sublattice, so the signs $(1, 1)$ are right. Neither file was run
  (finding 5).
- **The fast files pass**: `tests/unit/test_exchange_workflow.py` 22 passed in 52 s and
  `tests/unit/test_exchange.py` 35 passed in 60 s here, each alone (`fast_workflow.log`,
  `fast_unit.log`).

## Findings, ranked

Each finding has a small table (where it is, and its mark) and then the claim, what is
wrong, the evidence and the correction in prose.

### 1. The antisymmetric part under `exclude_bands` is noise of the solver, and the test runs on that basis

| where | mark |
|---|---|
| `tests/unit/test_exchange_workflow.py:246-264` (the basis and the monkeypatch), `defuqumat/wannier/overlap.py:42-45` (no check of the singular values), `defuqumat/workflows/exchange.py:745-751` (the message) | test on a basis that is noise; missing guard |

The claim is in the test and in the fix log: on held silicon with its two or its four lowest
bands excluded, $\max|\mathrm{Im}\,J|/\max|J|$ reads about $4\times10^{-3}$, "cause not
established", and the bound is lifted for that test.

What is wrong is the basis. With `num_bands = num_wann` the starting gauge is the Löwdin
step $U = Z V^\dagger$ of the projection matrix $A = Z\,s\,V^\dagger$, $A_{mn}(\mathbf k) =
\langle\psi_{m\mathbf k}|g_n\rangle$ (`overlap.py:42-45`), and with `num_iter = 0` that is
the final gauge. Eight sp3 functions carry the s and p characters of the two atoms. Bands
1 to 8 carry the same irreps at the mesh points, so $A$ has rank 8. Bands 3 to 10 or 5 to
12 do not: some kept bands have an irrep that the trial orbitals lack, or more copies of
one than the trial orbitals have (at $\Gamma$ the doublet at 20.0 eV above the lowest
band has no weight on them: two null singular values, carried by that level alone). There $A$ has a singular value that is zero by symmetry, and its pair
of singular vectors is fixed by whatever the eigensolver left at $10^{-9}$. The Löwdin
step gives that pair the weight one. So a part of $H(\mathbf k)$ is noise, its real part
included, and its imaginary part is what the bound sees.

The evidence has four parts.

- **Where it is** (`antisym_probe.log`). On a mesh of 2 every $\mathbf k$ is its own
  $-\mathbf k$ and the home-gauge phases are $\pm1$, so $\mathrm{Im}\,J(\mathbf R)$ can come
  only from an $H^\sigma(\mathbf k)$ that is not real. Over seven selections, two channels
  and eight points there are 112 matrices. The 60 with a projection of full rank (smallest
  singular value $1.3\times10^{-2}$ to 0.65) have $\max|\mathrm{Im}\,H|\le1.0\times10^{-8}$
  Ry. All 35 with $\max|\mathrm{Im}\,H| > 10^{-6}$ Ry (up to 0.10) lack rank (smallest
  singular value $7\times10^{-10}$ to $8\times10^{-8}$). The other 17 that lack rank are
  clean ($\le7\times10^{-7}$). They are $\Gamma$ and, for bands 5 to 12, X. There the
  bands that carry the null space are one degenerate level, so $U^\dagger E U$ does not
  depend on how the pair is chosen inside it.
- **The intervention** (`antisym_lowdin.log`). The stored $U$ is the polar factor of the
  stored $A$ (difference 0.0), and $U^\dagger E U$ is the stored $H$ ($10^{-16}$). With the
  null singular values set to zero and a perturbation of $10^{-9}$ added to $A$, five
  seeds, $H(\mathbf k)$ moves by $3.6\times10^{-10}$ to $4.9\times10^{-9}$ Ry where $A$ has
  full rank, by $1.5\times10^{-7}$ to $4.2\times10^{-7}$ Ry at the clean points that lack
  rank, and by $1.0\times10^{-2}$ to 0.43 Ry at the 13 points of the 35 that it covers
  (the up channel of bands 3 to 10, 5 to 12 and 5 to 8). A complex perturbation gives
  $\max|\mathrm{Im}\,H|$ of $6\times10^{-3}$ to 0.18 Ry there. A real one moves $H$ as
  far (at all of these points but one) and leaves it real ($\le2\times10^{-7}$).
- **It moves with the threshold of the solve.** Bands 5 to 12 at the default `conv_thr` of
  $10^{-10}$ read $\max|\mathrm{Im}\,J|/\max|J| = 3.6\times10^{-3}$, and at $10^{-7}$ they
  read 0.18, with the eigenvalues equal to $10^{-11}$ Ry.
- **What it is not.** Bands 1 to 12 with eight functions and no exclusion have the same
  upper cut, through a doublet at four points and a triplet at $\Gamma$ (gaps of $10^{-7}$
  Ry), a projection of full rank, and read $1.2\times10^{-9}$. So the cut multiplet is not
  the cause. Bands 5 to 14 with the four valence bands excluded have a projection of full
  rank and read $1.2\times10^{-9}$. So `exclude_bands` is not the cause, and I found no
  defect of gauge or phase on that path. The control, bands 1 to 8, reads
  $6.9\times10^{-10}$.

So the bound is right to refuse that basis, and it catches it by its imaginary part only
because the noise is complex. The real part of those $J$ is noise too: the test passes
because $\eta_2$ at the mesh points is blind to the gauge when $U$ is square and unitary,
which is what the test wants, but its docstring and the record ("held silicon with its
four valence bands excluded reads `eta_2` 7e-15 eV") describe a basis that is not a model
of anything. A choice that looks reasonable hits the same case: four functions (s and
$p_x$ on one atom, $p_y$ and $p_z$ on the other) on bands 5 to 8 lack rank at two of the
eight points and read $1.0\times10^{-4}$.

The correction has three parts.

- **The test.** Take a basis that the bound accepts, with no monkeypatch:
  `exclude_bands=(1, 2, 3, 4)`, `num_bands=10` (bands 5 to 14, both cuts open at every mesh
  point, by 0.18 and 0.28 Ry at least), the same eight sp3 functions, `dis_froz=(None, E_F +
  3.5 eV)` with $E_F$ the up level (`result.fermi_energy_up`, 6.8617 eV), `symmetry=False`,
  `engine_options=dict(num_iter=0, dis_num_iter=0)`, and the call of the test as it is
  (`fermi_energy=result.fermi_energy_up`, the direct bands of 18 bands at the mesh points,
  `max_band_distance=1e-3`, `sites=[0, 1]`, `**_OPEN`). Measured
  (`finding2_wellposed.log`, one sample): $\eta_2 = 8.0\times10^{-15}$ and
  $4.9\times10^{-15}$ eV, 6.81 and 7.09 eV with the old columns, the occupied mismatch
  $1.2\times10^{-15}$ Ry, and $\max|\mathrm{Im}\,J|/\max|J| = 1.5\times10^{-9}$ against the
  bound of $10^{-6}$. Without the frozen window the same set reads $3.2\times10^{-13}$ eV.
- **A guard where the cause is.** `overlap_project` and `dis_project` throw the singular
  values away (`Z, _, Vh`). Keep the smallest ratio $s_\mathrm{min}/s_\mathrm{max}$ over the
  mesh on `WannierFunctions`, and refuse in `exchange_from_wannier` (which is projection
  only) when it is below a threshold, with the mesh point, the number, and the sentence
  that the site-symmetry path already has: the kept bands carry an irrep that the trial
  orbitals do not, or more often than they do. Here the two populations are $2\times10^{-7}$
  and below against $1.3\times10^{-2}$ and above. The null values are the noise of the
  solve, read here at a `conv_thr` of $10^{-10}$ and $10^{-7}$; the fixture `unpolarized`
  solves one channel at $10^{-6}$, where they would be larger. So $10^{-6}$ is not safe
  for a loose solve, and $10^{-4}$ still leaves two orders under the smallest true value.
  The guard needs a test that shows it firing, and bands 5 to 12 are that test. A refusal inside
  `overlap_project` itself would also stop a run that goes on to minimise (`num_iter >
  0`), which starts from that gauge and may leave it; whether a minimisation repairs such
  a start was not looked at. A warning from `run_wannier` when `num_iter = 0` would serve
  the other users of a projection-only basis.
- **The texts.** The comment of the test, the fix log ("was not established") and the
  sentence of `PLAN.md` P213 get the cause. The message of the imaginary-part bound names
  one cause ("the two sets are not one spinor model"); with the guard above it is no
  longer reached for this one.

### 2. `_gap_middle` can take occupations that are not the run's, with no message

| where | mark |
|---|---|
| `defuqumat/workflows/exchange.py:866-894`, and `:839` where it replaces the level of the run | bug (latent, no run has taken this path) |

The claim is the docstring: "the middle of the gap at the run's electron count ...; refused
when no single level separates them", and the count of the fix, "an excluded band below
the kept ones holds one electron per channel and k-point".

What is wrong is that the function pools the two channels, sorts, and puts the level after
the `round(count)`-th state. The only refusal is an exact degeneracy at that position
(`< 1e-8` Ry). On a discrete mesh two neighbouring states almost never coincide, so the
refusal does not fire where its message says it does. The answer to the question of the
task is in the fourth case below: counting the excluded bands below the set as occupied is
right only when each of them is full in both channels, and nothing checks that.

The evidence is `gap_middle_probe.log`, four stand-in sets, no SCF.

- **A metal taken as a step (tetrahedra).** Three electrons on three points, one band
  crossing. The function returns a level with 2, 2, 1 up states and 2, 1, 1 down states
  below it. No refusal: the message "for a metal, use a smearing" is not reached. The
  level of the run, which `run_exchange` was given, is replaced by this one (`:839`).
- **A count that is not whole.** 2.9 electrons on three points is 8.7 states. `round`
  takes 9. `fermi_level_for_count` refuses such a count; this function does not.
- **Fixed occupations with a held moment.** Eight electrons at `tot_magnetization = 2`:
  the run fills 5 up and 3 down bands (`spin_electron_counts(8, 2) = (5.0, 3.0)`). With a
  spin splitting smaller than the gap, the pooled level fills 4 and 4. That is the
  constrained moment, which the message names and the guard does not refuse for fixed
  occupations (`:503` asks for `occupations == "smearing"`). A silicon calculator with
  `occupations = "fixed"` and `tot_magnetization = 2`, built and never run, passes
  `require_an_exchange_regime` (`eta_offmesh.log`), so `get_exchange` reaches this
  function with a held moment. No refusal, and the sum would run on occupations that are
  not those of the state that made $H^\uparrow - H^\downarrow$.
- **An excluded band below the set that is empty in one channel.** Eight electrons at a
  moment of 4 (6 up, 2 down), bands 1 to 3 excluded: band 3 of the down channel is empty.
  The run holds three kept up states and no kept down state per point, so a level between
  5.1 and 6.0. The count takes two electrons away per excluded band and returns 4.55, with
  two up states below it.

The refusal that the fix added, an excluded band among the kept ones, belongs here too.
It needs only `exclude_bands`, `num_bands` and the occupations of the system, and it fires
after the SCF and after the two Wannier runs (`:878-882`). It also refuses a selection
that ran before the fix, where the band was counted as occupied without a check.

None of this touches a number of record: FeO and nickel run with a smearing, and the fix
log says that no run reaches this function. The fix made it better than it was (an
excluded band above the set was counted as occupied before).

The correction is to use the counts that the run used. For fixed occupations at `nspin =
2` the run needs `tot_magnetization` (`scf/occupations.py:83`), so
`spin_electron_counts(nelec, tot_magnetization)` gives $n_\uparrow$ and $n_\downarrow$.
Refuse a count that is not whole. With $n_\sigma$ in hand the filling of every excluded
band is known (band $b$ is full when $b \le n_\sigma$), so the refusal of an excluded band
among the kept ones is no longer needed (if it stays, it belongs in
`require_an_exchange_regime`, before the SCF). Then one level exists exactly when the highest
occupied kept state of both channels, over the mesh, is below the lowest empty one; take
the middle, and refuse otherwise with the message of the constrained moment. For
tetrahedra there is no $n_\sigma$: refuse when the number of states below the pooled level
is not the same at every point in each channel (a metal), with "use a smearing". The four
cases of the probe are the test.

### 3. After the warning, the Methfessel-Paxton bisection still keeps a level at a band edge

| where | mark |
|---|---|
| `defuqumat/wannier/exchange.py:156-195` | regression risk; cost |

The detection is sound, as the section above says. Three things remain.

- **The level that is kept.** The bisection keeps the invariant "count at `lo` not above,
  count at `hi` above", so it converges to a crossing where the count goes up. On an
  insulator under Methfessel-Paxton the middle one of the three levels is the gap, where
  the count comes down to the electron count from above, so the bisection cannot return
  it. On the insulator of the probe (edges 0.3999 and 0.9006 Ry, width 0.02 Ry) it returns
  0.8913, which is 0.47 widths below the conduction edge, with an occupation of $-0.0355$
  on a conduction state. The two levels of the unit test at a width of 0.01 Ry give 0.2916,
  0.84 widths below the upper level. The SCF does not find its level this way:
  `_bisect_fermi` (`scf/occupations.py:534-575`) bisects the Gaussian count and refines by
  Newton, as `efermig` does, and its docstring names this trap ("bisection alone is not
  enough"). On the same insulator it returns 0.7941, in the gap, with every occupation in
  $[-7\times10^{-13}, 1]$; on the two levels of the unit test it returns 0.1500, the
  middle, at a width of 0.1 Ry (the bisection: 0.2134) and 0.2425 at 0.01 Ry; on the dense
  metal the two agree (0.595630). So on the `kmesh` path of an insulator (or of a metal
  with a gap near its level) under Methfessel-Paxton, the sum can run at another level
  than the run's, after a warning that does not say which level the run had. On nickel
  the level of the run was found to $1.1\times10^{-14}$ (the record), so no number of
  record is concerned.
  The correction is to find the level as the SCF does (`_bisect_fermi` on the model's
  energies with the weights $1/N_k$, as the last part of `warning_probe.py` calls it), and
  to keep the warning for the case that still has several levels.
- **The cost.** On 2 x 1728 x 18 energies at a width of 0.01 Ry the call takes 3.1 and 3.6
  s in two runs of the probe, of which the scan is 2.6 and 2.9 s and the 200 bisection
  steps the rest. The scan is 920 evaluations of the count against 200. This is on the
  `kmesh` path only and is small against the sum (43 s for a $12^3$ mesh of 9 functions
  in the record), so it is a nit. One call of `occupations` on a `(npts, 1)` against `(1, n)` block in chunks would
  remove most of it.
- **The resolution.** The scan has at most 4001 points. For the span of the probe (1.5 Ry
  of bands) the step is a quarter of the width down to a width of about 0.0015 Ry and 0.77
  widths at 0.0005 Ry, so the docstring's "a quarter of the width" does not hold for a
  small width. The docstring also says "warn, with the levels", and the message has their
  number and the one taken.

### 4. Four mutations of the fixes survive the fast files

| where | mark |
|---|---|
| `tests/unit/test_exchange_workflow.py:246-264`, `tests/unit/test_exchange.py:857-872` | missing test |

Of the 25 mutations of `mutations_fixes2.py` (the baseline apart), 20 are killed, one survives as it should
(Fermi-Dirac scanned too, which changes a cost only), and four survive that should not.
Three of them are on the band check. Each was run against the whole of
`test_exchange_workflow.py` (22 passed each, `mutations_fixes2_whole.log`); the unit file
does not reach the band check.

- **A contiguous slice from the first kept band of the model.** `columns = kept[below] +
  arange(num_wann)` is the half of finding 2 that the fix log quotes ("a contiguous slice
  is wrong whenever an excluded band lies among the columns"). The test excludes bands
  under the set only, so every slice it can see is contiguous.
- **`below` dropped.** `columns = kept[:num_wann]` passes, since the test has no kept band
  under the model (`below = 0`). The slow FeO file sees it by reading: its outer window
  leaves the two O 2s bands under the model, so `below = 2` there.
- **`k_batch` not forwarded to the band check.** No fast test runs `run_exchange` to the
  band check, so the new argument is covered by its signature only (the section above).

The fourth is on the warning: with the zeros of the gap kept in the sign list the unit test
still passes, since its two levels have no flat part between them. The sentence of the
docstring, "inside a gap the count is flat and is not counted", is what makes a cold
insulator quiet (`warning_probe.log`), and no test has that case.

The correction is two cases in the tests. The choice of the columns is index arithmetic,
so it does not need a crystal: give it a function of its own (the kept bands, `below` and
`num_wann` in, the columns out) and test it on stand-in sets as `_gap_middle` is tested,
with an excluded band among the columns and with `below > 0`. A real basis with an
excluded band inside a set is hard to make without cutting a multiplet (finding 1). For
the warning, add one assertion that a cold insulator is quiet. The `k_batch` line needs a
fast run of `run_exchange` through the band check, which the file does not have (held
silicon is refused by the guard for its two Fermi levels); it can stay with the slow
file, said so in the fix log.

### 5. The two slow tests were written and never run, and one line of them cannot fail

| where | mark |
|---|---|
| `tests/regression/test_exchange_chi0.py:99-123`, `tests/regression/test_exchange_feo.py:124-216` | not run; test that cannot fail (one line) |

The fix log says so ("edited, not run"), and I did not run them either, by the rule on slow
tests. What I can say from reading is in the section above: the calls are those of the
harness and the algebra of the phase is right. Three points for whoever runs them.

- `test_exchange_chi0.py:122`, `abs(plain - np.conj(x)) < 1e-12 * abs(x)`, holds by
  construction: `exchange_from_response` returns `-volume * conj(m)` or `-volume * m`. It
  tests that the switch is a conjugation, and not which of the two is right. The line that
  decides is `:121`, the phase of inversion, and its bound of $10^{-3}$ is 170 times the
  $6\times10^{-6}$ of the run file. Without the conjugation the same expression reads
  $2|X_{12}|$, so the bound separates the two, and $10^{-4}$ would too.
- `:120` pins the value to 0.05 meV, which is $5\times10^{-3}$ of $|X_{12}| = 9.78$ meV.
  The run file was made by the same code and the same arguments, so the agreement to
  expect is that of two runs of one input. It is a regression pin, and 0.05 meV is loose
  for one.
- In the FeO file the onsite turn on the first-shell bond $J_{22}(3,0,1)$ has no
  measurement under its bound of $10^{-4}$ meV (the docstring says so). Its first run is
  the measurement.

The files to run are `tests/regression/test_exchange_chi0.py` (about 11 minutes on one D22
core by the docstring) and `tests/regression/test_exchange_feo.py` (about 11 minutes, an
estimate).

### 6. Smaller points

- `workflows/exchange.py:518`: `int(options.get("num_iter", 0))` on
  `engine_options=dict(num_iter=None)` is a `TypeError` (`refusal_probe.log`). The old
  code had the same `int()` after the SCF, so this is not new. Nit.
- `wannier/exchange.py:179`: Fermi-Dirac skipped or scanned makes no difference to the
  result (the mutation survives, as it should); it is a cost only. No action.
- `workflows/exchange.py:339`: `write` on a result with no model now prints `# vertex:
  None`, where it printed `onsite`. Nit.
- The gate. The workflow file went from 24 s (the first review) to 52 s. The new cost is
  the three FeO calculators of the held-order test (9.5 s), the fixture `split_cells`
  (7.6 s), the band check (7.1 s) and the fresh calculator of the minimisation test (1.3
  s) (`fast_workflow.log`, one run). The basis of finding 1 would cost about the same as
  the band check does now. Nit.

## What was not verified

- **The gate and the suite** were not run. The two fast files were run, each alone, and
  `test_spin_flip_symmetry.py -k every_entry_point` under one mutation and its baseline.
- **The two slow files** were not run (finding 5), and FeO was not run in any form. That
  the numbers of record do not move rests on the reading of the diff and on the bitwise
  comparison of the sum on a random model.
- **The guard of finding 1 was not written or tried.** The threshold of $10^{-6}$ rests on
  silicon alone: the singular values of the FeO projection (24 bands, 18 functions) were
  not read. The FeO runs of record have $\max|\mathrm{Im}\,J|$ of $5\times10^{-9}$ to
  $2\times10^{-8}$ meV in their run files, so they do not have this problem.
- **Whether $\eta_2$ off the mesh also refuses a basis that lacks rank** is not decided,
  so I cannot say whether the guard is needed or only helpful. At 12 random points
  (`eta_offmesh.log`) bands 5 to 12 read 1.12 and 0.93 eV, and the default bound of 0.03
  eV refuses them. The control, bands 1 to 8, reads 0.29 and 0.28 eV on this mesh of 2 and
  is refused too, so the mesh is too coarse to separate the two. The test takes its
  direct bands at the mesh points, where $\eta_2$ cannot see the gauge.
- **The disentangled route with a projection that lacks rank** was not produced.
  `dis_project` has the same step ($U = Z_{[:, :n]} V^\dagger$), so I expect the same; the
  two disentangled cases of the probe have full rank.
- **The rule that separates the clean points that lack rank** is argued and not pinned.
  The column of `antisym_probe.log` (the levels with a weight above $10^{-3}$ in the left
  null space) shows one level at $\Gamma$ and at X for bands 5 to 12, which are clean, and
  also at L for bands 3 to 10, which are not ($5\times10^{-5}$ to $1.3\times10^{-3}$ Ry).
  A weight below that threshold on a second level would explain it; I did not look.
- **Why the noise is nearly real at a threshold of $10^{-10}$** (an imaginary part of
  $10^{-3}$ where a random phase would give $10^{-1}$) was not established. A solver whose
  vectors keep the reality of $H$ at a time-reversal-invariant point would do it. It does
  not change the finding.
- **`_gap_middle` and the level of finding 3 on a real run.** Both rest on stand-in sets
  and on synthetic spectra. No fixed-occupation, tetrahedron or Methfessel-Paxton
  insulator run was made through `run_exchange`.
- **The warning on nickel.** Whether the Methfessel-Paxton warning fires on the nickel run
  of the record was not checked; on a synthetic dense metal it is quiet.
