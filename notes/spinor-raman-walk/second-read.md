# Second read of branch `spinor-raman-walk` (P229), the code

Read on 2026-12-02 at `ad15a03f`, the range `99ab9be2..ad15a03f`. I read the diff under
`defuqumat/` and `tests/` first, then the whole-k spinor code it must agree with, then the record
and the D22 logs. Nothing on the branch was edited and nothing was committed. Every run below was
on this workstation, one Python at a time through `tools/local/py1.sh`, with
`defuqumat.__file__` printed. No slow test was run. D22 was not used.

## The verdict

I found no wrong number. The two spinor passes contract the same objects, in the same index
order, as the whole-k spinor code and as `s_psi_nc`. I checked this with my own runs, which share
no script with the record: the walked matrix and Raman tensors of the fully relativistic
ultrasoft AlAs pair are the whole-k ones to 1e-14, and a transposed spin pair moves the same
matrix by 3.2e-6.

One finding is important, and I closed it here by measurement: two regimes walk that the record
has no row for, although the docstring of the guard says that each has one. The other findings
are minor. They are about what the tests can see, one line of the routing that nothing can reach,
an open item that is right but too narrow, and texts that still describe the old route.

The branch can merge after the fixes of findings 1, 2, 3 and 8, which are texts and tests and
change no number. The slow files of finding 4 are yours to run. What I could not verify is
listed at the end: the 19 new slow tests were never executed by anyone, and I did not run them
either.

## What I ran

All on the worktree's package. The scripts and the logs are in
`notes/spinor-raman-walk/second-read/`.

I ran the fast pass test on the branch first, `tests/unit/test_spinor_walked_phonon_passes.py`,
and its 2 tests pass.

I reran one mutation of the record, `shared-qq-transposed`, the `qq_so` of `frozen_separable`
with its spin pair transposed, on a copy of the package in the scratchpad. The frozen Hessian
test fails by **2.4418621641991638e-3**, the record's number to every digit.

I ran four routing mutations of my own against the fast files `test_spinor_walk_routing.py`,
`test_partial_walked_phonons.py`, `test_spinor_phonons.py` and `test_spinor_third.py` (40
tests). With `_spinor_walk_lacks` returning `None`, 3 fail. With its metal line removed, 1
fails. With the `nspin_mag != 1` backstop of `dynamical_matrix` removed, 1 fails. With
`whole_k=None` in `raman_tensors`, **40 pass** (finding 2).

I took a route identity of my own (`route_probe2.py`). It is one SCF in speed mode, then the
whole-k arm (`memory_mode='speed'`) and the walked arm (memory mode, a host store), each arm
asserting its route, at `tr2 = 1e-24` and a CG threshold of 1e-12. The numbers are relative to
the largest element, the frequencies absolute in cm^-1.

| cell | chunks | matrix | frequencies | Raman tensors | Born charges | matrix from the kept response |
|---|---|---|---|---|---|---|
| AlAs US fully relativistic, 8/32 Ry, `2 2 1`, `nosym` (4 points) | 3, 1 + 2 padded | 4.6e-15 | 1.6e-12 | 1.1e-14 | 1.8e-14 | 5.3e-15 |
| the same with `nbnd = 12` (4 empty bands in the store) | 3, 1 + 2 padded | 1.4e-14 | 4.0e-12 | | | |
| Si US scalar spinor on its wedge (`si-epsilon-us.in` with `noncolin`, 12/96 Ry, 10 points, a shifted grid) | 3, 3, 3, 1 + 2 padded | 2.2e-15 | 1.3e-11 | | | |
| Si US scalar spinor on its wedge (`si-us-nosym.in` with `noncolin` and its symmetry, 12/96 Ry, 3 points, unshifted) | 2, 1 + 1 padded | | | 6.0e-15 | 6.0e-15 | 1.2e-13 |
| Se, spin-orbit, norm-conserving, on its wedge (12 Ry, 4 points) | 3, 1 + 2 padded | 1.5e-14 | 2.1e-11 | | | |
| the same at 8 Ry | 3, 1 + 2 padded | | | 6.2e-16 | 5.5e-15 | 8.8e-15 |

The same identity can see the convention. On a copy of the package with the spin pair of
`qq_so` transposed in `mixed`, the walked matrix of the first cell moves by **3.2e-6** and the
frequencies by 8.2e-4 cm^-1. So the 4.6e-15 of the first row could have read otherwise.

I checked `S'` against the operator of the SCF, on the converged states of the first cell. The
reference is the `jvp` in the positions of `<psi_m|S(x)|psi_n>` through
`SpinorHamiltonian.apply_s` (`over_kpoints(..., overlap=True)`). `overlap_derivatives` and the
walked `mixed` pass, chunk by chunk, both read **1.3e-15** against it. This check does not share
the einsum string with the code under test, which the fast test of `S'` does.

I compared the Raman activities of the spectrum mode by mode, from the two arms of the first
cell (`vibrational_spectrum` with `raman=` and `phonons=` handed in). They agree to **2.0e-14**
of the largest. The acoustic activities are 1e-5 of the optical ones on this cell.

I repeated the first cell at the default stops (no `tr2`, the scheduled CG threshold), which is
what a default run sees. The matrix reads 4.8e-15, the Raman tensors 1.2e-14, the Born charges
1.8e-14, the matrix from the kept response 1.7e-14 and the activities 1.9e-14. This is one cell
and one sample.

I read the route of the collinear tests with no SCF, with the record's
`route_collinear_identities.py` and with `route_more.py` for four more files (finding 5).

## The findings, ranked

### Important

**1. Two spinor regimes walk with no row in the record, and the guard's docstring says they have
one.** `defuqumat/response/phonon.py:2476-2480` says that a regime walks only where it was put
against the whole-k route, "norm-conserving with and without spin-orbit coupling, ultrasoft
scalar and fully relativistic, PAW scalar, each on a `nosym` cell and on a wedge, at one k-point
a chunk and at a padded chunk". The rows of `d22/logs/impl/compare-impl.log` are fewer. The
norm-conserving spin-orbit cell (Se) has one arm, `nosym`, at one k-point a chunk: no wedge and
no padded chunk. The scalar ultrasoft spinor (Si) has `nosym` arms only. Both walk by default
with symmetry. This is the trap "the forecast sentence under a verified table".

I measured both here (the table above), the matrix solved alone and the Raman tensors with
the matrix from their kept response. The spin-orbit wedge at a padded chunk reads 1.5e-14 on
the force constants and 6.2e-16 on the Raman tensors. The scalar ultrasoft wedge reads
2.2e-15 and 6.0e-15. So no number is wrong. The fix is two lines of text and two rows. Reword the docstring
to the rows that exist. Add the two cells to `SPINOR_CELLS` of
`tests/regression/test_streamed_phonons.py` (`se-trigonal-soc` at 12 Ry with its symmetry at
`k_batch = 3`, and `si-epsilon-us` with `noncolin` on its wedge), or cite this note in the
docstring. The fully relativistic ultrasoft wedge has one D22 arm (1.8e-15, 4.7e-15) and no
committed test either. Its row would be `alas-epsilon-us-soc` with `wedge = True` on the
file's own `4 4 4` mesh: at `2 2 2` the wedge has 3 points, and the fast test of the cell
builders asserts `nk > 3`.

### Minor

**2. The route rule in `raman_tensors` cannot be reached, and no test would see it removed.**
`defuqumat/response/nonlinear.py:516` passes `whole_k=_walk_lacks(calculation, None)`. Every
regime that `_walk_lacks` names with `chosen = None` is refused by the doors above that line: a
sawtooth, `nspin = 2` and a metal by `require_a_sternheimer_regime(calculation,
noncollinear=True)`, a fully relativistic PAW spinor by
`require_a_measured_spinor_third_derivative`. I read the body of the gate and not only its
signature: with the defaults it calls
`refuse_sawtooth`, whose predicate is the one `_walk_lacks` reads (`scf/sawtooth.py:176`), it
refuses `occupations != 'fixed'` and it refuses `nspin == 2` (`response/sternheimer.py:1602`,
`:1705`, `:1713`). So the argument is `None` for every run that
arrives, and the reason in the comment (the spectrum solving the displacement response twice)
cannot happen today. With `whole_k=None` in its place all 40 fast tests pass. The line is the
right default for the day a door is lifted, so keep it. The fix is a sentence in the comment
that says no regime reaches it today, and one fast test: patch `phonon._walk_lacks` to return a
name and assert `sentinel["stream"] is False` in `tests/regression/test_spinor_third.py`. Then
`tests/unit/test_spinor_walk_routing.py`'s sentence "the two cannot disagree" is tested.

**3. One bound of the new slow tests has no measurement.**
`tests/regression/test_streamed_third.py:360` asks the Raman activities of the walked spectrum
to be the whole-k ones to 1e-10 of the largest. The record says that no arm measured it. The
collinear twin of the same test asks 1e-7 (`:170`). On the committed cell the three acoustic
modes sit at -1.4942, -1.4914 and -1.4911 cm^-1 (`d22/logs/impl/new-alasfr-whole.log`), so
`_multiplet_sums` at 1e-3 cm^-1 cuts the triplet in one plus two, and two routes whose matrices
differ by 1e-14 rotate such a pair by about 1e-6. The activity of an acoustic mode is a residue
of the translational sum rule, so I expect the test to pass, but that is a forecast. On my
small cell the activities agree to 2.0e-14, but its acoustic modes are 5 cm^-1 apart, so it
does not test the near-degenerate case. With an acoustic activity of 1e-5 of the largest and a
rotation of 1e-6, my estimate of the worst case is 1e-11, a factor of ten under the bound. The
fix is one of two: read the activities from the two saved D22 arms of `alasfr` before the
test is run, or take the twin's 1e-7 until an arm reads them.

**4. The 19 new slow tests were never executed, and the slow tests that changed route have no
number at their own stops.** The D22 arms ran `probe.py`, which is not the test code. I read
the two files and ran pyflakes on them (clean), and the fast test
`test_the_cells_of_the_slow_spinor_identities_are_the_regimes_they_name` builds their cells.
Their assertions are not exercised. This follows the rule that slow tests are yours to run, so
it is a condition of the merge and not a defect. The order I would run them in: the two
`alas-us-rel` cases of each file first (the only cells where the convention can be read), then
`test_spinor_phonons.py`, whose scalar-against-spinor identities (bounds 1e-8 and 1e-7, measured
with the spinor on the whole-k route) now have both sides on the walk at `tr2 = 1e-18` and the
scheduled CG threshold. On my small cell the two routes agree to round-off at the default stops too (4.8e-15 on the matrix), which is
one sample on one cell and says nothing about bismuthene.

**5. `OPEN.md` Part XLI item 1 is right, and it is too narrow.** I checked the claim three ways.
The route read with no SCF gives the record's table: the device store of each collinear cell
with more than one k-point walks, and only the two `gamma` cases keep the whole-k route. The
dates fit: the assertion `kept.walked is None` was written on 2026-10-16 (`67750b8e`), memory
mode became the CPU default on 2026-10-21 (`4e6ca24a`), and `PLAN.md:31863` lists exactly the
two `unshifted-nosym` cases of `test_a_partial_matrix_from_a_kept_response_is_its_rows` with
"`walked` is a `StreamedDisplacements` where the test asks for `None`". And the item does not
overclaim: `test_the_walked_strain_derivative_is_the_whole_k_one` asks for `keep_internals=True`
on its whole arm, which never walks, and the item does not list it.

The same pattern is in more files than the item names. Read with no SCF (`route_more.py`): the
four cases of `tests/regression/test_streamed_response.py`
(`test_the_streamed_response_is_the_whole_k_response`), the four of
`tests/regression/test_streamed_strain.py`
(`test_the_walked_strain_response_is_the_whole_k_response`, which asserts the walked arm's store
and not the whole arm's), and the three phonon at `q` tests at the end of
`test_streamed_phonons.py` (`SMALL`, 8 k-points at `k_batch` 1 and 3). Each hands a device store
of a memory-mode calculation at a chunk smaller than the mesh to the arm it calls whole.
`tests/regression/test_phonons_at_q_nlcc.py:217` has the same shape and I did not read its
route. `test_streamed_piezo.py` asserts `"field" not in whole_field.internals`, so it either
takes the whole-k route or fails; I did not find which. So since 2026-10-21 these
tests do not compare the collinear walked field response, strain response, `Gamma` phonon or
phonon at `q` with the whole-k route. I did not survey the rest of the suite: other files may
still make the comparison (`test_spinor_third.py` and `test_strain_spin.py` build their whole
arm in speed mode). The fix is the item's own: the whole arm in
`memory_mode='speed'` and each arm asserting its route. The item should list these files too.
This is outside the diff and does not block the merge.

**6. The docstring of `chunked_phonon.py` reads as if a PAW spinor with spin-orbit coupling were
measured.** `defuqumat/response/chunked_phonon.py:76-78`: "norm-conserving, ultrasoft and PAW
spinors with and without spin-orbit coupling". A fully relativistic PAW spinor has no row and
keeps the whole-k route. Say "norm-conserving and ultrasoft with and without spin-orbit
coupling, PAW without".

**7. A walked response handed in has no stop for a magnetized spinor.** `_walk_lacks` returns
`None` for `nspin_mag = 4` (`phonon.py:2465`), and the branch that assembles a walked response
(`phonon.py:445-467`) does not repeat the backstop of the solve branch (`:494`). Nothing can
reach it: `_require_no_spinor` and the Raman door both refuse a magnetized spinor first, so no
walked response of one exists. The fix, if wanted, is to move the backstop above both branches.

**8. The texts a user reads still state the old route.** `docs/guide/raman.md:533` ("A spinor
run holds every k-point in memory for this step"), `docs/guide/phonons.md:790` (a spinor in the
list of cases that hold every k-point), `.claude/rules/scope.md:222-223` ("on the whole-k
route", "(whole-k)"). The record lists them as outstanding. They are false from the merge on,
so they belong in the merge commit, with the time pair of `PERFORMANCE.md`.

**9. The card walks on one arm that is not its default.** The arm on the RTX A2000 is at
`k_batch = 1`. The default dial on a card is `'fit'`, which takes the largest chunk the card
holds, so the default run of a spinor on a card walks at a chunk that no card arm has. The CPU
arms at `k_batch = 3` cover the padded chunk and the card arm covers the device, so I expect no
surprise. The record says this already; one arm on D22 at the default dial closes it.

**10. The acceptance of Phase 4 is reworded in the record.** `PLAN.md` P229 changes "a peak that
does not grow with `nk`" into "the walked peak minus its stores does not grow with `nk`". The
physics is right: on a CPU the stores are host memory on both routes and are proportional to
`nk` by construction. It is your plan's acceptance, so the choice is yours.

**11. Small things in the tests.** `_spinor_case`, `_spinor_ground` and `_counted_assembly` are
written twice, in `test_streamed_third.py:217-296` and `test_streamed_phonons.py:307-366`.
`_spinor_case` and the fixture of `test_spinor_walked_phonon_passes.py` write a
`NamedTemporaryFile(delete=False)` that nothing removes, ten files a run of the fast gate.
`defuqumat/response/chunked.py:820-821` has the continuation line of the renamed call at the
old column. The slow list of `test_spinor_third.py` could take one more case,
`(_raman, "walk")`: the spinor walk against the `nspin = 1` walk, which shares nothing with the
whole-k spinor route.

## The four questions

**The contractions.** `mixed` cuts the `2 npwx` band as `(2, npwx)`, the up component first,
projects both on the chunk's `vkb`, and contracts `conj(becp[m, a, i]) qq_so[a, b, i, j]
becp[n, b, j]`. This is `spinor_s_psi` (`scf/driver.py:2623-2640`) and `s_psi_nc`
(`PW/src/s_psi.f90:346-350`, `ps(ikb, 1) = qq_so(1) becp(1) + qq_so(2) becp(2)` and
`ps(ikb, 2) = qq_so(3) becp(1) + qq_so(4) becp(2)`), and it is the
string of `overlap_derivatives` (`phonon.py:1327-1333`). `frozen_separable` is the text that was
inside `_born_passes`, moved; its collinear branch is the text of the removed `separable_us`,
so no collinear program changes. Its spinor branch takes the bare `dvan_so` and `qq_so`, as
`energy_at(spinors=True)` does (`forces/energy.py:807-851`), and `Lambda` has no spin index.
`fcoef` enters where it should and nowhere new: inside `qq_so` and `dvan_so`, inside
`becsum(rows=)` and inside the perturbed coefficients, all shared with the whole-k route. The
signs are the collinear ones (`-1/2 psi S'`, `- Tr[Lambda (S - 1)]`). The walked third
derivative (`chunked_third.py`) has no contraction of its own: it reads `S` and `H` from the
Hamiltonian objects.

**The routing.** From `_walk_lacks` and `_streams`, not from the record. A nonmagnetic spinor
walks in memory mode wherever a collinear run walks, with these exceptions that keep the whole-k
route: a fully relativistic PAW dataset, a metal, a sawtooth field, and an `atoms=` subset with
symmetry. A magnetized spinor is refused on both routes. Each guard fires in a fast test, and my
mutations confirm it for the two spinor lines and the backstop. No collinear route changes:
`_walk_lacks` differs only inside its `noncolin and nspin_mag == 1` branch, and the new
`whole_k` of `raman_tensors` is `None` for every collinear run that passes its doors (finding
2). The regimes that walk without a committed identity test are those of findings 1 and 9.

**The tests.** Each fast test can fail: the six mutations of the record and three of my four do
fail. The bounds of the pass tests (1e-12) sit between a measured 0.0 to 1.7e-15 and a smallest
wrong rule of 2.4e-3. The bounds of the slow tests (1e-10 relative, 1e-6 cm^-1) sit between a
measured 1e-15 to 1.5e-13 (7.9e-13 on the card) and a smallest wrong rule of 5.3e-6 on the
committed cell, 3.2e-6 on mine. The exceptions are findings 2, 3 and 4.

**The traps.** I read the diff against `.claude/skills/trap-check/traps.md`. The code has no
hit: no `abs`, no `np.asarray` on a differentiated value (`jnp.asarray(moved.qq_so)` does not
depend on the positions), no dtype literal (`.astype(psi.dtype)`), no walk over k outside the
compiled passes, no band diagonal, and the padded rows keep zero weight and zero multipliers.
Three traps are in the record and the tests: the forecast sentence under a verified table
(finding 1), a tolerance that no measurement delivers (finding 3), and a line whose removal
reads the same as its presence (finding 2).

## What I did not verify

- No slow test, new or old. The 19 new ones were never executed.
- The card. I read the D22 logs of the two card arms and ran nothing there.
- The D22 arms themselves. I read `compare-impl.log` and three arm logs. Every arm prints
  `converged = True` (34 lines) and the whole-k arm asserts that it did not walk. The arms ran
  at `e44ee8a3`; the diff from there to the tip changes no numerical line, only the two routing
  lines that were lifted and the texts.
- Bismuthene on the walk, and any cell with more than three atoms.
- The fully relativistic ultrasoft wedge. It has one D22 arm, which I read and did not repeat.
- A fully relativistic PAW spinor and a spinor metal on the whole-k route they keep. The branch
  does not change that route, and I ran neither.
- The memory table of the record. I did not take a peak.
- The cutoffs of my cells are far too low for the physics (the acoustic modes of the first cell
  are at -55 cm^-1). A route identity holds at any cutoff, and that is all they are used for.
