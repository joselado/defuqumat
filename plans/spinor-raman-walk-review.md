# Second read of `plans/spinor-raman-walk.md`

Read on 2026-12-01 against master `a57f7eee`, with the code, the probes and the D22 logs in
`notes/spinor-raman-walk/`. I ran two small probes on this workstation through
`tools/local/py1.sh`, each with no SCF. They are in the session scratchpad and their output is
quoted below. Nothing under `defuqumat/`, `tests/` or the plan was edited.

## The verdict

The diagnosis holds. I read every pass of the walked route and found no third collinear
contraction. The two passes the plan names are the only ones: `overlap_matrix` in `mixed`
(`response/chunked_phonon.py:570-575`) and `separable_us` (`:716-724`). I read all of
`d22/logs/compare.log`. Rows 1 to 19, the wrong rules, the loose-stop pair, the three
collinear baselines and the null (0.0 on every array) read as the plan says.

The plan can go to implementation after the corrections below. Steps 1 and 2 can start now.
Findings 1 and 4 change step 3: what is admitted to walk, and what `_walk_lacks` says about a
magnetized spinor. The other findings change the tests, the slow list and the record.

## What I confirmed in the code

Each claim "carries a spinor" of the plan's pass table is right.

- `bare` (`chunked_phonon.py:546-562`) applies the moved Hamiltonian per channel. A spinor has
  one channel of length `2 npwx`.
- `sums` and `forward` call `Calculation.becsum(rows=)`, which branches on `noncolin` at
  `scf/driver.py:5754`. So `fcoef` and `add_becsum_so` are the same function on both routes.
- `orthogonal`, `embed`, `multipliers` and `_ground_state_multipliers`
  (`phonon.py:1597-1605`) have no spin index. `Lambda` has none in the spinor functional
  either (`forces/energy.py:1040-1069`).
- `pull_nc` goes through `forces/chunked.py:_separable`, whose spinor branch is at `:165-168`.
- `chunked_third.py` loops over `nspin_mag` in the PAW blocks and its `measure` reads
  `r.shape[0]`, which is 1 for a nonmagnetic spinor.
- Padding. `k_chunks` repeats a row (`batching.py:522-544`). A repeated row has zero weight
  in every sum, and its multipliers are zeroed (`chunked_phonon.py:476`). The ground-state
  multipliers of a zero-weight row are zero too. Rows 2, 9, 11, 13, 17 and 19 cover a padded
  chunk.
- A wedge. Both routes symmetrise with the same functions (`_symmetrize_modes`,
  `symmetrize_becsum_modes`, `symmetrize_atom_cartesian_tensor`,
  `symmetrize_atom_pair_tensor`). So a route identity cannot see a wedge defect they share.
  P202 covers part of it. On Se with spin-orbit coupling, a norm-conserving dataset, the
  whole-k wedge meets its closed grid (2.0e-6 on the Raman tensors, two SCFs). On the AlAs
  wedge without spin-orbit coupling the spinor gives the scalar tensors (5.7e-14). Nothing
  cited puts a fully relativistic ultrasoft wedge (row 17's cell) against its closed grid.
  This does not block: the whole-k route already runs there, and the walk adds no
  symmetrisation of its own.
- A magnetization (`domag`, `nspin_mag = 4`) is refused at both doors before any route is
  chosen (`require_a_measured_spinor_third_derivative`, `_require_no_spinor`).
- The plan's claim that `_walk_lacks` returns `None` for every collinear run that reaches the
  Raman door is right. `require_a_sternheimer_regime` refuses every scheme other than
  `'fixed'`, `nspin = 2` and a sawtooth there (`sternheimer.py:1705-1722`), so a smeared
  ultrasoft insulator never reaches the new line.

## The findings, most severe first

### 1. Three ways a spinor walks after step 3 with no identity row (changes step 3)

The plan's rule is that "a regime walks only where the walked route was put against the
whole-k one". After step 3 three things walk that no row covers.

- **A card.** In memory mode on a card the rule always walks (`efield.py:608-611`). The plan
  says step 4 "should" add one card arm. It is optional in the plan, yet the route changes on
  every card the moment step 3 lands.
- **A subset of the atoms, `atoms=`, on a `nosym` spinor.** `_walk_lacks` names a subset only
  with symmetry (`phonon.py:2457-2458`). So after step 3 a spinor subset walks, through
  `StreamedDisplacements(..., chosen)` or `force_constants(atoms=)`. No row and no test runs
  it. The collinear walked subset is measured (I54), and nothing in the row map is
  spin-dependent, so the risk is low. It is still unmeasured.
- **The default store.** Every probe arm handed the walk a host store
  (`probe.py`, walk arm, `wavefunctions = np.asarray(state["psi"])`). On a CPU `run_scf`
  returns a device store (`memory_preset` keeps `wfc_store = 'device'`), and `get_phonons` of a
  spinor then walks by `walks_chunks` (`k_batch = 1 < nk`). The Raman route re-diagonalises
  into a host store first, so it is the same there. The standalone matrix is not: it walks the
  device store it is given (`phonon.py:526-530`).

Correction. In step 4, make the card arm a requirement and add one standalone arm with a
device store and one with `atoms=(0,)` on a `nosym` spinor. These are three cheap arms on
cells already run. If any is not run before step 3 lands, name it in `_walk_lacks` instead, as
the plan does for a fully relativistic PAW spinor.

### 2. The spin convention is read on one cell only (tests)

On a scalar-relativistic dataset `qq_so` is exactly `1 x qq` and `dvan_so` has no spin
off-diagonal block. I checked it on the four datasets of the table with `noncolin = .true.`:

```
si-us-nosym:          max|qq_so - 1xqq| = 0.000e+00, off-diagonal spin block 0.000e+00
si-paw-nosym:         max|qq_so - 1xqq| = 0.000e+00, off-diagonal spin block 0.000e+00
alas-piezo-tiny-paw:  max|qq_so - 1xqq| = 0.000e+00, off-diagonal spin block 0.000e+00
alas-epsilon-us-soc:  max|qq_so - 1xqq| = 5.372e-02, off-diagonal spin block 1.848e-02
```

So on rows 8 to 11, 14, 15, 18 and 19 all four wrong rules of the plan give exactly the
right number. Those rows check the layout of the `2 npwx` band and the reshape, which is
worth having, and nothing about the convention. The convention rests on the fully
relativistic ultrasoft AlAs pair alone (rows 12, 13, 16, 17 and the wrong rules). This is the
trap "a confirming number counts only if the alternative would have read differently".

The slow list has that pair once, at one k-point a chunk, in `test_streamed_third.py`. No
padded chunk and no standalone matrix of it is in the slow list, and the cells of the slow
`test_streamed_phonons.py` test are not named.

Correction. Say in the plan which rows read the convention and which read the layout. Add to
the slow list the relativistic ultrasoft pair at `k_batch = 3` (row 13, a padded chunk) and
its standalone matrix (row 16) in `test_streamed_phonons.py`. Name the cells of that test.

### 3. The fast test of the frozen energy never runs `pull_us` (tests)

`pass_level.py` defines its own `separable` and sums it over chunks. It never calls
`passes["pull_us"]`. So if step 1 moved the function and left `pull_us` on the collinear copy,
that fast test would stay green. The Raman tensors do not read this pass at all (the plan's
own wrong-rule rows, 2.1e-14). Only the slow matrix identity, written and not run, would see
it.

The same test also cannot pin a convention. Its two sides call the same
`_spinor_projector_energies` and `_spinor_constraint_energy` (`forces/energy.py:1040-1127`),
since `energy_at(spinors=True)` uses them too. Its controls change the input of a shared
function, not the walked code. So it tests that the chunks add up and that a padded row
counts zero. The "number that pins it" column of the conventions table overstates this for
`dvan_so` and for the constraint metric. What pins them is the route identity's wrong rules on
the relativistic pair (5.2e-4 and 1.8e-2 on the force constants) and I3 against `ph.x`.

Correction. Add one fast test that executes `passes["pull_us"]` for a spinor on random bands.
The state tangent of that pass is `embed(psi, dpsi) + orthogonal(psi, overlap)`
(`chunked_phonon.py:732`), so set `dpsi = 0`, `overlap = 0`, `dLambda = 0` and
`g_b = g_rho = dg_b = dg_rho = 0`. Its sum over chunks along `e_p` is then the frozen Hessian
column of `kinetic + nonlocal - Tr[Lambda (S - 1)]` at the ground multipliers. The reference
is a `jvp` of `jax.grad` of the same three terms of
`energy_at(terms=True, multipliers=ground, spinors=True)` on the whole k-set. The pass reads
`moved.qq_so` itself, so the control goes on the reference side: the reference with a
transposed `qq_so` (or `dvan_so`) must differ. Rewrite the conventions table so each row
names what can fail.

### 4. Two slow measurement tests of a magnetized spinor hit the backstop (slow list, record)

`test_spinor_phonons.py` bypasses `_require_no_spinor` for its I79 measurements
(`spinor_guard_bypassed`, `:65-70`) and builds `Calculation(system, pseudos)` with the defaults
(`_magnetic`, `:318-336`). Today `_walk_lacks` returns `None` for `nspin_mag = 4`, since its
spinor line asks for `nspin_mag == 1`. I read the route on the cells without an SCF:

```
h-chain-afm spinor:   nspin_mag=4 nk=2 k_batch=1 memory  lacks=None  streams(device)=True
h4-cycloid-90:        nspin_mag=4 nk=3 k_batch=1 memory  lacks=None  streams(device)=True
h4-cycloid-90-nosym:  nspin_mag=4 nk=4 k_batch=1 memory  lacks=None  streams(device)=True
```

So `test_an_antiferromagnetic_spinor_metal_gives_the_lsda_force_constants` (`:446`) and
`test_the_textured_wedge_is_the_whole_zone` (`:462`) walk and then stop at the backstop of
`phonon.py:494-506`. This is inferred from the routing and not run (the tests are slow). It is
on master now, probably since memory mode became the CPU default (not checked in the
history). It is not in `OPEN.md`, and the plan does not cause it. The two O2 tests do not walk, since O2 has one k-point. The plan
rewrites the line that decides it, and step 3(c) keeps the backstop for `nspin_mag = 4`, so
the tests keep failing after it.

Correction. Decide it in step 3. The smallest change is `memory_mode='speed'` in `_magnetic`,
the route of the 2026-10-16 measurements. The other is a `_walk_lacks` line for
`nspin_mag = 4`, which would also change
`test_the_walked_route_refuses_a_spinor_even_past_the_spinor_guard` (`:360-380`). Put the two
tests in the list of slow files for you to run, and record the defect in `OPEN.md`.

### 5. The forecast for `test_spinor_phonons.py` names no cell (slow list)

The plan says these slow tests "should hold" on the walk. One of them is the bismuthene test
against `ph.x` (`:216`). That slab is the only committed cell where the `fcoef` dressing of
the phonon is resolvable, and the `1 x qq` control moved its `E_2g` from 118.18 to 174.29
cm^-1 (`phonon.py:2243-2246`). The walked spinor was never run on it, and nothing in the plan
measured a slab. It is about 6 GB and 20 minutes an arm, a Triton test. The tests also run at
the default `tr2 = 1e-18` and the default CG threshold. The plan's "1e-13 from the whole
route" was taken at `tr2 = 1e-24` and 1e-12, and its loose-stop number (2.7e-8 on the force
constants) at 1e-14 and 1e-10. At the defaults of these tests the plan has no number. In the
scalar-against-spinor identities the scalar side already walks, so after step 3 both sides
are on one route and the forecast is safe there. The `ph.x` tests (relativistic AlAs and
bismuthene) are the ones whose route moves against a fixed reference.

Correction. Say plainly that the forecast is not measured. Put the bismuthene test first in
the list for you, with its cost. If step 4 has room, one walked arm of bismuthene against its
whole-k arm on one ground state would replace the forecast with a number.

### 6. Step 1's "must not move" list is short (step 1)

The function step 1 moves to module level, `separable` of `chunked.py:706-719`, lives in
`_born_passes` (`chunked.py:637`). That serves the walked Born charges at `kind="positions"`
and the walked piezoelectric tensor at `kind="strain"` (`chunked.py:514-515`). The plan lists
the collinear walked phonon and "the walked Born charges' fast tests". The walked
piezoelectric tensor and the spinor walked Born charges are missing.

Correction. Add to step 1's bit-identity arms one walked Born-charge run (collinear and
spinor) and one walked piezoelectric run, compared with `probe.py compare` at 0.0.

### 7. The memory section (record)

The arithmetic of the plan is right, and the acceptance reading holds once one term is added.

- **The store formula misses the field's commutators for an augmented dataset.**
  `StreamedField` keeps them when `keep_commutators and dipole is not None`
  (`chunked.py:242-243`), and the Raman route asks for `keep_internals=True`
  (`efield.py:431`). So the PAW cell holds 28 sets, not 25. One set grows by 0.78 MiB from 8
  to 27 k-points (19 x 8 x 338 complex numbers), so the stores grow by 21.9 MiB. The walked
  peak grew by 25.3 MiB (4090.3 to 4115.6). What is left, 3.4 MiB, is the setup's own growth
  (826.5 to 829.3, 2.8 MiB). On the norm-conserving cell no commutators are kept, and 19 sets
  grow by 55.8 MiB against a peak growth of 68.9 MiB. The residue of 13.1 MiB is 4.4 MiB once
  the setup's 8.7 MiB is taken off. So the formula is `S + (6 + 6 nat) O`, plus
  `(3 + 3 nat) O` for an augmented dataset. The same correction applies to
  `notes/memory-inventory.md` row 91.
- **Each arm is one sample.** The setup readings of the pairs scatter by 2 to 8 MiB, which is
  the size of the residues above. `CLAUDE.md` asks for a median and a count for a "did not
  move" check. Two `nk` points also cannot tell a flat curve from a slow one.
- **"Peak minus the stores does not grow with `nk`" rewords Phase 4's acceptance**, which is
  "a peak that does not grow with `nk`" (`plans/memory-management.md:261`). It is the right
  reading on a CPU, where the stores are host memory and both routes hold them. The plan
  should say that it rewords the rule, and why.
- "Per k-point ... the walk adds its stores, 3 MiB" is 3.6 MiB a k-point measured
  (68.9 / 19) against 2.9 MiB of stores.

Correction. Fix the formula and the inventory row. In step 5, take three samples an arm and a
third `nk` point on the larger sphere, and state the rewording.

### 8. Smaller points of the record and the tests

- `defuqumat/memory.py:713-722` states the old rule in `UNSIZED_GET` ("whole-k for a
  spinor", "whole-k for every spinor (OPEN, exit 137 at 6 GB)"). Add it to step 3(d). The
  docstrings of `test_a_nonmagnetic_spinor_passes_every_door` and
  `test_a_nonmagnetic_spinor_phonon_passes_every_front_door_guard` also state it.
- The plan cites the pass-level `S'` numbers "at one k-point a chunk and at three". The log
  `logs/pass-level-alasfr.log` has a chunk of 3 only.
- "A fully relativistic PAW dataset at the Raman door (`:284`, exists)" is a test of the guard
  function on a `SimpleNamespace`, not of `raman_tensors`. It is enough for the guard. The new
  `_walk_lacks` line should use the same predicate (`noncolin`, `is_paw` and
  `system.lspinorb`), so the two doors cannot disagree. Three fully relativistic PAW datasets
  are committed (`I.rel-pbe-n-kjpaw_psl.1.0.0.UPF`, `Ni.rel-...`, `Pt.rel-...`), so "no
  committed dataset" in the record should read "no committed insulator".
- Name the predicate of the new "spinor metal" line. It should be the one `_overlap_metal` and
  the Sternheimer guard use, `system.occupations != 'fixed'`.
- "The electrostriction of the same runs still reads `stream=False`" holds for the
  norm-conserving runs only. The ultrasoft spinor's electrostriction is refused before it
  (`test_spinor_third.py:247-262`).
- The fast test of the frozen energy: in `pass_level.py` the reference `energy_at` alone took
  4.7 s and the setup 3.3 s. It is over the five-second line as written. The plan already
  allows a lower cutoff. Say which.
- The paragraph on `OPEN.md` Part XXXIV item 1 says the passes of `chunked_third.py` are "the
  same for a displacement and for a strain". They are called with `project=True` for the Raman
  tensors (`nonlinear.py:668-670`) and with the default `project=False` for the strain
  (`electrostriction.py:1221-1223`), so `mode_states` differs as well. Add the unprojected
  state tangent to "what is left" before it goes into `OPEN.md`.

## The guards that stay, and whether each is shown to fire

- A magnetization at the Raman door: `test_spinor_third.py:265`, fires on a real calculation.
- A fully relativistic PAW dataset at the Raman door: `:284`, fires on the guard function
  with a namespace (finding 8).
- The backstop at `phonon.py:494`: `test_spinor_phonons.py:360-380`, fires past the front
  guard on a host store. It stays valid after step 3(c), since its cell has `nspin_mag = 4`.
- The two new `_walk_lacks` lines (a fully relativistic PAW spinor, a spinor metal): the plan
  adds a fast test for each. Good. Each should also assert that `_streams` then returns
  `False` on a device store, as `test_partial_walked_phonons.py:132-155` does, so the line is
  read by the route and not only returned.
- Nothing guards the three regimes of finding 1 today. That is the finding.

## Test placement

The placement follows `.claude/skills/test-runs/SKILL.md`. The route identities are full
Raman calculations of 41 to 111 s an arm, so they are slow, beside their collinear twins in
files that already carry `jax.clear_caches()` in an autouse fixture and an `lru_cache`
(`test_streamed_third.py:54-61`). The pass tests and the door tests are fast, with no SCF.
Two remarks. The energy pass test is over five seconds as measured (finding 8). And the
slow `test_streamed_third.py` grows from two cells to about eight. Its largest new arm is the
relativistic ultrasoft pair at 2623 MiB whole-k with the kernel cache on, under the 8 GB cap
of `tools/run_regression.sh`, so the cap is not at risk if the cache is cleared between
tests as now. The bismuthene test of finding 5 is not under that cap on this workstation, and
the plan rightly leaves it to Triton.

## The traps, read against the plan

- *A confirming number counts only if the alternative would have read differently*:
  finding 2.
- *A check whose null result cannot be told from a pass*: the plan handles the route
  assertion well. Finding 3 is the same trap one level down, a fast test that cannot see the
  call site it is meant to guard.
- *The forecast sentence under a verified table*: finding 5.
- *A sum of N terms matching one measured total*: finding 7, where one missing term moved the
  split between the stores and the working set.
- *Index order in a transposed pair*: covered by the wrong rules on the relativistic pair.
- *Inherit a refusal only after checking which machine it belongs to*: the new fully
  relativistic PAW line of `_walk_lacks` refuses the walk because no identity exists, not
  because of the Raman door's reason (`fcoef` in the one-centre terms). Its message should say
  so.
