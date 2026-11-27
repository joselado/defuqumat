# startingwfc: `pw.x`'s `atomic+random` on the first SCF

**Status: done, measured on this workstation, 2026-11-27, branch `nc/startingwfc`.** The first
SCF now starts from `pw.x`'s default, `startingwfc = 'atomic+random'`; `'atomic'` gives the old
start bit for bit. Of the criterion of `OPEN.md` Part XXXIII item 1 (the lock measured beside
I3), the energies are met (-259.4077 Ry PBE and -258.8172 Ry PZ at the default `nbnd`) and the
fast test is not: both lock tests are slow (18.3 s for the cheaper one), and whether to keep them
so is the integrator's choice.

## What was wrong

`Calculation.starting_wavefunctions` diagonalised the Hamiltonian inside the span of the atomic
orbitals and added random vectors only when `nbnd` exceeded their number. With the scalar Bi
dataset (5d, 6s, 6p, so 18 orbitals for two atoms) and the default `nbnd = nocc = 15` there was
no random vector, and the span keeps the symmetry sectors of the crystal. The Davidson
corrections are preconditioned residuals of the vectors held, in the same sectors, so a state
of a sector the span does not reach never enters the occupied manifold, and the SCF converged
to a state 45 to 47 mRy above the ground state with an accuracy of 1e-15 and no warning.

## What was changed

`wfcinit.f90:324-356`: when `n_starting_wfc == n_starting_atomic_wfc` (the atomic orbitals
number at least `nbnd`, so there is no random top-up) and `starting_wfc = 'atomic+random'`,
every coefficient `wfcatom(ig, ipol, ibnd)` is multiplied by
`1 + 0.05 rr1 exp(2 pi i rr2)`, `rr1` and `rr2` drawn by `randy()` uniform in [0, 1) for each
`(ibnd, ipol, ig)` with `ig` up to `ngk(ik)`, at each k-point in turn. The amplitude is
`0.05_DP` at line 356. When there is a top-up, nothing is randomized.

- `defuqumat/scf/driver.py`: `atomic_random_factor(count, npol, width, padded, dtype)` draws
  the factor once, `(count, npol, width)` from `PRNGKey(ATOMIC_RANDOM_SEED = 1)`, in the real
  type of the vectors, padded with ones per component to `padded`. **It has no k axis**, where
  `pw.x` draws again at each k-point from `randy`'s running sequence: the same numbers at every
  k-point is what keeps the factor of a streamed chunk, a k-point pool and a padded basis the
  whole set's, the rule `starting_vectors` already follows for the top-up. The starts themselves
  are not bit-identical, and were not before: a chunk's atomic orbitals differ from the whole
  set's by 2.0e-16 on the eight-k-point silicon, with the factor and without it alike
  (`startingwfc/chunk_bits.py`, the identity in place of the rotation, chunks of 1, 3 and 5). `width` is the sphere's
  own `npwx` (the largest `npw` over the whole set, not the chunk's). It is applied in
  `Calculation.starting_wavefunctions` when `span is None` and `missing <= 0`, before the cast to
  the band precision and before `_rotate_all`; under `'atomic'` that branch runs no arithmetic.
  `ATOMIC_RANDOM_NOISE = 0.05` is shared with `workflows/relax.py` (`CARRIED_NOISE` is now that
  constant; `_randomized` is unchanged).
- `run_scf(startingwfc=...)`, default `'atomic+random'`, refused by name before any work when
  unknown (`ValueError`) or `'random'`/`'file'` (`NotImplementedError`, `pw.x` values not
  built). It reaches `stream_start` and, under k-point pools, the residual solver's cold starts
  (`PooledScfResidual.startingwfc`). The serial residual solver starts from random vectors
  (`psi0 = None` in Davidson) and is untouched. It is **not** read from the input file's
  `&electrons`: eight committed `lelfield` inputs set `startingwfc = 'random'`.
- `Calculator`: `startingwfc` is in `SHARED_OPTIONS` and `SCF_ONLY_OPTIONS`, and `run_relax`,
  `run_vc_relax` and `relax_spiral_q` name it among `SCF_LOOP_OPTIONS`, so a calculator default
  reaches the SCFs of a relaxation (it was otherwise dropped, the case `SCF_LOOP_OPTIONS` exists
  for).
- Bands and NSCF are unchanged: they start from random vectors (`workflows/nscf.py`).

## The lock cell

Bismuthene of `tests/data/qe/bismuthene-epsilon-us-soc.in` rewritten by
`notes/incompat/I3-debug/harness.py` (`input_text`, arms `scalar` and `scalar-lda`): the scalar
ultrasoft `Bi.pbe-dn-rrkjus_psl.1.0.0.UPF`, `nspin = 1`, fixed occupations, 4x4x1 (4 k-points in
the wedge, `nsym = 24`), 12/96 Ry, `conv_thr = 1e-14`, `memory_mode = 'speed'`, the default
`nbnd` (15 bands, 18 atomic orbitals). Script `startingwfc/lock.py`, logs
`startingwfc/lock-scalar-12.log` and `startingwfc/lock-scalarlda-12.log`.

| functional | `'atomic+random'` (the default now) | `'atomic'` (the old start) | `nbnd = 22` before (the record) |
|---|---|---|---|
| PBE | -259.4077281706 Ry, 19 iterations, 6.3e-16 | -259.3604365474 Ry, 16 iterations, 3.2e-15 | -259.4077281706 Ry |
| PZ | -258.8171676045 Ry, 20 iterations, 6.2e-16 | -258.7721803314 Ry, 15 iterations, 7.5e-16 | -258.8171676045 Ry |

The default reaches the low state of the record to every printed digit, at 0.05, the amplitude
of `pw.x`, with no fallback, and `'atomic'` reproduces the old high state to every digit, which
is the guard seen to fire. Each run took 7 to 15 s and at most 1.4 GB here.

**At the real defaults.** Every run above passes `memory_mode = 'speed'` and `startingwfc`. A
plain `Calculator.from_text(text, conv_thr=1e-14).get_scf()` on the same PBE cell, so memory mode
(`k_batch = 1`, `projectors = rebuild`, `wfc_store = device` on this 4-point mesh), gives
-259.4077281706 Ry in 19 iterations (`startingwfc/lock_defaults.py`, its log beside it), so a
plain call takes the factor.

## The independent A/B: `pw.x` on the same cell

The vendored `pw.x` 7.5, serial, `OMP_NUM_THREADS = 1`, on the same rewritten input (the
inputs and outputs are in `startingwfc/pwx/`, the four `bi-*.in`, made from the committed file
by the same replacements as `input_text` plus `pseudo_dir`, `outdir` and
`electron_maxstep = 300`), once with `startingwfc = 'atomic'` and once with the default:

| functional | `pw.x` default ("18 randomized atomic wfcs") | `pw.x` `'atomic'` ("18 atomic wfcs") |
|---|---|---|
| PBE | -259.40772816 Ry, 21 iterations | -259.36043654 Ry, 19 iterations |
| PZ | -258.81716760 Ry, 23 iterations | -258.77218032 Ry, 27 iterations |

**`pw.x` locks into the same high state from the plain atomic start**, to the eight decimals it
prints, in both functionals, and its default reaches the same low state. So the lock is a
property of the atomic span on this cell and not of this code's Davidson, and the cure is the
one `pw.x` itself applies. Each run took 14 s.

**The spinor arm goes through the factor too.** The `soc` arm of the harness (the
fully-relativistic dataset, `noncolin`, `lspinorb`, default `nbnd = 30` under 36 spin-angle
functions, so the factor applies) at 12/96 Ry, `conv_thr = 1e-14` (`startingwfc/lock-soc-12.log`):
-259.1702537661 Ry from both starts, 18 iterations under `'atomic+random'` and 21 under
`'atomic'`, which is the record's value at `nbnd` 30 and 40 alike. This arm never locked, and the
point is that a spinor first SCF runs through the factor and lands on the same state.

**When the low state is reached.** `startingwfc/lock-scalar-12-verbose-1e-6.log` is the PBE pair
at `conv_thr = 1e-6` with the iterations printed. The two runs part from the first iteration
(-172.96 against -172.16 Ry, both at `ethr = 1e-2`), swing through -300 to -254 Ry in both for
the first nine iterations, and settle on -259.40772809 Ry (13 iterations) and -259.36043653 Ry
(10 iterations), each within 1e-7 of its own state at 1e-14. So 0.05 reaches the low state
without any fallback, as it did in the relaxation fix only from iteration 4 at 0.01; what the
energies cannot say is at which iteration the missing sector entered the occupied manifold,
since the run is far from self-consistent until iteration 10 in both arms.

**A smaller mesh locks harder, and is not cheaper.** The same cell on a 2x2x1 mesh at
`conv_thr = 1e-6` (`startingwfc/lock-scalar-12-k221-1e-6.log`): `'atomic+random'` gives
-259.5216576744 Ry (15 iterations), `'atomic'` -259.3299054269 Ry (10 iterations), **192 mRy
above**, and `nbnd = 22` (a top-up, so no factor) gives -259.5216576507 Ry from both starts, to
every digit, which is both the control that the default found the ground state and a check that
the top-up path is untouched. It was the one try at a cheaper lock cell, and it is not cheap
enough for the gate: as a test (`test_the_bismuthene_lock_on_a_small_mesh`, the default arm with
no `startingwfc` at all, the `'atomic'` arm, the default held to the `nbnd = 22` control to 1e-6
and the gap held above 0.1 Ry) it passed in **18.3 s** with a warm compilation cache
(`--durations`), so it is marked slow with the 4x4x1 test of the record
(`test_bismuthene_reaches_its_ground_state_by_default`, not run as a test; its two numbers are
the ones measured above by `lock.py`).

## What the factor costs where nothing locks

`startingwfc/measure4.py`, log `startingwfc/measure4.log`, both starts in one process. Each cell
has at least as many atomic orbitals as bands, so the factor applies (printed: `natomwfc`
against `nbnd`); a cell with a top-up would run the same start twice.

| cell | `natomwfc`, `nbnd` | iterations, `'atomic+random'` against `'atomic'` | E difference |
|---|---|---|---|
| `test-suite/pw_scf/scf.in` (Si, LDA, 12 Ry, 2 k-points), `conv_thr` 1e-6 | 8, 4 | 5, 5 | -7.6e-10 Ry |
| the same, `conv_thr` 1e-10 | 8, 4 | 7, 7 | 6.7e-13 Ry |
| `docs/figures/bands_silicon/si.in` (Si, 16 Ry, 6x6x6), 1e-10 | 8, 4 | 7, 7 | 8.0e-13 Ry |
| `o2-fixed-lsda.in` at `nbnd = 8` (triplet O2, ultrasoft, `nspin = 2`, fixed, `tot_magnetization = 2`), 1e-10 | 8, 8 | 11, 11 | 1.9e-11 Ry, `abs(m)` 2.037007 against 2.037008 |

The iteration counts do not move on these four, and the energies agree within each run's
`conv_thr`. **That holds for these four cells only.** The verifier's runs at `conv_thr = 1e-12`
(`startingwfc/verify/`) move: the eight-k-point `nosym` silicon from 8 to 10 iterations here and
from 10 to 11 in `pw.x`, and the gamma-only cell from 10 to 16 here and from 10 to 24 in `pw.x`,
`'atomic'` against the default in each, so `pw.x` pays the same kind of price for its factor. The guide's silicon snippet prints -15.83929992 Ry and 7 iterations, unchanged; the
twelve-digit line of `performance.md` is checked under "The guide" below.

**Memory.** The factor is `(natomwfc, npol npwx)`, independent of `nk`, and the product makes one
more transient copy of the atomic set (`(nk, natomwfc, npol npwx)` in the cell's precision, a
chunk's rows in a streamed start) before the Rayleigh-Ritz; the previous copy is released at the
rebinding.

## Tests

`tests/unit/test_startingwfc.py`, on the eight-k-point `nosym` silicon of `test_streaming.py`
(eight atomic orbitals):

- the constants and the option sets (`CARRIED_NOISE is ATOMIC_RANDOM_NOISE`, `startingwfc` in
  `SHARED_OPTIONS` and `SCF_ONLY_OPTIONS`);
- the refusals: an unknown value is a `ValueError` naming it, from `run_scf` before any work and
  from `starting_wavefunctions`; `'random'` and `'file'` are `NotImplementedError`, also through
  `Calculator.get_scf`;
- the factor applies exactly where `pw.x` applies it: at `nbnd` 4 and 8 the start moves by more
  than 1e-3, at `nbnd` 10 (two random vectors) and for a given span the two starts are equal
  bit for bit, so the guard is seen both to fire and not to;
- `atomic_random_factor` drawn at the own width: the padded draw is the unpadded one in its
  first columns and one beyond, and `abs(factor - 1) <= 0.05`;
- a chunked start (`k_chunks` of 3 on 8 k-points) is the whole start at `nbnd = 8`, where the
  factor applies (checked to differ from `'atomic'` by more than 1e-3): the overlap's singular
  values are 1 to 1e-10 and its diagonal is 1 to 1e-8 in modulus, so the vectors agree and not
  only their span;
- the factor adds no chunk dependence: with the rotation replaced by the identity, the chunk's
  span differs from the whole set's by less than 1e-15 under `'atomic'` (2.0e-16 measured, the
  atomic orbitals themselves) and by no more than 1.05 times that plus 2.3e-16 under
  `'atomic+random'`. A first version asserted bit identity and failed at 2.0e-16, which is how
  the pre-existing difference of the atomic orbitals was found;
- three spinor starts go through the factor, each building its atomic set its own way: the
  doubled scalar orbital of `h-atom-noncolin.in` (`nbnd = 2`), the two spheres of
  `h-chain-spiral.in` (`nbnd = 2`) and the 12 spin-angle functions of `pt-soc-nosym.in`
  (`nbnd = 12`); each start has `nbnd` finite vectors and moves by more than 1e-3. An earlier
  version used `h10-chain-noncolin.in`, 10.1 s alone, and was replaced;
- slow: the bismuthene lock on the 2x2x1 mesh (passed once here as a test, 18.3 s) and on the
  4x4x1 cell of the record (written and not run as a test).

The file builds more than three cells, so it drops the compiled code after each test (autouse
`jax.clear_caches()`).

The fast tests of the files a change of start could move, run under `py1.sh` with
`-m 'not slow' -rfEs` on this workstation: `test_startingwfc`, `test_calculator`,
`test_state_across_boundaries`, `test_starting_wavefunctions` (79 passed); `test_streaming`,
`test_wfc_store`, `test_projector_storage`, `test_fft_layout`, `regression/test_batching_scf`
(58 passed); `test_scf_restart`, `test_checkpoint`, `test_qe_density`, `test_parallel`,
`test_residual_spiral`, `test_residual_solver_refusals` (144 passed);
`regression/test_magnetic_constraints`, `regression/test_scf_solvers`, `test_magnetic_bloch`,
`test_ldos_mixing` (67 passed); the fast ultracell files, `tests/unit/test_ultracell_*.py`,
`regression/test_ultracell.py` and `regression/test_ultracell_regimes.py` (180 passed); the
signature and documentation files `test_facade_documentation`, `test_empty_band_threshold`,
`test_degeneracy_tolerance`, `test_mixing` and the fast parts of `regression/test_relax`,
`test_vc_relax` and `test_spiral_relaxation`, which import the three drivers with their new
parameter (64 passed, beside the first bitwise version of the chunk test above). The final
`test_startingwfc.py` alone: 9 passed, 2 deselected, in 18.7 s, the slowest test 4.2 s. No failure
and no skip in a committed file, so no committed fast test needed a change: every
arm-against-arm equality draws the same factor in both arms, and no fast iteration count or bound
moved. `tools/check_guide.py` passes.

## The guide

`docs/guide/ground-state.md`, "Running the SCF", has one new paragraph on the start and the
keyword, in the page's simple English. Two printed outputs moved and were rerun under both starts
(`startingwfc/guide_snippets.py` and `guide_distances.py`, logs beside them); in each the
`'atomic'` arm reproduces the page's old output to every printed digit, which is the check that the
script runs the page's cell:

- `performance.md`, `k_batch`: -15.839299916940 becomes -15.839299916939 Ry at both `k_batch`, 7
  iterations both, so the sentence that the two agree to all twelve digits still holds.
- `ground-state.md`, `becsum_conv_thr` on PAW silicon at `conv_thr = 1e-6`: 5 iterations at
  -93.2574343738 becomes -93.2574343532 Ry, `becsum` change 2.7e-3 becomes 2.9e-3, and the distance
  from the run at 1e-12 7.7e-8 becomes 9.8e-8 Ry; with the option, 11 iterations and
  -93.2574344511 Ry both, `becsum` change 5.2e-8 becomes 9.1e-8, and the distance 1.8e-13 becomes
  4.1e-12 Ry.

Not rerun, and able to move where they start from atomic orbitals with no top-up: the printed
outputs of `index.md` (silicon, 7 iterations, -15.83929992 Ry, the same `si.in`, measured
unchanged above), `elk-seed.md` (4 iterations), `qe-seed.md`, `ultracell.md`, `anisotropy.md`,
`magnetism.md`, and the notebooks' exports.

## Slow tests that may move (not run here)

A slow test moves when it starts an SCF from atomic orbitals with no top-up and then pins an
iteration count, a bound, or a number tighter than its `conv_thr` delivers. Arm-against-arm
equalities draw the same factor in both arms and should hold. The ones to look at first:

- `tests/unit/test_startingwfc.py`: the two new lock tests (2x2x1, passed once here; 4x4x1).
- `tests/regression/test_elk_seed.py:208`, `seeded.iterations == atomic.iterations == 4`, and its
  1e-12 agreement between the seeded and the atomic start (the whole file is slow).
- `tests/regression/test_scf_solvers.py:720` and `:828`, `newton.iterations <= 2`.
- `tests/regression/test_ultracell.py:1512` (`<= 15`) and `:2404` (`<= 12`), and the
  `iterations == 1` restarts of `test_ultracell.py` and `test_ultracell_regimes.py:129`, if their
  seeds come from a unit-cell SCF whose start moved.
- `tests/regression/test_magnetic_bloch_slow.py:150` (`<= 12`), `tests/unit/test_magnetic_bloch.py:568`
  (`<= 15`).
- `tests/regression/test_ldos_mixing_runs.py:41` (`<= 14`, the same count at 16 and 64 bohr) and
  `:53` (`<= 24`).
- `tests/regression/test_anisotropy.py:1449` (`< 20`).
- The relaxations, whose first SCF now takes the factor: `tests/regression/test_relax*.py`,
  `test_vc_relax*.py` and the step counts in their records.
- The slow arm-against-arm files named in the brief: `test_streaming.py`, `test_batching_scf.py`,
  `test_wfc_store.py`, `test_projector_storage.py`, `test_fft_layout.py` (slow parts), and
  `test_streamed_phonons.py`, `test_streamed_response.py`, `test_continuation.py`.

## What else takes the new default

A calculator default of `'atomic'` reaches `get_scf`, the three relaxation drivers and the two
`**kwargs` workflows (`get_spiral_scan`, `get_relaxed_anisotropy`, through
`_shared_scf_options`). In the fix round after the verifier (branch `nc/startingwfc-fix` on
`nc/startingwfc-ver`) three more were checked with a spy on `run_scf`
(`test_a_calculator_default_reaches_a_workflow_that_runs_its_own_scf`): the k-mesh ladder of the
piezoelectric tensor and the sublattice relaxation now name `startingwfc` (the calculator's ladder
method excludes `SCF_ONLY_OPTIONS` minus this one, whose spelling collides with nothing in the
response), and the magnetoelectric difference already took it, with the other SCF-only defaults,
through `Calculator._inner_scf_options`, which the verifier's reading had missed. `cli.py` is left:
it has no calculator, it builds its options from the input file and its flags, and the input
file's `startingwfc` is deliberately not read. The other modules that call `run_scf` themselves
take `'atomic+random'` whatever the calculator says: `workflows/anisotropy.py` (outside its
`**kwargs` route), `hubbard/occupations.py`, `forces/energy.py`. The pooled residual path is
threaded (`PooledScfResidual.startingwfc`) and not run here, since it needs `DEFUQUMAT_POOLS`.

`notes/incompat/I3-debug/harness.py` and `smoke/lock_check.py` were brought over unchanged from
`nc/I3-debug` so that the merge is clean; `lock_check.py` still points at that branch's worktree
and was not used (`startingwfc/lock.py` replaces it).
