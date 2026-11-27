# magwedge. The symmetry-reduced k-set of a magnetic run, in the Kubo-type sums

**Status: done for the optical conductivity (with its Hall part), the quantum metric, the shift
current, SHG and the tunnelling spectrum of a spinor with a moment, and for the tunnelling
spectrum of a collinear `nspin = 2` wedge and (since the fix round) of a norm-conserving spinor
wedge without a moment. The vertical transmission map still refuses a magnetic wedge, and
`chi_0` never reaches one. For the four other consumers a collinear wedge, which they already
accepted, is covered only by a weak cell. Verified independently, and the tests that could not
fail fixed: see "Verification" at the end.**

## What a magnetic group changes

On a crystal with time reversal the wedge is cut by the point group and by `k -> -k`, and
`system/wedge.py:wedge_group` carries the second copy as anti-unitary operations with the
**same** rotations. On a ferromagnet with spin-orbit coupling pure time reversal is not an
operation. QE keeps instead the spatial operations that reverse the moment, each followed
by time reversal (`t_rev = 1`), and these send `k` to `-R k` with an `R` that the unitary
half does not have. Each consumer's per-k term goes over under such an operation as it
goes over under time reversal, followed by `R`. So the question per consumer is whether the
image it hands `WedgeGroup.average` (or what it does instead) is right for an anti-unitary
operation whose rotation is its own, and two of them were not:

- the **optical conductivity** hands the transpose, `sigma(-R k) = R sigma(k)^T R^T`, which
  is right whatever `R` is;
- **second-harmonic generation** took the real part of its coefficients per k-point, which
  is the average of `k` and `-k` and so is right only when pure time reversal is an
  operation (the `-k` partner of a wedge point is in its orbit). On a magnetic group the
  partner is `-R k`, with conjugated and rotated coefficients;
- the **tunnelling spectrum** and the **vertical transmission map** took the tip images of
  the unitary half only, the time-reversed copy being the same points again. On a magnetic
  group the anti-unitary operations are spatial operations of their own, so that is half of
  the orbit.

`wedge_group` now refuses a magnetic group unless the caller passes `magnetic=True`, which
a consumer passes only after its number below.

## The optical conductivity, with its Hall part

Each number is the same identity: one SCF with symmetry on (`conv_thr = 1e-10`), then
`run_conductivity` on the run's own magnetic wedge (completed by its group) and on the whole
unshifted grid passed as `kpoints=`, at the same density and the same `fermi_energy`, both
arms re-solving their bands at the default `conv_thr = 1e-10`. `window = 0.6` Ry, `nw = 61`,
`broadening = 0.02` Ry, the Drude term on. One run each on this workstation (2026-11-26,
branch `nc/magwedge`), harness `notes/incompat/magwedge-harness/cond.py`, logs beside it.
"Hall" is the antisymmetric part relative to its own largest element, which is 3 to 6 per
cent of the largest element of `sigma`, so a figure relative to `max|sigma|` would hide it.

| cell | group (anti-unitary) | wedge of | `nbnd` (cut gap, Ry) | `sigma`, every component | Hall part | `sigma_xy(0)` wedge / whole, S/cm |
|---|---|---|---|---|---|---|
| fcc Ni, `Ni.rel-pbe-nc-dojo`, 60 Ry, moment along z | 16 (8) | 13 of 64 | 36 (5.4e-3) | **6.0e-9** | **4.0e-8** | -742.2247 / -742.2246 |
| the same, moment along [110] | 8 (4) | 18 of 64 | 36 (4.5e-3) | **6.0e-9** | **4.8e-8** | `sigma_yz = sigma_zx` = -519.1815 / -519.1815 |
| tetragonal Co, `Co.rel-pbe-nd-rrkjus` (ultrasoft), 20 Ry, moment along z, 3x3x2 | 16 (8) | 6 of 18 | 20 (7.3e-3) | **5.4e-9** | **4.1e-8** | 359.8707 / 359.8707 |

The nickel cell is `tests/data/qe/ni-soc-nosym.in` with `nosym` taken out (and `angle1 = 90,
angle2 = 45` for [110]); the cobalt cell is `co-tetragonal-relaxed-mae-z.in` with `nosym`
taken out. The moment is 0.617 mu_B along z on nickel, and 1.78 mu_B on cobalt. The Drude
plasma tensor agrees on its diagonal to 4.6e-8 ([110]) and 3.1e-9 (Co); its off-diagonal
elements are `sqrt|.|` of round-off (`_drude`), so only the diagonal is compared. The run along
z compared the whole plasma tensor and printed 2.3e-4, which is that `sqrt` of round-off; its
Drude term is inside the 6.0e-9 of `sigma`, since `sigma` is linear in the squared tensor. The
**curvature route** (`method = "curvature"`, the intrinsic `w -> 0` Hall conductivity,
`1/e_mn^2`) agrees to 9.6e-7 (Ni z, -80.24 S/cm), 7.4e-7 (Ni [110], 594.98 S/cm) and 2.4e-7
(Co, 266.54 S/cm); it is looser because the double energy denominator weighs the solver's
error more. On nickel along z the components the group forbids (`sigma_xz`, `sigma_yz`) are
4.9e-10 and 3.5e-10 on the whole grid against `max|sigma_xy|` of 2.1e-2, so that is the
floor, and the Hall part is far above it. The whole-grid arm of the [110] cell had one
k-point where band 37 (the extra band that only measures the cut gap) did not settle in
100 Davidson steps; the band sum uses 36.

**The controls**, from the raw wedge sum of the interband tensor, completed three wrong ways
(the harness records what `WedgeGroup.average` was handed and redoes the average on the host;
redoing it with the right group reproduces the code to 0 exactly):

| cell | uncompleted | anti-unitary taken as unitary | anti-unitary dropped |
|---|---|---|---|
| Ni, z | 0.57 (Hall 1.2) | symmetric 6.0e-9, **Hall 1.000** | 6.0e-9 (Hall 4.0e-8) |
| Ni, [110] | 0.50 (Hall 1.2) | symmetric 5.3e-9, **Hall 1.000** | **symmetric 0.25**, Hall 4.8e-8 |
| Co, z | 0.62 (Hall 5.0e-8) | symmetric 7.1e-9, **Hall 1.000** | 7.2e-9 (Hall 4.1e-8) |

Taking the anti-unitary operations as unitary (a rotation with no transpose) removes the whole
Hall part, exactly: each of them is a twofold axis or a mirror that reverses the axial vector
of the Hall part, so without the transpose it averages it to zero. It leaves the symmetric
part right. This is the control that shows the image matters, and it fails by 100 per cent of
the quantity it is about. **Dropping** the anti-unitary operations is a null control along z
(and along [111], checked on a random tensor in `group_check.py`): the unitary half of
`4/mm'm'` already forces the tensor into the form the whole group allows, so the average over
it is the same. Along [110] the unitary half is smaller than that and the control fails by a
quarter of the symmetric part. The uncompleted wedge sum is off by about half of `sigma`; its
Hall part is right on cobalt because there the only Hall component the group allows, `xy`,
is invariant under every operation, so the wedge sums it exactly, while on nickel the wedge
points carry `xz` and `yz` Hall parts that only the average cancels.

## A magnetic insulator: AlAs in a field

The quantum metric, the shift current and SHG need an insulator. The cheapest magnetic
insulator here is `tests/data/qe/alas-magnetoelectric.in` (zincblende AlAs, fully
relativistic ultrasoft, 25 Ry, `B_field(3) = 0.05` Ry) with `nosym`/`noinv` taken out and an
unshifted 4x4x4 grid: the field along z leaves `-4 2'm'`, 8 operations of which 4 carry time
reversal (the twofold axes along x and y and the diagonal mirrors), and a wedge of 16 of 64
points. The SCF converged in 8 iterations at `conv_thr = 1e-10`; the induced moment is only
3.5e-4 mu_B, but the Zeeman term acts on every state, so time reversal is broken in the bands
and not only in the moment. Every arm passes the field the SCF ended with
(`field=scf.magnetic_field`, `field_scale=scf.field_scale`, which the fixed-density run asks
for). `nbnd = 16`, a cut gap of 2.8e-4 Ry on both arms. Harness
`notes/incompat/magwedge-harness/ins.py alas-b`, log `alas-b.log`, one run.

| quantity | wedge against whole grid | what the magnetic group adds, and its agreement | control |
|---|---|---|---|
| conductivity (`window = 0.8`, `nw = 61`, `broadening = 0.02`) | **2.2e-9** | Hall part 2.3e-3 of `sigma`, agrees to **9.3e-7** of its own scale; `sigma_xy(0)` -5.541462 / -5.541460 S/cm | anti-unitary as unitary: Hall **1.000** off, symmetric 1.2e-9; uncompleted 0.78 |
| quantum metric, `localization_tensor` | **4.5e-10** | `xx - zz` (zero in cubic AlAs) 3.339627e-4 / 3.339611e-4 | uncompleted 0.46; dropped 4.5e-10 (null, see below) |
| SHG `chi^abc` (`window = 0.6`, `nw = 61`, `broadening = 0.02`) | **3.5e-8** | the components `Td` forbids, 29.8 of 405 pm/V, agree to **4.8e-7** of their own scale | the old real part per k-point: 7.4e-2 overall, **1.000** on the `Td`-forbidden components; uncompleted 1.3 |

**The quantum metric cannot tell an anti-unitary image from none**, and this is a statement
about the tensor rather than a gap in the check: `g_ab` is real and symmetric, so the
transpose is the identity on it and "anti-unitary as unitary" is the same average; and the
unitary half `-4` already forces a symmetric rank-2 tensor into `diag(a, a, b)`, so dropping
the anti-unitary half changes nothing either. What the number shows is that the magnetic
group tiles the grid and the average over it completes the wedge (the uncompleted sum is 0.46
off), including the anisotropy `a - b` that only the field allows.

**SHG needed a change, and the control is the old code.** `response/shg.py` took the real
part of the coefficients per k-point on any wedge with anti-unitary operations, which is the
average of `k` and `-k` and is right only when pure time reversal is an operation. On a
magnetic group the anti-unitary partner of `k` is `-R k`, where the coefficients are the
rotated conjugates. So on a magnetic group (`shg._magnetic`: an anti-unitary operation whose
rotation the unitary half does not have) `_chi_at_k` now returns the term contracted with the
real parts and the term contracted with the imaginary parts, `A` and `B` with `chi = A + i B`,
and `_completed` averages `A + i B` over the unitary operations and `A - i B` over the
anti-unitary ones. On a non-magnetic group this reduces to the old average (the `B` halves
cancel pairwise), and that path is unchanged. The old path, applied to the same raw sums,
misses the magnetic components completely (1.000), which is the size of what was wrong: it
averages exactly the part the field creates to zero.

## The shift current, on a norm-conserving magnetic insulator: selenium in a field

The shift current refuses an ultrasoft or PAW dataset, so AlAs cannot carry it. Trigonal
selenium can: `tests/data/qe/se-trigonal-soc.in` (`Se.rel-pbe-nc-sg15`, fully relativistic
norm-conserving, 20 Ry, three atoms, chiral) with `nosym`/`noinv` taken out,
`starting_magnetization(1) = 0.01, angle1(1) = 0` and `B_field(3) = 0.02` Ry, on an unshifted
3x3x3 grid. The field along the threefold axis leaves `32'`, 6 operations of which 3 carry
time reversal (the twofold axes across `c`), and a wedge of 12 of 27 points. SCF in 9
iterations at `conv_thr = 1e-10`, moment 4.5e-3 mu_B. `nbnd = 30` (cut gap 9.2e-5 Ry on both
arms), `broadening = 0.02` Ry, the field the SCF ended with passed. The harness lets the
shift current past the guard for this run only (`ins.py se-b shift-optin shift shg`), which
is the measurement the guard was then opened on. One run, log `se-b.log`.

| quantity | wedge against whole grid | controls |
|---|---|---|
| shift current `sigma^abc` (`window = 0.9`, `nw = 61`) | **6.5e-8** | the anti-unitary image taken as odd, as an injection current's would be: **1.000**; anti-unitary dropped: 2.6e-2; uncompleted: 3.6 |
| SHG `chi^abc` (`window = 0.6`, `nw = 61`), the second arm of the SHG change | **7.4e-8** | the old real part per k-point: **7.5e-2**; uncompleted: 1.5 |

**Why the shift current needs no change.** The integrand `Im[r^b_mn r^{c;a}_nm + (b <-> c)]`
is even under time reversal point by point, because `r(-k) = conj(r(k))` and `r^{c;a}(-k) =
-conj(r^{c;a}(k))`. Under `theta R` the same two relations hold with `R` applied to every
cartesian label, so the integrand at `-R k` is the rotation of the one at `k`, and the plain
rotation average that `photocurrent.wedge` already did is right on a magnetic group too. The
control that would read differently is the image of a time-odd tensor (an injection current,
or the Hall part of `sigma`), and it misses by the whole tensor. That control is close to a
strawman, so the more useful fact is the size of the time-reversal breaking on this cell: SHG,
whose old real part per k-point drops exactly the time-odd part, is 7.5e-2 off without it, so a
time-odd part of the shift current mishandled by the plain rotation would have shown at that
scale, six orders above the 6.5e-8 measured. Dropping the anti-unitary half also fails here
(2.6e-2), since `3` alone allows more components than `32'`.

The SHG number is the second arm of the change described for AlAs, on a norm-conserving
dataset and a group with a threefold axis: the old real part per k-point is 7.5 per cent off
here, where the magnetic part is the field's small correction to a large tensor.

## The tunnelling spectrum, with its spin channels

`run_sts` on the nickel cell of the conductivity (moment along z, 13 of 64 points, `nspin_mag =
4`), a 6x6 plane at crystal height 0.35 along the third lattice vector, three energies at
`E_F - 0.04`, `E_F`, `E_F + 0.04` Ry, the width the run's own `degauss`, `nbnd = 24`. The wedge
arm passes `kpoints=system.kpoints`, the whole arm `grid=(4, 4, 4)`, both re-solving their bands
at `conv_thr = 1e-12`. Harness `notes/incompat/magwedge-harness/sts.py ni-z`, log
`sts-ni-z.log`, one run. Each channel against the whole grid, relative to its own largest value:

| channel | largest value | wedge against whole grid |
|---|---|---|
| charge `n` (and `values`) | 0.491 | **2.5e-9** |
| `m_x` | 1.8e-3 | **9.8e-7** |
| `m_y` | 1.8e-3 | **8.8e-7** |
| `m_z` | 0.203 | **5.6e-9** |

The transverse channels are about 1e-2 of `m_z` at these tip points (spin-orbit coupling tilts
the local spin away from the moment), and their error in absolute terms, 1.7e-9, is the same as
the charge's, so they are at the floor too.

**Two changes, each with its control.** The tip images were those of the unitary half of the
group (`keep = ~antiunitary`); on a magnetic group that drops eight of the sixteen spatial
operations, and the charge alone is then **6.5e-2** off. `_tip_orbit` now takes each spatial
operation once (`_spatial_operations`), which is the unitary half again on a non-magnetic group.
And the magnetization read at the image `g(r)` is `d_g R_g m(r)` of the image state, so it is
turned back by `d_g R_g^T` with `d_g = det(R_g) (-1)^t_rev` (`_turned_back`). Not turning it back
leaves `m_x` and `m_y` off by 2.8 and 5.2; turning by `R` instead of `R^T` by 2.4 and 1.6;
leaving out the time-reversal sign by 2.2, 2.1, and `m_z` by **1.09**. `m_z` itself does not
see `R` against `R^T` here, since every operation of `4/mm'm'` keeps the z axis, so the `R^T`
choice is fixed by the transverse channels.

## Collinear `nspin = 2`

`wedge_group` does not see a collinear magnet as magnetic: its group carries no `t_rev`, and
QE keeps pure time reversal for it (`setup.f90`'s `magnetic_sym` is `noncolin .AND. domag`),
which is right because each channel's Hamiltonian is real without spin-orbit coupling. So the
conductivity, the quantum metric, the shift current and SHG already accepted a collinear wedge
before this branch, with no number behind it (`chi_0` and STS refused it themselves). Two cells
were tried.

**bcc iron** (`fe-bcc-sfac.in` on an unshifted 4x4x4 grid, ultrasoft LDA, smeared) cannot carry
the identity: on this grid every band count from 8 to 28 cuts a degenerate multiplet somewhere
(the largest cut gap is 3.2e-12 Ry, at 9 bands, `gapscan.py`), and with `nbnd = 16` the conductivity is
4.4e-5 off and the whole grid's own antisymmetric part, zero by time reversal, is 0.74 S/cm of
cut residue. Log `fe-col.log`. This is the cut, not the completion (I42's trap), and no `nbnd`
avoids it on a cubic metal without spin-orbit coupling.

**The three-hydrogen chain** (`h3-chain-lsda-fixed.in` without `nosym`/`noinv`, `nspin = 2`,
fixed occupations with `tot_magnetization = 1`, so two Fermi levels; `C4v` with time reversal,
16 operations, 5 of 8 points) with `nbnd = 19`, whose cut gap is 8.1e-2 Ry on both channels
(the next best count up to 28 is 22 bands at 2.5e-2 Ry, and most are at round-off). Against the whole 1x1x8
grid: the conductivity **4.3e-10**, the localization tensor **2.5e-10**, SHG **1.1e-7**, the
shift current **6.0e-9**. Log `h3-col.log` (`h3-col-nbnd8.log` is the first try at `nbnd = 8`,
a cut multiplet, where the whole grid's own metric broke `C4v` by 1.7e-3). **This cell is a weak
check of the group average**: every operation of `C4v` keeps each `(0, 0, k_z)` point, so the
wedge is cut by time reversal alone, and the uncompleted wedge sum is already right for the
conductivity (5.6e-10) and the shift current (6.7e-9); only SHG's uncompleted sum misses (1.0),
because there time reversal is not a rotation. What it does check is the two channels with two
Fermi levels through every consumer's wedge path. A collinear magnet whose wedge is cut by
rotations and whose band set can be cut in a gap is still to be found.

**STS, which did refuse a collinear wedge, is lifted on a stronger cell.** The spectrum has no
band-cut problem (it sums the states in an energy window), but it refuses an augmentation
sphere at the tip, which every plane of bulk iron crosses (1.9 bohr from an atom against a
2.74 bohr sphere), and a constrained `tot_magnetization`. So the chain again, on a 2x2x8 grid
(15 of 32 points, cut by the rotations of `C4v` as well as time reversal), smeared
(`gaussian`, `degauss = 0.01`) and polarized by a collinear `B_field(3) = 0.03` Ry, which
leaves 0.25 mu_B (without the field the smeared chain loses its moment, -2.8e-4 mu_B, log
`sts-h3-col-nofield.log`). A 6x6 plane normal to x at crystal 0.5, in the vacuum beside the
chain, three energies at `E_F - 0.04`, `E_F`, `E_F + 0.04` Ry, `nbnd = 12`, both arms at
`conv_thr = 1e-12`: the up channel **3.5e-9** and the down channel **2.8e-9** of their own
largest values (1.9e-3 and 2.5e-3, different because the field polarizes the chain). The tip
alone, with no average over its images, is 0.97 and 0.63 off. Harness `sts_col.py`, log
`sts-h3-col.log`. `_refuse_a_reduced_k_set` now takes a collinear wedge. A non-magnetic spinor
wedge it refused on this branch; the fix round lifted that for norm-conserving datasets
("Verification").

## What still refuses a magnetic wedge, and why

- **The vertical transmission map** (`workflows/transport.py:_vertical_wedge`): it completes over
  the tip images of the unitary half only (`_completed_on_a_wedge`, `keep = ~antiunitary`), which
  on a magnetic group is half of the spatial operations, and a spin-selective lead turns as an
  axial vector. The STS fix (each spatial operation once, the spin channels turned back) is the
  pattern, but it needs a magnetic slab measured against its whole grid, and none was. Refused by
  `wedge_group`; `tests/unit/test_wedge_refusals.py::test_a_magnetic_wedge_is_refused_by_every_consumer_not_measured_on_one[transport]`
  fires it on the cobalt slab with `nosym` taken out.
- **`chi_0`** never reaches the wedge: `require_a_sum_over_states_regime` refuses a spinor with a
  moment (the charge couples to the magnetization through the kernel) and a collinear wedge, as
  before. Its `wedge_group` call does not pass `magnetic=True`. Fired by the `[chi_0]` case.
- **Any other caller** that does not pass `magnetic=True` (`[unlifted caller]`). The anisotropy's
  `scalar=True` call is unchanged.
- **STS** still refuses a non-magnetic spinor wedge on an ultrasoft or PAW dataset, and on any
  dataset when the caller does not pass `pseudos` to `_refuse_a_reduced_k_set` (it cannot tell
  then). The norm-conserving case was lifted in the fix round on the verifier's Nb and Se numbers
  ("Verification"); `test_a_spinor_wedge_without_a_moment_is_completed_for_the_spectrum_on_norm_conserving_datasets_only`
  fires the remaining guard on `pt-soc.in` (ultrasoft) with and without the datasets, and checks
  that the Se wedge passes. The Pt arm of `sts_spinor.py` was not run, so the ultrasoft case has
  no number.

## Admitted and not measured

- **A PAW dataset on a magnetic wedge.** The completion is a statement about how the per-k term
  transforms, and the norm-conserving (nickel, selenium) and ultrasoft (cobalt, AlAs) arms agree;
  PAW adds only k-independent one-centre terms to the same velocity, so it is admitted, as I40
  admitted it for the non-magnetic wedge, but no PAW magnet was run on this branch. The verifier
  ran one for the conductivity (tetragonal Ni at 40/320 Ry, "Verification"), and the file's own
  75/480 Ry ran on Triton (job 21885313, wedge against whole 1.1e-8 and 2.1e-8, "Verification").
- **A group whose time reversal comes with a translation** (an antiferromagnet whose two
  sublattices a half translation exchanges). Its anti-unitary operations carry the rotations of
  the unitary half, so SHG takes the old real-part branch (`shg._magnetic` is False), which is
  right because the partner of `k` is then `-k` and the translation drops out of every closed
  product, and the tip orbit keeps both copies, which are different points.
  `test_time_reversal_with_a_translation_takes_the_plain_branches` pins both choices on a group
  built by hand. No committed cell has such a group: `fe2-afm-soc.in` without `nosym` has 8
  operations with 4 anti-unitary rotations and no translation, because its two iron atoms are two
  species (`afm_group.py`). And no input reaches one today: the verifier found that
  `find_symmetries` never returns a pure `T{E|t}` ("Verification"), so the test pins an
  unreachable case, as its docstring now says.

## Tests

Fast, run on this workstation under the 4 GB cap: `tests/unit/test_wedge_refusals.py` (the
lifted consumers accept the nickel wedge with its 16 operations, 8 anti-unitary; the shift
current then refuses nickel for being a metal; the three refusals above fire),
`tests/unit/test_conductivity_machinery.py` (re-aimed: `ni-noncol-111-nosource` now passes and
its group is checked to be genuinely magnetic), `test_photocurrent_machinery.py` (a stand-in for
`shg.wedge` takes the new keyword), `test_shg_machinery.py`, `test_quantum_metric.py`,
`test_stm_machinery.py`, `test_transport_machinery.py`: 181 passed. Then, with
`test_the_magnetic_completions_are_their_explicit_sums_and_leave_a_plain_group_alone` added (on
silicon's group the tip orbit is still the unitary half and SHG still takes the real part; on
nickel's, `shg._completed` and `stm._turned_back` equal their explicit sums on random arrays),
the other fast files that reach the changed code (`test_walked_sum_over_states`,
`test_second_order_warnings`, `test_degeneracy_tolerance`, `test_hubbard_velocity`,
`test_optics_paw_meta`, `test_one_calculation_per_workflow`, `test_tddft_machinery`,
`test_ultracell_guards`, `test_stm_constant_current`, `test_tip_orbitals`): 165 passed; and after
the collinear STS lift, `test_wedge_refusals.py` and `test_stm_machinery.py`: 54 passed. At the
head of the branch, every one of those files plus `test_sibling_refusals.py` and
`test_magnon_regimes.py`, in four groups (all nineteen in one process hit the 4 GB cap): 183,
59, 97 and 55 passed. The regression files of these consumers hold slow tests only.

Slow, written and **not run** (each is minutes): in `tests/regression/test_wedge_completion.py`,
`test_a_magnets_conductivity_on_a_wedge_is_the_whole_grid_with_its_hall_part_s` (nickel),
`test_a_magnetic_insulators_tensors_on_a_wedge_are_the_whole_grid_s` (AlAs in a field:
conductivity, metric, SHG), `test_a_magnetic_insulators_shift_current_on_a_wedge_is_the_whole_grid_s`
(selenium in a field: shift current, SHG), `test_a_magnets_tunnelling_spectrum_on_a_wedge_is_the_whole_grid_s`
(nickel STS), `test_a_collinear_magnets_tunnelling_spectrum_on_a_wedge_is_the_whole_grid_s` (the polarized
chain). Bounds 1e-6 on each tensor (1e-5 and 1e-4 on the Hall parts, 1e-8 on the metric,
1e-4 on the transverse spin channels), against measured figures two orders below.

The fix round added, fast: `tests/unit/test_magnetic_wedge_wiring.py` (four tests, the
conductivity, SHG, the shift current and STS through their entry points; SHG is 11.7 s with a
cold compilation cache and 3.6 to 8.4 s with a warm one, the others 1 to 4 s, the Se fixture's
build about 3 s of that), and in `test_wedge_refusals.py` the SHG explicit sum on AlAs `-4 2'm'` and
`test_a_spinor_wedge_without_a_moment_is_completed_for_the_spectrum_on_norm_conserving_datasets_only`
(the remaining STS guard fired on `pt-soc.in` with and without the datasets, Se passing). Run
under the 4 GB cap: the seven files of the mutation table, 118 passed unmutated
(`mutations.log`, "none"); the other fast files that reach `stm.py`, `test_stm_constant_current.py`
and `test_gamma_basis.py`, 43 passed, with `tests/regression/test_wedge_completion.py` imported
and its 8 slow tests deselected (`mutations-extra.log`, "none"). Slow,
written and **not run**: `test_a_spinor_tunnelling_spectrum_without_a_moment_on_a_wedge_is_the_whole_grid_s`
(bcc Nb, `sts_spinor.py`'s cell, bound 1e-6 against the measured 1.1e-9, and the tip-alone
control above 0.1 against the measured 0.93).

## Guide

`docs/guide/optics.md` (the conductivity on a magnetic wedge), `docs/guide/topology.md` (the
quantum metric), `docs/guide/nonlinear.md` (the shift current and SHG), `docs/guide/stm.md`
(STS with a moment, and since the fix round a norm-conserving spinor without one; the transport
sentence is unchanged, since it still refuses).

## Verification

The independent check of this record is `notes/incompat/magwedge-ver/` (branch `nc/magwedge-ver`,
head 091af8c8): its harnesses, its logs and its mutation driver. It confirmed every number above.
What it found wrong was in the tests, and the fix round (branch `nc/magwedge-fix`) closed it; its
mutation driver and log are in `notes/incompat/magwedge-fix/`.

### The verifier's own cells

The identity of this record on cells it did not use: one SCF with symmetry on at `conv_thr =
1e-10`, then the quantity on the run's magnetic wedge and on the whole unshifted grid passed as
`kpoints=`, at the same density (the conductivity at the default fixed-density threshold, STS at
`conv_thr = 1e-12`). Each figure is the largest difference relative to the largest element; the
Hall part is relative to its own largest element. One run each on this workstation, 2026-11-26.

| cell | group (anti-unitary) | wedge of | quantity | wedge against whole | the control, and how far off it is |
|---|---|---|---|---|---|
| hcp Ni, `Ni.rel-pbe-nc-dojo`, 40 Ry, moment along `a`, 3x3x2 (`hcp.py hcpni-x`, `hcpni-x-cond.log`) | 8 (4), 4 with the translation (1/3, 2/3, 1/2) | 8 of 18 | conductivity, `nbnd = 48` (cut gap 2.1e-2 Ry) | `sigma` 4.7e-9, Hall 6.6e-7; Hall conductivity `yz` 39.7991 S/cm on both | anti-unitary as unitary: Hall **1.000** |
| the same at 3x3x3 (`hcpni-x-333-cond.log`, `-sts.log`) | 8 (4) | 8 of 27 | conductivity, `nbnd = 42` (cut gap 0.14 Ry) | `sigma` 6.9e-9, Hall 6.8e-7; `yz` -138.5294 S/cm on both | as unitary: Hall **1.000**; anti-unitary dropped: **0.28** (not a null here) |
| the same | | | STS, `n`, `m_x`, `m_y`, `m_z` | 1.8e-9, 3.1e-9, 8.4e-7, 2.6e-7 | unitary half only: charge **0.13**; not turned back: `m_y` 3.2, `m_z` 4.4; no time-reversal sign: `m_x` 0.97 |
| hcp Ni, moment along `c`, 3x3x2 (`hcpni-z-sts.log`) | 24 (12) | 6 of 18 | STS, `n`, `m_x`, `m_y`, `m_z` | 2.4e-9, 1.4e-6, 1.0e-6, 1.0e-8 | not turned back: `m_x`, `m_y` **1.000**; turned by `R` instead of `R^T`: 0.55, 0.47 |
| PAW tetragonal Ni (`ni-tetragonal-relaxed-mae-paw.in`, `Ni.rel-pbe-spn-kjpaw_psl`), 40/320 Ry, moment along [110], 3x3x2 (`paw.py`, `paw-smoke.log`) | 8 (4) | 8 of 18 | conductivity, `nbnd = 40` (cut gap 3.6e-2 Ry) | `sigma` 2.7e-9, Hall 2.1e-8; curvature route 1.6e-7; `xz` -151.6533 S/cm on both | as unitary: Hall **1.000** |
| AlAs, the field (0.05 Ry) and the starting moment along [111], 4x4x4 (`ins111.py`, `alas-111.log`) | 6 (3), `3m'` | 16 of 64 | conductivity, metric, SHG; `nbnd = 16` (cut gap 2.2e-3 Ry) | 4.5e-9 (Hall 3.2e-6), 8.0e-10, 5.7e-8 (the `Td`-forbidden components 1.1e-6) | conductivity as unitary: Hall **1.000**; SHG old real part per k-point 3.6e-2 (`Td`-forbidden **0.71**), `A + i B` over every operation 0.58 |
| bcc Nb, `Nb.rel-pbe-nc-sg15`, 30 Ry, no moment, smeared, 4x4x4 (`sts_spinor.py nb`, `sts-nb.log`) | 96 (48) | 8 of 64 | STS, charge (`nbnd = 22`) | **1.1e-9** | the tip alone **0.93**; the first half of the images 1.3e-9 (a null on this cell) |
| trigonal Se, `Se.rel-pbe-nc-sg15`, 20 Ry, no moment, 3x3x3 (`sts_spinor.py se`, `sts-se.log`) | 12 (6) | 7 of 27 | STS, charge (`nbnd = 30`) | **3.2e-8** | the tip alone **0.74**; the first half of the images 0.49 |

**PAW at the file's own 75/480 Ry**, Triton job 21885313 (batch-csl, 8 CPUs, 10 min 11 s, peak
3.7 GB; `paw.sbatch` at 091af8c8, log `paw-75-480.log`): tetragonal Ni, unshifted 4x4x3, where
`kz = 1/3` makes the dropped control non-null along [110].

| moment | group (anti-unitary) | frequency route: `sigma`, Hall | curvature route | controls |
|---|---|---|---|---|
| z (13 SCF iterations, E -429.1263597 Ry, m 0.8615) | 16 (8) | 1.1e-8, Hall 1.1e-6 (Re 7.4e-7, Im 1.0e-6 at w > 0.1 Ry) | 2.4e-6 | as unitary: Hall **1.000**; uncompleted 0.61; dropped 5.3e-8 (a null along z, as expected) |
| [110] (14 iterations, E -429.1264014 Ry) | 8 (4) | 2.1e-8, Hall 4.3e-7 | 5.1e-7; Hall conductivity 496.9813 against 496.9815 S/cm | as unitary: Hall **1.000**; uncompleted 0.44; dropped **0.21** |

So PAW on a magnetic wedge is measured at the converged cutoff, and the admission above is now a
measurement for the conductivity. The other consumers rest on the same per-k transformation law and
were not run on PAW.

The 40/320 Ry label of the PAW row is the one the verifier's commit (66736963) and its
`paw.sbatch` give for `paw-smoke.log`. A second PAW run, 2x2x2 (`paw-becsum.log`, 6 of 8 points,
`nbnd = 28`), agrees as well, `sigma` 6.9e-10, Hall 1.8e-8, curvature route 1.2e-8, as unitary
Hall 1.000; its cutoffs are not in its log, and its total energy (-424.722 Ry against -428.586 Ry
at 3x3x2) suggests a lower pair than 40/320. Both runs pass the SCF's `becsum` to the velocity;
the commit that added `paw-becsum.log` (4e8cdd09) only added a print and an assert that it is
not empty. A nosym SCF against the symmetric one at the same
FFT box agrees to 2.2e-11 Ry on fcc Ni along z and 3.1e-11 Ry on hcp Ni along `c` at 35 Ry
(`scf-pair-ni-z.log`, `scf-pair3-35.log`), so the symmetric SCF the wedge arm starts from is the same state as the
nosym one.

The two STS rows on a spinor without a moment are what the fix round lifted the refusal on, for
norm-conserving datasets (`stm._refuse_a_reduced_k_set`): the wedge's charge is completed over
the tip images as an `nspin = 1` charge is. An ultrasoft or PAW spinor wedge without a moment, or
a call that does not pass the datasets, is still refused; the Pt arm of `sts_spinor.py` was
never run. The slow test
`test_a_spinor_tunnelling_spectrum_without_a_moment_on_a_wedge_is_the_whole_grid_s` (bcc Nb,
bound 1e-6, the tip-alone control above 0.1) is written and not run.

### The tests that could not fail, and the mutation table

**D1.** The SHG half of
`test_the_magnetic_completions_are_their_explicit_sums_and_leave_a_plain_group_alone` checked
`shg._completed` on nickel's `4/mm'm'`, which holds inversion: a polar rank-3 tensor averaged
over it is zero on both sides whatever the anti-unitary image (`vacuous.py`: both sides 1e-16).
It now runs on AlAs in a field (`-4 2'm'`, 8 operations, 4 anti-unitary, no inversion), built
with no SCF, where the wrong image differs by 1.64 of a largest element of 2.03; the test asserts
that margin and that the group has no inversion.

**D2.** Seven mutations survived every fast test (`mutations.log`, `mutations-wide.log` of the
verifier). `tests/unit/test_magnetic_wedge_wiring.py` closes them with no SCF and no band solve:

- the optical conductivity, SHG and the shift current run their real walk, contraction and
  completion on synthetic matrix elements. A stand-in for `VelocityOperator` hands back the store
  it is given as `<n|dH/dk_a|m>` and `<n|d2H/dk_a dk_b|m>`. The cell is trigonal Se in
  `B_field(3) = 0.02` (`32'`, no inversion); the wedge is two general k-points, whose orbits are
  free, and the whole set is their 12 images, the states carried over by each operation
  (`v(R k) = R v(k)`, `v(-k) = -conj(v(k))`, `w(-k) = conj(w(k))`). The whole set has no group,
  so it shares no line with the completion it checks. Unmutated, wedge and whole agree below
  1e-10 (the identity holds to round-off, which also checks the three transformation laws);
- `run_sts` on nickel's wedge (16 operations, 8 anti-unitary) takes a periodic field `(n, m)` of
  no symmetry in place of the sampled states, with the tip at a general point and its 16 images.
  The completed spectrum must be a field `4/mm'm'` leaves invariant, `n(g r) = n(r)` and `m(g r)
  = det(R_g) (-1)^t_rev R_g m(r)`, whatever the input is, and the value at `r` must be the
  explicit average.

Each of the verifier's twelve mutations (`magwedge-ver/mutate.py`) was then applied in turn and
the fast tests of the touched files run, `test_magnetic_wedge_wiring.py`,
`test_wedge_refusals.py`, `test_conductivity_machinery.py`, `test_shg_machinery.py`,
`test_stm_machinery.py`, `test_photocurrent_machinery.py` and `test_quantum_metric.py`, 118
tests, all passing unmutated, in one process under the lock (`magwedge-fix/mutdriver.py`,
`magwedge-fix/mutations.log`). Every mutation now fails at least one. The time is that test's
setup and call in the mutated run; the first test of the Se fixture carries its build (about
3 s), and the SHG time moves with what the compilation cache holds.

| mutation (line at cb021340) | what it changes | caught by | how far off | time |
|---|---|---|---|---|
| `cond-transpose` (`response/conductivity.py:748`) | the transpose dropped on the anti-unitary half | `test_magnetic_wedge_wiring.py::test_the_conductivity_on_a_magnetic_wedge_is_its_whole_orbit_hall_part_included` | 0.15 | 4.0 s |
| `shg-sign` (`shg.py:833`) | `A + i B` on the anti-unitary half too | `::test_shg_on_a_magnetic_wedge_is_its_whole_orbit`; `test_wedge_refusals.py::test_the_magnetic_completions_are_their_explicit_sums_and_leave_a_plain_group_alone` (D1, on AlAs) | 1.0 | 3.7 s; 0.3 s |
| `shg-B-conj` (`shg.py:541`) | `B` built from the conjugated coefficients | `::test_shg_on_a_magnetic_wedge_is_its_whole_orbit` | 2.0 | 8.4 s |
| `shg-split-off` (`shg.py:643`) | the `A`/`B` split never taken | `::test_shg_on_a_magnetic_wedge_is_its_whole_orbit` | raises in the average (shape) | 5.8 s |
| `sts-call` (`stm.py:390`) | the turn-back of `m` not called | `::test_the_spectrum_on_a_magnetic_wedge_is_a_field_the_magnetic_group_leaves_invariant` | covariance of `m` | 1.4 s |
| `sts-orbit` (`stm.py:656`) | the tip images of the unitary half only | `::test_the_spectrum_on_a_magnetic_wedge_is_a_field_the_magnetic_group_leaves_invariant` | raises in `_turned_back` (16 operations, 8 images) | 1.4 s |
| `sts-orbit` with `_turned_back` on the unitary half too (`sts-orbit,sts-turn-unitary`, `mutations-extra.log`) | the old completion, self-consistent, with no crash | `::test_the_spectrum_on_a_magnetic_wedge_is_a_field_the_magnetic_group_leaves_invariant` | covariance under the anti-unitary operations | 1.8 s |
| `shift-odd` (`photocurrent.py:721`) | the anti-unitary image taken odd | `::test_the_shift_current_on_a_magnetic_wedge_is_its_whole_orbit` | 3.4 | 1.3 s |
| `shg-magnetic-false` | `shg._magnetic` always False | `::test_shg_on_a_magnetic_wedge_is_its_whole_orbit`; the explicit-sum test | its precondition | 0.0 s; 0.2 s |
| `sts-trev`, `sts-det`, `sts-RT` | the time-reversal sign, `det(R)`, `R` for `R^T` in the turn-back | `::test_the_spectrum_on_a_magnetic_wedge_is_a_field_the_magnetic_group_leaves_invariant`; the explicit-sum test | covariance of `m` | 1.4 s; 0.6 s |
| `optin-off` (`wedge.py`) | the `magnetic=True` opt-in ignored | `test_wedge_refusals.py::test_a_magnetic_wedge_is_refused_by_every_consumer_not_measured_on_one[transport]` and `[unlifted caller]` | does not raise | 0.5 s |

The last five (`shg-magnetic-false`, `sts-trev`, `sts-det`, `sts-RT`, `optin-off`) were caught
before the fix round too, by the explicit-sum and refusal tests; they
are listed because moving the SHG check off nickel could have lost a kill, and it did not. No
mutation of the list is left that a fast test cannot catch. Not in the list and not testable: the
transpose on the Drude sum (`conductivity.py:750`), since the per-k plasma tensor is symmetric and
its transpose is itself.

### Two facts for later work

- **A pure `T{E|t}` is unreachable through `find_symmetries`** (`reach.py`, `reach.log`). On bcc
  Fe in its conventional cell with opposite moments at the corner and the centre, the
  antiferromagnet that operation belongs to, the cell is seen as a supercell and the magnetic group
  comes out with 16 operations, 8 anti-unitary, each with its own rotation and no translation, so
  `shg._magnetic` is True there. On a rutile-type altermagnet the anti-unitary operations carry
  the translation (1/2, 1/2, 1/2) and rotations of their own, which is the magnetic branch again.
  So `test_time_reversal_with_a_translation_takes_the_plain_branches` pins a case no input takes
  today; its docstring says so.
- **On a nonsymmorphic cell the symmetric run and a nosym run pick different FFT boxes.** The
  symmetric run takes a box commensurate with the fractional translation: hcp Ni at 40 Ry is
  (24, 24, 32) with symmetry and (20, 20, 32) under `nosym` (`fftgrids.log`), and the two SCF
  energies are 6.66e-5 Ry apart, the same with and without a moment (`scf-pair-hcpni-z.log`,
  `scf-pair2.log`). At 35 Ry both boxes are (18, 18, 30) and the energies agree to 3.1e-11 Ry
  (`scf-pair3-35.log`). So a check of a symmetric run against a nosym one on such a cell needs
  equal boxes. The hcp conductivity (moment along `a`, 3x3x3) against a nosym SCF at 40 Ry is
  1.9e-4 apart (`nosym-arm.log`), where the wedge against the whole grid from one density is
  6.9e-9; the different boxes are the likely reason, but equal boxes were measured for the energy
  only, not for the conductivity.
