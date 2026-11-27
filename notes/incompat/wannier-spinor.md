# Wannier functions of spinor states (`run_wannier` with `noncolin`, with and without `lspinorb`)

Branch `nc/wannier-spinor` from `nc-compat` (`06374661`). Every number on this workstation (Core
Ultra 5 225U), one python at a time under the 4 GB wrapper of the 2026-11-26 session; `pw.x`,
`pw2wannier90.x` (QE 7.5, serial, `OMP_NUM_THREADS=1`) and Wannier90 3.1.0 `wannier90.x` (the
binary in `../wannierpy/wannier90-3.1.0/`, the one the P162 references used) run by hand, mostly
between the python runs (the PAW Pt and Ni `pw.x` and `pw2wannier90.x` runs overlapped a python
chain of this record; none of the numbers here is a timing). Harness scripts in `notes/incompat/wannier-spinor-harness/`, logs in that
session's scratchpad (`wsp/`), the lines quoted here committed as
`notes/incompat/wannier-spinor-harness/results-2026-11-27.log`. One sample each.

## What changed

`run_wannier` refused every spinor run and every spiral with one message. The matrices already
carried spinors (`PlaneWaveStates.overlaps` contracts both components and the `(2, 2, nkb, nkb)`
`q_ij(b)` through `qq_so`, the Berry-phase machinery of P16/P47; `projection_matrices` put `g` in
one component and applied `S` with the same augmentation at `b = 0`); only the guard and the
parsing were missing. Now:

- **Admitted**: a spinor run (`npol = 2`) with projection lines. They are parsed with Wannier90's
  `spinors = .true.` (`parse_projections(..., spinors=True)`, the order of
  `param_get_projections`: site, then `(l, mr)`, then spin up before down; `(u)`/`(d)` keeps one),
  and the trial orbital is `|g> x |chi_s>`, `chi` an eigenvector of `sigma_z`:
  `wannier/matrices.py:spinor_component` is `compute_amn`'s `ipol - 1`, `(3 - spin_eig)/2` along
  `[0,0,1]` (`spin_z_pos`) and `(3 + spin_eig)/2` along `[0,0,-1]` (`spin_z_neg`).
  `WannierFunctions.spinors` is set and `write_w90` writes `spinors = .true.` (without it
  `pw2wannier90.x` stops with "Spinorbit without spinor=T").
- **Refused by name, before the band solve** (fast tests in `tests/unit/test_wannier.py`):
  - a spin spiral: its two components live on the spheres of `k + q/2` and `k - q/2`, and `M`
    between neighbouring k for that pair of spheres was never built;
  - a quantisation axis other than `+z` or `-z` (`check_spin_axes`, `pw2wannier90`'s own `eps6`
    test): the general branch of `pw2wannier90.f90` builds the down spinor as
    `(c - 1, a + ib)/sqrt(1 - c)` in `compute_amn` (norm-conserving, line 5195) and as
    `(c/sqrt(1 + c), (a + ib)/sqrt(1 - c))` in `orient_gf_spinor` (the ultrasoft path, line
    6611), which is not an eigenvector of `sigma . n`; both carry a norm `sqrt 2` where the `z`
    branches carry 1. There is no single convention to validate against;
  - `projections="auto"` and `"scdm"` on spinor states (they stopped in `pao.py` and `scdm.py`
    after the solve before);
  - the site symmetry: a nonmagnetic spinor run has an ordinary group, so `_input_obstacle` now
    names the spinor first. Without it `symmetry=None` took the symmetric route and stopped in
    `dmatrix.py` ("the band representation of spinors is not implemented"), a
    `NotImplementedError` the fallback (which catches `SiteSymmetryError` only) does not catch.
    Now `symmetry=None` warns and runs free (`symmetry_fallback` names the reason), and
    `symmetry=True` raises; `tests/unit/test_wannier_sitesym.py` already fired it. One
    departure from P166 follows: the spinor reason is given before the group is looked at, so a
    `nosym` spinor run also warns under `symmetry=None` (and raises under `symmetry=True`), where
    P166's identity group "imposes nothing and says nothing". The conservative reading of the
    brief ("`symmetry=True` refuses a spinor by name"); one line to change if the integrator wants
    the quiet `nosym` case back.
- `magnetic/peierls.py:bonds_from_wannier` refuses a spinor model by name (it refused only an
  `nspin = 2` channel; the Landau facade refuses a spinor calculator, but a spinor
  `WannierFunctions` handed to it directly would have run unmeasured).

## 1. Against `pw2wannier90.x`

**Method.** `pw.x` scf, then the nscf on the whole 4x4x4 mesh with `nosym`/`noinv` and
`kmesh.pl` order, `wannier90.x -pp` with `spinors = .true.` (its `.nnkp` then has a
`spinor_projections` block: per function the site, `l`, `mr`, `r`, the axes, `zona`, and
`spin_eig` with the quantisation axis), `pw2wannier90.x`, and `wannier90.x` on its files; on our
side `Calculator.from_file(<the same scf input>)`, `get_scf()`, `get_wannier(...)` with the same
mesh, bands and windows (`ours.py`), and `compare.py` on `w.amn`, `w.mmn` and the files. The
`.nnkp` lists the order site, `(l, mr)`, spin up then down, which is what our parser gives (the
order matters: the comparison below is per matrix element).

With spin-orbit coupling every band is half of a Kramers pair (Pt also has inversion, so at
every k; Se has none, so at the time-reversal-invariant points), so there is no phase alignment
of the bands. The comparison is P162's V1 by invariants, but **element by element and complex**:
`G(k) = A(k)^H A(k)` and `T(k, b) = A(k)^H M(k, b) A(k + b)`, both invariant under any unitary
rotation inside the band set at each k, provided that set cuts no degenerate multiplet. The band
set was chosen from the `.eig` of the nscf for that (the gap table of `gaps.sh`). Beside them the
singular values of `A(k)` and of `M(k, b)`, which are invariant too, but those of `A` are
**blind to the spin convention** (the control below): putting each trial orbital in the other
component permutes the columns of `A`, a unitary on the projection side, which leaves the
singular values unchanged; `G` is permuted, and differs unless it is symmetric under the swap.

**Trigonal Se, norm-conserving, `lspinorb`** (`tests/data/wannier/se-soc`, the record of the
cell is its README entry): `Se.rel-pbe-nc-sg15`, ecutwfc 20, scf 4x4x4 (`pw.x` -56.68380445 Ry,
ours -56.6838044501), `Se:p` with the `.nnkp` sites, 18 spinor functions on bands 7 to 24, an
isolated set (4.51 eV below, 1.18 eV above), so `num_bands = num_wann = 18`, no
disentanglement. `nntot = 8`.

| quantity | max \|ours - pw2wannier90\| | scale |
|---|---|---|
| eigenvalues | 6.2e-7 eV | |
| `G(k)` | **2.7e-8** | max \|G\| 0.766 |
| `T(k, b)` | **2.5e-8** | max \|T\| 0.735 |
| singular values of `A(k)` | 2.8e-8 | |
| singular values of `M(k, b)` | 1.5e-8 | |
| `sum sv(M)` (the \|M\| trace) | 3.8e-8 | |

The spreads at `num_iter = 400` (`conv_tol = 1e-10`, `conv_window = 3`; neither code has
converged there, the spread still falls by 1.8e-5 A^2 a step), A^2:

| | `Omega_I` | `Omega_total` |
|---|---|---|
| `wannier90.x` on `pw2wannier90.x`'s files | 35.384787480 | 36.822922779 |
| `wannier90.x` on ours (`write_w90`) | 35.384787541 | 36.822922662 |
| our engine on ours (`get_wannier`) | 35.384787850 | 36.822926001 |

The engine-to-engine 3e-7 in `Omega_I` on the same matrices is P162's (1e-7 on Si there).
At 4000 steps `wannier90.x` on its own files is at 36.778305 and still falls by 5e-6 a step:
this set converges slowly.

**The `[0,0,-1]` axis** (`se_mz`, `pw2wannier90`'s `spin_z_neg`, spin up in the lower
component): our `Se:p[0,0,-1]` lines (`variants.py`, the same solve, which is deterministic:
eigenvalues equal to the base run's bit for bit) against `se_mz.amn`: `G` 2.7e-8, `T` 2.5e-8,
the same numbers as for `[0,0,1]` because the whole comparison is a permutation of that one.
Had the axis been ignored (spin up in the upper component), our `A` would be the `[0,0,1]` one
and `G` would be off by the swapped-spin control's 1.2e-2.

**fcc Pt, ultrasoft, `lspinorb`** (`tests/data/wannier/pt-soc`): `Pt.rel-pz-n-rrkjus`, ecutwfc
30, ecutrho 250, Methfessel-Paxton 0.02, scf 6x6x6 (`pw.x` -69.49763324 Ry, ours
-69.4976332365), `Pt:s;p;d`, 18 functions on 24 bands (band 25 at least 0.187 eV above band
24 at every k; bands 26 and 27 meet somewhere, so 26 would cut a multiplet), outer window to 60 eV, frozen below
19 eV (no multiplet straddles it: bands 9-10 end at 18.627 eV, and a Kramers pair is exactly
degenerate). Here `S` acts on the two-component trial orbital and `qq_so` gives the up trial
orbital a down part, `compute_amn`'s `sgf_spinor`.

| quantity | max \|ours - pw2wannier90\| | scale |
|---|---|---|
| eigenvalues | 1.6e-6 eV | |
| `G(k)` | **2.3e-8** | max \|G\| 2.03 |
| `T(k, b)` | **2.2e-8** | max \|T\| 1.78 |
| singular values of `A(k)` | 1.2e-8 | |
| singular values of `M(k, b)` | 6.3e-8 | |
| `sum sv(M)` | 8.4e-8 | |

`Omega_I` after the disentanglement (converged in both): `wannier90.x` on its files
12.402416708, on ours 12.402416573, our engine 12.402416681 A^2. The initial state of the
minimisation (the projected functions) agrees per function to 3e-8 A^2 between `wannier90.x` on
the two sets (`pt.wout` against `ours.wout`, e.g. 1.62476031 against 1.62476029). **The final
spread at 400 steps is not a check here**: the spread stays on a plateau near 22.85 A^2 and
leaves it after about 60 steps on `pw2wannier90.x`'s matrices and 90 on ours, and the two runs
then sit at 17.411892 (symmetric spreads, 12 at 1.0754 and 6 at 0.7512) and 17.414378 A^2
(`wannier90.x` on ours; our engine 17.414445). What was measured is that two sets of matrices
2e-8 apart, with starts 3e-8 A^2 apart, end 2.5e-3 A^2 apart; that the plateau is a saddle of
the symmetric start and that round-off picks the way off it is a reading, not a measurement.
Neither run has converged (3e-7 A^2 a step).

**fcc Pt, PAW, `lspinorb`** (`tests/data/wannier/pt-paw-soc`, inputs, `.eig` and `.wout`
only): the Pt cell above with `Pt.rel-pbe-n-kjpaw_psl.0.1` (`pw.x` -753.34889273 Ry, ours
-753.3488927302), the same projections and windows (band 25 at least 0.181 eV above band 24).
Eigenvalues 6.8e-7 eV, **`G` 3.5e-9** (max \|G\| 1.48), **`T` 3.1e-9** (max \|T\| 1.22),
singular values of `M` 1.2e-8, `sum sv(M)` 3.5e-8. `Omega_I` 14.636440219 (`wannier90.x` on
its files) against 14.636440427 (our engine); here both minimisations land in the same basin,
`Omega_total` 19.316388751 against 19.316390817 at 400 steps.

**Magnetic fcc Ni, norm-conserving, `lspinorb`** (`tests/data/wannier/ni-soc`, inputs, `.eig`
and `.wout` only): `Ni.rel-pbe-nc-dojo`, ecutwfc 45, Marzari-Vanderbilt 0.02, the moment along
z (`pw.x` site moment 0.664 mu_B, total 0.62 mu_B/cell), scf 6x6x6 with the magnetic group
(`pw.x` -332.73423035 Ry, ours -332.7342303869), `Ni:s;p;d`, 18 functions on bands 9 to 34,
outer window to 80 eV, frozen below 19.4 eV. Time reversal is broken, so no band is
degenerate by symmetry. Eigenvalues **4.4e-4 eV**, `G` **1.3e-6** (max \|G\| 1.81), `T`
**1.8e-6** (max \|T\| 1.39), singular values of `M` 2.9e-5, `sum sv(M)` 1.4e-6; the swapped
spins give `G` 7.0e-3 and `T` 6.5e-3. `Omega_I` 9.382967977 (`wannier90.x` on its files)
against 9.382968261 (`wannier90.x` on ours) and 9.382968343 (our engine). **The functions are
not**: with `dis_num_iter = 0` and `num_iter = 0` (the projected start, no iteration)
`wannier90.x` on the two sets agrees per function to 9e-6 A^2 and in `Omega_I` (9.910521 there)
to 9e-7, but after the 400 disentanglement steps the six p functions of the start differ by up to
0.1 A^2 (2.0741 against 2.0867, 2.2123 against 2.1313, ...), while `Omega_I` agrees to 3e-7 and
both disentanglements report convergence (`Delta < 1e-10` over 3 iterations, 114 iterations on
ours). A subspace that moves along a direction in which `Omega_I` is nearly flat, driven by the
ground-state difference below, would read this way; it was not tested. The final spreads at 400
steps are 14.7346 (`wannier90.x` on its files), 15.1227
(`wannier90.x` on ours) and 15.4259 A^2 (our engine). Running `wannier90.x` on our matrices with
`pw2wannier90.x`'s `.eig` gives our start to 1e-7, so the windows are not the cause.

The Ni numbers are 50 to 500 times those of the nonmagnetic cells, and the reason is a
difference between the two SCF ground states, not the fixed-density route nor the matrices:

- the eigenvalue difference has zero mean (2e-6 eV), and its mean over k has opposite signs in
  the two bands of each of the 13 neighbouring pairs, the lower band lower in 11 of them, by up to
  1.2e-4 eV (`eigdiff.py`), which is what a slightly different exchange splitting gives; the two
  totals agree to 4e-10 Ry (the energy is variational, the splitting is not). Both SCFs ran at
  `conv_thr = 1e-12`; our moment is 0.6201140 mu_B/cell (`pw.x` prints 0.62);
- **our route is clean** (`statecheck.py ni`): the fixed-density solve that `run_wannier` uses,
  at the SCF's own 30 k-points with the SCF's density and magnetization, gives the SCF's
  eigenvalues to **1.1e-5 eV** (mean 5.7e-6, bands 1 to 22), 40 times below the gap to `pw.x`;
  the residual is the SCF's own last potential update at `conv_thr = 1e-12`;
- **`pw.x`'s route is clean** too, at its printed precision: its scf and nscf eigenvalues at
  Gamma agree to 1e-4 eV in all 22 converged bands.

**Open, not chased here**: why the two SCFs differ by 4e-4 eV in the exchange-split eigenvalues
of magnetic Ni with the coupling (`ni.scf`, 6x6x6 with the magnetic group in both codes; a
`nosym` pair would tell whether it is the symmetrisation). P188's `ni-rel-noncolin` (no
coupling, moment along x, 4x4x4 shifted) agreed to 5.4e-5 eV. For the Wannier check the
separation still holds: the swapped spins sit 5000 times above the agreement.

**Found 2026-11-27 (P201, `notes/incompat/xxxiii3.md`): the gap is the default `noncollinear_gga = 'grad_m'` against `pw.x`'s Kubler form.** Under `'kubler'` the SCF eigenvalues of `ni.scf` meet `pw.x`'s to 1.6e-5 eV at `conv_thr` 1e-12 (1.8e-6 at 1e-13), at the 19 k-points both wedges share, and `m_z` to 2e-7 mu_B; under `'grad_m'` 3.9e-4 eV. The Wannier matrices above were therefore compared across two functionals.

## 2. The control

Each check above is run again with a defect that a spinor implementation could plausibly have,
against the same reference:

| defect | cell | `G` | `T` | singular values of `A` |
|---|---|---|---|---|
| none | Se | 2.7e-8 | 2.5e-8 | 2.8e-8 |
| up and down columns of `A` swapped (a wrong `ipol`) | Se | **1.2e-2** | **1.2e-2** | 2.8e-8 |
| none | Pt | 2.3e-8 | 2.2e-8 | 1.2e-8 |
| up and down columns of `A` swapped | Pt | **0.200** | **0.183** | 1.2e-8 |
| `S\|g>` with the scalar `q_ij(0)` on both spin blocks, no `fcoef` sandwich (`qq_so`) | Pt | **7.03** | **6.27** | 1.58 |
| the down trial orbitals set to zero | Se | 0.766 | 0.735 | 0.854 |
| the down trial orbitals set to zero | Pt | 2.03 | 1.78 | 1.11 |

The mutations of the code (`variants.py`, monkeypatching `wannier.matrices`) are each a new
solve; their eigenvalues equal the base run's bit for bit, so the solve is deterministic and the
difference is the mutation's.

So the element-wise `G` and `T` separate the right spin convention from the wrong one by 4.5e5
(Se) and 9e6 (Pt) times the agreement, and **the singular values of `A` cannot tell them apart
at all**: a check on them alone would have passed the swapped spins.

## 3. Without the coupling: the identity

Silicon, `Si.pz-vbc`, ecutwfc 12, `celldm(1) = 10.2`, atoms at `+-(1/8, 1/8, 1/8)`, scf 4x4x4
(`si_identity.py`), the four valence bands with the four bond-centred s orbitals of the diamond
test, 4x4x4 mesh, `num_iter = 60` with no convergence test (both runs take the same steps),
fixed-density solve threshold 1e-13. Scalar run against `noncolin = .true.` (no `lspinorb`, no
magnetization) with the same projection lines, which the spinor parser doubles to 8 functions.
Both runs from the scalar density (`shared`); the spinor run from its own SCF (`own`) in
brackets (its density is the scalar one to 4e-17, the totals equal to 1e-12 Ry).

| quantity | value |
|---|---|
| `Omega_total(spinor)/2 - Omega_total(scalar)` | 2.8e-10 (3.6e-10) A^2, on 6.3856380017 |
| per function, spin up and spin down against the scalar | 5.6e-10, 6.0e-10 (5.4e-10, 6.6e-10) A^2 |
| centres | 7.2e-10 (7.5e-10) A |
| `H_uu(R) - H(R)`, `H_dd(R) - H(R)` | 3.9e-9, 3.9e-9 (3.1e-9, 3.0e-9) eV, max \|H\| 1.24 eV |
| `H_ud(R)`, `H_du(R)` | 3.8e-10 (3.9e-10) eV |
| eigenvalues, each spinor pair against the scalar band | 1.6e-13 eV |

**Ultrasoft and PAW without the coupling** (`si_identity_us.py`, `si_identity_paw.py`): the
same silicon with `Si.pz-n-rrkjus_psl.0.1` and `Si.pz-n-kjpaw_psl.0.1`, ecutwfc 30, ecutrho 240,
3x3x3 mesh, each run from its own SCF (the spinor density equals the scalar one to 2.6e-16 and
1.5e-10); ultrasoft through `run_wannier` at a solve threshold of 1e-13, PAW through
`get_wannier` (which hands over `becsum`) at the default 1e-10. Here `S` acts on the spinor
with the scalar `qq` on both spin blocks (`transform_qq_so` of a scalar dataset).

| quantity | ultrasoft | PAW |
|---|---|---|
| `Omega_total(spinor)/2 - Omega_total(scalar)` | -5.0e-9 A^2 (on 5.4489) | -4.7e-9 A^2 (on 5.4495) |
| per function against the scalar | 3.7e-9 A^2 | 3.2e-9 A^2 |
| centres | 2.2e-9 A | 2.2e-9 A |
| `H_uu - H`, `H_dd - H` | 1.6e-9, 4.7e-9 eV | 1.9e-9, 4.5e-9 eV |
| `H_ud`, `H_du` | 2.9e-9 eV | 2.7e-9 eV |

The residual is the fixed-density solve's (two independent Davidson runs on the scalar and the
spinor Hamiltonian). **This identity is blind to the u/d convention**: without the coupling
spin is a label, and the spinor functions are the scalar ones times up or down whichever
component carries which. It checks the parsing, the doubling, the two-component overlaps and the
engine on a block-diagonal problem; the convention is checked by section 1.

The fast test `test_a_spinor_run_without_the_coupling_is_the_scalar_run_twice` is this on a
3x3x3 mesh, 2x2x2 SCF, solve threshold 1e-12, `num_iter = 40`; it also checks that the default
`symmetry=None` warns with the spinor reason and runs free, and that `write_w90` writes
`spinors = .true.`.

## 4. With the coupling: spreads and interpolated bands (Se)

`check3.py`: trigonal Se as in section 1 but the exact atomic sites, 4x4x4, `num_iter = 400`,
the default `symmetry=None` (it warned with the spinor reason and ran free,
`symmetry_fallback` set). Beside it the scalar-relativistic twin, `Se.pbe-nc-sg15` without
spinors, `Se:p` on its 9 p bands (4 to 12), same mesh and steps. Interpolation with
`use_ws_distance` (the default) against the direct bands of a fixed-density solve along
G-M-K-G-A (61 points, crystal `(0,0,0)`, `(1/2,0,0)`, `(1/3,1/3,0)`, `(0,0,0)`, `(0,0,1/2)`).
For an isolated set the whole set is the frozen window.

| | SOC, 18 spinor functions | scalar twin, 9 functions |
|---|---|---|
| `Omega_I`, `Omega_total` (A^2) | 35.384788, 36.822925 | 17.678059, 18.389833 |
| spreads (A^2) | 1.8666 to 2.1851, equal in Kramers pairs to 1e-4 | 1.8651 to 2.1817 |
| on the mesh, max \|e_W - e\| | 4.0e-13 eV | 5.1e-13 eV |
| on the path, max / mean \|e_W - e\| | **0.0473 / 0.0046 eV** | **0.0468 / 0.0048 eV** |
| band width of the set | 9.269 eV | 9.258 eV |

The spinor model interpolates as well as the scalar one on the same mesh, so the off-mesh error
is the mesh's. The spin-orbit splitting of the Kramers pairs along the path (Se has no
inversion), which only the spinor model carries: largest 0.1456 eV direct against 0.1458 eV
interpolated, and the splitting of every pair along the path to 0.034 eV.

## What still refuses, and why

- **A spin spiral**: `M` between the spheres of `k + q/2` and `k - q/2` and their neighbours was
  never built (the brief's scope). Fast test `test_a_spin_spiral_is_refused`.
- **A quantisation axis other than `[0,0,1]` and `[0,0,-1]`**: see above; no consistent
  reference. Fast tests `test_a_spin_axis_other_than_z_is_refused_before_the_solve` and the
  parser test.
- **`projections="auto"` and `"scdm"` on spinor states**: the pseudo-atomic orbitals of a fully
  relativistic dataset are `j`-resolved and `pw2wannier90`'s `atom_proj` and `scdm_proj` were not
  compared for spinors. Fast test `test_automatic_projections_of_spinors_are_refused`.
- **The site symmetry** (P164 to P166): needs the double group and time reversal. The default
  falls back with a warning (`symmetry_fallback`), `symmetry=True` raises;
  `test_wannier_sitesym.py::test_what_the_site_symmetry_does_not_treat_is_refused` and the fast
  identity test fire it. Spinor site symmetry is not implemented (out of scope).
- **The Peierls route on a spinor model** (`bonds_from_wannier`), by name:
  `test_spinor_wannier_functions_have_no_peierls_route`.
- Admitted with the state source measured but no `pw2wannier90.x` comparison: a noncollinear
  magnet whose moment is **not along z**. `A` and `M` do not see the moment, only the states do,
  and the fixed-density solve that `run_wannier` uses reproduces the SCF's eigenvalues of a
  tilted magnet to **5.0e-6 eV** (`statecheck.py tilt`: fcc Ni, `Ni.pbe-nc-sg15`, ecutwfc 40,
  no coupling, moment 0.527 mu_B at theta = 60, phi = 30 degrees as started, 36 k-points, bands
  1 to 22). A tilted moment with the coupling was not run: it rotates under the coupling, so two
  SCFs would have to stop at the same angle to be compared.
- Admitted without a `pw2wannier90.x` comparison: a magnetic ultrasoft or PAW spinor run (the
  ultrasoft and PAW comparisons above are nonmagnetic, the magnetic one norm-conserving).

## Also changed

`wann_main` failed with `UnboundLocalError` at `num_iter = 0`, which Wannier90 allows (the
projected functions); `iteration = 0` before the loop. Nothing else moves.

## Tests

- Fast, `tests/unit/test_wannier.py`: the guards above, the parser order and components, the
  spinor symmetry obstacle on a nonmagnetic spinor system without a solve, `num_iter = 0`
  against diamond's "Initial State" (2.3538906553 A^2, 0.15 s), and the identity (11.4 s by
  `--durations`, the file 51.6 s). `tests/unit/test_wannier_sitesym.py`'s
  spinor case now meets the spinor reason first ("symmetry for spinor states"), as its
  `match="spinor"` asks.
- Fast runs of 2026-11-27 (`-m 'not slow' -rfEs`, under the wrapper, one file per process, no
  skips): `test_wannier.py` 21 (the final run), `test_wannier_sitesym.py` 23,
  `test_wannier_auto.py` 16, `test_wannier_scdm.py` 8, `test_wannier_projection_units.py` 3,
  `test_magnetic_peierls.py` 8, `test_magnetic_cross.py` 3, `test_magnetic_facade.py` 7,
  `test_magnetic_ultracell.py` 31, `test_quantum_metric.py` 5, `test_topology_z2.py` 24,
  `test_z2_time_reversal.py` 20, `test_photocurrent_machinery.py` 18,
  `test_notebook_conventions.py` 497, `test_facade_documentation.py` 6, all passed; the four
  regression files that mention
  Wannier functions are slow throughout (20 deselected, none run).
- Slow, written and **not run** (the user's rule): `tests/regression/test_wannier_spinor.py`,
  section 1 and the `[0,0,-1]` axis against the committed `.amn.gz` and `.eig`, `G` at 1.5e-7,
  `Omega_I` at 2e-6, and the swapped spins failing by more than 1e-3. About 2.5 minutes for Se
  (4 to 5 with the second solve of the `[0,0,-1]` case) and 1.5 for Pt on this workstation.
