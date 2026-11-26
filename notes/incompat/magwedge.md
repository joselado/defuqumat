# magwedge. The symmetry-reduced k-set of a magnetic run, in the Kubo-type sums

**Status: done for the optical conductivity (with its Hall part), PENDING for the rest.**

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
elements are `sqrt|.|` of round-off (`_drude`), so only the diagonal is compared. The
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

PENDING: the other consumers.
