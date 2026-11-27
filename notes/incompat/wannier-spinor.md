# Wannier functions of spinor states (`run_wannier` with `noncolin`, with and without `lspinorb`)

Branch `nc/wannier-spinor` from `nc-compat` (`06374661`). Every number on this workstation (Core
Ultra 5 225U), one python at a time under the 4 GB wrapper of the 2026-11-26 session; `pw.x`,
`pw2wannier90.x` (QE 7.5, serial, `OMP_NUM_THREADS=1`) and Wannier90 3.1.0 `wannier90.x` (the
binary in `../wannierpy/wannier90-3.1.0/`, the one the P162 references used) run by hand between
the python runs. Harness scripts in `notes/incompat/wannier-spinor-harness/`, logs in that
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
    `symmetry=True` raises; `tests/unit/test_wannier_sitesym.py` already fired it.
- `magnetic/peierls.py:bonds_from_wannier` refuses a spinor model by name (it refused only an
  `nspin = 2` channel; the Landau facade refuses a spinor calculator, but a spinor
  `WannierFunctions` handed to it directly would have run unmeasured).

PENDING
