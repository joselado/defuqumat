# I17, the magnetic half. Symmetrised projected DOS of a magnetic spin-orbit run

Status: DRAFT, numbers being filled in.

## What was missing

`sym_proj_so`'s `domag` branch (`PP/src/projections_mod.f90:319-421`). A magnetic run makes no
Kramers average, and under an operation with `t_rev = 1` the output column `ind0` is contracted
with column `ind = 2 jj + 2 - ind0` of `d_matrix_so`'s `D^j`, which is the row of `-m_j`. Nothing
else changes: no conjugation of `proj0`, no phase, and `D^j` is the plain rotation of the spatial
operation for every operation (`d_matrix_so.f90` imports `nsym, sr` and calls `find_u(sr)`, it
never reads `t_rev`).
