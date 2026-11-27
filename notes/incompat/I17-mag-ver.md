# I17 magnetic, the adversarial verification

Verifier's record of branch `nc/I17-mag` at `5b5c11e4`, on branch `nc/I17-mag-ver`. The
implementer's record is `notes/incompat/I17-mag.md`; this file only says what was checked again,
how, and with which numbers. Harnesses and logs are in `notes/incompat/I17-mag-ver/`.

## 1. The rule, derived before reading theirs

The question is what the symmetrised column `|<phi_{a j m_j}|psi>|^2` needs for an operation
`A = T S` of a magnetic group, with `S = {R|f}` the spatial part and `T` time reversal.

For an antiunitary `A`, `<A x|A y> = conj(<x|y>)`, so `<phi|A psi> = conj(<A^{-1} phi|psi>)` and
the modulus is `|<A^{-1} phi|psi>|`. `A^{-1} = S^{-1} T^{-1}`. `T` commutes with `J^2`, `L^2` and
every rotation, and reverses `J_z`, so `T^{-1} |l j m_j> = eta(m_j) |l j, -m_j>` with
`|eta| = 1` (the radial part is real, and the `i^l` of the Bloch sum turns into `(-i)^l`, one
phase per shell). `T` does not move an atom, so the centre goes where `S^{-1}` sends it, and that
is the same `irt` as for the unitary `S`. Then
`A^{-1} phi_{a, m_j} = eta(m_j) e^{i theta} sum_m' D^j(R^{-1})_{m', -m_j} phi_{b, m'}`, with
`b = irt(S, a)` and `e^{i theta}` the Bloch phase of the lattice vector and the fractional
translation. So

    |<phi_{a,m_j}|A psi>|^2 = | sum_m' D^j(R)_{-m_j, m'} <phi_{b,m'}|psi> |^2

where the unitary operation `S` gives the same expression with `m_j` in place of `-m_j`. The rule
is: the unitary `D^j` of the spatial rotation (built from `R` alone), its row of `-m_j`, no
conjugation, the same atom map. What the modulus kills is only what is constant across the sum
over `m'`: `eta(m_j)` (it depends on the output column, which is fixed), the Bloch and
fractional-translation phase (every `m'` sits on the one image atom `b`), the SU(2) sign of
`D^{1/2}` (an overall sign of `D^j` for half-integer `j`), and `(-1)^l` of an improper operation.
The relative phases inside the row of `D^j` do not drop, and they are the physics. A magnetic
group has no `T` alone, so there is no Kramers average.

This agrees with `sym_proj_so` (`PP/src/projections_mod.f90:346-351`, `ind = 2 jj + 2 - ind0`
under `t_rev = 1`; `d_matrix_so.f90` imports `nsym, sr` and calls `find_u(sr)`, it never reads
`t_rev`) and with the code: `_spin_orbit_symmetry` rebuilds the SU(2) from the group with `t_rev`
stripped and takes row `size - 1 - m`; `_spin_angle_matrix` builds the columns in increasing
`m_j = m + 1/2`, so that row is the `-m_j` one. `atom_mapping`, `cartesian_rotations` and so
`harmonic_rotations` never read `t_rev`, so the `irt` of `T S` is the one of `S`, as derived.

What a one- or two-atom cell cannot tell: `irt(S)` against `irt(S^{-1})`, since every swap of
two atoms is its own inverse. That choice is inherited unchanged from the unitary branch (measured
on many-atom cells before), and it is not touched by this change.
