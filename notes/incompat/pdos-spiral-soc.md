# The PDOS of a spin spiral and of a spin-orbit run: inventory and plan (2026-11-27, branch `worktree-agent-affdfc5f69980062b` from `b33b91b1`)

**Status: executed in P203 on 2026-11-27, see the fix log, section 13. (Written as the inventory and plan only.)** The
user's request is "make pdos fully compatible with spirals and soc". The scope of this
branch was cut to the inventory and the plan (the coordinator's message of 2026-11-27:
"execution of the plan can be done by opus"). An agent that has only this file can carry
the plan out. `PLAN.md` P203 is reserved for it.

Two things are measured here, both without an SCF (section 3, harness
`pdos-spiral-soc-harness/`, logs beside the scripts): the projection of a spiral state
against the projection of the same state in its supercell, on three datasets
(`probe_embed.py`), and the wedge rule of the spin space group against the whole grid, on
three cells with five wrong rules (`probe_wedge.py`, the reviewer's). Every other number
in this file is tagged **expected** and has to be measured by the executor.

The plan was reviewed by a Fable agent before any code (section 10). The review found the
physics right and the first validation table weak: sections 5 to 7 are the corrected
ones.

Sections: 1 inventory, 2 the physics, 3 what the probes measured, 4 decisions, 5 the
implementation by stage, 6 validation, 7 tests, 8 record entries, 9 guide text for the
coordinator, 10 the review, 11 rules for the executor, 12 questions for the user.

---

## 1. Inventory

Read from the code at `b33b91b1` with grep and sed. A row marked *read* was not executed.
The line numbers of the wide sweep were spot-checked at nine places and held.

### 1.1 What a spin spiral refuses along the projection routes

| # | where | what gives an error | what it needs | in this plan |
|---|---|---|---|---|
| S1 | `defuqumat/projwfc/projections.py:512-529` | every atomic projection of a spiral, with and without symmetry: `get_pdos`, `run_pdos`, `project_states`, `atomic_projections`. The SCF runs first, and with `grid=` the NSCF too, before the error | the orbitals have `2 nk` rows (`k + q/2`, then `k - q/2`) and the states `nk`: lay the up half of row `ik` beside the down half of row `nk + ik` | stage 1 |
| S2 | same refusal, with symmetry | the wedge of the spin space group (P155) is not completed | the rule of section 2.3 | stages 2 and 3 |
| S3 | `projections.py:586` | `and not calculation.spiral` keeps a spiral out of the block walk (dead today, S1 fires first) | `Calculation.at_rows` takes a spiral since P195 | stage 1 |
| S4 | `projwfc/angular_momentum.py:325-336` | site `<L>`, `<S>`, `<J>` of an ultrasoft or PAW spiral: "has no check" | the check (section 6, V7) | stage 4 |
| S5 | `angular_momentum.py:338-351` | site angular momenta of a spiral with symmetry | `<S>` permuted as a scalar in the turning frame, `<L>` as an axial vector | stage 4 |
| S6 | `angular_momentum.py:493-498` | site angular momenta of a spiral from a streamed store | the block walk through `at_rows` | stage 4 |
| S7 | `scf/driver.py:567-630` `_require_a_spiral_wedge` | a spiral with symmetry on an ultrasoft or PAW dataset, with DFT+U, with `lspinorb`, or on an explicit k-list, at construction | not a projection refusal. It bounds S2: **the symmetrised projection of a spiral is norm-conserving only, without U, on an automatic grid** | stays |
| S8 | `scf/driver.py:4561` `at_kpoints` | a new k-list on a spiral's calculation | `workflows/nscf.py:606` already returns `None` for a spiral, so `run_pdos(grid=...)` builds a new `Calculation`. *Read, not run* | a test, V10 |
| S9 | `kpm/dos.py:235` | every KPM trace of a spiral (`get_kpm_dos`, `get_kpm_pdos`, `get_kpm_ldos`, the conductivity) | a KPM limit, not a projection one: the Chebyshev recursion is not written for two spheres | stays, section 4 D10 |
| S10 | `workflows/wannier.py:371`, `workflows/anisotropy.py:453`, `workflows/stm.py:962`, `workflows/qpi.py:148`, `workflows/transport.py:407` | Wannier functions, the force theorem, spin-resolved STM, STS, QPI and tip orbitals of a spiral | none of them is an atomic projection | stays |

The KPM consumers call `atomic_orbitals` directly (`kpm/traces.py:217`, `kpm/dos.py:515`,
`kpm/conductivity.py:382`). All three refuse a spiral before that call (S9), so the change
of stage 1 to `atomic_orbitals` cannot reach them. The executor adds one assertion test of
that order (section 7).

### 1.2 Spin-orbit coupling, route by route

`lspinorb = .true.`, not a spiral, unless the row says so.

| # | route | state at `b33b91b1` | where it stops, and why | in this plan |
|---|---|---|---|---|
| O1 | PDOS, `get_pdos` / `run_pdos` | runs. `j`, `m_j` columns (P69), norm-conserving, ultrasoft and PAW, symmetrised without and with a moment (I17), Kramers average on a wedge halved by time reversal | nothing | none |
| O2 | PDOS on a denser grid (`grid=`), with PAW or DFT+U | runs: `run_pdos` passes `becsum`, `ns`, `tau` and the field (`workflows/pdos.py:741-757`). *Read* | nothing | none |
| O3 | the output files of a spin-orbit PDOS | run, with another name than `projwfc.x`: `io/output.py:115-118` writes `..._wfc#2(p)`, and `partialdos_nc` writes `..._wfc#2(p_j1.5)` (`PP/src/partialdos.f90:455-467`) | a gap, not an error | stage 5 |
| O4 | `ProjectedDOS.select` | runs, with no `j` or `m_j` filter. `m=` matches the 0-based `m_j` index (`channels.py:274`) | a gap | stage 5 |
| O5 | the k-resolved projections | `atomic_projections` returns `(nspin, nk, nproj, nbnd)` and runs on a band path (the Kramers average is skipped there, `projections.py:554`) | **there is no fat-band door**: no `get_*`, no workflow function, no guide section (grep for "fat band", "projected band" and "k-resolved" finds nothing) | section 4 D11 |
| O6 | every KPM trace of a spinor (the DOS, the PDOS, the LDOS) | norm-conserving: run on the whole grid. Ultrasoft or PAW spinor: `kpm/overlap.py:260-264` ("qq_so couples the two spin blocks of S ... only built and checked for a collinear run"); `get_kpm_ldos` stops for any augmented dataset at `kpm/dos.py:247` | the KPM machine's refusal, as S9, not the projection's: the symmetrised overlap `S^{-1/2} H S^{-1/2}` of P171 is not built for a spinor. Unmeasured | stays, section 4 D10 |
| O7 | site angular momenta | run: norm-conserving per component, fully relativistic ultrasoft and PAW on the spin-angle functions. A relativistic augmented dataset without `lspinorb` stops at `angular_momentum.py:360` (the scalar `S` on a `qq_so` metric) | measured reason in the code | none |
| O8 | the projected force theorem (`workflows/anisotropy.py`) | runs on the whole grid. A wedge stops at `:1191`, a turned moment with symmetry at `:610`, a Hubbard U at `:430`, PAW without `becsum` at `:415` | audit 2026-11-20c #26: plain weights on a magnetic wedge | stays |
| O9 | Wannier automatic projections on spinors | `workflows/wannier.py:376-382`, backstops `wannier/pao.py:200`, `wannier/scdm.py:220` ("built and checked for scalar states only") | unmeasured | stays, section 4 D10 |
| O10 | STS on the wedge of a nonmagnetic spinor, ultrasoft or PAW | `workflows/stm.py:644-656` | not an atomic projection | stays |
| O11 | k-point pools | `calculator.py:3464`: `get_pdos`, `get_angular_momenta` and every `get_kpm_*` refuse under `DEFUQUMAT_POOLS`, for every regime. A direct call on a `PoolStore` raises `TypeError` (`parallel.py:225`) | a pool holds only its own rows of the states | stays, section 4 D10 |
| O12 | a streamed store | runs: `projections.py:583-597` and `angular_momentum.py:419-429` walk it in blocks | nothing | none |
| O13 | ultrasoft and PAW | runs (`_spinor_overlap` with `qq_so`, checked against `projwfc.x` on platinum) | nothing | none |
| O14 | DFT+U | no refusal on the projection side. *Read, not run*: a spinor U with `lspinorb` goes through the same projection | nothing | one fast check in stage 5 |
| O15 | `use_spinflip` | collinear only (`system/symmetry.py:679`), so it cannot meet `lspinorb` or a spiral. Refused at `workflows/pdos.py:713`, `projections.py:497`, `calculator.py:3471`; measured 11.1 of a largest 20.3 states/Ry (P185) | measured reason | stays |
| O16 | a fully relativistic dataset on a spiral at `soc_scale = 0` (P123) | PDOS: stops at S1. Site angular momenta, norm-conserving: run (the NiI chain, slow `tests/regression/test_spiral_supercell.py:212`) | `lspinorb` builds `\|l j m_j>` columns, and each mixes the two components that sit on two spheres | stage 1, decision D6 |

So for spin-orbit coupling one refusal is lifted (O16), two gaps are closed (O3, O4), and
O6, O8, O9, O10 and O11 stay with the reason given. O6 and O9 have a reason that says
"not checked", not a measured one. They are a spinor overlap and a spinor trial function,
each a phase of its own, and they are put to the user in section 12, question 4.

### 1.3 Stale text found by the sweep

The executor corrects these in stage 6. None changes a result.

- `PLAN.md` P69, near lines 13667 and 13804: the symmetrised spinor projection is called
  refused. The code has it (`projections.py:187-218, 488-495`). Append a dated correction,
  do not rewrite the entry.
- `workflows/nscf.py:695-698`, the `denser_grid` docstring: "a spin spiral is required to be
  nosym -- the spin space group is not written". It is written (P155).
- `pseudo/atomic.py:207-210`: "A spin spiral ... refuses DFT+U outright". Since I28 and P184
  only a spin off-diagonal `qq_so` is refused.
- `docs/guide/dos.md:495-497`: "A noncollinear run, with or without spin-orbit coupling,
  has no m-resolved charges". Without spin-orbit coupling `charges_lm` is filled
  (`workflows/pdos.py:457-460`, asserted at `tests/regression/test_noncollinear_pdos.py:206`).
  Guide text, so it is in section 9.
- `.claude/rules/scope.md`, the spiral bullet: DFT+U, `lspinorb`, an explicit k-list and the
  site angular momenta are listed as refused for a spiral. They are refused only with
  symmetry.

---

## 2. The physics

### 2.1 What the projection of a spiral state is

A spiral state is `Psi_k = (U_up e^{i(k+q/2).r}, U_dn e^{i(k-q/2).r})` with `U_up`, `U_dn`
lattice periodic. We project it on the orbital `phi_{a l m}` of the atom `a` in the home
cell, times a spinor along the rotation axis `z`. The up amplitude is a sum over the plane
waves of `k + q/2`, and the down amplitude over those of `k - q/2`:

    c_up = <phi(k + q/2)| S |psi_up>,     c_dn = <phi(k - q/2)| S |psi_dn>.

So the orbital set of a spiral at `k` is the up half of the set built at `k + q/2` laid
beside the down half of the set built at `k - q/2`. `Calculation._build_hubbard_projectors`
(`scf/driver.py:3745-3767`) already does this for `wfcU`, and P184 holds it against the
supercell on ultrasoft and PAW. The Löwdin overlap `O = <phi|S|phi>` of the up/down set is
block diagonal in spin, so each row of the doubled list orthonormalises each half on its
own sphere, with `S` on that sphere. This needs `S` diagonal in spin.

In the cell at `R` the same state has `c_up e^{i(k+q/2).R}` and `c_dn e^{i(k-q/2).R}`. Three
things follow.

- `|c_up|^2` and `|c_dn|^2` are the same in every cell. **The PDOS resolved along the
  rotation axis is a property of the spiral.**
- The cross block `conj(c_up) c_dn` turns by `e^{-i q.R}` from the home cell to the cell
  at `R`. This is the moment turning by `-q.R`, the sense `unfold_spiral_density` uses
  (`workflows/spiral.py:938`). So the PDOS along a fixed transverse axis of the laboratory
  is **not** the same in every cell.
- In the frame turned by `q.tau` at the position `tau` of each atom,
  `x_a = conj(c_up) c_dn e^{+i q.tau_a}` (`q` and `tau` cartesian, or `2 pi q.tau` in
  crystal coordinates) is the same in every cell. It is the per-orbital form of the
  transverse magnetization `m'_+ = m_+ e^{+i q.r}` that the SCF holds. The PDOS resolved
  along the moment of each site is built from it, and it is a property of the spiral too.

### 2.2 What `projwfc.x` and Elk print

- **`projwfc.x` on the commensurate supercell.** A noncollinear run without spin-orbit
  coupling goes through `partialdos_nc` with `nspin0 = 2`: for every atom of the supercell
  an up and a down curve **along the global z axis**. In defuqumat the rotation axis of a
  spiral is always `z`, so the supercell prints `|c_up|^2` and `|c_dn|^2` of section 2.1,
  the same for the atom of every cell.
- **Elk.** `dos.f90` has a `spinsprl` branch: it matches the APW coefficients at
  `k + q/2` for the first spinor component and at `k - q/2` for the second, and builds the
  density matrix of the atoms of the first cell. The spin axis is one global vector,
  `sqaxis` (`readinput.f90:294`, default `z`; `sqasu2`, `dmatsu2`). So by default Elk prints
  the same thing, along the rotation axis.
- **On a planar spiral that curve has up equal to down.** Time reversal followed by a spin
  rotation of `pi` about `z` keeps a texture with `m_z = 0`, keeps `q`, sends `k` to `-k`
  and exchanges the two components. So after the k sum on a mesh closed under `k -> -k` the
  up and down curves along `z` are equal at every energy. Measured at the starting density
  of the zigzag chain: the k-summed up minus down weight is 4.7e-10 planar and 0.279 at
  `angle1 = 60` (section 3). This needs `m_z = 0` everywhere (every `angle1 = 90`, no
  field along `z`) and a k sum closed under `k -> -k` with equal weights. An automatic
  grid is closed. The wedge is not, the completed wedge is. An explicit list or a band
  path is not. The default of both codes says nothing about the exchange splitting of a
  planar spiral. The curve that does is the one along the moment of each site.

### 2.3 The wedge of the spin space group

`system/spiral.py:spiral_symmetries` keeps `{S|f}` with `S q = q` that map the moment of
each atom onto the moment of its image in the turning frame. The k-set is reduced with
them and without time reversal, and no operation has `t_rev`. An operation is a symmetry
together with a laboratory spin rotation about `z` by `q.f`. For the atomic amplitudes of
the image state at `S k` this means:

- **Orbital part.** As for a collinear run (`sym_proj_k`): the atom goes to its image, and
  the `m` of a shell mix with `D^l_S`. Nothing acts on the spin index.
- **Diagonal blocks.** The spin rotation and the Bloch phase of a lattice vector `R` (an
  image outside the home cell) are phases of modulus one on each component. So
  `|c_up|^2` and `|c_dn|^2` complete with `D^l` alone, the identity in place of the
  `conj(U)` of an ordinary noncollinear run. No `q.f` appears.
- **Cross block.** In the laboratory frame the image carries `e^{-i q.(f - R)}`, with
  `R = S tau_a + f - tau_b` the lattice vector to the image `b`. In the frame turned by
  `q.tau` of section 2.1 it carries **no phase**:
  `x_b = conj(c_up) c_dn e^{i q.(tau_b + R)}` at the image point is `x_a e^{i (S^T q).tau_a}`
  `= x_a`, and `x` is lattice periodic, so the lattice vector drops out. This is the
  four-scalar rule of P155 for the orbital-resolved `(n, m'_x, m'_y, m_z)`.

The star sum is over amplitudes, not over weights: per operation the rotated amplitudes
are formed, then the bilinears, then the average (the trap "a wedge sum completes only for
a quantity linear in a covariant per-k object": the covariant object is the matrix
`c c^dagger` of a shell, and its `m`-diagonal after a rotation needs its `m`-off-diagonal
before it, so the existing code rotates amplitudes and so does this plan).

The cross-block rule is derived from the measured translation rule of section 3 and
`S q = q`. The reviewer derived it again and **measured it** at the starting density, on
the wedge against the whole grid (section 3): 2e-10, with the wrong rules missing.

Two things rest on the derivation alone, since no cell run so far has them. One is the
`m` mixing of `D^l` together with a nonzero `q.tau` or `q.f`: the zigzag chain has the
phase and no `m` mixing, the fcc cell has the mixing and no phase. The other is the
forward image against the inverse one: `build_projection_symmetry` contracts the harmonic
factor on its first index, which is the inverse operation, and every operation of the
two cells is its own inverse or acts on one atom. The derivation holds for every group
element, so no phase comes back. Cell (d) of V4 is there to measure both.

The position in the phase is the position the structure factor of the orbital uses, **as
stored**. `atom_mapping` folds positions modulo one. The phase must not: a folded `tau`
puts `e^{i q.R}` on `x`.

---

## 3. What the probes measured

`pdos-spiral-soc-harness/probe_embed.py`, three runs on this workstation, no SCF. Five
random states per k-point on the two spheres of a spiral at `q = b3/4`, 1 x 1 x 4 k. Each
state is embedded in the sphere of the four-cell supercell by its `k + G` vector and
projected there with the plain noncollinear `atomic_orbitals`. The spiral side is the
splice of section 2.1 done by hand in the script. `N = 4`, `ortho-atomic`, band by band,
largest deviation over atoms, cells, columns, k-points and bands:

| pair | dataset | `N \|c_sc\|^2 - \|c\|^2` | cross block, cell `R` against home `e^{-i q.R}` | guard `e^{+i q.R}` | guard unturned | largest `\|c\|^2` |
|---|---|---|---|---|---|---|
| `h2-chain-spiral.in` / `h2-chain-4cell.in` | `H.pz-vbc`, 1s | 2.6e-17 | 1.9e-17 | 3.09e-3 | 3.09e-3 | 4.58e-3 |
| `o2-chain-spiral-us.in` / `o2-chain-4cell-us.in` | `O.pz-rrkjus`, 2s 2p | 1.4e-16 | 1.2e-16 | 6.93e-3 | 6.93e-3 | 4.53e-3 |
| the same pair with `O.pz-kjpaw.UPF` | PAW, 2s 2p | 1.4e-16 | 1.2e-16 | 6.72e-3 | 6.72e-3 | 4.51e-3 |

The halves that the splice drops (the down half of an up column, and the reverse) are
below 1.4e-16 on all three, so nothing is lost. Both atoms of these chains are off the
origin, so the structure factor of each sphere is in play.

What this settles: the splice, the Löwdin orthonormalisation on each sphere, that the
`S` of the spiral is consistent with the supercell's, the normalisation `1/N` per atom of
the supercell, and the sense in which the cross block turns. It does **not** show that
`S` is applied: both sides call `atomic_orbitals`, and `S` absent on both would pass. So
the test F1 has two arms on the spiral side only, `S = 1` and the rows of the other
sphere, and both must miss. What it does not settle either: `atomic` and `norm-atomic`
(only `ortho-atomic` was run), a fully relativistic dataset, and every SCF-level number.

**The wedge of the spin space group**, `pdos-spiral-soc-harness/probe_wedge.py` (the
reviewer's, three runs here). One diagonalisation at the starting density
(`conv_thr = 1e-10`) on the wedge and one on the whole grid (`nosym`). The wedge is
completed by hand with the rule of section 2.3 and with wrong rules. The numbers are the
largest difference from the whole grid of the k-summed, occupation-weighted `n`, `s_z`
and turned cross block `x`, per orbital.

| rule | zigzag planar (H 1s, 16 of 36 k) | zigzag conical, `angle1 = 60` | fcc with `Si.pz-vbc` (3s 3p), conical, 20 of 64 k |
|---|---|---|---|
| the rule of section 2.3 | `n` 2.1e-10, `s_z` 4.7e-10, `x` 2.2e-10 | 1.7e-10, 2.0e-10, 1.8e-11 | 1.5e-11, 1.6e-11, 9.3e-12 |
| (o) no completion at all | 2.0e-10, 1.9e-10, 1.0e-10 | 1.3e-10, 4.3e-11, **2.6e-6** | **2.9e-1**, 2.9e-2, 2.6e-2 |
| (i) no turned frame | `x` **1.08e-1** | `x` **9.4e-2** | idle (`f = 0`, `tau = 0`) |
| (ii) the phase with the other sign | `x` **2.00e-1** | `x` **1.73e-1** | idle |
| (iii) the axial table `D^l x conj(U)` | `x` **2.825e-1**, `s_z` 4.7e-10 | `x` **2.448e-1**, `s_z` **2.79e-1** | `s_z` **1.65e-1**, `x` **1.39e-1** |
| (iv) `D^l` replaced by 1 | as the rule | as the rule | **2.9e-1**, 2.9e-2, 2.6e-2 |
| sizes on the whole grid | `n` 0.998, `x` 0.2825, `s_z` 0 | `n` 0.998, `x` 0.2448, `s_z` 0.279 | `n` 0.87 per p, `x` 0.067, `s_z` 0.089 |

Solve times with compilation: the zigzag chain 20 s and 31 s, the fcc cell 8.5 s and
7.1 s. Three things to read off it.

- **On the zigzag chain the raw wedge sum is already right** for `n` and `s_z` (2e-10),
  and for `x` to 2.6e-6. Hidden antiunitary operations (time reversal times the screw)
  close the wedge. So a check of the diagonal blocks there passes with no table at all.
- **On a planar spiral the axial table is not seen on the diagonal blocks.** On the
  conical one it misses the whole `s_z`.
- **The `m` mixing is tested only on the fcc cell with a p shell**, where no completion
  and `D^l = 1` both miss by 0.29 of 0.87. With hydrogen on that cell the raw wedge is
  exact (one 1s at the origin), and on the zigzag chain with oxygen `D^l` would be
  diagonal with entries +-1 (the operations are `C2z`, `m_x`, `m_y`) and drop out of
  every bilinear.

---

## 4. Decisions

**D1. The orbital set of a spiral is the splice, in `atomic_orbitals`.** One place, so the
PDOS, the Löwdin charges and the block walk all read the same set as `wfcU`. Reason:
section 2.1, and it is measured (section 3).

**D2. The basis of a spiral is always the up/down one.** Also when `lspinorb` is set
(decision D6). A `|l j m_j>` column mixes the two components, which sit on two spheres.

**D3. The spin axis.** `spin_axis = "z"` is the default: the global rotation axis, what
`projwfc.x` prints for the supercell and what Elk prints by default (section 2.2), and the
existing `partialdos_nc` layout unchanged. `spin_axis = "local"` resolves each site along
its own moment, in the frame turned by `q.tau`. It is the one that shows the exchange
splitting of a planar spiral. A fixed laboratory vector with a transverse part is
**refused for a spiral** with the reason of section 2.1 (not the same in every cell;
Elk's `sqaxis` on a spiral prints the first cell only). A vector along `+z` or `-z` is
accepted, since it is the same in every cell. Whether `"z"` stays the default for a
spiral is the user's choice (section 12, question 1); the plan keeps `"z"` until they
answer. For an ordinary noncollinear run without spin-orbit coupling,
`"local"` and a vector both run (stage 3b), because the supercell side of the validation
needs them and a 120 degree antiferromagnet asks the same question. For `|l j m_j>`
columns any axis but `"z"` is a `ValueError`: a spin-angle function has no spin axis.

The local axis of an atom is the direction of its Löwdin moment from the same projection,
`M_a = sum_{k,n} wg sum_{p in a} (s_x, s_y, s_z)`. An atom with `|M_a|` below
`LOCAL_AXIS_FLOOR = 1e-3` electrons keeps `z`, and the result says which atoms did
(`ProjectedDOS.spin_axes`, with a warning that names them). The floor is absolute, and
every test asserts that no atom lies within a decade of it. Signed Methfessel-Paxton or
Marzari-Vanderbilt weights only enter the direction. On a wedge the symmetrised moments of
equivalent atoms are equal, so they get the same axis. The reduced weights `(n +- a.s)/2`
are non-negative after the group average: each image has `|s| = n`, so `|a.s| <= n` for
any unit `a`. The executor measures `|M_a|` of the iodine of the NiI chain and writes it
in the record.

**D4. Ultrasoft and PAW.** The projections take `S`, built on each sphere by
`_spinor_overlap` on the doubled list, and the splice is exact when `qq_so` is diagonal in
spin. That check lives in `_setup_hubbard` after the `hubbard is None` return
(`scf/driver.py:3606-3620`), so a projection without U never runs it. It moves to a method
`Calculation.require_spin_diagonal_overlap(what)` called by both. `ortho-atomic` and
`atomic` are held to the supercell. `norm-atomic` runs on a spiral but is **not** held to
the supercell: its normalisation is per Bloch sum and depends on the cell, also without a
spiral and also in `pw.x` (the guide's row on `norm-atomic` Hubbard projectors). It is
held to the `q = 0` identity only (V2). The symmetrised wedge never meets an augmented
dataset (S7), so nothing is designed for it.

**D5. A streamed store and the block walk.** Through `Calculation.at_rows`, which gives a
sub-calculation whose basis list is `rows` then `nk + rows`. The splice is taken at the
sub-calculation's own `nk`. The guard `and not calculation.spiral` at `projections.py:586`
goes.

**D6. A fully relativistic dataset on a spiral (`soc_scale = 0`, P123) is projected on
the j-averaged up/down set.** This is `atomic_wfc_so_mag`, the set `wfcU` uses
(`hubbard/projectors.py:_spinor_channels`, weights `(l+1)/(2l+1)` and `l/(2l+1)`), with a
label table that follows the same walk. Reason: at `soc_scale = 0` the Hamiltonian
commutes with every spin rotation, so spin is a good quantum number and `j` is not. And
the `j`-resolved weight is not a property of the spiral: a spin rotation about `z` by
`alpha` keeps `m_j` and mixes `j = l + 1/2` with `j = l - 1/2`, since
`|<l j m_j| e^{-i alpha S_z} |l j m_j>|^2 = 1 - 4 a^2 b^2 sin^2(alpha/2)` with `a^2`, `b^2`
the two Clebsch-Gordan weights (5/9 for `p_{3/2}, m_j = 1/2` at a quarter turn). So the
`m_j`-resolved weight of one state differs from one cell to the next. The `m_j`-summed
`j` curve may not: with `P_j = (l + 1 + L.sigma)/(2l + 1)` for `j = l + 1/2`, it depends
on the spin direction only through `Tr(L_i rho_i)`, which the symmetry of section 2.2
sets to zero on a planar spiral after the k sum (the reviewer's derivation, not run). The
executor measures both spreads on the four nickel atoms of `nii-chain-4cell.in` (V6), per
`m_j` column and per `j` shell, and writes the one above the floor into the error text.
If both are at the floor, the error text gives the one-state formula as its reason and no
k-summed number. Asking for `|l j m_j>` columns on a spiral is refused either way.

The set is the one `_spinor_channels` builds, and it is not always the set of
`average_pp`. `_spinor_channels` pairs a `j = l + 1/2` orbital with the first
`j = l - 1/2` of that `l` in the file, as `PW/src/gen_at_dj.f90:149-154` does;
`average_pp` pairs neighbours. On the two dojo files of the NiI chain they agree (`Ni`:
s, p3/2, p1/2, d5/2, d3/2, s; `I`: s, p3/2, p1/2). On `Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF`,
with 3P and 4P, the 4P(3/2) is averaged with the 3P(1/2). P203 does not change it (`wfcU`
uses it). It is recorded, and the guide does not say "the average of the two j of each
shell" for such a file.

A fully relativistic **ultrasoft** dataset at `soc_scale = 0`
goes through `require_spin_diagonal_overlap`: the executor measures `max |qq_so[0,1]|`
there. If it is zero the run projects; if not, it is refused with the measured value. A
fully relativistic PAW spiral is whatever the SCF admits; the plan adds nothing for it.

**D7. The symmetrised wedge.** Section 2.3. The table is the spinor branch of
`build_projection_symmetry` with the identity in place of `conj(U)`. The spiral phase
`e^{-+ i q.tau_a / 2}` is applied to the amplitudes before the table, so the table itself
carries no `q`.

**D8. `"z"` keeps the existing code path.** `project_states(spin_axis="z")` goes through
`split_spin_columns` as today. The four-component path is taken only for another axis.
Reason: the default of every validated noncollinear PDOS must not move. One fast test
holds the two paths to each other (the `"z"` reduction of the four components against
the split, to round-off).

**D9. No signed weight reaches a DOS scheme.** The four components `(n, s_x, s_y, s_z)`
are reduced to the two non-negative weights `(n +- a.s)/2` before integration. The
Gaussian, the tetrahedra and the Löwdin charges then see what they see today.

**D10. What stays refused, and what is asked.**
- KPM traces of a spiral (S9), Wannier functions, the force theorem, STM, STS and QPI of a
  spiral (S10): not atomic projections, each with its own reason in its own module.
- k-point pools (O11): a pool holds its own rows only. The same for every regime.
- `use_spinflip` (O15): collinear, measured (P185).
- The projected force theorem on a wedge (O8): audit 2026-11-20c #26.
- **Two items have no measured reason and are not in this plan**: every KPM trace of a
  spinor on an ultrasoft or PAW dataset (O6) and the Wannier automatic projections of
  spinors (O9). Each is a phase of its own (a spinor `S^{-1/2}`, spinor trial functions).
  O6 and S9 are the KPM machine's refusals, not the projection's, and O9 is not a PDOS
  (the reviewer's reading). The record and the guide rows say that `get_kpm_pdos` gives an
  error for a spiral and for a spinor on an augmented dataset, with the missing term by
  name. **The report of P203 says "the PDOS by diagonalisation", not "fully compatible",
  until the user schedules the KPM items** (section 12, question 4).

**D11. No fat-band door in P203.** The k-resolved array exists
(`atomic_projections`), and after stage 1 it runs for a spiral on a band path under
`nosym` (one assertion in the fast test F7: random states on a path). A door
`get_band_projections` is a new feature with its five deliverables (a guide section, a
notebook, a README row, a timing). It is left as a question for the user (section 12,
question 3), with the note that it is then a thin addition.

---

## 5. Implementation, by stage

Each stage ends with its own fast checks green and one commit. Stages 1 and 2 are the
request. Stage 3 is what makes the spin resolution say something on a planar spiral.
Stage 4 is the site angular momenta. If a stage's acceptance check cannot be met, stop at
the last green stage, keep the refusal of the unmet piece with the **measured** miss in
its text, and record it.

### Stage 1. The splice, without symmetry

`defuqumat/scf/driver.py`
- New method `Calculation.require_spin_diagonal_overlap(self, what: str) -> None`: the
  body of the check at `:3606-3620`, with `what` in the message. `_setup_hubbard` calls it
  with `"DFT+U"`. No behaviour change there (`tests/unit/test_spiral_hubbard_augmented.py`
  must stay green, and the message keeps its words). The condition cannot be reached by an
  input today, so its test sets a spin off-diagonal `qq_so` by hand, as P184 did.

`defuqumat/projwfc/channels.py`
- New function `averaged_spinor_channels(pseudos, structure)`: the up/down labels of the
  j-averaged set. **It is built from the list that
  `hubbard/projectors.py:_spinor_channels` returns** (each entry's first start is mapped
  to its orbital), so there is one walk and the labels cannot leave the columns. Every
  `m` up then every `m` down, `s_z = +-0.5`, `j = None`. The `wfc` of a label is the index
  of the shell in the j-averaged dataset (1, 2, 3, 4 for the dojo nickel), which is what
  the same file gives without `lspinorb` (the reviewer's decision). For a dataset with no
  `j` it returns exactly `_spinor_projection_channels(..., lspinorb=False)`.

`defuqumat/projwfc/projections.py`
- `calculation_channels(calculation)`: for a spiral with `lspinorb`, return
  `averaged_spinor_channels(...)`. Everything else as today.
- `atomic_orbitals(calc, kind)`: for a spiral, call `calc.require_spin_diagonal_overlap`,
  build with `spinor_basis="updown"` whatever `lspinorb` says, and return
  `jnp.concatenate([orbitals[:nk, :npwx], orbitals[nk:, npwx:]], axis=1)` with
  `nk = calc.system.kpoints.nk` and `npwx = calc.basis.planewaves.npwx`. Shape
  `(nk, 2 npwx, natomwfc)`, the shape of a state. It stays in `jnp`, with no dtype
  literal. Assert that the column count equals `len(calculation_channels(calc))`.
- `atomic_projections`: remove the refusal at `:512-529` for `not use_symmetry` (keep it
  for a spiral with symmetry until stage 2). Remove `and not calculation.spiral` at
  `:586`, and **double `per_k` for a spiral** at `:587`: the build of a block is
  `2 nk_block x 2 npwx x natomwfc` complex before the splice, twice the spliced set the
  block size counts. The `kramers` flag gets `and not calculation.spiral`. Nothing else:
  `one_kpoint` is unchanged, and `map_k` walks it as before.
- Module docstring: one paragraph on the spiral (section 2.1), and the memory. The
  transient peak of a spiral's build is `2 nk_block x 2 npwx x natomwfc` complex plus the
  orthonormalisation's copies, twice that of a plain noncollinear PDOS at the same block.
  The spliced set held while a block is projected is `nk_block x 2 npwx x natomwfc`.

`defuqumat/workflows/pdos.py`: nothing. `split_spin_columns` already takes up/down labels.

Acceptance (fast, section 7): the stage 1 part of F1 (the diagonal blocks through
`components="weights"`, with the `S = 1` and other-sphere arms), F2, F3, F6, F9. The
cross block of F1 with its two turn arms, and F8, need `components="spin"` and gate
stage 3.

### Stage 2. The wedge, diagonal blocks

`defuqumat/projwfc/projections.py`
- `build_projection_symmetry(..., spin_rule: str = "rotate")`. `"rotate"` is today's
  `D^l x conj(U)`. `"scalar"` is for the spin space group: in the spinor loop
  `weight = 1.0 if sigma1 == sigma else 0.0`, `spins` is not built, and the function
  raises if the group has any `t_rev` or if any channel has `j`.
- `atomic_projections`: for a spiral with `use_symmetry and symmetrize`, build the table
  with `spin_rule="scalar"` from `calculation.symmetries` (the spin space group). Remove
  the rest of the refusal at `:512-529`.

Acceptance. **The diagonal blocks on the planar zigzag chain are not an acceptance
check**: they pass with no table (section 3). The checks are F4a (fast, construction
only: the `"scalar"` table equals the collinear table of the scalar channels on each spin
half and has no entry between the halves) and the harness form of V4: `"scalar"` against
`"rotate"` on the conical zigzag chain (`s_z`), and the table against no table on the fcc
cell with a p shell (the `m`-resolved `n`). For the tetrahedra,
`project_states(scheme="tetrahedra_opt")` on the fixed-density states of the wedge and of
the whole grid at one density (not `get_pdos` on two SCFs), in the energy window of
section 6.

### Stage 3. The spin components and the local axis

`defuqumat/projwfc/projections.py`
- `ProjectionSymmetry.images(proj0) -> (nsym, natomwfc, nbnd)` complex: the `work` array
  that `apply` builds, returned. `apply` is rewritten on top of it with no change of
  result (bit-level on the existing tests).
- `atomic_projections(..., components: str = "weights")`. `"weights"` is today's return.
  `"spin"` returns `(4, nk, nproj, nbnd)` real, `(n, s_x, s_y, s_z)` per spatial orbital,
  `nproj = natomwfc / 2`: the size of today's array. It needs up/down labels
  (`ValueError` otherwise). Per k-point:
  1. `proj0 = phase[:, None] * proj0` for a spiral, `phase[c] = exp(-i sigma_c pi q.tau_a)`
     with `sigma_c = +-1` for an up or down column, `q` and `tau` in crystal coordinates,
     built once on the host in `cell.precision.complex`. **`tau_a` is the stored position,
     not folded into the cell.** This sign makes `conj(c_up) c_dn` gain `e^{+2 pi i q.tau}`
     (section 2.1). It is measured: the reviewer's probe, and F1 pins it against the
     supercell with the other sign as its guard.
  2. `work = symmetry.images(proj0)`, or `proj0[None]` without symmetry.
  3. `u, d = work[:, up], work[:, dn]`; `cross = conj(u) * d`; for an operation with
     `t_rev` (an ordinary magnetic group, stage 3b) `cross` is conjugated;
     `n = mean(|u|^2 + |d|^2)`, `s_z = mean(|u|^2 - |d|^2)`, `s_x = mean(2 Re cross)`,
     `s_y = mean(2 Im cross)`, the mean over operations.
  The `up` and `dn` index arrays come from the labels, in the order `split_spin_columns`
  checks.

`defuqumat/workflows/pdos.py`
- New function `resolve_spin_axis(components, channels, occupations, nat, spin_axis,
  spiral)` returning `(labels, weights (2, nk, nproj, nbnd), axes (nat, 3), kept_z)`.
  `"z"`: `(n +- s_z)/2`. `"local"`: decision D3. A `(3,)` or `(nat, 3)` array: normalised;
  for a spiral only a vector along `+z` or `-z`. Host-side numpy; nothing here is
  differentiated.
- `project_states(..., spin_axis="z")`: `"z"` is today's path (D8). Otherwise
  `atomic_projections(components="spin")`, `resolve_spin_axis`, then `compute_pdos` with
  the two channels and `total_eigenvalues=eigenvalues`, exactly as the split path calls it.
- `run_pdos(..., spin_axis="z")` forwards it. `Calculator.get_pdos` forwards by name
  through `_defaults_for` (`spin_axis` is `run_pdos`'s own parameter, not a
  `SHARED_OPTIONS` entry; `get_pdos` gains no code).
- `ProjectedDOS` gains `spin_axis: str = "z"` and `spin_axes: np.ndarray | None = None`.
  For a spiral `spin_axes` is in the frame turned by `q.tau` at the atom, which is the
  frame of the input's `angle1`, `angle2`, and the docstring says so (section 12,
  question 2, asks the user whether the laboratory frame of the home cell is wanted
  instead or beside it).

**Stage 3b, the same for an ordinary noncollinear run without spin-orbit coupling.**
Under `nosym` it is the same code with no phase. With symmetry the table is today's
`"rotate"` one and the `t_rev` conjugation of step 3 applies. The conjugation is read off
`spin_rotations` (it puts the conjugation on the matrix) and is **not run**. Acceptance:
V8. If V8 does not pass, `spin_axis != "z"` with symmetry on a run that is not a spiral is
refused with the measured miss, and the `nosym` route stays.

Acceptance: the stage 3 part of F1 (the cross block, with the two turn arms), F5, F8,
F10, and the harness form of V4 with its five wrong rules.

### Stage 4. The site angular momenta of a spiral

`defuqumat/projwfc/angular_momentum.py`
- `:325-336` (ultrasoft, PAW): lift for a dataset that is not fully relativistic. The
  scalar route already applies `S` on each sphere, because `_overlap(psi, ik)` reads
  `projectors.at_k(ik)` with `ik` on the doubled list. Call
  `require_spin_diagonal_overlap`. A fully relativistic augmented spiral stays refused,
  with what the executor measures for `qq_so` at `soc_scale = 0` in the text.
- `:493-498` (streamed): take the blocks from `_projection_blocks`, build on
  `calculation.at_rows(rows)`, and split the conjugated set at the block's own row count
  (`conjugate[:n]`, `conjugate[n:]`, `n = len(rows)`).
- `:338-351` (symmetry): lift. In `_symmetrise_axial` add a spiral branch: `<L>` as today
  (an axial vector under the spatial operation, `symmetrize_atom_cartesian_tensor(...,
  axial=True)`); `<S>` turned to the frame of each atom (a rotation about `z` by
  `+q.tau_a`, the stored position, the sense of section 2.1), averaged over the atoms each
  operation maps onto one another with no rotation and no sign, and turned back. The
  result stays the laboratory spin of the home cell, as the `nosym` route and I24 return
  it. The charge as today.

Acceptance: V7 with its arm, the `<S>` arms of V4, and F10.

### Stage 5. The spin-orbit gaps

- `io/output.py:pdos_file_name`: for a channel with `j`, the shell is
  `({l}_j{j:.1f})`, as `partialdos.f90:455-467`. Check one name against a committed
  `projwfc.x` reference of `tests/regression/test_spinor_pdos.py` if it keeps file names;
  if not, against the Fortran format string.
- `ProjectedDOS.select(..., j=None, mj=None)`: two more filters, on `channel.j` and
  `channel.mj`.
- One fast check that a spinor DFT+U run projects (O14): build the calculation of an
  existing spinor U input, random states, `atomic_projections` returns finite weights.
  No SCF.

### Stage 6. Record, section 8.

---

## 6. Validation

Every tolerance below is **expected**, unless it says measured. The executor replaces
each with the measured number, and a tolerance in a test is set from the measurement, not
from this table.

**Rule D4 and the energy window.** Curves are compared as curves or as sums over
degenerate blocks, never band by band: states at `+k` and `-k` fold onto one supercell
point and are degenerate. The exceptions are the embedding checks, where the states are
the same states on both sides. A spiral holds `nbnd` states at each k and the supercell
`N nbnd` at the folded point, and these are not the same set near the top; a multiplet
cut by `nbnd` is not invariant either. So **curves are compared on a window that ends
below the lowest top band of every run in the comparison, `min_k e(nbnd, k)`, minus six
Gaussian widths**. For tetrahedra the window ends below the lowest top band at any
corner. Sums with the occupations need the top band to carry no weight; assert it.

**One density.** A wedge against the whole grid, and a spiral against its supercell, are
compared at one density with both k-sets diagonalised at it, never as two SCFs (the
header of `ZIGZAG` records that the wedge and the whole grid differ in `|m|` by 3.0e-6 at
`conv_thr = 1e-13`, a soft mode).

| # | identity | cells | how | expected |
|---|---|---|---|---|
| V1 | a spiral state projects as its supercell embedding, band by band: `N \|c_sc\|^2 = \|c\|^2` for both spins and every cell; the turned cross block `x` equals the supercell's `conj(c_up) c_dn e^{2 pi i q.(tau + R)}`. Arms on the spiral side that must miss: the other sense of the turn, no turn, `S = 1` (ultrasoft and PAW), the rows of the other sphere | the two-atom chains at `q = b3/4`: `h2-chain-*`, `o2-chain-*-us`, the same with `O.pz-kjpaw.UPF`; `ortho-atomic` and `atomic` | random states, no SCF (the probe, through the public `atomic_projections`). Random spinors are conical, so both diagonal blocks and the cross block are exercised | measured 1e-16 on `ortho-atomic`; the two turn arms miss by 3.1e-3 of 4.6e-3 (H) and 6.9e-3 of 4.5e-3 (O), measured; the `S = 1` and other-sphere arms are to be measured |
| V2 | `q = 0` is the plain noncollinear run | `h2-chain-spiral.in` and `o2-chain-spiral-us.in` with `spiral_q(3) = 0.0`, against the same file without the three `spiral_q` values | the same random states on both (at `q = 0` the two spheres are the plain one, in the same order; assert it); all three `kind`. Weak: it cannot see a mix-up of rows. It is the one check `norm-atomic` gets | round-off, 1e-13 |
| V3 | the block walk and a host store give the whole build | `o2-chain-spiral-us.in` | `memory_mode="memory"`, `k_batch = 1`, the states as a numpy store, blocks of 1, 2 and 3 k-points (3 pads the last block with a repeat of its first row) by setting `PROJECTOR_BLOCK_BYTES`. **Assert the number of blocks walked**, or one whole block passes in silence | 1e-14 |
| V4 | the wedge of the spin space group gives the whole-grid result: `(n, s_x, s_y, s_z)` per orbital summed with the occupations, the PDOS along `"z"` and `"local"`, the Löwdin charges, `<S>` | (a) the zigzag hydrogen chain of `tests/unit/test_spiral_symmetry.py` (`ZIGZAG`), planar; (a2) the same with `angle1(1) = 60.0`; (c) fcc of `h-fcc-spiral-scan.in` at `spiral_q(3) = 0.125` with symmetry, `Si.pz-vbc.UPF` (3s, 3p) in place of H, 12 Ry, `nbnd = 12`, `degauss = 0.05`, `angle1(1) = 60.0`, 4 x 4 x 4, where `C3` mixes the three p; (d) a helix, below | one diagonalisation at the starting density (`Calculation.starting_density`, `fixed_density_states(conv_thr=1e-10)`), on the wedge and on the whole grid. The starting density has the moments by construction and is invariant under the group (an existing fast test asserts 1e-12). Then once at SCF level on (a): the wedge run's density, both k-sets diagonalised at it | measured by the review probe by hand: 2e-10 on (a) and (a2), 1.5e-11 on (c). Through the new code: the same |
| V4g | the wrong rules of V4 must miss, each by its measured factor | (a), (a2), (c) | five wrong rules, switched by a private argument as `_time_reversed` is today | measured (section 3): (o) no completion misses the `m`-resolved `n` of (c) by 2.9e-1 of 0.87 and is not seen on (a) or (a2) beyond 2.6e-6 in `x`; (i) 0.383 of `\|x\|` on (a) (1.08e-1 of 2.825e-1; 9.4e-2 on (a2)); (ii) 0.707 of `\|x\|` (2.00e-1; 1.73e-1); (iii) the whole `\|x\|` on (a), and the whole `s_z` on (a2) (2.79e-1) and on (c) (1.65e-1); on planar (a) it is not seen on the diagonal blocks; (iv) `D^l` replaced by 1: 2.9e-1 on (c) |
| V5 | the PDOS of a spiral is the PDOS of its supercell: per site and per `l`, the total, the up and down curves along `z`, and the `"local"` curves (the supercell with `spin_axis="local"`, stage 3b under `nosym`) | `h2-chain-*`, then `o2-chain-*-us`, then PAW (`O.pz-kjpaw.UPF`, with the spiral's `becsum` turned onto each cell as `notes/incompat/spiral-forces-harness/identity.py` does) | the recipe of `tests/regression/test_spiral_supercell.py`: the spiral's SCF, both cells diagonalised once at one density (`unfold_spiral_density`, `fixed_density_states(conv_thr=1e-10)`), `project_states` on both with a Gaussian of 0.01 Ry, in the window. Per atom of the supercell the curve equals the spiral's; the total is `N` times it (assert it: a spinor's weights sum to one) | 1e-7 relative, the eigensolver's floor |
| V5p | on a planar spiral the up and down curves along `z` are equal, and the `"local"` curves are not | the spirals of V5 | from the same runs. "Majority minus minority, integrated, is the Löwdin moment" holds by the definition of the axis: a consistency check, not evidence. Every committed spiral input is planar, so at SCF level an exchange of up and down is invisible; V1 and (a2), (c) of V4 cover it | equal to about 1e-8 |
| V6 | a fully relativistic dataset at `soc_scale = 0`: the up/down PDOS of the spiral is the supercell's in the same j-averaged basis; and how much the `j`-resolved PDOS of the supercell differs from cell to cell | `nii-chain-spiral.in` / `nii-chain-4cell.in` (the supercell at `soc_scale = 0`) | as V5, in the window. The supercell side builds the up/down set by hand with the run's own j-resolved datasets, `build_atomic_projectors(..., calc._spinor_overlap, noncolin=True, spinor_basis="updown")`, since a plain `lspinorb` run projects on `\|l j m_j>`. Then `run_pdos` on the supercell as it is, and the spread over the four nickel atoms per `m_j` column and per `j` shell | identity 1e-7. The spreads are **not known**: the `j` shell sum is expected at the floor on this planar spiral and the `m_j` columns above it; both are measured and recorded (D6) |
| V7 | the site angular momenta of an ultrasoft and a PAW spiral are the supercell's, turned onto each cell | `o2-chain-*-us`, PAW | the runs of V5, `angular_momenta` on both. `<S>` of the atom in cell `j` is the spiral's turned by `-q.R_j` about `z` (I24 measured 2.1e-10 on the norm-conserving NiI chain, the opposite turn missing by 0.69). Arm that must miss: the orbitals and `S` of the other sphere (rows exchanged). `<L>` is a forced zero on these planar chains: recorded, not counted | 1e-7 |
| V8 | stage 3b with symmetry: the four components on the magnetic wedge give the whole-grid result | fcc nickel without spin-orbit coupling, the moment along `(1,1,1)` (the cell of the measured `conj(U)` comment at `projections.py:281`), which has operations with `t_rev` | one diagonalisation at one density on the wedge and the whole grid | floor; the arm without the `t_rev` conjugation must miss in `s_x`, `s_y`. Not run by anyone yet |
| V9 | the stored position: an atom moved by one lattice vector along `q` leaves `components="spin"` unchanged | `h2-chain-spiral.in`, one atom from `z` to `z - 1` (crystal) | random states, no SCF | round-off; the folded position misses by `\|1 - e^{i q.R}\| = 1.41` of `\|x\|` at `q = b3/4` |
| V10 | `run_pdos(grid=G)` on a spiral builds the doubled basis on the new grid | `h-chain-spiral.in`, `G = (1, 1, 8)` | at a frozen density, against a system built with `K_POINTS G` and diagonalised at the same density | floor |
| V11 | two modules, one moment: under `nosym`, on a dataset without `j`, the Löwdin moment of `components="spin"` turned by `-q.tau_a` equals `2 <S>` of `angular_momenta` | `h2-chain-spiral.in`, `o2-chain-spiral-us.in` | random states and weights. Two orbital builds, and it pins the frame | round-off |

**Cell (d) of V4, to be built by the executor.** It is the one cell with `m` mixing, a
nonzero `q.f` and an operation that is not its own inverse, the two things section 2.3
leaves to the derivation. Three silicon atoms (`Si.pz-vbc.UPF`, 12 Ry) on a `3_1` helix
in a hexagonal cell (`ibrav = 4`), at `(x, 0, 0)`, `(0, x, 1/3)`, `(-x, -x, 2/3)` in
crystal coordinates with `x` about 0.2, `q = (0, 0, 1/4)`, `angle1 = 60`, the same
`angle2` on the three atoms, a 3 x 3 x 4 grid. Its group for the spiral should be the
three screws. Before using it, measure three things and write them in its header: the
number of operations kept, the wedge count against the whole grid, and what the
no-completion arm (o) reads. If (o) is at the floor there, hidden operations close the
wedge and the cell proves nothing; then say so in the record and keep the derivation as
the stated basis. Nothing about this cell is measured.

Where they run. V1, V2, V3, V9, V10 (if it fits) and V11 are fast, here, through
`py1.sh`. V4 is a harness on D22 (20 s and 31 s for the zigzag pair here, with
compilation), and V5 to V8 and the NiI cell go to D22 as harness scripts under
`notes/incompat/pdos-spiral-soc-harness/`, through `slot.sh` (the `remote-runs` skill and
`notes/incompat/workflow/d22-recipe-t3.md`). The NiI supercell does not fit the 4 GB cap
of this workstation.

The timing deliverable. `pw.x` has no spiral. Elk has the spiral PDOS (`dos.f90`,
`spinsprl`), so the pair is Elk's `task 10` on the chain of
`tests/data/qe/h-chain-spiral-elk.in` against `get_pdos` on the same chain, single core,
by the `reference-timing` skill, in `PERFORMANCE.md`. The numbers of the two codes are
not compared: an APW muffin-tin weight is not a Löwdin weight.

---

## 7. Tests

**Fast, `tests/unit/test_spiral_projections.py`** (new, `pytestmark = pytest.mark.unit`,
`jax.clear_caches()` in an autouse fixture, calculations behind `lru_cache(maxsize=2)`).
The rule of `lift-a-refusal` section 5 puts an identity above about five seconds in the
slow set, so each of these is timed, and the oxygen parameters are marked slow if they do
not fit. The hydrogen pair stays fast.

- F1 `test_a_spiral_state_projects_as_its_supercell_embedding[h2 | o2-us | o2-paw]`
  x `kind in ("ortho-atomic", "atomic")`: V1, with its four arms asserted to miss.
- F2 `test_a_zero_spiral_projects_as_the_plain_noncollinear_run`: V2.
- F3 `test_blocks_and_a_host_store_give_the_whole_build`: V3, with the block count.
- F4a `test_the_scalar_table_is_the_collinear_table_on_each_spin_half`: construction
  only. The `"scalar"` table equals the collinear table of the scalar channels on each
  spin half and has no entry between the halves. This kills the mutant `"scalar"`
  replaced by `"rotate"` without a diagonalisation.
- F5 `test_the_z_axis_of_the_components_is_the_split`: D8.
- F6 `test_the_labels_of_a_relativistic_spiral_follow_the_orbitals`: `averaged_spinor_channels`
  against the columns of `atomic_orbitals` on `nii-chain-spiral.in` (construction only,
  no states); on a dataset with no `j` against `_spinor_projection_channels`; and on the
  two dojo files against `_spinor_projection_channels` on the `average_pp` datasets with
  `lspinorb = False`.
- F7 `test_what_a_spiral_projection_still_refuses`: `|l j m_j>` columns, a fixed axis
  with a transverse part (and that `+z` and `-z` pass), a spin off-diagonal `qq_so` set by
  hand, a KPM trace refused before it reaches `atomic_orbitals` (S9), and one positive
  assertion that random states on a band path under `nosym` project (D11).
- F8 `test_a_lattice_vector_along_q_does_not_move_the_components`: V9.
- F9 `test_a_denser_grid_builds_both_spheres`: V10, if one fixed-density diagonalisation
  of the hydrogen chain fits; slow otherwise.
- F10 `test_the_moment_of_the_components_is_twice_the_site_spin`: V11.

**The wedge is slow.** V4 on (a) took 20 s and 31 s here with compilation, and (c) 8.5 s
and 7.1 s. It goes to the slow file unless a cheaper cell is measured under the bound of
the `test-runs` skill. A cheaper cell keeps an odd division along `x` or `y`: on
2 x 2 x n every point is its own image under `C2z`, `m_x` and `m_y`, the wedge is the
whole grid, and the test is a null. Assert `nk_wedge < nk_full`.

**Tests that pin today's refusals and must change** (all fast):
- `tests/unit/test_spiral_symmetry.py:254-290`,
  `test_the_consumers_master_lifted_refuse_a_symmetrised_spiral`: lines 270, 272 and 278
  pin S5, S2 and S1. They become positive calls (or the test is renamed and keeps only
  the `lspinorb` refusal at 288).
- `tests/unit/test_sibling_refusals.py:537`: pins "ultrasoft or PAW spin spiral" of S4.
  It keeps the fully relativistic case.
- `tests/unit/test_spiral_hubbard_augmented.py` and any test matching "DFT\+U on an
  ultrasoft or PAW spin spiral needs an overlap": the message keeps these words.
- `tests/unit/test_calculator.py`'s facade test (no computation in a `get_*`): `get_pdos`
  gains no code.

**Slow, written and marked, never run by the executor; listed for the user:**
- `tests/regression/test_spiral_pdos.py` (new, `[regression, slow]`): V4 with V4g on (a),
  (a2), (c) and, if it proves something, (d); V4 at SCF level on (a); V5 on the three
  chains; V5p; V7.
- `tests/regression/test_spiral_supercell.py`: one more test for V6 on the NiI pair,
  beside the angular momenta test at line 212.
- `tests/regression/test_noncollinear_pdos.py`: V8.
- `tests/regression/test_spiral_symmetry.py`: nothing new; it is listed because its cells
  are the ones V4 runs on.

Each slow test's number is first measured by a harness script that does the same
computation on D22, and the test's tolerance is that number with its margin stated.

---

## 8. Record entries

- **`PLAN.md` P203**, in section 3 after P202, in the form of P193 or P198: the header
  with the date, the branch, the files and the tests; why; what was missing; the two
  measured tables of section 3; V1 to V11 with the measured numbers and a control column;
  "Still refused, by name" (D10, and whatever a stage left); the tests, fast and slow for
  the user; the timing; which of the five deliverables are not done. Append the dated
  correction to P69 (section 1.3).
- **`.claude/rules/scope.md`**, the spiral bullet. Replace "Also refused for a spiral:
  the structure factors (...), and every atomic projection, with and without symmetry, so
  the PDOS (...)" by: the structure factors stay; "the atomic projections of a spiral run
  since P203: each spinor component on the orbitals of its own sphere, `S` on that sphere
  for an ultrasoft or PAW dataset (exact because `S` is diagonal in spin), the up/down
  PDOS along the rotation axis as `projwfc.x` prints for the supercell, and along the
  moment of each site with `spin_axis = 'local'`, in the frame turned by `q.tau` at the
  stored position of the atom. The wedge completes with `D^l` alone on the diagonal
  blocks and with no phase on the cross block in that frame. A fully relativistic
  dataset is projected on the j-averaged up/down set of `wfcU`; `|l j m_j>` columns and a
  fixed transverse laboratory axis are refused, since neither is the same in every
  cell." And in the first list of that bullet say "with symmetry" for DFT+U, `lspinorb`
  and the explicit k-list (section 1.3), and drop the site angular momenta from it if
  stage 4 landed. Check with `grep -n P203 .claude/rules/scope.md`.
- **`notes/INCOMPATIBILITIES.md`**: no `### I<n>` entry names the spiral PDOS (grep). Add
  dated lines to "Closed since the notes were written": under I24 (the site angular
  momenta of a spiral: ultrasoft, PAW, symmetry and a streamed store, stage 4), under I50
  (the site angular momenta and the projections no longer keep `nosym`), and one new line
  for the atomic projections of a spiral with the P number and this record.
- **`OPEN.md`**: no open item names the spiral PDOS (grep). Add nothing unless a stage
  stops short; then one item with the measured miss.
- **`notes/AUDIT-2026-11-20c.md` #18**: append to its fix log "the refusal the guide was
  corrected to describe is lifted by P203", with the commit.
- **`README.md`**: the PDOS bullet (line 192) gains one sentence on spirals and
  `spin_axis`, and the spiral bullet (line 419) one clause. The feature table's row for
  the projected DOS (line 815): the `Elk` tick for a spiral PDOS is `dos.f90`'s
  `spinsprl` branch (`reference-source` agent, or the path in section 2.2); `QE` has no
  spiral.
- **Notebook**: extend `notebooks/12_spin_spirals.ipynb` with one cell and one figure,
  the PDOS of the hydrogen chain along `z` (up equal to down) and along the local moment
  (split), with the `.md` export. Under ten minutes.
- **`PERFORMANCE.md`**: the Elk pair of section 6.
- **Stale text**: section 1.3.
- **This file**: replace "expected" by the measured numbers, and add the fix log at the
  end.
- **`docs/guide/`**: not edited by the executor while the guide agents run. Section 9 is
  the text; the coordinator applies it.

---

## 9. Guide text for the coordinator to apply

**Do not apply any of this until the stages of section 5 are merged.** Today every
projection of a spiral still gives an error, and the guide is right as it stands.

Written for the state after stages 1 to 5. If a stage did not land, its sentence is not
applied. Everything in square brackets is filled or confirmed from the record of the
implementation: the bracketed numbers that are already given were measured by hand in the
two probes, not through the code that will ship. `spirals.md` has the shape
of 2026-11-27 (a visible Limits note, the folded tables, the folded numbers); `dos.md`
and `spin-orbit.md` are older pages with one Limits note.

**`docs/guide/spirals.md`, the first Limits note.** Replace the bullet "**No projected
density of states.** ..." by:

> - **The projected density of states.** It works for a spiral, with norm-conserving,
>   ultrasoft and PAW datasets. By default the up and down curves are along the rotation
>   axis $z$. On a planar spiral these two curves are equal. With `spin_axis="local"` each
>   atom is resolved along its own moment, and this shows the exchange splitting.

In the bullet "**When you need `nosym`.**", take "and the site angular momenta" out of the
list.

**`docs/guide/spirals.md`, the table "The SCF of a spiral".** In the row "Symmetry with an
ultrasoft or PAW dataset, DFT+U, ...", take "or the site angular momenta" out.

**`docs/guide/spirals.md`, the table "Other quantities".** Replace the row "The projected
density of states | Error, also with `nosym` | ..." by these rows:

> | The projected density of states, `get_pdos()` | Works | Each spinor component is projected on the atomic orbitals of its own sphere, $\mathbf k + \mathbf q/2$ or $\mathbf k - \mathbf q/2$. On an ultrasoft or PAW dataset the overlap $S$ is also taken on that sphere. The result is the projected density of states of the supercell, for the atom of every cell. |
> | The spin axis of the projected density of states | $z$ by default, or `spin_axis="local"` | The default gives the up and down curves along the rotation axis $z$. This is what `projwfc.x` prints for the supercell, and what Elk prints by default. On a planar spiral the two curves are equal. With `spin_axis="local"` each atom is resolved along its own moment, in the frame that turns with $\mathbf q$. An atom with a moment below 1e-3 keeps $z$. |
> | A fixed spin axis with a part across $z$ | Error | The weight along a fixed transverse axis is not the same in every cell, because the moment turns from one cell to the next. |
> | The projected density of states with symmetry | Works | It is for a norm-conserving dataset without DFT+U, because the other cases need `nosym` for the SCF. It gives the same result as `nosym`. |
> | The projected density of states with a fully relativistic dataset at `soc_scale = 0` | Works, resolved by spin | Each shell has one radial function, the average of its $j = l + 1/2$ and $j = l - 1/2$ functions that DFT+U also uses. The curves are resolved by $l$, $m$ and spin. The weight of one state on an $|l\,j\,m_j\rangle$ orbital is not the same in every cell of a spiral, so asking for it gives an error. [This row is for a norm-conserving dataset. For a fully relativistic ultrasoft dataset write "Works" only if the record says that its overlap is diagonal in spin at `soc_scale = 0`; otherwise "Error", with the measured value.] |
> | The projected density of states by KPM, `get_kpm_pdos()` | Error | The KPM traces are not written for the two spheres of a spiral. |
> | The site angular momenta, `get_angular_momenta()` | Works | Also with an ultrasoft or PAW dataset, with symmetry and with the states in host memory. A fully relativistic ultrasoft or PAW dataset gives an error. |

**`docs/guide/spirals.md`, "What we checked, and the numbers".** Add:

> The projected density of states of a spiral is the one of its supercell. We checked
> it on the hydrogen chain and on the oxygen chain with ultrasoft and PAW datasets, at
> $\mathbf q = \mathbf b_3/4$ against the cell with four periods. A state of the spiral
> written in the supercell has the same weight on every orbital to [1e-16]. The curves of
> the two runs agree to [number]. With symmetry the weights agree with the whole k-mesh
> to [2e-10] on a zigzag hydrogen chain and to [1.5e-11] on an fcc cell with a $p$ shell.
> A wrong rule for the spin misses there by [38 to 100] per cent of the transverse weight.

**`docs/guide/dos.md`, after the sentence "For a spin-orbit run, the channels are
resolved by $j$ and $m_j$ instead of $m$."** (line 160). Add:

> For a noncollinear run without spin-orbit coupling there are two curves per
> channel, up and down along $z$. With `get_pdos(spin_axis="local")` each atom is
> resolved along its own moment instead, and `pdos.spin_axes` holds these directions.
> This is the choice for a spin spiral and for a magnet whose moments are not parallel.
> `pdos.select(j=..., mj=...)` picks the channels of a spin-orbit run.

**`docs/guide/dos.md`, the Limits note, the paragraph at lines 495 to 497.** Replace it
by:

> A spin-orbit run has no $m$-resolved charges, and `charges.charges_lm` is `None`.
> A noncollinear run without spin-orbit coupling has them, for each spin. The charges
> per atom and per $l$, `charges.charges`, are there in both cases.

and add to the same note:

> A spin spiral works, see the limits of the spiral page. For a spin-orbit run
> `spin_axis` must stay `"z"`, because an $|l\,j\,m_j\rangle$ column has no spin axis.
> The files that `write_pdos` writes for a spin-orbit run have the names of `projwfc.x`,
> for example `..._wfc#2(p_j1.5)`.

**`docs/guide/spin-orbit.md`, lines 184 to 187.** Replace "A norm-conserving spin spiral
works, and each spinor component is projected on the atomic orbitals of its own sphere.
An ultrasoft or PAW spiral gives an error." by:

> A spin spiral works, also with an ultrasoft or PAW dataset, with symmetry and with
> the states in host memory. Each spinor component is projected on the atomic orbitals
> of its own sphere. A fully relativistic ultrasoft or PAW spiral gives an error.

---

## 10. The review

The plan at `17797cf3` was reviewed by a Fable agent on 2026-11-27, with the plan file
and the decisive sources by path, before any code. It ran three probes
(`pdos-spiral-soc-harness/probe_wedge.py`, section 3).

**What it confirmed.** By derivation and by its runs: the splice; that `|c_up|^2` and
`|c_dn|^2` are the same in every cell; the sense `e^{-i q.R}` of the cross block; that
`x_a` is the same in every cell; the wedge rule of section 2.3, sign and factor of the
stage 3 phase included (2e-10, and 1.5e-11 with a p shell); that the inverse-image
convention of `build_projection_symmetry` puts no phase back (derived, not told apart by
a run); the spiral branch of `_symmetrise_axial`; that the starting density is a valid
route for the wedge identity; that `(n +- a.s)/2` stays non-negative after the group
average; that `at_rows` gives a block what `atomic_orbitals` needs; that `norm-atomic` is
rightly left out of the supercell identity and `atomic` rightly in; the formula of D6 and
its 5/9; the column order of the two dojo files; what `partialdos_nc` and Elk's `dos.f90`
print.

**What it changed.**

1. *The validation of the wedge.* On the cells the first draft named, the acceptance
   check of stage 2 passed with no symmetry table at all (measured: the raw wedge sum on
   the zigzag chain is right to 2e-10). The oxygen form of the zigzag chain tests no `m`
   mixing, and the hydrogen fcc cell is exact with no table. V4 now runs on the planar
   and the conical zigzag chain and on an fcc cell with a p shell, with five wrong rules
   and their measured misses, and stage 2's acceptance is F4a and the harness, not the
   diagonal blocks of the planar chain.
2. *The forecast of V6.* "The `j`-resolved PDOS differs from cell to cell, not small" was
   unsupported: the `m_j`-summed `j` curve depends on the spin direction only through
   `Tr(L_i rho_i)`, which vanishes on a planar spiral after the k sum. D6 and V6 now ask
   for both spreads and promise neither.
3. *An energy window* for every curve comparison, since `nbnd` states of the spiral and
   `N nbnd` of the supercell are not the same set near the top.
4. *The fast test of the wedge was a null or too slow.* The fallback grid 2 x 2 x 4 has
   no reduction, and the full one costs 20 s and 31 s. The wedge moved to the slow file,
   and F4a was added.
5. *The stored position* in the turning phase, with test F8 (V9).
6. *One density* for the SCF-level wedge check and for the tetrahedra, not two SCFs.
7. *The angular momenta checks were residues.* `<L>` is a forced zero on every cell of V4
   and V7. The `<S>` checks got arms that must miss.
8. *An overclaim of section 3.* The embedding does not show that `S` is applied. F1 got
   the `S = 1` and other-sphere arms.
9. *The labels* are built from `_spinor_channels`'s own list, not by a second walk; the
   `wfc` numbering was decided; the pairing of `_spinor_channels` against `average_pp` on
   a file with two p shells was recorded.
10. *Memory*: `per_k` doubled for a spiral's block.
11. *Tests in place of sentences*: the grid (V10), the band path (F7), the block count
    (V3). A new two-module identity (V11).
12. *The conditions* of the planar up-equals-down statement (section 2.2).

**What it decided** (open conventions, the project's rule since 2026-10-10): the `wfc` of
an averaged label; the floor of the local axis stays 1e-3, absolute; a vector along `+-z`
is accepted on a spiral; the refusal of `|l j m_j>` columns on a spiral stays; O6, S9 and
O9 stay out of P203, named as the KPM machine's and Wannier's.

**The reviewer's source readings that entered this file** were rechecked by grep after
the review, and held: `PW/src/gen_at_dj.f90:149-154` (the first `j = l - 1/2` of that
`l`), the 3P and 4P pairs of `Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF` (`PP_RELWFC.3` to
`.6`), `scf/driver.py:3052-3073` (`qq_so` built for every noncollinear augmented run), and
the invariance of the starting density (`tests/unit/test_spiral_symmetry.py:154`, 1e-12).
Its other readings (`partialdos.f90:330-334`, Elk's one `su2` before the k loop, the
padding of `k_chunks`) are the reviewer's and were not rechecked.

**What nobody verified.** The spreads of V6 on the NiI supercell. The `t_rev` conjugation
of V8. Cell (d). The `S = 1` and other-sphere arms of F1. `atomic` in the embedding.
Whether `qq_so` of a fully relativistic ultrasoft dataset is diagonal in spin at
`soc_scale = 0`. Every SCF-level number.

---

## 11. Rules for the executor

- **Start from a branch that has this file**: `worktree-agent-affdfc5f69980062b`, or
  master once it is merged there. Master has moved since `b33b91b1` (P202 changed
  `scope.md`), so merge master first. **Every line number in this file is of `b33b91b1`**:
  grep the function name or the error text, do not trust the number.
- This is a lift of refusals, so the `lift-a-refusal` skill is the procedure (it is in
  the main checkout and in the Skill tool, not in a worktree at `b33b91b1`). Its steps 1
  and 2 are this file. Steps 3 to 8 are yours. Two of them are easy to skip: each new
  test must fail with the change reverted (check in a worktree of `b33b91b1`), and the
  wiring is mutated (the splice taken from the wrong rows, the up and down halves
  exchanged, the `"scalar"` table replaced by `"rotate"`, the phase dropped, the position
  folded) with each mutant shown to die in a fast test. Physics code and test bounds
  written by Opus are read a second time by Fable before the record is written.
- Read `CLAUDE.md`, `.claude/rules/scope.md`, `.claude/skills/trap-check/traps.md` first.
  Run the `trap-check` skill on the diff of each stage. The traps that bind here:
  "a wedge sum completes only for a quantity linear in a covariant per-k object" (rotate
  amplitudes, then square), "a caller-built k-set is a `for_spin` boundary" (a spinor's
  weights sum to one; the supercell's single point and the spiral's four must give
  `N` times the total DOS, assert it), rule D4 (the window of section 6), "a check whose
  null result cannot be told from a pass" and "a method that could not have returned a
  surprise proves nothing" (the planar zigzag chain's diagonal blocks, a 2 x 2 x n grid,
  `<L>` on these cells), "a confirming number counts only if the alternative would have
  read differently" (the up and down curves along `z` of a planar spiral are equal under
  any cross-block rule), `np.asarray` on a differentiated path (the orbital build is on
  the DFT+U force path; the splice stays in `jnp`), no dtype literal.
- This workstation: one Python at a time through `py1.sh`, 4 GB, `PYTHONPATH=<worktree>`
  for any script, print `defuqumat.__file__` once. SCF harnesses go to D22.
- Slow tests are written and marked and never run. No push, no merge.
- Methods on Opus or Fable, the model passed explicitly to every agent.

---

## 12. Questions for the user

One at a time, each a pick list. The plan runs with the first option of each until the
user answers.

1. **The default spin axis of the PDOS of a spiral.**
   - `"z"`: what `projwfc.x` gives for the supercell and Elk by default; on a planar
     spiral the two curves are equal.
   - `"local"` for a spiral: shows the exchange splitting at once; differs from both
     codes.
   - `"z"`, and the result says when the two curves are equal by symmetry.
2. **The frame of `ProjectedDOS.spin_axes` for a spiral.**
   - The frame turned by `q.tau`: the same in every cell, and the frame of the input's
     `angle1`, `angle2`.
   - The laboratory frame of the home cell: what `get_angular_momenta` returns today.
   - Both, as two fields.
3. **A fat-band door, `get_band_projections`.**
   - Not now: `atomic_projections` stays the way in.
   - A phase of its own, later, with its five deliverables.
   - In P203, as a thin addition.
4. **The KPM PDOS of a spiral and of a spinor on an ultrasoft or PAW dataset.**
   - Leave both refused, with the guide rows; P203 then reports "the PDOS by
     diagonalisation".
   - Schedule the spinor overlap `S^{-1/2}` only.
   - Schedule both as the next phases.

---

## 13. Fix log: the execution, 2026-11-27 (`PLAN.md` P203)

Executed on branch `worktree-agent-a88d8f4e31392a5fd` from master `b8f15400` (with `ff9956c1`
an ancestor). The numbers below replace every "expected" of sections 5 to 7; the full table is
`PLAN.md` P203, and every log is in `pdos-spiral-soc-harness/` (`identities.py`, `tetrahedra.py`,
`fatbands.py`, `mutate.py`, `runall.sh`, `runmore.sh`, and their `.log` files; the NiI run was on
D22, its log copied as `relativistic-nii.log`).

**The user's answers to section 12** (2026-11-27), which override the defaults of sections 4 and 9:
`spin_axis = 'local'` is the default of a spiral (D3 and D8 now read: `'local'` on a spiral, `'z'`
on every other noncollinear run without spin-orbit coupling, so no validated default moved);
`ProjectedDOS.spin_axes` is in the laboratory frame of the home cell (the reduction stays in the
turned frame, only the reported axes turn, by `-2 pi q . tau`); the fat bands are in P203
(`get_band_projections`, D11 reversed); the two KPM items are scheduled (`OPEN.md` Part XXXVI).

**What landed, stage by stage.** Stages 1 to 5 as written, with three changes. (a) The
symmetrised components of a non-spiral noncollinear run (stage 3b with symmetry) are refused and
not measured: V8 was not run, so `spin_axis != 'z'` needs `nosym` (and a k-set not halved by time
reversal) on such a run. (b) `|l j m_j>` columns on a spiral have no input that asks for them (the
spiral is always projected on the averaged set), so the refusal of D6 is "not offered", with the
measured spread in the docstring and the guide. (c) The fully relativistic ultrasoft spiral: its
`qq_so` spin off-diagonal block is exactly 0 at `soc_scale = 0` (`O.rel-pbe-n-rrkjus_psl`, as
P184 found on Co and Ni), so its PDOS runs (V6 on the oxygen chain, 2.1e-10); its site angular
momenta stay refused, since they would be built on `|l j m_j>`.

**Corrections to this plan's forecasts.**
- V5p, "up equal to down along `z` on a planar spiral, about 1e-8": measured 1.3e-2 of 12
  states/Ry (US) and 2.8e-3 (PAW). The converged oxygen spiral has a small `m_z` (7.1e-5 against
  `m_perp` 0.24), so the condition of section 2.2 (`m_z = 0` everywhere) does not hold for the SCF
  state, and the local axes have a `z` part of 2e-4 to 3e-4.
- The tetrahedra of stage 2's acceptance: not an identity per orbital on a wedge, for any run.
  Rule D4 on the planar zigzag chain (multiplets averaged: 1.4 to 1.6e-8) and the mesh on the
  helix (no degeneracy; the whole grid with the group average at every point gives the wedge to
  2.0e-9). The same miss on a nonmagnetic collinear chain (1.08 of 46). Totals and orbital sums
  agree (4e-10, 1.4e-8).
- `h2-chain-spiral.in` is nonmagnetic at its SCF without U (`|m_perp|` 4e-7), so V5 and V7 at
  SCF level rest on the oxygen chains; the hydrogen chain stays the cheap cell for the identities
  on random states.
- Cell (d) proves something: no completion misses by 0.108 in `n` there, `D^l = 1` by 0.144,
  and the rule holds to 2.2e-10. Its group is the identity and the two screws.
- V6: both spreads above the floor. Per `m_j` column 2.06 of 27.9 states/Ry, per `j` shell
  1.5e-3 (NiI); the shell spread is 1400 times smaller and not zero, which the small `m_z` of
  the SCF state allows.
- The iodine of NiI: `|M_a|` 1.48e-2 electrons, a decade above the floor.

**What is not done**: the Elk timing of section 6; V8; a fat-band notebook. The KPM items are
scheduled.

**Review fixes, 2026-11-27.** A second-model review found no physics defect; its eight findings
were refusals, test bounds and text, fixed on this branch with the numbers in `PLAN.md` P203's
paragraph of the same name. In short: the path of a symmetrised spiral (`get_bands`,
`get_band_projections`, both refused before) is solved under `nosym`
(`nscf.spiral_path_calculation`), equal to the `nosym` input along `z` to 0.0 and along `local`
to 5.6e-11 (axes 5.2e-10), refused by name where `nosym` moves the FFT box (zigzag at 15 Ry,
(30, 30, 30) against (30, 30, 25)), and acting only where the spin space group is in use; the slow wedge test's window is now the harness's (six
times the system's `degauss`), where the helix reads 4.08e-9 and 4.40e-9 against 1.37e-8 and
1.92e-8 in the old window; the fast fat-band tests compare every band with the projections of
the route's own states, and kill the mutants "up and down exchanged" and "axis replaced by
`z`"; V6 on the relativistic ultrasoft O2 chain is a slow test; the refusal of section 13 (a)
is narrowed to a group average or a reduced k-set, so a fixed axis on the band path of a
symmetric non-spiral magnet runs, and V8 stays refused; `write_pdos` names a non-`z` axis in its
header and no longer raises on the total file of a noncollinear run without spin-orbit coupling
(`partialdos_nc`'s `dos pdosup pdosdw`); `project_states('z', axes)` with axes off `+z` is
refused. New slow tests, not run: `test_spiral_pdos.py::test_the_fat_bands_of_a_symmetrised_spiral_are_the_whole_grid_s`,
`test_spiral_supercell.py::test_the_relativistic_spiral_pdos_is_the_supercell_s`.

**Review fixes, second round, 2026-11-27.** A Fable read of the first round found the narrowed
guard's hole: a wedge given as an explicit list of equal weights (the zigzag magnet with the
group `{E, T m_y}`, 4 of 8 points) is not seen by `is_reduced`, and a PDOS along `y` on it was
wrong by 9.8e-4 in `s_y` per orbital. `project_states` now refuses a non-`z` axis on a non-spiral
run with symmetry unless the k-set is known whole. Also: a `calculation = 'bands'` input of a
symmetric spiral now takes the route of section 13's review fixes; the box refusal without a
calculation names the dense box only; `read_pdos_file` reads a header with an axis note. Numbers
in `PLAN.md` P203.
