# The PDOS of a spin spiral and of a spin-orbit run: inventory and plan (2026-11-27, branch `worktree-agent-affdfc5f69980062b` from `b33b91b1`)

**Status: inventory and plan only. Nothing in `defuqumat/` or `tests/` is changed.** The
user's request is "make pdos fully compatible with spirals and soc". The scope of this
branch was cut to the inventory and the plan (the coordinator's message of 2026-11-27:
"execution of the plan can be done by opus"). An agent that has only this file can carry
the plan out. `PLAN.md` P203 is reserved for it.

One thing is measured here, and only one: the projection of a spiral state against the
projection of the same state in its supercell, without an SCF, on three datasets
(section 3, harness `pdos-spiral-soc-harness/probe_embed.py`, log beside it). Every other
number in this file is tagged **expected** and has to be measured by the executor.

Sections: 1 inventory, 2 the physics, 3 what the probe measured, 4 decisions, 5 the
implementation by stage, 6 validation, 7 tests, 8 record entries, 9 guide text for the
coordinator, 10 the review, 11 rules for the executor.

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
| S8 | `scf/driver.py:4561` `at_kpoints` | a new k-list on a spiral's calculation | `workflows/nscf.py:606` already returns `None` for a spiral, so `run_pdos(grid=...)` builds a new `Calculation`. *Read, not run* | check in stage 1 |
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
| O6 | KPM PDOS and LDOS | norm-conserving: run on the whole grid. Ultrasoft or PAW spinor: `kpm/overlap.py:260-264` ("qq_so couples the two spin blocks of S ... only built and checked for a collinear run"); `get_kpm_ldos` stops for any augmented dataset at `kpm/dos.py:247` | unmeasured. It is the symmetrised overlap `S^{-1/2} H S^{-1/2}` of P171 for a spinor | stays, section 4 D10 |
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
each a phase of its own, and they are put to the coordinator in section 4 D10.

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
  up and down curves along `z` are equal at every energy. The default of both codes says
  nothing about the exchange splitting of a planar spiral. The curve that does is the one
  along the moment of each site.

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
`S q = q`. It is **not measured**. Validation V4 measures it against `nosym`, with three
guards that must miss.

---

## 3. What the probe measured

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

What this settles: the splice, the Löwdin orthonormalisation on each sphere, `S` on each
sphere for ultrasoft and PAW, the normalisation `1/N` per atom of the supercell, and the
sense in which the cross block turns. What it does not settle: anything with symmetry,
`norm-atomic` (decision D4), a fully relativistic dataset, and every SCF-level number.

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
splitting of a planar spiral. A fixed laboratory vector is **refused for a spiral** with
the reason of section 2.1 (not the same in every cell; Elk's `sqaxis` on a spiral prints
the first cell only). For an ordinary noncollinear run without spin-orbit coupling,
`"local"` and a vector both run (stage 3b), because the supercell side of the validation
needs them and a 120 degree antiferromagnet asks the same question. For `|l j m_j>`
columns any axis but `"z"` is a `ValueError`: a spin-angle function has no spin axis.

The local axis of an atom is the direction of its Löwdin moment from the same projection,
`M_a = sum_{k,n} wg sum_{p in a} (s_x, s_y, s_z)`. An atom with `|M_a|` below
`LOCAL_AXIS_FLOOR = 1e-3` electrons keeps `z`, and the result says which atoms did
(`ProjectedDOS.spin_axes`, with a warning that names them). The executor measures `|M_a|`
of the iodine of the NiI chain and of every atom of the validation cells, and moves the
floor only with that number written beside it.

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
`j`-resolved PDOS of the supercell differs from one cell to the next. The executor
measures that difference on the four nickel atoms of `nii-chain-4cell.in` (V6) and writes
it into the error text and the record. Asking for `|l j m_j>` columns on a spiral is
refused with that number. A fully relativistic **ultrasoft** dataset at `soc_scale = 0`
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
- **Two items have no measured reason and are not in this plan**: the KPM PDOS of a spinor
  on an ultrasoft or PAW dataset (O6) and the Wannier automatic projections of spinors
  (O9). Each is a phase of its own (a spinor `S^{-1/2}`, spinor trial functions). They are
  listed in the report for the user to schedule.

**D11. No fat-band door in P203.** The k-resolved array exists
(`atomic_projections`), and after stage 1 it runs for a spiral on a band path under
`nosym`. A door `get_band_projections` is a new feature with its five deliverables (a
guide section, a notebook, a README row, a timing). It is left as a question for the user,
with the note that it is then a thin addition.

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
  with `"DFT+U"`. No behaviour change there (the test
  `tests/unit/test_spiral_hubbard_augmented.py` must stay green).

`defuqumat/projwfc/channels.py`
- New function `averaged_spinor_channels(pseudos, structure)`: the up/down labels of the
  j-averaged set, by the **same walk** as `hubbard/projectors.py:_spinor_channels`: one
  shell per `l` at the position of its `j = l + 1/2` orbital (the `j = l - 1/2` partner is
  skipped), `wfc` the 1-based file index of that orbital, every `m` up then every `m`
  down, `s_z = +-0.5`, `j = None`. For a dataset with no `j` it must return exactly
  `_spinor_projection_channels(..., lspinorb=False)`. Assert both in a test.

`defuqumat/projwfc/projections.py`
- `calculation_channels(calculation)`: for a spiral with `lspinorb`, return
  `averaged_spinor_channels(...)`. Everything else as today.
- `atomic_orbitals(calc, kind)`: for a spiral, call `calc.require_spin_diagonal_overlap`,
  build with `spinor_basis="updown"` whatever `lspinorb` says, and return
  `jnp.concatenate([orbitals[:nk, :npwx], orbitals[nk:, npwx:]], axis=1)` with
  `nk = calc.system.kpoints.nk` and `npwx = calc.basis.planewaves.npwx`. Shape
  `(nk, 2 npwx, natomwfc)`, the shape of a state. Stays in `jnp`, no dtype literal.
  Assert that the column count equals `len(calculation_channels(calc))`.
- `atomic_projections`: remove the refusal at `:512-529` for `not use_symmetry` (keep it
  for a spiral with symmetry until stage 2). Remove `and not calculation.spiral` at
  `:586`. The `kramers` flag gets `and not calculation.spiral`. Nothing else: `one_kpoint`
  is unchanged, and `map_k` walks it as before.
- Module docstring: one paragraph on the spiral (section 2.1) and the memory line
  (unchanged: the spliced set is `nk x 2 npwx x natomwfc`, where the doubled build is
  `2 nk x 2 npwx x natomwfc` transient; in memory mode one block at a time).

`defuqumat/workflows/pdos.py`: nothing. `split_spin_columns` already takes up/down labels.

Acceptance (fast, section 7): F1 for the three datasets, F2, F3.
Also run once by hand and record: `get_pdos(grid=(1, 1, 8))` on `h-chain-spiral.in` (S8).

### Stage 2. The wedge, diagonal blocks

`defuqumat/projwfc/projections.py`
- `build_projection_symmetry(..., spin_rule: str = "rotate")`. `"rotate"` is today's
  `D^l x conj(U)`. `"scalar"` is for the spin space group: in the spinor loop
  `weight = 1.0 if sigma1 == sigma else 0.0`, `spins` is not built, and the function
  raises if the group has any `t_rev` or if any channel has `j`.
- `atomic_projections`: for a spiral with `use_symmetry and symmetrize`, build the table
  with `spin_rule="scalar"` from `calculation.symmetries` (the spin space group). Remove
  the rest of the refusal at `:512-529`.

Acceptance: F4 (diagonal part). The tetrahedra of a projected DOS on the spiral wedge go
through `_projection_tetrahedra` with `system.grid_symmetry()`; check that
`get_pdos(scheme="tetrahedra_opt")` on the zigzag wedge equals the `nosym` run to the
tolerance the plain DOS of that pair has (P155), and record it.

### Stage 3. The spin components and the local axis

`defuqumat/projwfc/projections.py`
- `ProjectionSymmetry.images(proj0) -> (nsym, natomwfc, nbnd)` complex: the `work` array
  that `apply` builds, returned. `apply` is rewritten on top of it with no change of
  result (bit-level on the existing tests).
- `atomic_projections(..., components: str = "weights")`. `"weights"` is today's return.
  `"spin"` returns `(4, nk, nproj, nbnd)` real, `(n, s_x, s_y, s_z)` per spatial orbital,
  `nproj = natomwfc / 2`. It needs up/down labels (`ValueError` otherwise). Per k-point:
  1. `proj0 = phase[:, None] * proj0` for a spiral, `phase[c] = exp(-i sigma_c pi q.tau_a)`
     with `sigma_c = +-1` for an up or down column, `q` and `tau` in crystal coordinates,
     built once on the host in `cell.precision.complex`. The sign is the one that makes
     `conj(c_up) c_dn` gain `e^{+2 pi i q.tau}` (section 2.1). F1 pins it against the
     supercell, with the other sign as its guard.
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
  `"z"`: `(n +- s_z)/2`. `"local"`: decision D3. A `(3,)` or `(nat, 3)` array: normalised,
  refused for a spiral. Host-side numpy; nothing here is differentiated.
- `project_states(..., spin_axis="z")`: `"z"` is today's path (D8). Otherwise
  `atomic_projections(components="spin")`, `resolve_spin_axis`, then `compute_pdos` with
  the two channels and `total_eigenvalues=eigenvalues`, exactly as the split path calls it.
- `run_pdos(..., spin_axis="z")` forwards it. `Calculator.get_pdos` forwards by name
  through `_defaults_for` (check that `spin_axis` is not swallowed; it is not a
  `SHARED_OPTIONS` entry, it is `run_pdos`'s own parameter).
- `ProjectedDOS` gains `spin_axis: str = "z"` and `spin_axes: np.ndarray | None = None`.
  For a spiral the docstring says the transverse components are in the frame turned by
  `q.tau` at the atom.

**Stage 3b, the same for an ordinary noncollinear run without spin-orbit coupling.**
Under `nosym` it is the same code with no phase. With symmetry the table is today's
`"rotate"` one and the `t_rev` conjugation of step 3 applies. Acceptance: V8. If V8 does
not pass, `spin_axis != "z"` with symmetry on a run that is not a spiral is refused with
the measured miss, and the `nosym` route stays.

Acceptance: F1 (cross block), F4 (all four components and the three guards), F5.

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
  `+q.tau_a`, the sense of section 2.1), averaged over the atoms each operation maps onto
  one another with no rotation and no sign, and turned back. The charge as today.

Acceptance: V7 and the angular-momentum half of F4.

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

Every tolerance below is **expected**. The executor replaces each with the measured
number, and a tolerance in a test is set from the measurement, not from this table.
Curves are compared as curves or as sums over degenerate blocks, never band by band:
states at `+k` and `-k` fold onto one supercell point and are degenerate (rule D4). The
exception is the embedding check, where the states are the same states on both sides.

| # | identity | cells | how | expected |
|---|---|---|---|---|
| V1 | a spiral state projects as its supercell embedding, band by band: `N \|c_sc\|^2 = \|c\|^2` for both spins and every cell; the turned cross block `x` equals the supercell's `conj(c_up) c_dn e^{2 pi i q.(tau + R)}` | the two-atom chains at `q = b3/4`: `h2-chain-*`, `o2-chain-*-us`, the same with `O.pz-kjpaw.UPF` | random states, no SCF (the probe, through the public `atomic_projections`) | 1e-15 measured on the amplitudes; guards miss by 3.1e-3 of 4.6e-3 (H) and 6.9e-3 of 4.5e-3 (O) |
| V2 | `q = 0` is the plain noncollinear run | `h2-chain-spiral.in` and `o2-chain-spiral-us.in` with `spiral_q(3) = 0.0`, against the same file without the three `spiral_q` values | the same random states on both (at `q = 0` the two spheres are the plain one, in the same order; assert it); all three `kind` | round-off, 1e-13 |
| V3 | the block walk and a host store give the whole build | `o2-chain-spiral-us.in` | `memory_mode="memory"`, `k_batch = 1`, the states as a numpy store, blocks forced to 1, 2 and 3 k-points (3 pads the last block) by setting `PROJECTOR_BLOCK_BYTES` | 1e-14 |
| V4 | the wedge of the spin space group gives the `nosym` result: `(n, s_x, s_y, s_z)` per orbital summed with the occupations, the PDOS along `"z"` and `"local"`, the Löwdin charges, `<L>` and `<S>` | (a) the zigzag hydrogen chain of `tests/unit/test_spiral_symmetry.py` (`ZIGZAG`: screw and glide with `q.f = pi/4`, the second atom leaves the home cell under the screw), 16 of 36 k; (b) the same cell with `O.pbe-hgh.UPF` and `nbnd = 16`, for `l = 1` times a nonsymmorphic operation; (c) fcc hydrogen (`FCC`, `C3v`, 20 of 64 k) | one diagonalisation at the starting density (`Calculation.starting_density`, `fixed_density_states(conv_thr=1e-10)`), on the wedge and on the whole grid. The starting density has the moments by construction, so no cell has to keep a moment through an SCF. Then once at SCF level on (a), on D22 | the eigensolver's floor, about 1e-8 in the weights |
| V4g | the guards of V4 must miss, each by a stated factor | (a) and (b) | three wrong rules, switched by a private argument as `_time_reversed` is today: (i) no turning-frame phase on the cross block; (ii) the phase with the other sign; (iii) the axial table `D^l x conj(U)` of an ordinary noncollinear run | (i), (ii): the transverse components and the `"local"` curves miss by a few per cent to tens of per cent (two of four operations carry a relative `pi/4`); (iii) the transverse moment collapses under the `C2` about `z`. The diagonal blocks must **not** tell (i) from (ii): state that, it is why the guard is on the cross block |
| V5 | the PDOS of a spiral is the PDOS of its supercell: per site and per `l`, the total, the up and down curves along `z`, and the `"local"` curves (the supercell with `spin_axis="local"`, stage 3b under `nosym`) | `h2-chain-*`, then `o2-chain-*-us`, then PAW (`O.pz-kjpaw.UPF`, with the spiral's `becsum` turned onto each cell as `notes/incompat/spiral-forces-harness/identity.py` does) | the recipe of `tests/regression/test_spiral_supercell.py`: the spiral's SCF, both cells diagonalised once at one density (`unfold_spiral_density`, `fixed_density_states(conv_thr=1e-10)`), `project_states` on both with a Gaussian of 0.01 Ry. Per atom of the supercell the curve equals the spiral's; the total is `N` times it | 1e-7 relative, the eigensolver's floor |
| V5p | on a planar spiral the up and down curves along `z` are equal, and the `"local"` curves are not | the spirals of V5 | from the same runs. Integrated to the Fermi level, majority minus minority of an atom is its Löwdin moment | equal to the SCF's own symmetry breaking, about 1e-8; the local splitting is of the order of the moment (0.16 on the hydrogen chain with U, unmeasured without) |
| V6 | a fully relativistic dataset at `soc_scale = 0`: the up/down PDOS of the spiral is the supercell's in the same j-averaged basis; and the `j`-resolved PDOS of the supercell differs from cell to cell | `nii-chain-spiral.in` / `nii-chain-4cell.in` (the supercell at `soc_scale = 0`) | as V5; the supercell side builds the up/down set by hand with `build_atomic_projectors(..., noncolin=True, spinor_basis="updown")`, since a plain `lspinorb` run projects on `\|l j m_j>`. Then `run_pdos` on the supercell as it is, and the spread of each `j` curve over the four nickel atoms | identity 1e-7; the spread is the measured reason of D6, expected of the order of the exchange splitting of the nickel `d` weight, not small |
| V7 | the site angular momenta of an ultrasoft and a PAW spiral are the supercell's, turned onto each cell | `o2-chain-*-us`, PAW | the runs of V5, `angular_momenta` on both. `<S>` of the atom in cell `j` is the spiral's turned by `-q.R_j` about `z` | 1e-7 |
| V8 | stage 3b with symmetry: the four components on the magnetic wedge give the `nosym` result | fcc nickel without spin-orbit coupling, the moment along `(1,1,1)` (the cell of the measured `conj(U)` comment at `projections.py:281`), which has operations with `t_rev` | one diagonalisation at the starting density on the wedge and the whole grid | floor; the guard without the `t_rev` conjugation must miss in `s_x`, `s_y` |

Where they run. V1, V2, V3 and the starting-density form of V4 on (a) are the fast test,
here, through `py1.sh`. Everything with an SCF, the oxygen and NiI cells of V4 to V7, and
V8 go to D22 as harness scripts under `notes/incompat/pdos-spiral-soc-harness/`, through
`slot.sh` (the `remote-runs` skill and `notes/incompat/workflow/d22-recipe-t3.md`). The
NiI supercell does not fit the 4 GB cap of this workstation.

The timing deliverable. `pw.x` has no spiral. Elk has the spiral PDOS (`dos.f90`,
`spinsprl`), so the pair is Elk's `task 10` on `tests/data/qe/h-chain-spiral-elk.in`'s
Elk input against `get_pdos` on the same chain, single core, by the `reference-timing`
skill, in `PERFORMANCE.md`. The numbers of the two codes are not compared: an APW
muffin-tin weight is not a Löwdin weight.

---

## 7. Tests

**Fast, `tests/unit/test_spiral_projections.py`** (new, `pytestmark = pytest.mark.unit`,
`jax.clear_caches()` in an autouse fixture, calculations behind `lru_cache(maxsize=2)`).
Budget: under a minute for the file; the probe took a few seconds per pair after the
import. If the oxygen pairs push it over, they move to the slow file and the hydrogen
pair stays.

- F1 `test_a_spiral_state_projects_as_its_supercell_embedding[h2 | o2-us | o2-paw]`
  x `kind in ("ortho-atomic", "atomic")`: V1, with the two guards asserted to miss by
  more than 10 per cent of the largest weight.
- F2 `test_a_zero_spiral_projects_as_the_plain_noncollinear_run`: V2.
- F3 `test_blocks_and_a_host_store_give_the_whole_build`: V3.
- F4 `test_the_wedge_of_the_spin_space_group_completes_the_projection`: V4 on (a) at the
  starting density, with V4g. `test_..._angular_momenta`: the same states through
  `angular_momenta`. If one diagonalisation of 36 k-points does not fit the budget, a
  2 x 2 x 4 grid is used, with its wedge count asserted.
- F5 `test_the_z_axis_of_the_components_is_the_split`: D8.
- F6 `test_the_labels_of_a_relativistic_spiral_follow_the_orbitals`: `averaged_spinor_channels`
  against the columns of `atomic_orbitals` on `nii-chain-spiral.in` (construction only,
  no states), and against `_spinor_projection_channels` on a dataset with no `j`.
- F7 `test_a_spiral_asks_for_j_columns_or_a_fixed_axis_and_is_refused`: the two
  refusals of D3 and D6, and that a KPM trace still refuses a spiral before it reaches
  `atomic_orbitals` (S9).

**Tests that pin today's refusals and must change** (all fast):
- `tests/unit/test_spiral_symmetry.py:254-290`,
  `test_the_consumers_master_lifted_refuse_a_symmetrised_spiral`: lines 270, 272 and 278
  pin S5, S2 and S1. They become positive calls (or the test is renamed and keeps only
  the `lspinorb` refusal at 288).
- `tests/unit/test_sibling_refusals.py:537`: pins "ultrasoft or PAW spin spiral" of S4.
- `tests/unit/test_spiral_hubbard_augmented.py` and any test matching "DFT\+U on an
  ultrasoft or PAW spin spiral needs an overlap": the message keeps these words.
- `tests/unit/test_calculator.py`'s facade test (no computation in a `get_*`): `get_pdos`
  gains no code.

**Slow, written and marked, never run by the executor; listed for the user:**
- `tests/regression/test_spiral_pdos.py` (new, `[regression, slow]`): V5 on the three
  chains, V5p, V7, V4 at SCF level on the zigzag chain, V4 (b) and (c).
- `tests/regression/test_spiral_supercell.py`: one more test for V6 on the NiI pair,
  beside the angular momenta test at line 212.
- `tests/regression/test_noncollinear_pdos.py`: V8.
- `tests/regression/test_spiral_symmetry.py`: nothing new; it is listed because its cells
  are the ones V4 runs on.

Each slow test's number is first measured by a harness script that does the same
computation on D22, and the test's tolerance is that number with its margin stated.

---

## 8. Record entries

- **`PLAN.md` P203**, in section 3 after P202, in the form of P195 to P201: the header
  with the branch, the files and the tests; the measured table of section 3; V1 to V8
  with the measured numbers; the guards with their misses; what stays refused (D10); the
  correction to P69 (section 1.3) appended to P69 with the date.
- **`.claude/rules/scope.md`**, the spiral bullet. Replace "Also refused for a spiral:
  the structure factors (...), and every atomic projection, with and without symmetry, so
  the PDOS (...)" by: the structure factors stay; "the atomic projections of a spiral run
  since P203: each spinor component on the orbitals of its own sphere, `S` on that sphere
  for an ultrasoft or PAW dataset (exact because `S` is diagonal in spin), the up/down
  PDOS along the rotation axis as `projwfc.x` prints for the supercell, and along the
  moment of each site with `spin_axis = 'local'`, in the frame turned by `q.tau`. The
  wedge completes with `D^l` alone on the diagonal blocks and with no phase on the cross
  block in that frame. A fully relativistic dataset is projected on the j-averaged
  up/down set; `|l j m_j>` columns and a fixed laboratory axis are refused, since neither
  is the same in every cell." And in the first list of that bullet say "with symmetry"
  for DFT+U, `lspinorb`, the explicit k-list (section 1.3), and drop the site angular
  momenta from it if stage 4 landed.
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
  `spin_axis`, and the spiral bullet (line 419) one clause. Check the feature table's row
  for the projected DOS: the `Elk` tick for a spiral PDOS is `dos.f90`'s `spinsprl`
  branch (`reference-source` agent, or the path in section 2.2); `QE` has no spiral.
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

Written for the state after stages 1 to 5. If a stage did not land, its sentence is not
applied. The numbers in brackets are filled from the record.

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
> | A fixed spin axis that is not $z$ | Error | The weight along a fixed transverse axis is not the same in every cell, because the moment turns from one cell to the next. |
> | The projected density of states with symmetry | Works | It is for a norm-conserving dataset without DFT+U, because the other cases need `nosym` for the SCF. It gives the same result as `nosym`. |
> | The projected density of states with a fully relativistic dataset at `soc_scale = 0` | Works, resolved by spin | The orbitals are the average of the two $j$ of each shell, and the curves are resolved by $l$, $m$ and spin. The $j$-resolved weight is not the same in every cell of a spiral [number], so asking for it gives an error. |
> | The site angular momenta, `get_angular_momenta()` | Works | Also with an ultrasoft or PAW dataset, with symmetry and with the states in host memory. A fully relativistic ultrasoft or PAW dataset gives an error. |

**`docs/guide/spirals.md`, "What we checked, and the numbers".** Add:

> The projected density of states of a spiral is the one of its supercell. We checked
> it on the hydrogen chain and on the oxygen chain with ultrasoft and PAW datasets, at
> $\mathbf q = \mathbf b_3/4$ against the cell with four periods. A state of the spiral
> written in the supercell has the same weight on every orbital to [1e-15]. The curves of
> the two runs agree to [number]. With symmetry the curves agree with `nosym` to
> [number].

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

*To be filled after the fable review of this plan.*

---

## 11. Rules for the executor

- This is a lift of refusals, so the `lift-a-refusal` skill is the procedure. Its steps 1
  and 2 are this file. Steps 3 to 8 are yours. Two of them are easy to skip: each new test
  must fail with the change reverted (check in a worktree of `b33b91b1`), and the wiring
  is mutated (the splice taken from the wrong rows, the up and down halves exchanged, the
  `"scalar"` table replaced by `"rotate"`, the phase dropped) with each mutant shown to
  die in a fast test. Physics code and test bounds written by Opus are read a second time
  by Fable before the record is written.
- Read `CLAUDE.md`, `.claude/rules/scope.md`, `.claude/skills/trap-check/traps.md` first.
  Run the `trap-check` skill on the diff of each stage. The traps that bind here:
  "a wedge sum completes only for a quantity linear in a covariant per-k object" (rotate
  amplitudes, then square), "a caller-built k-set is a `for_spin` boundary" (a spinor's
  weights sum to one; the supercell's single point and the spiral's four must give
  `N` times the total DOS, assert it), rule D4 (never compare the spiral and the
  supercell band by band outside the embedding check), "a check whose null result cannot
  be told from a pass" (every guard of V1, V4g and V8 is asserted to miss), "a confirming
  number counts only if the alternative would have read differently" (the up and down
  curves along `z` of a planar spiral are equal under any cross-block rule, so they
  confirm nothing about it), `np.asarray` on a differentiated path (the orbital build is
  on the DFT+U force path; the splice stays in `jnp`), no dtype literal.
- This workstation: one Python at a time through `py1.sh`, 4 GB, `PYTHONPATH=<worktree>`
  for any script, print `defuqumat.__file__` once. SCF harnesses go to D22.
- Slow tests are written and marked and never run. No push, no merge.
- Methods on Opus or Fable, the model passed explicitly to every agent.
