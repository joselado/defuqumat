# lelfield x spin-orbit coupling (I14, I15, I85 leftover): done for a norm-conserving dataset without a magnetization

**The cell.** `tests/data/qe/se-trigonal-soc-lelfield.in`: trigonal selenium of
`se-trigonal-soc.in` (SG15 `Se.rel-pbe-nc-sg15`, fully relativistic and norm-conserving, three atoms,
18 occupied spinor bands, `ecutwfc = 20`, `nosym`, `noinv`), the field along the c axis (`gdir = 3`;
`a3` and `b3` are both along z, so the gate on `a_gdir` holds), strings of `nppstr = 4` at the four
transverse points `(kx, ky)` in `{0, 1/2}^2` (16 k-points), `nberrycyc = 3`, `mixing_beta = 0.5`,
`conv_thr = 1e-13`. The field is `efield` along `gdir` with an explicit list, the form of the I103
and I85 references; the brief named `efield_cart`, whose automatic-grid form (`l3dstring`) was not
used, a choice of this session. That form now refuses with the coupling (below).
The crystal is chiral and not polar (point group 32, D3): the twofold axes perpendicular to c forbid
`P_z`, so `el_pol(0) = 0` and `E(E)` is even in the field, and the threefold screw makes the three z
forces equal, so with `pw.x`'s net-force removal they are zero. Both are residues. The evidence is
`el_pol` under the field, the totals, and the in-plane forces, which move by 1e-3 Ry/bohr with the
field.

**Why `conv_thr = 1e-13`.** At 1e-11 the `el_pol` that `pw.x` prints still moves by 8e-5 between its
last two iterations (0.47369 to 0.47377) and its 0.002 total by 3e-8 Ry against the 1e-13 run. At
1e-13 the move is 1.3e-5 (0.001) and 3.0e-6 (0.002). The references and the input are at 1e-13, and
so is this code's run.

## 1. Against `pw.x` 7.5

`pw.x` 7.5, serial, this workstation, `OMP_NUM_THREADS=1`, the `pw_electric` chain (`efield = 0` from
random states, then 0.001 from it, then 0.002 from that, `startingwfc` and `startingpot = 'file'`),
`notes/incompat/lelfield-soc-harness/qe_chain.sh`, 48, 43 and 46 s. References:
`reference.out.se-trigonal-soc-lelfield-zero`, `reference.out.se-trigonal-soc-lelfield`,
`reference.out.se-trigonal-soc-lelfield-2`. This code on the same chain
(`lelfield-soc-harness/dq.py pwx`, log `dq-pwx.log`, one sample, the SCF being deterministic):

| | this code | `pw.x` | difference |
|---|---|---|---|
| total at E = 0 | -56.68473311831 | -56.68473312 | 1.7e-9 Ry |
| total at 0.001 | -56.76439758547 | -56.76439758 | 5.5e-9 Ry |
| `el_pol` at 0.001 | 0.4737660449 | 0.4737663935 | 3.5e-7 |
| total at 0.002 | -56.84453714493 | -56.84453714 | 4.9e-9 Ry |
| `el_pol` at 0.002 | 0.9507332028 | 0.9507323878 | 8.2e-7 |
| `ion_pol` | 79.4277155789 | 79.427715578904852 | exact |
| forces at 0.001 (autodiff) | | | 4.5e-8 Ry/bohr in plane, 8.5e-8 along z (a residue) |
| `el_pol` at E = 0 (a residue) | 9.1e-7 | 4.8e-8 | 8.6e-7 |

The differences are those `check_refs.py` prints reading the references with the slow tests' own
calls (`check_refs.log`).

Iterations 13, 9, 9 here against 12, 8, 8 in `pw.x`. `pw.x` prints the total to 8 decimals, and its own
`el_pol` moves by 1.3e-5 and 3.0e-6 in its last iteration, so every difference is below the size of
the reference. The forces are 0.014 Ry/bohr in plane, and the field moves the in-plane components by
1.0e-3 per 0.001 Ry a.u. (`pw.x`'s `F_y` on atom 1 is 0, 0.00101434 and 0.00202718 at 0, 0.001 and
0.002), so the agreement of 8.5e-8 is a statement about the field's response through the spin-orbit
Hamiltonian, not about the zero-field forces alone.

## 2. The identities

**The enthalpy's Hellmann-Feynman statement** (`dq-fields4.log`): `E(0.001) - E(0)` with the ions'
linear term `-E ion_pol` removed is -2.367515811e-4 Ry, and `-int_0^0.001 el_pol dE` by Simpson on
0, 0.0005 and 0.001 (exact for `chi E + chi3 E^3`) is -2.367520579e-4: **4.8e-10 Ry** apart. The
interval starts at zero on purpose: `E(E)` is even here (the twofold axes forbid `P_z`), so a
central difference about zero is zero whatever the operator does. It holds only if the field
operator is the derivative of the energy the run minimises, on the spin-orbit spinor.

**The dielectric constant against the Sternheimer route.** `eps_zz = 1 + 4 pi chi/Omega` with
`chi = (el_pol(E) - el_pol(-E))/2E` (each sign from the zero-field state; `el_pol` and `efield` carry
the same `sqrt 2`, so it cancels), against `dielectric_tensor` (`get_dielectric_tensor`'s route,
`screening = 'full'`, `threshold = 1e-12`, `tr2 = 1e-16`) on the same k-points as an automatic
unshifted grid with no field (`dq.py stern`, which checks the two point sets are equal). Table by
`eps_table.py`, `eps_table.log`; 2x2x8 on D22 (`run-d22.sh`), the rest on this workstation.

**The brief expected the two to agree to the field's truncation. They do not, and the reason is
measured: the gap is the string discretization**, the finite difference in k that the Berry phase
takes along a string of `nppstr` points where Sternheimer takes the analytic `dH/dk`. The field's
own truncation is small and goes as `E^2`:

| 2x2 x N (the `pw.x` cell) | finite field | Sternheimer | gap |
|---|---|---|---|
| N = 4, E = 0.001 / 0.0005 / 0.00025 | 11.787844 / 11.778888 / 11.776671 | 18.794986 | |
| N = 4, E -> 0 (Richardson on the last two) | 11.775933 | 18.794986 | 7.019 (37 %) |
| N = 8, E = 0.0005 (one field, no step in E) | 13.265826 | 14.733449 | 1.468 (10 %) |

On N = 4, `chi(E) - chi(E/2)` is 0.39336 and then 0.09733, a ratio of **4.04**, so the field's
truncation is `E^2` and is 1e-3 of `eps` at 0.001. The gap is 7.0 and does not move with `E`. From
N = 4 to 8 it falls 4.8 times (local exponent 2.3), and the two routes approach each other from
both sides, Sternheimer from 18.8 to 14.7 (the k-mesh along c, which both share) and the finite
field from 11.8 to 13.3.

To follow the gap further on a cheap cell, the same crystal on the `kx = ky = 0` column alone
(1x1xN, one string; a different self-consistent problem, total -56.376 against -56.685 Ry, so its
`eps_zz` is 7.36 and not a physical number), `E = 0.0002` and 0.0001:

| 1x1 x N | finite field (E = 0.0002) | Sternheimer | gap | gap N^2 |
|---|---|---|---|---|
| 4 | 6.929751 | 7.372361 | 0.44261 (6.0 %) | 7.08 |
| 8 | 7.231868 | 7.357579 | 0.12571 (1.7 %) | 8.05 |
| 12 | 7.304314 | 7.357336 | 0.05302 (0.72 %) | 7.64 |
| 16 | 7.331432 | 7.357384 | 0.02595 (0.35 %) | 6.64 |

The gap falls **17 times from N = 4 to 16**, local exponents 1.8, 2.1 and 2.5, so roughly as `1/N^2`
and no extrapolation in N is made from it. Sternheimer moves by 2.4e-4 from N = 8 to 12 and by 5e-5
from 12 to 16. On the
column the field step is at the noise of `el_pol` (`eps(0.0002) - eps(0.0001)` is +3e-5, +1e-4,
-2.5e-4 and +1.9e-4, changing sign), so no Richardson step in `E` is taken there and the field term
is a bound of about 3e-4.

What this identity is evidence for, and what not. It shares nothing with the Berry-phase code (no
strings, no duals, the linear response of the Sternheimer stack on the spinor), and it closes as the
strings are refined, to 0.35 % at N = 16. That residual is about a third of what the coupling does
to `el_pol` on the `pw.x` cell (0.9 %, the control below), so the identity is evidence that the field
on a spin-orbit spinor is the response the Sternheimer stack computes, and not by itself evidence for
the coupling's share of it. The spin-orbit-specific evidence is the `pw.x` comparison with the
control.

## 3. The control

The same chain at `soc_scale = 0` (`System.with_soc_scale(0)`: the coupling's part of `dvan_so`
switched off, the spinor, the dataset, the k-points and the gate's path unchanged; `dq-control.log`):
`el_pol` at 0.001 is 0.4693607660, **4.4e-3** from `pw.x`'s 0.4737663935, where the coupled run agrees
to 3.5e-7, so a run without the coupling would have failed the check by four orders of magnitude.
The total moves by 5.25e-3 Ry (the coupling's energy on this cell). The agreement is therefore about
the spin-orbit run and not about a spinor that happens to give the same polarization.

## 4. The code that builds the string overlap, read for an assumption about spin-orbit coupling

None. On a norm-conserving dataset `S` is the identity and `BerryFieldSetup.augmented` is false, so
`augmented_neighbours` returns `(u, plus, minus)` and `M+ = <u_k|u_{k+dk}>` is the plain sum over the
`2 npwx` spinor coefficients (`_overlaps` on the joined components), with one Miller gather applied to
both components (`_gathered`, `npol = 2`). That is `c_phase_field`'s `noncolin` branch line by line
(`aux0`, `aux0_2` and one `ZGEMM` each). `nocc = NINT(nelec)` and `spin_factor = 1` are the spinor's,
with or without the coupling. The operator `BerryTerm` is added to `SpinorHamiltonian._applied` on the
whole spinor, beside the nonlocal term that carries `deeq` (`dvan_so`), and shares nothing with it.
In QE, every `lspinorb` line of `c_phase_field.f90`, `h_epsi_her_set.f90` and
`h_epsi_her_apply.f90` (the allocations at `c_phase_field:191` and `h_epsi_her_set:143-144`, the
`transform_qq_so` calls, the `q_dk_so`/`q_dkp_so`/`qq_so` sandwiches and the deallocation) sits inside
an `IF (okvan)` block, and `forces_bp_efield.f90` is `forces_us_efield`, which `forces.f90:245` calls
only `IF (okvan)`; read line by line for this record. They are the ultrasoft cross term's 2x2 spin
blocks. On a norm-conserving dataset the coupling enters the Hamiltonian only, and the gate needed
nothing but narrowing.

## What changed

`require_a_berry_field_regime` (`defuqumat/scf/berryfield.py`): the reason "nspin = 4 with spin-orbit
coupling" is now "nspin = 4 with spin-orbit coupling **and a magnetization**", and the augmented
reason names spin-orbit coupling and `q_dk_so` when the run has it. The module docstring's **Spin**
paragraph says where the coupling lives and what still refuses. `build_system` refuses `efield_cart`
on an automatic grid with the coupling, and `BerryFieldSetup.spin_orbit` makes the streamed walk and
the chunked force refuse a host store with it.

## What still refuses, each with a fast test (`tests/unit/test_berryfield.py`)

- An ultrasoft or PAW spinor with spin-orbit coupling: the cross term `q_ij(dk)` with its 2x2 spin
  blocks (`q_dk_so`) is not measured (`test_an_augmented_spinor_with_spin_orbit_coupling_is_refused`,
  fired on a real `O.rel-pbe-n-rrkjus_psl.1.0.0` calculation). It was already refused by the
  augmented guard at `nspin = 4`; the message now names the coupling.
- A spinor with both spin-orbit coupling and a magnetization
  (`test_a_spinor_with_spin_orbit_coupling_and_a_magnetization_is_refused`). Each half was checked
  against `pw.x` without the other (the magnetized hydrogen chain of I85 without the coupling, trigonal
  selenium here without a magnetization). It is the same code, and it stays refused because no number
  was measured for the pair. This is the conservative choice of this session, not a missing term.
- Everything the gate refused before: `nspin = 2` with unequal channels, smearing, DFT+U, `tefield`
  together, gamma-only storage, an oblique `a_gdir`.

- `efield_cart` on an automatic grid with the coupling (`pw.x`'s `l3dstring` form), refused in
  `build_system` (`defuqumat/system/builder.py`, beside `_require_an_orthogonal_axis`), with the
  message naming what was measured: the `efield`/`gdir` form on explicit strings along c
  (`test_efield_cart_on_an_automatic_grid_with_spin_orbit_coupling_is_refused`, no SCF: the same grid
  builds for a spinor without the coupling, so the refusal is the coupling's).
- A streamed store (`wfc_store = 'stream'`) with the coupling, refused in the streamed walk
  (`BerryFieldSetup._host_chunks`, which `host_term` and the string phases of a host store go
  through) and in the chunked force (`forces/chunked.py:walks_chunks`), with the message naming the
  whole store in memory as what was measured (`test_a_streamed_store_with_spin_orbit_coupling_is_refused`,
  no SCF: zero host states on a real one-atom `Se.rel-pbe-nc-sg15` calculation, all three refuse, and
  the same states on the device pass `walks_chunks`). `BerryFieldSetup.spin_orbit` carries
  `system.lspinorb` for it. On a CPU the default store is the device one, which is what the
  measured run used; on an accelerator in `'memory'` mode the default is the stream, so a run there
  needs `wfc_store = 'device'`, and the guide says so.

Both run the same string code as the measured run, and both were measured on the `nspin = 1` Si8
chain only (I56, I57). They are refused because the guard is narrowed to what was measured (the
coordinator's decision of 2026-11-27, after this item was first accepted), not for a missing term.

The admission test is `test_a_norm_conserving_spinor_with_spin_orbit_coupling_is_built` (a real
one-atom `Se.rel-pbe-nc-sg15` calculation: `nocc = 6`, `npol = 2`, `spin_factor = 1`, not augmented).

## Tests

Fast, `tests/unit/test_berryfield.py`: the five above (the old
`test_a_spinor_with_spin_orbit_coupling_is_refused` is replaced by them). Run on this workstation
under `py1.sh`, `-m 'not slow'`: `tests/unit/test_berryfield.py` 31 passed in 21.6 s (the new ones
3.8 s, 2.0 s and under 1 s; `unit-berryfield.log`); the other files that mention `lelfield` or the
field module (`test_input_sweep.py`, `test_ultracell_regimes.py`, `test_band_precision.py`,
`test_robust_mixing.py`, `test_sawtooth_response.py`, `test_tip_orbitals.py`, and the two slow
regression files, which deselect entirely and so check that they import) 370 passed, 2 skipped (the
`eval_infix` input of `test_input_sweep.py`, skipped before this change too), 42 deselected, 77 s;
`test_realtime.py` 20 passed, 11 deselected. For the guide edit and the new files in
`tests/data/qe/`: `test_check_guide.py`, `test_shapes_against_qe.py` (it globs `reference.out.*`),
`test_collinear_symmetry.py` and `test_symmetry.py` (they glob `tests/data/qe/*.in`), 33 passed,
160 deselected, 12.7 s.

After the two refusals of the automatic grid and the streamed store were added (the coordinator's
decision): `test_berryfield.py` with `test_check_guide.py`, 35 passed in 19.3 s (the two new ones
under 1 s each, no SCF; `unit-berryfield-2.log`); the files of the touched chunked force and the input
reader, `test_chunked_gradient.py`, `test_stream_chunk_views.py`, `test_response_route.py` and
`test_input_sweep.py`, 259 passed, 2 skipped (the same `eval_infix`), 1 deselected, 27.9 s
(`fast-touched.log`).

**For the integrator.** `I15.md` and `I85.md` cited the removed test
`test_a_spinor_with_spin_orbit_coupling_is_refused`; both now say what replaced it. The "What to remember" list of notebook 54
(`notebooks/54_finite_electric_field.md`, "An ultrasoft or PAW dataset, two spin channels and the
three-direction form (`efield_cart`) give an error") was already stale before this item (I14, I57,
I103) and is not touched here. The D22 run left the worktree `/l/ladovj1/w-lelfield-soc` (detached at
6167c003), the branch `nc-lelfield-soc` in `/l/ladovj1/defumat`, `/l/ladovj1/bundles/lelfield-soc.bundle`
and `/l/ladovj1/review/lelfield-soc/`. Another agent's job ran on D22 at the same time, so no timing
from there is quoted.

Slow, written and **not run** (the slow rule), `tests/regression/test_berryfield.py`, section "spin-orbit
coupling on a norm-conserving dataset": `test_spin_orbit_coupling_is_pw_x` (totals, `el_pol` at 1e-5,
`ion_pol`, forces at 1e-6), `test_twice_the_field_with_spin_orbit_coupling_is_pw_x`,
`test_the_spin_orbit_field_derivative_is_the_electronic_dipole` (1e-8 Ry) and
`test_the_check_tells_spin_orbit_coupling_from_its_absence` (the control, > 1e-3). The numbers they
assert are the harness's above, and `check_refs.py` reads the three references with the tests' own
calls (`read_qe_output(...).total_energy`, `.forces`, the dipole lines) against `dq-pwx.json`
(`check_refs.log`). The section was never timed as a whole: it is six SCFs (zero, 0.001, 0.002,
0.0005, and the control's two) of 25 to 35 s each on this workstation, plus one force and compilation.
`SOC_DIPOLE = 1e-5` sits below the 1.3e-5 by which `pw.x`'s own `el_pol` moves in its last iteration
at 0.001, and passes the measured 3.5e-7 by a factor of 30.

## User guide

`docs/guide/electric-field.md`, the "Limits" note, the `lelfield` paragraph: "Spin-orbit coupling
gives an error." is replaced by the norm-conserving admission and the refusal of the pair with a
magnetization, and then by the refusal of an automatic k-mesh with `efield_cart` and of a streamed
store with the coupling (with `wfc_store = 'device'` named for a GPU); the streamed-store sentence
says "without spin-orbit coupling"; the ultrasoft sentence says "a spinor (with or without
spin-orbit coupling)".

## README

The row "A finite electric field in a crystal, by the Berry phase" has no regime cell for spin; nothing
to edit (not edited here, by the brief).
