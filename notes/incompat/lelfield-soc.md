# lelfield x spin-orbit coupling (I14, I15, I85 leftover): done for a norm-conserving dataset without a magnetization

**The cell.** `tests/data/qe/se-trigonal-soc-lelfield.in`: trigonal selenium of
`se-trigonal-soc.in` (SG15 `Se.rel-pbe-nc-sg15`, fully relativistic and norm-conserving, three atoms,
18 occupied spinor bands, `ecutwfc = 20`, `nosym`, `noinv`), the field along the c axis (`gdir = 3`;
`a3` and `b3` are both along z, so the gate on `a_gdir` holds), strings of `nppstr = 4` at the four
transverse points `(kx, ky)` in `{0, 1/2}^2` (16 k-points), `nberrycyc = 3`, `mixing_beta = 0.5`,
`conv_thr = 1e-13`. The field is `efield` along `gdir` with an explicit list, the form of the I103
and I85 references; the brief named `efield_cart`, whose automatic-grid form (`l3dstring`) was not
used, a choice of this session (the I57 path is the same strings once the grid is written out).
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
| forces at 0.001 (autodiff) | | | 8.5e-8 Ry/bohr max |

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

**The dielectric constant against the Sternheimer route.** EPS_PLACEHOLDER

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
paragraph says where the coupling lives and what still refuses.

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

The admission test is `test_a_norm_conserving_spinor_with_spin_orbit_coupling_is_built` (a real
one-atom `Se.rel-pbe-nc-sg15` calculation: `nocc = 6`, `npol = 2`, `spin_factor = 1`, not augmented).

## Tests

Fast, `tests/unit/test_berryfield.py`: the three above (the old
`test_a_spinor_with_spin_orbit_coupling_is_refused` is replaced by them). FAST_PLACEHOLDER

Slow, written and **not run** (the slow rule), `tests/regression/test_berryfield.py`, section "spin-orbit
coupling on a norm-conserving dataset": `test_spin_orbit_coupling_is_pw_x` (totals, `el_pol` at 1e-5,
`ion_pol`, forces at 1e-6), `test_twice_the_field_with_spin_orbit_coupling_is_pw_x`,
`test_the_spin_orbit_field_derivative_is_the_electronic_dipole` (1e-8 Ry) and
`test_the_check_tells_spin_orbit_coupling_from_its_absence` (the control, > 1e-3). The numbers they
assert are the harness's above, and `check_refs.py` reads the three references with the tests' own
calls (`read_qe_output(...).total_energy`, `.forces`, the dipole lines) against `dq-pwx.json`
(`check_refs.log`). The section was never timed as a whole: it is seven SCFs (zero, 0.001, 0.002,
0.0005, and the control's two) of 25 to 35 s each on this workstation, plus one force and compilation.

## User guide

`docs/guide/electric-field.md`, the "Limits" note, the `lelfield` paragraph: "Spin-orbit coupling
gives an error." is replaced by the norm-conserving admission and the refusal of the pair with a
magnetization; the ultrasoft sentence says "a spinor (with or without spin-orbit coupling)".

## README

The row "A finite electric field in a crystal, by the Berry phase" has no regime cell for spin; nothing
to edit (not edited here, by the brief).
