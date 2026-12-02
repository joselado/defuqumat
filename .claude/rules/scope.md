---
paths:
  - "defuqumat/**"
  - "tests/**"
  - "notebooks/**"
  - "docs/guide/**"
---

# Scope: what is implemented, and the rule that binds each piece

*Moved out of `CLAUDE.md` verbatim on 2026-10-08; it loads only when files matching the paths above are read. The text is binding exactly as it was.*

**What is in scope and implemented**, one line each. The binding rule is stated; the
validation numbers and the traps are in the named phase, and the user-facing refusals are
in the "Limits" notes of the user guide, `docs/guide/*.md`.

- **Ultrasoft and PAW** (P12): the two-grid split, the augmentation charge, the overlap
  operator, self-consistent `D_ij`, PAW's one-centre terms.
- **Gradient-corrected functionals** (P13): PBE, revPBE, PBEsol, on the plane-wave grid
  and on the PAW spheres. The functional comes from the pseudopotentials' headers unless
  `input_dft` overrides it, and **an unimplemented one is refused rather than silently
  replaced by LDA**.
- **Collinear spin** (P9): `nspin = 2` gives the density, potential, `becsum`, `D_ij`,
  eigenvalues and wavefunctions a leading channel axis. The occupation scheme decides how
  many Fermi levels there are — one shared, or one per channel when `tot_magnetization`
  constrains it. `occupations = 'fixed'` implements only the second, which is `pw.x`'s own
  rule (`input.f90:784-800`) and is enforced at input here in QE's order. A fixed
  occupation **cutting a degenerate multiplet** is recorded (`SCFResult.cut_gap`, the
  gap across each channel's cut) and warned about by name, never refused (P147): with
  the point group on, `sym_rho` averages the occupied member into the shell and, since
  P148, the ultrasoft `becsum` carries the same group average, so the energy, the density
  and the Newton-Krylov state are single-valued and both Jacobians converge there; what
  is not is everything band-resolved and the response (refused there), whose cure is a
  smearing. **`use_spinflip`** (P185, QE's `colin_mag = 2`) keeps the operations that
  are symmetries only with the two channels swapped; they live in
  `Symmetries.spin_flipped`, never in `t_rev` (they do not reverse `k` and do not turn
  an axial vector), so a reader that does not know the field sees an ordinary
  operation, and every channel symmetriser must swap (density, `becsum`, `ns`) or
  refuse. Only SCF, forces, stress, relax, bands, NSCF and DOS run with it. The rest refuse
  twice: in the `Calculator` wrapper and, first thing, in each entry point it delegates to
  (`require_no_spin_flip`); a new `get_*` outside `SPIN_FLIP_AWARE` calls it in its entry
  point, or `test_spin_flip_symmetry.py` fails.
- **Spin-orbit coupling** (P14): `noncolin` makes a wavefunction a two-component spinor of
  length `2 npwx`, so there is *one* Hamiltonian on a space twice as large rather than two
  Hamiltonians; `lspinorb` puts a fully-relativistic dataset's `j`-resolved projectors into
  it. Forces, stress and relaxation for this regime are P46, and they take `dvan_so` (the
  **bare** `D`, for the same reason the collinear branch takes `dion`) and `qq_so`.
- **Noncollinear magnetism, magnetic fields and spin spirals** (P17-P19;
  `defuqumat/scf/fields.py`, `scf/locals.py`). `sym_rho`
  rotates the magnetization as an **axial** vector. Fields: the *energy* is written down
  and the potential is `jax.grad` of it, with QE's five `add_bfield.f90` expressions as a
  test; **the field's energy is not in the reported total**, by QE's and Elk's shared
  convention, and is carried separately. Spirals (`spiral_q`, Elk's `vqlss`) put the up
  component at `k + q/2` and the down at `k - q/2`, each on its own sphere — the whole of
  the generalized Bloch theorem. An **ultrasoft or PAW** dataset runs too (P95, P96): the
  transverse block of the density pairs projectors at two different k-points, so its
  augmentation charge is the resident table displaced to `Q_ij(G - q)`, and that table is
  a function of `q` exactly as `|k ± q/2 + G|^2` and `vkb` are, so `dE/dq` rebuilds it
  rather than differentiating at a frozen one. Refused for a spiral: spin-orbit coupling
  switched on, permanently; and **with symmetry** an augmented dataset, DFT+U, `lspinorb`,
  an explicit k-list or a change of `q` (the spin space group that keeps `q` and the
  moments is used otherwise, P155, I50; corrected in P203, which also took the site
  angular momenta and the symmetrised projections off this list).
  DFT+U runs on a spiral under `nosym` (I28: its `wfcU` is built on both spheres, and
  `dE/dq` carries `E_U` through them, audit 2026-11-20b #1), on an ultrasoft or PAW one too
  since P184: `wfcU = O^{-1/2} S phi` with `S` on each component's own sphere, which is
  exact because `S` is diagonal in spin on a spiral (checked at setup), and the chunked
  `dE/dq` builds that `S` from the chunk's own `vkb` at the traced `q`. The force and the
  stress of an ultrasoft, PAW or DFT+U spiral run since P193, against the supercell at one
  density; **the stress keeps `q` fixed in lattice units** (a commensurate spiral is a
  magnetic supercell, which keeps its period under strain), so the strained displaced
  table is rebuilt at the strained `G` and `q`. Refused there: `norm-atomic` on an
  augmented spiral, a fully relativistic PAW spiral. The k-chunked walk and pools run them
  since P195 (`at_rows` takes the state rows and the doubled basis rows). Also refused for a spiral: the structure factors (the transverse
  moment is on the satellites `H -/+ q`, audit 2026-11-20c #8). **The atomic projections of a
  spiral run since P203** (`projwfc/projections.py:atomic_orbitals`): each spinor component
  on the orbitals of its own sphere, the up half of the set at `k + q/2` beside the down half
  at `k - q/2`, with `S` on that sphere for an ultrasoft or PAW dataset (exact because `S` is
  diagonal in spin, `Calculation.require_spin_diagonal_overlap`). **The PDOS of a spiral is
  resolved along the moment of each atom by default** (`spin_axis = 'local'`, the user's
  choice of 2026-11-27, which differs from `projwfc.x` on the supercell and from Elk, both
  along the rotation axis `z`; `'z'` and a `+-z` axis on request), from the four components
  `(n, s)` of each orbital, the transverse pair in the frame turned by `q . tau` at the
  **stored** position; `ProjectedDOS.spin_axes` is in the laboratory frame of the home cell.
  The wedge completes with `D^l` alone on each spin half (`spin_rule = 'scalar'`) and no
  phase on the turned cross block. A fully relativistic dataset at `soc_scale = 0` is
  projected on the j-averaged up/down set of `wfcU`. Refused: `|l j m_j>` columns and a
  fixed transverse laboratory axis (neither is the same in every cell), the site angular momenta of a fully relativistic ultrasoft
  or PAW spiral. The site angular momenta of an ultrasoft or PAW spiral, with symmetry and
  from a streamed store, also run since P203 (`<S>` permuted as a scalar in the turned frame).
  On a noncollinear run that is not a spiral, `spin_axis` other than `'z'` runs under `nosym`
  only: the completion of the transverse spin under the time-reversed operations of a
  magnetic group is not checked (V8 of the P203 plan, not run).
  A *tabulated* augmentation table takes `dE/dq` since P158 (I121): its extent is read
  on the host from the frozen wavevector, not from the traced `q`.
- **Carrying a spiral state to another `q`** (P216, `scf/spiral_transport.py`; the convention is
  `notes/spin-orbital/stage6/TRANSPORT.md`). The density of a spiral is in the turning frame and
  `becsum` and `ns` are laboratory values of the atom at its **stored** position, so a state
  carried from `q` to `q'` with each atom's turning-frame angle held takes two different phases:
  the transverse density times `F(r)`, a weighted average of `exp(+i dq.(r - tau_a - R))` over
  every atom and image (periodic for any `dq`, `|F| <= 1`, moves with the atoms), and
  `becsum[1] + i becsum[2]` and `ns[1]` times `exp(-i dq.tau_a)`, `ns[2]` the conjugate. A copy
  of the density is the frozen-`U` state and is not wrong; a copy of `becsum` and `ns` is wrong
  at zeroth order. **`starting_from` between two spirals at different `q` applies it**, at the
  same `q` (the checkpoint resume) nothing is touched, and a continuation that applies it drops
  a meta-GGA's `tau`. A checkpoint records `spiral_q`; one of another `q` is a seed carried by
  the transport, with no loop state and no mixer history (`checkpoint.written_at_another_q`), and
  a file without the key is a resume as before. The starting `ns` and `becsum` of a spiral are
  laid turned by `-2 pi q.x_a` (`Calculation._spiral_site_turn`), so they agree with the starting
  density. The wavefunctions do not cross. Two users: `run_spiral_scan(warm_start=True)`
  (6a, each point from the one before, with `ns_distance_from_start` on every point), and
  `frozen_spiral_landscape` (6b, one Harris iteration per `q'` at `diago_thr_init = 1e-10`, the
  SCF told an unreachable `conv_thr` so the total is the Harris-Weinert-Foulkes one; refused for
  a source under a field or a constraint and for the `'robust'` modes, whose totals are first
  order there). The frozen energies are right only where the moments are rigid; the measured
  ratios are in P216.
- **Spin-orbit coupling on a spiral, to first order** (P123, `workflows/spiral_soc.py`).
  The spiral runs on a fully-relativistic dataset at `soc_scale = 0`, the one form of the
  pair the reader admits, and the operator is `dvan_so(1) - dvan_so(0)`. It is the *same*
  matrix in every cell while the spins turn, so only its spin-diagonal part in the
  spiral's frame has an expectation value, and **the spiral Hamiltonian's own nonlocal
  contraction must not be reused for it**: that contraction turns `D` with the spins,
  which is right for the exchange field's part of `D` and wrong for the coupling. The
  energy is `n . V(q)`, linear in the axis and odd in `q`. Norm-conserving only.
- **Relaxing the spiral wavevector** (P21): `q` is a coordinate like an atomic position, so
  `dE/dq` is `jax.grad` at frozen wavefunctions and a frozen sphere (`forces/spiral.py`,
  `workflows/spiral.relax_spiral_q`), with the same BFGS
  handed the **reciprocal** cell as its metric. On a norm-conserving dataset only
  `|k ± q/2 + G|^2` and `vkb(k ± q/2)` carry `q`; on an augmented one (P96) three more terms
  do, and they are the displaced table `Q_ij(G - q)`, the orthonormality constraint, which
  is `<psi|S|psi> - 1` and therefore moves with `q` where `<psi|psi> - 1` does not, and
  PAW's one-centre energy. Two traps: the compiled gradient closes over its sphere and must
  be dropped on every `at_spiral_q`, and BFGS's initial inverse Hessian is out by two orders on a
  milli-Rydberg magnetic surface (`BFGSSettings.hessian_scale`). A magnetic field is
  refused — its energy is outside the reported total, so the state is stationary for a
  different functional. With DFT+U the Hubbard projectors on the shifted spheres also carry
  `q`, and a potential-only meta-GGA is refused (audit 2026-11-20b #1, #2, #13).
- **Forces, stress and both relaxations** (P15, P11, P29, P46). The default is `jax.grad`
  of the total energy at *frozen* wavefunctions, with the orthonormality constraint carried
  explicitly so ultrasoft's Pulay term falls out of the same gradient; QE's hand-derived
  expressions are transcribed **beside** them as the cross-check, never instead. A
  vc-relax is **two runs** — the relaxation in a frozen basis, then one more SCF from
  scratch — and the gap between their energies is the Pulay error, reported
  (`VCRelaxResult.pulay_error`) rather than left to be noticed.
  **Under a Hubbard U a relaxation carries `ns` from step to step** (P214), as `pw.x`'s
  `extrapolate_charge` leaves `rho%ns` alone: `starting_ns` seeds step 1 only, a resumed
  run starts from the checkpoint's, and each step carries `ns`,
  `ns_distance_from_start` and the orbital order in an `orbital_basis`. A vc-relax also
  hands it to its final SCF, as `pw.x` does (`read_ns` after `reset_gvectors`,
  `run_pwscf.f90:294-298`), and to a step with the basis rebuilt (`treinit_gvectors`), where
  `pw.x` restarts from `init_ns` (a deliberate difference, since `ns` does not live on the
  plane waves).
- **Phonons at `Gamma` by finite displacements** (P214, `workflows/finite_phonons.py`,
  `get_phonons(method='finite')`): central differences of the forces, one atom per orbit
  of the group the reference run applied, every displaced run under `nosym` on **the star
  of the reference's k-points under its group** (`System.without_symmetry`, `star_of`; the
  raw grid of a shifted mesh or a list sampled another crystal, P214's second read) and one
  FFT grid (`at_positions`), warm-started from the centre's density, `becsum` and `ns`,
  and refused when its `ns` moved past `max_ns_distance` (0.2); the centre is compared
  with the reference in `ns` and forces (1e-4 Ry/bohr) before any displaced run. The differences are of the forces **before `sumfor`**, so the sum rule is an
  option and not a construction. Analytic part only: no LO-TO term.
- **Berry curvature, Chern numbers, Z2, and the Berry-phase polarization** (P16, P47, P56).
  Everything is built from one primitive, `<u_mk|S|u_nk'>`, because a determinant of
  overlaps is blind to the mixing a degenerate eigensolver leaves (rule D4) *and* is an
  exact integer on any mesh. Z2 has two independent routes and running both where both
  apply is the check; where they disagree the parity one is the answer. **A degeneracy
  tolerance is a function of where the eigenvalues came from** (P149,
  `solvers/davidson.py:resolve_degeneracy_tol`): the Kubo per-band curvature, the optical
  conductivity, the shift current and SHG, the transport channel basis, the ultracell's cut
  and the SCF's cut-shell warning all take one `degeneracy_tol`, `None` resolving to the
  eigensolver's promise on the states the site reads (`max(5 ethr, 1e-10)` for a
  fixed-density solve, the 1e-5 empty-band floor on top for an SCF's states or an array of
  unknown provenance) and a number honoured as asked with a warning below that promise. At
  every default on the fixed-density route the resolved value is the site's old constant;
  what changed is the ultracell cut at a loose `states_conv_thr` and the transport channel
  basis on SCF states. The smooth kernel `gap/(gap^2 + eta^2)` lands nowhere beyond P148's
  subspace solve, on fable's arithmetic: at a solver-split pair it is a fiction the size of a
  real pair's contribution where the step's zero is the physical answer.
- **DFT+U** (P20, P62): `lda_plus_u_kind = 0` and Elk's other flavours, from the `HUBBARD`
  card, whose parameters are **in eV** and are converted at the input boundary. The energy
  is written down and `v_ns` is `jax.grad` of it; `v_hubbard` is transcribed as a test, and
  `force_hub` is *not* transcribed at all — it is `jax.grad` through moving projectors.
  **A collinear run holds an orbital order** (P209): the `p = 0` rows of even `k` and
  `(0,1,1)_0` of a `TENSOR_MOMENTS` card, and the pseudospin direction of an `OrbitalBasis`
  doublet (`Calculator.with_orbital_constraint`), as one penalty on `sum_s Tr(Gamma_s n_s)`
  added by the collinear branch of `hubbard_potential`, its energy outside the reported
  total. Refused: odd `k` with `p = 0`, spin-flip blocks, `nspin = 1`, a target the group
  in force does not keep (`require_kept_targets`), and with a held state the Newton solver,
  `'robust'` mixing, forces, stress, the ultracell, the transverse susceptibility, the
  real-time propagation and the exchange of the force theorem (`get_exchange`, before the
  SCF; the second read of P213).
- **The linear-response U** (P219, `workflows/hubbard_u.py`, `Calculator.get_hubbard_u`):
  Cococcioni and de Gironcoli's `U = (chi0^-1 - chi^-1)_II` in a diagonal supercell, the
  bare slope from `history[0]['hubbard_traces']` of a restart from the ground state at
  `diago_thr_init = 1e-10`, always in the mixing loop with `mixing_fixed_ns = 0` (the
  ground state keeps the input's choice; `require_a_first_iteration` guards it), fitted as
  the zero-shift slope of a cubic over the shifts alone (the first iteration of a metal is not
  linear at 0.1 eV), the screened one a straight line from the converged runs with
  the ground state as its zero, the matrices filled by translation and inverted with
  `hp.x`'s neutral background. **The response is that of the ground state without U**:
  the card's `U` become the marker 1e-8 eV, and `ALPHA` with a `U` above
  `ALPHA_MARKER_U` (1e-6 eV) or a `J0` is refused at the card (`BETA`, linear in `ns`, runs), since `pw.x`
  then freezes the Hubbard potential (`hub_pot_fix`) and this code does not. Each
  perturbed atom is a species of its own, guarded (`require_alone_in_its_orbit`). The
  same runs are written for `pw.x` and read back (`write_pw_inputs`, `read_pw_outputs`).
  Warned: the neutral background with one Hubbard site (a quarter of U). Refused: spinors,
  `use_spinflip`, non-diagonal supercells, a k-mesh that does not fold (any mesh at
  `(1, 1, 1)`), cards and `&system` variables the supercell does not know how to repeat.
- **Continuing one run from another** (P23, `defuqumat/scf/continuation.py` and
  `System.with_spin`): `run_scf(starting_from=result)` across a
  change of spin regime. A promotion is *decompose, decide what `m` should be, recompose*;
  the magnetization is **seeded** when the source has none, because nothing in the SCF
  breaks spin symmetry on its own. `with_spin` rebuilds the k-points rather than
  relabelling them.
- **Linear response** (P24 and its letters, P45): the velocity operator from one `jvp` of
  `H(k)`, the Sternheimer solve in place of a sum over states, and the dielectric constant,
  Born charges, phonons at `Gamma`, and the strain response on top. **The perturbations are
  gradients of code that already exists** rather than expressions derived a second time —
  `dv_of_drho` is one `jvp` of `v_of_rho`, `dvqpsi_us` one `jvp` through `at_positions`,
  `int3` one `jvp` of `newd`, `PAW_dpotential` one `jvp` of `onecenter`. A spinor
  without a magnetization runs the dielectric response, the Born charges, the strain
  response, since P192 (I3) the `Gamma` dynamical matrix, and since P202 the Raman tensors,
  the piezoelectric tensor and the electrostriction, the
  last on a norm-conserving dataset only and none of the three on a fully relativistic PAW
  one (`electrostriction.require_a_measured_spinor_third_derivative`). Since P229 the
  Raman tensors, the spectrum and the `Gamma` matrix of such a spinor walk the k axis in
  memory mode, as a scalar run does; a fully relativistic PAW spinor and a spinor metal keep
  the whole-k route (`phonon._spinor_walk_lacks`), and the electrostriction stays whole-k
  (`OPEN.md` Part XXXIV item 1). Still
  refused: noncollinear magnetism (a magnetized spinor), DFT+U, spin spirals, a potential-only meta-GGA, **a ground
  state converged under a magnetic field or a constrained moment** (the stack rebuilds
  its potential from the *input* field, which `reducebf` and the fixed-spin-moment
  scheme both make wrong), and — for
  `nspin = 2` — a **GGA** kernel (P70 covered the LDA; `dgcxc_spin` has its own thresholds
  and gates in a different routine) and the *assemblies* above the solve, which is the
  dynamical matrix and the two third derivatives. The strain response runs at `nspin = 2`
  for an LDA insulator, a fixed `tot_magnetization` magnet included, and on a nonmagnetic
  spinor since P191 (I10, I11); the elastic constants run there too except for a magnet
  (`tot_magnetization` not zero) and an antiferromagnet, and a smeared metal is refused for
  both. The antiferromagnet guard's tolerance is `max(1e-8, sqrt(conv_thr))` of the state's
  own stop (`SCFResult.conv_thr`), since a started moment leaves a residue of order
  `sqrt(conv_thr)`.
- **Third derivatives** (P26, P35, P36, P43): the Raman tensor, electrostriction, the
  elastic and elasto-optic constants, from one `jvp` of the second-order energy at frozen
  first-order wavefunctions — the 2n+1 theorem, which is P15's and P25's envelope argument
  one order up. `symtensor3`/`symmatrix3` are implemented at **any** rank. **An identity
  between two spin regimes is taken on one ground state** (P202): two SCFs of the same
  cell at `nspin = 1` and as a spinor stop at densities 2.6e-7 apart at `conv_thr = 1e-12`,
  and a third derivative is first order in that, so the scalar state is written as a
  spinor (each Kramers pair turned) rather than converged a second time.
- **Meta-GGA, potential-only** (P30-P32): `tb09` and `bj06` are potentials with no energy
  functional, so they invert the rule above — nothing is differentiated, the expression
  *is* `v_x`. The consequences are enforced rather than documented: `run_scf` warns that
  its total is not the value of anything it minimised, and every consumer of
  `forces/energy.py:energy_at` refuses. `tau` comes from the states and is **mixed with the
  density and converged on**, as `pw.x` does — `kin_g` is a field of `mix_type` carried
  under `IF (xclib_dft_is('meta'))` (`scf_mod.f90:320-326`, `:443-447`, `:368-375`) and
  `rho_ddot:828` adds `tauk_ddot`. It was neither until 2026-09-20, on a justification
  read off `mix_rho.f90`, the one file that does not mention `kin_r` because it works
  through those helpers; the repair takes `si2-tb09.in` from 10 iterations at 8.41e-10 to
  **8 at 1.53e-11**. **One factor is deliberately not QE's**: `kin_g` is stored
  `(up, down)` where `of_g` is `(total, magnetization)`, and `tauk_ddot`'s halving at
  `nspin = 2` gives an unpolarized two-channel run a quarter of what the identical
  one-channel run gets, so the term is written here on `(total, magnetization)` and the two
  regimes agree — at the price that an iteration count against `pw.x` for an **LSDA** meta
  run is not like-for-like. Energy-carrying meta-GGAs (TPSS, SCAN,
  M06L) are **not** in — their potential has a `dE/dtau` piece acting on the wavefunction.
  With a Hubbard U (P186, I124) `tb09`/`bj06` run collinear (`nspin` 1 and 2, NC and PAW): the
  Hubbard operator does not touch `tau`, so the check is identities, there being no `pw.x`
  counterpart; a spinor run and `lmbj` with a U stay refused, unmeasured.
- **The local mBJ** (P182, `input_dft = 'lmbj'`): Rauch, Marques and Botti's `c(r)`, a
  Gaussian average (3.78 bohr, one FFT pair) of `|grad n|/n` blended to the value giving
  `c = 1` below `n_th` (`rs = 5` bohr). Two rules bind it. **`c` is a field and `meta_c` is
  its cell mean**: `Potential.meta_c_field` and `SCFResult.meta_c_field` carry it, and
  anything that needs `c` per point reads the field, never the mean (the PAW one-centre
  terms take one `c`, so PAW is refused). **Below about 1e-4, centred on `n` = 1e-5, each
  channel's potential is blended into the clean tail's value, on its own `2 n_sigma`**
  (`mgga.hold_vacuum_potential`, the user's choice of 2026-11-18): a
  plane-wave density is a tail only down to a noise floor (about 1e-8), and the Becke-Johnson
  term tends to a positive constant there, so a cut at 1e-6 left a well and an evaluation down
  to 1e-9 a 3.3 Ry noise barrier; held, the vacuum is flat at the asymptote. The tail's value
  is one mean per face when the shell `1e-5 < n < 1e-4` is the two faces of one slab, and the
  cell mean otherwise, with a warning where separate pieces share it (audit 2026-11-20 #9,
  #10, #47, the user's choice of 2026-11-20); a slab whose faces differ has a step in the
  middle of its vacuum. A polarized `nspin = 2` run is admitted and not measured. `tb09`/`bj06`
  keep their 1e-6 cut, since a lower one made TB09's one-number average run away on a sheet. Parameter sets `'tb09'` (default; its bulk limit is TB09, an identity to 2.4e-14 Ry)
  and `'koller'` (the paper's). Refused: PAW, spinors, spirals, `nosource`, `mbj_c`, and every
  regime lifted for TB09 with one `c` (`xc/functional.py:refuse_local_meta`).
- **Van der Waals** (P27): Grimme's **D2** only, as a pair sum over the nuclei outside
  `v_of_rho`. The other four, which `pw.x` has (`set_vdw_corr` sets `ldftd3`, `ts_vdw`,
  `mbd_vdw`, `lxdm`, and `electrons.f90` computes each), are **refused by name** here; QE
  warns and runs with no correction only for a name it does not know — D3's `C6` has a
  coordination derivative of its own, and TS/MBD/XDM are functionals of the self-consistent
  density.
- **Optical spectra with excitons** (P37): the one place a **sum over states** earns its
  keep, because a spectrum needs `chi_0` as a matrix over `G` at every frequency where the
  Sternheimer stack gives a static operator. The Dyson equation is solved with a kernel
  from a registry; the bootstrap one is parameter-free.
- **The magnetism tail** (P48, P51-P66): site-resolved `<L>`/`<S>`/`<J>`, effective masses,
  the piezoelectric tensor, optical conductivity and the Kerr angle, Fermi-surface nesting,
  the shift current, second-harmonic generation, LO-TO splitting, magnetocrystalline
  anisotropy and the magnetic torque, structure factors, magnons, the orbital
  magnetization, STM images and vertical tunnelling transport. **The force theorem takes a
  Hubbard U since P221 (I131), as an opt-in only**: the caller passes the first leg's spinor
  `ns` (`ns = scf.ns`, the one-file route, checked by `checked_leg_ns`) and it is turned with
  the moment (`_turned_ns`), on a norm-conserving dataset with atomic projectors, `U` alone,
  `fll` and `nosym`. Nothing forwards `ns` on its own, because with a U the frozen `v_ns`
  misses the first-order response of `ns`, a gap of the order of the anisotropy (bct nickel,
  U = 3 eV: -27.2 against the relaxed +29.4 micro-eV in free energy; the band sum, the
  result's headline, reads +23.5). Refused by name: a U without `ns`, a first leg that is not
  noncollinear and free of the coupling, an `ns` transverse to the density's axis above
  `NS_TRANSVERSE_TOL`, `yukawa`, a collinear `ns`, ultrasoft or PAW, other projectors, a J, `J0`, `alpha`, `beta`, `amf`, a run
  without `nosym`, an orbital or tensor-moment constraint, and the torque, orientation-torque
  and first-order routes, which hand no `ns` over.
- **Running a calculation too large for one job** (P67): `defuqumat/sizing.py` budgets a
  run's peak before it starts, the SCF checkpoints, and a dynamical matrix can be built
  one atom's column at a time across jobs.
- **The `j`-resolved projected density of states** (P69): `projwfc.x` for a spinor band,
  resolved by `j` and `m_j` instead of by `m` — the regime every heavy-element run here
  advertises and had no orbital decomposition for.
- **The kernel polynomial method** (P167 to P171, P174, P204, P205, P206, P207, `defuqumat/kpm/`): the DOS,
  PDOS, LDOS, unfolding and conductivity from Chebyshev moments, with no bands. On an ultrasoft or
  PAW dataset the moments are of `S^(-1/2) H S^(-1/2)` (`kpm/overlap.py`), and only the total and
  projected DOS run there; the projected trace starts from `S^(-1/2) chi`, since `atomic_orbitals`
  is `chi = S phi` (P204). **A spinor takes `S^(-1/2)` of the whole `2 npwx` vector from its own
  `qq_so`, never from `projectors.qq`** (P205): one QR per k-point shared by the two components and
  a matrix of side `2 nkb`, with or without spin-orbit coupling, always unfolded. Refused by name:
  the LDOS, the unfolding and the conductivity of any augmented run; `spin_resolved` where `qq_so`
  couples the spins (read from `qq_so`, not from `lspinorb`, so `soc_scale = 0` runs), because
  `sigma` does not commute with `S` there; an `S` that is not positive definite; `gamma_only`.
  **A norm-conserving spin spiral runs since P206**: the recursion on the doubled state (up on
  the sphere of `k + q/2`, down on `k - q/2`) needs nothing new, the DOS runs with or without
  symmetry, the PDOS along `z` and, by default, along each atom's local moment taken from the
  SCF's own states (`workflows/pdos.py:local_axes`, the one computation `get_pdos` makes; a
  direct `run_kpm_pdos` passes `result=` or `axes=`), each curve the moments of the spinor
  start vector along `+-a` with P203's `q . tau` turn; the LDOS and the conductivity under
  `nosym` (the point vector on each component's own row, the velocity on `spiral_kcart`). The
  spiral refusal is per trace, an allowlist (`kpm/dos.py:SPIRAL_TRACES`), and the guard takes
  the trace name with no default. Refused on a spiral, by name: `spin_resolved` (the laboratory
  `Tr[sigma_x]` is zero at each k; the turned frame needs the two spheres aligned by Miller
  index), the unfolding, an ultrasoft or PAW spiral (`S^(-1/2)` on two spheres), a meta-GGA (not
  checked), the PDOS, LDOS and conductivity on a reduced k-set (a spiral
  is not moved to another k-set), a reduced k-set passed as `kpoints=` to a `nosym` spiral (its weights are right only
  for the spin space group), an axis other than `z` on a noncollinear run that is not a spiral
  (not measured); the conductivity with DFT+U as for every regime.
  **Under `lelfield` the traces carry the field's term `H_E`** (P207): `kpm_setup` rebuilds it
  from `result.wavefunctions` (`with_berry_terms`; `get_kpm_dos`, `get_kpm_pdos` and
  `get_kpm_ldos` pass `result`, a direct call without it is refused) and attaches it before the
  overlap is folded in, so an augmented run's operator is `S^(-1/2) (H + H_E) S^(-1/2)` on the
  unfolded apply. The DOS, the spin DOS, the PDOS and the LDOS run on every regime the SCF admits
  under a field: `nspin = 1` and `2` (one term per channel), the spinor with a magnetization or
  with spin-orbit coupling, ultrasoft and PAW at `nspin = 1`, and the norm-conserving spiral. At
  the fixed point `H + H_E = P H P + Q H Q`, so above the gap the curves are `H` in the space
  orthogonal to the polarized occupied states. The k-points are the run's own strings only:
  every `kpoints=` is refused, and so is a calculation on another k-set than the field setup's
  (`BerryFieldSetup.kcrystal`) or moved to another spiral `q` or cell (`spiral_q`, `length`);
  the strings need not be a whole grid, but strings of unequal weights are refused for the PDOS,
  the LDOS and the spin DOS. Refused under a field: the conductivity (the empty states of `Q H Q`
  are not polarized by the field and no reference exists) and the unfolding, each at its door.
- **The screened response and Born charges of a magnetic insulator** (P70): `nspin = 2`
  above `chi_0`. The LSDA kernel is **defined** to be zero at `|zeta| >= 1` (QE's
  `dmxc_lsda` does it on both branches), so what was refused as an analysis was a
  convention — and masking the *argument the derivative is taken at* is what works, where
  clipping the density leaves the primal singular and the tangent `0 * inf`.
- **Electron-phonon coupling at one `q`** (P132, `response/elph.py`): `ph.x`'s
  `electron_phonon = 'simple'`, the linewidth and `lambda` of each mode at a list of
  broadenings, on the metallic phonon at `q != 0` (which needed the two-sphere projector's
  weights at `k` and `k + q` apart, `wk` in the contraction, and one mixer per mode). `g`
  is the bare vector the right-hand side was built from plus the converged `dV_scf`, so
  nothing new is differentiated. Refused: a metal at `q = 0` (`ef_shift`), ultrasoft/PAW,
  spin, and the zone sum (`alpha^2 F`, `T_c`). **The scheduled CG threshold at `q` is capped
  at 1e-8** (P149, `phononq.SCHEDULE_CAP_AT_Q`, `threshold_cap=None` for `ph.x`'s uncapped
  loop): under the bare schedule a metal's transverse pair at `q = (1/4, 0, 0)` moved by
  1.4e-2 cm^-1 with the basis of the degenerate pairs at `k` (rule D4), because a loose
  early pass leaves an error the mixer folds into `dV_scf` and the self-consistency test
  cannot see; the cap costs 1.7x the CG steps and takes the move to 2.2e-7. **The cap and `tr2`
  are a pair**: capped, `tr2` is 1e-16 (`TR2_AT_Q_CAPPED`), since with the CG noise gone the
  pass-to-pass change falls below 1e-14 before the potential is converged and the capped loop
  stopped two passes short on silicon (`D(q)` against `D(q + G)` 1.03e-5 where the Ewald floor is
  8.2e-7); uncapped, 1e-14, the most common `tr2_ph` of the QE test-suite inputs (the `ph.x` default is 1e-12, `phq_readin.f90:251`; corrected 2026-11-27).
- **Real-time propagation, high harmonics and the third harmonic** (P134 to P138,
  `defuqumat/realtime/`, `workflows/realtime.py`): the occupied states under
  `H(k + kappa(t))`, `kappa = A/c`, on the sphere built for `k`, at the ground state's
  potential. Four rules bind it. **The current is `jax.grad` in `kappa` of the kinetic and
  nonlocal band energy**, which already holds the diamagnetic term and `[r, V_NL]`; adding
  Elk's `-(1/c) A N` counts the first twice. **The projectors at `k + kappa` come from the
  Chebyshev table of `g_l(q^2)`** (`realtime/radial.py`), the real-time route's only: the
  transform cost five Hamiltonian applications a rebuild, and the ground state keeps it.
  **A k-chunk's arrays are arguments of the kept block, never closed over**: a program
  `compiled_function` keeps replays the constants it was traced with, so a closure over
  one chunk returns that chunk's current for the next (wrong by 1.2e-4, silently), and a
  static field that differs per chunk retraces every block. **The perturbative orders are
  nested `jvp` in the field amplitude** under `exp(eta t) cos(w t)`, checked against the
  dense hierarchy of `realtime/dense.py`. Times are Hartree a.u. at the boundary, the step
  is `H_Ry dt/2`. **The potential updated in time** (P136, `realtime/selfconsistent.py`,
  `potential = 'hartree' | 'hxc'`) is written `v_scf + U[rho(t)] - U[rho0]`, never
  `U[rho(t)]`, so the start is stationary on any mesh, and the wedge's density is completed
  with the field's little group and its translations, never the crystal's group, which
  averages the response away. **The spectrum of the orders** (P137, `realtime/hierarchy.py`,
  `get_nonlinear_spectrum`) is the steady state solved at each frequency: the computed bands
  exactly through a projector, the rest by BiCGStab, and a solve that reaches its budget is
  refused rather than used, since `1/(2 eta)` amplifies it; at first order the induced potential
  can be in it (P138, `potential = 'hxc'`, the outer fixed point a GMRES, never the static
  response's mixing, which diverges at a resonance). Ultrasoft, PAW, `nspin = 2` and
  spinors run at a frozen potential (P139 to P141), ultrasoft and PAW also with the
  potential updated at `nspin = 1`, the augmentation charge of `rho(t)` carried (P156, I98),
  and a `K_POINTS gamma` ground state is
  propagated on the whole sphere (P154, I39). A ground state under a magnetic field or a
  constrained moment propagates under the field the SCF ended with (P155, I64), a penalty
  constraint at `frozen` only. DFT+U runs at a frozen potential and a frozen `ns`, the
  Hubbard projectors moving with `k + kappa`, for a collinear norm-conserving run with
  `atomic` or `norm-atomic` projectors, in `get_realtime` and `get_realtime_dielectric`
  only (P156, I100). Refused: DFT+U elsewhere (`ortho-atomic`, spinors, ultrasoft and PAW,
  the updated potential, `get_hhg`, the perturbative orders), a spin spiral, and a
  half-sphere `Calculation` handed to the driver directly.
- **Converging a cell with vacuum** (P129, `mixing_mode = 'ldos'`): Herbst and Levitt's
  preconditioner, screening built from the LDOS at `e_F` out of the density's own pass. Two
  rules bind it. The LDOS is a **Gaussian** whatever the run smears with, because the inner
  conjugate gradients need `D >= 0` and cold and Methfessel-Paxton derivatives go negative.
  And the inner tolerance is a statement about a **norm**: 1e-3 in the Hartree norm is measured,
  and the prototype's 1e-2 in a Kerker-weighted one lost seven iterations. `TF` and `local-TF`
  are for metal films and slow every monolayer measured, linearly in the cell length.
- **Starting from an all-electron ground state** (P72): Elk's converged density read off
  its own `STATE.OUT` and put on this run's grid, `Calculator.get_elk_seed`. The unit read
  is a run *directory*, because `STATE.OUT` carries neither the cell nor the positions and
  `tshift` moves the origin. `rfpts` is transcribed **literally** so the check can be
  Elk's own `RHO3D.OUT`, pointwise. The result is a **null**: the seed buys no iterations,
  because the cusp it carries lives inside the pseudisation radius where the pseudo
  density is built not to look like it. A collinear spin-polarized state seeds an
  `nspin = 2` run (P155, I69), and an unpolarized DFT+U state seeds with its density alone
  and a warning, since `STATE.OUT` holds no occupation matrix (P155, I70); a noncollinear
  state, a spiral, a fixed spin moment, a fixed tensor moment, a spin-polarized DFT+U state,
  an element with a **core** and a *fixed* Elk density are refused by name.
- **Continuing a `pw.x` ground state, and writing one** (P160, P180, `io/qe_density.py`,
  `io/qe_gvectors.py`, `Calculator.get_qe_seed`, `Calculator.write_qe_save`): the density of a
  `pw.x` save directory, with `paw.txt`, `occup.txt` and `ekin-density`, as `get_scf` keywords
  with `diago_thr_init = 1e-5`; and the same files written from a defuqumat state, which `pw.x`
  restarts from with `startingpot = 'file'`. The file's `nspin = 2` density is `(n, m_z)` and is
  split; `paw.txt` is `(up, down)` and has `lsda_mod`'s `nspin`, 4 for every spinor run, so its
  component count is read off its size; `ekin-density` is `(up, down)`. **A written file lists
  its G-vectors in `ggen`'s order**, because `read_rhog` does not read the Miller indices.
  A seed only and the restart only, by the user's choices: no fixed-density route, no
  wavefunctions, no full `read_file` XML. Refused: another cell, geometry, electron count,
  `ecutrho` or spin regime, a Hubbard term on one side or of another kind, `hub_back`,
  `Hubbard_V`, the orbital-resolved form; writing a spiral or HDF5.
- **Writing an Elk state from PAW** (P181, `io/elk_allelectron.py`, `io/elk_potential.py`,
  `io/elk_write.py`, `Calculator.write_elk_state`): Elk's `task = 1` starts from the potential in
  `STATE.OUT`, so the file carries the PAW all-electron density rebuilt on a template's meshes and
  **Elk's `potks` of it, transcribed** (the user's choice over a hand-off loop): Weinert's Coulomb,
  XC on the spherical cover, LDA and Elk's PBE family, `symrfmt`/`symrvfmt` over **Elk's** group
  (any fractional translation, not QE's), unpolarized, collinear and LDA noncollinear. Near each
  nucleus the density is the template's (Elk's Dirac core), by functional. Refused: not PAW, a PAW
  radius past `rmt`, another lattice, spin regime or atoms, spin-orbit, a DFT+U template (its
  `vmatmt` would start Elk's first loop), a noncollinear GGA, libxc; a template run with
  `tefield`, with `tssxc` (`sxcscf /= 1`) or `nosource` on a spin-polarized state, or with
  `msmgmt` (also set by `stable` and `metagga`) under a GGA; and a group whose order is not
  `INFO.OUT`'s `nsymcrys` (the group follows `nosym`/`symtype` from `elk.in` and keeps every
  translation of a cell that is not primitive; audit 2026-11-20 #1, #2, #19).

- **The 2D Coulomb cutoff** (P217, `scf/cutoff2d.py`, `assume_isolated = '2D'`): `pw.x`'s
  `Coul_cut_2D.f90`, the factor `1 - exp(-|G_par| lz) cos(G_z lz)` with `lz = c/2` in the
  Hartree kernel, in the long-range part of the local pseudopotential (the short-range table
  with its `q -> 0` limit at `G = 0`, `modified_coulomb`) and in the reciprocal Ewald sum
  without its `G = 0` term. **`lz` is a Python float fixed at construction** (`Calculation.
  cutoff_lz`, or `System.cutoff_2d_lz` to hold it across cells) and carried by `at_strain`;
  `dr2` stays `1/G^2`, as `rho_ddot`. Runs: SCF, forces, stress, relax, bands, NSCF, DOS, PDOS
  (`calculator.CUTOFF_2D_AWARE`). Refused by name: the other `assume_isolated` values, a layer
  out of the xy plane or `a3` not along z, `lz` below the pseudopotential mesh radius,
  `tefield`, `dipfield`, `lelfield`, `vc-relax` and `at_cell`, every linear response (the
  Sternheimer gate; the SCF residual's Jacobian passes with `cutoff_2d_ok`), TDDFT, magnons,
  real-time propagation and the ultracell, each at its own entry as well as in the facade.

**One calculation on many cores** (P124, `defuqumat/parallel.py`): `DEFUQUMAT_POOLS` runs
one calculation as that many processes by k-point, `pw.x -nk`, joined through
`jax.distributed` at import. A pool walks its own rows through the **streamed** store, the
raw sums over k are all-reduced before they are finished, the occupations run on the whole
set from gathered eigenvalues, and **every decision is broadcast from rank 0**, since
pools with unequal thread counts can differ in the last bit. A pool's store is a
`PoolStore`, not an `ndarray`, so a whole-set consumer fails instead of misreading it. The
SCF, forces, stress and relaxations are pool-aware; every other `Calculator.get_*`
refuses by name, and so does every `Calculator.write_*` (audit 2026-11-20 #36, #42). On a CPU the local term and the density go through the grid a chunk of
`z` planes at a time (`sticks_local`, `sticks_density`, `DEFUQUMAT_PLANE_CHUNK`), which is
what keeps a core from slowing down when others share its memory.

**Gamma-only storage** (P68) is a **memory** feature rather than a speed one:
`K_POINTS gamma` stores one plane wave of each `(G, -G)` pair, which halves `npwx` and
every array a band lives in — 96 GB against 189 on a 157-atom slab. **Only the
wavefunction sphere halves and the dense G set stays whole**, which is a deliberate
departure from `pw.x`: the memory is entirely in the plane-wave-sized arrays, and halving
the dense set would put a conjugate fill inside every consumer of a real field. The
consequence to know is that `ngm` here is **not** the `ngm` `pw.x` prints —
`ngm_full = 2 ngm_QE - 1`, asserted in `tests/regression/test_basis.py`. Three things
carry the trick and nothing else does: `g_to_r_gamma` rebuilds the field from both halves;
every plane-wave sum becomes `2 Re(sum) - (the G = 0 term)`, since `G = 0` is its own
conjugate partner (`gamma_inner`, `calbec_gamma`); and `Im c(0)` must stay zero
(`force_real_g0`, where `regterg.f90:174` and `:375` impose it). **Substituted rather than
refused**, with a warning, for ultrasoft/PAW, for a run with a Hubbard term (DFT+U), for a
run that uses symmetry, and for a spinor or spiral run — the same physics at twice the storage, and it says so.
