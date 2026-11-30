# Stage 7a: a complex orbital order with spin-orbit coupling and a U, measured on FeO (2026-11-30)

This note records Stage 7a of `plans/spin-orbital-model.md`. It is a measurement, and nothing
in `defuqumat/` was changed. The question is whether the complex order of the t2g-derived
doublet, the one along $\tau^y$ that carries an orbital moment along the threefold axis,
is a stationary solution of DFT+U with spin-orbit coupling, and how its energy compares with
the real orders of Stage 1.

**The answer.** The regime runs today: nothing refuses a spinor run with spin-orbit coupling,
a U and a seeded `ns` on FeO with the fully relativistic datasets of the repository. The
complex order is a stationary solution. Seeded with the minority electron in the $\tau^y$
orbital of the t2g-derived doublet `e_g'`, with $\langle\mathbf L\rangle$ along the moment,
the run converges in 70 iterations and keeps $\tau^y = \mp0.877$ (Fe1, Fe2), an orbital
moment $\langle\mathbf L\rangle\cdot\hat{\mathbf n} = +0.499$ along each moment and
$\langle\mathbf L\cdot\mathbf S\rangle = -0.416$ per shell (2x2x2, 30/240 Ry). A restart
from its own `ns` comes back to 4e-9 Ry and `ns_distance_from_start` 4.6e-4, and a seed
tilted by 10 degrees toward $\tau^x$ comes back to it. **It does not win.** It lies above
the real a1g state (Stage 1's state b) by 31.0 mRy at 2x2x2 and 30/240 Ry, 27.1 mRy at
4x4x4 and 30/240 Ry, 10.1 mRy at 4x4x4 and 45/360 Ry, and 14.1 and 12.3 mRy at 2x2x2 and
45/360 and 60/480 Ry. The cutoff moves this difference more than the mesh does. The mesh and
cutoff errors add (the 4x4x4 value at 45/360 Ry was predicted from the others at 10.18 mRy
and came out at 10.09), so our best estimate on a 4x4x4 mesh at the highest cutoffs run is about 8 mRy for the
two irons (8.34 with the 60/480 Ry step, 8.07 with the 45/540 Ry one). The density cutoff
moves it most, and the error beyond these cutoffs is not bounded by a run. The first-order spin-orbit energy that the
complex order gains, about 2.2 mRy for the two irons and already inside these differences, is
about a quarter of that gap: the same order with $\mathbf L$ against the moment lies 4.47 mRy
higher, which is $\lambda\,\Delta\sum\langle\mathbf l\cdot\mathbf s\rangle$
with $\lambda$ = 51 to 54 meV, and the control with the moment normal to the threefold axis
lies at their mean within 0.1 mRy, as predicted before its run (`PREDICTION.md`). So in FeO with
U = 4.3 eV the crystal-field and orbital-order energies win over $\lambda\,\mathbf L\cdot\mathbf S$
by about a factor of four (a gap estimated at 60/480 Ry against a gain measured at 30/240
Ry), the orbital moment is quenched in the a1g state
($\langle\mathbf L\rangle\cdot\hat{\mathbf n}$ = 0.0002 at 60/480 Ry), and the
anisotropy of a spin-orbital model of this cell is a second-order single-ion term. Whether
a1g or the real `e_g'` order is the lower of the two real states is settled only at 30/240 Ry
(2.07 mRy at 4x4x4); at 45/360 Ry they come within about 1 mRy (see "Mesh and cutoff").


## Step 1: what the refusal covers, and whether the regime runs

**The refusal.** `_setup_hubbard` (`defuqumat/scf/driver.py`) calls
`Calculation.require_spin_diagonal_overlap("DFT+U")` first. That method returns at once unless
the run is a spin spiral with an augmented dataset (`if not self.spiral or self.qq_so is None:
return`), and on such a spiral it refuses only a `qq_so` whose spin off-diagonal block is not
zero. So it covers one regime, an ultrasoft or PAW **spiral** with spin-orbit coupling in
`qq_so`, where the Hubbard projector of each spinor component is built with `S` on its own
sphere. A plain spinor run with spin-orbit coupling and a U is not a spiral and passes it. The
other checks of `_setup_hubbard` (a collinear group carrying `t_rev`, the Kramers average of a
nonmagnetic spinor run, `require_kept_targets`) do not fire here: the run is magnetic
(`domag`), has no constraint and runs under `nosym`.

**The regime runs.** FeO with `Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF` and
`O.rel-pbe-n-rrkjus_psl.1.0.0.UPF` (both already in `tests/data/pseudo`), `noncolin`,
`lspinorb`, `U Fe1-3d 4.3` and `U Fe2-3d 4.3` (the simplified functional,
`lda_plus_u_kind = 0`) and a seeded spinor `ns` sets up and converges with no refusal and no
warning about the seed (`logs/probe2.log`, the runs below). `seed_occupations` takes a complex
orbital in a spinor run, and `seed_residual` is 0 under `nosym`.

**What is new about it.** The pieces were each run before, not together. The repository's
spin-orbit DFT+U tests are `bn-ldau-noncol.in` and `n2-ldau-texture.in` (the simplified U on
N 2p, `ortho-atomic`, relativistic `pz` datasets) and `fe-kind1-noncol.in` (this Fe dataset,
spin-orbit coupling, but with a J, so the full Liechtenstein functional), all in
`tests/regression/test_ldau_flavours.py`. A magnetic 3d shell with the simplified U, spin-orbit
coupling, `atomic` projectors and a seeded complex `ns` had no run before this one. There is
no `pw.x` reference for it here.

## The setup

- **The cell and the U** are those of the Stage 1.0 record: FeO of the guide, rhombohedral
  antiferromagnetic cell with `a = 8.19` bohr, U = 4.3 eV on Fe 3d, Gaussian smearing 0.01 Ry,
  plain mixing at beta 0.3, `conv_thr = 1e-9`, `nosym`, at most 300 iterations
  (`so_common.py`).
- **What differs from Stage 1, and why.** The fully relativistic datasets are PBE and carry
  the Fe 3s3p semicore, so `nelec = 44` (16 per Fe, 6 per O) and we take 56 bands. The
  functional is PBE where Stage 1 was LDA, so **no energy here is compared with a Stage 1
  energy**; only differences between states of this regime are read. The noncollinear GGA is
  the default `grad_m` (with spin-orbit coupling a magnetic GGA under `grad_m` is another
  functional than `pw.x`'s, `PLAN.md` P201; nothing here is compared with `pw.x`). The
  cutoffs are kept at the 30/240 Ry of Stage 1, although the Fe file suggests 64/782 Ry; the
  cutoff check below says how much the differences move.
- **The moments.** Starting moments of 4 Bohr magnetons, `+n` on Fe1 and `-n` on Fe2, with
  `n = [111]/sqrt3` (the threefold axis) or, for the control, `n = [1-10]/sqrt2`, normal to
  it. The spin of each run is free: it is not constrained, so the moment can turn during the
  SCF. `nk` = 8 at 2x2x2 and 64 at 4x4x4 (no reduction, since `nosym` and the run is
  magnetic, so time reversal is not used).
- **The orbital basis.** `OrbitalBasis.from_calculation` with the cubic eg projector as the
  reference on both Fe, built once, on the [111] calculation, and every run is read in it.
  Doublet 0 is the t2g-derived `e_g'` pair, doublet 1 the cubic pair, multiplet 2 a1g, as in
  Stage 1. The magnetic group of the [111] cell keeps the C3 of the site, and
  `g_L = <L . n_g0> / tau^y = -1.0000` for `e_g'` on both Fe (and `-1e-15` for the cubic
  pair), with `n_g0 = +[111]/sqrt3` on both. With the moment along [1-10] the magnetic group
  loses C3, the two Eg copies are no longer doublets, and `from_calculation` on that
  calculation refuses by name ("two copies of one representation of dimension 1 are 1.1e-16
  apart in the reference"), which is why the basis is built on the [111] calculation
  (`probe2.log`).
- **The operator of `<L>`.** `L` of the code's real harmonics,
  `projwfc.angular_momentum.orbital_matrices(2)`, in units of hbar, acting in the span of
  the five Hubbard projectors of the site (`Hubbard_projectors = 'atomic'`, not orthogonalised).
  From the packed spinor `ns`, `total = (Tr_s rho)^T` and `m_a = (Tr_s sigma_a rho)^T`
  (`CONVENTIONS.md` (i)), so `<L_a> = sum_ij total_ij (L_a)_ij`, `<S_a> = Tr m_a / 2` and the
  shell's `<L.S> = (1/2) sum_a sum_ij (m_a)_ij (L_a)_ij`, the sum of `l.s` over the electrons
  of the shell. Checks: the elementwise rule gives `L_z = +1.000000000000` for
  `(|xz> + i|yz>)/sqrt2` (`CONVENTIONS.md` (iv)), and `<L_z>` of every run agrees with
  `-sqrt(20) w(1 0 1)_0` of `tensor_moments`, another code path (the spinor decomposition of `tensormoments.py`), to 3.9e-16 on every run
  and both Fe.

## The seeds, and the sign of tau^y

Every seed has the majority shell full and one minority electron in one orbital, on both Fe,
each along its own spin axis (`seed_occupations` with `complete_orbitals`). The minority
electron's spin points against the moment. For the complex seed
`doublet_seed(basis, atom, 0, theta = pi/2, phi = s pi/2)`, which has `tau = (0, s, 0)`.

**Which sign of tau^y has L along the moment, derived from the code and then computed.**
`g_L = -1` means that `tau^y = +1` has `<L> = -1` along `+[111]` on both Fe. Fe1's moment is
along `+[111]` and Fe2's along `-[111]`, so `L` parallel to the moment needs `tau^y = -1` on
Fe1 and `tau^y = +1` on Fe2. The probe computes it from the seeded `ns` directly: with
`tau^y = +1` on Fe1, `L.n = -1.0000`; with `-1`, `+1.0000`; on Fe2 the opposite
(`probe2.log`, `run_soc.py` prints it before every complex run). So the two irons carry
opposite `tau^y` and the same `L.n`, and the labels below are by `L.n`, not by the sign of
`tau^y` (the two sites are named independently).

**Why `L` along the moment is the favourable one.** The majority shell is full, so it has no
orbital moment and no first-order spin-orbit energy. The one minority electron has its spin
against the moment, `s.n = -1/2`, and `l.n = +1` when `L` is along the moment, so its
`l.s = -1/2`. With a positive one-electron coupling of the 3d shell, `lambda sum l.s` is then
`-lambda/2`. The seed values agree: `<L.S> = -0.5000` for `L` along the moment, `+0.5000`
against it, `0` for a1g and for the real `e_g'` vector. This is Hund's third rule for a shell
more than half full (`L` parallel to `S`).

- `a1g`: the a1g singlet (Stage 1's state b).
- `egp`: the real first vector `a` of `e_g'`, `doublet_seed(theta = 0)` (Stage 1's state c).
- `cplxP`: complex, `L` along the moment.
- `cplxA`: complex, `L` against the moment.
- `cplxT`: `cplxP` with `phi` turned by 10 degrees off the `tau^y` axis, a tilted seed.
- `[1-10]` runs: the moment normal to the threefold axis; the complex seed takes the `tau^y`
  of `cplxP`, so `L` lies along the threefold axis, normal to the spin, and `L.n = 0`.

## The runs at 2x2x2, 30/240 Ry

Energies are measured from the a1g state with the moment along [111] on the same mesh and
cutoffs. Per Fe: `S.n` and `L.n` are $\langle\mathbf S\rangle$ and $\langle\mathbf L\rangle$
along the atom's own moment, `<L.S>` the shell's sum of $\mathbf l\cdot\mathbf s$, `tau` the
pseudospin of `e_g'` in the minority channel along the atom's own axis, the fillings those of
the minority channel on (`e_g'`, cubic eg, a1g), and the distance is
`ns_distance_from_start` per Fe. Fe2 has the same numbers as Fe1 with the sign of `tau^y` and
of the vectors reversed, to 1e-3 or better, in every run. The gap is the count gap at 44
electrons on the mesh. Every complex run is read in the basis of the [111] calculation.

| run | E (Ry) | dE (mRy) | it | converged | gap (eV) | S.n | L.n | Fe1 <L> | <L.S> | tau of e_g', Fe1 | fillings, Fe1 minority | distance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a1g, [111] | -572.505032964 | 0 | 31 | yes | 2.442 | 1.668 | +0.043 | (+0.025, +0.025, +0.025) | -0.234 | (0, -0.011, 0) | 0.156, 0.500, 0.992 | 0.409 |
| egp, [111] | -572.498838052 | +6.195 | 300 | no, 5.4e-6 | 2.393 | 1.673 | +0.053 | (+0.026, +0.026, +0.041) | -0.262 | (0, -0.030, +0.702) | 0.845, 0.506, 0.290 | 0.768 |
| egp, [111], beta 0.1 | -572.498963884 | +6.069 | 300 | no, 1.1e-4 | 2.382 | 1.675 | +0.052 | (+0.024, +0.024, +0.041) | -0.253 | (0, -0.027, +0.651) | 0.793, 0.506, 0.341 | 0.831 |
| cplxP, [111] | -572.474016335 | +31.017 | 70 | yes | 2.207 | 1.683 | +0.499 | (+0.288, +0.288, +0.288) | -0.416 | (0, -0.877, 0) | 1.032, 0.526, 0.071 | 0.452 |
| cplxP, restart from its own ns | -572.474016339 | +31.017 | 75 | yes | 2.207 | 1.683 | +0.499 | (+0.288, +0.288, +0.288) | -0.416 | (0, -0.877, 0) | 1.032, 0.526, 0.071 | 4.6e-4 |
| cplxT, tilted 10 degrees | -572.474016421 | +31.017 | 300 | no, 1.4e-9 | 2.207 | 1.683 | +0.499 | (+0.288, +0.289, +0.288) | -0.415 | (0, -0.877, 0) | 1.032, 0.526, 0.071 | 0.466 |
| cplxA, [111] | -572.469544524 | +35.488 | 300 | no, 1.4e-6 | 2.252 | 1.648 | -0.411 | (-0.237, -0.237, -0.237) | +0.178 | (0, +0.828, 0) | 1.038, 0.553, 0.072 | 0.562 |
| a1g, [1-10] | -572.505121888 | -0.089 | 37 | yes | 2.447 | 1.669 | +0.066 | (+0.047, -0.047, 0) | -0.271 | (0, 0, 0) | 0.156, 0.500, 0.992 | 0.407 |
| cplxP seed, [1-10] (control) | -572.471799789 | +33.233 | 300 | no, 2.1e-6 | 2.216 | 1.671 | +0.121 | (+0.341, +0.170, +0.253) | -0.136 | (+0.017, -0.853, 0) | 1.031, 0.537, 0.074 | 0.503 |

The runs that did not converge in 300 iterations stall with the accuracy between 1e-7 and
1e-5, and their energy moves over the last 100 iterations by 0.21 mRy (cplxA), 0.074 mRy
(the control) and 9.7 mRy (egp, whose accuracy jumps to 1e-2 twice). In each of them the
moment turns slowly: egp ends at 1.5 degrees from [111] (theta 53.23 against 54.74 degrees),
the control at 0.5 degrees from [1-10] with a small component along z. The direction of the
moment is free in these runs and its energy scale is small, which is the slow mode we expect.
The cplxT run reached 1.4e-9 against `conv_thr = 1e-9`; its energy is that of cplxP to
9e-8 Ry. `<L_z>` from `ns` agrees with `-sqrt(20) w(1 0 1)_0` to 3.9e-16 on every run.

**The complex order is stationary.** The cplxP seed has $\tau^y = \mp1$ and
$\langle L\rangle\cdot\hat n = 1$. It converges to $\tau^y = \mp0.877$ and $L\cdot n = 0.499$,
with `tau^x` and `tau^z` below 2e-4 and the minority `e_g'` pair holding 1.032 electrons.
The orbital moment is half the seed's. The rest goes into hybridisation: the `e_g'`
filling also counts oxygen tails, and the occupied minority natural orbital is not the pure
seed. Three checks that could have read otherwise:

- a restart from the converged `ns` with a fresh density gives back the energy to 4e-9 Ry and
  `ns` to 4.6e-4 per Fe (a saddle with a fresh density would have moved);
- a seed with `phi` turned by 10 degrees off `tau^y` (`|tau^x| = 0.17` and `|tau^y| = 0.98`
  in the seed, a real component along `tau^x`) goes back to `tau = (0, -0.877, 0)` and to the cplxP
  energy to 9e-8 Ry, so `tau^y` is a minimum along `tau^x`; it also keeps the a1g-`e_g'`
  block at 3e-4 in modulus (`blocks.py`, from the saved `ns`), against 0.38 in the real
  `e_g'` state, so it does not leak toward the a1g-type orbital that the real order takes. The
  run ended at 1.4e-9 against `conv_thr = 1e-9`. A tilt toward `tau^z` was not run;
- the seed with the opposite chirality (cplxA, `L` against the moment) is a second, higher
  stationary state: it keeps `L.n = -0.411`, it does not turn over to cplxP in 300
  iterations, and it lies 4.47 mRy higher.

**The first-order spin-orbit energy, as an identity.** The two chiralities differ, to first
order, only in $\lambda\sum_i\mathbf l_i\cdot\mathbf s_i$ of the two shells. With the measured
$\langle\mathbf L\cdot\mathbf S\rangle$ of the shells, $\Delta E = 4.472$ mRy over
$\Delta\sum\langle\mathbf L\cdot\mathbf S\rangle = 1.187$ (both Fe) gives
$\lambda = 3.77$ mRy = 51.3 meV. The control gives $\Delta E = 2.217$ mRy over
$\Delta = 0.559$, so $\lambda = 3.97$ mRy = 54.0 meV. The two agree to 5 per cent and are the
size of the one-electron spin-orbit constant of a 3d ion with this charge (about 50 meV, a
value from memory, not checked here), which neither number was fitted to. The spread of the
two, 2.7 meV, is the size of what the unconverged runs leave: cplxA and the control move by
0.21 and 0.074 mRy over their last 100 iterations. This is the number that says the coupling of `L` to the spin is
there and has the right sign in this regime.

**The control.** With the moment along [1-10], normal to the threefold axis, the
prediction written before the run (`PREDICTION.md`) was: `L` stays along the axis, `<L.S>`
near -0.12, and the energy at the mean of cplxP and cplxA, -572.471781 Ry. The run gives
-572.471800 Ry, 0.019 mRy from the mean, which is below what the two unconverged runs resolve
(0.07 and 0.21 mRy), so the agreement is within about 0.1 mRy (and 2.217 mRy above cplxP); `<L>` of Fe1 has 0.441
along [111] and 0.121 along its own moment (`|L|` = 0.457), and `<L.S>` = -0.136. So the
orbital moment stays on the threefold axis and does not follow the spin, as an `e_g'`
doublet whose `L` has only the axial component must do; the 0.12 along the spin is the
second-order part, the same size as the 0.07 that the a1g state picks up along the spin in
the plane. Had `L` followed the spin, the run would have landed near the cplxP energy with
`L.n` near 0.5.

**The real orders.** The a1g state keeps the full threefold axis, `tau` zero to 0.011 and a
small orbital moment along the spin (`L.n` = 0.043 at 30/240 Ry, 0.0006 at 45/360 and
0.0002 at 60/480). The egp seed ends, as in Stage 1, in the a1g-type orbital of another body
diagonal: `tau^z` = 0.70, `tau^x` = 0, and the a1g-`e_g'` element of the minority block 0.382
(Stage 1's collinear state c reads +0.342 in this basis, `CODE.md`). Under spin-orbit coupling it also picks up a small
`tau^y` (-0.030), which the group of the seed allows: the twofold axis normal to [111] that
keeps the seed reverses the moment, so it acts with time reversal, and
$\det O\,(-1)^{t} = (-1)(-1) = +1$ keeps `tau^y` (`CONVENTIONS.md` (ii)). It did not converge
at 2x2x2 at beta 0.3 or 0.1.

## Mesh and cutoff

| | a1g, [111] (Ry) | cplxP (Ry) | E(cplxP) - E(a1g) (mRy) | egp (Ry) | E(egp) - E(a1g) (mRy) |
|---|---|---|---|---|---|
| 2x2x2, 30/240 | -572.505032964 | -572.474016335 | +31.017 | -572.498838052 (not converged) | +6.2 |
| 3x3x3, 30/240 | -572.519812696 | -572.492305133 | +27.508 | | |
| 4x4x4, 30/240, from the 2x2x2 ns | -572.538592658 | -572.511492399 | +27.100 | -572.536524308 (200 it, not converged, 2.6e-8) | +2.068 |
| 2x2x2, 45/360 | -573.218486365 | -573.204392914 | +14.093 | -573.215185990 (150 it, not converged, 2.1e-6) | +3.30 |
| 2x2x2, 60/480 | -573.249599906 | -573.237257997 | +12.342 | | |
| 4x4x4, 45/360, from the 2x2x2 ns of that cutoff | -573.257750416 | -573.247659852 | +10.091 | | |
| 2x2x2, 45/540 | -573.213827012 | -573.201761565 | +12.065 | | |

**The mesh.** At 30/240 Ry the difference cplxP - a1g is 31.017, 27.508 and 27.100 mRy on
the 2x2x2, 3x3x3 and 4x4x4 meshes, so 2x2x2 is 3.9 mRy (14 per cent) too large here and 3x3x3
and 4x4x4 agree to 0.41 mRy. This is a much smaller relative error than Stage 1's 11.7 times,
because the difference itself is a hundred times larger. The 4x4x4 runs start from the
converged 2x2x2 `ns` of the same state (`--from`), and `ns_distance_from_start` is 0.039 to
0.049 per Fe for a1g and cplxP, so they stay in the state they were started in; the 4x4x4
cplxP keeps `tau^y = -0.886` and `L.n = 0.519`. The real `e_g'` state (egp) is 2.068 mRy above
a1g at 4x4x4 (200 iterations, the accuracy stalled at 2.6e-8, the energy steady to 0.011 mRy
over the last 100), against 6.2 mRy at 2x2x2; its a1g-`e_g'` element is 0.423 and `tau^z` 0.64,
so it is the same a1g-type orbital of another diagonal. At 30/240 Ry the order of the states
is a1g, then the real `e_g'` order about 2 mRy above, then the complex order, on every mesh.

**The two real states at a higher cutoff.** One egp run at 2x2x2 and 45/360 Ry, started from
the 30/240 Ry egp `ns`, ends 3.30 mRy above a1g (150 iterations, not converged at 2.1e-6, its
energy moving by 0.85 mRy over the last 50), against 6.2 at 30/240 Ry. Its state also moves
with the cutoff: `tau^z` 0.50 (0.70 at 30/240 Ry), the minority fillings 0.636 on `e_g'` and
0.474 on a1g, the a1g-`e_g'` element 0.456, and the moment 1.3 degrees off [111]. With the
mesh shift of 30/240 Ry added (6.2 to 2.07 mRy from 2x2x2 to 4x4x4), the 4x4x4 estimate at
45/360 Ry is about -0.8 mRy. So **which of the two real states is lower is not settled**: they
are within about 1 mRy of each other once the cutoff is raised, and the real `e_g'` state does
not converge in this regime with plain mixing. The complex order is above both at every mesh
and cutoff that was run.

**Additivity, a prediction that could have failed.** Before the 4x4x4 cplxP run at 45/360 Ry
had printed, `PREDICTION.md` gave +10.18 mRy from the 4x4x4 value at 30/240 Ry and the
cutoff shift at 2x2x2. The run gives +10.091 mRy, 0.09 mRy off. So the mesh and cutoff errors
add here, and the estimate at 4x4x4 and 60/480 Ry is 10.091 - 1.751 = **+8.34 mRy** for the
two irons, and with the 45/540 Ry step (below) 10.091 - 2.028 = +8.06 mRy. So about 8 mRy.

**Which cutoff moves it.** A third 2x2x2 pair at 45/540 Ry (`ecutrho = 12 ecutwfc`, the
ratio the Fe file suggests) gives a1g -573.213827012 Ry (18 iterations, 4.8 GB) and cplxP
-573.201761565 Ry (20 iterations, 4.7 GB), so +12.065 mRy. At fixed `ecutwfc = 45` Ry,
raising `ecutrho` from 360 to 540 Ry moves the difference by -2.03 mRy, more than raising both
to 60/480 Ry does (-1.75 mRy). So the density cutoff, the augmentation charges of the
ultrasoft Fe 3d, carries most of the remaining error. The last steps were 1.7 to 2.0 mRy, the
two highest points agree to 0.28 mRy, and no run above 60/480 or 45/540 Ry bounds what is
left; the suggested 64/782 Ry was not run (its peak would be above the 6 GB slot, judging
from 4.4 GB at 60/480 and 4.8 GB at 45/540 Ry).

**The cutoff matters more than the mesh here.** The Fe file carries the 3s3p semicore and
suggests 64/782 Ry; at 30/240 Ry the total energy is 0.744 Ry above its value at 60/480 Ry,
and the difference cplxP - a1g is 31.0, 14.1 and 12.3 mRy at 30/240, 45/360 and 60/480 Ry
(2x2x2). The properties of the a1g state move too: `L.n` 0.043, 0.0006, 0.0002, `<L.S>`
-0.234, -0.162, -0.161, the gap 2.44, 1.99, 1.93 eV. Those of cplxP move less
(`L.n` 0.499, 0.574, 0.589; `<L.S>` -0.416, -0.439, -0.446). So 30/240 Ry, the cutoff of
Stage 1's LDA datasets, is not enough for this Fe file, and the 2x2x2 tables above are a
statement about which states exist and how they read, not about their energies to better
than about 20 mRy. The first-order identity is a difference between two states of nearly the
same orbital shape and is less exposed, but it was taken at 30/240 Ry only.

## What this means for the spin-orbital model

The plan asked which wins, the complex order with its $\lambda\,\mathbf L\cdot\mathbf S$ or the
real orders with their crystal-field and orbital-order energy. In FeO at U = 4.3 eV the real
a1g state wins by about 8 mRy for two irons, against a first-order spin-orbit gain of the
complex order of about 2.2 mRy for two irons (half of the cplxA-cplxP split, at 30/240 Ry,
where `L.n` of cplxP is 0.50; it is 0.62 at 45/360 Ry and 4x4x4, so the gain there is likely
a fifth larger, still well below the cost). So the orbital
moment is quenched in both real states, a1g and the real `e_g'` order (`L.n` 0.03 to 0.06),
which are the two lowest; their order (a1g lower by 2.07 mRy at 4x4x4 and 30/240 Ry) is not
settled at the higher cutoffs, where they come within about 1 mRy. The single-ion
anisotropy of the a1g state is a second-order term (at 2x2x2 and 30/240 Ry it favours the plane by 0.089 mRy for two irons,
a number on the mesh and cutoff that this record shows to be too coarse for energies; Stage
7b is where it is measured), and a spin-orbital model of this cell does not need the complex order to
describe its ground state. The code can hold both: the complex order is a stationary state
with its own energy, so a model that needs it (another cell, a smaller U, a lower crystal
field) can be built on the same calls.

**Not measured.** A tilt toward `tau^z` from the complex state; the complex state at a third
cutoff on a 4x4x4 mesh; the λ identity above 30/240 Ry; a check against `pw.x` (with spin-orbit coupling this code's default `grad_m` is another
functional than `pw.x`'s, P201, and no `pw.x` run of this cell was made); whether the egp state converges with another mixer; the 6x6x6 mesh.


## Files

- `so_common.py`: the cell, the basis, the seeds and the read-out.
- `probe.py`/`logs/probe2.log`: the regime, the basis and `<L>` of every seed, no SCF (D22).
- `run_soc.py`: one seeded run; `runs/<mesh>_<axis>_<label>.json`/`.npz` hold the result
  (energy, moments, `tau`, fillings, `ns`, the seed). `logs/` holds the D22 logs with the
  per-iteration output, and `logs/chain*.sh` the chains that ran them through `slot.sh`
  (`chainD2.sh` and `chainF.sh` were replaced by `chainD2b.sh`, `chainE.sh` and `chainF2.sh`
  before they ran a step; `chainF2.sh` was stopped after its 4x4x4 runs and its 3x3x3 runs
  went to `chainG.sh`; `chainH.sh` and `chainI.sh` are the 45/360 Ry egp run and the
  45/540 Ry pair).
- `table.py`: the tables above from `runs/*.json`, no SCF. Its output is the appendix.
- `blocks.py`: the modulus of the a1g-`e_g'` block of the minority channel from the saved
  `ns`, numpy only.
- `PREDICTION.md`: the prediction for the control, written before its run.

## Appendix: every run, from `table.py`

The reference of each row is the a1g state along [111] on the same mesh and cutoffs. `<L.S>` is given for Fe1 / Fe2.

| run | E (Ry) | E - E(a1g, [111]) (mRy) | it | conv | gap (eV) | Fe1 S.n | Fe1 L.n | Fe1 L | <L.S> | tau(eg') minority Fe1 | tau Fe2 | fillings Fe1 min (eg', eg, a1g) | ns distance from start | wall (s) | RSS (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k2_1-10_a1g | -572.505121888 | -0.089 | 37 | yes | 2.447 | +1.669 | +0.066 | (+0.047, -0.047, -0.000) | -0.271 / -0.271 | (+0.000, -0.000, -0.000) | (+0.000, -0.000, -0.000) | (0.156, 0.500, 0.992) | 0.407 / 0.407 | 172 | 2609 |
| k2_1-10_cplxP | -572.471799789 | +33.233 | 300 | no (2.1e-06) | 2.216 | +1.671 | +0.121 | (+0.341, +0.170, +0.253) | -0.136 / -0.136 | (+0.017, -0.853, +0.000) | (+0.017, +0.854, +0.002) | (1.031, 0.537, 0.074) | 0.503 / 0.503 | 1062 | 2651 |
| k2_111_a1g | -572.505032964 | +0.000 | 31 | yes | 2.442 | +1.668 | +0.043 | (+0.025, +0.025, +0.025) | -0.234 / -0.234 | (-0.000, -0.011, +0.000) | (-0.000, +0.011, +0.000) | (0.156, 0.500, 0.992) | 0.409 / 0.409 | 154 | 2734 |
| k2_111_a1g_c45 | -573.218486365 | +0.000 | 20 | yes | 1.994 | +1.713 | +0.001 | (+0.000, +0.000, +0.000) | -0.162 / -0.162 | (+0.000, -0.001, +0.000) | (-0.000, +0.001, +0.000) | (0.140, 0.439, 0.979) | 0.334 / 0.334 | 190 | 3548 |
| k2_111_a1g_c45r12 | -573.213827012 | +0.000 | 18 | yes | 1.963 | +1.713 | +0.001 | (+0.000, +0.000, +0.000) | -0.161 / -0.161 | (+0.000, -0.001, +0.000) | (-0.000, +0.001, +0.000) | (0.141, 0.440, 0.978) | 0.335 / 0.335 | 277 | 4781 |
| k2_111_a1g_c60 | -573.249599906 | +0.000 | 19 | yes | 1.926 | +1.716 | +0.000 | (+0.000, +0.000, +0.000) | -0.161 / -0.161 | (-0.000, -0.001, -0.000) | (+0.000, +0.001, +0.000) | (0.140, 0.434, 0.978) | 0.331 / 0.331 | 456 | 4446 |
| k2_111_cplxA | -572.469544524 | +35.488 | 300 | no (1.4e-06) | 2.252 | +1.648 | -0.411 | (-0.237, -0.237, -0.237) | +0.178 / +0.178 | (-0.001, +0.828, -0.000) | (+0.000, -0.828, +0.001) | (1.038, 0.553, 0.072) | 0.562 / 0.562 | 1247 | 2666 |
| k2_111_cplxP | -572.474016335 | +31.017 | 70 | yes | 2.207 | +1.683 | +0.499 | (+0.288, +0.288, +0.288) | -0.416 / -0.416 | (-0.000, -0.877, +0.000) | (+0.000, +0.877, +0.000) | (1.032, 0.526, 0.071) | 0.452 / 0.452 | 283 | 2741 |
| k2_111_cplxP_c45 | -573.204392914 | +14.093 | 20 | yes | 1.913 | +1.716 | +0.574 | (+0.332, +0.332, +0.332) | -0.439 / -0.439 | (+0.000, -0.887, +0.000) | (+0.000, +0.887, -0.000) | (1.030, 0.455, 0.069) | 0.380 / 0.380 | 217 | 3357 |
| k2_111_cplxP_c45r12 | -573.201761565 | +12.065 | 20 | yes | 1.899 | +1.716 | +0.591 | (+0.341, +0.341, +0.341) | -0.447 / -0.447 | (+0.000, -0.888, +0.000) | (+0.000, +0.888, -0.000) | (1.031, 0.454, 0.070) | 0.376 / 0.376 | 232 | 4710 |
| k2_111_cplxP_c60 | -573.237257997 | +12.342 | 21 | yes | 1.857 | +1.719 | +0.589 | (+0.340, +0.340, +0.340) | -0.446 / -0.446 | (+0.000, -0.888, -0.000) | (+0.000, +0.888, -0.000) | (1.030, 0.449, 0.070) | 0.373 / 0.373 | 367 | 4261 |
| k2_111_cplxP_restart | -572.474016339 | +31.017 | 75 | yes | 2.207 | +1.683 | +0.499 | (+0.288, +0.288, +0.288) | -0.416 / -0.416 | (+0.000, -0.877, -0.000) | (-0.000, +0.877, -0.000) | (1.032, 0.526, 0.071) | 0.000 / 0.000 | 254 | 2607 |
| k2_111_cplxT | -572.474016421 | +31.017 | 300 | no (1.4e-09) | 2.207 | +1.683 | +0.499 | (+0.288, +0.289, +0.288) | -0.415 / -0.415 | (+0.000, -0.877, +0.000) | (-0.000, +0.877, +0.000) | (1.032, 0.526, 0.071) | 0.466 / 0.466 | 1003 | 2659 |
| k2_111_egp | -572.498838052 | +6.195 | 300 | no (5.4e-06) | 2.393 | +1.673 | +0.053 | (+0.026, +0.026, +0.041) | -0.262 / -0.262 | (+0.000, -0.030, +0.702) | (-0.000, +0.030, +0.702) | (0.845, 0.506, 0.290) | 0.768 / 0.768 | 1511 | 2647 |
| k2_111_egp_b01 | -572.498963884 | +6.069 | 300 | no (1.1e-04) | 2.382 | +1.675 | +0.052 | (+0.024, +0.024, +0.041) | -0.253 / -0.253 | (-0.000, -0.027, +0.651) | (-0.000, +0.027, +0.652) | (0.793, 0.506, 0.341) | 0.831 / 0.831 | 1427 | 2650 |
| k2_111_egp_c45 | -573.215185990 | +3.300 | 150 | no (2.1e-06) | 1.770 | +1.715 | +0.063 | (+0.023, +0.023, +0.063) | -0.198 / -0.198 | (-0.000, -0.041, +0.498) | (-0.000, +0.041, +0.498) | (0.636, 0.443, 0.474) | 0.316 / 0.317 | 1699 | 3534 |
| k3_111_a1g_from2 | -572.519812696 | +0.000 | 29 | yes | 2.654 | +1.691 | +0.032 | (+0.019, +0.019, +0.019) | -0.224 / -0.224 | (-0.000, -0.009, +0.000) | (-0.000, +0.009, +0.000) | (0.155, 0.454, 0.996) | 0.039 / 0.039 | 520 | 2793 |
| k3_111_cplxP_from2 | -572.492305133 | +27.508 | 28 | yes | 2.386 | +1.705 | +0.516 | (+0.298, +0.298, +0.298) | -0.425 / -0.425 | (+0.000, -0.884, +0.000) | (-0.000, +0.884, +0.000) | (1.043, 0.474, 0.069) | 0.038 / 0.038 | 516 | 2635 |
| k4_111_a1g_c45 | -573.257750416 | +0.000 | 18 | yes | 2.029 | +1.739 | -0.001 | (-0.001, -0.001, -0.001) | -0.163 / -0.163 | (+0.000, -0.001, -0.000) | (+0.000, +0.001, -0.000) | (0.135, 0.384, 0.987) | 0.041 / 0.041 | 1465 | 3722 |
| k4_111_a1g_from2 | -572.538592658 | +0.000 | 32 | yes | 2.507 | +1.697 | +0.033 | (+0.019, +0.019, +0.019) | -0.224 / -0.224 | (-0.000, -0.009, +0.000) | (-0.000, +0.009, +0.000) | (0.156, 0.441, 0.996) | 0.047 / 0.047 | 834 | 2874 |
| k4_111_cplxP_c45 | -573.247659852 | +10.091 | 18 | yes | 1.980 | +1.743 | +0.624 | (+0.361, +0.361, +0.361) | -0.465 / -0.465 | (+0.000, -0.903, +0.001) | (+0.000, +0.903, -0.001) | (1.041, 0.394, 0.065) | 0.049 / 0.049 | 1711 | 3553 |
| k4_111_cplxP_from2 | -572.511492399 | +27.100 | 35 | yes | 2.237 | +1.710 | +0.519 | (+0.300, +0.300, +0.300) | -0.426 / -0.426 | (+0.000, -0.886, -0.000) | (-0.000, +0.886, -0.000) | (1.045, 0.461, 0.070) | 0.048 / 0.048 | 908 | 2728 |
| k4_111_egp_from2 | -572.536524308 | +2.068 | 200 | no (2.6e-08) | 2.442 | +1.703 | +0.057 | (+0.027, +0.027, +0.044) | -0.247 / -0.247 | (-0.000, -0.030, +0.640) | (+0.000, +0.030, +0.640) | (0.786, 0.442, 0.358) | 0.071 / 0.071 | 4518 | 2761 |
