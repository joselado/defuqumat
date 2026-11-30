# Stage 7a: a complex orbital order with spin-orbit coupling and a U, measured on FeO (2026-11-30)

This note records Stage 7a of `plans/spin-orbital-model.md`. It is a measurement, and nothing
in `defuqumat/` was changed. The question is whether the complex order of the t2g-derived
doublet, the one along $\tau^y$ that carries an orbital moment along the threefold axis,
is a stationary solution of DFT+U with spin-orbit coupling, and how its energy compares with
the real orders of Stage 1.

__RESULT__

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
warning about the seed (`probe.log`, the runs below). `seed_occupations` takes a complex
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
  `-sqrt(20) w(1 0 1)_0` of `tensor_moments`, another code path (the spinor decomposition of `tensormoments.py`), to 2.2e-16 on every run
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

__TABLES__

## Files

- `so_common.py`: the cell, the basis, the seeds and the read-out.
- `probe.py`/`probe2.log`: the regime, the basis and `<L>` of every seed, no SCF (D22).
- `run_soc.py`: one seeded run; `runs/<mesh>_<axis>_<label>.json`/`.npz` hold the result
  (energy, moments, `tau`, fillings, `ns`, the seed). `logs/` holds the D22 logs with the
  per-iteration output, and `chain*.sh` the chains that ran them through `slot.sh`.
- `table.py`: the tables above from `runs/*.json`, no SCF.
- `PREDICTION.md`: the prediction for the control, written before its run.
