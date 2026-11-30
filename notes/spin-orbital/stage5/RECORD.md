# Stage 5: the exchange from one state by the force theorem (2026-11-30)

This note records Stage 5 of `plans/spin-orbital-model.md`. It holds the review of the design
(`DESIGN.md`), the sign of arXiv:2009.01910 traced to its source, the number of every check,
the exchange of FeO in its two orbital states with the acceptance numbers, the chi0 check, the
comparison with a mapping, the metal, and what is open. The notebook, the guide section, the
README row and the `PLAN.md` entry come in the later pass for all stages.

## What was built

- **`defuqumat/wannier/exchange.py`**, host NumPy on arrays. `exchange_sum` gives `X_ab(q)` on
  the whole mesh, the moments `m_a = Tr (rho_up - rho_dn)_aa` of the model, the site energies
  `M_a`, and the three parts of the closure. `J_ab = s_a s_b X_ab`. `home_gauge`,
  `real_space`, `orbital_table` (the contractions `"up"`, `"down"`, `"symmetric"` in any basis),
  `block_moments`, `fermi_level_for_count`. The q loop uses a left factor `c_up^+ Delta_a` that
  does not depend on `q`, and batched products. A 12^3 mesh of 9 functions takes 43 s here.
- **`defuqumat/workflows/exchange.py`**. `ExchangeResult` (bonds at the nearest image with ties
  shared, `shells`, `jq` on the mesh and between its points, `along`, `luttinger_tisza` with
  `is_exact` and `spread`, `orbital_resolved`, `write`), `exchange_result`, `spin_overlap`,
  `require_an_exchange_regime`, `exchange_from_wannier` (the bounds, `kmesh=`, `sum_degauss=`),
  `run_exchange`, `ExchangeBasisError`.
- **`run_wannier(keep_states=True)`** keeps the `PlaneWaveStates` of the solved bands on the
  result (`WannierFunctions.states`). One keyword and one field.
- **`Calculator.get_exchange(num_wann, projections, **options)`**: the regime guard, then the
  ground state, then one delegation. The guard runs before the SCF, so a refused regime costs no
  SCF.
- **`defuqumat/tddft/siteexchange.py`**: the site fields `beta_a(G)` of the chi0 check, with the
  Hubbard channel, the site energies, and `X_ab(q) = -Omega conj(beta_a^+ X_0 beta_b)`.
- `wannier/interpolation.py` gained `hamiltonian_at`, the matrix that `interpolate`
  diagonalises.

## The review of the design

I read `DESIGN.md` against the code and the papers. The formula, the prefactor, the home gauge,
the smearing argument and the closure hold, and the numbers of its tables are reproduced to the
digit (section "The arrays"). Six points differ, all small, and each is implemented in the
corrected form.

1. **The supercell check now decides the sign of the moments.** The design says the supercell
   difference carries `s_a s_b` on both sides and so cannot see it. That is true when the signs
   of both sides come from the module. In the test the sign of each moment is taken from the
   supercell's own density matrix, `sign Tr (rho_up - rho_dn)` on the index set of the site, with
   a real-space `eigh` and nothing of the module. The test then compares the module's signed
   `J` with `-s_a s_b` times the curvature. So the one check that is independent of the formula
   fixes both the overall sign and the factor `s_a s_b`. On the equal-channel model the pair
   across the two sublattices has `s_a s_b = -1`, and without the factor it fails
   (`+0.024748` against `-0.024748`).
2. **Two Fermi levels are read from `System.two_fermi_energies`, not from `fermi_energy is None`.**
   `SCFResult.fermi_energy` is not `None` under `tot_magnetization` (the silicon magnet of the
   tests has one), so the design's test could not fire. The refusal is in
   `require_an_exchange_regime`, before the SCF.
3. **The silicon overlap test, as designed, could not fail.** With both channels solved alike,
   the two channels of unpolarized silicon come out bit for bit the same, and `S(R)` is the
   identity to `1.2e-15`. That is a set against itself. The down channel is now solved at
   `conv_thr = 1e-6`, which turns the triplet at Gamma by `2.3e-4`. `S(R)` is then the identity
   to `8.5e-8`, and with the bands of the down set read in reverse it is `1.35` away.
4. **The reference for 1710.07533.** The design cites it for Eq. A.1 and A.3 without authors.
   It is Yoon, Kim, Sim, Jang, Ozaki and Han. Its Eq. A.1 is `(1/pi) Im int Tr[V^dn-up G^up
   V^up-dn G^dn]` with `V = (H_dn - H_up)/2`, which is `(1/4 pi) Im int Tr[Delta G_up Delta
   G_dn]`, the sign and the prefactor of the code with pairs counted twice. Its Eq. A.3 keeps
   `l1` and `l2`, the orbital indices of the up states on the two sites: our `"up"` contraction.
5. **The ligand share of the closure** is reported as one number for all ligands together. The
   closure parts are built from one operator per part, so a share per ligand atom would need one
   operator per atom. The per-atom report has the norm of `Delta` and the moment.
6. **The trial sites.** The design assumed the first recipe of Stage 4 (every site at its image
   nearest the origin). The review of Stage 4 replaced it with the sites as given and
   `guiding_centres=True`. So `function_cells` is zero on FeO and the home gauge does nothing
   there. The home gauge is still tested, on a random model with five functions in other cells
   (`_CELLS` of `test_exchange.py`), and on silicon with a site one cell away.

Two findings go beyond corrections. **The second assumption of the model fails on the stand-in
cell by more than the exchange**: the spin splitting of the Fe-O hopping, kept along `z`,
carries -177 meV per Fe of the restoring torque, against `sum_j J_ij s_i s_j` = 108 meV
(section "The closure in meV"), and the Wannier route gives 114 meV for the energy difference
per Fe of the two orders where the chi0 route gives 77 and the SCF energies 68.6. And the norm
`n_off` is a poor measure of it: 0.06 on FeO, 0.43 on nickel, where the closure in meV says
22 meV against `J'(0)` = 138 meV. The closure in meV, beside `sum_j J_ij s_i s_j`, is the
number to read.

## The sign of arXiv:2009.01910, traced

The paper (He, Helbig, Verstraete and Bousquet, the TB2J paper, v2) was read in its HTML
rendering. Its conventions, verbatim in substance:

- Eq. (1): `E = -sum_{i != j} J_ij S_i . S_j`, every pair twice, unit spins; "positive exchange
  J values favor ferromagnetic alignment". The same as ours with pairs counted twice.
- Eq. (5): `G(k, eps) = (eps S(k) - H(k))^-1`, integrated on a semicircle in the upper half
  plane, so the retarded `G`. The same as the design's check.
- Eq. (7) and the text: `Delta_i = p_i^up - p_i^dn = 2 p_i^z`, so `Delta = H_up - H_dn`. It
  enters squared, so it cannot flip the sign.
- Eq. (19): `J_ij = -(1/4 pi) int^{E_F} Im Tr(Delta_i G^up_ij Delta_j G^dn_ji) d eps`.

None of the three conventions can give the minus. The minus comes in one step of the paper's
own derivation. Its Eq. (2) is `delta E_ij = -2 J delta S_i . delta S_j`, and its Eq. (12) is
`delta E_ij = -(2/pi) int Im Tr(delta H_i G delta H_j G)`. Together they give `J delta S_i .
delta S_j = +(1/pi) Im int Tr(delta H_i G delta H_j G)`. The spin trace with `G = G0 + G^z
sigma_z` and a turn perpendicular to `z` gives `2 delta S_i . delta S_j Tr_orb[p_i (G0 p_j G0 -
G^z p_j G^z)]`, so `J = +(2/pi) Im int Tr[p (G0 G0 - Gz Gz) p]`, a positive prefactor. The
paper then defines `A^uv = -(1/pi) int Tr(p G^u p G^v)` (Eq. 14) and writes `J = Im(A^00 -
A^zz)` (Eqs. 15 and 18). That is the opposite sign. With `G0 G0 - Gz Gz = (G_up G_dn + G_dn
G_up)/2` and `Delta = 2 p^z`, Eq. (19) follows from Eq. (18), so the minus of Eq. (19) is the
`-1/pi` of Eq. (14). (The factor between Eq. (12) and Lloyd's formula, which gives
`-(1/2 pi)` per ordered pair, is a separate question and does not touch the sign.)

Two numbers decide which sign is right, `runs/check_printed_sign.py`:

- Eq. (12)'s sign: a level at `-1` filled, a level at `0.5` empty, coupled by `v = 0.2`. The
  second-order energy is `-v^2/(b - a) = -0.0266666667`, and `-(1/2 pi) Im int Tr(G V G V)` with
  the retarded `G` gives `-0.0266666667`. So the second-order energy has the minus, as Eq. (12)
  writes it.
- Eq. (19) applied literally to the two-site model (`Delta = 3`, `t = 0.4`, both up states
  filled): `Im int Tr(Delta_1 G^up_12 Delta_2 G^dn_21) = -0.3607570511`, so Eq. (19) gives
  `J = +0.0287081340` per pair counted twice, a ferromagnetic pair. The exact energy of the pair
  has `E(pi) - E(0) = -0.1048349393`: the antiparallel state is lower, and `d2E/dgamma2 / 2 =
  -0.0287081310`. So the printed sign calls an antiferromagnetic pair ferromagnetic.

What we cannot tell from the text is whether the published code integrates from `E_F` down (which
would undo the minus) or whether the misprint is in the paper only. The code here does not use the
printed sign. **The sign is fixed by the supercell's mixed second difference, with the moment
signs read from the supercell itself, in the convention `E = -sum_pairs J e_i . e_j` with pairs
once**, and by the two-site model at both references.

## The arrays (step 1)

`tests/unit/test_exchange.py`, 17 tests, 31 s here. Every number below is in `runs/supercell_check.log`.

- **The two-site model.** `-0.0574162679` at the ferromagnetic reference and `-0.0481112833` at
  the antiferromagnetic one, each the curvature of the exact `E(gamma)` (fourth-order stencil,
  bound `1e-7`). The block-angle coupling alone is `+0.0481112833` there, the guard.
- **The supercell difference**, eight cases, the random model of the design with five of its
  seven functions moved to other cells, a 3x2x2 mesh. The design's numbers come back:
  `-0.004241099` (insulator, steps), `-0.016739801` (Gaussian metal), `-0.017467224`
  (Methfessel-Paxton `J_00(1,0,0)`), `-0.002636280` (cold `J_01(1,1,0)`), `-0.014316065`
  (Fermi-Dirac written out in the test). Over the 30 pairs the Richardson value is the module's
  to between `2e-11` and `8e-9`, and the error ratios are 3.98 to 4.00.
- **The degenerate branch.** On the equal-channel model the formula without `df/de` misses the
  supercell by more than `1e-3` on `J_00(1,0,0)` and `J_01(0,0,0)`; with it, by `2e-9`.
- **Free against internal energy.** On the Gaussian metal, `J_01(0,0,0)`: the free energy is
  the formula's to `3e-10`, the internal energy misses by `3.2e-3`.
- **`H(R)` by an eigenvector.** The supercell of `wannier_hamiltonian`'s `H(R)` has the
  eigenvector `exp(2 pi i k.R) conj(v[k,b,n])` to `1e-12`; the transposed reading fails by more
  than `0.1`. `hamiltonian_at` gives `v^+ e v` on the mesh to `1e-12`.
- **The closure** is `-M_a` to `1e-10` relative, with a ligand and splittings between atoms
  that carry a part of the torque. A real model has `max |Im X(R)| < 1e-12`. With the two
  channels exchanged every moment changes sign and `J` is the same to `1e-12`.
- **The orbital tables** each sum to `X_ab(R)` to `1e-12`; `"up"` and `"down"` differ entry by
  entry by more than `1e-4` in the functions as they are, and agree to `1e-12` in the
  eigenbasis of `Delta`.

## The result object (step 2)

- **The phase of `J'(q)`, by a spiral on the supercell** (`runs/spiral_check.log`, a real model).
  Every site turned by a small polar angle with the azimuth `2 pi q.R + phi_a`; the second-order
  energy per cell against `(1/2) sum t_a t_b [-delta_ab M_a - Re(exp(i(phi_b - phi_a)) X_ab(q))]`
  with `X` rebuilt from `jq`:

  | q | Richardson | predicted | with the conjugate phase |
  |---|---|---|---|
  | (0, 0, 0) | -0.06480842 | -0.06480845 | -0.06480845 |
  | (1/3, 0, 1/2) | -0.05778693 | -0.05778697 | -0.05309967 |
  | (1/3, 1/2, 1/2) | +0.03418327 | +0.03418327 | +0.02453267 |

  At `q = 0` the two phases agree, so only a generic `q` with `a != b` sees the convention.
- The bonds are the canonical members of `sublattice_exchange`, each pair once, and give
  `J'(q)` back on the mesh to `1e-12`; `J_ab(R) = J_ba(-R)` to `1e-12`.
- A simple cubic lattice with a first-neighbour `J`: `J'(q) = 2 J sum cos 2 pi q_i` off the mesh
  to `1e-14`, three canonical pairs in the first shell, and Luttinger-Tisza at Gamma for `J > 0`
  and at `R` for `J < 0`, exact. Two sublattices with an imbalanced eigenvector: `is_exact` is
  False.

## The plane-wave side (step 3)

`tests/unit/test_exchange_workflow.py`, 14 tests, 23 s here, on silicon at `nspin = 2` (2x2x2,
`nosym`, 12 Ry). The overlap test of the review, point 3. A site with no moment is refused by
`min_moment` before any acceptance number. The two sets must be the two channels, with their
states. A basis above a bound is `ExchangeBasisError` with the number, the bound and the keyword,
and with the bound raised it runs and records it. `kmesh` equal to the Wannier mesh gives the
direct sum's `J` to the bit (the same points; the level found again to the bit). Two Fermi
levels are refused by the facade before the SCF. Every refusal of `require_an_exchange_regime`
fires on a stand-in calculation. The Wannier files that `keep_states` touches pass alone with
`-m "not slow"` (section "Tests").

## FeO (step 4)

The numbers of this section are those of `vertex="onsite"`, the only vertex of the first
pass. The bond vertex, now the default, is in "The vertex".

The cell of Stage 1.0 at 4x4x4 under the seed's group (12 operations for the a1g state, 4 for the
ordered state), the recipe of Stage 4 after its review: Fe s and d, O p, the sites as given,
`guiding_centres=True`, projection only, `num_bands = 24`, the outer window from `E_F - 15` eV,
frozen to `E_F + 2` eV. All on D22, one thread each, `runs/run_exchange_feo.py`. The a1g state
is the ground state: `E = -174.5730275336` Ry, the Stage 4 number to `1e-9` Ry.

### The acceptance numbers

| state | recipe | eta_2 (eV) | occupied mismatch (Ry) | d_S per Fe | n_off (ligands, between) | closure: sites, ligands, between |
|---|---|---|---|---|---|---|
| a1g, AF | recipe | 0.01352, 0.01352 | 8.5e-15 | 0.00491, 0.00486 | 0.0617 (3.5e-8, 0.0617) | 1.01361, 2e-9, -0.01361 |
| ordered, AF | recipe | 0.01403, 0.01403 | 8.2e-15 | 0.00509, 0.00502 | 0.0574 (4.8e-8, 0.0574) | 1.01269, 4e-10, -0.01269 |
| a1g, FM | recipe | 0.00842, 0.01279 | 1.3e-14 | 0.00455, 0.00463 | 0.0872 (0.0652, 0.0578) | 1.00814, 0.00482, -0.01296 |
| a1g, AF | minimised, no group | 0.01345, 0.01345 | 5.3e-14 | 0.01567, 0.01571 | 0.0848 (8e-7, 0.0848) | 1.02433, 2e-8, -0.02433 |
| a1g, AF | d + p, frozen to E_F + 0.5 eV | 0.0865, 0.0865 | 8.2e-15 | 0.00593, 0.00594 | 0.0581 (3.4e-8, 0.0581) | 1.01278, 3e-9, -0.01278 |
| ordered, AF | minimised, no group | 0.0126, 0.0126 | 4.0e-14 | 0.0201, 0.0206 | 0.0832 (9e-7, 0.0832) | 1.02396, 3e-8, -0.02396 |
| ordered, AF | d + p, frozen to E_F + 0.5 eV | 0.0768, 0.0768 | 7.8e-15 | 0.00587, 0.00588 | 0.0515 (4.4e-8, 0.0515) | 1.01255, -4e-10, -0.01255 |

- The O block of `H_up - H_dn` is zero by symmetry in the antiferromagnetic cell, as the design
  derived: `||Delta_O||_2 = 2.2e-8` Ry and an O moment of `7e-7`. In the ferromagnetic cell it is
  `0.0415` Ry and the O moment `0.237` in the model, and the ligand blocks carry 0.48 per cent of
  the torque.
- **The overlap of the same channel solved twice** (`conv_thr` 1e-10 and 1e-7), on the ultrasoft
  dataset with its augmentation: `S(R)` is the identity to `2.0e-8`. So `overlap_with` carries
  `qq` at zero momentum transfer, and `d_S` of 0.005 is the distance between the up and the
  down functions, not a defect of the overlap.
- The model moments are 3.662 (a1g, AF), 3.666 (ordered, AF), 3.763 (a1g, FM) per Fe; the SCF
  site moments are 3.379 (AF) and 3.463 (FM) mu_B. `max |Im J| = 5e-9` meV.

### The bounds

The rule of the design: the bound is the geometric mean of the largest accepted value and
the smallest refused one, if they are more than a factor 4 apart; otherwise the number does not
separate a good basis from a bad one, and no refusal is built on it.

- **eta_2 separates.** Accepted 0.0084 to 0.0140 eV, refused 0.0768 and 0.0865 eV, a factor
  5.5. At the default bounds (`runs/checks_b_af_k4.json`) the recipe passes, and the d + p basis
  is refused with `ExchangeBasisError: ... eta_2 off the mesh 0.0865, 0.0865 eV against 0.03
  eV`. The same branch refuses the 2x2x2 mesh of FeO, whose eta_2 is 0.125 eV. The geometric mean is 0.035 eV; the bound in force stays at 0.03 eV, the bound of the
  Stage 4 slow file, which is inside the gap.
- **d_S does not.** Accepted 0.0046 to 0.0051; refused 0.0059 (d + p) and 0.0157 and 0.0201
  (minimised). The smallest refused is 1.16 times the largest accepted, and the minimised
  bases alone are 3.1 times. The overlap measures what it was built for, the minimisation
  turning the two channels apart (three to four times the recipe), but not by the factor the
  rule asks. **No default bound** (`MAX_OVERLAP_DISTANCE = None`); it is reported, and bounded
  when given.
- **n_off does not.** Accepted 0.057 to 0.087, refused 0.052 to 0.085: the two sets overlap.
  On nickel it is 0.43 (section "The metal"), so the placeholder 0.2 would refuse every metal.
  **No default bound** (`MAX_OFFSITE_SPLITTING = None`).
- **The occupied states on the mesh** are the run's to 4e-14 Ry in every basis, so the bound of
  1e-8 Ry never decides here; it guards a frozen window that does not hold the occupied
  states.
- **So nothing refuses the minimised basis by a number**, while it moves `J_2` by 23 per cent.
  What keeps it out is the recipe: `run_exchange` defaults to projection only. A user who asks
  for a minimisation gets it, with `d_S` three times the recipe's on the result.

### J of FeO per shell

The numbers of this section are those of `vertex="onsite"`, the only vertex of the first
pass. The bond vertex, now the default, is in "The vertex".

These are the numbers of the first pass, the onsite blocks turning alone. Section "The closure
in meV" says what they leave out, and the chi0 route gives two thirds of their size.

`J` in meV, `E = E_0 - sum_pairs J e_i . e_j`, each pair once, unit vectors; a negative `J` is
antiferromagnetic. The first shell has twelve neighbours at 3.065 A: six on the same
sublattice (three pairs per cell for each Fe) and six on the other one. The second has six at
4.334 A, all on the other sublattice, the 180 degree Fe-O-Fe bond.

| state | first shell, same sublattice | first shell, other sublattice | second shell | third (5.31 A) | fourth (6.13 A, folded at 4x4x4) |
|---|---|---|---|---|---|
| a1g, AF | +0.306 (Fe1 and Fe2) | -0.549 | -17.981 | -0.034 mean | -0.584 mean |
| ordered, AF | -0.311 (2), -0.232 (1) | +0.784 (4), -1.446 (2) | -18.172 (4), -17.388 (2) | -0.043 mean | -0.534 mean |
| a1g, FM | +0.102 (Fe1), +0.166 (Fe2) | -1.163 | -26.376 | -0.035 mean | -0.379 mean |
| a1g, AF, minimised | | | -22.124 | | |
| ordered, AF, minimised | -0.742 (2), -0.575 (1) | +0.437 (4), -1.883 (2) | -22.56 (4), -21.67 (2) | | |
| a1g, AF, d + p in the gap | | | -20.653 | | |
| ordered, AF, d + p in the gap | | | -20.58 mean, spread 0.83 | | |

- The second shell is the exchange of this cell by two orders of magnitude, and the orbital
  order splits it: in the ordered state the six bonds go as four at -18.17 and two at -17.39 meV,
  a spread of 0.78 meV. The first shell changes sign on four of its six antiparallel bonds.
- **The supercell difference on the real hoppings** (a1g, AF; 2304 states, the moment signs from
  the supercell): `J_22(-1,0,1)` gives 0.305235, 0.305835, 0.305986 meV for angles 0.08, 0.04,
  0.02, Richardson 0.306036 against the module's 0.306035; `J_23(-2,0,0)` gives -17.94629,
  -17.97202, -17.97846, Richardson -17.98061 against -17.98060. The supercell reads the signs
  +1, +1 and +1, -1.
- **Luttinger-Tisza.** a1g, AF: the largest eigenvalue of `J'(q)` is at `q = 0` with the
  reference's vector, 107.64 meV, exact: the bonds find the reference stable on this mesh.
  The model's own energy does not: one Fe block turned alone lowers it (section "The closure
  in meV").
  Ordered state: 110.38 meV at `q = (0, 1/2, 1/2)` against 100.24 at the reference, with an
  imbalanced vector, so a bound only. a1g, FM: 170.4 meV at `q = 0` with the antiparallel
  vector, against a reference of -168.6 meV: the theorem at the ferromagnetic state finds it
  unstable towards the antiferromagnet, as the energies say.
- **The minimised basis moves `J`.** Minimised without the group, `d_S` triples (0.0157), the
  torque between atoms doubles (2.4 per cent), and `J_2` goes from -17.98 to -22.12 meV, 23 per
  cent. So the recipe's projection only is not a detail.

## The chi0 check (step 5)

### The gate

FeO a1g with its U under `nosym` and `noinv`, 2x2x2, `nbnd = 40`, `ecut_response = 60` Ry
(2135 plane waves and 50 Hubbard pairs): the Goldstone residual is **0.0156** with the Hubbard
channel, against the gate of 0.02, and 0.431 from the plane waves alone. So ultrasoft with the
simplified U is admitted, and the check is read. (`runs/gate_b_af_k2_n40_e60.json`, 106 s.)

### The site energies, the row sum and J at 4x4x4

The a1g state under `nosym` and `noinv` (64 k-points), `nbnd = 40`, `ecut_response = 60` Ry,
four points of the mesh (`runs/chi0_k4_n40_e60_r1.json`, 113 s for the SCF and about 280 s per
`q` on one D22 core). The Wannier side is the recipe on the same SCF; the run lifted its
bounds, and its numbers are inside the defaults (eta_2 0.0135 eV against 0.03).

- **The Goldstone residual is 0.0152.** The site energies of the two routes agree:
  `M_a` = -956.69 mRy from `int w_a B_xc m` plus the Hubbard term, against -957.06 mRy from
  `Tr[Delta_a (rho_up - rho_dn)]/2`, 0.04 per cent. The row sum over the whole field is
  947.93 mRy against `-M_a` = 956.69, 0.9 per cent, the size of the Goldstone residual.
- **The conjugation is decided.** At `q = (0, 0, 1/4)`, `X_12` is `6.917 - 6.917i` meV on the
  chi0 route and `19.116 - 19.116i` on the Wannier route: both have the phase `exp(-i pi/4)`,
  which inversion about Fe1 with Fe2 at `(1/2, 1/2, 1/2)` requires. Without the conjugation
  the chi0 route gives `6.917 + 6.917i`. At `q = 0` and at `(1/2, 1/2, 1/2)` the two cannot be
  told apart.
- **The sign and the pair convention agree; the size does not.**

  | q | X_12, chi0 (meV) | X_12, Wannier | X_11(q) - X_11(0), chi0 | X_11(q) - X_11(0), Wannier |
  |---|---|---|---|---|
  | (0, 0, 0) | 77.10 | 114.03 | 0 | 0 |
  | (0, 0, 1/4) | 6.92 - 6.92i | 19.12 - 19.12i | -8.31 | +8.58 |
  | (1/4, 1/2, 3/4) | -0.18i | 0.00 | -28.14 | +4.93 |
  | (1/2, 1/2, 1/2) | -0.15i | 0.00 | +2.01 | +7.29 |

  `J'_12(0) = -X_12(0)` is the energy difference per Fe of the two orders (section "The
  mapping"): **77.1 meV from chi0, 114.0 meV from the Wannier route, 68.6 meV from the two
  SCF energies.** So the chi0 route, which has no Wannier function in it, is 12 per cent above
  the energies, and the Wannier route 66 per cent. The dispersion inside one sublattice
  differs too, at a size of 5 to 30 meV against `X_12(0)` of 77 to 114 (the next section says
  which of it is beyond the noise). No factor of
  2, no sign and no transposition separates the two routes; what separates them is the
  definition of a site, which is the second assumption of the model (next section).
- At 2x2x2 (`chi0_k2_n40_e60_r1.json`, Goldstone 0.0156): `X_12(0)` is 140.70 meV against
  187.03 from the Wannier side, whose eta_2 is 0.125 eV there, so its bonds are not bonds of
  the crystal; the site energies agree to 0.3 per cent (-927.40 and -930.41 mRy).

### The convergence of the chi0 side

At 2x2x2 (`runs/chi0_k2_*.json`, `--nowannier`), meV, the site energy in mRy:

| nbnd | ecut_response (Ry) | r_m | Goldstone | M_a | X_12(0) | X_12(0, 1/2, 1/2) | X_11(q) - X_11(0) at (0,0,1/2), (0,1/2,1/2), (1/2,1/2,1/2) |
|---|---|---|---|---|---|---|---|
| 30 | 60 | 1.0 | 0.0254 | -927.40 | 144.48 | 166.94 | -87.5, -57.4, -32.6 |
| 40 | 60 | 1.0 | 0.0156 | -927.40 | 140.70 | 163.12 | -86.4, -55.9, -32.7 |
| 60 | 60 | 1.0 | 0.0083 | -927.40 | 141.33 | 164.92 | -87.2, -56.8, -32.7 |
| 40 | 30 | 1.0 | 0.0380 | -927.40 | 145.11 | 129.06 | -88.6, -60.4, -31.1 |
| 40 | 45 | 1.0 | 0.0193 | -927.40 | 119.98 | 177.79 | -100.5, -70.6, -34.9 |
| 40 | 60 | 1.1 | 0.0156 | -932.04 | 139.05 | 161.89 | -82.2, -51.6, -32.4 |

- **The bands are converged**: from 30 to 60 bands `X_12` moves by 2.7 per cent and the
  differences on one sublattice by 1.5 meV, while the Goldstone residual falls from 0.025 to
  0.008.
- **The response sphere is not.** From 30 to 60 Ry `X_12(0)` reads 145.1, 120.0, 140.7, not
  monotonic, a spread of 18 per cent of its value, and `X_12(0, 1/2, 1/2)` 129.1, 177.8, 163.1.
  arXiv:2204.04169 needs about 73 Ry for 5 per cent; the dense grid of FeO at 240 Ry allows
  more, and the cost per `q` grows as the square of the sphere.
- **The radius is not the issue**: 10 per cent more on `r_m` moves `X_12(0)` by 1.2 per cent
  and `M_a` by 0.5 per cent, as the plateau of arXiv:2204.04169 says.
- **The measured tolerance of the chi0 route is therefore about 18 per cent**, set by the
  sphere, carried as a relative spread from 2x2x2 to 4x4x4. At 4x4x4 the chi0 route gives
  `X_12(0) = 77 +- 14` meV. The Wannier route's 114 meV is outside it, and so the check fails
  the design's first tolerance (20 per cent of `max |J'|`) and its measured one. The energies'
  68.6 meV is inside it.
- The differences inside one sublattice move by 16 per cent of their size with the sphere,
  not by their size. So at 4x4x4 the disagreement with the Wannier route at
  `(1/4, 1/2, 3/4)`, -28.1 against +4.9 meV, is outside the noise, and at `(0, 0, 1/4)`, -8.3
  against +8.6, it is at twice the noise.

**The verdict of the check.** The chi0 route and the Wannier route agree on what the check can
exclude without a tolerance: the sign, the pair convention (pairs once), the absence of a
factor of 2, the conjugation and the site phase, and the site energies to 0.04 per cent. They
disagree on the size of `J`, 77 +- 14 against 114 meV for `J'_12(0)`, beyond the measured
tolerance of the chi0 route. The difference is in the definition of a site, measured in the
next section.

### The closure in meV, the measured suspect

The closure fractions of the table above hide a number larger than the exchange. For the a1g
state at 4x4x4 (`runs/checks_b_af_k4.json`), per Fe: `-M_a` = 13021.4 meV, the sites take
13198.6 meV, the ligand blocks 0.00003 and the elements between atoms **-177.2 meV**.

- **By the kind of pair**, the part between atoms is Fe-O -165.3, Fe-Fe across -14.4, Fe with
  its own images -3.2, O-O across +1.6 and O with its own images +4.1 meV. So it is the spin
  splitting of the Fe-O hopping, which the first pass keeps along `z`.
- **Turning one Fe block alone lowers the energy of the model.** On the supercell of the real
  hoppings (2304 states, the Fe1 block of the home cell turned, angles 0.08, 0.04, 0.02) the
  curvature is -69.486, -69.519, -69.527 meV, Richardson -69.530, against `-M_a - X_aa(R=0)` =
  -69.530 meV from the model. The bonds say `sum_j J_ij s_i s_j = +107.64` meV for the same
  turn. The difference, 177.2 meV, is the part between atoms. So the theorem's bonds describe
  a reference that is stable (Luttinger-Tisza at `q = 0`, exact), while the model's own energy
  is not stable against one turned block: both statements hold, and they differ by the Fe-O
  splitting.
- **The chi0 route has the opposite remainder.** Its sites take `X_aa(0) + X_ab(0)` =
  12777.6 meV at 4x4x4 against `-M_a` = 13016.4, so 238.8 meV below. Two halves of about equal
  size: the row sum over the whole field is 12897.4 meV, so 119.8 meV is the field outside the
  Fe spheres, and the 119.0 meV between the row sum and `-M_a` is what the truncated response
  misses (the Goldstone residual). The two routes leave out parts of the field of opposite sign
  and of the size of the exchange.
- **In the other bases and states**, per Fe: the ordered state -165.4 meV between atoms; the
  minimised bases -316.1 (a1g) and -311.9 meV (ordered), twice the recipe's; the ferromagnet
  -174.7 meV between atoms and +64.9 meV on the O blocks, which do not turn.
- **A probe that shares the splitting out** (`runs/run_vertex.py`, not a method of the
  library): atom `a` turns `(P_a S + S P_a)/2` of the whole splitting `S = H_up - H_dn`, so that
  the Fe-O splitting turns half with the Fe and half with the O, which stays along `z`.
  `J'_12(0)` goes from -114.0 to **-93.7 meV**, `J_2` from -17.98 to -16.63 meV, and the
  single-site curvature from -69.5 to +15.5 meV (the bonds: 89.5). So the splitting between
  atoms accounts for about half of the gap between the Wannier route and the chi0 route.
  This is a lead and not a result: the shared vertex is one choice among several, and the O
  halves still do not turn.

## The mapping (step 6)

The numbers of this section are those of `vertex="onsite"`, the only vertex of the first
pass. The bond vertex, now the default, is in "The vertex".

The a1g state in its two collinear orders in the same two-Fe cell, at 4x4x4 under the group of
the seed (12 operations), from the same a1g seed. Both stay in the a1g solution: the occupied
minority orbital has an overlap of 1.0000 with a1g in both.

| order | E (Ry per cell) | gap (eV) | site moment (mu_B) | model moment |
|---|---|---|---|---|
| AF (AFII) | -174.5730275336 | 1.771 | +-3.379 | +-3.662 |
| FM | -174.5629472472 | 0.799 | 3.463 (O 0.229) | 3.763 |

Two states fix one combination. With unit vectors and pairs once, every Fe1-Fe2 pair is
antiparallel in the AF order and parallel in the FM one, and every Fe1-Fe1 and Fe2-Fe2 pair
is parallel in both, so `E_FM - E_AF = -2 sum_R J_12(R) = -2 J'_12(q = 0)` per cell: the
energy difference per Fe is `-J'_12(0)`, every shell included. With only the first two
shells it is `-6 J_1a - 6 J_2`, `J_1a` the six antiparallel first neighbours.

| route | E_FM - E_AF per Fe (meV) | first two shells only |
|---|---|---|
| the energies of the two SCFs | **68.6** (10.0803 mRy per cell) | |
| the theorem at the AF reference, recipe | 114.0 | 111.2 |
| the theorem at the FM reference, recipe | 169.5 | 165.2 |
| the theorem at the AF reference, minimised basis | 140.3 | |
| the theorem at the AF reference, d + p frozen in the gap | 132.5 | |
| the ordered state at the AF reference (no FM partner computed) | 109.5 | |

So both references give more than the energy difference, by 1.66 and 2.47 times, and the chi0
route at the AF reference gives **77.1 meV**, 12 per cent above it. This is not the two-site
picture, where the energy difference lies between the two references (section 3 of the
design: -0.0574 and -0.0481 around -0.0524). The measured suspect is the second assumption of
the model: the spin splitting of the Fe-O hopping stays along `z` when an Fe block turns
(section "The closure in meV"). Sharing it out moves the AF number from 114.0 to 93.7 meV.
At the FM reference the O blocks, which stay along `z`, carry +64.9 meV per Fe of the torque
beside -174.7 meV between atoms (the O moment is 0.23 in the model). What else enters the gap
to the energies is not measured: the moments change between the states (3.38 to 3.46 mu_B on
the sites, 3.66 to 3.76 in the model), and the gap of the ferromagnet is half the
antiferromagnet's (0.80 against 1.77 eV), so it is not a small turn of the antiferromagnet. The basis moves the theorem's number
by 16 to 23 per cent (recipe, d + p, minimised).

## The metal (step 7)

The numbers of this section are those of `vertex="onsite"`, the only vertex of the first
pass. The bond vertex, now the default, is in "The vertex".

Fcc nickel of `benchmarks/ni-noldau-1k.in` (ultrasoft, LDA, 24 and 288 Ry, cold smearing 0.02
Ry), the SCF on an 8x8x8 mesh under its group, Ni s, p and d Wannier functions, projection
only, `num_bands = 16`, frozen to `E_F + 2` eV, no site symmetry (with 16 bands the outer window
cuts a multiplet at Gamma). `runs/metal_k8.json`, D22, one core: the SCF 17 s, the two Wannier
runs 51 s.

- **The basis.** The occupied states are the run's to 4e-14 Ry on the mesh; `d_S` is 8.8e-5;
  the model moment is 0.736. `n_off` is 0.433 (0.99 at 4x4x4): an itinerant splitting sits on
  the s and p functions and between atoms. In meV: `-M_a` = 313.7, `X_aa(R=0)` = 153.5,
  `J'(0) = sum_j J_0j` = 138.4, and the part between atoms is +21.7 meV, 16 per cent of
  `J'(0)` (0.069 of `-M_a`). The bound of 0.2 of the design would refuse every metal, and
  the closure in meV is the number to read.
- `kmesh` equal to the Wannier mesh gives the direct sum to `1.1e-14` relative.
- **J against the mesh of the sum** (the Wannier model of the 8x8x8 run, interpolated, the
  level found again at the run's count; meV, shells at 2.425, 3.429, 4.200 and 4.849 A):

  | sum mesh | J_1 | J_2 | J_3 | J_4 | model moment | time |
  |---|---|---|---|---|---|---|
  | 8^3 (the run's) | 6.088 | 0.291 | 0.992 | 0.327 | 0.736 | |
  | 12^3 | 6.574 | 0.174 | 1.061 | 0.624 | 0.706 | 55 s |
  | 16^3 | 6.330 | 0.079 | 0.945 | 0.489 | 0.685 | 166 s |
  | 20^3 | 6.277 | 0.099 | 0.946 | 0.477 | 0.680 | 502 s |

- **J against the width of the sum** (16^3, cold smearing, the level found again at the
  run's count):

  | width (Ry) | J_1 | J_2 | J_3 | J_4 | model moment |
  |---|---|---|---|---|---|
  | 0.005 | 6.663 | -0.056 | 0.802 | 0.506 | 0.691 |
  | 0.01 | 6.439 | 0.031 | 0.821 | 0.396 | 0.678 |
  | 0.02 (the run's) | 6.330 | 0.079 | 0.945 | 0.489 | 0.685 |
  | 0.04 | 8.359 | 0.433 | 1.190 | -0.259 | 0.769 |

- So `J_1` is converged in the mesh to about 1 per cent at 16^3 and 20^3 (6.33 and 6.28 meV),
  and it moves by 5 per cent between the widths 0.005 and 0.02 Ry and by 32 per cent at 0.04
  Ry. The further shells are small and move by more than their size. The model moment moves
  too (0.74 to 0.68) when the count is held and the mesh is refined: the interpolated bands
  are not the run's off the mesh, and the model is not self-consistent. The sum on 20^3 is the
  limit of this implementation on one core (`N^2` in the number of points, 502 s); the energy
  integral of the Green's function form is the way to larger meshes and is not built.

## The vertex

`DECISION.md` asked which elements of `H_up - H_dn` an atom turns. We now use the bond vertex
by default: an atom turns its onsite block, every element between it and a ligand, and half
of every element between it and another site. Between Bloch states this is
`V_a(k, k+q) = P_a S(k+q) W + W S(k) P_a`, with `W = P_L + P_M/2`. `vertex="onsite"` stays,
since it is the convention of arXiv:2009.01910 and 1710.07533. The windows below are the
decision's, and I did not move any of them after seeing the result.

### The library and its checks

- The supercell mixed second difference now turns the same elements in real space. It runs
  on the eight cases of step 1, for both vertices, and agrees with the module to 1e-7 in the
  unit of the model. The pairs with `R != 0` see where `S(k+q)` sits.
- The toy ring of `decision_checks/toy_vertex.py` is a fast test. At `eps = -0.04` and
  `+0.04` it gives the decision's `J'_12(0)` to 2e-6: exact -17.390, onsite -22.113 and
  -11.029, bond -17.927 and -18.477, all in 1e-3. In Bloch form the module gives the
  real-space bonds of the ring to 1e-12. The two O of the ring are made different, so that
  the two first Fe-Fe bonds differ by more than 1e-4. The spiral test at a general `q` passes
  for both vertices.
- The closure now has three parts: what the sites turn, the ligand onsite blocks, and the
  rest. Under the bond vertex the rest is the elements between two ligands. It still sums to
  `-M_a` to 1e-10. `ExchangeResult.torque_balance()` gives, per site, the one-block
  curvature, `sum_j J s s` and the remainder, and `write()` prints them in meV.
- `ExchangeSum.ligand_share` is `X(V_a, S_ML)`, the part of the torque carried by the
  elements between a site and a ligand. When it is a tenth of `sum_j J s s` or more, the
  result warns and names the chi0 route as the number of record. The 0.1 is my choice and is
  not measured: silicon and nickel have no ligand share, and FeO has 1.8 times the bonds. A
  fast test shows that it fires on a model with site-ligand splitting and stays quiet when
  that splitting is removed.
- The orbital table of the bond vertex is labelled by the index on the atom
  (`contraction="site"`). It sums to `X_ab(R)` to 1e-12, with and without a rotation.
  `"up"` and `"down"` are refused there, because they belong to the onsite block.

### FeO, the a1g state, antiferromagnetic, 4x4x4, the recipe

`runs/bond_b_af_recipe.json` (`run_bond.py b af --supercell`, D22, one core) holds every
number of this table except the ligand share. The ligand share is in
`runs/bond_b_af_recipe_share.json`, a repeat of the same run without the supercell after the
share was added (147 s, the other numbers identical). The onsite column comes from the same
Wannier sets.

| | bond vertex | onsite vertex | chi0 route |
|---|---|---|---|
| `J'_12(0)` (meV) | **-86.04** | -114.03 | 77.1 +- 14 in modulus |
| `X_12(0,0,1/4)` (meV) | 10.912 - 10.912i, modulus **15.43** | 19.116 - 19.116i, 27.03 | 6.917 - 6.917i, 9.78 |
| `J_1`, other sublattice, bonds | +1.407 | -0.549 | |
| `J_1`, same sublattice, bonds | +1.035 | +0.306 | |
| `J_2`, bonds | -15.447 | -17.981 | |
| two-shell fit (`decision_checks/shells.py`), `J_1` other / `J_2` | +1.71 / -16.05 | -0.06 / -18.95 | +2.97 / -15.82 |
| one block (meV per Fe) | +89.117 | -69.530 | |
| `sum_j J s s` | 84.137 | 107.641 | |
| remainder | 4.980 | -177.172 | |
| ligand share `X(V_a, S_ML)` | -151.0 | -165.3 | |

The checks of "The numbers that decide":

1. `|J'_12(0)|` = 86.04 meV, inside 63 to 91. **Pass**, near the upper edge. The forecast was
   70 to 78.
2. `|X_12(0,0,1/4)|` = 15.43 meV, outside 6.3 to 13.3. **Fail.** The fitted `J_1` of the
   other sublattice is +1.71 meV, inside +1 to +5, and the bond itself is +1.41 meV.
3. The one-block curvature is +89.117 meV, so it is positive. It equals `sum_j J s s` plus
   the remainder, 84.137 + 4.980, to 1e-8 relative. **Pass.** The remainder is 5.0 meV per
   Fe, close to the 5.7 meV of the pair table.
4. The minimised basis (no site group, `num_iter=200`, `runs/bond_b_af_min.json`) gives
   `J'_12(0)` = -98.75 meV, which is 14.8 per cent from the recipe. Its `J_2` is -17.08 and
   -17.10 meV, which is 10.6 per cent. Both are **between 10 and 15 per cent**. Under the
   onsite vertex the same pair of bases gave 23 per cent. The remainder of the minimised
   basis is 8.1 meV per Fe.
5. The supercell of the real hoppings with the bond turn matches the module. For the
   second-shell bond Fe1-Fe2 at (2,0,0), Richardson gives -15.446990 and the module -15.446989
   meV, 1.0e-6 apart. For the first-shell bond Fe1-Fe1 at (3,0,1) it gives 1.035406 against
   1.035401, 4.7e-6 apart. The one-block curvature is 89.11722 against 89.11722. **Pass**,
   under 1e-4 meV.

### The verdict

Check 2 fails, so the result fails. The decision's list of verdicts has no entry for this
case: its fallback is written for `|J'_12(0)|` outside 63 to 91 or a negative `J_1`, and
neither happened. The verdict here follows from its "it works if all of these hold" and from
the coordinator's rule that a failed result makes the chi0 route the method of record. So
the chi0 route is the method of record on FeO, and this is open to be overruled. The bond vertex closes most of the gap to it: `J'_12(0)` goes from 114.0 to
86.0 meV against 77.1, and the first shell of the other sublattice changes sign to the side
of chi0. But `|X_12(0,0,1/4)|` is still 1.58 times that of chi0 (15.43 against 9.78 meV),
so the Wannier `J(q)` is not a controlled number on this oxide. What does not change
is the size of the ligand share. It is -151 meV per Fe against 84 meV of bonds, so `J`
depends on how the Fe-O elements turn. The toy puts the error of the bond vertex at second order
in the tail, and `DECISION.md` puts FeO's tail (about 0.04) inside the range where the toy
holds. Why it does not hold on FeO is not measured.

What I changed in the library:

- The Wannier route is kept for the orbital resolution. On FeO it warns, with the ligand
  share in meV, and it names the chi0 route (`defuqumat.tddft.siteexchange`) as the number of
  record. On nickel and on silicon there is no ligand, so there is no warning. The fast test
  checks that silicon does not warn, and the run on D22 shows the warning firing on FeO.
- `vertex="bond"` stays the default, because it is the better of the two vertices on every
  check above. The chi0 route is not behind `Calculator.get_exchange`, and making it the
  method of record behind the facade is not built.
- **The minimised basis.** Check 4 is between 10 and 15 per cent, so `num_iter > 0` stays
  refused by name, with `accept_minimisation=True` to accept it. We record the spread of 15
  per cent as the basis tolerance of the recipe. `dis_num_iter > 0` was not measured and is
  not refused.
- **The bounds.** The overlap distance and the off-site norm stay reported and unbounded. The
  remainder is reported in meV against `sum_j J s s`, with no bound yet.
- **The slow files.** `test_exchange_feo.py` now pins `vertex="onsite"` for its old numbers
  and adds the bond numbers above, including the supercell with the bond turn and the
  warning on FeO. `test_exchange_chi0.py` pins `vertex="onsite"`, since the site energies of
  the two routes agree for the onsite block. Both byte-compile, and neither was run.
- **Trap-check on this diff**: no hit. `M_a` of the bond vertex is a trace over the block of
  the atom, `Re sum_{mu in a} (S W rho_s)_mumu`, so it is invariant inside a multiplet
  (rule D4). The index order of `T^a` was re-derived from the docstring formula, with
  `S^dagger = S`, and is pinned by the supercell at `R != 0`, the toy ring and the spiral.
  The code is host NumPy and never differentiated (no `np.asarray` trap), it walks no
  plane-wave k axis (the loop over `q` in the bond table is over the model's mesh, as in the
  onsite table), and it hardcodes no dtype on the SCF path. The memory of the bond vertex
  is in the module docstring: three times that of the eigenvectors, 2.0 MB for FeO at
  4x4x4.

### The other states with the bond vertex

| state | `J'_12(0)` bond / onsite (meV) | one block | `sum_j J s s` | remainder |
|---|---|---|---|---|
| a1g AF, recipe | -86.04 / -114.03 | +89.12 | 84.14 | 4.98 |
| a1g AF, minimised | -98.75 / -140.31 | +106.09 | 97.96 | 8.13 |
| ordered state AF (`c`) | -88.27 / -109.53 | +87.61 | 83.54 | 4.07 |
| a1g FM | -150.88 / -169.52 | -90.71 | -148.89 | +58.19 |

- **The mapping.** For the energy difference per Fe the theorem now gives 86.0 meV at the AF
  reference and 150.9 meV at the FM one, against 68.6 meV from the two SCF energies. Before,
  it gave 114.0 and 169.5. The ferromagnet has its own splitting on the O (0.0415 Ry), which
  the bond vertex leaves along `z`. Its remainder is +58 meV against 149 meV of bonds, which
  is the candidate for refusal. The antiferromagnet's remainder is 5.0 meV against 84, a
  ratio of 0.06, and the ferromagnet's is 0.39. That is a factor of 6.6 between the two, so
  the rule of the design would put a bound between them. I did not set one, because one
  accepted and one refused value is not yet a rule.
- **Nickel** (8x8x8, the sum on 16x16x16, `runs/metal_k8_bond.json`). There is no ligand, so
  every element between atoms is shared, and the closure is (1, 0, 0) exactly. `J'(0)` goes
  from 138.4 to 166.8 meV. `J_1` goes from 6.09 to 7.95 meV on the run's mesh and from 6.33
  to 8.33 meV on 16^3. Nickel has no independent number here, so which of the two is closer
  to the truth is not measured.

## Tests

Each file alone with `-m "not slow"` through `tools/local/py1.sh`:

- `tests/unit/test_exchange.py`: 31 passed, 52 s. These are step 1 and step 2, with the
  supercell, the closure and the spiral run for both vertices, plus the toy ring and the
  ligand-share warning.
- `tests/unit/test_exchange_workflow.py`: 15 passed, 23 s. These are step 3, the refusal of
  `num_iter > 0`, the torque balance and no ligand warning on silicon.
- The Wannier files that `keep_states` and `hamiltonian_at` touch: `test_wannier.py` 21 passed
  (47 s), `test_wannier_onsite.py` 17 passed (61 s). These are the reruns at the final library
  code, each file alone.
- `test_facade_documentation.py` 6 passed and `test_calculator.py::test_every_get_method_is_a_delegation`
  passed. **The first passes for the wrong reason**: `get_exchange` is found in `README.md` and
  in the guide only as a substring of `get_exchange_torque`. The README row and the guide
  section of this stage are not written, and the test cannot tell.
- `trap-check` on the diff: two real hits, fixed before the last commits. `spin_overlap` walked
  the k axis with its own loop of `overlap_with`, and now goes through
  `PlaneWaveStates.overlaps` (`map_k`); the identity overlap of FeO reads 2.0e-8 both ways.
  The orbital table in the `"delta"` basis and the Luttinger-Tisza vector are not defined
  inside a degenerate multiplet (rule D4): both now say so, and the result carries the
  multiplicity of its maximum. Clean: `abs` (host NumPy, never differentiated; `d_S` is taken
  on the sites only, so the forced zero of the O block never divides), `np.asarray` in a
  differentiated path (none), the dtypes (host post-processing of a Wannier model, stated in
  the module docstrings), the caller-built k-set of the band check (`fixed_density_states`
  applies `for_spin`), the free energy (step 1), the index order (re-derived from the
  docstring formula in `exchange_sum`, `orbital_table` and `spin_overlap`, and pinned by the
  supercell, the spiral and the eigenvector tests), and the identity with one factor on both
  sides (the closure is a guard only; the supercell check now decides `s_a s_b`).

## The slow files, not run

- `tests/regression/test_exchange_feo.py`: runs A and D, the basis numbers, the shells of the
  a1g state and the supercell of the real hoppings on the second-shell bond (about 5 minutes
  on one D22 core).
- `tests/regression/test_exchange_chi0.py`: run F, the gate, the site energies of both routes
  and the row sum (about 3 minutes).

Their assertions were measured in `runs/run_exchange_feo.py b af --supercell --identity` and
`runs/run_chi0.py --kmesh 2`; neither file was run through pytest.

## Files

`runs/` holds the harness (`feo5.py`, `run_state.py`, `run_gate.py`, `run_exchange_feo.py`,
`run_chi0.py`, `run_checks.py`, `run_vertex.py`, `run_metal.py`, and `run_bond.py` for the
vertex), the local checks
(`check_printed_sign.py`, `supercell_check.log`, `spiral_check.log`) and the JSON of every D22
run. Everything on FeO and nickel ran on D22 through `slot.sh`, one thread, at most three at a
time, from the worktrees `w-soex1` to `w-soex8`.

## What is open

- **The vertex on an oxide.** The bond vertex passes four of the five checks and fails the
  dispersion: `|X_12(0,0,1/4)|` is 15.4 meV against the window of 6.3 to 13.3. So on FeO the
  chi0 route is the number of record, and the Wannier route is for the orbital resolution
  (section "The vertex"). The next form to build is the one of "What this does not settle"
  in `DECISION.md`: the site operator of the plane-wave code taken between the Wannier states.
  It gives the exact site vertex, with no ligand share.
- **The basis tolerance** is 15 per cent between the recipe and the minimised basis under the
  bond vertex. `num_iter > 0` is refused by name.
- **No bound on the remainder.** We have one accepted value (AF, 0.06 of the bonds) and one
  candidate for refusal (FM, 0.39).
- **The chi0 side.** The sphere is closed by section "The chi0 reference above 60 Ry":
  78.5 +- 1 meV at 90 Ry and 4x4x4, and the 18 per cent spread was the broken periodicity of
  the default sphere at 30 and 45 Ry. The k-mesh of the chi0 route is not converged (142.4 meV
  at 2x2x2, 78.5 at 4x4x4, 84.1 at 6x6x6), and neither is the bond vertex (86.0, 96.2 at 4x4x4
and 6x6x6); the bond vertex is above the chi0 route on every mesh, by 10 to 15 per cent. The
dispersion inside one sublattice disagrees between the routes.
- **Ferromagnetic FeO**: Fe1 and Fe2 are equivalent by a translation the code's group does not
  hold (they are two species), and their first-shell couplings differ, 0.102 and 0.166 meV, and
  their site energies by 0.23 mRy. Not traced.
- **The deliverables of step 8**: the `PLAN.md` section, the README row with its `QE` and `Elk`
  ticks, the guide section with an executed snippet and its Limits, the notebook and the timing
  statement. Without them `test_facade_documentation.py` passes only by a substring.
- **The design's test against Stage 3**, the energy of a spiral from this result against the
  design row of `energy_mapping` times the couplings, waits for the merge of Stage 3.
- **Fixed occupations**: the path of one level in the gap (`_gap_middle`) runs only for a
  fixed-occupation run whose two channels share a gap; it has no test.
- **The metal**: the sum is `N^2` in the mesh, 502 s at 20^3 on one core. The energy integral of
  the Green's function form would reach larger meshes. The model moment drifts with the mesh of
  the sum (0.74 to 0.68).
- **The printed sign** of arXiv:2009.01910: whether its code integrates from `E_F` down was not
  checked.

## The chi0 reference above 60 Ry (2026-11-30)

Runs on D22, one core each through `slot.sh`, from `62a513d1` of branch `spin-orbital-chi0`
(`runs/run_chi0.py`, the same seeds, `nbnd = 40`, `--nowannier`). The table is printed by
`runs/read_chi0_above60.py` into `runs/chi0_above60.log`. The D22 logs are in
`runs/chi0_above60_runs.log`.

**The question.** The review ("`RECORD.md` and `PLAN.md` P213 against the code and the run
files") showed that `Im X_12(0,0,1/2)` and `Im X_12(1/2,1/2,1/2)` are zero by symmetry, and
that the chi0 route read -23.7 and +17.4 meV there at 30 and 45 Ry. So the 18 per cent spread
behind "77 +- 14" was not a convergence series. We now read the convergence from the forced
zero and from `X_12(0)` itself, up to 120 Ry. This is the end of the plane-wave part of the
series: the pseudo pair density has no component beyond `|q+G|^2 = 4 ecutwfc = 120` Ry.

**The cause of the broken zero, an A/B.** `spin_response_sphere` keeps `|G|^2 <= ecut`, a
sphere centred at `G = 0`. The set of `q + G` is then not the same at `q` and at `q - G0`,
so the truncated `X_12(q)` is not periodic in `q`, and at `2q = G0` it loses the reality that
makes it zero. The branch adds `sphere_centre="q"` (`|q+G|^2 <= ecut`) to
`transverse_response`. The default is unchanged. If the centring were not the cause, the zero
would still read about 20 meV at 30 Ry on the new sphere. It reads 2.7e-8 meV.

2x2x2, meV (index 1 is `(0,0,1/2)`, 7 is `(1/2,1/2,1/2)`, 3 is `(0,1/2,1/2)`):

| ecut (Ry) | nm | Im X_12, 1 / 7, `\|G\|` sphere | Im X_12, 1 / 7, `\|q+G\|` sphere | X_12(0) | X_12(0,1/2,1/2), `\|G\|` | X_12(0,1/2,1/2), `\|q+G\|` |
|---|---|---|---|---|---|---|
| 30 | 731 | -23.705 / +15.861 | 0.0000 / 0.0000 | 145.107 | 129.058 | 151.095 |
| 45 | | +17.355 / -18.076 | 0.0000 / 0.0000 | 119.980 | 177.791 | 168.536 |
| 60 | 2135 | +0.205 / -0.177 | 0.0000 / 0.0000 | 140.696 | 163.125 | 160.916 |
| 75 | 2961 | -2.102 / +2.338 | 0.0000 / 0.0000 | 144.242 | 161.259 | 161.750 |
| 90 | 3995 | +0.326 / -0.224 | 0.0000 / 0.0000 | 142.123 | 164.016 | 163.982 |
| 105 | 4933 | +0.069 / -0.224 | | 142.210 | 163.800 | |
| 120 | 6111 | -0.112 / +0.029 | | 142.422 | 163.575 | |

- **The 60 Ry zero was luck.** On the default sphere the zero goes from 0.2 meV at 60 Ry to
  2.1 meV at 75 Ry, and stays at or below 0.33 meV from 90 Ry on.
- **`X_12(0)` settles from 90 Ry on**: 142.12, 142.21, 142.42 meV at 90, 105 and 120 Ry, a
  spread of 0.2 per cent. The 60 Ry value is 1.2 per cent below. At `q = 0` the two spheres are
  the same set, so the centring does not enter `X_12(0)`. Its 145.1, 120.0, 140.7 at 30 to 60
  Ry is the truncation of the sphere, of the same size as the broken zero.
- **At finite `q` the centred sphere is closer at low cutoff, not at 60 Ry.** The distance of
  `X_12(0,1/2,1/2)` to the 90 Ry value of the same sphere is 35.0, 13.8, 0.9, 2.8 meV at 30,
  45, 60, 75 Ry on the default sphere and 12.9, 4.6, 3.1, 2.2 meV on the centred one. At 90 Ry
  the two spheres agree to 0.03 meV.
- At 120 Ry the gather index `miller + umklapp` reaches 18 against the half box of 17 at
  `q != 0`, so it wraps there. It reaches 15 or 16 at 90 Ry. So 90 Ry is the cutoff we take.
- The Goldstone residual goes 0.0156, 0.0147, 0.0142, 0.0140, 0.0140 from 60 to 120 Ry, so
  the 0.014 left is the 40 bands, not the sphere. From 40 to 60 bands `X_12(0)` moved 0.45 per
  cent at 60 Ry (section "The convergence of the chi0 side").

**4x4x4 at 90 Ry, sphere on `|q+G|`** (`runs/chi0_k4_n40_e90_r1_cq.json` for `q = 0` and
`(0,0,1/4)`, `_cq_b.json` for the other two, two SCFs with the same energy -174.5730275334 Ry):

| | 60 Ry, `\|G\|` (the record) | 90 Ry, `\|q+G\|` |
|---|---|---|
| Goldstone residual | 0.0152 | 0.0138 |
| `M_a` (mRy) / row sum | -956.69 / 947.93 | -956.69 / 952.17 |
| `X_12(0)` | 77.096 | **78.462** |
| `X_12(0,0,1/4)` | 6.917 - 6.917i | 7.416 - 7.416i (modulus 10.487) |
| `Im X_12(1/4,1/2,3/4)` | -0.185 | +0.0015 (Wannier route 0.0017) |
| `Im X_12(1/2,1/2,1/2)` | -0.152 | 0.0000 |
| `X_11(q) - X_11(0)` at (0,0,1/4), (1/4,1/2,3/4), (1/2,1/2,1/2) | -8.31, -28.14, +2.01 | -5.75, -18.41, +2.92 |
| two-shell fit, `J_1` (other sublattice) / `J_2` | +2.97 / -15.82 | **+2.83 / -15.91** |

On the centred sphere the zeros at `(1/2,1/2,1/2)` and `(1/4,1/2,3/4)` hold by construction,
so they are not a reading of the convergence at 4x4x4. That rests on `X_12(0)` and on the 2x2x2
series. `X_12(0)` moves by 1.8 per cent from 60 to 90 Ry at 4x4x4, against 1.0 per cent at
2x2x2, the one move measured on both meshes. The error left at 90 Ry is carried over from
2x2x2, not measured at 4x4x4: the sphere, 0.2 per cent from 90 to 120 Ry (the increments are
0.09 and 0.21 meV, growing, and the augmentation beyond 120 Ry is out of reach), and the bands,
0.45 per cent from 40 to 60 bands at 60 Ry. So **the chi0 reference is `J'_12(0)` = 78.5 meV,
with about 0.6 meV of error**, and we take 1 meV as a round bound. The fit is the one of
`decision_checks/shells.py`, reproduced from the 60 Ry file by the same script.

**The bottom line.**

| | `J'_12(0)` | `J_1`, other sublattice | `J_2` | `\|X_12(0,0,1/4)\|` |
|---|---|---|---|---|
| chi0, 90 Ry | 78.5 +- 1 | +2.83 (fit) | -15.91 (fit) | 10.49 |
| bond vertex | 86.04 | +1.71 (fit), +1.41 (bonds) | -16.05 (fit), -15.45 (bonds) | 15.43 |
| onsite vertex | 114.03 | | | 27.03 |
| the two SCF energies | 68.6 | | | |

- **86.0 meV is outside the measured error of the chi0 reference**: 7.6 meV, or 9.7 per cent,
  above 78.5 meV, at about seven times the round bound. The record had 86.0 inside "77 +- 14";
  that bar is gone. It is inside the design's first tolerance, 20 per cent of `max |J'|`
  (15.7 meV).
- **Check 1 of `DECISION.md` rests on the removed bar**: its window 63 to 91 meV is 77.1 times
  0.82 and 1.18. With the measured error the bond vertex would fail it. The verdict of the
  decision does not change, since check 2 failed already and the chi0 route is the method of
  record.
- In bonds, `J_2` agrees to 0.9 per cent fit against fit, and `J_1` of the bond vertex is
  smaller by 1.1 meV. Six bonds of 1.1 meV give 6.7 of the 7.6 meV in `J'_12(0)`. So the
  review's reading holds at 90 Ry: the routes agree on `J_2` and differ on `J_1`. The
  difference is now resolved, since the chi0 error on `J_1` is about 0.1 meV against 1.1.
- Check 2 of `DECISION.md` (`|X_12(0,0,1/4)|` in 6.3 to 13.3) still fails for the bond
  vertex, 15.43 against the chi0 value of 10.49.
- The SCF energies' 68.6 meV is now outside the chi0 reference too, 12.6 per cent below it. This
  is not a contradiction: `J'_12(0)` is a second derivative at the AF state, and the energies
  are a flip of half the moments (section "The mapping").
- The dispersion inside one sublattice moves by about 30 per cent from 60 Ry on `|G|` to 90 Ry
  on `|q+G|`. It is still of the opposite sign to the Wannier route at (0,0,1/4) and
  (1/4,1/2,3/4) (+8.58 and +4.93 meV there). Which part of this move is the centring and which
  is the cutoff was not separated at 4x4x4.

**What this does not settle.** The k-mesh. "78.5 +- 1" is the error of the sphere and of the
bands at 4x4x4, not the error of `J` of the crystal. The next paragraph puts both routes on
three meshes.

**The k-mesh, both routes on three meshes** (2026-12-01, D22; `runs/chi0_k6_n40_e90_r1.json`,
`runs/exchange_b_af_k{2,4,6}_recipe_bond.json` from `run_exchange_feo.py b af --kmesh N` with
the bond vertex, the default since `b07652eb`; logs `runs/chi0_kmesh_runs.log`). The chi0 run
at 6x6x6 is `q = 0` only, where the two spheres are the same set. The Wannier run at 4x4x4
gives back -86.040 meV of `bond_b_af_recipe.json`, so the script and the vertex are the ones of
the record. meV:

| mesh | chi0, `X_12(0)` (90 Ry) | bond vertex, `-J'_12(0)` | gap | ratio | `eta_2` of the Wannier basis (eV) |
|---|---|---|---|---|---|
| 2x2x2 | 142.12 | 161.38 | +19.3 | 1.135 | 0.125 (refused by the 0.03 bound) |
| 4x4x4 | 78.46 | 86.04 | +7.6 | 1.097 | 0.0135 |
| 6x6x6 | 84.09 | 96.24 | +12.2 | 1.144 | 0.0072 |

- **Neither route is converged in the mesh.** From 4x4x4 to 6x6x6 the chi0 route moves by
  +7.2 per cent and the bond vertex by +11.9 per cent, and the chi0 series is not monotonic
  (142.1, 78.5, 84.1). The Goldstone residual is 0.0137 at 6x6x6, `M_a` -956.05 mRy.
- **The sign of the gap is stable, its size is not.** The bond vertex is above the chi0 route on
  every mesh, by 9.7 to 14.4 per cent. So the gap is not an artefact of the 4x4x4 mesh: at
  6x6x6 it is 12.2 meV, against an error of about 1 meV from the sphere and the bands. Its
  size moves with the mesh by more than that error (7.6 against 12.2 meV), so "9.7 per cent"
  is one mesh's value, and the gap is best stated as 10 to 15 per cent.
- In shells (Wannier route, bond vertex, 4x4x4 to 6x6x6): the second shell `J_2` goes -15.45
  to -17.05 meV, the first shell of the other sublattice is folded with `J_2` into `J'_12(0)`.
  No chi0 run at finite `q` exists at 6x6x6, so the two-shell fit stays at 4x4x4.
- Cost on one D22 core: the chi0 run 4877 s (the SCF under `nosym` 375 s, `q = 0` 3897 s with
  the Goldstone kernel), peak 3.67 GB; the Wannier runs 66, 181 and 496 s at 2, 4 and 6.

**Cost.** One D22 core, two of these jobs and other agents on the pool. 2x2x2: 181 s for
`q = 0` at 90 Ry (the Goldstone kernel included) and about 155 s for every other `q`, 350 s
per `q` at 120 Ry. The peak RSS is 3.76 GB at 90 Ry and 5.46 GB at 120 Ry, near the 6 GB of a
slot. 4x4x4 at 90 Ry: 1047 to 1240 s per `q`, about 4 times the 280 s at 60 Ry, peak 3.97 GB.
