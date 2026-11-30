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

One more point is a finding rather than a correction: the norm of the spin splitting outside
the onsite blocks, `n_off`, is a poor measure for a metal. On nickel it is about 1 (section
"The metal"), while the closure says that the elements between atoms carry 7 per cent of the
torque. The bound of 0.2 would refuse every metal. For a metal the closure is the number to read.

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

`tests/unit/test_exchange_workflow.py`, 13 tests, 24 s here, on silicon at `nspin = 2` (2x2x2,
`nosym`, 12 Ry). The overlap test of the review, point 3. A site with no moment is refused by
`min_moment` before any acceptance number. The two sets must be the two channels, with their
states. A basis above a bound is `ExchangeBasisError` with the number, the bound and the keyword,
and with the bound raised it runs and records it. `kmesh` equal to the Wannier mesh gives the
direct sum's `J` to the bit (the same points; the level found again to the bit). Two Fermi
levels are refused by the facade before the SCF. Every refusal of `require_an_exchange_regime`
fires on a stand-in calculation. The Wannier files that `keep_states` touches pass alone with
`-m "not slow"` (section "Tests").

## FeO (step 4)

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
  5.5. The geometric mean is 0.035 eV; the bound in force stays at 0.03 eV, the bound of the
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
  reference's vector, 107.64 meV, exact: the theorem finds the reference stable on this mesh.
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

### The site energies and the row sum

At 2x2x2, `M_a = int w_a B_xc m` plus the Hubbard term is -0.92740 Ry on both Fe. The row sum
over the whole field, `-Omega beta_a^+ X_0 beta_full`, is 0.91895 Ry, which is `-M_a` to 0.9 per
cent, the size of the Goldstone residual. PENDING: the Wannier side at 2x2x2.

PENDING: the comparison of `J'(q)` at 2x2x2 and at 4x4x4, the convergence runs.

## The mapping (step 6)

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

So both references give more than the energy difference, by 1.66 and 2.47 times. This is not
the two-site picture, where the energy difference lies between the two references (section 3
of the design: -0.0574 and -0.0481 around -0.0524). Three things that the theorem leaves out
and that are large here: the moment changes between the states (3.38 to 3.46 mu_B on the
sites, 3.66 to 3.76 in the model); the O moment of the ferromagnet (0.23 mu_B in the model),
which the first pass keeps along `z`; and the gap, which halves from AF to FM (1.77 to 0.80
eV), so the ferromagnetic state is not a small turn of the antiferromagnetic one. The basis
moves the theorem's number by 16 to 23 per cent (recipe, d + p, minimised), less than the gap
to the energies. The chi0 route (next) is the measurement with no Wannier function in it.

## The metal (step 7)

PENDING.

## Tests

PENDING.

## The slow files, not run

PENDING.

## What is open

PENDING.
