# A spin-orbital model from DFT+U: a plan (2026-11-30)

This plan says what the code needs so that one can go from DFT+U to an effective model of
spins and orbitals, in a magnet whose ions keep an orbital degeneracy. The published case
of this route is VCl3 (arXiv:2409.05056): four DFT+U states, ferro and antiferro in the
orbitals and in the spins, give a spin exchange $J$, an orbital exchange $K$ and a
spin-orbital term $D$. We want the same route here as calls of the code, with each step
checked, and we want it to go further than four states.

The plan is written for a later session that executes it. Each stage says what is built,
on which cell of this repository it is developed, which check shares no machinery with it,
and what it leaves refused. A second Fable agent reviewed the first version against the
source on 2026-11-30, and this version holds its corrections. The section at the end says
what the review changed, so that nobody restores the first version of a stage.

## Why the orbital needs its own tools

Let us first say what makes these systems hard. An ion with one electron (or one hole) in
a degenerate pair of orbitals has a second degree of freedom besides its spin: which
orbital of the pair is filled. You can think of it as a pseudospin $\boldsymbol\tau$. For a
doublet $\{|a\rangle, |b\rangle\}$ of real orbitals, with $\rho_{ab} = \langle a|\rho|b\rangle$
the density matrix of the doublet and $\sigma$ the Pauli matrices,

$$
\tau^\alpha = \mathrm{Tr}(\rho\,\sigma^\alpha): \qquad
\tau^z = \rho_{aa} - \rho_{bb}, \qquad \tau^x = 2\,\mathrm{Re}\,\rho_{ab}, \qquad
\tau^y = -2\,\mathrm{Im}\,\rho_{ab},
$$

meaning that $(\tau^z, \tau^x)$ is a real orbital order, a point on a circle with an angle
$\theta$, and $\tau^y$ is a complex orbital, which carries an orbital current and so an
orbital moment. The code stores the transpose of $\rho$ (the packed `ns`), so there
$\tau^y = +2\,\mathrm{Im}\,n_{ab}$. A turn of the basis by an angle $\alpha$ turns
$(\tau^z, \tau^x)$ by $2\alpha$ and leaves $\tau^y$ unchanged.

Two facts about this circle matter for the whole plan. First, for a doublet of a site with
a threefold axis, $\theta$ and $\theta + \pi$ are not related by symmetry: the energy of
one ion has a term $\cos 3\theta$. So "the two orbitals of the doublet" are in general not
two equivalent states, and an Ising label for them hides a single-ion energy. Second, a
site with a threefold axis has in general two copies of the same doublet in its $d$ shell
(the shell is $A_1 + 2E$), so "the doublet" is defined only after a choice, and a part of
the order sits in the block between the two copies.

In DFT+U the orbital shows up as several self-consistent solutions. The symmetric one
shares the electron over the pair and is often a metal. The ordered ones fill one orbital
and break the site symmetry. Three things follow, and they are the reasons for this plan:

- The exchange between two spins depends on the orbitals of the two ions. So a spin model
  makes sense only inside one orbital solution, and the model we want has the orbitals in
  it.
- The order breaks the site symmetry, so the bonds of one shell are no longer equivalent.
- The ordered solutions are slow to converge and a run can leave its solution. A run that
  mixes two solutions gives an energy difference of the order of $U$ times a fraction of
  an electron, far above any exchange.

The repository has no converged ordered solution today. The guide page on DFT+U shows the
shared solution of FeO and leaves the seeded run as an exercise, and the test of
`seed_occupations` runs no SCF. So Stage 1 starts with a measurement.

## What the code has today

Checked in the source on 2026-11-30, and each row again by the review. The names are
functions, so `grep` them before relying on a line number.

| piece | state | where |
|---|---|---|
| Seed of the occupation matrix | diagonal fillings in the real harmonics, majority along the spin axis of each atom | `hubbard/occupations.py` `seed_occupations` |
| Reading the solution | eigenvalues of the occupation matrix of each atom | `SCFResult.hubbard_eigenvalues`, `occupation_eigenvalues` |
| Multipoles of the shell | the full decomposition exists for the spinor layout; no property on a result | `hubbard/tensormoments.py` `decompose` |
| Holding the occupation matrix | `mixing_fixed_ns` holds `ns` for the first iterations, as in `pw.x` | `scf/driver.py` `run_scf` |
| Holding an orbital order | a fixed tensor moment by a penalty, spinor runs only. Forces, stress, $dE/d\mathbf q$ refused under it. The collinear branch of `hubbard_potential` ignores `constraints`. No guard for it under the Newton solver | `hubbard/ftm.py` `build_constraints`, `hubbard/energy.py` `hubbard_potential` |
| Symmetry and a seed | the group belongs to the `System` and does not look at `starting_ns`; every measured `ns` is averaged with it, so a seed under the full group is averaged away. No seeded SCF was ever run here | `hubbard/occupations.py` `NsSymmetry`, `scf/driver.py` |
| Exchange from energies | Bravais shells from $E(\mathbf q)$, which fits $m^2 J$ with $m$ the cell moment; two sublattices from $E(\mathbf q,\varphi)$, bilinear, for unit vectors. Both take a group argument | `workflows/spiral.py` `heisenberg_exchange`, `sublattice_exchange` |
| Exchange from one state | not in the code. Its ingredient exists for norm-conserving and ultrasoft runs with the simplified $U$: the static transverse $\chi_0^{+-}(\mathbf q)$ and the exchange field in the same channels | `tddft/spinchi0.py` `transverse_response`, `tddft/spinkernel.py` |
| Spiral scan | each wavevector starts cold by default. `scf_options` reach every point, and a `checkpoint_dir` makes a point resume the one before | `workflows/spiral.py` `run_spiral_scan`, `Calculator.get_spiral_scan` |
| Slope of a spiral | $dE/d\mathbf q$ at a converged state, and its integral along a path | `forces/spiral.py` `compute_spiral_gradient`, `SpiralScan.integrated` |
| Sublattice angle | relaxed by the torque of the constraining field, one constrained SCF per step; not run on a spiral or on PAW with a $U$ | `workflows/sublattice.py` `relax_sublattice_angle` |
| Turning the moments during the SCF | the three global rotations, with the torque, a trust angle and the turn of the density, `becsum`, `ns`, the states and the mixer history. Only with spin-orbit coupling | `scf/orientation.py` `OrientationStepper`, `rotate_ns` |
| Energy at a frozen density | the Harris-Foulkes total of one iteration | `scf/driver.py` `_harris_correction` |
| Newton solver with a spinor $U$ | measured on a norm-conserving spiral and on an ultrasoft run. Refused as not checked: PAW, spin-orbit coupling, an ultrasoft spiral, a magnetic constraint, and a norm-conserving run without a spiral | `scf/residual.py` `_refuse_unmeasured_spinor_hubbard` |
| Wannier functions | `hoppings` $H_{mn}(\mathbf R)$ on the result; `nspin = 2` one channel at a time; site symmetry imposed by default; no test with a $U$; no writer of `_hr.dat` without `wannier90.x` | `workflows/wannier.py` `WannierFunctions` |
| Anisotropy with a $U$ | the relaxed route works; the force theorem is refused (I131) | `workflows/anisotropy.py` |
| First-order spin-orbit energy of a spiral with a $U$ | refused; the route is norm-conserving only | `workflows/spiral_soc.py` |
| Phonons with a $U$ | refused in the linear response (I5); no finite-displacement route | `response/sternheimer.py` |
| Forces with a $U$ | work, also with `ortho-atomic` projectors and on a spiral. Refused on a spiral: `norm-atomic` on an augmented dataset, and a fully relativistic PAW dataset | `forces/energy.py` |

## The stages, in order

The order is by what a stage gives for its cost. Stages 1, 3 and 4 touch different files
and can run in parallel. Stage 5 needs Stage 4. Stage 5 is the only one of the size of a
phase by itself.

### Stage 0: the existing pieces on the regime they were written for

P187 and P195 say what was not measured: the free atom in the direction constraint, the
relaxation of the sublattice angle and `sublattice_exchange` were not run on a spiral with
PAW and a $U$. This stage measures them, and builds nothing new.

- The cell is the oxygen chain of P184 with two atoms, `O.pbe-kjpaw.UPF` and a $U$ on
  `ortho-atomic` projectors, the regime that P184, P193 and P195 measured.
- NiO comes second. The only nickel PAW file of the tests is fully relativistic, and the
  code says that its one-centre terms on a spiral have no check. So first the energy of
  its spiral at a commensurate $\mathbf q$ is compared with the supercell, at
  `soc_scale = 0`.
- On the chain: the free row of `'atomic fsm direction'` (does the run stop, and in how
  many iterations); `relax_sublattice_angle` on the spiral (the torque against a finite
  difference of the energy, as P187 did on the iron pair); `sublattice_exchange` on the
  computed energies against the collinear supercells at the commensurate points.

Each ends as a number in the record, or as a named failure with the first step of its fix.
Size: small. Model: Opus.

### Stage 1: the orbital order as a number, as a seed and as a symmetry

**1.0. The measurement first.** FeO of the guide (`docs/figures/dft-plus-u_feo/feo.in`,
ultrasoft, the rhombohedral antiferromagnetic cell, threefold axis along [111], site group
$D_{3d}$, $d = A_{1g} + 2E_g$, real harmonics along the cubic axes) under `nosym`: the run
without a seed, a seed in the $a_{1g}$ orbital along [111], and a seed in one orbital of
each $E_g$ pair. The record has for each the energy, the gap, the eigenvalues of the
occupation matrix and the residual of the converged `ns` under the full group. An
insulating $a_{1g}$ solution keeps the site symmetry and is not a pseudospin state, so the
record says whether the ordered $E_g$ state is lower. The doublet of the later stages is
chosen after this. In the same step, two numbers on convergence, collinear and with no
lift needed: how many iterations the mixing loop takes to hold each seeded solution with
and without `mixing_fixed_ns`, and whether the Newton solver stays in the seeded solution
and in how many steps.

**1a. The local orbitals of a site.** The multiplets come from the irreducible
representations of the site group, by the characters of the same $D$ matrices that
`NsSymmetry` uses, and never from clusters of eigenvalues (a majority block close to the
identity would read as one fivefold multiplet). A repeated representation is split by one
named reference operator, the same for both spin channels (the group-averaged occupation
matrix of a stated run, or the onsite block of Stage 4), and the split is refused when its
two eigenvalues are closer than a stated gap. Inside a doublet the vectors are fixed by a
stated rule (rule D4): real vectors; the first one is the eigenvector of a named mirror or
twofold axis with eigenvalue $+1$ when the site group has one, with a positive largest
component; the second has its first nonzero real-harmonic component positive. The result
is a small frozen object, `OrbitalBasis`. It stores the reference and the gap, and for
every operation $g$ of the space group and every site $i$ the $2\times2$ matrix
$O_g = B_{g(i)}^T D_g B_i$ of each doublet, so the reference must be invariant under the
whole space group. An operation with determinant $-1$ on the doublet, and any operation
with time reversal, reverses $\tau^y$. The turn of $\theta$ under $g$ is read from $O_g$,
not from the angle of $g$. For a doublet whose two components are different
one-dimensional representations of a subgroup in force (a tetragonal $xz$, $yz$ pair),
there is no circle and the object says so.

**1b. Reading the order.** `SCFResult.tensor_moments` gives the multipoles of every
correlated atom for collinear and spinor runs. A collinear matrix carries the $p = 0$
moments of even $k$ (the sum of the two channels) and also spin-rank moments ($k = 2, 4$
with $p = 1$), so the sentence in `tensormoments.py` that says it cannot carry them is
corrected. `SCFResult.orbital_order(basis)` gives, for each atom and each spin channel
along the atom's own axis, the filling of each multiplet, $(\tau^x, \tau^y, \tau^z)$ of
each doublet, and the norm of the block between two copies of one representation, which a
per-doublet $\tau$ misses.

**1c. Seeds along a pseudospin.** `seed_occupations` also takes orbitals as vectors: an
orthonormal set with a majority and a minority filling each, and `doublet_seed(basis,
theta, phi)` builds $\cos(\theta/2)|a\rangle + e^{i\phi}\sin(\theta/2)|b\rangle$, which
has $\tau^y = \sin\theta\,\sin\phi$ in the convention above. The orbital transpose of a
complex block is written in one place and tested. A complex orbital in a collinear run is
refused by name, because the collinear occupation matrix is real.

**1d. The group that keeps the seed.** The group is fixed when the `System` is built,
before any `starting_ns` exists, and nothing on a `Calculator` mutates. So the reduced
group comes from a constructor that returns a new calculator with the seed as its
argument (keeping the operations $g$ with $\lVert g\,n_0 - n_0\rVert$ below a threshold),
and the seed is then built again on it. Beside it, a check before the first iteration: the
residual of the starting occupation matrix under the group in force, with a warning above
$10^{-3}$, as `Calculation.symmetry_residual` does for the density. A seed on a symmetric
line stays on it under the group that keeps it, so the symmetric run can end at a saddle.
The comparison with `nosym` therefore also records the residual of the converged `nosym`
matrix under the reduced group, and a residual above the threshold is reported as "the
state broke more symmetry than its seed", not as a failure of the code.

**1e. A run that left its solution.** A continuation (a warm start, a relaxation step, a
point of a scan) compares the occupation matrix it ends with to the one it started from,
atom by atom, and the result carries the distance.

- Checks that could fail. The sign of $\tau^y$ is physical: the seed
  $(|xz\rangle + i|yz\rangle)/\sqrt2$ has $\tau^y = +1$ and $L_z = +1$ from
  `projwfc.angular_momentum.orbital_matrices` and from the tensor moment $w(1\,0\,1)$.
  $\tau^z$ and $\tau^x$ against the Cartesian quadrupole of the shell from a quadrature of
  the real harmonics. Two seeds related by a site operation give the same energy to
  `conv_thr`, and angles that differ by the turn that $O_g$ says. The seeded run with the
  reduced group against `nosym`, with the residual above. A comparison of $\tau$ from the
  projection with $\tau$ from the tensor moments is not a check, since both use the same
  matrices.
- Guards shown to fire: the warning for a seed under a group that does not keep it; the
  refusal of a complex seed in a collinear run; the refusal of a split of two copies
  closer than the gap; the refusal of a pseudospin for a multiplet that is not a doublet.
- A projected density of states in the local orbitals (`get_pdos(orbital_basis=...)`) is
  the small addition that shows the order in a figure.

Size: medium. Model: Opus, and a Fable agent reads 1a and its conventions before code.

### Stage 2: holding an orbital order in a collinear run

The collinear seeded runs are the cheap ones. `mixing_fixed_ns` holds the whole matrix for
some iterations, and nothing holds an orbital state to the end. The fixed tensor moment is
for spinors, and lifting its refusal is not enough: the collinear branch of
`hubbard_potential` returns before it reads `constraints`, so the run would converge free
and report no error.

- The constraint is a penalty on $w = \sum_s \mathrm{Tr}(\Gamma_s n_s)$ with one real
  symmetric $\Gamma$ per spin channel, shape `(2, ldmx, ldmx)`. A $p = 0$ moment of even
  $k$ is the case $\Gamma_\uparrow = \Gamma_\downarrow$, and the pseudospin of one channel
  is the case with one $\Gamma$ zero. The collinear branch of `hubbard_potential` adds the
  gradient of the penalty, and a test shows that this potential is not zero.
- The default holds the direction of $\tau$ only: the penalty is on the component
  perpendicular to the target direction, and $|\tau|$ is free. Holding $|\tau|$ too gives
  the energy at a forced length, which is not the surface of a model with relaxed lengths.
- The energy reported is the total without the penalty. A penalty does not reach its
  target, so the slope it gives is at the measured angle: with $F = E + (\lambda/2)\,
  \tau_\perp^2$ the stationary state has $dE/d\theta = -\lambda\,\tau_\perp\tau_\parallel$
  there. The check is a finite difference of the reported energy against the measured
  angles, not against the targets.
- What this gives is $E(\theta_A, \theta_B)$ at a fixed spin pattern, and the same for
  another spin pattern. Their difference is how the exchange depends on the orbitals.
- Refused by name: odd $k$ with $p = 0$ (identically zero), a coupled $p = 1$ label (its
  gradient is not a collinear potential), a target that the group in force does not keep,
  the Newton solver until measured (and the missing guard for `TENSOR_MOMENTS` under it is
  added), forces under the constraint as today.
- Cell: the solution chosen in Stage 1.0.

Size: medium. Model: Opus, and the functional and its derivative are read by a Fable
agent before code (a sign and convention question).

### Stage 3: one energy mapping for spins and orbitals

`heisenberg_exchange` and `sublattice_exchange` fit bilinear terms to spirals, and the
second one has two sublattices only. A real mapping mixes collinear supercells, spirals
and slopes, needs bonds resolved by direction once the order breaks the site symmetry, and
needs terms beyond bilinear. This stage is a new module, `workflows/mapping.py`, and no
SCF code.

- A state is a supercell of the primitive cell with a unit vector per magnetic atom, or a
  flat spiral $(\mathbf q, \varphi_i)$ in the turning frame of the code, with an optional
  orbital label per atom (the angle $\theta$ of Stage 1, or an Ising label), an energy and
  optional slopes $dE/d\mathbf q$.
- An Ising label is accepted only when its two orbital states are related by a site
  operation. Otherwise the fit carries a single-ion term per site, and the user is told
  that it needs the state with both labels reversed. Without it the four states of the
  VCl3 form give $E(++) - E(+-) = 2K + 2h$ and call it $2K$.
- A term is a complete set of seed functions of one degree on a representative bond
  ($\mathbf e_i\cdot\mathbf e_j$ to a power, times products of $\cos\theta$ and
  $\sin\theta$ of the two sites). Each seed is summed over the star of the bond under a
  stated group, with $\theta$ moved by $O_g$ of `OrbitalBasis` and with the arguments
  swapped when an operation maps the bond onto its reverse. The sums are then reduced to
  independent invariants by the rank, and the seeds that vanish are named. So the
  bond-dependent forms that a doublet allows come from the group and are not typed in by
  hand.
- The output is the parameters with their errors, the residual of each state, the
  prediction of each state from a fit without it (when there are more states than
  parameters), and the condition number of the design matrix. `suggest_states` lists the
  collinear patterns of supercells up to a given size and picks greedily for the
  determinant of the design matrix.
- Checks that could fail: the energy of each state from a brute-force sum over the bonds
  of a large periodic cluster of classical vectors, against the design matrix row, and the
  synthetic energies of the recovery test come from this cluster sum and not from the
  design matrix; the same $J$ as `sublattice_exchange` on its own inputs, and as
  `heisenberg_exchange` after its $J$ is multiplied by $m^2$. Guard shown to fire: a
  design matrix without full rank names the terms it cannot separate (a biquadratic first
  shell and a bilinear shell at twice the distance, on flat spirals).
- The notebook runs four states of the cell of Stage 1.0 and says that four states fix
  four numbers exactly, and that in a small cell they are sums over shells. The four
  states of VCl3 itself are a job for the cluster, written and proposed, not submitted.

Size: small to medium. Model: Opus.

### Stage 4: the local Hamiltonian of the correlated shell

The single-ion route (the multiplets of one ion in its crystal field with the full
Coulomb interaction and spin-orbit coupling, solved outside this code) starts from the
onsite block of the $d$ shell and from the hoppings between the shells. Stage 5 needs the
same pieces, so this stage comes first.

- `WannierFunctions.onsite(atom)` gives the $\mathbf R = 0$ block on the functions of one
  atom, with its labels, and `rotated(frame)` gives it in local axes through the $D$
  matrices. `write_hr(path)` writes Wannier90's `_hr.dat` directly.
- `get_wannier` at `nspin = 2` with a $U$ gets its first test, with the band distance per
  channel as its number.
- Which functions to use is measured, not assumed: the degeneracies of the onsite block
  against the multiplets of Stage 1a, for projection-only functions (`num_iter = 0`) and
  for minimized ones, with and without the site symmetry (which is imposed by default and
  should keep the representation). The recipe of the guide is chosen after it.
- The Slater integrals for the interaction come from `hubbard_slater = 'yukawa'`, which
  exists.

Size: small. Model: Opus.

### Stage 5: the exchange from one state, by the magnetic force theorem

A mapping needs many states, and each one must stay in the same orbital solution. The
magnetic force theorem gives every $J_{ij}$ from one converged collinear state: the change
of the band energy when the exchange fields of two atoms turn by a small angle. It gives
the bonds one by one, so bonds that the order made different come out different. Run in
two orbital states, it gives how the exchange depends on the orbitals without a supercell.

**The route.** We work in local orbitals, since the theorem needs an exchange field that
belongs to an atom.

- The local basis is projection-only Wannier functions on the $d$ orbitals of the magnetic
  atoms and the $p$ orbitals of the ligands, with the same trial orbitals for the two spin
  channels (a minimization turns the two channels apart). This gives
  $H^\uparrow(\mathbf R)$ and $H^\downarrow(\mathbf R)$.
- The exchange field of atom $i$ is its onsite block, $\Delta_i = H^\uparrow_{ii}(0) -
  H^\downarrow_{ii}(0)$. It holds the exchange-correlation field and the spin-dependent
  part of the Hubbard potential together, so the full $U$ with a $J$ and a PAW dataset
  need nothing special. The plan states whether a ligand turns with a metal: in the first
  pass only the blocks of the magnetic atoms turn, and the size of $\Delta$ on the ligand
  functions is reported.
- With every pair counted twice, $E = -\sum_{i\neq j} J_{ij}\,\mathbf e_i\cdot\mathbf e_j$,
  and retarded $G$,

$$
J_{ij}(\mathbf R) = \frac{1}{4\pi}\,\mathrm{Im}\!\int^{E_F}\! dE\;\mathrm{Tr}
\left[\Delta_i\,G^\uparrow_{ij}(\mathbf R, E)\,\Delta_j\,G^\downarrow_{ji}(-\mathbf R, E)\right]
= -\frac14\sum_{nm}\frac{f_n - f_m}{\varepsilon_n - \varepsilon_m}\,
\langle m|\Delta_i|n\rangle\langle n|\Delta_j|m\rangle ,
$$

  meaning that it is the static transverse susceptibility of the model between the two
  exchange fields, with $n$ over the up states and $m$ over the down states. In the
  convention of `sublattice_exchange` (each pair once) the factor is $1/2\pi$, and the
  code reports that one. We evaluate the state sum, with $f$ of the model's own
  eigenvalues at the Fermi level and smearing of the run, and with the limit $df/d\varepsilon$
  at equal energies, which `tddft/spinchi0.py` already treats.
- The orbital-resolved $J_{ij}^{mm'}$ is a contraction of four orbital indices and is not
  unique. The code names the contraction it reports and the basis, and says that the
  resolution depends on both.
- The result object holds the bonds with their vectors, $J_{ab}(\mathbf q)$ on a mesh and
  along a path, and its largest eigenvalue over $\mathbf q$ (the Luttinger-Tisza
  wavevector; for several sublattices it is a bound unless the eigenvector has equal
  weight on each).

**The acceptance of the basis** has three numbers per run, and a run above a stated bound
in any of them is refused: the band distance per channel; the overlap
$S_{mn}(\mathbf R) = \langle w^\uparrow_{m\mathbf 0}|w^\downarrow_{n\mathbf R}\rangle$ of
the two sets, as its distance from the identity; and the norm of
$H^\uparrow(\mathbf R) - H^\downarrow(\mathbf R)$ outside the onsite blocks relative to
the onsite ones. The model treats the up and the down function of one orbital as one
orbital and keeps the intersite spin splitting along $z$, and nothing else measures these
two assumptions.

**The checks.**

- Inside the model: in the Born-von Karman supercell of the k-mesh, turn the onsite
  exchange blocks of two atoms by a small angle, diagonalize, and take the mixed second
  difference of the band energy plus the smearing term. The angle is halved until the
  difference from the formula falls as the angle squared. This is done on an insulating
  and on a metallic model. It fixes the prefactor, the sign and the index order, and
  nothing about the basis, the mesh or the pair convention.
- The pair convention: a two-site model with both up states filled, exchange splitting
  $\Delta$ and hopping $t$, has $J = -\Delta t^2/(\Delta^2 - 4t^2)$ per pair counted once
  (the review checked this number: $-0.0574163$ for $\Delta = 3$, $t = 0.4$). The same
  model has $E(\pi) - E(0)$ 9 per cent away from $2J$, which is the size of the difference
  between the theorem and a mapping, in the simplest case.
- The check that shares no machinery: $J_{ab}(\mathbf q)$ from the static
  `transverse_response` with site weights and the exchange field of `spinkernel.py`, on
  the ultrasoft FeO or NiO cell under `nosym` and `noinv`, at the $\mathbf q$ of the SCF
  grid. It has no Wannier function in it, so it tests the two assumptions above.
- The physical comparison, a measurement and not an identity: $J$ from the theorem against
  $J$ from the mapping of Stage 3 on the same cell, in the same orbital solution, with the
  change of the moment between the states.
- Then one metal (the nickel or the iron of the tests) to state how the answer moves with
  the k-mesh and the smearing.

**Refused in the first pass, by name:** a noncollinear reference state, spin-orbit
coupling, a spin spiral, and a basis above the bounds. The spinor form, which gives the
Dzyaloshinskii-Moriya vectors and the anisotropic exchange from the spinor Wannier
functions of P197, is the follow-up and matters when an orbital pattern breaks the
inversion.

Neither `pw.x` nor Elk has this, so the timing is the cost of the two Wannier runs plus
the sum. Read first, and cite in the module docstring what is used: arXiv:2009.01910 (the
Wannier form), arXiv:1710.07533 (the orbital resolution and how reliable the theorem is),
arXiv:2204.04169 and arXiv:2507.11374 (the plane-wave form, the second with a $U$).

Size: a phase. Model: Opus for the code; the stage plan and its conventions are reviewed
by a Fable agent that is given the files and not this text's conclusions.

### Stage 6: spirals inside one orbital solution, at a lower cost

**The transport of a spiral state.** Two of the pieces below need the same operation, so
it comes first. A spiral keeps its density in the turning frame, $m'_+ = m_+\,
e^{+i\mathbf q\cdot\mathbf r}$, while `becsum` and `ns` are the laboratory values of the
atom in the home cell and carry $e^{-i\mathbf q\cdot\boldsymbol\tau_a}$
(`scf/continuation.py` `_spiral_frame`). So the state of a spiral does depend on
$\mathbf q$ to first order: an atom whose moment is rigid in the laboratory has
$m'_+(\mathbf r) = |m|\,e^{i\mathbf q\cdot(\mathbf r - \boldsymbol\tau_a)}$. To carry a
state from $\mathbf q$ to $\mathbf q'$ with rigid atomic moments, the transverse density
near atom $a$ is multiplied by $e^{i(\mathbf q'-\mathbf q)\cdot(\mathbf r-\boldsymbol\tau_a)}$
through smooth atomic weights, and the transverse blocks of `becsum` and `ns` of atom $a$
by $e^{-i(\mathbf q'-\mathbf q)\cdot\boldsymbol\tau_a}$ on the block that carries
$e^{-i\mathbf q\cdot\boldsymbol\tau_a}$ and by its conjugate on the other. Its test is
`h-chain-spiral-offset.in`, the cell where $\mathbf q\cdot\boldsymbol\tau$ is not zero;
the hydrogen chain at the origin and the NiI chain cannot see the atomic phase.

**6a. A scan that walks.** Most of it exists: `scf_options` reach every point,
`starting_from` between spirals is allowed, and a `checkpoint_dir` makes each point resume
the one before. What is added is a `warm_start` option of `run_spiral_scan` that carries
the transported state (density, `ns`, `becsum`), and the distance of Stage 1e at every
point. Check: the same energies as the cold scan to `conv_thr` on a cell with one
solution, and the iterations with and without the transport, counted.

**6b. The landscape at a frozen state.** The Harris-Foulkes total of one iteration at
$\mathbf q'$ from the state of $\mathbf q$ is right to first order for any input, since
the functional is stationary, and that first order is already the $dE/d\mathbf q$ of
`compute_spiral_gradient`, with no diagonalization. So this piece is about the second
order, and it has a value only with the transport above: without it the frozen estimate
has a spurious curvature of the order of the real one, and with a $U$ a further term of
the order of $U$. With it, this is the frozen-magnon force theorem with rigid atomic
moments. The single iteration runs with `diago_thr_init` at $10^{-10}$ or below (P200
measured 1.4 meV between the default and a tight threshold). Checks: one magnetic atom in
a large cell, where the converged $E(\mathbf q)$ is flat, has a frozen $E(\mathbf q')$
flat to a stated bound, and the curvature without the transport is recorded as the
control; the frozen energy does not change when all atoms move by a common vector, on
`h-chain-spiral-offset.in` and on the oxygen chain with a $U$; the curvature
$[E_{\rm frozen}(\mathbf q') - E(\mathbf q) - \nabla E\cdot(\mathbf q'-\mathbf q)]/
|\mathbf q'-\mathbf q|^2$ against the same number from converged energies, as a ratio. The
exponent of the error is recorded and is not a check, because it is two with or without
the transport. If the ratio is off by more than a stated factor, 6b is recorded as
measured not to work, and $J(\mathbf q)$ of Stage 5 is used.

**6c. The Newton solver where it is refused as not checked.** The lifts follow the
`lift-a-refusal` skill, one regime at a time: a spinor $U$ on PAW first, then an
ultrasoft spiral with a $U$, then a $U$ with spin-orbit coupling. Whether Newton holds a
seeded solution better than the mixing loop is already measured in Stage 1.0, and this
piece is worth its cost only if it does.

**6d. The slow turn of a sublattice.** A free SCF turns the angle between two sublattices
by a fraction of a degree per iteration, and the per-atom field needs
`mixing_beta = 0.05`. The code already turns the moments during the SCF for the three
global rotations (`OrientationStepper`), which are zero modes without spin-orbit coupling
and are refused there. The relative angles are not zero modes. So this piece extends the
stepper to one rotation per magnetic atom, with the torque $\int w_a\,\mathbf B[\rho_{\rm in}]
\times\mathbf m_{\rm out}$ over the smooth weight of the atom as the measured quantity (it
is the gradient of the Harris-Foulkes energy in that angle, which the angle between input
and output moments is not), and the same trust and start rules. At a fixed point the
torque is zero and the turn is the identity, so the fixed point cannot move, on two
conditions: the turn acts on the next input only, and an atom below a moment threshold is
masked. The design review first answers what happens to the mixer history, which the
default fit drops at each turn and which a per-atom turn does not keep. The measurement is
the number of iterations and the final energy against the plain run, on the canted iron
pair of P187 and on a two-sublattice spiral away from a symmetric phase. If it does not
win by a factor of three it is recorded as measured not to win, as P85 was.

Sizes: the transport and 6a small, 6b small after the transport, 6c medium, 6d medium with
a design review by a Fable agent first.

### Stage 7: spin-orbit coupling in an ordered solution

A real orbital order quenches the orbital moment, and a complex one ($\tau^y$) keeps it.
Which one wins decides the anisotropy of the model, so the code must be able to hold both.

- 7a, a measurement first: a complex seed (Stage 1c) in a spinor run with a $U$ and
  spin-orbit coupling. Read first which runs the refusal in `_setup_hubbard` for an
  overlap that is not diagonal in spin covers. Record $\langle\mathbf L\rangle$ of the
  site, $\tau^y$, and the energy against the real order. It needs a fully relativistic
  dataset of the magnetic atom, and adding a file to `tests/data/pseudo/` is the user's
  decision. **Done 2026-12-01** (`PLAN.md` P215, `notes/spin-orbital/stage7/RECORD-7A.md`)
  with the Fe file already in the repository: nothing refuses, the complex order is
  stationary, and it lies about 8 mRy above a1g for two irons, four times its first-order
  spin-orbit gain; this Fe file needs `ecutrho` of 480 Ry or more for this difference.
- 7b: the force theorem for the anisotropy with a $U$ (I131). The occupation matrix of
  the first run is turned with the moment (`rotate_ns` exists) and handed over. The
  relaxed route already works with a $U$ and is the check.
- 7c: the first-order spin-orbit energy of a spiral with a $U$. It is zero with
  inversion, so it comes after an orbital pattern without inversion is in hand.

Size: 7a small, 7b and 7c one `lift-a-refusal` each.

### Stage 8: the lattice under an orbital order

An orbital order pushes on the atoms (the Jahn-Teller effect), and the forces already run
with a $U$. Two pieces are missing.

- 8a: a relaxation that keeps its solution. The occupation matrix is carried from step to
  step and the distance of Stage 1e is on every step object. Check on the ordered state
  of Stage 1.0: the force that the symmetric structure forbids is not zero, and it equals
  a finite difference of the energy.
- 8b: phonons at $\Gamma$ by finite displacements of the automatic forces,
  `get_phonons(method="finite")`, for every regime where forces run. The check is the
  linear response on silicon, and on a polar cell the dynamical matrix before the LO-TO
  term, since finite displacements give the analytic part only. The displaced runs keep
  one k-set. With a $U$ it gives the stiffness of the modes that the order couples to.
  The linear response with a $U$ (I5) stays a phase of its own.

Size: small each. Model: Opus.

### Stage 9: the cost of this regime

- 9a: the setup of a PAW cell with a $U$ takes minutes before the first iteration.
  Profile it on a PAW cell of the benchmarks with the kernel cache warm (never a first
  call), rank the three largest parts, and fix what is cheap. **Done 2026-12-01** (`PLAN.md`
  P220, `PERFORMANCE.md` "The setup of a PAW slab with a U"): the radial transforms on the
  distinct values of `|q|`, setup 37.7 to 14.3 s on a stand-in slab (`pw.x` 2.9 s); the first
  potential, with the PAW one-centre term at 3.1 s, is now the largest part.
- 9b: the spiral group for PAW and DFT+U, which still need `nosym` (I50). After Stage 1d,
  since the group of a seeded spiral is small.
- 9c: `assume_isolated = '2D'`, refused today.

### Stage 10: a value of U for these projectors (optional)

A $U$ belongs to its projectors, so a value taken from another code is another
functional. With `ALPHA` on the `HUBBARD` card the bare and the screened responses of the
occupation to a shift of the shell are two runs (the first iteration at a frozen
potential, and the converged one), and $U = \chi_0^{-1} - \chi^{-1}$. A helper that makes
the runs in a supercell and inverts the matrices is small. The Sternheimer route of `HP/`
stays out of scope.

## What we leave out, and why

- A constrained RPA for $U$ and $J$: a phase far from the rest of the code.
- The solution of the model (classical minimization, spin waves, exact diagonalization of
  the ion): this is the work of pyqula and dmrgpy. The code gives them $J_{ij}$, the
  crystal field and the hoppings in files they read.
- The linear response with a $U$ (I5, I83) and the magnons with PAW: each is a phase, and
  the finite displacements of Stage 8 and the $J(\mathbf q)$ of Stage 5 answer the
  questions of this plan without them.
- States that are not one generalized Bloch state: they need a supercell, and Stages 1d
  and 6c are what make a seeded supercell cheaper.

## Rules that bind every stage

- Every stage is developed, tested and recorded on the cells of this repository: FeO and
  NiO of the guide, the iron pair, the hydrogen, NiI and oxygen chains, silicon. A record,
  a test, a comment, a note, a notebook, a commit message and a branch name describe the
  method and the stand-in cell, and they do not name the projects that use the feature.
  The heavy published benchmark is VCl3.
- A claim is a number. Each stage has its check that could have failed and its guard shown
  to fire, as listed. The review removed three checks of the first version that could not
  fail, and they are named in the last section.
- The five deliverables of a phase hold for every stage that adds a call: the number in
  `PLAN.md`, the README row with its `QE` and `Elk` ticks read in the sources by the
  `reference-source` agent, the guide section with an executed snippet and its Limits, the
  notebook, and the timing (or the statement that neither reference code has it).
- New examples use `Calculator.from_keywords`. New `get_*` methods land with their entry
  points, and nothing on the `Calculator` mutates.
- Runs on the workstation go through `tools/local/py1.sh`, one Python at a time and below
  5 GB. Anything heavier is written as a job for the cluster and proposed with its exact
  command. No stage runs a slow test: the record lists the slow files it touches.
- A worktree imports the main checkout unless `PYTHONPATH` points at it. Print
  `defuqumat.__file__` first.
- Models: Opus writes the code, the tests and the record. A Fable agent reads the physics
  code, the test bounds and the stage plans of 1a, 2, 5, 6d and the transport of Stage 6
  (a sign and phase question that one docstring is the only evidence for), given the files
  and not the conclusion. Sonnet only searches and checks documents. Every agent names its model.
- `trap-check` before each commit that touches the SCF, a derivative or a k-sum. The
  traps that this plan walks into by construction: a band diagonal inside a degenerate
  multiplet (the doublets of Stage 1), a wedge sum of a quantity that is not linear in a
  covariant object (the occupation matrix under a reduced group), `abs` or a norm at a
  forced zero ($|\tau|$ of a symmetric solution), index order in a transposed pair (the
  packed `ns`, and a bond mapped onto its reverse), free against internal energy under a
  smearing (the second difference of Stage 5), and an identity that carries the same
  factor on both sides (the prefactor of Stage 5).

## What the review of 2026-11-30 changed

- The frozen landscape (6b). The first version said that the turning-frame state of a
  spiral does not depend on $\mathbf q$ to first order, so nothing had to be carried. This
  is false for the density and for `becsum` and `ns`, and its test (the error falls as the
  square) passed either way. The transport and the three checks of 6b replace it.
- The force theorem (5). The formula and its supercell check were right, but the check
  shares the basis with the formula. The three acceptance numbers and the $\chi_0$ check
  were added, and Stage 4 was moved before it.
- The collinear constraint (2). Lifting the refusal alone would have given a constraint
  that is never applied. The slope is at the measured angle, not at the target.
- The mapping (3). An Ising label hides a single-ion term, one seed gives one invariant,
  and the recovery test must not build its energies from its own design matrix.
- FeO. The first version said that the guide shows the ordered solution. It does not, the
  site has two copies of the doublet, and an $a_{1g}$ solution may compete. Stage 1.0 is
  the measurement.
- The group of the seed (1d). The group is fixed before a seed exists, and a symmetric
  run can end at a saddle.
- The conventions of $\tau$ (1a to 1c): the sign of $\tau^y$ against the packed matrix,
  the sign of the second vector, and what an operation with determinant $-1$ or time
  reversal does. The check "projection against tensor moments" could not fail and is gone.
- Stage 0 moved from NiO to the oxygen chain, since the nickel PAW file is fully
  relativistic and that regime is not checked on a spiral.
- Not checked by anyone yet: the size of the spurious curvature in 6b (an estimate from a
  derivation), and whether FeO has the insulating $a_{1g}$ solution with this $U$ and
  these projectors (from memory of published work).
