# Stage 5: the second read of the exchange code (2026-11-30)

This note is the second read of the Stage 5 code by another model (Fable), read-only on the
code. It covers `defuqumat/wannier/exchange.py`, `defuqumat/workflows/exchange.py`,
`Calculator.get_exchange`, `keep_states` in `defuqumat/workflows/wannier.py`,
`defuqumat/tddft/siteexchange.py` and the four test files, at `747f3108` on
`spin-orbital-all`.

The outcome. I found no error in the sum. The formula, the prefactor, the kernel with its
degenerate branch, the home gauge, the phases of $J(\mathbf R)$ and $J(\mathbf q)$ and the bond
vertex are what `DESIGN.md` and `DECISION.md` write. The findings are one latent bug in the
band check, one factor that no fast test pins (the place where the library applies
$s_a s_b$), untested parts of the chi0 helpers, one regime that is neither refused nor
measured, and smaller points. The section on `RECORD.md` and P213 has one observation on the
chi0 reference that the record does not give.

How the read was sequenced. Findings 2 to 8 and the mutation list of the sum were formed from
the code, the design and the decision, before I opened `RECORD.md` and `PLAN.md` P213. I
opened the record while three of my own checks were still running. Finding 1 came after it
(a mutation added on the advisor's suggestion). Everything about the verdict of the record is
in the last section and is interpretation formed after reading it.

The scripts and their logs are in `review_checks/`:

- `mutations.py` (`mutations.log`, `mutations_signs.log`, `mutations_signs_workflow.log`): 17
  textual mutations of the two modules, each run against `tests/unit/test_exchange.py`, and
  the two of finding 1 also against `tests/unit/test_exchange_workflow.py`.
- `check_realspace.py` (`.log`): the sum against second-order perturbation theory in real
  space, every pair, both vertices.
- `bounds_of_the_unit_file.py` (`.log`): what the supercell test measures against its bounds.
- `sign_pin.py` (`.log`): the assertion that finding 1 asks for.
- `eta_offset.py` (`.log`): the arithmetic of finding 2.

They run with `PYTHONPATH=<worktree>` through `tools/local/py1.sh`, with no SCF.

## What I checked and found right

Each line is a statement of the code that I re-derived or measured, so that the findings below
are read against it.

- **The state sum** (`wannier/exchange.py:310-322`). `x[iq, a, b] = -(1/2N_k) sum F T^a
  conj(T^b)`, with $n$ over the up states at $\mathbf k$ and $m$ over the down states at
  $\mathbf k + \mathbf q$. `check_realspace.py` builds the vertex of every atom $(a, \mathbf
  R)$ element by element in the supercell and sums $-\tfrac12\sum F\,\langle n|V_i|m\rangle
  \overline{\langle n|V_j|m\rangle}$ there. It agrees with `real_space(x)` for every $(a, b,
  \mathbf R)$ of a complex model to $7.8\times10^{-16}$ (onsite) and $1.2\times10^{-15}$
  (bond), with a Gaussian smearing, a split ligand, antiparallel sites, and the functions of
  one atom in different cells.
- **The bond vertex** (`wannier/exchange.py:292-304`). The code is $T^a = c^{\uparrow\dagger}
  (\mathbf k)\,[P_a S(\mathbf k+\mathbf q) W + W S(\mathbf k) P_a]\,c^\downarrow(\mathbf k +
  \mathbf q)$ with $W = P_L + P_M/2$: `gd` is $S W c^\downarrow$ read at $\mathbf k + \mathbf
  q$, and `gu` is $S W c^\uparrow$ at $\mathbf k$, conjugated. This is the placement of the
  decision. I re-derived it from the real-space operator $P_{a\mathbf R} S W + W S P_{a\mathbf
  R}$ between two Bloch sums. The mutation with the two placements exchanged is killed by 12
  tests, and so are $W = 1$ on the sites (13 tests) and $W = 1/2$ on the ligands (12 tests).
- **The closure is not a tautology at $\mathbf q = 0$** (`wannier/exchange.py:327-352`). The
  first part is computed from the operator `full - P_L S P_L` and compared in the unit test
  with $\sum_b X_{ab}(\mathbf q = 0)$ from the vertex itself. The two agree only if the
  vertices of all sites add up to that operator, so a wrong share of the metal-metal elements
  fails (both mutations of $W$ fail `test_the_closure_and_the_imaginary_part[bond]`).
  `torque_balance` (`workflows/exchange.py:176-192`) then restates two facts: the three parts
  sum to $-M_a$, and the first part is $\sum_b X_{ab}(0)$. It says nothing about whether
  `one_block` is a curvature. That is measured elsewhere: `check_realspace.py` turns one
  block alone and finds the finite difference of the free energy equal to $-M_a - X_{aa}
  (\mathbf R = 0)$ to $1.6\times10^{-9}$ for both vertices, and the harness has 89.11722
  against 89.11722 meV on FeO.
- **$M_a$ of the bond vertex** (`wannier/exchange.py:283-287`) is $\tfrac{1}{N}\sum_{\mathbf
  k}\mathrm{Re}\sum_{\mu\in a}(S W \rho_s)_{\mu\mu}$, equal to $\tfrac12\mathrm{Tr}[V_a
  \rho_s]$ in real space to $9\times10^{-16}$. The mutation without $W$ is killed by the
  closure and by the spiral.
- **The kernel** (`wannier/exchange.py:142-182`). $F = (f_n - f_m)/(\varepsilon_n -
  \varepsilon_m)$, and $-\texttt{w0gauss}/\sigma$ at the mean energy below $10^{-8}$ Ry. The
  wrong sign of the slope is killed by five tests, all on the equal-channel model. The free energy is the
  right functional (the internal energy misses by $3.2\times10^{-3}$ in the unit file).
- **The home gauge and the phases.** `home_gauge` is $D^\dagger H D$ with $D = \mathrm{diag}
  (e^{2\pi i\mathbf k\cdot\mathbf t_m})$, and `function_cells` is $\mathbf t_m =$ site minus
  atom (`workflows/wannier.py:832-843`), so the onsite block is $H_{mn}(\mathbf t_m -
  \mathbf t_n)$ as in `WannierFunctions.onsite`. `real_space` has $e^{-2\pi i\mathbf q\cdot
  \mathbf R}$ and `jq` has $e^{+2\pi i\mathbf q\cdot\mathbf R}$. The mutations (the gauge
  conjugated, each phase reversed, $\mathbf k - \mathbf q$, $X$ transposed, the self term
  left in) are all killed, the two phases by 17 and 2 tests.
- **The supercell reference shares no code with the formula.** In the unit file it is built
  from the raw $H(\mathbf R)$, reads `cells` itself, finds its level by its own bisection and
  reads the sign of each moment from its own density matrix. It shares `wgauss` and `w1gauss`
  only, and one case writes Fermi-Dirac by hand. Its bound of $10^{-7}$ is a test: the
  measured distances are $2\times10^{-11}$ to $8\times10^{-9}$ for $|J|$ between
  $5.8\times10^{-4}$ and 0.27 (`bounds_of_the_unit_file.log`), so the bound is at most
  $2\times10^{-4}$ of the smallest $J$.
- **The overlap** (`workflows/exchange.py:421-446`) is $\langle\psi^\uparrow|S|\psi^\downarrow
  \rangle$ with the augmentation term: `PlaneWaveStates.overlaps(..., other=)` aligns the two
  spheres by Miller index and adds `_augmentation_term(self.becp[i], other.becp[j])`
  (`topology/states.py:503-514`). The band axis of `u_matrix` is the kept bands, which is
  what `_kept_bands` selects.
- **The chi0 contraction** (`tddft/siteexchange.py:72-134`). With $M_G = \langle\psi^\uparrow_
  {n\mathbf k}|e^{-i(\mathbf q+\mathbf G)\cdot\mathbf r}|\psi^\downarrow_{m,\mathbf k+\mathbf
  q}\rangle$ and $X_0 = (2/\Omega)N_k^{-1}\sum F\,\overline{M_G}M_{G'}$ (the docstring of
  `spinchi0.py`), the site field $\sum_{\mathbf R}e^{-i\mathbf q\cdot\mathbf R}w_a(\mathbf r -
  \mathbf R)B_{xc}$ has the coefficients of `site_vectors`, and $X_{ab} = -\Omega\,\overline
  {\beta_a^\dagger X_0\beta_b}$ follows. The Hubbard pairs need no phase, since $|\phi_{\mathbf
  k}\rangle\langle\phi_{\mathbf k+\mathbf q}|$ between two Bloch states is $N\sum_{\mathbf R}
  e^{-i\mathbf q\cdot\mathbf R}|\phi_{\mathbf R}\rangle\langle\phi_{\mathbf R}|$. The run file
  `chi0_k4_n40_e60_r1.json` has $X_{12}(0,0,1/4) = 6.917 - 6.917i$ against $19.116 - 19.116i$
  on the Wannier route, the same phase, and $6.917 + 6.917i$ without the conjugation.
- **The refusals** read real attributes: `Calculation.spiral`, `System.spiral_q`, `lspinorb`,
  `noncolin`, `nspin`, `Calculation.magnetic_field` (built from `System.has_applied_field`,
  which covers a constrained moment, `B_field` and the card), `System.two_fermi_energies` (a
  property), and `require_no_spin_flip`. `get_exchange` calls the guard before the SCF
  (`calculator.py:1863`). The caller-built k-set of the band check goes through `for_spin`
  (`workflows/nscf.py:608`, `:652`).
- **The fast files pass**: `tests/unit/test_exchange.py` 31 passed in 48 s and
  `tests/unit/test_exchange_workflow.py` 15 passed in 24 s here, each alone.

## Findings, ranked

Each finding has a small table (where it is, and its mark) and then the claim, what is wrong,
the evidence and the correction in prose.

### 1. No fast test pins $s_a s_b$ where the library applies it

| where | mark |
|---|---|
| `defuqumat/workflows/exchange.py:392` (`j_r`), `:400` (`jq`), `:326` (`orbital_resolved`) | test that cannot fail |

The claim is in `tests/unit/test_exchange.py:9-11`, "the check decides `s_a s_b` and the sign
together", and in the record, "the one check that is independent of the formula fixes both the
overall sign and the factor".

What is wrong is the place that the tests reach. The supercell test, the two-site test and the
ring multiply the raw `x` by the signs themselves, inside the test (`test_exchange.py:55`,
`:66`, `:276`, `:737`). So they pin `ExchangeSum.signs`. They do not touch `exchange_result`,
which is where the bonds, `jq_mesh`, `shells`, `write` and the facade get the factor. The
tests of the result object are on parallel moments (the spiral, silicon held at a moment), or
they check consistency only: the bonds test on the antiparallel model compares `jq` with
`jq_mesh`, and both lose the factor together.

The evidence is two mutations, each run against both fast files (`mutations_signs.log`,
`mutations_signs_workflow.log`). With `j_r = x_r` and `jq = model.x`, `test_exchange.py` reads
31 passed and `test_exchange_workflow.py` reads 15 passed. With `orbital_resolved` returning
its table without the factor, the same; the method has no test at all (`grep orbital_resolved
tests/` finds none). No other test file uses `exchange_result` or `get_exchange`. The only
pins are `tests/regression/test_exchange_feo.py:73`, `:77` and `:110`, in a slow file that
nobody has run through pytest.

The correction is one assertion on the antiparallel model: the signed `ExchangeResult.
couplings[ir, a, b]` against the supercell's Richardson value. `sign_pin.py` computes it on
the equal-channel model of the unit file. For $J_{01}(0,0,0)$ the supercell reads
$+0.024748162$ with $s_a s_b = -1$ from its own density matrix, `couplings` reads
$+0.024748164$, and without the factor it would read $-0.024748164$ (bond vertex:
$-0.273542093$, $-0.273542090$, $+0.273542090$). So the library is right today, and the
assertion would fail under the mutation. One more line pins `orbital_resolved(...).sum()`
against `couplings` on the same model.

### 2. The band check takes the wrong direct bands under `exclude_bands`

| where | mark |
|---|---|
| `defuqumat/workflows/exchange.py:636-643` | bug (latent) |

The claim is that `direct[spin][:, offset:offset + num_wann]` are the direct bands of the
model's functions, with `offset = below + sum(1 for b in excluded if b <= below + 1)`.

What is wrong is the bookkeeping. `direct` holds every solved band from the lowest, and
`w.eigenvalues` holds the kept bands only (`workflows/wannier.py:757-758`). The right columns
are `_kept_bands(w)[below:below + num_wann]`. The code's offset counts only the excluded
bands up to index `below + 1`, and a contiguous slice is wrong whenever an excluded band lies
among the columns.

The evidence is arithmetic and not a run (`eta_offset.log`). For `exclude_bands = (1, 2, 3,
4)` with no kept band under the window the offset is 1 and should be 4. Over 528 small cases
the columns differ in 372, and already the first column in 54. The cases of the record have
no excluded band (the O 2s bands are cut by the outer window), so no run saw it.

The effect, by the same arithmetic, is that $\eta_2$ compares shifted bands and is of the
order of the band spacing. The run is then refused with "eta_2 off the mesh ... against 0.03
eV", which reads as a bad basis. It is a false refusal with a misleading number, and it does
not change a $J$.

The correction is `kept = _kept_bands(w)` and `d = direct[spin][:, kept[below[0]:below[0] +
w.num_wann]]`, with a fast test that has two excluded bands (silicon with its two lowest
bands excluded is enough).

### 3. The chi0 exchange has no test beyond the row sum at $\mathbf q = 0$

| where | mark |
|---|---|
| `defuqumat/tddft/siteexchange.py:128-134` (`exchange_from_response`), `:91-93` (the site phase), `tests/regression/test_exchange_chi0.py` | missing test |

The claim is the design's: "the conjugation is fixed at a 4x4x4 point with $a \neq b$".

What is wrong is that no test calls `exchange_from_response`. The slow file contracts by
hand at $\mathbf q = 0$ on a 2x2x2 mesh. Every phase is real there, so the conjugation and the
site phase $e^{i\mathbf q\cdot(\boldsymbol\tau_a + \mathbf d_a)}$ cannot be seen. The
`conjugate=False` switch exists "for the check", and nothing uses it outside
`runs/run_chi0.py`. So the function that the library's warning names as the route of record
is covered by one harness run.

The evidence is `grep -rn "exchange_from_response\|conjugate=False" tests/`, which finds
nothing. The derivation of "What I checked" and `chi0_k4_n40_e60_r1.json` say that the code
is right today.

The correction is a fast test of `exchange_from_response` on a synthetic `X_0` built from
random matrix elements, which pins the conjugation and the factor $-\Omega$ against the pair
sum written in the test. The slow file gets one point with $\mathbf q \neq 0$ and $a \neq b$,
with the phase that inversion requires.

### 4. A held orbital order is neither refused nor measured

| where | mark |
|---|---|
| `defuqumat/workflows/exchange.py:463-502` | missing guard |

The claim is the refusal table of the design, beside `.claude/rules/scope.md` (P209), which
lists what refuses a held state: the transverse susceptibility and the real-time propagation
among others.

What is wrong is a regime that falls between the two. `Calculator.with_orbital_constraint`
and a `TENSOR_MOMENTS` card add a penalty to `hubbard_potential`, with its energy outside
the reported total. I found nothing that refuses such a state on the way of `get_exchange`:
`require_an_exchange_regime`, `run_wannier` and `fixed_density_states` do not read
`constraints`. The penalty is then part of $H^\uparrow - H^\downarrow$ on the correlated
block and turns with the atom, and the state is stationary for another functional. The
real-time route refuses it because "the frozen Hubbard potential would carry the penalty's
potential, which is not part of the physical Hamiltonian" (`realtime/propagate.py:244-252`),
and the chi0 route refuses it too (`tddft/spinchi0.py:375-381`). So the check of record
cannot run where the Wannier route would run with no message. This matters for this plan,
whose point is the exchange in a chosen orbital state.

The evidence is reading only. No run was made, so I did not see `get_exchange` finish on a
held state.

The correction is the user's choice between two. Refuse by name when
`calculation.hubbard_coefficients["constraints"]` is not `None`, with the reason of the
real-time route. Or measure the exchange of a held state against the same state seeded and
released, and say in the docstring that it passes.

### 5. The home gauge is not pinned on real Wannier output, and the slow supercell is looser than the decision

| where | mark |
|---|---|
| `tests/regression/test_exchange_feo.py:158-160`, `:190-204`; `tests/unit/test_exchange_workflow.py` | missing test, regression risk |

What is wrong has three parts.

- On FeO `function_cells` is zero (the sites as given), so every FeO number is blind to the
  gauge. The slow supercell's `site()` takes the functions of an atom in the raw cell and
  does not read `function_cells`, where the unit file does (`test_exchange.py:151-154`).
  With the recipe `near=True` of `runs/feo5.py` it would turn another bond with no message.
- On silicon the second site is one cell away, but the two checks made there (the overlap is
  the identity, the closure sums to one) hold for any diagonal gauge. The sign of $D$ against
  the `function_cells` that `run_wannier` writes is therefore fixed by reading only. I read
  it and it is right.
- The slow supercell test compares one bond, $J_{23}(2,0,0)$, with a bound of $10^{-3}$ meV.
  Check 5 of the decision asks $10^{-4}$ meV on a second-shell and a first-shell bond, and
  the harness measured $1.0\times10^{-6}$ and $4.7\times10^{-6}$ meV on the two. The bound
  is still $6\times10^{-5}$ of the bond, so it is a test; it is 1000 times the measurement.

The correction: in `test_exchange_workflow.py`, on the held silicon sets, `split` on each
atom against `up.onsite(a).matrix - down.onsite(a).matrix` (one line, no new run). In the
slow file, `site()` with `cell - function_cells[m]`, the first-shell bond $J_{22}(3,0,1)$
beside the second-shell one, and the bound $10^{-4}$ meV of the decision.

### 6. `num_iter > 0` is refused after the SCF, and the fixed-occupation path has no test

| where | mark |
|---|---|
| `defuqumat/workflows/exchange.py:798-803` and `:839-855`, `defuqumat/calculator.py:1863-1865` | guard order; guard never shown to fire |

What is wrong is the order. The facade runs `require_an_exchange_regime`, then the ground
state, then `run_exchange`, which refuses the minimisation. A call with no cached state pays
an SCF for a refusal that needs only the arguments. The fast test uses a calculator whose
SCF is cached, so it cannot see the order.

Separately, `_gap_middle` and its refusal ("no single level separates") are reached only for
fixed occupations, and no test reaches them (the record says so). Its count assumes that
every excluded band is occupied and below the set. A tetrahedron run takes the same path,
since `occupations != "smearing"` sets the width to zero, and it would be refused there with
a message about fixed occupations.

The correction is to move the `num_iter` check into `require_an_exchange_regime` (it needs
`engine_options` and `accept_minimisation`), and to add one synthetic test of `_gap_middle`
on two stand-in sets, firing and passing.

### 7. The warning carries the verdict and the numbers of one material

| where | mark |
|---|---|
| `defuqumat/workflows/exchange.py:724-745` | nit |

The warning itself is tested as the task asks. `_warn_ligand_share` is shown firing on a
model with site-ligand splitting and quiet on the same model with that splitting removed, for
both vertices (`test_exchange.py:764-788`). The mutation that puts the share on the
site-site elements is killed by that test. Through `exchange_from_wannier` it is shown quiet
on silicon (`test_exchange_workflow.py:129-136`), and it fires through it only in the
fixtures of the slow file and in the run files.

What is wrong is the text. For any crystal with a ligand share above 0.1 it gives three FeO
numbers and says "there the chi0 route is the number of record". The reader of another oxide
cannot tell that "there" is FeO. The route that it names is not behind the facade, and it
refuses a held state and a reduced k-set. The threshold 0.1 is a choice (the record says so),
and the verdict that the text carries rests on one window (see the last section).

The correction is to keep the measured part (the share against the bonds, and the vertex)
with one sentence that $J$ depends on the vertex there, and to move the FeO history to the
guide.

### 8. Smaller points

- `workflows/exchange.py:589`: `smearing_order(smearing)` with `degauss > 0` and the default
  `smearing=None` fails with `'NoneType' object has no attribute 'lower'`. Refuse by name.
  Nit.
- `workflows/exchange.py:172-174`: `vertex` answers `"onsite"` for a result with no model. It
  should answer `None`. Nit.
- `workflows/exchange.py:44-49`: the memory line says 24 bands and about 45 MB. The kept
  states are `num_bands + 4 = 28` bands (44 MB for the two sets), and the projectors of the
  two sets (about 40 MB each by the design's count) are kept beside them and are not in the
  figure. Nit.
- `wannier/exchange.py:150-171`: `fermi_level_for_count` bisects a count that is not
  monotonic for Methfessel-Paxton and cold smearing. On nickel the `kmesh` path found the
  run's level ($1.1\times10^{-14}$), so this is a risk and not a defect. Regression risk.
- `workflows/exchange.py:505-520`: `_EV_WINDOW` is a number of widths, not eV. Nit.
- `workflows/exchange.py:822-824`: the band check does not forward `calculation` or
  `k_batch` to `fixed_density_bands`, so it builds a second `Calculation`. Nit.
- `tests/unit/test_exchange_workflow.py:111-144`: the test of the overlap bound sets it to
  zero. It shows that the branch fires. No test places a bound between two measured values.
  Acceptable, since no default bound exists.

### The traps of the task, where no finding came out

- **Rule D4.** $X_{ab}$ is a sum over all pairs with a kernel that depends on the energies
  only, and $M_a$, the moments and the closure parts are traces over a block, so a rotation
  inside a multiplet leaves them. The overlap test turns the triplet at $\Gamma$ on purpose
  ($2.3\times10^{-4}$) and still reads the identity. The `"delta"` table and the
  Luttinger-Tisza vector are not defined inside a multiplet, and both docstrings say so.
- **`abs` at a forced zero.** Nothing here is differentiated. The O block of the
  antiferromagnet, zero by symmetry, never divides: `overlap_distance` is taken on the sites
  only, `_offsite` divides by the norm of the site blocks, and the default `sites` compares
  norms with the largest one.
- **A hand-rolled `vmap` over k.** `spin_overlap` goes through `PlaneWaveStates.overlaps`.
  The loops of `exchange_sum` are host NumPy over the mesh of the model.
- **An identity with the same factor on both sides.** The closure and `torque_balance` are
  guards on the implementation, as their docstrings say. The prefactor is fixed by the
  supercell and the two-site model (the mutation $1/4$ for $1/2$ is killed by 24 tests).
  The factor $s_a s_b$ is the exception, finding 1.

## What was not verified

- **The gate and the suite** were not run. The two fast files were run, each alone:
  `tests/unit/test_exchange.py` 31 passed (48 s) and `tests/unit/test_exchange_workflow.py`
  15 passed (24 s).
- **The two slow files** were not run, by the rule of the project. Their numbers agree with
  the run files (next section). They were never run through pytest by anyone.
- **The chi0 route** was read and compared with the run files. I ran nothing on it.
- **`spin_overlap` on an ultrasoft dataset** is covered by the harness number of the record
  ($2.0\times10^{-8}$ for the same channel solved twice) and by reading. The fast test is
  norm-conserving.
- **The Luttinger-Tisza numbers of P213** were read in `notes/spin-orbital/docs/lt_check.log`
  and agree with the text (89.219 against 84.138 meV for the bond vertex, 100.628 against
  107.641 for the onsite one). I did not recompute them.

## `RECORD.md` and `PLAN.md` P213 against the code and the run files

Read after the findings above. The numbers first, then two points of interpretation.

**The numbers hold.** Every number that I compared is in its run file.

- `bond_b_af_recipe.json`: $J'_{12}(0)$ = -86.040 (bond) and -114.027 meV (onsite);
  $X_{12}(0,0,1/4)$ = 10.912 - 10.912i and 19.116 - 19.116i; the shells 1.035, 1.407, -15.447
  and 0.306, -0.549, -17.981; one block 89.117 = 84.137 + 4.980 and -69.530 = 107.641 -
  177.172; the supercell -15.446990 against -15.446989 and 1.035406 against 1.035401, with
  the signs (1, -1) and (1, 1) read from the supercell; the one-block curvature 89.11722 both.
- `bond_b_af_recipe_share.json`: the ligand share -151.03 and -165.27 meV, and the warning
  text as it fires.
- `bond_b_af_min.json`, `bond_c_af_recipe.json`, `bond_b_fm_recipe.json`: -98.75, -88.27 and
  -150.88 meV with their balances. The 14.8 and 10.6 per cent of check 4 follow.
- `chi0_k4_n40_e60_r1.json`: the Goldstone residual 0.01524, $M_a$ = -956.69 against -957.06
  mRy, the row sum 947.93, $X_{12}(0)$ = 77.096, the conjugation at $(0,0,1/4)$. The six
  2x2x2 files give the convergence table.
- The counts: 31 and 15 fast tests. The guard order "before the SCF" is true for
  `require_an_exchange_regime`, and not for the `num_iter` refusal (finding 6).

**One sentence of the record is stronger than the test file supports.** "The supercell check
now decides the sign of the moments" is true of the module's `signs`. It is not true of the
bonds that the result object returns (finding 1).

**The chi0 reference: a diagnostic that the record does not give.** At some $\mathbf q$
symmetry forces $X_{12}$ to zero. The argument has three steps. $X_{12}(\mathbf R)$ is real
for a collinear state without spin-orbit coupling, so $X_{12}(-\mathbf q) = \overline{X_{12}
(\mathbf q)}$. The inversion about Fe1, with Fe2 at $(1/2, 1/2, 1/2)$, gives $X_{12}(\mathbf
q) = e^{-2\pi i(q_1+q_2+q_3)}\,\overline{X_{12}(\mathbf q)}$, the phase that the record uses
at $(0,0,1/4)$. And $X_{12}(\mathbf q)$ is periodic in $\mathbf q$. At a point with $2\mathbf
q = \mathbf G_0$ the first and the third step make $X_{12}$ real, and the second then makes
it zero when the components of $\mathbf G_0$ have an odd sum. This holds at $(0, 0, 1/2)$ and
at $(1/2, 1/2, 1/2)$, and not at $(0, 1/2, 1/2)$. The Wannier route reads $1.3\times10^{-3}$ meV
and less at these points under `nosym`. At $(1/4, 1/2, 3/4)$ of the 4x4x4 mesh I did not
derive the zero; there the basis is the Wannier reading ($1.7\times10^{-3}$ meV). On the
chi0 route these points read the truncation error. The 2x2x2 run files have it at $(0, 0,
1/2)$:

| `ecut_response` (Ry) | 30 | 45 | 60 | 60, $r_m \times 1.1$ |
|---|---|---|---|---|
| $\mathrm{Im}\,X_{12}(0,0,1/2)$, chi0 (meV) | -23.70 | +17.35 | +0.205 | +0.005 |
| the same, Wannier | | | 0.000 | |

At 4x4x4 and 60 Ry the two zeros read -0.18i and -0.15i meV. Two readings follow, and I do
not choose between them.

- The spread from 30 to 60 Ry is not a relative error of 18 per cent. At 30 and 45 Ry an
  element that is zero by symmetry is off by 20 meV, of the size of the spread of $X_{12}(0)$
  itself (145.1, 120.0, 140.7). So the two lower cutoffs are not points of a convergence
  series, and "77 $\pm$ 14" is not an error bar of the 60 Ry value.
- At 60 Ry the zero holds to 0.2 meV. This can mean that the 60 Ry values are better than 18
  per cent, which would tighten the reference and put the bond vertex's 86.0 meV further
  outside it. It can also be one cutoff where the sphere happens to be balanced. A run at 75
  or 90 Ry decides, and the zero is the number to read first in it.
- Which step breaks can be read from the values: they are purely imaginary, so the
  inversion holds, and what fails is the reality at $2\mathbf q = \mathbf G_0$, meaning the
  periodicity in $\mathbf q$. A possible cause, not established: `spin_response_sphere`
  (`tddft/spinchi0.py:130-146`) keeps $|\mathbf G|^2 \le$ `ecut`, a sphere centred at
  $\mathbf G = 0$ and not at $-\mathbf q$, so the set of $\mathbf q + \mathbf G$ is not the
  same at $\mathbf q$ and at $\mathbf q - \mathbf G_0$. This is code from before this stage,
  and I did not test the idea.

**The failed check 2 and the verdict, in bonds.** This is interpretation. The window of check
2 is on $|X_{12}(0,0,1/4)|$, which in two shells is $4.243\,J_1 + 1.414\,J_2$: a difference of
two terms, 6.0 against 21.8 meV for the bond vertex. In bonds the two routes read

| | $J_1$, other sublattice | $J_2$ |
|---|---|---|
| chi0, two-shell fit | +2.97 (the decision gives 1.2 to 4.8) | -15.82 |
| bond vertex, the same fit | +1.71 | -16.05 |
| bond vertex, the bonds | +1.41 | -15.45 |

So $J_2$ agrees to 1.5 per cent fit against fit, and $J_1$ of the bond vertex is inside the
range that the decision gives for the chi0 fit. The whole distance between the routes is one
number, $J_1$ smaller by 1.3 to 1.6 meV: six of these bonds give the 9 meV between 86.0 and
77.1, and the same bonds give the miss at $(0,0,1/4)$. The record's "the Wannier $J(\mathbf
q)$ is not a controlled number on this oxide" is therefore a statement about 1.5 meV on
$J_1$, against a reference whose own error at finite $\mathbf q$ is not established (the
table above, and $X_{12}(0,1/2,1/2)$ at 2x2x2 reading 129.1, 177.8 and 163.1 meV at 30, 45
and 60 Ry, a spread of 30 per cent). The record
does say that the verdict is open to be overruled. I would write the result as "the routes
agree on $J_2$ to 2 per cent and differ by 1.5 meV on $J_1$", and leave "method of record"
until the chi0 side has a run above 60 Ry.

**The margin of P213's Luttinger-Tisza paragraph** (the bond vertex puts another type-II
pattern 2.5 meV per Fe below the computed one, and 3.2 of its 5.1 meV come from bonds beyond
6.13 A) is read from `lt_check.log` and agrees with it. Bonds beyond 6.13 A are folded on a
4x4x4 mesh, so that margin is not resolved by this mesh. P213 says that it is below what the
theorem resolves; the folding is one more reason.

## Fix log (2026-11-30, branch `spin-orbital-review5` from `b6bfec66`)

Each finding was fixed by Opus. Every new test was run on the source of `b6bfec66` with the
tests of the fix in place; where the code was right already, the evidence that the test can
fail is a mutation of `review_checks/mutations.py` (four new entries), with the logs
`mutations_fixes.log` and `mutations_fixes_workflow.log`. The fast files after the fixes:
`tests/unit/test_exchange.py` 35 passed (58 s) and `tests/unit/test_exchange_workflow.py` 22 passed (52 s),
each alone. On the old source the same files read 34 passed and 1 failed, and 16 passed and
6 failed.

- **Finding 1, the signs where the library applies them.** No code change; the library was
  right. `test_the_result_object_carries_the_signs_of_an_antiparallel_pair[onsite|bond]`
  (`test_exchange.py`) compares `ExchangeResult.couplings[ir, a, b]` with the supercell's
  Richardson value on the antiparallel equal-channel model, for `J_01(0)`, `J_01(1,1,0)`
  and `J_00(1,0,0)` (bound 1e-7, measured 2e-9 to 6e-9 in `sign_pin.log`), checks that
  `J'_01(q)` averaged over the mesh is `J_01(R = 0)`, and that `orbital_resolved(a, b, R)`
  sums to `couplings`. The two mutations of the review, "exchange_result without s_a s_b (J(R) and J(q))" and "orbital_resolved without s_a s_b", which read 31 passed before, are each killed by the two cases of the new test (`mutations_fixes.log`).
- **Finding 2, the band check under `exclude_bands`.** `exchange_from_wannier` takes the
  columns `_kept_bands(w)[below:below + num_wann]` of the direct solve. The test
  `test_the_band_check_reads_the_kept_bands_under_exclude_bands` (`test_exchange_workflow.py`)
  excludes the four valence bands of held silicon. Corrected after the read of the fixes
  (`REVIEW-FIXES.md`, finding 1): the first basis of the test, eight sp3 functions on bands
  5 to 12, lacks rank. A kept level carries an irrep the trial orbitals cannot reach, the
  projection has a null singular value at the noise of the solve (5.0e-9 and 5.3e-9 of the
  largest here), and the Loewdin step takes that direction from round-off; the
  imaginary part of 3.6e-3 of `max |J|` that the bound refused was that noise, and the
  monkeypatch that lifted the bound is gone. The test now takes bands 5 to 14 with a frozen
  window up to `E_F + 3.5` eV (`num_bands = 10`, `symmetry=False`, `dis_num_iter = 0`), a
  projection of full rank (1.8e-2 and 1.9e-2), which passes every bound in force; at the
  mesh points `eta_2` reads 8.0e-15 and 4.9e-15 eV, and 6.81 and 7.09 eV with the old
  offset (`REVIEW-FIXES.md`, `finding2_wellposed.log`). On the first basis the old source
  read `ExchangeBasisError: ... eta_2 off the mesh 6.8141, 7.0877 eV against 0.001 eV`.
- **Finding 3, the chi0 contraction.** No code change. `test_the_chi0_contraction_is_the_pair_sum`
  (`test_exchange.py`) builds `X_0` from random complex matrix elements by the formula of
  the docstring of `spinchi0.py` at `omega = 0`, with `Omega = 7.3` and `N_k = 5`, and
  compares `exchange_from_response` with `-(1/2N_k) sum F T^a conj(T^b)`,
  `T^a = 2 sum_G beta_a(G) M_G`, to 1e-12; `conjugate=False` misses by more than 0.1 of
  `X`. The mutations "exchange_from_response without the conjugation" and "with +Omega" are each killed by it. The slow file `tests/regression/test_exchange_chi0.py` gets
  `test_the_conjugation_and_the_site_phase_at_a_quarter` (edited, not run): on the 4x4x4
  mesh at `q = (0, 0, 1/4)`, `X_12 = 6.917215 - 6.917254i` meV of `chi0_k4_n40_e60_r1.json`
  to 0.05 meV, the phase `X_12 = -i conj(X_12)` of inversion to 1e-3 of `|X_12|`, and the
  conjugate without the conjugation. Departure: the review asked for the point on the
  existing 2x2x2 state, but there every `X_12` is real or a zero of symmetry
  (`chi0_k2_n40_e60_r1.json`), so the conjugation cannot be seen; the 4x4x4 state costs
  about 8 more minutes on one D22 core (the run file's walls); its peak memory is not
  recorded.
- **Finding 4, a held orbital order** (the user's decision of 2026-11-30: refuse now,
  measure later). `require_an_exchange_regime` refuses a calculation whose
  `calculation.hubbard.constraints` is not `None`, which both a `TENSOR_MOMENTS` row and
  `Calculator.with_orbital_constraint` set, with the reason of the real-time route.
  `test_a_held_orbital_order_is_refused_before_the_scf` builds FeO (never run) held both
  ways, patches `get_scf` to count its calls and stop, and finds the refusal with zero
  calls; the free FeO passes the guard. On the old source: `_NoSCF: the SCF was entered`.
  Lifting it is `OPEN.md` Part XXXVIII item 8; the guide's Limits note and table and
  `.claude/rules/scope.md` (the held-state list of the DFT+U entry) list it.
- **Finding 5, the gauge and the slow supercell.** `test_the_turned_blocks_are_the_onsite_blocks_of_the_sets`
  checks `ExchangeResult.model.deltas[i]` against `up.onsite(a).matrix - down.onsite(a).matrix`
  to 1e-12 of `max |Delta|` (measured 2.5e-17 to 9.7e-17 Ry against 1.4e-2), on the held
  sets and on a second pair. Departure from "one line, no
  new run": on the held sets every atom has its four functions in one cell, and on a mesh
  of 2 the phases `exp(2 pi i k.t)` are +1 or -1, so `D = D^+` and no check there sees the
  gauge. The second pair puts the s of atom 0 at the origin and its p one cell away
  (`function_cells` (1, 0, 0)) on a Wannier mesh of 3 (3 x 3 x 3 first, 3 x 2 x 2 since the
  read of the fixes, for the time of the gate), two more projection-only runs of silicon. The test passes on the old source, as it should. The mutation "home gauge with D and D^+ exchanged", which every other test of the workflow file survives (the unit file kills it on its models), is killed by it alone, and "exchange_from_wannier without the home gauge" by it and by the interpolated-mesh test (`mutations_fixes_workflow.log`). The slow file
  `test_exchange_feo.py` (edited, not run): `site()` reads the functions of an atom in the
  cell `R - t_m` of `function_cells`, the first-shell bond `J_22(3,0,1)` is checked beside
  `J_23(2,0,0)` with the signs `(1, 1)` and `(1, -1)` from the supercell, and the bound is
  1e-4 meV, check 5 of `DECISION.md`. Three of the four pairs were measured under it (the
  bond turn 1.0e-6 and 4.7e-6 meV, the onsite turn on the second shell about 1e-5 meV); the
  onsite turn on the first-shell bond was never measured.
- **Finding 6, the order of the `num_iter` refusal, and `_gap_middle`.** The refusal moved
  into `require_an_exchange_regime(calculation, projections, engine_options,
  accept_minimisation)`, which the facade calls before the SCF with the two options. Its
  text is unchanged. `test_a_minimisation_is_refused_before_the_scf` uses a fresh silicon
  calculator with `get_scf` patched to count and stop: the refusal fires with zero calls,
  and `accept_minimisation=True` reaches the SCF once. On the old source: `_NoSCF: the SCF
  was entered`. `_gap_middle` now counts as occupied only the excluded bands below the kept
  ones, refuses an excluded band among them, and its message names tetrahedra beside fixed
  occupations. `test_the_middle_of_the_gap_for_fixed_occupations` on stand-in sets: the
  middle 6.8 with no exclusion, with band 1 excluded below and band 7 excluded above, the
  refusal for band 3 among the kept ones, and the degenerate cut. On the old source:
  `assert 2.8 == 6.8` (the band above the set counted as occupied).
- **Finding 7, the warning.** It keeps the measured part (the ligand share against
  `sum_j J s s`, per site, and the vertex) and says that the vertex fixes how the elements
  turn. The FeO numbers and the verdict were already on the guide's spin-model page ("What
  can we compare with?"); the page's quote of the warning is updated, and one sentence says
  that the warning gives only the numbers of the run. No notebook quotes the old text
  (grep of `notebooks/`). The existing warning tests (`test_the_ligand_share_warns`, the
  silence on silicon) match on "ligand share" and pass.
- **Finding 8, the smaller points.**
  - `degauss > 0` with `smearing=None` is refused by name (`test_a_smearing_width_with_no_name_is_refused`;
    old source: `AttributeError: 'NoneType' object has no attribute 'lower'`).
  - `ExchangeResult.vertex` is `None` with no model (`test_a_result_with_no_model_has_no_vertex`;
    old source: `assert 'onsite' is None`).
  - The memory line of the module docstring: 28 kept bands, 44 MB of states for the two
    sets and about 40 MB of projectors per set, about 125 MB in all.
  - `fermi_level_for_count` warns when a Methfessel-Paxton or cold count reaches the
    electron count at more than one level (a scan at a quarter of the width, the gap's
    flat count not counted); Gaussian and Fermi-Dirac are skipped.
    `test_a_smearing_whose_count_reaches_the_electrons_twice_warns`: two levels 0.3 Ry
    apart under Methfessel-Paxton at 0.1 Ry reach 2 electrons at three levels and warn; a
    Gaussian on the same levels is quiet at 0.15 Ry. On the old source: `DID NOT WARN`.
    The scan costs 1.1 to 1.7 s on 2 x 512 x 18 energies at a width of 0.01 Ry and 3.3 s
    at 0.002 Ry (one sample each, this workstation), on the `kmesh` path only.
    The bisection itself is unchanged, since a continuous count always gives it a root.
  - `_EV_WINDOW` is `_WIDTHS_ABOVE_LEVEL`.
  - The band check forwards `k_batch` to `fixed_density_bands`. Departure: `calculation`
    is not forwarded, because `fixed_density_states` refuses a calculation beside a
    caller-built k-set (`_require_a_matching_calculation`), so the band check still builds
    its own.
  - The overlap-bound test is left as it is, as the review accepts.

- **Beside the findings.** `tests/unit/test_spin_flip_symmetry.py::test_every_entry_point_behind_a_refused_method_refuses_a_direct_call`
  failed at `b6bfec66` (run on the main checkout: `TypeError: 'NoneType' object is not
  iterable` in `datasets_for_run`): `run_exchange` built a `Calculation` before any guard,
  so a direct call with a spin-flip group did not reach `require_no_spin_flip`. It now calls
  `require_no_spin_flip(system, ...)` first. The three facade-wide fast files
  (`test_spin_flip_symmetry.py`, `test_unreachable_combinations.py`, `test_parallel.py`)
  with the workflow file: 71 passed. After the last code change: `check_guide.py` passes,
  `guide_facts_diff.py` on `spin-model.md` against `b6bfec66` finds nothing missing,
  `mkdocs build --strict` builds, and `test_check_guide.py`, `test_facade_documentation.py`,
  `test_guide_facts_diff.py`, `test_calculator.py` (not slow) and `test_exchange.py`
  together read 101 passed.

The trap check of the diff found no hit: no `abs` on a differentiated path, no band diagonal
outside an eigenvalue comparison, the caller-built k-set of the new test goes through
`fixed_density_bands`, which applies `kpoints_for_spin`, no NumPy on a traced value, no
complex literal or dtype in the library code, no walk over k. The refusal copied from the
real-time route was checked for this machine: the Wannier step's states come from the
Hubbard potential with the penalty in it (`hubbard_potential` of the held setup), so the
reason holds here.

## Fix log of the read of the fixes (2026-12-01, `REVIEW-FIXES.md`)

Opus again, on the same branch. The new tests were run on the source of `75e4ce11` (the
fixes before this read) with the tests of this round in place, and the four mutations that
survived the read, with three more, were run with `review_checks/mutations.py`
(`mutations_readfixes.log`, `mutations_readfixes_workflow.log`). The fast files after this
round: `tests/unit/test_exchange.py` 36 passed (62 s) and `tests/unit/test_exchange_workflow.py`
24 passed (50 s), each alone.

- **1. The rank of the projection.** The cause of the imaginary part of the old test basis
  is the read's: the projection lacks rank and the Loewdin step fills the missing direction
  from the noise of the solve. The test of finding 2 moved to the read's basis (above), with
  no monkeypatch. `run_wannier` now keeps `projection_rank`, the smallest `s_min/s_max` of
  `A(k)` on the rows of the outer window (`EngineResult.lwindow`) over the mesh, and
  `projection_rank_point`, on `WannierFunctions`; it is computed for every run and refuses
  nothing there. `exchange_from_wannier` refuses a set below `min_projection_rank`
  (`MIN_PROJECTION_RANK = 1e-4`, a keyword of it and of `run_exchange`, `None` lifts it, in
  `bounds` of the result) before anything is summed, with the channel, the point and the
  number. Measured on held silicon (one sample each): bands 1 to 8, 0.229 in both channels
  (the fixtures `held` and `unpolarized`, and the split-cell set); bands 5 to 14 with the
  frozen window, 1.89e-2 and 1.78e-2; bands 5 to 12, 5.0e-9 and 5.3e-9.
  `test_a_projection_that_lacks_rank_is_refused` shows the refusal on bands 5 to 12 and full
  rank on bands 5 to 14; on `75e4ce11`: `AttributeError: 'WannierFunctions' object has no
  attribute 'projection_rank'`. The mutation "no rank guard" is killed by it. The FeO and
  nickel runs of record, read on D22 with the recipe of `runs/feo5.py` and
  `runs/run_metal.py` (`review_checks/rank_of_record.py`, worktree `/l/ladovj1/w-so5fix`):
  FeO a1g AF 4x4x4 (state b, the recipe of record) 0.1720 and 0.1720; FeO state c AF
  0.1721 and 0.1721; FeO b FM 0.1731 and 0.1716; the 2x2x2 state of the slow chi0 file under
  `nosym` and `noinv` 0.1720 and 0.1720; nickel 8x8x8 0.1352 and 0.1336 (up and down; logs
  `review_checks/rank_*.log`, one sample each, D22, one core, 57 to 384 s a case). So every
  run of record sits three orders above the bound, and silicon's noise basis four orders
  below it. The minimised variant of record (`bond_b_af_min`) has the projection of the
  recipe, since the rank is read from `A` before any iteration.
- **2. `_gap_middle`.** Fixed occupations take `spin_electron_counts(nelec,
  tot_magnetization)`: each channel fills its lowest `n_sigma` solved bands, so every kept
  and excluded band has a known filling (an excluded band among the kept ones is no longer
  refused there), and the level is the middle between the highest occupied and the lowest
  empty kept state over the mesh and both channels. Refused: a count that is not whole, and
  occupied states that are not below the empty ones (the constrained moment). Tetrahedra
  keep the pooled count, refuse a metal (the number of states under the level changes with
  k in a channel) and an excluded band among the kept ones, the last also in
  `require_an_exchange_regime` before the SCF (it now takes `exclude_bands` and
  `num_bands`; the facade passes them). `test_the_middle_of_the_gap_without_a_smearing` has
  the four cases of the read (a band among the kept ones is now a level, 2.8; a held moment
  of 2 that overlaps is refused, one that does not gives 7.25; 8.5 electrons are refused;
  the tetrahedron metal is refused) and the guard firing and passing. On `75e4ce11`:
  `NotImplementedError: an excluded band among the kept ones ([3]) under occupations
  without a smearing`.
- **3. The level under an overshooting smearing.** `fermi_level_for_count` finds the level
  with the SCF's `_bisect_fermi` (efermig: a Gaussian bisection, then Newton on the true
  count) and keeps the warning, whose text now names the level it takes. The scan is one
  call of `occupations` per chunk of levels. `test_the_level_of_an_insulator_under_overshooting_smearings`
  (the insulator of the read): Methfessel-Paxton warns at three levels and the level is in
  the gap with no negative occupation, cold is quiet. On `75e4ce11`: the smallest
  occupation `-0.03545762353172776`. The mutation back to a bisection on the true count is
  killed by it. This changes the level of the `kmesh` and `sum_degauss` path only; the
  direct sum of every FeO number of record takes the run's level. The nickel numbers on
  finer meshes (cold smearing, where the record found the run's level to 1.1e-14) were not
  run again.
- **4. The four surviving mutations.** The column choice is `_direct_columns(w, e_mesh)`,
  and `test_the_columns_of_the_direct_solve` checks it on stand-in sets with an excluded band
  among the columns, with `below > 0`, and with a count that changes with k (on `75e4ce11`:
  `ImportError`, the function did not exist). The mutations "a contiguous slice from the
  first kept band of the model" and "below dropped" are each killed by it. The cold
  insulator of item 3 is quiet, and the mutation that counts the zeros of the gap is killed.
  The `k_batch` line of the band check stays with the slow FeO file: held silicon has two
  Fermi levels, which the guard refuses, so no fast test runs `run_exchange` to the band
  check.
- **6. Smaller points.** `write` prints `# vertex: not recorded` for a result with no model
  (on `75e4ce11`: `# vertex: None`). `engine_options=dict(num_iter=None)` is projection only
  (`int(... or 0)`), checked in `test_a_result_with_no_model_has_no_vertex`. The gate: the
  FeO calculators of the held-order test are built at 20 and 120 Ry on one k-point (only the
  guard reads them), the split-cell set runs on a mesh of 3 x 2 x 2 instead of 3 x 3 x 3
  (the gauge mutation is still killed by it alone, and its distances read 3.3e-17 and 4.9e-17 Ry against `max |Delta|` 1.4e-2, with s-p elements of 1.07e-2 Ry), and the
  full-rank sets are one module fixture shared by two tests. The workflow file reads 50 s with 24 tests, against 52 s with 22 before this round and 66 s
  before these three changes; the first read measured 24 s with 15 tests.
