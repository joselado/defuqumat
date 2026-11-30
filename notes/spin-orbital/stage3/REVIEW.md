# Second read of the Stage 3 code (the energy mapping)

This is the review of `defuqumat/workflows/mapping.py` and `tests/unit/test_mapping.py`
at `29f29c35`, written before `RECORD.md` was opened. The section on the claims of
`RECORD.md` at the end was added afterwards. No code was changed. The scripts are in
`review_checks/`, with their logs beside them, and each one runs with

```bash
PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage3/review_checks/<script>.py
```

The core of the module is right. The star sum, the direction of the pull-back, the swap of
a reversed bond, the reduction by rank, the lattice sum of a spiral and its slope, and the
fit with its errors all pass checks that share no code with them. What is wrong is around
the core: one bug in the rank guard, one missing term, and five properties that no test
would see if they broke.

| # | finding | mark |
|---|---|---|
| 1 | a column that is zero only to round-off passes the rank guard, and corrupts the relation the refusal names | bug |
| 2 | no test sees the pull-backs of the two ends exchanged | test that cannot fail |
| 3 | unrelated Ising labels allow $(\mathbf e_i\cdot\mathbf e_j)(\sigma_i+\sigma_j)$, and only $h$ is added | missing guard |
| 4 | the values of the errors, the slope rows of the leave-one-out and `slope_sigma` are not tested | test that cannot fail |
| 5 | a stated set of operations that is not a group is accepted | missing guard |
| 6 | `ising=True` takes the stars of the full crystal group with scalar labels, and does not say so | missing guard |
| 7 | the claim on $\tau_i\times\tau_j$ holds for a bond from an atom to its own image only | nit |
| 8 | `slope_sigma` given alone weighs the energies with 1 Ry | nit |
| 9 | the four-state test is refused by the count of rows, and its hint is unconditional | nit |
| 10 | the orbital coefficients of the angle mode are tested through the span only | nit |

## What was checked and found right

We first list what holds, since most of the questions of the brief end here.

- The star sum is a group average. A supercell state on $3\times3\times3$ cells was moved
  by every operation with $D_g$ alone: the site $(T, i)$ goes to
  $(T\,M_g + \text{shift}, g(i))$, the orbital $\psi = B_i(\cos\frac\theta2,
  \sin\frac\theta2)$ goes to $D_g\psi$, and the new angle is read with $B_{g(i)}$. No
  `transform_tau`, no $O_g$ and no $\alpha$ enter. Every design row is unchanged. On FeO
  and on the pair cell the seeds go up to order 6 on a site and to the orders $(3,0)$ and
  $(2,2)$ on a bond, with $p = 0, 1, 2$: 3.1e-15 (81 columns) and 1.8e-15 (80 columns). On
  the cell "four" of `CONVENTIONS.md` they go up to order 3 on a site and $(2,1)$ on a
  bond, with $p = 0, 1$: 2.6e-15 (33 columns). In "four" 14 of the 24 operations permute
  the sites in 3-cycles and the turns of two sites differ. With $W$ in place of $W^T$ the
  check fails by 0.58 on FeO and 0.60 on the pair cell (`check2`, `check6`).
- The reduction is complete on the spaces tested. A generic function
  $f = x^p\,(\psi_i^T A\,\psi_i)(\psi_j^T C\,\psi_j)$ with $A \ne C$ random, averaged over
  the group with $D$ alone, lies in the span of the invariants of the terms $(1,1)$,
  $(1,0)$, $(0,1)$ to 4e-15, on three bonds of FeO, three of the pair cell and two of
  "four", for $p = 0$ and $1$, and the rank of the rows is the number of columns in each
  case. The cluster model of the tests is one quadrupole per site, so it excites one
  symmetric combination per bond. This check also excites the antisymmetric part and the
  second bilinear invariant. A cubic single-ion function on FeO and on the pair cell
  passes to 3e-14 (`check2`, `check6`).
- The bond to a neighbouring cell is treated correctly: `d = shift_b + lattice @ rotation
  - shift_a` is the lattice vector of the image, and the mutation `rotation @ lattice`
  fails nine tests.
- A bond that an operation maps onto its reverse is counted once per pair. The stabiliser
  of the undirected bond is the right weight: with the stabiliser of the directed bond
  seven tests fail, and with no weight seven fail.
- A flat spiral has the lattice sum of `sublattice_exchange`, with $2\pi\,\mathbf
  q\cdot(\mathbf R + \boldsymbol\tau_j - \boldsymbol\tau_i)$ in crystal units. The
  positions are the stored ones (`positions_crystal` does not wrap them), and only the
  differences of $\mathbf R + \boldsymbol\tau$ enter, so a wrapped position gives the same
  row. The sign of $\mathbf q$ and the turning frame are each guarded: with $+2\pi$ six
  tests fail, and without $\boldsymbol\tau$ in the separation six fail.
- The slope row is the derivative of the energy row in $\mathbf q$ at fixed phases, with
  the right $2\pi$ and sign. This part is computed: the central difference of the tests,
  and the mutations above.
- That this is the slope of `forces/spiral.py` was read and not run against an SCF. The
  module freezes the periodic parts $U$, meaning that $m'_+(\mathbf r) = m_+(\mathbf
  r)\,e^{i\mathbf q\cdot\mathbf r}$ is frozen, so the angle of site $i$ in the turning frame
  is fixed and its laboratory angle moves by $-2\pi\,d\mathbf q\cdot(\mathbf R +
  \boldsymbol\tau_i)$. The units are pinned by a test of the package:
  `tests/regression/test_spiral_relaxation.py:111-170` compares `gradient.gradient` with a
  central difference in `spiral_q`, the lattice units of the row. What stays a reading is
  that the phase of `SCFResult.site_moments` is the $\varphi_i$ of this frame, which
  `sublattice_exchange` assumes too.
- The Ising count is $E(++) - E(+-) = -\big(2 n_b (K + D\,\mathbf e\cdot\mathbf e) +
  2h\big)$ with $n_b$ bonds per cell, which is $-(8K + 8D\,\mathbf e\cdot\mathbf e + 2h)$
  on diamond ($n_b = 4$, found by distance in `check3`). A four-state fit without $h$
  returns $K + h/n_b$ as $K$ and $E_0 - h$ as $E_0$, with $J$ and $D$ exact (computed:
  0.001675 for $K + h/4$). The "$2K + 2h$" of the plan is the same count for one bond and
  the sign $E = +K\sigma_i\sigma_j + h\sum\sigma$. On the lattice of VCl3, the published case, $n_b = 3$.
- The fitted $J$ does absorb $D\,c_{0i}c_{0j}$. The quadrupole of a site along the bond is
  $c_0 + \mathbf v\cdot\boldsymbol\tau$, so $D\,x\,w_i w_j$ holds $D\,c_{0i}c_{0j}\,x$, and
  $c_0$ is the same on every bond of a star. The offset absorbs $n_b K c_{0i}c_{0j}$ in the
  same way, which the test does not state.
- The errors are right. Over 400 draws of noise the scatter of the three parameters is
  (8.8e-5, 3.8e-5, 1.7e-5), the errors from the residual are (8.9e-5, 3.6e-5, 1.7e-5) in
  rms, and the errors with a stated sigma are (9.0e-5, 3.6e-5, 1.7e-5). The leave-one-out
  refits without the rows of the state and is tested against the hat matrix.
- The cluster of the tests is independent of the design matrix, and no pair is met
  through two images: 0 repeated $(n_1, n_2)$ on diamond, FeO and the pair cell, and the
  shell multiplicities equal those from a reach of 4 without a torus (`check3`, part E).

## 1. A column that is zero only to round-off passes the rank guard (bug)

`defuqumat/workflows/mapping.py:973-977` (`_null_relations`), `:1008-1009`
(`_condition`), `:1213-1214` (`suggest_states`), and the leave-one-out at `:1092`.

The module says that a design without full rank is refused and that the refusal names the
terms. The test of a dead column is `norms == 0`, an exact comparison, and every live
column is then divided by its norm. A star sum that cancels by symmetry is a residue of
1e-16 and not a zero. Such a column is scaled up to unit norm and counts as a direction
that the states fix. This is the trap "a quantity symmetry forces to zero is a residue".

It happens on the first set of states one would run. On a site with a threefold axis,
$\sum_k\cos(\theta + 2\pi k/3) = 0$, so the term $(\mathbf e_i\cdot\mathbf e_j)\,\tau$ on
the nearest bonds vanishes on every collinear state with one orbital angle per sublattice.
FeO, eight such states of the primitive cell, energies from $E_0 - 6Jx$ plus a noise of
1e-6 (`check5`):

```
columns: offset, (e_i.e_j), (e_i.e_j) cos(th_i), (e_i.e_j) cos(th_j)   [bond 2-3 R=(-1,0,0)]
column norms of the last two: 6.9e-16, 9.0e-16
accepted. parameters: [-5.0, 4.0e-03, -1.8e-19, -5.4e-19]
errors    : [7.3e-07, 1.1e-07, 2.9e+09, 2.8e+09]
condition : 2.72        unpredictable: ()
```

So the fit returns two coefficients that the states do not see at all, with a condition
number of 2.7. The error of 2.9e9 Ry is the only sign of it. The coefficients are near zero
because `lstsq` cuts singular values below its own threshold. The cut is not a guard: with
the two columns multiplied by 30 the rank that `lstsq` reports is still 2, and with 100
(norms of 7e-14 and 9e-14) it is 4 and the coefficients are -2.5e7 and -5.3e7 Ry. With the
two columns set to exactly zero `_null_relations` answers "is zero on every state" for
both. The twelve-state run of `check3`, part A, is the same case on FeO and on the pair
cell, with three sets of terms: four of the six are accepted.

Where another relation makes the refusal fire, the residue corrupts what it names. The
term $\tau_i\tau_j$ on the in-plane Fe1-Fe1 bond on flat spirals has $\cos\theta_i\cos
\theta_j = 3/2$ on every state and $\cos\theta_i\sin\theta_j = 0$ to 8e-17. Three draws of
ten spirals give three different relations:

```
+0.3095 [offset] +0.2064 [cos cos] +1 [cos sin] = 0
+1 [offset] +0.6667 [cos cos] +0.3736 [cos sin] = 0
+0.3774 [offset] +0.2516 [cos cos] +1 [cos sin] = 0
```

The right statement is two relations: offset + (2/3) [cos cos] = 0, and [cos sin] is zero
on every state. On the pair cell the same case prints "+1 [cos sin] -1 [sin cos] = 0"
twice and loses the relation between the offset and [cos cos] (`check1`, part B).
`suggest_states(orbitals=[0.4, 1.7])` on the FeO model above names as unreachable
"-1 [(e.e) cos(th_i)] +0.05872 [(e.e) cos(th_j)] = 0", a relation between two residues.

Correction. Take a column as zero when its norm is below a fraction (1e-10) of the
largest column norm, in the three places, and report it as "is zero on every state"
before the singular value decomposition. The offset column is always there, so the
largest norm is a sound scale. Then name the relations from a reduced form of the null
space (one pivot column per relation), since the singular vectors of a null space of
dimension two are an arbitrary mixture. Add a test with the FeO case above: it must raise
and name both columns.

## 2. No test sees the pull-backs of the two ends exchanged (test that cannot fail)

`defuqumat/workflows/mapping.py:646`, and `tests/unit/test_mapping.py:730-787`.

The code is right here: `pa=self.pull[k].get(i), pb=self.pull[k].get(j)`. The test file
does not guard it. With the two exchanged (mutation M2 of `check4`) all 23 tests pass.
The reason is that in FeO and in the pair cell every operation turns the two orbital
atoms by the same $W$ (the largest difference over the operations is 0.000 on both), and
every atom map is an involution, so the map and its inverse are the same too. On the cell
"four" the turns of two sites differ by up to 2.0 and 14 operations are not involutions.
There the code as it is keeps every row to 2.6e-15 under the group, and the mutation
breaks it by 0.41 (`check6`).

Correction. Add the cell "four" to the test of the cluster model, or add the invariance
check of `check2_star_sum_without_transform_tau.py` as a test on it. That check also
replaces the monkeypatch of `_pullback_matrix`, and it does not depend on the quadrupole
model.

## 3. Unrelated Ising labels allow more than the single-ion term (missing guard)

`defuqumat/workflows/mapping.py:559-583` (`_ising_single_ion`), the note at `:574-578`,
and the module text at `:46-53`.

When no operation relates the two labels, every term odd in $\sigma$ is allowed. The
single-ion $h\,\sigma$ is one. The term $(\mathbf e_i\cdot\mathbf e_j)(\sigma_i +
\sigma_j)$ is another of the same origin, meaning that the exchange of a $(++)$ bond
differs from that of a $(--)$ bond. The code adds $h$ only, and its note says that the fit
"needs the state with both labels reversed". With that state the six states F/AF times
$(++, +-, --)$ give three spin splittings, $8(J + D + 2J')$, $8(J - D)$ and
$8(J + D - 2J')$, for the two unknowns $J$ and $D$ of the model.

Computed on diamond with $J' = 0.0006$ in the hand energies (`check3`, part D): the model
with the automatic $h$ fits the six states with residuals of $\pm4.8$ mRy and names
nothing. With `BondTerm(bond, 1, (1, 0))` and `(0, 1)` added the fit is exact, one of the
two seeds is named dependent, and the coefficient is $2J' = 0.0012$. The six states then
fix six parameters and leave no degree of freedom.

Correction. In `_ising_single_ion`, either add the seeds $(\mathbf e_i\cdot\mathbf
e_j)^p\,\sigma_i$ for every bond term that has a $\sigma_i\sigma_j$ partner, or say in the
note that $J(++) \ne J(--)$ is allowed and name the term the user must list. The sentence
of the plan and of the docstring ("with $(--)$ added the fit is exact") is true only for
energies built without $J'$.

## 4. Three properties of the fit that no test would see break (test that cannot fail)

`tests/unit/test_mapping.py:414`, `:835`, `:836`, against
`defuqumat/workflows/mapping.py:1046-1047`, `:1075-1078`, `:1090`.

- The values of the errors. The tests assert `errors > 0` and `isfinite`. With the
  residual variance divided by the number of rows (M5) and with the stated-sigma errors
  left without the square root (M6) the file stays green. The formula is right (the Monte
  Carlo above), so this is a missing assertion: compare `fit.errors` with
  $\sigma\sqrt{\mathrm{diag}(A^TA)^{-1}}$ at a stated sigma, and with the scatter over
  draws.
- The slope rows in the leave-one-out. The test at `:836` has exact energies, so every
  refit predicts exactly, with or without the slope rows of the left-out state (M12
  stays green). Add noise to one slope and compare with a refit by hand.
- `slope_sigma`. No test passes it, and the fit with the slope rows weighted by
  `energy_sigma` in its place stays green (M13).

## 5. A stated set of operations that is not a group is accepted (missing guard)

`defuqumat/workflows/mapping.py:418-453` (`_group`).

`symmetries=` is the way to split a star by an orbital order. The identity and one
threefold rotation of FeO, without its inverse, are accepted with and without a basis, and
the star of the in-plane bond then has 2 bonds where the group $C_3$ gives 3 (`check3`,
part F). The sum over such a set is not invariant under anything. Stage 1 has the check
already: `_require_closed` of `hubbard/orbitals.py`. Call it on the keys in `_group`.

## 6. `ising=True` uses the full crystal group with scalar labels (missing guard)

`defuqumat/workflows/mapping.py:519-520`, and the docstring at `:344-347`.

With `ising=True` every pull-back is $+1$, so the stars are those of the full crystal
group, and the model says that each labelled state is carried onto the state of the same
label by every operation. For two members of a doublet at a site with a threefold axis
this is not true: the axis carries a label onto a third state. The fit then gives one $K$
to bonds that the orbital order makes different. This is the published four-state form,
so it is a legitimate choice, but nothing says it. The note warns about $h$ only.

Correction. When `ising=True` and `symmetries` is not given, add a note that the labels
are taken as invariant under every operation of the crystal, and that a bond-dependent
model needs `symmetries=` (the group that keeps the orbital pattern) or the angles with a
basis.

## 7. The claim on $\tau_i\times\tau_j$ is for a bond from an atom to its own image (nit)

`tests/unit/test_mapping.py:699-700`.

For a bond $(i, i, \mathbf R)$ the claim is right. On a flat spiral the two ends carry the
same label and every operation pulls both back with the same matrix, so
$\sin(\theta_j - \theta_i) = 0$ bond by bond, and on a period of two along the bond the
two bonds cancel. On the pair cell the difference of the two columns is exactly zero on 12
of 12 spirals and below 9e-17 on 24 supercells of period two (`check1`).

Between two sublattices it is not true. Under the subgroup $S_6$ of FeO the nearest
Fe1-Fe2 bond keeps all four bilinear seeds, and on eight flat spirals with two labels the
antisymmetric column is $-6\sin(\theta_j - \theta_i)$, between $-6.0$ and $+6.0$ (`check3`,
part G). So a spiral does fix this term when the two ends are different atoms. Under the
full groups of FeO and of the pair cell the term is forbidden on those bonds, which is why
the tests do not meet it.

The guard exists and is the rank guard, with the weakness of finding 1: on spirals the two
columns of the pair cell are each 5e-16, and the refusal comes from their exact equality.

## 8. `slope_sigma` given alone weighs the energies with 1 Ry (nit)

`defuqumat/workflows/mapping.py:1046-1047`.

`sigma_e` is 1.0 when `energy_sigma` is not given, whatever `slope_sigma` is. With
`slope_sigma = 1e-4` alone the fit is the fit of `energy_sigma = 1, slope_sigma = 1e-4` to
every digit (`check3`, part B), meaning that the energies weigh $10^{-8}$ of the slopes.
The docstring describes the default of `slope_sigma` and not this case. Refuse
`slope_sigma` without `energy_sigma`, or say what it does.

## 9. The four-state test is refused by the count of rows (nit)

`tests/unit/test_mapping.py:471-474`, `defuqumat/workflows/mapping.py:1066-1069`.

The four states give four rows for five parameters, so `MappingRankError` is certain, and
the text "both labels reversed" comes from a hint that is appended whenever the model has
a single-ion note, whatever the relation is. What can fail is the content of the relation.
It is right: "+1 [offset] +1 [site 0: s] -0.25 [s_i s_j] = 0", with $J$ and $D$ absent
(`check3`, part C). The test asserts `"s_i s_j" in message`, which the name of the $D$
column also contains. Assert the relation itself, and that `(e_i.e_j)` is not in it. The
hint should be added only when the single-ion column is in a relation.

## 10. The orbital coefficients of the angle mode are tested through the span (nit)

`tests/unit/test_mapping.py:760-781`.

The cluster test shows that the quadrupole energies lie in the span of the invariants and
that $J$ and $B$ come out. The fitted orbital coefficients are compared with nothing, so a
factor in an orbital column would pass. The weights are shared with the spin columns, and
the mutations of the weight fail on those, so the risk is small. A cheap check exists: a single seed written through $\psi$ (for $\cos\theta$, $A = B\,\mathrm{diag}(1, -1)
\,B^T$) and averaged with $D$ alone must be the column of that seed divided by the size
of the star.

## The claims of `RECORD.md`

`RECORD.md` was read after the findings above were written. Its numbers hold where they
were rerun, and its account of the module agrees with the code. Four of its statements
need a change.

Confirmed by a rerun or by an independent check:

- 23 tests pass (25 s here).
- The table of invariants against the character count, and the two counts under the
  stated subgroup of FeO, which no test pins: 3 on the star of two and 2 on the star of one
  (`check7`; the test asserts "more than 2" for the first and nothing for the second).
- The relation of the biquadratic guard, $-1\,[\text{offset}] - 0.6667\,[(\mathbf e\cdot
  \mathbf e)^2] + 0.3333\,[J(2\mathbf R)] = 0$, by hand from $\cos^2 x = (1 + \cos 2x)/2$ on
  three bonds.
- The Ising count and its link to the "$2K + 2h$" of the plan, and the relation of the four
  states.
- `suggest_states` on diamond: 5 distinct rows, the unreachable relation, 4 states, a
  condition of 1.049.
- $J + D\,c_{0i}c_{0j}$ (asserted by the test to 1e-11, and derived by hand), the errors
  (the Monte Carlo) and the leave-one-out (the mutation M11 fails).
- `calculator.py` has no method for `heisenberg_exchange` or `sublattice_exchange`.

Read and not run: that the slope of `SpiralGradient` is taken at fixed turning-frame
phases. The record says the same of itself, and my reading of `forces/spiral.py` agrees
with it (see the list of what was found right). No SCF was run in this review.

Not rerun: the residuals 1.4e-5 and 2.9e-5 with $W$ in place of $W^T$. They are 0.4 per
cent of the spread of the energies, so the cluster test sees the direction of the
pull-back weakly. The invariance check sees it at 0.58 on rows of order one.

What needs a change:

- "An antisymmetric orbital bond term needs a period of at least three along the bond",
  and "it sums to zero on every flat spiral". This holds for a bond from an atom to its own
  image, the case the record met. Between two sublattices a flat spiral with two labels
  fixes the term (finding 7).
- The trap check says "the rest is clean". The residue trap applies to the rank guard
  (finding 1), and the index-order item rests on a test that does not see `pa` and `pb`
  exchanged (finding 2). The derivation in the record is right, and the code follows it.
- "The slopes and the energies are weighted by `slope_sigma` and `energy_sigma`, which
  default to 1 in their own units". In the code `slope_sigma` defaults to `energy_sigma`,
  and to 1 only when neither is given. The case of `slope_sigma` alone is finding 8.
- "With the two (--) states added, the fit returns $E_0, h, J, K, D$ to 1e-13". True for
  energies built from these five numbers. With unrelated labels the exchange of a $(++)$
  bond and of a $(--)$ bond differ, and the model does not carry that term (finding 3).

Two smaller remarks on the record:

- The Ising suggestion with one existing state picks five states where four complete the
  rank (the gains are 19.2, 18.9, 18.8, 18.6 and 1.4, `check7`). The default `count` is the
  number of reachable parameters and does not subtract the rank of `existing`.
- The record lists as not checked a cell with a hexagonal or cubic site. The cell "four"
  (four sites with their own frames, 3-cycles of the sites) is not on that list and is the
  one that matters for finding 2. The code passes it (`check6`).
