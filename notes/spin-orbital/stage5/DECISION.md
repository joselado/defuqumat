# Stage 5: the decision on the vertex, the basis and the bounds (2026-11-30)

This note answers the three questions left open by `RECORD.md` ("What is open"). It was
written from the record, the design, the code and the JSON of the runs, with three small
checks of its own in `decision_checks/`. No Wannier model is saved in `runs/`, so the run
that decides the question is described in "The steps", and was not made.

The short form. The sum is right and the diagnosis is right in kind, but the probe did not
test it: it gave half of each Fe-O element to the O, which does not turn. The vertex of the
first pass becomes the **bond vertex**: an atom turns its onsite block, every element of
$H^\uparrow - H^\downarrow$ between it and a ligand, and half of every element between it
and another site. The basis stays the recipe (Fe s and d, O p, projection only). A d-only or
s + d basis cannot hold the occupied states of FeO. `num_iter > 0` is refused by name until
one run lifts it. The overlap distance and the off-site norm stay reported and unbounded.

## Is there an error in the sum

No. Four numbers of the record exclude it, and none of them needs a tolerance.

- **The module returns the curvature of its own model.** On the supercell of the real
  hoppings the second-shell bond reads -17.98061 meV against the module's -17.98060, and the
  one-block curvature -69.530 against -69.530 meV. The signs $s_a$ of that test are read from
  the supercell. So the formula, the prefactor and $s_a s_b$ are those of the stated turn.
- **No self-term enters $J'_{12}(0)$.** It is a sum over pairs on two different
  sublattices. $M_a$ and $X_{aa}(\mathbf R = 0)$ enter the one-block curvature only.
- **The two routes do not differ by a factor.** $X_{12}$ is 114.0 against 77.1 meV at
  $\mathbf q = 0$, a ratio of 1.48. At $(0, 0, 1/4)$ it is $19.12\sqrt2$ against
  $6.92\sqrt2$, a ratio of 2.76. A prefactor, a sign or a pair convention gives one ratio at
  every $\mathbf q$.
- **The chi0 route gives the same quantity.** Its normalization is fixed by the site energy
  (-956.69 against -957.06 mRy, 0.04 per cent) and its phase by the conjugation test at
  $(0,0,1/4)$. $X_{11}(0)$ is 12700 against 13085 meV, so the two share the scale to 3 per
  cent. $J'_{12}(0) = s_1 s_2 X_{12}(0) = -X_{12}(0)$ on both, pairs once, and
  $E_{\rm FM} - E_{\rm AF} = -J'_{12}(0)$ per Fe for unit vectors.

What differs between the routes is what an atom turns. On the chi0 route Fe $a$ turns
$w_a(\mathbf r) B_{xc}(\mathbf r)$ and the whole Hubbard channel of its own projectors. In
the Wannier functions that operator has three kinds of elements: Fe-Fe onsite, Fe-O (first
order in the tail of an O function on the Fe), and O-O (second order). The first pass turns
the first kind only.

## What the sum rule says, and what it does not

The closure is an identity for any set of vertices: $\sum_\beta X(V_a, V_\beta) = -M_a$ when
the $V_\beta$ add up to $H^\uparrow - H^\downarrow$. It gives

$$
-M_a - X_{aa}(\mathbf R = 0) \;=\; \sum_j J_{ij}\,s_i s_j \;+\; X(V_a, \text{what no site turns}).
$$

- In the first pass the last term is -177.2 meV against $\sum_j J s s$ = +107.6 meV. So the
  one-block curvature (-69.5 meV) and the bonds describe two different things, as the record
  says. This shows that the partition is incomplete. It does not say which $X_{12}$ is right,
  because it constrains a row and any complete partition closes it.
- The chi0 route misses its own row by 239 meV (12777.6 against 13016.4), three times
  $X_{12}$. So the sum rule cannot pick the winner between the routes either.
- What favours the chi0 number is its plateau. A radius 10 per cent larger moves $X_{12}(0)$
  by 1.2 per cent, and 30 to 60 bands move it by 2.7 per cent. The Wannier number moves from
  114.0 to 132.5 to 140.3 meV with the basis. The 68.6 meV of the two SCF energies is a
  finite flip between two different states (gaps of 1.77 and 0.80 eV), so it supports the
  target and is not the target. The target is 77 $\pm$ 14 meV.

## The probe did not test the diagnosis

The probe of `run_vertex.py` gives atom $a$ the share $(P_a S + S P_a)/2$. Half of each Fe-O
element goes to the O, which stays along $z$. Its remainder is still -74 meV (one block
+15.5 against the bonds 89.5). The splitting of an Fe-O element comes from the field of the
Fe: the O block of $H^\uparrow - H^\downarrow$ is zero in this cell ($2.2\times10^{-8}$ Ry),
and the Hubbard part of the splitting sits on the projectors of one Fe. So the whole
element belongs to the Fe.

### A model where the answer is known

`decision_checks/toy_vertex.py` is a ring Fe-O-Fe-O with one d and one p orbital,
antiferromagnetic, with the splitting on the d orbitals only in an orthonormal "atomic"
basis. The onsite vertex is exact there. The "Wannier" basis is a spin-independent rotation
that mixes each d with its two neighbouring p by an angle $\varepsilon$. In it the
splitting has d-p elements of size $\varepsilon\Delta$. Four vertices are compared in the
rotated basis (`toy_vertex.log`, six parameter sets, $\Delta$ = 8, $t$ = 1.2,
$\varepsilon_p$ = -3 for the first):

| vertex | $J'_{12}(0)$, $\varepsilon = -0.04$ | one block | not turned | $J'_{12}(0)$, $\varepsilon = +0.04$ | not turned |
|---|---|---|---|---|---|
| exact | -17.390 | +17.461 | 0 | -17.390 | 0 |
| onsite (the first pass) | -22.113 | -65.615 | -87.821 | -11.029 | +105.406 |
| half (the probe) | -20.098 | -20.112 | -40.293 | -14.558 | +56.914 |
| bond | -17.927 | +18.181 | +0.180 | -18.477 | +0.493 |

- **A negative part not turned goes with an overestimate**, in all six parameter sets: 10 to
  29 per cent too large for $\varepsilon = -0.04$, and 19 to 37 per cent too small for the
  other sign. FeO has the negative sign (-177 meV), an unstable single block (-69.5 meV)
  and a number too large. The opposite pairing would have put the diagnosis in doubt.
- **The probe goes half of the way**, as on FeO (114.0 to 93.7 meV).
- **The bond vertex is within 1.4 to 3.3 per cent of the exact value** for the FeO-like
  sign at $|\varepsilon| = 0.04$, and within 7.8 per cent for both signs. Its error is second
  order in the tail: at $\varepsilon = -0.08$ it is 7.6 per cent, and at $+0.08$ it is 32 per
  cent. The error is 2 to 4 times the part not turned, and always on the side of a $|J|$ too
  large.
- The off-site norm of FeO (0.062) corresponds to a tail of about 0.04 in this model
  ($n_{\rm off} \approx 2\varepsilon$ on the ring, and roughly $1.5\,\varepsilon$ for an $e_g$ pair
  with six ligands, by counting the elements). So FeO is in the range where the bond vertex holds in the toy.
- Limits of the toy: one orbital per atom, a chain, and a splitting that is purely onsite in
  some orthonormal basis. The $B_{xc}$ part of FeO is not of that form. It tests the
  mechanism and the order of the error, and it is not a number of FeO.

### The shells that the chi0 numbers imply

`decision_checks/shells.py` solves the two $X_{12}$ of each route at 4x4x4 for the first two
shells of the other sublattice ($6 J_1 + 6 J_2$ at $\mathbf q = 0$,
$4.243\,J_1 + 1.414\,J_2$ at $(0,0,1/4)$), and the three values of
$X_{11}(\mathbf q) - X_{11}(0)$ for the first, third and fourth shell of the same
sublattice. The same fit is applied to both routes, since a fit folds the further shells in.
On the Wannier side, where the bonds are known, it is a control.

| | $J_1$, other sublattice | $J_2$ | $J_1$, same sublattice |
|---|---|---|---|
| chi0 route, fit | +2.97 (1.2 to 4.8 with 18 per cent on each) | -15.82 | +3.8 |
| Wannier first pass, the same fit | -0.06 | -18.95 | +0.30 |
| Wannier first pass, the bonds | -0.55 | -17.98 | +0.31 |
| forecast of the bond vertex, bonds | about +3 | about -15.3 | not forecast |

- The control says that the fit is good to about 0.5 meV on $J_1$ and 1 meV on $J_2$. Fit
  against fit, the chi0 route has a first shell 3 meV more ferromagnetic on both
  sublattices, and a second shell 20 per cent smaller. A wrong prefactor would scale the
  first shell and could not change its sign.
- The forecast is $2\times$ (the probe) minus the first pass, from `vertex_b_af_k4.json`:
  $J'_{12}(0) \approx -73.5$ meV and $J_2 \approx -15.3$ meV, with what is left of
  $J'_{12}(0)$ in the first shell. In the toy this extrapolation is within 2 per cent of the
  bond vertex at $|\varepsilon| = 0.04$. On FeO it counts the Fe-Fe elements twice (they
  carry -17.6 of the -177 meV), so read it as 70 to 78 meV.
- **It is a forecast and not a measurement**, and it has a known weak point. If the toy's
  ratio held on FeO, the remainder of 5.7 meV would put the bond vertex 11 to 23 meV above
  the true $|J'_{12}(0)|$, the size of the chi0 tolerance. The ratio is the toy's and is not
  carried to FeO. So the agreement of the forecast with chi0 is evidence at the level of 20
  per cent and no better.
- Only $J'_{12}(0)$ of the probe is free of the placement of $S(\mathbf k + \mathbf q)$ in
  the vertex. Its $J_2$ is read through every $\mathbf q$ with that placement.
  `decision_checks/toy_placement.py` pins it: on the ring in Bloch form, with the
  conventions of the module's docstring, the placement of the probe gives the real-space
  bonds to $10^{-13}$, and the other placement misses them by more than their size
  (`toy_placement.log`).

### What the published implementations do

- arXiv:2009.01910 turns the onsite block only (its Sec. 2.2, $P_i = H_{ii}(\mathbf R = 0)$)
  and says nothing about the elements between atoms. For an oxide it asks for the metal d
  and the O 2p functions (Sec. 4.2.1), and prefers projected functions to maximally
  localized ones because each function must sit on its atom.
- Its own comparisons with total energies read on the same side as ours: the first
  neighbour of its Table 3 is -8.16 and -7.70 meV against -6.98 (the reference there has a
  $U$ of 2.7 eV against 3 eV), and of its Table 4 -26.79 against -18.30 meV, a ratio of 1.46
  (that one in an atomic-orbital basis, at the same $U$). Ours is 1.48 against chi0.
- arXiv:1710.07533 also uses the onsite block (its Eq. A.4) and compares no other
  projection. It reports that the basis moves $J_2$ of the monoxides by about 3 meV, and for
  one monoxide a force theorem value of 5.6 meV against 11.6 meV from total energies
  (its Sec. IV). So the onsite vertex is off in either direction, as the two signs of the
  toy are.
- Neither paper states a sum rule or measures the part that is not turned.

So the diagnosis is right in kind: the gap is the vertex. Its size is established for half
of the gap (the probe) and forecast for the rest.

## The vertex of the first pass

Candidate (b), by bonds. With $S = H^\uparrow - H^\downarrow$ in the home gauge, $P_a$ the
projector on the functions of site $a$, $P_M$ the sum of $P_b$ over all sites and
$P_L = 1 - P_M$ the ligands:

$$
V_a(\mathbf k, \mathbf k + \mathbf q) = P_a\,S(\mathbf k + \mathbf q)\,W + W\,S(\mathbf k)\,P_a,
\qquad W = P_L + \tfrac12 P_M,
$$

$$
T^a_{nm} = c^{\uparrow\dagger}_{n\mathbf k}\,V_a(\mathbf k, \mathbf k+\mathbf q)\,c^{\downarrow}_{m,\mathbf k+\mathbf q},
\qquad M_a = \frac{1}{2N_k}\sum_{\mathbf k}\mathrm{Tr}\big[V_a(\mathbf k,\mathbf k)\,(\rho^\uparrow - \rho^\downarrow)(\mathbf k)\big].
$$

- The onsite block is whole ($\tfrac12 + \tfrac12$). An element between site $a$ and a
  ligand is whole. An element between two sites, the images of $a$ included, is half to
  each. The elements with both indices on ligands turn with nobody. They are the remainder,
  reported in meV (5.7 meV per Fe on this cell by the pair table of the record, O-O +1.6 and
  +4.1).
- In real space the turned Hamiltonian is linear in the unit vectors: a shared element
  carries $(\mathbf e_a + \mathbf e_b)/2$. This is the Mulliken choice. Normalizing that
  vector instead changes the Fe-Fe pairs at the size of the Fe-Fe share, which is 10 per cent
  of the correction here.
- It is the probe with one change: `op = p[:, None] * split[kq] * w[None, :] + w[:, None] *
  split * p[None, :]`, with `w` = 1 on the ligand functions and 1/2 on the site functions.
- **The placement of $S(\mathbf k + \mathbf q)$ and $S(\mathbf k)$ is pinned on the toy
  only** (`toy_placement.py`). The supercell difference with the new turn on the real
  hoppings, at a bond with $\mathbf R \neq 0$, repeats it on the library's arrays (check 5).

Why this one, and why not the others.

- **(a) A d-only or s + d basis is not possible on FeO.** Each channel of the model has 12
  occupied bands in this cell (6 O p, 5 majority d, 1 minority d), and s + d on two Fe is 12
  functions. A model that holds the occupied states then has no empty state and gives
  $X = 0$. A model that keeps the d-like bands drops the O p bands, where the majority d
  weight sits with a $U$, so it cannot pass the occupied-state bound of $10^{-8}$ Ry (the
  count is from `nelec = 24` of the run; the size of the miss was not measured).
  arXiv:2009.01910 asks for d and p too, for the hybridization. Stage 4's Fe s question
  does not arise.
- **(c) The symmetric vertex of the probe** leaves half of each Fe-O element along $z$, and
  the toy says that it gives half of the correction. A ligand that responds (the O as a
  slave site, eliminated to second order) is the right form when the O block is not zero.
  It is zero here, so it would change nothing on this cell.
- **(d) The chi0 route as the method of record** is the fallback. It costs 280 s per
  $\mathbf q$ on one core against 66 s for the whole Wannier run, its tolerance is 18 per
  cent today, and it has no orbital resolution. It stays the check.
- **(b) needs no new machinery**, closes the sum rule on the sites up to a remainder that is
  measured, has an error of second order in the tail in the toy, and its forecast lands on
  the chi0 numbers: $J'_{12}(0)$ directly, and $J_2$ and the sign of $J_1$ through the
  placement that the toy pins.

`vertex="onsite"` stays available. It is the convention of both papers, so it is what a
comparison with their numbers needs.

## The numbers that decide

All on the a1g state, antiferromagnetic, 4x4x4, the recipe, with `vertex="bond"`.

It works if all of these hold:

1. $|J'_{12}(0)|$ is between 63 and 91 meV (chi0 $\pm$ 14). The forecast is 70 to 78.
2. $|X_{12}(0,0,1/4)|$ is between 6.3 and 13.3 meV (chi0 9.8 with twice its tolerance; the
   first pass has 27.0). In the two-shell fit: $J_1$ of the other sublattice is positive,
   +1 to +5 meV.
3. The one-block curvature is positive, and equals $\sum_j J_{ij} s_i s_j$ plus the
   remainder to $10^{-8}$ relative (an identity). The remainder is written in meV beside
   it. It has no pass mark: 5.7 meV was measured against the onsite vertex, and the toy's
   factor of 2 to 4 between it and the error is not carried to FeO.
4. The minimised basis (no group, `num_iter = 200`) gives $J'_{12}(0)$ and $J_2$ within 10
   per cent of the recipe's. The first pass has 23 per cent. This check needs no chi0.
5. The supercell difference with the new turn reproduces one second-shell bond and one
   first-shell bond to $10^{-4}$ meV, as the onsite vertex did.

The verdict for every outcome:

- **Checks 1, 2, 3 and 5 pass, check 4 within 10 per cent**: the bond vertex is the
  default, and `num_iter > 0` becomes a warning.
- **Check 4 between 10 and 15 per cent**: the bond vertex is the default on the recipe, the
  refusal of `num_iter > 0` stays, and the spread is recorded as the basis tolerance.
- **$|J'_{12}(0)|$ outside 63 to 91 meV on either side, or $J_1$ of the other sublattice
  negative**: the Wannier theorem is not a controlled number
  on this oxide. A value below 63 meV is the overshoot that the toy shows for a large tail
  (32 per cent at $\varepsilon = +0.08$). The chi0 route becomes the method of record, in
  the form of "What this does not settle", the Wannier route keeps the orbital resolution
  only, and it says so in a warning.
- **Only check 4 fails, above 15 per cent**: the refusal of `num_iter > 0` stays, the
  suspect is the first assumption (the up and the down functions
  are not the same functions, $d_S$ 0.005 against 0.016), and the cure is the site operator
  of the plane-wave code between the Wannier states.
- **Check 5 fails**: the vertex is not the one written here in the library's conventions.
  Nothing else is read until it passes.

## The minimised basis and the bounds

- **`num_iter > 0` is refused by name**, with a keyword that accepts it and is recorded on
  the result. The reason is the record's own: it moves $J_2$ by 23 per cent and no number in
  force sees it. arXiv:2009.01910 gives the same advice in words. The part not turned
  doubles in the minimised basis (-316 against -177 meV), so most of the 23 per cent may be
  the same defect as above. **Check 4 lifts the refusal to a warning** if it passes.
  `dis_num_iter > 0` was not measured, so it is not refused; it is recorded.
- **The overlap distance $d_S$ stays reported and unbounded.** It measures the right thing
  (it triples under the minimisation), and the rule of the design holds: 1.16 between the
  accepted and the refused values is no separation.
- **The off-site norm $n_{\rm off}$ stays reported and unbounded, and it is not the number
  to bound.** With the bond vertex most of it turns, and on nickel it is 0.43 for a part of
  16 per cent in energy. The number that carries the meaning is the remainder in meV against
  $\sum_j J_{ij} s_i s_j$: the elements that no site turns.
- **No bound on the remainder yet.** Today no accepted value exists. After the runs below
  there will be one accepted value (the antiferromagnet, about 5 per cent by the pair table)
  and one candidate for refusal (the ferromagnet, whose O blocks alone carry +64.9 meV
  against 170). If they are a factor 4 apart the design's rule gives the bound; until then
  it is reported with no bound and no warning.
- `eta_2` and the occupied states stay as they are.

## The steps

Everything on FeO and nickel runs on D22, one thread, through `slot.sh`. None of it is a
slow test.

1. **The harness first**, in one pass (`runs/run_vertex.py` and `runs/run_checks.py`,
   minutes per basis). The supercell difference with the new turn (check 5): turn the
   onsite block of one Fe, its Fe-O elements whole and its Fe-Fe elements half, and compare
   the mixed second difference of two such turns with the bond, for a bond with
   $\mathbf R \neq 0$ on each sublattice. Read it first.
2. **Then the numbers**, for the recipe and for the minimised basis: $J'_{12}(0)$,
   $J'_{11}(0)$, $X_{12}$ and $X_{11}$ at the four $\mathbf q$ of the chi0 run, the bonds of
   the first two shells on both sublattices, $M_a$, the one-block curvature and the
   remainder. Read checks 1 to 4 from them before touching the library.
3. **If checks 1 to 5 pass**: `vertex="bond" | "onsite"` in `exchange_sum`,
   `exchange_from_wannier`, `run_exchange` and `get_exchange`, default `"bond"`, on the
   result. The closure becomes two parts (the sites, the remainder). The unit tests of
   step 1 of the record run for both vertices: the supercell difference on the random model,
   the spiral at a general $\mathbf q$ (it sees the placement of $S(\mathbf k+\mathbf q)$),
   and the closure to $10^{-10}$.
4. **The orbital tables.** With the bond vertex each element of $V_a$ has one or two
   indices on atom $a$. A term is labelled by its index on $a$; for the onsite block the
   three contractions stay as they are. Each table must still sum to $X_{ab}(\mathbf R)$ to
   $10^{-12}$.
5. **The refusal of `num_iter > 0`**, or the warning if check 4 passed, with a test that it
   fires.
6. **The other states with the new vertex**: the ordered state, the ferromagnet (its
   remainder gives the candidate for the bound) and nickel at 8x8x8 with the sum on 16x16x16.
   On nickel there is no ligand, so every element between atoms is shared, and the part of
   +21.7 meV closes. Which way $J'(0)$ = 138.4 meV moves is not forecast: the toy has no
   case with elements between sites only.
7. **The record**: the table of the mapping with the new row, the shells of chi0 beside
   the bonds, and the outcome of each check, pass or fail.
8. **If a check fails**, stop after step 2, write the numbers down, and follow the
   verdict of "The numbers that decide".

## What this does not settle

- **The chi0 tolerance of 18 per cent is the response sphere.** A contraction that never
  builds $X_0(\mathbf G, \mathbf G')$ avoids it:
  $T^a_{nm} = \langle\psi^\uparrow_{n\mathbf k}|\,\hat V_a(\mathbf q)\,|\psi^\downarrow_{m,\mathbf k+\mathbf q}\rangle$,
  with $\hat V_a(\mathbf q)$ the Bloch sum of $w_a B_{xc}$ plus the Hubbard term of atom $a$,
  taken on the dense grid, then the same pair sum as the Wannier route. Its only cut is the number
  of bands, which is converged to 2.7 per cent at 40. That would make the reference good to
  a few per cent, and its matrix elements between the Wannier states are the exact site
  vertex. It is the form to build if the bond vertex fails, or if 5 per cent is needed.
- **The second-order terms of the bond vertex.** The onsite O elements that each Fe
  induces cancel in the antiferromagnet and cannot be read from $H^\uparrow - H^\downarrow$.
  The toy puts the error at 2 to 4 times the remainder, which on FeO would be 11 to 23 meV.
  Checks 1, 2 and 4 are what measure it on FeO. Giving each O-O element to the Fe bonded to
  both is the next refinement, and is not designed here.
- **A ligand with its own splitting** (the ferromagnet, 0.0415 Ry on O). The bond vertex
  leaves the O block along $z$. The slave-site elimination is the form for it and is not
  designed here.
- **The Fe-Fe share** is linear in the two unit vectors by choice. The other choice was not
  measured.
- **The sign of the tail** in the toy was scanned and not derived. The pairing of the sign
  of the part not turned with the direction of the error is what was tested.
