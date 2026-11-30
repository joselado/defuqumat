# Conventions of the orbital basis and of the pseudospin (Stage 1)

This note fixes the signs and the index order of `OrbitalBasis`, of the pseudospin
$\boldsymbol\tau$, of the seed and of the action of a symmetry operation, before the code is
written. Each point was read in the source and then computed. The last section, "The
specification", is what the author follows. Where it disagrees with
`plans/spin-orbital-model.md`, this note wins, and the differences are listed in "What
changes in the plan".

| point | verdict |
|---|---|
| (i) the packed `ns` is $\rho^T$, so $\tau^y = +2\,\mathrm{Im}\,n_{ab}$ | confirmed for a spinor run. In a collinear run `ns` is real, so $\tau^y = 0$ exactly |
| (ii) $n' = D_g\,n\,D_g^T$ carries atom $i$ onto $g(i)$, and $O_g = B_{g(i)}^T D_g B_i$ | confirmed. The sign of $\tau^y$ under $g$ is $\det O_g\,(-1)^{t_{rev}}$: an operation with both keeps $\tau^y$ |
| (iii) the sign rule of the plan for the second vector | refuted. It is well defined, but the sense of the pair is an accident, and it flips with a mixing of $10^{-5}$. Replaced by a rule that uses a named rotation |
| (iv) $(|xz\rangle + i|yz\rangle)/\sqrt2$ has $L_z = +1$ and $\tau^y = +1$ | confirmed. The tensor moment has the opposite sign: $w(1\,0\,1)_{t=0} = -\langle L_z\rangle/\sqrt{20}$ |
| (v) a collinear matrix carries $k = 2, 4$ with $p = 1$ | confirmed. The other remarks on Stage 1 (1.0, 1a to 1e) are in that section |

## How the checks were run

No SCF was run. The scripts are in `conventions_checks/`, with their logs beside them.
They build cells with `build_system(parse_pw_input(text))` and take the group, the $D$
matrices and the atom map from the package, so no pseudopotential is read.

- `check1_packing_L_moments.py`: the packing of `ns`, $L$ in the real harmonics, the tensor
  moments, the seed.
- `check2_symmetry_doublets.py`: the $D$ matrices, their pairing with the atom map, the two
  rules for the doublets, $O_g$ and the law of $\boldsymbol\tau$, on FeO of the guide and on
  three toy cells.
- `check3_other_site_groups.py`: a tetragonal site and a site with no mirror.
- `check4_multiplets_without_a_table.py`: the multiplets from the characters, with no
  character table.
- `check5_spinor_u_keeps_symmetry.py`: whether a spinor run with a $U$ keeps its group.
- `orbital_rules.py`: the two rules as plain numpy, used by the checks. It is a numerical
  reference for the author, not package code.

Each is run from the worktree root as
`PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage1/conventions_checks/<script>`,
and prints `defuqumat.__file__` first.

The toy cells are these. "Kagome" is the cell of `tests/unit/test_hubbard_spinor.py`, three
like atoms on a threefold orbit. "Pair" is the rhombohedral cell of FeO with two like atoms
at $\pm(0.21, 0.21, 0.21)$ in crystal coordinates, so the two sites are related by
inversion and each has the site group $C_{3v}$. "Four" is a simple cubic cell with four like
atoms at $(x,x,x)$, $(x,-x,-x)$, $(-x,x,-x)$, $(-x,-x,x)$, $x = 0.21$, so each site has
$C_{3v}$ about its own $\langle111\rangle$ axis and the threefold axis along $[111]$
permutes three of them.

## (i) The packed occupation matrix

**The real harmonics first, since every vector below is written in them.**
`defuqumat/pseudo/harmonics.py` `real_spherical_harmonics` follows `ylmr2`. A quadrature
against the Cartesian functions gives, for $l = 2$ and the code order $m = 0..4$,

$$
(Y_0, Y_1, Y_2, Y_3, Y_4) = (d_{z^2},\; -d_{xz},\; -d_{yz},\; d_{x^2-y^2},\; d_{xy}),
$$

so the two members of the $m = 1$ pair carry a minus sign. The docstring of
`seed_occupations` gives the order "z2, xz, yz, x2-y2, xy" without the signs. A diagonal
seed does not see them. A seed along a vector does: the $a_{1g}$ orbital along $[111]$,
$(d_{xy} + d_{yz} + d_{zx})/\sqrt3$, is $(0, -1, -1, 0, 1)/\sqrt3$ in the code order.

**Which index is the bra.** `defuqumat/hubbard/occupations.py` `occupation_matrix` builds

```python
jnp.einsum("kb,kbna,kbnc->nac", weights[spin], jnp.conj(block), block).real      # collinear
jnp.einsum("kb,kbnsa,kbntc->stnac", weights[0], jnp.conj(block), block)          # spinor
```

with `block[..., a]` $= \langle\phi_a|\psi\rangle$. The conjugated projection is on the first
index, so

$$
\texttt{ns[s, slot, a, c]} = \sum f\,\langle\psi|\phi_a\rangle\langle\phi_c|\psi\rangle
= \langle\phi_c|\rho|\phi_a\rangle = \rho_{ca},
$$

meaning that the code stores the transpose of $\rho$. This is `new_ns_nc` of `pw.x`
(`PW/src/new_ns.f90`, `CONJG(proj(m1, is1)) * proj(m2, is2)`). The module docstring of
`occupations.py` writes $\langle\phi_{m_1}|\psi\rangle\langle\psi|\phi_{m_2}\rangle$ in its
first formula, which is $\rho$ itself and is not what the code does; the docstrings of
`NsSymmetry` and of `spinor_ns_components` are the right ones.

Computed on explicit states passed through `occupation_matrix` (`check1`):

| check | result |
|---|---|
| spinor, 3 random states: `ns[2 s1 + s2, a, c]` against $\rho[(s_2, c), (s_1, a)]$ | 1.8e-15 |
| the same against $\rho[(s_1, a), (s_2, c)]$ | 10.1 |
| collinear, state $(d_{xz} + i\,d_{yz})/\sqrt2$: dtype of `ns`, and $\max|\mathrm{Im}|$ | `float64`, 0 |
| spinor, the same state in spin up: $-2\,\mathrm{Im}\,\rho_{ab}$ and $+2\,\mathrm{Im}\,n_{ab}$ | $+1.0$ and $+1.0$ |

**A collinear run.** The collinear branch ends in `.real`, as `new_ns` does (`DBLE(...)`).
So `ns[s, slot]` is $\mathrm{Re}\,\rho_s$, real and symmetric, and

$$
\tau^z = n_{aa} - n_{bb}, \qquad \tau^x = 2\,n_{ab}, \qquad \tau^y = 0 \text{ exactly}.
$$

The claim of the plan, $\tau^y = +2\,\mathrm{Im}\,n_{ab}$, is right as a formula and is empty
in a collinear run: there is nothing to read.

**A spinor run.** `ns[2 s1 + s2, slot, a, c]` $= \rho[(s_2, c), (s_1, a)]$, the transpose in
the spin and the orbital index together. `spinor_ns_components` undoes the spin part only:
it returns `total` $= (\mathrm{Tr}_s\,\rho)^T$ and `m[alpha]` $= (\mathrm{Tr}_s\,\sigma_\alpha\rho)^T$,
which are still transposed in the orbital index. The orbital matrix of the spin channel
along a unit vector $\mathbf e$ is

$$
n^{\pm}_{\mathbf e} = \tfrac12\,(\texttt{total} \pm \mathbf e\cdot\texttt{m})
= \big(\mathrm{Tr}_s\,P_{\pm\mathbf e}\,\rho\big)^T ,
$$

computed for a tilted $\mathbf e$ on random states: 1.8e-15 against the transposed form, 8.9
against the untransposed one. So in a spinor run $\tau^y = +2\,\mathrm{Im}\,n_{ab}$ holds
for `total` and for each $n^{\pm}_{\mathbf e}$. The plan's claim is confirmed there.

## (ii) The D matrices and the law of tau

**What $D_g$ is.** `defuqumat/paw/symmetry.py` `harmonic_rotations` defines
$Y_m(R\,\mathbf r) = \sum_{m'} D[m, m']\,Y_{m'}(\mathbf r)$, with $R$ from
`cartesian_rotations`, the Cartesian matrix on column vectors. This makes $D_g$ the matrix
of the operation acting on functions, $(P_g f)(\mathbf r) = f(R^{-1}\mathbf r)$:
$P_g|m\rangle = \sum_{m'}|m'\rangle D[m', m]$, and a state with coefficients $c$ goes to
$D\,c$. `atom_mapping` gives `mapping[s, i]`, the atom at $R\,\mathbf r_i + \mathbf f$, the
image of atom $i$ under the same operation.

Computed (`check2`):

| check | result |
|---|---|
| FeO, a threefold rotation: coefficients of the lobe $3(\mathbf u\cdot\hat{\mathbf r})^2 - 1$, $D\,c(\mathbf u)$ against $c(R\,\mathbf u)$ | 4.9e-15 |
| the same against $c(R^T\mathbf u)$, and $D^T c(\mathbf u)$ against $c(R\,\mathbf u)$ | 3.57 and 3.57 |
| kagome (8 of 24 permutations are 3-cycles), a tensor built from the neighbours: $M_{g(i)}$ against $D_g M_i D_g^T$ | 9.3e-12 |
| the same with the inverse atom map, and with $D^T$ | 0.316 and 0.316 |
| kagome, `NsSymmetry.apply` against $\frac1N\sum_s D_s\,n_i\,D_s^T$ put at `mapping[s, i]` | 3.6e-15 |
| the same put at the inverse image | 1.48 |

So $n'_{g(i)} = D_g\,n_i\,D_g^T$ with $g(i)$ = `mapping[s, i]`, as the docstring of
`NsSymmetry` says. Since $D$ is real, $\rho$ and $\rho^T$ follow the same law in the orbital
index.

**The object $O_g$.** A state of the doublet at site $i$ is $B_i\,c$, with $B_i$ the
$(2l+1)\times2$ real matrix of the two vectors. Its image is $D_g B_i c$ at $g(i)$, so its
coefficients there are $O_g c$ with

$$
O_g = B_{g(i)}^T\,D_g\,B_i ,
$$

as the plan has it. On the cell "four", over all 24 operations and 4 sites, $O_g$ is
orthogonal to 9e-14 and $B_i^T D_g^T B_{g(i)}$ is its transpose (3e-16), the map back. The
other candidate, $B_{g(i)}^T D_g^T B_i$, is off orthogonal by 0.22, so it is not a map of
the doublet at all.

**The law.** With $N = B^T n B$ the $2\times2$ block in the code's layout, $N'_{g(i)} =
O_g N_i O_g^T$. Write $\alpha = \mathrm{atan2}(O_{10}, O_{00})$ and $d = \det O_g = \pm1$.
Then

$$
\tau'^z = \cos2\alpha\,\tau^z - d\,\sin2\alpha\,\tau^x, \qquad
\tau'^x = \sin2\alpha\,\tau^z + d\,\cos2\alpha\,\tau^x, \qquad
\tau'^y = d\,(-1)^{t}\,\tau^y ,
$$

where $t = 1$ for an operation that is a symmetry only with time reversal, meaning that the
angle $\theta = \mathrm{atan2}(\tau^x, \tau^z)$ goes to $\theta + 2\alpha$ for $d = +1$ and
to $2\alpha - \theta$ for $d = -1$. The turn is read from the first column of $O_g$ and
never from the angle of $g$: for the pair $(d_{x^2-y^2}, d_{xy})$ a rotation by $\varphi$
about $z$ gives $\alpha = 2\varphi$. The law holds to 6e-14 on FeO, 5e-14 on "pair" and
9e-14 on "four", over every operation and site, on random Hermitian blocks.

**Which operations flip $\tau^y$.** The sign is the product $d\,(-1)^t$. The sentence of
the plan, "an operation with determinant $-1$ on the doublet, and any operation with time
reversal, reverses $\tau^y$", is right for each alone and wrong when read for both
together: a mirror with time reversal keeps $\tau^y$. Computed on "pair" with moments along
$\pm[111]$ in a spinor setup (`magnetic_symmetries`, 12 operations, 6 with `t_rev`), on the
average of a random `ns` by `NsSymmetry.apply`, for the majority and the minority channel
along each atom's own axis:

| candidate law for $\tau^y$ | worst error |
|---|---|
| $d\,(-1)^t$ | 0.0 |
| $d$ alone | 4.26 |
| flip if $d = -1$ or $t = 1$ | 4.26 |

The three operations that keep a site and are not rotations there are mirrors with time
reversal, $(d, t) = (-1, 1)$, and the averaged matrix has $\tau^y = -2.13$ in the majority
channel, not zero. This is the physics we expect: a moment along the threefold axis allows
an orbital moment along it.

**A collinear spin flip.** With `use_spinflip`, `collinear_symmetries` marks the operations
in `Symmetries.spin_flipped`, and `NsSymmetry._spatial_average` takes the other channel on
them (`gathered[::-1]`, `new_ns.f90:168`). There is no transpose, since the matrix is real.
On "pair" with moments $\pm z$ (12 operations, 6 flipped, all of them carry site 0 onto
site 1) the averaged `ns` obeys $n_{1-s,\,g(i)} = D_g\,n_{s,i}\,D_g^T$ on a flipped
operation to 9e-15, and fails by 1.60 without the swap. So in the labels up and down a
flipped operation carries $\boldsymbol\tau$ of channel $s$ at $i$ onto channel $1-s$ at
$g(i)$, with the law above and $t = 0$. In the labels majority and minority of each atom
the swap is invisible, because the moment of the image is reversed too. In FeO of the guide
this never happens: Fe1 and Fe2 are two species, `atom_mapping` matches by species, and
every one of the 12 operations keeps both iron atoms.

## (iii) The rule for the two vectors of a doublet

**The rule of the plan is well defined on FeO.** The site group of Fe1 has 12 operations,
and the characters of the $D$ matrices give $d = 1\,A_{1g} + 0\,A_{2g} + 2\,E_g$. The cubic
reference, the projector on $(d_{z^2}, d_{x^2-y^2})$, commutes with the 12 matrices to
5e-15 and splits the two copies with eigenvalues 0 and 1. The reflections of the doublets
are the three twofold axes $[1\bar10]$, $[01\bar1]$, $[10\bar1]$ and the three mirrors with
the same normals, which act as the same matrices on a $d$ shell. With the axis $[1\bar10]$
(the mirror $x \leftrightarrow y$) the plan's rule gives, in the code order
$(d_{z^2}, -d_{xz}, -d_{yz}, d_{x^2-y^2}, d_{xy})$:

| pair | $a$ | $b$ |
|---|---|---|
| $t_{2g}$-derived | $(0,\ 0.40825,\ 0.40825,\ 0,\ 0.81650)$ | $(0,\ 0.70711,\ -0.70711,\ 0,\ 0)$ |
| $e_g$-derived | $(1,\ 0,\ 0,\ 0,\ 0)$ | $(0,\ 0,\ 0,\ 1,\ 0)$ |

In Cartesian functions these are $a = (2d_{xy} - d_{xz} - d_{yz})/\sqrt6$,
$b = (d_{yz} - d_{xz})/\sqrt2$ for the first pair and $a = d_{z^2}$, $b = d_{x^2-y^2}$ for
the second. The $a_{1g}$ vector is $(0, 0.57735, 0.57735, 0, -0.57735)$, which is
$-(d_{xy}+d_{yz}+d_{zx})/\sqrt3$.

**What is wrong with it.** The sign of $b$ fixes the sense of the pair, and so the signs of
$\tau^x$ and $\tau^y$ together. A sense needs a rotation to define it, and "first nonzero
component positive" does not know one. Three numbers show it.

- The sense depends on the mirror, and differently for the two copies. Under the threefold
  rotation counterclockwise about $[111]$, the doublet angle $\alpha$ of the two pairs is
  $(+120°, +120°)$ with the axis $[1\bar10]$, $(+120°, -120°)$ with $[01\bar1]$ and
  $(-120°, -120°)$ with $[10\bar1]$. With $[01\bar1]$ the two copies of one representation
  have opposite senses.
- The sense flips with a mixing of $10^{-5}$. With the reference
  $X = X_{cubic} + \lambda\,T$, $T$ the matrix of $P_2(\hat{\mathbf n}\cdot\hat{\mathbf r})$
  for $\hat{\mathbf n} = [111]$ (it is invariant and couples the two copies), a fixed state
  has $(\tau^x, \tau^y, \tau^z) = (0.446, 0.562, 0.697)$ in the upper pair for
  $\lambda = -10^{-5}$ and $(-0.446, -0.562, 0.697)$ for $\lambda = +10^{-5}$. The first
  nonzero component of $b$ is then the admixture of the other copy, of order $10^{-6}$, and
  its sign decides. A reference taken from a run has such a mixing, and nothing fixes its
  sign: the two iron sites of FeO, or two runs at two values of $U$, can come out with
  opposite $\tau^x$ for the same orbital.
- The sign of the orbital moment per $\tau^y$ is an accident. On the tetragonal site
  ($D_{4h}$, the pair $d_{xz}, d_{yz}$) the plan's rule gives $\langle L_z\rangle =
  +\tau^y$ for four of the eight reflections and $-\tau^y$ for the other four
  (`check3`).

The sign of $a$ ("positive largest component") has a milder form of the same problem: under
the plan's rule a flip of $a$ alone flips $\tau^x$ and $\tau^y$. On the sweep
$\lambda \in [-3, 3]$ the margin between the two largest components of $a$ stays above
0.15, so no tie was met, but nothing forbids one.

**The replacement.** The first vector stays the $+1$ eigenvector of a named reflection. The
second is built from the first with a named rotation $g_0$ of the site group:

$$
b = \frac{D_{g_0}a - (a\cdot D_{g_0}a)\,a}{\lVert D_{g_0}a - (a\cdot D_{g_0}a)\,a\rVert},
$$

meaning that $g_0$ turns every doublet of the site by a positive angle, $D_{g_0}a =
\cos\alpha\,a + \sin\alpha\,b$ with $\sin\alpha > 0$. Three consequences, each computed:

- $b$ is still the $-1$ eigenvector of the reflection, and at $\lambda = 0$ on FeO with the
  axis $[1\bar10]$ the four vectors are exactly those of the table above.
- The sign of $a$ drops out of $\boldsymbol\tau$, since $b$ flips with it. Through the
  sweep in $\lambda$ the fixed state keeps $(0.446, 0.562, 0.697)$ on both sides of zero.
- Every copy of one representation has the same $O_g$ up to an overall sign, for every
  operation and site ("four": true for all 96 pairs $(g, i)$; false under the plan's
  rule). The overall sign does not enter $\boldsymbol\tau$. It enters the block between
  two copies, which transforms as $O^{(1)}_g N_{12}\,O^{(2)T}_g$.

The meaning of $\tau^y$ is then fixed: the state $(a + i\,b)/\sqrt2$ has $\tau^y = +1$ and
is the eigenstate of $g_0$ with eigenvalue $e^{-i\alpha}$. Its orbital moment along the
axis $\hat{\mathbf n}$ of $g_0$ is a property of the doublet, $\langle\mathbf
L\cdot\hat{\mathbf n}\rangle = g_L\,\tau^y$ with $g_L = -\mathrm{Im}\,(a^T L_n b)$, and the
object stores it: $g_L = -1$ for the $t_{2g}$-derived pair of FeO, $0$ for the $e_g$-derived
pair (its $\tau^y$ is an octupole, with no orbital moment), and $+1$ for
$(d_{xz}, d_{yz})$ on the tetragonal site.

**Does the choice of mirror make $\theta$ depend on the site?** It shifts $\theta$, so the
mirror must be named by a rule and not left open. On FeO, the same state has
$\theta_{[1\bar10]} = \theta_{[10\bar1]} + 120° = \theta_{[01\bar1]} + 240°$ in the frames
of the three axes. The energy of one ion does not see it (it goes as
$\cos3\theta$), but two numbers from two frames do not compare.

- Two sites related by inversion ("pair"): the site groups are the same set of point
  operations, so any rule that reads only the operations gives the same vectors,
  $|B_0 - B_1| < 10^{-15}$, and $O$ of the inversion is the identity. $\theta$ is the same.
  The twofold axis $[1\bar10]$ that also exchanges the two sites has $d = -1$ and
  $2\alpha = 0$ in the frame of $[1\bar10]$, so $\theta \to -\theta$.
- Sites related by a threefold axis ("four"): the site groups are different, each site has
  its own axis and its own mirrors, and $\theta$ is an angle in the site's own frame. With
  the naming rule below, sites 0 and 3 use the normal $[1\bar10]$ and sites 1 and 2 the
  normal $[110]$, so the first vector of one of the two copies is close to $d_{z^2}$ on all
  four (its component there is 0.970).
  $O$ of the threefold rotation about $[111]$ is $(d, 2\alpha) = (+1, 240°)$ on site 0,
  which it keeps, and $(-1, 120°)$, $(+1, 120°)$, $(-1, 240°)$ on the cycle
  $1 \to 2 \to 3 \to 1$. So the same orbital carried around the cycle has three different
  $\theta$, and only $O_g$ relates them. "The first reflection of the code's list", which
  is one reading of the plan, gives the normals $[10\bar1]$, $[110]$, $[110]$, $[101]$ on
  the four sites, another set of frames, and depends on the order of the list, which
  depends on the cell.

So the naming rule reads the Cartesian axis of the operation, not its place in the list.
It is in the specification.

**A site with no mirror.** The threefold subgroup of the FeO site has no reflection, and
its doublet is a pair of conjugate one-dimensional representations. The first vector is
then the normalized projection of the first real harmonic that has one, and the second
follows from $g_0$ as before. Both pairs come out orthonormal with $\alpha = +120°$
(`check3`). The origin of $\theta$ is then a convention with no symmetry behind it.

## (iv) Angular momentum and the tensor moment

**$L$ in the real harmonics.** `defuqumat/projwfc/angular_momentum.py` `orbital_matrices(l)`
returns $L^{real} = A^T L^{complex}\,\bar A$ with $A$ = `rot_ylm`, whose row $m$ holds the
complex $Y_{lm}$ on the real harmonics. So `orbital_matrices(l)[i][a, b]` $= \langle
Y_a|L_i|Y_b\rangle$, the matrix of the operator, in units of $\hbar$, and $\langle L_i\rangle
= c^\dagger L_i\,c = \mathrm{Tr}(L_i\,\rho)$. With the code's `ns` this is
$\mathrm{Tr}(L_i\,n^T)$, and $\mathrm{Tr}(L_i\,n)$ has the opposite sign because $L$ is
antisymmetric there. Computed: the matrices are imaginary and antisymmetric to 1e-16,
$[L_x, L_y] = iL_z$ to 4e-16, and $L_z$ agrees with a quadrature of
$-i\,\partial_\varphi$ on the code's harmonics to 2e-6. `orbital_matrices(2)[2][1, 2]` is
$-i$ and `[3, 4]` is $-2i$.

**The seed.** $(d_{xz} + i\,d_{yz})/\sqrt2$ is $-(Y_1 + i\,Y_2)/\sqrt2$ in the code order.
It has $\langle\mathbf L\rangle = (0, 0, +1)$. With the doublet $(a, b)$ = (code index 1,
code index 2), which is $(-d_{xz}, -d_{yz})$, its `ns` from `occupation_matrix` has
$\tau^y = +2\,\mathrm{Im}\,n_{ab} = +1.0$. The common sign of the pair drops out. The
wrong contraction $\mathrm{Tr}(L_z n)$ gives $-1$. On that doublet $L_z$ is $\sigma^y$ in
the convention of $\rho$, so $\tau^y = \langle L_z\rangle$.

**The seed formula.** For $v = B\,(\cos\frac\theta2,\ e^{i\phi}\sin\frac\theta2)$ at
$\theta = 0.7$, $\phi = 1.9$, the block of `ns` is $\bar v\,v^T$ to 2e-18 and
$(\tau^x, \tau^y, \tau^z) = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta) =
(-0.2083, 0.6096, 0.7648)$ from $\rho$ and from the code's `ns` alike. The time-reversed
image (`NsSymmetry.kramers_image`) has the orbital in the other spin and $\tau^y =
-0.6096$.

**The tensor moment.** `defuqumat/hubbard/tensormoments.py` `decompose` on the seed in spin
up gives $w(0\,0\,0) = +0.31623$, $w(0\,1\,1)_{0} = -0.31623$, $w(1\,0\,1)_{0} = -0.22361$,
$w(1\,1\,0) = -0.12910$. A fit on 40 random density matrices gives the map exactly
(residual 0):

$$
w(1\,0\,1)_{t} = \frac{1}{\sqrt{20}}\Big(\frac{\langle L_x\rangle - \langle L_y\rangle}{\sqrt2},\
-\langle L_z\rangle,\ -\frac{\langle L_x\rangle + \langle L_y\rangle}{\sqrt2}\Big)_{t=-1,0,1},
\qquad
w(0\,1\,1)_{t} = \frac{1}{\sqrt{10}}\Big(\frac{\langle\sigma_x\rangle - \langle\sigma_y\rangle}{\sqrt2},\
-\langle\sigma_z\rangle,\ -\frac{\langle\sigma_x\rangle + \langle\sigma_y\rangle}{\sqrt2}\Big).
$$

So the sign is negative, $\langle L_z\rangle = -\sqrt{20}\,w(1\,0\,1)_0$ for $l = 2$, and
the norm is $\sqrt{2\,l(l+1)(2l+1)/3}$, which is $\sqrt{2\,\mathrm{Tr}\,L_z^2}$ (computed for
$l = 2$ only; the basis is orthonormal, Gram matrix to 1e-15).
The spin moment has the same minus sign, which is the common sign that
`tests/unit/test_tensor_moments.py` leaves open on purpose. `ftm.measured_moments`
multiplies by $\sqrt{2(2l+1)}$. A check written as "$w(1\,0\,1) = +1$" fails.

## (v) Other claims of Stage 1

- **The sentence in `tensormoments.py` is wrong, as the plan says.** A collinear matrix
  (real symmetric blocks, up different from down, no spin-flip blocks) has nonzero
  $(k, p, r)$ = $(0,0,0)$, $(0,1,1)$, $(2,0,2)$, $(2,1,1)$, $(2,1,2)$, $(2,1,3)$,
  $(4,0,4)$, $(4,1,3)$, $(4,1,4)$, $(4,1,5)$, each of order 1, and every moment of odd $k$
  is zero to round-off. With up equal to down every $p = 1$ moment is 3e-16. So a
  collinear matrix carries the $p = 1$ moments of even $k$, with the spin part along the
  axis only. What it cannot carry is odd $k$ (an imaginary orbital part) and a spin part off
  the axis.
- **A wrong key in the same file.** `MomentLabel.NAMES` has `(2, 0, 0)` for the charge
  quadrupole. No such label exists: the quadrupole is $(2, 0, 2)$, so `.name` never returns
  that name. The table in the module docstring has the same slip.
- **"A turn of the basis by $\alpha$ turns $(\tau^z, \tau^x)$ by $2\alpha$."** This is the
  law for a turn of the state (the operation acts on the orbital). A turn of the basis
  vectors by $\alpha$ turns $\theta$ by $-2\alpha$. The law above, with $O_g$, is the one to
  code.
- **1a, the group.** The basis is built from `system.symmetry_group()`, which returns the
  full group of the structure and the moments also when the run is `nosym` (its `nosym`
  argument defaults to `False`). `Calculation.symmetries` of a `nosym` run or of a run with
  a reduced group is the wrong group for it. A reference taken from such a run is not
  invariant, so the constructor averages it over the parent group.
- **1a, "no circle".** The tetragonal pair in the full $D_{4h}$ is a doublet, and the plan
  describes the case by a subgroup. The test from the stored matrices is simpler: there is
  a circle when some $O_g$ of the site group has $2\alpha$ different from $0$ and $180°$.
  On the tetragonal site the fourfold axis gives $2\alpha = 180°$, so $\tau^z$ and $\tau^x$
  are two separate one-dimensional quantities.
- **1c, a complex seed in a collinear run.** The reason of the plan is confirmed (the
  matrix is real). Nothing refuses it today: `run_scf` picks the complex or the real dtype
  of `starting_ns` from the array itself (`scf/driver.py`, `spinor =
  np.iscomplexobj(...)`), so the refusal has to be added. This was read and not run.
- **1d, the residual of a seed.** `Calculation.finish_occupation_matrix(ns)` is the average
  the first iteration applies, with the spin flip, the time-reversed operations and the
  Kramers partner. The residual is the distance of the seed to its own image under it. In a
  nonmagnetic spinor run with the Kramers average, a complex seed in one spin keeps only the
  part of $\tau^y$ that is odd in the spin; the charge channel loses it.
- **A spinor run with a $U$ is not forced to `nosym`.** The docstring of
  `initial_ns_noncollinear` says it is. The builder sets `nosym` only for a manual list of
  k-points and for an electric field, and `Calculation` builds `NsSymmetry` with the spin
  factor and the `t_rev` transpose. On `notes/qe-writer/inputs/ni-ldau-noncol.in`
  `system.nosym` is `False` and the group in force has 16 operations, 8 with `t_rev`
  (`check5`). So the docstring is stale, a spinor seed is averaged like a collinear one, and
  1d and the spinor law of S7 are needed.
- **1.0, the measurement on FeO.** Its statements about the cell are confirmed: 12
  operations, both iron atoms kept by all of them, $d = A_{1g} + 2E_g$, and the cubic
  $e_g$ projector commutes with the site group, so the harmonics are along the cubic axes.
  Two things to get right there. The $a_{1g}$ seed is $(0, -1, -1, 0, 1)/\sqrt3$ in the code
  order, with the two minus signs. And a `nosym` run has `hubbard_symmetry = None`, so the
  residual of its `ns` under the full group needs an average built by hand,
  `build_ns_symmetry(calculation.hubbard, cell, structure, system.symmetry_group())`.
  Nothing of 1.0 was run here.
- **1e, the distance between two occupation matrices.** Read, and nothing in the source
  speaks against it. The Frobenius norm of the difference of the packed blocks of one atom
  does not depend on the layout, so it needs no convention. Not run.
- **The multiplets with no character table.** The package has no table of characters. The
  symmetrized class sums of the site's own $D$ matrices are scalars on each isotypic part,
  and the characters of each part give its dimension and its multiplicity (`check4`): FeO
  gives one part of dimension 4 (two copies of a doublet) and one of dimension 1; the
  tetragonal site $2 + 1 + 1 + 1$; a cubic site $3 + 2$; the kagome site ($D_{2h}$) three
  single ones and one part of dimension 2 that is two copies of a one-dimensional
  representation. So a repeated one-dimensional representation exists and needs the
  reference too.

## The specification

Indices are the code's. $l$ is the shell, `ldim` $= 2l+1$. All vectors are real and are
written on `real_spherical_harmonics`, whose $l = 2$ order is
$(d_{z^2}, -d_{xz}, -d_{yz}, d_{x^2-y^2}, d_{xy})$.

**S1. Inputs.**
- `group = system.symmetry_group()`, never the group in force of a `nosym` or seeded run.
- `D = harmonic_rotations(cell, group, l)[l]`, shape `(nsym, ldim, ldim)`.
- `mapping = atom_mapping(cell, structure, group)`; the image of atom `i` under `s` is
  `mapping[s, i]`.
- `R = cartesian_rotations(cell, group)`; the proper part of an operation is
  $\det(R)\,R$, a rotation counterclockwise by $\varphi \in [0, \pi]$ about an axis
  $\hat{\mathbf n}$. For $\varphi = \pi$ the axis is sign-normalized (first nonzero
  Cartesian component positive, tolerance 1e-6).
- The site group of atom `i` is `{s : mapping[s, i] == i}`.

**S2. The multiplets.** From the characters of `D` on the site group, by the class sums of
`check4` or by a method that gives the same parts. Never from eigenvalues of an occupation
matrix. A part with one copy needs no reference.

**S3. The reference.** One real symmetric matrix $X_i$ per correlated atom, the same for
both spins, with $X_{g(i)} = D_g X_i D_g^T$ for every operation.
- From a run: the spin sum of `ns` (collinear: `ns[0] + ns[1]`; spinor: the real part of
  `total` from `spinor_ns_components`), symmetrized in the orbital index, then averaged
  over the parent group, $X_j = \frac1N\sum_s D_s\,X_{s^{-1}(j)}\,D_s^T$.
- The constructor checks the invariance and stores its residual.
- Inside a part with $m$ copies of a representation of dimension $d$, the copies are the
  $m$ eigenspaces of $X$ restricted to the part, ordered by eigenvalue, lowest first. Each
  eigenvalue is $d$ times degenerate to 1e-8 relative, or the reference is not invariant
  and the constructor raises. The split is refused when two neighbouring eigenvalues are
  closer than `gap`, which is stored. The eigenvectors that `eigh` returns inside an
  eigenspace are never used; only the projector on it is (rule D4).
- This was computed for $m = 2$ only. $m = 3$ exists (a $d$ shell at a site with only a
  twofold axis and inversion has three copies of one one-dimensional representation) and
  follows the same rule.

**S4. The two vectors of a doublet**, with $P$ the projector on it.
- *The named reflection $\sigma$* of the site: among the operations of the site group whose
  block on every doublet of the site has determinant $-1$, take those whose proper part is
  a twofold rotation when there are any; then the smallest $|n_z|$, then the smallest
  $|n_x|$ of the sign-normalized axis (rounded to 1e-6); then the largest axis in
  lexicographic order; then a proper operation before an improper one. It is chosen once
  per site, not per doublet.
- *The first vector*: $a$ is the $+1$ eigenvector of $D_\sigma$ inside the doublet, taken as
  the normalized column of largest norm of $\frac12 P\,(1 + D_\sigma)$. Sign: its largest
  component in absolute value is positive, and among components within 1e-8 of the largest
  the first in the harmonic order decides. If the site has no such reflection, $a$ is the
  normalized column of $P$ of the largest norm, the first in the harmonic order among the
  columns within 1e-8 of the largest, with the same sign rule. *(2026-11-30: this replaced
  "the column of the first harmonic whose column has a norm above 1e-6" after the review of
  the code, `REVIEW-CODE.md` F6. The column of $d_{z^2}$ in the projector of the t2g-derived
  copy has a norm equal to the mixing of the reference, so the old rule turned $a$ by a
  threefold rotation when that mixing crossed 1e-6, and $\theta$ of a fixed state by 120
  degrees. The columns a threefold axis permutes have equal norms exactly, so the new choice
  does not move.)*
- *The named rotation $g_0$* of the site: among the operations whose block on every doublet
  has determinant $+1$ and $|\mathrm{trace}| < 2 - 10^{-6}$, keep those whose
  counterclockwise axis is sign-normalized (this drops the inverse of each); then the
  smallest $\varphi$; then the largest axis in lexicographic order; then a proper operation
  first.
- *The second vector*: $b = \big(D_{g_0}a - (a\cdot D_{g_0}a)\,a\big)$, normalized. No other
  sign rule.
- `B[i]` of a doublet is the `(ldim, 2)` array with columns $a$, $b$. The object stores, per
  site, the index and the Cartesian axis of $\sigma$ and of $g_0$, and per doublet
  $g_L = -\mathrm{Im}\,\big(a^T (\hat{\mathbf n}_{g_0}\!\cdot\mathbf L)\,b\big)$ with
  $\mathbf L$ = `orbital_matrices(l)`.
- A one-dimensional multiplet has one vector, from the projector, with the sign rule of $a$.

On FeO with the cubic reference this gives $\sigma$ = the twofold axis $[1\bar10]$, $g_0$ =
the threefold rotation counterclockwise about $[111]$, and the four vectors of the table in
(iii), with $\alpha = +120°$ on both pairs and $g_L = (-1, 0)$.

**S5. The matrices of the operations.** For every operation `s`, site `i` and doublet,

```python
O[s, i] = B[mapping[s, i]].T @ D[s] @ B[i]          # (2, 2), orthogonal
```

with `det = round(det(O))`, `alpha = atan2(O[1, 0], O[0, 0])`. The constructor checks
$\lVert O O^T - 1\rVert < 10^{-8}$; a failure means that the reference is not invariant or
that the doublets of the two sites were ordered differently.

**S6. The pseudospin.** For an orbital block `n` of shape `(ldim, ldim)` in the code's
layout and `N = B.T @ n @ B`:

```python
tau_z = (N[0, 0] - N[1, 1]).real
tau_x = 2 * N[0, 1].real
tau_y = 2 * N[0, 1].imag            # = Tr(rho sigma_y) with rho = n^T
```

- Collinear: `n = ns[s, slot, :ldim, :ldim]`. `tau_y` is `0.0`, set and not computed.
- Spinor: `total, m = spinor_ns_components(ns)`; with $\mathbf e$ the unit vector of
  `trace(m)` of the slot (the rule of `seed_occupations`, $z$ when there is no moment),
  the majority block is `(total[slot] + e . m[:, slot]) / 2` and the minority block has the
  minus sign.
- $\theta = \mathrm{atan2}(\tau^x, \tau^z)$ is reported only when
  $\sqrt{(\tau^x)^2 + (\tau^z)^2}$ is above a stated threshold; below it the result carries
  the three components and no angle. No `abs` and no norm enters a differentiated path.
- The block between two copies is `B1.T @ n @ B2`, reported by its Frobenius norm. It
  transforms as `O1 @ N12 @ O2.T`.
- The tensor moments of a slot are `decompose(packed, l)` with `packed` the four blocks of
  a spinor `ns`, or for a collinear run `[ns[0], 0, 0, ns[1]]` (channel 0 is up, the block
  `uu`), or for `nspin = 1` `[ns[0], 0, 0, ns[0]]`, since `ns` is per channel. The signs are
  those of (iv): a moment along $+z$ gives $w(0\,1\,1)_0 = -(n_\uparrow -
  n_\downarrow)/\sqrt{2(2l+1)} < 0$, and $\langle L_z\rangle = -\sqrt{2\,l(l+1)(2l+1)/3}\;
  w(1\,0\,1)_0$. The result states this, or it returns $\langle\mathbf L\rangle$ and the
  moment with the signs undone.

**S7. The law under an operation** `s`, from site `i` to `mapping[s, i]`, with `det` and
`alpha` of S5 and `t = 1` for a spinor operation with `t_rev`, else 0:

```python
tau_z' = cos(2 alpha) * tau_z - det * sin(2 alpha) * tau_x
tau_x' = sin(2 alpha) * tau_z + det * cos(2 alpha) * tau_x
tau_y' = det * (-1)**t * tau_y
```

- Collinear with `use_spinflip`: on an operation with `spin_flipped[s] == 1` the image is in
  channel `1 - s`. In majority and minority labels nothing changes. The object stores
  `spin_flipped` beside `O`.
- `orbital_order` and `tensor_moments` read the `ns` of a result atom by atom and apply no
  operation, and `get_scf` is in `SPIN_FLIP_AWARE`, so its `ns` already carries the swap.
  They need no refusal on a group with spin flips. If they also become `Calculator.get_*`
  methods they are added to `SPIN_FLIP_AWARE` in `calculator.py`, or the wrapper refuses
  them. `get_pdos(orbital_basis=...)` stays refused there, as `get_pdos` is today.
- Spinor: the majority block along the own axis of `i` goes to the majority block along the
  own axis of the image. This holds when the moments are those the group was built for.
- A single operation on a whole `ns` (for the group that keeps a seed):
  collinear, `ns'[z', mapping[s, i]] = D[s] @ ns[z, i] @ D[s].T` with `z' = 1 - z` on a
  flipped operation; spinor, the same with the spin factor `conj(S) x S` of
  `build_ns_symmetry` and, for `t_rev`, the transpose in the spin pair and the orbital
  index together first (`NsSymmetry._time_reverse`). It is written once, next to
  `NsSymmetry`, from the same tensors.

**S8. The seed.** An orbital with coefficients $v$ on the code's harmonics ($v_m = \langle
Y_m|\psi\rangle$) and filling $f$ adds $f\,\bar v\,v^T$ to the block, `f * np.outer(v.conj(),
v)`. This transpose is written in one function.
- `doublet_seed(basis, theta, phi)`: $v = B\,(\cos\frac\theta2,\ e^{i\phi}\sin\frac\theta2)$,
  which has $(\tau^x, \tau^y, \tau^z) = (\sin\theta\cos\phi, \sin\theta\sin\phi,
  \cos\theta)$ with S6.
- Collinear: a $v$ with an imaginary part above 1e-12 is refused by name. The blocks are
  real.
- Spinor: with `rho_maj`, `rho_min` the two blocks built as above and $\mathbf e$ the axis
  of the atom, the slot is `spinor_ns_from_components(rho_maj + rho_min, e[:, None, None] *
  (rho_maj - rho_min))`.
- An orbital given in Cartesian $d$ functions is converted with the signs
  $(+1, -1, -1, +1, +1)$ first.

**S9. The checks that can fail**, with the numbers they must give.
- $(d_{xz} + i\,d_{yz})/\sqrt2$ through `occupation_matrix` in a spinor layout: on the
  tetragonal site the specification gives $(a, b)$ = (code index 1, code index 2), and then
  $\tau^y = +1$, $\langle L_z\rangle = c^\dagger L_z c = +1$, $g_L = +1$, and
  $w(1\,0\,1)_0 = -1/\sqrt{20}$ for the state in one spin.
- The same state through the collinear `occupation_matrix`: `ns` is real and $\tau^y = 0$.
- FeO, cubic reference: the four vectors of (iii), $\alpha(g_0) = +120°$ on both pairs,
  $g_L = (-1, 0)$, and $\det O$ over the 12 operations is $+1$ on the identity, the
  inversion and the four threefold operations, and $-1$ on the six reflections.
- The sense does not move with the mixing: with $X_{cubic} \pm 10^{-5}\,T$ the vector $b$ of
  the upper pair changes by less than $10^{-4}$.
- The law S7 on the average of a random `ns` by `NsSymmetry.apply`, on a cell with
  operations that carry `t_rev` and on one with `spin_flipped`, to 1e-12, and the two wrong
  laws of (ii) fail by more than 1.
- The guards: two copies closer than the gap, a complex collinear seed, a reference that
  is not invariant, a pseudospin asked of a multiplet that is not a doublet.

## What the source forces and what this note chooses

Forced by the source or by the algebra, and not open to taste:

- `ns` is $\rho^T$, real in a collinear run, and $\tau^y = +2\,\mathrm{Im}\,N_{01}$.
- $n'_{g(i)} = D_g n_i D_g^T$ with `mapping[s, i]`, and $O_g = B_{g(i)}^T D_g B_i$.
- The sign of $\tau^y$ under an operation is $\det O_g\,(-1)^t$.
- The sense of a pair needs a rotation. Any rule for the sign of $b$ that reads only the
  components of $b$ gives a sense that can flip.
- The signs and the norms of $w(1\,0\,1)$ and $w(0\,1\,1)$, and the signs of the $m = 1$
  harmonics.

Chosen here, and free to change as long as the object stores what was chosen:

- The keys that name the reflection ($|n_z|$, then $|n_x|$, then the largest axis) and the
  rotation (the smallest angle, a sign-normalized axis). Another key shifts $\theta$ by a
  constant per site, or reverses the sense of every pair of a site.
- The first vector of a site with no reflection.
- The order of the copies, by the eigenvalue of the reference, lowest first.
- The sign rule of $a$, which no longer enters $\boldsymbol\tau$.
- The threshold below which no angle is reported, and the value of `gap`.

## What changes in the plan

- 1a: the second vector is fixed by the named rotation, not by "first nonzero component
  positive". The reflection is named by its Cartesian axis. A site with no reflection has
  a stated first vector.
- 1a: "any operation with time reversal reverses $\tau^y$" reads $\tau^y \to \det O_g\,
  (-1)^{t}\,\tau^y$.
- "Why the orbital needs its own tools": $\tau^y = +2\,\mathrm{Im}\,n_{ab}$ is for the
  spinor blocks; a collinear `ns` has no imaginary part. "A turn of the basis" is a turn of
  the state.
- The check with $w(1\,0\,1)$ has a minus sign and the norm $1/\sqrt{20}$.
- 1b: the correction of the sentence in `tensormoments.py` is "even $k$ with $p = 1$ are
  carried, odd $k$ is not", and the key `(2, 0, 0)` of `MomentLabel.NAMES` becomes
  `(2, 0, 2)`.

## What is open

- No SCF was run. Nothing here says whether a seed survives a run.
- The spinor law was computed on one cell, with moments along the threefold axis and no
  spin-orbit coupling in the test. A texture whose own axis is not kept by the group was not
  tried.
- The naming rule of $\sigma$ and $g_0$ was run on $D_{3d}$ (FeO), $C_{3v}$ (six sites)
  and $D_{4h}$. It was not run on a hexagonal site, where a doublet of $|m| = 2$ turns by twice
  the angle of the sixfold axis, nor on a cubic site, nor on a shell of odd $l$, where a
  mirror and the twofold axis of the same normal differ by a sign.
- The class-sum construction of the multiplets was run on six site groups, all with a $d$
  shell.
- What `run_scf` does today with a complex `starting_ns` in a collinear run was read, not
  run.
- Nothing was compared with `pw.x`.
