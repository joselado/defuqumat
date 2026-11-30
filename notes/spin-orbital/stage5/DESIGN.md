# Stage 5: the design of the exchange from one state (2026-11-30)

This note is the design of Stage 5 of `plans/spin-orbital-model.md`: the exchange $J_{ij}$
from one converged collinear state, by the magnetic force theorem in projection-only Wannier
functions. It fixes the formula with its prefactor and its signs in the conventions of the
code, the checks, the acceptance numbers, the API, the refusals and the order of the work.
An Opus agent implements it, and a second reader reviews it.

What is computed here is the model side only: the two-site model, random tight-binding
models, and the conventions of `wannier_hamiltonian`. No SCF was run. Every number of FeO in
this note is a forecast or a number of Stage 4, and each is marked as such. The section
"What is not settled" at the end lists what nobody has measured.

The scripts are in `notes/spin-orbital/stage5/design_checks/`, with their logs:

- `model.py`: the random model, the k-space formula, the supercell with turned blocks.
- `check_two_site.py`: the two-site model, at the ferromagnetic and at the antiferromagnetic
  reference.
- `check_supercell.py`: the formula against the mixed second difference, with each smearing.
- `check_conventions.py`: $H(\mathbf R)$ of the code, trial sites in other cells,
  $J_{ab}(\mathbf q)$ against a spiral, the closure identity, the orbital contractions.

They run with `PYTHONPATH=<worktree>:<design_checks>` through `tools/local/py1.sh`.

## Three results that change the plan's text

1. **The formula of the plan gives $J$ only when both moments point up.** The state sum is
   the second derivative of the energy in the angles by which the two onsite blocks turn.
   For $E = -\sum J\,\mathbf e_i\cdot\mathbf e_j$ with $\mathbf e$ along the moments, it has
   to be multiplied by $s_a s_b$, with $s_a = \pm 1$ the sign of the moment of atom $a$.
   Without it, every antiparallel pair of FeO comes out with the wrong sign. The supercell
   check, the spiral check and the $\chi_0$ check all carry the factor on both sides, so
   none of them sees it. The two-site model at the antiferromagnetic reference sees it:
   the state sum is $+0.0481112833$ and $J = -0.0481112833$.
2. **The overlap of the up and the down functions cannot be computed from what
   `WannierFunctions` keeps.** It needs $\langle\psi^\uparrow_{b\mathbf k}|S|\psi^\downarrow_{b'\mathbf k}\rangle$,
   and `run_wannier` deletes its states. `PlaneWaveStates.overlap_with` gives it in one call
   per k-point, if both state sets are alive. So `run_wannier` gets a `keep_states` option.
3. **The $\chi_0$ check is feasible on FeO with its $U$ as far as the guards go, and that
   regime was never measured.** `transverse_response` admits an ultrasoft dataset and admits
   the simplified $U$, each with its own test, and no test has both. So the Goldstone
   residual of FeO is the gate of the check, before any $J$ is read from it.

## 1. The formula

### The model, and what turns

The two Wannier runs give $H^\uparrow_{mn}(\mathbf R)$ and $H^\downarrow_{mn}(\mathbf R)$ on
the same trial orbitals. We treat the up and the down function of one trial orbital as one
orbital $|m\mathbf R\rangle$ (this is the first assumption of the basis, see "The acceptance
numbers"). The spinor Hamiltonian of the model is then

$$
\mathcal H = H^0\otimes 1 + B\otimes\sigma_z, \qquad
H^0 = \tfrac12\,(H^\uparrow + H^\downarrow), \qquad B = \tfrac12\,(H^\uparrow - H^\downarrow),
$$

with $H^0$ and $B$ matrices in $(m\mathbf R, n\mathbf R')$. The exchange field of atom $a$
in the cell $\mathbf R$ is the onsite block of $B$ on the functions of that atom,
$B_{a\mathbf R} = P_{a\mathbf R}\,B\,P_{a\mathbf R}$, and the plan's $\Delta_a$ is
$2B_{a\mathbf 0}$, an $n_a\times n_a$ Hermitian matrix. Turning the atom $(a,\mathbf R)$ by
an angle $\theta$ about $y$ replaces

$$
B_{a\mathbf R}\,\sigma_z \;\to\; B_{a\mathbf R}\,(\cos\theta\,\sigma_z + \sin\theta\,\sigma_x),
$$

and nothing else changes: $H^0$, the blocks of the other atoms, the blocks of the ligands and
every element of $B$ between two sites stay along $z$ (the second assumption).

### The second derivative

Let $\mathcal F$ be the band energy plus the smearing term at fixed electron number (the
section "Smearing" says which term). For a Hermitian perturbation $V = \sum_i\theta_i V_i$,
second-order perturbation theory of $\mathcal F$ gives, for $i \neq j$,

$$
\frac{\partial^2\mathcal F}{\partial\theta_i\,\partial\theta_j}
= \sum_{\alpha\beta} F_{\alpha\beta}\,\langle\alpha|V_i|\beta\rangle\langle\beta|V_j|\alpha\rangle,
\qquad
F_{\alpha\beta} = \frac{f_\alpha - f_\beta}{\varepsilon_\alpha - \varepsilon_\beta},
$$

with $\alpha, \beta$ over all the states of the spinor model, and $F_{\alpha\beta} =
df/d\varepsilon$ when the two energies are equal. The $\cos\theta$ of the turn is second
order in one angle only, so it enters $i = j$ and not $i \neq j$. Here $V_i = B_i\sigma_x$,
which connects an up state $n$ with a down state $m$ only. The two orders $(\alpha,\beta) =
(n,m)$ and $(m,n)$ are complex conjugates, so

$$
\frac{\partial^2\mathcal F}{\partial\theta_i\,\partial\theta_j}
= 2\sum_{n\in\uparrow}\sum_{m\in\downarrow} F_{nm}\,
\mathrm{Re}\,\langle n|B_i|m\rangle\langle m|B_j|n\rangle
= \frac12\sum_{nm} F_{nm}\,\mathrm{Re}\,\langle n|\Delta_i|m\rangle\langle m|\Delta_j|n\rangle .
$$

So $n$ runs over the eigenstates of $H^\uparrow$ (channel 0 of the code, `spin = 0`) and $m$
over those of $H^\downarrow$ (channel 1), each state counted once, with $f\in[0,1]$.

### The sign of each moment

The energy convention of the code is $E = E_0 - \sum_{\text{pairs}} J_{ij}\,\mathbf e_i\cdot
\mathbf e_j$, each pair once, $\mathbf e$ a unit vector along the moment
(`SublatticeExchange`, and the mapping of Stage 3). The moment of an atom whose minority
channel is the up channel points along $-z$. So with $s_i = \pm1$ the sign of the moment,
$\mathbf e_i = s_i(\sin\theta_i, 0, \cos\theta_i)$, $\mathbf e_i\cdot\mathbf e_j = s_i s_j
\cos(\theta_i - \theta_j)$, and $\partial^2 E/\partial\theta_i\partial\theta_j = -J_{ij}\,
s_i s_j$ at the reference. Hence

$$
\boxed{\;J_{ij} = -\frac{s_i s_j}{2}\sum_{n\in\uparrow}\sum_{m\in\downarrow}
\frac{f_n - f_m}{\varepsilon_n - \varepsilon_m}\,
\mathrm{Re}\,\langle n|\Delta_i|m\rangle\langle m|\Delta_j|n\rangle\;}
\qquad\text{(each pair once).}
$$

With every pair counted twice, $E = -\sum_{i\neq j}$, the prefactor is $-s_is_j/4$, which is
the plan's $-1/4$ for two up moments. We write $X_{ij}$ for the sum without $s_is_j$, the
coupling of the block angles, so $J_{ij} = s_i s_j X_{ij}$.

$s_a$ is the sign of the moment of the model on the atom, $m_a = \mathrm{Tr}\,(\rho^\uparrow -
\rho^\downarrow)_{aa}$, with $\rho^\sigma$ the density matrix of the model on the functions
of the atom. An atom with $|m_a|$ below `min_moment` (0.05 by default) cannot be a site, and
is refused as one by name.

### The Green's function form, and the signs in print

With retarded $G^\sigma(E) = (E + i0 - H^\sigma)^{-1}$, $\mathrm{Im}\int f(E)\,
[(E-\varepsilon_n+i0)(E-\varepsilon_m+i0)]^{-1}dE = -\pi\,(f_n-f_m)/(\varepsilon_n-\varepsilon_m)$,
so

$$
J_{ij} = \frac{s_is_j}{2\pi}\,\mathrm{Im}\int^{E_F}\! dE\;
\mathrm{Tr}\left[\Delta_i\,G^\uparrow_{ij}(E)\,\Delta_j\,G^\downarrow_{ji}(E)\right]
\quad\text{(pairs once)}, \qquad \frac{s_is_j}{4\pi}\ \text{(pairs twice)}.
$$

The sign is plus, and `check_two_site.py` confirms it on a contour in the upper half plane
(below). arXiv:1710.07533 prints the same sign (its Eq. A.1, $+1/\pi$ with a vertex of
half the splitting, pairs twice). arXiv:2009.01910 prints $-1/4\pi$ in its Eq. (19) for the
same pair convention, which is the opposite. We do not use a printed sign:
the sign of the code is fixed by the finite rotation of "The supercell check" and by the
two-site model. The code does not evaluate the energy integral at all.

### The conventions of the code

Read in `defuqumat/wannier/interpolation.py` and checked in `check_conventions.py`, part A.

- `WannierFunctions.hoppings[r, m, n]` is $H_{mn}(\mathbf R) = \langle w_{m\mathbf 0}|H|
  w_{n\mathbf R}\rangle$ at $\mathbf R$ = `rvectors[r]`, with $H(\mathbf k) = \sum_{\mathbf R}
  e^{+2\pi i\,\mathbf k\cdot\mathbf R}\,H(\mathbf R)/\texttt{degeneracy}(\mathbf R)$, $\mathbf k$
  and $\mathbf R$ in crystal coordinates. It is not the conjugate. On a random unitary
  `v` and random energies, the supercell matrix with element $[(\mathbf R_1 m),(\mathbf R_2
  n)] = H_{mn}(\mathbf R_2 - \mathbf R_1)$ has the eigenvector $e^{2\pi i\mathbf k\cdot\mathbf
  R}\,\overline{v[k,b,n]}$ to $1.9\times10^{-15}$. The transposed reading fails by 2.0. The
  spectrum is blind to it ($4\times10^{-15}$), so only an eigenvector sees the convention.
- The Bloch sum has no atomic position in its phase (a "cell" gauge). So $H(\mathbf k +
  \mathbf G) = H(\mathbf k)$, and the eigenvectors at $\mathbf k + \mathbf q$ are those of
  the mesh point it folds to, with no umklapp phase.
- **A trial site in another cell moves its function.** The recipe of Stage 4 puts each trial
  site at the image nearest the origin, so function $m$ sits on its atom in the cell
  $\mathbf t_m$ = `function_cells[m]`, which is not zero for Fe2 and for both O. We go to the
  home gauge, where function $m$ of the cell $\mathbf R$ sits on its atom in the cell
  $\mathbf R$:

  $$
  \tilde H_{mn}(\mathbf R) = H_{mn}(\mathbf R + \mathbf t_m - \mathbf t_n), \qquad
  \tilde H(\mathbf k) = D(\mathbf k)^\dagger H(\mathbf k)\,D(\mathbf k), \qquad
  D(\mathbf k) = \mathrm{diag}\big(e^{2\pi i\,\mathbf k\cdot\mathbf t_m}\big),
  $$

  so $\tilde c_{\mu n}(\mathbf k) = e^{-2\pi i\,\mathbf k\cdot\mathbf t_\mu}\,c_{\mu n}(\mathbf k)$
  for the eigenvectors, and the onsite block is $\tilde H_{mn}(\mathbf 0) = H_{mn}(\mathbf t_m
  - \mathbf t_n)$, the rule `WannierFunctions.onsite` already uses. Part B: $|D^\dagger
  H_{\rm raw}D - H_{\rm home}| = 4\times10^{-15}$, and 10.5 without the phase. $D$ is periodic
  in $\mathbf k$ because $\mathbf t_m$ is an integer vector.
- The k-sum is over the whole uniform mesh of the Wannier run with weight $1/N_k$ per
  channel. The code computes its own $f$ from `wgauss`, and does not use the weights of
  `Calculation.occupations`, which carry $w_k$.

### The form that the code evaluates

For $\mathbf q$ on the mesh, atoms $a$ and $b$ of the site list, $\Delta_a = \tilde H^\uparrow_{aa}
(\mathbf 0) - \tilde H^\downarrow_{aa}(\mathbf 0)$:

$$
T^a_{nm}(\mathbf k, \mathbf q) = \sum_{\mu\nu\in a}
\overline{\tilde c^{\,\uparrow}_{\mu n}(\mathbf k)}\;\Delta_a[\mu,\nu]\;
\tilde c^{\,\downarrow}_{\nu m}(\mathbf k+\mathbf q),
$$

$$
X_{ab}(\mathbf q) = -\frac{1}{2N_k}\sum_{\mathbf k}\sum_{nm}
F\big(\varepsilon^\uparrow_{n\mathbf k},\,\varepsilon^\downarrow_{m,\mathbf k+\mathbf q}\big)\;
T^a_{nm}(\mathbf k,\mathbf q)\;\overline{T^b_{nm}(\mathbf k,\mathbf q)},
\qquad J_{ab}(\mathbf q) = s_a s_b\,X_{ab}(\mathbf q),
$$

$$
J_{ab}(\mathbf R) = \mathrm{Re}\,\frac{1}{N_q}\sum_{\mathbf q} e^{-2\pi i\,\mathbf q\cdot\mathbf R}\,
J_{ab}(\mathbf q), \qquad
J_{ab}(\mathbf q) = \sum_{\mathbf R} e^{+2\pi i\,\mathbf q\cdot\mathbf R}\,J_{ab}(\mathbf R).
$$

$J_{ab}(\mathbf R)$ couples atom $a$ of the home cell to atom $b$ of the cell $\mathbf R$, so
the bond vector is $\mathbf R + \boldsymbol\tau_b - \boldsymbol\tau_a$ with the positions of
the structure. This is the bond $(i, j, \mathbf R)$ of `SublatticeExchange.bonds`. The
derivation: $\langle m\mathbf k'{\downarrow}|\Delta_{b\mathbf R}|n\mathbf k{\uparrow}\rangle =
N_k^{-1}\,e^{2\pi i(\mathbf k-\mathbf k')\cdot\mathbf R}\;\tilde c^{\downarrow\dagger}_m(\mathbf k')
\Delta_b\,\tilde c^{\uparrow}_n(\mathbf k)$, and $\mathbf k' = \mathbf k + \mathbf q$.

Facts about these objects, each checked:

- $X(\mathbf q)$ is a Hermitian matrix in $(a,b)$, and $J_{ab}(\mathbf R) = J_{ba}(-\mathbf R)$.
- **The imaginary part before `Re` must vanish.** For a model with real $H(\mathbf R)$ it is
  $2\times10^{-16}$, and $X(\mathbf q) = \overline{X(-\mathbf q)}$ to $7\times10^{-16}$. For a
  complex random model it is $2\times10^{-2}$: it is the antisymmetric coupling of the two
  moments with the part of the system that stays along $z$, which exists only without the
  time reversal of a spinless particle. A collinear run without spin-orbit coupling has
  real $H^\sigma$ (the onsite blocks of FeO in Stage 4 have imaginary parts of $10^{-10}$
  eV), so the code reports `max |Im J(R)|` and refuses a value above $10^{-6}\max|J|$.
- Exchanging the roles of the two channels gives $\overline{X_{ab}(-\mathbf q)}$ (to
  $7\times10^{-16}$ on a real and on a complex model), and both signs $s$ change, so
  $J_{ab}(\mathbf R)$ is the same to $2\times10^{-16}$. This is a test: both Wannier sets
  swapped, same result.
- The entry $a = b$, $\mathbf R = \mathbf 0$ of the formula is not a coupling. It is kept as
  `self_term[a]` and removed from `couplings` and from $J_{ab}(\mathbf q)$:
  $J'_{ab}(\mathbf q) = J_{ab}(\mathbf q) - \delta_{ab}\,J_{aa}(\mathbf 0)$. It differs from
  one sublattice to the next, so leaving it in would move the eigenvectors of $J(\mathbf q)$.
- A flat spiral whose atom $(a,\mathbf R)$ has the angle $\varphi_a - 2\pi\,\mathbf q\cdot
  \mathbf R$ (the `'cell'` frame of `sublattice_exchange`) has the energy per cell
  $E_0 - \tfrac12\sum_{ab}\mathrm{Re}\,[e^{-i(\varphi_b-\varphi_a)}\,J'_{ab}(\mathbf q)]$.
  With the opposite sense of rotation the phase factor is conjugated. Part C of
  `check_conventions.py` turns every magnetic atom of a supercell by a small polar angle
  with the azimuth $2\pi\mathbf q\cdot\mathbf R + \varphi_a$ and finds the predicted
  second-order energy: at $\mathbf q = (1/3, 0, 1/2)$, $-0.09092377$, $-0.09111234$,
  $-0.09115962$ for angles 0.04, 0.02, 0.01 against $-0.09117539$ predicted, and
  $-0.13952653$ with the conjugate phase. At $\mathbf q = \mathbf 0$ and at $(0,0,1/2)$ the
  two phases agree, so only a generic $\mathbf q$ with $a \neq b$ sees the convention.

## 2. Smearing

**$J$ is the second derivative of the free energy, the band energy plus the smearing term.**
In the notation of `defuqumat/scf/occupations.py`, with $x = (\mu - \varepsilon)/\sigma$,
$\sigma$ = `degauss`,

$$
\mathcal F = \sum_i f_i\,\varepsilon_i + \sigma\sum_i w_1(x_i), \qquad
f = \texttt{wgauss}(x, n_g),\quad w_1 = \texttt{w1gauss}(x, n_g),
$$

which is the code's band energy plus `smearing_entropy` (QE's `demet`), at fixed electron
number. The reason is one identity: $dw_1/dx = x\,dw_g/dx$, meaning that $\phi(\varepsilon) =
f\,(\varepsilon-\mu) + \sigma w_1$ has $d\phi/d\varepsilon = f$. So $\Omega = \sum_i\phi(
\varepsilon_i) = \mathrm{Tr}\,\phi(\mathcal H)$ is a spectral function of the Hamiltonian,
and its second-order change is the divided difference of $\phi' = f$, which is the formula
above. The identity holds for the four smearings of the code: `jax.grad` of `w1gauss` minus
$x\,$`w0gauss` is 0, $1\times10^{-16}$, $1.5\times10^{-16}$ and $1.7\times10^{-16}$ for
Gaussian, Methfessel-Paxton, cold and Fermi-Dirac on $x\in[-4,4]$.

- **The degenerate pair.** For $|\varepsilon_n - \varepsilon_m| < 10^{-8}$ Ry (the
  `_DEGENERACY_TOLERANCE` of `tddft/spinchi0.py`), $F_{nm} = df/d\varepsilon$ at the mean
  energy, $-\texttt{w0gauss}(x, n_g)/\sigma$, the code's own smeared delta function. This is
  what `occupation_slope` does in `spinchi0.py`, without the $w_k$. In an antiferromagnet
  the two channels have the same eigenvalues, so every pair $(n, n)$ at $\mathbf q = \mathbf
  0$ takes this branch. For step occupations $df/d\varepsilon = 0$.
- **Fixed number against fixed level.** $\partial N/\partial\theta_i = \sum_\alpha f'_\alpha
  \langle\alpha|V_i|\alpha\rangle = 0$, because $V_i$ has no element inside a spin channel,
  and inside a degenerate up-down multiplet its trace is zero. So the level moves at second
  order, $\mathcal F(N) = \Omega(\mu) + \mu N$ is stationary in $\mu$, and the two second
  derivatives are equal. The finite differences agree: at an angle of 0.02, $-0.016737561$
  at fixed $\mu$ and $-0.016737679$ at fixed $N$, against $-0.016739801$ from the formula.
- **The internal energy $\sum f\varepsilon$ is wrong, and by a lot.** Its mixed second
  difference converges to another number (table below).
- Methfessel-Paxton and cold smearing have $df/d\varepsilon$ of both signs (`w0gauss` goes
  down to $-0.046$ and $-0.094$). The formula needs no sign, so nothing changes.
- **The level and the width are the run's.** $\mu$ = `SCFResult.fermi_energy`, $\sigma$ =
  `system.degauss`, $n_g$ = `smearing_order(system.smearing)`. The model has the run's
  eigenvalues inside the frozen window on the mesh, so its occupations are the run's. This
  is checked, see "The acceptance numbers". On an interpolated mesh (`kmesh=`) the level is
  found again at the model's electron count.

The numbers of `check_supercell.py` (a random model of three atoms with 3, 2 and 2 orbitals,
complex $H(\mathbf R)$, a $3\times2\times2$ mesh; "error" is the mixed second difference of
$\mathcal F$ at fixed $N$ minus the formula, for angles 0.08, 0.04, 0.02):

| case | pair | formula | errors | ratios | internal energy at 0.02 | formula without $df/d\varepsilon$ |
|---|---|---|---|---|---|---|
| insulator, steps | $J_{01}(0,0,0)$ | $-0.004241099$ | 1.78e-5, 4.46e-6, 1.12e-6 | 3.99, 4.00 | same as free | same |
| insulator, steps | $J_{10}(2,1,1)$ | $+0.006132795$ | $-$1.38e-5, $-$3.45e-6, $-$8.64e-7 | 4.00, 4.00 | same as free | same |
| metal, Gaussian | $J_{01}(0,0,0)$ | $-0.016739801$ | 3.39e-5, 8.49e-6, 2.12e-6 | 4.00, 4.00 | $-0.019976142$ | same |
| metal, Methfessel-Paxton | $J_{00}(1,0,0)$ | $-0.017467224$ | 3.11e-5, 7.77e-6, 1.94e-6 | 4.00, 4.00 | $-0.019468464$ | same |
| metal, cold | $J_{01}(1,1,0)$ | $-0.002636280$ | 5.08e-6, 1.27e-6, 3.18e-7 | 4.00, 4.00 | $-0.003862910$ | same |
| metal, Fermi-Dirac | $J_{01}(0,0,0)$ | $-0.014316065$ | 3.03e-5, 7.58e-6, 1.89e-6 | 4.00, 4.00 | $-0.016804150$ | same |
| equal channels, Gaussian | $J_{00}(1,0,0)$ | $+0.015813616$ | $-$5.15e-5, $-$1.29e-5, $-$3.22e-6 | 4.00, 4.00 | $+0.031473573$ | $-0.004895273$ |
| equal channels, cold | $J_{01}(0,0,0)$ | $-0.010769596$ | 3.77e-5, 9.45e-6, 2.36e-6 | 3.99, 4.00 | $-0.024016438$ | $+0.005346762$ |

"Equal channels" is a model whose down channel is the up channel with two atoms exchanged,
so that every eigenvalue is in both channels, as in an antiferromagnet. There the formula
without the $df/d\varepsilon$ branch has the wrong sign, so the test of that branch can fail.
For $J_{00}(1,0,0)$ of the insulator with a Gaussian smearing, the Richardson value
$[4D(\theta/2) - D(\theta)]/3$ is $-0.020480573$ against $-0.020480577$ from the formula.

## 3. The two-site model

One orbital per site, $H^\uparrow = \begin{pmatrix}-\Delta/2 & -t\\ -t & -\Delta/2\end{pmatrix}$,
$H^\downarrow = H^\uparrow + \Delta$, both up states filled ($\Delta > 2t$). The eigenvectors
are $(1,\pm1)/\sqrt2$ in both channels, with $\varepsilon^\uparrow = -\Delta/2 \mp t$ and
$\varepsilon^\downarrow = +\Delta/2 \mp t$. $\Delta_1 = -\Delta\,P_1$, $\Delta_2 = -\Delta\,P_2$,
and $f_n - f_m = 1$. The four terms of $\sum F\,\langle n|\Delta_1|m\rangle\langle m|\Delta_2|
n\rangle$ are

$$
2\cdot\frac{\Delta^2/4}{-\Delta} \;+\; \frac{-\Delta^2/4}{-\Delta - 2t} \;+\;
\frac{-\Delta^2/4}{-\Delta + 2t} \;=\; -\frac\Delta2 + \frac{\Delta^3}{2(\Delta^2 - 4t^2)}
\;=\; \frac{2\Delta t^2}{\Delta^2 - 4t^2},
$$

so $J = -\tfrac12\cdot$ this $= -\Delta t^2/(\Delta^2 - 4t^2)$ per pair counted once, and
$-0.0574162679$ for $\Delta = 3$, $t = 0.4$. The exact levels of the pair with an angle
$\gamma$ between the moments are $\pm\sqrt{a \pm \Delta t\cos(\gamma/2)}$, $a = \Delta^2/4 +
t^2$, so the energy of the two electrons is

$$
E(\gamma) = -\sqrt{a + \Delta t\cos(\gamma/2)} - \sqrt{a - \Delta t\cos(\gamma/2)}, \qquad
\frac{d^2E}{d\gamma^2}\Big|_0 = -\frac{\Delta t^2}{\Delta^2 - 4t^2},
$$

which is $J$ for $E = -J\cos\gamma$. `check_two_site.py` gives the same number four ways:

| route | value |
|---|---|
| closed form | $-0.0574162679$ |
| state sum with $-1/2$ | $-0.0574162679$ |
| $(1/2\pi)\,\mathrm{Im}\int$ with retarded $G$, 200-point contour | $-0.0574162679$ |
| $d^2E/d\gamma^2$ of the $4\times4$ matrix, steps 0.2 to 0.025 | errors 2.5e-4, 6.2e-5, 1.6e-5, 3.9e-6 |

**The theorem against a mapping.** $E(\pi) - E(0) = \Delta - \sqrt{\Delta^2 + 4t^2} =
-0.1048349393$, and $2J = -0.1148325359$. The ratio is $0.912938$, so the energy difference
is 8.71 per cent below $2J$ (the plan says 9). To leading order the ratio is $1 - 5t^2/
\Delta^2 = 0.9111$.

**The antiferromagnetic reference.** $H^\uparrow = \begin{pmatrix}-\Delta/2 & -t\\ -t &
+\Delta/2\end{pmatrix}$, $H^\downarrow$ with the diagonal reversed, the lower state of each
channel filled, $s = (+1, -1)$. Then $\gamma = \pi + \theta_1 - \theta_2$ and
$d^2E/d\gamma^2|_\pi = (\Delta t)^2/(8a^{3/2})$, so $J = -(\Delta t)^2/(8a^{3/2}) =
-0.0481112833$. The state sum as it stands is $+0.0481112833$, and times $s_1s_2$ it is the
right number. So one model has three values of $J$: $-0.0574$ from the theorem at the
ferromagnetic state, $-0.0481$ at the antiferromagnetic state, and $-0.0524$ from $[E(\pi) -
E(0)]/2$. The two references differ by 18 per cent of the mapping value, and their mean is
0.7 per cent from it. This is the size to expect when Stage 5 is compared with Stage 3.

## 4. The supercell check

It is the check of the plan, written so that it shares only the arrays of the model with the
formula. `model.py` (`supercell`, `turned`, `mixed_second_difference`, `free_energy`) is the
reference implementation for the test file.

- **The supercell.** $N = N_1N_2N_3$ cells, basis $(\mathbf R, m)$ in the raw indices of the
  Wannier result. For each channel, $H^\sigma_{\rm sc}[(\mathbf R_1,m),(\mathbf R_2,n)] =
  \sum H^\sigma_{mn}(\mathbf R)/\texttt{degeneracy}(\mathbf R)$ over the `rvectors` with
  $\mathbf R \equiv \mathbf R_2 - \mathbf R_1$ modulo the mesh. It is built from
  `hoppings`, `rvectors` and `degeneracy` in real space, with no k-point and no eigenvector
  of $H(\mathbf k)$.
- **A site.** Atom $a$ in the cell $\mathbf R$ is the index set $\{(\mathbf R - \mathbf t_m,
  m) : \texttt{function\_atoms}[m] = a\}$. The test reads `function_cells` itself and does
  not call the home-gauge code, so a wrong sign of $D(\mathbf k)$ fails.
- **The turn.** With `b` the block of $(H^\uparrow_{\rm sc} - H^\downarrow_{\rm sc})/2$ on the
  index set, the spinor matrix $\mathrm{diag}(H^\uparrow_{\rm sc}, H^\downarrow_{\rm sc})$
  gets $(\cos\theta - 1)\,$`b` on the up-up block, minus that on the down-down block, and
  $\sin\theta\,$`b` on both up-down blocks.
- **The energy.** `np.linalg.eigvalsh` of the $2N n_w$ matrix, then $\mathcal F = \sum f
  \varepsilon + \sigma\sum w_1$ at the electron number of the reference, with the level
  found by a bisection written in the test. The only shared code is `wgauss` and `w1gauss`.
  One case writes Fermi-Dirac out by hand in the test, so that it shares nothing.
- **The difference.** $D(\theta) = [\mathcal F(\theta,\theta) - \mathcal F(\theta,-\theta) -
  \mathcal F(-\theta,\theta) + \mathcal F(-\theta,-\theta)]/4\theta^2$, and $X_{ab}(\mathbf R)
  = -D$. With $\theta$ = 0.08, 0.04, 0.02 the test asserts that the two error ratios are
  within 0.1 of 4, and that the Richardson value $[4D(\theta/2) - D(\theta)]/3$ is within
  $10^{-7}$ of the formula in units where $|J| \sim 10^{-2}$.
- **The cases**: the eight rows of the table of "Smearing", with pairs that have $a \neq b$,
  different orbital counts on $a$ and $b$, $\mathbf R \neq \mathbf 0$, and a mesh whose three
  divisions differ. $J_{01}(1,1,0)$ and $J_{10}(2,1,1)$ are different numbers in a generic
  complex model, so $\mathbf R \to -\mathbf R$ without $a \leftrightarrow b$ fails.
- **On the real FeO hoppings** the same test runs in the harness: $2\times64\times18 = 2304$
  states, 85 MB for the dense matrix, twelve diagonalizations per pair.

What it fixes: the prefactor, the sign of the second derivative, the index order, the
$df/d\varepsilon$ branch, the home gauge. What it cannot see: the basis, the mesh, and the
factor $s_as_b$, which multiplies both sides.

## 5. The $\chi_0$ check

### Whether it is feasible as the plan writes it

Read in `tddft/spinchi0.py` (`require_a_transverse_regime`, `transverse_response`,
`hubbard_pairs`) and `tddft/spinkernel.py`.

- **Regimes that `transverse_response` takes**: `nspin = 2` on a norm-conserving or an
  ultrasoft dataset; a spinor run with its moment along $z$ (norm-conserving, no $U$, no
  field); a uniform `B_field`; the simplified $U$ (`lda_plus_u_kind = 0`), through one
  channel $|\phi_a\rangle\langle\phi_c|$ per entry of each correlated block.
- **Refused**: PAW, a spiral, spin-orbit coupling, `nosource`, the full $U$ with a $J$,
  `Hubbard_beta`, a tensor-moment constraint, a constrained moment, a per-atom field, a
  meta-GGA, and a reduced k-set. The k-set must be the whole grid (`nosym` and `noinv`), and
  $\mathbf q$ a difference of two k-points.
- **FeO of Stage 1** is ultrasoft, `nspin = 2`, $U$ on Fe 3d with `atomic` projectors and no
  $J$. The guards admit it (assert `hubbard_coefficients["kind"] == 0` first). **The
  combination was never run**: the Hubbard channel has its test on a norm-conserving cell
  (`tests/regression/test_magnon_regimes.py`, Goldstone residual 0.0047 with the channel and
  0.197 without), and `tests/regression/test_ultrasoft_magnon.py` has no $U$. So the first
  number of this check is `goldstone_residual(chi, calculation, density, ns=scf.ns)` on FeO.
  The gate is 0.02. Above it, the check is not read and the failure is recorded with its
  `nbnd` and `ecut_response`.
- **"Site weights"** exist in the code as the integration regions of the site moments:
  `Calculation.local_regions()`, built by `build_local_regions` of `scf/locals.py`. The
  weight of atom $a$ is 1 inside $r_m$ and falls linearly to 0 at $1.2\,r_m$, the spheres are
  disjoint, and the default $r_m$ is 0.99 times half the nearest-neighbour distance over 1.2
  (1.69 bohr for Fe in FeO). The weights do not sum to one: the interstitial belongs to no
  atom. `transverse_response` has no site argument. The weight enters after it, in the
  vectors that $X_0$ is contracted with. Nothing in the code builds these vectors today.

### The quantity, with its normalization

`transverse_response` returns $X_0(G,G') = (2/\Omega)\,N_k^{-1}\sum_{\mathbf k}\sum_{nm}F\,
\overline{M_G}\,M_{G'}$ with $M_G = \langle\psi^\uparrow_{n\mathbf k}|e^{-i(\mathbf q+\mathbf
G)\cdot\mathbf r}|\psi^\downarrow_{m,\mathbf k+\mathbf q}\rangle$, states normalized on the
cell. The site field of atom $a$ at $\mathbf q$ is $\sum_{\mathbf R}e^{-i\mathbf q\cdot\mathbf
R}B_a(\mathbf r - \mathbf R)$ with $B_a = w_a B_{xc}$, the same Bloch sum as
$\Delta_{a\mathbf R}$ above. Its expansion in $e^{-i(\mathbf q+\mathbf G)\cdot\mathbf r}$ has
the coefficients

$$
\beta_a(\mathbf G) = \frac{1}{N_{\rm grid}}\sum_{\mathbf r} w_a(\mathbf r)\,B_{xc}(\mathbf r)\,
e^{+i\,\mathbf q\cdot(\boldsymbol\tau_a + \mathbf d_a(\mathbf r))}\,e^{+i\,\mathbf G\cdot\mathbf r},
$$

with $\mathbf d_a(\mathbf r)$ the minimum-image vector from the atom to the grid point (the
weight is zero beyond $1.2\,r_m$, so it is unique), and $\boldsymbol\tau_a$ the position of
the structure as stored, not wrapped into the cell: it defines the home cell of the atom on
both routes. In NumPy it is `conj(fftn(conj(u))/N)` read at `sphere.miller % grid` of the
dense grid, as `goldstone_residual` reads its fields, with $u = w_aB_{xc}e^{i\mathbf q\cdot(\boldsymbol\tau_a+\mathbf d_a)}$,
$B_{xc}$ from `exchange_field` on the dense grid. Under a $U$ the vector has the entries of
the Hubbard channel after the sphere's: `hubbard_field` on the pairs of the slot of atom $a$
and zero on the other slots, with no extra phase, because the atomic wavefunctions carry
$e^{-i(\mathbf k+\mathbf G)\cdot\boldsymbol\tau}$ (`pseudo/atomic.py`), which is the Bloch sum
$\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}$ of an orbital at its own position.
arXiv:2507.11374 adds the same term to its site vertex (its Eqs. B9 and B11).

Since $\Delta = 2B$, $-\tfrac{1}{2N_k}\sum F\,T^a\overline{T^b}$ becomes $-\tfrac{2}{N_k}\sum F\,
\langle n|B^{\mathbf q}_a|m\rangle\overline{\langle n|B^{\mathbf q}_b|m\rangle}$, and with
$\langle n|B_a^{\mathbf q}|m\rangle = \sum_G\beta_a(G)M_G$:

$$
\boxed{\;J^\chi_{ab}(\mathbf q) = -\,s_as_b\;\Omega\;\overline{\beta_a^\dagger\,X_0(\mathbf q, 0)\,\beta_b}\;}
\qquad\text{(Ry, pairs once),}
$$

with $\beta^\dagger X\beta = \sum_{GG'}\overline{\beta_a(G)}X(G,G')\beta_b(G')$ and $\Omega$
the cell volume. The same result follows from the code's own identity: `goldstone_residual`
states $X_0B = m$ in these coefficients, so the row sum over a complete field is
$-\Omega\,\beta_a^\dagger m = -\int w_aB_{xc}m\,d^3r$ (plus the Hubbard term under a $U$),
which is the $-M_a$ of the closure identity of the model (next section). arXiv:2204.04169
has the same structure, $-2/\Omega_{\rm cell}$ times $B^\dagger K^{a\dagger}\chi K^bB$ with a
site kernel that depends on $\mathbf q$ (its Eqs. 38 and 41), and the pair convention
$-\tfrac12\sum_{RR'}$ (its Eq. 32), which is pairs once. Its plane-wave coefficients are
normalized differently from the code's, so the factor $-\Omega$ is taken from the code's
identity and not from the paper.

Two warnings for the implementer. The conjugation is invisible for $a = b$ and on a
$2\times2\times2$ mesh, where every phase is real, so it is fixed at a $4\times4\times4$
point with $a \neq b$. And the factor $s_as_b$ is on this route too.

### What is compared, and how it can fail

1. **Before any $J$**: the site energy $M_a$ on both routes. On the $\chi_0$ side it is
   $\int w_aB_{xc}m\,d^3r + \Omega\sum_{p\in a}$ `hubbard_field`$_p\,$`hubbard_moment`$_p$,
   and on the Wannier side $\tfrac12\mathrm{Tr}[\Delta_a(\rho^\uparrow-\rho^\downarrow)_{aa}]$.
   It needs no response and it says how different the two definitions of a site are.
2. **Then** $J'_{ab}(\mathbf q)$ for $a, b$ the two Fe, on every $\mathbf q$ of the mesh, with
   the self term removed on both routes (the mean over $\mathbf q$ of each diagonal entry).
   arXiv:2204.04169 removes it the same way (its Eq. 42). On a subset of the mesh the
   differences $J_{ab}(\mathbf q) - J_{ab}(\mathbf 0)$ are compared, which need no self term.
3. Both routes use the same k-mesh, so the k-sum is like for like. The sites are not: at
   $2\times2\times2$ the Wannier functions are periodic over two cells, where the weight in
   real space stays local. So the $2\times2\times2$ runs are for the gate, the site
   energies and the convergence of the $\chi_0$ side, and their Wannier side runs with its
   three bounds given by keyword at the values it measures. **The comparison of record is
   at $4\times4\times4$**, where the recipe was measured.
4. $J_{12}(\mathbf q)$ is compared as a complex number at a $4\times4\times4$ point. With
   the inversion of FeO it is a real number times a phase, so a missing conjugate and a
   wrong site phase both keep its modulus.

**This is a measurement and not an identity.** A weight in real space on $B_{xc}$ is not the
onsite block of an orbital basis, the $\chi_0$ route keeps `nbnd` bands where the model keeps
18, and the response sphere is cut at `ecut_response`. What the check can exclude is a
factor of 2, a sign, a transposition and a wrong pair convention in the whole route from the
SCF to $J$, because none of its machinery is in the Wannier route. The first tolerance is 20
per cent of $\max_{\mathbf q}|J'|$. It is replaced by a measured one after the convergence
runs: `nbnd` 30, 40, 60 and `ecut_response` 30, 45, 60 Ry, and one run with $r_m$ changed by
10 per cent. arXiv:2204.04169 reports that its values are converged without extra empty
bands, need a response cutoff near 1000 eV (73 Ry) for 5 per cent, and sit on a plateau in
the site radius around half the nearest-neighbour distance.

### If FeO with its $U$ does not pass the gate

In this order: the same check on FeO without $U$ (ultrasoft, the regime of
`test_ultrasoft_magnon.py`; the state is then another one, a metal or a small-gap state, so
it checks the route and not the Stage 1 state); then the one-atom norm-conserving
ferromagnet with a $U$ of `test_magnon_regimes.py`, where the Hubbard channel is measured;
then iron or nickel of the benchmarks without $U$, which the last item of the plan runs
anyway. The $\chi_0$ side is developed on the norm-conserving cell first in every case,
since its Goldstone residual is known there.

## 6. The acceptance numbers

The model rests on two assumptions that nothing inside it can see. Three numbers measure
them, and a fourth, which is free, measures the ligand handling.

### The band distance, per channel

- **On the mesh, occupied states.** The model must have the run's occupied states. For each
  k-point and channel, the eigenvalues of $H^\sigma(\mathbf k)$ below $E_F + 5\sigma$ are
  matched with `WannierFunctions.eigenvalues`, the states the model was built from, inside
  the outer window. A frozen state is in the model exactly, so the bound is $10^{-8}$ Ry.
  (Stage 4: the interpolation on the mesh reproduces the states to $8\times10^{-14}$ eV on
  the silicon magnet, and the states of the Wannier step are the SCF's to $3.8\times10^{-6}$
  Ry on FeO.) The electron count of the model must also equal the count of the run in the
  same bands to $10^{-6}$. Above either, the run is refused: the frozen window does not hold
  the occupied states.
- **Off the mesh.** `band_distance` ($\eta_2$ with $\nu = 2$ eV, `wannier/interpolation.py`)
  against a fixed-density solve at 12 random points, as in `run_onsite.py`. Bound: 0.03 eV,
  the bound of the Stage 4 slow file. Stage 4 measured 0.0135 eV (a1g state) and 0.0140 eV
  (ordered state) with the recommended recipe at $4\times4\times4$, and 0.087 eV with d and
  p alone, which this bound refuses.
- **What each one protects.** The sum uses the mesh points only, so the on-mesh number is
  the one that protects $X_{ab}(\mathbf q)$ itself. The off-mesh number is the Fourier cut of
  the mesh: it says whether the functions fit in the supercell, so whether the onsite block
  is the block of one atom and not of the atom with its images, and it protects `jq` between
  the mesh points and the `kmesh=` sum. It grows fast on a coarse mesh (the silicon magnet
  of Stage 4: 0.19 eV at $3\times3\times3$, 0.077 eV at $4\times4\times4$). **A
  $2\times2\times2$ mesh of FeO is far above 0.03 eV and is refused by default.** A run on
  such a mesh passes its bounds by keyword, and its bonds are not bonds of the crystal.

### The overlap of the two sets

$S_{mn}(\mathbf R) = \langle w^\uparrow_{m\mathbf 0}|S|w^\downarrow_{n\mathbf R}\rangle$, with
the overlap operator $S$ of an ultrasoft dataset.

- **It cannot be built from `u_matrix` and `amn`.** With $|w^\sigma_{n\mathbf k}\rangle =
  \sum_b|\psi^\sigma_{b\mathbf k}\rangle\,v^\sigma[k,b,n]$,
  $S(\mathbf k) = v^{\uparrow\dagger}(\mathbf k)\,O(\mathbf k)\,v^\downarrow(\mathbf k)$ needs
  $O_{bb'}(\mathbf k) = \langle\psi^\uparrow_{b\mathbf k}|S|\psi^\downarrow_{b'\mathbf k}\rangle$.
  The projections give $\langle\psi^\sigma|S|g\rangle$ only, and the path through the trial
  orbitals is exact only if the Wannier functions lie in the span of $g$. They do not.
- **How.** `PlaneWaveStates.overlap_with(other, k, k)` (`topology/states.py`) is $\langle
  u_k|S|u^{\rm other}_k\rangle$ with the augmentation term, for two sets on the same k-points.
  So `run_wannier` gets `keep_states: bool = False`, which keeps the `PlaneWaveStates` of the
  kept bands on the result (`states`, `repr=False`). `run_exchange` runs channel 0 and
  channel 1 with it, builds $O(\mathbf k)$, $S(\mathbf k)$, $S(\mathbf R) = N_k^{-1}\sum
  e^{-2\pi i\mathbf k\cdot\mathbf R}S(\mathbf k)$ in the home gauge, and drops the states.
  The new function is `spin_overlap(up, down)` in `defuqumat/wannier/exchange.py`.
- **The numbers.** Per function $1 - \mathrm{Re}\,S_{nn}(\mathbf 0)$ and the leak $1 -
  \sum_{\mathbf R n'}|S_{nn'}(\mathbf R)|^2$ (zero when the up function lies in the span of the
  down set). Per site, the number that is bounded:
  $d_S(a) = \lVert(S_{aa}(\mathbf 0) - 1)\,\Delta_a\rVert_F / \lVert\Delta_a\rVert_F$. The
  weight $\Delta_a$ is there because the Fe s functions are diffuse and carry a small
  exchange block; an unweighted norm would be set by them.
- **The bound** is set from FeO, since no value exists today. The rule: measure $d_S$ for
  the recommended recipe on both orbital states, and for two bases that must be refused (a
  minimization without the group, `num_iter = 200`, which Stage 4 says turns the channels
  apart, and d and p alone frozen in the gap). The bound is the geometric mean of the
  largest accepted and the smallest refused value, if they differ by more than 4. If they do
  not, the number does not separate a good basis from a bad one, and this is reported as a
  finding and the refusal is not built on it. The placeholder in the code until then is 0.05.

### The spin splitting outside the onsite blocks

In the home gauge, with $B = (\tilde H^\uparrow - \tilde H^\downarrow)/2$:

$$
n_{\rm off} = \Big[\sum_{(m,n,\mathbf R)\ \text{not on one site}}|B_{mn}(\mathbf R)|^2\Big]^{1/2}
\Big/ \Big[\sum_{a\in\text{sites}}\lVert B_{aa}(\mathbf 0)\rVert_F^2\Big]^{1/2},
$$

reported in two parts: the onsite blocks of the atoms that are not sites (the ligands), and
the elements between two atoms. The placeholder bound is 0.2, replaced by the same rule as
for $d_S$.

### The closure of the model, the fourth number

In the model, a rigid turn of every block costs nothing. With every block of $H^\uparrow -
H^\downarrow$ in place of $\Delta_b$, $\langle m|H^\uparrow - H^\downarrow|n\rangle =
(\varepsilon_n - \varepsilon_m)\langle m|n\rangle$ cancels the denominator, and closure over
the finite basis gives, exactly,

$$
\sum_{\beta\,\in\,\text{all blocks}} X_{a\beta}(\mathbf q = \mathbf 0) = -M_a, \qquad
M_a = \tfrac12\,\mathrm{Tr}\big[\Delta_a(\rho^\uparrow - \rho^\downarrow)_{aa}\big].
$$

Part D of `check_conventions.py`: $+0.6299508528$ on both sides, difference $10^{-16}$. The
code evaluates the left side in three parts (the sites, the ligand onsite blocks, the
elements between atoms) and reports each as a fraction of $-M_a$:

- their sum is 1 to $10^{-10}$, which is a guard on the implementation (it does not test
  the prefactor, which is on both sides);
- the fraction outside the sites is the part of the restoring torque of atom $a$ that the
  first pass leaves along $z$. It has a sign. In the random model, with a ligand block of
  0.2 and intersite splittings of 0.03 against onsite blocks of 3, the site blocks alone
  give 109.1 and 102.0 per cent of $-M_a$, so the rest is $-9.1$ and $-2.0$ per cent.

This number is energy weighted, where $n_{\rm off}$ is a norm. It is reported per atom and
has no bound in the first pass.

**A zero of FeO.** In the antiferromagnetic cell each O is an inversion centre that
exchanges Fe1 and Fe2, and the state is invariant under this inversion with the spins
flipped (both orbital states of Stage 1 seed the same orbital on both Fe). A p block is even
under inversion, so the onsite block of $H^\uparrow - H^\downarrow$ on O vanishes by symmetry.
What the code reports there is the noise between the two Wannier runs (Stage 4: $2\times
10^{-5}$ eV between Fe1 in one channel and Fe2 in the other), and it says nothing about the
ligand handling. The ferromagnetic state of FeO is the cell that measures it.

## 7. The API and the result object

Three layers, as for the Wannier functions.

```python
# defuqumat/wannier/exchange.py   (host NumPy, no plane wave)
def exchange_sum(h_up, h_dn, kpoints, divisions, blocks, fermi_energy, degauss, ngauss): ...
def spin_overlap(up, down): ...

# defuqumat/workflows/exchange.py
def exchange_from_wannier(up, down, *, fermi_energy, degauss, smearing, sites=None,
                          max_band_distance=0.03, max_overlap_distance=0.05,
                          max_offsite_splitting=0.2, min_moment=0.05,
                          direct_bands=None) -> ExchangeResult: ...
def run_exchange(system, pseudos, density, *, num_wann, projections, fermi_energy,
                 sites=None, divisions=None, num_bands=None, dis_win=None, dis_froz=None,
                 exclude_bands=None, symmetry=None, engine_options=None,
                 band_check_points=12, kmesh=None, becsum=(), ns=None, tau=None,
                 conv_thr=1e-10, k_batch="default", calculation=None,
                 max_band_distance=0.03, max_overlap_distance=0.05,
                 max_offsite_splitting=0.2, min_moment=0.05) -> ExchangeResult: ...

# defuqumat/calculator.py
def get_exchange(self, num_wann, projections, **options): ...
```

- `direct_bands` is the pair (points, energies) of a fixed-density solve off the mesh, for
  the band distance; `run_exchange` computes it at `band_check_points` random points with a
  seeded generator, and the points are on the result.
- `exchange_sum` takes arrays: $H^\sigma(\mathbf k)$ in the home gauge on the mesh, the index
  set of each site, the level and the smearing. It returns $X_{ab}(\mathbf q)$, the moments
  and the closure parts. The unit tests of the formula call it on synthetic models, with no
  Wannier object.
- `run_exchange` calls `run_wannier` twice (`spin = 0`, `spin = 1`) with the same
  projections, windows and options, `keep_states=True` and `engine_options` defaulting to
  `num_iter = 0, dis_num_iter = 0`, then the off-mesh bands, then `exchange_from_wannier`.
- `get_exchange` is one delegation: `run_exchange(self.system, self.pseudos, result.density,
  num_wann=..., projections=..., fermi_energy=result.fermi_energy, calculation=self.calculation,
  **self._call_options(run_exchange, result, options, exclude=SCF_ONLY_OPTIONS))`, after
  `self._ground_state("the exchange")`. No physics on the facade, nothing cached, nothing
  mutated. `becsum`, `ns` and `tau` reach `run_exchange` by name as they reach `run_wannier`.
  The method is not in `POOL_AWARE` and not in `SPIN_FLIP_AWARE`, so `run_exchange` calls
  `require_no_spin_flip` first.
- **`sites`**: the atoms that turn, 0-based. The default is every atom with functions whose
  $\lVert\Delta_a\rVert_2$ is above a tenth of the largest one. The others are ligands in the
  sense of the first pass. A user can pass a ligand as a site: its bonds are then in the
  table, and nothing is folded into the metal sites. Every function of a site turns, the Fe
  s functions with the d ones.

`ExchangeResult` (a frozen dataclass, Ry and bohr, with `*_ev` and `*_mev` properties):

- `sites`, `signs` ($s_a$), `moments` ($m_a$), `site_energy` ($M_a$), `self_term`.
- `divisions`, `grid` (the $N$ cells of the supercell), `jq_mesh` ($J'_{ab}(\mathbf q)$ on the
  mesh, Hermitian), `couplings` ($J_{ab}(\mathbf R)$ on `grid`, real, the self term removed),
  `imaginary` ($\max|\mathrm{Im}|$ before the real part).
- `bonds(rmax=None)`: one row per pair, `(a, b, R, vector, length, J)`, with the canonical
  member of $(a, b, \mathbf R)$ and $(b, a, -\mathbf R)$ as in `sublattice_exchange`, sorted by
  length. **The vector is the image of the bond nearest in length**, $\mathbf R + \mathbf T$
  minimizing $|\mathbf R + \mathbf T + \boldsymbol\tau_b - \boldsymbol\tau_a|$ over the
  supercell translations. A value whose nearest image is not unique is the sum over the tied
  images; it is given once per image, divided by their number, and flagged `folded`. The
  mesh does not resolve a bond longer than half the supercell.
- `shells(tol=1e-4)`: the bonds grouped by length, with the mean and the spread of $J$ in
  each group. A spread is how the orbital order split a shell. No group argument in the
  first pass: the bonds come out one by one, and the stars are the work of Stage 3.
- `jq(points)`: $J'_{ab}(\mathbf q) = \sum e^{2\pi i\mathbf q\cdot\mathbf R}J_{ab}(\mathbf R)$
  over the nearest images, exact on the mesh and a Fourier interpolation between its points.
  `along(path, n)` is `jq` on a path.
- `luttinger_tisza(divisions=None)`: the largest eigenvalue $\lambda_{\max}$ of $J'(\mathbf
  q)$ over the mesh (or a finer one through `jq`), its $\mathbf q$ and its eigenvector. The
  energy per cell of any flat spiral obeys $E - E_0 \geq -\tfrac{n_s}{2}\lambda_{\max}$ for
  $n_s$ sublattices. For one sublattice the bound is reached. **For several it is reached
  only if the eigenvector has the same modulus on every sublattice**, and the result says
  so in `is_exact`; otherwise $\mathbf q$ and $\lambda_{\max}$ are a bound and the ground
  state needs a minimization, which is not the work of this code. Since $J(\mathbf q) = S\,
  X(\mathbf q)\,S$ with $S = \mathrm{diag}(s_a)$, the eigenvalues are those of $X$ and the
  eigenvectors are in the language of the moments: the reference state is $u = (s_a)$ at
  $\mathbf q = \mathbf 0$. The result also gives `reference = s^T J'(0) s / n_s`, to be
  compared with $\lambda_{\max}$: a larger $\lambda_{\max}$ elsewhere says that the theorem
  finds the reference unstable.
- `orbital_resolved(a, b, R, contraction="symmetric", basis="wannier")`: an $n_a\times n_b$
  real table that sums to $J_{ab}(\mathbf R)$. The four orbital indices are $\mu\nu$ on $a$
  and $\kappa\lambda$ on $b$ in $T^a\overline{T^b} = [\overline{c^\uparrow_\mu}\Delta_a[\mu\nu]
  c^\downarrow_\nu]\,[\overline{c^\downarrow_\lambda}\Delta_b[\lambda\kappa]c^\uparrow_\kappa]$.
  `"up"` leaves open the indices of the up eigenvector, $(\mu, \kappa)$, and sums $\nu,
  \lambda$: this is the contraction of arXiv:1710.07533 (its Eq. A.3). `"down"` leaves open
  $(\nu, \lambda)$. `"symmetric"`, the default, is their mean, and does not depend on which
  channel is called up. `basis` is `"wannier"` (the functions as they are, with the labels of
  `OnsiteBlock`), `"delta"` (the eigenvectors of $\Delta_a$ on each atom), or a unitary per
  atom such as the one of `OnsiteBlock.rotated`. In the `"delta"` basis the three
  contractions are the same table. In the Wannier basis they are not: on the random model
  the `"up"` and `"down"` tables of one bond both sum to $+0.0106718024$ and differ by
  $1.3\times10^{-3}$ entry by entry. The result names the contraction and the basis on the
  table, and the docstring says that the resolution depends on both.
- The acceptance numbers and the bounds in force: `band_distance` (2,), `occupied_mismatch`,
  `overlap_distance` per site with the per-function arrays, `offsite_splitting` with its two
  parts, `closure` per site with its three parts, `ligands` (per atom that is not a site:
  $\lVert\Delta\rVert_2$, its moment, its share of the closure).
- `fermi_energy`, `degauss`, `smearing`, `nelec`.
- `write(path)`: the bonds as a text table, for the codes that solve the model.

The peak working set: two state sets, $2\,N_k\,n_{\rm solve}\,n_{pw}$ complex numbers plus
the projectors $N_k\,n_{pw}\,n_{kb}$ on an ultrasoft dataset (FeO at $4\times4\times4$: 64
k-points, 28 bands, about 760 plane waves, 52 projectors, so 44 MB of states and 40 MB of
projectors); the sum holds $T$, $n_{\rm site}N_kn_w^2$ complex per $\mathbf q$ (0.7 MB), and
on an interpolated $20^3$ mesh 83 MB, walked a block of k at a time above 1 GB. The dense
supercell of the check is $(2Nn_w)^2$ complex, 85 MB on FeO, and belongs to the tests.

## 8. The refusals

All in `require_an_exchange_regime(calculation)` of `workflows/exchange.py`, called by
`run_exchange` before any state is solved, in this order so that each reason is reachable
(the spiral and the coupling are both noncollinear):

| refused | where it is read | the reason given |
|---|---|---|
| a spin spiral | `calculation.spiral` | the two components live on two spheres, and `run_wannier` refuses it too; the theorem on a spiral is the turning-frame form |
| spin-orbit coupling | `system.lspinorb` | $H^\uparrow - H^\downarrow$ is then not an exchange field alone, and the result is a tensor with a Dzyaloshinskii-Moriya vector: the spinor form, the follow-up |
| a noncollinear reference, a spinor run included | `system.noncolin` | one spinor Wannier set has no two channels; the spinor form again |
| `nspin = 1` | `system.nspin` | no exchange field |
| a constrained moment with two Fermi levels | `fermi_energy is None` with a smearing | the constraint is a uniform field that does not turn with a site; its form needs the shifted denominators and is not built |
| a magnetic field, a constrained or penalized moment | `calculation.magnetic_field` | the same |
| `use_spinflip` | `require_no_spin_flip` | the channel symmetrisers of the Wannier step do not swap |
| `projections="auto"` or `"scdm"` | the argument | the functions need trial orbitals on atoms, the same in both channels; the automatic route is not measured here |
| fixed occupations where no single level separates the occupied from the empty states of both channels | the eigenvalues of the model | the same constraint field |
| a site with no moment | `min_moment` | $s_a$ is not defined |

Passed through untouched: everything `run_wannier` refuses (`gamma_only`, pools through the
facade). A PAW dataset and the full $U$ with a $J$ run: $\Delta_a$ holds whatever is in
$H^\uparrow - H^\downarrow$, and $S$ has the augmentation term. They are not measured in this
stage, and the record says so.

**A basis above the bounds** is `ExchangeBasisError` (a `ValueError`), raised by
`exchange_from_wannier` after the three numbers and before the sum. The message gives the
three numbers, the three bounds, and which one failed. There is no flag that skips it: a
user who accepts a worse basis raises the bound by its keyword, and the result records the
bounds in force. Also raised there: the occupied states of the model are not the run's, the
two sets do not share their trial orbitals, their mesh or their lattice, and $\max|
\mathrm{Im}J|$ above $10^{-6}\max|J|$. `exchange_from_wannier` on two sets without kept
states is refused, since the overlap cannot be measured.

Each refusal has a test that it fires. All of them fire before any state is solved, except
the basis one, which is tested on synthetic sets.

## 9. The order of the work

Each step ends with its checks green before the next one starts. Steps 1 and 2 need no SCF.

1. **The sum on arrays** (`wannier/exchange.py`: the home gauge, `exchange_sum`, the signs,
   the self term, the closure parts). Tests, fast, `tests/unit/test_exchange.py`:
   - the two-site model, $-0.0574162679$ at the ferromagnetic reference and $-0.0481112833$
     at the antiferromagnetic one, each against the curvature of the exact $E(\gamma)$
     written in the test;
   - the supercell difference of "The supercell check", eight cases;
   - $H(\mathbf R)$ of `wannier_hamiltonian` by an eigenvector, and the home gauge with
     `function_cells` not zero;
   - the closure identity to $10^{-10}$, and $\max|\mathrm{Im}J|$ below $10^{-12}$ on a real
     model;
   - the guards shown to fire: without $s_as_b$ the antiferromagnetic two-site number has
     the wrong sign; without the $df/d\varepsilon$ branch the equal-channel case has the
     wrong sign; with the transposed $H(\mathbf R)$ the eigenvector test fails by 2; the
     internal energy in place of the free energy misses by $3.2\times10^{-3}$ on the Gaussian
     metal, where the free energy is within $2\times10^{-6}$ (5 to 130 per cent over the
     smeared cases of the table).
2. **The result object** (bonds, `jq`, the path, Luttinger-Tisza, the orbital tables).
   Tests: the spiral energy of part C at a generic $\mathbf q$ with $a\neq b$, with the
   conjugate phase shown to fail; the contractions sum to $J$ and agree in the `"delta"`
   basis; the bonds are `sublattice_exchange`'s canonical members; a nearest-neighbour model
   whose $J(\mathbf q)$ is known in closed form; a two-sublattice model whose eigenvector has
   unequal moduli, for `is_exact = False`. After Stage 3 is merged: the energy of a spiral
   from this result against the design row of `energy_mapping` times the couplings.
3. **The plane-wave side** (`keep_states`, `spin_overlap`, the acceptance numbers,
   `exchange_from_wannier`, `run_exchange`, the refusals, `get_exchange`). Tests, fast: every
   refusal fires; the facade test; and `spin_overlap` on silicon at `nspin = 2` with no
   moment, where the two channels are the same states up to the rotation the eigensolver
   leaves inside each multiplet. $S(\mathbf R)$ must be the identity to the threshold of
   the solve, with projections on sites in other cells. A set against itself could not fail
   on the band indexing between the channels or on rule D4, and this case can. The first run on a magnet is
   the slow file of step 4.
4. **FeO** (D22, the protocol below). The three numbers on both orbital states, the two
   bases that must be refused, the bounds set by the rule of "The acceptance numbers", the
   supercell difference on the real hoppings for two bonds, the bonds table.
5. **The $\chi_0$ check**: the site vectors on the norm-conserving cell with a $U$, with the
   row sum against $-\int w_aB_{xc}m$ as their test; then FeO at $2\times2\times2$, the gate,
   the site energies, $J'_{ab}(\mathbf q)$, the convergence runs; then four points of the
   $4\times4\times4$ mesh.
6. **The mapping**: FeO ferromagnetic and antiferromagnetic in the same orbital solution,
   the moments of both, and the combination that two states fix. In the four-atom cell with
   unit vectors and pairs once, $E_{\rm FM} - E_{\rm AF} = -6J_1 - 6J_2$ per Fe when the
   twelve first neighbours share one $J_1$; with the shell split by the trigonal state it is
   the sum over the six antiparallel first neighbours and the six second neighbours. The
   theorem is run on both states. Expect the two references to differ, as in the two-site
   model.
7. **A metal** (iron or nickel of `benchmarks/`, without $U$): `kmesh=`, the interpolation
   of $H^\sigma(\mathbf k)$ with `ws_shifts` and the level found again; the test is that the
   interpolated sum on the Wannier mesh is the direct one to $10^{-10}$. Then $J$ of the
   first three shells against the mesh ($8^3$ to $20^3$) and the smearing.
8. **The record and the deliverables**: the `PLAN.md` section with every number above, the
   README row (the `QE` and `Elk` ticks read by the `reference-source` agent on Sonnet; the
   expectation is that neither has it), the guide section with an executed snippet built
   with `Calculator.from_keywords` and its Limits, the notebook, and the timing statement
   (the cost is the two Wannier runs). `trap-check` before each commit. A Fable agent reads
   the code of steps 1 to 3 and the test bounds, given the files and not this note.

The traps of this stage, by name from `CLAUDE.md`: free against internal energy (step 1);
index order in a transposed pair ($H(\mathbf R)$, $\mathbf R\to-\mathbf R$, the conjugate of
the $\chi_0$ contraction); an identity with the same factor on both sides (the closure, the
supercell difference and $s_as_b$); a quantity that symmetry forces to zero (the O block of
antiferromagnetic FeO, $\mathrm{Im}\,J$); a null that cannot be told from a pass (the
Luttinger-Tisza phase at a symmetric $\mathbf q$, the conjugation on a $2\times2\times2$
mesh); a caller-built k-set is a `for_spin` boundary (the off-mesh bands of step 3).

### The FeO protocol

The cell is `feo()` of `notes/spin-orbital/stage1/feo_common.py`: ultrasoft, $U = 4.3$ eV,
30 and 240 Ry, smearing 0.01 Ry. The functions are the recipe of Stage 4: Fe s and d, O p,
18 per channel, `num_bands = 24`, the outer window from $E_F - 15$ eV, frozen to $E_F + 2$
eV, every site at its nearest image, projection only. Everything runs through `slot.sh`,
one thread per run. The times are from the Stage 4 logs (a Wannier run of one channel at
$4\times4\times4$ takes 27 to 31 s, the symmetric SCF 21 s, the SCF of the ordered state 129
s under its group and 335 s under `nosym`); the $\chi_0$ times are estimates from the size
of the sums and were not measured.

| run | state, mesh | what it gives | slot-minutes |
|---|---|---|---|
| A | a1g state under its group, $4^3$ | the three numbers, the closure, the bonds, the two Fe-Fe shells | 3 |
| B | ordered state under its 4 operations, $4^3$ | the same, and the split of the shells | 5 |
| C | A and B with `num_iter = 200`, `symmetry=False`; and with d and p frozen to $E_F + 0.5$ eV | the two bases that must be refused, for the bounds | 10 |
| D | A's hoppings | the supercell difference on two bonds (24 diagonalizations of 2304) | 5 |
| E | ferromagnetic state, same orbital seeds, $4^3$ | the ligand share (not zero by symmetry there), the second reference, the energy for the mapping | 15 |
| F | a1g state, `nosym` and `noinv`, $2^3$, `nbnd = 40`, `ecut_response = 60` | the gate, the site energies, $J'_{ab}(\mathbf q)$ at the 8 points on both routes (the Wannier side with its bounds by keyword: a development number) | 20 |
| G | F at `nbnd` 30 and 60, `ecut_response` 30 and 45, one other radius | the tolerance of the comparison | 40 |
| H | a1g state, `nosym` and `noinv`, $4^3$, four $\mathbf q$ | the comparison of record, on the mesh where the recipe was measured; the conjugation | 60 |

About 160 slot-minutes, and three slots at a time make it one hour of wall time. Run H is
the heavy one: a response sphere of 60 Ry has about 2150 vectors in this cell (74 MB for
$X_0$), and one $\mathbf q$ at 64 k-points and 40 bands is about $5\times10^{11}$ complex
multiplications. Nothing here is a slow test run through pytest. The slow files this stage
adds are listed for the user: `tests/regression/test_exchange_feo.py` (runs A and D) and
`tests/regression/test_exchange_chi0.py` (run F for the gate and the site energies, with the
bounds of the Wannier side given by keyword).

## What is not settled

- **No number of FeO exists.** $d_S$, $n_{\rm off}$ and the closure were never measured, at
  any mesh, so their bounds are placeholders with a rule. If the up and the down d functions of FeO
  overlap poorly, the first assumption fails on the stand-in cell, and the form to try next
  is a vertex with $S$ in it; this note does not design it.
- **Ultrasoft with a $U$ in `transverse_response`** is admitted and not measured. The gate
  of "The $\chi_0$ check" is its first measurement.
- **The recipe of Stage 4 is the author's account**, and its review is still running. The
  design depends on three of its statements: projection only keeps the two channels on the
  same trial orbitals; Fe s is needed for the frozen window; the trial sites at the nearest
  images. If the review changes one, "The acceptance numbers" and the protocol change with
  it. The plan's Stage 5 says d and p; this design follows Stage 4 and adds Fe s.
- **The fixed-occupation insulator** is accepted only when one level separates the occupied
  from the empty states of both channels. The constrained metal (two Fermi levels) is
  refused, and its form (the energy denominators shifted by the constraint field, which
  stays along $z$) is written above and not built.
- **The sign printed in arXiv:2009.01910** is opposite to the one computed here. We read its
  Eq. (19) in the PDF, and did not trace the convention that would reconcile the two.
- **The symmetry argument for the O block of FeO** is a derivation. The measured
  $\lVert\Delta_{\rm O}\rVert$ of runs A and B confirms it or not.
- **The estimates of the $\chi_0$ cost** are flop counts, and no run was timed.
