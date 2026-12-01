# The transport of a spiral state from q to q'

Stage 6 of `plans/spin-orbital-model.md` carries a converged spiral state from a wavevector
$\mathbf q$ to a wavevector $\mathbf q'$ with the atomic moments held rigid. In which frame
is each object of the state stored, and which phase does each one take? This note derives
the answer from the code, checks it with runs that could have failed, and then compares it
with the paragraph "The transport of a spiral state" of the plan.

The answer is short. The density is stored in the turning frame, and a rigid atom carries
$e^{+i\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a)}$ in its transverse pair. `becsum` and
`ns` are laboratory values of the atom at its stored position, and their transverse part
carries $e^{-i\mathbf q\cdot\boldsymbol\tau_a}$. The transport multiplies the first by
$e^{+i\,\delta\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a)}$ around each atom and the second
by $e^{-i\,\delta\mathbf q\cdot\boldsymbol\tau_a}$, with $\delta\mathbf q=\mathbf q'-\mathbf
q$. The charge, $m_z$ and the spin-diagonal blocks do not change. The paragraph of the plan
has the right phases. Its test cell is the wrong one, and three points are missing in it,
see "The paragraph of the plan".

Nothing under `defuqumat/` or `tests/` was changed. The scripts and their logs are in
`notes/spin-orbital/stage6/transport_checks/`. All line numbers are those of commit
`b6bfec66`.

## The two frames, from the spinor

The up component of a spiral state lives on the sphere $\mathbf k+\mathbf q/2$ and the down
component on $\mathbf k-\mathbf q/2$. This is `spiral_kpoints`, which builds the doubled
list "k + q/2 then k - q/2" (`system/spiral.py:97`), and the projector of the up component
is the row `ik` and the one of the down component the row `ik + nk`
(`scf/density.py:672`). The stored coefficients are the periodic parts $U_\uparrow$,
$U_\downarrow$, so the laboratory spinor is

$$
\psi_\uparrow(\mathbf r)=U_\uparrow(\mathbf r)\,e^{i(\mathbf k+\mathbf q/2)\cdot\mathbf r},
\qquad
\psi_\downarrow(\mathbf r)=U_\downarrow(\mathbf r)\,e^{i(\mathbf k-\mathbf q/2)\cdot\mathbf r}.
$$

The density is built from the periodic parts. Its transverse pair is `cross = conj(up) *
down`, with $m_x=2\,{\rm Re}$ and $m_y=2\,{\rm Im}$ of it (`scf/density.py:570`). So the
stored field is

$$
m'_+(\mathbf r)\equiv\rho_1+i\rho_2=2\,U_\uparrow^*U_\downarrow ,
\qquad
m_+(\mathbf r)=2\,\psi_\uparrow^*\psi_\downarrow=m'_+(\mathbf r)\,e^{-i\mathbf q\cdot\mathbf r},
$$

meaning that the density of a spiral is in the frame that turns with $\mathbf q$, the
turning frame, and the laboratory pair is the stored one times $e^{-i\mathbf q\cdot\mathbf
r}$. The charge $\rho_0$ and $m_z=\rho_3$ are the same in both frames.
`unfold_spiral_density` uses the same relation to lay a commensurate spiral on its
supercell (`workflows/spiral.py:938`), and that route is checked against supercell runs.

The site objects are built from projections on functions centred on the atom. The
structure factor of a projector is `exp(-1j * (k + G) . tau)`, with $\mathbf k$ inside
(`pseudo/projectors.py:688`), and the atomic orbitals of DFT+U go through the same function
(`pseudo/atomic.py:218`). So a projection is the laboratory overlap with the function of the
atom at its stored position $\boldsymbol\tau_a$,

$$
p_{\sigma i}=\langle\beta_i^a|\psi_\sigma\rangle
=\int\beta_i^*(\mathbf r-\boldsymbol\tau_a)\,\psi_\sigma(\mathbf r)\,d^3r .
$$

Let us write the turning-frame spinor as $\chi_\sigma=U_\sigma e^{i\mathbf k\cdot\mathbf
r}$, so that $\psi_{\uparrow}=e^{+i\mathbf q\cdot\mathbf r/2}\chi_\uparrow$ and
$\psi_{\downarrow}=e^{-i\mathbf q\cdot\mathbf r/2}\chi_\downarrow$. For a function that is
narrow around $\boldsymbol\tau_a$ this gives $p_\uparrow\simeq e^{+i\mathbf
q\cdot\boldsymbol\tau_a/2}p'_\uparrow$ and $p_\downarrow\simeq e^{-i\mathbf
q\cdot\boldsymbol\tau_a/2}p'_\downarrow$, with $p'$ the projections of $\chi$. The
spin-flip product is then

$$
p_{\uparrow i}^*\,p_{\downarrow j}\simeq e^{-i\mathbf q\cdot\boldsymbol\tau_a}\,
p'^{\,*}_{\uparrow i}\,p'_{\downarrow j},
$$

meaning that every site object that pairs an up projection with a down projection is the
laboratory value at the atom, and it carries $e^{-i\mathbf q\cdot\boldsymbol\tau_a}$ against
the turning frame. The sign comes from the structure factor and from which component sits
at $+\mathbf q/2$, not from a docstring.

## Which stored component is the spin-flip product

`becsum` is not stored as spin blocks. The sum over bands gives the spinor matrix
`B[n, i, s, j, t]` $=\sum w\,p_{si}^*\,p_{tj}$ (`scf/density.py:692`), and
`becsum_transform` contracts it with the Pauli matrices and takes the real part
(`pseudo/spinorbit.py:677`, `:690`, the table `_PAULI` at `:568`). With $\sigma_y=[[0,-i],
[i,0]]$ this gives

$$
M_{+,ij}\equiv b_{1,ij}+i\,b_{2,ij}=B_{\uparrow i,\downarrow j}+B_{\uparrow j,\downarrow i},
$$

meaning that the two stored real components $b_1$, $b_2$ of an atom are the real and the
imaginary part of the symmetrized up-down block, twice. This is the complex matrix that
`_addusdens_spiral` forms as `jax.lax.complex(b[1], b[2])` and contracts with the displaced
table (`scf/driver.py:1251`). There is no second block to conjugate: the down-up block is
the conjugate transpose and is not stored.

`ns` of a spinor run keeps the four spin pairs. The einsum is
`"kb,kbnsa,kbntc->stnac"` on `conj(block), block` and the pair index is `2 s + t`
(`hubbard/occupations.py:126`), so

$$
{\tt ns[1]}_{m m'}=\sum w\,p_{\uparrow m}^*\,p_{\downarrow m'},\qquad
{\tt ns[2]}_{m m'}=\sum w\,p_{\downarrow m}^*\,p_{\uparrow m'}=({\tt ns[1]}^\dagger)_{m m'} ,
$$

with ${\tt ns[0]}$ and ${\tt ns[3]}$ the up-up and down-down blocks. The names in
`spinor_ns_components` (`du` for index 1, `hubbard/occupations.py:565`) follow the density
matrix $\rho_{s_2 s_1}$ and read the other way round, so we use the index. `ns[1]` is
$m_+/2$ of the shell (`spinor_ns_from_components`, `hubbard/occupations.py:585`), the same
product $p_\uparrow^*p_\downarrow$ as $M_+$ and as $m'_+$.

## A rigid moment in each object

Take an atom whose moment has one direction in the laboratory inside the atom. In the cell
at $\mathbf R$ the laboratory pair near the atom is $m_+=|m(\mathbf d)|\,e^{i\varphi_a(\mathbf
R)}$ with $\mathbf d=\mathbf r-\boldsymbol\tau_a-\mathbf R$. The turning-frame field is
periodic, so $\varphi_a(\mathbf R)=\varphi'_a-\mathbf q\cdot(\boldsymbol\tau_a+\mathbf R)$
with one number $\varphi'_a$ per atom, and

$$
m'_+(\mathbf r)=|m(\mathbf d)|\,e^{i\varphi'_a}\,e^{+i\mathbf q\cdot\mathbf d},
\qquad
M_+^a,\ {\tt ns[1]}^a\ \propto\ e^{i(\varphi'_a-\mathbf q\cdot\boldsymbol\tau_a)} .
$$

$\varphi'_a$ is the angle of the turning-frame moment at the centre of the atom. It is the
angle that `angle2`, the `STARTING_MOMENTS` card, the atomic constraint and `site_moments`
name: the starting magnetization is laid on the turning-frame grid with the input
directions and no phase (`scf/driver.py:6751`, `:6771`), and the sphere integral of
$|m(\mathbf d)|e^{i\mathbf q\cdot\mathbf d}$ over a symmetric region has the phase of the
centre. It is also the `'turning'` frame of `sublattice_exchange` in Stage 0
($\varphi_{\rm turning}=\varphi_{\rm cell}+2\pi\,\mathbf q\cdot\boldsymbol\tau$).

The augmentation charge links the two forms. The transverse pair is augmented with the
displaced table $Q_{ij}(\mathbf G-\mathbf q)\,e^{-i(\mathbf G-\mathbf
q)\cdot\boldsymbol\tau_a}$ (`scf/driver.py:3171`, `shift=-self.spiral_qcart`). Its Fourier
sum is

$$
\sum_{\mathbf G}M_{+,ij}\,Q_{ij}(\mathbf G-\mathbf q)\,e^{-i(\mathbf G-\mathbf q)\cdot
\boldsymbol\tau_a}\,e^{i\mathbf G\cdot\mathbf r}
\ \propto\ e^{+i\mathbf q\cdot\mathbf r}\sum_{\mathbf R}e^{-i\mathbf q\cdot\mathbf R}\,
M_{+,ij}\,Q_{ij}(\mathbf r-\boldsymbol\tau_a-\mathbf R),
$$

the lattice sum that the comment at `scf/driver.py:3141` states. Near the home atom this is
$e^{+i\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a)}\,[M_{+,ij}\,e^{+i\mathbf
q\cdot\boldsymbol\tau_a}]\,Q_{ij}(\mathbf r-\boldsymbol\tau_a)$. So the augmentation part of
$m'_+$ has the form of a rigid moment exactly, with $\varphi'_a=\arg M_++\mathbf
q\cdot\boldsymbol\tau_a$, which is the same statement as above read backwards. It also
means that the transported density and the transported `becsum` agree with each other
inside the augmentation sphere, where $F$ is the plane wave of the atom.

In crystal coordinates $\mathbf q\cdot\boldsymbol\tau_a=2\pi\sum_i q_i x_i$, with $q_i$ the
`spiral_q` and $x_i$ the stored position of the atom, not folded into the cell. A folded
position puts $e^{i\mathbf q\cdot\mathbf R}$ on the site objects, the trap that
`projwfc/projections.py:711` already names (measured below: 3.9e-3 Ry for one atom stored
one lattice vector away).

## The convention table

| object | frame | transverse part and its phase | transport $\mathbf q\to\mathbf q'$, rigid moments | where |
|---|---|---|---|---|
| density `(4, n1, n2, n3)`, components 1, 2 | turning | $m'_+=\rho_1+i\rho_2=m_+e^{+i\mathbf q\cdot\mathbf r}$; rigid atom: $e^{i\varphi'_a}e^{+i\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a-\mathbf R)}$ | $m'_+\to F(\mathbf r)\,m'_+$, $F\simeq e^{+i\delta\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a-\mathbf R)}$ near each atom and image | `scf/density.py:570`, `:500`; `workflows/spiral.py:938`; `scf/continuation.py:560` |
| density, components 0, 3 | both | none | unchanged | `scf/density.py:567` |
| `becsum` `(4, nat_t, nh, nh)` real, components 1, 2 | laboratory, atom at stored $\boldsymbol\tau_a$ | $M_+=b_1+i\,b_2\propto e^{i(\varphi'_a-\mathbf q\cdot\boldsymbol\tau_a)}$ | $M_+\to M_+\,e^{-i\delta\mathbf q\cdot\boldsymbol\tau_a}$: $(b_1,b_2)$ turned by the angle $-\delta\mathbf q\cdot\boldsymbol\tau_a$ | `scf/density.py:672`, `:692`; `pseudo/spinorbit.py:677`; `pseudo/projectors.py:688`; `scf/driver.py:1251`, `:3171` |
| `becsum`, components 0, 3 | both | none | unchanged | `scf/driver.py:1253` |
| `ns` `(4, nslot, ld, ld)` complex, index 1 | laboratory, atom at stored $\boldsymbol\tau_a$ | ${\tt ns[1]}=\sum w\,p_\uparrow^*p_\downarrow\propto e^{i(\varphi'_a-\mathbf q\cdot\boldsymbol\tau_a)}$ | ${\tt ns[1]}\to{\tt ns[1]}\,e^{-i\delta\mathbf q\cdot\boldsymbol\tau_a}$ | `hubbard/occupations.py:126`; `scf/driver.py:3957`; `pseudo/atomic.py:218` |
| `ns`, index 2 | laboratory | ${\tt ns[2]}={\tt ns[1]}^\dagger\propto e^{-i(\varphi'_a-\mathbf q\cdot\boldsymbol\tau_a)}$ | ${\tt ns[2]}\to{\tt ns[2]}\,e^{+i\delta\mathbf q\cdot\boldsymbol\tau_a}$ | `hubbard/occupations.py:126` |
| `ns`, index 0, 3 | both | none | unchanged | `hubbard/occupations.py:126` |
| site moments, constraint targets, `STARTING_MOMENTS` | turning, at the centre of the atom | $\varphi'_a$ | unchanged: this is what "rigid" holds | `scf/driver.py:6751`; `scf/locals.py:195` |

The PAW one-centre terms and the Hubbard potential need no line of their own. They are
functions of the laboratory `becsum` and `ns`, and their spin-flip part enters the
Hamiltonian between the projectors of the two spheres, which are laboratory projections
(`scf/driver.py:5840`, `:3957`).

## The operation

What is held is $\varphi'_a$ of every atom, together with the charge, $m_z$, the length of
the moment and its shape inside the atom. The state at $\mathbf q'$ is then

- $\rho_0$, $\rho_3$ as they are, and $\rho_1+i\rho_2\to F(\mathbf r)\,(\rho_1+i\rho_2)$;
- for every atom $a$, $b_1+i\,b_2\to(b_1+i\,b_2)\,e^{-i\theta_a}$ with $\theta_a=2\pi\,
  \delta\mathbf q\cdot\mathbf x_a$ (crystal), which on the stored real arrays is $b_1\to
  \cos\theta_a\,b_1+\sin\theta_a\,b_2$, $b_2\to-\sin\theta_a\,b_1+\cos\theta_a\,b_2$, and
  $b_0$, $b_3$ as they are;
- for every Hubbard slot of atom $a$, `ns[1]` times $e^{-i\theta_a}$, `ns[2]` times
  $e^{+i\theta_a}$, `ns[0]` and `ns[3]` as they are.

The density rule has the form of `_rotate_frame` (`scf/continuation.py:560`), which
multiplies $m_+$ by $e^{2\pi i\,\mathbf w\cdot\mathbf x}$ for an integer $\mathbf w$, with
$F$ in the place of the plane wave.

The copy and the transport are different things for the two kinds of object. For the
density the copy is the state at frozen periodic parts $U$, which is what `dE/dq` holds
(`forces/spiral.py`), and the transport adds the twist inside each atom. This holds for the
part of the density that comes from $|U|^2$; the augmentation part is built from `becsum`
with the displaced table, and at frozen $U$ it takes the transported form by itself. For `becsum` and
`ns` the copy is not the frozen-$U$ value: at frozen $U$ the projectors move to the new
spheres and the spin-flip product turns by $e^{-i\delta\mathbf q\cdot\boldsymbol\tau_a}$
already at zeroth order in the size of the atom. So a copied `becsum` or `ns` is off by the
angle $\delta\mathbf q\cdot\boldsymbol\tau_a$, which depends on where the origin is.
`starting_from` between two spirals does this copy today: `_spiral_frame` returns no frame
when both runs are spirals (`scf/continuation.py:517`), and its docstring says "with no
phase" (`:494`). This is right for the density and wrong for the site objects of an atom
with $\delta\mathbf q\cdot\boldsymbol\tau_a\neq0$.

### The factor F through atomic weights

We take one smooth positive function $g_a$ per atom and define

$$
F(\mathbf r)=\frac{\sum_{a,\mathbf R}g_a(\mathbf d_{a\mathbf R})\,
e^{+i\,\delta\mathbf q\cdot\mathbf d_{a\mathbf R}}}{\sum_{a,\mathbf R}g_a(\mathbf d_{a\mathbf R})},
\qquad\mathbf d_{a\mathbf R}=\mathbf r-\boldsymbol\tau_a-\mathbf R,
$$

with the sum over all atoms and all lattice vectors. Three properties follow.

- $F$ is lattice periodic for any $\delta\mathbf q$, because the phase is measured from each
  image of the atom and not from one point. It does not depend on whether a stored position
  is folded (measured: moving the atom by a lattice vector changes $F$ by 1.4e-15).
- $F$ moves with the atoms: a common translation by $\mathbf t$ gives $F(\mathbf r-\mathbf
  t)$ (measured against `np.roll` for a grid vector: 1.4e-15).
- $|F|\le1$, so $|\mathbf m|\le n$ is kept at every point.

The numerator is cheap in reciprocal space. The Fourier coefficient of
$\sum_{\mathbf R}g_a(\mathbf d)e^{i\delta\mathbf q\cdot\mathbf d}$ at $\mathbf G$ is
$\tilde g_a(|\mathbf G-\delta\mathbf q|)\,e^{-i\mathbf G\cdot\boldsymbol\tau_a}/\Omega$,
a radial table at a displaced argument with the ordinary structure factor. With $g_a$ the
atomic charge of the species this is the superposition of `starting_charge`
(`pseudo/potentials.py:330`) at a shifted argument, and the denominator is the superposition
itself. The scripts here use Gaussians of width 1 and 2 bohr summed over two shells of
images, and the result changes little between the two widths (see the checks).

The weights of the atomic constraint are not usable for this. They are disjoint tapered
spheres that are zero outside $1.2\,r_m$ (`scf/locals.py:223`), so they do not add up to one
between the atoms.

### Between atoms and at the cell boundary

The plane wave $e^{i\delta\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a)}$ with $\mathbf r$ in
the cell $[0,1)^3$ is not periodic. It jumps by $e^{i\delta\mathbf q\cdot\mathbf a_i}$ at a
cell face, and an atom near a face gets the wrong phase on the part of it that lies across
the face. On the hydrogen chain at $\delta q=0.06$ the jump of the plane wave at $z=0$ is
0.344 and that of $F$ is 0.030, the smooth change over one grid step. The position of the
jump does not move with the atoms, so the plane wave also breaks the invariance under a
common translation.

Between two atoms, or between an atom and its own image, the weights overlap and $F$ is an
average of two phases. Its modulus drops there: halfway between an atom and its image along
$\mathbf q$ it is $\cos(\delta\mathbf q\cdot\mathbf a/2)$ for equal weights, 0.982 at
$\delta q=0.06$ and zero at $\delta q=1/2$. This is what a sum of rigid atomic moments does
in the interstitial, so we keep it. The alternative $F/|F|$ keeps the length of the moment
and averages only the phase. It has a line of undefined phase where $F=0$, and it was
slightly worse in both runs (1.09e-2 against 1.07e-2, see below). The transport is not a
unitary operation on the state, and the integrated transverse moment changes at order
$\delta q^2$.

A minimum-image displacement with one weight per atom is not enough when the cell is short
along $\mathbf q$: on the hydrogen chain the period is 5 bohr, the weight of the atom and
the weight of its image overlap at the mid plane, and the minimum image is discontinuous
there.

### What is not in the operation

The wavefunctions are not transported. `_same_kpoints` compares the plain k-list
(`scf/continuation.py:1169`), which two spirals share, so they can cross as a span when the
padded widths agree; whether the coefficients then land on the same plane waves was not
checked. The kinetic energy density of a meta-GGA is in the turning frame and pairs
gradients of the two components; `carried_tau` drops it across a spiral boundary for that
reason and we did not derive its rule. The transverse pair of an augmented spiral is kept
on the laboratory sphere $|\mathbf G-\mathbf q|<G_\rho$ (`scf/driver.py:3163`), and $F m'_+$
has components outside the sphere of $\mathbf q'$; what `run_scf` does with them in a
starting density was not checked.

## The numerical checks

Each measurement below has arms that would have read differently under another
convention. The cells are the stand-ins of the plan, and all runs were made on the
workstation through `tools/local/py1.sh`, one at a time (`probe_cost.log` has the time and
the memory of one SCF of each cell: 6 s and 0.6 GB for the hydrogen chain, 30 s and 1.2 GB
for the two-oxygen ultrasoft chain).

**The offset hydrogen chain is not magnetic at its own wavevector.**
`tests/data/qe/h-chain-spiral-offset.in` at `spiral_q(3) = 0.25` converges to a state
without a moment: the absolute magnetization is 3.4e-3 at `conv_thr = 1e-9` and 3.1e-5 at
1e-13, and it vanishes in the same way at $q=0$ and $q=0.1$ (`probe_moment.log`). It has a
moment of 0.55 and 0.59 $\mu_B$ at $q=0.4$ and $q=0.5$. This is not the atomic start
missing a magnetic branch: walked down from the magnetic state of $q=0.40$, each SCF
started from the one before, the moment goes 0.546, 0.498, 0.425, 0.259 at $q=0.40$, 0.36,
0.32, 0.28 and 1.0e-5 at $q=0.25$, with the energy of the cold run to ten digits
(`probe_moment_walk.log`). With `U H-1s` of 3 eV (`HUBBARD {ortho-atomic}`) it
has 0.91 to 1.00 $\mu_B$ at every $q$, and it has an `ns`. The dataset is norm-conserving,
so there is no `becsum` on this cell in any case. The checks below use the plain file at
$q=0.40\to0.46$ and the file with the U at $q=0.25\to0.31$. Each SCF takes 2 to 8 s.

**The site identity, one SCF** (`check_h_chain.py`, `check_o2_us.py`). At one converged
state we compare the phase of the site object with the phase of $\langle m'_+\rangle$
around the atom. The convention gives $-2\pi\,\mathbf q\cdot\mathbf x_a$.

| cell, object | $-2\pi\mathbf q\cdot\mathbf x_a$ (deg) | measured (deg) | residual | residual of $+2\pi\mathbf q\cdot\mathbf x_a$ | residual of zero |
|---|---|---|---|---|---|
| H + U, `ns[1]`, $q=0.25$ | -27.0000 | -27.0000 | 0.0000 | -54.00 | -27.00 |
| H + U, `ns[1]`, $q=0.31$ | -33.4800 | -33.4800 | 0.0000 | -66.96 | -33.48 |
| O$_2$ ultrasoft, $M_+$ of atom A, $q=0.25$ | -12.115 | -14.981 | -2.87 | -27.10 | -14.98 |
| O$_2$ ultrasoft, $M_+$ of atom B, $q=0.25$ | -50.192 | -47.327 | +2.87 | -97.52 | -47.33 |

The hydrogen shell is one orbital and the identity holds to the printed digits. On the
oxygen chain the residual is 3 degrees, equal and opposite on the two atoms, and the phases
of the elements of $M_+$ spread by up to 13 degrees: the moment of an oxygen in this chain
is not rigid at that level. The other sign and no phase are off by 15 to 98 degrees.
`_spiral_frame` says of `ns` that "nothing has measured it" (`scf/continuation.py:481`);
the first two rows are that measurement.

**The moved state, one iteration, PAW** (`check_translation_paw.py`, part A). The state
converged at $q=b_3/4$ on the two-oxygen chain with `O.pz-kjpaw.UPF`, the swap that the
header of `o2-chain-spiral-us.in` names, is moved by the grid vector $\mathbf
t=(3/45,0,10/24)$ and handed to the cell with the atoms moved by $\mathbf t$, for one
iteration with `diago_thr_init = 1e-11`. If `becsum` is the laboratory value at the stored
position, the moved state is the rolled density with $M_+e^{-i\mathbf q\cdot\mathbf t}$,
and it is self-consistent.

| start of the moved cell | $E-E_{\rm scf}$ (Ry) | first `dr2` |
|---|---|---|
| home cell, the converged state itself | -1.09e-10 | 4.5e-10 |
| density rolled, $M_+e^{-2\pi i\,\mathbf q\cdot\mathbf t}$ | -1.09e-10 | 4.5e-10 |
| density rolled, $M_+$ copied | -1.62e-3 | 1.0e-4 |
| density rolled, $M_+e^{+2\pi i\,\mathbf q\cdot\mathbf t}$ | -5.80e-3 | 3.6e-4 |
| atom B stored at $\boldsymbol\tau_B+\mathbf a_3$, $M_+^B e^{-2\pi i\,\mathbf q\cdot\mathbf a_3}$ | -1.09e-10 | 4.5e-10 |
| atom B stored at $\boldsymbol\tau_B+\mathbf a_3$, $M_+^B$ copied | -3.92e-3 | 3.3e-4 |
| atom B stored at $\boldsymbol\tau_B+\mathbf a_3$, $M_+^B e^{+2\pi i\,\mathbf q\cdot\mathbf a_3}$ | -7.82e-3 | 8.1e-4 |

Here $2\pi\,\mathbf q\cdot\mathbf t$ is 37.5 degrees and $2\pi\,\mathbf q\cdot\mathbf a_3$ is 90.
This is the same statement as the site identity, read from the energy functional and to
ten digits. The last three rows (part A2, `check_translation_paw_A2.log`) move one atom by a
lattice vector with the density as it is: the site phase follows the stored position, and a
folded position is the "copied" row.

**The twist inside the atom and the distance to the converged state**
(`check_h_chain.py`). The slope of $\arg m'_+$ against $2\pi\,\mathbf q\cdot\mathbf d$
inside 1.5 bohr of the atom is +1.027 and +1.010 on the plain chain (at $\mathbf q$ and at
$\mathbf q'$) and +1.008 and +1.001 with the U, so the moment is rigid in the laboratory inside the atom. The slope of
$\arg[m'_+(\mathbf q')\,m'^{\,*}_+(\mathbf q)]$ against $2\pi\,\delta\mathbf q\cdot\mathbf
d$ is +0.89 and +0.97 (+1 is the transport, 0 the copy, -1 the conjugate). The distances
are $\min_\alpha\|X-e^{i\alpha}m'_+(\mathbf q')\|$ in units of $\|m'_+(\mathbf q')\|$; the
global rotation $\alpha$ is a symmetry and is minimised out.

| arm of the density | plain, $0.40\to0.46$ | plain, length scaled out | with U, $0.25\to0.31$ | with U, length scaled out |
|---|---|---|---|---|
| copy | 7.12e-2 | 3.68e-2 | 4.36e-2 | 4.32e-2 |
| transport, $\sigma=1$ bohr | 6.07e-2 | 7.2e-3 | 1.07e-2 | 8.4e-3 |
| transport, $\sigma=2$ bohr | 6.17e-2 | 9.5e-3 | 1.25e-2 | 1.11e-2 |
| $F/|F|$, $\sigma=1$ bohr | 6.07e-2 | 7.3e-3 | 1.09e-2 | 8.7e-3 |
| conjugate phase, $\sigma=1$ bohr | 9.87e-2 | 7.57e-2 | 8.56e-2 | 8.56e-2 |
| phase from the lattice point, not the atom | 6.07e-2 | 7.2e-3 | 1.07e-2 | 8.4e-3 |

With the U the transport is four times closer than the copy and the conjugate is twice
farther. On the plain chain the gain looks small, because the length of the moment changes
from 0.546 to 0.580 $\mu_B$ between the two wavevectors and the transport does not touch
it. The columns "length scaled out" are $\min_c\|X-c\,m'_+(\mathbf q')\|$ with one complex
number $c$, which removes that change: there the transport is five times closer than the
copy on both cells and the conjugate twice farther. In the last row the minimising $\alpha$
moves by 6.48 degrees, which is $2\pi\,\delta\mathbf q\cdot\mathbf x_a$: that arm is the
transport times a global rotation, so with one atom the density alone cannot tell the two
references apart. `ns` can:

| arm of `ns[1]`, in the gauge of the transported density | $|{\tt ns}_T-e^{i\alpha}{\tt ns}(\mathbf q')|$ | angle (deg) |
|---|---|---|
| ${\tt ns[1]}\,e^{-2\pi i\,\delta\mathbf q\cdot\mathbf x_a}$ | 2.7e-3 | +0.0001 |
| copied | 5.5e-2 | +6.4801 |
| ${\tt ns[1]}\,e^{+2\pi i\,\delta\mathbf q\cdot\mathbf x_a}$ | 1.1e-1 | +12.9601 |

**`becsum` between two wavevectors, two atoms** (`check_o2_us.py`). A free SCF relaxes the
turning-frame angle between A and B, from +53.1 degrees at $q=0.25$ to +64.6 at $q=0.31$
when the second run starts from the first. So we compare $M_+$ in the frame of each atom,
$M_+\,e^{+i\mathbf q\cdot\boldsymbol\tau_a}e^{-i\varphi'_a}$, which a rigid moment leaves
alone. The transported $M_+$ is 2.6e-2 of $|M_+|$ from the converged one on both atoms, the
copy 5.3e-2 on A and 2.2e-1 on B, the other sign 1.0e-1 and 4.3e-1. The copy is worse on B
because $2\pi\,\delta\mathbf q\cdot\mathbf x_B$ is 12.0 degrees against 2.9 on A. Part 3 of
that script is a branch control and not a test of the translation: the same cell with the
atoms moved by a grid vector, converged from the atomic start, lands on the other solution
of this chain (3.1 mRy lower), so its $M_+$ is 78 degrees from the moved one. A translation
check has to start from the moved state, which the PAW script does.

**The frozen energy at q', home cell against moved cell, PAW**
(`check_translation_paw.py`, part B). The state of $q=0.25$ is carried to $q'=0.31$ in the
home cell and, from the moved state, in the moved cell, and each gets one iteration at
$\mathbf q'$. Here $2\pi\,\delta\mathbf q\cdot\mathbf t$ is 9 degrees. The energy is the
`total_energy` of `run_scf(max_iterations=1)`.

| arm | $E_{\rm home}$ (Ry) | $E_{\rm moved}-E_{\rm home}$ (Ry) | $E_{\rm home}-E(\mathbf q')$ (Ry) |
|---|---|---|---|
| transported (density and $M_+$) | -80.6835203986 | -1.4e-14 | -1.7e-5 |
| copied (density and $M_+$) | -80.6835450622 | -2.53e-4 | -4.1e-5 |
| density transported, $M_+$ copied | -80.6836144613 | -2.54e-4 | -1.11e-4 |
| density transported, $M_+$ with the other sign | -80.6838869235 | -9.79e-4 | -3.83e-4 |

$E(\mathbf q')$ is -80.6835037431 Ry, converged from the state at $\mathbf q$, and
$E(\mathbf q')-E(\mathbf q)$ is 1.025e-3 Ry. So the transported state is invariant under
the translation to round-off, and without the site phase the frozen energy moves by a
quarter of the whole dispersion between the two wavevectors for this $\mathbf t$. The last
column is not a clean measure of the second-order error: the reference at $\mathbf q'$ is a
free run whose angle between the atoms has relaxed, and we did not check which of the
energies of the first iteration `total_energy` is. It orders the arms the same way.

**The oxygen chain with a U** is the cell of Stage 0, `notes/spin-orbital/stage0/chain.py`:
`o2-chain-spiral-us.in` with `O.pbe-kjpaw.UPF` and `HUBBARD {ortho-atomic}`, `U O-2p 4.0`.
`check_o2_paw_u.py` does the site identity, the moved state and the frozen energy on it with
`ns`, and with `held` the references under the direction constraint. It was written,
imported and its helpers were called on the moved cell, and its SCF was not run: its free SCF took 122 iterations and 182 s on D22 (`stage0/m1_freerow.log`), and a
constrained one 12 to 31 minutes.

## The common translation

Does the frozen energy stay the same when every atom moves by one vector $\mathbf t$? It
does, and it follows from the table in two steps.

First, the rule of a translation at a fixed wavevector. The laboratory field moves rigidly,
$m_+(\mathbf r)\to m_+(\mathbf r-\mathbf t)$, and the laboratory site objects do not change.
In the stored objects this is $m'_+(\mathbf r)\to e^{+i\mathbf q\cdot\mathbf t}\,m'_+(\mathbf
r-\mathbf t)$ with `becsum` and `ns` as they are, or after a global rotation by $-\mathbf
q\cdot\mathbf t$, which is a symmetry without spin-orbit coupling,

$$
m'_+(\mathbf r)\to m'_+(\mathbf r-\mathbf t),\qquad
M_+^a\to M_+^a\,e^{-i\mathbf q\cdot\mathbf t},\qquad
{\tt ns[1]}^a\to{\tt ns[1]}^a\,e^{-i\mathbf q\cdot\mathbf t},
$$

meaning that the turning-frame angles $\varphi'_a$ stay and every site object takes the
phase of the table at the new position $\boldsymbol\tau_a+\mathbf t$. The code's functional
has this covariance: part A of `check_translation_paw.py` is its measurement, -1.09e-10 Ry
in both cells, against -1.6e-3 Ry when $M_+$ is copied.

Second, the transport commutes with this rule. $F$ is built from displacements to the
atoms, so $F_{\boldsymbol\tau+\mathbf t}(\mathbf r)=F_{\boldsymbol\tau}(\mathbf r-\mathbf
t)$, and the site phase $e^{-i\delta\mathbf q\cdot(\boldsymbol\tau_a+\mathbf t)}$ times the
moved $M_+e^{-i\mathbf q\cdot\mathbf t}$ is the transported $M_+$ times $e^{-i\mathbf
q'\cdot\mathbf t}$. So the transported state of the moved cell is the moved transported
state at $\mathbf q'$, and its energy is the same. The invariance is exact for a grid
vector and holds up to the egg-box term otherwise.

What the check can and cannot see follows from the same algebra.

- The site objects must take the sign of the frame. With the copy the moved cell has a
  relative angle $\delta\mathbf q\cdot\mathbf t$ between the density and the site objects,
  and with the other sign $2\,\delta\mathbf q\cdot\mathbf t$, so the frozen energy moves
  with $\mathbf t$. The measured changes of part B, 2.5e-4 and 9.8e-4 Ry, are in the ratio
  1 to 4 of the squared angles. This needs an augmentation with one-centre terms or a U.
- The sign of the phase inside $F$ is not seen: $F^*$ also moves with the atoms. The
  twist inside the atom is tested by the slope and by the distance above, not by the
  translation.
- A plane wave cut at the cell face is seen, because the face does not move.
- On a norm-conserving cell with no U the state is the density alone, and every $F$ built
  from the atoms passes. On `h-chain-spiral-offset.in` as it is the check tests the
  periodic construction of $F$ and nothing about the atomic phase.

The same algebra gives a second invariance: moving one atom by a lattice vector $\mathbf
R$. The stored position changes, $F$ does not, and the site phase changes by $e^{-i\delta
\mathbf q\cdot\mathbf R}$, which is right because the home atom is now the image whose
laboratory moment is turned by $-\mathbf q\cdot\mathbf R$.

There is a second convention that also passes the translation check: multiply the density
by the factor measured from the lattice points, $e^{i\delta\mathbf q\cdot(\mathbf r-\mathbf
R)}$, and copy the site objects. It holds the laboratory angles of the home-cell atoms
instead of $\varphi'_a$. With one magnetic atom per cell it is the transport times a global
rotation (measured: 2.7e-3 for `ns` in both). With two it is another state, with the
turning-frame angle between the atoms changed by $\delta\mathbf q\cdot(\boldsymbol\tau_b-
\boldsymbol\tau_a)$, and it depends on which image of each atom is stored. We take
$\varphi'_a$ as the held angle because the inputs, the constraint and the Stage 0 fits name
it.

## The paragraph of the plan

The phases of the paragraph are right: the frame of each object, $e^{-i\mathbf
q\cdot\boldsymbol\tau_a}$ on the site objects, $e^{i\mathbf q\cdot(\mathbf
r-\boldsymbol\tau_a)}$ for a rigid atom, and the two factors of the transport, with their
signs. Its reference to `_spiral_frame` is to a docstring that had not been measured for
`ns`; it is measured now.

It is wrong about the test. `h-chain-spiral-offset.in` at its wavevector $q=0.25$ has no
moment (from the atomic start and walked down from the magnetic state of $q=0.40$), has
no `becsum` and no `ns`, and with one atom per cell the atomic phase of the density is a
global rotation. The cell "where $\mathbf q\cdot\boldsymbol\tau$ is not zero" sees the
atomic phase only through a site object. The tests that can fail are the file with `U
H-1s` (for `ns`), the two-oxygen chain with an ultrasoft or PAW dataset (for `becsum`), and
the plain file at a wavevector where it has a moment ($q\ge0.28$, used here at 0.40) for
the twist of the density.

It is incomplete in four places.

- "The block that carries $e^{-i\mathbf q\cdot\boldsymbol\tau_a}$" is `ns[1]`, the pair
  index `2*0 + 1`, and its conjugate is `ns[2]`. `becsum` has no blocks: it is two real
  components, and the operation is a turn of $(b_1,b_2)$ by $-\delta\mathbf
  q\cdot\boldsymbol\tau_a$.
- It does not say what "rigid" holds. It is $\varphi'_a$, the turning-frame angle at the
  centre of each atom. With more than one magnetic atom a free spiral relaxes the angle
  between the atoms at first order in $\delta\mathbf q$ (11.4 degrees for $\delta q=0.06$ on
  the two-oxygen chain), so the converged reference of a two-atom check has to be held
  along the same turning-frame rows, or compared atom by atom in the atom's own frame.
- It does not say that $\mathbf r-\boldsymbol\tau_a$ is the displacement to each image, with
  the weights summed over the images, and that $\boldsymbol\tau_a$ in the site phase is the
  stored position.
- It does not say that the copy of `becsum` and `ns`, which `starting_from` between two
  spirals does today, is already wrong at zeroth order in the size of the atom, while the
  copy of the density is the frozen-$U$ state.

Two sentences of 6a and 6b depend on this. "The frozen energy does not change when all
atoms move by a common vector, on `h-chain-spiral-offset.in`" tests only the periodic
construction of $F$ on that cell. "The same energies as the cold scan to `conv_thr` on a
cell with one solution" needs a cell other than the two-oxygen ultrasoft chain: it has two
solutions at $q=0.25$ and at $q=0.31$, 3.1 and 3.6 mRy apart, and the SCF from the atomic
start found the other one after a translation of the atoms by a grid vector
(`check_o2_us.log`, part 3 and the control of part 2).

## Open points

- The starting `ns` and the starting `becsum` of a spiral are laid along the input
  direction with no turn (`scf/driver.py:4029`, `:7016`, `hubbard/occupations.py:589`), so
  they are along $\varphi'_a$ read as a laboratory angle, off from the starting density by
  $\mathbf q\cdot\boldsymbol\tau_a$. Measured for `ns` on the hydrogen chain with the U: the
  default start has `ns[1]` at 0 degrees where the density asks for -27, the SCF ends with
  the moment at +12.2 degrees in the turning frame, and a start with `ns` turned by
  $-2\pi\,\mathbf q\cdot\mathbf x_a$ ends at 0.000 degrees with `ns[1]` at -27.000
  (iterations 11, 10 and 9 with the other sign, so no cost on one atom). For `becsum` this
  is by reading only. On a cell with two magnetic atoms the angle between them is physical
  and the start contradicts itself; this was not measured. It is a change under
  `defuqumat/`, so it is left to the stage.
- `ns` on a cell with more than one correlated atom, where the Löwdin orthogonalization
  mixes the atoms on each sphere, was not run (`check_o2_paw_u.py`).
- The held references of the two-atom check were not run, so "closer to the converged
  state" is measured on one atom per cell and, for `becsum`, in the frame of each atom.
- The choice of the weights $g_a$ (the atomic charge or a Gaussian, and its width) is not
  settled. The two widths tried differ by 2e-3 of $\|m'_+\|$; the frozen energy may be more
  sensitive than the distance.
- The wavefunctions, the kinetic energy density of a meta-GGA and the cut of $F m'_+$ to the
  sphere of $\mathbf q'$ are not derived, see "What is not in the operation".
- `paw/gradient.py:281` writes the phase of `becsum` at the atom as $e^{i\mathbf
  q\cdot\boldsymbol\tau}$. The measured one is $e^{-i\mathbf q\cdot\boldsymbol\tau}$ on
  $M_+$. The one-centre energy does not depend on it, so this is a docstring only.
- The size of the spurious curvature of the frozen energy without the transport, which the
  plan states as "of the order of the real one", is not measured here beyond the numbers of
  part B.

## Closed since (2026-11-30, the code of Stage 6, `RECORD.md` beside this file)

- `ns` on two correlated atoms with `ortho-atomic` projectors: `check_o2_paw_u.py` ran on D22
  (`check_o2_paw_u.log`). The site identity holds to 0.08 degrees on both atoms, the moved state
  with `ns` turned is self-consistent to 1.0e-10 Ry (copied 4.9e-2 Ry off), and the frozen energy
  at q' is translation invariant to 1.4e-14 Ry (`ns` copied 7.6e-3).
- Which energy `run_scf(max_iterations=1)` returns: the Harris-Weinert-Foulkes total of the input,
  measured second order (`runs/harris_order.log`).
- The weights `g_a`: Gaussians of 1 bohr, relative to the nearest image at each point
  (`scf/spiral_transport.py`). The atomic charge was not tried.
- The docstring of `paw/gradient.py` now has `e^{-i q.tau}` on `M_+`.
- The spurious curvature without the transport, measured: on one H atom in a 12 bohr cube it is
  `1.25e-2 dq^2` Ry, against 1.7e-6 Ry at dq = 0.25 with the transport; on the hydrogen chain with
  a U the copy gives a curvature 9 to 12 times the converged one (`RECORD.md`, 6b).
- The starting `ns` and `becsum` laid without the turn: measured on two atoms, see `RECORD.md`.
