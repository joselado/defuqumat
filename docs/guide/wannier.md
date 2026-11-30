# Wannier functions

Can the bands of a crystal be written as a few orbitals in the unit cell, with
hoppings between them? In this page we build such orbitals, the maximally localized
Wannier functions, for the chemical bonds of diamond and silicon, and we use them as a
tight-binding model whose bands are the ones that ARPES measures. We take a set of
Bloch bands, rotate them at each k-point, and Fourier transform them to functions
centred in the unit cell. The rotation is chosen so that the functions are as
localized as possible. What we get is a tight-binding model of the bands: the centres
and spreads of the functions, the hoppings $H_{mn}(\mathbf R)$, and the bands
interpolated at any k-point. This is the work that `pw2wannier90.x` and `wannier90.x`
do after a `pw.x` run, here in one call.

| | In short |
|---|---|
| **What we compute** | The Wannier functions of a set of bands: their centres, their spreads $\Omega = \Omega_I + \Omega_D + \Omega_{OD}$, the hoppings $H_{mn}(\mathbf R)$, and the bands interpolated at any k-point |
| **What measures it** | A Wannier function is a choice of phases, so it is not measured itself. ARPES and quantum oscillations measure the bands that the model interpolates. The sum of the centres of the occupied functions is the electronic polarization, whose changes a ferroelectric hysteresis loop measures. For the occupied bands of an insulator, $\Omega_I$ is fixed by the optical absorption, through a sum rule. |
| **Where it appears** | The bonds of covalent semiconductors (Si, diamond), the polarization and Born charges of ferroelectrics (BaTiO$_3$), the $d$-orbital models of transition-metal oxides (SrVO$_3$), the obstruction in topological insulators (Bi$_2$Se$_3$) |
| **The calls** | `calc.get_wannier(num_wann, projections)`, with `projections="auto"` or `"scdm"` to let the code choose, then `w.bands_ev(k)`, `w.hoppings` and `w.write_w90(prefix)`, and for one atom `w.onsite(atom)`, `w.onsite(atom).rotated(frame)` and `w.write_hr(path)` |

## How do Bloch states make one localized orbital?

Let us take the simplest case, one band in a one-dimensional crystal with one atom per
cell. The Bloch states $\psi_k(x)$ spread over the whole crystal, and the left panel of
the sketch shows three of them. Each state has a free phase, because
$e^{i\varphi(k)}\psi_k$ is as good an eigenstate as $\psi_k$. We now add the Bloch
states of the $N$ k-points of the mesh, each with a phase that depends on a cell $R$:

$$
w_R(x) = \frac{1}{\sqrt N}\sum_k e^{-ikR}\,\psi_k(x) ,
$$

meaning that $w_R(x) = w_0(x - R)$ is one function, repeated in every cell. Each
$\psi_k$ is normalized over the $N$ cells of the crystal, so the factor $1/\sqrt N$
makes $w_R$ normalized too. This is a Wannier function. Its shape depends on the phases $\varphi(k)$. When the phases change
smoothly with $k$, the states add up near $R$ and cancel far from it, so $w_R$ is
localized. When the phases are random, nothing cancels and $w_R$ is as spread as the
states themselves.

![Sketch: Bloch states of one band, their sum over k with smooth and with random phases, and the hoppings of the localized function.](img/wannier_sketch_bloch.png#only-light)
![Sketch: Bloch states of one band, their sum over k with smooth and with random phases, and the hoppings of the localized function.](img/wannier_sketch_bloch-dark.png#only-dark)

The model is one electron in a cosine potential, on a mesh of 32 k-points. In the left
panel the states at $k = 0$, $\pi/4$ and $\pi/2$ repeat after 1, 8 and 4 cells, and none
of them is localized. The middle panel shows $w_0$ for two choices of the phases. With
the phases chosen so that $\psi_k(0) > 0$ at every $k$, the function sits in one cell,
with a spread of 0.099 cells$^2$. With random phases the same states give $|w_0|$ with
a spread of 80.3 cells$^2$, spread over the whole supercell of 32 cells. So the Bloch
states fix the band, and the phases fix the function.

The localized functions give a tight-binding model. The hopping between the functions
of two cells and the band are:

$$
t(R) = \langle w_0 | H | w_R \rangle , \qquad E(k) = \sum_R t(R)\, e^{ikR} ,
$$

meaning that the hoppings are the Fourier coefficients of the band. A smooth band has
hoppings that fall fast with $R$, as the right panel shows on a log scale. So a few
hoppings give the band at any $k$, also between the points of the mesh. This is
Wannier interpolation.

With one band the only freedom is a phase. With several bands the freedom is a unitary
matrix $U(\mathbf k)$ at each k-point, which mixes the bands. Among all these choices,
Marzari and Vanderbilt take the one with the smallest total spread, and these are the
maximally localized Wannier functions. For the four valence bands of diamond and
silicon they sit at the centres of the four bonds, one electron pair each, which is the
chemical bond written with bands. The functions themselves depend on the choice, but
three things do not: the bands, the sum of the centres up to a lattice vector, and the
part $\Omega_I$ of the spread. For the occupied bands of an insulator, these three are
what experiments see.

??? example "Code of this figure (docs/figures/wannier_sketch_bloch/)"

    ```python title="plot.py"
    --8<-- "wannier_sketch_bloch/plot.py"
    ```

## Where Wannier functions appear

- **Covalent semiconductors.** In diamond and silicon the four valence bands give four
  functions on the bonds, as we compute below. ARPES measures the bands that the model
  interpolates, and the gap of the model is the Kohn-Sham gap.
- **Ferroelectrics.** The electronic polarization is the sum of the centres of the
  occupied functions, times the charge of the electron, per volume. It is defined only
  up to a quantum $e\mathbf R/V$, with $\mathbf R$ a lattice vector and $V$ the volume
  of the cell, because each centre is defined only up to a lattice vector. When each
  function holds two electrons, the quantum is $2e\mathbf R/V$. In BaTiO$_3$ the oxygen $2p$
  functions hybridize with the titanium $3d$ orbitals, and their centres move when
  titanium moves, so the Born charge of titanium is about 7 and not its nominal 4. A
  hysteresis loop measures the change of the polarization, and the LO-TO splitting in
  infrared spectra measures the Born charges.
  [Electric fields and polarization](electric-field.md) computes the polarization
  with the Berry phase, and [phonons](phonons.md) computes the Born charges with
  linear response.
- **Transition-metal oxides.** In SrVO$_3$ the three $t_{2g}$ bands of vanadium cross
  the Fermi level, and their three Wannier functions are the model on which dynamical
  mean-field theory adds the Hubbard $U$. Photoemission sees the narrowed band and the
  lower Hubbard band that this model gives. [DFT+U](dft-plus-u.md) adds a static $U$ on
  orbitals of the same kind.
- **Topological insulators.** A Chern insulator has no exponentially localized
  Wannier functions at all, and a $\mathbb Z_2$ insulator such as Bi$_2$Se$_3$ has none
  that respect time reversal. The obstruction is the topology itself. ARPES sees it as
  the Dirac cone of the surface, and [Topology](topology.md) computes $\mathbb Z_2$ from
  the flow of the Wannier centres.

What one does with the model is the reason to build it. The hoppings $H_{mn}(\mathbf R)$
are a tight-binding model with no free parameter, so a quantity that needs dense
k-meshes or large cells is computed on the model instead of the plane waves. For
example, [Landau levels in a magnetic field](magnetic-field.md) puts the field on each
hopping as a Peierls phase.

## What is minimised

What does "maximally localized" mean? For $N$ functions $w_n$ the spread is the sum
of their variances:

$$
\Omega = \sum_n \left[ \langle w_n | r^2 | w_n \rangle - |\langle w_n | \mathbf r | w_n \rangle|^2 \right]
= \Omega_I + \Omega_D + \Omega_{OD} .
$$

The first part, $\Omega_I$, does not depend on the rotation. It depends only on the
subspace of the bands, and it is the same invariant as the one we compute in
[the quantum metric](topology.md#the-quantum-metric). The other two parts, the
diagonal and the off-diagonal one, depend on the rotation, and the code minimises
their sum (Marzari and Vanderbilt, PRB 56, 12847 (1997)). On a k-mesh everything is
written with the overlaps between neighbouring k-points:

$$
M_{mn}(\mathbf k, \mathbf b) = \langle u_{m\mathbf k} | u_{n,\mathbf k+\mathbf b} \rangle ,
$$

and the starting rotation comes from the projections on trial orbitals $g_n$, such
as an $sp^3$ hybrid on an atom:

$$
A_{mn}(\mathbf k) = \langle \psi_{m\mathbf k} | S | g_n \rangle .
$$

These are the `.mmn` and `.amn` files of `pw2wannier90.x`. When there are more bands
than functions, the code first chooses the best subspace inside an energy window, the
disentanglement of Souza, Marzari and Vanderbilt (PRB 65, 035109 (2001)). The bands
inside the frozen window are kept exactly.

![Sketch: three entangled bands, the outer and the frozen window for two functions, and the same states sorted by projectability.](img/wannier_sketch_windows.png#only-light)
![Sketch: three entangled bands, the outer and the frozen window for two functions, and the same states sorted by projectability.](img/wannier_sketch_windows-dark.png#only-dark)

The sketch is a chain with an $s$ and a $p$ orbital, which we want as two functions,
and a third orbital with a wide band that crosses the $p$ band and mixes with it. In
the left panel the frozen window holds the lowest band, the $s$ band, and it is kept
exactly. The outer window holds the states from which the code chooses, at each
k-point, the second state of the subspace. Where the wide band and the $p$ band cross,
this choice follows the $p$ character from one band to the other. The states above
the outer window are left out. The right panel sorts the same states in another way,
by their weight on the $s$ and $p$ orbitals, which we use in the section
[Without choosing the orbitals](#without-choosing-the-orbitals).

??? example "Code of this figure (docs/figures/wannier_sketch_windows/)"

    ```python title="plot.py"
    --8<-- "wannier_sketch_windows/plot.py"
    ```

## Diamond: four bond orbitals

We start with the simplest case, the four valence bands of diamond. They are isolated
from the conduction bands, so no window is needed. We put one $s$ orbital at the
centre of each of the four bonds of an atom, which is the `example05` of Wannier90.
The trial orbitals are written as in a `.win` file. We compute them with
`calc.get_wannier()`:

```python
import numpy as np
from defuqumat import Calculator

diamond = Calculator.from_keywords(
    lattice="fcc", a=3.228,
    atoms=[("C", (-0.125, -0.125, -0.125)), ("C", (0.125, 0.125, 0.125))],
    pseudos={"C": "C.pbe-hgh.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=340.1, kmesh=(4, 4, 4),
)
diamond.get_scf(conv_thr=1e-10)
bonds = ["f=0,0,0:s", "f=0,0,0.5:s", "f=0,0.5,0:s", "f=0.5,0,0:s"]
w = diamond.get_wannier(4, bonds, engine_options=dict(num_iter=100, conv_window=3))
print(np.round(w.centres_angstrom, 4))
print(np.round(w.spreads_angstrom2, 4))
print({k: round(v, 5) for k, v in w.spread_terms_angstrom2().items()})
```

```
[[-0.     0.     0.   ]
 [-0.807  0.807 -0.   ]
 [ 0.     0.807  0.807]
 [-0.807  0.     0.807]]
[0.5873 0.5873 0.5873 0.5873]
{'omega_i': 1.97388, 'omega_d': 0.0, 'omega_od': 0.37528, 'omega_total': 2.34917}
```

The four centres are the four bond centres, and the four spreads are equal, as the
symmetry of the crystal says. $\Omega_D$ is zero because each centre sits on a point
of high symmetry. By default the code also imposes the space group of the crystal on
the functions, so here `w.nsym` is 48. The section
[Wannier functions with the symmetry of the crystal](#wannier-functions-with-the-symmetry-of-the-crystal)
says what this changes, and when the code runs without it. The Wannier mesh is the
k-mesh of the SCF here. You can choose another one with `divisions=(n1, n2, n3)`. The
mesh must be uniform and centred at $\Gamma$, because the overlaps connect each
k-point with its neighbours.

The same cell through `pw.x`, `pw2wannier90.x` and `wannier90.x` gives
$\Omega = 2.349146$ Å$^2$ when the cell is given as $a = 6.1$ bohr. The small
difference to the 2.34917 above comes from the cell: 3.228 Å is
$1.9 \times 10^{-5}$ Å away from 6.1 bohr, a relative change of $6 \times 10^{-6}$,
and $\Omega$ goes as $a^2$. This $a = 3.228$ Å is the cell of `example05`, below the
lattice constant of diamond, about 3.57 Å. On the same cell the two pipelines agree to $2 \times 10^{-9}$
Å$^2$ (see [How we checked it](#how-we-checked-it) below).

## Silicon: sp3 orbitals from twelve bands

We now take eight $sp^3$ hybrids in silicon, four on each atom. Eight functions
describe the valence bands and the lowest four conduction bands. These bands are
entangled with the bands above them, so we take twelve bands and an outer window up
to 17 eV. The frozen window keeps every band below 6.4 eV, which is the valence band,
exactly. Energies are in eV, on the scale of the eigenvalues:

```python
si = Calculator.from_keywords(
    lattice="fcc", a=5.3976, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=272.1, kmesh=(8, 8, 8),
)
si.get_scf(conv_thr=1e-10)
w = si.get_wannier(8, ["Si:sp3"], num_bands=12, divisions=(4, 4, 4),
                   dis_win=(None, 17.0), dis_froz=(None, 6.4),
                   engine_options=dict(num_iter=200, conv_window=3))
print(np.round(w.spreads_angstrom2, 4))
print({k: round(v, 5) for k, v in w.spread_terms_angstrom2().items()})
print(np.round(w.bands_ev([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]), 3))   # L and Gamma
```

```
[1.8057 1.8057 1.8057 1.8057 2.2099 2.2099 2.2099 2.2099]
{'omega_i': 11.81348, 'omega_d': 0.1378, 'omega_od': 4.1114, 'omega_total': 16.06269}
[[-3.422 -0.825  5.027  5.027  7.812  9.588  9.588 13.835]
 [-5.816  6.247  6.247  6.247  8.814  8.814  8.814  9.722]]
```

The two atoms give two groups of spreads, 1.8057 and 2.2099 Å$^2$, although they are
equivalent by symmetry. The reason is the trial orbitals. `Si:sp3` puts the lobes along
$(1,1,1)$, $(1,-1,-1)$, $(-1,1,-1)$ and $(-1,-1,1)$ on both atoms. On the second atom
these are the directions of its four bonds, but on the atom at the origin the bonds
point the opposite way. So the two sets start from different orbitals, and even the
symmetry of the crystal does not make them equal.

![Sketch: the lobes of the sp3 trial orbitals on the two atoms of silicon, as Si:sp3 gives them and with the axes of the second atom turned.](img/wannier_sketch_sp3.png#only-light)
![Sketch: the lobes of the sp3 trial orbitals on the two atoms of silicon, as Si:sp3 gives them and with the axes of the second atom turned.](img/wannier_sketch_sp3-dark.png#only-dark)

The sketch shows the two atoms of the cell, with the bond between them drawn
horizontally, and the four bonds of each atom in grey. The cell is the fcc cell of
`pw.x`, so the second atom, at $(1/4, 1/4, 1/4)$ in crystal coordinates, is at
$\tfrac a4(-1, 1, 1)$ in Cartesian coordinates. Its bonds point along $(1,1,1)$,
$(1,-1,-1)$, $(-1,1,-1)$ and $(-1,-1,1)$, the lobes of `Si:sp3`. In the left panel
the orange lobes of the second atom point along its bonds, and the blue lobes of the
first atom point away from its bonds. In the right panel the axes of the second atom
are turned by 90 degrees about $z$. This maps its set of four lobes onto the opposite
set, and now both sets point away from their bonds in the same way.

??? example "Code of this figure (docs/figures/wannier_sketch_sp3/)"

    ```python title="plot.py"
    --8<-- "wannier_sketch_sp3/plot.py"
    ```

With `symmetry=False` the minimisation of `Si:sp3` is free, and it gives the two
groups 1.8177 and 2.1956 Å$^2$ and $\Omega = 16.05319$ Å$^2$. This is the result of
`wannier90.x` without `site_symmetry` (see [How we checked it](#how-we-checked-it)).
The free minimum is lower by $10^{-2}$ Å$^2$ because it breaks the symmetry a little.
If we turn the axes of the second atom by 90 degrees about $z$, as in the right panel,
both atoms start in the same way:

```python
w = si.get_wannier(8, ["f=0,0,0:sp3", "f=0.25,0.25,0.25:sp3:z=0,0,1:x=0,1,0"],
                   num_bands=12, divisions=(4, 4, 4),
                   dis_win=(None, 17.0), dis_froz=(None, 6.4),
                   engine_options=dict(num_iter=200, conv_window=3))
print(np.round(w.spreads_angstrom2, 4))
print({k: round(v, 5) for k, v in w.spread_terms_angstrom2().items()})
# the four bonds of the atom at the origin, and its four centres along them, in Å
bonds = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, -1, -1]]) / np.sqrt(3)
print(np.round(w.centres_angstrom[:4] @ bonds.T, 3))
```

```
[1.8046 1.8046 1.8046 1.8046 1.8046 1.8046 1.8046 1.8046]
{'omega_i': 11.81348, 'omega_d': 0.10428, 'omega_od': 2.51871, 'omega_total': 14.43648}
[[ 0.266  0.266  0.266 -0.798]
 [-0.798  0.266  0.266  0.266]
 [ 0.266 -0.798  0.266  0.266]
 [ 0.266  0.266 -0.798  0.266]]
```

Now the eight spreads are equal and $\Omega$ is lower by 1.6 Å$^2$. $\Omega_I$ does not
change, because the subspace is the same. Each centre sits 0.80 Å from its atom,
opposite one of its bonds. In the last output each row is one centre of the atom at
the origin, which is at $-0.798$ Å along one bond and at $+0.266$ Å, a third of that,
along the other three. The centres of the second atom are placed in the same way. So
the minimisation is local, and the trial orbitals decide
which minimum we reach, in this code as in `wannier90.x`.

The model is `w.hoppings`, the matrix $H_{mn}(\mathbf R)$ in Ry on the lattice
vectors `w.rvectors`. `w.bands(k)` diagonalises

$$
H_{mn}(\mathbf k) = \sum_{\mathbf R} \frac{e^{i\mathbf k\cdot\mathbf R}}{N_{\mathbf R}} H_{mn}(\mathbf R)
$$

at any k-point. By default each pair $(m, n)$ is moved to its closest image in the
supercell, which is the `use_ws_distance` of Wannier90 and its default.

![Wannier-interpolated bands of silicon against the bands computed directly.](img/wannier_silicon.png#only-light)
![Wannier-interpolated bands of silicon against the bands computed directly.](img/wannier_silicon-dark.png#only-dark)

The figure shows the twelve bands computed directly (grey) and the eight interpolated
bands from a 4x4x4 and a 6x6x6 Wannier mesh, along L-Γ-X-W-K-Γ. The horizontal line
is the top of the frozen window. Below it the interpolation follows the valence bands,
within 0.296 eV on 4x4x4 and 0.061 eV on 6x6x6. Above it the model gives
four bands that follow the lowest conduction bands where they are not entangled with
the others. The spread grows with the mesh, from 16.06 to 19.49 Å$^2$. The
finite-difference spread is too small on a coarse mesh, and it is not converged at
8x8x8.

??? example "Code of this figure (docs/figures/wannier_silicon/)"

    ```python
    --8<-- "wannier_silicon/compute.py"
    ```
    ```python
    --8<-- "wannier_silicon/plot.py"
    ```

## Without choosing the orbitals

So far we wrote the trial orbitals by hand. Can the code choose them? Every
pseudopotential file carries the orbitals of the free atom, in its `PP_PSWFC` block.
We now use these orbitals $g_n$ on every atom as the trial orbitals, and we sort the
Bloch states by how much of them these orbitals describe. This is the
projectability:

$$
p_{m\mathbf k} = \sum_n |\langle \tilde g_n | S | \psi_{m\mathbf k}\rangle|^2 ,
\qquad \tilde g = g\, O^{-1/2}, \quad O_{nn'} = \langle g_n | S | g_{n'} \rangle ,
$$

meaning that the orbitals are first made orthonormal (Löwdin) and then $p$ is the
weight of the state on them, between 0 and 1. A state with $p \geq 0.95$ is kept
exactly, a state with $p < 0.01$ is left out, and the states in between go into the
disentanglement. This is the right panel of the sketch of
[What is minimised](#what-is-minimised), where the windows are now drawn by the
character of each state and not by its energy. Every state up to 2 eV above an edge is
also kept exactly, a part the sketch does not draw. The edge is the Fermi level of a
metal and the conduction band minimum of an insulator. This is the projectability
disentanglement of Qiao, Pizzi and Marzari (arXiv:2303.07877), with their recommended
energy part. The decisions are taken on the mean of $p$ over each degenerate
multiplet, so a multiplet is kept, left out or disentangled as a whole.

We compute it with `calc.get_wannier()` and no orbitals. Here we take silicon on a
4x4x4 mesh:

```python
from defuqumat.units import RY_TO_EV

si = Calculator.from_keywords(
    lattice="fcc", a=5.3976, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=163.27, kmesh=(4, 4, 4),
)
si.get_scf(conv_thr=1e-10)
w = si.get_wannier(engine_options=dict(num_iter=200, conv_window=3))
print(w.num_wann, w.num_bands, w.projection_labels[:4])
print(round(w.edge * RY_TO_EV, 4))
print(w.frozen.sum(axis=1).min(), w.frozen.sum(axis=1).max(), (~w.outer).sum())
print(np.round(w.spreads_angstrom2, 4))
print({k: round(v, 5) for k, v in w.spread_terms_angstrom2().items()})
```

```
8 16 ('Si1 3S:s', 'Si1 3P:pz', 'Si1 3P:px', 'Si1 3P:py')
6.9653
4 8 110
[1.5016 2.1295 2.1295 2.1295 1.5016 2.1295 2.1295 2.1295]
{'omega_i': 10.05687, 'omega_d': 0.07511, 'omega_od': 5.64819, 'omega_total': 15.78017}
```

The file gives $3s$ and $3p$ on each atom, so there are eight functions. If you do not
give `num_bands`, the code solves twice as many bands as orbitals, here 16. The edge is
the conduction band minimum, 6.965 eV. Between 4 and 8 states are kept exactly at each
k-point, and 110 states of the 1024 are left out. The functions keep the shape of the
atomic orbitals: one $s$ and three equal $p$ on each atom. `w.projectability`, `w.outer`
and `w.frozen` are arrays of shape `(nk, num_bands)`, so you can see which state went
where. The projectability is averaged over each degenerate multiplet, so the states of
one multiplet always go to the same set. You can change the thresholds with `proj_min`
and `proj_max`, the energy part with `froz_above_edge` (in eV, `None` to switch it
off), and `num_bands`. Here too the symmetry of the crystal is imposed, so the states
kept exactly and the states left out are the same at all the k-points of a star.

A semicore shell is a shell with a partner of the same $l$ and a higher principal number
in the same file, for example $3s$ beside $4s$. Its bands are deep and flat, so they are
left out if they lie below the valence bands with a gap. Here is chromium, a metal,
with the $3s$, $4s$, $3p$ and $3d$ orbitals of its file:

```python
cr = Calculator.from_keywords(
    lattice="bcc", a=2.8787, atoms=[("Cr", (0, 0, 0))],
    pseudos={"Cr": "Cr.pbe-spn-rrkjus_psl.1.0.0.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=476.2, ecutrho=3809.6, kmesh=(6, 6, 6),
    smearing=0.272, smearing_type="marzari-vanderbilt",
)
cr.get_scf(conv_thr=1e-10)
w = cr.get_wannier(divisions=(4, 4, 4), engine_options=dict(num_iter=200, conv_window=3))
print(w.num_wann, w.num_bands, w.excluded_bands, w.semicore)
print(w.projection_labels)
print(round(w.edge * RY_TO_EV, 4), w.frozen.sum(axis=1).min(), w.frozen.sum(axis=1).max())
print(w.nsym)
```

```
9 19 (1,) cut (gap 28.32)
('Cr1 4S:s', 'Cr1 3P:pz', 'Cr1 3P:px', 'Cr1 3P:py', 'Cr1 3D:dz2', 'Cr1 3D:dxz', 'Cr1 3D:dyz', 'Cr1 3D:dx2-y2', 'Cr1 3D:dxy')
18.8628 8 9
1
```

The $3s$ band lies 28.32 eV below the next band, so it is left out. This is the
`exclude_bands = 1` of Wannier90, and `w.excluded_bands` keeps it. The $3p$ shell has no
$4p$ partner in this file, so it stays. The edge is now the Fermi level. With
`semicore=False` the code keeps every shell. With `semicore=True` it cuts the semicore
shells even when their bands touch the valence bands. For given projections,
`exclude_bands` is a keyword of its own, with the 1-based band numbers of Wannier90.

For chromium the code also gives a warning and runs without the symmetry, so `w.nsym`
is 1. The warning starts with "the frozen states at k-point 2 carry an irrep the trial
orbitals do not". The nine frozen states there carry an irreducible representation
that the $4s$, $3p$ and $3d$ orbitals do not have, or have fewer times. So no
symmetric rotation keeps them all. We did not identify which one it is.
`w.symmetry_fallback` keeps this reason. With `froz_above_edge=None` the symmetry is
imposed (see
[the section on symmetry](#wannier-functions-with-the-symmetry-of-the-crystal)).

How good is the model? We use the band distance of Qiao and coworkers. It is the root
mean square difference between the interpolated and the direct bands on 50 random
k-points, weighted by a Fermi function at $E_F + 2$ eV with a width of 0.1 eV, called
$\eta_2$. For an insulator we put $E_F$ at the top of the valence band. Here is
silicon (the cell above) and aluminium ($s$ and $p$, four functions), in meV:

| case | mesh | $\eta_0$ | $\eta_2$ | $\Omega$ (Å$^2$) |
|---|---|---|---|---|
| Si, automatic | 4x4x4 | 94.5 | 111.7 | 15.780 |
| Si, automatic | 6x6x6 | 17.5 | 50.4 | 17.187 |
| Si, automatic | 8x8x8 | 8.8 | 17.5 | 18.759 |
| Si, `Si:sp3`, 12 bands, frozen to the same edge | 4x4x4 | 74.2 | 97.5 | 18.095 |
| Si, `Si:sp3`, 12 bands, frozen to the same edge | 6x6x6 | 20.3 | 30.3 | 21.999 |
| Si, `Si:sp3`, 12 bands, frozen to the same edge | 8x8x8 | 7.7 | 10.4 | 23.400 |
| Al, automatic | 4x4x4 | 419.2 | 463.1 | 7.209 |
| Al, automatic | 6x6x6 | 132.3 | 149.8 | 8.823 |
| Al, automatic | 8x8x8 | 46.6 | 75.4 | 9.326 |

The density is the one of the 4x4x4 SCF in every row, and only the Wannier mesh
changes. The table was taken without symmetry (`symmetry=False`). For the automatic
set of Si and Al on 4x4x4, and of Si on 6x6x6, the symmetric runs give the same
$\Omega$ to $10^{-6}$ Å$^2$ and the same $\eta_2$. For the occupied bands ($\eta_0$)
the automatic set and the hand-made hybrids are close, and the automatic set needs no
input. Up to 2 eV above the gap ($\eta_2$) the hybrids do better here. Qiao and
coworkers find that the lowest conduction band of silicon near X has a $d$ component,
which the $s$ and $p$ orbitals of this file cannot describe. The error of aluminium
falls fast with the mesh, from 463 meV on 4x4x4 to 75 meV on 8x8x8.

## Selected columns of the density matrix

There is a second way to get trial functions without writing them. We start from the
density matrix at $\Gamma$, $P(\mathbf r, \mathbf r') = \sum_n f(\varepsilon_n)\,
\psi_n(\mathbf r)\, \psi_n^*(\mathbf r')$. Each column of $P$, the function of
$\mathbf r$ at a fixed $\mathbf r'$, is localized near $\mathbf r'$ when the bands are
isolated. A QR factorisation with column pivoting picks the `num_wann` grid points
$\mathbf r_j$ whose columns are the most independent. At every k-point the projections
are then the values of the Bloch states at these points:

$$
A_{mn}(\mathbf k) = f(\varepsilon_{m\mathbf k})\, \psi^*_{m\mathbf k}(\mathbf r_n) ,
$$

meaning that no orbital has to be guessed, only the points. These are the selected
columns of the density matrix (SCDM) of Damle, Lin and Ying (arXiv:1408.4926 and
arXiv:1703.06958), and the code does it as `pw2wannier90.x` does with `scdm_proj`.
The factorisation runs on the FFT grid of the wavefunctions. For isolated bands
$f = 1$ (`scdm_entanglement="isolated"`). For entangled bands
$f(\varepsilon) = \tfrac12 \mathrm{erfc}[(\varepsilon - \mu)/\sigma]$ (`"erfc"`, the
default) or a Gaussian (`"gaussian"`), with `scdm_mu` and `scdm_sigma` in eV.

If you do not give $\mu$ and $\sigma$, the code chooses them as Vitale and coworkers
do (arXiv:1909.00433). It fits the same erfc to the projectability $p_{m\mathbf k}$ of
the section above against the band energy, and takes

$$
\mu = \mu_\mathrm{fit} - 3\sigma_\mathrm{fit}, \qquad \sigma = \sigma_\mathrm{fit},
$$

with `num_wann` the number of pseudo-atomic orbitals. The factor 3 gives a weight of
about $10^{-5}$ to a state with half of its weight outside the orbitals, so such a
state is almost, but not fully, ignored. After this the spread is minimised with no
disentanglement step, so the subspace is the one of the SCDM projections. This is the
SCDM+MLWF protocol of that paper. We compute it on the silicon cell of the section
above, on the 4x4x4 mesh, with `calc.get_wannier(projections="scdm")`:

```python
w = si.get_wannier(projections="scdm", engine_options=dict(num_iter=3000, conv_window=3))
s = w.scdm
print(w.num_wann, w.num_bands, s.entanglement, s.grid)
print(round(s.mu_fit, 3), round(s.sigma_fit, 3), round(s.mu, 3), round(s.sigma, 3))
print(np.round(s.points, 4))
print({k: round(v, 5) for k, v in w.spread_terms_angstrom2().items()})
```

```
8 16 erfc (16, 16, 16)
13.225 6.509 -6.303 6.509
[[ 0.125   0.125   0.125 ]
 [-0.375   0.125   0.125 ]
 [ 0.125  -0.375   0.125 ]
 [ 0.125   0.125  -0.375 ]
 [ 0.25   -0.125  -0.0625]
 [-0.0625 -0.125  -0.0625]
 [-0.0625 -0.125   0.25  ]
 [-0.0625  0.25   -0.0625]]
{'omega_i': 13.12154, 'omega_d': 0.35289, 'omega_od': 6.53299, 'omega_total': 20.00742}
```

The projectability of silicon falls slowly with the energy, so the fit gives a wide
$\sigma$ of 6.5 eV and $\mu = -6.3$ eV, below the bottom of the valence band. The first
four points are the four bond centres of the atom at the origin, in crystal
coordinates on the 16x16x16 grid. `w.scdm.points` holds the points and
`w.projectability` the $p$ of the fit. SCDM runs without the symmetry of the crystal,
because the selected points do not transform with the group. With the default the
code says so in a warning, and with `symmetry=False` it runs without the warning. The
spread, 20.007 Å$^2$, is larger than the 15.78 Å$^2$ of the automatic set above. For
the four valence bands alone the weight is $f = 1$, and the functions are the four
bond orbitals:

```python
v = si.get_wannier(4, "scdm", scdm_entanglement="isolated",
                   engine_options=dict(num_iter=3000, conv_window=3))
print(np.round(v.spreads_angstrom2, 4), round(v.spread_terms_angstrom2()["omega_total"], 5))
print(np.round(v.centres_angstrom, 4))
```

```
[1.5964 1.5964 1.5964 1.5964] 6.38563
[[-0.6747 -0.6747 -0.6747]
 [-0.6747  0.6747  0.6747]
 [ 0.6747 -0.6747  0.6747]
 [ 0.6747  0.6747 -0.6747]]
```

The centres are 1.169 Å from the atom at the origin, at the middle of the bonds. If
you give `dis_win` or `dis_froz`, the disentanglement runs in these windows as for
given projections, starting from the SCDM subspace. We do not do it by default. With an
outer window and no frozen window it moves the subspace away from the valence bands:
on silicon 4x4x4 $\eta_2$ goes from 155 to 972 meV.

How do the two automatic methods compare? Here is $\eta_2$, the band distance of the
section above, with the same 50 random k-points and the SCF density on 4x4x4, in meV:

| case | mesh | projectability | SCDM | SCDM, frozen to the edge + 2 eV |
|---|---|---|---|---|
| Si, 16 bands to 8 | 4x4x4 | 111.7 | 154.6 | 128.2 |
| Si, 16 bands to 8 | 6x6x6 | 50.4 | 48.8 | 54.1 |
| Al, 8 bands to 4 | 4x4x4 | 463.1 | 377.8 | 413.6 |
| Al, 8 bands to 4 | 6x6x6 | 149.8 | 176.6 | 168.2 |

On these small meshes the two methods are close, and neither one wins everywhere. Qiao,
Pizzi and Marzari (arXiv:2303.07877) compare them on 200 materials with denser meshes
and find a mean $\eta_2$ of 4.2 meV for the projectability method against 11.2 meV for
SCDM. The SCDM run of
silicon on 6x6x6 stops after 400 steps without converging.

## Running wannier90.x on our matrices

The result keeps the matrices in the layout of Wannier90. `w.write_w90(prefix)` writes
`prefix.mmn`, `.amn`, `.eig` and a `.win` with the cell, the mesh and the keywords you
pass. So you can run `wannier90.x` itself, or its post-processing (`postw90.x`), on the
states of this code. Here `w` is the SCDM result of the section above:

```python
crystal = np.asarray(si.system.structure.positions_crystal(si.system.cell))
w.write_w90("si", projections=["Si:sp3"],
            atoms=list(zip(si.system.structure.symbols, crystal)),
            extra=dict(dis_win_max=17.0, dis_froz_max=6.4, num_iter=200, conv_window=3))
```

## Wannier functions with the symmetry of the crystal

We now look at the symmetry of the Wannier functions. The minimisation is local, so
a minimum can break the symmetry of the crystal a little, and then the model breaks it
too. So by default the code imposes, for every operation $g$ of the space group of
the run:

$$
U(g\mathbf k) = d(g, \mathbf k)\, U(\mathbf k)\, D(g, \mathbf k)^\dagger .
$$

Here $d$ is the matrix that takes the Bloch states at $\mathbf k$ into those at
$g\mathbf k$, and $D$ takes the trial orbitals into each other. This is the
`site_symmetry` of Wannier90 (Sakuma, PRB 87, 235109 (2013)), and the two matrices
are the `.dmn` file that `pw2wannier90.x` writes with `write_dmn`. Only the
irreducible k-points are free, and the rest of the mesh follows from them.

The keyword is `symmetry`. If you do not give it (`symmetry=None`), the code imposes
the symmetry when it can. When it cannot, it runs without the symmetry and gives a
warning with the reason, which `w.symmetry_fallback` also keeps. This happens for SCDM,
for `precond`, for `exclude_bands` given by hand, for a magnetic group, for trial
orbitals that the group does not map onto themselves, for a band set or a window that
cuts a degenerate multiplet, and for frozen states that the trial orbitals cannot keep
together with the symmetry. In the last three cases the code finds the reason only after
it has computed the states, so it reuses them for the run without symmetry. With
`symmetry=True` each of these cases gives an error instead, and `symmetry=False` turns
the symmetry off. A `nosym` run has only the identity, so there is nothing to impose
and no warning. The symmetry costs time. On the silicon case of the section on $sp^3$
orbitals one call takes 6.6 s with it and 5.3 s with `symmetry=False`, on one core.
Most of the call is the computation of the states, which is the same in both.

We take again the silicon cell of the section on $sp^3$ orbitals, and first we keep
only the outer window. Here we pass `symmetry` explicitly, to see both runs:

```python
si = Calculator.from_keywords(
    lattice="fcc", a=5.3976, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=272.1, kmesh=(8, 8, 8),
)
si.get_scf(conv_thr=1e-10)
for symmetry in (False, True):
    w = si.get_wannier(8, ["Si:sp3"], num_bands=12, divisions=(4, 4, 4),
                       dis_win=(None, 17.0), symmetry=symmetry,
                       engine_options=dict(num_iter=200, conv_window=3))
    print(w.nsym, np.round(w.spreads_angstrom2, 4), round(w.spread_terms_angstrom2()["omega_total"], 5))
```

```
1 [1.7158 1.7158 1.7158 1.7158 2.2261 2.2261 2.2261 2.2261] 15.76758
48 [1.7243 1.7243 1.7243 1.7243 2.2191 2.2191 2.2191 2.2191] 15.77369
```

`w.nsym` is the number of operations imposed, 48 for the diamond group, and half of
them carry a fractional translation. The total is lower than the 16.06 Å$^2$ of the
section on $sp^3$ orbitals only because the frozen window is gone. With symmetry
$\Omega$ goes up by $6 \times 10^{-3}$ Å$^2$, which means that the free minimum was not
exactly symmetric. The two groups of spreads stay, because `Si:sp3` itself is not
symmetric. An operation that exchanges the two atoms turns a lobe along $(1,1,1)$
into one along $(-1,-1,-1)$, which is not in the set of the other atom, as the sketch
of the section on $sp^3$ orbitals shows. With the turned axes the eight functions are
equivalent, and we can check that the bands at a k-point and at its 48 images are the
same, for `Si:sp3` and for the turned axes:

```python
k = np.array([[0.1, 0.2, 0.3]])
turned = ["f=0,0,0:sp3", "f=0.25,0.25,0.25:sp3:z=0,0,1:x=0,1,0"]
# the same k turned by every operation of the group: the bands should not change
group = si.system.symmetry_group(nosym=False)
images = np.array([k[0] @ np.asarray(r).T for r in group.rotations])  # crystal, rows
for projections in (["Si:sp3"], turned):
    for symmetry in (False, True):
        w = si.get_wannier(8, projections, num_bands=12, divisions=(4, 4, 4),
                           dis_win=(None, 17.0), symmetry=symmetry,
                           engine_options=dict(num_iter=200, conv_window=3))
        print(w.nsym, np.round(w.spreads_angstrom2, 4), round(w.spread_terms_angstrom2()["omega_total"], 5))
        e = np.sort(w.bands_ev(np.vstack([k, images])), axis=1)
        print(f"  max change of the bands over the {len(images)} images of k: {np.abs(e - e[0]).max():.1e} eV")
```

```
1 [1.7158 1.7158 1.7158 1.7158 2.2261 2.2261 2.2261 2.2261] 15.76758
  max change of the bands over the 48 images of k: 3.8e-07 eV
48 [1.7243 1.7243 1.7243 1.7243 2.2191 2.2191 2.2191 2.2191] 15.77369
  max change of the bands over the 48 images of k: 4.5e-13 eV
1 [1.7234 1.7234 1.7234 1.7234 1.7234 1.7234 1.7234 1.7234] 13.78719
  max change of the bands over the 48 images of k: 7.9e-08 eV
48 [1.7234 1.7234 1.7234 1.7234 1.7234 1.7234 1.7234 1.7234] 13.78719
  max change of the bands over the 48 images of k: 5.8e-13 eV
```

The first two runs are the ones of the snippet above. For `Si:sp3` the free minimum
changes the bands by $3.8 \times 10^{-7}$ eV over the images of $\mathbf k$, and by
$4.5 \times 10^{-13}$ eV with the symmetry imposed. With the turned axes the free
minimum is already symmetric to $8 \times 10^{-8}$ eV, and the constraint makes it
exact. With a `nosym` run the group is
the identity alone, and the symmetry then changes nothing. `w.write_w90(prefix)` also
writes `prefix.dmn` and `site_symmetry = .true.`, so `wannier90.x` can run the same
symmetric minimisation on our files.

Can we keep a frozen window too? Wannier90 does not allow it with symmetry. It keeps
each frozen state as a fixed column of the rotation $U$, and the symmetry mixes these
columns with the others. Here the code first finds, at each irreducible k-point, the
combinations of trial orbitals that transform as the frozen states. These combinations
are kept on the frozen states, and only the rest of the subspace is optimised, under
the symmetry that is left. So the frozen states stay in the subspace exactly, and the
symmetry holds too. This works only if every irreducible representation of the frozen
states at $\mathbf k$ is also among the trial orbitals, at least as many times. If it
is not, the code gives an error that names the k-point. With the frozen window of the
section on $sp^3$ orbitals:

```python
turned = ["f=0,0,0:sp3", "f=0.25,0.25,0.25:sp3:z=0,0,1:x=0,1,0"]
for projections in (["Si:sp3"], turned):
    for symmetry in (False, True):
        w = si.get_wannier(8, projections, num_bands=12, divisions=(4, 4, 4),
                           dis_win=(None, 17.0), dis_froz=(None, 6.4), symmetry=symmetry,
                           engine_options=dict(num_iter=200, conv_window=3))
        terms = w.spread_terms_angstrom2()
        print(w.nsym, round(terms["omega_i"], 5), round(terms["omega_total"], 5))
```

```
1 11.81348 16.05319
48 11.81348 16.06269
1 11.81348 14.43648
48 11.81348 14.43648
```

The first column is the number of operations imposed, then $\Omega_I$ and $\Omega$
in Å$^2$. $\Omega_I$ is the same in the four runs, so the best subspace with the
valence bands frozen is symmetric here. `Si:sp3` goes up by $10^{-2}$ Å$^2$ with
symmetry, for the same reason as above. The turned set gives 14.43648 Å$^2$ both ways,
the number of the section on $sp^3$ orbitals, so that minimum was already symmetric.

The automatic orbitals of the section "Without choosing the orbitals" freeze states
too, so they now work with symmetry as well. The states kept exactly and the states
left out are then chosen at one k-point of each star and copied to the other points,
so the choice itself has the symmetry of the crystal. A multiplet is never split, also
when the symmetry joins two bands that are not degenerate to the tolerance. This is what
`si.get_wannier()` does by default, and here we compare it with `symmetry=False`:

```python
for symmetry in (False, True):
    w = si.get_wannier(divisions=(4, 4, 4), symmetry=symmetry,
                       engine_options=dict(num_iter=200, conv_window=3))
    e = np.sort(w.bands_ev(np.vstack([k, images])), axis=1)
    print(w.nsym, w.frozen.sum(axis=1).min(), w.frozen.sum(axis=1).max(),
          round(w.spread_terms_angstrom2()["omega_total"], 5), f"{np.abs(e - e[0]).max():.1e}")
```

```
1 4 8 15.83993 1.2e-09
48 4 8 15.83993 2.0e-10
```

The columns are the operations, the smallest and largest number of frozen states at a
k-point, $\Omega$ in Å$^2$, and the change of the bands over the 48 images of
$\mathbf k$ in eV. For silicon the automatic minimum is already symmetric, so the two
runs give the same spread, and the bands agree to $10^{-9}$ eV in both. That is the
accuracy of the eigenvalues we start from. Where the free minimum is not symmetric
the constraint changes the result. For bcc chromium on a 4x4x4 mesh with
`froz_above_edge=None` the free subspace has $\Omega_I = 4.30$ Å$^2$ and breaks the
symmetry, and the symmetric one has 4.43 Å$^2$. With the default frozen window the
symmetry cannot be kept for chromium, and the code runs without it (see the section
"Without choosing the orbitals").

## The crystal field of a correlated shell

How do the neighbours of an ion split its five $d$ levels? The block of the
Wannier Hamiltonian at $\mathbf R = 0$ on the functions of one atom answers this.
Its eigenvalues are the levels of the shell in the crystal field, and its
off-diagonal elements say how the field mixes the orbitals. A model of one ion with
the full Coulomb interaction and spin-orbit coupling starts from this block, and a
model of the lattice starts from the hoppings between such blocks. In a run with
$U$ the block also holds the Hubbard potential, as we see below.

Here we take antiferromagnetic FeO in the state with the minority electron of each
iron in $a_{1g}$, the lowest state we found on the page on [DFT+U](dft-plus-u.md) (`feo` and
`feo_u` are defined there). At `nspin = 2` one set of Wannier functions is one spin
channel, so we make one set per channel with the same trial orbitals. We take
projection only (`num_iter=0`, `dis_num_iter=0`), which keeps the symmetry of the
site. We put the $s$ orbitals of iron beside its $d$ orbitals, so that the frozen
window can reach 2 eV above the Fermi level, and the $p$ orbitals of oxygen.
`guiding_centres=True` keeps each centre near its own trial site:

```python
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals

a1g = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)        # -(xy + yz + zx)/sqrt3, the code's harmonics


def minority_in_a1g(calc):
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(a1g)) for atom in (2, 3)})


feo_a1g = feo_u.with_seed_group(minority_in_a1g(feo_u))
scf = feo_a1g.get_scf(starting_ns=minority_in_a1g(feo_a1g))
ef = scf.fermi_energy * RY_TO_EV
blocks = {}
for spin in (0, 1):
    w = feo_a1g.get_wannier(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], spin=spin, num_bands=24,
                            dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                            engine_options=dict(num_iter=0, dis_num_iter=0,
                                                guiding_centres=True))
    blocks[spin] = w.onsite(2)               # the s and d functions of Fe1
    print(f"spin {spin}:", np.round(blocks[spin].eigenvalues_ev - ef, 3).tolist())
    if spin == 0:
        w.write_hr("feo_up_hr.dat")
print("labels", list(blocks[0].labels))
```

```
spin 0: [-5.841, -5.841, -4.678, -4.678, -4.333, 5.104]
spin 1: [-1.878, 1.357, 1.357, 2.109, 2.109, 5.949]
labels ['s', 'dz2', 'dxz', 'dyz', 'dx2-y2', 'dxy']
```

The levels are in eV from the Fermi level, and Fe1 has its moment up, so spin 0
is its majority channel. In the minority channel the occupied level at
$-1.878$ eV is $a_{1g}$, with the one minority electron, and the two pairs at 1.357
and 2.109 eV are the two doublets $E_g$. This is the splitting
$A_{1g} + 2E_g$ that the site group $D_{3d}$ allows. The last level is the $s$
function.

Is this the crystal field of the oxygen neighbours? Only in part. The block is
the mean-field Hamiltonian of the ordered DFT+U state, so it also holds the
Hubbard potential $U(\tfrac12 - n)$ of each orbital. In the minority channel
$a_{1g}$ holds 0.984 of an electron and each orbital of the doublets 0.1 to 0.3,
so this potential puts $a_{1g}$ 3.0 to 3.8 eV below them, which is most of the
3.24 eV between $-1.878$ and 1.357 eV. In the majority channel, where every orbital
is full, $a_{1g}$ is instead 0.35 eV above the upper doublet. So a model of one
ion with the full Coulomb interaction must remove this term first, or it counts
$U$ twice.

`w.onsite(atom)` takes the atom index from 0 and returns an
`OnsiteBlock`, which holds the
labels, the matrix in Ry and in eV (`matrix_ev`), the levels (`eigenvalues_ev`), and
`angular`, the expansion of each function on the real harmonics of the code, so the
block can be compared with the occupation matrix of DFT+U. `w.write_hr(path)` writes
the hoppings as the `_hr.dat` file of Wannier90, in eV.

The labels are those of Wannier90 in the axes of the cube, where the three
$t_{2g}$ functions mix. In the axes of the site, with $z$ along the threefold axis
$[111]$, the block is simpler. `rotated(frame)` gives it there, with the rows of
`frame` the local $x$, $y$ and $z$:

```python
frame = np.array([[1, -1, 0] / np.sqrt(2), [1, 1, -2] / np.sqrt(6), [1, 1, 1] / np.sqrt(3)])
local = blocks[1].rotated(frame)
h = local.matrix_ev - ef * np.eye(len(local.labels))    # eV from the Fermi level
for label, row in zip(local.labels, h.real):
    print(f"{label:12s}", " ".join(f"{x:+7.3f}" for x in row))
```

```
s             +5.947  +0.108  -0.000  +0.000  -0.000  -0.000
dz2           +0.108  -1.877  +0.000  +0.000  +0.000  -0.000
dxz           -0.000  +0.000  +2.090  -0.000  +0.000  -0.117
dyz           +0.000  +0.000  -0.000  +2.090  -0.117  +0.000
dx2-y2        -0.000  +0.000  +0.000  -0.117  +1.376  +0.000
dxy           -0.000  -0.000  -0.117  +0.000  +0.000  +1.376
```

In the local axes $d_{z^2}$ is $a_{1g}$. It does not mix with the other $d$
functions, only with $s$, which has the same symmetry. The pairs
$(d_{xz}, d_{yz})$ and $(d_{x^2-y^2}, d_{xy})$ are the two copies of $E_g$, and
they mix by $-0.117$ eV, which the site group allows. So the doublets of the
block are mixtures of the two copies, and we compare them with the orbitals of
the page on DFT+U by their blocks, not by single vectors.

This snippet runs on the $2\times2\times2$ mesh of the page on DFT+U, so its
levels are not converged. On a $4\times4\times4$ mesh the same recipe gives a band
distance of 0.0135 eV from the bands of the SCF, and each doublet is degenerate
to $3\times10^{-10}$ eV. The levels change by 0.03 to 0.25 eV when you add or
leave out the $s$ functions, move the frozen window or minimise the spread, so a
model built on them should say which recipe it used. In the state where the
minority electron fills the orbital of another body diagonal, the functions of
Fe $d$ and O $p$ alone, frozen to 0.5 eV above the Fermi level, give a lowest
minority level of about $+0.37\,a_{1g} + 0.93\,e_g'$, with the `a1g` vector of
the snippet. This is the orbital that
the occupation matrix of DFT+U shows for that state.

## What the model leaves out

A Wannier model is as good as the bands it was built from, and only on them. Three
things are outside it. The first one is the functional. The bands are Kohn-Sham bands
of LDA or PBE, so the gap of silicon is too small by about half, and the model has the
same gap. The hoppings come from a mean-field Hamiltonian, so a Hubbard $U$ or
dynamical mean-field theory added on top of them counts part of the interaction twice,
unless a double-counting term removes it. The second one is the mesh. Between the
points of the mesh the model is an interpolation, and it is good only where the
hoppings have decayed inside the supercell of the mesh. The third one is the
entangled bands. Above the frozen window the model follows the bands only where they
are not mixed with others, as the figure of silicon shows.

!!! note "Limits"
    These are the limits that you meet first. The two notes after this one have the
    complete list and the numbers of our checks.

    - **Spinors with given projections only.** Spinor calculations (`noncolin`, with
      or without spin-orbit coupling) work with projections given as lines. For
      spinors, `projections="auto"` and `projections="scdm"` give an error, and the
      site symmetry is not imposed. A spin spiral gives an error.
    - **One spin channel at a time.** At `nspin = 2` one channel is computed at a
      time: pass `spin=0` or `spin=1`, as the `spin_component` of `pw2wannier90.x`.
    - **Not in the code.** Selective localization from the input, random projections
      and `K_POINTS gamma` are not implemented. A `K_POINTS gamma` run gives an error,
      also with SCDM. The Wannier functions themselves on a real-space grid
      (`wannier_plot`) and the position matrix $\mathbf r_{mn}(\mathbf R)$ are not
      written.
    - **The symmetry when it can.** With the default `symmetry=None` the code runs
      without the symmetry when it cannot impose it, with a warning, and
      `w.symmetry_fallback` keeps the reason. `symmetry=True` gives an error instead.
    - **Sites in Å.** A site given as `c=x,y,z` is Cartesian in Å, as in a `.win` file
      of Wannier90. Before the audit of 2026-11-20 the code read it in bohr.
    - **An onsite block is one channel, in local axes without spinors.** At
      `nspin = 2`, `w.onsite(atom)` is the block of the channel of `w`, and the
      other channel is another run. `rotated(frame)` gives an error for spinors and
      for a shell that is not whole.

??? note "All the limits of Wannier functions, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **Spin and spinors**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A spinor calculation (`noncolin`, with or without spin-orbit coupling), with projections given as lines | Works | The lines are read as Wannier90 reads them with `spinors = .true.`. So `"Pt:d"` gives each orbital twice, spin up and then spin down along $z$, and `"Pt:d(u)"` keeps only spin up. We compared $A$ and $M$ with `pw2wannier90.x` with spin-orbit coupling on trigonal Se (norm-conserving), fcc Pt (ultrasoft and PAW) and magnetic fcc Ni (norm-conserving, moment along $z$). Without the coupling, the spinor functions of Si are its scalar functions twice, with norm-conserving, ultrasoft and PAW pseudopotentials. |
    | A spin axis of a spinor projection other than `[0,0,1]` or `[0,0,-1]` | Error | `pw2wannier90.x` builds the spinor of a general axis in two different ways in its norm-conserving and ultrasoft code, so there is no single reference to compare with. |
    | `projections="auto"` or `projections="scdm"` for spinors | Error | |
    | The site symmetry for spinors | Not imposed | A spinor transforms under the double group. With the default `symmetry=None` the run goes on without symmetry and gives a warning, and `symmetry=True` gives an error. |
    | A spin spiral | Error | |
    | The minimisation with spin-orbit coupling | Slow | After 400 steps the spread still goes down by $10^{-5}$ Å$^2$ per step on Se and by $3 \times 10^{-7}$ Å$^2$ on Pt. On Pt the spread also stays near 22.85 Å$^2$ for 60 to 90 steps before it goes down. After 400 steps it is at 17.4119 Å$^2$ with the matrices of `pw2wannier90.x` and at 17.4144 Å$^2$ with ours. The two sets of matrices agree to $2 \times 10^{-8}$, and the starting spreads to $3 \times 10^{-8}$ Å$^2$, so very small differences change where the minimisation ends. |
    | `nspin = 2` | One channel at a time | Pass `spin=0` or `spin=1`, as the `spin_component` of `pw2wannier90.x`. |

    **The input**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Selective localization from the input, random projections | Not implemented | |
    | A `K_POINTS gamma` run | Error, also with SCDM | |
    | The Wannier functions on a real-space grid (`wannier_plot`), the position matrix $\mathbf r_{mn}(\mathbf R)$ | Not written | |
    | A site given as `c=x,y,z` | Cartesian in Å | This is the unit of a `.win` file of Wannier90, so the `.win` that `write_w90` writes gives `wannier90.x` the same site. Before the audit of 2026-11-20 the code read it in bohr, so an older call with a nonzero `c=` site now puts the orbital at another point. The same holds for `trials=` of the Landau levels. |
    | A first line `ang` or `bohr` in the list | Error | |
    | `zona` | In 1/bohr | This is how `pw2wannier90.x` reads it. The user guide of Wannier90 writes it in 1/Å. The default, 1, is the same number in both codes. |
    | A trial site far from the origin, with $\lvert\mathbf b\cdot\boldsymbol\tau\rvert \ge \pi$ for a neighbour $\mathbf b$ of the mesh, without `guiding_centres` | Warning | The spread formula of Wannier90 then puts the centre at the wrong image, in `wannier90.x` as here (on FeO a spread of 24.4 against 0.89 Å$^2$). Pass `engine_options=dict(guiding_centres=True)`, or move the site to its image nearest the origin. |

    **The onsite block and `_hr.dat`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `w.onsite(atom)` with an index that is not an atom of the cell, or an atom with no function | Error | The index starts at 0. |
    | `w.onsite(atom)` on SCDM functions | Error | SCDM functions have no trial orbitals, so they belong to no atom. |
    | `rotated(frame)` on a shell that is not whole ($t_{2g}$ alone), with a frame that is left-handed, not orthonormal or not $3\times3$, or on spinors | Error | A spinor block needs a rotation in spin beside the one in space. |
    | The two channels at `nspin = 2` with `projections="auto"` | Can keep different orbitals | `w_up.same_functions_as(w_down)` gives an error at the first function that differs, and the run warns when a semicore shell was cut on one channel alone. |
    | `write_hr` with a value that does not fit the format `F12.6` of Wannier90 | Error | |
    | The `_wsvec.dat` file | Not written | A reader of `_hr.dat` alone interpolates without `use_ws_distance`, as with the `_hr.dat` of Wannier90. |
    | A minimisation (`num_iter > 0`) for an onsite block | Works | Without the site symmetry it breaks the symmetry of the block by 4 to 54 meV on FeO, and it turns the two channels apart. Projection only keeps the symmetry to $10^{-10}$ eV. |
    | The minimisation | Runs in NumPy on the host | On silicon with twelve bands it takes 2 s, about four times `wannier90.x`. |

    **The automatic orbitals, `projections="auto"`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A species without `PP_PSWFC` orbitals, such as the SG15 files | Error | The automatic set needs the `PP_PSWFC` orbitals on every species. |
    | `"auto"` together with `dis_win`, `dis_froz` or `exclude_bands` | Error | `num_wann` must be the number of orbitals that are kept. |
    | A band that needs an orbital the file does not have (the $d$ component near X in silicon) | Works, with a large error | The automatic set uses only the orbitals of the file. Orbitals of higher $l$ cannot be added yet. |
    | A semicore shell | Cut or kept | It is found from the labels of the orbitals (`3S` beside `4S`). With `semicore="auto"`, the default, it is cut only if its bands are the lowest ones at every k-point, with most of their weight on it, and if they lie below all the other bands with a gap. This means that the lowest band above them, over all k-points, is higher than their highest band by more than the degeneracy tolerance. If the bands are not the lowest ones, the shell is kept, with a warning. If there is no gap, it is kept, and `w.semicore` says "overlaps the valence". |
    | `wannier90.x` redoing an automatic run from the `.win` file | Not possible | The states kept exactly and the states left out are chosen for each k-point, and the `.win` file has only energy windows. It can redo it when the sets are energy windows, for example with `proj_max=2.0, proj_min=0.0`. |

    **The symmetry**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `precond`, projections given as a name other than `"auto"` (so SCDM), `exclude_bands` given by hand, or a magnetic group whose operations need time reversal | Runs without the symmetry, with a warning | `symmetry=True` gives an error. |
    | A set of trial orbitals that the group does not map onto itself | Runs without the symmetry, with a warning | No rotation satisfies the constraint. `symmetry=True` gives an error. |
    | A band set, an outer window or a frozen window that cuts a degenerate multiplet at some k-point | Runs without the symmetry, with a warning | No rotation satisfies the constraint. `symmetry=True` gives an error. |
    | Frozen states with an irreducible representation that the trial orbitals do not have, at least as many times | Runs without the symmetry, with a warning | There is no symmetric rotation that keeps them. For bcc chromium with the automatic orbitals this happens with the default frozen window, 2 eV above the Fermi level. With `froz_above_edge=None` the symmetry is imposed. |
    | A `nosym` run | Nothing to impose | The group is the identity alone, so there is no warning. |
    | The time of the symmetric minimisation | About 2 to 4 times the free one | It is a loop in Python over the operations and the irreducible k-points. |
    | A frozen window together with symmetry | Works | This is not in Wannier90, so this part has no reference code. We checked it on identities instead (see "How we checked it"). |
    | Time reversal | Not imposed | On the GaAs example of Wannier90 the imaginary part of $H_{mn}(\mathbf R)$ is $3 \times 10^{-10}$ eV anyway. |

    **Selected columns of the density matrix, `projections="scdm"`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | SCDM with the default `symmetry=None` | Runs without the symmetry | The points the factorisation selects do not transform with the group. `symmetry=True` gives an error. |
    | Two equivalent points with the same weight | One is picked by rounding | A tie between equivalent points is broken by rounding, so another library or another input can pick other points with the same spread and different interpolated bands. |
    | `scdm_sigma` not positive, `scdm_mu` without `scdm_sigma`, `"isolated"` with either of them, an isolated metal without `num_wann` | Error | `scdm_mu` and `scdm_sigma` come together, and `"isolated"` takes neither. |
    | The automatic $\mu$ and $\sigma$ without the `PP_PSWFC` orbitals, or when $p$ never drops below 1/2 in the solved bands | Error | The fit needs both. |
    | An ultrasoft or PAW dataset | Works | SCDM uses the pseudo-wavefunctions on the grid, without the augmentation, as `pw2wannier90.x` does. |
    | Spinors | Error | |

## How we checked it

We checked the two halves apart, the matrices and the minimisation, against
`pw2wannier90.x` and `wannier90.x` of QE 7.5 and Wannier90 3.1.0, on the same inputs.
For given projections the spreads agree to $4 \times 10^{-7}$ Å$^2$ at most, and for
SCDM to $10^{-5}$ Å$^2$ at most, with the same spread also where the two codes select
different but equivalent grid points. A frozen window with
symmetry has no reference code, so we checked it on three identities. The numbers are
in the note below.

??? note "What we checked, and the numbers"

    The engine is the one of `wannier90.x`, a port of its Fortran. On the `.mmn`,
    `.amn` and `.eig` files of `pw2wannier90.x` it gives the spread of `wannier90.x`
    to $2 \times 10^{-8}$ Å$^2$ for diamond and $1.3 \times 10^{-7}$ Å$^2$ for silicon
    with the windows. Then `wannier90.x` itself, run on our files, gives the spread it
    gives on the files of `pw2wannier90.x`. These runs are without symmetry on both
    sides (`symmetry=False` here, no `site_symmetry` there):

    | cell | `wannier90.x` on `pw2wannier90.x` (Å$^2$) | `wannier90.x` on ours (Å$^2$) |
    |---|---|---|
    | diamond, 4 bands, ecut 40 Ry | 2.317428277 | 2.317428275 |
    | silicon, 12 to 8, norm-conserving | 16.053195110 | 16.053194713 |
    | silicon, 12 to 8, ultrasoft | 18.358070827 | 18.358070728 |
    | silicon, 12 to 8, PAW | 18.362772917 | 18.362772978 |

    The differences are those of two SCF runs, at most $4 \times 10^{-7}$ Å$^2$. The
    bands interpolated by this code from the matrices of `wannier90.x` agree with its
    `si_band.dat` to $9 \times 10^{-6}$ eV.

    For `projections="auto"` the reference is `pw2wannier90.x` with
    `atom_proj = .true.` and `atom_proj_ortho = .true.`, which writes the projections
    on the orthonormal atomic orbitals. That code writes the orbitals with the
    spherical harmonics of QE and these use the ones of Wannier90, so we compare
    $p_{m\mathbf k}$, averaged over each degenerate multiplet, which does not depend
    on that choice. On the 4x4x4 mesh:

    | cell | bands | largest difference of $p$ | mean difference |
    |---|---|---|---|
    | Si, norm-conserving | 16 | $1.1 \times 10^{-6}$ | $1.7 \times 10^{-7}$ |
    | Si, ultrasoft | 16 | $7.2 \times 10^{-8}$ | $1.0 \times 10^{-8}$ |
    | Al, norm-conserving | 8 | $1.5 \times 10^{-7}$ | $2.4 \times 10^{-8}$ |
    | Cr, ultrasoft, $3s$ excluded | 19 | $1.4 \times 10^{-7}$ | $1.0 \times 10^{-8}$ |

    For chromium `pw2wannier90.x` ran with `exclude_bands = 1` and
    `atom_proj_exclude(1) = 1`, the same cut as ours. When the kept and left-out
    states are energy windows, we can also give our files to `wannier90.x` with the
    same windows. On silicon with 14 bands it gives $\Omega = 16.253091461$ Å$^2$
    against our 16.253091603 Å$^2$ (ultrasoft: 16.380204649 against 16.380204793).
    The difference is the same, $1.4 \times 10^{-7}$ Å$^2$, at every convergence
    threshold. It is the conversion from bohr to Å: with the older value of the Bohr
    radius, 0.52917720859 Å instead of 0.529177210903 Å, our spread is that of
    `wannier90.x` to $10^{-9}$ Å$^2$.

    For `symmetry=True` we checked the same two halves. On the two site-symmetry
    examples of the Wannier90 test suite (GaAs, isolated, and H$_3$S, twenty bands to
    twelve) the engine gives the spreads of `wannier90.x` to every printed digit. On
    silicon our matrix $D$ is the one of `pw2wannier90.x` to $10^{-15}$, and the
    characters of $d$ agree to $3 \times 10^{-11}$. The whole chain of `pw.x`,
    `pw2wannier90.x` and `wannier90.x` with `site_symmetry` gives:

    | silicon, 12 to 8, outer window only | QE chain (Å$^2$) | this code (Å$^2$) |
    |---|---|---|
    | `Si:sp3` | 15.773697207 | 15.773696950 |
    | turned axes | 13.787202895 | 13.787202775 |

    A frozen window with symmetry is not in Wannier90, so for it we checked three
    identities that do not use the symmetric code. First, the frozen states must be in
    the subspace at every k-point, also at the points that are filled from the star.
    Second, the projector on the subspace must obey
    $P(g\mathbf k) = d\, P(\mathbf k)\, d^\dagger$. Third, the result must be a
    stationary point of the normal disentanglement without symmetry. This holds
    because $\Omega_I$ itself has the symmetry of the crystal, so a stationary point
    among the symmetric subspaces is one among all subspaces. We test it with the
    residual $|(1-P) Z P|$ of the free problem and with one free step from the
    symmetric result. On the H$_3$S example of Wannier90, with the outer window to
    65 eV and the frozen window to 20 eV:

    | check | value |
    |---|---|
    | frozen states, $\max_{\mathbf k} \lvert (1 - U U^\dagger) E_F \rvert$ | $1.2 \times 10^{-11}$ |
    | $\lvert P(g\mathbf k) - d P(\mathbf k) d^\dagger \rvert$ | $1.5 \times 10^{-11}$ |
    | residual $\lvert (1-P) Z P \rvert$ | $2.5 \times 10^{-6}$ |
    | change of $\Omega_I$ in one free step | $-4 \times 10^{-11}$ Å$^2$ |
    | $\Omega_I$, symmetric and free | 3.6431179138 and 3.6431179138 Å$^2$ |

    The residual is small but not zero because the loop stops at $10^{-10}$ in
    $\Omega_I$, which is quadratic in the error of the subspace. The wrong way to do
    it, the free result symmetrised afterwards, loses the frozen states (0.38) and
    gives $\Omega_I = 4.66$ Å$^2$, so these checks do see the difference. On silicon
    the frozen states stay exact to $3 \times 10^{-13}$ with the frozen window and
    with the automatic set, on 4x4x4 and 6x6x6 meshes.

    For `projections="scdm"` the reference is `pw2wannier90.x` with
    `scdm_proj = .true.` and the same $\mu$ and $\sigma$, then `wannier90.x` with
    `dis_num_iter = 0` and the same convergence settings. For silicon we ran the
    `pw.x` nscf on the 16x16x16 grid of our SCF (`nr1 = nr2 = nr3 = 16`). Without this
    the `nosym` nscf of `pw.x` uses a 15x15x15 grid, and the points move. On the
    4x4x4 mesh:

    | case | QE chain (Å$^2$) | this code (Å$^2$) | `wannier90.x` on ours (Å$^2$) | same points |
    |---|---|---|---|---|
    | diamond, 4 bands, isolated | 2.349146274 | 2.349146410 | 2.349146389 | no |
    | Si, 4 bands, isolated | 6.385637632 | 6.385638001 | 6.385637946 | yes |
    | Si, 16 bands to 8, erfc | 20.007424685 | 20.007425199 | 20.007425024 | 4 of 8 |
    | Si, 12 bands to 8, erfc | 20.037985411 | 20.037994814 | 20.037994640 | 4 of 8 |
    | Al, 8 bands to 4, erfc | 7.095953075 | 7.095953145 | 7.095953083 | no |

    Where the points differ, they are equivalent by symmetry. The columns at these
    points give the same pivots $|R_{jj}|$ of the factorisation to $10^{-9}$, so the
    two LAPACK libraries break a tie in a different way. The spread does not see this,
    but the interpolated bands do: along L-$\Gamma$-X they differ from those of the QE
    chain by up to 0.11 eV (Si, 16 bands) and 0.32 eV (Al). With the points of
    `pw2wannier90.x` given to our code the bands agree to $2 \times 10^{-5}$ eV and
    the spread to $5 \times 10^{-7}$ Å$^2$. So the SCDM model is fixed only up to this
    choice of tied points.

    For the onsite block and `_hr.dat`:

    | What we checked | Against | Agreement |
    |---|---|---|
    | `rotated(frame)` for $d$ in the axes of the cube and of a trigonal site, and for $sp^3$ | The functions of Wannier90 written as polynomials and integrated on the sphere, with a generic rotation | Below $10^{-12}$. The transposed rotation misses by more than 0.1. |
    | `write_hr` on the silicon matrices of the tests | The `_hr.dat` of `wannier90.x` 3.1.0 on the same matrices | The same 5962 lines, R-vectors and degeneracies. The values agree to $7\times10^{-6}$ eV, the distance between the two minimisations. Read back, the file gives the hoppings to $5\times10^{-7}$ eV. |
    | `w.onsite(atom)` for a projection-only set | The block built by hand from $A$ and the eigenvalues, with another algorithm for the orthonormal rotation | $10^{-13}$ Ry on silicon, below $5\times10^{-12}$ eV on FeO. |
    | `get_wannier` at `nspin = 2` with a $U$, on silicon held at a moment of 0.4 | The SCF eigenvalues, k-point by k-point | $3\times10^{-6}$ Ry. Without the occupation matrix of the run it misses by 0.28 Ry. |
    | The onsite block of FeO in the $a_{1g}$ state, $4\times4\times4$ | The 12 operations of the site | Each doublet degenerate to $3\times10^{-10}$ eV. Fe1 in one channel equals Fe2 in the other to $2\times10^{-5}$ eV, as the antiferromagnetic order requires. |

## Things to try

- **A denser Wannier mesh.** In the snippet of the section on $sp^3$ orbitals, change
  `divisions=(4, 4, 4)` to `divisions=(6, 6, 6)`. The figure of silicon says that
  $\Omega$ grows from 16.06 to 19.49 Å$^2$. Does $\Omega_I$ grow too, although the
  bands are the same? The finite-difference spread is a sum over the neighbours
  $\mathbf b$ of each k-point, so what changes is how well this sum samples the
  Brillouin zone.
- **Start the bonds of diamond from one atom.** In the diamond snippet, replace the
  four $s$ orbitals `bonds` by the four hybrids of one atom,
  `["f=0.125,0.125,0.125:sp3"]`. The four valence bands are isolated, so $\Omega_I$
  cannot change. One carbon atom is not a whole orbit of the group, because the
  operations that exchange the two atoms map it onto the other one. So the run gives a
  warning, runs without the symmetry and has `w.nsym` equal to 1. Do the four centres
  still move to the bond centres, with the same spread of 0.5873 Å$^2$, or does the
  minimisation stop at another minimum?
- **Minimise the functions of FeO.** In the snippet of the crystal field, set
  `num_iter=200, dis_num_iter=400`. Do the two doublets of the minority channel stay
  degenerate, and how far do the levels move from the projection-only ones?

The notebooks for this page are
[58, Wannier functions of silicon](https://github.com/joselado/defuqumat/blob/master/notebooks/58_wannier_functions.ipynb)
and
[59, Wannier functions with symmetry](https://github.com/joselado/defuqumat/blob/master/notebooks/59_wannier_symmetry.ipynb).
Notebook 59 shows the spreads of the four runs without a frozen window, and then the
frozen window and the automatic orbitals with symmetry.
