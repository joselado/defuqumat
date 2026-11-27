# Topology

What do the occupied bands of an insulator know, besides their energies? They
know how the Bloch states turn when $\mathbf k$ moves, and this gives integers
that no small change of the crystal can change. In this page we first see where
such an integer comes from, in a model with two levels, and in which materials
it shows up as a quantized Hall conductance or as conducting edges. Then we
compute the Berry curvature and the quantum metric of AlAs and of silicon, the
Chern number of a plane of the Brillouin zone, and the $\mathbb Z_2$ invariant
of a Bi(111) bilayer, in two dimensions and in three.

| | In short |
|---|---|
| **What we compute** | The Berry curvature $\Omega(\mathbf k)$ and the quantum metric $g_{ab}(\mathbf k)$ of the occupied bands, the Chern number $C$ of a plane, and the $\mathbb Z_2$ invariants $\nu$ and $(\nu_0;\nu_1\nu_2\nu_3)$ |
| **What measures it** | The Hall conductance gives $C$, in units of $e^2/h$. The conductance of the edges and ARPES on the surface states give $\nu$. Circular dichroism sees where the curvature is in the zone. Optical absorption gives the localization tensor. |
| **Where it appears** | Quantum Hall systems (GaAs heterostructures, graphene), magnetic topological insulator films (Cr-doped (Bi,Sb)$_2$Te$_3$), quantum spin Hall insulators (HgTe wells, WTe$_2$ monolayers), Bi$_2$Se$_3$, MoS$_2$ monolayers |
| **The calls** | `calc.get_berry_curvature()`, `calc.get_quantum_metric()`, `calc.get_chern()`, `calc.get_z2()`, `calc.get_z2_3d()` |

## A phase that the bands keep

Let us take the simplest case, a model with two levels at each $\mathbf k$. Its
Hamiltonian is $H(\mathbf k) = \mathbf d(\mathbf k)\cdot\boldsymbol\sigma$, with
$\boldsymbol\sigma$ the Pauli matrices. The two energies are
$\pm|\mathbf d|$, and the lower state is the spinor that points against
$\mathbf d$. So the energies know the length of $\mathbf d$, and the state
knows only its direction, which is a point on a sphere.

We now move $\mathbf k$ around a small closed loop, a plaquette of four
k-points. The direction of $\mathbf d$ draws a closed loop on the sphere, and
the state comes back to itself, but with a phase. We get this phase from the
overlaps between neighbouring states around the loop:

$$
\gamma = -\arg\Big[
  \langle u_{\mathbf k}|u_{\mathbf k+\mathbf b_1}\rangle
  \langle u_{\mathbf k+\mathbf b_1}|u_{\mathbf k+\mathbf b_1+\mathbf b_2}\rangle
  \langle u_{\mathbf k+\mathbf b_1+\mathbf b_2}|u_{\mathbf k+\mathbf b_2}\rangle
  \langle u_{\mathbf k+\mathbf b_2}|u_{\mathbf k}\rangle\Big] ,
$$

meaning that each state appears once as a bra and once as a ket, so the phase
that we choose for each state drops out. For two levels $\gamma$ is half the
solid angle $\Omega_s$ that the direction of $\mathbf d$ sweeps on the sphere.
This is what is called the Berry phase, and the phase per unit area of the loop
is the Berry curvature $\Omega(\mathbf k)$.

![Sketch: the Berry phase of a plaquette of four k-points, the solid angle that the direction of d sweeps on the sphere, and the curvature of a massive Dirac cone.](img/topology_sketch_berry.png#only-light)
![Sketch: the Berry phase of a plaquette of four k-points, the solid angle that the direction of d sweeps on the sphere, and the curvature of a massive Dirac cone.](img/topology_sketch_berry-dark.png#only-dark)

In the left panel we go around the plaquette counter-clockwise, and each arrow
is one overlap. The model is
$\mathbf d = (\sin k_1, \sin k_2, m + \cos k_1 + \cos k_2)$ with $m = -1.2$,
on a plaquette of side 1 rad around $\Gamma$, and the phase of the lower level
is $\gamma = 0.883$ rad. The middle panel shows the direction of $\mathbf d$ at
the four corners, with the same colors. The four directions enclose a solid
angle $\Omega_s = 1.765$, which is twice $\gamma$. For the upper level the sign
is the opposite. The right panel is the curvature of the lower level of a
massive Dirac cone, $\mathbf d = (k_1, k_2, m)$, for two values of the gap
$2m$. The curvature sits where the gap is smallest. A smaller gap makes the
peak higher and narrower, and the area under it stays $\pi$.

What does this give for a whole band? Over the whole Brillouin zone, which is a
closed surface, the direction of $\mathbf d$ covers the sphere a whole number
of times. So the integral of the curvature is $2\pi$ times an integer, the
Chern number $C$. One Dirac cone gives the area $\pi$, half a unit, so $C$
changes by one when the gap of a cone closes and opens again with the other
sign of $m$. This is why an invariant can change only when a gap closes.

??? example "Code of this figure (docs/figures/topology_sketch_berry/)"

    ```python title="plot.py"
    --8<-- "topology_sketch_berry/plot.py"
    ```

## Where topology appears

- **The quantum Hall effect.** In a two-dimensional electron gas in a strong
  magnetic field, for example in a GaAs heterostructure or in graphene, the
  Hall conductance is $C\,e^2/h$ with an integer $C$. Each Landau level of a
  free electron is a band with $C = 1$, as we compute in
  [Landau levels in a magnetic field](magnetic-field.md). Transport sees the
  plateaus.
- **Magnetic topological insulator films.** In thin films of
  (Bi,Sb)$_2$Te$_3$ doped with chromium the Hall conductance is $e^2/h$ with
  no applied field, at very low temperature. Here the magnetization and
  spin-orbit coupling give the bands a Chern number. This is what is called the
  quantum anomalous Hall effect.
- **Quantum spin Hall insulators.** HgTe quantum wells thicker than about
  6.3 nm have an edge conductance close to $2e^2/h$ while the bulk is an
  insulator. A monolayer of WTe$_2$ shows the same edge conduction up to about
  100 K. These crystals have time-reversal symmetry, so $C = 0$, and the
  invariant is $\nu = 1$.
- **Three-dimensional topological insulators.** Bi$_2$Se$_3$ has a bulk gap of
  about 0.3 eV and one Dirac cone on its surface, which ARPES sees. Spin-resolved
  ARPES also sees that the spin turns with the momentum around the cone.
- **Curvature without an integer.** A monolayer of MoS$_2$ has time reversal
  and no inversion centre. Its Chern number is zero, but the curvature has
  opposite signs in the two valleys K and K'. Circularly polarized light then
  excites one valley only, and a current makes the two valleys drift to
  opposite sides, which is the valley Hall effect.

In all these cases the bulk is an insulator and the integer is a property of
its occupied bands. What the experiments see is at the boundary: a Hall
conductance carried by the edges, or a surface state in ARPES. So the
calculation of this page is a bulk calculation, and it tells what must happen
at the edge.

## The Berry curvature

We now write the curvature for the occupied bands of a crystal. We start with
the Berry connection, which says how the periodic part $u_{n\mathbf k}$ of a
Bloch state changes its phase when $\mathbf k$ moves. Its curl is the Berry
curvature:

$$
\mathbf A(\mathbf k) = i \sum_{n\,\rm occ}
  \langle u_{n\mathbf k}|\nabla_{\mathbf k} u_{n\mathbf k}\rangle,
\qquad
\Omega(\mathbf k) = \big(\nabla_{\mathbf k}\times\mathbf A\big)_\perp .
$$

$\Omega$ is the component normal to a plane of the zone, so it is a field over
that plane, in units of an area (bohr$^2$). The overlap of two neighbouring
states is $\langle u_{\mathbf k}|u_{\mathbf k+d\mathbf k}\rangle =
e^{-i\mathbf A\cdot d\mathbf k}$, which is where the minus sign of $\gamma$ in
the first section comes from. We compute the curvature from the sum over the
empty bands,

$$
\Omega_n(\mathbf k) = -2\,{\rm Im}\sum_{m\neq n}
  \frac{\langle\psi_n|\partial_{k_1}H|\psi_m\rangle\,
        \langle\psi_m|\partial_{k_2}H|\psi_n\rangle}
       {(\varepsilon_n-\varepsilon_m)^2},
\qquad
\Omega = \sum_{n\,\rm occ}\Omega_n ,
$$

which is the Kubo form. The denominator says the same as the sketch: the
curvature is large where an occupied and an empty band come close. For an
ultrasoft or PAW dataset the code adds the terms with the $\mathbf k$
derivative of the overlap operator. The curvature acts on an electron like a
magnetic field in $\mathbf k$ space, so it gives the anomalous velocity, and
its integral over the occupied states is the anomalous Hall conductivity. Where
it sits in the zone is what the valley Hall effect and circular dichroism in
photoemission see.

Symmetry decides a lot here. Time reversal gives
$\Omega(-\mathbf k) = -\Omega(\mathbf k)$ and inversion gives
$\Omega(-\mathbf k) = \Omega(\mathbf k)$, so a crystal with both has zero
curvature at every $\mathbf k$. Here we take AlAs, which has time reversal but no
inversion centre, so its curvature is not zero point by point. The As atom is
at $(a/4)(1,1,1)$ in cartesian coordinates, so we give the positions in
angstrom. We compute the curvature with `calc.get_berry_curvature()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.575 * bohr
alas = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Al", (0, 0, 0)), ("As", (a / 4, a / 4, a / 4))],
    pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
    pseudo_dir="tests/data/pseudo",
    ecut=10.0 * RY_TO_EV, kmesh=(4, 4, 4), conv_thr=1e-10)
omega = alas.get_berry_curvature(shape=(24, 24), nbnd=20, method="kubo")
print(omega.curvature.shape)
print(f"max |Omega|    {np.abs(omega.curvature).max():.4f}")
print(f"truncation     {omega.truncation:.4f}")
print(f"sum of the map {omega.chern_number:.2e}")
```

```
(24, 24)
max |Omega|    1.3605
truncation     0.0199
sum of the map 2.81e-06
```

The map has one value at each of the $24\times24$ points of the plane, and its
largest value, 1.3605 in the units of `omega.curvature`, which here differ from
bohr$^2$ by 0.15%, is of order one, so the curvature of AlAs is not small. The
Chern number from this map, `omega.chern_number`, which is the mean of the map
divided by $2\pi$, is $2.8\times10^{-6}$, which is close to zero but not zero. Time reversal makes the map odd, so on this mesh the
sum would be exactly zero. The small rest is the value at $\Gamma$, 0.0099 bohr$^2$,
where time reversal requires zero, so it is the numerical error of the map. We come back
to this in the section on the Chern number. AlAs runs here at 10 Ry on a $4\times4\times4$
mesh of the SCF, so the map is a picture of the symmetry and not a converged
curvature.

??? note "The keywords of `get_berry_curvature`, and what the result holds"

    The keywords of `get_berry_curvature` are:

    - **`shape`**: the mesh of the plane, $(n_1, n_2)$ points along the two crystal
      directions that span it.
    - **`axis`, `offset`**: the crystal direction that is held fixed, and its value.
      If you do not give them, the plane is $k_3 = 0$, spanned by
      $\mathbf b_1$ and $\mathbf b_2$.
    - **`method`**: `"kubo"` for the map above, or `"fhs"` for the lattice
      construction of the section on the Chern number. If you do not give it,
      the code uses `"fhs"`.
    - **`nbnd`**: the number of bands of the Kubo sum. The sum over empty bands
      stops at `nbnd`, so you add bands until the truncation is small.
    - **`nocc`**: the number of occupied bands. If you do not give it, the code
      divides the number of electrons by two, or by one for a spinor run.

    `omega.curvature` is the map, with shape $(n_1, n_2)$, in units where its mean
    divided by $2\pi$ is the Chern number, so you divide it by the area
    $|\mathbf b_1\times\mathbf b_2|$ of the plane to have it in bohr$^2$.
    `omega.curvature_by_band` has one more axis for the occupied bands, and
    `omega.truncation` is the largest change of the map when the highest empty band
    is left out, relative to the largest value of the map. Here it is 0.0199, so
    with 20 bands the last empty band still changes the map by 2%.
    `omega.plot()` draws the map.

![The Berry curvature of AlAs and of silicon on the plane k3 = 0.](img/topology_berry_map.png#only-light)
![The Berry curvature of AlAs and of silicon on the plane k3 = 0.](img/topology_berry_map-dark.png#only-dark)

The figure shows the plane $k_3 = 0$, spanned by $\mathbf b_1$ and
$\mathbf b_2$, with $\Gamma$ in the middle, on the $24\times24$ mesh of the
snippet, and both panels have the same color scale. On the left we see AlAs.
The curvature reaches 1.36 bohr$^2$, with the largest values at
$(k_1, k_2) = (\pm 1/8, \mp 1/8)$, and each red lobe has a blue lobe at
$-\mathbf k$, so the map is odd, as time reversal requires. This is why the
integral is zero while the map is of order one. The white line on the diagonal
$k_1 = k_2$ lies in a mirror plane of zincblende, which changes the sign of
$\Omega$, so away from $\Gamma$ the curvature there is zero to $10^{-8}$
bohr$^2$, and away from $\Gamma$ on the lines $k_1 = 0$ and $k_2 = 0$ it is
below 0.003 bohr$^2$. At $\Gamma$ itself we get 0.0099 bohr$^2$, 0.7% of the largest
value, where time reversal requires zero, so this is the size of the numerical
error of this map. On the right
we see silicon, with inversion and time reversal, and its curvature is below
$6\times10^{-8}$ bohr$^2$ at every point. So silicon has no Berry curvature at
all, which is a stronger statement than a zero integral.

??? example "Code of this figure (docs/figures/topology_berry_map/)"

    ```python title="compute.py"
    --8<-- "topology_berry_map/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "topology_berry_map/plot.py"
    ```

## The quantum metric

Let us now ask how fast the occupied bands change as $\mathbf k$ moves, and not
only how their phase winds. The answer is the quantum geometric tensor of the
occupied bands:

$$
Q_{ab}(\mathbf k) = \sum_{n\,\rm occ}
  \langle \partial_a u_{n\mathbf k}|\,(1 - P_{\mathbf k})\,|\partial_b u_{n\mathbf k}\rangle,
\qquad
P_{\mathbf k} = \sum_{n\,\rm occ} |u_{n\mathbf k}\rangle\langle u_{n\mathbf k}| .
$$

Its imaginary part is the Berry curvature of the previous section,
$\Omega_{ab} = -2\,{\rm Im}\,Q_{ab}$, and its real part is the quantum metric
$g_{ab} = {\rm Re}\,Q_{ab}$. The metric is the distance between the occupied
bands at $\mathbf k$ and at $\mathbf k + d\mathbf k$, meaning that
$ds^2 = g_{ab}\,dk_a\,dk_b$. In the picture of two levels, the curvature is the
area that the direction of $\mathbf d$ sweeps on the sphere, and the metric is
the length of its path. Written with the empty bands it is the real part of
the same sum as the Kubo curvature:

$$
g_{ab}(\mathbf k) = {\rm Re}\sum_{n\,\rm occ}\sum_{m\,\rm empty}
  \frac{\langle\psi_n|\partial_{k_a}H|\psi_m\rangle\,
        \langle\psi_m|\partial_{k_b}H|\psi_n\rangle}
       {(\varepsilon_n-\varepsilon_m)^2} .
$$

The metric is not zero in silicon, because it does not need a broken
symmetry. Its average over the zone, divided by the number of occupied bands,
is the localization tensor of Resta and of Souza, Wilkens and Martin:

$$
\langle r_a r_b\rangle_c = \frac{1}{N_e}\sum_{\mathbf k} w_{\mathbf k}
  \sum_{n,m} f_n (1 - f_m)\,
  \frac{{\rm Re}\,\big(v^a_{nm} v^b_{mn}\big)}{(\varepsilon_m-\varepsilon_n)^2} .
$$

This is the spread of the position of an electron, in bohr$^2$. It is finite
in an insulator and infinite in a metal, so it is the number that separates the
two. It is also measured, because it is the inverse-frequency moment of the
optical absorption,
$\langle r_a r_b\rangle_c = \frac{\hbar V}{\pi e^2 N_e}\int_0^\infty
\frac{d\omega}{\omega}\,{\rm Re}\,\sigma_{ab}(\omega)$. Its trace times the
number of Wannier functions is $\Omega_I$, the part of the Marzari-Vanderbilt
spread that no choice of Wannier functions can lower, and Wannier90 prints it
as "Omega I". We compute it with `calc.get_quantum_metric()`:

```python
si = Calculator.from_keywords(
    lattice="fcc", a=5.43,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=163.3, kmesh=(12, 12, 12),
)
metric = si.get_quantum_metric(nbnd=30)
print(np.round(metric.localization_tensor, 4))
print(f"Omega_I      {metric.spread_invariant_angstrom2:.3f} A^2")
print(f"truncation   {metric.truncation:.1e}")
```

```
[[ 2.5829 -0.     -0.    ]
 [-0.      2.5829 -0.    ]
 [-0.     -0.      2.5829]]
Omega_I      8.680 A^2
truncation   1.1e-04
```

The tensor is diagonal with three equal elements, as the cubic symmetry
requires, and $\langle x^2\rangle_c = 2.58$ bohr$^2$ means that an electron of
silicon is spread over about 1.6 bohr along each axis. `metric.metric` is
$g_{ab}(\mathbf k)$ at each k-point, `metric.localization_length` gives the
square roots of the principal values, and `.truncation` says how much the
tensor changes when the highest band is dropped from the sum. With 30 bands
this is $10^{-4}$ of the tensor.

The sum over k-points converges slowly, because the metric has a sharp peak at
$\Gamma$. On silicon we get 2.681, 2.593, 2.566 and 2.554 bohr$^2$ on the meshes
$8^3$, $10^3$, $12^3$ and $16^3$ (at $a = 5.40$ Å), so a $12^3$ mesh is within
0.5% of the $16^3$ value.

There is a second route that needs no empty bands. The overlap between the
occupied bands at two neighbouring k-points of a mesh is
${\rm Tr}\,P_{\mathbf k}P_{\mathbf k+\mathbf b} = N - b_a b_b\, g_{ab} + \dots$,
so the overlaps give the metric directly. This is the formula Wannier90 uses for
$\Omega_I$. We ask for it with `method="overlap"`:

```python
for n in (8, 12, 16):
    overlap = si.get_quantum_metric(method="overlap", divisions=(n, n, n))
    print(n, f"{overlap.localization_tensor[0, 0]:.4f}")
```

```
8 2.2539
12 2.4239
16 2.4909
```

This route converges from below, with an error that falls as $1/N^2$, and the
sum over empty bands converges from above. Extrapolated in $1/N^2$, the meshes
12 and 16 give 2.577 bohr$^2$, which is the 2.583 of the first route to 0.2%.
The two routes share only the occupied bands, so this agreement checks the sum
over empty bands and its truncation.

We now look at where in the zone the metric is large. The figure shows the
trace of $g_{ab}(\mathbf k)$ along L-$\Gamma$-X for diamond, silicon and AlAs,
from `get_quantum_metric(kpoints=calc.kpath("L-G-X", 81), nbnd=30)`.

![The trace of the quantum metric along L-Gamma-X for diamond, silicon and AlAs.](img/topology_quantum_metric.png#only-light)
![The trace of the quantum metric along L-Gamma-X for diamond, silicon and AlAs.](img/topology_quantum_metric-dark.png#only-dark)

All three curves have their maximum at $\Gamma$, where the direct gap is
smallest: 217 bohr$^2$ for silicon (direct gap on the path 2.58 eV), 208 for
AlAs (2.16 eV) and 67 for diamond (5.55 eV). Away from $\Gamma$ the metric is
two to four times smaller. So most of the spread of the electrons comes from
the states near the smallest direct gap, which is why the mesh has to resolve
$\Gamma$ well. The localization tensors in the legend are on a $12^3$ mesh.
Diamond, with the largest gap, has the most localized electrons, 0.85
bohr$^2$. AlAs, with its ionic bond, is a little more localized than silicon,
2.42 against 2.58 bohr$^2$, even though its direct gap on the path is smaller.
So the gap gives the trend, and the bond gives the rest.

??? example "Code of this figure (docs/figures/topology_quantum_metric/)"

    ```python title="compute.py"
    --8<-- "topology_quantum_metric/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "topology_quantum_metric/plot.py"
    ```

## The Chern number

Let us now integrate the curvature over the plane. The integral is the Chern
number:

$$
C = \frac{1}{2\pi}\int_{\rm BZ} \Omega(\mathbf k)\, d^2k \in \mathbb Z .
$$

$C$ is an integer, and it can change only when the gap closes. For a
two-dimensional insulator it gives the quantized Hall conductance,
$\sigma_{xy} = C\,e^2/h$, and it counts the chiral edge states.

![Sketch: the levels of a ribbon of a two-band model without and with a Chern number, and the direction of the two edge states.](img/topology_sketch_edge.png#only-light)
![Sketch: the levels of a ribbon of a two-band model without and with a Chern number, and the direction of the two edge states.](img/topology_sketch_edge-dark.png#only-dark)

The sketch shows what the integer means at a boundary. The model has two
bands on a square lattice,
$\mathbf d = (\sin k_x, \sin k_y, m + \cos k_x + \cos k_y)$, and we cut it into
a ribbon of 30 rows. For $m = 3$ the lower band has $C = 0$, and the ribbon has
a gap with no state in it, as in the left panel. For $m = 1$ the lower band has
$C = -1$, and two states cross the gap, as in the middle panel. The blue one
lives on the lower edge and the orange one on the upper edge. The right panel
shows their velocities, the slopes $dE/dk_x$: the two edges carry states that
move in opposite directions. An electron on one edge has no state to scatter
back into, which is why the Hall conductance is quantized. The number of these
states on an edge is $|C|$, and the sign of $C$ sets the direction.

??? example "Code of this figure (docs/figures/topology_sketch_edge/)"

    ```python title="plot.py"
    --8<-- "topology_sketch_edge/plot.py"
    ```

A sum of the Kubo map over a mesh is not an integer, so we compute $C$ in a
different way, with the lattice construction of Fukui, Hatsugai and Suzuki.
This is the plaquette of the first section, now with all the occupied bands.
We take the overlap matrices of the occupied states at neighbouring points of
the mesh,

$$
M^{(\mathbf k,\mathbf k')}_{mn} = \langle u_{m\mathbf k}|\hat S|u_{n\mathbf k'}\rangle ,
\qquad
C = -\frac{1}{2\pi}\sum_{\square}
  \arg\Big[\det M^{(\mathbf k,\mathbf k+\mathbf b_1)}
           \det M^{(\mathbf k+\mathbf b_1,\mathbf k+\mathbf b_1+\mathbf b_2)}
           \det M^{(\mathbf k+\mathbf b_1+\mathbf b_2,\mathbf k+\mathbf b_2)}
           \det M^{(\mathbf k+\mathbf b_2,\mathbf k)}\Big],
$$

where $\mathbf b_1$, $\mathbf b_2$ are here the steps of the mesh and each phase
is taken in $(-\pi, \pi]$. The sum of the phases around all the plaquettes is a
multiple of $2\pi$, so $C$ is an exact integer on any mesh, and the mesh only
sets how well the curvature is resolved. A determinant also does not depend on
how the states of a degenerate level are mixed. We compute it with
`calc.get_chern()`:

```python
print(f"Chern number   {alas.get_chern(shape=(24, 24)):.2e}")
```

```
Chern number   -4.12e-17
```

On the same $24\times24$ mesh, the lattice construction gives $-4.1\times10^{-17}$,
which is zero to the last digit, against $2.8\times10^{-6}$ for the sum of the
Kubo map. The two numbers come from the same states. The lattice construction
gives an integer on any mesh, while the sum of the Kubo map carries the numerical
error of the map at $\Gamma$. AlAs is not magnetic, so $C = 0$ by time reversal. A nonzero
Chern number needs broken time reversal, which in a crystal usually means a
magnetization together with spin-orbit coupling, or a noncoplanar magnetic
order, so you compute it on a noncollinear magnetic run. If you only want the integer, `get_chern` is the call
to use, and `get_berry_curvature(method="fhs")` gives the same construction
together with the phase of each plaquette in `.flux`.

## The Z2 invariant

We now take an insulator with time-reversal symmetry. Its Chern number is zero,
but with spin-orbit coupling it can still be topological, and the invariant
that says so is $\nu\in\mathbb Z_2$, which is 0 or 1. A two-dimensional insulator
with $\nu = 1$ is a quantum spin Hall insulator, which has a pair of helical
edge states that a measurement of the edge conductance, $2e^2/h$, sees. You can
think of it as two copies of the ribbon of the sketch above, one for each spin,
with opposite Chern numbers. Each edge then has two states that move in
opposite directions with opposite spins, and time reversal forbids the
scattering between them.

How does a band structure get $\nu = 1$? The simplest picture is a band
inversion. We take a crystal with an inversion centre, so that at each of the
time-reversal-invariant momenta $\Gamma_i$ a state is even or odd. In the model
of the sketch below, with an even and an odd orbital on each site, the occupied
band of the normal insulator has the same parity at all of them. If the two
bands exchange their order at one momentum only, the occupied band has there
the other parity, and it cannot be deformed back without closing the gap. In a
general crystal the parity at one momentum depends on where we put the
inversion centre, and only the product over the momenta has a meaning.

![Sketch: the two bands of a model before, at and after a band inversion at Gamma, with the parity of the occupied band at the time-reversal-invariant momenta.](img/topology_sketch_inversion.png#only-light)
![Sketch: the two bands of a model before, at and after a band inversion at Gamma, with the parity of the occupied band at the time-reversal-invariant momenta.](img/topology_sketch_inversion-dark.png#only-dark)

The sketch is a model with an even and an odd orbital on a square lattice, one
spin block of the model of Bernevig, Hughes and Zhang. The color is the parity
of the state, and the signs are the parity of the occupied band at X, $\Gamma$
and M. In the left panel the occupied band is even everywhere, so the product
of the four parities is $+1$ and $\nu = 0$. In the middle panel the gap closes
at $\Gamma$. In the right panel the two bands have exchanged their order at
$\Gamma$: the occupied band is odd there and even at X, Y and M, so the product
is $-1$ and $\nu = 1$. In a real material the relativistic terms do this by
pushing a level of one parity through a level of the other, both in HgTe and in
Bi$_2$Se$_3$ at $\Gamma$. In HgTe these are the mass-velocity and Darwin terms as
well as spin-orbit coupling, and in Bi$_2$Se$_3$ above all spin-orbit coupling. In
a HgTe well the thickness decides the order, which is inverted above about 6.3 nm.

??? example "Code of this figure (docs/figures/topology_sketch_inversion/)"

    ```python title="plot.py"
    --8<-- "topology_sketch_inversion/plot.py"
    ```

This is the simplest way to compute $\nu$, and it needs an inversion centre.
Each Kramers pair of occupied bands has a parity $\xi_{2n} = \pm 1$ at each of
the time-reversal-invariant momenta $\Gamma_i$, and Fu and Kane showed that

$$
(-1)^{\nu} = \prod_i \delta_i ,
\qquad
\delta_i = \prod_{n\,\rm occ}^{\rm Kramers} \xi_{2n}(\Gamma_i),
$$

with four $\Gamma_i$ in two dimensions and eight in three. This needs the states
at these points only, so it is cheap and has no mesh. Here we take a freestanding
buckled Bi(111) bilayer, which is predicted to be a quantum spin Hall insulator.
The run has `noncolin`, `lspinorb` and a fully relativistic pseudopotential,
which is what `spin_orbit=True` asks for. We compute it with `calc.get_z2()`:

```python
a = 8.201308 * bohr
bilayer = Calculator.from_keywords(
    lattice="hexagonal", a=a, c=3 * a,
    atoms=[("Bi", (1 / 3, 2 / 3, 0.066820276498)),
           ("Bi", (2 / 3, 1 / 3, -0.066820276498))],
    pseudos={"Bi": "Bi.rel-pbe-dn-rrkjus_psl.1.0.0.UPF"},
    pseudo_dir="tests/data/pseudo",
    ecut=20.0 * RY_TO_EV, ecutrho=160.0 * RY_TO_EV, kmesh=(6, 6, 1),
    smearing=0.005 * RY_TO_EV, spin_orbit=True, conv_thr=1e-8)
z2 = bilayer.get_z2(method="parity")
print(z2)
for k, delta in z2.deltas.items():
    print(np.round(k, 3), delta)
```

```
nu = 1
[0. 0. 0.] -1
[0.  0.5 0. ] 1
[0.5 0.  0. ] 1
[0.5 0.5 0. ] 1
```

The four momenta are $\Gamma$ and the three $M$ points of the hexagonal plane
$k_3 = 0$, in units of $\mathbf b_1$, $\mathbf b_2$ and $\mathbf b_3$. The
product of the parities of the occupied Kramers pairs is $-1$ at $\Gamma$ and
$+1$ at the three $M$ points, so the product of the four $\delta_i$ is $-1$ and
$\nu = 1$. Only $\Gamma$ differs from the others, so the order of the states
of opposite parity across the gap is inverted at $\Gamma$, which is what is
called a band inversion, as in the right panel of the sketch. So the bilayer is a quantum spin Hall insulator
at this cutoff and on this $6\times6$ mesh of the SCF. The cutoff, 20 Ry, is
below what this pseudopotential needs, and the geometry is not relaxed, so the
integer is what we trust here and not the size of the gap.

### The flow of the Wannier charge centres

The second way needs no inversion centre. We take a line of k-points along
$\mathbf b_1$ at a fixed $k_2$, which is a closed loop, and the phases of the
eigenvalues of the product of overlaps around it are the positions of the
hybrid Wannier charge centres along $\mathbf a_1$. We then move $k_2$ from 0 to
1/2, which pumps the centres. In a trivial insulator each centre comes back to
where it started. With $\nu = 1$ the Kramers partners switch, so a horizontal
line in the gap of the centres is crossed an odd number of times.

![Sketch: the Wannier charge centres of a model with two occupied bands against k2, for a trivial insulator and for a quantum spin Hall insulator.](img/topology_sketch_flow.png#only-light)
![Sketch: the Wannier charge centres of a model with two occupied bands against k2, for a trivial insulator and for a quantum spin Hall insulator.](img/topology_sketch_flow-dark.png#only-dark)

The sketch shows the simplest case, one Kramers pair. The model is the model
of the previous sketch with both spins, and with a term that mixes the spins and
removes the inversion centre, so here the parities cannot be used. At $k_2 = 0$
and at $k_2 = 1/2$ time reversal makes the two centres equal. In the left panel
the two centres leave $0$ and come back to it together, and the dashed line is
crossed zero times. In the right panel they start together at the edge of the
cell, where $-1/2$ and $1/2$ are the same point, and they end together at 0. So
between the two ends one centre has moved by half a cell up and the other by
half a cell down, and any horizontal line is crossed once.

??? example "Code of this figure (docs/figures/topology_sketch_flow/)"

    ```python title="plot.py"
    --8<-- "topology_sketch_flow/plot.py"
    ```

This is the default `method="wilson"` of `get_z2`. We now compute it for the
bilayer:

```python
flow = bilayer.get_z2(nloop=16, npump=9)
print(f"z2 = {flow.z2}, gap_step = {flow.gap_step:.3f}")
print(flow.centers_fractional.shape)
```

```
z2 = 1, gap_step = 0.305
(9, 30)
```

`nloop` is the number of k-points on each loop and `npump` the number of steps
of $k_2$. `flow.pump` holds the values of $k_2$, `flow.centers_fractional` the
centres in units of $\mathbf a_1$, with one row per step, and `flow.gap_center`
the line in the largest gap of the centres that the crossings are counted
against. `flow.gap_step` is the largest jump of this line in one step, as a
fraction of the cell. If it is large, either the mesh does not follow the
centres or two gaps have the same size, and in both cases the count of the
crossings can be wrong.

![The Wannier charge centres of the Bi(111) bilayer.](img/topology_wannier_flow.png#only-light)
![The Wannier charge centres of the Bi(111) bilayer.](img/topology_wannier_flow-dark.png#only-dark)

The figure shows the 30 centres of the 30 occupied bands at the 9 steps of
$k_2$, and the line of the largest gap as crosses. Most centres stay close to
1/3 and 2/3 of the cell, which are the positions of the two bismuth atoms along
$\mathbf a_1$, so these are the localized states that do not move. At
$k_2 = 0$ and $k_2 = 1/2$ the centres come in degenerate Kramers pairs. The pair
at 0.222 and 0.778 at $k_2 = 0$ splits, and one partner of each goes to the
edge of the cell, which it reaches as the pair at 0 and 1 at $k_2 = 1/2$, while
the other partner joins the centres near 0.3 and 0.7. So the partners switch,
and a line at 0.15 is crossed once in half the zone, which is $\nu = 1$, the
same answer as the parities.

The line of the largest gap is not smooth, however. From $k_2 = 1/8$ on it jumps
between 0.15 and 0.85 at every step, so `flow.gap_step` is 0.305. The reason is
the inversion centre, which maps the centres at $x$ onto $1 - x$, so the two
gaps near 0.15 and 0.85 have the same size and the code can pick either of them
at each step. The count of crossings against such a line can be wrong,
and refining the mesh does not help, because the two gaps stay equal. So on a
crystal with an inversion centre we take the parity answer as the result and
the flow as a picture of it, and here the two agree. On a crystal without
inversion the flow is the only route, and there you refine `nloop` and `npump`
until $\nu$ does not change.

??? example "Code of this figure (docs/figures/topology_wannier_flow/)"

    ```python title="compute.py"
    --8<-- "topology_wannier_flow/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "topology_wannier_flow/plot.py"
    ```

### Three dimensions

In three dimensions there are four invariants, written $(\nu_0;\nu_1\nu_2\nu_3)$.
Each of the six planes $k_i = 0$ and $k_i = 1/2$ has a two-dimensional
$\mathbb Z_2$. The strong index $\nu_0$ is the sum of the two planes of one
direction, modulo 2, and it is the same for all three directions. The weak
index $\nu_i$ is the invariant of the plane $k_i = 1/2$. With the parity route,
$(-1)^{\nu_0}$ is the product of the eight $\delta_i$. A strong topological insulator
has $\nu_0 = 1$ and a surface Dirac cone on every surface, which ARPES sees. We
compute it with `calc.get_z2_3d()`, here on the same bilayer, which in the
code is a crystal of bilayers stacked along $z$ with vacuum between them:

```python
print(bilayer.get_z2_3d(method="parity"))
```

```
(0; 001)
```

The result is $(0;001)$, which is what a stack of quantum spin Hall layers must
give. Along $\mathbf b_3$ the layers are separated by vacuum, so the bands do
not depend on $k_3$, and the planes $k_3 = 0$ and $k_3 = 1/2$ have the same
invariant, $\nu = 1$, which is the value of the previous section. Their sum
modulo 2 is $\nu_0 = 0$, and the plane $k_3 = 1/2$ gives $\nu_3 = 1$. The planes
$k_1 = 1/2$ and $k_2 = 1/2$ contain the direction $\mathbf b_3$, along which
nothing happens, so $\nu_1 = \nu_2 = 0$. This is what is called a weak
topological insulator, and for a real three-dimensional crystal you want
$\nu_0$, which here is zero because the layers do not talk to each other.

## What an invariant of the bands leaves out

The invariants of this page belong to the bands of one mean-field
Hamiltonian, so they are as good as these bands. An inversion happens when two
levels cross, and the local and gradient functionals give gaps that are too
small. So for a material close to the transition the functional can decide the
integer, and a gap that we compute here is not the gap of the experiment. The
invariant also says that edge states exist. It does not say where they
disperse, or how well the conductance of a real edge is quantized, which
depends on disorder and on temperature. States that need the interaction
between the electrons, such as the fractional quantum Hall states, have no
band invariant at all. Also the invariants that a crystal symmetry protects,
for example a mirror Chern number, are not computed here. Only $C$ and the
$\mathbb Z_2$ invariants of time reversal are.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **The $\mathbb Z_2$ invariant needs spin-orbit coupling and no
      magnetization.** It gives an error without `noncolin = .true.`, and you
      also need `lspinorb = .true.` and a fully relativistic pseudopotential.
      It also gives an error when the run breaks time reversal. For a magnet
      you compute the Chern number instead.
    - **With an inversion centre, use the parities.** `method="parity"` gives
      an error if the crystal has no inversion centre, and then you use
      `method="wilson"`. Where both run, the parity answer is the result.
    - **The map and the integer are two calls.** `method="kubo"` is for the
      map, and `method="fhs"` or `get_chern` is for the integer.
    - **A gap is needed.** Every invariant gives an error if the occupied bands
      come closer than 1e-4 Ry to the band above them at any point of the mesh.
      The quantum metric gives an error on a metal.
    - **One spin channel at a time.** A collinear run with `nspin = 2` needs
      `spin=0` or `spin=1` in `get_berry_curvature` and `get_chern`.

??? note "All the limits of the invariants, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The curvature and the Chern number**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `get_berry_curvature` or `get_chern` on a collinear run with `nspin = 2`, without `spin` | Error | The run has two Hamiltonians, one for each spin. So you give the spin channel, `spin=0` or `spin=1`. The number of occupied bands is the number of electrons in that channel. |
    | The Chern number of one spin channel without spin-orbit coupling | Works, and it is always zero | Time reversal holds inside the channel. The curvature at each k-point is not zero. |
    | The `kubo` method at `nspin = 2` | Error | |
    | The orbital magnetization at `nspin = 2` | Error | |
    | The Chern number of a crystal without magnetization | Works, $C = 0$ | Time reversal. |
    | The integer from `method="kubo"` | Do not use | The Kubo sum diverges where two bands meet, and its sum over the mesh is never an exact integer. `method="kubo"` is for the map, and `method="fhs"` is for the integer. |
    | `nbnd` no larger than `nocc` in the Kubo sum | Error | The Kubo sum over the empty bands stops at `nbnd`, so the sum is then empty. |
    | `.truncation` where symmetry makes the curvature zero | Read `.truncation_abs` there | `.truncation` says what the highest empty band was worth, as a ratio. Where the curvature is zero this ratio is noise. |
    | `curvature_by_band` inside a degenerate level | Not defined | The curvature of one band is defined only for a band that is not degenerate. Inside a degenerate level only the sum over its bands has a meaning, and the total `curvature` always has one. |
    | `degeneracy_tol` | Two bands closer than this count as one level | If you do not give it, we take the larger of 1e-6 Ry and the split the eigensolver leaves between two exactly degenerate bands, and at the default `conv_thr` this is 1e-6 Ry. If you give a value below the one we would take, we warn you and still use your value. |

    **Every invariant**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Occupied bands closer than 1e-4 Ry to the band above them at any point of the mesh | Error | The invariant of a set of bands that touches the next one is not defined. |
    | A number of electrons that does not fill a whole number of bands | Error, unless you give `nocc` | |
    | A PAW dataset | Works | The invariants need the converged `becsum` beside the density, because it cannot be rebuilt from the density. The `Calculator` methods pass it for you. |
    | A potential-only meta-GGA (`tb09` or `bj06`) | Works | The invariants need the converged `tau` beside the density, for the same reason. The `Calculator` methods pass it for you. |
    | The Berry-phase polarization and the orbital magnetization with `tb09` or `bj06` | Error | |

    **The $\mathbb Z_2$ invariant**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A run without `noncolin = .true.` | Error | You also need `lspinorb = .true.` and a fully relativistic pseudopotential. Without spin-orbit coupling the bands are spin degenerate, the two copies wind in opposite ways, and $\nu$ is zero for a reason that has nothing to do with the band structure. |
    | `method="parity"` on a crystal with no inversion centre | Error | Use `method="wilson"`. |
    | A run with a magnetization (a nonzero `starting_magnetization` or a `STARTING_MOMENTS` card), with `B_field` or a `LOCAL_MAGNETIC_FIELDS` card, or with `constrained_magnetization` | Error | Both methods need time reversal, and without it they give an integer that means nothing. For a magnet you compute the Chern number instead. |
    | An antiferromagnet where time reversal combined with a half translation is a symmetry | Error | Such a crystal has a $\mathbb Z_2$ on some planes, but the code does not use such a combined symmetry. |
    | A spin-orbit run without magnetism | Works | You set `starting_magnetization` to zero. |
    | An `offset` that is not 0 or 1/2 | Error, with both methods | The plane must be invariant under time reversal. |

    **The quantum metric**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A metal | Error | There the localization tensor is infinite. The default Kubo route tests the occupations, so an insulator computed with a smearing works. The overlap route tests the band energies, and it refuses when the lowest empty band dips below the highest occupied one somewhere on the mesh. |
    | A spin spiral | Error | |
    | The wedge of a magnetic crystal | Works | The localization tensor is averaged over the magnetic group, and it is the same as on the whole grid. |
    | No `nbnd` | Works | The code takes three times the number of occupied bands. |
    | A mesh that contains $\Gamma$ and X | Works, with a warning | The highest band kept is part of a degenerate set at some k-point for every `nbnd`. The size of this effect is what `.truncation` reports. |
    | `nspin = 2` or a spinor run | Works | $\Omega_I$ counts spin-orbitals, so it is twice the value at `nspin = 1`, while `localization_tensor`, which is per electron, is the same. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The Chern number of AlAs on a $24\times24$ mesh, from the lattice construction | The exact value, zero by time reversal | $-4.1\times10^{-17}$. The sum of the Kubo map on the same mesh gives $2.8\times10^{-6}$. |
    | The curvature of AlAs at $\Gamma$ | Zero, by time reversal | 0.0099 bohr$^2$, 0.7% of the largest value of the map. |
    | The curvature of silicon | Zero at every point, by inversion and time reversal | Below $6\times10^{-8}$ bohr$^2$. |
    | The localization tensor of silicon from the sum over empty bands | The overlap route, extrapolated in $1/N^2$ from the meshes 12 and 16 | 2.583 against 2.577 bohr$^2$, which is 0.2%. |
    | The localization tensor on the wedge of a magnetic crystal, AlAs in a magnetic field | The whole grid | $5 \times 10^{-10}$. |
    | $\nu$ of the Bi(111) bilayer from the flow of the centres | The parities | Both give $\nu = 1$. |

## Things to try

- **Exchange the two atoms of AlAs.** Put As at the origin and Al at
  $(a/4)(1,1,1)$ in the first snippet, and compute the map again. The new
  crystal is the old one seen through an inversion. What happens to the red
  and the blue lobes, and why does the Chern number not change?
- **Use fewer empty bands.** Change `nbnd=20` to `nbnd=12` in
  `get_berry_curvature`, and then to `nbnd=30`. The gaps to the high bands are
  large, so they should count little. How fast does `omega.truncation` fall,
  and does the largest value of the map still move?

The notebook for this page is
[10, the topological invariants](https://github.com/joselado/defuqumat/blob/master/notebooks/10_topological_invariants.ipynb),
and the quantum metric has its own,
[57, the quantum metric](https://github.com/joselado/defuqumat/blob/master/notebooks/57_quantum_metric.ipynb).
