# Band structure

Which energies can an electron have in a crystal, and how fast does it move at
each of them? In this page we compute the band structure of silicon, the energies
$\varepsilon_{n\mathbf k}$ along a path through the Brillouin zone, which is what
ARPES measures. We first see on a chain where bands and gaps come from. Then we
compute the bands, the band velocities, the slopes of these bands, and the
effective masses, their curvatures, which cyclotron resonance measures.

| | In short |
|---|---|
| **What we compute** | The energies $\varepsilon_{n\mathbf k}$ along a k-path, the gap, the velocities $\mathbf v_{n\mathbf k} = \nabla_{\mathbf k}\varepsilon_{n\mathbf k}/\hbar$ and the inverse mass tensor $(1/m^*)_{ab}$ |
| **What measures it** | ARPES gives the occupied bands. Optical absorption and transport give the gap and the band edges. Cyclotron resonance gives the masses. |
| **Where it appears** | Semiconductors (Si, diamond, GaAs), simple metals (Al), graphene |
| **The calls** | `calc.get_bands()`, `calc.kpath()`, `calc.get_band_velocities()`, `calc.get_effective_mass(kpoint)`, `calc.get_nscf()` |

## From a free electron to a band

Let us take the simplest crystal, a chain of atoms with the distance $a$. Without
the atoms the electron is free, and its energy is the parabola $k^2$ in Rydberg
units. The atoms add a weak periodic potential. A periodic potential can change
the wavevector of the electron only by a reciprocal lattice vector
$G = 2\pi n/a$, so it mixes the plane wave $k$ only with the plane waves $k + G$.
For most $k$ these have very different energies, and the mixing does little.

At $k = \pi/a$ this is different. The plane waves $e^{i\pi x/a}$ and
$e^{-i\pi x/a}$ differ by $G = 2\pi/a$ and have the same energy. So the potential
mixes them completely, into the two standing waves $\cos(\pi x/a)$ and
$\sin(\pi x/a)$. The first one has its charge on the atoms and the second one
between the atoms. If the potential is attractive at the atoms, the first one
goes down in energy and the second one goes up. The energy between the two is
not allowed for any $k$.

![Sketch: the free-electron parabola and the bands of a chain, the same bands folded into the first Brillouin zone, and the two standing waves at the zone boundary.](img/bands_sketch_nfe.png#only-light)
![Sketch: the free-electron parabola and the bands of a chain, the same bands folded into the first Brillouin zone, and the two standing waves at the zone boundary.](img/bands_sketch_nfe-dark.png#only-dark)

The sketch is this model, solved in 11 plane waves, with the potential
$V(x) = 2V_G\cos(2\pi x/a)$ and $V_G = -0.35$ in units of the free-electron
energy at the zone boundary, $E_0 = (\pi/a)^2$. In the left panel the dashed line
is the free parabola, and the coloured pieces follow it everywhere except near
$k = \pm\pi/a$, where the parabola breaks. The lower piece ends at 0.635 and the
upper one starts at 1.334, so the forbidden interval is 0.699, close to
$2|V_G| = 0.70$. This is what is called a gap, and each piece is a band. The right panel
shows the two states at $\pi/a$. The lower one has its maxima on the atoms, where
the potential is lowest, and the upper one between them.

The wavevector $k$ is defined only up to a reciprocal lattice vector, because
$k$ and $k + G$ are mixed anyway. So we can move every piece into the interval
from $-\pi/a$ to $\pi/a$, which is the first Brillouin zone, and this is the
middle panel. Each band holds two electrons per cell, one for each spin. A
crystal with an even number of electrons per cell can therefore fill some bands
completely and leave the next ones empty, and then it is an insulator. Note also
that the bands are flat at the zone boundary. A standing wave does not move, so
the slope of a band is the velocity of the electron, as we see below.

??? example "Code of this figure (docs/figures/bands_sketch_nfe/)"

    ```python title="plot.py"
    --8<-- "bands_sketch_nfe/plot.py"
    ```

## Where bands are seen

- **Silicon and diamond.** Both have an indirect gap. The top of the valence band
  is at $\Gamma$ and the bottom of the conduction band is on the line from
  $\Gamma$ to X. The gap of silicon is about 1.17 eV and the gap of diamond is about
  5.5 eV. An indirect gap absorbs light only weakly at its edge, because a photon
  carries almost no momentum.
- **GaAs.** The gap of about 1.5 eV is direct, with both band edges at $\Gamma$.
  This is why GaAs emits light and silicon does not. The conduction mass is
  light, about 0.07 $m_e$.
- **Aluminium.** The bands are close to the free-electron parabolas, with small
  gaps at the zone boundaries. Quantum oscillations in a magnetic field measure
  the cross sections of its Fermi surface.
- **Graphene.** Two bands touch at the corners of the hexagonal zone, and near
  these points they are linear and not parabolic. So the electrons have one
  velocity, about $10^6$ m/s, and no mass. The Landau levels of these cones are
  in [Landau levels in a magnetic field](magnetic-field.md).

ARPES sends a photon in and measures the energy and the angle of the electron
that comes out, which gives $\varepsilon_{n\mathbf k}$ of the occupied bands
directly. Optical absorption starts at the gap, and the temperature dependence
of the conductivity of a semiconductor gives the gap too. Cyclotron resonance
measures the frequency $eB/m^*$ of the orbit of an electron in a magnetic
field, which gives the mass at a band edge. These are the quantities of this
page.

## The Brillouin zone and the path

In three dimensions $\mathbf k$ is a vector, so we cannot plot
$\varepsilon_{n\mathbf k}$ for all of it. We plot it along straight lines between
points of high symmetry. Silicon has the fcc lattice, and the Brillouin zone of
fcc is the solid of the left panel below.

![Sketch: the Brillouin zone of the fcc lattice with the path L, Gamma, X, U, K, Gamma, and the energies of free electrons along this path.](img/bands_sketch_bz.png#only-light)
![Sketch: the Brillouin zone of the fcc lattice with the path L, Gamma, X, U, K, Gamma, and the energies of free electrons along this path.](img/bands_sketch_bz-dark.png#only-dark)

The zone has six square faces and eight hexagonal faces. In units of $2\pi/a$,
$\Gamma$ is the centre, X = (1, 0, 0) is the centre of a square, and
L = (1/2, 1/2, 1/2) is the centre of a hexagon. K = (3/4, 3/4, 0) is the middle
of an edge between two hexagons, U = (1, 1/4, 1/4) is the middle of an edge
between a square and a hexagon, and W = (1, 1/2, 0) is a corner. The orange path
is the one of this page. It goes from L to $\Gamma$, then to X, and along the
square face to U. The points U and K are the same state, because they differ by
a reciprocal lattice vector and a symmetry of the cube. So the path jumps from U
to K and returns to $\Gamma$, and on a plot this is written U|K.

The right panel shows free electrons on this path, $|\mathbf k + \mathbf G|^2$
for the reciprocal lattice vectors of fcc. This is the three-dimensional form of
the dashed lines of the first sketch. The lowest band is the parabola that
starts at $\Gamma$, and it meets a second parabola at L and at X. At L a real
crystal opens a gap. At X the two stay together in silicon, because the diamond
structure keeps every level at X twofold, as the bands below show. Eight electrons per cell fill these free bands up to
$2.44\,(2\pi/a)^2$, which is 12.6 eV for the lattice constant of silicon. We
compare this with the computed bands below.

??? example "Code of this figure (docs/figures/bands_sketch_bz/)"

    ```python title="plot.py"
    --8<-- "bands_sketch_bz/plot.py"
    ```

## Bands along a k-path

We now go to the real crystal. Its Kohn-Sham states are Bloch states labelled by
a band index $n$ and a crystal momentum $\mathbf k$:

$$
H_{\rm KS}[n]\,\psi_{n\mathbf k} = \varepsilon_{n\mathbf k}\,\psi_{n\mathbf k},
\qquad
\psi_{n\mathbf k}(\mathbf r + \mathbf R) = e^{i\mathbf k\cdot\mathbf R}\,\psi_{n\mathbf k}(\mathbf r).
$$

The second equation says that a translation by a lattice vector only multiplies
the state by a phase, and this phase is what defines $\mathbf k$. The band
structure is $\varepsilon_{n\mathbf k}$ along lines between high-symmetry points.
ARPES measures the occupied part of it, and optical absorption and transport see
the band edges and the gap.

A band structure is not self-consistent. We fix the density at the converged
one and diagonalize the Hamiltonian at each k-point of the path, so the path can
have many points, and it does not need the symmetry of a mesh. We compute it with
`calc.get_bands()`:

```python
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

calc = Calculator.from_keywords(
    lattice="fcc", a=10.20 * bohr,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=16.0 * RY_TO_EV, kmesh=(6, 6, 6), kshift=(1, 1, 1),
    qe={"electrons": {"conv_thr": 1e-10}})

path = KPoints.band_path(
    [[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],   # L - Gamma - X
    [20, 20, 1], calc.system.cell, crystal=False,
)
bands = calc.get_bands(kpoints=path, nbnd=8)

print(bands.eigenvalues_ev.shape)
print(f"indirect gap {bands.gap(8):.3f} eV")
```

```
(41, 8)
indirect gap 0.504 eV
```

This is the silicon of the `pw.x` input file `docs/figures/bands_silicon/si.in`,
which
`Calculator.from_file("docs/figures/bands_silicon/si.in", pseudo_dir="tests/data/pseudo")`
reads, here given with keywords as in
[Your own crystal](own-crystal.md). Its lattice constant is 10.20 bohr and its
cutoff is 16 Ry.

With `crystal=False` the corners of the path are in cartesian coordinates, in
units of $2\pi/a$, and with `crystal=True` they are in units of the reciprocal
lattice vectors. The second list says how many points each segment has. The last
count is 1, so the path ends on its last corner. A count of 0 makes a jump,
meaning that the next corner starts a new segment at the same distance, as U|K in
the figure below.

From the result we use these attributes and methods:

- `bands.eigenvalues_ev` has the shape (k-points, bands), in eV.
- `bands.path_length` is the distance along the path, the x-axis of the plot.
- `bands.gap(nelec)` is the indirect gap for `nelec` electrons, the lowest
  conduction level on the path minus the highest valence level on the path.
- `bands.plot()` draws the bands with matplotlib, with the zero at the Fermi
  level of the SCF.

If you need the eigenvalues and the occupations on a k-mesh, you can use
`calc.get_nscf(kpoints=...)`, which also diagonalizes at a fixed density and in
addition fills the states.

## A path by the names of its points

We can also give the path by the names of the high-symmetry points, as they are
written on a band-structure plot. Here we take the path of the sketch on the
same calculator:

```python
bands = calc.get_bands(kpoints="L-G-X-U|K-G", nbnd=8)
print(bands.eigenvalues_ev.shape)
print(f"indirect gap {bands.gap(8):.3f} eV")

dense = calc.get_bands(kpoints=calc.kpath("L-G-X-U|K-G", npoints=200), nbnd=8)
print(dense.eigenvalues_ev.shape)
e = dense.eigenvalues_ev
print(f"valence band width {e[:, :4].max() - e[:, 0].min():.2f} eV")
```

```
(101, 8)
indirect gap 0.504 eV
(201, 8)
valence band width 12.06 eV
```

A `-` joins two points and a `|` is a jump, so U|K is a new segment that starts
at K. `G` and `Gamma` are both $\Gamma$. A string gives 100 points, shared
between the segments by their length, and a jump adds one more, because both
U and K are on the path. So the snippet prints 101 points, and 201 for
`npoints=200`. `calc.kpath(path, npoints=...)` sets another number. The same
strings work in `calc.get_nscf`,
`calc.get_band_velocities`, `calc.get_shift_current` and `calc.get_shg`.

The names exist for the named lattices of `Calculator.from_keywords`:

- **sc**: G, X, M, R.
- **fcc**: G, X, L, W, K, U.
- **bcc**: G, H, N, P.
- **hexagonal**: G, M, K, A, L, H.
- **tetragonal**: G, X, M, Z, R, A.
- **orthorhombic**: G, X, Y, Z, S, U, T, R.

A crystal given by its lattice vectors has no names, because its vectors can be
any choice, and then you give the corners with `KPoints.band_path` as above.

![The band structure of silicon along L-Gamma-X-U|K-Gamma.](img/bands_silicon.png#only-light)
![The band structure of silicon along L-Gamma-X-U|K-Gamma.](img/bands_silicon-dark.png#only-dark)

The figure shows silicon in LDA, with the four valence bands in blue and the
four lowest conduction bands in orange. The zero is the top of the valence band,
at $\Gamma$, where three bands are degenerate. The lowest valence band is the
free-electron parabola of the sketch, and the valence bands are 12.06 eV wide,
where free electrons give 12.6 eV. So the skeleton of these bands is the one of
free electrons, and the potential of the atoms opens the gaps. The bottom of the
conduction band is on the line from $\Gamma$ to X, at about 85% of the way to X,
so the gap is indirect. Its value is 0.50 eV, while experiment gives about 1.17 eV.
This error comes from LDA and not from the code, since semilocal functionals
underestimate band gaps, and we come back to it in the section about what the
bands leave out. The degeneracies at $\Gamma$, X and L are exact, because the
density has the full symmetry of the crystal.

??? example "Code of this figure (docs/figures/bands_silicon/)"

    ```python title="compute.py"
    --8<-- "bands_silicon/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "bands_silicon/plot.py"
    ```

## The slope and the curvature of a band

Before we compute them, let us see what the first two derivatives of a band
mean. An electron in a crystal is a wave packet of Bloch states around some
$\mathbf k$. It moves with the group velocity, which is the slope of the band.
A force changes its $\mathbf k$, and then the velocity changes by the curvature
of the band times the change of $\mathbf k$. So the curvature plays the role of
an inverse mass.

![Sketch: the band of a chain with the parabolas of its two edges, its slope and its curvature, and the six conduction valleys of silicon.](img/bands_sketch_mass.png#only-light)
![Sketch: the band of a chain with the parabolas of its two edges, its slope and its curvature, and the six conduction valleys of silicon.](img/bands_sketch_mass-dark.png#only-dark)

The left panel is the band of a chain with hopping $t$ between first neighbours,
$E(k) = -2t\cos ka$. Near its bottom it is a parabola that opens upwards, so the
mass is positive. Near its top the parabola opens downwards and the mass is
negative, and an empty state there moves as a positive charge with a positive
mass, which is a hole. The middle panel shows the slope and the curvature. The
velocity is zero at both edges and largest in the middle of the band, where it
is $2ta$. At that point the curvature is zero, so the mass has no meaning in the
middle of a band. It describes the band edges only.

The right panel shows why the mass is a tensor. It is the plane $k_z = 0$ of the
Brillouin zone of silicon with the surfaces of constant energy of the conduction
band, which we compute at the end of this page. The band has six minima, one on
each of the cubic axes, and around each minimum the surface is an ellipsoid that
is long along the axis. The band is flat in that direction, so the mass is heavy,
and it is steep across, so the mass is light. The half axes of the ellipsoid are
in the ratio $\sqrt{m_l/m_t}$, which is 2.24 for the two masses below.

??? example "Code of this figure (docs/figures/bands_sketch_mass/)"

    ```python title="plot.py"
    --8<-- "bands_sketch_mass/plot.py"
    ```

## Band velocities

Let us now compute the band velocities. The group velocity of a Bloch state is
the slope of its band:

$$
\mathbf v_{n\mathbf k} = \frac{1}{\hbar}\,\nabla_{\mathbf k}\,\varepsilon_{n\mathbf k}
  = \frac{1}{\hbar}\,\langle\psi_{n\mathbf k}|\,\nabla_{\mathbf k} H
  - \varepsilon_{n\mathbf k}\nabla_{\mathbf k} S\,|\psi_{n\mathbf k}\rangle .
$$

The second form is the Hellmann-Feynman theorem, and $S$ is the overlap
operator, which is the identity for a norm-conserving pseudopotential. The code
computes it with automatic differentiation of the Hamiltonian, and not by a finite
difference of the bands. At the Fermi level this is the Fermi velocity, which
enters the conductivity and the plasma frequency. We compute it with
`calc.get_band_velocities()`:

```python
v = calc.get_band_velocities(kpoints=path, nbnd=8)
print(v.velocities.shape)   # (k-points, bands, 3), in Ry bohr
```

```
(41, 8, 3)
```

The unit is Ry bohr, with $\hbar = 1$. If you do not pass `kpoints`, the
velocities are on the k-points of the SCF.

## Effective masses

Let us now go one derivative further, to the curvature of a band. Near a band
edge a band is a parabola, and its curvature is the inverse effective mass
tensor:

$$
\left(\frac{1}{m^*}\right)_{ab} = \frac{1}{2}\,
  \frac{\partial^2 \varepsilon_{n\mathbf k}}{\partial k_a\,\partial k_b} ,
$$

in units of $1/m_e$, because $\hbar^2/2m_e$ is exactly 1 Ry bohr$^2$. The mass
sets the mobility of the carriers and the density of states at the band edge,
and cyclotron resonance measures it. The code takes the first derivative from
the band velocity above and the second one from a small finite difference of the
velocity around the k-point you give. We compute it with
`calc.get_effective_mass()`, at the minimum of the conduction band of silicon:

```python
import numpy as np

k = np.array([0.843, 0.0, 0.0])           # the minimum, in units of 2 pi / a
mass = calc.get_effective_mass(calc.system.cell.k_to_crystal(k), nbnd=8)
masses, axes = mass.principal(4)          # band 4, the lowest conduction band
print(np.round(masses, 3))                # in units of m_e
print(np.round(abs(axes[:, 0]), 3))       # the axis of the first mass
```

```
[0.952 0.19  0.19 ]
[1. 0. 0.]
```

The k-point is in crystal coordinates, so we convert it with
`cell.k_to_crystal()`, and the tensor that comes back is cartesian.
`mass.inverse_mass` has the shape (bands, 3, 3), `mass.principal(n)` gives the
three masses of band $n$ and their axes, and `mass.density_of_states_mass(n)`
gives their geometric mean. Inside a degenerate multiplet a single band has no
mass tensor, as for the velocity, so these bands are `nan`, and
`mass.multiplets` holds the summed inverse mass of each multiplet, which is well
defined.

![The conduction valley of silicon along and across Gamma-X, with the parabolas of the two masses.](img/bands_masses.png#only-light)
![The conduction valley of silicon along and across Gamma-X, with the parabolas of the two masses.](img/bands_masses-dark.png#only-dark)

The minimum of the conduction band is on the line from $\Gamma$ to X, at 0.843
of the way to X, and by symmetry there are six such valleys, one on each of the
cubic axes. We see that each valley is a long ellipsoid, as in the sketch. Along
$\Gamma$-X the band is flat, with the longitudinal mass $m_l = 0.952\,m_e$, and
across it the band is steep, with the transverse mass $m_t = 0.190\,m_e$.
Cyclotron resonance gives about 0.92 and 0.19 $m_e$. The orange parabolas come only
from the mass tensor at the minimum, while the blue points are a separate band
calculation along the two lines. So the two agree near the minimum and move apart
further out, where the band stops being quadratic: at 0.08 1/bohr across the
valley the band is 0.036 eV below its parabola. The grey curve is the next
conduction band. Along $\Gamma$-X it comes down and touches the lowest one at X,
just outside the left panel. The finite difference is done at two step sizes and
combined so that its leading error cancels, and `mass.truncation` gives the size
of the part that was removed, 0.034 in units of $1/m_e$ for this band.

??? example "Code of this figure (docs/figures/bands_masses/)"

    ```python title="compute.py"
    --8<-- "bands_masses/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "bands_masses/plot.py"
    ```

## What the bands leave out

The bands of this page are the levels of the Kohn-Sham electrons, and not the
energies that it costs to add or to remove an electron. Their shape is close to
what ARPES sees, and the two masses above are within a few per cent of the
measured ones. The gap is not: it is 0.50 eV against about 1.17 eV, and the page
[What DFT describes, and what it does not](what-dft-describes.md) gives the
reason. The Tran-Blaha potential, `input_dft = 'tb09'`, gives a gap of 1.13 eV
for silicon, see [Your own crystal](own-crystal.md). A band here is also a sharp
line. A measured band has a width, which is the lifetime of the electron, and
the phonons make its mass heavier near the Fermi level of a metal. Neither is in
these bands. Also the nuclei do not move here, so the change of the gap with
temperature is not there.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **The gap of a spin-polarized run.** For `nspin = 2`, `bands.gap(nelec)`
      needs the filling of each channel, and without it it gives an error.
    - **Degenerate bands.** Inside a degenerate multiplet a single band has no
      well-defined velocity and no mass tensor. The masses of these bands are
      `nan`, and `mass.multiplets` holds the summed inverse mass.
    - **No masses on a spin spiral.** `get_effective_mass()` gives an error on a
      spin spiral. The band velocities on the k-points of the SCF work.
    - **The step of the mass.** The code does not tune the step `delta` of the
      finite difference. It reports the error that the two step sizes removed
      in `mass.truncation`.
    - **Names of points.** A path by names needs a named lattice.

??? note "All the limits of the bands, as tables"

    Each row is one case, what the code does with it, and why or what to do.

    **The gap**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `bands.gap(nelec)` in a spin-polarized run (`nspin = 2`) | Error | It needs the filling of each channel. You give it as `bands.gap(nelec, tot_magnetization=m)`, or as `bands.gap(occupied=(n_up, n_down))`. |
    | The gap of a spin-polarized run with the filling | Works | The gap is taken over both channels, so it can go from the top of one channel to the bottom of the other. `bands.band_edges(...)` gives the two levels. |
    | A path by the names of its points on a crystal given by its lattice vectors | Error | Its vectors can be any choice, so it has no names. You give the corners with `KPoints.band_path`. |

    **The velocities**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The velocity of one band inside a degenerate multiplet | Not well defined | There, each row of `v.velocities` holds, for each direction, the slopes of the bands that the multiplet splits into, in ascending order, and `v.degenerate_by_spin` marks these rows. |
    | The band velocities on a spin spiral, on the k-points of the SCF | Works | |

    **The effective masses**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `get_effective_mass()` on a spin spiral | Error | Its stencil needs the bands at new k-points, and a spiral cannot yet move its two spheres to another k-list. |
    | Two eigenvalues closer than `degeneracy_tol = 1e-5` Ry at the k-point | They form a degenerate multiplet | Inside it a single band has no mass tensor, because the eigensolver can rotate the bands inside the multiplet. |
    | `mass.inverse_mass` of a band in a multiplet | `nan` | `mass.multiplets` holds the summed inverse mass of the multiplet, which is invariant. |
    | `mass.principal(n)` of a band in a multiplet | Error | |
    | The step `delta`, 0.025 1/bohr if you do not give it | Not tuned by the code | It is the outermost point of the stencil with both `method="velocity"` and `method="eigenvalue"`. The code reports the error that the two step sizes removed in `mass.truncation`. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The masses of the conduction valley of silicon, $m_l = 0.952$ and $m_t = 0.190\,m_e$ | Cyclotron resonance | About 0.92 and 0.19 $m_e$. |
    | The parabola of the transverse mass | A separate band calculation across the valley | At 0.08 1/bohr the band is 0.036 eV below its parabola. |
    | The two step sizes of the finite difference, for the lowest conduction band | Each other | The part that the combination removed, `mass.truncation`, is 0.034 in units of $1/m_e$. |
    | The gap of silicon in LDA, 0.50 eV | Experiment | About 1.17 eV. The error comes from LDA and not from the code. |
    | The width of the valence bands of silicon, 12.06 eV | Free electrons with eight electrons per cell | 12.6 eV. |

## Things to try

- **Round the lattice constant.** Build the same silicon with `a=5.40` and
  `ecut=217.7`, the rounded values in angstrom and eV, and compute the gap on the
  named path again. It becomes 0.506 eV and not 0.504 eV, because 10.20 bohr is
  5.3976 Å. So the gap grows when the crystal expands. What does this say about
  the gap of silicon under pressure?
- **The mass of the holes.** Compute `calc.get_effective_mass(np.zeros(3), nbnd=8)`
  at $\Gamma$ and look at `mass.inverse_mass[1:4]` and at `mass.multiplets`. The
  top of the valence band is three degenerate bands. Why does a single one of
  them have no mass tensor, and which quantity of the three together is well
  defined?

The notebooks for this page are
[02, silicon](https://github.com/joselado/defuqumat/blob/master/notebooks/02_silicon_scf_and_bands.ipynb)
and
[29, effective masses](https://github.com/joselado/defuqumat/blob/master/notebooks/29_effective_mass_and_angular_momenta.ipynb).
