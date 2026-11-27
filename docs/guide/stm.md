# STM images and tunnelling

What does a scanning-tunnelling microscope see? In this page we first see why
the current of a tip above a surface is a picture of the states near the Fermi
level, as on graphite, where the microscope shows only half of the atoms. Then
we compute the image of a surface at one bias and the spectrum
$\mathrm dI/\mathrm dV$ at one place, and we follow the electron through a
two-dimensional material into a substrate below it, first in real space and
then in momentum space. Then we give the tip an orbital, an s, a p or a d
orbital of its apex atom. At the end we put one impurity on the surface and
compute the quasiparticle interference it creates.

| | In short |
|---|---|
| **What we compute** | The tunnelling density $\rho_{\rm STM}(\mathbf r)$ at the tip, the spectrum $\mathrm dI/\mathrm dV(\mathbf r, V)$, the transmission $T(\mathbf r; E)$ from the tip to a substrate, its weight $W(\mathbf k)$ in the Brillouin zone, and the change $\delta\rho$ around one impurity |
| **What measures it** | STM in constant-height or constant-current mode, tunnelling spectroscopy (STS), a conductive tip on a sheet above a metal, momentum-resolved tunnelling, and the Fourier transform of STS maps (QPI) |
| **Where it appears** | Graphite, the surface state of Cu(111), the charge-density wave of NbSe$_2$, molecules under a CO tip, the surface of Bi$_2$Te$_3$ |
| **The calls** | `calc.get_stm()`, `calc.get_sts()`, `calc.get_vertical_transport()`, `calc.get_momentum_transport()`, `calc.get_tunnelling_states()`, `calc.get_qpi()` |

## A tail in the vacuum

Let us take the simplest case, one state of a metal at the energy $E$, close to
a flat surface. Outside the metal the potential is the vacuum level
$V_{\rm vac}$, which is above $E$, so the state cannot go far. It decays as
$e^{-\kappa z}$ with the distance $z$ from the surface, with
$\kappa^2 = V_{\rm vac} - E$ in Rydberg units. For a work function of 4.5 eV
this gives $\kappa \approx 0.58$ bohr$^{-1}$, meaning that the density
$|\psi|^2$ falls by a factor of ten every 2 bohr, which is about 1 Å.

We now bring a second metal, the tip, a few ångström above the surface. The
tails of the two metals overlap, so an electron can tunnel from one to the
other. A bias $V$ on the sample shifts its levels by $eV$ with respect to the
tip. Then, for a positive sample bias, the electrons of the tip find empty
states of the sample in a window between $E_F$ and $E_F + eV$, as in the left panel of the sketch, and a current
flows. Each state of the window gives a current proportional to its density at
the tip, so the current is a sum of tails.

![Sketch: the energies of a tunnelling junction with the tail of a sample state and the window of the bias, the decay of two states into the vacuum, and the contours of the density of states that the tip follows.](img/stm_sketch_junction.png#only-light)
![Sketch: the energies of a tunnelling junction with the tail of a sample state and the window of the bias, the decay of two states into the vacuum, and the contours of the density of states that the tip follows.](img/stm_sketch_junction-dark.png#only-dark)

Not all the states decay in the same way. A state that moves along the surface
with the momentum $\mathbf k_\parallel$ has less energy left for the direction
$z$, so it decays faster, with
$\kappa = \sqrt{\kappa_0^2 + k_\parallel^2}$. The middle panel shows this for
the Fermi level of the graphene cell of this page, 3.8 eV below the vacuum level, so
$\kappa_0 = 0.53$ bohr$^{-1}$. A state at
$\mathbf k_\parallel = 0$ falls by a factor of ten every 2.2 bohr, and a state
at the K point every 1.1 bohr. So far from the surface the tip sees mostly the
states with a small $\mathbf k_\parallel$, and the fine detail of an image,
which is made of large in-plane wavevectors, fades with the height.

The simplest tip is one s orbital. Its current is then proportional to the
density of states of the sample at the centre of the tip, at the energies of
the window. This is the picture of Tersoff and Hamann. In the right panel the
lines are contours of this density above a row of atoms. A microscope at
constant height moves the tip on the dashed line and records the current. A
microscope at constant current moves the tip on one contour, the orange line,
and records its height.

??? example "Code of this figure (docs/figures/stm_sketch_junction/)"

    ```python title="plot.py"
    --8<-- "stm_sketch_junction/plot.py"
    ```

## Where tunnelling images appear

- **Graphite.** The images of graphite show a triangular lattice with one spot
  per cell, and not the honeycomb of the atoms. Only half of the atoms of the
  top layer appear. We compute this below.
- **The surface state of Cu(111).** The electrons of this surface state
  scatter on steps and on single atoms, and the microscope sees standing waves
  with a period of about 15 Å at the Fermi level. Their Fourier transform
  gives the dispersion of the surface state. This is quasiparticle
  interference.
- **NbSe$_2$.** Below about 33 K the microscope sees the charge-density wave
  as a pattern of three by three cells on top of the atoms, and below about
  7 K the spectrum shows the superconducting gap.
- **Molecules under a CO tip.** A tip with a CO molecule at its end tunnels
  through the p orbitals of the oxygen. The images of molecular orbitals then
  show the derivative of the orbital, so the nodal planes are bright.
- **Topological insulators.** On the surface of Bi$_2$Te$_3$ the interference
  pattern has no signal at the wavevector that joins $\mathbf k$ and
  $-\mathbf k$, because these two states have opposite spins.

In all of them the image is made by the states near the Fermi level and by
their tails, and not by the positions of the atoms alone.

## The STM image

In the picture of Tersoff and
Hamann the tip is a point with no structure of its own, an s-wave tip, and the
current it draws at $\mathbf r$ is proportional to the local density of states of
the sample at the tip:

$$
\rho_{\rm STM}(\mathbf r) = \sum_{n\mathbf k} w_{\mathbf k}\,
   \tilde\delta(E - \varepsilon_{n\mathbf k})\,
   |\psi_{n\mathbf k}(\mathbf r)|^2 ,
$$

with $\tilde\delta$ a smeared delta function at the energy $E$ of the tip, the
Fermi level at zero bias. This is the density built from the states at one energy
only, and not from all the occupied states, so an STM image is not a picture of
the atoms and not a picture of the charge. It is a picture of the states near the
Fermi level, seen in the vacuum where the tip is. The integral of
$\rho_{\rm STM}$ over the cell is the density of states $D(E)$. A microscope
records it in constant-height mode as a current and in constant-current mode as a
height.

Here we take AB-stacked bilayer graphene, which is the top of a graphite crystal.
Half of the atoms of the top layer, which we call A, sit on an atom of the layer
below, and the other half, B, sit on the centre of a hexagon of the layer below.
We compute the image
with `calc.get_stm()`:

```python
from defuqumat import Calculator
from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV

bohr = BOHR_TO_ANGSTROM                        # angstrom
a_c = 4.6511 * bohr                            # the lattice constant of graphene
graphite = Calculator.from_keywords(
    lattice="hexagonal", a=a_c, c=4.3 * a_c,
    atoms=[("C", (0, 0, 0.325)), ("C", (1 / 3, 2 / 3, 0.325)),
           ("C", (0, 0, 0.675)), ("C", (2 / 3, 1 / 3, 0.675))],
    pseudos={"C": "C.pbe-hgh.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=40 * RY_TO_EV, kmesh=(12, 12, 1),
    smearing=0.02 * RY_TO_EV, smearing_type="marzari-vanderbilt",
    qe={"electrons": {"conv_thr": 1e-10, "mixing_beta": 0.5}})
image = graphite.get_stm(height=0.85, shape=(60, 60))

a, b, hollow = image.values[0, 0], image.values[40, 20], image.values[20, 40]
print(f"A {a:.3e}   B {b:.3e}   hexagon centre {hollow:.3e}   (1/(bohr^3 Ry))")
print(f"B/A = {b / a:.2f}")
print(f"integral over the cell {image.integral:.4f} states/Ry")
```

```
A 5.883e-04   B 9.649e-04   hexagon centre 2.408e-07   (1/(bohr^3 Ry))
B/A = 1.64
integral over the cell 2.4834 states/Ry
```

The two atoms of the top layer are both carbon and carry the same charge, and
yet at the Fermi level B is 1.64 times brighter than A. You can think of it this
way: A is bound to the atom below it, which pushes the states of A away from the
Fermi level, so the states at the Fermi level sit on B. Above the centre of the
hexagon the tip sees $2.4\times10^{-7}$, more than three orders of magnitude
less. So the brightest spot of each cell is on B, and A is 0.61 of it. This
asymmetry between the two atoms is the origin of the triangular images of
graphite, where only half of the atoms appear.

The integral of the image, 2.4834 states/Ry, is $D(E_F)$ of the cell, here on the
$12\times12\times1$ k-mesh of the SCF with a Gaussian of 0.02 Ry. Bilayer
graphene has very few states at the Fermi level, all near K, so this number
depends strongly on the k-mesh, and in the next section the same width on a
$24\times24\times1$ mesh gives 0.6450 states/Ry. So this value is not converged.
The ratio between B and A is the result that does not move: it is 1.62 on the
finer mesh.

??? note "The keywords of `get_stm`, and what comes back"

    - **`height`**: the tip plane, as a crystal coordinate along the third lattice
      vector. Here 0.85 of $c = 20$ bohr is 3.5 bohr above the top layer.
    - **`plane`**: any other plane, given by three of its corners in crystal
      coordinates, the origin and the ends of the two edges. Use it for a cut that is
      not parallel to the surface, as the right panel of the figure below does.
    - **`shape`**: the number of points on the plane. The value at each point is the
      exact plane-wave sum there, and not an interpolation.
    - **`bias`**: the sample bias in Ry. If you do not give it, the tip sees a smeared
      delta at the Fermi level. With a bias, it sees all the states between $E_F$ and
      $E_F + V$, so a negative bias images the filled states and a positive bias the
      empty states.
    - **`width`**, **`smearing`**: the width of the delta, in Ry, and its shape. If
      you do not give them, the code uses `degauss` of the run and a Gaussian.
    - **`grid`**, **`nbnd`**: compute the bands again on a denser k-mesh, at fixed
      density, before building the image. A delta at the Fermi level needs more
      k-points than the SCF.
    - **`mode`**: `"constant-height"`, or `"constant-current"` with a set-point
      `current` and a scan range `heights` in bohr. In the second mode
      `image.heights_bohr` is the height of the tip at each point, which is the
      topograph a microscope records. With `height`, the tip starts on that plane
      and moves along the lattice vector of `axis`, so the slab has to be below
      the plane.
    - **`spin`**, **`polarization`**: a magnetic tip, with its moment along a
      direction `(nx, ny, nz)`, or `"up"` and `"down"` for a collinear run. The tip
      then sees $\tfrac12[\rho + P\,\hat{\mathbf n}\cdot\mathbf m]$, so the image of a
      noncollinear magnet depends on where the tip points.

    `image.values` is the image on the plane, `image.coordinates` the cartesian
    coordinates of its points in bohr, `image.extent()` the frame for `imshow`, and
    `image.density` the same quantity on the whole FFT grid of the cell.


Let us now open a window with the bias. With a bias, the values are a number of
electrons per bohr$^3$, and not a density of states:

```python
for bias in (-0.15, 0.15):
    window = graphite.get_stm(height=0.85, shape=(60, 60), bias=bias)
    a, b = window.values[0, 0], window.values[40, 20]
    print(f"bias {bias:+.2f} Ry   A {a:.3e}   B {b:.3e}   B/A = {b / a:.2f}")
```

```
bias -0.15 Ry   A 1.909e-04   B 2.042e-04   B/A = 1.07
bias +0.15 Ry   A 2.793e-04   B 2.667e-04   B/A = 0.95
```

With a window of 0.15 Ry, about 2 eV, the contrast almost disappears: B/A is
1.07 for the filled states and 0.95 for the empty states. The window now
collects states from a large part of the $\pi$ bands, which sit on both atoms,
and only the few states very near the Fermi level tell A and B apart. So the
triangular image of graphite is a low-bias image.

![The STM image of graphite at constant height, and the decay of the tunnelling density into the vacuum.](img/stm_graphite.png#only-light)
![The STM image of graphite at constant height, and the decay of the tunnelling density into the vacuum.](img/stm_graphite-dark.png#only-dark)

On the left we see the image at 3.5 bohr, repeated over a few cells. The bright
spots are on B, A is dimmer but still bright, and only the centres of the
hexagons are dark. On the right we follow the tunnelling
density from the top layer up to the middle of the vacuum, 6.5 bohr. Above A and
above B it falls by a factor of 10 every 1.16 bohr, and B stays brighter than A
up to 6 bohr, so the contrast does not depend on the height of the tip. Above
the centre of the hexagon the density stays below $10^{-5}$ at every height. You
can think of it this way: the states at the Fermi level are the states near K,
and by the threefold symmetry the states of the top layer are zero on the axis
through the centre of its hexagon. The small value left there comes from the
atom of the lower layer that sits on this axis, 7.0 bohr further from the tip.
At 6.5 bohr the three curves meet, near
$3\times10^{-6}$, because there the tip is as far from this surface as from the
next copy of the slab, so the image has no contrast left.

The image here is at constant height. A microscope usually records the constant
current mode, `mode="constant-current"`, which needs the tip to reach the
set-point everywhere, also above the dark centres of the hexagons. With 13 bohr
of vacuum, as here, we stay with the constant-height image, which carries the
same contrast, and for a topograph you need a cell with more vacuum.

??? example "Code of this figure (docs/figures/stm_graphite/)"

    ```python title="compute.py"
    --8<-- "stm_graphite/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stm_graphite/plot.py"
    ```

## The tunnelling spectrum

An image is one energy at many places. Let us now take the other cut of the same
function, one place at many energies, which is what a microscope measures when it
holds the tip still and sweeps the bias:

$$
\frac{\mathrm dI}{\mathrm dV}(\mathbf r, V) \;\propto\;
\rho(\mathbf r, E_F + eV) =
\sum_{n\mathbf k} w_{\mathbf k}\,
   \tilde\delta(E_F + eV - \varepsilon_{n\mathbf k})\,
   |\psi_{n\mathbf k}(\mathbf r)|^2 .
$$

This is scanning tunnelling spectroscopy (STS). It shows a gap, a band edge or a
state inside a gap, which an image at one energy cannot show.

![Sketch: the current as the area of a window of the density of states of a honeycomb lattice, and the current and its derivative against the bias.](img/stm_sketch_didv.png#only-light)
![Sketch: the current as the area of a window of the density of states of a honeycomb lattice, and the current and its derivative against the bias.](img/stm_sketch_didv-dark.png#only-dark)

The sketch shows why the derivative is the quantity to measure. In the left
panel the curve is the density of states at the tip, here the one of a
honeycomb lattice with the hopping $t$. The current at the bias $V$ is the
shaded area, between $E_F$ and $E_F + eV$. When the bias grows by a small
step, the area grows by the value of the curve at the edge of the window. So
$\mathrm dI/\mathrm dV$ is the density of states itself, as in the right
panel. It has the two peaks at $\pm t$, where the bands have a saddle point,
and it goes to zero at the Dirac point, while $I(V)$ only changes its slope
there. We will see the same two peaks in the spectrum of graphite below.

??? example "Code of this figure (docs/figures/stm_sketch_didv/)"

    ```python title="plot.py"
    --8<-- "stm_sketch_didv/plot.py"
    ```

The wavefunctions do
not depend on the energy, so the code samples them at the tip once, and each
energy after that costs almost nothing. We compute it with `calc.get_sts()`:

```python
import numpy as np

fermi = graphite.get_scf().fermi_energy
tips = [[0, 0, 0.85], [2 / 3, 1 / 3, 0.85]]         # above A and above B
sts = graphite.get_sts(energies=fermi + np.linspace(-0.3, 0.3, 121), tip=tips,
                       width=0.02, grid=(24, 24, 1), nbnd=16)

zero = np.argmin(np.abs(sts.bias_axis))
print(sts.values.shape)                              # (energies, tips)
print(f"dI/dV at V = 0:  A {sts.values[zero, 0]:.3e}   B {sts.values[zero, 1]:.3e}")
print(f"D(E_F) = {sts.integral[zero]:.4f} states/Ry per cell")
```

```
(121, 2)
dI/dV at V = 0:  A 1.538e-04   B 2.497e-04
D(E_F) = 0.6450 states/Ry per cell
```

At zero bias the tip above B sees 1.62 times more than the tip above A, the same
contrast as in the image. Here the code computes the bands again on the full
$24\times24\times1$ mesh, 576 k-points, so $D(E_F)$ is 0.6450 states/Ry per
cell, against 2.4834 on the k-mesh of the SCF.

??? note "The keywords of `get_sts`, and what comes back"

    - **`energies`**: the energies of the tip, in Ry. There is no default, since the
      energy axis is the measurement.
    - **`tip`**: the tip positions in crystal coordinates, one row each. One point
      gives a spectrum and a row of points a line cut. With **`height`** instead, the
      code gives a map at every energy.
    - **`grid`**, **`nbnd`**: the k-mesh and the bands. A spectrum needs the full
      k-mesh, without symmetry, and `grid` builds it.
    - **`width`**, **`smearing`**, **`spin`**, **`polarization`**: as for
      `get_stm`.

    `sts.values` has the shape (energies, tips), `sts.bias_axis` is the bias in Ry
    measured from the Fermi level, `sts.integral` is $D(E)$ per cell at each energy,
    and `sts.current` is $I(V)$, the integral of the spectrum from $V = 0$, negative
    for the filled states as in an experiment.


![dI/dV of graphite above the two kinds of surface atom.](img/stm_spectrum.png#only-light)
![dI/dV of graphite above the two kinds of surface atom.](img/stm_spectrum-dark.png#only-dark)

On the left we see the whole range, $\pm 4$ V. The two curves are almost the
same away from the Fermi level. The peak at $-2.42$ V is the saddle point of the
filled $\pi$ band at M, a van Hove singularity, and the peak at $+1.86$ V is its
partner in the empty $\pi^*$ band. Above about 2.7 V the signal grows by a factor
of 4.5. These are states with much weight in the vacuum, and we did not converge
them against the size of the vacuum, so this part of the curve depends on the
cell. On the right we see the zoom near the Fermi level. Above A the spectrum
has a minimum at $V = 0$, which is the semimetal. Above B there is a small peak at
$V = 0$ instead, from the flat low-energy states of the bilayer, which sit on B.
Only near zero bias A and B differ, with B up to 1.63 times A between $-0.1$ and
$+0.1$ V. The width of the delta is
0.02 Ry, 0.27 eV, and the curve is smooth only because of this width. A sharper
spectrum needs a denser k-mesh together with a smaller `width`.

??? example "Code of this figure (docs/figures/stm_spectrum/)"

    ```python title="compute.py"
    --8<-- "stm_spectrum/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stm_spectrum/plot.py"
    ```

## Vertical transport through a two-dimensional material

So far the tip only looks at the surface. We now ask a different question, what
goes through. An electron enters at a point $\mathbf r$ above a two-dimensional
material and leaves into a substrate below it, an infinite flat plane. The current
is then set by the amplitude to go from the tip to the plane, which is the
nonlocal Green's function $G(\mathbf r, \mathbf r')$, and not by the density of
states at the tip:

$$
T(\mathbf r; E) = \int_{\rm plane}
   \bigl|G(\mathbf r, \mathbf r'; E)\bigr|^2\, d^2 r' ,
\qquad
G(\mathbf r, \mathbf r'; E) = \sum_{n\mathbf k}
   \frac{\psi_{n\mathbf k}(\mathbf r)\,\psi^{*}_{n\mathbf k}(\mathbf r')}
        {E - \varepsilon_{n\mathbf k} + i\eta} .
$$

The sum over bands is taken before the square, so two bands are two paths through
the material and they add as amplitudes, which means that they can interfere. The
substrate is the same under every lattice translation, so it conserves the
in-plane momentum, and only bands at the same $\mathbf k$ interfere. This is a
map of the vertical conductance of a sheet on a metal, as a conductive-tip
microscope measures it. We compute it with `calc.get_vertical_transport()`, here
for one sheet of graphene:

```python
graphene = Calculator.from_keywords(
    lattice="hexagonal", a=a_c, c=4.3 * a_c,
    atoms=[("C", (0, 0, 0.5)), ("C", (1 / 3, 2 / 3, 0.5))],
    pseudos={"C": "C.pbe-hgh.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=40 * RY_TO_EV, kmesh=(12, 12, 1), smearing=0.02 * RY_TO_EV, nbands=12,
    qe={"electrons": {"conv_thr": 1e-10, "mixing_beta": 0.5}})
flow = graphene.get_vertical_transport(exit_height=0.38, height=0.62, shape=(30, 30),
                                       broadening=0.02, grid=(6, 6, 1), nbnd=20)
stm = graphene.get_stm(height=0.62, shape=(30, 30), width=0.02,
                       grid=(6, 6, 1), nbnd=20)
same = np.corrcoef(flow.image.ravel(), stm.values.ravel())[0, 1]
print(f"graphene: correlation with the STM image {same:.6f}")
print(f"          open channels {flow.notes['channels']:.2f}")
```

```
graphene: correlation with the STM image 1.000000
          open channels 2.85
```

For one sheet of graphene the transport map and the STM image are the same, with
a correlation of 1.000000. At the Fermi level graphene has only the two Dirac
states at each K point, and the symmetry of K makes the substrate couple to both
equally and separately, so there is nothing for them to interfere through. Then
the current that reaches the substrate is just the density of states at the tip.
The substrate offers 2.85 open channels.

Let us now do the same for two sheets, the bilayer of the first section:

```python
flow2 = graphite.get_vertical_transport(exit_height=0.14, height=0.86, shape=(30, 30),
                                        broadening=0.02, grid=(6, 6, 1), nbnd=24)
stm2 = graphite.get_stm(height=0.86, shape=(30, 30), width=0.02,
                        grid=(6, 6, 1), nbnd=24)
same2 = np.corrcoef(flow2.image.ravel(), stm2.values.ravel())[0, 1]
print(f"bilayer:  correlation with the STM image {same2:.4f}")
print(f"          incoherent / coherent {flow2.incoherent.mean() / flow2.image.mean():.1f}")
```

```
bilayer:  correlation with the STM image 0.1562
          incoherent / coherent 26.4
```

For the bilayer the two maps are almost unrelated, with a correlation of 0.1562.
The coherent map, where the bands add as amplitudes, is 26.4 times weaker than
the incoherent one, where every band tunnels alone. So most of the paths through
the two sheets cancel each other, and the current is not what the density of
states at the tip would suggest. The k-mesh of these maps is $6\times6\times1$
with a broadening of 0.02 Ry, which is coarse for a delta at the Fermi level, so
the numbers show the mechanism and are not converged values.

??? note "The keywords of `get_vertical_transport`, and what comes back"

    - **`exit_height`**: the substrate plane, as a crystal coordinate along the
      stacking axis, in the vacuum below the material.
    - **`height`**: the tip plane, in the vacuum above it. The atoms must be between
      the two planes.
    - **`shape`**, **`tip`**: the points of the map, or explicit tip positions.
    - **`broadening`**: the width $\eta$ of the window of energies, in Ry. If you do
      not give it, it is $10^{-3}$ Ry, which is too narrow for most k-meshes.
    - **`energies`**: several tip energies at once, which cost little more than one.
    - **`grid`**, **`nbnd`**: the full k-mesh, with one point along the stacking
      axis.
    - **`spin`**, **`polarization`**: a magnetic **substrate**. Note that this is the
      opposite of `get_stm`, where `spin` is the tip.
    - **`tip_spin`**, **`tip_polarization`**: a magnetic tip. With both electrodes
      magnetic the map depends on the angle between the two moments, which is a
      tunnelling magnetoresistance image.

    `flow.image` is the map, `flow.incoherent` the same map with every band
    tunnelling alone, `flow.interference` the difference of the two, and
    `flow.notes["channels"]` the number of open channels to the substrate. The map is
    in arbitrary units, because the couplings of the tip and of the substrate are
    unknown constants, so what has a meaning is its shape and its contrast.


![Bilayer graphene: the STM image at the tip and the map of the current that reaches the substrate.](img/stm_transport.png#only-light)
![Bilayer graphene: the STM image at the tip and the map of the current that reaches the substrate.](img/stm_transport-dark.png#only-dark)

The figure shows the two maps of the bilayer on the same plane, each divided by
its maximum. The STM image is brightest on B, with A at 0.61 of it. The transport
map is the opposite: it is brightest on A, and B has only 0.029 of the maximum.
You can think of it as a question of the path. A sits on an atom of the lower
layer, and this is the strong bond between the two layers, so an electron that
enters at A goes down to the second layer and into the substrate. B is bright for
the tip, but its states do not carry the current through the second layer. So a
conductive tip on a bilayer sees the other sublattice than a normal STM does.

??? example "Code of this figure (docs/figures/stm_transport/)"

    ```python title="compute.py"
    --8<-- "stm_transport/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stm_transport/plot.py"
    ```

## Which k-points the current comes from

Let us now make the tip a plane too, parallel to the surface. The map in real
space is then gone, and what is left is one weight per k-point, which says from
which part of the Fermi surface the electrons tunnel:

$$
W(\mathbf k) = w_{\mathbf k}\,
  \mathrm{Tr}\!\left[ D_{\mathbf k}\, S^{\rm exit}_{\mathbf k}\,
                      D_{\mathbf k}\, S^{\rm tip}_{\mathbf k} \right],
\qquad
\sum_{\mathbf k} W(\mathbf k) = \int_{\rm tip} T(\mathbf r)\, d^2 r ,
$$

with $S_{\mathbf k}[n, m] = \int_{\rm plane}\psi^{*}_{n\mathbf k}\psi_{m\mathbf k}\,d^2 r$
the overlap of two bands on a plane and $D_{\mathbf k}$ the diagonal of the
on-shell amplitudes $\sqrt{\tilde\delta(E - \varepsilon_{n\mathbf k})}$. A state
with in-plane momentum $\mathbf k_\parallel$ decays into the vacuum as
$e^{-\sqrt{\kappa_0^2 + k_\parallel^2}\,z}$, so the states far from $\Gamma$ reach
the tip and the substrate less, and a part of the Fermi surface can be large and
still carry little current. This is what a momentum-resolved tunnelling
experiment sees. We compute it with `calc.get_momentum_transport()`, here for a
square sheet of hydrogen:

```python
def hydrogen_sheet():
    """A square sheet of hydrogen atoms, 5 bohr apart, with 15 bohr between sheets."""
    return Calculator.from_keywords(
        lattice="tetragonal", a=5.0 * bohr, c=15.0 * bohr,
        atoms=[("H", (0, 0, 0.5))], pseudos={"H": "H.pz-vbc.UPF"},
        pseudo_dir="tests/data/pseudo",
        ecut=15 * RY_TO_EV, kmesh=(4, 4, 1), smearing=0.05 * RY_TO_EV, nbands=8,
        qe={"system": {"nosym": True}, "electrons": {"conv_thr": 1e-10}})

sheet = hydrogen_sheet()
run = sheet.get_momentum_transport(exit_height=0.3, height=0.7, grid=(32, 32, 1),
                                   broadening=0.03)

k = run.kpoints[:, :2] - np.round(run.kpoints[:, :2])     # into the zone, in 2 pi/a
share = run.shares(np.linalg.norm(k, axis=1) > 0.43)       # near the X points
print(f"near X: {share['bare']:.3f} of the Fermi surface, {share['weight']:.3f} of the current")
print(f"suppression {share['suppression']:.2f}")
```

```
near X: 0.246 of the Fermi surface, 0.189 of the current
suppression 1.30
```

In the outer part of the zone, near the X points, there is 24.6% of the Fermi
surface but only 18.9% of the current, so these states tunnel 1.30 times less
than their share of the Fermi surface. The reason is their larger
$|\mathbf k_\parallel|$, which makes them decay faster into the vacuum on both
sides of the sheet.

??? note "What `get_momentum_transport` takes, and what comes back"

    `get_momentum_transport` takes the same `exit_height`, `broadening`, `grid`,
    `spin` and `polarization` as `get_vertical_transport`, and `height` can be a list
    of heights, which costs one band calculation for all of them. Four columns come
    back, one value per k-point of the full grid: `run.weight` is $W(\mathbf k)$,
    `run.tersoff_hamann` is the same with a structureless substrate, the local
    density of states on the tip plane, `run.bare` is the Fermi surface itself,
    $\sum_n \tilde\delta(E - \varepsilon_{n\mathbf k})$, and `run.incoherent` is
    every band tunnelling alone. `run.as_grid("weight")` puts a column on the
    Monkhorst-Pack grid for a picture of the zone, and `run.shares(mask)` gives the
    share of each column in a region of the zone.


![The Fermi surface of a square hydrogen sheet, and the part of it the tunnelling current comes from.](img/stm_momentum.png#only-light)
![The Fermi surface of a square hydrogen sheet, and the part of it the tunnelling current comes from.](img/stm_momentum-dark.png#only-dark)

On the left we see the Fermi surface of the sheet, a rounded square around
$\Gamma$, with the most weight near the X points, where the band is flat. In the
middle we see the current that tunnels through, which has more weight on the
diagonals instead. On the right we divide the two, k-point by k-point: the
current per state of the Fermi surface falls by a factor of 2 between
$|\mathbf k_\parallel| = 0.33$ and $0.51$, in units of $2\pi/a$. The factor
$e^{-\sqrt{\kappa_0^2 + k_\parallel^2}\,z}$, for the tip and for the substrate,
each 3 bohr from the sheet, sets the direction of this trend. Over the 3 + 3 bohr
it would give a factor of 5 to 9, and the fall is smaller here because 3 bohr
from the sheet the potential is not yet flat. The mesh is $32\times32\times1$ with a
broadening of 0.03 Ry.

??? example "Code of this figure (docs/figures/stm_momentum/)"

    ```python title="compute.py"
    --8<-- "stm_momentum/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stm_momentum/plot.py"
    ```

## One band calculation for several maps

A map on a dense k-grid spends almost all of its time in the band calculation on
the full grid. The tip, the two planes, the energies and the broadening do not
change these bands. So we compute them once with `calc.get_tunnelling_states()`
and give them to each call as `states`. Here we scan the tip height of the
vertical transmission on the square hydrogen sheet:

```python
sheet = hydrogen_sheet()
sheet.get_scf()
states = sheet.get_tunnelling_states(grid=(8, 8, 1))
for height in (0.80, 0.85, 0.90):
    image = sheet.get_vertical_transport(exit_height=0.15, height=height, shape=(6, 6),
                                         broadening=0.05, states=states)
    print(f"height {height:.2f}  largest T {image.values.max():.3e}")
```

```
height 0.80  largest T 2.679e-07
height 0.85  largest T 6.559e-08
height 0.90  largest T 2.647e-08
```

The three maps use one band calculation on the $8\times8\times1$ grid. The
transmission falls by a factor of ten over 0.10 of the cell height, as a tunnelling
current does. The same `states` work for `get_sts`, `get_momentum_transport` and
`get_qpi`. They give the same numbers as a call with its own `grid`: on the
$4\times4\times1$ grid of this sheet we found the three tunnelling results equal
bit for bit, and each call with `states` took at most 0.1 s against 0.9 to 1.0 s.
`grid`, `shift`, `kpoints`, `nbnd` and `conv_thr` go to `get_tunnelling_states`.
With `states`, a `grid`, `shift` or `kpoints` in the same call gives an error,
because it would name a k-set the states were not computed on. `get_stm` does not
take `states`, because its k-set is the reduced wedge of the denser grid.

## The orbital of the tip

So far the electron enters the material from a point. This is the tip of Tersoff
and Hamann, an s orbital, and it is exact for an s tip and not an approximation
to it. A real tip ends on an atom, and the states of that atom at the Fermi level
can be p or d. A tungsten tip has a $d_{z^2}$ orbital, and a tip with a CO
molecule at its end has the $p_x$ and $p_y$ orbitals of the oxygen. What does the
microscope see then?

The answer is the derivative rule of Chen. A tip state that is an orbital $b$ of
the apex at $\mathbf r_0$ couples to a state of the sample through a derivative of
that state at $\mathbf r_0$:

$$
M_n \propto \sum_b C_b^{*}\, \hat D_b\, \psi_n(\mathbf r_0), \qquad
\hat D_s = 1, \quad \hat D_{p_x} = \frac{1}{\kappa}\frac{\partial}{\partial x}, \quad
\hat D_{d_{z^2}} = \frac{1}{\kappa^2}\left(3\frac{\partial^2}{\partial z^2} - \nabla^2\right),
$$

and so on for the other orbitals, with $\kappa^2 = V_{\rm vac} - E$ the decay of the
vacuum at the energy of the tip. The weights $C_b$ say how much of each orbital is
in the tip state. In the transport map each tip state is one channel, so a tip is
a list of channels. The orbitals of one channel add as amplitudes, so they can
interfere. Two channels add as currents, which is what the two degenerate
$\pi$ states of a CO tip do. In plane waves the derivative is just
$i(\mathbf k + \mathbf G)$, so a channel is one more factor on the coefficients, and
the map stays a sum of Gram forms, so it is never negative.

![Sketch: an s tip and a p tip above a node of a sample state, and the current of each tip against its position.](img/stm_sketch_tip.png#only-light)
![Sketch: an s tip and a p tip above a node of a sample state, and the current of each tip against its position.](img/stm_sketch_tip-dark.png#only-dark)

The sketch shows the rule in the simplest case, a sample state
$\psi(x) = \sin(kx)$ at the height of the tip. An s tip above a node sees as
much of the positive side as of the negative side, so the two cancel and the
current is zero. A $p_x$ tip has two lobes of opposite sign. Above the node
each lobe is over the side of its own sign, so the two sides add. So the
$p_x$ tip measures the slope of the state, and its current is largest where
the current of the s tip is zero, as in the right panel.

??? example "Code of this figure (docs/figures/stm_sketch_tip/)"

    ```python title="plot.py"
    --8<-- "stm_sketch_tip/plot.py"
    ```

We give the tip with `tip_orbital`, here for graphene above an atom and above the
center of a hexagon, the hollow:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV

graphene = Calculator.from_keywords(
    lattice="hexagonal", a=4.6511 * BOHR_TO_ANGSTROM, c=20.0 * BOHR_TO_ANGSTROM,
    atoms=[("C", (0, 0, 0.5)), ("C", (1 / 3, 2 / 3, 0.5))],
    pseudos={"C": "C.pbe-hgh.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=40 * RY_TO_EV, kmesh=(12, 12, 1), smearing=0.02 * RY_TO_EV, nbands=12,
    qe={"electrons": {"conv_thr": 1e-10, "mixing_beta": 0.5}})
graphene.get_scf()
states = graphene.get_tunnelling_states(grid=(6, 6, 1), nbnd=20, conv_thr=1e-10)
z = 0.5 + 4.0 / 20.0                          # the tip 4 bohr above the sheet
sites = [[0, 0, z], [2 / 3, 1 / 3, z]]         # above an atom and above the hollow
for tip in ("s", "pz", "pxy", {"s": 1, "pz": -1}, "CO"):
    flow = graphene.get_vertical_transport(exit_height=0.38, tip=sites, broadening=0.02,
                                           states=states, tip_orbital=tip,
                                           match_height=0.5 + 3.0 / 20.0)
    atom, hollow = flow.values
    print(f"{str(tip):18s} atom {atom:.3e}   hollow / atom {hollow / atom:.3e}")
notes = flow.notes["tip"]
print(f"kappa {notes['kappa'][0]:.4f} 1/bohr, at the matching plane: vacuum condition "
      f"{notes['vacuum_condition'][0]:.2f}, basis residue {notes['basis_residue'][0]:.2f}")
```

```
s                  atom 8.081e-05   hollow / atom 9.787e-17
pz                 atom 2.759e-04   hollow / atom 7.848e-17
pxy                atom 1.082e-04   hollow / atom 1.952e+00
{'s': 1, 'pz': -1} atom 6.554e-04   hollow / atom 8.343e-17
CO                 atom 4.501e-04   hollow / atom 1.952e+00
kappa 0.5269 1/bohr, at the matching plane: vacuum condition 1.20, basis residue 0.82
```

For an s and a $p_z$ tip the hollow is dark, with $10^{-16}$ of the current above
an atom. At the Fermi level only the Dirac states at K carry the current, and
the threefold symmetry of K makes them zero at the hollow, and so is their
derivative along $z$. Their derivative along the plane is not zero there, so the
`pxy` tip sees the hollow 1.95 times brighter than an atom. So the contrast is
inverted between a metal tip and a CO tip. The hybrid `{"s": 1, "pz": -1}` gives 8
times the current of the s tip,
because its lobe points at the sample and the two orbitals add in phase. The
direction $z$ of the tip always points from the material to the tip, so $s - p_z$
is the lobe pointing down. The preset `"CO"` is the same pair, with the weight of
the real 2p orbital of oxygen.

??? note "The keywords of a tip orbital"

    - **`tip_orbital`**: `"s"` (the point tip, the default), `"pz"`, `"px"`, `"py"`, the
      d orbitals `"dxy"`, `"dyz"`, `"dz2"`, `"dxz"`, `"dx2-y2"`, and `"pxy"`, which is the
      two channels $p_x$ and $p_y$, as a CO tip has them. A dict such as
      `{"s": 1, "pz": -1}` is one channel with the weights $C_b$, which may be complex.
      A list such as `[{"s": 1, "pz": -1}, "px", "py"]` is several channels. The
      presets `"CO"`, `"W"`, `"Pb"`, `"Pt"` and `"Cu"` are the orbital family that
      carries the current at the Fermi level for each apex, with the weight of the
      real orbital of that atom.
    - **`match_height`**: the plane from which each state is continued into the
      vacuum, between the material and the tip. We explain it below.
    - **`tip_kappa`**: $\kappa$ in 1/bohr, if you want to give it. If you do not give
      it, the code takes it from the plateau of the potential in the vacuum. If you
      give it, `match_height` continues the states through a flat vacuum.
    - **`tip_frame`**: the axes of a tilted tip, as three rows $x$, $y$, $z$.
    - **`tip_channels`**: also return the map of each channel, in `flow.tip_channels`.


`get_momentum_transport` takes the same `tip_orbital`, `match_height`, `tip_kappa`
and `tip_frame`. Then the tip plane weights each state by its orbital. For example
a `pxy` tip weights a state by $|\mathbf k_\parallel + \mathbf G_\parallel|^2/\kappa^2$,
so it does not see the states at $\Gamma$. On the square hydrogen sheet, with the
tip plane 3 bohr above it, the part of the zone near X has 28.6% of the Fermi
surface, and it carries 22.2% of the current with an s tip, 24.1% with $p_z$ and
28.4% with `pxy`. With the states continued from 2 bohr the three are 22.0%, 24.4%
and 28.3%.

**Why the states are continued into the vacuum.** A derivative makes the tail of a
plane-wave state less accurate. The basis cannot represent the decay of a state
in the vacuum to any precision, and far from the material a small error of the
basis stays while the true state decays, and the derivative makes this error
larger. On graphene at 40 Ry the ratio $p_z/s$ above an atom should go to
$1 + |K|^2/\kappa^2 = 3.92$ as the tip moves away, because then only the states at
K are left. With the raw tail it reads 5.4 at 4 bohr and 49.8 at 8 bohr. With
`match_height` the code takes each state on a plane close to the material, where
the basis is accurate, and continues each in-plane component
$\mathbf G_\parallel$ of it with its own decay
$\exp(-\int_0^d \kappa_{n\mathbf G}(t)\,dt)$, with
$\kappa_{n\mathbf G}(t)^2 = \bar V(t) - \varepsilon_n + |\mathbf k_\parallel + \mathbf G_\parallel|^2$
and $\bar V(t)$ the planar average of the potential between the plane and the tip.
Then the derivatives are analytic. The ratio $p_z/s$ goes to 3.92 smoothly, and the
contrast of the figure below does not depend on the cutoff: at 4 bohr, the hollow
over the atom of the `pxy` map is 1.9520 at 40 Ry and 1.9521 at 60 Ry, where the raw
tail gives 1.81 and 1.93. It also works for the s tip, and then the map can be
computed far from the material.

Why the planar average, and not just the vacuum level? Close to the material the
potential is still below the vacuum level, so a state decays more slowly there.
With the vacuum level alone, the s map above an atom, continued from 3 bohr, is
0.885 and 0.778 of the raw plane-wave map at 3.5 and 4 bohr, where the raw map is
still good. With the planar average it is 1.010 and 0.984. What the average leaves
out is the lateral change of the potential, and it shows close to the plane: at
3.5 bohr the ratio of a bond to an atom in the s map is 0.815 continued against
0.873 raw. At 4 bohr the difference is 2%. `flow.notes["tip"]` says how far
Chen's condition is from holding, as a fraction of $\kappa^2$:
`vacuum_condition` for the potential and `basis_residue` for the basis, and
`helmholtz_residue` is the two together. With `match_height` they are measured
at the plane. `tail_noise` gives, for each orbital, the error that the
convergence threshold of the states puts on its amplitude at the tip, because the
derivative makes the error of the large plane waves larger. Here the plane at 3 bohr gives 1.20
and 0.82, so the potential is still far from flat there. The `pxy` contrast and
$p_z/s$ at 4 bohr move by 0.7% if the plane is at 2.5 bohr instead.

![Graphene seen by an s tip and by a pxy tip, and the contrast of the hollow against the height of the tip.](img/stm_tip.png#only-light)
![Graphene seen by an s tip and by a pxy tip, and the contrast of the hollow against the height of the tip.](img/stm_tip-dark.png#only-dark)

The figure shows the two maps 4 bohr above graphene, each divided by its
maximum. The circles are the atoms and the cross is a hollow. With the s tip the
hollows are the darkest points, and with the `pxy` tip they are the brightest. On
the right we follow the ratio of the hollow to the atom against the height. With
the continuation it goes from 1.91 at 3.5 bohr to 2.0000 at 10 bohr. With the raw
tail of the plane waves it moves around 1.8 and 2.0 up to 6 bohr, and above that it
has no meaning (5513 at 8 bohr).

**What the size of the orbital does.** For an orbital that stays in the flat
vacuum, the size does not change the map of that orbital. The vacuum equation
makes the average of a state over a sphere equal to its value at the center times
a constant, and the same holds for the derivatives. So the size only sets the
weight of each orbital. It matters when orbitals of different $l$ are mixed. The
presets take this weight from the real orbital of the apex atom, in the
pseudopotential file, as Bardeen's matrix element
$K_l = \int i_l(\kappa r)\,(\varepsilon - T_l) R(r)\, r^2 dr$. Each preset is one
family of orbitals, so its size only sets the scale. For a mixed tip, for example
tungsten with its s and $d_{z^2}$ orbitals, you need the share of each orbital at
the Fermi level of the apex, which comes from a calculation of the tip. Then
`defuqumat.transport.tip_presets.from_upf(path, {"s": ("6S", 0.2), "dz2": ("5D", 0.8)})`
builds the tip, where the numbers here are only an example of the form.

??? example "Code of this figure (docs/figures/stm_tip/)"

    ```python title="compute.py"
    --8<-- "stm_tip/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stm_tip/plot.py"
    ```

## Quasiparticle interference around one impurity

We now put one impurity on the surface. It scatters the Bloch states, and the
scattered waves interfere with the incoming ones, so the local density of states
gets standing waves around the impurity. Their Fourier transform shows the
scattering vectors $\mathbf q = \mathbf k - \mathbf k'$ that join two states at
the same energy. This is quasiparticle interference (QPI), and it is how an STM
measures the band structure of a surface. We follow the T-matrix method of the
review by Rhodes, Kohsaka, Hanaguri, de Almeida Marques and Wahl,
[arXiv:2607.22487](https://arxiv.org/abs/2607.22487).


![Sketch: the states of a square lattice at one energy with two scattering vectors, the change of the density of states around one impurity, and its Fourier transform.](img/stm_sketch_qpi.png#only-light)
![Sketch: the states of a square lattice at one energy with two scattering vectors, the change of the density of states around one impurity, and its Fourier transform.](img/stm_sketch_qpi-dark.png#only-dark)

The sketch shows this on the simplest model, a square lattice with
first-neighbour hopping and a potential on one site. The left panel is the
line of the states at one energy. The impurity takes an electron from
$\mathbf k$ to $\mathbf k'$ on this line, and $\mathbf q_1$ and $\mathbf q_2$
are two of these vectors, which join opposite points. The middle panel is the
change of the density of states around the impurity, a set of ripples. The
right panel is its Fourier transform. The signal is on a closed line, and
$\mathbf q_1$ and $\mathbf q_2$ end on it. Each point of this line joins two
opposite points of the left panel, so the line is the left one made twice as
large. This is what is called the $2k_F$ contour.

??? example "Code of this figure (docs/figures/stm_sketch_qpi/)"

    ```python title="plot.py"
    --8<-- "stm_sketch_qpi/plot.py"
    ```

The impurity is a Gaussian $\phi$ of width $\sigma$ at $\mathbf r_{\rm imp}$, with
the potential $V_{\rm imp} = V|\phi\rangle\langle\phi|$. Here $V$ is in Ry, and it is
the energy shift of a state that lies inside $\phi$. For this potential the whole
Dyson series sums to one number at each energy:

$$
T(\omega) = \frac{V}{1 - V g_0(\omega)},
\qquad
g_0(\omega) = \frac1N \sum_{n\mathbf k}
  \frac{|\langle\psi_{n\mathbf k}|\phi\rangle|^2}{\omega - \varepsilon_{n\mathbf k} + i\eta},
$$

and the Green's function with the impurity is
$G = G_0 + G_0\,T\,G_0$. The k-mesh of $N$ points is a supercell of $N$ surface
cells with the impurity in one of them, and the map covers that whole supercell.
So no matrix of the size of the supercell is ever inverted. The bands are
sampled at the tip points of one cell, and the other cells follow from the Bloch
theorem.

There are two ways to read $G$ at the tip, and you choose them with `readers`.
The first one, `"ldos"`, is the Tersoff-Hamann answer, the change of the local
density of states at the tip,
$\delta\rho(\mathbf r) = -\frac1\pi \mathrm{Im}\,[G_0(\mathbf r,\phi)\,T\,G_0(\phi,\mathbf r)]$.
The second one, `"landauer"`, is the tunnelling transmission of the section on
vertical transport. The electron enters at the tip point $\mathbf r$ and leaves
through an exit plane below the material:

$$
T(\mathbf r) = \int_{\rm exit} |G(\mathbf r, \mathbf r')|^2\, d^2 r' .
$$

So each scattered wave is weighted by how well it tunnels from the tip to the
exit plane, which is the matrix element of the STM, and not only by its weight at
the tip. We compute both with `calc.get_qpi()`, here for the square sheet of
hydrogen of the previous section, with the impurity on an atom and the energy at
the Fermi level:

```python
sheet = hydrogen_sheet()
fermi = sheet.get_scf().fermi_energy
qpi = sheet.get_qpi(0.5, 0.7, impurity=0, sigma=1.0, energies=[fermi],
                    readers=("ldos", "landauer"), exit_height=0.3,
                    shape=(4, 4), broadening=0.03, grid=(32, 32, 1))
print(f"T-matrix          {qpi.t_matrix[0, 0]:.4f} Ry")
print(f"wraparound        {qpi.wraparound[0, 0]:.4f}")
print(f"contour k-points  {qpi.contour_points[0, 0]:.0f}")
```

```
T-matrix          0.0431-0.0994j Ry
wraparound        0.0024
contour k-points  316
```

The impurity is weak here, $|T| = 0.108$ Ry against $V = 0.5$ Ry, because only a
small part of each state lies inside $\phi$. At the edge of the supercell of
$32\times32$ cells, $|G_0(\mathbf r,\phi)|$ has fallen to 0.0024 of its peak, so
the waves of the next impurity are not in the map, and the exit leg sees the
Fermi surface on 316 k-points.

The band calculation on the full k-mesh is the expensive step, and the
impurity, the energy and the broadening do not change it. So we compute it
once with `calc.get_qpi_bands()` and give it to every map as `states`:

```python
states = sheet.get_qpi_bands(grid=(32, 32, 1))
for eta in (0.03, 0.05):
    qpi = sheet.get_qpi(0.5, 0.7, impurity=0, sigma=1.0, energies=[fermi],
                        shape=(4, 4), broadening=eta, states=states)
    print(f"eta = {eta}  T-matrix {qpi.t_matrix[0, 0]:.4f} Ry  "
          f"wraparound {qpi.wraparound[0, 0]:.4f}")
```

```
eta = 0.03  T-matrix 0.0431-0.0994j Ry  wraparound 0.0024
eta = 0.05  T-matrix 0.0472-0.1145j Ry  wraparound 0.0007
```

At $\eta = 0.03$ Ry this is the T-matrix of the call above. A larger $\eta$
makes $G_0$ decay faster, so the wraparound drops.

??? note "The keywords of `get_qpi`, and what comes back"

    - **`potential`**: $V$ in Ry. A negative value attracts the electrons.
    - **`height`**: the tip plane, a crystal coordinate along `axis`, in the vacuum.
    - **`impurity`**: an atom index, for an impurity on that atom, or a position in
      crystal coordinates. If you do not give it, it is atom 0.
    - **`sigma`**: the width of the Gaussian in bohr. It is the size of the impurity,
      and a small impurity scatters to large $q$.
    - **`energies`**: the energies $\omega$ in Ry. If you do not give them, it is the
      Fermi level.
    - **`readers`**: `"ldos"`, `"landauer"` or both. For `"landauer"` you also give
      **`exit_height`**, the exit plane on the other side of the slab.
    - **`shape`**: tip points per surface cell. The Fourier transform then shows
      `shape` Brillouin zones along each direction.
    - **`broadening`**: $\eta$ in Ry. It must be larger than the level spacing of the
      k-mesh on the constant-energy contour.
    - **`exchange`**: for an `nspin = 2` run, a magnetic impurity, with $V + J$ for
      spin up and $V - J$ for spin down.
    - **`born`**: the first Born approximation, $T = V$.
    - **`bands`**: the band window the Green's function and the impurity live in.
      If you do not give it, every computed band is used.
    - **`exit_method`**: the exit leg of `"landauer"`, `"spectral"` (on shell, the
      default) or `"resolvent"`. Only the first one converges with the number of
      bands, see the Limits note.
    - **`grid`**, **`nbnd`**: the full k-mesh and the number of bands of the band
      calculation. The k-mesh is the supercell, so it decides the size of the map.
    - **`states`**: the bands of the full k-mesh from `calc.get_qpi_bands(grid=...,
      nbnd=...)`. The band calculation is the expensive step, and with `states` many
      impurities, energies and broadenings use one band calculation.

    `qpi.maps[reader]` is the change in real space, with the impurity cell in the
    middle, and `qpi.transforms[reader]` is its Fourier transform, with $q = 0$ in
    the middle. `qpi.qpi[reader]` is the modulus, and `qpi.backgrounds[reader]` is
    the clean surface in one cell. Two numbers tell you whether the k-mesh is enough.
    `qpi.wraparound` is how much of $|G_0(\mathbf r,\phi)|$ is left at the edge of the
    supercell, and if it is not small, the waves of the next impurity are in the map.
    `qpi.contour_points` is the number of k-points the exit leg of `"landauer"` sees
    on the constant-energy contour.


![A square sheet of hydrogen with one impurity on an atom: the QPI pattern of the local density of states at the tip, and of the transmission from the tip to the exit plane.](img/stm_qpi.png#only-light)
![A square sheet of hydrogen with one impurity on an atom: the QPI pattern of the local density of states at the tip, and of the transmission from the tip to the exit plane.](img/stm_qpi-dark.png#only-dark)

We see the $2k_F$ contour in both maps, a rounded square at about
0.9 bohr$^{-1}$ from $q = 0$, which joins opposite sides of the Fermi surface.
Its copies, shifted by the reciprocal lattice vectors, cross it, because the tip
sees the sheet at the atomic scale. The two readers have the same contour, so
the scattering vectors come from the band structure. What changes is the weight
along it. The compute script measures the strongest peak along the axes and
along the diagonals:

```
ldos      axial / diagonal 2k_F peak 0.495
landauer  axial / diagonal 2k_F peak 0.424
```

The axial peaks join the flat sides of the Fermi surface, near X. These states
have the larger $|\mathbf k_\parallel|$, so they decay faster into the vacuum and
tunnel less, as in the previous section. So with the matrix element of the STM the
axial peaks are 14% weaker, relative to the diagonal ones, than the local density
of states says. On a $40\times40$ mesh with $\eta = 0.025$ Ry the factor is 11%,
so its size moves by a few per cent with the mesh and its sign does not.

??? example "Code of this figure (docs/figures/stm_qpi/)"

    ```python title="compute.py"
    --8<-- "stm_qpi/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stm_qpi/plot.py"
    ```

## A real material: NbSe$_2$

The hydrogen sheet is the simplest cell that shows the momentum filter and the
interference. NbSe$_2$ is the real material for both. One layer of it has a
Fermi surface with a pocket at the centre of the zone and pockets at the
corners. The corner pockets have the larger $|\mathbf k_\parallel|$, so their
tails decay faster. For a pocket at K and one at $\Gamma$ the two decay
constants obey $\kappa_K^2 - \kappa_\Gamma^2 = |K|^2$, with
$|K| = 4\pi/(3a) = 1.2172$ Å$^{-1}$. So the tunnelling picture of this metal
and its density of states are two different pictures.

The calculation is set up in
[`calculations/nbse2-fermi-surface/`](https://github.com/joselado/defuqumat/tree/master/calculations/nbse2-fermi-surface).
It is one layer with norm-conserving PBE datasets, a cutoff of 60 Ry and a
$12\times12\times1$ k-mesh, and its ground state takes about twelve minutes.
The quasiparticle interference of one layer and of two layers is set up in
[`calculations/nbse2-qpi/`](https://github.com/joselado/defuqumat/tree/master/calculations/nbse2-qpi),
with scripts for a cluster. The repository has the ground state of the first
one and no tunnelling maps, so we do not show a figure here.

## What this picture of tunnelling leaves out

The current of this page comes from the states of the sample alone, to first
order in the coupling to the tip. So the tip does not change the sample. This
fails close to contact, where the tip pulls on the atoms. On a semiconductor it
also fails at the normal tunnelling distances, because the field of the tip
bends the bands under it. The states and their
energies are the Kohn-Sham ones. A gap in a spectrum is then the gap of the
functional, which is too small with LDA or PBE, and the peaks are where the
bands of the functional put them. The potential of LDA and PBE in the vacuum
has no image tail, so the decay far from the surface is not exact. The
tunnelling is elastic, with no phonon and no spin flip, and the temperature is
only the width of the delta function. And the impurity is a Gaussian
potential, and not a real atom with its own states and with the relaxation
around it.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **The tip is in the vacuum.** A tip or a plane inside the augmentation
      sphere of an ultrasoft or PAW atom gives an error.
    - **One Fermi level.** A run with a fixed total magnetization
      (`tot_magnetization`) gives an error for the image, the spectrum and the
      vertical transport.
    - **A constant-current scan needs `heights`.** The code does not know where
      the vacuum ends.
    - **The transport, the momentum weights and QPI need the full k-mesh**, with
      one point along the normal. You pass `grid`, which builds it.
    - **No absolute scale.** The transport maps and the momentum weights are in
      arbitrary units.
    - **A tip orbital needs `match_height`** to be accurate away from the
      material, and it gives an error on a spin spiral.
    - **QPI is for norm-conserving datasets without spinors**, and
      `qpi.wraparound` and `qpi.contour_points` say whether the k-mesh is
      enough.

??? note "All the limits of the tunnelling calculations, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The STM image, `get_stm`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The image of a spin spiral, for the charge | Works | The charge is periodic in the cell. |
    | A spin-resolved image of a spiral | Error | The moment turns from cell to cell. |
    | A denser `grid` on a spiral | Error | |
    | A run with a fixed total magnetization (`tot_magnetization`) | Error | It has one Fermi level per spin and a tip sees one energy. |
    | A run in an applied magnetic field | Works | The image and the spectrum use the states and the Fermi level of the run in the field, which is what a microscope sees in a field. `image.field_scale` says that the run had a field. The field acts on the spin only, so the image shows the Zeeman splitting and no orbital effect of the field. |
    | A run with a constrained moment (`constrained_magnetization`) | Error | It has not been checked. |
    | A spin spiral in a field | Error | The charge image of a spiral works without a field, but with a field it has not been checked. |
    | A magnetic tip on a run with no magnetization | Error | |
    | A tip direction across the axis of a collinear run | Error | Such a run has no transverse magnetization, which is not the same as a zero one. |
    | A constant-current scan without `heights` | Error | The scan has to end in the vacuum, before the next copy of the slab, and the code does not know where the vacuum is. Even half a period is too long for the graphite cell above with the tip at 3.5 bohr, so there is no default. For a tip that starts near the surface, the middle of the vacuum is a good upper end. |
    | A scan as long as the period of the cell along the normal, or longer | Error | There the tip is back on the copy of the plane it started from. |
    | A point where the tip never reaches the set-point | `nan` | It comes with a warning that says how many points. |
    | The image of an insulator at zero bias | Zero, with a warning | The delta sits in the gap, so for an insulator you give a `bias`. |
    | `K_POINTS gamma` | Works | All four calculations of this page work with it. |

    **The tunnelling spectrum, `get_sts`**

    The spectrum gives the same errors as the image, and the ones of this
    table, because here $\psi(\mathbf r)$ is sampled and squared at the tip.

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A symmetry-reduced k-mesh | Works | The spectrum at each tip point is averaged over the images of the point under the symmetry operations, so it is the same as on the full mesh. |
    | A symmetry-reduced k-mesh for a spinor run with a moment | Works | Some operations reverse the moment and come with time reversal, so they are taken as well, and the three magnetization channels are turned back as an axial vector before the average. |
    | A symmetry-reduced k-mesh for a collinear `nspin = 2` run | Works | Each channel is averaged as the charge is. |
    | A symmetry-reduced k-mesh for a spinor without a moment, with norm-conserving pseudopotentials | Works | Only the charge is averaged, as for `nspin = 1`. |
    | A symmetry-reduced k-mesh for a spinor without a moment, with ultrasoft or PAW pseudopotentials | Error | It has not been checked. You pass `grid`, which builds the full mesh, or run with `nosym`. |
    | A symmetry-reduced, shifted k-mesh | Error | The group does not map the mesh onto itself. You pass `grid`, or run with `nosym`. |
    | A tip inside the augmentation sphere of an ultrasoft or PAW atom | Error | There the pseudo-wavefunction is not the true one. So the tip has to be farther from every atom than the augmentation radius, and in practice this means in the vacuum above a surface. |
    | Any tip position in a dense bulk crystal with these datasets | Error | The layers are closer together than that radius (2.4 bohr for SiC), and this is the expected answer, since a tip belongs above a surface. |
    | An ultracell | Works | An ultracell already needs `nosym`, so the error for a symmetry-reduced k-mesh never applies to it. The augmentation-sphere error does apply, to its image, its spectrum and its transmission, and we check it on the atoms of the unit cell, which are the same in every copy. |
    | A `bias` together with `energies` | Error | `sts.current` is already that window. |
    | The constant-current mode | Error | A tip that moves while the bias is swept is a different experiment. |
    | `sts.current` when the step of the energy axis is larger than `width` | Error | The integral would then be wrong by orders of magnitude, not by a few per cent. |
    | A run with no Fermi level | Works, with a warning | The zero of bias is the middle of the gap. If the run has no gap either, `sts.current` gives an error. |

    **The vertical transport, `get_vertical_transport`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A k-mesh with more than one point along the stacking axis | Error | The momentum along the normal is not conserved, and two such points interfere with a phase that depends on where the substrate plane is. |
    | A symmetry-reduced k-mesh | Error | A mirror through the slab exchanges the tip and the substrate. `grid` builds the full mesh. |
    | A tilted substrate plane | Not possible | The substrate plane is always a lattice plane, set by `exit_height`, while the tip plane may be tilted. |
    | A tip plane, a substrate plane or a matching plane (`match_height`) inside an augmentation sphere of an ultrasoft or PAW atom | Error | In the vacuum these datasets need nothing extra. |
    | A magnetic tip or a magnetic substrate on a run with no magnetization | Error | |
    | A direction across the axis of a collinear run, for the tip or for the substrate | Error | |
    | A spin spiral | Error | The spectrum samples each state on one plane-wave list. |
    | A fixed `tot_magnetization` | Error | As for the image. |
    | An applied magnetic field | Error | The image takes a field, but the transmission in a field has not been checked. |
    | A `bias` window whose energy step is larger than `broadening` | Error | The current would be wrong by orders of magnitude, and the error says which `nenergies` is enough. |
    | Atoms that are not between the two planes | Warning | |
    | The tip, the substrate and the scale | Fixed by the model | The tip is an s-wave tip unless you give `tip_orbital`, the substrate is infinite and flat, and the map has no absolute scale, because the couplings of the tip and of the substrate are unknown constants. |

    **A tip orbital**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A tip orbital | Works | It uses the derivative rule of Chen, which is exact only where the potential is flat, and `flow.notes["tip"]` says how far that is from true. |
    | A tip orbital without `match_height` | Works near the material | The derivative is taken on the raw plane-wave tail. Far from the material that tail has an error, and the derivative makes it larger. |
    | A tip orbital with `match_height` | Works | The states are continued from a plane through the planar average of the potential. Then the error is the lateral change of the potential between that plane and the tip, which the average leaves out. |
    | `tip_kappa` | Works | The continuation takes the vacuum as flat, also on a cell with a vacuum plateau. |
    | A complex channel such as `{"px": 1, "py": 1j}` on a symmetry-reduced k-mesh | Error | The completion drops the operations with time reversal, which would turn it into its conjugate. Real channels work there and are turned with each operation. |
    | `match_height` on a symmetry-reduced k-mesh | Error | You pass `grid`. |
    | A tip orbital on a spin spiral | Error | |
    | Tip points on both sides of the material | Error | The direction of $z$ is then not defined. |
    | A run with an electric field (`tefield` or `lelfield`) | Needs `tip_kappa` | Such a run has no single vacuum level. |
    | The preset `"Pb"` | Works | It is the three p orbitals with one weight, which is a Pb apex whose $p_{1/2}$ and $p_{3/2}$ states carry the same weight per state. With different weights the tip states of a Pb apex are not one orbital times one spin, and the code has no such tip. |
    | `from_upf` with a fully relativistic file | Error | There two orbitals share one label, such as the $j = 1/2$ and $j = 3/2$ 6P orbitals of Bi. |
    | Equal weights on the five d orbitals | Not a round tip | The weights are those of Chen's table, which are not normalized in the same way for the five d orbitals, so equal weights on the five are not a round tip, while on the three p orbitals they are. |
    | A tip orbital in the STS spectrum, the QPI map, the STM image or the ultracell transport | Not available | These keep the s tip. The STM image of a tip orbital is the map with `exit_region="volume"`. |

    **The momentum-resolved transport, `get_momentum_transport`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The k-mesh, the two planes and the substrate | As for the vertical transport | It gives the same errors. |
    | Both planes on the same side of the slab | Warning | |
    | A magnetic tip (`tip_spin`) | Not available | A magnetic plane tip mixes the two spinor components in a way the integral over the plane does not reduce, so for a magnetic tip you use the map of `get_vertical_transport`. |
    | A tilted tip plane | Not possible | The tip plane is always parallel to the layers, given by `height`. |
    | The scale of the weights | No absolute scale | `run.shares()` gives shares of a total. |

    **Quasiparticle interference, `get_qpi`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The broadening $\eta$ | Must be much smaller than the distance in energy to the edge of the band | Otherwise the constant-energy contour is a disk. |
    | The supercell, $N a$ | Must be larger than about $2\pi v/\eta$ | Otherwise the exit leg of `"landauer"` sees the contour on a few k-points, and the map takes the shape of the k-mesh. |
    | The supercell, $N a$ | Must also be larger than about $9 v/\eta$ | Otherwise the waves of the next impurity are in the map. These three are one condition on the k-mesh, and `qpi.wraparound` and `qpi.contour_points` are the numbers to check. |
    | The number of bands, `nbnd` | Changes $T$ | The Green's function and the impurity live in the computed bands, as in a Wannier model. |
    | `exit_method="resolvent"`, the literal $1/(\omega - \varepsilon + i\eta)$ on the exit leg | Does not converge with the number of bands | As in the vertical transport. Use the on-shell exit leg. |
    | A spinor run, a spin spiral | Error | |
    | An ultrasoft or PAW dataset | Error | The overlap $\langle\psi\vert\phi\rangle$ uses the pseudo-wavefunction, which is not the true one inside the augmentation sphere. |
    | A symmetry-reduced k-mesh, or a k-mesh with more than one point along the normal | Error | `grid` builds the full mesh. |
    | The impurity and the planes | Fixed by the model | The impurity is one Gaussian, and a tip and an exit plane in the vacuum are needed, as for the vertical transport. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The four calculations of this page with `K_POINTS gamma` | An explicit $k = 0$ | 1e-7, which is what two SCFs at `conv_thr = 1e-15` agree to. |
    | The spectrum on a symmetry-reduced k-mesh, on fcc nickel, a spinor run with a moment | The full mesh | The charge and the magnetization agree to $10^{-6}$ of their size. |
    | The spectrum on a symmetry-reduced k-mesh, on bcc Nb and on trigonal Se, spinors without a moment | The full mesh | The charge agrees to $10^{-9}$ and $3 \times 10^{-8}$ of its size. |
    | The map of a $p_z$ tip on graphene at 40 Ry, on the raw plane-wave tail | | It is wrong above about 4 bohr. |
    | The continuation with `match_height` on graphene | The raw map | The error is 2 to 7% in a lateral ratio 0.5 to 1 bohr above the plane. |
    | The continuation with `tip_kappa` on graphene | The raw map | The s map is 0.78 of the raw map 1 bohr above the plane. |
    | QPI on graphene, $18\times18$: the deviation from the threefold symmetry of $\lvert\delta T(q)\rvert$ | Zero | 0.35 at $\eta = 0.03$ Ry and 5e-3 at $\eta = 0.08$ Ry. This measures the condition on $2\pi v/\eta$. |
    | QPI on graphene at 1.1 eV from the Dirac point with $\eta = 0.06$ Ry | | No QPI pattern at all, because the contour is smeared out and 96% of $\lvert\delta\rho\rvert^2$ is within 4 bohr of the impurity. |
    | $T$ of graphene against `nbnd` | | It moves from 1.90 to 1.70 Ry between 12 and 20 bands. |
    | The QPI pattern of the hydrogen sheet against the number of bands, with the on-shell exit leg | | It changes by 1e-3 between 32 and 128 bands. |
    | The same with `exit_method="resolvent"` | | It changes by 4e-2 between 32 and 64 bands and does not converge. |

## Things to try

- **Lift the tip.** Change `height=0.85` to `height=0.90` in the first snippet,
  which moves the tip 1 bohr up. By how much does the current above B fall,
  and does the ratio B/A change? Compare with the factor of 10 every 1.16
  bohr of the figure.
- **A wider impurity.** Change `sigma=1.0` to `sigma=2.0` in `get_qpi`. A wide
  impurity scatters less to large $q$. How does $|T|$ change, and which copies
  of the $2k_F$ contour in the Fourier transform lose weight?

The notebooks for this page are
[40, STM images](https://github.com/joselado/defuqumat/blob/master/notebooks/40_stm_images.ipynb),
[41, vertical transport](https://github.com/joselado/defuqumat/blob/master/notebooks/41_vertical_transport.ipynb)
and
[55, quasiparticle interference](https://github.com/joselado/defuqumat/blob/master/notebooks/55_quasiparticle_interference.ipynb).
