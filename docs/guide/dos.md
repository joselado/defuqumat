# Density of states

How many states does a crystal have at each energy, and on which atoms do they
live? In this page we compute the density of states of silicon and of aluminium,
the number of states per unit energy that tunnelling spectroscopy and
photoemission measure. We first count the states of a chain by hand, to see where
the peaks of a density of states come from. Then we compute it, and its
projection on the atomic orbitals, which tells us which atom and which orbital
each state comes from. At the end we compute the density of states with no band at
all, by the kernel polynomial method.

| | In short |
|---|---|
| **What we compute** | The density of states $D(E)$ and its integral $N(E)$, the projections $D_i(E)$ on the atomic orbitals with the Löwdin charges, and by the kernel polynomial method the local density of states and the unfolded spectral function $A(\mathbf k, E)$ |
| **What measures it** | Tunnelling spectroscopy and photoemission give $D(E)$. The specific heat and the Pauli susceptibility give $D(E_F)$. X-ray absorption gives the orbital character. STM gives the local density of states, and ARPES the spectral function. |
| **Where it appears** | Semiconductors (Si), simple metals (Al), band magnets (Fe, Co, Ni), graphene, a crystal with a defect |
| **The calls** | `calc.get_dos()`, `calc.get_pdos()`, `calc.get_kpm_dos()`, `calc.get_kpm_pdos()`, `calc.get_kpm_ldos(points)`, `calc.get_kpm_unfolded(primitive_lattice, kpoints)` |

## Counting the states of a band

Let us take a chain of atoms with one orbital each and a hopping $t$ between
first neighbours. Its band is $E(k) = -2t\cos ka$. A chain of $N$ atoms has $N$
allowed values of $k$, equally spaced in the Brillouin zone, and each one is a
state for each spin. So to find how many states have their energy between $E$ and
$E + dE$, we count the values of $k$ whose energy is in this window. Where the
band is steep, a window of energy holds few values of $k$. Where the band is
flat, it holds many. So the number of states per unit energy is the inverse of
the slope of the band, and it is largest where the band is flat.

![Sketch: the band of a chain with a mesh of k-points, its density of states from the mesh with two widths against the exact one, and the density of states of free electrons in one, two and three dimensions.](img/dos_sketch_counting.png#only-light)
![Sketch: the band of a chain with a mesh of k-points, its density of states from the mesh with two widths against the exact one, and the density of states of free electrons in one, two and three dimensions.](img/dos_sketch_counting-dark.png#only-dark)

In the left panel the dots are a mesh of 32 k-points in the zone, of which we
show the half with $k \ge 0$, and the thin lines carry each level to the energy
axis. The levels are dense near the bottom and near the top of the band, where
the band is flat, and they are sparse in the middle. The solid curve labelled
exact in the middle panel is the exact result, $1/(\pi\sqrt{4t^2 - E^2})$ per site and per
spin. It diverges at both edges of the band. This is what is called a van Hove
singularity, and every band has them where its slope is zero.

On a computer we have the levels of a finite mesh, so we replace each level by a
peak of finite width and add the peaks. The orange curve uses a Gaussian of width
$0.05\,t$. This is narrower than the distance between the levels, so we see each
k-point as its own peak, and this is not physics. The green curve uses $0.3\,t$.
It is smooth, but it rounds the two singularities, and it puts states outside the
band, where there are none. So the width and the mesh have to be chosen together,
and this is the reason for the two methods of the next sections. The dashed line
is the Fermi level. The states below it are occupied, and the shaded area is
their number $N(E_F)$.

The right panel shows why the dimension matters. For free electrons the density
of states falls as $E^{-1/2}$ in one dimension, it is a constant in two, and it
grows as $E^{1/2}$ in three. So a band edge is a divergence in a chain, a step in
a layer and a square root in a bulk crystal.

??? example "Code of this figure (docs/figures/dos_sketch_counting/)"

    ```python title="plot.py"
    --8<-- "dos_sketch_counting/plot.py"
    ```

## Where the density of states is seen

- **Simple metals.** In aluminium the density of states follows the square root
  of free electrons, as we see below. Its value at the Fermi level gives the
  electronic specific heat, $\gamma = \pi^2 k_B^2 D(E_F)/3$, and the Pauli
  susceptibility, $\mu_B^2 D(E_F)$. The measured $\gamma$ is larger than this
  band value, because the phonons make the electrons heavier
  ([Phonons](phonons.md)).
- **Semiconductors.** In silicon the density of states is zero in the gap.
  Tunnelling spectroscopy sees the gap as an interval of voltage with no
  current, and photoemission sees the valence band with its $s$ part at the
  bottom and its $p$ part at the top.
- **Band magnets.** Iron, cobalt and nickel have a narrow $d$ band with a large
  density of states at the Fermi level. A metal becomes a ferromagnet when the
  exchange energy times $D(E_F)$ per spin is larger than one, which is the Stoner
  criterion ([Collinear and noncollinear magnetism](magnetism.md)).
- **Graphene.** The two bands touch at a point, and the density of states goes
  to zero linearly there. Tunnelling spectroscopy sees this as a dip of
  $dI/dV$ at the Dirac point ([STM images and tunnelling](stm.md)).
- **A crystal with a defect.** A vacancy in silicon has localized states that
  live on the atoms around it. A tunnelling spectrum taken on the defect shows
  them as peaks, and we compute them at the end of this page.

Tunnelling spectroscopy measures $dI/dV$, which follows the density of states of
the sample at the position of the tip. Photoemission gives the occupied part and
inverse photoemission the empty part. The specific heat at low temperature and
the Pauli susceptibility give one number, $D(E_F)$. X-ray absorption starts from
a core level of one element, so it sees the empty states with the orbital
character that the selection rules allow on that element.

## The density of states

We now write down what we compute. The density of states is

$$
D(E) = \sum_n \int_{\rm BZ} \frac{d\mathbf k}{(2\pi)^3}\,
  \delta(E - \varepsilon_{n\mathbf k})
  \;\approx\; \sum_{n\mathbf k} w_{\mathbf k}\,\delta(E - \varepsilon_{n\mathbf k}).
$$

It says how many states the crystal has at energy $E$. This is the count of the
sketch, with a delta function for each level. This is what tunnelling
spectroscopy (STS) and photoemission measure, and its value at the Fermi level
enters the specific heat and the Pauli susceptibility of a metal. Its integral up
to $E$,

$$
N(E) = \int_{-\infty}^{E} D(E')\,dE',
$$

counts the states below $E$, so at the Fermi level $N$ is the number of valence
electrons.

On a finite k-mesh the delta function is a problem, and we can treat it in two
ways. **Smearing** replaces the delta function by a peak of finite width
`degauss`: a Gaussian, or the Methfessel-Paxton, Marzari-Vanderbilt or
Fermi-Dirac functions. **Tetrahedra** interpolate the bands linearly between the
k-points and integrate exactly inside each tetrahedron, so they give no
artificial width. Smearing is the normal choice for a metal inside the SCF,
because it makes the occupations smooth.

![Sketch: the occupation of the states of a metal near the Fermi level with the four smearings, and the broadened delta function of each.](img/dos_sketch_smearing.png#only-light)
![Sketch: the occupation of the states of a metal near the Fermi level with the four smearings, and the broadened delta function of each.](img/dos_sketch_smearing-dark.png#only-dark)

The left panel shows what a smearing does in the SCF of a metal. Without it the
occupation is the dashed step, one below the Fermi level and zero above. Then a
state that crosses the Fermi level between two iterations changes the density by
a jump, and the sum over the k-mesh converges slowly. Each smearing replaces the
step by a smooth curve of width `degauss`. The Fermi-Dirac one is the occupation
at a real temperature, and it has long tails. The Gaussian one is the shortest.
The Methfessel-Paxton occupation goes up to 1.035 and down to $-0.035$, and the
Marzari-Vanderbilt one goes up to 1.083 and never below zero. These two are built
so that the error of the total energy of a metal is small also with a large
width, and this is why they are the usual choice for a metal. The right panel
shows the same four functions as the peak that replaces a delta function, which
is the derivative of the occupation. The peaks of Methfessel-Paxton and of
Marzari-Vanderbilt go below zero. So a density of states drawn with them can be
negative beside a sharp peak, and for a plot the Gaussian or the tetrahedra are
the better choice.

??? example "Code of this figure (docs/figures/dos_sketch_smearing/)"

    ```python title="plot.py"
    --8<-- "dos_sketch_smearing/plot.py"
    ```

Here we take silicon with tetrahedra. We compute it with `calc.get_dos()`:

```python
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

calc = Calculator.from_keywords(
    lattice="fcc", a=10.20 * bohr,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=16.0 * RY_TO_EV, kmesh=(6, 6, 6), kshift=(1, 1, 1),
    qe={"electrons": {"conv_thr": 1e-10}})
dos = calc.get_dos(grid=(12, 12, 12), nbnd=8, scheme="tetrahedra")

print(f"{dos.states_below(dos.fermi_energy):.4f} states below the top of the valence band")
```

```
8.0000 states below the top of the valence band
```

This is the silicon of the `pw.x` input file `docs/figures/bands_silicon/si.in`,
which
`Calculator.from_file("docs/figures/bands_silicon/si.in", pseudo_dir="tests/data/pseudo")`
reads, here given with keywords. Its lattice
constant is 10.20 bohr and its cutoff is 16 Ry.

A density of states is a non-self-consistent run. We keep the density of the SCF
and compute the bands again on the denser `grid`, so the DOS can use many more
k-points than the SCF. If you do not give `grid`, the code uses the k-points of
the SCF, which are rarely enough.

??? note "The keywords of `get_dos`, and what the result holds"

    The keywords of `get_dos` are:

    - **`grid`**: the Monkhorst-Pack mesh of the DOS, for example `(12, 12, 12)`.
      It is reduced with the symmetry of the crystal.
    - **`nbnd`**: the number of bands. Add empty bands to see the conduction band.
    - **`scheme`**: `"tetrahedra"`, `"tetrahedra_opt"`, `"tetrahedra_lin"`,
      `"gaussian"`, `"m-p"`, `"m-v"` or `"f-d"`. If you do not give it, the code
      uses the occupation scheme of the SCF.
    - **`degauss`**: the width of the smearing, in Ry.
    - **`emin`, `emax`, `delta_e`**: the energy window and its step, in Ry.

    `dos.energies` is in Ry and `dos.dos` in states per Ry per cell, and
    `dos.energies_ev` and `dos.dos_ev` are the same in eV. The spin degeneracy is
    included. For a spin-polarized run, `dos.dos` has a first axis for the two
    spin channels. `dos.at(E)` gives $D(E)$ and `dos.states_below(E)` gives
    $N(E)$, both interpolated, and `dos.plot()` draws the DOS with the zero at
    the Fermi level.

![The density of states of silicon and of aluminium.](img/dos_silicon_aluminium.png#only-light)
![The density of states of silicon and of aluminium.](img/dos_silicon_aluminium-dark.png#only-dark)

On the left we see silicon on a $12\times12\times12$ mesh. The grey band is the
gap between the highest valence level and the lowest conduction level of this
mesh. With tetrahedra, the DOS in the gap is exactly zero. A Gaussian of 0.02 Ry
puts states into the gap, 0.02 states/eV at mid-gap, and these states do not
exist. The Gaussian also rounds the sharp peaks, which are the van Hove
singularities of the bands. So for an insulator, tetrahedra are the better choice.

On the right we see aluminium on a $16\times16\times16$ mesh, with tetrahedra. From
the bottom of the band to about 6 eV below the Fermi level, the DOS follows $\sqrt{E - E_0}$, the DOS of
free electrons in three dimensions (dashed). This is why aluminium is the
standard example of a nearly-free-electron metal. Near the Fermi level, the
deviations come from the gaps that the lattice potential opens at the zone
boundary. At the Fermi level we read 0.33 states per eV and per atom, where the
dashed curve gives 0.38. The 0.33 is about 15% below the published band
value, probably because of the tetrahedra on a $16\times16\times16$ mesh, so the
dip should not be read as physics without a denser mesh. The integral of the DOS up to the Fermi level is
3.000001, the three valence electrons of aluminium.

??? example "Code of this figure (docs/figures/dos_silicon_aluminium/)"

    ```python title="compute.py"
    --8<-- "dos_silicon_aluminium/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "dos_silicon_aluminium/plot.py"
    ```

## The projected density of states

Let us now ask which atom and which orbital a state belongs to. We answer it by
projecting each Kohn-Sham state on the atomic orbitals $\phi_i$, which are in the
pseudopotential file:

$$
D_i(E) = \sum_{n\mathbf k} w_{\mathbf k}\,
  \left|\langle\tilde\phi_i|\hat S|\psi_{n\mathbf k}\rangle\right|^2\,
  \delta(E - \varepsilon_{n\mathbf k}),
\qquad
|\tilde\phi\rangle = O^{-1/2}|\phi\rangle,\quad
O_{ij} = \langle\phi_i|\hat S|\phi_j\rangle .
$$

We first make the orbitals orthonormal, which is the Löwdin construction, so the
weights of one state add up to at most one. $\hat S$ is the overlap operator of
an ultrasoft or PAW dataset, and the identity for a norm-conserving one. This is
the same projection as `projwfc.x` of Quantum ESPRESSO. The integral of $D_i$ up
to the Fermi level is the Löwdin charge of orbital $i$. The part of the occupied
states that the atomic orbitals cannot describe is the spilling parameter:

$$
\text{spilling} = 1 - \frac{1}{N_{\rm elec}}\sum_i\int^{E_F} D_i(E)\,dE .
$$

A small spilling means that the atomic orbitals are a good language for the
bonds of this crystal. The orbital character of the states is what X-ray
absorption and resonant photoemission see. Here we take silicon with an
ultrasoft dataset. We compute it with `silicon.get_pdos()`:

```python
silicon = Calculator.from_keywords(
    lattice="fcc", a=10.20 * bohr,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-n-rrkjus_psl.0.1.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=20.0 * RY_TO_EV, ecutrho=160.0 * RY_TO_EV, kmesh=(8, 8, 8), nbands=8,
    qe={"electrons": {"conv_thr": 1e-10}})
pdos = silicon.get_pdos()

print(pdos.charges.format(("Si",)))
s = pdos.select(l="s")              # both atoms, states/Ry
p1 = pdos.select(atom=0, l="p")     # the first atom only
```

```
Lowdin Charges:

     Atom #   1 (Si): total charge =   3.9647
       s =   1.1596
       p =   2.8051, pz=  0.9350, px=  0.9350, py=  0.9350
     Atom #   2: total charge =   3.9647
       s =   1.1596
       p =   2.8051, pz=  0.9350, px=  0.9350, py=  0.9350
     Spilling Parameter:   0.0088
```

This is the silicon of the file `docs/figures/dos_pdos/si-us.in`, which
`Calculator.from_file("docs/figures/dos_pdos/si-us.in", pseudo_dir="tests/data/pseudo")`
reads, with cutoffs of 20 and 160 Ry.

`get_pdos` takes the same `grid`, `nbnd`, `scheme` and `degauss` as `get_dos`.
`pdos.select(atom=..., l=..., species=..., m=...)` sums the channels that match,
and `l` can be a number or a letter. `pdos.total` is the normal DOS on the same
energies. `pdos.charges` holds the Löwdin charges: `charges.total` per atom,
`charges.charges` per atom and $l$, and `charges.spilling`. `pdos.plot(by="l")`
draws the projections by angular momentum, and you can also choose `by="shell"`
or `by="species"`. For a spin-orbit run, the channels are resolved by $j$ and
$m_j$ instead of $m$, and `pdos.select(j=..., mj=...)` picks them.

For a noncollinear run without spin-orbit coupling there are two curves per
channel, up and down along $z$. With `get_pdos(spin_axis="local")` each atom is
resolved along its own moment instead, and `pdos.spin_axes` holds these
directions. This is the choice for a magnet whose moments are not parallel, and
it is the default for a spin spiral
([the limits of the spiral page](spirals.md) say more).

The weights along a band path, the "fat bands", come from
`calc.get_band_projections(kpoints)`. It solves the bands on the path at the
converged density and projects each state, with no average over symmetry,
because the other points of a star are not on the path:

```python
fat = calc.get_band_projections(calc.kpath("L-G-X", 20), nbnd=8)

s = fat.select(l="s")[0]            # (nk, nbnd), both atoms
p = fat.select(l="p")[0]
import numpy as np
g = int(np.argmin(np.linalg.norm(np.asarray(fat.kpoints.coords), axis=1)))  # Gamma
print(fat.weights.shape)
print(f"lowest band at Gamma: s {s[g, 0]:.3f}, p {p[g, 0]:.3f}")
print(f"top valence band at Gamma: s {s[g, 3]:.3f}, p {p[g, 3]:.3f}")
```

```
(1, 20, 8, 8)
lowest band at Gamma: s 0.996, p 0.000
top valence band at Gamma: s 0.000, p 0.963
```

Here `calc` is the silicon with the norm-conserving dataset of the first
snippet. `fat.select` takes the same keywords as `pdos.select` and gives
`(nspin, nk, nbnd)`. We see that the lowest band at $\Gamma$ is an $s$ state
and the top of the valence band a $p$ state, so the $sp^3$ picture of the
figure below is also there point by point.

![The projected density of states of silicon, by angular momentum.](img/dos_pdos.png#only-light)
![The projected density of states of silicon, by angular momentum.](img/dos_pdos-dark.png#only-dark)

The figure shows silicon with an ultrasoft dataset, on a $12\times12\times12$
mesh with tetrahedra, and the grey area is the total DOS. We see that the bottom
of the valence band, from $-12$ to about $-8$ eV, is mostly $s$, and the top,
from about $-4$ eV to the gap, is almost only $p$. In between, the two mix. This
is the $sp^3$ picture of a covalent semiconductor, here read from the
projections. The conduction band is mostly $p$ too. The coloured curves sum to
slightly less than the total, and the difference is the spilling, 0.9% of the
valence charge here.

??? example "Code of this figure (docs/figures/dos_pdos/)"

    ```python title="compute.py"
    --8<-- "dos_pdos/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "dos_pdos/plot.py"
    ```

## The density of states without bands

So far the DOS came from the bands, so we needed every band in the energy window.
The cost of the bands grows with the square of their number, and in a large cell
there are many of them. We now compute the same DOS with no band at all, by the
kernel polynomial method (KPM). The DOS is a trace,
$D(E) = \sum_{\mathbf k} w_{\mathbf k}\,{\rm Tr}\,\delta(E - H_{\mathbf k})$,
taken in the plane-wave basis. We rescale the Hamiltonian to $H' = (H - c)/s$, so
that its whole spectrum is inside $[-1, 1]$, and we expand the delta function in
the Chebyshev polynomials $T_n$:

$$
D(E) = \frac{1}{\pi s\sqrt{1-x^2}}\Big[g_0\mu_0 + 2\sum_{n\ge1} g_n\,\mu_n\,T_n(x)\Big],
\qquad \mu_n = \sum_{\mathbf k} w_{\mathbf k}\,{\rm Tr}\,T_n(H'_{\mathbf k}),
$$

with $x = (E - c)/s$. The polynomials obey $T_{n+1}(H') = 2H'T_n(H') - T_{n-1}(H')$,
so each moment $\mu_n$ costs one application of $H$ to a vector, and nothing is
diagonalized. We take the trace as an average over a few random vectors, so the
DOS has a statistical error, which falls as one over the square root of their
number. The factors $g_n$ are the Jackson kernel, which turns the cut series of a
delta function into a positive peak, close to a Gaussian. Its width is the
broadening, and it sets how many moments we need.

![Sketch: the Chebyshev series of a delta function cut at 40 moments, without and with the Jackson kernel, and the Jackson peak at five energies.](img/dos_sketch_kpm.png#only-light)
![Sketch: the Chebyshev series of a delta function cut at 40 moments, without and with the Jackson kernel, and the Jackson peak at five energies.](img/dos_sketch_kpm-dark.png#only-dark)

The sketch shows what the kernel does, for one level at $x_0 = 0.3$ and 40
moments. The orange curve is the series with $g_n = 1$. It has a peak at the
level, but it oscillates over the whole interval and it goes down to $-2.9$, so
it cannot be a density of states. The blue curve has the Jackson factors. It is
positive everywhere, and it follows the dashed Gaussian of standard deviation
$\sigma = (\pi/N)\sqrt{1 - x_0^2 + x_0^2/N} = 0.075$. The price is the width: with $N$
moments we cannot see anything narrower than $\pi/N$ of the half width of the
spectrum. The right panel shows the same peak at five energies. The peak is
narrower and higher towards the edges of the interval, with $\sigma = 0.079$ at
the centre and 0.036 at $x_0 = 0.9$. This is why we give the broadening at a
reference energy.

??? example "Code of this figure (docs/figures/dos_sketch_kpm/)"

    ```python title="plot.py"
    --8<-- "dos_sketch_kpm/plot.py"
    ```

We compute it with `calc.get_kpm_dos()`:

```python
from defuqumat import Calculator

calc = Calculator.from_keywords(
    lattice="fcc", a=5.398, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=217.7, kmesh=(6, 6, 6), kshift=(1, 1, 1))
top = calc.get_scf().homo
kpm = calc.get_kpm_dos(broadening=0.01, n_random=16, control_variate=False)

print(f"{kpm.n_moments} moments on [{kpm.centre - kpm.half_width:.2f}, "
      f"{kpm.centre + kpm.half_width:.2f}] Ry")
print(f"{kpm.count_at(top + 0.02):.2f} +- {kpm.count_error_at(top + 0.02):.2f} "
      "states below the gap")
```

```
1610 moments on [-0.74, 16.10] Ry
7.89 +- 0.15 states below the gap
```

Here we switch off `control_variate`, which is on by default and which we see below,
to show the plain random trace. The count is 8, the four valence bands with their
spin, within its error. With
an `ecut` of 16 Ry the interval reaches 16 Ry, so we need 1610 moments for a
broadening of 0.01 Ry.

??? note "The keywords of `get_kpm_dos`, and what the result holds"

    The keywords of `get_kpm_dos` are:

    - **`broadening`**: the half width at half maximum of the peak, in Ry, at
      `reference_energy`. It sets the number of moments. The Jackson peak narrows
      towards the edges of the spectrum, and `kpm.broadening_at(E)` gives it at
      any energy.
    - **`n_moments`**: the number of moments, if you want to give it instead of
      `broadening`.
    - **`n_random`**: the number of random vectors per k-point. The error falls
      as one over its square root.
    - **`seed`**: the seed of the random vectors, kept on the result.
    - **`kernel`**: `"jackson"` (the default), `"lorentz"`, which gives a
      Lorentzian peak, or `"fejer"`.
    - **`trace`**: `"stochastic"`, or `"exact"`, which uses every plane wave as a
      start vector. The exact trace has no error, and it is for small cells.
    - **`emin`, `emax`, `delta_e`**: the energy window and its step, in Ry. If you
      do not give them, the window goes from below the lowest band to 1 Ry above
      the Fermi level (the top of the valence band for an insulator).

    `kpm.dos` is in states per Ry per cell and `kpm.dos_error` is its standard
    error. `kpm.count_at(E)` and `kpm.count_error_at(E)` give $N(E)$ and its
    error. The moments stay on the result, so
    `kpm.reconstructed(n_moments=..., kernel=...)` gives the DOS at a coarser
    broadening, or with another kernel, with no new calculation.

![The KPM density of states of silicon, near the gap and over the whole basis.](img/dos_kpm.png#only-light)
![The KPM density of states of silicon, near the gap and over the whole basis.](img/dos_kpm-dark.png#only-dark)

On the left we see silicon on a $4\times4\times4$ mesh with a broadening of
0.01 Ry, and the DOS of 12 bands with a Gaussian of the same half width
(dashed). The two agree within the shaded band of two standard errors. On the
right we use the same moments over the whole interval, cut to 200 moments. This
is the DOS of every state of the basis, and a band calculation would need about
180 bands per k-point to draw it. Far above the gap the states are almost free
electrons, so the DOS follows $\Omega\sqrt{E - V_0}/(2\pi^2)$ (dashed, in Ry units
with the spin), with $V_0$ the average potential. It stops at $V_0$ plus the
cutoff, because the basis has no plane wave above it.

When does it pay? In a plane-wave basis the top of the spectrum is set by the
cutoff, so the interval is wide, and a broadening of 0.01 Ry needs about a
thousand moments. For a small cell the bands are cheaper. The cost of KPM does not
depend on the number of bands, and the number of random vectors for a given error
falls as one over the number of atoms, so KPM wins for large cells. We measured
silicon with one k-point, at a broadening of 0.01 Ry and a cutoff of 12 Ry, on one
core:

| cell | from the bands | KPM, 8 random vectors | error with 8 vectors | vectors for a 10% error | KPM at a 10% error |
|---|---|---|---|---|---|
| 16 atoms | 1.6 to 8.1 s | 2.4 s | 27% | 58 | 15.5 s |
| 64 atoms | 32 to 85 s | 14.6 s | 14% | 16 | 16.6 s |
| 128 atoms | 275 to 375 s | 43.6 s | 10% | 8 | 37 to 44 s |

The time of the bands moves with the number of empty bands and with the load of the
machine, so we give the range we measured. The error is the rms difference from the
DOS of the bands, over the valence band, relative to the mean DOS, averaged over
eight seeds of the random vectors. It falls as one over the square root of the
number of atoms, so a bigger cell needs fewer vectors. With 16 atoms the bands are
faster, with 64 and more atoms the KPM is faster, and the gain grows with the cell.

**Less noise from the atomic orbitals.** Near the Fermi level the states live
mostly on the atomic orbitals and on the part of them that leaks between the atoms.
With `control_variate=True`, the default when the pseudopotential files carry atomic
orbitals and the trace is random, the code filters the atomic orbitals with a Chebyshev
polynomial of $H$ that keeps their part below $E_F + 1$ Ry (`filter_cut`, of degree
`filter_degree = 16`), and solves $H$ in that small space. This gives approximate
eigenstates $|y_j\rangle$ with energies $\theta_j$. For each random vector it
subtracts what these states predict, and adds back its exact average:

$$
\mu_n \;\to\; \mu_n - N_{\rm pw}\sum_j |\langle y_j|r\rangle|^2\,T_n(\theta_j') + \sum_j T_n(\theta_j').
$$

The average of the subtracted term is exactly the term added back, so the DOS stays
unbiased. The noise falls where the $|y_j\rangle$ are close to eigenstates, which is
the valence band and the lowest conduction states. On the same cells, with one
random vector:

| cell | from the bands | KPM, 8 random vectors | KPM with the orbitals, 1 random vector |
|---|---|---|---|
| 16 atoms | 1.6 to 3.9 s | 2.5 s, error 26% | 0.7 s, error 0.4% |
| 64 atoms | 32 to 85 s | 14 s, error 13% | 10.5 s, error 0.2% |
| 128 atoms | 275 to 1449 s | 44 to 95 s, error about 10% | 123 s, error 0.2% |

These numbers were taken with a filter of degree 8. The default is now 16, which
gives better approximate eigenstates: with one random vector the error in the valence
band falls to 0.03% on 16 and on 64 atoms, and from the gap to 0.5 Ry above the
valence band it falls from 15% to 1.6% on 16 atoms and from 13% to 5% on 64 atoms, at
about the same time. The times of the 128-atom cell were taken while the machine was
heavily loaded, so they are a range. The error is the same rms difference from the
bands as above, averaged over four seeds. With one random vector the code cannot estimate its own
error, so `dos_error` is zero there. Ask for at least two vectors to get the error
bar.

So one random vector with the atomic orbitals is about 60 to 100 times more accurate
than eight without them, at about the same cost, and faster than the bands already at
16 atoms. The extra cost is seventeen applications of $H$ per atomic orbital and a small dense
diagonalization in their space, which grows like the bands do, so the gain is
largest when you want an error of about one per cent.

What changes with an ultrasoft or PAW dataset? Then the states solve
$H\psi = \varepsilon S\psi$, with the overlap $S = 1 + \sum |\beta_i\rangle q_{ij}\langle\beta_j|$,
so the Chebyshev expansion of $H$ alone would give another spectrum. The code expands
$S^{-1/2} H S^{-1/2}$ instead, which has exactly the eigenvalues $\varepsilon$, and
everything above works the same way, the atomic orbitals included. The overlap differs from
the identity only in the space of the projectors, so $S^{-1/2}$ is the identity plus a small
matrix in that space, built once per k-point. You call `calc.get_kpm_dos()` as before. On
the 64-atom cell with a PAW dataset, the bands and the DOS take 71 s, and KPM with the
orbitals and one random vector takes 48 s with an error of 0.25 per cent. Each application
of the Hamiltonian costs more than with a norm-conserving dataset, because $S^{-1/2}$ is
applied on both sides and PAW has many projectors. `calc.get_kpm_pdos()` works too. Its
projections are the ones of `projwfc.x`, $\langle\phi|S|\psi\rangle$. The eigenvectors of
$S^{-1/2} H S^{-1/2}$ are $S^{1/2}\psi$, so the code starts each expansion from
$S^{1/2}\phi$. Then each orthonormal orbital holds exactly one state per k-point.
The same works for a spinor. With spin-orbit coupling the overlap also couples the two
spin components, because the $j = l \pm 1/2$ orbitals of a shell mix them. So the code
takes $S^{-1/2}$ of the whole spinor, and the projections are again the ones of
`projwfc.x`, for each $\lvert l\,j\,m_j\rangle$ orbital.
Until 2026-11-27 the code started from $S^{3/2}\phi$. That gave the projection
$\langle\phi|S^2|\psi\rangle$, and the projected DOS and the charges were 6 to 10 per cent
too low with an ultrasoft or PAW dataset.

??? example "Code of this figure (docs/figures/dos_kpm/)"

    ```python title="compute.py"
    --8<-- "dos_kpm/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "dos_kpm/plot.py"
    ```

## Projected, local and unfolded density of states by KPM

We now keep the same expansion, but we choose the start vectors instead of taking
random ones. Then the trace has no statistical error, and only the broadening
remains. Three choices answer three physical questions.

**The projected DOS.** With an atomic orbital $|\phi_a\rangle$ as the start vector,

$$
D_a(E) = \sum_{\mathbf k} w_{\mathbf k}\,\langle\phi_a|\,\delta(E - H_{\mathbf k})\,|\phi_a\rangle
= \sum_{n\mathbf k} w_{\mathbf k}\,|\langle\phi_a|\psi_{n\mathbf k}\rangle|^2\,\delta(E - \varepsilon_{n\mathbf k}),
$$

which is the projected DOS of `get_pdos`, with the same Löwdin orbitals. Here it
has every state of the basis in it, the empty ones up to the cutoff too, and no
band is computed. One orbital is not invariant under the symmetry of the crystal,
so the code runs this on the whole k-mesh and not on the irreducible wedge.

**The local DOS.** With the plane-wave form of $\delta(\mathbf r - \mathbf r_0)$ as
the start vector, the trace is
$\sum_{n\mathbf k} w_{\mathbf k}\,|\psi_{n\mathbf k}(\mathbf r_0)|^2\,\delta(E - \varepsilon_{n\mathbf k})$,
the local DOS at $\mathbf r_0$. This is what STM measures at a tip position. Its
integral up to the Fermi level is the charge density at $\mathbf r_0$.

```python
from defuqumat import Calculator

calc = Calculator.from_keywords(
    lattice="fcc", a=5.398, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=163.3, kmesh=(4, 4, 4))
gap = calc.get_scf().homo + 0.02
pdos = calc.get_kpm_pdos(broadening=0.005)
charges = pdos.charges_at(gap)[0]
print(f"first atom: s {charges[0]:.4f}, p {charges[1:4].sum():.4f} electrons")
ldos = calc.get_kpm_ldos([(0.125, 0.125, 0.125)], broadening=0.005)
print(f"density at the bond centre: {ldos.density_at(gap)[0, 0]:.5f} electrons/bohr^3")
```

```
first atom: s 1.1001, p 2.8672 electrons
density at the bond centre: 0.08891 electrons/bohr^3
```

`pdos.charges_at(E)` gives the charge of each orbital below $E$, which at the
Fermi level is its Löwdin charge, and `pdos.select(atom=..., l=...)` sums the
channels as in `get_pdos`. `ldos.density_at(E)` gives the charge density below
$E$ at each point. The points are in crystal coordinates. We compared both with
the bands on a $2\times2\times2$ mesh, where the gap is only 0.033 Ry. At a
broadening of 0.005 Ry the charges agree with the Löwdin charges of `get_pdos`, and
the density with the SCF density, within $4\times10^{-4}$. The difference is the tail
of the Jackson peak across the gap, and at 0.0025 Ry it falls to $4\times10^{-5}$.

**The unfolded spectral function.** A defect needs a supercell, and a supercell
has a small Brillouin zone, so its bands are the bands of the crystal folded
many times. To compare with ARPES we want them back in the large zone of the
crystal. Let us first see this on a chain.

![Sketch: the spectral function of a chain seen as a supercell of six sites, perfect and with one defect in each supercell, in the Brillouin zone of the one-site chain.](img/dos_sketch_unfold.png#only-light)
![Sketch: the spectral function of a chain seen as a supercell of six sites, perfect and with one defect in each supercell, in the Brillouin zone of the one-site chain.](img/dos_sketch_unfold-dark.png#only-dark)

The dotted lines are the bands of a supercell of six sites. These are six copies
of the cosine band, displaced by the reciprocal lattice vectors of the
supercell, and the two vertical lines are the small zone of the supercell. The
bright line is the weight of each state on the plane wave of wavevector $k$ of
the one-site chain. In the left panel the chain is perfect. The weight is one on
the original cosine and zero on its five copies, so the unfolding gives back the
band of the one-site chain. In the right panel one site of each supercell has a
lower onsite energy, $-1.5\,t$. The weight still follows the cosine, but the band
is cut where two copies cross, because the defect mixes them. The flat feature at
$-2.5\,t$ is the state bound to the defect. A flat feature has all the
wavevectors, which is what a state localized in space looks like.

??? example "Code of this figure (docs/figures/dos_sketch_unfold/)"

    ```python title="plot.py"
    --8<-- "dos_sketch_unfold/plot.py"
    ```

In a plane-wave supercell, the plane waves
$|\mathbf k + \mathbf G_p\rangle$, with $\mathbf G_p$ a reciprocal vector of the
primitive cell, carry the crystal momentum $\mathbf k$ of the primitive cell. The
trace over them,

$$
A(\mathbf k, E) = \sum_{\mathbf G_p}\langle\mathbf k + \mathbf G_p|\,\delta(E - H_{\mathbf k})\,|\mathbf k + \mathbf G_p\rangle,
$$

is the spectral function of the supercell unfolded to the primitive cell, which
is what ARPES measures on a crystal with defects. We compute it with
`calc.get_kpm_unfolded(primitive_lattice, kpoints)`, where `primitive_lattice` is
the $3\times3$ matrix of primitive lattice vectors in bohr (rows) and `kpoints` are
in crystal coordinates of the primitive cell. `trace="exact"` takes every such
plane wave as a start vector, and `trace="stochastic"` takes `n_random` random
vectors on them, which is cheaper for a long path.

![The spectral function of a perfect Si8 cell and of one with a vacancy, unfolded to the fcc path.](img/dos_kpm_unfold.png#only-light)
![The spectral function of a perfect Si8 cell and of one with a vacancy, unfolded to the fcc path.](img/dos_kpm_unfold-dark.png#only-dark)

On the left is a perfect cubic cell of 8 silicon atoms, unfolded along L-Γ-X of
the fcc cell with 8 random vectors, and the dashed lines are the bands of the
two-atom cell. The weight sits on them, because in a perfect crystal these plane
waves do not mix with the others. Below the Fermi level it integrates to 4.000,
3.995 and 4.006 at L, Γ and X (exact trace), the four valence bands per spin. On
the right one atom is removed. The lowest band survives, the upper valence bands
lose much of their weight (the integral at Γ falls to 1.79), and flat features
appear near $-2$ and $+1$ eV, which are the localized states of the vacancy. Two
different cells have no common zero of energy, so each panel is shifted to put
the bottom of its valence band at Γ on the dashed line, by $-0.86$ eV for the
vacancy.

**The spin-resolved DOS and the Fermi level.** For a noncollinear run,
`get_kpm_dos(spin_resolved=True)` also gives
$\sum_{\mathbf k} w_{\mathbf k}\,{\rm Tr}[\sigma_i\,\delta(E - H_{\mathbf k})]$ as
`kpm.spin_dos`, the DOS of the spin along x, y and z, from the same random vectors.
This is what spin-polarized STM and spin-resolved photoemission measure.
With an ultrasoft or PAW dataset the spin of a state includes the augmentation
charge, so the trace is ${\rm Tr}[\sigma_i\,\delta(E - S^{-1}H)]$, which is
$\sum_n \langle\psi_n|\sigma_i S|\psi_n\rangle\,\delta(E - \varepsilon_n)$. This works
without spin-orbit coupling. With spin-orbit coupling $S$ does not commute with
$\sigma_i$, and `spin_resolved=True` gives an error.
`kpm.fermi_level()` gives the energy where the count reaches the number of
electrons, with no band, so it is the Fermi level of a cell too large to
diagonalize.

??? example "Code of this figure (docs/figures/dos_kpm_unfold/)"

    ```python title="compute.py"
    --8<-- "dos_kpm_unfold/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "dos_kpm_unfold/plot.py"
    ```

## What a density of states leaves out

The levels that we count are Kohn-Sham levels, so the gap of a density of states
is too small in the same way as the gap of the bands
([What DFT describes, and what it does not](what-dft-describes.md)). The width of
our peaks is a numerical choice, the smearing or the broadening of the kernel. A
measured peak has a physical width, from the lifetime of the state and from the
temperature, and neither is here. An experiment also does not weigh all the
states equally. Photoemission sees each orbital with its own cross section, and
a tunnelling tip sees the states that reach into the vacuum, which we compute in
[STM images and tunnelling](stm.md). Also the projections depend on the atomic
orbitals that we project on, so a Löwdin charge is a way to read a calculation
and not a measured quantity.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **Tetrahedra need a mesh.** The tetrahedron schemes need an automatic
      k-mesh, with the k-points that the symmetry of the run keeps of it. An
      explicit list of k-points gives an error.
    - **A spin-orbit run has no $m$-resolved charges.** `charges.charges_lm`
      is `None`, and the charges per atom and per $l$ are still there. A
      noncollinear run without spin-orbit coupling has them, for each spin.
    - **KPM and the kind of dataset.** The total and the projected KPM density
      of states work with ultrasoft and PAW datasets, also for a spinor with
      spin-orbit coupling. The local DOS, the unfolding and the conductivity by
      KPM need norm-conserving pseudopotentials.
    - **KPM and the k-points.** The KPM traces give an error for
      `K_POINTS gamma`. The projected, local and
      spin-resolved traces run on the whole grid of k-points, so a list of
      k-points must be a whole grid.
    - **KPM and a spin spiral.** The total, projected and local KPM density of
      states and the KPM conductivity work for a norm-conserving spiral. The
      projected curves are along the moment of each atom by default. The
      spin-resolved trace and the unfolding give an error.
    - **One random vector has no error bar.** With `n_random=1` the code cannot
      estimate its own error, and `dos_error` is zero.

??? note "All the limits of the density of states, as tables"

    Each row is one case, what the code does with it, and why or what to do.

    **Tetrahedra**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Tetrahedra without `grid`, after an SCF on an explicit list of k-points | Error | The tetrahedron schemes need an automatic k-mesh, and a list of points carries no tetrahedra. |
    | Tetrahedra on a set of k-points that you build yourself and pass as `kpoints=`, or give to `with_kpoints`, when it is another set than the one `grid=` builds | Error | They need the k-points that the symmetry of the run keeps of that mesh. This is the check that `pw.x` makes too. |
    | Tetrahedra on the whole mesh, on a run with symmetry | Error | For the whole mesh you set `nosym = .true.`. |

    **The projected density of states**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `K_POINTS gamma` | Works | |
    | A noncollinear run | Symmetrized | The spin is rotated together with the orbitals. |
    | A spin-orbit run (`lspinorb`) that is not magnetic | Symmetrized | This holds also for a crystal with no symmetry but the identity, where time reversal halves the k-mesh. Then each $m_j$ column is averaged with its $-m_j$ partner, as `projwfc.x` does. |
    | A magnetic spin-orbit run | Symmetrized, with no average over the $-m_j$ partner | Here some operations are symmetries only together with time reversal, and for them each $m_j$ column takes the row of $-m_j$, as `projwfc.x` does. |
    | The $m$-resolved charges of a spin-orbit run | `charges.charges_lm` is `None` | An $\lvert l\,j\,m_j\rangle$ column has no $m$. The charges per atom and per $l$, `charges.charges`, are still there. A noncollinear run without spin-orbit coupling has `charges_lm`, for each spin. |
    | A spin spiral | Works, along the local moment by default | The [limits of the spiral page](spirals.md) give the rows. |
    | `spin_axis="local"` or a fixed axis on a noncollinear run that is not a spiral | Works with `nosym` | With symmetry it gives an error, because the average of the transverse spin over the operations that need time reversal is not checked. `spin_axis="z"`, the default, works with symmetry. |
    | A fixed axis in `get_band_projections()` on a noncollinear run with symmetry that is not a spiral | Works | A path has no average over symmetry, so each state is read as it is. `spin_axis="local"` still gives an error, because it takes the axes from the symmetrized ground state. |
    | The total file of `write_pdos` for a noncollinear run without spin-orbit coupling | The columns of `projwfc.x` | One total DOS and two projected channels, `dos(E) pdosup(E) pdosdw(E)`. |
    | `spin_axis` other than `"z"` on a spin-orbit run | Error | An $\lvert l\,j\,m_j\rangle$ column has no spin axis. |
    | The files of `write_pdos` for a spin-orbit run | The names of `projwfc.x` | One file per $j$ shell, for example `..._wfc#2(p_j1.5)`. |
    | The weights along a band path, `get_band_projections()` | Works | No average over symmetry, because the star of a point is not on the path. |
    | A fully relativistic norm-conserving dataset with `lspinorb = .false.` | Works, as in `projwfc.x` | Both codes first average the two $j$ orbitals of each $l$ into one, so the columns are one shell per $l$, with an up and a down copy in a spinor run. In this case the `filproj` file of `projwfc.x` can show a wrong name for an orbital, for example `3P` for the $3d$ shell, because `pw.x` does not move the names when it averages. The columns themselves are the same in both codes. |
    | A comparison of a magnetic spin-orbit run with `projwfc.x` | Set `noncollinear_gga = 'kubler'` | This is the GGA of `pw.x`. With our default `'grad_m'` the ground state itself is a little different. |

    **The density of states by KPM**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The total and the projected KPM density of states with ultrasoft and PAW datasets, for `nspin = 1` and `2` | Works | Through $S^{-1/2} H S^{-1/2}$. |
    | The same with a spinor, with and without spin-orbit coupling | Works | With spin-orbit coupling the overlap $S$ couples the two spin components. The code takes $S^{-1/2}$ of the whole spinor. |
    | `spin_resolved=True` with an ultrasoft or PAW dataset and spin-orbit coupling | Error | Here the overlap does not commute with the spin, and the code does not build the spin operator in this metric. Without spin-orbit coupling it works. |
    | The local DOS, the unfolding and the conductivity by KPM with an ultrasoft or PAW dataset | Error | They need norm-conserving pseudopotentials, because their start vectors or their operator need the overlap $S$ in another way. |
    | A KPM trace with `K_POINTS gamma` (the half sphere of plane waves) | Error | |
    | The total and the projected KPM density of states of a norm-conserving spin spiral | Works | The Chebyshev recursion runs on the two spheres of a spiral, $\mathbf k + \mathbf q/2$ for the up component and $\mathbf k - \mathbf q/2$ for the down one. The projected curves are along the moment of each atom by default, with the axes that `get_pdos()` takes from the SCF. `spin_axis="z"` gives the up and down columns. If you call `run_kpm_pdos` directly, you pass `result=` or `axes=`. The total DOS also runs with symmetry. |
    | The local DOS and the conductivity by KPM of a norm-conserving spin spiral | Works with `nosym` | The point vector and the velocity are taken on the sphere of each spinor component. With symmetry these two and the projected DOS give an error, because a spiral is not moved to the whole grid. |
    | `spin_resolved=True` or the unfolding on a spin spiral | Error | The spin of a spiral is defined in the frame that turns with $\mathbf q$, and the two spheres are not aligned for it yet. The unfolding has no convention for the momentum of each component. |
    | A KPM trace of an ultrasoft or PAW spin spiral, or of a spiral with a meta-GGA | Error | The overlap $S$ of a spiral sits on two spheres, and $S^{-1/2}$ is not built there. The meta-GGA was not checked. |
    | `spin_axis="local"` or a fixed axis in `get_kpm_pdos()` on a noncollinear run that is not a spiral | Error | We have not checked it. `spin_axis="z"`, the default there, works. |
    | A KPM trace of a run with `lelfield` | Works for the DOS, PDOS, LDOS and the spin DOS | The field's term $H_E$ is built from the SCF's own states and added to the Hamiltonian. Below the gap the curves are of the polarized crystal. Above the gap they are the bands of $H$ in the space orthogonal to the polarized occupied states, as the SCF gives its empty bands under a field. The field does not act on the empty states themselves. This holds also for a norm-conserving spin spiral. The trace runs on the k-points of the SCF only, so `kpoints=` gives an error. A call below the `Calculator` passes `result=`. The conductivity and the unfolding give an error. |
    | A reduced set of k-points passed as `kpoints=` to a KPM trace of a spin spiral | Error | Its weights are right only for the symmetry group of the spiral. A set reduced by time reversal alone gave a wrong DOS. Pass the whole grid, or no `kpoints`. |
    | The total DOS on a wedge of k-points | Works | The DOS is a scalar trace. |
    | `spin_resolved=True` on a cell with symmetry | Runs on the whole grid of k-points | The spin DOS is not a scalar: it turns with the crystal as an axial vector. So it costs more on a cell with symmetry. The projected and local DOS and the conductivity by KPM do the same. |
    | A list of k-points (`K_POINTS crystal` or `tpiba`, or `kpoints=`) for these four traces, when it is not a whole grid | Error | A list does not say which grid it came from, so the list must be a whole grid. This means equal weights on every point of an $n_1 \times n_2 \times n_3$ mesh, shifted or not. Any other list gives an error, because it may be a symmetry-reduced wedge. This also gives an error for a list that is not a wedge, for example a few chosen points. |
    | An interval that does not hold the whole spectrum | Error | A moment grows above one and the code gives an error that says so, instead of a wrong DOS. The same holds for the projected, local and unfolded DOS by KPM. |
    | The local DOS | The smooth pseudo-wavefunction at the point, with no augmentation | This is exact for a norm-conserving pseudopotential outside the core radius. |
    | The unfolding on a cell that is not an integer supercell of the primitive lattice you give | Error | |
    | `spin_resolved=True` in a run that is not noncollinear | Error | It needs a noncollinear run. |
    | `control_variate=True` with `trace="exact"` | Error | It needs random vectors. |
    | `control_variate=True` when no pseudopotential file has atomic orbitals (no `PP_CHI`) | Error | It needs atomic orbitals in the pseudopotential files. |
    | The default, `control_variate="auto"`, without atomic orbitals | Warns and uses the plain trace | It uses the atomic orbitals only when the files have them. |
    | `control_variate` and `spin_dos` | `spin_dos` does not change | It keeps the noise of the plain trace. |
    | `dos_error` with one random vector | Zero | The code cannot estimate its own error there. Ask for at least two vectors to get the error bar. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The projected density of states with `K_POINTS gamma` | An explicit $k = 0$ | 4e-12. |
    | The projected density of states of a spin spiral, along $z$ and along the local moment | Its four-cell supercell, and with symmetry the whole k-mesh | $2\times10^{-10}$ and $4\times10^{-9}$ of the largest curve. The [spiral page](spirals.md) gives the cells. |
    | The local axis along $z$, `spin_axis=(0, 0, 1)` | The up and down split of `spin_axis="z"` | Round-off, on random states. |
    | The KPM traces of a spin spiral, on a conical hydrogen chain and on a chain of two silicon atoms | The dense matrix of the spiral, diagonalised | The exact DOS moments agree to $1\times10^{-13}$ of 212 states. Before the code was written, we measured the four-cell supercell to $2\times10^{-11}$ of 848 states. The projected curves along given axes agree with the projections of `get_pdos()` on the same states to $3\times10^{-15}$. We have not yet compared `get_kpm_pdos()` with `get_pdos()` after an SCF. The local DOS agrees at a point to $4\times10^{-16}$, the conductivity moments to $2\times10^{-12}$ of $10^3$. The [spiral page](spirals.md) gives the cells. |
    | The symmetrized wedge of a magnetic spin-orbit run, on fcc nickel with the moment along $z$, along $(1,1,1)$ and along $(1,2,0)$, and on hcp cobalt with the moment along $c$, where some of these operations exchange the two atoms | The whole k-mesh | The charge of each $m_j$ column agrees to 2e-6 electrons. |
    | The same runs, with norm-conserving, ultrasoft and PAW datasets and `noncollinear_gga = 'kubler'` | `projwfc.x` on the same wedge at every k-point | The occupied charge of each column at each k-point agrees to between 1.3e-6 and 1.3e-5 electrons. With our default `'grad_m'` the same numbers are 7.6e-5 to 1.9e-3. |
    | Nickel with a fully relativistic norm-conserving dataset and `lspinorb = .false.`, at `nspin = 2` and with spinors | `projwfc.x` | The Löwdin charges agree to the printed 1e-4. |
    | The moments of the total KPM density of states of silicon with an ultrasoft and with a PAW dataset | The dense generalized eigenproblem | 1e-9. |
    | The moments of the projected KPM density of states of the same silicon, for the three projector sets | The weights of `atomic_projections` on every state of the dense generalized eigenproblem | 2e-14. Until 2026-11-27 they were 9 to 13 per cent off. |
    | The charge of each orbital of the same silicon below the gap, with `get_kpm_pdos` | The Löwdin charges of the SCF states | The largest miss per orbital is $9.5\times10^{-3}$ at a broadening of 0.01 Ry, $6\times10^{-4}$ at 0.005 Ry and $5\times10^{-5}$ at 0.0025 Ry. Until 2026-11-27 it was 0.1, and the total was 7.38 instead of 7.93. |
    | The charges of `get_kpm_pdos` and the density of `get_kpm_ldos` on a $2\times2\times2$ mesh, where the gap is only 0.033 Ry | The Löwdin charges of `get_pdos` and the SCF density | Within $4\times10^{-4}$ at a broadening of 0.005 Ry, and $4\times10^{-5}$ at 0.0025 Ry. The difference is the tail of the Jackson peak across the gap. |
    | The moments of the total and the projected KPM density of states of platinum with spin-orbit coupling, with an ultrasoft and with a PAW dataset, and of magnetic silicon as a spinor | The dense generalized eigenproblem, and the projections of `get_pdos` on its states | $7\times10^{-15}$ for the total and $3\times10^{-14}$ for the projected DOS. Without the part of the overlap that couples the two spin components, the moments are wrong by 0.6 to 1.8 per cent. |
    | The projected KPM density of states of platinum with spin-orbit coupling at 30 Ry, with 1000 moments | The projections of the SCF states, through the same kernel, below the empty bands | $3\times10^{-4}$ of the peak, and $1\times10^{-5}$ when the SCF is converged from `conv_thr = 1e-8` to `1e-10`. So the difference is the convergence of the SCF states. |
    | The spin DOS of magnetic silicon as a spinor with an ultrasoft dataset | $\langle\psi_n\lvert\sigma_i S\rvert\psi_n\rangle$ of the dense generalized eigenproblem | $3\times10^{-14}$. Without $S$ the spin is wrong by 20 to 40 per cent of the largest moment. |
    | The unfolded weight of the perfect Si8 cell below the Fermi level, with the exact trace | The four valence bands per spin | 4.000, 3.995 and 4.006 at L, Γ and X. |
    | The spin DOS of zincblende SeI with spin-orbit coupling, with the wedge written as a list | Zero, by symmetry | The wedge gave 0.035 states/Ry, which is why a list must be a whole grid. |
    | KPM with the atomic orbitals and one random vector on the 64-atom cell with a PAW dataset | The bands | 48 s with an error of 0.25 per cent, where the bands and the DOS take 71 s. |

## Things to try

- **Put states into the gap.** Call `calc.get_dos(grid=(12, 12, 12), nbnd=8,
  scheme="gaussian", degauss=0.02)` on the silicon of this page and ask for
  `dos.at(E)` in the middle of the gap. Then make `degauss` smaller. At which
  width do you start to see the single k-points of the mesh, as in the first
  sketch?
- **Buy accuracy with random vectors.** In the snippet of `get_kpm_dos`, change
  `n_random=16` to `n_random=64`. The error of the count should fall by a factor
  of two. Does it? Then remove `control_variate=False` and compare the error
  again.

The notebooks for this page are
[06, the density of states](https://github.com/joselado/defuqumat/blob/master/notebooks/06_density_of_states.ipynb),
[16, the projected density of states](https://github.com/joselado/defuqumat/blob/master/notebooks/16_projected_density_of_states.ipynb),
[60, the density of states without bands](https://github.com/joselado/defuqumat/blob/master/notebooks/60_kpm_density_of_states.ipynb)
and
[61, unfolding a supercell with a vacancy](https://github.com/joselado/defuqumat/blob/master/notebooks/61_kpm_unfolding.ipynb).
