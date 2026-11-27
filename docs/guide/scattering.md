# Diffraction and nesting

What does a beam of X-rays or neutrons see in a crystal, and at which wavevector
is a metal closest to an instability? In this page we first see why a crystal
reflects a wave only in some directions, and what the strength of each
reflection says about the bond charge of silicon and about the moments of an
antiferromagnet, as X-ray and neutron diffraction measure them. Then we compute
the structure factors, the Fourier coefficients of the density on the reciprocal
lattice vectors. At the end we compute the nesting function of the Fermi
surface, which tells us at which wavevector a charge-density wave or a spin
spiral can form.

| | In short |
|---|---|
| **What we compute** | The structure factors $F(\mathbf H)$ of the charge and $F_j(\mathbf H)$ of the magnetization on the reciprocal lattice vectors $\mathbf H$, and the nesting function $N(\mathbf q)$ of the Fermi surface |
| **What measures it** | X-ray diffraction gives $\lvert F(\mathbf H)\rvert$. Neutron diffraction sees the nuclei on every allowed reflection, and the part of $F_j(\mathbf H)$ normal to $\mathbf H$. Inelastic X-ray and neutron scattering see the phonon that softens at a nesting vector, and diffraction sees the superlattice reflections of the wave that forms there. |
| **Where it appears** | The forbidden (222) reflection of silicon, the magnetic reflections of MnO, the spin density wave of chromium, the chain compounds TTF-TCNQ and K$_{0.3}$MoO$_3$ |
| **The calls** | `calc.get_structure_factors(hmax=...)`, `calc.get_nesting(grid=...)` |

## Why a crystal reflects only at some angles

Let us take the simplest case, a wave that meets a stack of equal planes of
atoms, a distance $d$ apart. Each plane reflects a small part of the wave, as a
weak mirror does. The wave that the second plane reflects travels a longer path
than the wave of the first plane. The extra path is $2d\sin\theta$, with
$\theta$ the angle between the beam and the planes. The waves of all the planes
add in phase only when this extra path is a whole number of wavelengths:

$$
2d\sin\theta = n\lambda ,
$$

meaning that at any other angle the many planes cancel each other. This is the
Bragg condition. In terms of wavevectors it says that the wave changes its
wavevector by a reciprocal lattice vector, $\mathbf k' - \mathbf k = \mathbf H$,
with $\mathbf H$ normal to the planes and $|\mathbf H| = 2\pi n/d$. So the
directions of the reflections give the lattice, and they say nothing about what
is inside the cell.

![Sketch: the Bragg condition for a stack of planes, and the amplitude of a reflection as a sum of two arrows for the two atoms of diamond.](img/scattering_sketch_bragg.png#only-light)
![Sketch: the Bragg condition for a stack of planes, and the amplitude of a reflection as a sum of two arrows for the two atoms of diamond.](img/scattering_sketch_bragg-dark.png#only-dark)

What is inside the cell is in the strength of each reflection. The wave scatters
on the electrons, so the amplitude of the reflection $\mathbf H$ is the sum of
the density over the cell, with the phase $e^{i\mathbf H\cdot\mathbf r}$ at each
point. Let us take a cell with two equal atoms, at $0$ and at
$\boldsymbol\tau$, each with the amplitude $f$. The sum is then
$F = f\,(1 + e^{i\mathbf H\cdot\boldsymbol\tau})$, which is two arrows in the
complex plane, as in the right panel of the sketch. The two atoms of diamond
have $\boldsymbol\tau = (a/4)(1,1,1)$. For the reflection $(1,\bar1,\bar1)$ the
second arrow is turned by $-\pi/2$, so $|F| = \sqrt2 f$. For $(2,0,\bar2)$ the
two arrows are parallel and $|F| = 2f$. For $(2,\bar2,\bar2)$ they are opposite,
and $F = 0$. This sum is what is called the structure factor, and a reflection
whose arrows cancel is a forbidden reflection.

An experiment measures the intensity $|F(\mathbf H)|^2$, so it gives the length
of the sum and not its phase. The forbidden reflections are the most interesting
ones. Two equal round atoms cancel there exactly, so what is left is the part of
the density that is not a round atom. We will see this for silicon in the
section about the structure factors.

??? example "Code of this figure (docs/figures/scattering_sketch_bragg/)"

    ```python title="plot.py"
    --8<-- "scattering_sketch_bragg/plot.py"
    ```

## Where diffraction and nesting appear

- **The bond charge of silicon.** The (222) reflection of silicon is forbidden
  for round atoms, and X-rays still see it. Its measured structure factor at
  room temperature is about 1.46 electrons for the cubic cell of eight atoms,
  which is about 0.36 electrons for the cell of two atoms that we compute below.
  It comes from the charge of the covalent bonds.
- **Antiferromagnets.** In MnO, below about 120 K, neutron diffraction shows
  reflections that X-rays do not see, at half-integer indices of the chemical
  cell. The moments of neighbouring (111) planes of manganese are opposite, so
  the magnetic cell is twice as long as the chemical one.
- **Chromium.** The Fermi surface of chromium has an electron pocket and a hole
  pocket of almost the same shape. A shift by a wavevector close to $2\pi/a$,
  about 0.95 of it, puts one on the other. Below about 311 K chromium has a spin
  density wave with this wavevector, and neutron diffraction sees its magnetic
  satellites.
- **Chain compounds.** In TTF-TCNQ and in the blue bronze K$_{0.3}$MoO$_3$ the
  electrons move along chains, so the Fermi surface is a pair of almost flat
  sheets. Both have a Peierls transition, at about 54 K and at about 180 K.
  X-ray diffraction sees the superlattice reflections of the charge-density
  wave at $2k_F$, and above the transition inelastic neutron scattering sees
  the phonon at $2k_F$ soften.
- **NbSe$_2$, where the geometry does not decide.** 2H-NbSe$_2$ has a
  charge-density wave below about 33 K, with a period close to three lattice
  constants. Calculations of its Fermi surface find no sharp nesting at this
  wavevector, and inelastic X-ray scattering finds that the phonon softens over
  a wide range of wavevectors. There the dependence of the electron-phonon
  coupling on the wavevector selects the wave. So a nesting function is the
  first thing to compute, and it is not the whole answer.

So diffraction gives two things. The positions of the reflections give the
lattice, also the larger lattice of a magnetic order or of a density wave. The
strengths of the reflections give the density and the magnetization inside the
cell, and these strengths are what we compute first.

## Structure factors

A diffraction experiment does not measure the density itself. It measures one
Fourier coefficient of it per reflection, and this coefficient is the structure
factor:

$$
F(\mathbf H) = \int_\Omega \rho(\mathbf r)\, e^{i\mathbf H\cdot\mathbf r}\, d^3r,
\qquad
F_j(\mathbf H) = \int_\Omega m_j(\mathbf r)\, e^{i\mathbf H\cdot\mathbf r}\, d^3r ,
$$

for every reciprocal lattice vector $\mathbf H$ with $|\mathbf H|$ below a
cutoff `hmax`. This is the sum of arrows of the first section, now for a smooth
density and not for two points. X-rays scatter on the charge, so they see $F$.
Neutrons scatter on the nuclei and on the magnetization, and of the
magnetization they see only the part of $F_j$ normal to $\mathbf H$. $F(0)$ is the
number of electrons in the cell and $F_j(0)$ is the magnetic moment of the cell,
in Bohr magnetons.

A pseudopotential calculation has only the valence electrons, and the core
electrons give most of the X-ray scattering of an allowed reflection. So these are
valence structure factors, and an allowed reflection is not the measured one.
There is one class of reflections where the core does not matter. In a
**forbidden reflection** the spherical part of every atom cancels by symmetry, so
what is left is the bonding charge between the atoms, and this is what a
pseudopotential describes well. Here we take silicon. We give the second atom in
cartesian coordinates, at $(a/4)(1,1,1)$, so that the indices of the reflections
are those of the sketch. We compute the structure factors with
`calc.get_structure_factors()`:

```python
from defuqumat import Calculator
from defuqumat.units import BOHR_TO_ANGSTROM, RY_TO_EV

bohr = BOHR_TO_ANGSTROM                        # angstrom
a = 10.20 * bohr                               # the cubic lattice constant
silicon = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Si", (0, 0, 0)), ("Si", (a / 4, a / 4, a / 4))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=30 * RY_TO_EV, kmesh=(8, 8, 8),
    qe={"electrons": {"conv_thr": 1e-10}})
factors = silicon.get_structure_factors(hmax=5.0)

print(factors.table(limit=10))
```

```
     h     k     l  mult         |H|          Re F          Im F           |F|
------------------------------------------------------------------------------
     0     0     0     1    0.000000      8.000000      0.000000      8.000000
     1    -1    -1     4    1.066941      1.237104     -1.237104      1.749529
     1     1    -1     4    1.066941      1.237104      1.237104      1.749529
     0     0    -2     6    1.231997     -0.000000      0.000000      0.000000
     2     0    -2    12    1.742307     -0.080712     -0.000000      0.080712
     1    -1    -3    12    2.043036     -0.250196     -0.250196      0.353830
     1     1    -3    12    2.043036     -0.250196      0.250196      0.353830
     2    -2    -2     4    2.133882      0.000000     -0.347404      0.347404
     2     2    -2     4    2.133882     -0.000000      0.347404      0.347404
     0     0    -4     6    2.463994     -0.391422     -0.000000      0.391422
```

Each line is one reflection, with its index $(hkl)$ on the conventional cubic
axes, the number of equivalent reflections in its star, $|\mathbf H|$ in 1/bohr
and the complex $F$ in electrons. The first line is $F(000) = 8$, the eight
valence electrons of the two silicon atoms. The (111), the (311) and the (222)
take two rows each, with the same $|F|$ and opposite imaginary parts, because the code
collapses only the members of a star that have the same phase, and in diamond the
two halves of these stars differ by a fractional translation. The row
$(1,\bar1,\bar1)$ has equal and opposite real and imaginary parts, which is the
sum $1 - i$ of the two arrows of the sketch. The row $(2,0,\bar2)$ is the two
parallel arrows, $F = 2f$, with a negative real part, because the valence form
factor $f$ is negative at the (220), and the row $(0,0,\bar4)$ needs the same. Let us now look at four reflections
by their index:

```python
for hkl in [(1, -1, -1), (0, 0, -2), (2, -2, -2), (2, 0, -4)]:
    print(f"{hkl}   |F| = {abs(factors.of(hkl)):.6f}")
```

```
(1, -1, -1)   |F| = 1.749529
(0, 0, -2)   |F| = 0.000000
(2, -2, -2)   |F| = 0.347404
(2, 0, -4)   |F| = 0.000000
```

The (111) reflection is allowed and large, 1.749529 electrons, but most of its
measured value comes from the core, so this number is not the measured one. The
(200) and the (420) are zero for a different reason. The space group of diamond
has a glide plane, and this makes every $(hk0)$ reflection with $h+k$ not a
multiple of 4 exactly zero, whatever the density is inside the cell. The (222) is
the interesting one. The space group allows it, and it is zero only if each atom
has a spherical charge, because then the two atoms of the cell give equal and
opposite amplitudes. So its value, 0.347404 electrons against the 8 of the cell,
is a direct measure of the bond charge between the atoms, the part of the density
that is not spherical around any atom. This is why the (222) reflection of silicon
is measured with X-rays, and it is the reflection where a valence calculation can
be compared with experiment.

![Sketch: one silicon atom with its four bonds and a charge in the middle of each bond, and the sum of the four arrows for the (222) and for the (200) reflection.](img/scattering_sketch_bond.png#only-light)
![Sketch: one silicon atom with its four bonds and a charge in the middle of each bond, and the sum of the four arrows for the (222) and for the (200) reflection.](img/scattering_sketch_bond-dark.png#only-dark)

The sketch shows why the bonds give the (222) and not the (200). In the left
panel one atom has its four neighbours, and we put a small charge $b$ in the
middle of each bond, at $(a/8)(1,1,1)$ and at the three other points of the
sketch. The cell has four bonds, so these are all of them. In the right panel
we add the four arrows $e^{i\mathbf H\cdot\mathbf r}$. For $(2,\bar2,\bar2)$
the four have the same phase, $-\pi/2$, so they add to $-4ib$. This is the row
of the table, where the real part is zero and the imaginary part is negative.
For $(0,0,\bar2)$, a member of the (200) star, two arrows point up and two
point down, so the bond charges cancel, as the glide plane says they must.

??? example "Code of this figure (docs/figures/scattering_sketch_bond/)"

    ```python title="plot.py"
    --8<-- "scattering_sketch_bond/plot.py"
    ```

??? note "The keywords of `get_structure_factors`, and what comes back"

    - **`hmax`**: the cutoff on $|\mathbf H|$, in 1/bohr. If you do not give it, the
      code takes 6. It cannot be larger than $\sqrt{\texttt{ecutrho}}$.
    - **`window`**: an energy window `(lo, hi)` in Ry, in the same absolute energies
      as the eigenvalues. The code then builds the density only from the states in the
      window, so the structure factor becomes a probe of one group of bonding states.
    - **`transform`**: `"conventional"` (the default) labels the reflections on the
      conventional cubic axes of a cubic crystal, and `None` keeps the indices on the
      primitive reciprocal vectors. You can also give a 3x3 matrix.
    - **`reduce`**: if `True` (the default), the code keeps one reflection of each
      star, with its multiplicity. `False` keeps every member.
    - **`core`**: `True` adds the partial core charge of a dataset with a nonlinear
      core correction. This charge is smoothed inside the core, so it moves the small
      $|\mathbf H|$ reflections towards the all-electron value but does not reach it.

    The result has `charge`, the complex $F$ in electrons, and `magnetization`, the
    complex $F_j$ in Bohr magnetons with one column per component (or `None` for a
    non-magnetic run). `vectors.indices` are the $(hkl)$ of the table,
    `vectors.miller` the same on the primitive reciprocal vectors, `vectors.length`
    is $|\mathbf H|$ and `vectors.multiplicity` the size of each star. `of(hkl)` gives
    one reflection by the index the table prints, and `table()` prints the table.

## What neutrons see that X-rays do not

What do neutrons see that X-rays do not? In an antiferromagnet the two sublattices
are the same atom with opposite moments, so the charge repeats with half the
period of the magnetization. The reflections then split into two sets, one for
the charge and one for the magnetization.

![Sketch: the charge and the magnetization of a chain with two opposite moments per cell, and the two arrows of each reflection for X-rays and for the magnetic part of the neutron signal.](img/scattering_sketch_neutron.png#only-light)
![Sketch: the charge and the magnetization of a chain with two opposite moments per cell, and the two arrows of each reflection for X-rays and for the magnetic part of the neutron signal.](img/scattering_sketch_neutron-dark.png#only-dark)

In the left panel the cell of length $c$ has two atoms, and the second moment is
opposite to the first. The charge has the period $c/2$ and the magnetization
has the period $c$. In the right panel each reflection $l$ along the chain is
again a sum of two arrows, for the charge and for the magnetic part of the
neutron signal. The atom at $c/2$ has the phase $e^{i\pi l}$, which
is $-1$ for odd $l$ and $+1$ for even $l$. For the charge the two atoms are
equal, so they cancel at odd $l$ and add at even $l$. For the magnetization the
second atom has the opposite sign, so it is the other way round.

??? example "Code of this figure (docs/figures/scattering_sketch_neutron/)"

    ```python title="plot.py"
    --8<-- "scattering_sketch_neutron/plot.py"
    ```

Here we take this chain, with hydrogen atoms 5 bohr apart. The two atoms have
two species labels, so that each can have its own starting moment. We keep the
indices on the primitive vectors and every member of each star:

```python
import numpy as np

chain = Calculator.from_keywords(
    lattice="tetragonal", a=12.0 * bohr, c=10.0 * bohr,
    atoms=[("H1", (0, 0, 0)), ("H2", (0, 0, 0.5))],
    pseudos={"H1": "H.pz-vbc.UPF", "H2": "H.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=25 * RY_TO_EV, kmesh=(1, 1, 2), smearing=0.10 * RY_TO_EV, nbands=12,
    spin="collinear",
    qe={"system": {"nosym": True, "starting_magnetization(1)": 0.6,
                   "starting_magnetization(2)": -0.6},
        "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.3}})
afm = chain.get_structure_factors(hmax=2.0, transform=None, reduce=False)

print(f"{'l':>3}{'X-ray |F|':>12}{'neutron |F|':>14}")
for row, (h, k, l) in enumerate(np.asarray(afm.vectors.miller)):
    if h == 0 and k == 0 and l >= 0:
        print(f"{l:>3}{abs(afm.charge[row]):>12.6f}{abs(afm.magnetization[row, 0]):>14.6f}")
```

```
  l   X-ray |F|   neutron |F|
  0    2.000000      0.000006
  1    0.000001      1.228710
  2    0.859082      0.000003
  3    0.000000      0.387127
```

The even reflections, $l = 0$ and 2, have charge (2.000000 and 0.859082
electrons) and no magnetization, and the odd reflections, $l = 1$ and 3, have
magnetization (1.228710 and 0.387127 $\mu_B$) and no charge. Neutrons see the
nuclei on every allowed reflection, and the part of $F_j$ normal to $\mathbf H$.
So the odd reflections are purely magnetic, if the moments are not along the
chain, since a moment along the chain gives zero at $(00l)$. These odd
reflections are the superlattice reflections of the antiferromagnet, and seeing
them with neutrons is how antiferromagnetic order is found. The magnetization at
$l = 0$ is the total moment of the cell, which is zero for an antiferromagnet. The
zeros are zero by symmetry, since shifting the chain by one atom and flipping
every spin leaves it unchanged. In the table they are at most $6\times10^{-6}$,
which is the convergence of this SCF, because this cell runs with `nosym` and
nothing imposes the symmetry.

![The structure factors of silicon against the length of H, and the X-ray and neutron structure factors of an antiferromagnetic hydrogen chain.](img/scattering_forbidden_reflection.png#only-light)
![The structure factors of silicon against the length of H, and the X-ray and neutron structure factors of an antiferromagnetic hydrogen chain.](img/scattering_forbidden_reflection-dark.png#only-dark)

On the left we see the reflections of silicon up to $|\mathbf H| = 6$
1/bohr (the figure takes `hmax=6.0`), on a logarithmic scale. The allowed
reflections fall from 1.75 electrons at (111) to about $10^{-2}$ and below past
4 1/bohr, because the valence density is smooth. The five reflections that the glide
plane forbids, (200), (420), (600), (640) and (820), are at most $4\times10^{-17}$,
and we draw them at $10^{-4}$ with a cross. The (222) reflection, in orange, is
0.347 electrons, about the same as the valence part of its allowed neighbours
(311) and (400), so the bond charge is not a small part of the valence density.
Next to a measured allowed reflection, which includes the core, the (222) is
still a weak reflection. Note that the
(222) is the difference of two nearly equal atomic contributions, so it
converges more slowly than the total energy. For this reason the cell above takes a
cutoff of 30 Ry and an $8\times8\times8$ k-mesh, and we did not test its
convergence further on this page. On the right we see the hydrogen chain of the snippet
above, where charge and magnetization take turns on the reflections along the
chain.

??? example "Code of this figure (docs/figures/scattering_forbidden_reflection/)"

    ```python title="compute.py"
    --8<-- "scattering_forbidden_reflection/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "scattering_forbidden_reflection/plot.py"
    ```

## Fermi-surface nesting

We now ask where a metal is closest to an instability. Let us start with the
simplest metal, a chain with one band $\varepsilon(k) = -2t\cos(kc)$, filled up
to $\pm k_F$. We add a weak periodic potential of wavevector $q$. It mixes each
state $k$ with the state $k + q$, and the mixing is strong only when the two
have almost the same energy. For $q = 2k_F$ the potential joins the two Fermi
points, $-k_F$ and $+k_F$. A gap of $2|V|$ opens exactly at the Fermi level,
with $V$ the Fourier component of the potential, as in the left panel of the
sketch. All the occupied states go down and all the empty states go up, so the
electrons gain energy. For any other $q$ the gap opens away from the Fermi
level. There the states that go down and the states that go up are both
occupied or both empty, and almost nothing is gained.

![Sketch: the gap that a potential of wavevector 2 k_F opens in the band of a chain, a round and a flat Fermi surface with their shifted copies, and the nesting function in one, two and three dimensions.](img/scattering_sketch_nesting.png#only-light)
![Sketch: the gap that a potential of wavevector 2 k_F opens in the band of a chain, a round and a flat Fermi surface with their shifted copies, and the nesting function in one, two and three dimensions.](img/scattering_sketch_nesting-dark.png#only-dark)

In two and in three dimensions the same thing happens only on the parts of the
Fermi surface that a shift by $\mathbf q$ puts onto another part. The middle
panel shows two cases. A round Fermi surface and its shifted copy touch at one
point, so only a few states gain. A Fermi surface with flat sides falls on its
copy along a whole side. This is what is called nesting.

??? example "Code of this figure (docs/figures/scattering_sketch_nesting/)"

    ```python title="plot.py"
    --8<-- "scattering_sketch_nesting/plot.py"
    ```

A metal can lower its energy by opening a gap on its own Fermi surface. This costs
little where one piece of the Fermi surface, shifted by a wavevector $\mathbf q$,
falls on another piece. The nesting function counts how much of the Fermi surface
does this:

$$
N(\mathbf q) = \frac{1}{N_k}\sum_{\mathbf k} g(\mathbf k)\, g(\mathbf k + \mathbf q),
\qquad
g(\mathbf k) = g_s \sum_{n} \delta(\varepsilon_{n\mathbf k} - E_F).
$$

Here $g(\mathbf k)$ is the density of states at one k-point, so it is a picture of
the Fermi surface on the k-mesh, and $g_s$ is the spin degeneracy. Where
$N(\mathbf q)$ is large, a perturbation with wavevector $\mathbf q$ connects many
occupied states to many empty states at almost no energy cost. This is where a
phonon softens (a Kohn anomaly, seen by inelastic X-ray or neutron scattering), a
charge-density wave opens a gap, or a spin spiral chooses its pitch. Note that
$N(\mathbf q)$ is only the geometry of the instability. It knows nothing about how
strong the coupling is, so a peak says where to look and not whether the
instability happens.

The right panel of the sketch is this function for three simple metals, with
the same Gaussian width for the delta function. For the chain at half filling
it has a second peak at $2k_F$, as high as the one at $q = 0$. For free
electrons in two dimensions the peak at $2k_F$ is small, about 0.13 of $N(0)$
for the Gaussian width of the sketch, $0.2\,E_F$, and this ratio goes to zero as
the width goes to zero. In three
dimensions there is no peak at all: $N$ falls smoothly with $q$ and goes to
zero past $2k_F$. So the more dimensions the electrons move in, the less a
round Fermi surface is nested.

Two exact properties help to read it. The mean of $N(\mathbf q)$ over all
$\mathbf q$ of the grid is $D(E_F)^2$, the square of the density of states at the
Fermi level. And $N(0) \ge N(\mathbf q)$ for every $\mathbf q$, by the
Cauchy-Schwarz inequality, so $\mathbf q = 0$ is always the maximum and says
nothing about the crystal. What matters is how close another wavevector comes to
$N(0)$.

Here we take a chain of hydrogen atoms, one atom every 5 bohr, without
magnetism. One electron per cell in a band that holds two is half filling, so
$k_F = \pi/2c$ and the Fermi surface is the two points $\pm k_F$. The wavevector
$2k_F = \pi/c$ takes one point to the other, and in crystal coordinates this is
$q_3 = 1/2$. We compute it with `calc.get_nesting()`:

```python
hydrogen = Calculator.from_keywords(
    lattice="tetragonal", a=12.0 * bohr, c=5.0 * bohr,
    atoms=[("H", (0, 0, 0))], pseudos={"H": "H.pz-vbc.UPF"},
    pseudo_dir="tests/data/pseudo",
    ecut=25 * RY_TO_EV, kmesh=(1, 1, 16), smearing=0.02 * RY_TO_EV, nbands=6,
    qe={"electrons": {"conv_thr": 1e-10}})
nest = hydrogen.get_nesting(grid=(1, 1, 60))

where, peak = nest.peak()
print("peak at q =", where)
print(f"N(q*)/N(0) = {peak / nest.nesting[0]:.4f}")
print(f"D(E_F) = {nest.fermi_dos:.3f} states/Ry")
print(f"mean of N(q) / D(E_F)^2 = {nest.nesting.mean() / nest.fermi_dos**2:.6f}")
```

```
peak at q = [0.  0.  0.5]
N(q*)/N(0) = 0.9980
D(E_F) = 7.994 states/Ry
mean of N(q) / D(E_F)^2 = 1.000000
```

The peak is at $q_3 = 0.5$, which is $2k_F$, as we expected from the half
filling, and it reaches 99.8% of $N(0)$, so almost every point of the Fermi
surface is nested. The mean of $N(\mathbf q)$ is $D(E_F)^2$ to six digits, which is
the sum rule above. A peak at $2k_F$ means that, if the chain is unstable, the
modulation has period $2c$, which doubles the cell. In one dimension at half
filling this happens for any coupling. If the lattice takes this
modulation, the atoms dimerize, which is the Peierls instability. If the spins
take it, the chain orders antiferromagnetically, which is the chain of the
previous section.
You can test the prediction with a calculation that knows nothing about the
Fermi surface, a spin spiral of the same chain relaxed in its wavevector, as in
[Spin spirals](spirals.md).

The nesting function is a non-self-consistent run. We keep the density of the SCF
and compute the bands again on the k-mesh `grid`, and $g(\mathbf k)$ is a delta
function on the Fermi surface, so this mesh is the convergence parameter of the
whole quantity. A mesh that is too coarse does not give a noisy peak. It gives a
smooth peak in the wrong place, or no peak at all.

??? note "The keywords of `get_nesting`, and what comes back"

    - **`grid`**: the Monkhorst-Pack mesh of the Fermi surface. If you do not give
      it, the code uses the mesh of the SCF, which is rarely enough. An input with an
      explicit list of k-points has no mesh, so there you must give `grid`. The
      q-points are the differences of these k-points, so they lie on an unshifted
      mesh of the same size, whatever the shift of the k-mesh.
    - **`degauss`**: the width of the delta function, in Ry. If you do not give it,
      the code uses the `degauss` of the SCF.
    - **`smearing`**: the shape of the delta function. If you do not give it, the
      code uses a Gaussian, even when the SCF used Methfessel-Paxton or cold
      smearing.
    - **`nbnd`**: the number of bands.
    - **`fermi_energy`**: the Fermi level, in Ry. If you do not give it, the code
      finds the Fermi level again on the dense mesh.

    The result has `nesting`, $N(\mathbf q)$ in (states/Ry/cell)$^2$, and `qpoints`,
    the q-points in crystal coordinates. `ratio` is $N(\mathbf q)/D(E_F)^2$, which is
    1 on average, and `fermi_dos` is $D(E_F)$. `peak()` gives the position and the
    value of the largest $N(\mathbf q)$ away from $\mathbf q = 0$, `along(i)` gives
    $N$ along the crystal axis $i$ for a line plot, and `as_grid()` gives
    $N(\mathbf q)$ as an array of the shape of the mesh, for a map.

![The nesting function of the half-filled hydrogen chain along the chain, and of fcc aluminium against the length of q.](img/scattering_nesting.png#only-light)
![The nesting function of the half-filled hydrogen chain along the chain, and of fcc aluminium against the length of q.](img/scattering_nesting-dark.png#only-dark)

On the left we see $N(q)/N(0)$ of the hydrogen chain on the 60 q-points of the
chain. It has two peaks, at $q_3 = 0$ and at $q_3 = 0.5$, of the same height, and it
is zero between them. The width of the peaks, about $\pm0.05$ in $q_3$ at half
height, comes from the Gaussian width `degauss = 0.02` Ry of the delta
functions. On the right we see fcc aluminium on a $12\times12\times12$ mesh, with
the default Gaussian of the width `degauss = 0.05` Ry of its input. All 1727
points away from $\mathbf q = 0$ lie between 0.23 and 0.45 of $N(0)$, and the
largest one, 0.445, is at the smallest $|\mathbf q|$ of the mesh, 0.12 1/bohr. So
the nesting function of aluminium is a featureless plateau that falls slowly
with $|\mathbf q|$, and nothing rises above it. This is what a nearly spherical
Fermi surface gives, since a sphere shifted by $\mathbf q$ touches itself only
on a circle. It is the three-dimensional curve of the sketch. Aluminium has no
charge-density wave and no magnetic order, in
agreement with this. We did not converge the aluminium mesh, so the values on
the plateau can change on a denser mesh or with a smaller `degauss`.

??? example "Code of this figure (docs/figures/scattering_nesting/)"

    ```python title="compute.py"
    --8<-- "scattering_nesting/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "scattering_nesting/plot.py"
    ```

## What these two calculations leave out

The structure factors of this page belong to a static valence density at zero
temperature, so three parts of a measurement are missing. The first one is the
core electrons, which give most of an allowed reflection. The second one is the
thermal motion of the atoms, which lowers every reflection and also changes the
forbidden ones. The third one is the orbital moment. Neutrons scatter on the
whole magnetization, and $F_j$ here is its spin part. The nesting function
leaves out more. It has no matrix elements and no interaction, so it cannot say
whether an instability happens. It also counts only the states at the Fermi
level, while the response of a metal to a static modulation comes from all the
occupied and empty states. And its bands are the Kohn-Sham bands of the
functional, so a Fermi surface that the functional gets wrong gives a peak in
the wrong place.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Valence structure factors.** An allowed reflection is dominated by the
      core, so it is not the measured value, and only a forbidden reflection
      compares directly with experiment.
    - **`hmax` stops at the cutoff of the density.** The structure factors give
      an error if `hmax` is larger than $\sqrt{\texttt{ecutrho}}$.
    - **For the magnetization, keep every member of a star.** The multiplicity
      of a star applies to the charge, so for the magnetization you pass
      `reduce=False`.
    - **No spin spiral.** The structure factors and the nesting function of a
      spin spiral give an error.
    - **The nesting function needs a Fermi level.** A run with fixed
      occupations gives an error.
    - **The delta function is a Gaussian by default**, even when the SCF used
      Methfessel-Paxton or cold smearing.

??? note "All the limits of diffraction and nesting, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **Structure factors**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `hmax` larger than $\sqrt{\texttt{ecutrho}}$ | Error | Past the cutoff of the density, the FFT grid still has coefficients, but they are not Fourier components of the density, and they look small and plausible. |
    | An empty or inverted energy `window` | Error | |
    | `core=True` with a dataset that has no nonlinear core correction | Error | |
    | An allowed reflection | Works | The structure factors are valence structure factors. An allowed reflection is dominated by the core, so it is not the measured value, and only a forbidden reflection compares directly with experiment. |
    | The magnetization with `reduce=True` | Do not use | The multiplicity of a star applies to the charge. The magnetic members of a star are not equal to each other, so for the magnetization you keep every member with `reduce=False`. |
    | A spin spiral | Error | The code keeps the transverse magnetization of a spiral in the frame that turns with $\mathbf q$. In the laboratory frame, which neutrons see, this magnetization sits on the satellites $\mathbf H \pm \mathbf q$ and not on the reflections $\mathbf H$ of the table. For a commensurate $\mathbf q$ you can unfold the density onto its supercell with `unfold_spiral_density` and transform that. |

    **The nesting function**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Fixed occupations (`occupations = 'fixed'` or `'from_input'`), also with `tot_magnetization` | Error | Such a run has no Fermi level. |
    | A smearing with `tot_magnetization` | Works | The run has one Fermi level for each spin channel, and the delta function of each channel is then at its own level. In that case `fermi_energy` must be the pair `(ef_up, ef_dw)` if you give it, and the result has `fermi_energy_up` and `fermi_energy_down`. |
    | Tetrahedra with `tot_magnetization` | Error | |
    | A spin spiral | Error | The nesting function is a property of the state the spiral grows from. So you compute it on the non-magnetic or collinear state and compare its peak with the wavevector of the relaxed spiral. |
    | The delta function when the SCF used Methfessel-Paxton or cold smearing | A Gaussian by default | Those two go negative on the wings, so $g(\mathbf k)$ can be negative and $N(\mathbf q)$ has no sign. You can still pass `smearing=` to use the smearing of the run. |
    | A run with no `degauss`, such as one with tetrahedra | Error | It works if you pass `degauss` yourself. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | $F(000)$ of silicon | The eight valence electrons of the cell | 8.000000 |
    | The five reflections of silicon that the glide plane forbids, up to `hmax=6.0` | Zero | At most $4\times10^{-17}$ electrons. |
    | The zeros of the antiferromagnetic hydrogen chain, which runs with `nosym` | Zero | At most $6\times10^{-6}$, which is the convergence of its SCF. |
    | The mean of $N(\mathbf q)$ of the hydrogen chain over the q-points | $D(E_F)^2$ | Six digits. |
    | The moment at $\mathbf H = 0$ of the hydrogen chain of [Spin spirals](spirals.md), in the frame that turns with $\mathbf q$ | The laboratory frame | The turning frame gives 0.54 Bohr magnetons at $\mathbf H = 0$, which looks like a ferromagnet, while the laboratory value there is zero. This is why the structure factors of a spiral give an error. |

## Things to try

- **Turn the antiferromagnet into a ferromagnet.** Change
  `"starting_magnetization(2)": -0.6` to `0.6` in the hydrogen chain and
  compute the structure factors again. If the two moments end parallel, the
  magnetization has the same period as the charge. On which reflections do the
  neutrons scatter now, and what is $F_j$ at $l = 0$?
- **Take a mesh that does not hold $2k_F$.** Change `grid=(1, 1, 60)` to
  `grid=(1, 1, 15)` in `get_nesting`. The wavevector $q_3 = 1/2$ is then not a
  difference of two k-points of the mesh. Where does `nest.peak()` put the peak
  now, and how high is it against $N(0)$?

The notebooks for this page are
[37, structure factors](https://github.com/joselado/defuqumat/blob/master/notebooks/37_structure_factors.ipynb)
and
[31, Fermi-surface nesting](https://github.com/joselado/defuqumat/blob/master/notebooks/31_fermi_surface_nesting.ipynb).
