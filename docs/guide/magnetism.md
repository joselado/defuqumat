# Collinear and noncollinear magnetism

Why is nickel a magnet, and in which direction do the moments of a magnet point?
In this page we first see how the electrons of a metal gain energy when the two
spin directions split, which is band magnetism, with nickel as the material and
with a magnetometer and neutron diffraction as the experiments. Then we compute
a collinear magnet with two spin channels and a noncollinear texture with a
moment on each atom. Finally we hold a moment in a direction that is not a
minimum of the energy, and we go from one spin regime to another.

| | In short |
|---|---|
| **What we compute** | The moment of the cell $M$, the spin density $n_\uparrow - n_\downarrow$, the moment on each atom, the vector magnetization $\mathbf m(\mathbf r)$, and the torque of the field that holds a moment |
| **What measures it** | A magnetometer gives the moment per cell. Neutron diffraction and XMCD give the moment on each atom. Polarized neutron diffraction gives the spin density. Spin-resolved ARPES sees the exchange splitting of the bands. |
| **Where it appears** | Band ferromagnets (Fe, Co, Ni), antiferromagnetic insulators (MnO, NiO), the spin density wave of Cr, noncollinear antiferromagnets (Mn$_3$Sn), altermagnets (MnTe, CrSb) |
| **The calls** | `calc.get_scf()`, `calc.with_moments(moments)`, `calc.with_spin(nspin)`, `calc.get_relaxed_sublattice_angle(atoms)`, `calc.get_exchange_torque()` |

## Why would a metal be a magnet?

Let us take the simplest case, one band with $n$ electrons per atom and with the
same density of states $N(\varepsilon)$ for the two spin directions. Two
electrons with parallel spins avoid each other because of the Pauli principle,
so they feel less Coulomb repulsion. The simplest way to write this is an energy
$-I m^2/4$, with $m = n_\uparrow - n_\downarrow$ the moment and $I$ an exchange
energy of the atom, about 1 eV in the $3d$ metals. To have a moment, the band
has to move electrons from the down states to the up states, and these electrons
go to states of higher band energy. For a small moment this costs
$m^2/4N(E_F)$, with $N(E_F)$ the density of states per spin at the Fermi level.
So the energy of a small moment is:

$$
E(m) - E(0) = \frac{m^2}{4N(E_F)}\,\big[\,1 - I\,N(E_F)\,\big] ,
$$

meaning that the metal without a moment is unstable when $I\,N(E_F) > 1$. This
is the Stoner criterion. It asks for a large density of states at the Fermi
level. This is why Fe, Co and Ni are the band ferromagnets among the elements,
at the end of the $3d$ series where the $d$ band is narrow.

![Sketch: the density of states of the two spin channels below and above the Stoner criterion, and the energy of the model as a function of the moment.](img/magnetism_sketch_stoner.png#only-light)
![Sketch: the density of states of the two spin channels below and above the Stoner criterion, and the energy of the model as a function of the moment.](img/magnetism_sketch_stoner-dark.png#only-dark)

In the left panel $I\,N(E_F)$ is below 1. The two channels have the same band
and the same filling, so there is no moment. In the middle panel it is above 1.
The majority band is shifted down and the minority band is shifted up, and the
difference $\Delta = I m$ is what is called the exchange splitting. There is
still one Fermi level, so the majority band holds more electrons. The right
panel is the energy of the model for a semicircular band with 1.7 electrons per
atom. For $I\,N(E_F) = 0.7$ the minimum is at $m = 0$. For $I\,N(E_F) = 1.3$
the energy falls until the majority band is full, at $m = 0.3\,\mu_B$. The
moment is then the number of holes in the minority band. We will see below that
nickel is this second case.

In a density functional calculation there is no parameter $I$. The two channels
see different exchange-correlation potentials, and the splitting is a result of
the SCF. The moments of an antiferromagnet and of a noncollinear magnet form in
the same way, on each atom. The coupling between the atoms then decides how the
moments point with respect to each other.

??? example "Code of this figure (docs/figures/magnetism_sketch_stoner/)"

    ```python title="plot.py"
    --8<-- "magnetism_sketch_stoner/plot.py"
    ```

## Where magnetism appears

- **Band ferromagnets.** Iron, cobalt and nickel have moments of about 2.2, 1.7
  and 0.6 $\mu_B$ per atom, and they order below about 1040, 1390 and 630 K.
  The moments are not whole numbers, because the $d$ electrons are in bands.
- **Antiferromagnetic insulators.** In MnO and NiO the moments are parallel
  inside each (111) plane of metal atoms and antiparallel between neighbouring
  planes. NiO orders below about 520 K. The moment of the cell is zero, so a
  magnetometer sees no moment, and neutron diffraction sees the order as new
  Bragg peaks.
- **Chromium.** Below about 311 K the moments of chromium form a spin density
  wave. This is a collinear modulation with a period that is not a multiple of
  the lattice constant. We come back to such modulations in
  [Long-range modulations](ultracell.md).
- **Noncollinear antiferromagnets.** In Mn$_3$Sn the manganese atoms form kagome
  planes, and the moments on each triangle are at 120 degrees to each other.
  The net moment is almost zero, and still the material has a large anomalous
  Hall effect at room temperature.
- **Altermagnets.** MnTe and CrSb are collinear and compensated like an
  antiferromagnet, and their bands are split in spin like those of a
  ferromagnet. ARPES sees this splitting.

A magnetometer measures the moment per cell. Neutron diffraction and XMCD see
the moment on each atom, and polarized neutron diffraction gives the spin
density in real space. ARPES with spin resolution sees the exchange splitting.
These are the quantities that we compute in the following.

## Two spin channels

We start with the simplest case, a collinear magnet. With `spin="collinear"`,
which is `nspin = 2` in a `pw.x` file, the density has two parts, $n_\uparrow$
and $n_\downarrow$, and the moment is the integral of their difference:

$$
n_\sigma(\mathbf r) = \sum_{n\mathbf k} f_{n\mathbf k\sigma}\,
   |\psi_{n\mathbf k\sigma}(\mathbf r)|^2,
\qquad
M = \int \big(n_\uparrow - n_\downarrow\big)\, d\mathbf r .
$$

The two channels see different exchange-correlation potentials,
$v_{xc}^\sigma = \delta E_{xc}/\delta n_\sigma$, so the bands of the two channels
come out at different energies. This shift is the exchange splitting of the
sketch, and it is the whole of band magnetism. There is one Fermi level for both
channels, unless `tot_magnetization` fixes the moment.

The starting moment of an atom is the third entry of its row in `atoms`, in Bohr
magnetons. It only seeds the first density, and the moment is a result of the
SCF. In a `pw.x` file the seed is `starting_magnetization`, with a value between
$-1$ and 1 for each species. The moment per cell is what a magnetometer
measures, and neutron diffraction and XMCD see the moment on each atom. Here we
take nickel, and we compute it with `nickel.get_scf()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

nickel = Calculator.from_keywords(
    lattice="fcc", a=6.48 * bohr, atoms=[("Ni", (0, 0, 0), 0.7)],
    pseudos={"Ni": "Ni.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=24.0 * RY_TO_EV, ecutrho=288.0 * RY_TO_EV, kmesh=(4, 4, 4), kshift=(1, 1, 1),
    smearing=0.02 * RY_TO_EV, smearing_type="mv", spin="collinear",
    qe={"electrons": {"conv_thr": 1e-10}})
scf = nickel.get_scf()
print(f"total energy {scf.total_energy:.8f} Ry")
print(f"magnetization {scf.magnetization:.4f} mu_B per cell")
print(scf.eigenvalues_by_spin.shape)      # (spin, k-points, bands)
```

```
total energy -85.72339901 Ry
magnetization 0.7280 mu_B per cell
(2, 10, 9)
```

`scf.magnetization` is the moment of the cell in Bohr magnetons. The eigenvalues
and the occupations have a first axis for the spin channel in
`scf.eigenvalues_by_spin` and `scf.occupations_by_spin`. The density
`scf.density` has the shape (2, grid), with the two channels, and `get_bands` and
`get_dos` also give both channels.

![The bands and the DOS of fcc nickel, for the majority and the minority channel.](img/magnetism_nickel_dos.png#only-light)
![The bands and the DOS of fcc nickel, for the majority and the minority channel.](img/magnetism_nickel_dos-dark.png#only-dark)

The figure shows fcc nickel in LSDA. We see that the minority $d$ bands (orange)
are the majority $d$ bands (blue) pushed up by 0.5 to 0.9 eV, for example by
0.80 eV at $\Gamma$. The majority $d$ band is full and lies below $E_F$. The
minority $d$ band crosses $E_F$, so it has holes, and the number of these holes is
the moment, 0.728 $\mu_B$, against a measured 0.61 $\mu_B$. This 0.728 is on a
$4\times4\times4$ mesh with a broad smearing and a compressed cell, and a
converged local-functional run gives about 0.6 $\mu_B$. This is the Stoner
picture of a band magnet, and it is the case of the right panel of the sketch
where the majority band is full. In the DOS on the right, the minority channel
is drawn to the left. The broad band that starts at $-9.6$ eV at $\Gamma$ is the
$4s$ band. Its exchange splitting there is 0.06 eV, because the moment sits in
the $d$ shell.

??? example "Code of this figure (docs/figures/magnetism_nickel_dos/)"

    ```python title="compute.py"
    --8<-- "magnetism_nickel_dos/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "magnetism_nickel_dos/plot.py"
    ```

## Where the moment sits

We now look at the moment in real space. The difference
$n_\uparrow(\mathbf r) - n_\downarrow(\mathbf r)$ is the spin density, which is
what polarized neutron diffraction measures. The two channels are in
`scf.density`, so we only subtract them. We also project the moment on the
atomic orbitals with `get_pdos()`, as in the page about the density of states:

```python
m = scf.density[0] - scf.density[1]          # the spin density, mu_B/bohr^3
print(f"{float(m.mean()) * float(nickel.system.cell.volume):.4f} mu_B in the cell")

pdos = nickel.get_pdos()
up, down = pdos.charges.charges_by_spin[:, 0]  # s, p and d of the one atom
print(f"d shell {up[2] - down[2]:.4f} mu_B, s shell {up[0] - down[0]:.4f} mu_B")
```

```
0.7280 mu_B in the cell
d shell 0.7396 mu_B, s shell 0.0069 mu_B
```

The integral of the spin density is the moment of the cell. For an ultrasoft
dataset like this one, `scf.density` already holds the augmentation charge, so
nothing is missing from it. The Löwdin moments say that the moment is in the $d$
shell. Together, the $d$ and $s$ shells hold 0.747 $\mu_B$, more than the
0.728 $\mu_B$ of the cell, so the part of the density that the atomic orbitals
do not describe carries a small negative moment, $-0.019\,\mu_B$.

![The spin density of nickel on a face of the cubic cell, and two cuts through it on a logarithmic scale.](img/magnetism_spin_density.png#only-light)
![The spin density of nickel on a face of the cubic cell, and two cuts through it on a logarithmic scale.](img/magnetism_spin_density-dark.png#only-dark)

The left panel shows the spin density on the (001) face of the cubic cell, with
an atom at each corner and one in the centre. Around each atom the spin density
is a ring at about 0.7 bohr from the nucleus, the radius of the $3d$ shell, and
it is close to zero at the nucleus, as for a $d$ orbital. The ring is not round.
Its maxima point along [110], towards the nearest neighbours, where it reaches
0.167 $\mu_B$/bohr$^3$, while along [100] it reaches 0.115 $\mu_B$/bohr$^3$. So
the moment sits more in the $t_{2g}$ orbitals, which point between the cubic
axes, than in the $e_g$ orbitals, which point along them. Polarized neutron
diffraction on nickel also finds most of the $3d$ moment in the $t_{2g}$
orbitals. The white dashed line is where the spin density changes sign. Between
the atoms it is negative, about $-1\times10^{-3}\,\mu_B$/bohr$^3$, as the right
panel shows on a logarithmic scale. These are the electrons between the atoms,
polarized opposite to the $d$ shell, and their sign and size agree with the
$-0.019\,\mu_B$ of the Löwdin balance above. These small numbers come from the
$4\times4\times4$ mesh of the SCF, and we did not converge them in the k-mesh.

??? example "Code of this figure (docs/figures/magnetism_spin_density/)"

    ```python title="compute.py"
    --8<-- "magnetism_spin_density/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "magnetism_spin_density/plot.py"
    ```

## An altermagnet: operations that swap the spins

What is the symmetry group of a collinear antiferromagnet? Some operations of the
crystal keep each moment in place. Others carry the up sublattice onto the down
sublattice, so they are symmetries only together with a swap of the two spin
channels. By default the code drops the second kind, as `pw.x` does. With
`use_spinflip = .true.` in `&control` it keeps them, and it swaps $n_\uparrow$
and $n_\downarrow$ on them wherever it symmetrizes. This is `pw.x`'s
`colin_mag = 2`, and Elk keeps these operations too, as spin rotations.

When does this matter? If the two sublattices are related by a translation, as
in NiO, the extra operations have the same rotations, and the k-points do not
change. In an altermagnet the sublattices are related by a rotation. Then the
extra operations reduce the k-points, and they also say something about the
bands: the up band at $\mathbf k$ equals the down band at the rotated point
$C\mathbf k$, while at $\mathbf k$ itself the two channels are split. This spin
splitting with zero net moment is what spin-resolved ARPES looks for in
altermagnets.

![Sketch: the two sublattices of a rutile cell, related by a quarter turn, and the spin splitting of the bands that follows.](img/magnetism_sketch_altermagnet.png#only-light)
![Sketch: the two sublattices of a rutile cell, related by a quarter turn, and the spin splitting of the bands that follows.](img/magnetism_sketch_altermagnet-dark.png#only-dark)

The left panel is the cell that we compute below, seen along $z$. Site A is at
the corners, with the moment up and with its two ligands along $[110]$. Site B
is at the centre, half a cell higher, with the moment down and with its two
ligands along $[1\bar 1 0]$. No translation carries A onto B, because the
ligands point in different directions. A quarter turn about $z$ followed by
half a cell does. The middle panel shows the lines of constant energy of the
simplest bands with this symmetry, $E_{\uparrow\downarrow} = k^2 \pm t\,k_xk_y$.
The two channels are ellipses turned by 90 degrees with respect to each other.
They cross on the axes $k_x = 0$ and $k_y = 0$, where the two channels have the
same energy. The right panel shows the two bands from $\Gamma$ to a point
$\mathbf k$ and to its image $C\mathbf k$. The up band is the higher one at
$\mathbf k$ and the lower one at $C\mathbf k$, so the sum over the Brillouin
zone has no moment.

??? example "Code of this figure (docs/figures/magnetism_sketch_altermagnet/)"

    ```python title="plot.py"
    --8<-- "magnetism_sketch_altermagnet/plot.py"
    ```

We take a rutile toy: hydrogen on the two cation sites with opposite moments,
and hydrogen on the four ligand sites. The two cation sites are related by a
four-fold rotation followed by a half translation.

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.system.kpoints import KPoints

bohr = 0.529177210903          # angstrom
u = 0.3
atoms = [("H", (0.0, 0.0, 0.0), 0.8), ("H", (0.5, 0.5, 0.5), -0.8),
         ("H", (u, u, 0.0), 0.4), ("H", (1 - u, 1 - u, 0.0), 0.4),
         ("H", (0.5 + u, 0.5 - u, 0.5), -0.4), ("H", (0.5 - u, 0.5 + u, 0.5), -0.4)]

def rutile(flip):
    return Calculator.from_keywords(
        lattice=np.diag([12.0, 12.0, 8.0]) * bohr, atoms=atoms,
        pseudos={"H": "H.pz-vbc.UPF"}, ecut=272.1, kmesh=(3, 3, 2),
        smearing=0.068, spin="collinear",
        qe={"control": {"use_spinflip": flip}, "electrons": {"conv_thr": 1e-12}},
        pseudo_dir="tests/data/pseudo")

for flip in (False, True):
    calc = rutile(flip)
    scf = calc.get_scf()
    group = calc.system.symmetry_group()
    print(f"use_spinflip={flip}: {group.nsym} operations, "
          f"{len(calc.system.kpoints.weights) // 2} k-points per spin, "
          f"E = {scf.total_energy:.10f} Ry")

# k = (1/4, 1/8, 0) and its image under the four-fold rotation, (-1/8, 1/4, 0)
points = KPoints.from_crystal(np.array([[0.25, 0.125, 0.0], [-0.125, 0.25, 0.0]]),
                              np.array([1.0, 1.0]), calc.system.cell)
bands = calc.get_bands(points)
e = np.asarray(bands.eigenvalues_by_spin)[:, :, 0] * 13.605693       # eV, lowest band
print(f"k : up {e[0, 0]:.4f}  down {e[1, 0]:.4f} eV")
print(f"Ck: up {e[0, 1]:.4f}  down {e[1, 1]:.4f} eV")
```

```
use_spinflip=False: 8 operations, 4 k-points per spin, E = -5.6874746662 Ry
use_spinflip=True: 16 operations, 3 k-points per spin, E = -5.6874746662 Ry
k : up -7.3769  down -7.4481 eV
Ck: up -7.4481  down -7.3769 eV
```

The group doubles and the k-set shrinks, and the energy stays the same, as it
must. `pw.x` gives the same counts on this cell, and its energy agrees to the
eight digits it prints. The last two lines show the altermagnet. At
$\mathbf k = (1/4, 1/8, 0)$ the two channels are 71 meV apart, and at the
rotated point the two values are exchanged, as in the right panel of the sketch.
Note that the moments are written per atom on one species. `pw.x` needs two
species and `symmetry_with_labels = .true.` for the same group, and labels are
not implemented here.

## Noncollinear magnetism

We now let the moments point in any direction. In a collinear magnet the
magnetization has one axis, so one number at each point is enough. When the
moments of two atoms are not parallel, the direction of the magnetization
changes from point to point, and two densities $n_\uparrow$ and $n_\downarrow$
cannot describe it.

![Sketch: the magnetization of a collinear ferromagnet, of a collinear antiferromagnet, and of two moments 90 degrees apart.](img/magnetism_sketch_moments.png#only-light)
![Sketch: the magnetization of a collinear ferromagnet, of a collinear antiferromagnet, and of two moments 90 degrees apart.](img/magnetism_sketch_moments-dark.png#only-dark)

In the first two panels the magnetization is a number at each point. It is
positive everywhere in the ferromagnet, and it changes sign between the two
atoms in the antiferromagnet. In the third panel the two moments are 90 degrees
apart. The small arrows are $\mathbf m(\mathbf r)$, which turns from one
direction to the other between the atoms.

??? example "Code of this figure (docs/figures/magnetism_sketch_moments/)"

    ```python title="plot.py"
    --8<-- "magnetism_sketch_moments/plot.py"
    ```

With `spin="noncollinear"`, which is `noncolin = .true.` in a `pw.x` file, the
wavefunctions are two-component spinors, and the magnetization is a vector
field:

$$
\mathbf m(\mathbf r) = \sum_{n\mathbf k} f_{n\mathbf k}\,
   \psi^{\dagger}_{n\mathbf k}(\mathbf r)\,\boldsymbol\sigma\,\psi_{n\mathbf k}(\mathbf r) .
$$

Without spin-orbit coupling the energy does not depend on the direction of all
moments together, only on their angles to each other. The starting moment of an
atom is now a cartesian vector $(m_x, m_y, m_z)$, the third entry of its row in
`atoms`. In a `pw.x` file you give the direction of the starting moment of a
species with `angle1` (from $z$) and `angle2` (from $x$). To give
each atom its own direction there, you add a `STARTING_MOMENTS` card with one
row $(m_x, m_y, m_z)$ per atom, and this is the card that the keywords write.
Here we take four hydrogen atoms in a chain, with moments 90 degrees apart in
the plane across the chain:

```python
helix = Calculator.from_keywords(
    lattice="tetragonal", a=12.0 * bohr, c=20.0 * bohr,
    atoms=[("H", (0, 0, 0.00), (0.6, 0, 0)), ("H", (0, 0, 0.25), (0, 0.6, 0)),
           ("H", (0, 0, 0.50), (-0.6, 0, 0)), ("H", (0, 0, 0.75), (0, -0.6, 0))],
    pseudos={"H": "H.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=25.0 * RY_TO_EV, kmesh=(1, 1, 4), nbands=24, smearing=0.10 * RY_TO_EV,
    spin="noncollinear",
    qe={"electrons": {"conv_thr": 1e-8, "mixing_beta": 0.3}})
scf = helix.get_scf()
print(np.round(scf.site_moments, 4))      # mu_B, one row per atom
print(f"cell: {np.round(scf.magnetization_vector, 5)}")
```

```
[[ 0.4681 -0.      0.    ]
 [ 0.      0.4681  0.    ]
 [-0.4681  0.     -0.    ]
 [ 0.     -0.4681  0.    ]]
cell: [ 0. -0.  0.]
```

`scf.site_moments` is the moment in a sphere around each atom, one row per atom,
in $\mu_B$, and `scf.site_charges` is the charge in the same spheres. We see that
the moment of the cell is zero, because the four moments cancel. An
antiferromagnet and a cell with no moment at all give the same zero, so for a
compensated magnet you have to look at the site moments. The code takes the
radius of the spheres a little under half the distance to the nearest neighbour,
divided by 1.2 for the tapered edge, so that the spheres do not overlap. This
radius is a choice, so you should compare site moments with another code only at
the same radius.

![The moments of the helix on the hydrogen chain.](img/magnetism_texture.png#only-light)
![The moments of the helix on the hydrogen chain.](img/magnetism_texture-dark.png#only-dark)

The left panel shows the three components of the moment on each site along the
chain. The point at 20 bohr is the first atom of the next cell, so the turn
closes. The right panel shows the four moments seen along the chain. They are
0.468 $\mu_B$ each and exactly 90 degrees apart, and $m_z$ is zero. The code keeps
only the symmetry operations that map this texture onto itself, four of them
here, so the texture is not averaged away during the SCF.

??? example "Code of this figure (docs/figures/magnetism_texture/)"

    ```python title="compute.py"
    --8<-- "magnetism_texture/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "magnetism_texture/plot.py"
    ```

Let us now start the same chain from another texture. `with_moments` gives a new
calculator with another set of starting moments, with no new input, and the
new run starts from these moments and not from the old density:

```python
afm = helix.with_moments([[0, 0, 0.6], [0, 0, -0.6]] * 2)
scf = afm.get_scf()
print(np.round(scf.site_moments, 4))
print(f"energy against the helix {scf.total_energy - helix.get_scf().total_energy:+.6f} Ry")
```

```
[[ 0.      0.      0.6007]
 [ 0.      0.     -0.6007]
 [-0.     -0.      0.6007]
 [-0.     -0.     -0.6007]]
energy against the helix -0.008368 Ry
```

The collinear antiferromagnet is 8.4 mRy below the helix, so the helix is not the
ground state of this chain. Nothing in the SCF turns a moment towards a lower
texture. A run converges to a state close to where it starts, and it reports
convergence just as well. So when you look for the ground state, you should
compare several starting textures.

## Holding a moment: constraints and fields

We now hold a moment in place. To compute a state that is not a minimum, for
example two moments at a fixed angle, we hold the moment with a constraint.
`constrained_magnetization` in `&system` chooses what is held, as in `pw.x`:
`'total'` (the moment of the cell), `'atomic'` (the moment of each atom),
`'atomic direction'` (only its direction) and `'total direction'`. With
`'atomic texture'` each atom keeps the direction of its row in a
`STARTING_MOMENTS` card. With keywords these go in the `qe` dictionary, and the
rows of the card are the moments in `atoms`. Each adds a penalty with the weight
`lambda`. For `'atomic'` and `'total'` it is (for `'total'` the sum has one term,
the moment of the cell):

$$
E_{\rm pen} = \lambda \sum_I \big(\mathbf m_I - \mathbf m^{\rm fix}_I\big)^2 .
$$

The direction schemes penalise the angle of the moment and not its length, with
$\lambda\sum_I(\cos\theta_I - \cos\theta^{\rm fix}_I)^2$ for
`'atomic direction'`, $\lambda\sum_I(1 - \hat{\mathbf m}_I\cdot\hat{\mathbf n}_I)$
for `'atomic texture'` and $\lambda(\theta - \theta^{\rm fix})^2$ for
`'total direction'`, where $\theta$ is the polar angle from $z$ and
$\hat{\mathbf n}_I$ the direction of the row of the card.

A penalty still pushes at convergence, so the moment ends a bit away from its
target. `'atomic fsm'` instead adjusts a field on each atom until the moment is
exactly at its target, as in Elk. `'fsm'` does this for the moment of the cell,
and `'atomic fsm direction'` does the same for the direction only. The field
that does this is then a result, and it is the torque that the texture costs.

![Sketch: the fields that hold two moments at 90 degrees, the angle that a penalty misses, and the steps of a relaxation of the angle.](img/magnetism_sketch_torque.png#only-light)
![Sketch: the fields that hold two moments at 90 degrees, the angle that a penalty misses, and the steps of a relaxation of the angle.](img/magnetism_sketch_torque-dark.png#only-dark)

The left panel shows two moments held at 90 degrees, with the directions of the
iron pair of the next section. The exchange between them would turn
$\mathbf m_2$ onto $\mathbf m_1$. The energy of a field is
$-\mathbf m\cdot\mathbf B$, so the field $\mathbf B_2$ that holds $\mathbf m_2$
points against $\mathbf m_1$, along $-x$, across $\mathbf m_2$, and $\mathbf B_1$ does the
same on the other atom. The middle panel is a model of two unit moments with the
exchange energy $-J\cos\theta$ and a target of 90 degrees. The first moment is
fixed, and a penalty holds the second one. The minimum is then at
$\tan\theta = 2\lambda/J$, so the angle is 27 degrees short of
the target at $\lambda = J$ and 3 degrees short at $\lambda = 10J$. A field
that is adjusted reaches the target. We come back to the right panel in the
next section.

??? example "Code of this figure (docs/figures/magnetism_sketch_torque/)"

    ```python title="plot.py"
    --8<-- "magnetism_sketch_torque/plot.py"
    ```

How far each atom is from its target is in `scf.site_residuals`, one number per
atom, in degrees for a direction and in $\mu_B$ for a moment. For a fixed
external field you use the `B_field` of `pw.x`, or a field on each atom with a
`LOCAL_MAGNETIC_FIELDS` card. With keywords these are `field` and `fields`, in
eV. The energy of a penalty or of a field is not part of the total energy, and
the code prints it apart, as in `pw.x` and Elk.

With `'atomic fsm direction'` a zero row of the card leaves its atom free, with
no field and outside the test of convergence, as Elk leaves an atom that is not
in its `mommtfix` list. This is for a ligand with a small moment, which has no
direction of its own to hold. The per-atom field needs the mixer of Elk,
`mixing_mode='adaptive'` with `mixing_beta=0.05`. With the default Anderson
mixer it runs away, and the code warns.

## The angle between two sublattices

A free SCF turns the angle between two magnetic sublattices very slowly, because
the energy depends on it only through the exchange between them. So we make the
angle a coordinate. At each angle we hold the directions with
`'atomic fsm direction'`, and we take the derivative of the energy from the
fields that hold them:

$$
\frac{dE}{d\phi} = \sum_{i\ {\rm turned}} \mathbf n\cdot\big(\mathbf m_i \times \mathbf B_i\big),
$$

with $\mathbf n$ the rotation axis. This holds because the reported energy leaves
out the energy of the holding field. On the canted iron pair it agrees with a
finite difference of two runs 2 degrees apart to 0.4%. `get_relaxed_sublattice_angle`
then turns the chosen atoms until this torque is zero. Each step is one SCF, which
starts from the previous one. Here we take two iron atoms in the cubic cell of
bcc iron, we start them at 90 degrees, and we turn atom 2 about $z$:

```python
pair = Calculator.from_keywords(
    lattice="sc", a=5.42 * bohr,
    atoms=[("Fe", (0, 0, 0), (1.868, 0, 0)), ("Fe", (0.5, 0.5, 0.5), (0, 1.868, 0))],
    pseudos={"Fe": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=25.0 * RY_TO_EV, ecutrho=200.0 * RY_TO_EV, kmesh=(2, 2, 2), kshift=(1, 1, 1),
    smearing=0.05 * RY_TO_EV, smearing_type="mv", spin="noncollinear",
    qe={"system": {"nosym": True, "lambda": 0.02,
                   "constrained_magnetization": "atomic fsm direction"},
        "electrons": {"conv_thr": 1e-8, "mixing_beta": 0.3}},
    announce=False)
relaxed = pair.get_relaxed_sublattice_angle([1], axis=(0, 0, 1), step=np.radians(20))
for phi, energy, torque in relaxed.history:
    print(f"phi = {np.degrees(phi):8.3f} deg   E = {energy:.8f} Ry   dE/dphi = {torque:+.6f}")
print("moments", np.round(np.linalg.norm(relaxed.result.site_moments, axis=1), 3))
```

```
phi =    0.000 deg   E = -111.14449269 Ry   dE/dphi = +0.063191
phi =  -20.000 deg   E = -111.16566032 Ry   dE/dphi = +0.058696
phi =  -60.000 deg   E = -111.18319732 Ry   dE/dphi = +0.020593
phi =  -81.618 deg   E = -111.18425210 Ry   dE/dphi = +0.005330
phi =  -89.168 deg   E = -111.18431784 Ry   dE/dphi = +0.000523
phi =  -89.988 deg   E = -111.18431844 Ry   dE/dphi = +0.000009
moments [2.577 1.339]
```

Without spin-orbit coupling iron is a ferromagnet, so atom 2 turns back onto
atom 1, and the run finds this in six SCF runs. The right panel of the sketch
above shows these six steps. Each point is an energy, and the short line through
it is the slope $dE/d\phi$ of the same step, so the slopes follow the curve that
the energies draw. Note the lengths. The scheme fixes only directions, and along
the way the two moments went to 2.58 and 1.34 $\mu_B$. This is another solution,
7.5 mRy above the free ferromagnet with 1.868 $\mu_B$ on each atom. So the angle
is right, but the energy belongs to that other state, and you should look at the
lengths along with the angle. The defaults are the mixer of Elk and
`conv_thr = 1e-9`, and a step whose SCF does not converge stops the search with
an error. The cell of this example is the one of the file
`tests/data/qe/fe2-canted-nosoc.in`, which the tests use. Fitting
$E(\mathbf q, \phi)$ of a spiral on two sublattices to a Heisenberg model is
`sublattice_exchange`, see the page on [spin spirals](spirals.md).

## From one spin regime to another

Here we start a run in one spin regime from a converged run in another. This goes
from unpolarized to collinear, from collinear to noncollinear, or to a fully
relativistic dataset with spin-orbit coupling. `with_spin(nspin)` returns a new
calculator whose SCF starts from the converged density of the old one. Here we
take the nickel run above to spinors:

```python
spinor = nickel.with_spin(4)              # noncollinear, from the collinear state
scf = spinor.get_scf()
print(f"{scf.iterations} iterations, m = {np.round(scf.magnetization_vector, 4)}")
```

```
1 iterations, m = [ 0.    -0.     0.728]
```

The noncollinear run starts at the converged collinear density, so it needs one
iteration. This is how a magnetic anisotropy calculation starts in practice, as
we see in the page about [anisotropy](anisotropy.md). From an unpolarized run to
a collinear one, the code seeds the moment, because nothing in the SCF breaks
the spin symmetry by itself. Without a seed, the run would stay unpolarized and
still report convergence.

??? note "How the moment crosses: the argument `magnetization`"

    The argument `magnetization` of `with_spin` and `with_moments` says how the
    moment of the old run crosses into the new one.

    - **`'auto'`**: the default of `with_spin`. It carries the old moment where
      there is one and seeds `starting_magnetization` where there is none.
    - **`'seed'`**: the default of `with_moments`. It keeps the converged charge
      and takes the moment from the new starting moments.
    - **`'carry'`**: it always carries the old moment.
    - **`'none'`**: it starts unpolarized.

## The source-free exchange-correlation field

Let us now ask what turns a moment. A local functional builds the
exchange-correlation field $\mathbf B_{xc}(\mathbf r)$ along $\mathbf m(\mathbf r)$
at every point, so the torque
$\boldsymbol\tau = \int \mathbf m\times\mathbf B_{xc}\, d\mathbf r$ is zero at
every density, converged or not. A magnetic field in nature has no sources, and
`nosource = .true.` in `&system` makes the exchange-correlation field obey that,
as in Elk. We remove the longitudinal part of $\mathbf B_{xc}$, the part with a
divergence, and the field is then no longer parallel to $\mathbf m$.

We compute the torque with `calc.get_exchange_torque()`. Its `sites` hold one
torque vector per atom. Its `parallel_fraction` is 1 when the field is parallel
to the moment by construction. This is the case for a local functional, and for
a gradient or meta-GGA functional with `noncollinear_gga = 'kubler'`. So a zero
torque can be told from a field that cannot turn the moment. With `nosource`, or
with `noncollinear_gga = 'grad_m'`, the field has a part across the moment and
the torque can be nonzero. A meta-GGA such as TB09 needs the kinetic energy
density of the states, and the torque takes it from the converged run. Without
spin-orbit coupling the total torque of the cell is zero by symmetry, so what we
get is the torque on each site.

## What a static moment leaves out

The magnet of this page is at zero temperature, and its moments do not move. So
the first thing that is missing is the temperature. A real magnet loses its
order because the directions of the moments fluctuate, as spin waves do, long
before the exchange splitting closes. The Stoner picture alone, with only the
Fermi function at a temperature $T$, would keep the moment up to several
thousand kelvin, far above the Curie temperatures of the catalogue. The second
one is the functional. Nickel gives 0.728 $\mu_B$ on this cell against a measured
0.61 $\mu_B$, but this 0.728 is on a $4\times4\times4$ mesh with a broad smearing
and a compressed cell ($a = 6.48$ bohr). A converged local-functional run gives
about 0.6 $\mu_B$, so this difference comes from the cell and the mesh and not
from the functional. A local functional does make
metals of many magnetic oxides, as we see in [DFT+U](dft-plus-u.md). The third
one is that the gradient correction of a moment that turns in space is not
unique. Our default is `noncollinear_gga = 'grad_m'`, and `pw.x` uses the Kubler
form, so a noncollinear GGA run is compared with `pw.x` at
`noncollinear_gga = 'kubler'`, as [Accuracy](accuracy.md) shows. Also the
orbital part of the moment needs spin-orbit coupling, see
[Spin-orbit coupling](spin-orbit.md).

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **A collinear run needs a starting moment.** `spin="collinear"` with no
      moment in `atoms` and no `starting_magnetization` gives an error, as in
      `pw.x`. Nothing in the SCF breaks the spin symmetry by itself, so the run
      would converge to the unpolarized state.
    - **A run stays close to its start.** Nothing in the SCF turns a moment
      towards a lower texture, so you compare several starting textures. The
      symmetry group also comes from the starting moments and not from the
      density.
    - **Site moments are moments in spheres.** The spheres do not overlap, so
      the site charges and the site moments sum to less than those of the cell.
      Compare them with another code only at the same radius.
    - **A field on each atom needs the mixer of Elk.** `'atomic fsm'` and
      `'atomic fsm direction'` need `mixing_mode = 'adaptive'` with
      `mixing_beta = 0.05`. The energy of a penalty or of a field is not in
      the total energy.
    - **No linear response of a noncollinear magnet.** The linear response of a
      noncollinear magnetic run gives an error.
    - **A comparison with `pw.x` needs `noncollinear_gga = 'kubler'`**, for a
      noncollinear magnetic run with a gradient functional. Our default there
      is `'grad_m'`.

??? note "All the limits of a magnetic run, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **Starting moments and occupations**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `occupations = 'fixed'` with two spin channels | You must give `tot_magnetization`, and it must be an integer | As in `pw.x`. |
    | `tot_magnetization` with any `nspin` other than 2 | Error | As in `pw.x`. A noncollinear run holds its total moment with `constrained_magnetization = 'total'` instead. |
    | An SCF or a relaxation with `nspin = 2` and no `starting_magnetization` | Error | As in `pw.x`. Nothing in the SCF breaks the spin symmetry by itself, and the run would converge to the unpolarized state. |
    | An explicit `starting_magnetization = 0.0`, a run with `tot_magnetization`, with a constraint or with `occupations = 'from_input'` | Works | |
    | `noncolin` with `angle1` or `angle2` and no `starting_magnetization` | Error | The angles then give the direction of a moment that has no length. |
    | A spinor run with no magnetization at all | Works | |
    | A `STARTING_MOMENTS` card with an $x$ or $y$ component | Needs `noncolin` | It also needs one row per atom. |
    | A spin spiral whose starting moments all lie along $z$, or are all zero | Error, also at $\mathbf q = 0$ | The spiral turns the moments about $z$, so such a run would converge to the ferromagnet at every $\mathbf q$. `angle1 = 90` puts the moments in the plane. |

    **Constraints with a penalty**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `'total'`, `'total direction'`, `'atomic direction'` or `'atomic texture'` without `noncolin = .true.` | Error | They need spinors. So `'total direction'` or `'atomic direction'` with `nspin = 2` gives an error, as in `pw.x`. |
    | `'atomic'` or `'atomic direction'` with no `starting_magnetization` and no `STARTING_MOMENTS` card | Error | The targets are built from them and would all be zero. |
    | Some `starting_magnetization` of 1 or more | The starting guess is as in `pw.x`, the target of `'atomic'` is not | `pw.x` then reads all of them in Bohr magnetons and divides each by the valence charge of its species. We do the same for the starting guess. For the target of `'atomic'` we keep the number you wrote, in Bohr magnetons, while `pw.x` divides it as well. So for iron with 16 valence electrons and `starting_magnetization(1) = 2`, we aim at 2 Bohr magnetons and `pw.x` at 0.125, and the code warns about it. |
    | `'atomic texture'` with a zero row in the `STARTING_MOMENTS` card | Error | A zero vector has no direction. |
    | `'atomic texture'` | Warning | It did not converge at any `lambda` we tried. For a texture you use `'atomic'` with the same card, scaled to the moment you expect. |

    **Constraints with a field: `'fsm'`, `'atomic fsm'` and `'atomic fsm direction'`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `'fsm'` with `lspinorb = .true.` | Works | With the default update `fsm_update = 'elk'`. |
    | `fsm_update = 'secant'` with `lspinorb = .true.` | Error | The secant updates each Cartesian component of the field from the same component of the moment, and spin-orbit coupling couples the components. |
    | `'atomic fsm direction'` with `lspinorb = .true.` | Works | With the default update `fsm_update = 'elk'`. With spin-orbit coupling you first check that the free run converges on your cell, and this is not enough, see the checks below. |
    | `'atomic fsm'` with `lspinorb = .true.` | Error | We could not check it. There you use `'atomic'`. |
    | `fsm_update = 'secant'` with `'atomic fsm direction'` and `lspinorb = .true.` | Error | We did not test it. |
    | The Newton solver with `'atomic fsm direction'` and `lspinorb = .true.` | Error | We did not test it. |
    | The three field schemes with `reducebf` below 1 | Error | |
    | The Newton solver (`scf_solver = 'newton-krylov'`) with these three schemes | Works | With the limits listed on the ground-state page. On a canted pair it needs about 60 steps, so give it `scf_solver_options={"max_iterations": 80}`. |
    | `'atomic fsm'` or `'atomic fsm direction'` without `noncolin = .true.` or without a `STARTING_MOMENTS` card | Error | They need both. |
    | `'atomic fsm'` or `'atomic fsm direction'` together with a `LOCAL_MAGNETIC_FIELDS` card | Error | They cannot be used together. |
    | `'atomic fsm direction'` when every row of the card is zero | Error | |
    | These two schemes with `fsm_update = 'elk'`, the default, and a mixer other than `mixing_mode = 'adaptive'` | Warning | The other mixers run away. `mixing_mode = 'adaptive'` with `mixing_beta = 0.05` is what Elk uses. |

    **Operations that swap the spins**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A collinear run, by default | The code drops the operations that reverse every moment | Such an operation is a symmetry only when combined with a swap of the two spin channels. `pw.x` drops them too, with `colin_mag = 1`. This gives the same result at the cost of more k-points. |
    | `use_spinflip = .true.` in `&control` | The code keeps them and swaps the channels | As `pw.x` does with the same keyword (`colin_mag = 2`). This saves k-points only in an altermagnet, where the two sublattices are related by a rotation and not by a translation or by inversion. |
    | Ultrasoft, PAW and DFT+U with `use_spinflip` | Works | |
    | The SCF, forces, stress, relaxation, bands, NSCF and DOS with `use_spinflip` | Works | The spin-resolved DOS is given as two equal halves of the total, which is exact for this group. |
    | Every other `Calculator` method with `use_spinflip` | Error | The functions behind these methods give the same error when you call them directly. |
    | `tot_magnetization`, a constrained moment or tetrahedra with `use_spinflip` | Error | |
    | Two sublattices of one element as one species | Write the moments per atom on one species | `pw.x` needs `symmetry_with_labels = .true.` for this. Here you write the moments per atom on one species with a `STARTING_MOMENTS` card, and labels are not implemented. |
    | A texture that you pass only in `starting_density` | It is averaged away | The symmetry group comes from the input and not from the density. The code warns when symmetrization changes such a starting density by more than $10^{-3}$ of its size. Give the texture as a `STARTING_MOMENTS` card, or set `nosym = .true.`. |

    **Site moments**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The site charges and the site moments | They sum to less than those of the cell | They are the moments in spheres that do not overlap, with a radius a little under half the distance to the nearest neighbour, divided by 1.2. |
    | The site moments of the SCF and of the relaxations | Reported | |
    | The site moments of the response calculations | Not reported | |

    **From one spin regime to another**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A collinear source promoted to a target whose atoms point along different axes, from `angle1` and `angle2` or from a `STARTING_MOMENTS` card | Error | One scalar magnetization cannot follow a helix. `magnetization='seed'` keeps the converged charge and takes the moment from the new starting moments. |
    | A noncollinear magnetization that does not lie along one axis, split back into two collinear channels | Error | `magnetization='seed'` keeps the converged charge and takes the moment from the new starting moments. |
    | `magnetization='carry'` when the source has no moment | Error | |
    | A noncollinear magnetization into a spiral, or out of one, when $\mathbf q$ is a reciprocal lattice vector of the cell, for example `spiral_q = (0, 0, 1)` or zero | Works | A spiral measures $m_x$ and $m_y$ in the frame that turns with $\mathbf q$. The code turns $m_x$ and $m_y$ by the angle $\mathbf q\cdot\mathbf r$, and the new run starts on its fixed point. |
    | The same for any other $\mathbf q$ | Error | The spiral repeats only in a supercell. |
    | A DFT+U state across this boundary | Error | |
    | A collinear source into a spiral | Works | |
    | A spiral from another spiral at any $\mathbf q$ | Works | |
    | A spiral into a collinear run (`nspin = 2`) | Error | Its moment turns from point to point. |
    | The kinetic energy density of a meta-GGA run across this boundary | The new run builds its own | |
    | A source with another cell, another grid or another number of electrons | Error | So a dataset with another `z_valence` gives an error. |
    | A source that was held by a field or a constraint that the new run does not have | Warning | The moment it carries is then the moment of the field. |
    | A value of `magnetization` other than `'auto'` on a run that continues nothing, on a resume from a checkpoint, which continues the same run, or beside a continued state that already says how the moment crosses | Error | |

    **The source-free field and the torque**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `nosource` with forces, stress, phonons, the elastic constants or any linear response | Error | The projection changes the potential and not the energy. |
    | The total energy of a `nosource` run | Warning | For the same reason it cannot be compared with that of a run without it. |
    | `nosource` with magnons | Error | Their kernel $B_{xc}/m$ is a scalar only while $\mathbf B_{xc}$ is parallel to $\mathbf m$. |
    | `nosource` in a collinear run, with a PAW dataset, on a spin spiral or in the ultracell | Error | |
    | `nosource` with a potential-only meta-GGA or with `noncollinear_gga = 'grad_m'` | Works | If you do not give `noncollinear_gga`, a `nosource` run uses `'kubler'`, so you have to ask for `'grad_m'`. |
    | The scaling of the spin part of the field, the other option of Elk | Not implemented | Elk calls `nosource` an experimental feature, and this holds here too. |
    | The linear response of a noncollinear magnetic run | Error | |
    | `get_exchange_torque()` under a meta-GGA | Works | It uses the kinetic energy density of the converged run. A call of the torque at another density must pass the kinetic energy density that belongs to it. |

??? note "What we checked, and the numbers"

    The checks of the field schemes apply a converged field again as a fixed
    field. If the scheme is right, the first iteration is then already
    self-consistent.

    | What we checked | How | Result |
    |---|---|---|
    | `'fsm'` with `lspinorb = .true.`, on bcc iron with a fully relativistic pseudopotential and a 2x2x2 k-mesh, with the target 1 Bohr magneton at 30 degrees from z | We took the final field and applied it as a fixed `B_field`, starting from the final density | The first iteration was already self-consistent (`dr2` = 1e-10), and the total energy agreed to 2e-10 Ry. |
    | The direction of that final field | | It is not parallel to the moment, because spin-orbit coupling adds a transverse part, and without this part the check fails. On this cell the transverse part is 1.5e-4 Ry. It depends on the k-mesh and the target, and on the three cells we tried it was between 3.7e-7 and 1.55e-4 Ry. |
    | The convergence of that run | `mixing_mode = 'adaptive'` and `mixing_beta = 0.05` | About 300 iterations. The gains `lambda` from 0.015 to 0.04 converged, and 0.01 did not. With the Anderson mixer (`mixing_beta = 0.3`) it did not converge, with or without spin-orbit coupling. These gains and iteration counts were measured on this one iron cell only. |
    | `'fsm'` on a norm-conserving nickel cell | | It did not converge, with or without spin-orbit coupling, so there the problem is the field search itself and not the coupling. |
    | `'atomic fsm direction'` with `lspinorb = .true.`, on two iron atoms in the cubic cell of bcc iron with `celldm(1) = 5.217`, with the same pseudopotential and k-mesh, and with the two directions 45 degrees apart | We applied the final field on each atom as a fixed `LOCAL_MAGNETIC_FIELDS` card, starting from the final density | The first iteration was already self-consistent (`dr2` = 1e-10), and the total energy agreed to 4e-9 Ry. The run took about 100 iterations. |
    | What spin-orbit coupling adds to these fields | The fields of the same run without the coupling | Spin-orbit coupling changes the field on each atom by 1.7e-5 Ry, and the fields of the same run without the coupling fail this check (`dr2` = 4e-9). On this cell the torque of spin-orbit coupling on the moments was small, 3e-8 Ry per radian. In the runs with `'atomic fsm'` below it was near 1e-4 Ry per radian, and there we did not test `'atomic fsm direction'`. |
    | The same pair with `celldm(1) = 5.42`, the lattice constant of the example above, with spin-orbit coupling | `mixing_mode = 'adaptive'` and `mixing_beta = 0.05` | It did not converge, with or without a constraint. So with spin-orbit coupling you first check that the free run converges on your cell. |
    | `get_relaxed_sublattice_angle` with spin-orbit coupling, tried once, on the pair with `celldm(1) = 5.217` started at 90 degrees | | Its first SCF did not converge in 400 iterations. The same 90-degree pair did not converge without spin-orbit coupling either, because the moments collapse, so this is a problem of that start and not of the coupling. |
    | The same relaxation started from the pair 45 degrees apart | The run without the coupling | The relaxation ran three steps with spin-orbit coupling. The torques agreed with the run without the coupling to 0.2%. In both runs the energy difference over the first 10 degrees agreed with the torque to 2.8%, so on this cell the torque formula is good to a few percent with or without the coupling. |
    | `'atomic fsm'` with `lspinorb = .true.`, on the same pair with the targets 1.0 and 1.4 Bohr magnetons | The run without the coupling | It did not converge in 700 iterations with spin-orbit coupling, while it converged in 308 iterations without it. With the targets 1.5 and 1.8 Bohr magnetons it also did not converge. |
    | `use_spinflip` on a rutile test cell | The run without it, and `pw.x` | The group goes from 8 to 16 operations and the 3x3x2 grid from 4 to 3 points per spin, as in `pw.x`, and the energy is the same to 4e-15 Ry. |
    | `nosource` on a chain of four hydrogen atoms with PBE, with the starting moments turned | `'grad_m'` against `'kubler'` | `'grad_m'` took 62 iterations and ended with the moments up, up, down, down. `'kubler'` took 371 iterations and ended almost nonmagnetic, with 0.015 to 0.033 per atom against 0.13 to 0.24. |

## Things to try

- **Start nickel from another moment.** Change the moment of the atom in
  `nickel` from `0.7` to `0.1`, and then to `2.0`, and run the SCF again. Does
  it end at the same 0.728 $\mu_B$? Is the moment a property of the start or of
  the crystal?
- **Stretch the hydrogen chain.** Change `c=20.0 * bohr` to `c=28.0 * bohr` in
  `helix`, so that the atoms are 7 bohr apart, and run the helix and the
  antiferromagnet again. The exchange between the atoms is now weaker. Is the
  antiferromagnet still 8.4 mRy below the helix, and how close are the site
  moments to 1 $\mu_B$?

The notebooks for this page are
[07, spin polarization](https://github.com/joselado/defuqumat/blob/master/notebooks/07_spin_polarization.ipynb),
[11, noncollinear magnetism and fields](https://github.com/joselado/defuqumat/blob/master/notebooks/11_noncollinear_magnetism_and_fields.ipynb),
[43, magnetic textures](https://github.com/joselado/defuqumat/blob/master/notebooks/43_magnetic_textures.ipynb)
and
[18, continuing a calculation](https://github.com/joselado/defuqumat/blob/master/notebooks/18_continuing_a_calculation.ipynb).
