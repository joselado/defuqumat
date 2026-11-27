# Collinear and noncollinear magnetism

In this page we compute magnetic ground states. We start with a collinear magnet
with two spin channels, then we compute a noncollinear texture with a moment on
each atom, and finally we see how to go from one regime to the other.

## Two spin channels

We start with the simplest case, a collinear magnet. With `nspin = 2` the density
has two parts, $n_\uparrow$ and $n_\downarrow$, and the moment is the integral of
their difference:

$$
n_\sigma(\mathbf r) = \sum_{n\mathbf k} f_{n\mathbf k\sigma}\,
   |\psi_{n\mathbf k\sigma}(\mathbf r)|^2,
\qquad
M = \int \big(n_\uparrow - n_\downarrow\big)\, d\mathbf r .
$$

The two channels see different exchange-correlation potentials,
$v_{xc}^\sigma = \delta E_{xc}/\delta n_\sigma$, so the bands of the two channels
come out at different energies. This shift is the exchange splitting, and it is
the whole of band magnetism. There is one Fermi level for both channels, unless
`tot_magnetization` fixes the moment. `starting_magnetization` only seeds the
first density, with a value between $-1$ and 1 for each species, and the moment
is a result of the SCF. The moment per cell is what a magnetometer measures, and
neutron diffraction and XMCD see the moment on each atom. Here we take nickel:

```python
import numpy as np
from defuqumat import Calculator

nickel = Calculator.from_file("docs/figures/magnetism_nickel_dos/ni.in",
                              pseudo_dir="tests/data/pseudo")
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
the moment, 0.728 $\mu_B$, against a measured 0.61 $\mu_B$. This is the Stoner
picture of a band magnet. In the DOS on the right, the minority channel is drawn
to the left. The broad band that starts at $-9.6$ eV at $\Gamma$ is the $4s$
band. Its exchange splitting there is 0.06 eV, because the moment sits in the $d$
shell.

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
$-0.019\,\mu_B$ of the Löwdin balance above. These small numbers come from the $4\times4\times4$ mesh of the SCF, and
we did not converge them in the k-mesh.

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
altermagnets. We take a rutile toy: hydrogen on the two cation sites with
opposite moments, and hydrogen on the four ligand sites. The two cation sites
are related by a four-fold rotation followed by a half translation.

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
rotated point the two values are exchanged. Note that the moments are written
per atom on one species. `pw.x` needs two species and
`symmetry_with_labels = .true.` for the same group, and labels are not
implemented here.

## Noncollinear magnetism

We now let the moments point in any direction. With `noncolin = .true.` the
wavefunctions are two-component spinors, and the magnetization is a vector field:

$$
\mathbf m(\mathbf r) = \sum_{n\mathbf k} f_{n\mathbf k}\,
   \psi^{\dagger}_{n\mathbf k}(\mathbf r)\,\boldsymbol\sigma\,\psi_{n\mathbf k}(\mathbf r) .
$$

Without spin-orbit coupling the energy does not depend on the direction of all
moments together, only on their angles to each other. We give the direction of the
starting moment of a species with `angle1` (from $z$) and `angle2` (from $x$), as
in `pw.x`. To give each atom its own direction, you add a `STARTING_MOMENTS` card
with one row $(m_x, m_y, m_z)$ per atom. Here we take four hydrogen atoms in a
chain, with moments 90 degrees apart in the plane across the chain:

```python
helix = Calculator.from_file("docs/figures/magnetism_texture/h4-helix.in",
                             pseudo_dir="tests/data/pseudo")
scf = helix.get_scf()
print(np.round(scf.site_moments, 4))      # mu_B, one row per atom
print(f"cell: {np.round(scf.magnetization_vector, 5)}")
```

```
[[ 0.4681  0.      0.    ]
 [ 0.      0.4681 -0.    ]
 [-0.4681 -0.     -0.    ]
 [ 0.     -0.4681  0.    ]]
cell: [ 0. -0. -0.]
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
calculator with another set of starting moments, with no new input file, and the
new run starts from these moments and not from the old density:

```python
afm = helix.with_moments([[0, 0, 0.6], [0, 0, -0.6]] * 2)
scf = afm.get_scf()
print(np.round(scf.site_moments, 4))
print(f"energy against the helix {scf.total_energy - helix.get_scf().total_energy:+.6f} Ry")
```

```
[[-0.      0.      0.6007]
 [ 0.     -0.     -0.6007]
 [ 0.     -0.      0.6007]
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
`STARTING_MOMENTS` card. Each adds a penalty with the weight `lambda`:

$$
E_{\rm pen} = \lambda \sum_I \big(\mathbf m_I - \mathbf m^{\rm fix}_I\big)^2 .
$$

A penalty still pushes at convergence, so the moment ends a bit away from its
target. `'atomic fsm'` instead adjusts a field on each atom until the moment is
exactly at its target, as in Elk. `'fsm'` does this for the moment of the cell, and `'atomic fsm direction'` does the same for the
direction only. The field that does this is then a result, and it is the
torque that the texture costs. How far each atom is from its target is in
`scf.site_residuals`, one number per atom, in degrees for a direction and in
$\mu_B$ for a moment. For a fixed external field you use the `B_field`
of `pw.x`, or a field on each atom with a `LOCAL_MAGNETIC_FIELDS` card. The energy
of a penalty or of a field is not part of the total energy, and the code prints it
apart, as in `pw.x` and Elk. With `'atomic fsm direction'` a zero row of the card
leaves its atom free, with no field and outside the test of convergence, as Elk
leaves an atom that is not in its `mommtfix` list. This is for a ligand with a
small moment, which has no direction of its own to hold. The per-atom field needs
the mixer of Elk, `mixing_mode='adaptive'` with `mixing_beta=0.05`. With the
default Anderson mixer it runs away, and the code warns.

## The angle between two sublattices

A free SCF turns the angle between two magnetic sublattices very slowly, because
the energy depends on it only through the exchange between them. So we make the
angle a coordinate. At each angle we hold the directions with
`'atomic fsm direction'`, and we read the derivative of the energy off the fields
that hold them:

$$
\frac{dE}{d\phi} = \sum_{i\ {\rm turned}} \mathbf n\cdot\big(\mathbf m_i \times \mathbf B_i\big),
$$

with $\mathbf n$ the rotation axis. This holds because the reported energy leaves
out the energy of the holding field. On the canted iron pair it agrees with a
finite difference of two runs 2 degrees apart to 0.4%. `get_relaxed_sublattice_angle`
then turns the chosen atoms until this torque is zero. Each step is one SCF, which
starts from the previous one. Here we start the pair of `fe2-canted-nosoc.in` at 90
degrees and turn atom 2 about $z$:

```python
text = open("tests/data/qe/fe2-canted-nosoc.in").read().replace(
    "    nosym = .true.\n",
    "    nosym = .true.\n    constrained_magnetization = 'atomic fsm direction'\n"
    "    lambda = 0.02\n") + "STARTING_MOMENTS\n  1.868 0 0\n  0 1.868 0\n"
pair = Calculator.from_text(text, pseudo_dir="tests/data/pseudo", announce=False)
relaxed = pair.get_relaxed_sublattice_angle([1], axis=(0, 0, 1), step=np.radians(20))
for phi, energy, torque in relaxed.history:
    print(f"phi = {np.degrees(phi):8.3f} deg   E = {energy:.8f} Ry   dE/dphi = {torque:+.6f}")
print("moments", np.round(np.linalg.norm(relaxed.result.site_moments, axis=1), 3))
```

```
phi =    0.000 deg   E = -111.14449268 Ry   dE/dphi = +0.063189
phi =  -20.000 deg   E = -111.16566015 Ry   dE/dphi = +0.058701
phi =  -60.000 deg   E = -111.18319432 Ry   dE/dphi = +0.020606
phi =  -81.636 deg   E = -111.18425452 Ry   dE/dphi = +0.005310
phi =  -89.147 deg   E = -111.18431954 Ry   dE/dphi = +0.000536
phi =  -89.990 deg   E = -111.18432016 Ry   dE/dphi = +0.000009
moments [2.577 1.339]
```

Without spin-orbit coupling iron is a ferromagnet, so atom 2 turns back onto
atom 1, and the run finds this in six SCF runs. Note the lengths. The scheme fixes
only directions, and along the way the two moments went to 2.58 and 1.34 $\mu_B$.
This is another solution, 7.5 mRy above the free ferromagnet with 1.868 $\mu_B$ on
each atom. So the angle is right, but the energy belongs to that other state, and
you should look at the lengths along with the angle. The defaults are the mixer of
Elk and `conv_thr = 1e-9`, and a step whose SCF does not converge stops the
search with an error. Fitting $E(\mathbf q, \phi)$ of a spiral on two
sublattices to a Heisenberg model is `sublattice_exchange`, see the page on spin
spirals.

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
we see in the page about anisotropy. From an unpolarized run to a collinear one,
the code seeds the moment, because nothing in the SCF breaks the spin symmetry by
itself. Without a seed, the run would stay unpolarized and still report
convergence.

The argument `magnetization` of `with_spin` and `with_moments` says how the
moment of the old run crosses into the new one. `'auto'`, the default of
`with_spin`, carries the old moment where there is one and seeds
`starting_magnetization` where there is none. `'seed'`, the default of
`with_moments`, keeps the converged charge and takes the moment from the new
starting moments. `'carry'` always carries the old moment, and `'none'` starts
unpolarized.

## The source-free exchange-correlation field

Let us now ask what turns a moment. A local functional builds the
exchange-correlation field $\mathbf B_{xc}(\mathbf r)$ along $\mathbf m(\mathbf r)$
at every point, so the torque
$\boldsymbol\tau = \int \mathbf m\times\mathbf B_{xc}\, d\mathbf r$ is zero at
every density, converged or not. A magnetic field in nature has no sources, and
`nosource = .true.` in `&system` makes the exchange-correlation field obey that,
as in Elk. We remove the longitudinal part of $\mathbf B_{xc}$, the part with a
divergence, and the field is then no longer parallel to $\mathbf m$. We compute
the torque with `calc.get_exchange_torque()`. Its `sites` hold one torque vector per
atom. Its `parallel_fraction` is 1 when the field is parallel to the moment by
construction. This is the case for a local functional, and for a gradient or meta-GGA
functional with `noncollinear_gga = 'kubler'`. So a zero torque can be told from a field
that cannot turn the moment. With `nosource`, or with `noncollinear_gga = 'grad_m'`, the
field has a part across the moment and the torque can be nonzero. A meta-GGA such as
TB09 needs the kinetic energy density of the states, and the torque takes it from the
converged run.
Without spin-orbit coupling the total torque of the cell is zero by symmetry, so
what we read is the torque on each site.

!!! note "Limits"
    With `occupations = 'fixed'` and two spin channels, you must give
    `tot_magnetization`, and it must be an integer, as in `pw.x`.
    `tot_magnetization` with any `nspin` other than 2 gives an error, as in
    `pw.x`. A noncollinear run holds its total moment with
    `constrained_magnetization = 'total'` instead. An SCF or a relaxation with
    `nspin = 2` and no `starting_magnetization` gives an error, as in `pw.x`,
    because nothing in the SCF breaks the spin symmetry by itself and the run
    would converge to the unpolarized state. An explicit
    `starting_magnetization = 0.0` is accepted, and so is a run with
    `tot_magnetization`, with a constraint or with `occupations = 'from_input'`.

    `noncolin` with `angle1` or `angle2` and no `starting_magnetization` gives an
    error, because the angles then give the direction of a moment that has no
    length. A spinor run with no magnetization at all is still allowed.
    `STARTING_MOMENTS` needs `noncolin` for any $x$ or $y$ component, and it
    needs one row per atom.

    `'total'`, `'total direction'`, `'atomic direction'` and `'atomic texture'`
    need `noncolin = .true.`, so `'total direction'` or `'atomic direction'` with
    `nspin = 2` gives an error, as in `pw.x`. `'atomic'` and `'atomic direction'`
    need some `starting_magnetization` or a `STARTING_MOMENTS` card, because the
    targets are built from them and would all be zero otherwise. If any
    `starting_magnetization` is 1 or more, `pw.x` reads all of them in Bohr
    magnetons and divides each by the valence charge of its species. We do the
    same for the starting guess. The target of `'atomic'` is different: we keep
    the number you wrote, in Bohr magnetons, while `pw.x` divides it as well. So
    for iron with 16 valence electrons and `starting_magnetization(1) = 2`, we
    aim at 2 Bohr magnetons and `pw.x` at 0.125, and the code warns about it.
    `'atomic texture'` needs a `STARTING_MOMENTS` card with no zero row, because
    a zero vector has no direction. The code also warns that
    `'atomic texture'` did not converge at any `lambda` we tried, so for a texture
    you use `'atomic'` with the same card, scaled to the moment you expect.

    The field scheme `'fsm'` also runs with `lspinorb = .true.`, with the
    default update `fsm_update = 'elk'`. We checked it on bcc iron with a fully
    relativistic pseudopotential and a 2x2x2 k-mesh, with the target 1 Bohr
    magneton at 30 degrees from z. We took the final field and applied it as a
    fixed `B_field`, starting from the final density. The first iteration was
    then already self-consistent (`dr2` = 1e-10), and the total energy agreed to
    2e-10 Ry. The final field is not parallel to the moment, because spin-orbit
    coupling adds a transverse part, and without this part the check fails. On
    this cell the transverse part is 1.5e-4 Ry. It depends on the k-mesh and the
    target, and on the three cells we tried it was between 3.7e-7 and 1.55e-4 Ry.
    The run took about 300 iterations with `mixing_mode = 'adaptive'` and
    `mixing_beta = 0.05`. The gains `lambda` from 0.015 to 0.04 converged, and
    0.01 did not. With the Anderson mixer (`mixing_beta = 0.3`) it did not
    converge, with or without spin-orbit coupling. These gains and iteration
    counts were measured on this one iron cell only. On a norm-conserving nickel
    cell `'fsm'` did not converge, with or without spin-orbit coupling, so there
    the problem is the field search itself and not the coupling.
    `fsm_update = 'secant'` with `lspinorb = .true.` gives an error, because the
    secant updates each Cartesian component of the field from the same
    component of the moment, and spin-orbit coupling couples the components.
    `'atomic fsm direction'` also runs with `lspinorb = .true.`, with the
    default update `fsm_update = 'elk'`. We checked it on two iron atoms in the
    cubic cell of bcc iron with `celldm(1) = 5.217`, with the same
    pseudopotential and k-mesh, and with the two directions 45 degrees apart. We
    applied the final field on each atom as a fixed `LOCAL_MAGNETIC_FIELDS` card,
    starting from the final density. The first iteration was then already
    self-consistent (`dr2` = 1e-10), and the total energy agreed to 4e-9 Ry.
    Spin-orbit coupling changes the field on each atom by 1.7e-5 Ry, and the
    fields of the same run without the coupling fail this check (`dr2` = 4e-9).
    The run took about 100 iterations. On this cell the torque of spin-orbit
    coupling on the moments was small, 3e-8 Ry per radian. In the runs with
    `'atomic fsm'` below it was near 1e-4 Ry per radian, and there we did not
    test `'atomic fsm direction'`. With `celldm(1) = 5.42`, the lattice
    constant of the example above, the same pair with spin-orbit coupling did
    not converge with `mixing_mode = 'adaptive'` and `mixing_beta = 0.05`, with
    or without a constraint. So with spin-orbit coupling you first check that the
    free run converges on your cell. This is not enough, though. We tried
    `get_relaxed_sublattice_angle` once with spin-orbit coupling, on the pair
    with `celldm(1) = 5.217` started at 90 degrees, and its first SCF did not
    converge in 400 iterations. The same 90-degree pair did not converge without
    spin-orbit coupling either, because the moments collapse, so this is a
    problem of that start and not of the coupling. Started from the pair 45
    degrees apart, the relaxation ran three steps with spin-orbit coupling. The
    torques agreed with the run without the coupling to 0.2%. In both runs the
    energy difference over the first 10 degrees agreed with the torque to 2.8%,
    so on this cell the torque formula is good to a few percent with or without
    the coupling. `'atomic fsm'` with
    `lspinorb = .true.` still gives an error, because we could not check it. On
    the same pair with the targets 1.0 and 1.4 Bohr magnetons it did not converge
    in 700 iterations with spin-orbit coupling, while it converged in 308
    iterations without it. With the targets 1.5 and 1.8 Bohr magnetons it also
    did not converge. There you use `'atomic'`. With `lspinorb = .true.`,
    `fsm_update = 'secant'` with `'atomic fsm direction'` gives an error,
    because we did not test it, and so does the Newton solver with this scheme.
    The three field schemes with `reducebf` below 1 also give an
    error. The Newton solver (`scf_solver = 'newton-krylov'`) runs with these
    three schemes, with the limits listed on the ground-state page. On a canted
    pair it needs about 60 steps, so give it
    `scf_solver_options={"max_iterations": 80}`. `'atomic fsm'` and `'atomic fsm
    direction'` need `noncolin = .true.` and a `STARTING_MOMENTS` card, and they
    cannot be used together with a `LOCAL_MAGNETIC_FIELDS` card. `'atomic fsm
    direction'` gives an error when every row of the card is zero. With these two
    schemes and `fsm_update = 'elk'`, the default, the code warns unless
    `mixing_mode = 'adaptive'`, because the other mixers run away. `mixing_mode
    = 'adaptive'` with `mixing_beta = 0.05` is what Elk uses.

    In a collinear run, a symmetry operation that reverses every moment is a
    symmetry only when combined with a swap of the two spin channels. By default
    the code drops these operations, as `pw.x` does with `colin_mag = 1`. This
    gives the same result at the cost of more k-points. With `use_spinflip =
    .true.` in `&control` the code keeps them and swaps the channels, as `pw.x`
    does with the same keyword (`colin_mag = 2`). This saves k-points only in an
    altermagnet, where the two sublattices are related by a rotation and not by a
    translation or by inversion. On a rutile test cell the group goes from 8 to
    16 operations and the 3x3x2 grid from 4 to 3 points per spin, as in `pw.x`,
    and the energy is the same to 4e-15 Ry. Ultrasoft, PAW and DFT+U run in this
    mode. The SCF, forces, stress, relaxation, bands, NSCF and DOS are available.
    The spin-resolved DOS is given as two equal halves of the total, which is
    exact for this group. Every other `Calculator` method gives an error, and so
    do `tot_magnetization`, a constrained moment and tetrahedra. The functions
    behind these methods give the same error when you call them directly.
    `pw.x` needs
    `symmetry_with_labels = .true.` to see the two sublattices of one element as
    one species. Here you write the moments per atom on one species with a
    `STARTING_MOMENTS` card, and labels are not implemented. The symmetry group comes from the input and not from
    the density, so a texture that you pass only in `starting_density` is
    averaged away. The code warns when symmetrization changes such a starting
    density by more than $10^{-3}$ of its size. Give the texture as a
    `STARTING_MOMENTS` card, or set `nosym = .true.`.

    The site moments are the moments in spheres that do not overlap, with a
    radius a little under half the distance to the nearest neighbour, divided by
    1.2. So the site charges and the site moments sum to less than those of the
    cell. The SCF and the relaxations report them, and the response calculations
    do not.

    A collinear source cannot be promoted to a target whose atoms point along
    different axes, from `angle1` and `angle2` or from a `STARTING_MOMENTS` card,
    because one scalar magnetization cannot follow a helix. A noncollinear
    magnetization that does not lie along one axis cannot be split back into two
    collinear channels. In both cases `magnetization='seed'` keeps the converged
    charge and takes the moment from the new starting moments.
    `magnetization='carry'` gives an error when the source has no moment. A
    spiral measures $m_x$ and $m_y$ in the frame that turns with $\mathbf q$. So
    a noncollinear magnetization crosses into a spiral, or out of one, only when
    $\mathbf q$ is a reciprocal lattice vector of the cell, for example
    `spiral_q = (0, 0, 1)` or zero. Then the code turns $m_x$ and $m_y$ by the
    angle $\mathbf q\cdot\mathbf r$, and the new run starts on its fixed point.
    For any other $\mathbf q$ the spiral repeats only in a supercell, so it gives
    an error. A DFT+U state does not cross this boundary. A collinear source does
    cross, and a spiral continues from another spiral at any $\mathbf q$. A
    spiral does not continue into a collinear run (`nspin = 2`), because its
    moment turns from point to point. The kinetic energy density of a meta-GGA
    run does not cross this boundary, so the new run builds its own.

    The source of a continuation must have the same
    cell, the same grid and the same number of electrons, so a dataset with
    another `z_valence` gives an error. The code warns when the source was held
    by a field or a constraint that the new run does not have, because the moment
    it carries is then the moment of the field. A value of `magnetization` other
    than `'auto'` gives an error on a run that continues nothing, on a resume
    from a checkpoint, which continues the same run, and beside a continued state
    that already says how the moment crosses.

    A spin spiral whose starting moments all lie along $z$, or are all zero,
    gives an error, also at $\mathbf q = 0$. The spiral turns the moments about
    $z$, so such a run would converge to the ferromagnet at every $\mathbf q$.
    `angle1 = 90` puts the moments in the plane.

    `nosource` gives an error for forces, stress, phonons, the elastic constants
    and all the linear response, because the projection changes the potential
    and not the energy. For the same reason the code warns that the total energy
    of a `nosource` run cannot be compared with that of a run without it. The
    magnons give an error, because their kernel $B_{xc}/m$ is a scalar only while
    $\mathbf B_{xc}$ is parallel to $\mathbf m$. `nosource` also gives an error
    in a collinear run, with a PAW dataset, on a spin spiral and in the
    ultracell. It works with a potential-only meta-GGA and with
    `noncollinear_gga = 'grad_m'`. If you do not give `noncollinear_gga`, a
    `nosource` run uses `'kubler'`, so you have to ask for `'grad_m'`. We tried
    a chain of four hydrogen atoms with PBE, with the starting moments turned.
    `'grad_m'` took 62 iterations and ended with the moments up, up, down, down.
    `'kubler'` took 371 iterations and ended almost nonmagnetic, with 0.015 to
    0.033 per atom against 0.13 to 0.24. Elk calls `nosource` an experimental feature,
    and this holds here too. The scaling of the spin part of the field, the other option of Elk,
    is not implemented.

    The noncollinear linear response gives an error.

    `get_exchange_torque()` under a meta-GGA uses the kinetic energy density of
    the converged run. A call of the torque at another density must pass the
    kinetic energy density that belongs to it.

The notebooks for this page are
[07, spin polarization](https://github.com/joselado/defuqumat/blob/master/notebooks/07_spin_polarization.ipynb),
[11, noncollinear magnetism and fields](https://github.com/joselado/defuqumat/blob/master/notebooks/11_noncollinear_magnetism_and_fields.ipynb),
[43, magnetic textures](https://github.com/joselado/defuqumat/blob/master/notebooks/43_magnetic_textures.ipynb)
and
[18, continuing a calculation](https://github.com/joselado/defuqumat/blob/master/notebooks/18_continuing_a_calculation.ipynb).
