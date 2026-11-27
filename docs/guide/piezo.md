# Strain and polarization couplings

What happens to the charge of a crystal when we deform it? In some crystals a
strain creates an electric polarization, and this is the piezoelectric effect,
the effect that a quartz oscillator and an ultrasound probe use. In this page we
first see why this needs a crystal without an inversion centre. Then we compute
the piezoelectric tensor of AlAs and its convergence with the k-mesh, the
elasto-optic and electrostriction tensors of silicon, which say how a strain
changes the dielectric response, and the magnetoelectric tensor, the
polarization that a magnetic field creates.

| | In short |
|---|---|
| **What we compute** | The clamped-ion piezoelectric tensor $e_{k,ij}$, the elasto-optic tensor $p_{ijkl}$ and the electrostriction tensors $m$ and $q$, and the spin part of the magnetoelectric tensor $\alpha_{ij}$ |
| **What measures it** | The charge on a strained crystal, or its strain in a field, gives $e$. Brillouin scattering and acousto-optic diffraction give $p$. The charge that appears in a magnetic field gives $\alpha$. |
| **Where it appears** | Quartz, the nitrides AlN and GaN, the ceramic PZT, zincblende semiconductors (GaAs, AlAs), one layer of MoS$_2$. For $\alpha$, the antiferromagnet Cr$_2$O$_3$. |
| **The calls** | `calc.get_piezoelectric_tensor()`, `calc.get_piezoelectric_kmesh_ladder()`, `calc.get_electrostriction()`, `calc.get_magnetoelectric_tensor()` |

## Why does a strain create a dipole?

Let us take one atom and its neighbours, in a plane. Each bond holds some
electron charge between the two atoms, so each bond is a small dipole. In the
crystal at rest these dipoles add up to zero around every atom. We now stretch
the crystal along $x$. A uniform strain moves every position in proportion to
its distance from the origin, so the bonds along $x$ get longer and the others
change less.

In the simplest case the atom has four neighbours, on a square. Then every bond
has a partner on the opposite side, the two change in the same way, and their
dipoles still cancel. This is what an inversion centre does. Now let us give the
atom three neighbours, at 120 degrees. The bond along $x$ has no partner. It
gets longer than the two others, the electrons of the three bonds are not
shared in the same way any more, and the three dipoles do not cancel. The cell
now has a dipole along $x$ that is linear in the strain.

![Sketch: an atom with four neighbours and an inversion centre, and an atom with three neighbours, under a stretch along x.](img/piezo_sketch_bonds.png#only-light)
![Sketch: an atom with four neighbours and an inversion centre, and an atom with three neighbours, under a stretch along x.](img/piezo_sketch_bonds-dark.png#only-dark)

The sketch shows a stretch of 25 per cent along $x$. The open circles are the
positions before the strain, and the numbers are the lengths of the bonds. In
the left panel the bonds are 1.25, 1.00, 1.25 and 1.00, equal in opposite
pairs. In the middle panel they are 1.25, 1.07 and 1.07, and the atom is held
at the place that the uniform strain gives it. The electrons respond to the
unequal bonds, and this is the clamped-ion term. In the right panel the atom is
free. Here we put a spring along each bond, and the atom moves by $u$ towards
the neighbour of the long bond until the forces cancel, so the bonds are 1.16,
1.12 and 1.12. The atom carries its Born charge $Z^*$, so this displacement adds
a second dipole, $Z^* u$, which is the internal-strain term.

??? example "Code of this figure (docs/figures/piezo_sketch_bonds/)"

    ```python title="plot.py"
    --8<-- "piezo_sketch_bonds/plot.py"
    ```

A polarization created by a strain is what is called the piezoelectric effect.
The sum of the two terms is what an experiment measures. The code computes the
first one, and in zincblende crystals the second one almost cancels it, as the
Limits say. The same argument about symmetry holds for the other couplings of
this page:

| Coupling | The response | Zero when |
|---|---|---|
| Piezoelectric tensor $e$ | Polarization, linear in the strain | The crystal has an inversion centre |
| Electrostriction $m$, $q$ and the elasto-optic tensor $p$ | Stress, quadratic in the field, and the change of $\varepsilon^{-1}$ with the strain | Never. Every insulator has them. |
| Magnetoelectric tensor $\alpha$ | Polarization, linear in the magnetic field | The crystal has an inversion centre, or time reversal is a symmetry |

## Where it appears

- **Quartz.** $\alpha$-quartz has no inversion centre, and its piezoelectric
  constant $d_{11}$ is about 2.3 pC/N. A quartz plate rings at a very stable
  frequency when a voltage drives it, and this is the clock of a watch and of a
  computer.
- **Ferroelectric ceramics.** Lead zirconate titanate (PZT) has constants of
  several hundred pC/N, about a hundred times those of quartz. It is the
  material of ultrasound probes, of actuators and of the scanners that move the
  tip of a scanning tunnelling microscope.
- **Wurtzite crystals.** AlN, GaN and ZnO are polar, with one polar axis and
  three piezoelectric constants, $e_{33}$, $e_{31}$ and $e_{15}$.
  A thin film of AlN is the resonator in the radio filters of a mobile phone.
  In a strained nitride quantum well the piezoelectric field separates the
  electrons from the holes, and the light that the well emits moves to the red.
- **Zincblende semiconductors.** GaAs and AlAs have one constant, $e_{14}$,
  which is about $-0.16$ C/m$^2$ in GaAs. Only a shear strain creates a
  polarization there, as we compute below.
- **Two-dimensional crystals.** One layer of MoS$_2$ has no inversion centre
  and is piezoelectric. Two layers have an inversion centre between them, and
  the effect is gone.

The elasto-optic tensor is what makes sound scatter light, in Brillouin
scattering and in an acousto-optic modulator. The magnetoelectric effect was
first measured in Cr$_2$O$_3$, an antiferromagnet whose magnetic order breaks
both inversion and time reversal.

## The piezoelectric tensor

We start with the simplest coupling, which is linear in both the strain and the
field. The piezoelectric tensor is the polarization that a strain creates, at
zero field:

$$
e_{k,ij} = \frac{\partial P_k}{\partial \varepsilon_{ij}}
         = \frac{\partial \sigma_{ij}}{\partial \mathcal E_k}
         = -\frac{1}{\Omega}\,\frac{\partial^2 E}{\partial \varepsilon_{ij}\,\partial \mathcal E_k} .
$$

The first two forms are the same number, because a mixed second derivative of
the energy does not depend on the order, meaning that the polarization a strain
creates is also the stress a field creates. This holds with the stress of
`pw.x`, $\sigma_{ij} = -(1/\Omega)\,\partial E/\partial\varepsilon_{ij}$, which is
positive under compression and is the stress the code reports. With the stress
that is positive under tension, the second form has a minus sign. This is what a
piezoelectric sensor reads as a voltage, and what a piezoelectric actuator uses
in reverse. A tensor with three Cartesian labels is zero in every crystal with an inversion centre,
so silicon has none, and AlAs, the same lattice with two different atoms on the
two sublattices, has one. We compute it with `calc.get_piezoelectric_tensor()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.575 * bohr              # the cube edge of AlAs

alas = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Al", (0, 0, 0)), ("As", (a / 4, a / 4, a / 4))],
    pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
    pseudo_dir="tests/data/pseudo", ecut=10.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
piezo = alas.get_piezoelectric_tensor()
print(np.round(piezo.voigt, 4))     # C/m^2, columns xx yy zz yz xz xy
print(f"e14 = {piezo.e14:.4f} C/m^2 from {piezo.nk} k-points, grid {piezo.grid}")
```

```
[[ 0.     -0.     -0.     -0.7636  0.     -0.    ]
 [-0.     -0.     -0.      0.     -0.7636  0.    ]
 [ 0.     -0.     -0.      0.      0.     -0.7636]]
e14 = -0.7636 C/m^2 from 8 k-points, grid (4, 4, 4)
```

`piezo.voigt` is the tensor as a 3 by 6 table, with one row for each direction
of the polarization and one column for each strain, in the Voigt order xx, yy,
zz, yz, xz, xy, and `piezo.e` is the same tensor with three Cartesian labels, in
$e/\text{bohr}^2$. We see that only three entries are not zero, $e_{14} = e_{25}
= e_{36} = -0.7636$ C/m$^2$, which is what the point group $\bar 4 3m$ of
zincblende allows, so a cubic crystal of this class has one piezoelectric
constant and `piezo.e14` is that number. A shear strain in the $yz$ plane
creates a polarization along $x$, and an axial strain creates none. The 64
points of the $4\times4\times4$ mesh are reduced to 8 by the symmetry of the
crystal, and the code also prints a warning on stderr, because nothing in this
calculation says whether 64 points are enough. We come back to this question
in the next section.

The arsenic atom is given in angstrom, a quarter of the cube diagonal away from
the aluminium atom. In crystal coordinates of the fcc vectors of `pw.x` the
point $(\tfrac14, \tfrac14, \tfrac14)$ is another place. It gives the mirror
image of this crystal, and a mirror changes the sign of $e_{14}$. So the sign of
a piezoelectric constant has a meaning only together with the positions of the
two atoms.

Silicon is the same lattice with an inversion centre, and we check that its
tensor is zero:

```python
def silicon_cell(kmesh):
    return Calculator.from_keywords(
        lattice="fcc", a=10.20 * bohr,
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
        pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=12.0 * RY_TO_EV, kmesh=kmesh,
        qe={"electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})

silicon = silicon_cell((4, 4, 4))
e_si = silicon.get_piezoelectric_tensor()
print(f"largest component in silicon: {np.abs(e_si.voigt).max():.1e} C/m^2")
```

```
largest component in silicon: 6.5e-24 C/m^2
```

On the reduced mesh the code symmetrizes the tensor with the point group of the
crystal, so here this zero is also imposed by the symmetrization, meaning that
it is a statement about the symmetry and not a test of the calculation. On a
full mesh with `nosym` nothing imposes it, and there the size of the residue
says how precise the field response is.

## The k-mesh of the piezoelectric tensor

How many k-points does the piezoelectric tensor need? The response to a field
contains the derivative of the states in $\mathbf k$, which changes faster
across the zone than the states do, so it needs a denser mesh than the ground
state does. Nothing inside one calculation can see this, so the way we
check it is by running the whole calculation again on a ladder of meshes and
looking at how much the last step moved the tensor. We compute it with
`calc.get_piezoelectric_kmesh_ladder()`:

```python
ladder = alas.get_piezoelectric_kmesh_ladder(meshes=(4, 6, 8), method="zstar_eu")
print(ladder.nk)                    # k-points of each rung, after symmetry
print(np.round(ladder.e14, 4))      # C/m^2
print(f"last step {ladder.drift:.3f}, settled: {ladder.settled}")
```

```
(8, 16, 29)
[-0.7636 -0.6874 -0.6729]
last step 0.022, settled: False
```

Each rung is an unshifted $n\times n\times n$ mesh with a new ground state and a
new field response, and no rung starts from the one below it, so each number is
a calculation of its own. `ladder.steps` is the change of the whole tensor
across each step, relative to its largest component, `ladder.drift` is the last
of them, and `ladder.settled` says whether it is below 1 per cent. We see that
$e_{14}$ moves by 11 per cent from $4^3$ to $6^3$ and by 2.2 per cent from
$6^3$ to $8^3$, so the $4^3$ mesh of the first section is far from converged
for this quantity, and you should converge the mesh on $e_{14}$ itself rather
than on the total energy. The option
`method="zstar_eu"` gives the same tensor by a cheaper route that holds
much less memory, so it is the method to use when you converge the mesh.

![The piezoelectric tensor of AlAs and silicon on a 4x4x4 mesh, and e14 of AlAs against the k-mesh.](img/piezo_components.png#only-light)
![The piezoelectric tensor of AlAs and silicon on a 4x4x4 mesh, and e14 of AlAs against the k-mesh.](img/piezo_components-dark.png#only-dark)

The two tables on the left are the tensors of the first section, AlAs and
silicon on the $4\times4\times4$ mesh, with the polarization direction in the
rows and the strain in the columns. AlAs has the three equal shear entries
$e_{14} = e_{25} = e_{36} = -0.76$ C/m$^2$, and silicon has no entry at all.
The right panel is the ladder continued to $14\times14\times14$, with the
number of k-points of each rung after symmetry. We see that $e_{14}$ goes from
$-0.7636$ at $4^3$ to $-0.6699$ at $10^3$, $-0.6691$ at $12^3$ and $-0.6689$
C/m$^2$ at $14^3$, and the relative steps are 11, 2.2, 0.44, 0.12 and 0.03 per
cent, so they shrink by a factor of four to five each rung. The $4^3$ value is
14 per cent larger in size than the $14^3$ one, and we need at least the
$8\times8\times8$ mesh, 29 points, to be within 1 per cent. The six rungs
took 87 s on one core together. The ladder converges only the k-mesh, and on
this cell, with `ecutwfc = 10` Ry, the cutoff changes
$e_{14}$ by about 1 per cent, so you converge `ecutwfc` separately. Note that this is the clamped-ion tensor, so
the $-0.67$ C/m$^2$ is not yet the value one measures, as we say in the Limits
below.

??? example "Code of this figure (docs/figures/piezo_components/)"

    ```python title="compute.py"
    --8<-- "piezo_components/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "piezo_components/plot.py"
    ```

## Electrostriction and the elasto-optic tensor

We now go one order higher. Every insulator deforms in an electric field, also
one with an inversion centre, because the stress is quadratic in the field,
$\sigma_{ij} \propto m_{ijkl}\,\mathcal E_k \mathcal E_l$, and this is
electrostriction, which is measured as the strain of a dielectric under a field.
The same coupling in reverse is how a strain changes the dielectric
response, and the elasto-optic tensor, the change of the inverse dielectric
tensor per unit strain, is what Brillouin scattering and acousto-optic
modulators measure. Here we write the strain as $x$:

$$
\Delta\big(\varepsilon^{-1}\big)_{ij} = p_{ijkl}\, x_{kl},
\qquad
m_{ijkl} = -\frac{\varepsilon_0}{2}\,\frac{\partial \chi_{kl}}{\partial x_{ij}},
\qquad
q_{ijkl} = \frac{1}{2\varepsilon_0}\,\frac{\partial \eta_{kl}}{\partial x_{ij}} .
$$

![Sketch: a sound wave as a grating that diffracts light, and the steps from the strain to the scattered light.](img/piezo_sketch_elastooptic.png#only-light)
![Sketch: a sound wave as a grating that diffracts light, and the steps from the strain to the scattered light.](img/piezo_sketch_elastooptic-dark.png#only-dark)

The sketch shows how the elasto-optic tensor is measured. A sound wave of
wavevector $\mathbf q$ is a strain that changes sign every half wavelength, the
red and blue layers. The tensor $p$ turns it into a change of
$\varepsilon^{-1}$, so the refractive index changes by
$\Delta n = -\tfrac12 n^3 p\,x$ and the layers are a grating that moves with the
sound. Light is diffracted by this grating with $\mathbf k' = \mathbf k \pm
\mathbf q$, and its frequency changes by the frequency $\Omega$ of the sound.
The scattered intensity goes as $p^2$.

??? example "Code of this figure (docs/figures/piezo_sketch_elastooptic/)"

    ```python title="plot.py"
    --8<-- "piezo_sketch_elastooptic/plot.py"
    ```

In the equation above $\chi$ is the electronic susceptibility and
$\eta = \chi^{-1}$ its inverse, so all of them come from one quantity,
$\partial\chi/\partial x$, which is a third derivative of the energy, two
fields and one strain. The code gets it from the first-order wavefunctions of
the field and of the strain alone, by the $2n+1$ theorem, so no second-order
wavefunction is needed. We compute it with `calc.get_electrostriction()`, here
for silicon on a $20\times20\times20$ mesh:

```python
silicon = silicon_cell((20, 20, 20))
es = silicon.get_electrostriction(elastic=False)
print(f"epsilon = {np.trace(es.epsilon) / 3:.3f}")
p = es.photoelastic_voigt
print(f"p11 = {p[0, 0]:.4f}   p12 = {p[0, 1]:.4f}   p44 = {p[3, 3]:.4f}")
m_h, q_h = es.hydrostatic
print(f"m_h = {m_h:.1f} pN/V^2   q_h = {q_h:.3f} GN m^2/C^2")
```

```
epsilon = 12.606
p11 = -0.0957   p12 = 0.0239   p44 = -0.0777
m_h = -33.6 pN/V^2   q_h = -3.186 GN m^2/C^2
```

`es.photoelastic` is the elasto-optic tensor $p_{ijkl}$ with four labels and
`es.photoelastic_voigt` the same as a 6 by 6 table, so a cubic crystal has the
three numbers $p_{11}$, $p_{12}$ and $p_{44}$. `es.m` and `es.q` are the two
electrostriction tensors at fixed strain, in pN/V$^2$ and GN m$^2$/C$^2$, and
`es.hydrostatic` gives the combinations $m_{11} + 2m_{12}$ and
$q_{11} + 2q_{12}$, which are the ones a hydrostatic strain sees. We pass
`elastic=False` because the elastic constants need the full k-mesh, and this
mesh is reduced by symmetry, so without it the call gives an error. Then
`es.M` and `es.Q`, the two tensors at fixed stress, are `None`, because they
need the elastic compliance.

Why such a dense mesh? The elasto-optic tensor is a small change of the
dielectric tensor, and it converges slowly with the k-mesh. The run above takes
109 s on one core with the kernels already compiled, and in separate runs of the same cell on smaller meshes, $p_{11}$
reads $-0.0544$, $-0.0746$, $-0.0871$, $-0.0927$, $-0.0947$ and $-0.0953$ at
$6^3$, $8^3$, $10^3$, $12^3$, $14^3$ and $16^3$, and $p_{12}$ reads $-0.0026$
at $6^3$ and $+0.0085$ at $8^3$, so on a $6\times6\times6$ mesh even its sign
is wrong. From $16^3$ to $20^3$, $p_{11}$ still moves by 0.4 per cent and
$p_{12}$ by 1.7 per cent, so the last digit printed above is not converged. The
dielectric constant moves in the same way, from 15.744 at $6^3$ to 12.617 at
$16^3$ and 12.606 at $20^3$. All these numbers are at `ecutwfc = 12` Ry, and
we did not converge the cutoff. As a reference, the measured values for silicon are
$p_{11} = -0.094$, $p_{12} = +0.017$ and $p_{44} = -0.051$. The clamped-ion
$p_{11}$ and $p_{12}$ are the whole answer in the diamond structure, while
$p_{44}$ misses the relaxation of the atoms inside the cell, so it is not yet
a number to compare with the measured one.

## The magnetoelectric tensor

We now replace the strain by a magnetic field. The magnetoelectric tensor is
the polarization that a magnetic field creates:

$$
\alpha_{ij} = \frac{\partial P_i}{\partial B_j} .
$$

It is measured as the charge, or the voltage, that appears on a crystal when a
magnetic field is applied, and it is what a voltage-written magnetic memory
would use in reverse. Time reversal and inversion both change the sign of
$\alpha$, so it is zero whenever one of the two is a symmetry.

![Sketch: a polarization and a magnetic field under inversion and under time reversal.](img/piezo_sketch_magnetoelectric.png#only-light)
![Sketch: a polarization and a magnetic field under inversion and under time reversal.](img/piezo_sketch_magnetoelectric-dark.png#only-dark)

The sketch shows why. A polarization is a pair of charges, and a magnetic field
is a loop of current. Inversion swaps the two charges, so $\mathbf P$ changes
sign. It takes each piece of the loop to the opposite side and reverses its
current, so the loop turns in the same sense and $\mathbf B$ does not change.
Time reversal does the opposite. It leaves the charges in place and reverses
the current. So $\partial P_i/\partial B_j$ changes sign under each of the two.

??? example "Code of this figure (docs/figures/piezo_sketch_magnetoelectric/)"

    ```python title="plot.py"
    --8<-- "piezo_sketch_magnetoelectric/plot.py"
    ```

AlAs has no
inversion centre, and here a static field in the input breaks time reversal, so
we compute the response to a small further change of that field. The direction
of the field matters. Along a cube axis, for example $B_z$, the field keeps the
twofold rotation and the fourfold rotoinversion about $z$, which flip $P_x$,
$P_y$ and $P_z$, so the polarization is zero for every field along $z$ and the
whole column $\partial P/\partial B_z$ is zero by symmetry. The response that
zincblende allows is quadratic in the field, $P_x \propto B_y B_z$, so its
derivative is not zero only when the field has components along more than one
cube axis. Here we put the field along the cube diagonal $[111]$, and for this
the cell is the rhombohedral setting of the same fcc lattice (`ibrav = 5` of
`pw.x`), in which $z$ is $[111]$. It is not one of the named lattices of the
keywords, so we give its three vectors. The threefold axis then forces $P_x = P_y = 0$ and
leaves $P_z$ free. The field acts on the spin and the polarization is a
property of the charge, so the two are coupled only through spin-orbit
coupling. Without it the tensor is exactly zero, because a uniform field on the
spin then only shifts the bands of the two spins of this insulator rigidly, so
the charge does not change at all. The code computes each column of $\alpha$
as a central difference of the Berry-phase polarization between two
self-consistent runs at $B \pm \delta/2$. We compute it with
`calc.get_magnetoelectric_tensor()`, with and without spin-orbit coupling:

```python
def alas_in_a_field(spin_orbit):
    """AlAs in the rhombohedral setting, z along [111], in a field along z."""
    d = 7.504807 * bohr        # the distance between first neighbours of the fcc lattice
    x, y, z = 0.5, np.sqrt(1 / 12), np.sqrt(2 / 3)
    rel = "rel-" if spin_orbit else ""
    return Calculator.from_keywords(
        lattice=d * np.array([(x, -y, z), (0, 2 * y, z), (-x, -y, z)]),
        atoms=[("Al", (0, 0, 0)), ("As", (0.25, 0.25, 0.25))],
        pseudos={"Al": f"Al.{rel}pbe-n-rrkjus_psl.1.0.0.UPF",
                 "As": f"As.{rel}pbe-n-rrkjus_psl.1.0.0.UPF"},
        pseudo_dir="tests/data/pseudo",
        ecut=25.0 * RY_TO_EV, ecutrho=200.0 * RY_TO_EV, kmesh=(2, 2, 2),
        spin="noncollinear", spin_orbit=spin_orbit,
        field=(0, 0, 0.05 * RY_TO_EV),
        qe={"system": {"nosym": True, "noinv": True,
                       "starting_magnetization(1)": 0.01, "angle1(1)": 0.0,
                       "starting_magnetization(2)": 0.01, "angle1(2)": 0.0},
            "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.7}})

me = alas_in_a_field(spin_orbit=True).get_magnetoelectric_tensor(
    delta=0.02, directions=(2,), nppstr=6, transverse=(2, 2))
print(me.alpha[:, 2])               # dP/dB_z, along x, y and z

null = alas_in_a_field(spin_orbit=False).get_magnetoelectric_tensor(
    delta=0.02, directions=(2,), nppstr=6, transverse=(2, 2))
print(null.alpha[:, 2])             # the same column without spin-orbit coupling
```

```
[ 7.94319535e-08 -6.58344996e-08  3.42122908e-06]
[-1.97416082e-09 -2.34215627e-09 -9.59371158e-10]
```

`directions=(2,)` steps only the $z$ component of the field, which costs two
self-consistent runs, so only the third column of `me.alpha` is computed, and
the other two are left at zero. `delta` is the size of the step, `nppstr` the
number of k-points along each Berry-phase string and `transverse` the k-mesh
across the strings. We see that a change of the field along $[111]$ creates a
polarization along $[111]$, $3.4\times10^{-6}$. Without spin-orbit
coupling the largest entry is $2.3\times10^{-9}$, so the allowed response is
about 1500 times above what the calculation gives without the coupling, and it
comes from spin-orbit coupling. The two
components that the threefold axis forces to zero are $7.9\times10^{-8}$ and
$6.6\times10^{-8}$ with spin-orbit coupling. This is about 40 times smaller than
the allowed one, but it is larger than the entries without the coupling. We
have not found where this residue comes from. In an earlier version of the code
the forbidden components were below $10^{-9}$ and the allowed one was
$3.18\times10^{-6}$. Both moved with a change we have not found yet, so read the
column to about 10 per cent until this is fixed. This is
[`OPEN.md`](https://github.com/joselado/defuqumat/blob/master/OPEN.md), Part
XXXV, item 2. The tensor is in
$e/\text{bohr}^2$ per unit of the internal field of the code, so its absolute
size is not yet a number to compare with experiment. The $2\times2\times2$
ground-state mesh and the 2 by 2 mesh across the strings are also small, and we
did not converge them, so the value $3.4\times10^{-6}$ is not converged either.
It also depends on the gradient correction of the noncollinear GGA. The
default, `noncollinear_gga = 'grad_m'`, gives the value above, and
`noncollinear_gga = 'kubler'` gives $3.1\times10^{-6}$ on the same cell.
The two runs together took 123 s on one core.

## What these calculations leave out

All the tensors of this page are clamped-ion, static and at zero temperature.
So four things are outside them. The first one is the relaxation of the atoms
inside the cell, the right panel of the first sketch. In a zincblende crystal
it is almost as large as the term we compute, with the opposite sign, so
$e_{14}$ of this page is not the measured constant. The second one is the
functional. The LDA gap is too small, so the dielectric constant is too large,
and a tensor that is a change of $\varepsilon^{-1}$ moves with it. The third
one is the frequency. A measured elasto-optic constant is taken with light of a
finite frequency below the gap, and we compute the static limit of the
electrons. The fourth one belongs to the magnetoelectric tensor. The field acts
on the spin only, so the orbital part of the response is missing, and so is the
part from the atoms that move in the field.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Clamped ions.** The piezoelectric, electrostriction and elasto-optic
      tensors are clamped-ion: the atoms move with the strain and do not relax.
      The internal-strain part, which makes a piezoelectric constant comparable
      with experiment, is not computed, and in zincblende crystals it almost
      cancels the clamped-ion part.
    - **Converge the k-mesh on the tensor.** The code warns that the k-mesh may
      be too coarse, because nothing inside one calculation can see it. You
      converge it with the ladder, and then `kmesh_warning=False` silences the
      warning.
    - **Insulators without a magnetization.** The piezoelectric,
      electrostriction and elasto-optic tensors need an insulator. They work for
      `nspin = 1`. The piezoelectric tensor also works for a noncollinear or
      spin-orbit run without a magnetization, and the other two do so with a
      norm-conserving dataset only. `nspin = 2`, a spinor with a magnetization
      and a metal give an error. The magnetoelectric tensor is the opposite: it
      needs a noncollinear run with a magnetization.
    - **`elastic=False` on a reduced mesh.** The elastic constants need the full
      k-mesh (`nosym`), so on a symmetry-reduced mesh you pass `elastic=False`,
      and then `M` and `Q` are `None`.
    - **The magnetoelectric tensor has no absolute unit yet.** The field is in
      the internal unit of the code and acts on the spin only, so the size of
      the tensor is not yet a number to compare with experiment or with another
      code.

??? note "All the limits of the couplings, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The piezoelectric tensor**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The relaxation of the atoms inside the cell (the internal-strain part) | Not computed | The tensor is clamped-ion: the atoms move with the strain and do not relax. In zincblende crystals this part almost cancels the clamped-ion part. |
    | A polar crystal with a norm-conserving dataset, on a reduced k-set or on the whole grid | Works | The code computes the proper piezoelectric tensor, the one an experiment measures, which does not depend on the branch of the polarization. |
    | A polar crystal with an ultrasoft or PAW dataset | Error | There the projectors in the Berry overlaps change with the strain, and we have not checked that term. |
    | A crystal that is not polar, with norm-conserving, ultrasoft and PAW datasets | Works | On any k-mesh. |
    | The `zstar_eu` method with PAW | Error | Use the default method. |
    | A metal, a spin spiral, a magnetic field, or a shifted k-mesh with `nosym` | Error | The tensor needs an insulator. |
    | `nspin = 1`, or a noncollinear or spin-orbit run without a magnetization | Works | |
    | `nspin = 2`, or a spinor with a magnetization | Error | |
    | A fully relativistic PAW dataset | Error | We have no check for it. |
    | A field response under the tensor that does not converge | Error | The code does not use it. |
    | A k-mesh that may be too coarse | Warning | Nothing inside one calculation can see it. `kmesh_warning=False` silences the warning once you have converged the mesh with the ladder. |

    **The electrostriction and elasto-optic tensors**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The relaxation of the atoms inside the cell | Not computed | The tensors are clamped-ion too. In the diamond structure a tetragonal strain moves no atom inside the cell, so $p_{11}$ and $p_{12}$ of silicon are complete, while $p_{44}$ misses the term from the internal displacement of the atoms. |
    | An insulator with `nspin = 1`, on norm-conserving, ultrasoft and PAW datasets | Works | So do the elastic constants. |
    | A noncollinear or spin-orbit run without a magnetization, with a norm-conserving dataset | Works | A spinor run holds every k-point in memory for these tensors. |
    | An ultrasoft or PAW spinor | Error | The strain response is not checked for it. |
    | `nspin = 2`, or a spinor with a magnetization | Error | |
    | The elastic constants with an ultrasoft or PAW dataset | Works | They need every k-point in memory at once, and the code holds them for this step. On a GPU, or with a streamed wavefunction store, this puts all the wavefunctions on the card and gives a warning. If they do not fit, you pass `elastic=False`, and then `M` and `Q` are `None`, because they need the elastic compliance. |
    | The elastic constants on a symmetry-reduced mesh | Error | They need the full k-mesh (`nosym`), so on a symmetry-reduced mesh you pass `elastic=False` as well. |
    | The elasto-optic tensor and the electrostriction tensors `m` and `q` on the symmetry-reduced mesh, with norm-conserving and ultrasoft datasets | Works | Only `M` and `Q` are left out there. |
    | A PAW dataset on the symmetry-reduced mesh | Error for all of them | For the reason the Raman page gives: on PAW silicon $\partial\varepsilon/\partial x$ has a relative error of 6.5e-4 there. So with PAW you run the whole mesh with `nosym`. |
    | One of the two linear responses under the calculation does not converge | Error | The code does not use it. |

    **The magnetoelectric tensor**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A ground state that does not converge | Error | |
    | A column across the starting magnetization, on the AlAs cell of this page | Does not converge | A field with a transverse component has to rotate the moment, and this is slow. So you start the magnetization along the column you want. |
    | A noncollinear run that carries a magnetization vector (`nspin_mag = 4`) | Works | This is what the tensor needs. |
    | Any other run: every collinear run, with `nspin = 1` or `nspin = 2`, and a noncollinear run with no `starting_magnetization` and no applied field | Error | The field then acts on nothing and every polarization is the same. In the last case you set one of the two. |
    | A field step that moves the Berry phase by more than a quarter of its quantum | Error | |
    | Everything the Berry-phase polarization refuses | Error | |
    | The orbital part of the coupling, and the relaxation of the atoms | Not computed | The field acts only on the spin, and the atoms are clamped. |
    | The absolute size of the tensor | Not yet comparable | The field is in the internal unit of the code, so the absolute size of the tensor is not yet a number to compare with experiment or with another code. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The piezoelectric tensor of a polar crystal: AlAs with one atom moved along $z$ | A Berry-phase finite difference | They agree. |
    | The piezoelectric tensor of AlAs with a PAW dataset | The Berry phase of `pw.x` | The tensor is 15.2, 3.7 and 0.86 per cent too large on the 4, 6 and 8 meshes, like the other two datasets, and within 0.1 per cent on the 12 mesh. That is as close as the `pw.x` Berry phase itself is converged. |
    | The piezoelectric tensor of a spinor without spin-orbit coupling, with norm-conserving, ultrasoft and PAW datasets | The `nspin = 1` tensor, when both runs start from the same ground state | About 1e-10. For the ultrasoft cell this needs a ground state converged to `conv_thr = 1e-16`, and at `1e-12` the two agree to 6e-9. |
    | The piezoelectric tensor with spin-orbit coupling: trigonal Se with a norm-conserving dataset | A finite difference over strained cells, which projects the occupied states of each strained cell on the response to the field | About 7e-5. |
    | The piezoelectric tensor of AlAs with a fully relativistic ultrasoft dataset, the default method | `zstar_eu` | About 1e-9. |
    | The electrostriction and elasto-optic tensors of a noncollinear run without spin-orbit coupling, norm-conserving | The `nspin = 1` tensors from the same ground state | About 4e-10. |
    | $\partial\varepsilon/\partial x$ of trigonal Se with spin-orbit coupling | A finite difference of the dielectric tensor over strained cells | About 1e-4. |

## Things to try

- **Swap the two atoms.** In the first snippet, put aluminium at
  `(a / 4, a / 4, a / 4)` and arsenic at the origin. This is the inverted
  crystal. What happens to the sign of $e_{14}$, and what does this say about
  the two faces of a (111) wafer?
- **Follow the dielectric constant with the mesh.** Run the electrostriction
  snippet with `silicon_cell((8, 8, 8))` and with `silicon_cell((12, 12, 12))`.
  The text gives $p_{11}$ on these meshes. Does `epsilon` converge faster or
  more slowly than $p_{11}$, and why does a tensor that is a small change of
  $\varepsilon$ need the denser mesh?

The notebooks for this page are
[28, piezoelectricity](https://github.com/joselado/defuqumat/blob/master/notebooks/28_piezoelectricity.ipynb),
[21, electrostriction](https://github.com/joselado/defuqumat/blob/master/notebooks/21_electrostriction.ipynb)
and
[35, the magnetoelectric effect](https://github.com/joselado/defuqumat/blob/master/notebooks/35_magnetoelectric_effect.ipynb).
