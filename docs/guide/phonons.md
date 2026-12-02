# Dielectric constant, Born charges and phonons

How does a crystal answer when we put it in an electric field, when we move its
atoms, or when we strain it? In this page we first see that the three answers
are second derivatives of the total energy, and in which materials they matter.
Then we compute the dielectric constant and the Born effective charges of AlAs,
which ellipsometry and infrared spectroscopy measure, and the phonons of silicon
at the zone centre and at any wavevector, which Raman and inelastic neutron
scattering measure. In aluminium we compute the coupling of the phonons to the
electrons, which gives the phonon linewidth, and at the end the response of
silicon to a strain.

| | In short |
|---|---|
| **What we compute** | The dielectric constant $\epsilon^\infty$, the Born charges $Z^\ast$, the phonon frequencies $\omega_{\mathbf q\nu}$, the phonon linewidth $\gamma_{\mathbf q\nu}$ and the coupling $\lambda_{\mathbf q\nu}$ of a metal, and the deformation potentials |
| **What measures it** | Ellipsometry gives the refractive index $n = \sqrt{\epsilon^\infty}$. Raman and infrared spectroscopy give the phonons at the zone centre. Inelastic neutron and x-ray scattering give the phonon dispersion and the linewidths. |
| **Where it appears** | Silicon and diamond, polar semiconductors (AlAs, GaAs), ferroelectric oxides (BaTiO$_3$, SrTiO$_3$), superconductors (Al, Pb, MgB$_2$) |
| **The calls** | `calc.get_dielectric_tensor()`, `calc.get_born_charges()`, `calc.get_phonons()`, `calc.get_phonons(method="finite")`, `calc.get_phonons_at_q(q=...)`, `calc.get_electron_phonon(q=...)`, `calc.get_strain_response()` |

## The simplest crystal that vibrates: a chain

Let us take the simplest case, a chain of atoms joined by springs. Near the
minimum of the energy the force on an atom is linear in the displacements, as we
saw in the page about [forces](forces.md), so every bond is a spring with a
constant $K$, the second derivative of the energy. One atom of mass $M$ on one
spring vibrates at $\omega = \sqrt{K/M}$. In a chain the atoms do not vibrate
one by one. They move together as waves, each with a wavevector $q$, and each
$q$ has its own frequency.

We take a chain with two atoms per cell, with the masses $M_1$ and $M_2$. Then
each $q$ has two solutions:

$$
\omega^2(q) = K\left(\frac{1}{M_1} + \frac{1}{M_2}\right)
  \mp K\sqrt{\left(\frac{1}{M_1} + \frac{1}{M_2}\right)^2
  - \frac{4\sin^2(qa/2)}{M_1 M_2}} ,
$$

meaning that the spectrum has two branches. Here $a$ is the period of the chain.

![Sketch: the acoustic and the optical branch of a chain with two atoms per cell, and the motion of the atoms in each one.](img/phonons_sketch_chain.png#only-light)
![Sketch: the acoustic and the optical branch of a chain with two atoms per cell, and the motion of the atoms in each one.](img/phonons_sketch_chain-dark.png#only-dark)

In the left panel the lower branch starts at zero frequency with a constant
slope. At small $q$ all the atoms move together, as in the upper row of the right
panel, so this is a sound wave, and the slope is the speed of sound. This is the
acoustic branch. The upper branch starts at a finite frequency. There the two
atoms of the cell move against each other, with the centre of mass at rest, as
in the lower row. If the two atoms have opposite charges, this motion is an
oscillating dipole and light can drive it, so this is the optical branch. The
solid lines have the mass ratio of As and Al, and there is a gap between the
two branches at the zone boundary. The dashed lines are two equal masses. Their
two branches meet at the zone boundary, and we will see the same in silicon.

??? example "Code of this figure (docs/figures/phonons_sketch_chain/)"

    ```python title="plot.py"
    --8<-- "phonons_sketch_chain/plot.py"
    ```

A crystal in three dimensions with $n_{\rm at}$ atoms per cell has
$3n_{\rm at}$ branches. Three of them are acoustic and the others are optical.
The springs are now a matrix, the force constants, and they come from the
electrons, which follow the atoms when they move. So a phonon calculation is the
calculation of this matrix.

## Three perturbations, six second derivatives

A displacement of the atoms is one of three things that we can do to an
insulator. The other two are a uniform electric field and a strain. For each
one the first derivative of the energy is a quantity that we know: the
polarization, the force and the stress. The second derivatives say how these
change, and they are the linear responses of the crystal.

![Sketch: the table of the second derivatives of the energy with respect to an electric field, a displacement and a strain.](img/phonons_sketch_derivatives.png#only-light)
![Sketch: the table of the second derivatives of the energy with respect to an electric field, a displacement and a strain.](img/phonons_sketch_derivatives-dark.png#only-dark)

The table has the three perturbations on both axes, and each cell is one second
derivative. On the diagonal, two fields give the dielectric constant, two
displacements give the force constants and the phonons, and two strains give the
elastic constants. Off the diagonal, a field and a displacement give the Born
effective charges, and a field and a strain give the piezoelectric tensor. A
displacement and a strain give the internal strain, which the code does not
compute, because its strain responses keep the atoms at their crystal
coordinates. The table is symmetric, because a mixed derivative does not depend
on the order. This page has the upper left block. The elastic constants are in
[Stress and the cell](stress.md), and the piezoelectric tensor is in
[Strain and polarization couplings](piezo.md). One more derivative with respect
to the field gives the Raman tensor of
[Raman and infrared spectra](raman.md).

??? example "Code of this figure (docs/figures/phonons_sketch_derivatives/)"

    ```python title="plot.py"
    --8<-- "phonons_sketch_derivatives/plot.py"
    ```

## Where these responses appear

- **Silicon and diamond.** They have no dipole, so they show the electronic
  response alone. The dielectric constant is 11.7 in silicon and about 5.7 in
  diamond. The optical phonon at the zone centre is at 520 cm$^{-1}$ in silicon
  and at about 1332 cm$^{-1}$ in diamond, where the atoms are lighter and the
  bonds stiffer. Raman scattering sees it as one sharp line.
- **Polar semiconductors.** In AlAs and GaAs the two atoms of the cell are
  different, so the optical phonon carries a dipole. It absorbs infrared light,
  and its longitudinal and transverse modes have two frequencies. The Born
  charges are what sets both.
- **Ferroelectric oxides.** In BaTiO$_3$ the Born charge of titanium is about
  $+7$, while its nominal charge is $+4$, because the bonds to oxygen change
  when the atom moves. In SrTiO$_3$ one optical mode gets softer and softer on
  cooling, and the static dielectric constant grows to above $10^4$ at low
  temperature. Infrared spectroscopy and neutron scattering follow this soft
  mode.
- **Superconductors.** In aluminium, lead and MgB$_2$ the electrons pair
  because of the phonons. In MgB$_2$, which superconducts at 39 K, most of the
  coupling comes from one mode, the stretching of the boron bonds in the plane.
  In lead, neutron scattering sees small kinks in the phonon branches at the
  wavevectors that span the Fermi surface.

## The dielectric constant and the Born charges

We start with a uniform static field $\boldsymbol{\mathcal E}$ on an insulator,
with the ions held fixed. The electrons polarize, and the field also pushes on
each ion. The two responses are

$$
\epsilon^{\infty}_{ij} = \delta_{ij} + 4\pi\,\frac{\partial P_i}{\partial \mathcal E_j},
\qquad
Z^{\ast}_{I,ij} = \frac{\partial F_{Ij}}{\partial \mathcal E_i}
              = \Omega\,\frac{\partial P_i}{\partial u_{Ij}} ,
$$

meaning that $\epsilon^\infty$ is the screening of the field by the electrons
alone, and the Born charge $Z^\ast$ of atom $I$ is both the force that the field
puts on the atom and the dipole that the atom carries when it moves. $Z^\ast$ is
in units of the electron charge.

![Sketch: the electrons of an insulator move against a field, a displaced sublattice carries a dipole, and a field pushes the two sublattices apart.](img/phonons_sketch_response.png#only-light)
![Sketch: the electrons of an insulator move against a field, a displaced sublattice carries a dipole, and a field pushes the two sublattices apart.](img/phonons_sketch_response-dark.png#only-dark)

In the left panel the ions stay where they are, and the electron cloud of each
cell moves a little against the field. So each cell gets a dipole along the
field, and their sum per volume is the electronic polarization. In the right
panel the upper row is the first face of the Born charge. The positive
sublattice moves by $u$, and the crystal gets a polarization along $u$. The
electrons do not follow the ion rigidly, and this is why $Z^\ast$ is not the
nominal charge. The lower row is the second face. A field pushes the positive
ions along the field and the negative ions against it, with the same $Z^\ast$.
This is how infrared light drives an optical phonon.

??? example "Code of this figure (docs/figures/phonons_sketch_response/)"

    ```python title="plot.py"
    --8<-- "phonons_sketch_response/plot.py"
    ```

The refractive index far above the phonon
frequencies is $n = \sqrt{\epsilon^\infty}$, which is what ellipsometry measures,
and $Z^\ast$ is what makes an optical phonon infrared-active and what splits the
longitudinal and transverse optical modes of a polar crystal.

Both come from the first-order change of the occupied states, which we compute
from the Sternheimer equation,

$$
\big(\hat H - \varepsilon_n \hat S + \alpha \hat Q\big)\,|\Delta\psi_n\rangle
  = -\hat P_c^{\dagger}\,\Delta V\,|\psi_n\rangle ,
$$

a linear equation for each occupied band, so we need no empty states and we never
divide by $\varepsilon_n - \varepsilon_m$. $\Delta V$ contains the change of the
Hartree and exchange-correlation potential, so the equation is solved
self-consistently, the same way as the SCF. Here we take AlAs, where the two
atoms are different, and we compute it with `alas.get_dielectric_tensor()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.575 * bohr              # the lattice constant of AlAs

alas = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Al", (0, 0, 0)), ("As", (0.25 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Al": "Al.pbe-n-rrkjus_psl.1.0.0.UPF",
             "As": "As.pbe-n-rrkjus_psl.1.0.0.UPF"},
    pseudo_dir="tests/data/pseudo",
    ecut=25.0 * RY_TO_EV, ecutrho=200.0 * RY_TO_EV,
    kmesh=(4, 4, 4), kshift=(1, 1, 1),
    qe={"electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
eps = alas.get_dielectric_tensor()
print(np.round(eps.epsilon, 4))
print("Z* of Al:")
print(np.round(eps.born_charges[0], 4))
print("Z*_xx of Al and As:", np.round(eps.born_charges[:, 0, 0], 4))
print(f"sum over the cell: {eps.born_charges[:, 0, 0].sum():.4f}")
```

```
[[ 9.5203  0.      0.    ]
 [ 0.      9.5203  0.    ]
 [-0.     -0.      9.5203]]
Z* of Al:
[[ 2.1011 -0.      0.    ]
 [-0.      2.1011  0.    ]
 [ 0.      0.      2.1011]]
Z*_xx of Al and As: [ 2.1011 -2.1658]
sum over the cell: -0.0648
```

The keywords are in angstrom and eV, so we convert the 10.575 bohr and the
cutoffs of 25 and 200 Ry. The datasets are ultrasoft, so the density cutoff
`ecutrho` is 8 times the cutoff of the wavefunctions. With
`coordinates="angstrom"` the positions are Cartesian, and As is at
$(1/4, 1/4, 1/4)\,a$.

`eps.epsilon` is the $3\times3$ tensor in Cartesian axes, and `eps.isotropic` is
its trace over three. The Born charges come from the same solve, so
`eps.born_charges` has them, with the shape (atoms, 3, 3).
`alas.get_born_charges()` returns only this array. In the cubic zincblende
structure both tensors are diagonal with three equal elements, as we see, so
this calculation gives $\epsilon^\infty = 9.52$ for AlAs, and the charges $+2.10$
on Al and $-2.17$ on As. The $4\times4\times4$ mesh and the cutoff of 25 Ry are
small, so $\epsilon^\infty$ is not converged, and you check it on a denser k-mesh.
These are far from the nominal charges $\pm 3$ of a fully ionic picture, which is
what a covalent bond with some ionic character gives. A uniform displacement of
the whole crystal carries no dipole, so the Born charges of the cell must add up
to zero, which is the charge neutrality sum rule. Here they add up to $-0.065$,
which is the error of this small calculation, with a $4\times4\times4$ mesh and
25 Ry. The sum is a free check of convergence, so print it for your own crystal.

## Phonons at the zone centre

Let us now move the atoms. The force constants are the second derivatives of the
energy with respect to the displacements $u_{I\alpha}$, and the phonon frequencies
are the eigenvalues of the force constants divided by the masses:

$$
C_{I\alpha,J\beta} = \frac{\partial^2 E}{\partial u_{I\alpha}\,\partial u_{J\beta}},
\qquad
\sum_{J\beta} \frac{C_{I\alpha,J\beta}}{\sqrt{M_I M_J}}\, e_{J\beta}
  = \omega^2\, e_{I\alpha} .
$$

This is the spring of the chain, $\omega^2 = K/M$, as a matrix. When an atom
moves, the electrons follow it, and this is again the Sternheimer
equation, now with the change of the pseudopotential as the perturbation. At the
zone centre the optical modes are what Raman and infrared spectroscopy measure.
We compute them with `silicon.get_phonons()`:

```python
a = 10.20 * bohr               # the lattice constant of silicon
silicon = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, masses={"Si": 28.086},
    pseudo_dir="tests/data/pseudo",
    ecut=18.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"system": {"nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
gamma = silicon.get_phonons()
print(np.round(gamma.frequencies, 2), "cm^-1")
print(f"acoustic residue {gamma.acoustic_residue:.2f} cm^-1")
print(gamma.matrix.shape)
```

```
[  4.34   4.34   4.34 519.2  519.2  519.2 ] cm^-1
acoustic residue 4.34 cm^-1
(2, 3, 2, 3)
```

`masses` gives the mass of each species in amu. If you do not give it, the code
uses the standard atomic weight of the element. The run has no symmetry
(`nosym`, `noinv`), because we use the same cell for the phonons at any
wavevector below, and they need the whole k-mesh.

`gamma.frequencies` is in cm$^{-1}$, from low to high, and `gamma.eigenvectors`
holds the modes as columns. An unstable mode has $\omega^2 < 0$, and it comes as a
negative frequency. `gamma.matrix` is the force constant matrix in Ry/bohr$^2$,
with the shape (atom, direction, atom, direction).

We see the triply degenerate optical mode of silicon at 519.20 cm$^{-1}$, which is
the Raman line. The three acoustic modes, a rigid translation of the crystal,
must be at zero frequency exactly, and here they are at 4.34 cm$^{-1}$.
`gamma.acoustic_residue` gives this number. It comes from the finite plane-wave
basis, because the energy changes a little when the atoms move relative to the
FFT grid, so the crystal is not exactly invariant under a translation, and a
larger `ecutrho` makes it smaller. We checked this number in an independent way.
We moved the whole crystal by a small step and took the second derivative of the
energy by finite differences, and this gave 4.33 cm$^{-1}$, the same to 0.01 cm$^{-1}$.

The response loop of `get_phonons()` stops at `tr2 = 1e-18`. This is tighter
than `tr2_ph = 1e-14`, the most common stop in the `ph.x` inputs of the QE
test-suite (the `ph.x` default is 1e-12). If you want to compare with such a
`ph.x` run number by number, you pass `tr2=1e-14`. Then the residue on this
cell is 5.68 cm$^{-1}$, so about 1.3 cm$^{-1}$ of it is the loop that stops early,
while the optical mode moves by only 0.0015 cm$^{-1}$. The tighter default costs
9 passes of the loop instead of 6. We do not correct the residue by default, so
you see how large it is, and `acoustic_sum_rule=True` removes it from the matrix
by hand.

### Phonons from displaced crystals

Can we get the same matrix without the linear response? A force constant is
also the change of a force when one atom moves, so we can move each atom by a
small step $\pm h$, compute the forces of the displaced crystal, and take the
difference:

$$
C_{I\alpha,J\beta} \approx -\frac{F_{J\beta}(u_{I\alpha} = +h) - F_{J\beta}(u_{I\alpha} = -h)}{2h} ,
$$

meaning that each row of the matrix costs two SCF runs. This is the route of
the supercell phonon codes, here at one cell and $\mathbf q = 0$. We compute it
with `silicon.get_phonons(method="finite")`, on the same silicon as above:

```python
finite = silicon.get_phonons(method="finite")
print(np.round(finite.frequencies, 2), "cm^-1")
print(f"acoustic residue {finite.acoustic_residue:.2f} cm^-1")
print(f"{len(finite.runs)} displaced runs of {finite.displacement} bohr")
print(f"largest difference from get_phonons(): "
      f"{np.abs(finite.matrix - gamma.matrix).max():.1e} Ry/bohr^2")
```

```
[  2.65   3.21   3.42 519.17 519.18 519.18] cm^-1
acoustic residue 3.42 cm^-1
12 displaced runs of 0.02 bohr
largest difference from get_phonons(): 5.0e-05 Ry/bohr^2
```

The optical mode is the one of the linear response, 519.20 cm$^{-1}$, to 0.03 cm$^{-1}$.
The same twelve displaced crystals in `pw.x` give 519.18 cm$^{-1}$ from its forces. The
step is $h = 0.02$ bohr, and you change it with `displacement=`. The code moves
one atom of each set of atoms that the symmetry of the run relates, and fills
the other rows with the symmetry. This silicon has no symmetry (`nosym`), so
both atoms move, in three directions and two signs, which gives 12 runs. With
the 48 operations of the diamond lattice the code moves one atom and needs 6
runs. A displaced crystal has less symmetry than the undisplaced one, so the
displaced runs use no symmetry. They sum the same k-points as the undisplaced
run, all the images of its k-points under its symmetry, and they share one FFT
grid. Each starts from the converged state of the undisplaced crystal. Before
the first displaced run, the code checks that the undisplaced crystal on these
k-points has the same forces and the same `ns` as the run you started from.

The acoustic residue is a small number, and here it is below what this route
can resolve. A force has an error from the SCF threshold, and the matrix
divides it by $2h$, so a residue of a few cm$^{-1}$ moves from run to run.
The code takes the differences of the forces before their sum is set to zero,
so the residue is not removed by hand. `acoustic_sum_rule=True` removes it, as
for `get_phonons()`.

Why compute the phonons this way, when the linear response is more precise?
Because it needs nothing but the forces, so it works wherever the
forces work. The main case is a Hubbard $U$, where the linear response gives an
error. On FeO with $U = 4.3$ eV and its minority electron in an ordered
orbital, the finite route moves one oxygen and the two irons in 18 SCF runs.
In the $a_{1g}$ state, which keeps the threefold axis along $[111]$, the modes
in which the atoms move perpendicular to $[111]$ come in doublets: the irons at
142.0 cm$^{-1}$, the oxygens at 189.1 cm$^{-1}$. In the ordered state of notebook 65,
whose orbital breaks the threefold axis, the iron doublet splits into 149.8 and
162.9 cm$^{-1}$, and the oxygen doublet into 202.5 and 225.0 cm$^{-1}$. So the order
shows in the phonon spectrum as split lines, which Raman and infrared
spectroscopy can see. The acoustic modes of this run are at $-17$ to $-3$
cm$^{-1}$ instead of zero, so take these numbers as a demonstration, and
converge the k-mesh and the cutoffs before you compare with an experiment.

Two things are different from the linear response. First, on a polar crystal
the long-range electric field of a displacement at $\Gamma$ is periodic in the
cell, so the finite route gives the dynamical matrix without the LO-TO
splitting, the same matrix that `get_phonons()` gives. On AlAs the two agree to
0.03 cm$^{-1}$, and the splitting comes from the Born charges and
$\epsilon^\infty$, with `calc.get_vibrational_spectrum()`. Second, with a $U$ a
displaced run could end in another orbital state, and then the difference of
its forces is not a derivative. The code measures how far the occupation
matrix of each run moved from the undisplaced one, and gives an error above
`max_ns_distance=0.2`.

## Phonons at any wavevector

Away from the zone centre, the atoms move with a phase from one cell to the next,
$u_{I\alpha}(\mathbf R) = u_{I\alpha}\,e^{i\mathbf q\cdot\mathbf R}$, as the
waves of the chain do, and the force constants become the dynamical matrix

$$
D_{I\alpha,J\beta}(\mathbf q) = \frac{1}{\sqrt{M_I M_J}}
  \sum_{\mathbf R} C_{I\alpha,J\beta}(\mathbf R)\, e^{-i\mathbf q\cdot\mathbf R},
$$

a complex Hermitian matrix of size $3n_{\rm at}$ whose eigenvalues are
$\omega^2_{\mathbf q\nu}$. A perturbation with wavevector $\mathbf q$ couples
a state at $\mathbf k$ to a state at $\mathbf k+\mathbf q$, so we solve the
Sternheimer equation for this pair, with no supercell. The phonon dispersion is
what inelastic neutron and x-ray scattering measure. We compute one wavevector
with `silicon.get_phonons_at_q(q=...)`. Here `q` is in Cartesian units of
$2\pi/a$ with `q_cartesian=True`, and in crystal coordinates of the reciprocal
lattice if you do not give it:

```python
for name, q in [("X", (1, 0, 0)), ("L", (0.5, 0.5, 0.5))]:
    phonon = silicon.get_phonons_at_q(q=q, q_cartesian=True)
    print(name, np.round(phonon.frequencies, 2))
print(phonon.matrix.shape, phonon.matrix.dtype)
```

```
X [132.8  132.8  405.32 405.32 455.12 455.12]
L [101.79 101.79 382.24 405.1  488.03 488.03]
(2, 3, 2, 3) complex128
```

At X the two transverse acoustic modes are at 132.80 cm$^{-1}$, the
longitudinal acoustic and longitudinal optical modes meet at 405.32 cm$^{-1}$,
which the diamond structure forces at this point, and the two transverse optical
modes are at 455.12 cm$^{-1}$. This is the chain with two equal masses of the
first sketch, where the two branches meet at the zone boundary. At L all four
branches are apart, with the
transverse ones doubly degenerate: 101.79, 382.24, 405.10 and 488.03 cm$^{-1}$.
`phonon.matrix` is the force constant matrix at $\mathbf q$,
$\sum_{\mathbf R} C(\mathbf R)\, e^{-i\mathbf q\cdot\mathbf R}$, in Ry/bohr$^2$
and without the masses, with the shape (atom, direction, atom, direction). It has
complex elements because of the phase $e^{-i\mathbf q\cdot\mathbf R}$, and the
masses enter only when it is diagonalised. Each `q` is a full
calculation of its own, which here is about 30 s on one core.

![The phonon branches of silicon along Gamma-X-K-Gamma-L.](img/phonons_silicon_q.png#only-light)
![The phonon branches of silicon along Gamma-X-K-Gamma-L.](img/phonons_silicon_q-dark.png#only-dark)

Here we computed the six branches of silicon at 13 wavevectors along
$\Gamma$-X-K-$\Gamma$-L, on the same $4\times4\times4$ mesh, in 422 s on one core.
Each dot is one call of `get_phonons_at_q`, and the lines only join the dots,
since the code does not interpolate the force constants between wavevectors. The
segment from X to K starts at $(1,1,0)\,2\pi/a$, which is the same point as X
shifted by a reciprocal lattice vector, and the two give the same six
frequencies to the last printed digit. Along $\Gamma$-X and $\Gamma$-L the
transverse branches stay degenerate, while along K-$\Gamma$ the symmetry is lower
and all six branches split. The upper three branches stay between 371 and
519 cm$^{-1}$, and the longitudinal acoustic branch rises to 405 cm$^{-1}$ at X.
At $\Gamma$ the acoustic branches start at 4.4 cm$^{-1}$ rather than at zero. This
is the same error as above. `get_phonons_at_q` stops its response loop a little
earlier than `get_phonons()` does, so its residue of 4.37 cm$^{-1}$ is close to,
but not exactly, the 4.34 cm$^{-1}$ of `get_phonons()`.

??? example "Code of this figure (docs/figures/phonons_silicon_q/)"

    ```python title="compute.py"
    --8<-- "phonons_silicon_q/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "phonons_silicon_q/plot.py"
    ```

## Electron-phonon coupling in a metal

In a metal a phonon can decay into an electron-hole pair at the Fermi surface,
so it has a finite lifetime. The phonon gives its wavevector $\mathbf q$ and its
small energy to an electron, which goes from an occupied state $\mathbf k$ to an
empty state $\mathbf k + \mathbf q$. The energy of a phonon is very small on the
scale of the bands, so both states must be at the Fermi level.

![Sketch: the pairs of states on a Fermi sphere that a phonon of wavevector q joins, and how their number depends on q.](img/phonons_sketch_fermi.png#only-light)
![Sketch: the pairs of states on a Fermi sphere that a phonon of wavevector q joins, and how their number depends on q.](img/phonons_sketch_fermi-dark.png#only-dark)

The left panel is a cut through the Fermi sphere of free electrons. The state
$\mathbf k$ must be on the sphere, and $\mathbf k + \mathbf q$ too, so
$\mathbf k$ is also on the same sphere moved by $-\mathbf q$, the dashed circle.
The two circles cross at two points of the cut, and in three dimensions they
cross on a ring. These are the pairs that the phonon can use. The right panel
counts them. For free electrons their number falls as $1/q$, and it is zero
beyond $q = 2k_F$, where the two spheres do not touch any more. In a real metal
the Fermi surface is not a sphere, and the count depends on the direction of
$\mathbf q$ as well.

??? example "Code of this figure (docs/figures/phonons_sketch_fermi/)"

    ```python title="plot.py"
    --8<-- "phonons_sketch_fermi/plot.py"
    ```

The linewidth of the phonon is this count, with each pair weighted by a matrix
element:

$$
\gamma_{\mathbf q\nu} = \frac{\pi}{2} \sum_{\mathbf k} w_{\mathbf k} \sum_{mn}
  \big|\mathbf z_{\nu}\cdot\mathbf g_{mn}(\mathbf k,\mathbf q)\big|^2\,
  \delta(\varepsilon_{n\mathbf k} - E_F)\,\delta(\varepsilon_{m\mathbf k+\mathbf q} - E_F),
\qquad
\lambda_{\mathbf q\nu} = \frac{\gamma_{\mathbf q\nu}}{\pi N(E_F)\,\omega_{\mathbf q\nu}^2},
$$

where $g^{I\alpha}_{mn}(\mathbf k,\mathbf q) = \langle\psi_{m\mathbf k+\mathbf q}|\partial V/\partial u_{I\alpha}|\psi_{n\mathbf k}\rangle$
is the matrix element of the self-consistent change of the potential when atom
$I$ moves along $\alpha$, the same $\Delta V$ that the phonon at $\mathbf q$
gives, and $\mathbf z_\nu$ is the displacement pattern of mode $\nu$. So the
linewidth counts the pairs of states on the Fermi surface that are joined by
$\mathbf q$, weighted by how strongly the mode scatters them, and
$\lambda_{\mathbf q\nu}$ is the same coupling made dimensionless. The linewidth is measured by inelastic
neutron or x-ray scattering, and the average of $\lambda$ over the zone enters the
superconducting $T_c$. The two delta functions are broadened by Gaussians, and the
code returns the result for a list of broadenings $\sigma$, which is how you see
whether it is converged. Here we take fcc aluminium, and we compute it with
`aluminium.get_electron_phonon(q=...)`:

```python
aluminium = Calculator.from_keywords(
    lattice="fcc", a=7.5 * bohr, atoms=[("Al", (1 / 3, 2 / 3, 0))],
    pseudos={"Al": "Al.pz-vbc.UPF"}, masses={"Al": 26.98},
    pseudo_dir="tests/data/pseudo",
    ecut=15.0 * RY_TO_EV, kmesh=(8, 8, 8),
    smearing=0.05 * RY_TO_EV, smearing_type="mv",
    qe={"system": {"nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
el = aluminium.get_electron_phonon(q=(0.5, 0, 0), q_cartesian=True)
print("frequencies", np.round(el.frequencies, 2), "cm^-1")
for i in (0, 2, 4, 9):
    print(f"sigma {el.sigmas[i]:.2f} Ry   N(E_F) {el.dos[i]:.3f}   "
          f"gamma {np.round(el.gamma_ghz[i], 2)} GHz   lambda {np.round(el.lambdas[i], 3)}")
```

```
frequencies [140.08 140.08 216.46] cm^-1
sigma 0.02 Ry   N(E_F) 2.676   gamma [0.   0.   6.46] GHz   lambda [0.   0.   0.06]
sigma 0.06 Ry   N(E_F) 2.782   gamma [ 4.6   4.6  31.81] GHz   lambda [0.098 0.098 0.284]
sigma 0.10 Ry   N(E_F) 2.781   gamma [ 6.82  6.82 30.65] GHz   lambda [0.146 0.146 0.274]
sigma 0.20 Ry   N(E_F) 2.674   gamma [ 7.32  7.32 29.3 ] GHz   lambda [0.162 0.162 0.272]
```

The cell has one aluminium atom, a smearing of 0.05 Ry of the
Marzari-Vanderbilt kind and the whole $8\times8\times8$ mesh. The atom is not at
the origin of the cell, which changes nothing in a crystal with one atom per
cell.

`el.sigmas` is the list of broadenings, from 0.02 to 0.20 Ry, and every other
array has one row per broadening: `el.gamma_ghz` the linewidth of each mode in
GHz (`el.gamma` in Ry), `el.lambdas` the coupling $\lambda_{\mathbf q\nu}$, and
`el.dos` the density of states at the Fermi level, in states per spin per Ry per
cell. `el.phonons` is the phonon at $\mathbf q$ that the coupling was computed
with.

At $\mathbf q = (1/2, 0, 0)\,2\pi/a$, halfway to X, the two transverse modes are
at 140.08 cm$^{-1}$ and the longitudinal one at 216.46 cm$^{-1}$. At the smallest
broadening, 0.02 Ry, the mesh finds only a few pairs of states at the Fermi
level. These few pairs give the longitudinal mode 6.46 GHz, a fifth of its
converged value, and the transverse modes almost nothing (0.0002 GHz). So 0.02 Ry
is too small for the $8\times8\times8$ mesh, and this is not physics. From
0.06 Ry the longitudinal linewidth stays near 30 GHz (31.81, 30.65 and 29.30 GHz)
and its $\lambda$ near 0.28, while the transverse one still grows from 4.6 to
7.3 GHz. A linewidth of 30 GHz is 1 cm$^{-1}$, so the longitudinal mode is
sharp, with a half-width of 0.5 per cent of its frequency.

![The phonons of aluminium and their linewidths along L-Gamma-X.](img/phonons_linewidth.png#only-light)
![The phonons of aluminium and their linewidths along L-Gamma-X.](img/phonons_linewidth-dark.png#only-dark)

Here we computed the coupling at 12 wavevectors from L to X on the
$8\times8\times8$ mesh, in 485 s on one core. $\Gamma$ itself is missing, because
the coupling at $\mathbf q = 0$ gives an error: its acoustic modes have zero
frequency, and we have no reference for it. For the phonons at the zone centre
you use `get_phonons()`. On the left we see the branches, which go from 147 and
314 cm$^{-1}$ at L to 202 and 329 cm$^{-1}$ at X. On the right we see the
linewidths, at $\sigma = 0.10$ Ry (solid) and 0.04 Ry (dotted). The
longitudinal mode couples much more than the transverse ones, with a linewidth
up to 44 GHz while the transverse ones stay below 11 GHz, because it compresses
the crystal and so changes the potential that the electrons feel. The dotted curve jumps
from point to point, from 82.6 GHz at $(0.75, 0, 0)$ to 10.7 GHz at the next
point, so at 0.04 Ry this mesh does not sample the Fermi surface and the solid
curve is the one to read.

We checked this mesh by running three wavevectors again on a
$12\times12\times12$ mesh. At $\sigma = 0.10$ Ry the longitudinal linewidth moves
little: 30.65 to 30.46 GHz at $(0.5, 0, 0)$ and 36.47 to 35.73 GHz at
$(0.625, 0, 0)$. The frequencies move more, and they are not converged on the
$8\times8\times8$ mesh. The longitudinal mode goes from 216.46 to 226.28 cm$^{-1}$
at $(0.5, 0, 0)$ and from 234.99 to 257.93 cm$^{-1}$ at $(0.625, 0, 0)$, so the
kink of the longitudinal branch at that point in the figure comes from the mesh.
Near $\Gamma$, at $(0.125, 0, 0)$, the transverse mode goes from 32.13 to
38.54 cm$^{-1}$, which is 20 per cent. For a real metal you check the mesh and
the smearing `degauss` of the SCF together, since both set the Fermi surface.

??? example "Code of this figure (docs/figures/phonons_linewidth/)"

    ```python title="compute.py"
    --8<-- "phonons_linewidth/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "phonons_linewidth/plot.py"
    ```

## The response to a strain

The third perturbation is a homogeneous strain $\varepsilon_{ij}$, which deforms
the cell and carries the atoms with it. Its first-order response is the change
of the occupied states and of the density, $\partial\psi/\partial\varepsilon_{ij}$
and $\partial n/\partial\varepsilon_{ij}$, and the change of the band energies,

$$
\Xi_{n\mathbf k,ij} = \frac{\partial \varepsilon_{n\mathbf k}}{\partial \varepsilon_{ij}} ,
$$

which are the deformation potentials, meaning how far a strain moves each band.
They are what optical absorption and photoluminescence under pressure measure. A
deformation potential of one band alone has no meaning in a periodic solid,
because the average electrostatic potential of the crystal is not defined, so
only the difference between two bands is a physical number. We compute the
response with `silicon.get_strain_response()`, and here we take the change of
the valence band width at $\Gamma$, from the lowest band to the top triplet,
under a uniform strain $e$ along all three axes:

```python
strain = silicon.get_strain_response()
d = strain.deigenvalues[:, :, 0, 0]          # spin 0, k = Gamma, in Ry
hydro = d[0, 0] + d[1, 1] + d[2, 2]          # a uniform strain e on all three axes
width = (hydro[1:4].mean() - hydro[0]) * RY_TO_EV
print(strain.converged, strain.deigenvalues.shape)
print(f"d(valence band width)/de at Gamma: {width:.2f} eV")
```

```
True (3, 3, 1, 64, 4)
d(valence band width)/de at Gamma: -20.93 eV
```

`strain.deigenvalues` has the shape (3, 3, spin, k-point, occupied band), in Ry
per unit strain, and the first k-point of this unshifted mesh is $\Gamma$. Only
the occupied bands are in it, so a band gap deformation potential is not
available this way. The valence band of silicon is 12.08 eV wide at $\Gamma$, and
it gets narrower as the crystal expands, by 20.93 eV per unit $e$. As a
reference, a free-electron band has a width proportional to $V^{-2/3}$, which
gives $-2 \times 12.08 = -24.2$ eV, so the valence band of silicon follows the
free-electron picture roughly. In the degenerate top triplet we take the average
of the three bands, since the single values inside a degenerate set depend on the
basis chosen in it. The same response gives the clamped-ion elastic constants,
which we compute in the page about stress with `get_elastic_constants()`.

## What a harmonic, static response leaves out

The phonons of this page are harmonic, and the electrons follow the atoms at
every instant. So three things are outside it. The first one is the
anharmonicity. Two phonons do not meet in a harmonic crystal, so there is no
linewidth from the decay of a phonon into two others, no change of the
frequencies with temperature and no thermal expansion. In an insulator this
decay gives most of the measured linewidth. The second one is the adiabatic
assumption. In a metal the electrons need a time to follow the atoms, and in a
few cases, for example in doped graphene, the measured frequency is not the
adiabatic one. The third one is the functional. The gap of LDA and GGA is too
small, so the electrons screen too much, and $\epsilon^\infty$ comes out too
large, often by about ten per cent in a converged calculation. The phonon
frequencies are better, usually within a few per cent. Also the linewidth that
we compute in a metal is only the decay into electron-hole pairs.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Insulators only for the field.** The dielectric constant and the Born
      charges are for insulators, and a metal gives an error, because
      $\epsilon^\infty$ is not defined there.
    - **Phonons at $\mathbf q$ need the whole k-mesh.** They need `nosym`, and
      we run them with `noinv` and on an unshifted mesh. They work for
      norm-conserving datasets and an LDA functional. Ultrasoft and PAW
      datasets and a GGA functional such as PBE give an error.
    - **No interpolation.** The code does not interpolate the force constants,
      so a dispersion is one calculation per wavevector.
    - **No Hubbard $U$ in the linear response.** Every linear response gives an
      error for a Hubbard $U$, for a potential-only meta-GGA (`tb09`, `bj06`),
      and for a ground state converged with a magnetic field or a constrained
      moment. The phonons at $\Gamma$ by finite displacements,
      `get_phonons(method="finite")`, work with a $U$, because they need only
      the forces. They give the matrix without the LO-TO splitting.
    - **The electron-phonon coupling is for one $\mathbf q$.** It needs a metal
      with `nspin = 1` and $\mathbf q \neq 0$. There is no Eliashberg function
      $\alpha^2F(\omega)$, no $\lambda$ averaged over the zone and no $T_c$.
    - **The strain response is clamped-ion.**

??? note "All the limits of the responses, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **Every response**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A ground state converged with a magnetic field or a constrained moment | Error | The field the ground state converged under is not the one in the input, so you run the ground state again without them. |
    | A Hubbard $U$ | Error | |
    | A potential-only meta-GGA (`tb09`, `bj06`) | Error | It has no total energy to differentiate. |
    | A metal with tetrahedra or with `occupations = 'from_input'` | Error | For a metal the response needs a smearing. |
    | A spin-polarized or noncollinear run with fixed occupations, when the filling cuts a degenerate multiplet | Error | This means that the gap to the first empty band is below $10^{-5}$ Ry, as in an atom with Hund's rule. Which member of the multiplet is occupied is then arbitrary, so you occupy the whole shell or use a smearing. |
    | `tot_magnetization` with a smearing | Error | The two spin channels then have two Fermi levels. |
    | The screened response of a magnetic system with vacuum, with a GGA | Error | The exchange-correlation kernel is infinite where one spin channel is empty. With the LDA it works. |
    | With `nosym`, a shifted k-mesh for the dielectric constant, the Born charges, the phonons at $\Gamma$, the Raman tensors, the strain response or the electrostriction tensors | Error | They need an unshifted k-mesh, because a shifted mesh does not have the symmetry of the crystal. |

    **The phonons at $\Gamma$ by finite displacements**, `get_phonons(method="finite")`

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A Hubbard $U$, and every other regime where the forces work | Works | One SCF per displaced crystal, and the forces of each. Where the forces give an error, this gives the same error. |
    | A polar crystal | Works, without the LO-TO splitting | The displaced cell is periodic, so its field is too. The splitting needs the Born charges and $\epsilon^\infty$. |
    | A displaced run with a $U$ whose occupation matrix moved more than `max_ns_distance` (0.2 per atom) from the undisplaced one | Error | The run converged to another orbital state, so the difference of the forces is not a derivative. Take a smaller `displacement`. |
    | A ground state that did not converge | Error | The displaced runs start from it. |
    | `displaced_calculation=` that uses symmetry | Error | A displaced crystal has less symmetry, so the displaced runs need `nosym`. |
    | The undisplaced crystal on the k-points of the displaced runs has other forces (above $10^{-4}$ Ry/bohr) or another `ns` (above `max_ns_distance`) than the run you started from | Error | The displaced runs would describe another state or another sampling. If the reference was converged loosely, converge it tighter. |
    | `starting_ns` or another start given to `get_phonons(method="finite")` | Error | The displaced runs start from the converged state. Seed that state with `get_scf(starting_ns=...)`. |
    | A shifted k-mesh or a list of k-points | Works | The displaced runs sum all the images of these points under the symmetry, as the undisplaced run does. |
    | The acoustic sum rule | Not imposed | `acoustic_sum_rule=True` imposes it. |
    | `use_spinflip`, or k-point pools (`DEFUQUMAT_POOLS`) | Error | Not measured with this route. |

    **The dielectric constant and the Born charges**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | An insulator | Works | |
    | A metal | Error | $\epsilon^\infty$ is not defined there. |
    | `nspin = 2` | Works | |
    | A noncollinear or spin-orbit run with no net magnetization | Works | With norm-conserving, ultrasoft and PAW datasets. |
    | A noncollinear run with a magnetization | Error | |

    **Phonons at the zone centre**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `nspin = 2` | Works | |
    | A noncollinear or spin-orbit run without a net magnetization | Works | |
    | A noncollinear or spin-orbit run with a magnetization | Error | |
    | An ultrasoft or PAW metal with one spin channel and `nosym`, for the whole cell | Works | |
    | An ultrasoft or PAW metal with symmetry, for `nspin = 2` or for a subset of the atoms (`atoms=`) | Error | |
    | With symmetry, the phonons of a part of the atoms (`atoms=`) | Needs a set of atoms that the symmetry operations map onto itself | For another set you get an error, and it names the smallest such set that contains yours. With `nosym` any set works. You can also get the phonons of a part of the atoms from the response that the Raman tensors keep (`keep_internals=True`). |
    | The phonons of a slab | Use a dense grid finer than the one the SCF needs | See the bismuthene check in the next note. |

    **Phonons at any wavevector**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A run without `nosym` | Error | The phonons at $\mathbf q$ need the whole k-mesh, because the response would have to be averaged over the small group of $\mathbf q$, which is not the group of the crystal. We run them with `noinv` as well and on an unshifted mesh, which is the mesh that is closed under the point group. |
    | An explicit `K_POINTS` list | Error unless it is the whole mesh, every point at the same weight | For example, the half of a mesh that time reversal keeps, written out as a list, gives an error. |
    | Ultrasoft and PAW datasets | Error | |
    | A GGA functional such as PBE, with and without spin | Error | With a GGA the result at $\mathbf q$ was wrong by tens of cm$^{-1}$, so you use an LDA functional. |
    | Spinors, spin spirals, DFT+U and `nosource`, and a potential-only meta-GGA (`tb09`, `bj06`) | Error | As every response does. |
    | A norm-conserving dataset with a nonlinear core correction | Works | |
    | `nspin = 2` in an insulator, with the LDA | Works | |
    | A spin-polarized metal | Error | |
    | `nspin = 2` together with a nonlinear core correction | Error | We have not checked the two together. |
    | A metal at $\mathbf q = 0$ | Works | There the Fermi level moves, and the code moves it as `ph.x` does. |
    | A metal at a reciprocal lattice vector other than zero | Error | You use $\mathbf q = 0$ instead. |
    | A dispersion between the computed wavevectors | Not in the code | There is no interpolation of the force constants, so a dispersion is one calculation per wavevector. |

    **Electron-phonon coupling**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A metal with `nspin = 1` at $\mathbf q \neq 0$ | Works | The electron-phonon coupling works only for `nspin = 1`. |
    | An insulator | Error | There are no states at the Fermi level. |
    | $\mathbf q = 0$ | Error | Its acoustic modes have zero frequency, and we have no reference for it. |
    | Everything that the phonons at $\mathbf q$ refuse | Error | |
    | The Eliashberg function $\alpha^2F(\omega)$, $\lambda$ averaged over the zone, $T_c$ | Not in the code | |

    **The strain response and the elastic constants**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The relaxation of the atoms in the strained cell | Not computed | The strain response is clamped-ion. |
    | Norm-conserving, ultrasoft and PAW datasets | Works | So do the elastic constants, which also need the whole k-mesh. |
    | An insulator at `nspin = 2` with the LDA | Works for both | |
    | A spinor with no magnetization and a norm-conserving dataset | Works for both | |
    | A magnet at `nspin = 2` | The strain response works, the elastic constants give an error | The elastic constants of a magnet give an error, also for an antiferromagnet with `tot_magnetization = 0`, because we have not checked them. |
    | A cell with no magnetization that you start with a moment | Works | |
    | A GGA at `nspin = 2`, a spinor with a magnetization, an ultrasoft or PAW spinor | Error for both | |
    | A metal with a smearing | Works for both with a norm-conserving dataset and `nspin = 1` only | The highest band must be empty. The page about stress has the details. |

    **Third derivatives and other quantities from these responses**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The Raman tensors, the piezoelectric tensor and the electrostriction tensors of a noncollinear or spin-orbit run without a magnetization | Works | The pages about Raman spectra and about piezoelectricity give the checks and the limits. |
    | The same for `nspin = 2` | Error | |
    | The strain response and the elastic constants for `nspin = 2` and for a spinor | Works | With the limits of the table above and of the page about stress. |
    | The static $\chi^{(2)}$ and the electro-optic tensor from this response | Error | The term $\langle u_i\vert r_k\vert u_j\rangle$, where the field sits between two first-order states, has nothing to build it from. The Raman tensors do not need this term and they work. |

    **Memory**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The phonons in `memory_mode = 'memory'`, the default | Works | The phonons walk the k-points in chunks. |
    | A spinor without a magnetization | Works | It walks the k-points in chunks too. A fully relativistic PAW dataset and a metal are the exceptions: they hold every k-point in memory at once, as the next line says. |
    | `nspin = 2`, an ultrasoft or PAW metal, a subset of the atoms with symmetry, a sawtooth field, a spinor metal or a spinor with a fully relativistic PAW dataset, and a metal at $\mathbf q = 0$ through `get_phonons_at_q()` | Works, with every k-point in memory at once | These cases were checked only with every k-point in memory at once, so the code holds every k-point for this step. On a CPU this costs what `memory_mode = 'speed'` costs. On a GPU, or with a streamed wavefunction store, it puts all the wavefunctions on the card, and it gives a warning. |

??? note "What we checked, and the numbers"

    We checked the phonons at $\Gamma$ with spin-orbit coupling on bismuthene
    against `ph.x`, through the spin-orbit shift. This is the frequency with
    spin-orbit coupling minus the frequency of the same slab with the scalar
    dataset.

    | What we checked | Against | Agreement |
    |---|---|---|
    | The spin-orbit shift of the $E_{2g}$ mode of bismuthene | `ph.x` | 0.09 cm$^{-1}$. The shift also moves with the grid at 160 Ry, so this agreement compares the two codes on the same grid. |
    | The spin-orbit shift of the $B_{1g}$ mode of bismuthene | `ph.x` | 0.71 cm$^{-1}$. |
    | The $B_{1g}$ mode itself | `ph.x` | It is 2.4 cm$^{-1}$ above `ph.x`, and in the scalar run it is 1.7 cm$^{-1}$ above, so this offset is not from the spinor. Both routes share it, and it comes from the dense grid of this slab at `ecutrho = 160` Ry. |
    | The out-of-plane on-site force constant of this slab | A finite difference of the energy | It differs by about 10 per cent at `ecutrho = 160` Ry, and the modes move by several cm$^{-1}$ when the whole slab is shifted by half a grid step. At `ecutrho = 320` Ry the difference is 1 to 2 per cent. |
    | The phonons at $\mathbf q$ for `nspin = 2` with the LDA, on a magnetic hydrogen chain | The same chain doubled, at $\Gamma$ | We give no number for it. |
    | The strain response of a magnet at `nspin = 2`, triplet O2 | A finite difference of the density | About 1e-4 in each spin channel. |
    | The phonons at $\Gamma$ by finite displacements of silicon, 16 Ry, 4x4x4 | `get_phonons()` on the same cell | The optical mode 0.03 cm$^{-1}$ lower (516.82 against 516.85 cm$^{-1}$), the force constants within 4.1e-5 Ry/bohr$^2$. At $h = 0.01$ bohr the mode is 0.015 cm$^{-1}$ higher. |
    | The same for AlAs, a polar crystal | `get_phonons()`, which also has no LO-TO term | The optical mode 0.025 cm$^{-1}$ lower (366.33 against 366.35 cm$^{-1}$), the force constants within 4.3e-5 Ry/bohr$^2$. |
    | The force on oxygen that an orbital order allows in FeO with $U$, 2x2x2 | A central difference of the energy | The force is $7.98\times10^{-3}$ Ry/bohr on the pair of oxygens, and the difference agrees to $3\times10^{-6}$ at $h = 0.005$ bohr and to $1.6\times10^{-5}$ for $h$ up to 0.04 bohr. In the $a_{1g}$ state the same force is $3\times10^{-6}$, as the threefold axis requires. |

## Things to try

- **Make the atoms heavier.** Change `masses={"Si": 28.086}` to
  `masses={"Si": 72.63}`, the mass of germanium, and compute the phonons at
  $\Gamma$ again. The force constants do not change. By which factor does the
  optical frequency fall, and why is the measured line of germanium, at about
  300 cm$^{-1}$, not at this frequency?
- **Go halfway to X.** Compute the phonon of silicon at `q=(0.5, 0, 0)` with
  `q_cartesian=True`. Which of the six frequencies belong to the acoustic
  branches, and is the longitudinal acoustic one at half of its value at X, as
  it would be on a straight line?

The notebooks for this page are
[19, linear response](https://github.com/joselado/defuqumat/blob/master/notebooks/19_linear_response.ipynb),
[20, phonons](https://github.com/joselado/defuqumat/blob/master/notebooks/20_phonons.ipynb)
and
[49, electron-phonon coupling](https://github.com/joselado/defuqumat/blob/master/notebooks/49_electron_phonon.ipynb).
