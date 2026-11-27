# Stress and the cell

What does a crystal do when we squeeze it? In this page we first see how the
energy of a crystal depends on its volume and on its shape, and where pressure
and strain change a material. Then we compute the stress tensor of silicon and
its equation of state, which gives the lattice constant that diffraction
measures. We relax a cell at a pressure that a diamond anvil cell reaches, and we
compute the elastic constants, which give the speed of sound.

| | In short |
|---|---|
| **What we compute** | The stress tensor $\sigma_{ab}$ and the pressure, the equation of state $E(V)$, the cell relaxed at an applied pressure, and the elastic constants $C_{ijkl}$ |
| **What measures it** | X-ray diffraction gives the lattice constant, and in a diamond anvil cell it gives the volume at each pressure. Ultrasound and Brillouin scattering give the speed of sound, and so the elastic constants. |
| **Where it appears** | Silicon and its transition under pressure, diamond, strained films on a substrate, the hydrides that superconduct at megabar pressure |
| **The calls** | `calc.get_stress()`, `calc.get_relax(variable_cell=True)`, `calc.get_elastic_constants()` |

## One coordinate: the volume

Let us take the simplest deformation, a crystal that we squeeze by the same
amount in all directions. Then it has one coordinate, its volume $V$, and its
energy is a curve $E(V)$. When the atoms are too close the energy is high, and
when they are too far apart the bonds are stretched and the energy is high
again. So the curve has a minimum at a volume $V_0$, the equilibrium volume. The
pressure is minus the slope of this curve:

$$
P = -\frac{dE}{dV} ,
$$

meaning that a crystal smaller than $V_0$ has a positive pressure, because its
energy falls when it expands. This is the force of the page about
[forces](forces.md), with the volume in the place of the position of an atom.

![Sketch: the energy of a crystal against its volume, with the minimum, the slope and the curvature, and the enthalpy at an applied pressure.](img/stress_sketch_eos.png#only-light)
![Sketch: the energy of a crystal against its volume, with the minimum, the slope and the curvature, and the enthalpy at an applied pressure.](img/stress_sketch_eos-dark.png#only-dark)

The left panel is a model curve, the Birch-Murnaghan equation of state. The
dot at the bottom is the minimum, where the pressure is zero. The short straight
line is the tangent at a smaller volume. Its slope is negative, so the pressure is positive
there and the crystal wants to expand. The dashed line is a parabola with the
same curvature at the minimum. The curvature says how hard the crystal is to
compress, and it is the bulk modulus, $B = V\,d^2E/dV^2$. The curve is not
symmetric. It is steeper than the parabola on the left and softer on the right,
because it costs more to push atoms together than to pull them apart. We come
back to the right panel in the section about the relaxation at a pressure.

??? example "Code of this figure (docs/figures/stress_sketch_eos/)"

    ```python title="plot.py"
    --8<-- "stress_sketch_eos/plot.py"
    ```

A crystal can change more than its volume. Each of its lengths can change, and
also each of the angles between its axes. So the volume becomes a matrix, the
strain $\epsilon$, and the pressure becomes a matrix too. This is the stress
tensor. The second derivatives become a table of numbers, the elastic constants.
The bulk modulus is one combination of them.

## Where pressure and strain matter

- **Silicon under pressure.** At about 11 GPa, which is 110 kbar, silicon leaves
  the diamond structure. Each atom then has six neighbours and not four, the
  volume falls by about a fifth, and the crystal is a metal. X-ray diffraction
  in a diamond anvil cell sees the new structure.
- **Diamond.** Its bulk modulus is about 440 GPa, against about 98 GPa for
  silicon. It is one of the least compressible crystals and also the hardest
  one, and the anvils of a pressure cell are made of it.
- **Strained films.** A thin film that grows on a substrate takes the lattice
  constant of the substrate in the plane, so it is under a strain of up to a few
  per cent. A strain changes the bands. In silicon grown on a silicon-germanium
  alloy the electrons are more mobile, and transistors use this.
- **Hydrides at megabar pressure.** Under about 150 GPa, hydrogen sulfide H$_2$S
  forms the phase H$_3$S, which is a superconductor at about 200 K. Pressure is here a way to make a
  crystal that does not exist at ambient conditions.
- **Sound.** A sound wave is a strain that travels, so its speed is
  $\sqrt{C/\rho}$ with an elastic constant $C$ and the density $\rho$. In silicon
  a longitudinal wave along a cubic axis travels at about 8.4 km/s. Ultrasound
  and Brillouin scattering measure it.

## The stress tensor

We now write the strain and the stress for a general deformation. We deform the
cell with a small strain $\epsilon$, so each lattice vector becomes
$\mathbf a_i \to (1 + \epsilon)\,\mathbf a_i$.

![Sketch: a strain that changes a length, a strain that changes an angle, and the sign of the stress.](img/stress_sketch_strain.png#only-light)
![Sketch: a strain that changes a length, a strain that changes an angle, and the sign of the stress.](img/stress_sketch_strain-dark.png#only-dark)

In the left panel the element $\epsilon_{xx}$ makes the cell longer along $x$.
In the middle panel the elements $\epsilon_{xy} = \epsilon_{yx}$ change the
angle between the axes and keep the lengths, to first order. The dashed square
is the cell before the strain. The matrix $\epsilon$ is symmetric, because its
antisymmetric part is a rotation of the whole crystal, which costs no energy.

??? example "Code of this figure (docs/figures/stress_sketch_strain/)"

    ```python title="plot.py"
    --8<-- "stress_sketch_strain/plot.py"
    ```

The stress is the derivative of the energy with respect to the strain, per
volume:

$$
\sigma_{ab} = -\frac{1}{\Omega}
  \left.\frac{\partial E}{\partial \epsilon_{ab}}\right|_{\psi\ \text{fixed}},
\qquad
P = \tfrac13\,\mathrm{tr}\,\sigma .
$$

As for the forces, the wavefunctions stay fixed, because the energy is
stationary in them, and we take this derivative with automatic differentiation.
A positive pressure means that the crystal wants to expand, as in the right
panel of the sketch, where the cell is smaller than at equilibrium and it pushes
outward. This is the sign of `pw.x`. The stress tells us whether the lattice
constant is at its equilibrium, and it is what a diamond anvil cell or a
strained substrate puts on the crystal. We compute it with `calc.get_stress()`:

```python
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.20 * bohr               # the lattice constant of silicon

def silicon_cell(ecut, kmesh, **qe):
    """Silicon in the diamond structure, with the cutoff in Ry."""
    return Calculator.from_keywords(
        lattice="fcc", a=a, coordinates="angstrom",
        atoms=[("Si", (0, 0, 0)), ("Si", (0.25 * a, 0.25 * a, 0.25 * a))],
        pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=ecut * RY_TO_EV, kmesh=kmesh, qe=qe)

calc = silicon_cell(40.0, (4, 4, 4), electrons={"conv_thr": 1e-10})
stress = calc.get_stress()
print(stress.kbar.diagonal().round(3))    # xx, yy, zz in kbar
print(f"pressure {stress.pressure_kbar:.2f} kbar")
```

```
[7.37 7.37 7.37]
pressure 7.37 kbar
```

We use silicon three times in this page, with three cutoffs and k-meshes, so we
build it with a small function. The keywords are in angstrom and eV, and we
convert the 10.20 bohr and the cutoff in Ry.

`stress.kbar` is the tensor in kbar, and `stress.tensor` the same in
Ry/bohr$^3$. The cubic symmetry makes the tensor diagonal with three equal
entries, and the three printed entries are indeed equal. `calc.get_stress(terms=True).terms` gives
the kinetic, Hartree, local, nonlocal, exchange-correlation and Ewald parts. If
the input has `tstress = .true.`, the SCF already computes the stress and
`get_stress()` returns it.

## The equation of state

We now get the pressure in a second way. The pressure is also $P = -dE/dV$, a
derivative along a series of separate SCF runs at different volumes. This curve
$E(V)$ is the equation of state, the curve of the first sketch, now from first
principles. Its minimum is the equilibrium volume, and its
curvature gives the bulk modulus, $B = V\,d^2E/dV^2$.

![The equation of state of silicon, and the pressure from the stress and from -dE/dV.](img/stress_eos.png#only-light)
![The equation of state of silicon, and the pressure from the stress and from -dE/dV.](img/stress_eos-dark.png#only-dark)

The left panel is the total energy of silicon against the volume, at 40 Ry, for
nine lattice constants from 0.96 to 1.04 times 10.20 bohr. The right panel shows
the pressure in two ways. The line with points is the pressure from the stress,
one SCF per volume. The dashed line is $-dE/dV$ along the curve on the left,
which uses central differences, so it has no value at the two end points. On the
seven inner volumes the two agree to 1.9 kbar or better, on a pressure from
$-65$ to 115 kbar there. The difference comes from the finite difference along the
curve and from the Pulay stress, below. The pressure is zero at 267.5
bohr$^3$, a lattice constant of 10.23 bohr, which is the equilibrium of silicon
in LDA with this pseudopotential. The measured lattice constant is 10.26 bohr.

The Pulay stress is an error of the basis. At a fixed `ecutwfc`, a larger cell
holds more plane waves, so the energy also falls because the basis gets better.
On this cell it is about 44 kbar at 12 Ry, 1.1 kbar at 40 Ry and 0.11 kbar at
60 Ry. So you should converge the cutoff on the stress, not only on the energy,
before you trust a lattice constant.

??? example "Code of this figure (docs/figures/stress_eos/)"

    ```python title="compute.py"
    --8<-- "stress_eos/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "stress_eos/plot.py"
    ```

## Relaxing the cell at a pressure

Let us now relax the cell. `get_relax(variable_cell=True)` is the `vc-relax` of
`pw.x`, which moves the atoms and the lattice vectors together and minimizes the
enthalpy

$$
H = E + P\,\Omega .
$$

$P$ is the applied pressure, `press` in the `&cell` namelist, in kbar. The right
panel of the first sketch shows what the term $P\,\Omega$ does. It adds a
straight line to $E(V)$, so the minimum moves to a smaller volume, to the point
where the slope of $E(V)$ is $-P$. In the model curve a pressure of a tenth of
the bulk modulus makes the volume 8% smaller. At the
minimum of $H$ the stress is $\sigma = P\,\mathbf 1$, so a relaxed crystal
carries the applied pressure and not zero stress. Here we relax the eight-atom
cubic cell of silicon at 100 kbar, which is about a tenth of its bulk modulus:

```python
fcc = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
sites = fcc + [(x + 0.25, y + 0.25, z + 0.25) for x, y, z in fcc]
cell = Calculator.from_keywords(
    lattice="cubic", a=a, atoms=[("Si", site) for site in sites],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=24.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"electrons": {"conv_thr": 1e-10}, "cell": {"press": 100.0}})
result = cell.get_relax(variable_cell=True)

print(f"{result.nsteps} steps")
print(f"volume {result.steps[0].volume:.2f} -> {result.volume:.2f} bohr^3")
print(f"enthalpy {result.enthalpy:.8f} Ry")
print(f"Pulay error {result.pulay_error:.1e} Ry")
```

```
4 steps
volume 1061.21 -> 972.47 bohr^3
enthalpy -62.71117414 Ry
Pulay error 2.4e-03 Ry
```

With `Calculator.from_keywords` the `&cell` namelist goes in the `qe`
dictionary, in the units of `pw.x`. We see that the volume falls by 8%, close to
the model curve. The relaxation runs in the plane-wave basis
of the first cell, and at the end the code runs one more SCF in the basis of the
relaxed cell. The energy difference between the two is `result.pulay_error`, the
error of the fixed basis, and if it is large, the relaxed volume is not
converged in the cutoff. `result.cell` holds the relaxed lattice vectors in
bohr, and `result.stress` the stress at the end. `cell_dofree` in `&cell`
chooses which parts of the cell can move, as in `pw.x`.

## Elastic constants

Finally we compute the elastic constants, the second derivative of the energy
with respect to the strain:

$$
C_{ijkl} = \frac{1}{\Omega}\,\frac{\partial^2 E}{\partial \epsilon_{ij}\,\partial \epsilon_{kl}} .
$$

They give the speed of sound, which ultrasound and Brillouin scattering measure.
A cubic crystal has three independent ones.

![Sketch: the three elastic constants of a cubic crystal, and an atom that moves inside a strained cell.](img/stress_sketch_elastic.png#only-light)
![Sketch: the three elastic constants of a cubic crystal, and an atom that moves inside a strained cell.](img/stress_sketch_elastic-dark.png#only-dark)

In the left panel we pull the cell along $x$ and hold its other lengths. The
crystal answers along $x$ with a stress $-C_{11}\epsilon$, which pulls back, and
it also pulls across, with $-C_{12}\epsilon$. The minus sign is the sign of the
stress on this page, $\sigma = -(1/\Omega)\,\partial E/\partial\epsilon$, where a
positive stress is a pressure. In the middle panel a shear makes one diagonal of
the cell longer and the other one shorter, and the crystal answers with a stress
$-2C_{44}\epsilon_{xy}$, which also pulls back. The right panel shows something that a cell with two
atoms can do and a cell with one atom cannot. It is a planar model, an atom with
three bonds of the same length, pulled along one of them. If the atom keeps its
place in the cell, the bond along the pull takes most of the strain. If the atom
is free, it moves along the pull by $u$ until the three bonds share the strain.
This lowers the energy, so it lowers the elastic constant.

??? example "Code of this figure (docs/figures/stress_sketch_elastic/)"

    ```python title="plot.py"
    --8<-- "stress_sketch_elastic/plot.py"
    ```

We compute them from the linear response of the wavefunctions to a strain, in
one calculation and with no strained cells, with
`silicon.get_elastic_constants()`:

```python
silicon = silicon_cell(12.0, (2, 2, 2), system={"nosym": True, "noinv": True},
                       electrons={"conv_thr": 1e-12, "mixing_beta": 0.7})
c = silicon.get_elastic_constants()
C = c.voigt                                # 6 x 6, Voigt notation, GPa
print(f"C11 = {C[0, 0]:.1f}   C12 = {C[0, 1]:.1f}   C44 = {C[3, 3]:.1f} GPa")
print(f"bulk modulus {c.bulk_modulus:.1f} GPa")
```

```
C11 = 209.4   C12 = 68.0   C44 = 134.0 GPa
bulk modulus 115.1 GPa
```

`c.voigt` is the $6\times6$ matrix in Voigt notation, in GPa, and `c.tensor` the
full tensor in Ry/bohr$^3$. The measured values of silicon are $C_{11} = 165.7$,
$C_{12} = 63.9$ and $C_{44} = 79.6$ GPa, and two things make the numbers here
larger. First, this cell has a 12 Ry cutoff and a $2\times2\times2$ mesh, which
is far from converged. Second, the elastic constants here are clamped-ion,
meaning that the atoms keep their crystal coordinates inside the strained cell.
In the diamond structure this is the full answer for $C_{11}$ and $C_{12}$, by
symmetry, but for $C_{44}$ it is not. A shear strain moves the two atoms of the
cell against each other, and this internal relaxation lowers $C_{44}$. This is
the right panel of the sketch. A pull along the cube diagonal of silicon
contains a shear, and one of the four bonds of each atom is along it.

## What a static cell leaves out

The cell of this page is at rest and at zero temperature, so three things are
outside it. The first one is the motion of the nuclei. Their zero-point motion
and, at a finite temperature, their thermal motion push most crystals to a
larger volume, and the elastic constants fall when the crystal warms up. Both need the
phonons at several volumes. The second one is the functional. LDA gives lattice
constants that are a little too small and PBE a little too large, by about one
per cent, and an error of one per cent in the lattice constant moves the bulk
modulus by about ten per cent. The third one is the structure itself. A
relaxation keeps the structure that it starts from, so silicon stays in the
diamond structure at any pressure. To find the pressure of a transition you
relax both structures and compare their enthalpies. Also the elastic constants
here are clamped-ion, so a constant that moves the atoms inside the cell, as
$C_{44}$ of silicon, comes out too large.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **The elastic constants are clamped-ion.** The atoms keep their crystal
      coordinates in the strained cell.
    - **The elastic constants need the full k-mesh.** They need `nosym` and an
      unshifted Monkhorst-Pack grid. A symmetry-reduced k-set and a shifted grid
      give an error.
    - **No elastic constants of a magnet.** A nonzero `tot_magnetization` and
      an antiferromagnet give an error, because we have not checked them.
    - **A metal needs a smearing and one empty band.** The elastic constants of
      a metal work with a smearing, a norm-conserving dataset and `nspin = 1`,
      and the highest band must be empty.
    - **No stress without an energy, and none in an electric field.** A
      potential-only meta-GGA (`tb09`, `bj06`) has no stress, and an electric
      field (`tefield` or `lelfield`) gives no stress and so no `vc-relax`.
    - **Only BFGS moves the cell.** A `vc-relax` with `cell_dynamics = 'none'`,
      `'damp-w'` or `'damp-pr'` gives an error.

??? note "All the limits of the stress and the elastic constants, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The elastic constants: datasets, memory and k-mesh**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Norm-conserving, ultrasoft and PAW datasets | Works | |
    | An ultrasoft or PAW dataset in `memory_mode='memory'`, the default | Works, with every k-point in memory at once | The code then holds every k-point for this step. On a CPU this costs what `memory_mode='speed'` costs. On a GPU, or with a streamed wavefunction store, it puts all the wavefunctions on the card, and it gives a warning. |
    | A symmetry-reduced k-set | Error | The elastic constants need the full k-mesh (`nosym`). |
    | A shifted grid with `nosym` | Error | The full k-mesh must be an unshifted Monkhorst-Pack grid, because a shifted grid does not have the symmetry of the crystal. |
    | The relaxation of the atoms inside the strained cell | Not computed | The elastic constants are clamped-ion only. The page [Strain and polarization couplings](piezo.md) has the other strain responses, which also work for ultrasoft and PAW. |

    **The elastic constants with spin**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | An insulator at `nspin = 2` with the LDA and no magnetization | Works, on all three kinds of dataset | |
    | A noncollinear or spin-orbit run with no magnetization and a norm-conserving dataset | Works | |
    | A magnet, meaning a nonzero `tot_magnetization` | Error | We have not checked it. |
    | An antiferromagnet, whose two spin densities differ while the total moment is zero | Error | We have not checked it. To find an antiferromagnet, the code compares the two spin densities of the SCF. |
    | A cell with no magnetization that you start with a moment | Works | It keeps a small difference between the two spin densities. The code accepts a difference up to the square root of `conv_thr`, and at least 1e-8, relative to the largest density. For example, at `conv_thr = 1e-6` it accepts up to 1e-3. |
    | `elastic_constants` called by yourself with `nspin = 2` | Needs the density and `conv_thr` | You give it the density of the SCF and `ground_state_conv_thr=scf.conv_thr`. Without the density it gives an error, and without `conv_thr` it accepts only 1e-8. |
    | A GGA at `nspin = 2`, a noncollinear magnetization, an ultrasoft or PAW spinor | Error | |

    **The elastic constants of a metal**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A metal with a smearing, a norm-conserving dataset and `nspin = 1` | Works | A metal also needs every k-point in memory at once, and the code holds them in the same way. |
    | A metal with `nspin = 2` or with spinors | Error | |
    | Tetrahedra | Error | |
    | An ultrasoft or PAW dataset for a metal | Error | |
    | A highest band that holds an occupation above 1e-12 at any k-point | Error | The highest band must be empty, so you increase `nbnd`. This limit also gives an error for some cases that would be right. |
    | Fermi-Dirac smearing | Needs many more bands | It has a long tail. On `al2-metal.in` with `degauss = 0.05` it needs `nbnd = 17`, where the default is 7. The other smearings need one band more than the default, or none. |
    | A highest band between 4.97 and 5.20 times `degauss` above the Fermi level for Gaussian smearing, or between 4.47 and 5.20 for Marzari-Vanderbilt | Passes the check | This is the one case that the check does not catch. If `nbnd` then splits a degenerate pair of bands, the elastic constants are 2.7e-6 to 7.0e-6 off. |

    **A strain response that does not converge**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A strain response that did not converge | Error | A diverged response gives an elastic tensor that is not even symmetric under $C_{ijkl} = C_{klij}$. This happens mainly on a slab with vacuum, where the response diverges at `alpha_mix = 0.7`. |
    | The same with `mixing_mode='linear'` | Error | First try the default Anderson mixer. |
    | The same with the default mixer | Error | Use a larger `max_iterations` or a smaller `alpha_mix`, which you pass to `get_strain_response()`. |
    | `allow_unconverged=True` in `get_elastic_constants()` | Works | It turns the error off for a diagnostic run. |

    **The stress and the relaxation of the cell**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A potential-only meta-GGA (`tb09`, `bj06`) | No stress | Its total energy is not the minimum of any functional, so its derivative has no meaning. |
    | An electric field (`tefield` or `lelfield`) | No stress, and so no `vc-relax` | As in `pw.x`. |
    | The stress with k-point pools (`DEFUQUMAT_POOLS`) | Works | |
    | `get_stress(terms=True)` with k-point pools | Error | The split into terms needs every k-point at once, and a pool holds only its share. |
    | `get_stress(terms=True)` in `memory_mode='memory'` | Works | The split also takes every k-point at once, so it needs more memory than the total stress. |
    | A `vc-relax` with `cell_dynamics = 'none'` | Error | In `pw.x` this input keeps the cell fixed and moves only the ions, by damped dynamics. Our BFGS would also relax the cell and give another crystal. For the ions at a fixed cell you call `get_relax()` without `variable_cell`. |
    | The damped cell dynamics `'damp-w'` and `'damp-pr'` | Error | |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The elastic constants of silicon with two equal spin channels (`nspin = 2`), with norm-conserving, ultrasoft and PAW datasets | The `nspin = 1` result | About 1e-13 with all three, when we converge the response far beyond the default (`tr2 = 1e-24`, and `tr2 = 1e-28` for PAW). |
    | The elastic constants of silicon as a spinor without spin-orbit coupling | The `nspin = 1` result | About 1e-13. |
    | $C_{1111}$ of trigonal Se with spin-orbit coupling | A five-point difference of the energy | 2e-8. |
    | The difference between the two spin densities of a cell with no magnetization that starts with a moment, on the silicon cells we tried | The square root of `conv_thr` of the SCF | At most 0.3 times the square root of `conv_thr`. The magnets we tried have 0.3 to 1. |
    | The elastic constants of the metal `al2-metal.in` | A five-point difference of the free energy | 2e-7 with Marzari-Vanderbilt smearing, and about 1e-6 with Methfessel-Paxton, Gaussian or Fermi-Dirac smearing. |
    | The time of the elastic constants of `al2-metal.in` | | About 70 s on one core with 17 bands, against 40 s with 10 bands. |

## Things to try

- **Find the Pulay stress.** Change the cutoff of the first snippet from `40.0`
  to `12.0` and compute the stress again. Does the pressure move up or down, and
  by how much? What does the sign say about a lattice constant relaxed at 12 Ry?
- **Relax at another pressure.** Change `"press": 100.0` to `"press": 50.0` in
  the eight-atom cell. Is the change of the volume half of the 8% above? The
  curve $E(V)$ is not a parabola, so compare with the right panel of the first
  sketch.

The notebooks for this page are
[15, the stress tensor](https://github.com/joselado/defuqumat/blob/master/notebooks/15_stress.ipynb),
[23, variable-cell relaxation](https://github.com/joselado/defuqumat/blob/master/notebooks/23_variable_cell_relaxation.ipynb)
and
[21, electrostriction and the elastic constants](https://github.com/joselado/defuqumat/blob/master/notebooks/21_electrostriction.ipynb).
