# Forces and relaxation

Where do the atoms of a crystal want to be? In this page we first see why the
force on an atom is the slope of the total energy, and in which materials the
forces decide the structure. Then we compute the forces on the atoms of silicon,
we relax the structure to its minimum, which is what diffraction measures, and we
add the van der Waals attraction that holds the layers of graphite together and
that a semilocal functional does not have.

| | In short |
|---|---|
| **What we compute** | The force on each atom, $\mathbf F_I = -\partial E/\partial\boldsymbol\tau_I$, the relaxed structure, and the van der Waals energy $E_{\rm disp}$ of the D2 correction of Grimme |
| **What measures it** | X-ray and neutron diffraction give the positions of the atoms at equilibrium. STM shows the atoms of a surface. An atomic force microscope measures the force between a tip and a surface directly. |
| **Where it appears** | Surfaces that reconstruct (Si(100)), ferroelectrics (BaTiO$_3$), layered crystals (graphite, MoS$_2$), molecular crystals and the solid noble gases |
| **The calls** | `calc.get_forces()`, `calc.get_relax()`, `calc.relaxed()`, and `vdw_corr = 'grimme-d2'` for the D2 correction |

## The force is a slope

Let us take the simplest case, two atoms at a distance $R$. Their total energy
$E(R)$ is high when they are too close, because the cores repel each other. It
has a minimum at the bond length $R_0$, and it goes to the energy of two free
atoms when they are far apart. The force on the bond length is minus the slope of
this curve:

$$
F = -\frac{dE}{dR} ,
$$

meaning that the atoms move in the direction in which the energy falls. Where the
curve falls with $R$ the force is positive and the atoms push apart. Where it
rises the force is negative and they pull together. At the minimum the slope is
zero, so there is no force, and this is the equilibrium structure.

![Sketch: the energy of two atoms against their distance, and the force as minus its slope.](img/forces_sketch_slope.png#only-light)
![Sketch: the energy of two atoms against their distance, and the force as minus its slope.](img/forces_sketch_slope-dark.png#only-dark)

The left panel is the energy of a model bond, a Morse potential. The three dots
are a compressed bond, the equilibrium bond and a stretched bond, each with its
tangent. The right panel is minus the slope of the left one. It is positive for
the compressed bond, zero at $R_0$ and negative for the stretched bond. Close to
$R_0$ the force is a straight line, $F \approx -k(R - R_0)$, so the bond is a
spring. Its constant $k$ is the curvature of the energy, and it gives the
frequency of the vibration, as we see in
[Dielectric constant, Born charges and phonons](phonons.md).

??? example "Code of this figure (docs/figures/forces_sketch_slope/)"

    ```python title="plot.py"
    --8<-- "forces_sketch_slope/plot.py"
    ```

In a crystal the energy depends on the positions of all the atoms, and each atom
has its own force with three components. The electrons are in their ground state
for every position of the nuclei, so one may think that the derivative needs the
change of the wavefunctions when an atom moves. It does not. The ground state
energy is a minimum with respect to the wavefunctions, so a small change of them
does not change the energy at first order. So the force is the derivative of the
energy at fixed wavefunctions. This is the Hellmann-Feynman theorem. It is the
reason why one SCF gives all the forces at once, with no second calculation. In
an all-electron calculation with a complete basis, this derivative is the
electrostatic force of the electron density and of the other nuclei on the
nucleus. With pseudopotentials the nonlocal part of the pseudopotential also
gives a force, and for an ultrasoft or PAW dataset the augmentation charges give
one more term.

## Where forces decide the structure

- **Surfaces.** The atoms of a surface have lost some of their neighbours, so
  they feel a force and they move. On Si(100) the surface atoms come together in
  pairs, the dimers, and each dimer removes two broken bonds. STM sees the rows
  of dimers, and low-energy electron diffraction sees the doubled period.
- **Ferroelectrics.** In BaTiO$_3$ the titanium atom sits at the centre of six
  oxygen atoms above about 400 K. Below this temperature the centre is not the
  minimum of the energy any more, so the titanium atom moves off it by about
  0.1 Å and the crystal gets an electric polarization. X-ray and neutron
  diffraction give the displacement.
- **Layered crystals.** In graphite the bonds inside a layer are strong and
  short, 1.42 Å. The layers are 3.35 Å apart, and what holds them together is
  the van der Waals attraction. The same holds for MoS$_2$ and for the other
  crystals that can be peeled layer by layer.
- **Molecular crystals and the solid noble gases.** Solid argon has no chemical
  bond at all. Its atoms have closed shells, and the crystal exists only because
  of the van der Waals attraction. Molecular crystals and molecules on a
  surface are bound in the same way.

In all of these the experiment gives the positions of the atoms, and the
calculation finds them as the place where all the forces are zero.

## The force on an atom

We now write the force for a crystal. The force on atom $I$ is minus the
derivative of the total energy with respect to its position:

$$
\mathbf F_I = -\left.\frac{\partial E}{\partial \boldsymbol\tau_I}\right|_{\psi\ \text{fixed}} .
$$

The wavefunctions stay fixed in the derivative, and we are allowed to do this
because the converged energy is stationary in the wavefunctions, as we saw
above. We take this derivative of the total energy with automatic
differentiation, so the terms from the basis that moves with the atoms, and from
the augmentation charge of an ultrasoft or PAW dataset, come out of the same
derivative. A force says where the atoms want to go, and a relaxation follows it
to the equilibrium structure, which diffraction measures. The derivatives of the
forces are the force constants, which give the phonons.

An atom on a high-symmetry site has zero force, so for an example we move the
second atom of silicon by 0.02 alat along $x$, where alat is the lattice
constant $a$. We compute the forces with `calc.get_forces()`:

```python
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.20 * bohr               # the lattice constant of silicon

calc = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Si", (0, 0, 0)), ("Si", (0.27 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=12.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"electrons": {"conv_thr": 1e-10}})
forces = calc.get_forces()
print(forces.forces.round(6))      # (atoms, 3), Ry/bohr
```

```
[[ 0.060397 -0.        0.      ]
 [-0.060397  0.       -0.      ]]
```

The keywords are in angstrom and eV, so we convert the 10.20 bohr and the 12 Ry
of this cell. With `coordinates="angstrom"` the positions are Cartesian, and
the second atom is at $(0.27, 0.25, 0.25)\,a$ instead of
$(0.25, 0.25, 0.25)\,a$.

There was no ground state yet, so the code ran the SCF first and said so on
stderr, because a force is a derivative at the ground state. We see that the two
forces are equal and opposite, and nothing in the code imposes this. The total
force on a crystal is zero, because a rigid translation does not change the
energy. The force on the second atom points along $-x$, back towards its site.
The forces are in Ry/bohr, as in `pw.x`.

A noncollinear or spin-orbit run has forces too, with the same call. The energy is
then written for two-component spinors, so the nonlocal term takes a $2\times2$
matrix in spin space and nothing else in the derivative changes.

## Relaxing the structure

We now let the atoms move. `get_relax()` moves them downhill with the BFGS method
until the largest force is below `forc_conv_thr` and the energy change is below
`etot_conv_thr`. These are the keywords of the `&control` namelist, $10^{-3}$
Ry/bohr and $10^{-4}$ Ry if you do not give them, and you can also pass them as
keywords. The symmetry of the crystal is found at the start and kept during the
relaxation.

Why BFGS, and not just a step along the force? The energy of a crystal is stiff
in some directions and soft in others. A bond length costs much more energy than
a bond angle.

![Sketch: steepest descent and BFGS in a valley that is stiff in one direction and soft in the other.](img/forces_sketch_relax.png#only-light)
![Sketch: steepest descent and BFGS in a valley that is stiff in one direction and soft in the other.](img/forces_sketch_relax-dark.png#only-dark)

The sketch shows a model valley of two coordinates, where the vertical one is 12
times stiffer than the horizontal one. The lines are contours of the energy. The
force is normal to the contours, so it points mostly across the valley and not
towards the minimum. A walk that always follows the force goes from one side of
the valley to the other, and after 14 steps it has still not arrived. The BFGS
method compares the forces of two steps, and from their difference it learns the
curvature of the valley. Its first step is the same, and its second step goes to
the minimum. This is exact for a valley that is a parabola in two coordinates,
and it is the reason why a relaxation needs few SCF runs.

??? example "Code of this figure (docs/figures/forces_sketch_relax/)"

    ```python title="plot.py"
    --8<-- "forces_sketch_relax/plot.py"
    ```

We now relax the silicon cell of the last section:

```python
relax = calc.get_relax()

for step in relax.steps:
    print(f"step {step.index}   E = {step.total_energy:.8f} Ry   "
          f"largest force {step.max_force:.6f} Ry/bohr")
r = relax.positions
print((r[1] - r[0]) / calc.system.cell.alat)    # the bond, in units of a
```

```
step 1   E = -15.78740371 Ry   largest force 0.060397 Ry/bohr
step 2   E = -15.79256151 Ry   largest force 0.024848 Ry/bohr
step 3   E = -15.79359588 Ry   largest force 0.000369 Ry/bohr
step 4   E = -15.79359610 Ry   largest force 0.000002 Ry/bohr
[0.25000073 0.25       0.25      ]
```

The bond is back at $(1/4, 1/4, 1/4)$, the diamond structure. Both atoms moved,
by half of the displacement each, because the forces on them are equal and
opposite. `relax.steps` holds the positions, the energy and the largest force of
each step, and `relax.converged` says whether the thresholds were reached.
`calc.relaxed()` returns a new calculator at the relaxed structure, with its SCF,
so you can go on with any other `get_*` method there. If you want to fix an atom,
you give its index in the keyword `fixed`, for example `fixed=[0]`. In a `pw.x`
file you set its `if_pos` flags to 0 in `ATOMIC_POSITIONS`.

With a Hubbard $U$ a crystal can have several self-consistent states, for
example several orbital orders. A relaxation then follows the state it starts
in. Every ionic step starts from the occupation matrix `ns` of the step before,
as in `pw.x`. The first step starts from the `ns` of the ground state that the
calculator holds, so `calc.get_scf(starting_ns=seed)` and then
`calc.get_relax()` relaxes the seeded state. `calc.get_relax(starting_ns=None)`
gives the cold start of `pw.x` instead, from the atomic occupations. Each step
has `step.ns_distance_from_start`, which says how far `ns` moved in that step,
so you can see a step that left its state.

![The energy and the largest force at each step of the relaxation of silicon.](img/forces_relaxation.png#only-light)
![The energy and the largest force at each step of the relaxation of silicon.](img/forces_relaxation-dark.png#only-dark)

The left panel shows the energy at each step, and the right panel the largest
force. The energy falls by 6.2 mRy, and the force falls from 0.06 to
$2\times10^{-6}$ Ry/bohr in four steps. At step 3 the force is already below
`forc_conv_thr`, but the energy changed by 1 mRy from step 2, which is more than
`etot_conv_thr`. Step 4 changes the energy by $2\times10^{-7}$ Ry, so both
criteria hold and the relaxation stops. Near a minimum the energy is flat while
the force is still linear in the distance, so the force is the more sensitive
measure of how close the structure is to the minimum.

??? example "Code of this figure (docs/figures/forces_relaxation/)"

    ```python title="compute.py"
    --8<-- "forces_relaxation/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "forces_relaxation/plot.py"
    ```

## Van der Waals: the D2 correction of Grimme

Let us now add the van der Waals attraction. What attracts two atoms that have
closed shells and whose densities do not overlap? The electron cloud of an atom
fluctuates, so for an instant the atom has a dipole. The field of this dipole
polarizes the second atom, and the two dipoles attract each other.

![Sketch: a fluctuating dipole on one atom polarizes a second atom, and the pair energy of the D2 correction with its damping.](img/forces_sketch_vdw.png#only-light)
![Sketch: a fluctuating dipole on one atom polarizes a second atom, and the pair energy of the D2 correction with its damping.](img/forces_sketch_vdw-dark.png#only-dark)

In the left panel the cloud of atom A is to the left of its nucleus, so the atom
has a dipole $\mathbf p_A$ to the right. Its field at atom B falls as $1/R^3$.
The dipole that it creates on B is proportional to this field, and the energy of
this dipole in the field is proportional to the field squared. So the energy of
the pair is negative and it falls as $1/R^6$. The dipole of atom A is zero on
average, but its square is not, so the attraction is there at every instant.

??? example "Code of this figure (docs/figures/forces_sketch_vdw/)"

    ```python title="plot.py"
    --8<-- "forces_sketch_vdw/plot.py"
    ```

LDA and GGA see only the density where it is, while the van der Waals attraction
comes from correlated charge fluctuations on two atoms whose densities do not
overlap, so a semilocal functional misses it. Layered crystals, molecular
crystals and molecules on surfaces are held together by it. The D2 correction of
Grimme adds it as a pair sum over the atoms:

$$
E_{\rm disp} = -\frac{s_6}{2} \sum_{i, j} {\sum_{\mathbf L}}'
   \frac{C_6^{ij}}{|\mathbf r_{ij} + \mathbf L|^6}\,
   f_{\rm damp}\big(|\mathbf r_{ij} + \mathbf L|\big),
\qquad
f_{\rm damp}(R) = \frac{1}{1 + e^{-d\,(R/R_{\rm vdW} - 1)}} .
$$

Here $C_6^{ij} = \sqrt{C_6^i C_6^j}$ comes from a table of atomic values, and
$R_{\rm vdW} = R_{0,i} + R_{0,j}$ is the sum of the van der Waals radii of the
two atoms, from the same table (these radii are not the bond length $R_0$ of
the first sketch). The sum over $\mathbf L$ runs over the lattice, and the
prime means that it leaves out the term $i = j$ at $\mathbf L = 0$, the atom
with itself, so an atom does interact with its own images in other cells. The
damping function switches the $R^{-6}$ tail off at short distance, where the functional already describes the
interaction. The right panel of the sketch shows it for one pair, with $d = 20$
as in the code. The dashed line is the bare $-C_6/R^6$, which diverges at short
distance. The damped energy follows it beyond about $1.2\,R_{\rm vdW}$ and goes
to zero inside. You switch the correction on with `vdw_corr = 'grimme-d2'` in
`&system`, and `london_s6` and `london_rcut` set $s_6$ and the cutoff of the sum,
as in `pw.x`. With `Calculator.from_keywords` they go in the `qe` dictionary.
Here we take bilayer graphene:

```python
a = 4.6511 * bohr              # the lattice constant of graphene
bilayer = Calculator.from_keywords(
    lattice="hexagonal", a=a, c=4.3 * a,
    atoms=[("C", (0, 0, 0.325)), ("C", (1 / 3, 2 / 3, 0.325)),
           ("C", (0, 0, 0.675)), ("C", (2 / 3, 1 / 3, 0.675))],
    pseudos={"C": "C.pbe-hgh.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=40.0 * RY_TO_EV, kmesh=(12, 12, 1),
    smearing=0.02 * RY_TO_EV, smearing_type="mv",
    qe={"system": {"vdw_corr": "grimme-d2"},
        "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.5}})
scf = bilayer.get_scf()
print(f"total energy {scf.total_energy:.8f} Ry")
print(f"D2 energy    {scf.energy_terms['dispersion']:.8f} Ry")
```

```
total energy -45.10439956 Ry
D2 energy    -0.02305929 Ry
```

The D2 energy depends only on the positions of the atoms and on the cell, so it
does not change the density, the bands or the potential. The run with D2 has the
same density as the run without it, and the two total energies differ by exactly
$E_{\rm disp}$. The correction enters the forces, the stress and so the
relaxations, and the elastic constants.

![The binding curve of bilayer graphene with PBE alone, the D2 pair sum, and PBE plus D2.](img/forces_vdw.png#only-light)
![The binding curve of bilayer graphene with PBE alone, the D2 pair sum, and PBE plus D2.](img/forces_vdw-dark.png#only-dark)

The figure shows the energy of bilayer graphene against the distance between the
two layers, measured from its value at 10 bohr. PBE alone is repulsive below 8
bohr, and beyond 8 bohr it is flat to 0.3 meV per atom, so PBE does not bind the
layers. The D2 pair sum is attractive at every distance and has no minimum by
itself. Their sum has a minimum at 6.09 bohr (3.22 Å), from a parabola through
the three lowest points, with a depth of 17.6 meV per atom, and the measured
distance in graphite is 3.35 Å. The depth is a lower bound, because the cell is
20 bohr tall. At 10 bohr each layer is as close to the periodic image of the
other layer as to the other layer itself, so the energy at 10 bohr still has
some binding in it.

??? example "Code of this figure (docs/figures/forces_vdw/)"

    ```python title="compute.py"
    --8<-- "forces_vdw/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "forces_vdw/plot.py"
    ```

## What a relaxed structure leaves out

A relaxation gives the minimum of the energy for nuclei that are classical
points at rest. So three things are outside it. The first one is the motion of
the nuclei. They vibrate also at zero temperature, and at a finite temperature
the crystal expands, so a measured bond length is an average over this motion.
For light atoms such as hydrogen the difference can be seen. The second one is
the functional. LDA makes the bonds a little too short and PBE a little too
long, by about one per cent, and this error is larger than the error of a
converged force. The third one is the pair sum of D2. Its $C_6$ coefficients are
fixed numbers for each element, so they do not know if the atom is in a metal,
in a molecule or in an ion, and the sum has no screening by the other atoms.
Also a relaxation goes downhill from where it starts. It finds the nearest
minimum, and it keeps the symmetry of the starting structure, so a structure
with a lower energy and a lower symmetry stays hidden.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Only D2.** `pw.x` has all four of D3, Tkatchenko-Scheffler, MBD and
      XDM. We implement only D2, so an input that asks for D3, TS, MBD or XDM
      gives an error here.
    - **No forces without an energy.** A potential-only meta-GGA (`tb09`,
      `bj06`) has no energy functional, so it has no forces and no relaxation.
    - **No external forces and no constraints.** External forces on the atoms
      (the `ATOMIC_FORCES` card) and constraints on the motion of the ions (the
      `CONSTRAINTS` card) give an error, because we do not add them to the
      forces. The page on your own crystal lists them.
    - **The analytic method is a check.** `get_forces(method="analytic")`
      computes the force from the expressions of `pw.x`, term by term. It gives
      an error for a noncollinear or spin-orbit run, and the default method
      works there.
    - **Spinors and spirals work.** A noncollinear or spin-orbit run and a spin
      spiral have forces, a stress and a relaxation with the default method.

??? note "All the limits of forces and relaxations, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The two methods**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `get_forces()`, the default method | Works | It is the derivative of the total energy by automatic differentiation. |
    | `get_forces(method="analytic")` | Works on a collinear run | It computes the force from the expressions of `pw.x`, term by term, as a check. |
    | `get_forces(method="analytic")` on a noncollinear or spin-orbit run | Error | These expressions have no spinor form. The default method works there. |
    | A relaxation with `force_method="analytic"` on a noncollinear or spin-orbit run | Error | For the same reason. |
    | `get_stress(method="analytic")` | Error on every run, collinear or not | The stress has no analytic method at all, because the nonlocal part of the stress is not written out term by term. The default method gives the whole stress, spinors included. |
    | `get_forces(method="analytic")` on an ultrasoft or PAW cell whose table of the augmentation charge would be larger than 2 GiB | Error | The code then keeps only a radial table and builds the charge a piece at a time, while the analytic force needs the whole table. The environment variable `DEFUQUMAT_AUG_MAX_BYTES` moves the 2 GiB limit. The default method works on such a cell and gives the same force. |

    **Spinors**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The forces, the stress and a relaxation of a noncollinear or spin-orbit run | Works | |
    | The elastic constants of a noncollinear or spin-orbit run | Works if the dataset is norm-conserving and the run has no magnetization | The page about stress gives the check. |
    | The electrostriction of a noncollinear or spin-orbit run | Works if the dataset is norm-conserving and the run has no magnetization | It takes a third derivative, and for spinors we checked it only in this case. The page about strain and polarization couplings gives the checks. |

    **Spin spirals**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `get_forces()` and `get_stress()` for a spin spiral | Works | Each spinor component meets the projectors of its own sphere. A strain keeps `spiral_q` fixed in units of the reciprocal lattice vectors, as it keeps the k-points, which is the strain of the supercell. |
    | An ultrasoft or PAW spiral with `norm-atomic` Hubbard projectors | Error | These projectors depend on the choice of cell, so the supercell cannot check them. |
    | The states kept in host memory (the default on a GPU in memory mode), and k-point pools | Works | Then the code goes through the k-points in chunks, and each k-point of a spiral uses the plane waves of both of its spheres. |
    | With `lelfield`, a spiral with its states in host memory | Error | |
    | `get_relax(variable_cell=True)` on a spiral | Works | It keeps `spiral_q` fixed in units of the reciprocal lattice vectors. As for any crystal, you then relax again from the new cell. |
    | A relaxation of the positions alone on a spiral | Runs | On the chain with two oxygen atoms it converged in 18 steps, but the atoms bonded and the moment went to zero, so we have no relaxed spiral to show. |
    | `calc.with_positions(p).get_forces()` on a spiral | Works | It gives the forces of a new calculator at those positions. |
    | The derivative of the energy with respect to the wavevector of a spiral | Works | It is on the page about spin spirals. |

    **Functionals, cards and van der Waals**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A potential-only meta-GGA (`tb09`, `bj06`) | No forces and no relaxation | It has no energy functional. |
    | External forces on the atoms (the `ATOMIC_FORCES` card) | Error | We do not add them to the forces. The page on your own crystal lists them. |
    | Constraints on the motion of the ions (the `CONSTRAINTS` card) | Error | We do not add them to the forces. |
    | The D2 correction of Grimme | Works | |
    | D3, Tkatchenko-Scheffler, MBD and XDM | Error | `pw.x` has all four. We implement only D2, so an input that asks for D3, TS, MBD or XDM gives an error here. |

??? note "What we checked, and the numbers"

    We checked the forces and the stress of a spin spiral against the four-cell
    supercell.

    | What we checked | Against | Agreement |
    |---|---|---|
    | The force on the NiI chain (norm-conserving) | The four-cell supercell | 1e-8 Ry/bohr. |
    | The force and the stress on a chain with two oxygen atoms per cell, ultrasoft or PAW, with and without DFT+U | The four-cell supercell | The force agrees to about 2e-8 Ry/bohr and the stress to about 1e-9 Ry/bohr^3. |
    | The force and the stress of a spiral in chunks | One pass over all k-points | Round-off. |
    | The force and the stress of a spiral with two pools | One process | Round-off too. |
    | `get_relax(variable_cell=True)` on the ultrasoft oxygen chain with only the chain period free | | It converged in 16 steps, with the period 43 per cent shorter. The final SCF in the new cell then reads a stress of -27 kbar along the chain, because at 25 Ry the plane waves of the starting cell are far from those of the new one. |

## Things to try

- **Move the atom the other way.** Change `0.27 * a` to `0.23 * a` in the
  silicon cell and compute the forces again. The atom is now closer to the
  first one along $x$. Is the force the same with the opposite sign? The
  difference between the two sizes tells you how far the energy is from a
  parabola at this displacement.
- **Switch D2 off.** Remove `"system": {"vdw_corr": "grimme-d2"}` from the
  bilayer and run the SCF again. By how much does the total energy change, and
  does anything else change? Compare with the D2 energy printed above.

The notebooks for this page are
[09, forces and relaxation](https://github.com/joselado/defuqumat/blob/master/notebooks/09_forces_and_relaxation.ipynb)
and
[22, van der Waals](https://github.com/joselado/defuqumat/blob/master/notebooks/22_van_der_waals.ipynb).
