# Total energy and the density

How do the electrons of a crystal arrange themselves, when each electron feels the
ions and also all the other electrons? In this page we compute the ground state of
a crystal, meaning its total energy and its electron density, for silicon, where
the density piles up in the bonds, as X-ray diffraction sees it. We first see why
this is a problem that has to be solved in a loop, and for which crystals the loop
is hard. Then we run it, we look at the density, and we see what to do when the
loop does not converge. Everything else in this guide starts from this ground
state.

| | In short |
|---|---|
| **What we compute** | The total energy $E$ and the electron density $n(\mathbf r)$ of the ground state, with the Kohn-Sham states that build them |
| **What measures it** | X-ray diffraction gives the Fourier components of the density. Differences of the total energy give the lattice constant, the bulk modulus and the energy difference between two structures. |
| **Where it appears** | Covalent crystals (Si, diamond), simple metals (Al), band magnets (Fe, Ni), slabs with vacuum |
| **The calls** | `calc.get_scf()`, then `scf.total_energy`, `scf.energy_terms`, `scf.density`, `scf.history` |

## A problem that contains its own answer

Let us take one electron of the crystal. It moves in the potential of the ions and
in the electrostatic potential of all the other electrons. So to find its state we
need the density of the others, and to find the density we need the states. The
problem contains its own answer, and the way we solve it is a loop. We guess a
density, we build the potential from it, we solve for the states, and we build a
new density from the states. The left panel of the sketch shows this loop. The
ground state is the density that the loop gives back unchanged.

The simplest model of this loop has one number $x$ in place of the density, and a
function $F$ that gives the density that comes out, $x_{\rm out} = F(x_{\rm in})$.
The electrons repel each other. So if we put too much charge somewhere, the
potential there goes up, and the new states avoid this place. This means that $F$
falls when $x_{\rm in}$ grows, and the solution is the point where $F$ crosses the
line $x_{\rm out} = x_{\rm in}$.

![Sketch: the self-consistent loop, the map of a density onto the density it gives, and the iteration with and without mixing.](img/ground-state_sketch_scf.png#only-light)
![Sketch: the self-consistent loop, the map of a density onto the density it gives, and the iteration with and without mixing.](img/ground-state_sketch_scf-dark.png#only-dark)

In the middle panel the solid curve is $F$, and it crosses the dashed line at
$x = 0.5$ with a slope of $-1.6$. We start at $x = 0.44$, a little below the
solution, and we use each output as the next input. The orange path shows what
happens. The first output is 0.595, which is above the solution and further from
it than the start. Each step goes to the other side and further away, and in the
end the iteration jumps between 0.10 and 0.90 for ever. The reason is the slope: a
slope steeper than $-1$ means that the density answers a small error with a
larger error of the opposite sign.

The cure is to take only a part of the step, $x_{\rm new} = x_{\rm in} +
\beta\,(x_{\rm out} - x_{\rm in})$. In the right panel, with $\beta = 0.4$ the same
start gives 0.5018 and then 0.4999, so two steps are enough. This is what is
called the self-consistent field, or SCF, and $\beta$ is the mixing. A real
density has many components instead of one number, and each has its own slope. So
a real mixer also uses the history of the previous steps to learn these slopes,
and this is the Anderson mixing that the code uses if you do not choose another
one.

??? example "Code of this figure (docs/figures/ground-state_sketch_scf/)"

    ```python title="plot.py"
    --8<-- "ground-state_sketch_scf/plot.py"
    ```

## Where the loop is easy, and where it is hard

- **Covalent insulators.** Silicon and diamond converge in a few iterations, seven
  for the silicon of this page. Their density has its maxima in the bonds. X-ray
  diffraction sees this bond charge as weak reflections that spherical atoms
  would not give, as we compute in [Diffraction and nesting](scattering.md).
- **Simple metals.** Aluminium has a Fermi surface, so the occupations jump from
  one to zero across it. The SCF then needs a smearing of the occupations and more
  k-points, as we see in [Density of states](dos.md). The energy as a function of
  the volume gives the lattice constant and the bulk modulus that diffraction
  under pressure measures ([Stress and the cell](stress.md)).
- **Metal slabs with vacuum.** In a long cell the charge can move from one end to
  the other between two iterations. This is the case that needs a special mixing,
  and we come back to it in the section about charge sloshing.
- **Magnets.** Iron and nickel have more than one self-consistent solution, for
  example a magnetic and a nonmagnetic one, and the loop can end in either.
  Neutron diffraction measures the moment that tells them apart
  ([Collinear and noncollinear magnetism](magnetism.md)).
- **Oxides with a Hubbard $U$.** A localized shell can be filled in several ways,
  and each can be a self-consistent solution with its own energy
  ([DFT+U](dft-plus-u.md)).

## The Kohn-Sham total energy

We now write down the quantity that the loop minimizes. The ground state is the
minimum of the Kohn-Sham total energy, as a functional of the density
$n(\mathbf r)$:

$$
E[n] = T_s[n] + \int v_{\rm ext}(\mathbf r)\, n(\mathbf r)\, d\mathbf r
       + E_{\rm H}[n] + E_{\rm xc}[n] + E_{\rm Ewald}.
$$

Here $T_s$ is the kinetic energy of non-interacting electrons with density $n$,
and $v_{\rm ext}$ is the potential of the ions, in our case a pseudopotential.
$E_{\rm H}$ is the classical Coulomb energy of the density, $E_{\rm xc}$ is the
exchange-correlation energy, which is LDA or a GGA, and $E_{\rm Ewald}$ is the
Coulomb energy of the ions.

The density comes from the occupied Kohn-Sham states:

$$
\left[-\nabla^2 + v_{\rm eff}[n](\mathbf r)\right]\psi_{n\mathbf k}
  = \varepsilon_{n\mathbf k}\,\psi_{n\mathbf k},
\qquad
n(\mathbf r) = \sum_{n\mathbf k} w_{\mathbf k}\, f_{n\mathbf k}\,
  |\psi_{n\mathbf k}(\mathbf r)|^2 .
$$

The equation is in Rydberg units, so the kinetic operator is $-\nabla^2$. The
potential $v_{\rm eff}$ depends on the density, and the density depends on the
states, so the problem is a fixed point, meaning that the density that goes in
must be the density that comes out. This is the loop of the sketch. We start from
a sum of atomic densities, solve for the states, build a new density, mix it with
the old one, and repeat until the two agree.

The density and the total energy are the physical objects here. The states
$\psi_{n\mathbf k}$ are those of auxiliary electrons that do not interact, chosen
so that they have the density of the real ones. The page
[What DFT describes, and what it does not](what-dft-describes.md) says what their
energies $\varepsilon_{n\mathbf k}$ mean and what they do not.

## Running the SCF

Let us now run the SCF for silicon. We compute it with `calc.get_scf()`:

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
scf = calc.get_scf()

print(f"converged in {scf.iterations} iterations")
print(f"total energy {scf.total_energy:.8f} Ry")
for name, value in scf.energy_terms.items():
    print(f"{name:<13} {value:>15.8f} Ry")
```

```
converged in 7 iterations
total energy -15.83929992 Ry
one-electron       4.79887512 Ry
hartree            1.07474064 Ry
xc                -4.81315710 Ry
ewald            -16.89975858 Ry
```

This is the silicon of the `pw.x` input file `docs/figures/bands_silicon/si.in`,
which
`Calculator.from_file("docs/figures/bands_silicon/si.in", pseudo_dir="tests/data/pseudo")`
reads, here given with keywords. The lattice
constant is 10.20 bohr and the cutoff is 16 Ry, and we convert them because the
keywords take angstrom and eV.

The energy terms are the ones `pw.x` prints, and the four terms add up to the
total energy. The one-electron term is the band energy minus the double
counting. The total energy is converged to all the digits we print. The single
terms are not: they change in the seventh digit from one run to another, because
an error of the density moves each term at first order and their sum only at
second order.

The SCF stops when the estimated error of the energy is below `conv_thr`, in Ry.
This has the same meaning as in `pw.x`, so the two codes stop at the same point.
You can set it in the `&electrons` namelist, which is the `qe` dictionary above,
or as a keyword, `calc.get_scf(conv_thr=1e-10)`. Other keywords of `get_scf` are
`mixing_beta`, `mixing_mode` and `max_iterations`.

The result is stored in `calc`, so a second call to `get_scf()` with the same
keywords returns it without running again. A call with other keywords runs the
SCF again and replaces it.

??? note "How the SCF starts: the first states"

    The first states of the SCF come from the atomic orbitals of the
    pseudopotentials. When there are at least as many orbitals as bands, we
    multiply each plane-wave coefficient of the orbitals by
    $1 + 0.05\, r_1 e^{2\pi i r_2}$, with $r_1$ and $r_2$ random numbers between 0
    and 1. This is `pw.x`'s default, `startingwfc = 'atomic+random'`. Without the
    factor the start keeps the symmetry of the crystal, so a state of another
    symmetry can never enter the occupied bands. We saw this on bismuthene, which
    converged 47 mRy above its ground state and gave no warning.
    `get_scf(startingwfc='atomic')` turns the factor off. We do not read
    `startingwfc` from the `&electrons` namelist, so you give it as a keyword, and
    `'random'` and `'file'` give an error.

## The energy before the loop has converged

How good is the energy of an iteration that has not converged? The energy of each
iteration is in `scf.history`:

```python
for entry in scf.history:
    print(f"{entry['iteration']}  {entry['total_energy']:.8f} Ry  "
          f"accuracy {entry['accuracy']:.1e}")
```

```
1  -15.85662089 Ry  accuracy 6.1e-02
2  -15.83911527 Ry  accuracy 2.1e-03
3  -15.83931893 Ry  accuracy 7.7e-05
4  -15.83930265 Ry  accuracy 8.3e-06
5  -15.83929991 Ry  accuracy 4.8e-08
6  -15.83929992 Ry  accuracy 2.9e-09
7  -15.83929992 Ry  accuracy 9.8e-12
```

The last line is the converged energy. The energy of an iteration that has not
converged is the Harris-Foulkes energy of the density that the iteration started
from:

$$
E_{\rm HF}[n_{\rm in}] = \sum_{n\mathbf k} w_{\mathbf k} f_{n\mathbf k}\,\varepsilon_{n\mathbf k}
  - \int v_{\rm Hxc}[n_{\rm in}]\, n_{\rm in}\, d\mathbf r
  + E_{\rm H}[n_{\rm in}] + E_{\rm xc}[n_{\rm in}] + E_{\rm Ewald} ,
$$

meaning that the eigenvalues are those of the potential of the input density, and
the Hartree and exchange-correlation terms are also taken at the input density.
The output density does not appear. This is the number that `pw.x` prints as
"Harris-Foulkes estimate". Its error is second order in the change of the density
during the iteration, so it is close to the final energy long before the SCF
stops. Here the second iteration is already within $2 \times 10^{-4}$ Ry. A run
that stops at `max_iterations` returns this energy as `scf.total_energy`:

```python
short = calc.get_scf(max_iterations=2)
print(short.converged, f"{short.total_energy:.8f} Ry")
print(f"harris_correction {short.energy_terms['harris_correction']:.8f} Ry")
```

```
False -15.83911527 Ry
harris_correction 0.01796187 Ry
```

Then `scf.energy_terms["harris_correction"]` is the term that makes it second
order, and the Hartree and exchange-correlation terms are those of the input
density. Here the term is 18 mRy, and with it the energy is 0.18 mRy from the
converged one. A converged run has no such term.

## The density

We now look at the density. It is on the real-space grid of the run, in
electrons per bohr$^3$, and the first axis is the spin channel, which is there
also for a spin-unpolarized run:

```python
n = scf.density                        # electrons/bohr^3 on the real-space grid
omega = calc.system.cell.volume        # bohr^3
print(n.shape)
print(f"{float(n.mean()) * float(omega):.6f} electrons in the cell")
```

```
(1, 20, 20, 20)
8.000000 electrons in the cell
```

We see that the integral of the density is the number of valence electrons,
four per silicon atom. X-ray diffraction measures the Fourier components of the
total density, and we compute these in the page about structure factors,
[Diffraction and nesting](scattering.md).

![The valence density of silicon in the (1-10) plane.](img/ground-state_density.png#only-light)
![The valence density of silicon in the (1-10) plane.](img/ground-state_density-dark.png#only-dark)

The figure shows the valence density of silicon in the $(1\bar10)$ plane, the
plane that holds the zigzag chains of bonds, and the circles are the atoms. We
see that the density has its maxima in the middle of the bonds, between two
atoms, and not on the atoms, which is the covalent bond of silicon. On the atoms
the valence density is small, because inside the core region the
pseudopotential is much weaker than the bare nucleus, so the valence states are
pushed out into the bonds. The page
[Your own crystal](own-crystal.md) has a sketch of how a pseudopotential does
this. The large dark regions are the open channels of the diamond structure.

??? example "Code of this figure (docs/figures/ground-state_density/)"

    ```python title="compute.py"
    --8<-- "ground-state_density/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "ground-state_density/plot.py"
    ```

## Why a long metallic cell is hard: charge sloshing

Why does the loop converge in seven steps for silicon, and not at all for some
other cells? Let us look at one Fourier component of the error of the density,
with wavevector $q$. A charge error of long wavelength creates a large
electrostatic potential, because the Coulomb interaction grows as $1/q^2$. The
electrons answer this potential, and the error that comes out of one SCF step is
the error that went in times $1 - \varepsilon(q)$, with $\varepsilon(q)$ the
dielectric function of the crystal. With a linear mixing $\beta$ the error is then
multiplied at each iteration by

$$
1 - \beta\,\varepsilon(q) ,
$$

meaning that the loop converges only if $\beta < 2/\varepsilon(q)$ for every $q$
that fits in the cell. The smallest one is $q = 2\pi/L$, with $L$ the longest
side of the cell.

![Sketch: the dielectric function of a metal and of an insulator, the largest stable mixing step against the length of the cell, and an error of the density that grows from one iteration to the next.](img/ground-state_sketch_sloshing.png#only-light)
![Sketch: the dielectric function of a metal and of an insulator, the largest stable mixing step against the length of the cell, and an error of the density that grows from one iteration to the next.](img/ground-state_sketch_sloshing-dark.png#only-dark)

In the left panel the orange curve is a metal in the Thomas-Fermi form,
$\varepsilon = 1 + k_{TF}^2/q^2$, at the electron density of aluminium, where
$k_{TF} = 1.09$ bohr$^{-1}$. It grows without limit at small $q$. The blue curve
is a model of an insulator, which stays finite, here at 12. The two dotted lines
are the smallest $q$ of a cell of 10 bohr and of a cell of 60 bohr. For the short
cell the metal has $\varepsilon = 4.0$, so any $\beta$ below 0.50 is stable. For
the long cell it has $\varepsilon = 109$, and the largest stable step is 0.018, as
the middle panel shows. The right panel shows what happens in the long cell with
a step just above this, $\beta = 0.025$. The error is a wave of charge with one
period in the cell. At each iteration it changes sign and grows by a factor of
1.72, so the charge moves from one end of the cell to the other and back, each
time more. This is what is called charge sloshing. An insulator does not have it,
because its $\varepsilon$ stays finite, so the stable step does not fall with the
length of the cell.

So the cure is not a smaller step, which would make every other component slow.
It is a mixing that divides each component by its own $\varepsilon(q)$. This is
what is called a preconditioner, and the next section has the ones of the code.

??? example "Code of this figure (docs/figures/ground-state_sketch_sloshing/)"

    ```python title="plot.py"
    --8<-- "ground-state_sketch_sloshing/plot.py"
    ```

## When the SCF does not converge

Most crystals converge with the default mixing, but some cells are hard, for
example a metal slab with vacuum, a magnet with a soft direction or a cell with
DFT+U. For these we use `mixing_mode='robust'`, which chooses the mixing from the
cell and checks every step:

```python
scf = calc.get_scf(mixing_mode="robust")
```

If the cell has vacuum and a smeared occupation, the mode screens the charge
with the local density of states at the Fermi level, and otherwise it uses plain
Anderson mixing. Each step is judged by the Kohn-Sham energy of the states that
the step produces, which cannot go below the ground-state energy. A step is kept
if this energy or the residual goes down, and otherwise the step is cut in half.
This is the adaptive damping of Herbst and Levitt (arXiv:2109.14018).

If the SCF reaches `max_iterations` without converging, the code warns and
`scf.converged` is `False`. The other methods of `calc` that start from the
ground state then give an error, because they need a converged density.

??? note "Choosing the mixing yourself: `ldos`, `adaptive`, `mixing_beta_mag` and the Newton solver"

    We can also choose the mixing ourselves. `mixing_mode='ldos'` is the
    preconditioner of Herbst and Levitt (arXiv:2009.01665) for a metal beside
    vacuum. It screens the residual with the local density of states at the Fermi
    level, so it acts as Kerker mixing in the metal, does nothing in the vacuum
    and is plain Anderson mixing in an insulator, with no parameter to choose. A
    bulk cell has no charge sloshing to cure, so there we keep `anderson`.

    `mixing_mode='adaptive'` is the mixer of Elk. It keeps a separate step length
    for each component of the density, which grows while the residual of that
    component keeps its sign and is cut when the sign changes. This helps when the
    SCF crawls rather than overshoots, which is the case of a magnet with a soft
    direction. Note that in this mode `mixing_beta` is not a step length but the
    increment and the floor of the steps. It is 0.05 when `mixing_beta` is set
    neither in the input file nor in the call, so the same number means two
    different things in the two modes, and the 0.7 of a `pw.x` input is too large
    here.

    `mixing_beta_mag` gives the magnetization a step length of its own, separate
    from the `mixing_beta` of the charge. When it is unset, the magnetization
    takes `mixing_beta`, as in `pw.x`. Whether it helps depends on which channel
    the run is slow in, and `calc.get_scf(residual_split=True)` writes into
    `scf.history` how much of the residual of each iteration is in the charge and
    how much is in the magnetization.

    `scf_solver='newton-krylov'` does not mix at all. It solves the condition
    that the output density equals the input density by Newton's method, and the
    way the Jacobian is applied is chosen with `scf_solver_options={"jvp": ...}`.
    The default `"finite-difference"` is a central difference of one SCF step and
    is the fastest. `"autodiff"` differentiates the eigensolver step by step, and
    `"sternheimer"` solves the Sternheimer equation for the response of the
    converged states, as density-functional perturbation theory does, which is
    the exact Jacobian. On the cells we measured Newton is slower than mixing,
    and what it buys is that it converges to the solution it starts nearest, also
    an unstable one that a mixer cannot hold.

With an ultrasoft or PAW dataset there is a part of the state that `conv_thr`
does not see. This is the occupation of the augmentation channels, `becsum`, and
in a PAW run its one-centre energy. `pw.x` leaves it out of its test too. With
`becsum_conv_thr` the SCF also waits until `becsum` stops changing, here on PAW
silicon at a loose `conv_thr`:

```python
silicon = Calculator.from_keywords(
    lattice="fcc", a=10.20 * bohr,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pbe-n-kjpaw_psl.0.1.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=15.0 * RY_TO_EV, ecutrho=120.0 * RY_TO_EV, kmesh=(2, 2, 2))
for options in ({}, {"becsum_conv_thr": 1e-7}):
    scf = silicon.get_scf(conv_thr=1e-6, **options)
    print(f"{options}: {scf.iterations} iterations, E = {scf.total_energy:.10f} Ry, "
          f"becsum change {scf.history[-1]['becsum_accuracy']:.1e}")
```

```
{}: 5 iterations, E = -93.2574343580 Ry, becsum change 2.8e-03
{'becsum_conv_thr': 1e-07}: 12 iterations, E = -93.2574344511 Ry, becsum change 6.9e-08
```

Without the option the run stops after five iterations with `becsum` still moving,
and its energy is 9.3e-8 Ry from a run converged at `conv_thr = 1e-12`. With it,
the run takes twelve and lands 6.5e-12 Ry from that run. The number is the norm of
the change of `becsum`, in electrons, so it is not on the scale of `conv_thr`.
`silicon` is the two-atom cell with `Si.pbe-n-kjpaw_psl.0.1.UPF`, `ecutwfc = 15`,
`ecutrho = 120` and a 2x2x2 mesh. The option gives an error for a norm-conserving
run, which has no `becsum`, and with `scf_solver='newton-krylov'`.

## A layer without its copies: the 2D Coulomb cutoff

What does a layer in a periodic cell feel from its copies above and below it? A
plane-wave code needs a periodic cell, so a monolayer is computed as a stack of
layers with vacuum between them. For a neutral layer that is symmetric in $z$,
the copies do almost nothing once the vacuum is a few angstrom thick. A layer
with a dipole along $z$ is different. The dipoles of the copies make a field in
the vacuum, and this field falls only as $1/c$, with $c$ the height of the cell.
So the forces and the energy converge slowly with the vacuum. A buckled layer, a
Janus layer such as MoSSe and a molecule on one side of a layer all have such a
dipole.

The 2D Coulomb cutoff of `pw.x` removes the interaction across the vacuum. The
interaction $e^2/r$ is cut at $|z| > l_z$, with $l_z = c/2$ half the height of the
cell. In reciprocal space this is the 3D interaction times a factor:

$$v(\mathbf G) = \frac{4\pi e^2}{G^2}\left[1 - e^{-|\mathbf G_\parallel| l_z}\cos(G_z l_z)\right].$$

On the reciprocal lattice of the cell $G_z l_z = \pi n$. So for
$\mathbf G_\parallel = 0$ the factor is 0 for even $n$ and 2 for odd $n$, and these
are the components that carry a dipole across the vacuum. For
$\mathbf G_\parallel \neq 0$ the factor differs from 1 only by
$e^{-|\mathbf G_\parallel| l_z}$, which is tiny in any cell with a real vacuum. We
put the factor into the Hartree potential, the long-range part of the local
pseudopotential and the Ewald sum, as `pw.x` does, so the forces and the stress
include it. The method is that of Sohier, Calandra and Mauri, Phys. Rev. B 96,
075448.

We switch it on with the `pw.x` input variable. Here is the flat hBN layer of the
Quantum ESPRESSO test-suite, `ph_2d/scf.in`, in a cell 40 bohr high:

```python
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

flat = Calculator.from_keywords(
    lattice='hexagonal', a=4.6895 * BOHR_TO_ANGSTROM, c=40.0 * BOHR_TO_ANGSTROM,
    atoms=[('B', (0, 0, 0)), ('N', (2 / 3, 1 / 3, 0))],
    pseudos={'B': 'B-PBE.upf', 'N': 'N-PBE.upf'}, pseudo_dir='tests/data/pseudo',
    ecut=40 * RY_TO_EV, kmesh=(4, 4, 1),
    qe={'system': {'assume_isolated': '2D'}, 'electrons': {'conv_thr': 1e-10}})
scf = flat.get_scf()
stress = flat.get_stress().tensor
print(f"E = {scf.total_energy:.8f} Ry, sigma_xx = {stress[0, 0]:.8f} Ry/bohr^3")
```

```
E = -26.70549012 Ry, sigma_xx = -0.00028946 Ry/bohr^3
```

Both numbers are those of `pw.x` 7.5 on the same input. The stress of a layer is a
stress of the cell, so only its in-plane part has a meaning for the layer.

We now move boron 0.3 bohr above the plane and nitrogen 0.3 bohr below it, so the
layer has a dipole along $z$, and we compute the force on boron in cells of four
heights, with the cutoff and without it, at 60 Ry.

![The force on boron in a buckled hBN layer and the energy difference against 1/c, with and without the cutoff.](img/ground-state_cutoff2d.png#only-light)
![The force on boron in a buckled hBN layer and the energy difference against 1/c, with and without the cutoff.](img/ground-state_cutoff2d-dark.png#only-dark)

On the left we see that without the cutoff the force on boron moves on a line in
$1/c$, by about 1 mRy/bohr between $c$ = 22 and 48 bohr. With the cutoff it stays
within 0.1 mRy/bohr, and this small change comes from the plane-wave basis, which
changes with the height. The line of the 3D interaction goes towards the value
with the cutoff at $1/c = 0$, which is the isolated layer. On the right, the
energy difference between the two is the energy of the dipole with its copies,
which also falls as $1/c$. At 25 Ry the energy itself moves by 3 mRy between
heights, in both cases and in `pw.x` too, from the basis alone, so the cutoff is
judged on the force or at a converged cutoff energy.

??? example "Code of this figure (docs/figures/ground-state_cutoff2d/)"

    ```python title="compute.py"
    --8<-- "ground-state_cutoff2d/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "ground-state_cutoff2d/plot.py"
    ```

## What the ground state leaves out

The ground state of this page is that of electrons at zero temperature with the
nuclei fixed at their sites. So the zero-point motion of the nuclei and every
thermal effect are outside it. The energy is that of a semilocal functional, and
the page [What DFT describes, and what it does not](what-dft-describes.md) says
what this gets wrong for each class of material. The loop finds a state that
gives itself back, which is a stationary point of the energy. It does not have to
be the lowest one, and a magnet or a DFT+U run can have several. The density is
that of the valence electrons of a pseudopotential, so it is not the density near
a nucleus. Also the value of the total energy has no meaning by itself, because
it depends on the pseudopotential. Only a difference between two runs with the
same pseudopotentials, cutoff and functional is physical.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **Converged does not mean the ground state.** A converged run does not
      prove that we found the ground state. On a cell with a soft or degenerate
      magnetic direction, another mixer or only another `mixing_beta` can
      converge to another self-consistent solution, and each reports
      `converged = True`. On such a cell we vary both, and compare the energy
      and `scf.site_moments`, or `cell_moments()` of an ultracell result, not
      only the number of iterations.
    - **A run that did not converge.** The code warns, `scf.converged` is
      `False`, and the methods that start from the ground state give an error.
    - **A functional that we do not have.** A functional that the
      pseudopotentials name and that we do not implement gives an error, and it
      is never replaced by LDA.
    - **The robust mode can fail.** It is not guaranteed to converge, and it can
      find another solution than plain Anderson mixing.
    - **`K_POINTS gamma`.** It stores half of the plane waves only for a
      norm-conserving run with `nosym = .true.`, no spinor or spiral and no
      Hubbard $U$. Otherwise the code runs an explicit $k = 0$ on the full
      sphere, with the same result, and warns.
    - **A checkpoint.** It holds the state and not the report of the run.
    - **The 2D cutoff runs for the ground state only.** With
      `assume_isolated = '2D'` the SCF, the forces, the stress, a relaxation, the
      bands, the NSCF run, the DOS and the PDOS work. The other methods give an
      error. The cell needs `a3` along $z$, the layer in the $xy$ plane and a
      height of at least 20 bohr.

??? note "All the limits of the SCF, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The 2D Coulomb cutoff, `assume_isolated = '2D'`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The SCF, forces, stress, `relax`, bands, NSCF, DOS and PDOS | Work | Checked against `pw.x`, see the numbers below. |
    | `'makov-payne'`, `'martyna-tuckerman'`, `'esm'` | Error | Only the 2D cutoff is implemented. |
    | `a1` or `a2` with a $z$ component, or `a3` not along $z$ | Error | `pw.x` only warns for the first, and gives a wrong cut. Write the cell with `a3 = (0, 0, c)`. |
    | A cell lower than 20 bohr | Error | Half the height must be larger than the 10 bohr radius of the pseudopotential mesh, as in `pw.x`. |
    | `tefield`, `dipfield`, `lelfield` | Error | The fields were measured with the 3D interaction only. |
    | `calculation = 'vc-relax'` | Error | $l_z$ is fixed by the starting cell, and a moving cell was not checked. |
    | The linear response (phonons, dielectric tensor, Born charges, Raman, piezoelectric and elastic tensors), TDDFT and magnons, real-time propagation, the ultracell, and every other method of `calc` | Error | Their Coulomb kernels are not cut, or they were not run with the cutoff. |

    **The energy of an iteration that has not converged**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The energy of an iteration that has not converged | Second order in the change of the density | It is the Harris-Foulkes energy of the input density. The converged energy has none of the limits of this table. |
    | The same with a magnetic field | First order | The total energy does not contain the energy of the field. The sum of `total_energy` and `field_energy` of one entry of `scf.history` is second order. |
    | The same with a constrained moment | First order | The sum with `constraint_energy` is not measured. |
    | The same on the last rung of `mixing_mode='robust'`, which mixes the Hamiltonian | First order | `scf.history[i]["merit"]` is the energy to read. |

    **How the run starts and stops**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `startingwfc` in the `&electrons` namelist | Not read | You give it as a keyword of `get_scf`. |
    | `get_scf(startingwfc='random')` or `'file'` | Error | |
    | `max_iterations` reached | Warns, `scf.converged` is `False` | The other methods of `calc` that start from the ground state then give an error, because they need a converged density. |
    | `becsum_conv_thr` in a norm-conserving run | Error | It has no `becsum`. |
    | `becsum_conv_thr` with `scf_solver='newton-krylov'` | Error | |
    | A functional that the pseudopotentials name and that we do not implement | Error | It is never replaced by LDA. |

    **`K_POINTS gamma`, the half sphere of plane waves**

    `K_POINTS gamma`, which is `kmesh="gamma"` with keywords, asks for the
    half-sphere storage of the gamma trick, which
    halves the memory of the wavefunctions.

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A norm-conserving run with `nosym = .true.`, no spinor or spiral and no Hubbard $U$ | Runs on the half sphere | For a crystal with symmetry, `nosym = .true.` is the way to keep the half sphere. |
    | Any other run | Runs an explicit $k = 0$ on the full sphere, and warns | The same result at twice the cost. `calc.estimate()` makes the same choice as the run, so it sizes the run either way. |
    | After a run on the half sphere: the forces and the stress with `method='analytic'` | Error | Their plane-wave sums are not written for it. Use the same cell at `K_POINTS automatic` with `1 1 1 0 0 0`, which is exact. |
    | The optical conductivity, the Kerr angle, second-harmonic generation and the shift current | Error | The same way out. |
    | A response to an electric field: the dielectric tensor, the Born charges, the Raman tensor and the strain response | Error | The same way out. |
    | The ultracell | Error | The same way out. |
    | A Berry-phase field, `lelfield` | Error | As in `pw.x`. |
    | The dynamical matrix, also a partial one, the topological invariants and a potential-only meta-GGA | Work on the half sphere | |
    | The projected density of states, the site angular momenta, the absorption spectrum, the transverse spin susceptibility, the STM image, the tunnelling spectrum and both transmissions | Work on the half sphere | |
    | The band velocities | Work | The code copies the states onto the whole sphere before it takes $\partial H/\partial\mathbf k$. |
    | Real-time propagation | Works | The states are solved again on the whole sphere. |

    **Checkpoints**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The stress, the solver, the history and the site charges and moments | Not stored | A checkpoint holds the state and not the report of the run. |
    | A DFT+U state | Saved | Its Hubbard manifold is built again from the `HUBBARD` card when it is loaded. |
    | A fixed-spin-moment state | Saved | With the field that the scheme reached. |

    **`mixing_mode='robust'`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Any run | Not guaranteed to converge | Convergence is proved only for its last step, damped mixing of the Hamiltonian, and the rest is measured. It can also find another solution than plain Anderson. |
    | Marzari-Vanderbilt or Methfessel-Paxton smearing | Runs, and warns | Its energy is not a lower bound there, so it keeps a step on the residual only, and it has no last step. |
    | Tetrahedra, a potential-only meta-GGA, `lelfield`, a magnetic field that is updated or reduced during the run, `rotate_moments`, `scf_solver`, and `mixing_beta_mag` | Error | The mode sets `mixing_beta_mag` itself. |
    | k-point pools, a checkpoint | Works | A run that continues from a checkpoint takes the same steps as a run that was not stopped. |
    | `mixing_from` alone | Works | The mixer history is kept and the step control starts again. |
    | The ultracell | Does not take it | |

    **`mixing_mode='ldos'`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A magnet | Screens only the charge | The magnetization takes `mixing_beta`, and the soft direction of a magnet is not helped. |
    | Fixed or `from_input` occupations | Plain Anderson mixing, and warns | There are no states at the Fermi level. |
    | A metal on a semiconductor, a $d$-electron magnet | Does not help | On a bulk $d$-metal it takes more iterations than `anderson`. |
    | Near a magnetic transition | Can change the state found | See the numbers below. |
    | Tetrahedra | Works | The delta at the Fermi level is the derivative of the tetrahedron weights, so no width is needed. On a bulk metal it gives the same energy as `anderson`. |
    | As the `warmup_mixing` of the Newton solver | Works | Not together with tetrahedra, because we have not checked that case. |
    | The ultracell, a response loop | Error | |
    | Under `scf_solver='newton-krylov'` | Not used | The solver uses Kerker and `mixing_mode` does not reach it. |

    **`mixing_mode='adaptive'` and `mixing_beta_mag`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `mixing_mode='adaptive'` with `mixing_beta` above 0.5 | Warns | The steps then reach their maximum within two iterations and the run is plain linear mixing. |
    | Adaptive mixing with a preconditioner | Error | Its step lengths act point by point in real space. So in the ultracell, where Kerker is on by default, it needs `kerker=False`. |
    | `mixing_beta_mag` with `mixing_mode='adaptive'` | Error | That mode already has one step length per component. |
    | `mixing_beta_mag` that is not positive | Error | |
    | `mixing_beta_mag` with an ultrasoft or PAW run, a Hubbard $U$ or a meta-GGA | Acts on the density only | The augmentation charge, the Hubbard occupations and the kinetic-energy density keep `mixing_beta`. The residual of the augmentation charge is written into `scf.history` at every iteration as `becsum_accuracy`, outside the `dr2` that decides convergence, so you can ask with a number whether it needs a step of its own. |

    **The Newton solver, `scf_solver='newton-krylov'`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A fixed occupation that cuts a degenerate multiplet, as the Hund's-rule filling of an atom does | Converges, and warns | The wavefunctions and the band-resolved quantities depend on which members of the multiplet are filled. A smearing is the cure. |
    | `"jvp": "autodiff"` at a degenerate band, for example the threefold band of silicon at $\Gamma$ | Runs, the Jacobian is not exact | It is worse from a cold start and at a tight eigensolver threshold. |
    | The default `"finite-difference"` | Runs, Newton still converges | It starts the eigensolver from the converged states, so it is the derivative of a slightly different map. |
    | `"jvp": "sternheimer"` | Works | It does not depend on which states fill a degenerate multiplet. |
    | `"jvp": "sternheimer"` with a meta-GGA such as `tb09` in an unpolarized run with norm-conserving pseudopotentials | Works | |
    | `"jvp": "sternheimer"` in a magnetic noncollinear run with norm-conserving pseudopotentials and the LDA | Works | |
    | `"jvp": "sternheimer"` with a streamed wavefunction store on a CPU | Works | |
    | `"jvp": "sternheimer"` with a Hubbard $U$, a meta-GGA with PAW, a meta-GGA at `nspin = 2` or in a noncollinear run, a magnetic noncollinear run with ultrasoft or PAW pseudopotentials or with a GGA, a streamed store on a GPU, a fixed occupation that cuts a degenerate multiplet, tetrahedra, `from_input` occupations, `tot_magnetization` with a smearing, a spin spiral, a saw-tooth or Berry-phase electric field, and a magnetic field or a constrained moment | Error | |
    | Tetrahedra and `from_input` occupations with the default `"finite-difference"` Jacobian and with `"autodiff"` | Works | |
    | Tetrahedra and `from_input` occupations with k-point pools | Error | We have not checked them there. |

    **The Newton solver with a magnetic field or a constrained moment**

    Here the field is solved together with the density. The solver stops when
    the field times the moment error is below `conv_thr`. This is the error of
    the total energy, which does not contain the field energy.

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A uniform magnetic field (`B_field`) in a collinear run | Works | |
    | A constrained moment of the kind `atomic`, `atomic direction` or `total` in a noncollinear run | Works | |
    | The field scheme `fsm` in a collinear run, and `atomic fsm` and `atomic fsm direction` in a noncollinear run | Works | With 40 steps or with the defaults the solver can stop before it converges. The mixing loop then takes over and accepts the moment to 1e-3 Bohr magnetons, so the run reports converged while the total energy can be off by 1e-11 to 3e-9 Ry. The code warns when this happens. |
    | `fsm_update = 'secant'` | Error | |
    | `fsm` in a noncollinear run | Error | |
    | `atomic fsm` or `atomic fsm direction` together with `lspinorb = .true.` | Error | |
    | A field scheme with k-point pools | Error | |
    | A field scheme together with a Hubbard $U$, a meta-GGA, tetrahedra or `from_input` occupations, or `K_POINTS gamma` | Error | |
    | `reducebf` below 1 | Error | There the field goes to zero, so the solver would solve the problem without the field. |
    | `total direction`, `atomic texture`, a `LOCAL_MAGNETIC_FIELDS` card, a uniform field in a noncollinear run, a constrained moment in a collinear run, and `"jvp": "autodiff"` with any field | Error | These are not checked yet. |

    **The Newton solver with a noncollinear Hubbard $U$**

    In a noncollinear run the occupation matrix of DFT+U is complex. The Newton
    solver keeps its real and its imaginary part, as the mixing loop does.

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A Hubbard $U$ on a norm-conserving spin spiral | Works | From the atomic start it can find another self-consistent state than the mixing loop, see the numbers below and the page [Spin spirals](spirals.md). |
    | A Hubbard $U$ in an ultrasoft noncollinear run | Works | |
    | A noncollinear $U$ with a PAW dataset, with spin-orbit coupling switched on, on an ultrasoft spiral, in a norm-conserving run without a spiral, together with a magnetic field or a constrained moment, with k-point pools, and with `"jvp": "autodiff"` | Error | We have not checked these cases. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The 2D cutoff on the hBN layer of `ph_2d/scf.in` | `pw.x` 7.5 | Total energy -26.70549012 Ry, equal. Stress xx equal, zz 4e-8 Ry/bohr$^3$. |
    | The 2D cutoff on the ultrasoft carbon trilayer of `pw_dipole/2dcutoff.in` | `pw.x` 7.5 at `conv_thr = 1e-10` | Total energy -68.25616862 Ry, equal. Forces 1.5e-7 Ry/bohr, stress equal to the printed digits. |
    | The 2D cutoff on a tilted hBN layer, with forces along $x$ and $z$, under LDA | `pw.x` 7.5 | Every force component to 7e-8 Ry/bohr and every stress component to 5e-9 Ry/bohr$^3$. |
    | The same layer under PBE | `pw.x` 7.5 | The energy equal to 1e-8 Ry. The core-correction force on N differs by 9.6e-5 Ry/bohr and its stress by 0.16 kbar, with or without the cutoff. A finite difference of the energy of `pw.x` puts most of this force error on the side of `pw.x`. |
    | The 2D cutoff with `K_POINTS gamma` and `nosym = .true.`, on half of the plane waves | `pw.x` 7.5 with its gamma tricks | Energy and Ewald term equal, stress to 5e-8 Ry/bohr$^3$. |
    | The stress terms of the 2D cutoff | The formulas of `pw.x`, written out | Equal to 1e-9 Ry/bohr$^3$, term by term. |
    | The energy of the first four iterations of `pw_scf/scf.in` | The "Harris-Foulkes estimate" lines of `pw.x` | 9.5e-6, 6.0e-6, 4.1e-7 and 1.8e-7 Ry. |
    | The order of the error of an unconverged iteration, on silicon, from a density at a distance $s$ from the converged one | The converged energy | 3.00e-3, 7.53e-4, 1.884e-4 and 4.71e-5 Ry at $s$ = 0.4, 0.2, 0.1 and 0.05. Each halving of $s$ divides the error by 4, so it is second order. |
    | The start without the random factor, on bismuthene | Its ground state | It converged 47 mRy above the ground state and gave no warning. |
    | `becsum_conv_thr = 1e-7` on PAW silicon at `conv_thr = 1e-6` | A run converged at `conv_thr = 1e-12` | 9.3e-8 Ry without the option, after five iterations. 6.5e-12 Ry with it, after twelve. |
    | The projected density of states, the site angular momenta, the absorption spectrum, the transverse spin susceptibility, the STM image, the tunnelling spectrum and both transmissions on the half sphere | An explicit $k = 0$ | 1e-7 or better. |
    | `mixing_mode='ldos'` near a magnetic transition, on `benchmarks/fe-unstable.in` | Plain `anderson` | It lands on a moment of 0.42 $\mu_B$, where plain `anderson` stops at the nonmagnetic state. |
    | `mixing_mode='ldos'` with tetrahedra on the ten-site aluminium cell `al10-metal-tetra.in` | `pw.x` | It needs 19 iterations, where `pw.x` needs 55. |
    | The `"autodiff"` Jacobian at a degenerate band | The exact Jacobian | A factor of 2.3 off at `ethr` $=10^{-13}$. |
    | The default `"finite-difference"` Jacobian | The exact Jacobian | 5 to 40 per cent off, and Newton still converges with it. |
    | The Newton solver with tetrahedra, on `al-tetrahedra.in` | `pw.x` | The total energy agrees to 3e-9 Ry. |
    | The Newton solver with `fsm` on `fe-fsm.in`, with `scf_solver_options={"forcing": 0.5, "warmup": 6, "max_iterations": 80}` at `conv_thr = 1e-11` | The mixing loop | It stops after 39 steps, and the total energy agrees to 8e-13 Ry. |
    | The same options on a canted iron pair with 8 k-points | The mixing loop | It needs 63 steps (`atomic fsm`) and 60 steps (`atomic fsm direction`). The total energy then agrees to 7e-13 Ry, or to the mixing loop's own error of 1e-9 Ry for `atomic fsm direction`. This takes 3 to 5 times the time of the mixing loop. We did not measure the default options of the Newton solver here. |
    | The map of the Newton solver with a noncollinear $U$, on the nickel-iodine spiral `nii-chain-spiral.in` with $U$ = 4 eV and on the iron pair of `fe2-canted-nosoc.in` with $U$ = 4 eV and both moments along (1, 1, 0), in three runs on two machines | One more step of the mixing loop at its converged state | The two give the same error, to 1.1e-12 Ry or better. So the map it solves is the map of the mixing loop. The old solver kept only the real part, and there it was 1e4 and 3e6 times larger. |
    | The Newton solver on the iron pair with $U$ | The mixing loop | It finds the state of the mixing loop, with the total energy 3e-9 Ry apart or better at `conv_thr = 1e-9`. |
    | The Newton solver on the spiral with $U$ | The mixing loop | From the atomic start it finds another self-consistent state, 7.3 mRy lower, and it stays at the state of the mixing loop when it starts there (see the spin spirals page). |

## Things to try

- **Take a small step.** Run `calc.get_scf(mixing_beta=0.1)` on the silicon of
  this page and count the iterations in `scf.history`. The cell is short and
  silicon is an insulator, so the sketch says that a large step is stable. How
  many more iterations does the small step cost, and is the energy the same?
- **Look for the lattice constant.** Change `a=10.20 * bohr` to `10.10 * bohr`
  and to `10.30 * bohr` and compare the three total energies. Is 10.20 bohr at
  the minimum, and on which side is the lattice constant of LDA? The page
  [Stress and the cell](stress.md) finds it with the stress instead.

The notebooks for this page are
[02, silicon](https://github.com/joselado/defuqumat/blob/master/notebooks/02_silicon_scf_and_bands.ipynb)
and
[17, reaching self-consistency](https://github.com/joselado/defuqumat/blob/master/notebooks/17_reaching_self_consistency.ipynb).
