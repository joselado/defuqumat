# Your own crystal

What do we have to choose before a number from a plane-wave calculation has a
meaning? In this page we compute a crystal that is not in the repository, and for
concreteness we take diamond, whose structure we know from X-ray diffraction. We
have to choose four things:

1. The structure, which is the Bravais lattice, the lattice constant and the atomic positions.
2. The pseudopotential of each element, which also fixes the functional.
3. The plane-wave cutoff.
4. The k-mesh, which says how finely the Brillouin zone is sampled.

The first two are physics. The last two are numerical parameters, so we have to
converge them for the quantity we want.

| | In short |
|---|---|
| **What we compute** | The total energy of a crystal of your own, and how it converges with the cutoff and with the k-mesh |
| **What measures it** | X-ray diffraction gives the structure that goes in. What comes out is compared with experiment on the other pages of this guide. |
| **Where it appears** | Insulators (diamond, Si), metals (Al), magnets (Fe, Ni), slabs and molecules in a box, heavy elements (Bi, Pt) |
| **The calls** | `Calculator.from_keywords(...)`, `Calculator.from_file(path)`, `Calculator.from_text(text)`, `calc.with_positions(positions)`, `calc.with_cell(at)`, `calc.with_kpoints(kpoints)`, `calc.with_system(system)` |

## The two numerical choices: plane waves and k-points

Let us start with the basis. A state of a crystal is a Bloch state, a plane wave
$e^{i\mathbf k\cdot\mathbf r}$ times a function with the period of the lattice. A
periodic function is a sum of the plane waves $e^{i\mathbf G\cdot\mathbf r}$ of
the reciprocal lattice vectors $\mathbf G$. So each state is a list of
coefficients, one for each $\mathbf G$. The list is infinite, and we cut it: we
keep the plane waves with a kinetic energy below a cutoff,
$|\mathbf k + \mathbf G|^2 < E_{\rm cut}$ in Rydberg units. A plane wave with a
large $\mathbf G$ changes fast in space, so the cutoff says how fine a detail of
the state the basis can describe, and this is the only parameter of the basis.

The second choice is the k-mesh. The density is an integral over all the
$\mathbf k$ of the Brillouin zone, and we replace it by a sum over a regular
mesh of points.

![Sketch: the plane waves inside two cutoffs, a k-mesh in a square Brillouin zone with and without a shift, and the error of the band energy of a metal and of an insulator against the number of k-points.](img/own-crystal_sketch_basis.png#only-light)
![Sketch: the plane waves inside two cutoffs, a k-mesh in a square Brillouin zone with and without a shift, and the error of the band energy of a metal and of an insulator against the number of k-points.](img/own-crystal_sketch_basis-dark.png#only-dark)

The left panel shows the reciprocal lattice of a square crystal. The blue points
are the 21 plane waves inside the smaller circle, and a cutoff about twice as large in
energy adds the orange ones, 37 in all. In three dimensions the number grows as
$E_{\rm cut}^{3/2}$. The middle panel is the Brillouin zone with a mesh of
$4\times4$ points, and the same mesh shifted by half a step. Many points are
related by the symmetry of the square, and only those in the grey wedge have to
be computed: 6 of the 16 points of the first mesh, and 3 of the 16 of the shifted
one. On the square lattice the shifted mesh is the cheaper one. This is not
general: on the fcc lattice of diamond the $6\times6\times6$ mesh has 16
different points, and 28 when it is shifted.

The right panel shows how fast the sum converges, on two chains. The blue curve
is an insulator with a full band. Its error falls by a constant factor with each
k-point, to $2\times10^{-10}$ of the hopping at 40 points. The orange curve is a
metal with a half-filled band. There the sum stops at the Fermi level, where the
occupation jumps from one to zero, and the error is still $10^{-3}$ at 40 points.
So an insulator needs few k-points and a metal needs many, together with a
smearing of the jump, as in [Density of states](dos.md).

??? example "Code of this figure (docs/figures/own-crystal_sketch_basis/)"

    ```python title="plot.py"
    --8<-- "own-crystal_sketch_basis/plot.py"
    ```

## The pseudopotential

Why do we need a pseudopotential at all? Near a nucleus the potential is very
deep. The core electrons sit there, and a valence state has to be orthogonal to
them, so it oscillates fast near the nucleus. These oscillations would need a
very large cutoff, and they do not take part in the bonds. So we replace the
nucleus and its core electrons by a weaker potential, which is built so that the
valence state is the same outside a core radius $r_c$ and smooth inside it.

![Sketch: the 2s state of a hydrogen-like atom and a pseudo wavefunction with no node, and the potential -1/r against the pseudopotential that has this state at the same energy.](img/own-crystal_sketch_pseudo.png#only-light)
![Sketch: the 2s state of a hydrogen-like atom and a pseudo wavefunction with no node, and the potential -1/r against the pseudopotential that has this state at the same energy.](img/own-crystal_sketch_pseudo-dark.png#only-dark)

The sketch does this for the simplest state with a node, the 2s state of the
hydrogen atom. In the left panel the orange curve is this state, with its node
at 2 bohr. The blue curve is the pseudo wavefunction. It is the same beyond
$r_c = 3.8$ bohr, it has no node, and it holds the same charge inside $r_c$,
15% of an electron. The right panel shows the two potentials. The true one is
$-1/r$, which has no lower limit. The pseudopotential is the potential that has
the blue state at the same energy, $-1/8$ Hartree. It is equal to $-1/r$ beyond
$r_c$, it is weaker everywhere inside, and at the nucleus it is finite, $-1.1$
Hartree. So seen from the valence electron, the core is less attractive than the
bare nucleus. This is why the valence density of silicon is small on the atoms,
as we see in [Total energy and the density](ground-state.md).

A pseudopotential with this property, the same charge inside $r_c$, is what is
called norm-conserving. Ultrasoft and PAW datasets give up this condition, which
makes the states smoother and the cutoff lower. The charge that is missing is
added back on a finer grid, so they need a larger cutoff for the density,
`ecutrho`, eight to twelve times `ecut`.

??? example "Code of this figure (docs/figures/own-crystal_sketch_pseudo/)"

    ```python title="plot.py"
    --8<-- "own-crystal_sketch_pseudo/plot.py"
    ```

### Where to get a pseudopotential

The repository has only the pseudopotentials that its tests need, in
`tests/data/pseudo/`. For other elements you can take them from three common
sources:

- The table of Quantum ESPRESSO, at `pseudopotentials.quantum-espresso.org`.
- The PseudoDojo set.
- The SSSP library, which also gives a recommended cutoff for each element.

The code reads norm-conserving, ultrasoft and PAW files. The header of the file
says which functional was used to generate it, and we use this functional unless
you set `input_dft`. Notebook
[05](https://github.com/joselado/defuqumat/blob/master/notebooks/05_gradient_corrections.ipynb)
shows what changes between LDA and PBE.

The functionals we have are LDA (PZ), PBE, revPBE and PBEsol. We write down only
the energy of the functional, and the code takes the potential as its gradient.
Two more functionals work the other way around. `input_dft = 'tb09'` (Tran and
Blaha) and `input_dft = 'bj06'` (Becke and Johnson) are meta-GGA potentials
with no energy behind them. They are used for band gaps, and for silicon
`tb09` gives a gap of 1.13 eV, in a run where LDA gives 0.49 eV. The page
[What DFT describes, and what it does not](what-dft-describes.md) says which
functional is good for which class of material.

## Which crystal needs what

- **Insulators such as diamond and silicon.** A few k-points are enough. The
  cutoff is set by the hardest pseudopotential of the cell, and carbon is a hard
  one, as the convergence test below shows.
- **Metals such as aluminium.** They need a `smearing` and many k-points. On the
  page about [phonons](phonons.md), one phonon frequency of aluminium changes by
  20 per cent between two k-meshes.
- **Magnets such as iron and nickel.** They need `spin` and a starting moment on
  the atoms, because nothing in the SCF breaks the symmetry between the two spins
  on its own. The moment also moves with the k-mesh
  ([Collinear and noncollinear magnetism](magnetism.md)).
- **Slabs and molecules.** The cell is periodic in all three directions, so a
  slab is a stack of slabs with vacuum between them. The thickness of the vacuum
  is a third numerical parameter.
- **Heavy elements such as bismuth and platinum.** They need `spin_orbit=True`
  and fully relativistic pseudopotentials ([Spin-orbit coupling](spin-orbit.md)).

## The crystal as keywords

We give the crystal as keywords, with lengths in angstrom and energies in eV,
which is how a structure is usually given in a paper or a database. This is
diamond, with `Calculator.from_keywords`. We compute its total energy with
`diamond.get_scf()`:

```python
from defuqumat import Calculator

diamond = Calculator.from_keywords(
    lattice="fcc", a=3.567,                       # angstrom
    atoms=[("C", (0, 0, 0)), ("C", (0.25, 0.25, 0.25))],
    pseudos={"C": "C.pz-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=476.0, ecutrho=3808.0,                   # eV
    kmesh=(6, 6, 6), nbands=8,
)
print(diamond.get_scf().total_energy)   # in Ry
```

```
-22.855579394801527
```

The lattice is fcc with the cubic lattice constant of diamond, and the two atoms
are in crystal coordinates. The dataset is ultrasoft, so `ecutrho` is eight times
`ecut`. `nbands=8` gives four occupied and four empty bands.

??? note "All the keywords of `Calculator.from_keywords`"

    The keywords are the following.

    - **`lattice`**: `"sc"`, `"fcc"`, `"bcc"`, `"hexagonal"`, `"tetragonal"` or
      `"orthorhombic"`, with the lengths `a`, `b` and `c` in angstrom. For any
      other lattice you give the three lattice vectors in angstrom, as rows.
    - **`atoms`**: one `(species, (x, y, z))` per atom. The positions are in
      crystal coordinates, or cartesian in angstrom with `coordinates="angstrom"`.
    - **`pseudos`**: the UPF file of each species. The mass is the standard atomic
      weight of the element, unless you give `masses={"C": 12.011}`.
    - **`ecut`**, **`ecutrho`**: the two cutoffs in eV. If you do not give
      `ecutrho`, it is four times `ecut`, as in `pw.x`.
    - **`kmesh`**, **`kshift`**: the Monkhorst-Pack mesh and its half-step shift,
      or `kmesh="gamma"` for the single point. An explicit list of k-points is
      `kmesh=[((k1, k2, k3), weight), ...]`, in crystal coordinates. You always
      give `kmesh`, as you always give `ecut`, because no default is right for
      every crystal. A band path is not given here but to `calc.get_bands`, by the
      names of its points, as in [Band structure](bands.md).
    - **`smearing`**, **`smearing_type`**: the width in eV for a metal, and
      `"gaussian"`, `"methfessel-paxton"`, `"marzari-vanderbilt"` (or `"cold"`) or
      `"fermi-dirac"`. The short names of `pw.x`, `"mp"`, `"mv"` and `"fd"`,
      also work.
    - **`spin`**: `"collinear"` or `"noncollinear"`. The starting moment of an atom
      is a third entry in `atoms`, in Bohr magnetons, for example
      `("Fe", (0, 0, 0), 2.5)`. It is a number for a collinear run and a cartesian
      vector for a noncollinear one.
    - **`spin_orbit`**: `True` adds spin-orbit coupling, and needs fully
      relativistic pseudopotentials.
    - **`nbands`**, **`functional`**: the number of bands and the functional, as
      `nbnd` and `input_dft` of `pw.x`.
    - **`fixed`**: the coordinates that a relaxation keeps fixed. The atoms are
      counted from 0. `fixed=[0, 2]` fixes atoms 0 and 2, and `fixed={1: "z"}`
      fixes only the z coordinate of atom 1.
    - **`band_occupations`**: fixed occupations of the bands, one list for each
      spin channel. This is `occupations = 'from_input'` of `pw.x`, and it does not
      go with `smearing`.
    - **`hubbard`**, **`hubbard_projectors`**: the DFT+U parameters in eV, for
      example `hubbard={"U": {"Fe-3d": 4.3}}`, and the projectors, `"atomic"` if
      you do not give them, `"ortho-atomic"` or `"norm-atomic"`.
    - **`field`**, **`fields`**: a Zeeman field in eV, as a cartesian vector. It is
      one field for the whole cell (`B_field` of `pw.x`), or one for each atom.
    - **`tensor_moments`**: fixed tensor moments of a Hubbard shell, as
      `[("Fe-3d", k, p, r, t, value)]`, as `tm3fix` of Elk.
    - **`qe`**: any other variable of `pw.x`, with its own name and in its own
      units, for example `qe={"electrons": {"conv_thr": 1e-10}}`. A variable that
      a keyword already sets gives an error, so each value is given only once. An
      indexed variable is one key, for example `"starting_magnetization(1)": 0.5`.
    - **`cards`**: any other card of `pw.x`, as its lines, in its own format and
      units, for example `cards={"ATOMIC_FORCES": ["C 0 0 0", "C 0 0 0"]}`. A card
      with an option is `{"NAME": (option, lines)}`. A card that a keyword already
      writes gives an error.

    Any other keyword is an option of the calculator, as in `Calculator.from_file`.

## The two convergence tests

Let us now converge the two numerical parameters. A plane-wave basis has one
parameter, the cutoff `ecutwfc`, and the integral over the Brillouin zone has one
parameter, the k-mesh. Neither is a property of the crystal, so we cannot look
them up, and we measure them instead. With keywords a convergence test is a loop
over a number:

```python
for ecut in (272, 408, 544, 680, 816):          # eV
    calc = Calculator.from_keywords(
        lattice="fcc", a=3.567,
        atoms=[("C", (0, 0, 0)), ("C", (0.25, 0.25, 0.25))],
        pseudos={"C": "C.pz-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=ecut, ecutrho=8 * ecut, kmesh=(6, 6, 6), nbands=8,
    )
    print(ecut, calc.get_scf().total_energy)
```

```
272 -22.801895577349846
408 -22.854772408640674
544 -22.85580238486124
680 -22.85635162334444
816 -22.856602735611293
```

The energy goes down with each step, by 53 mRy from 272 to 408 eV and by 0.25 mRy
from 680 to 816 eV. These cutoffs are 20, 30, 40, 50 and 60 Ry.

![The total energy of diamond against the cutoff and against the k-mesh.](img/own-crystal_convergence.png#only-light)
![The total energy of diamond against the cutoff and against the k-mesh.](img/own-crystal_convergence-dark.png#only-dark)

In the left panel we show the total energy against `ecutwfc`, measured from the
value at 60 Ry, on the $6\times6\times6$ mesh of the file of the next section. In
the right panel we show the total energy against the mesh $n\times n\times n$,
measured from the $10\times10\times10$ mesh, at the 35 Ry of the file. The dashed
line is $10^{-4}$ Ry, which is roughly the accuracy that an energy difference
between two structures needs.

We see that the cutoff converges from above, because a larger basis can only
lower a variational energy. For this carbon dataset it converges slowly, and at
35 Ry the total energy is still $10^{-3}$ Ry above the value at 60 Ry. The k-mesh
converges fast, because diamond is an insulator, as the blue curve of the first
sketch does. A metal has a Fermi surface, so it needs many more k-points for the
same accuracy.

What you have to converge is the quantity that you will report, not only the
total energy. A band gap or a lattice constant is often converged at a lower
cutoff than the total energy, because the errors cancel in a difference.

!!! note "A band gap from the SCF mesh"
    The smallest gap among the k-points of the SCF mesh is not the band gap.
    The conduction band minimum of diamond is on the line from $\Gamma$ to X,
    and this point is on none of the meshes. So we compute the gap from a band
    structure along a k-path, as in [Band structure](bands.md):

    ```python
    bands = diamond.get_bands(kpoints=diamond.kpath("G-X", npoints=100), nbnd=8)
    print(f"indirect gap {bands.gap(8):.2f} eV")
    ```

    ```
    indirect gap 4.13 eV
    ```

    On this path of 100 points, the run of the snippet, the minimum is at 73%
    of the way from $\Gamma$ to X. In the same run, the smallest gap among the
    k-points of the $6\times6\times6$ mesh is 4.15 eV.
    Both are LDA gaps, below the measured one of about 5.5 eV.

??? example "Code of this figure (docs/figures/own-crystal_convergence/)"

    ```python title="compute.py"
    --8<-- "own-crystal_convergence/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "own-crystal_convergence/plot.py"
    ```

## From a `pw.x` input file

If you already have an input file of Quantum ESPRESSO, you do not have to
translate it. This is the input file of the same diamond:

```fortran title="docs/figures/own-crystal_convergence/diamond.in"
--8<-- "own-crystal_convergence/diamond.in"
```

It is a normal `pw.x` input file, and it means the same thing as in Quantum
ESPRESSO. `ibrav = 2` is the fcc lattice, `celldm(1)` is the cubic lattice
constant in bohr, and the two atoms are given in crystal coordinates. An input
file written for `pw.x` runs here without changes, and an input file written here
runs in `pw.x`. We read it with `Calculator.from_file`:

```python
from defuqumat import Calculator

diamond = Calculator.from_file("docs/figures/own-crystal_convergence/diamond.in",
                               pseudo_dir="tests/data/pseudo")
print(diamond.get_scf().total_energy)   # in Ry
```

```
-22.855601709665372
```

The pseudopotentials are UPF files, and the code reads their names from the
`ATOMIC_SPECIES` card and looks for them in `pseudo_dir`. If you do not give
`pseudo_dir`, the code uses the `pseudo_dir` of the `&control` namelist, and
then the folder of the input file.

The keywords above are $2\times10^{-5}$ Ry away from this file, because 3.567 Å
and 476 eV are the rounded values of 6.74 bohr and 35 Ry. With the exact values
the two give the same energy to the last digit. The reason is that the code
writes the keywords as a `pw.x` input and then reads it in the same way as a
file. So the defaults and the errors are the same for both, and
`defuqumat.io.keywords.pw_input_text(...)` gives you this input as text, for
example to run the same crystal in `pw.x`.

If you have the text of an input and not a file, you use
`Calculator.from_text`. The input is text, so a convergence test is just a loop
over a string replacement:

```python
text = open("docs/figures/own-crystal_convergence/diamond.in").read()

for ecut in (20, 30, 40, 50, 60):
    new = text.replace("ecutwfc = 35.0, ecutrho = 280.0",
                       f"ecutwfc = {ecut}, ecutrho = {8 * ecut}")
    calc = Calculator.from_text(new, pseudo_dir="tests/data/pseudo")
    print(ecut, calc.get_scf().total_energy)
```

```
20 -22.801990076703404
30 -22.854797141116315
40 -22.855825099078146
50 -22.856374358057852
60 -22.856625050873173
```

These are the points of the left panel of the figure above.

## Changing the crystal from Python

We can also change the crystal without writing a new input. Four methods
give a new calculator with a changed crystal, and the old calculator does not
change. When this makes sense, each method passes the converged density to the
new calculator as a starting guess.

- **`calc.with_positions(positions)`**: the same cell with the atoms moved. The
  positions are cartesian, in bohr, with shape `(atoms, 3)`. The density of the
  old geometry is the starting guess, so the new SCF needs fewer iterations.
- **`calc.with_cell(at, positions=None)`**: a deformed cell. `at` holds the three
  lattice vectors in bohr, as rows. The density is not used as a starting
  guess, because a new cell has a new grid.
- **`calc.with_kpoints(kpoints)`**: the same crystal on another k-set, for
  example the full mesh next to its irreducible wedge. The two must give the same
  energy, so this is a check of the symmetry reduction.
- **`calc.with_system(system, basis=None)`**: any other `System` with the same
  species, for example one changed with `calc.system.with_b_field(...)`. Use this
  and not `Calculator(calc.system, ...)`. A `System` does not keep the input's
  `&electrons` namelist, so a new `Calculator` runs at the default `conv_thr`
  even when the input asks for 1e-13. `with_system` keeps the options of
  `calc`. With `basis=calc.calculation.basis` the new crystal uses the same
  plane waves, which is what a finite difference at a fixed basis needs. The
  spin regime must stay the same. To change it, use `calc.with_spin(...)`.

## Before you trust a new crystal

Before we trust the numbers of a new crystal, we check four things.

- The functional that the code reports. It comes from the header of the
  pseudopotential file, unless `input_dft` sets it.
- The symmetry that the code found. An atom typed 0.001 off its site in
  crystal coordinates, about 0.005 bohr in diamond, removes symmetry operations, and then the run uses more k-points
  and takes longer, but the result is the same.
- The vacuum, for a slab or a molecule. It must be thick enough that the
  periodic images do not see each other, and this is a convergence test of its
  own.
- The number of bands. An insulator needs the occupied bands and the ones
  you want to look at, and a metal needs bands well above the Fermi level.

The first two are one line each, on the diamond of this page:

```python
print(diamond.calculation.functional.name)
print(len(diamond.system.symmetry_group()), "symmetry operations,",
      diamond.system.kpoints.nk, "k-points")
```

```
PZ
48 symmetry operations, 16 k-points
```

The functional is the LDA of Perdew and Zunger, and the 216 points of the mesh
are 16 different ones. With the second atom at `(0.25, 0.25, 0.251)` the same two
lines give 2 symmetry operations and 68 k-points.

## What these choices leave out

A converged cutoff and a converged k-mesh give the exact answer of the model, and
not of the crystal. The model has two approximations that no convergence test
sees. The first one is the functional, and the page
[What DFT describes, and what it does not](what-dft-describes.md) says what it
gets wrong for each class of material. The second one is the pseudopotential. It
keeps the core electrons frozen as they are in the atom, so a property that
depends on the core, or on semicore states that the dataset does not have, is not
right. Also the structure is an input here. You can take it from experiment, or
relax it as in [Forces and relaxation](forces.md) and
[Stress and the cell](stress.md), and for silicon the two differ by 0.3 per cent in the
lattice constant.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list.

    - **Nothing is read and ignored.** An input variable or a card that changes
      the physics and is not implemented gives an error with its name. A value
      equal to the default of `pw.x` gives no error.
    - **Only UPF version 2.** A UPF version 1 file gives an error, and you can
      convert it with `upfconv.x` of Quantum ESPRESSO.
    - **One functional per run.** Pseudopotentials generated with different
      functionals give an error, unless you set `input_dft`.
    - **A functional that we do not have.** It gives an error, and the code
      never replaces it with LDA. This covers the hybrid functionals and the
      meta-GGAs with an energy.
    - **`tb09` and `bj06` are potentials.** The total energy is then not the
      energy of any functional, and forces, stress, phonons and the responses
      give an error.
    - **Keywords are checked.** A misspelt keyword gives an error that lists all
      the keywords.

??? note "All the limits of the input, as tables"

    Each row is one input, what the code does with it, and why or what to do.

    **Input variables that are not implemented**

    An input variable that changes the physics and is not implemented gives an
    error with its name, so it is never read and ignored. A value equal to the
    default of `pw.x` gives no error, so an ordinary input never meets these.

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A charged cell (`tot_charge`) | Error | |
    | The corrections for an isolated system other than the 2D cutoff (`assume_isolated` = `'makov-payne'`, `'martyna-tuckerman'`, `'esm'`) | Error | `assume_isolated = '2D'` works, see [Total energy and the density](ground-state.md#a-layer-without-its-copies-the-2d-coulomb-cutoff). |
    | Two chemical potentials (`twochem`, in `&system` or in `&control`) | Error | |
    | The occupations of an isolated atom (`one_atom_occupations`) | Error | |
    | The constant-cutoff kinetic functional (`qcutz`) | Error | |
    | A fixed FFT grid (`nr1` to `nr3s`) | Error | |
    | A 3D-RISM solvent (`trism`), external ionic force fields (`nextffield`) | Error | |
    | The charged plate of a gate (`gate`) | Error | The gate gives an error also without `tefield`, because with `block = .true.` `pw.x` adds a potential barrier even to a neutral cell. |
    | The four symmetry switches `no_t_rev`, `force_symmorphic`, `use_all_frac` and `nosym_evc` | Error | Each one removes symmetry operations that the code would still use. |
    | `calculation = 'md'` and `calculation = 'vc-md'` | Error | We have no molecular dynamics. |

    **Cards**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | External forces on the atoms (`ATOMIC_FORCES`) | Error | So the test `pw_relax/relax-extfor.in` of `pw.x` gives an error. |
    | Constraints on the motion of the ions (`CONSTRAINTS`) | Error | It gives an error also in an SCF, where `pw.x` ignores it, because the same calculator can be relaxed later. |
    | A charged cell (`TOTAL_CHARGE`) | Error | |
    | A card of zeros, `nconstr = 0` or a charge of zero | No error | `pw.x` then does nothing with the card either. |

    **`Calculator.from_keywords`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A named lattice without its `b` or `c` | Error | |
    | A species without a pseudopotential | Error | |
    | An atom with a moment but no `spin` | Error | |
    | A variable in `qe` that a keyword already sets | Error | Each value is given only once. |
    | A card in `cards` that a keyword already writes | Error | |
    | A misspelt keyword | Error | The error lists all the keywords. |
    | An input of a `pw.x` file that has no keyword of its own | Works | Every input of a `pw.x` file can be given with keywords, through `qe` and `cards`. |
    | Named k-points on a crystal given by its lattice vectors | Not there | Named k-points exist only for the named lattices, and a crystal given by its lattice vectors gives its path with `KPoints.band_path`. |

    **DFT+U and the lattice in a `pw.x` file**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The old DFT+U variables of `&system`: `lda_plus_u`, `lda_plus_u_kind`, `Hubbard_U`, `Hubbard_U_back`, `Hubbard_J0`, `Hubbard_J`, `Hubbard_V`, `U_projection_type`, `Hubbard_parameters` and `backall` | Error, as in `pw.x` 7.5 | You write the `HUBBARD` card instead. The test is on the value, so `lda_plus_u = .false.` and `Hubbard_U = 0.0` give no error. |
    | A lattice given twice | Error, as in `pw.x` | |
    | `ibrav` different from 0 together with a `CELL_PARAMETERS` card | Error | To use the card you set `ibrav = 0`. |
    | `celldm` together with `A` | Error | |
    | A `CELL_PARAMETERS bohr` or `angstrom` card together with `celldm(1)` or `A` | Error | You either write the card in `alat` units or remove `celldm(1)` or `A`. |

    **Pseudopotentials and functionals**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A UPF version 1 file | Error | Only UPF version 2 files are read. You can convert it with `upfconv.x` of Quantum ESPRESSO. |
    | Pseudopotentials generated with different functionals | Error | Unless you set `input_dft`, and then the code warns that the functional differs from the files. |
    | A functional that is not implemented: the hybrid functionals (EXX) and the meta-GGAs with an energy (TPSS, SCAN, M06L) | Error | The code never replaces it with LDA. |
    | `tb09` or `bj06` with an ultrasoft dataset | Error | It has no partial waves to build the kinetic energy density inside the spheres. You use a PAW or norm-conserving one instead. |
    | `tb09` or `bj06` with a spin spiral | Error | |
    | `tb09` or `bj06` with DFT+U (a `HUBBARD` card) | Works | See the page on DFT+U. |
    | `tb09` or `bj06`, the total energy | Warns | The total energy is not the energy of any functional, and forces, stress, phonons and the responses give an error. |

    **`lmbj`, the local form of `tb09` for cells with vacuum**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `lmbj` with a PAW dataset | Error | The PAW spheres take one `c` and here `c` is a field. So with `lmbj` you use a norm-conserving dataset. |
    | `lmbj` with spinors, spin spirals and `nosource` | Error | These are not checked. |
    | `lmbj` with `nspin = 2` and a magnetic moment | Runs | This case is not checked yet. We checked only the case with no moment, which gives the same result as `nspin = 1`. |
    | `lmbj` in the vacuum of a slab | Holds the potential at its value in the tail of the density, where 1e-5 < n < 1e-4, for each face on its own | So a slab with two different faces, for example a Janus layer, has two values in its two vacua, and the potential has a step in the middle of the vacuum. |
    | `lmbj` in any other cell | One value is used for the whole cell | This is right for one molecule or one wire in a box. |
    | `lmbj` for two slabs in one cell, a molecule above a slab or a closed cavity | Warns after the SCF | The separate tails share one value. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | Diamond with the keywords `a=3.567` and `ecut=476.0` | The input file with 6.74 bohr and 35 Ry | $2\times10^{-5}$ Ry apart, because the keywords are rounded values. |
    | Diamond with the exact values as keywords, `a = 6.74` bohr and 35 Ry converted, and the `conv_thr` of the file | The input file | The same energy to the last digit. |
    | The cutoff of diamond at 35 Ry | The value at 60 Ry | Still $10^{-3}$ Ry above it. |
    | The gap of silicon with `tb09` | LDA | 1.13 eV, in a run where LDA gives 0.49 eV. |

## Things to try

- **Converge the k-mesh.** Write the loop of the convergence test over
  `kmesh=(n, n, n)` for $n$ = 2, 4, 6 and 8 at `ecut=476.0`, and compare with
  the right panel of the figure. How many k-points does diamond need for
  $10^{-4}$ Ry, and why would aluminium need more?
- **A coarse grid for the density.** Remove `ecutrho=3808.0` from the diamond
  of this page, so that it is four times `ecut`. The dataset is ultrasoft. How
  much does the total energy move, and what does this say about where the
  charge of an ultrasoft dataset lives?

The notebook for this page is
[25, your own crystal](https://github.com/joselado/defuqumat/blob/master/notebooks/25_your_own_crystal.ipynb).
