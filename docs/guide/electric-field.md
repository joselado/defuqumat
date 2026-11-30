# Electric fields

What is the electric polarization of a crystal, and how do we put a uniform
electric field into a calculation that is periodic? In this page we first see why
the dipole of a unit cell is not the polarization, and what replaces it. Then we
put the CO molecule in a field and compute its polarizability, we put silicon in
a finite field and compute its dielectric constant, and we compute the
polarization of AlAs and the Born charges that follow from it, the charges that
infrared light sees.

| | In short |
|---|---|
| **What we compute** | The dipole and the forces of a molecule or a slab in a saw-tooth field, the state of a crystal in a finite field from the electric enthalpy, the Berry-phase polarization $\mathbf P$ and the Born charges $Z^*$ |
| **What measures it** | A capacitance gives the dielectric constant. The current that flows in a ferroelectric hysteresis loop gives the change of $\mathbf P$. Infrared reflectivity gives $Z^*$ through the LO-TO splitting. |
| **Where it appears** | Polar molecules (CO), semiconductors (Si, AlAs, GaAs), ferroelectrics (BaTiO$_3$, PbTiO$_3$), slabs and surfaces under a gate |
| **The calls** | `calc.get_scf()` with `tefield` or `lelfield` in the input, `calc.get_forces()`, `calc.get_polarization()`, `calc.with_positions()` |

## Why is the dipole of a cell not the polarization?

Let us take the simplest crystal, a chain of period $a$. Each cell has one ion of
charge $+e$ at $x = na$ and one electron, whose charge $-e$ is centred at
$x = na + d$. The polarization should be the dipole per unit length, so we take
one cell and compute its dipole. If we cut the chain to the left of an ion, the
cell holds the ion at $0$ and the electron at $d$, and its dipole is $-e\,d$. If
we cut between the ion and its electron, the cell holds the electron at $d$ and
the next ion at $a$, and its dipole is $-e\,d + e\,a$. Both cells are correct
unit cells of the same chain, and their dipoles differ by $e\,a$. So the dipole
of a cell is not a property of the crystal. It is defined only modulo $e\,a$:

$$
p = -e\,d \pmod{e\,a} .
$$

![Sketch: a chain of ions and electrons with two choices of the unit cell, and the dipole per cell against the position of the electron.](img/electric-field_sketch_cut.png#only-light)
![Sketch: a chain of ions and electrons with two choices of the unit cell, and the dipole per cell against the position of the electron.](img/electric-field_sketch_cut-dark.png#only-dark)

In the left panel the electron sits at $d = a/4$. The green cell has the dipole
$-\tfrac14 e\,a$ and the pink cell has $+\tfrac34 e\,a$, with the opposite
sign. The right panel shows the dipole per cell as a function of $d$. It is not
one line but a family of parallel lines, the branches, one quantum $e\,a$ apart,
and the two cells of the left panel are the two dots. What all branches share is
the slope. If the electron moves by $\Delta d$, every branch changes by
$-e\,\Delta d$, and this is also the charge that flows through any point of the
chain during the move, times $a$. So a change of the polarization is well
defined, and it is a current that we can measure. A chain with an inversion
centre has $d = 0$ or $d = a/2$, the squares in the panel, so there the dipole
is zero or half a quantum.

??? example "Code of this figure (docs/figures/electric-field_sketch_cut/)"

    ```python title="plot.py"
    --8<-- "electric-field_sketch_cut/plot.py"
    ```

In a real crystal the electrons are not points. The centre $d$ of the charge of
one band in one cell is what is called a Wannier centre, and it is a phase of
the Bloch states, the Berry phase that they collect across the Brillouin zone,
divided by $2\pi$. This is the modern theory of polarization, and it is what
`calc.get_polarization()` computes in the section about the Berry-phase
polarization. The same phase solves a second problem. A uniform field needs the
operator $\mathbf r$, which is not periodic, and the polarization written as a
Berry phase lets us put a field in a crystal without it.

## Where it appears

- **Molecules and slabs.** A molecule in a field gets a dipole that is linear in
  the field, and the slope is its polarizability. For CO along the bond it is
  about 15.6 bohr$^3$. A slab in a field is a model of a capacitor plate, of a
  gated layer or of the surface under the tip of a scanning tunnelling
  microscope.
- **Semiconductors.** The dielectric constant says how much a crystal screens a
  field, and a capacitance or the refractive index below the gap measures it. For
  silicon it is about 11.7.
- **Ferroelectrics.** BaTiO$_3$ and PbTiO$_3$ have a polarization with no applied
  field, and a field can reverse it. The hysteresis loop measures the charge that
  flows when it reverses, which is twice the spontaneous polarization. For
  BaTiO$_3$ at room temperature this polarization is about 0.26 C/m$^2$.
- **Polar crystals in infrared light.** In AlAs and GaAs an atom that moves
  carries a charge of about 2, and not the formal charge 3. This is the Born
  charge, and it splits the longitudinal and the transverse optical phonons at
  the zone centre. In BaTiO$_3$ the Born charge of titanium is about 7, much
  larger than its formal charge 4, because the bond between titanium and oxygen
  is partly covalent and the electrons move a long way when the atom moves.

So what an experiment gives is a response to a field (a polarizability, a
dielectric constant) or a change of the polarization (a loop, a Born charge), and
these are also what we compute. We have no ferroelectric in this page, because
the repository has no pseudopotential for barium or titanium, so AlAs is the
real material here.

## A field across a molecule or a slab

How do we put a uniform field into a periodic cell? A linear potential is not
periodic, so we use a saw-tooth, as `pw.x` does. The potential rises linearly
over most of the cell along the reciprocal vector $\mathbf b_{\rm edir}$, and
then it falls back in a thin region of width `eopreg`, which must be in the
vacuum. You switch the field on with `tefield = .true.`, and `eamp` is its
amplitude in Hartree atomic units. `edir` and `emaxpos` set its direction and
where it falls back.

![Sketch: the saw-tooth potential of a cell with vacuum, and a crystal where the potential has nowhere to fall back.](img/electric-field_sketch_sawtooth.png#only-light)
![Sketch: the saw-tooth potential of a cell with vacuum, and a crystal where the potential has nowhere to fall back.](img/electric-field_sketch_sawtooth-dark.png#only-dark)

The left panel shows the potential energy of an electron in two cells, for the
CO molecule of the example below. It rises along $z$ with the slope `eamp`, so
the force on the electrons points to $-z$ and the field $\mathbf E$ points to
$+z$. It falls back in the yellow region, which starts at `emaxpos = 0.5` and has
the width `eopreg = 0.1`, in units of the cell. The molecule is far from this
region, so near the molecule the potential is the one of a uniform field. We come
back to the right panel in the next section.

??? example "Code of this figure (docs/figures/electric-field_sketch_sawtooth/)"

    ```python title="plot.py"
    --8<-- "electric-field_sketch_sawtooth/plot.py"
    ```

A molecule or a slab with a dipole creates a field in the vacuum through its
periodic images. The dipole correction, `dipfield = .true.`, cancels it by
adding a second saw-tooth whose slope follows the dipole of the cell. The energy
of the field, for the electrons and the ions together, is:

$$
E_f = \frac{\Omega}{4\pi}\,e^2\Big[-E_{\rm amp}\,D + \tfrac12 D^2\Big],
\qquad
\frac{\Omega}{4\pi}\,D = \sum_a Z_a\, s(x_a) - \int n(\mathbf r)\, s(x)\, d\mathbf r .
$$

Here $s$ is the saw-tooth times $2\pi/|\mathbf b_{\rm edir}|$, the spacing of the
lattice planes along the field, so $s$ is a length in bohr and $\Omega D/4\pi$
is the dipole of the cell in $e\,$bohr. The $D^2/2$ term is there only with `dipfield`. The potential and the
forces are derivatives of this energy, so a relaxation in a field works. The
variables are those of `pw.x`. With `Calculator.from_keywords` they go in the
`qe` dictionary, because they have no keyword of their own. Here we take CO in a
10 bohr box with a field of 0.001 Ha a.u. along the bond:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

co = Calculator.from_keywords(
    lattice="cubic", a=10.0 * bohr, coordinates="angstrom",
    atoms=[("O", (0, 0, -1.1 * bohr)), ("C", (0, 0, 1.1 * bohr))],
    pseudos={"O": "O.pz-rrkjus.UPF", "C": "C.pz-rrkjus.UPF"},
    pseudo_dir="tests/data/pseudo",
    ecut=25.0 * RY_TO_EV, ecutrho=300.0 * RY_TO_EV, kmesh=[((0, 0, 0), 1.0)],
    qe={"control": {"tefield": True, "dipfield": True},
        "system": {"edir": 3, "eamp": 0.001, "emaxpos": 0.5, "eopreg": 0.1},
        "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.5}})
scf = co.get_scf()
print(f"dipole        {scf.efield_dipole:+.5f} e bohr")
print(f"field energy  {scf.efield_energy:.4e} Ry")
print(co.get_forces().forces[:, 2])     # along the field, Ry/bohr
```

```
dipole        -0.03376 e bohr
field energy  8.1856e-05 Ry
[ 0.11697491 -0.11697491]
```

The code warns that the run uses no symmetry, because a field breaks the
symmetry, and `pw.x` does the same. `scf.efield_dipole` is the dipole of the
cell, and `scf.efield_energy` is $E_f$, which is part of the total energy. We see
that the two forces are equal and opposite. The field pulls the ions and the
electrons in opposite directions, so it stretches or compresses the bond. The
k-point is an explicit $\mathbf k = 0$ and not `kmesh="gamma"`, because the
half-sphere storage of `K_POINTS gamma` does not work with every calculation in a
field, as the Limits say.

![The dipole of CO against the field, and the change of the density along the bond.](img/electric-field_dipole.png#only-light)
![The dipole of CO against the field, and the change of the density along the bond.](img/electric-field_dipole-dark.png#only-dark)

The left panel shows the dipole at five fields. It is linear in the field, and
its slope is the polarizability along the bond, $\alpha_{zz} = 13.5$ bohr$^3$.
The measured static polarizability of CO along the bond is about 15.6 bohr$^3$.
The number here is a rough estimate, because the box is small and the cutoff is
low. The right panel shows the change of the electron density, averaged over
the $xy$ plane, when the field goes from 0 to 0.004 Ha a.u. The electrons move
towards $-z$, to the oxygen side, against the field, and the change is zero far
from the molecule.

??? example "Code of this figure (docs/figures/electric-field_dipole/)"

    ```python title="compute.py"
    --8<-- "electric-field_dipole/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "electric-field_dipole/plot.py"
    ```

## A finite field in a crystal

Let us now put a field in a crystal. In a crystal there is no vacuum, so the
saw-tooth has nowhere to fall back, as in the right panel of the sketch above.
We also cannot add the potential energy of an electron, $+e\mathbf E\cdot\mathbf r$
with $e > 0$, to the Hamiltonian, because $\mathbf r$ is not periodic. So we minimize the electric enthalpy instead
(Souza, Iniguez and Vanderbilt, arXiv:cond-mat/0205633):

$$
F[\psi] = E_{\rm KS}[\psi] - \Omega\,\mathbf E\cdot\mathbf P[\psi] .
$$

$\mathbf P$ is the Berry-phase polarization of the occupied bands, which we
compute below. Its derivative with respect to the wavefunctions couples each
k-point to its two neighbours on a string of k-points along the field, which is
the string of the sketch. This is `lelfield` of `pw.x`, with the same input:
`efield` in Ry atomic units, `gdir` the direction, `nppstr` the points of a
string, and an explicit list of k-points. We switch the field on from a converged
state without field, which is what `pw.x` does too. Here we take eight silicon
atoms in the cubic cell, on 9 strings of 7 k-points along $z$:

```python
def silicon8(efield, nberrycyc):
    """Eight silicon atoms in the cubic cell, on 9 strings of 7 k-points along z."""
    fcc = np.array([(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)])
    atoms = [("Si", tuple(t + s)) for s in (-0.123, 0.123) for t in fcc]
    strings = [((i / 3, j / 3, k / 7), 1.0)
               for i in range(3) for j in range(3) for k in range(7)]
    return Calculator.from_keywords(
        lattice="cubic", a=10.18 * bohr, atoms=atoms,
        pseudos={"Si": "Si.pbe-rrkj.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=20.0 * RY_TO_EV, kmesh=strings,
        qe={"control": {"lelfield": True, "gdir": 3, "nppstr": 7,
                        "nberrycyc": nberrycyc},
            "system": {"nosym": True},
            "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.5,
                          "startingwfc": "random", "efield": efield}})

ground = silicon8(0.0, nberrycyc=1).get_scf()

dipole = {}
for e in (-0.001, 0.001):
    run = silicon8(e, nberrycyc=3)
    scf = run.get_scf(starting_from=ground)
    dipole[e] = scf.berry_dipoles[0]       # electronic part, Ry a.u.
    print(f"E = {e:+.3f}   p_el = {dipole[e]:.6f}")

volume = float(run.system.cell.volume)
chi = (dipole[0.001] - dipole[-0.001]) / 0.002 / volume
print(f"eps_inf = {1 + 4 * np.pi * chi:.2f}")
```

```
E = -0.001   p_el = -0.929960
E = +0.001   p_el = 0.929960
eps_inf = 12.08
```

`scf.berry_dipoles` holds the electronic dipole, the ionic dipole and the number
of $2\pi$ jumps of the phase, in Ry atomic units. The slope of the electronic
dipole is the susceptibility, and $\varepsilon_\infty = 1 + 4\pi\chi$. In Ry
atomic units the dipole and the field each carry a factor $\sqrt2$, and the two
cancel. The measured $\varepsilon_\infty$ of silicon is 11.7, and PBE, like LDA,
gives a larger value because its gap is too small. This mesh of $3\times3\times7$ points
is also not converged. The page about phonons computes $\varepsilon_\infty$ from
linear response, with no field at all.

The field must stay below the breakdown field of the k-mesh. Above it, electrons
can tunnel from the valence to the conduction band between neighbouring
k-points, and the enthalpy has no minimum. The reason is that a crystal in a
uniform field has no ground state at all. The field tilts both band edges, so an
electron at the top of the valence band always finds a state of the conduction
band with the same energy, at the distance $L_t = E_{\rm gap}/(eE)$ along the
force on the electron, against the field. A string of $N$ k-points describes a
crystal that is periodic over the length $Na$ along the field, and it cannot
hold this tunnelling while $Na < L_t$.

![Sketch: the band edges of an insulator in a uniform field, the tunnelling length, and the length that a string of k-points describes.](img/electric-field_sketch_breakdown.png#only-light)
![Sketch: the band edges of an insulator in a uniform field, the tunnelling length, and the length that a string of k-points describes.](img/electric-field_sketch_breakdown-dark.png#only-dark)

In the sketch the field is $eEa = E_{\rm gap}/4$, so $L_t = 4a$. A string of 3
k-points is shorter than this, and its enthalpy has a minimum. A string of 6 is
longer, and it has none. So the condition is roughly $eENa < E_{\rm gap}$,
meaning that a denser string along the field allows a smaller field. This is
what is called Zener breakdown, here on the mesh. The condition is an estimate
of the order of magnitude and not a sharp line. For the silicon run above, with
0.001 Ry a.u. and 7 points along $z$, $eENa$ is about 1.4 eV, which is already
of the order of the gap, and the run still converges. So in practice you
increase the field or the length of the string step by step, and you check that
the dipole stays linear in the field.

??? example "Code of this figure (docs/figures/electric-field_sketch_breakdown/)"

    ```python title="plot.py"
    --8<-- "electric-field_sketch_breakdown/plot.py"
    ```

## The Berry-phase polarization

We now compute the polarization of a crystal. The polarization of a crystal is
not the dipole of its unit cell, because that dipole depends on where you cut
the cell, as we saw on the chain. What is a property of the crystal is a phase,
the Berry phase that the occupied bands collect when $\mathbf k$ crosses the
zone once along $\mathbf b_i$ (King-Smith and Vanderbilt):

$$
\Omega\,\mathbf P = \sum_i \frac{\varphi_i}{2\pi}\,\mathbf a_i,
\qquad
\varphi_i = f\,\operatorname{Im}\ln \prod_j \det M(\mathbf k_j, \mathbf k_{j+1})
  + 2\pi\sum_a Z_a\, s_{ai} .
$$

$M$ is the matrix of overlaps of the occupied states at two neighbouring
k-points. The first term is the electronic phase, with $f = 2$ for a
spin-degenerate band, and 1 for a spinor or for each channel at `nspin = 2`.
The second term is the ionic one, with $s_{ai}$ the crystal coordinate of atom $a$. The phase is defined modulo
$2\pi$, so $\mathbf P$ is defined only modulo a quantum. Moving one electron by
one lattice vector changes the dipole of the cell by exactly this quantum, and
the crystal is the same. What is physical is a difference of $\mathbf P$ between
two structures, on the same branch. This is what a ferroelectric hysteresis loop
measures, and it gives the Born charges and the piezoelectric tensor. Here we
take AlAs and compute it with `alas.get_polarization()` on more and more
strings:

```python
a = 10.575 * bohr              # the cube edge of AlAs
alas = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Al", (0, 0, 0)), ("As", (a / 4, a / 4, a / 4))],
    pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
    pseudo_dir="tests/data/pseudo", ecut=10.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"control": {"lberry": True, "gdir": 3, "nppstr": 6},
        "system": {"nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-12}})
for n in (2, 4, 6, 8):
    pol = alas.get_polarization(transverse=(n, n))
    print(f"{n}x{n} strings: electronic {pol.electronic_phase:+.5f}   "
          f"P = {pol.polarization_si:+.5f} C/m^2")
print(f"ionic {pol.ionic_phase:+.5f}, modulo {pol.quantum:.0f}, "
      f"or {pol.quantum_si:.5f} C/m^2")
```

```
2x2 strings: electronic +0.00876   P = -0.34909 C/m^2
4x4 strings: electronic -0.00184   P = -0.36444 C/m^2
6x6 strings: electronic -0.00331   P = -0.36657 C/m^2
8x8 strings: electronic -0.00355   P = -0.36691 C/m^2
ionic -0.25000, modulo 1, or 1.44708 C/m^2
```

`get_polarization()` reads `lberry`, `gdir` and `nppstr` from the input, as in
`pw.x`, and you can also pass them as keywords. Here `gdir` counts from 0, so
`gdir=2` is the third reciprocal vector. `transverse=(n1, n2)` sets the number
of strings in the two other directions, $4\times4$ if you do not give it. The
phases are in units of $2\pi$, and `pol.quantum_si` is the quantum in C/m$^2$.
The arsenic atom is given in angstrom, a quarter of the cube diagonal away from
the aluminium atom. In crystal coordinates of the fcc vectors of `pw.x` the
point $(\tfrac14, \tfrac14, \tfrac14)$ is another place, and it gives the mirror
image of this crystal, with other phases.

We see that the ionic phase is exactly $-1/4$, modulo 1. The electronic phase is
small, and it needs enough strings. On $2\times2$ strings, the mesh of notebook
34, it has the wrong sign. From $6\times6$ to $8\times8$ it moves by
$2.4\times10^{-4}$, so $P$ is converged to about 0.3 mC/m$^2$. AlAs has no
inversion center, so its phase is not fixed by symmetry. In a crystal with
inversion, the phase is 0 or half a quantum, as for the chain.

## The Born charges

Let us now use a difference of $\mathbf P$, which is what is physical. If we move
one sublattice by $u$, the polarization changes linearly in $u$, and the slope is
the Born effective charge, the dipole that an atom creates per unit of its
displacement:

$$
Z^*_{a,ij} = \frac{\Omega}{e}\,\frac{\partial P_i}{\partial u_{aj}} .
$$

This is the slope of one branch of the sketch of the chain. In a purely ionic
picture $Z^*$ would be the formal charge of the ion, +3 for Al and $-3$ for As.
It differs from it because the electrons follow the moving atom only in part, so
$Z^*$ says how covalent the bond is. It enters the infrared absorption of the
crystal and the LO-TO splitting of its phonons. We take AlAs, move the Al or the
As sublattice along $x$ with `alas.with_positions()`, and compute
`get_polarization()` at each step. From $\Omega\,\mathbf P\cdot\mathbf
b_3 = \varphi_3$, with the phase in radians, so $2\pi$ times the printed
phase, we get $\Omega P_x$, since $\mathbf P$ is along $x$ for a
displacement along $x$ in this cubic crystal.

![The change of the polarization of AlAs when the Al or the As sublattice moves along x.](img/electric-field_born.png#only-light)
![The change of the polarization of AlAs when the Al or the As sublattice moves along x.](img/electric-field_born-dark.png#only-dark)

We see two straight lines, and the slopes are the Born charges, $Z^*_{\rm Al} =
+2.150$ and $Z^*_{\rm As} = -2.150$, on $8\times8$ strings. On $4\times4$
strings they are +2.152 and $-2.152$, so the slope converges much faster than the
polarization itself, whose electronic phase moved by $1.7\times10^{-3}$ between the same two
meshes in the table above. Over the five points the largest deviation from the
straight line is $1.3\times10^{-4}$ e bohr, so up to 0.08 bohr the response is
linear. The two charges add up to zero, to $5\times10^{-5}$. This is the
acoustic sum rule: moving the As sublattice by $u$ gives the same crystal as
moving the Al sublattice by $-u$, up to a rigid translation, which changes no
dipole. So here the sum rule checks that the Berry phase does not change under
a rigid translation of the crystal. The two values are much smaller in size than
the formal charge 3, so the bond of AlAs is far from ionic.

??? example "Code of this figure (docs/figures/electric-field_born/)"

    ```python title="compute.py"
    --8<-- "electric-field_born/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "electric-field_born/plot.py"
    ```

## What these calculations leave out

The fields of this page are static, and the crystal is at zero temperature. So
three things are outside them. The first one is the functional. LDA and PBE give
a gap that is too small, so the electrons are too easy to polarize, and the
dielectric constant and the polarizability of a long molecule come out too
large. The second one is the motion of the atoms. In the silicon run the atoms
do not move, so the slope is $\varepsilon_\infty$, the response of the
electrons alone. In a polar crystal the static dielectric constant has a second
part from the atoms that move in the field, and it needs the Born charges and
the phonons. The third one is everything that makes a real ferroelectric loop:
domains, their walls, defects and the temperature at which the polarization
disappears. A Berry phase gives the polarization of one perfect domain. It also
exists only for an insulator, because a metal has no gap that separates the
bands of the string.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Fixed occupations only.** A finite field (`lelfield`) and the Berry-phase
      polarization need `occupations = 'fixed'`. Smearing gives an error, even
      for an insulator, because a Berry phase belongs to a gapped set of bands.
    - **The saw-tooth must fall back in the vacuum.** `tefield` is for a
      molecule or a slab. For a crystal you use `lelfield`.
    - **No stress in a field.** The stress gives an error with `tefield` and
      with `lelfield`, so a `vc-relax` is not possible. The forces work, and
      with `tefield` a relaxation of the atoms works too.
    - **The field must be along a cell axis.** With `lelfield`, a cell where
      $\mathbf a_g$ is not along the Cartesian axis $g$ gives an error, and the
      field must stay below the breakdown field of the k-mesh.
    - **Only a difference of $\mathbf P$ is physical.** $\mathbf P$ is defined
      modulo `pol.quantum_si`, so you compare two structures on the same branch.
    - **No symmetry.** As in `pw.x`, a run with `tefield` uses no symmetry, and
      the code warns about it.

??? note "All the limits of a field and of the polarization, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **A saw-tooth field (`tefield`)**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The stress, so also a `vc-relax` | Error | `pw.x` also switches the stress off with this field. |
    | Phonons at Gamma, with or without `dipfield` | Works | It needs an insulator with fixed occupations and `nspin = 1`. |
    | Phonons at Gamma with `K_POINTS gamma` | Error | Use an explicit k = 0. |
    | Real-time propagation with the frozen potential | Works | See the page on nonlinear response. |
    | Other linear responses and the ultracell | Error | They have not been checked with the field. |
    | A charged plate (`gate`) | Error | It needs a charged cell, and a nonzero `tot_charge` gives an error. |
    | `dipfield` without `tefield` | Error | In `pw.x` it does nothing. |
    | Symmetry | Not used | As in `pw.x`, the run uses no symmetry, and the code warns about it. |

    **A finite field by the Berry phase (`lelfield`): datasets and spin**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | An ultrasoft or PAW dataset with `nspin = 1` | Works | The overlap between two k-points then carries the augmentation charge at the step $\Delta\mathbf k$, and the force comes from its derivative. |
    | An ultrasoft or PAW dataset with `nspin = 2`, a spinor (with or without spin-orbit coupling), a spin spiral or a streamed wavefunction store | Error | |
    | An ultrasoft or PAW dataset, the force with `method='analytic'` | Error | |
    | `nspin = 2` when the two channels hold the same number of electrons (`tot_magnetization = 0`) | Works | |
    | A collinear magnet | Error | `pw.x` counts the occupied bands of a channel as `nelec/2`, so there is no number to check against. |
    | A spinor run without spin-orbit coupling, with or without a magnetization | Works | |
    | A spin spiral | Works | Each spinor component is moved along the string on its own sphere. |
    | Spin-orbit coupling on a norm-conserving dataset, when the crystal has no magnetization | Works | The coupling then changes only the Hamiltonian, and the overlap between two k-points is the same as without it. |
    | Spin-orbit coupling together with a magnetization | Error | We have no number to check it against. |
    | DFT+U | Error | |

    **A finite field by the Berry phase (`lelfield`): k-points, storage and other quantities**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `occupations = 'fixed'` | Works | It is the only one accepted. |
    | Smearing or `from_input` | Error, even for an insulator | A Berry phase belongs to a gapped set of bands. |
    | An automatic k-mesh | Works in one case | `pw.x` then reads the field from `efield_cart` and ignores `efield` and `gdir`. It works when `efield_cart` points along one Cartesian axis and the other two lattice vectors have no component along it. |
    | `efield_cart` in more than one direction | Error | |
    | An automatic mesh with `efield_cart` zero | Error | In `pw.x` this is a run with no field. |
    | A cell where $\mathbf a_g$ is not along the Cartesian axis $g$ | Error | |
    | With spin-orbit coupling, an automatic k-mesh with `efield_cart` or a streamed wavefunction store | Error | We checked only explicit strings with `efield` and `gdir`, with all the wavefunctions in memory, which is the default on a CPU. On a GPU, give `wfc_store = 'device'`. |
    | A streamed wavefunction store (`wfc_store = 'stream'`) for a norm-conserving dataset without spin-orbit coupling | Works | |
    | k-point pools | Error | |
    | For a spin spiral, the force from a streamed store | Error | We did not check the force in chunks of k-points with the field on a spiral. |
    | The stress | Error | The field terms of the stress are not in `pw.x` either. |
    | `tefield` at the same time, gamma-only storage, every linear response, real-time propagation and the ultracell | Error | |
    | The KPM traces, `get_kpm_dos`, `get_kpm_pdos` and `get_kpm_ldos` | Works | They carry the field's term, built from the SCF's own states, on the k-points of the SCF. The KPM conductivity and the unfolding give an error. |

    **The Berry-phase polarization**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A metal | Error | A smeared occupation does not say which bands the string carries. |
    | `nspin = 2` | Works | Each spin channel has its own strings, and the two phases add, as in `pw.x`. The quantum is then 1. This needs `occupations = 'fixed'` with `tot_magnetization`. |
    | `nspin = 2` with `from_input` | Error | |
    | A spin spiral | Error | Its two spinor components live on spheres centred at $\mathbf k \pm \mathbf q/2$. |
    | A spinor run (`noncolin`) | Works | The quantum is 1, because a spinor band holds one electron. This is half the scalar quantum only when every valence is even. With an odd valence, as in AlAs, both quanta are 1. |
    | Ultrasoft and PAW datasets | Works | |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | Phonons at Gamma in a saw-tooth field, with or without `dipfield` | A finite difference of the forces in the field | About 2e-4 Ry/bohr^2. |
    | `lelfield` with an ultrasoft or PAW dataset, field along $y$ | `pw.x` | They agree. Along $z$, `pw.x` 7.5 evaluates this augmentation at $\lvert\mathbf q\rvert = 0$, so its polarization there is about 2 per cent too small in our silicon test. |
    | `lelfield` on a spin spiral | Its commensurate supercell, and the supercell against `pw.x` | They agree. |
    | `lelfield` with spin-orbit coupling, on trigonal selenium with the field along the $c$ axis | `pw.x` | They agree. |

## Things to try

- **Reverse the field on CO.** Change `"eamp": 0.001` to `"eamp": -0.001` in the
  first snippet. CO has no inversion centre, so the molecule already has a
  dipole without a field. Does the dipole change by the same amount in both
  directions, and what would a difference between the two say about the
  response beyond the linear one?
- **Invert AlAs.** In the snippet of the polarization, put the arsenic atom at
  `(-a / 4, -a / 4, -a / 4)`. This is the crystal seen through an inversion
  centre at the aluminium atom. What happens to the ionic phase and to the
  electronic phase, and is the new $P$ equal to $-P$ exactly or only modulo the
  quantum?

The notebooks for this page are
[53, a molecule in an electric field](https://github.com/joselado/defuqumat/blob/master/notebooks/53_electric_field_molecule.ipynb),
[54, silicon in a finite electric field](https://github.com/joselado/defuqumat/blob/master/notebooks/54_finite_electric_field.ipynb)
and
[34, electric polarization](https://github.com/joselado/defuqumat/blob/master/notebooks/34_electric_polarization.ipynb).
