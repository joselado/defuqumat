# DFT+U

Why is an oxide such as FeO an insulator, when a band calculation says that it
is a metal? In this page we first see the energy that a local functional misses
when electrons sit in a localized $d$ or $f$ shell, the Hubbard $U$, with FeO as
the material and with photoemission and inverse photoemission as the
experiments. Then we add a $U$ to the $3d$ shell of iron in FeO, and we see what
it does to the occupations and to the density of states.

| | In short |
|---|---|
| **What we compute** | The Hubbard energy $E_U$, the occupation matrix $n^{I\sigma}$ of a localized shell and its eigenvalues, the orbital order of the shell in the local orbitals of the site, and the bands and the density of states with $U$ |
| **What measures it** | Photoemission and inverse photoemission give the occupied and the empty $d$ states, so the gap between them. Optical absorption gives the gap. Neutron diffraction gives the moment. |
| **Where it appears** | The monoxides of the $3d$ metals (MnO, FeO, CoO, NiO), the parent compounds of the cuprates (La$_2$CuO$_4$), oxides of the $f$ elements (UO$_2$) |
| **The calls** | `Calculator.from_keywords(..., hubbard={"U": {"Fe-3d": 4.3}})`, `calc.get_scf()`, `seed_occupations(...)`, `occupation_eigenvalues(...)`, `OrbitalBasis.from_calculation(...)`, `scf.orbital_order(basis)`, `calc.with_seed_group(ns)`, `calc.with_orbital_constraint(basis, targets)`, `calc.get_hubbard_u(supercell)` |

## What does a local functional miss?

Let us take the simplest case, one localized orbital on an atom that can exchange
electrons with the rest of the crystal. To put a second electron in the same
shell costs the Coulomb repulsion with the first one. This cost is
$U = E(N+1) + E(N-1) - 2E(N)$, with $E(N)$ the energy of the shell with $N$
electrons. For an isolated shell the exact energy between two whole numbers of
electrons is a straight line, because the shell is then $N$ electrons part of the
time and $N + 1$ the rest. The slope of the line is the energy of the added
electron, and it jumps by $U$ at each whole number.

LDA and GGA do not have this jump. Their energy is a smooth curve that passes
below the straight line, and for an orbital with the occupation $n$ between 0
and 1 it is too low by about $\tfrac U2 n(1-n)$. So these functionals prefer
orbitals that are half full, and they spread the electrons of a shell evenly
over its orbitals. The simplest correction adds the missing energy back:

$$
E_U = \frac U2\, n\,(1 - n), \qquad V = \frac{dE_U}{dn} = U\Big(\frac12 - n\Big) ,
$$

meaning that the energy is zero when the orbital is full or empty and positive
in between, and that the potential pushes a full orbital down by $U/2$ and an
empty one up by $U/2$.

![Sketch: the Hubbard energy and its potential for one orbital, the energy of a shell between two whole numbers of electrons, and the two levels with and without U.](img/dft-plus-u_sketch_penalty.png#only-light)
![Sketch: the Hubbard energy and its potential for one orbital, the energy of a shell between two whole numbers of electrons, and the two levels with and without U.](img/dft-plus-u_sketch_penalty-dark.png#only-dark)

The left panel shows $E_U$ and its potential. The potential is $+U/2$ for an
empty orbital, zero at half filling, and $-U/2$ for a full one. The middle panel
shows the energy of a shell between $N$ and $N + 1$ electrons. The exact one is
the straight line, the local functional is the curve below it, and with $E_U$
added the curve is the line again. In the right panel a full and an empty
orbital are close in energy without $U$. With $U$ the full one moves down and
the empty one moves up, so the gap between them grows by $U$. This is what is
called DFT+U, and the gap it opens is the gap of a Mott insulator.

??? example "Code of this figure (docs/figures/dft-plus-u_sketch_penalty/)"

    ```python title="plot.py"
    --8<-- "dft-plus-u_sketch_penalty/plot.py"
    ```

## Where it appears

- **The monoxides of the $3d$ metals.** MnO, FeO, CoO and NiO are
  antiferromagnetic insulators, and the gap of NiO is about 4 eV. A local
  functional makes metals of FeO and CoO, and it gives MnO and NiO gaps that
  are much too small. Photoemission and inverse photoemission see the occupied
  and the empty $d$ states on the two sides of the gap.
- **The parent compounds of the cuprates.** La$_2$CuO$_4$ is an
  antiferromagnetic insulator with an optical gap of about 2 eV. A local
  functional gives a metal with no moment.
- **Oxides of the $f$ elements.** UO$_2$ is an insulator with a gap of about
  2 eV, and a local functional gives a metal, because it puts the narrow $5f$
  band at the Fermi level.

In NiO the top of the valence band has a large part of oxygen $2p$ states, so
the gap is between these states and the empty nickel $d$ states. This is what
is called a charge-transfer insulator. A $U$ on the $d$ shell still opens this
gap, because it pushes the empty $d$ states up.

## The Hubbard correction

We start with a whole shell. DFT+U adds an energy that is zero when each orbital
of the shell is full or empty, and positive in between. In the simplest form
(Dudarev) it is:

$$
E_U = \sum_{I,\sigma} \frac{U^I}{2}\,
   \mathrm{Tr}\Big[ n^{I\sigma} \big( 1 - n^{I\sigma} \big) \Big],
\qquad
n^{I\sigma}_{mm'} = \sum_{n\mathbf k} f_{n\mathbf k\sigma}
   \langle \psi_{n\mathbf k\sigma} | \hat S | \varphi^I_{m'}\rangle
   \langle \varphi^I_{m} | \hat S | \psi_{n\mathbf k\sigma}\rangle .
$$

Here $n^{I\sigma}$ is the occupation matrix of the shell on atom $I$, the
projection of the occupied states on its atomic orbitals $\varphi^I_m$. This is
the parabola of the sketch, once for each orbital of the shell and for each
spin. The potential of $E_U$ pushes the occupied orbitals down and the empty
ones up, by about $U/2$ each. This is the physics of a Mott insulator that the
functional misses, and photoemission and inverse photoemission see the gap
between the two.

![Sketch: the density of states of a half-filled shell without U and with U, and the gap as a function of U.](img/dft-plus-u_sketch_gap.png#only-light)
![Sketch: the density of states of a half-filled shell without U and with U, and the gap as a function of U.](img/dft-plus-u_sketch_gap-dark.png#only-dark)

The sketch shows how this opens a gap in a half-filled shell, as the $3d^5$
shell of MnO. It is a model with one band for each spin channel. In the left
panel there is no $U$. The exchange splitting $D$ is smaller than the band
width, so the majority and the minority band overlap, and the model is a metal.
In the middle panel $U$ is two half band widths. The majority band is full and
moves down by $U/2$, the minority band is empty and moves up by $U/2$, and
there is a gap. The right panel shows the gap as a function of $U$. It is zero
up to $U = 0.8$, and then it grows as $D + U$ minus the band width.

??? example "Code of this figure (docs/figures/dft-plus-u_sketch_gap/)"

    ```python title="plot.py"
    --8<-- "dft-plus-u_sketch_gap/plot.py"
    ```

You give $U$ with the keyword `hubbard`, in eV, for each species and shell. It
writes the `HUBBARD` card of `pw.x`, which is also in eV:

```
HUBBARD {atomic}
U Fe1-3d 4.3
U Fe2-3d 4.3
```

The projectors are `atomic`, `ortho-atomic` or `norm-atomic`, and you choose them
with the keyword `hubbard_projectors`. A value of $U$ is only meaningful together
with the projectors it was chosen for. Here we take antiferromagnetic FeO, with
the moments of the two iron atoms opposite, and we compute its ground state with
`get_scf()`. The two iron atoms are two species, `Fe1` and `Fe2`, so that each
has its own starting moment:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 8.19 * bohr

def feo(hubbard, **system):
    """Antiferromagnetic FeO, with the Hubbard parameters in eV."""
    return Calculator.from_keywords(
        lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)),
               ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear", hubbard=hubbard,
        qe={"system": {"starting_magnetization(1)": 0.0, "starting_magnetization(2)": 0.5,
                       "starting_magnetization(3)": -0.5,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, **system},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})

feo_u = feo({"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}})
scf = feo_u.get_scf()
print(f"total energy {scf.total_energy:.8f} Ry")
print(f"Hubbard term {scf.energy_terms['hubbard']:.8f} Ry")
for atom, (up, down, total) in scf.hubbard_occupations.items():
    print(f"atom {atom + 1}: Tr n = {up:.4f} up, {down:.4f} down")
```

```
total energy -174.47156068 Ry
Hubbard term 0.31370438 Ry
atom 3: Tr n = 4.9911 up, 1.8454 down
atom 4: Tr n = 1.8454 up, 4.9911 down
```

`scf.energy_terms["hubbard"]` is $E_U$, and it is part of the total energy.
`scf.hubbard_occupations` gives, for each atom with a $U$, the traces of
$n^{I\uparrow}$ and $n^{I\downarrow}$ and their sum. `scf.ns` is the occupation
matrix itself, with the axes (spin, atom, $m$, $m'$). We see that atom 3 has 4.99
electrons in its majority shell and 1.85 in its minority shell, and atom 4 is its
mirror image. The forces and the stress include the Hubbard term.

![The DOS of FeO and the eigenvalues of the occupation matrices, with U close to zero and with U = 4.3 eV.](img/dft-plus-u_feo.png#only-light)
![The DOS of FeO and the eigenvalues of the occupation matrices, with U close to zero and with U = 4.3 eV.](img/dft-plus-u_feo-dark.png#only-dark)

In the right panel we see what $U$ does. The eigenvalues of the occupation matrix
are the occupations of the natural orbitals of the shell. With $U = 4.3$ eV they
move towards 0 and 1, and their mean distance from the nearer of 0 and 1 falls from
0.200 to 0.148. The left panel shows the DOS of the cell. $U$ pushes the empty
minority $d$ states up, to about 2 eV, and the occupied $d$ states down. But a
narrow peak stays at the Fermi level, so this run is still a metal. The reason is
the one minority $d$ electron of Fe$^{2+}$. In this cell it is shared by a pair of
degenerate orbitals, with 0.59 in each. As long as the symmetry keeps the two
orbitals equal, $U$ cannot fill one and empty the other. To get the insulator, we
must break this degeneracy, for example with a lower symmetry or a starting
occupation (`starting_ns_eigenvalue`, as in `pw.x`). The run above uses neither.

??? example "Code of this figure (docs/figures/dft-plus-u_feo/)"

    ```python title="compute.py"
    --8<-- "dft-plus-u_feo/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "dft-plus-u_feo/plot.py"
    ```

## An electron shared by two orbitals

Why can $U$ not open the gap of this run? Let us take two degenerate orbitals
with one electron, as the minority electron of Fe$^{2+}$ above.

![Sketch: the Hubbard energy of one electron in two degenerate orbitals, and the levels of the shared state and of the state with the electron in one orbital.](img/dft-plus-u_sketch_shared.png#only-light)
![Sketch: the Hubbard energy of one electron in two degenerate orbitals, and the levels of the shared state and of the state with the electron in one orbital.](img/dft-plus-u_sketch_shared-dark.png#only-dark)

The left panel shows $E_U$ when the first orbital holds $n_1$ of the electron
and the second one the rest. It is $U n_1(1 - n_1)$, so the shared state, with
half an electron in each orbital, is the maximum, $U/4$. The potential
$U(\tfrac12 - n)$ is zero for both orbitals there. So in the shared state the
two levels stay together at the Fermi level, as in the right panel, and the run
is a metal for any $U$. With the electron in one orbital, the full orbital is at
$-U/2$ and the empty one at $+U/2$, and there is a gap $U$. The SCF goes from
the first state to the second one only if something breaks the symmetry between
the two orbitals.

??? example "Code of this figure (docs/figures/dft-plus-u_sketch_shared/)"

    ```python title="plot.py"
    --8<-- "dft-plus-u_sketch_shared/plot.py"
    ```

We can give the starting occupation matrix ourselves. `seed_occupations` puts
chosen occupations on the orbitals of chosen atoms, the majority ones along the
spin axis of the atom and the minority ones against it, in a collinear or a
spinor run. Here we put the minority electron of each iron in the $xz$ orbital
alone, and we get the occupations of the natural orbitals back with
`occupation_eigenvalues`:

```python
from defuqumat.hubbard import occupation_eigenvalues, seed_occupations

seed = seed_occupations(feo_u.calculation, {2: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0]),
                                            3: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0])})
for atom, values in occupation_eigenvalues(seed, feo_u.calculation.hubbard).items():
    print(f"atom {atom + 1}: {np.round(values, 3).tolist()}")
```

```
atom 3: [[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.0]]
atom 4: [[0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
```

The rows are the two spin channels, and each atom keeps its own majority channel.
The orbitals are in the order of the real harmonics of `pw.x`, $z^2, -xz, -yz,
x^2-y^2, xy$: the two orbitals with $|m| = 1$ carry a minus sign.

The group of `feo_u` has operations that move the $xz$ orbital, and the first
iteration averages the matrix over them. So the seed would be lost, and
`get_scf` warns about it. We build a calculator whose group keeps the seed:

```python
feo_seeded = feo_u.with_seed_group(seed)
print(f"{feo_u.calculation.symmetries.nsym} operations, "
      f"{feo_seeded.calculation.symmetries.nsym} of them keep the seed")
```

```
12 operations, 4 of them keep the seed
```

You pass `seed` as `feo_seeded.get_scf(starting_ns=seed)`. After the run,
`scf.hubbard_eigenvalues` gives the same numbers for the converged matrix. Two
values near 0.5 then mean an electron shared by a pair of orbitals, and one value
near 1 an electron in one orbital, which the traces of `hubbard_occupations`
cannot tell apart. In a spinor run each atom gives the $2(2l+1)$ eigenvalues of
its whole matrix, as `pw.x` prints them.

## Which orbital does the electron fill?

The seed above puts the minority electron in one orbital. Which orbital does the
converged run keep, and how do we read it? Each iron in this cell sits on a site
with a threefold axis along the body diagonal $[111]$ of the cube, which is also
the axis of the antiferromagnetic order. The site group is $D_{3d}$, and the $d$
shell splits into one singlet $a_{1g}$ and two doublets $E_g$, the pair that
comes from $t_{2g}$ and the cubic pair $3z^2 - r^2$, $x^2 - y^2$. With one
electron in a doublet the ion has a second degree of freedom beside its spin,
which orbital of the doublet is filled. This is an orbital order, and you can
think of it as a pseudospin $\boldsymbol\tau$ of the doublet. For two real
orbitals $|a\rangle$ and $|b\rangle$ of the doublet it is:

$$
\tau^z = n_{aa} - n_{bb}, \qquad \tau^x = 2\,n_{ab}, \qquad
\theta = \operatorname{atan2}(\tau^x, \tau^z) ,
$$

meaning that a real orbital order is a point on a circle with the angle
$\theta$. A complex orbital gives a third component $\tau^y$. In the doublet $e_g'$ it
carries an orbital moment along the threefold axis, and a collinear run cannot
hold it. The threefold axis turns
$\theta$ by 120 degrees, and a mirror of the site sends $\theta$ to $-\theta$. So
the first term that the site allows in the energy of one ion is
$\cos 3\theta$, and $\theta$ and $\theta + 180$ degrees are not equivalent.

We build the local orbitals of the site with `OrbitalBasis`. The two doublets
have the same symmetry, so the group alone does not say which pair is which. We
name them with a reference matrix, here the projector on the cubic pair:

```python
from defuqumat.hubbard.orbitals import OrbitalBasis

eg = np.diag([1.0, 0, 0, 1.0, 0])      # the projector on 3z2-r2 and x2-y2
basis = OrbitalBasis.from_calculation(feo_u, reference={2: eg, 3: eg})
for m in basis.multiplets[2]:
    print(m.index, m.dimension, (np.round(basis.vectors[2][m.index].T, 3) + 0.0).tolist())

order = scf.orbital_order(basis)[2]["minority"]
print("fillings", np.round(order.fillings, 3).tolist())
print("tau of eg'", (np.round(order.tau[0], 3) + 0.0).tolist())
```

```
0 2 [[0.0, 0.408, 0.408, 0.0, 0.816], [0.0, 0.707, -0.707, 0.0, 0.0]]
1 2 [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]]
2 1 [[0.0, 0.577, 0.577, 0.0, -0.577]]
fillings [1.086, 0.627, 0.133]
tau of eg' [0.0, 0.0, 0.0]
```

The vectors are in the order $z^2, -xz, -yz, x^2-y^2, xy$. Multiplet 0 is the
doublet from $t_{2g}$, $(2xy - xz - yz)/\sqrt6$ and $(yz - xz)/\sqrt2$, which we
call $e_g'$. Multiplet 1 is the cubic pair, and multiplet 2 is
$a_{1g} = -(xy + yz + zx)/\sqrt3$. `scf.orbital_order(basis)` gives, for each atom
and each spin channel along the moment of the atom, the filling of each
multiplet, $(\tau^x, \tau^y, \tau^z)$ of each doublet, and the blocks between the
multiplets. In the shared state of the run above the minority electron is spread
over both doublets and $a_{1g}$, and $\tau$ is zero, so there is no orbital
order.

### Two seeds, and the group of each

We now start the minority electron of both irons in one orbital. We take two
orbitals: $a_{1g}$, and the first orbital of $e_g'$, which is the point
$\theta = 0$ of its circle (`doublet_seed`). Each seed runs on a calculator
whose group keeps it, as above:

```python
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals, doublet_seed


def minority_in(calc, orbital):
    """A seed with the minority electron of each iron in orbital(atom)."""
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(orbital(atom)))
        for atom in (2, 3)})


orbitals = {"a1g": lambda atom: basis.vectors[atom][2][:, 0],
            "eg'": lambda atom: np.real(doublet_seed(basis, atom, 0, 0.0))}
energy = {}
for name, orbital in orbitals.items():
    seeded = feo_u.with_seed_group(minority_in(feo_u, orbital))
    result = seeded.get_scf(starting_ns=minority_in(seeded, orbital))
    energy[name] = result.total_energy
    order = result.orbital_order(basis)[2]["minority"]
    print(f"{name}: {seeded.calculation.symmetries.nsym} operations, "
          f"E = {result.total_energy:.8f} Ry, fillings {np.round(order.fillings, 3).tolist()}, "
          f"a1g-eg' {order.blocks[(0, 2)][0, 0]:+.3f}")
difference = (energy["eg'"] - energy["a1g"]) * 1e3
print(f"E(eg') - E(a1g) = {difference:.3f} mRy")
```

```
a1g: 12 operations, E = -174.53741692 Ry, fillings [0.208, 0.582, 0.984], a1g-eg' +0.000
eg': 4 operations, E = -174.53363671 Ry, fillings [0.913, 0.587, 0.271], a1g-eg' +0.342
E(eg') - E(a1g) = 3.780 mRy
```

The $a_{1g}$ seed keeps all 12 operations, and the run fills $a_{1g}$ with 0.984
of an electron. It is an insulator (a gap of 1.70 eV, not printed here), and it is 65.9 mRy
below the shared metallic state of the first run. The $e_g'$ seed keeps 4
operations. Its run holds the electron in $e_g'$, with $\tau^z = 0.706$ (notebook
65 prints it), but it
also mixes in $a_{1g}$: the element between $a_{1g}$ and the first orbital of
$e_g'$ is 0.342. The orbital it fills is close to the $a_{1g}$-type orbital of
another body diagonal, $[11\bar1]$. The cell is cubic in its geometry, and only
the magnetic order singles out $[111]$, so this difference says how much the
magnetic order prefers the orbital along its own axis. Both are insulators, and
the $a_{1g}$ state is the lower one. It is the lowest of the states we tried,
which are real orbitals in a collinear run in the undistorted cell.

The difference of 3.78 mRy is far from converged in the k-mesh. With the same
seeds it is 0.390 mRy on a $3\times3\times3$ mesh, 0.323 mRy on
$4\times4\times4$ and 0.335 mRy on $6\times6\times6$. So the
$2\times2\times2$ mesh of this page makes it more than ten times too large. A
seed in the cubic pair ($3z^2 - r^2$) gives no converged state of its own: on
$2\times2\times2$ it ends in the $xy$ orbital, 18.75 mRy above $a_{1g}$, and on
$4\times4\times4$ it keeps its orbital but does not converge. Two states with the same $\tau$ can
differ in the sign of the block between $a_{1g}$ and the doublet, so read the
blocks, not only $\tau$.

Two more read-outs say whether a run kept its seed. `scf.ns_distance_from_start`
gives, for each atom, the distance between the occupation matrix the run started
from and the one it ended with, so a warm start that left its solution shows a
large number. And a seed on a symmetric line stays on it under the group that
keeps it, so a seeded run can end at a saddle. To check this, run the same seed
under `nosym` and read its matrix under the group of the seed with
`broken_symmetry(seeded.calculation, scf_nosym.ns)` of `defuqumat.hubbard.orbitals`.
For the $e_g'$ seed of FeO the residual is $1.4\times10^{-5}$, so the state keeps
the group of its seed, and the two runs agree to $1.6\times10^{-10}$ Ry.

### Holding the angle

The seeds give the states that the SCF keeps by itself. To get the energy
$E(\theta)$ between them, we hold the angle. A penalty on the part of $\tau$
perpendicular to a target direction holds $\theta$ and leaves the length
$|\tau|$ free:

$$
F = E + \frac{\lambda}{2}\,\tau_\perp^2, \qquad
\frac{dE}{d\theta} = -\lambda\,\tau_\perp\,\tau_\parallel ,
$$

meaning that the reported total energy $E$ has no penalty in it, and that the
slope of $E$ is taken at the angle the run reached, not at the target. A penalty
does not reach its target, and a larger $\lambda$ misses less. Here we hold both
irons at 30 degrees with $\lambda = 1$ Ry. The run starts from the converged
$e_g'$ state at $\theta = 0$. Its group must keep the target, so we use `nosym`:

```python
feo_free = feo({"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}}, nosym=True)
free = feo_free.get_scf(starting_ns=minority_in(feo_free, orbitals["eg'"]))
held = feo_free.with_orbital_constraint(
    basis, {2: (0, np.radians(30.0)), 3: (0, np.radians(30.0))}, penalty=1.0)
result = held.get_scf()
for r in result.orbital_constraints:
    print(f"atom {r.atom}: theta = {np.degrees(r.theta):.3f} deg, {r.verdict}, "
          f"slope {r.slope_theta * 1e3:+.3f} mRy/rad")
print(f"E - E(free) = {(result.total_energy - free.total_energy) * 1e3:+.3f} mRy, "
      f"penalty {result.ns_penalty_energy:.2e} Ry")
```

```
atom 2: theta = 29.566 deg, held, slope +3.819 mRy/rad
atom 3: theta = 29.566 deg, held, slope +3.820 mRy/rad
E - E(free) = +2.058 mRy, penalty 2.89e-05 Ry
```

`with_orbital_constraint(basis, targets, penalty)` takes, for each atom, the
doublet and the target angle in radians. `result.orbital_constraints` gives, for
each held doublet, the angle reached, the slope and a verdict: `held`, `off
target`, `opposite ray`, `collapsed` (the doublet lost its order and pays no
penalty) or `channel flipped`. Here the run misses the target by 0.43 degrees,
and the energy is 2.058 mRy above the free state. `held.without_orbital_constraints()`
releases the order, and the run then goes back to $\theta = 0$.

On a $4\times4\times4$ mesh, with both irons at one angle, $E(\theta)$ has its
minimum at 0 and its maximum at 60 degrees, and it repeats every 120 degrees. A
fit gives $E = a + b\cos3\theta + c\cos6\theta$ with $b = -1.021$ mRy and
$c = +0.087$ mRy. The fit to the energies alone predicts the slopes of the runs
to 0.12 mRy/rad, against slopes of up to 3.1 mRy/rad. These energies and slopes
are for the two irons together, where the snippet above prints the slope of each
iron. This curve is not the
energy of one ion. The orbital orders of the two irons also couple: two irons on
two different body diagonals, $(\theta_1, \theta_2) = (0, 120)$ degrees, cost
0.369 mRy more than both on one diagonal. To separate the single-ion term from
the coupling you fit a model of many states, as on the page
[from DFT to a spin model](spin-model.md).

### A complex order and spin-orbit coupling

A real orbital order has no orbital moment. A complex one, $\tau^y$ of $e_g'$, keeps
one along the threefold axis, so with spin-orbit coupling it gains the energy
$\lambda\,\mathbf L\cdot\mathbf S$. Does this gain beat the cost of the complex
orbital? We ran FeO in a spinor run with `spin_orbit=True`, the fully relativistic
datasets `Fe.rel-pbe-spn-rrkjus_psl.0.2.1.UPF` and `O.rel-pbe-n-rrkjus_psl.1.0.0.UPF`,
the same $U$ and the moments along $\pm[111]$. The seed is
`doublet_seed(basis, atom, 0, np.pi / 2, s * np.pi / 2)`, which has
$\tau = (0, s, 0)$. Here $\tau^y = +1$ has $\langle\mathbf L\rangle$ along $-[111]$
(`basis.g_l` is $-1$), so we choose $s$ on each iron to put $\mathbf L$ along its
own moment. The basis is built on the run with the moments along $[111]$, since a
moment normal to $[111]$ breaks the threefold axis and the two $E_g$ copies are then not doublets.

The complex order is a stationary solution. It keeps $\tau^y = \mp0.877$ and an
orbital moment of 0.50 along each moment. The same order with $\mathbf L$ against
the moment is 4.47 mRy higher, which gives $\lambda$ = 51 to 54 meV from the change of
$\langle\mathbf L\cdot\mathbf S\rangle$. With the moment in the plane normal to
$[111]$, the energy is at the mean of the two within 0.1 mRy, and $\mathbf L$ stays on
the axis. But the real $a_{1g}$ state is lower, by about 8 mRy for the two irons. This
number is for a $4\times4\times4$ mesh, estimated from runs on $4\times4\times4$ at
45/360 Ry and on $2\times2\times2$ at 60/480 and 45/540 Ry. This is about four times the spin-orbit gain of
the complex order, which we measured at 30/240 Ry. So in FeO with this $U$ the orbital
moment is quenched. These
datasets carry the iron $3s3p$ shell, and the difference needs a high cutoff: on
$2\times2\times2$ it is 31.0 mRy at 30/240 Ry, 14.1 mRy at 45/360 Ry and 12.3 mRy at
60/480 Ry.

## The full interaction, and the double counting

Let us now go beyond a single $U$. $U$ alone is the cost of two electrons in the
same shell, and it does not say which two. Hund's rule says that two electrons in
different orbitals with parallel spins cost less. To describe this, you add a `J`
to `hubbard`, which asks for the full interaction of the shell, built from the
Slater integrals $F^0 = U$, $F^2$ and $F^4$. On the card of `pw.x` it is one more
line:

```
HUBBARD {atomic}
U Fe1-3d 4.3
J Fe1-3d 1.0
```

The functional already counts part of the interaction, and the double counting
removes it. You choose how with `hubbard_double_counting`. The fully localized
limit (`'fll'`, the default) assumes that each orbital is full or empty, which fits
a magnetic insulator. Around mean field (`'amf'`) assumes that the shell is filled
evenly, so an even shell gets no correction:

```python
UJ = {"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}, "J": {"Fe1-3d": 1.0, "Fe2-3d": 1.0}}
for name, system in (("fll", {}), ("amf", {"hubbard_double_counting": "amf"})):
    scf = feo(UJ, **system).get_scf()
    print(f"{name}: E_U = {scf.energy_terms['hubbard']:+.4f} Ry")
```

```
fll: E_U = +0.2321 Ry
amf: E_U = -0.0052 Ry
```

The two runs have the same $U$ and $J$, and only the double counting differs. We
see that $E_U$ changes from 0.23 Ry to almost nothing. Which one to use is a
statement about the material.

With `hubbard_slater = 'yukawa'` the code computes $F^2$, $F^4$ and $J$ from the
radial function of the shell itself, with a screened Coulomb interaction. The
screening length is chosen so that $F^0$ is the $U$ on the card. This needs a PAW
dataset, because only PAW has the all-electron partial wave.

## Fixing a tensor moment

The occupation matrix of a shell can also be written as a sum of multipoles, the
tensor moments $w^{kpr}_t$, with $k$ the rank in the orbital index, $p$ the rank in
spin and $r$ their coupling. The charge is $w^{000}$, the spin moment is $w^{011}$,
and $\mathbf{L}\cdot\mathbf{S}$ is $w^{110}_0$. With the keyword `tensor_moments`,
which writes a `TENSOR_MOMENTS` card, you fix one of them, and the SCF converges
to a state that carries it, which selects an orbital or multipolar order that the
SCF would not find on its own. With keywords it is
`tensor_moments=[("N-2p", 1, 1, 0, 0, -0.40)]` and
`qe={"system": {"tensor_moment_penalty": 20.0}}`, and in a file:

```
&system
   tensor_moment_penalty = 20.0
/
TENSOR_MOMENTS
 N-2p 1 1 0 0 -0.40      # hold L.S at -0.40
```

The constraint is a quadratic penalty with strength `tensor_moment_penalty`, so the
moment approaches its target as the penalty grows and does not reach it. The energy
of the penalty is not part of the reported total energy.

A collinear run (`nspin = 2`) can hold fewer moments. These are the moments with
$p = 0$ and even $k$, and the spin moment $w^{011}_0$ along $z$. The other moments
are zero in a collinear run or need a spin flip, so they give an error. Note the
sign of $w^{011}_0$: it is minus the spin moment, so a shell with more up electrons
has a negative $w^{011}_0$. `scf.tensor_moments` gives all the tensor moments of
every atom with a $U$ after a run, collinear or spinor, so you can read the value
of a moment before you fix it. A card line sets the same target on every atom of its
species. The symmetry group must keep that target, so a quadrupole moment usually
needs `nosym = .true.`.

## DFT+U with the Tran-Blaha potential

Let us now combine $U$ with the Tran-Blaha potential (`tb09`). The two fix
different things. The Tran-Blaha potential corrects the band gap of an
$sp$ semiconductor, and $U$ pushes a localized shell away from the Fermi level.
In a correlated oxide one often wants both. The Hubbard potential is a separate
operator in the Hamiltonian, and it does not depend on the kinetic energy
density, so the two terms simply add up. Here we take AlAs with $U = 3$ eV on the
arsenic $4p$ shell, which is the top of the valence band, and we compare the gap
of the four combinations:

```python
import numpy as np
from defuqumat import Calculator

def alas(functional, hubbard):
    return Calculator.from_keywords(
        lattice="fcc", a=5.596, atoms=[("Al", (0, 0, 0)), ("As", (0.25, 0.25, 0.25))],
        pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
        ecut=136.0, kmesh=(4, 4, 4), nbands=8, functional=functional,
        hubbard=hubbard, pseudo_dir="tests/data/pseudo")

for functional in ("pz", "tb09"):
    for hubbard in (None, {"U": {"As-4p": 3.0}}):
        scf = alas(functional, hubbard).get_scf()
        e = np.asarray(scf.eigenvalues) * 13.605693          # eV
        gap = e[:, 4].min() - e[:, 3].max()
        label = functional + (" + U" if hubbard else "")
        print(f"{label:10s} gap {gap:.3f} eV")
```

```
pz         gap 1.388 eV
pz + U     gap 2.068 eV
tb09       gap 2.028 eV
tb09 + U   gap 2.750 eV
```

The gap is taken on the $4\times4\times4$ mesh, so it is an upper bound of the
true one. Each term opens the gap by about 0.7 eV, and together they open it by
1.36 eV, a little more than the sum. There is no reference in `pw.x` for this
run, because its `tb09` is a different potential (see the Limits note of the
page on [your own crystal](own-crystal.md)). So we checked it on its own, and
the numbers are in the folded note at the end of this page. As with `tb09`
alone, the total energy is not the energy of any functional, so forces and
stress give an error. A spinor run (`noncolin`) and `lmbj` with a $U$ also give
an error, because we have not checked them.

## Which value of U? A measurement by linear response

So far $U$ was a number that we chose. Which number should we take? A value of
$U$ belongs to the projectors it is used with, so a value from another code, or
from another choice of projectors, belongs to another functional. We can
measure $U$ for the projectors of our own run with the linear-response method of
Cococcioni and de Gironcoli. The idea is to ask how hard it is to change the
number of electrons in one shell.

We add to the energy a shift of the potential on the shell of one atom $I$,
$\alpha\,\mathrm{Tr}\,n^I$. This is the `ALPHA` of the `HUBBARD` card of
`pw.x`, in eV. The occupation $N_J = \mathrm{Tr}\,n^J$ of every shell changes,
and we read the change twice. At the first iteration, starting from the
potential of the ground state, the other electrons have not moved yet. At
self-consistency they have moved, and they screen the shift. The two slopes are
the bare and the screened response:

$$
\chi^0_{IJ} = \frac{\partial N_J}{\partial \alpha_I}\bigg|_{\text{first iteration}},
\qquad
\chi_{IJ} = \frac{\partial N_J}{\partial \alpha_I}\bigg|_{\text{self-consistent}},
\qquad
U_I = \left(\chi_0^{-1} - \chi^{-1}\right)_{II} .
$$

The bare response holds only the band energy, the curvature that a
non-interacting system already has. The screened one holds also the
interaction, so the difference of the two inverses is the interaction alone,
meaning that $U$ is the part of the curvature of the energy in $N_I$ that the
band structure does not give. The ground state is computed without $U$, and the
perturbation is repeated in every copy of the supercell. A larger supercell
isolates one atom better. With the neutral background of the method, one more
row and column make every row and column of both matrices sum to zero, so that
a constant shift of the potential moves no charge.

`calc.get_hubbard_u(supercell, alphas)` makes these runs: one ground state of the
supercell, and one run for each shift on each atom with a $U$ in the primitive
cell. Each perturbed atom gets a species of its own, so that no symmetry
operation averages it with its copies. The `HUBBARD` card of the calculator
names the shells and the projectors. Its values of $U$ are not used, and every
shell gets $U = 10^{-8}$ eV, which only marks it as measured. Here we take the
FeO of this page, in its own cell with two iron atoms:

```python
calc = feo({"U": {"Fe1-3d": 1e-8, "Fe2-3d": 1e-8}})
response = calc.get_hubbard_u(supercell=(1, 1, 1), alphas=(-0.1, -0.05, 0.05, 0.1))
print(response.summary())
print("U without the background:", {atom + 1: round(u, 4) for atom, u in response.u("no").items()})
```

```
supercell (1, 1, 1), 2 Hubbard sites, background 'neutral'
atom 3: chi0_II = -1.15274 1/eV (cubic; D(0.05) = -1.14626, D(0.1) = -1.12684), chi_II = -0.17002 1/eV (residual 7.3e-06 electrons)
atom 4: chi0_II = -1.15274 1/eV (cubic; D(0.05) = -1.14627, D(0.1) = -1.12685), chi_II = -0.17002 1/eV (residual 6.3e-06 electrons)
bare offset at alpha = 0: 6.9e-05 electrons
U(atom 3) = 2.2364 eV
U(atom 4) = 2.2365 eV
U without the background: {3: 3.3399, 4: 3.3399}
```

The shift on iron 3 changes its own shell by $-1.15$ electrons per eV at the
first iteration, and by $-0.17$ at self-consistency. So the other electrons undo
85 per cent of the shift. The two iron atoms give the same numbers, since they
are mirror images.

The first iteration is not quite linear in the shift. This is a metal, and the
bare shift moves states at the Fermi level by a sizeable part of the smearing.
The secants $D(a) = [N(a) - N(-a)]/2a$ show it: $-1.146$ per eV at 0.05 eV and
$-1.127$ at 0.1 eV. A straight line through the four points would keep this
third order in its slope, $-1.131$ per eV. So the code fits a cubic in $\alpha$
to the bare points and takes its slope at zero shift, which here is
$[4D(0.05) - D(0.1)]/3 = -1.153$ per eV. Shifts of 0.01 and 0.02 eV, where the
bend is negligible, give $-1.152$ with a straight line. The screened response
is straight to $10^{-5}$ electrons, and its residual is the one printed. The
offset is the distance of the bare fit from the ground state at $\alpha = 0$.
It is the residual of the ground state, which the first iteration multiplies by
$\chi^0$, and it does not enter the slopes. The response object keeps the
occupations (`response.bare`, `response.screened`), the secants
(`response.bare_secants`), the slopes, the matrices `response.chi0` and
`response.chi`, and `response.U`.

We ran `pw.x` on the same inputs, with `ALPHA` on its card and each run
restarted from the ground state, and we put its printed occupations through the
same fit. The slopes agree to $10^{-4}$ per eV and $U$ to
$5\times10^{-4}$ eV with the background, $2\times10^{-3}$ eV without it. The
total energy of a run with `ALPHA` differs between the two codes by exactly
$\alpha N_I$ of the ground state. The reason for this is that `pw.x` holds the
Hubbard potential at the ground state when `ALPHA` is set, and its total then
counts the shift once more. This code reports $E_{\mathrm{DFT}} + \alpha N_I$,
whose slope in $\alpha$ is $N_I$ itself.

How large must the supercell be? In the cell with two irons the shift acts on a
whole sublattice of iron at once. We ran the same measurement in the
$2\times2\times2$ supercell, `get_hubbard_u(supercell=(2, 2, 2))`, with 16 irons
and 32 atoms. Its k-mesh is the $\Gamma$ point, which samples the zone as the
$2\times2\times2$ mesh of the small cell, so the change is the size alone:

| supercell | irons | $\chi^0_{II}$ (1/eV) | $\chi_{II}$ (1/eV) | $U$, neutral (eV) | $U$, no background (eV) | `pw.x`, neutral and no background (eV) |
|---|---|---|---|---|---|---|
| $1\times1\times1$ | 2 | -1.1527 | -0.1700 | 2.236 | 3.340 | 2.2360 to 2.2361, 3.3381 to 3.3385 |
| $2\times2\times2$ | 16 | -1.7309 | -0.2029 | 4.013 | 4.167 | 4.0121 to 4.0130, 4.1671 to 4.1683 |

The background changes $U$ by 1.1 eV in the small cell and by 0.15 eV in the
larger one, as it should, since its effect goes to zero as the supercell grows.
But $U$ itself moves by 1.8 eV between the two sizes, so it is not converged
at 16 irons, and we did not run a larger cell. The larger cell took 67 minutes
on one core with this code and 44 minutes with `pw.x`.

## What DFT+U leaves out

DFT+U is a static correction on one shell, and three things are outside it. The
first one is the value of $U$. It is a parameter of the calculation, it belongs
to one choice of projectors, and quantities such as the gap and the exchange
constants move with it. The linear response above measures it, but only as the
curvature of a local functional in a supercell, and it depends on the size of
that supercell. The second one is that the gap needs an order. $U$
opens a gap only between orbitals that are full and orbitals that are empty, so
the calculation has to break the spin or the orbital symmetry. A Mott insulator
above its Néel temperature, with moments that have no order, is outside this
method. The third one is the dynamics of the shell. The satellites and the
narrow bands that photoemission sees in correlated metals need a self-energy
that depends on the energy, and DFT+U has none. Also a run with $U$ often has
more than one self-consistent solution, so the result depends on the starting
occupations, as FeO shows above.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **A $U$ goes with its projectors.** A value of $U$ chosen for `atomic`
      projectors is not the value for `ortho-atomic` ones.
    - **A $U$ does not break a symmetry by itself.** An electron shared by
      degenerate orbitals stays shared, as in the FeO of this page. You break
      the degeneracy with `starting_ns_eigenvalue`, with `starting_ns` or with a
      lower symmetry.
    - **A seed needs a group that keeps it.** The run averages the occupation
      matrix over its group at the first iteration, and it warns when this moves
      the seed. Use `calc.with_seed_group(seed)` or `nosym`.
    - **A held orbital order is collinear and has no forces.** It needs
      `nspin = 2`, a group that keeps the targets, and the mixing loop. Forces,
      stress, the Newton solver and the real-time propagation give an error.
    - **Only one manifold with a $U$ for each species.** The intersite $V$, a
      second manifold on the same species and the orbital-resolved form give an
      error.
    - **`'amf'` needs a `J`.** `hubbard_double_counting = 'amf'` without a `J`
      or `hubbard_slater = 'yukawa'` gives an error.
    - **No $U$ in the linear response.** A Hubbard $U$ gives an error in the
      linear response. In the force theorem for the anisotropy it runs only when
      you pass the occupation matrix, `ns=`, on a norm-conserving dataset. See
      [Magnetic anisotropy](anisotropy.md).
    - **The measured $U$ is that of the ground state without $U$.**
      `get_hubbard_u` replaces the values of $U$ on the card by $10^{-8}$ eV.
      `ALPHA` together with a larger $U$ or a `J0` gives an error,
      because `pw.x` then holds the Hubbard potential fixed and the two codes
      would compute different responses.
    - **With `tb09` there are no forces.** DFT+U with the Tran-Blaha potential
      gives an error for forces and stress, and for a spinor run.

??? note "All the limits of DFT+U, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The `HUBBARD` card**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The intersite $V$ | Error | |
    | Background channels: a second manifold on the same species, or `hubbard_occ` for a second channel | Error | |
    | Orbital indices on a `HUBBARD` line, the orbital-resolved form | Error | |
    | The `wf` and `pseudo` projectors | Error | |
    | `hubbard_double_counting = 'amf'` without a `J` on the card and without `hubbard_slater = 'yukawa'` | Error | `'amf'` needs the full form of DFT+U, which a `J` on the card or `hubbard_slater = 'yukawa'` selects. The simple form of DFT+U is the fully localized limit itself. |
    | `ALPHA`, `J0` or `BETA` together with a `J` | Error | As in `pw.x`. |
    | `ALPHA` together with a `U` above $10^{-6}$ eV or a `J0` | Error | `pw.x` then holds the whole Hubbard potential at the occupation matrix of the ground state (`hub_pot_fix`), and this code takes the potential at the current one. With a $U$ of $10^{-6}$ eV or less, the marker of the linear-response method, the two differ by less than $10^{-6}$ eV times the change of the occupation. |
    | `ALPHA` in a run that starts from the atoms | Runs | `pw.x` gives an error and needs a restart from a converged potential. Here the run is the self-consistent state of the functional with the term $\alpha\,\mathrm{Tr}\,n^I$. |
    | Slater or Racah integrals given directly (Elk's `inpdftu = 2` and `3`) | No input for them | They are the same three numbers as $U$, $J$ and $B$. |
    | An interpolation between the fully localized limit and around mean field | Not in the code | |

    **Symmetry and the occupation matrix**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A collinear DFT+U run | The code drops the operations that reverse every moment | As in any collinear run, so you do not need `nosym`. |
    | The same with `use_spinflip = .true.` | The code keeps them and swaps the two spin channels of the occupation matrix | As `pw.x` does (see the Limits note of the [magnetism](magnetism.md) page). |
    | A spinor run (`noncolin = .true.`) | It keeps these operations anyway | |
    | A spinor run without magnetization, in a crystal with inversion | The same occupation matrix as `pw.x` | Its k-points are reduced with time reversal, so $k$ and $-k$ count as one point. We average the occupation matrix with its time-reversed image, and `pw.x` does not. In a crystal with inversion this changes nothing. |
    | A spinor run without magnetization, in a crystal without inversion (wurtzite, zincblende) | Differs from `pw.x` | `pw.x` keeps a part of the matrix that is odd under time reversal, and its value depends on which point of each $k$, $-k$ pair the reduction kept. We remove it. This holds for an automatic grid reduced by symmetry, and also for a `K_POINTS tpiba` or `crystal` list, because `pw.x` also reads such a list as reduced with time reversal. |
    | The same on a whole grid written out, with equal weights on every point of an $n_1 \times n_2 \times n_3$ mesh | The average over the space group alone | This is the only list that keeps it, since there $k$ and $-k$ are both in the list. |
    | A magnetic run, `noinv = .true.` or a fixed tensor moment | The average over the space group only | |

    **Tensor moments and starting occupations**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A fixed tensor moment in a collinear run, other than $p = 0$ with even $k$ or $w^{011}_0$ | Error | The other moments are zero in a collinear run or need a spin flip, so they need a spinor run. |
    | The forces, the stress and the gradient in the spiral wavevector with a fixed tensor moment | Error | The energy of the penalty is not in the total energy, so the converged state is not a stationary point of the energy we differentiate, and the force would miss the derivative of the penalty. |
    | `tstress = .true.` in the input with a fixed tensor moment | Warning, and `scf.stress` is `None` | |
    | The forces with a constrained moment (`constrained_magnetization`) | Error | For the same reason. |
    | `starting_ns_eigenvalue` with `scf_solver='newton-krylov'` | Error | `pw.x` applies it once, to the occupation matrix of the first iteration of the mixing loop, and the Newton solver has no such iteration. You can run the request with the mixing loop and give that result to the Newton solver with `starting_from`, or give the occupation matrix you want with `starting_ns`. |

    **Orbital order, seeds and held orbitals**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A seed that the group of the run moves by more than $10^{-3}$ | Warning before the first iteration | The first iteration averages that part away. Build the calculator with `calc.with_seed_group(seed)`, or use `nosym`. |
    | `with_seed_group` on a calculator with `nosym` | Error | A `nosym` run has no group to reduce. |
    | `with_seed_group` with a seed that the Kramers average of a nonmagnetic spinor run removes | Error | The message names the three ways out: a magnetization, `noinv` or `nosym`. |
    | A complex orbital (a seed with $\tau^y$) in a collinear run | Error | The collinear occupation matrix is real. A complex orbital needs a spinor run. |
    | An `OrbitalBasis` whose two copies of one representation are closer than `gap` ($10^{-3}$) in the reference, or a repeated representation with no reference | Error | Give a reference that splits them, such as the projector on the cubic pair of this page. |
    | A pseudospin, a `doublet_seed` or a held order of a multiplet that is not a doublet | Error | |
    | A reference that the average over the group changes by more than $10^{-3}$ | Warning | The basis is then that of the averaged reference. Use one reference for every state of a cell, so that the index of a copy names the same orbitals in each. |
    | A held orbital order at `nspin = 1` or in a spinor run | Error | The penalty is built for a collinear `nspin = 2` run. A spinor run holds a moment with the `TENSOR_MOMENTS` card. |
    | Targets that the group of the run does not keep | Error | An operation that turns a target would average the held state away. Use `with_seed_group` with a seed at the target, or `nosym`. |
    | Two targets on one doublet of one atom and one channel | Error | Give one target per doublet. A second call of `with_orbital_constraint` replaces the target. |
    | A held orbital order with forces, stress, the Newton solver, `mixing_mode = 'robust'`, the ultracell, the transverse susceptibility or the real-time propagation | Error | The penalty is not in the total energy, as for a fixed tensor moment. The Newton solver with a penalty on the occupation matrix has not been checked. |
    | The slope of a held order at a penalty above 1 Ry | Works, with a residual of 0.23 per cent between 1 and 4 Ry that we cannot explain | Use 0.25 to 1 Ry where the slope matters. |

    **`hubbard_slater = 'yukawa'`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A norm-conserving or ultrasoft dataset | Error | It needs a PAW dataset. A norm-conserving or ultrasoft orbital would give a far too small $F^0$. |
    | A partial wave with a norm below 0.7 inside the cutoff | Error | The cutoff is by default the augmentation radius of the dataset, and you can set a larger one with `hubbard_radial_cutoff`. The run keeps, with each manifold, the cutoff it used and the norm inside it, and this norm tells you whether the shell is bound inside the cutoff. |
    | `J0`, `ALPHA` or `BETA` with `'yukawa'` | Error | |

    **The linear-response $U$ (`get_hubbard_u`)**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A `HUBBARD` card with lines other than `U` (`J0`, `BETA`, `ALPHA`, `J`, `V`, orbital indices) | Error | The response is measured on the ground state without $U$, so the card only names the shells. |
    | A supercell that is not a repetition along the three cell vectors | Error | Only diagonal supercells $(n_1, n_2, n_3)$. |
    | A k-mesh given as a list, or, in a supercell larger than the cell, a shifted mesh or one not divisible by the supercell | Error | The mesh of the supercell is the mesh of the cell divided by $(n_1, n_2, n_3)$, so that both sample the zone alike. The cell itself, `supercell=(1, 1, 1)`, keeps any automatic mesh. |
    | `mixing_fixed_ns` or `scf_solver='newton-krylov'` in the input or the call | The ground state uses them, the shifted runs do not, with a warning | The bare response is the first iteration of each shifted run. `mixing_fixed_ns` would reset its occupation matrix to the ground state, and the Newton-Krylov solver converges before it. A guard gives an error if the first iteration still equals the ground state or the converged run. |
    | Shifts that are not symmetric about zero, or a ground state whose images of one atom differ in occupation | Warning | The even part of the bare response enters the slope, or the fill by translation does not hold. |
    | Fewer than four shifts | The bare slope is a straight line | The cubic needs four points. |
    | A spinor run, `use_spinflip`, a card other than the cell, positions, species, k-points, `HUBBARD` and `STARTING_MOMENTS`, or a `&system` variable it does not know how to repeat | Error | The supercell is written from the input, and the code does not guess how to repeat what it does not know. |
    | A calculator built from a `System` or derived by a `with_*` method | Error | The supercell needs the input. Use `from_keywords`, `from_file` or `from_text`. |
    | Fewer perturbed runs by symmetry, the extrapolation to larger supercells of the original paper, the linear response of `hp.x` on a mesh of $\mathbf q$ | Not in the code | Each atom with a $U$ in the cell is perturbed once. |
    | The neutral background with one atom with a $U$ in the supercell | Warning, and a quarter of the value without it | The shift then acts on every copy of the only site, so the background is the only other place for the charge. Use a supercell with more than one such atom, or `background='no'`. |
    | A perturbed atom that a symmetry operation of the run maps onto another atom | Error | The average over the group would mix its response with that of its copies. The code gives each perturbed atom its own species, so this guard fires only on a calculation built by hand. |

    **Other quantities**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A Hubbard $U$ in the force theorem for the anisotropy | Works only with `ns=calc.get_scf().ns`, on a norm-conserving dataset with `nosym` | The frozen Hubbard potential misses the response of the occupation matrix, so the result can differ from `get_relaxed_anisotropy()` by as much as the anisotropy. See [Magnetic anisotropy](anisotropy.md). |
    | A Hubbard $U$ in the linear response | Error | |
    | Magnons with a $U$ | Works | With the simplified functional. |
    | The relaxed anisotropy with a $U$ | Works | |
    | Forces and stress with `tb09` and a $U$ | Error | As with `tb09` alone, the total energy is not the energy of any functional. |
    | A spinor run (`noncolin`) with `tb09` and a $U$, or `lmbj` with a $U$ | Error | We have not checked them. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | `use_spinflip` with $U$ on H $1s$, on a rutile test cell | The run without the flip | The energy is the same to 5e-14 Ry. |
    | The occupation matrix of a spinor run without magnetization, for fcc and hcp Pt | The matrix without the average over time reversal | The same to 5e-15. |
    | The force that a fixed tensor moment would miss, on the BN layer of `tests/data/qe/bn-ldau-noncol.in` with the card above, at `ecutwfc = 25` and a penalty of 20 Ry | | The missing force on N is $4.9\times10^{-3}$ Ry/bohr. |
    | `tb09` with $U = 0$, on AlAs | `tb09` alone | The same run, exactly. |
    | The mixing loop with `tb09` and a $U$ | The Newton-Krylov solver | They land on the same state, as close as they do without $U$. |
    | A band calculation on the converged density, $\tau$ and occupation matrix | The SCF eigenvalues | It gives them back to 1e-8 Ry. Without the occupation matrix it misses them by 0.34 Ry, so this check sees the Hubbard term. |
    | The same checks on a PAW dataset and at `nspin = 2` | | Made, with the same result. |
    | The sign of $\tau^y$, on tetragonal Co with $(\lvert xz\rangle + i\lvert yz\rangle)/\sqrt2$ in a spinor run | $\langle L_z\rangle$ of the site and the tensor moment $w^{101}$ | $\tau = (0, +1, 0)$ and $\langle L_z\rangle = +1$ to $10^{-12}$. |
    | $(\tau^z, \tau^x)$ of the cubic pair of FeO | The quadrupole $(\langle 3z^2 - 1\rangle, -\sqrt3\langle x^2 - y^2\rangle)$ of the orbital by a quadrature on the sphere, normalised | $10^{-10}$ at nine angles. |
    | The turn of $\theta$ under the 12 operations of FeO | The orbital turned in space and projected again by quadrature, with no $D$ matrix | $10^{-12}$. The same with the wrong turn fails. |
    | Two seeds of FeO related by the threefold axis ($2\times2\times2$) | Each other | The energies agree to $4.1\times10^{-10}$ Ry, and $\theta$ differs by 240 degrees to $5\times10^{-6}$ rad. |
    | The $e_g'$ seed on the 4 operations that keep it | The same seed under `nosym` | The energy agrees to $1.6\times10^{-10}$ Ry. |
    | The $e_g'$ seed under all 12 operations | | The run warned and converged to the shared metallic state, 65.9 mRy above $a_{1g}$, with no order left. |
    | The slope $-\lambda\tau_\perp\tau_\parallel$ of a held order ($2\times2\times2$, 0.25 Ry) | The energy difference of two held runs 5 degrees apart | Ratios 0.9969 to 0.9974. Using the target angles in place of the angles reached gives 1.040 to 1.055. |
    | The penalty is not in the total energy | The energy of the free functional at the held state | $10^{-12}$ Ry. A penalty in the total would show at $10^{-4}$. |
    | A held state released | The free run | Back to $\theta = 0$ and to the free energy within $6\times10^{-12}$ Ry. |
    | `ALPHA` of $\pm0.1$ eV on Fe1 of FeO, restarted from the ground state | `pw.x` | The occupations at the first iteration and at the end agree to the five decimals that `pw.x` prints. The total energies differ by $\alpha N_I$ of the ground state, 0.0510000 Ry, as the fixed Hubbard potential of `pw.x` predicts, to $2\times10^{-8}$ Ry. |
    | The slope of the total energy in $\alpha$ ($\pm0.02$ eV on FeO, $\pm0.02$ eV on AlAs) | The occupation $N_I$ of the ground state | $2.4\times10^{-9}$ on FeO and $1.8\times10^{-6}$ on AlAs. |
    | The occupations at the first iteration | One fixed-density solve at the density and occupation matrix of the ground state | $3.4\times10^{-7}$. The same with `diago_thr_init` at $10^{-8}$ in place of $10^{-10}$ moves them by $3.3\times10^{-7}$. |
    | The slopes and $U$ of FeO in the $1\times1\times1$ and $2\times2\times2$ supercells | `pw.x` on the same inputs, through the same fit | The slopes to $1.3\times10^{-4}$ per eV, $U$ to $8\times10^{-4}$ eV with the background and $1.8\times10^{-3}$ eV without it. |
    | The same on AlAs, `nspin = 1` with fixed occupations, the As $4p$ shell | `pw.x` | $\chi^0$ to $1.7\times10^{-4}$ per eV and $U$ to $1.4\times10^{-2}$ eV, within the five decimals that `pw.x` prints on a change of 0.02 electrons, which the cubic fit amplifies. |
    | The marker $U$ at $10^{-6}$ eV in place of $10^{-8}$ eV, on AlAs | | $U$ moves by $3.4\times10^{-7}$ eV. |
    | `ALPHA` of 0.05 eV from the atoms, on AlAs | The restart from the ground state | The energy to $4\times10^{-13}$ Ry. |
    | The $2\times2\times2$ rows summed over each iron sublattice | The $1\times1\times1$ slopes, since a shift on one iron of every image is a shift on the sublattice | Screened to $7\times10^{-5}$ per eV, bare to $2.9\times10^{-4}$ with the cubic fit. A straight bare line misses by $1.6\times10^{-2}$ in both codes, because the bare response is not linear at 0.1 eV. |
    | The inversion with the neutral background | The inverses on the space orthogonal to the uniform vector, and a constant from $10^{-3}$ to 7 added before inverting | $10^{-9}$. |

## Things to try

- **Shift two sublattices at once.** In the snippet of the linear response, the
  shift acts on one iron sublattice. Run `get_hubbard_u` with
  `alphas=(-0.02, -0.01, 0.01, 0.02)` and compare `response.chi0` with the
  sum of its rows. Is the sum of each row small, and what does the neutral
  background then change?

- **Change $U$.** Run `feo({"U": {"Fe1-3d": 2.0, "Fe2-3d": 2.0}})` and the same
  with 6.0, and print the traces again. Does the minority shell lose electrons
  as $U$ grows, and does the moment of each iron, the difference of the two
  traces, grow with it?
- **Seed the orbital order.** Run `feo_seeded.get_scf(starting_ns=seed)` with the
  `seed` of this page, and print `scf.hubbard_eigenvalues`. Does the minority
  electron stay in one orbital, or does the symmetry of the cell share it
  again? Compare the total energy with the $-174.47156068$ Ry of the run above.
- **Hold the order on one iron only.** In the snippet that holds the angle, give
  a target to atom 2 alone, `{2: (0, np.radians(30.0))}`. Is the energy half of
  the 2.058 mRy of both irons, or do the two irons couple?

The notebooks for this page are
[13, DFT+U](https://github.com/joselado/defuqumat/blob/master/notebooks/13_dft_plus_u.ipynb),
[65, the orbital order of FeO](https://github.com/joselado/defuqumat/blob/master/notebooks/65_orbital_order.ipynb)
and
[70, the Hubbard U from linear response](https://github.com/joselado/defuqumat/blob/master/notebooks/70_hubbard_u_linear_response.ipynb).
