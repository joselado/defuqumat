# Magnetic anisotropy

Along which direction of a crystal does the moment of a magnet point, and what
does it cost to turn it away? In this page we compute the magnetocrystalline
anisotropy, the dependence of the energy of a magnet on the direction of its
moment. This is the energy that makes cobalt a harder magnet than iron, and
torque magnetometry and ferromagnetic resonance measure it. We first see where
it comes from and in which materials it is large. Then we compute it for cobalt
in three ways: as a difference of energies, as a torque, and with a
self-consistent run that turns its own moment onto the easy axis.

| | In short |
|---|---|
| **What we compute** | The energy $E(\hat{\mathbf n})$ of a magnet against the direction $\hat{\mathbf n}$ of its moment, its slope with the angle (the torque), and the direction where a self-consistent run ends |
| **What measures it** | Torque magnetometry and ferromagnetic resonance give the anisotropy constants. A magnetization curve along the hard axis gives the anisotropy field. XMCD gives the orbital moment along each direction. |
| **Where it appears** | The 3d metals (hcp Co, bcc Fe, fcc Ni), hard magnets (FePt, Nd$_2$Fe$_{14}$B), films and multilayers (Co/Pt), two-dimensional magnets (CrI$_3$) |
| **The calls** | `scalar.get_anisotropy(spinor)`, `scalar.get_torque(spinor)`, `calc.get_scf(rotate_moments=True)`, `calc.get_relaxed_anisotropy()` |

## Why does the moment know the lattice?

Without spin-orbit coupling the energy of a magnet does not depend on the
direction of its moment, because the spin does not know where the atoms are. The
orbital motion of the electrons does know it, through the crystal field. The
spin-orbit coupling $\xi\,\mathbf L\cdot\mathbf S$ ties the spin to this orbital
motion, and then the energy depends on the direction.

Let us take the simplest case, two $d$ orbitals of the same spin on one atom.
The orbital $d_{xy}$ is occupied, the orbital $d_{x^2-y^2}$ is empty, and the
crystal field puts a gap $\Delta$ between them. Each of them alone has no
orbital moment, so to first order the coupling does nothing. To second order it
mixes the two. The matrix element of $\mathbf L$ between them has a $z$
component only, $\langle d_{x^2-y^2}|L_z|d_{xy}\rangle = -2i$, and the spin
along the moment selects the component of $\mathbf L$ along the moment. So when
the moment is at an angle $\theta$ from $z$, the occupied level goes down by:

$$
\delta E(\theta) = -\frac{\xi^2}{\Delta}\cos^2\theta
  = -\frac{\xi^2}{\Delta} + K\sin^2\theta ,
\qquad K = \frac{\xi^2}{\Delta} ,
$$

meaning that the energy is lowest when the moment is along $z$, and that it
costs $K$ to turn it into the plane.

![Sketch: two d levels repel through the spin-orbit coupling when the moment is along z, and do not when it is along x.](img/anisotropy_sketch_levels.png#only-light)
![Sketch: two d levels repel through the spin-orbit coupling when the moment is along z, and do not when it is along x.](img/anisotropy_sketch_levels-dark.png#only-dark)

In the left panel the moment is along $z$. The two levels repel, and the
occupied one gains about $\xi^2/\Delta$. In the middle panel the moment is along
$x$, the matrix element is zero, and nothing moves. The right panel is the
energy of this two-level model against the angle, with $\xi = 0.3\,\Delta$, a
coupling much larger than a real one so that the shift can be seen. The dashed
line is $K\sin^2\theta$.

Other pairs of orbitals give the other sign. An occupied $d_{xy}$ and an empty
$d_{xz}$ are joined by $L_x$, so this pair prefers the moment in the plane. A
pair of opposite spin has the opposite dependence on the angle. So the
anisotropy of a crystal is a sum over all pairs of an occupied and an empty
state, with terms of both signs, and the pairs close to the Fermi level count
most. This is what is called the magnetocrystalline anisotropy. In a 3d metal
$\xi$ is about 50 to 100 meV and $\Delta$ is of the order of 1 eV, so one pair
gives a few meV, and the sum is much smaller than that.

When the majority band is full and far below the Fermi level, the pairs of
minority spin give most of the sum. Then the same sum gives the orbital moment
along the moment, so the easy direction is the one with the largest orbital
moment. This is why XMCD, which measures the orbital
moment, also says something about the anisotropy. We compute the orbital moment
on the page about [spin-orbit coupling](spin-orbit.md).

??? example "Code of this figure (docs/figures/anisotropy_sketch_levels/)"

    ```python title="plot.py"
    --8<-- "anisotropy_sketch_levels/plot.py"
    ```

## Easy axis, easy plane, and the cubic case

We now ask which form the energy can have. It is a function on the sphere of
directions of the moment, and the symmetry of the crystal decides its form. A
crystal with one special axis, hexagonal or tetragonal, has:

$$
E(\theta) = K_1\sin^2\theta + K_2\sin^4\theta + \dots ,
$$

where $\theta$ is the angle of the moment from that axis. For $K_1 > 0$ the
axis is the easy direction, and this is an easy-axis magnet. For $K_1 < 0$ the
moment prefers the plane normal to the axis, and this is an easy-plane magnet.

![Sketch: the anisotropy energy on the sphere of directions, for an easy axis, an easy plane and a cubic crystal.](img/anisotropy_sketch_sphere.png#only-light)
![Sketch: the anisotropy energy on the sphere of directions, for an easy axis, an easy plane and a cubic crystal.](img/anisotropy_sketch_sphere-dark.png#only-dark)

Each sphere is the set of directions of the moment, and the color is the energy,
dark for low and bright for high. On the left sphere the two poles are the easy
directions and the equator is hard. On the middle sphere it is the other way
round, so the whole equator is easy. The right sphere is a cubic crystal. There
the term $\sin^2\theta$ cannot appear, because the three cubic axes are
equivalent and $\alpha_1^2 + \alpha_2^2 + \alpha_3^2 = 1$ for the direction
cosines $\alpha_i$ of the moment. The first term that depends on the direction
is of fourth order, $K_1(\alpha_1^2\alpha_2^2 + \alpha_2^2\alpha_3^2 +
\alpha_3^2\alpha_1^2)$. For $K_1 > 0$ the cube edges are easy and the body
diagonals are hard, as on the sphere. A term of fourth order in the direction
needs the coupling four times, so it is of the order of $\xi^4/\Delta^3$. This
is why the anisotropy of cubic iron and nickel is far smaller than that of a
hexagonal or layered magnet.

??? example "Code of this figure (docs/figures/anisotropy_sketch_sphere/)"

    ```python title="plot.py"
    --8<-- "anisotropy_sketch_sphere/plot.py"
    ```

## Where it appears

- **The 3d metals.** In hcp cobalt the easy axis is the $c$ axis, and it costs
  about 0.06 meV per atom to turn the moment into the basal plane. Iron and
  nickel are cubic. In bcc iron the cube edges are easy, in fcc nickel the body
  diagonals are easy, and the energies are a few $\mu$eV per atom.
- **Hard magnets.** In FePt with the L1$_0$ structure, layers of iron and
  platinum alternate along $c$. Iron gives the moment and platinum gives a
  spin-orbit coupling that is ten times larger, so the anisotropy is about
  1 meV per formula unit, with $c$ as the easy axis. In Nd$_2$Fe$_{14}$B and
  SmCo$_5$ the anisotropy comes mostly from the 4f shell of the rare earth, which keeps
  its orbital moment.
- **Films and multilayers.** In Co/Pt multilayers with cobalt layers a few atoms
  thick, the moment points normal to the layers. The interface gives this
  anisotropy, and it wins against the magnetostatic energy, which prefers the
  moment in the plane of a film.
- **Two-dimensional magnets.** A single layer of CrI$_3$ is a ferromagnet with
  its moment normal to the layer. The anisotropy comes from the spin-orbit
  coupling of the iodine atoms, and without it a two-dimensional magnet would
  not order at any finite temperature.

Torque magnetometry measures the torque on a crystal in a field that turns, and
this torque is the slope of $E(\theta)$ that we compute below. Ferromagnetic
resonance measures the frequency of the uniform precession, which the anisotropy
shifts. A magnetization curve along the hard axis saturates at the anisotropy
field, which is of the order of $2K/M$ for a moment $M$.

## The force theorem

Let us now compute the anisotropy from first principles. The difference between
the hard and the easy direction is the magnetocrystalline anisotropy energy. It
is small, about 1 meV in the cobalt below, on a total energy of about 1000 eV,
so two separate SCF runs would have to agree to about one part in $10^6$, in
their seventh digit.

The force theorem avoids this. We converge the magnet once without spin-orbit
coupling. Then we turn its magnetization to each direction $\hat{\mathbf n}$ and
diagonalize once with the coupling, at this fixed density. The anisotropy is the
difference of the band energies:

$$
E(\hat{\mathbf n}) = \sum_{n\mathbf k} w_{\mathbf k}\, f_{n\mathbf k}(\hat{\mathbf n})\,
  \varepsilon_{n\mathbf k}(\hat{\mathbf n}) ,
\qquad
\Delta E = E(\hat{\mathbf n}_1) - E(\hat{\mathbf n}_2) .
$$

This is the sum over pairs of the first section, done by the diagonalization. It
is the `lforcet` of `pw.x`. We need two calculators that describe the same
crystal. The first one is collinear and has no coupling. The second one has
`spin_orbit=True`, which sets `noncolin` and `lspinorb`, and a fully
relativistic pseudopotential. Here we take cobalt in a tetragonal cell with one
atom and $c/a = 1.3$, the simplest cell with one special axis. We compute the
anisotropy with `scalar.get_anisotropy(spinor)`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

def cobalt(spin_orbit=False, angle=None):
    """Cobalt in a tetragonal cell with c/a = 1.3, one atom per cell."""
    system = {"starting_magnetization(1)": 0.6}
    electrons = {"conv_thr": 1e-9}
    if spin_orbit:                      # a turned moment needs the whole k-mesh
        system["nosym"] = True
    if angle is not None:               # the starting moment, in degrees from c
        system["angle1(1)"] = angle
        electrons["mixing_beta"] = 0.3
    name = "Co.rel-pbe-nd-rrkjus.UPF" if spin_orbit else "Co.pbe-nd-rrkjus.UPF"
    return Calculator.from_keywords(
        lattice="tetragonal", a=4.60 * bohr, c=1.30 * 4.60 * bohr,
        atoms=[("Co", (0, 0, 0))], pseudos={"Co": name},
        pseudo_dir="tests/data/pseudo",
        ecut=20.0 * RY_TO_EV, ecutrho=160.0 * RY_TO_EV, kmesh=(3, 3, 2),
        smearing=0.02 * RY_TO_EV, smearing_type="mv",
        spin=None if spin_orbit else "collinear", spin_orbit=spin_orbit,
        qe={"system": system, "electrons": electrons})

scalar = cobalt()                       # no spin-orbit coupling
spinor = cobalt(spin_orbit=True)        # with it

mae = scalar.get_anisotropy(spinor, directions="xz")
print(f"easy axis {mae.easy_axis}")
print(f"band energy {mae.anisotropy_mev:.4f} meV, free energy {mae.free_anisotropy_mev:.4f} meV")
```

```
easy axis (0.0, 0.0, 1.0)
band energy 1.2351 meV, free energy 0.5522 meV
```

`directions="xz"` compares $x$ and $z$, and a list of vectors gives any set of
directions. `mae.energies_mev` are the band energies of the directions, relative to the
first one. In a metal with a smearing, the entropy of the smeared states also
changes with the direction, so the free energy, `mae.free_energies`, is the
quantity that a variational argument is about. Here the two differ by a factor of
two at `degauss = 0.02` Ry, and they meet as the smearing goes to zero. So when
you quote an anisotropy, you should say which one you use.

`get_anisotropy` is a loop over directions, and
`scalar.get_force_theorem(spinor, direction=(0, 0, 1))` gives one direction alone, with its band energy, its free
energy and its occupations. The call
`scalar.get_first_order_soc(spinor, direction=(0, 0, 1))` gives the spin-orbit energy to first order at the fixed states of the scalar
run, without any diagonalization. The anisotropy is second order in the coupling,
so this first-order energy is only a small part of it, and the comparison of the
two shows why the force theorem has to diagonalize:

```python
first = [scalar.get_first_order_soc(spinor, direction=d) for d in [(1, 0, 0), (0, 0, 1)]]
print(f"first order, x against z: {(first[0] - first[1]) * 1e3 * RY_TO_EV:.4f} meV")
```

```
first order, x against z: 0.0018 meV
```

So the first order gives 0.0018 meV of the 0.5522 meV. This is the two-level
picture of the first section: one level alone has no orbital moment, and the
energy comes from the mixing of the levels.

![The free energy of tetragonal cobalt against the angle of the moment, with and without spin-orbit coupling.](img/anisotropy_energy_vs_angle.png#only-light)
![The free energy of tetragonal cobalt against the angle of the moment, with and without spin-orbit coupling.](img/anisotropy_energy_vs_angle-dark.png#only-dark)

The figure shows cobalt in a tetragonal cell with $c/a = 1.3$, where the moment
turns from the $c$ axis into the basal plane. With spin-orbit coupling the free
energy rises by 0.552 meV, so $c$ is the easy axis. The curve follows
$K_1\sin^2\theta + K_2\sin^4\theta$ with $K_1 = 0.539$ meV and a small $K_2$.
With the coupling switched off (`soc_scale=0` in the same call) the curve is flat
to $10^{-10}$ meV, which is the check that the anisotropy comes only from the
coupling.

??? example "Code of this figure (docs/figures/anisotropy_energy_vs_angle/)"

    ```python title="compute.py"
    --8<-- "anisotropy_energy_vs_angle/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "anisotropy_energy_vs_angle/plot.py"
    ```

## The torque

Let us now get the anisotropy from a single slope. For $E(\theta) = K\sin^2\theta$
the slope at 45 degrees is $K$ itself. So one calculation of the slope, the
torque, gives the anisotropy constant with no difference of two large numbers.

![Sketch: the torque on a moment at 45 degrees from the easy axis, the energy and its slope against the angle, and the moment following the torque to the easy axis.](img/anisotropy_sketch_torque.png#only-light)
![Sketch: the torque on a moment at 45 degrees from the easy axis, the energy and its slope against the angle, and the moment following the torque to the easy axis.](img/anisotropy_sketch_torque-dark.png#only-dark)

In the left panel the moment is 45 degrees away from the easy axis $z$, in the
plane of $z$ and $x$. The torque is $-dE/d\theta$, and it turns the moment back
toward the easy axis. The middle panel shows $E(\theta)$ and its slope for
$K_2 = 0.15\,K_1$. The slope at 45 degrees is $K_1 + K_2$. We come back to the
right panel in the next section.

??? example "Code of this figure (docs/figures/anisotropy_sketch_torque/)"

    ```python title="plot.py"
    --8<-- "anisotropy_sketch_torque/plot.py"
    ```

We take the slope of the free energy by automatic differentiation with respect
to the direction of the moment, with `scalar.get_torque(spinor)`:

```python
torque = scalar.get_torque(spinor)          # the slope at 45 degrees
print(f"K = {torque.anisotropy_constant_mev:.4f} meV")
```

```
K = 0.5523 meV
```

The torque gives $K_1 + K_2 = 0.5523$ meV, the same as the free-energy difference
above. This slope is also what a torque magnetometer measures.
`get_relaxed_orientation(spinor, rotation=...)` follows the torque from a
starting orientation, as a relaxation follows the forces. It ends on the easy
axis of a ferromagnet, or on the plane of a spiral in a supercell.
`get_relaxed_anisotropy()` takes the other route. It runs a full SCF with
spin-orbit coupling for each direction, so the density relaxes too, and the
anisotropy is a difference of total energies.

## Turning the moment inside the SCF

Here we let the SCF turn the moment itself. A self-consistent run with spin-orbit
coupling can in principle turn its own moment. In practice the push on the
direction is tiny compared with everything else the SCF balances, and the moment
wanders. With `rotate_moments=True` the code turns the moments along the torque
after each step of the SCF, as in the right panel of the sketch above, where a
moment follows the slope from 45 degrees to the easy axis in a few steps. Here
the cobalt moment starts 45 degrees away from $c$:

```python
tilted = cobalt(spin_orbit=True, angle=45.0)
scf = tilted.get_scf(rotate_moments=True, conv_thr=1e-12, torque_conv_thr=1e-9)
m = scf.magnetization_vector
print(f"{scf.iterations} iterations, m = {np.round(m, 4)}")
```

```
54 iterations, m = [ 0.     -0.      1.7836]
```

We see that the moment ends on the $c$ axis. `torque_conv_thr` is the threshold
on the torque, in Ry per radian.

## A real crystal: hcp cobalt

The tetragonal cell above is the simplest cell with one special axis, and
$c/a = 1.3$ is not a real crystal. Its anisotropy, about 0.55 meV per atom, is
ten times larger than that of real cobalt. Real cobalt is hexagonal, with two
atoms in the cell and $c/a = 1.62$, and its measured anisotropy is about 0.06 meV
per atom. The two inputs for it are in the repository,
[`co-hcp-anisotropy-sr.in`](https://github.com/joselado/defuqumat/blob/master/tests/data/qe/co-hcp-anisotropy-sr.in)
for the first run and
[`co-hcp-anisotropy-soc.in`](https://github.com/joselado/defuqumat/blob/master/tests/data/qe/co-hcp-anisotropy-soc.in)
for the second, and you can load them with `Calculator.from_file`. They have a
$3\times3\times2$ k-mesh, which is enough to test the code and not enough for
this number. The anisotropy is a sum of terms of both signs from the states near
the Fermi level, so an energy of 0.06 meV needs a much denser mesh and a smaller
smearing. This is a run for a cluster, and we show no number for it here.

## What the force theorem leaves out

The force theorem is a statement about one functional at zero temperature, so
four things are outside it. The first one is the response of the density to the
coupling. The force theorem keeps the density of the run without coupling, and
`get_relaxed_anisotropy()` is the way to see how much this matters. The second
one is the magnetostatic energy of the moments, the shape anisotropy. It is not
part of the density functional, and in a film it prefers the moment in the
plane. The third one is the functional. The local and gradient functionals give
too small an orbital moment in the 3d metals, and for a cubic metal, where the
anisotropy is a few $\mu$eV, they can give the wrong easy axis, as they do for
nickel. The 4f shell of a rare earth is also outside what they describe. The
fourth one is temperature. The anisotropy of a real magnet falls quickly as the
magnetization falls, and the calculation is for zero temperature. With a Hubbard
$U$ the first one is larger. The occupation matrix of the $U$ also responds to the
coupling, at first order, and the frozen Hubbard potential leaves this out. So with
a $U$ the force theorem and `get_relaxed_anisotropy()` can differ by as much as the
anisotropy itself.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **Two calculators for one crystal.** The first run must be spin-polarized
      and collinear, and the second needs `noncolin` and `lspinorb`.
    - **A Hubbard $U$ only on request.** The force theorem takes a $U$ only when
      you pass the occupation matrix of the first run,
      `get_anisotropy(spinor, ns=calc.get_scf().ns)`, and only on a
      norm-conserving dataset with `nosym`. Here the first run is the same fully
      relativistic file with `noncolin` and `soc_scale = 0`. With a $U$ it can
      differ from `get_relaxed_anisotropy()` in sign, so check it there, and
      compare `free_energies`, not the band sum. The torques still give an error
      for a $U$.
    - **No field, no spiral.** The force theorem and the torques give an error
      for a potential-only meta-GGA, for a converged magnetic field or
      constrained moment, and for a spin spiral.
    - **`nosym` for a moment that turns.** The torques need `nosym` at every
      orientation, or a spinor calculator from `with_turning_moments()`.
      `get_anisotropy` runs without `nosym`.
    - **PAW needs one file.** A PAW dataset needs the same fully relativistic
      file for both runs, with `soc_scale = 0` for the first. `get_torque` gives
      an error for every PAW dataset.
    - **Double precision only.** All the calls that diagonalize at a fixed
      density give an error when the bands are in single precision.

??? note "All the limits of the anisotropy, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The force theorem: `get_anisotropy` and `get_force_theorem`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A Hubbard $U$, without `ns=` | Error | The message gives the numbers of the row below. |
    | A Hubbard $U$ with `ns=calc.get_scf().ns`, on a norm-conserving fully relativistic dataset, atomic projectors, `U` alone and `nosym` | Works | The first run is the same file with `noncolin` and `soc_scale = 0`. The occupation matrix turns with the moment. With a $U$ the answer can differ from `get_relaxed_anisotropy()` by as much as the anisotropy, so compare the two: on a metal compare `free_energies`, the band sum plus $-TS$, with the energies of `get_relaxed_anisotropy()`. The headline `anisotropy` is the band sum. |
    | A Hubbard $U$ on an ultrasoft or PAW dataset, with `ortho-atomic` or other projectors, with a J, `J0`, `Hubbard_alpha`, `Hubbard_beta`, `amf`, a constraint, or without `nosym` | Error | We did not check these. |
    | A potential-only meta-GGA | Error | The same reason, with $\tau$. |
    | A converged magnetic field or constrained moment | Error | The energy of the field is not in the reported total. |
    | A spin spiral | Error | A spiral has its own first-order term, on the page about spin spirals. |
    | A first run that is not spin-polarized, or a second run without `noncolin` and `lspinorb` | Error | The first run must be spin-polarized, and the second needs `noncolin` and `lspinorb`. |
    | `get_anisotropy` without `nosym` | Works | Each direction is solved on the wedge of its own magnetic group. |
    | The projected decomposition, `projected=True` | Needs `nosym` at every direction, the input's own axis included | It needs the whole k-grid. The reason is that the magnetic group permutes the site, orbital and spin labels, and a wedge keeps only the sum over them. |
    | `get_anisotropy` with a first run whose magnetization is genuinely noncollinear | Error | The moment is laid along one axis. |

    **The torques: `get_torque`, `get_orientation_torque` and `get_relaxed_orientation`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The same cases as the force theorem | Error | For the same reasons. A Hubbard $U$ gives an error here even with `ns=`. |
    | A run with symmetry | Needs `nosym` at every orientation, the input's own included | A torque is a derivative of a sum over k in the direction of the moment, and a wedge of the magnetic group does not keep it. |
    | `get_torque` and `get_orientation_torque` with a spinor calculator from `with_turning_moments()`, as in `scalar.get_torque(spinor.with_turning_moments())` | Works at every orientation | Its wedge has only the identity and the inversion, and the inversion leaves a torque unchanged. |
    | A turned orientation with a PAW dataset | Still needs `nosym` | We checked the wedge only on ultrasoft cells. |
    | `get_relaxed_orientation` with symmetry | Always needs `nosym` | It turns one calculation from step to step, and this is not written for a run with symmetry. |
    | `get_torque` with a PAW dataset | Error, for every PAW dataset | It does not take the one-centre occupations of the first run. |
    | `get_orientation_torque` and `get_relaxed_orientation` with a PAW dataset on the one-file route | Works | |
    | `get_orientation_torque` and `get_relaxed_orientation` with a genuinely noncollinear first run | Works | They turn its texture as it is. |

    **Datasets and `soc_scale`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A PAW dataset | Needs the one-file route | This means the same fully relativistic file for both runs, with `soc_scale = 0` for the first. |
    | A PAW dataset with two different files | Error | The one-centre terms are built from the one-centre occupations of the first run, which do not fit the projectors of the other file. |
    | `soc_scale` outside $[0, 1]$ | Error on every dataset | |
    | `soc_scale` in $[0, 1]$ on a norm-conserving or ultrasoft dataset | Works | Forces, stress, phonons and the dielectric response in between rest on the variational argument. |
    | `soc_scale` on a fully relativistic PAW dataset | It must be exactly 0 or 1 | The reason is the small component in the PAW sphere, which the code scales by `soc_scale`, and we have not checked that this is the right meaning between 0 and 1. |

    **Single precision**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The bands in single precision, meaning `DEFUQUMAT_BAND_PRECISION` set to `single` or `mixed`, in a call of this page that diagonalizes at a fixed density. These are `get_anisotropy`, `get_force_theorem`, `get_first_order_soc`, `get_torque`, `get_orientation_torque` and `get_relaxed_orientation`. | Error | The anisotropy is a small difference of band energies, of the size of the round-off of single precision. |

    **`rotate_moments`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A run without `lspinorb` or with `soc_scale = 0` | Error | It needs a magnetic noncollinear run with spin-orbit coupling. Without the coupling every orientation has the same energy and the step would only follow noise. |
    | A spin spiral | Error | |
    | A magnetic field that you apply with `B_field` | Works, and needs `nosym` | The run stops where the anisotropy and the energy of the field balance. |
    | A constrained moment | Error | The constraint holds the orientation that the step moves. |
    | `reducebf` | Error | Then the field changes during the run. |
    | A Hubbard $U$ on a norm-conserving or ultrasoft dataset | Works | The occupation matrix turns with the moments. With a Hubbard $U$ the occupation matrix can have more than one self-consistent solution, and the run does not look for the lowest one. So the run stops at the easy orientation of the solution it starts on, and a different start can give a different solution with a lower energy. So with a $U$ you should run from two or three starting orientations and keep the lowest energy. |
    | A run that starts from a density (`starting_from` or `starting_density`) | Works, and can warn | The code compares $\lvert M\rvert$ at the end with $\lvert M\rvert$ at the start. It warns when the change is larger than 1e-3 Bohr magnetons, because then a different solution was likely reached. A run from the atomic start does not warn, because its starting $\lvert M\rvert$ is only a guess. An unchanged $\lvert M\rvert$ does not show that the lowest solution was found. |
    | A Hubbard $U$ on a PAW dataset, or a fixed tensor moment | Error | |
    | A potential-only meta-GGA (`tb09`, `bj06`) | Error | In a spinor run the kinetic energy density $\tau$ has a vector part, like the magnetization, and the step turns the magnetization but not $\tau$. |
    | A run with symmetry | Needs `calc.with_turning_moments()` first | This keeps only the identity and the inversion, because only these stay symmetries when all moments turn together, and it builds the k-points again with them. Without it, the run gives an error, because the symmetry of the starting direction would keep the moments in a fixed plane or axis, so the run could not leave it. |
    | A PAW dataset | Works, and still needs `nosym` | On PAW nickel the run stalls with the torque near $10^{-4}$, and there you should use `get_relaxed_orientation` instead. |

    **`get_relaxed_anisotropy`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A magnetic field or a constrained moment | Error | The energy of the field is not in the total. |
    | A potential-only meta-GGA | Error | It has no energy functional. |
    | A spin spiral, or a collinear run | Error | It needs `lspinorb` and `nosym`. |
    | A direction that drifts or does not converge | Warning | Nothing holds the moment while the density relaxes, so the code warns when a direction drifted more than one degree from where it started, and when a direction did not converge. Read `converged` and `drifts` on the result before the anisotropy itself. |
    | `checkpoint_dir` in the call | Works, one folder for each direction | Each direction writes to its own folder, `scan-anisotropy-<digest>/dir_1_0_0`, under the directory. If the run stops in its second direction, the same command continues the first one, in one or two iterations on the cell we tested, and continues the second one from its last checkpoint. The same holds with the automatic checkpoint. |
    | The `checkpoint_dir` of the calculator | Not used | |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The torque on tetragonal cobalt on the wedge of `with_turning_moments()`, which has 10 of the 18 k-points | The same torque with `nosym` | $2\times10^{-11}$ Ry per radian. |
    | `soc_scale` between 0 and 1 on an ultrasoft dataset | | We checked the total energy, its slope and the anisotropy energy in between. |
    | `rotate_moments` with a Hubbard $U$, on tetragonal cobalt with $U = 1$ eV | | We found six states, spread over 1.6e-3 Ry, which is about fifty times the anisotropy. Three of them converged, and three were still moving after 200 iterations. |
    | `get_relaxed_anisotropy` with one `checkpoint_dir` for two directions, on tetragonal cobalt | Two separate runs | The shared directory gave the same energy for $x$ and $z$, so an anisotropy of 0.000 meV, where the two separate runs differ by 0.4225 meV. This is why each direction now has its own folder. |
    | The force theorem with $U = 3$ eV and `soc_scale = 0`, on tetragonal nickel, along six directions | The first run, which has no coupling | Every direction gives the same band energy to $2\times10^{-14}$ Ry. With the occupation matrix not turned, the directions differ by $4\times10^{-3}$ Ry. |
    | $E(x) - E(z)$ by the force theorem on the same nickel, with the full coupling, from `free_energies` | `get_relaxed_anisotropy()` | Without a $U$: $-51.0$ against $-47.8$ $\mu$eV. With $U = 1.5$ eV: $-85$ against $-155$ $\mu$eV. With $U = 3$ eV: $-27.2$ against $+29.4$ $\mu$eV. The band sum, the headline `anisotropy`, reads $+23.5$ $\mu$eV with $U = 3$ eV and $-338$ $\mu$eV without a $U$, so on a metal the band sum is not the number to compare. |

## Things to try

- **Make the cell cubic.** Change `c=1.30 * 4.60 * bohr` to `c=4.60 * bohr` and
  `kmesh=(3, 3, 2)` to `kmesh=(3, 3, 3)` in `cobalt`, so that the three axes are
  equivalent in the cell and in the mesh. Then compute the anisotropy between
  $x$ and $z$ again. What is the difference now, and which two directions would
  you compare to see the anisotropy of a cubic crystal?
- **Halve the coupling.** Call
  `scalar.get_anisotropy(spinor, directions="xz", soc_scale=0.5)`. The two-level
  picture says that the anisotropy goes as $\xi^2$. Does the free energy
  difference fall by a factor of four?

The notebooks for this page are
[36, magnetocrystalline anisotropy](https://github.com/joselado/defuqumat/blob/master/notebooks/36_magnetic_anisotropy.ipynb)
and
[47, turning a magnet](https://github.com/joselado/defuqumat/blob/master/notebooks/47_turning_a_magnet.ipynb).
