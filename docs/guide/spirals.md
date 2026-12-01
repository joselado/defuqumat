# Spin spirals

What does a magnet do when its exchange couplings cannot all be satisfied at the
same time? In many materials the moments turn by a fixed angle from one atom to
the next, and this is a spin spiral. In this page we first see why a magnet would
turn and in which materials it does. Then we compute the energy $E(\mathbf q)$ of a
spiral as a function of its wavevector, we find the wavevector that the crystal
prefers, and we compute the Dzyaloshinskii-Moriya energy, the energy that tells a
spiral from its mirror image.

| | In short |
|---|---|
| **What we compute** | The energy $E(\mathbf q)$ of a flat spiral of wavevector $\mathbf q$, its slope $dE/d\mathbf q$, and the first-order spin-orbit energy $E_1 = \hat{\mathbf n}\cdot\mathbf V(\mathbf q)$ |
| **What measures it** | Neutron diffraction gives $\mathbf q$ from the magnetic satellites. Spin-polarized STM and Lorentz TEM show the spiral in real space. Inelastic neutron scattering gives the spin stiffness. |
| **Where it appears** | The rare-earth metals (Ho, Dy, Tb), frustrated insulators (NiI$_2$, TbMnO$_3$), chiral magnets (MnSi, FeGe), films on heavy metals (Mn on W(110)) |
| **The calls** | `calc.get_spiral_scan(wavevectors)`, `calc.get_spiral_relaxation()`, `calc.get_spiral_spin_orbit_energy()` |

## Why would a magnet turn?

Let us take the simplest case, a chain of classical spins of unit length. The
coupling between first neighbours is ferromagnetic, $J_1 > 0$, and the coupling
between second neighbours is antiferromagnetic, $J_2 < 0$. The first one wants all
the spins parallel, and the second one wants each spin antiparallel to its second
neighbours. The two cannot both be satisfied, which is what is called frustration. The chain can still
satisfy each coupling in part, if each spin turns by the same angle $q$ with
respect to the previous one. The energy per spin is then:

$$
E(q) = -J_1\cos q - J_2\cos 2q ,
$$

meaning that $q = 0$ is the ferromagnet, $q = \pi$ is the antiferromagnet, and
everything in between is a spiral. When $J_1 < 4|J_2|$ the minimum is at
$\cos q = J_1/(4|J_2|)$. So the angle is set by a ratio of two couplings and not
by the lattice, and in general the magnetic order never repeats on the lattice.
This is what is called an incommensurate spiral.

![Sketch: a spin spiral in real space, the plane waves of its two spinor components, and the energy of a chain with competing exchange.](img/spirals_sketch_bloch.png#only-light)
![Sketch: a spin spiral in real space, the plane waves of its two spinor components, and the energy of a chain with competing exchange.](img/spirals_sketch_bloch-dark.png#only-dark)

In the upper row of the left panel the moments turn by 1 radian from one atom to
the next. The pattern repeats after 6.28 cells, which is not a whole number of
cells. The right panel is the energy above for three ratios $J_2/J_1$. For
$J_2 = 0$ and for $J_2/J_1 = -0.25$ the minimum is the ferromagnet. For
$J_2/J_1 = -0.6$ it moves to $q = 1.14$ rad, which is 65 degrees. We come back to
the lower row and to the middle panel in the section about the generalized Bloch
theorem.

Competing exchange is one of three reasons for a spiral. The second one is the
Fermi surface of a metal. There the moments couple through the conduction
electrons, and this coupling is largest at the wavevector that joins two flat
parts of the Fermi surface, as we see in
[Diffraction and nesting](scattering.md). The third one is spin-orbit coupling in
a crystal without an inversion centre, which gives the Dzyaloshinskii-Moriya
interaction. It turns a ferromagnet into a spiral with a long pitch and with one
sense of rotation only.

A spiral has two more properties besides $\mathbf q$. These are the axis
$\hat{\mathbf n}$ that the moments turn about, and the sense of rotation. When
$\hat{\mathbf n}$ is along $\mathbf q$ the spiral is a helix, and when it is
normal to $\mathbf q$ it is a cycloid, as in the sketch. Without spin-orbit
coupling the spins do not know the directions of the lattice. So all of these
have the same energy, and $\mathbf q$ is the only coordinate. This is the case of
the next four sections.

??? example "Code of this figure (docs/figures/spirals_sketch_bloch/)"

    ```python title="plot.py"
    --8<-- "spirals_sketch_bloch/plot.py"
    ```

![Sketch: a helix, a cycloid and a conical spiral on a chain, with the axis of rotation and the wavevector.](img/spirals_sketch_kinds.png#only-light)
![Sketch: a helix, a cycloid and a conical spiral on a chain, with the axis of rotation and the wavevector.](img/spirals_sketch_kinds-dark.png#only-dark)

The three panels show the same chain with $\mathbf q$ along it. In the helix
$\hat{\mathbf n}$ is along $\mathbf q$, so the moments turn in the plane across
the chain, and the dotted circle of each atom is seen almost from the side. In
the cycloid $\hat{\mathbf n}$ is across $\mathbf q$ and points toward the
reader, so the moments turn in the plane of the drawing, which contains the
chain. The third panel is a conical spiral. It is a helix with a constant moment
along $\hat{\mathbf n}$ added, so each moment stays on a cone and the chain has
a net moment. This is the state of a helimagnet in a field along
$\hat{\mathbf n}$. The spirals of this page are flat, with no constant part.

??? example "Code of this figure (docs/figures/spirals_sketch_kinds/)"

    ```python title="plot.py"
    --8<-- "spirals_sketch_kinds/plot.py"
    ```

## Where spirals appear

- **The rare-earth metals.** Holmium, terbium and dysprosium order as helices
  along the $c$ axis. The moments are parallel inside each basal plane, and they
  turn from one plane to the next by an angle that changes with temperature. This
  is the Fermi surface mechanism.
- **Frustrated insulators.** In NiI$_2$ the nickel moments form a spiral below
  about 60 K, because the couplings to the first and to the third neighbours
  compete. The spiral also creates an electric polarization, so the material is a
  multiferroic. In TbMnO$_3$ the polarization appears at the temperature where
  the manganese moments start to turn as a cycloid.
- **Chiral magnets.** MnSi has no inversion centre, and its moments form a helix
  with a pitch of about 18 nm, many lattice constants. In a small field, close to
  the ordering temperature, the helices combine into a lattice of skyrmions. FeGe
  has the same crystal structure, a pitch of about 70 nm, and it orders close to
  room temperature.
- **Films on heavy metals.** In one layer of manganese on W(110) neighbouring
  moments are antiparallel, and this order turns slowly as a cycloid, with a
  period of about 12 nm and with one sense of rotation. The surface has no
  inversion centre and tungsten gives the spin-orbit coupling, so this is the
  Dzyaloshinskii-Moriya interaction again.

Neutron diffraction sees a spiral as a pair of magnetic satellites at
$\pm\mathbf q$ around each Bragg peak. Spin-polarized STM sees it in real space
as stripes with the period of the spiral, and this is how the cycloid of the
manganese layer was found. Lorentz TEM does the same in a thin plate, and this is
how the skyrmions of FeGe were imaged. In a multiferroic the electric
polarization appears together with the spiral, and it changes sign with the sense
of rotation. So the wavevector and the sense of rotation are what the experiments
give, and they are also what we compute.

![Sketch: the Bragg points of a crystal with the magnetic satellites of a spiral, and the magnetic intensity along a cut through one Bragg point.](img/spirals_sketch_satellites.png#only-light)
![Sketch: the Bragg points of a crystal with the magnetic satellites of a spiral, and the magnetic intensity along a cut through one Bragg point.](img/spirals_sketch_satellites-dark.png#only-dark)

The left panel shows reciprocal space. Each Bragg point $\mathbf G$ of the
lattice has two satellites, at $\mathbf G + \mathbf q$ and at
$\mathbf G - \mathbf q$. The right panel is the magnetic intensity of a model
chain along the cut of the left panel. Neutrons see the part of the moment that
is normal to $\mathbf Q$. A helix puts all its magnetic intensity in the two
satellites and none at $\mathbf G$. A conical spiral with a half angle of 50
degrees keeps the satellites, lower by $\sin^2$ of this angle, and its constant
moment adds magnetic intensity on the Bragg point itself, as a ferromagnet
does. So the position of the satellites gives $\mathbf q$, and their
intensities give the size and the plane of the turning moment.

??? example "Code of this figure (docs/figures/spirals_sketch_satellites/)"

    ```python title="plot.py"
    --8<-- "spirals_sketch_satellites/plot.py"
    ```

## One cell is enough: the generalized Bloch theorem

We start with what a spiral does to the periodicity. A flat spiral turns the
moment by the angle $\mathbf q\cdot\mathbf R$ from one cell to the next. For a
general $\mathbf q$ it is not periodic, so a supercell would have to be very
large. Without spin-orbit coupling there is a way around this. In a frame that
turns with the spins, the density and the potential are periodic again, as in the
lower row of the left panel of the sketch. So the two spinor components carry
Bloch phases that differ by $\mathbf q$:

$$
\psi_{n\mathbf k}(\mathbf r) = e^{i\mathbf k\cdot\mathbf r}
  \begin{pmatrix}
    e^{+i\mathbf q\cdot\mathbf r/2}\; u^{\uparrow}_{n\mathbf k}(\mathbf r) \\[3pt]
    e^{-i\mathbf q\cdot\mathbf r/2}\; u^{\downarrow}_{n\mathbf k}(\mathbf r)
  \end{pmatrix} .
$$

This is the generalized Bloch theorem. The up component lives at
$\mathbf k + \mathbf q/2$ and the down component at $\mathbf k - \mathbf q/2$,
each on its own plane-wave sphere, meaning that any $\mathbf q$ is a calculation in
one cell. The middle panel of the sketch shows the two spheres. The plane waves
$\mathbf G$ of the up component are the points inside the sphere centred at
$-(\mathbf k + \mathbf q/2)$. Those of the down component are inside a sphere of
the same radius centred at $-(\mathbf k - \mathbf q/2)$, so the two spheres are
displaced by $\mathbf q$. With this choice the transverse moment is
$m_x + i m_y \propto e^{-i\mathbf q\cdot\mathbf r}$, meaning that the moment
turns by $-\mathbf q\cdot\mathbf R$ about the $z$ axis of the spins. The sign does
not matter for the energy here, because $E(\mathbf q) = E(-\mathbf q)$ without
spin-orbit coupling. It matters in the section about the Dzyaloshinskii-Moriya
energy. Neutron diffraction sees a spiral as magnetic satellites at
$\pm\mathbf q$ around the Bragg peaks.

Here we take a chain of hydrogen atoms along $z$, 5 bohr apart, with one atom per
cell, and the moment turns by a quarter turn per cell. We compute it with
`chain.get_scf()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

def hydrogen_chain(q3):
    return Calculator.from_keywords(
        lattice="tetragonal", a=12.0 * bohr, c=5.0 * bohr,
        atoms=[("H", (0, 0, 0), (0.6, 0, 0))], pseudos={"H": "H.pz-vbc.UPF"},
        pseudo_dir="tests/data/pseudo",
        ecut=25.0 * RY_TO_EV, kmesh=(1, 1, 4), nbands=6, smearing=0.10 * RY_TO_EV,
        spin="noncollinear",
        qe={"system": {"spiral_q(3)": q3, "nosym": True},
            "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.3}})

chain = hydrogen_chain(0.25)
scf = chain.get_scf()
print(f"q = {chain.system.spiral_q}, E = {scf.total_energy:.8f} Ry")
print(f"|m| = {np.linalg.norm(scf.magnetization_vector):.4f} mu_B per cell")
```

```
q = (0.0, 0.0, 0.25), E = -0.95474611 Ry
|m| = 0.5397 mu_B per cell
```

In the turning frame this is a normal SCF. The moment of the cell depends on the
frame, so only the energy and the size of the moment are physical. The starting
moment of the atom is along $x$, which is across the rotation axis $z$.

You set the wavevector with `spiral_q(1:3)` in `&system`, in crystal units of the
reciprocal lattice vectors (`vqlss` in Elk). With `Calculator.from_keywords` it
goes in the `qe` dictionary, as above, because it has no keyword of its own.
`pw.x` has no spin spiral.

## E(q) and its slope

Let us now compute the energy as a function of $\mathbf q$. This is the curve of
the right panel of the sketch, now from first principles. We do this with
`get_spiral_scan(wavevectors)`, which runs one SCF for each $\mathbf q$. The curve
$E(\mathbf q)$ is the frozen-magnon dispersion. Its shape near $\mathbf q = 0$
gives the spin stiffness, and a fit of a Heisenberg model to it gives the exchange
constants $J_{ij}$. With `gradients=True` the scan also computes $dE/d\mathbf q$
at each point, by automatic differentiation at fixed wavefunctions, as we do for a
force.

![E(q) of the hydrogen chain from the energies and from the slope, and the size of the moment.](img/spirals_eq.png#only-light)
![E(q) of the hydrogen chain from the energies and from the slope, and the size of the moment.](img/spirals_eq-dark.png#only-dark)

In the left panel we see $E(q)$ for 21 wavevectors along the chain. The points are
the energies of the SCF runs, and the line is the integral of the slope $dE/dq$
along the scan. Both fall to $-2.73$ mRy at the zone boundary, $q = 1/2$, so the
ground state of the chain is the antiferromagnet. The two agree to 0.12 mRy. The
points are not monotonic at small $q$, while the integral is. The reason is that
the plane-wave basis is built again at each $q$, so each energy has a small step
whenever a plane wave crosses the cutoff. The slope is taken in a fixed basis and
has no such steps. The right panel shows why the curve is flat at small $q$: below
$q \approx 0.1$ the chain has no moment at all. A slow spiral costs more than the
polarization gains, so the SCF finds the nonmagnetic state there. So this chain is
not the spin model of the first section. A Heisenberg model keeps the size of the
moment fixed, and here the moment changes along the curve.

??? example "Code of this figure (docs/figures/spirals_eq/)"

    ```python title="compute.py"
    --8<-- "spirals_eq/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "spirals_eq/plot.py"
    ```

## Relaxing the wavevector

We now find the best wavevector directly. The wavevector is a coordinate like an
atomic position, so `get_spiral_relaxation()` walks downhill on $dE/d\mathbf q$
with the BFGS method, as a relaxation does with the forces. `free` says which
components of $\mathbf q$ can move. Here we start the chain at $q_3 = 0.30$:

```python
start = hydrogen_chain(0.30)
relaxed = start.get_spiral_relaxation(free=(0, 0, 1))
for step in relaxed.steps:
    print(f"q3 = {step.wavevector[2]:.5f}   E = {step.total_energy:.8f} Ry   "
          f"|dE/dq| = {step.max_gradient:.1e}")
```

```
q3 = 0.30000   E = -0.95523772 Ry   |dE/dq| = 4.5e-03
q3 = 0.34463   E = -0.95574323 Ry   |dE/dq| = 4.4e-03
q3 = 0.39372   E = -0.95620503 Ry   |dE/dq| = 3.5e-03
q3 = 0.46736   E = -0.95665809 Ry   |dE/dq| = 1.2e-03
q3 = 0.50659   E = -0.95677762 Ry   |dE/dq| = 2.6e-04
q3 = 0.49987   E = -0.95677964 Ry   |dE/dq| = 5.1e-06
```

The relaxation finds $q_3 = 1/2$ in six SCF runs, while the scan above needed 21.
For an incommensurate helimagnet, the relaxed $\mathbf q$ is the pitch of the
spiral, which no supercell can give. The slope is zero at $q = 0$ and at the zone
boundary by symmetry, because $E(\mathbf q) = E(-\mathbf q)$.

## A scan that walks, and the frozen landscape

Can a converged spiral at one $\mathbf q$ tell us the energy at the next one? We
now carry a converged state to a new wavevector, with the moment of each atom held
rigid. This is the frozen-magnon picture: the moments turn as rigid arrows, and
nothing inside an atom changes. The carried state is a good start for the SCF at
the new $\mathbf q$, and it also gives an energy of its own after one iteration.

The state of a spiral has two kinds of parts. The density is kept in the frame that
turns with $\mathbf q$. Near an atom whose moment is rigid in the laboratory, the
transverse part is $m'_+ \propto e^{i\mathbf q\cdot(\mathbf r-\boldsymbol\tau_a)}$, so
a new $\mathbf q'$ turns it by $e^{i(\mathbf q'-\mathbf q)\cdot(\mathbf r-\boldsymbol\tau_a)}$
around each atom. The occupations of the projectors, `becsum`, and the DFT+U
occupation matrix `ns` are the laboratory values at the atom. Their transverse part
takes only the phase $e^{-i(\mathbf q'-\mathbf q)\cdot\boldsymbol\tau_a}$ of the atom
position. If we copy them without this phase, the moment of the density and the
moment of `ns` no longer point the same way, and the energy then depends on where
the origin of the cell is.

The code does this when a run starts from another spiral, with
`get_scf(starting_from=result)`. `get_spiral_scan(wavevectors, warm_start=True)` uses
it at every point: each point starts from the carried state of the point before.
`get_frozen_spiral_landscape(wavevectors)` takes the cached ground state, carries it
to each wavevector and runs one iteration there. Its energy is the
Harris-Foulkes energy of the carried state, which is right to second order in how
far that state is from the converged one. We take the hydrogen chain with its atom
at a general position and a $U$ of 3 eV on the 1s shell, which keeps a moment of
about 0.95 $\mu_B$ at every $\mathbf q$:

```python
def chain_with_u(q3):
    return Calculator.from_keywords(
        lattice="tetragonal", a=12.0 * bohr, c=5.0 * bohr,
        atoms=[("H", (0.1, 0.05, 0.3), (0.6, 0, 0))], pseudos={"H": "H.pz-vbc.UPF"},
        pseudo_dir="tests/data/pseudo",
        ecut=12.0 * RY_TO_EV, kmesh=(1, 1, 4), nbands=6, smearing=0.10 * RY_TO_EV,
        spin="noncollinear",
        hubbard={"U": {"H-1s": 3.0}}, hubbard_projectors="ortho-atomic",
        qe={"system": {"spiral_q(3)": q3, "nosym": True},
            "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.3}})

chain = chain_with_u(0.25)
qs = [(0.0, 0.0, q) for q in (0.25, 0.28, 0.31, 0.34)]
cold = chain.get_spiral_scan(qs)
warm = chain.get_spiral_scan(qs, warm_start=True)
frozen = chain.get_frozen_spiral_landscape(qs)
print("q3     cold it  warm it  ns moved   E_warm - E_cold   E(q) - E(0.25)   frozen")
for i, q in enumerate(qs):
    moved = warm.ns_distances[i]
    moved = "   -    " if moved is None else f"{moved[0]:.1e}"
    print(f"{q[2]:.2f}   {cold.iterations[i]:5d}   {warm.iterations[i]:6d}   {moved}   "
          f"{warm.energies[i] - cold.energies[i]:+.1e} Ry       "
          f"{cold.relative[i]:+.3f} mRy     {frozen.relative[i]:+.3f} mRy")
```

```
q3     cold it  warm it  ns moved   E_warm - E_cold   E(q) - E(0.25)   frozen
0.25       9        9      -       +0.0e+00 Ry       +0.000 mRy     -0.000 mRy
0.28       9        6   2.0e-03   -6.6e-12 Ry       -0.530 mRy     -0.520 mRy
0.31       9        6   1.8e-03   -3.0e-13 Ry       -1.157 mRy     -1.122 mRy
0.34       9        6   1.7e-03   -3.3e-12 Ry       -1.711 mRy     -1.640 mRy
```

The walk gives the energies of the cold scan to $7\times10^{-12}$ Ry, inside the stop
of `conv_thr`, with 6 iterations per point instead of 9. Most of this gain comes
from starting at a converged state at all. A copy of the old state also takes 6 or 7
iterations here, but the estimated error of its first density, `dr2`, is 60 times
larger than that of the carried one. `ns_distances` says how far `ns` moved from the carried start, about
$2\times10^{-3}$ here. A run that leaves its solution moves `ns` by a fraction of an
electron, so this number tells you if the walk stayed on one solution.

The last two columns compare the frozen energies with the converged ones. Most of
$E(\mathbf q) - E(0.25)$ is the slope, and the frozen energy has the slope right for
any start, because the Harris-Foulkes energy is stationary. What the rigid moments
change is the curvature, the spin stiffness. On this chain the frozen curvature is
1.45 to 1.49 times the converged one, measured around $q = 0.31$. The excess is
$D \approx 0.009$ Ry per (reciprocal lattice unit)$^2$, and $D$ is the number to
compare, because the ratio divides by a converged curvature that is small near an
inflection of $E(\mathbf q)$. Where does the excess come from? The frozen state keeps
the lengths and the charge of the state it starts from, while the length of the
converged moment, $\int|\mathbf m|$, goes from 0.957 to 0.915 $\mu_B$ between
$q = 0.25$ and $0.43$. We split the excess point by point: 95 to 99 per cent of it is
in these frozen lengths, and 2 to 5 per cent in the directions that the transport
lays. So the excess is the rigid moment of the frozen-magnon picture, and not a
defect of the transport. With the state copied
instead of carried, the curvature comes out 9 times too large for this position of the
atom, and the error depends on where the atom sits in the cell. So the frozen landscape
is a quick estimate of the stiffness of a magnet with rigid moments, and a full scan is
the answer when the moment changes with $\mathbf q$.

## Two magnetic sublattices

A lattice with two magnetic atoms in the cell has a second coordinate besides
$\mathbf q$. This is the angle $\phi$ between the two sublattices in the home
cell. In the code the moment turns as $e^{-i\mathbf q\cdot\mathbf r}$, so atom
$i$ at $\boldsymbol\tau_i$ in the cell $\mathbf R$ points at the angle
$\theta_i(\mathbf R) = \phi_i - 2\pi\,\mathbf q\cdot(\mathbf R + \boldsymbol\tau_i)$.
Here $\phi_i$ is the angle in the frame that turns with $\mathbf q$, the one that
`angle2` and `scf.site_moments` give, with $\phi_i = 0$ on sublattice A and $\phi$ on
sublattice B. A Heisenberg model gives

$$
E(\mathbf q, \phi) = E_0 - \sum_s J_s \sum_{(i,j,\mathbf R)\in s}
\cos\big(\theta_j(\mathbf R) - \theta_i(\mathbf 0)\big),
$$

meaning that a bond inside one sublattice sees only $\mathbf q$, and a bond
between the two sees $\phi$ as well. `sublattice_exchange` in
`defuqumat.workflows.spiral` fits the $J_s$ to a set of runs. You give one bond
$(i, j, \mathbf R)$ for each shell, and the code finds the other bonds of the
shell with the space group. Here we check it on diamond with two couplings we
chose, $J_1 = 4$ mRy between the sublattices and $J_2 = -1$ mRy inside them. The
energies come from the model and not from an SCF, so the calculator gives only the
cell and the positions of the atoms:

```python
import itertools
from defuqumat.workflows.spiral import sublattice_exchange

diamond = Calculator.from_keywords(
    lattice="fcc", a=3.567, atoms=[("C", (0, 0, 0)), ("C", (0.25, 0.25, 0.25))],
    pseudos={"C": "C.pz-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=476.0, ecutrho=3808.0, kmesh=(4, 4, 4))
cell, structure = diamond.system.cell, diamond.system.structure
tau = np.asarray(structure.positions_crystal(cell))
at = np.asarray(cell.at) / cell.alat          # the lattice vectors, in units of a

def model_energy(q, phi):
    """J1 = 4 mRy between the sublattices, J2 = -1 mRy inside them, in Ry."""
    energy = 0.0
    for i, j in itertools.product(range(2), repeat=2):
        for R in itertools.product(range(-2, 3), repeat=3):
            length = np.linalg.norm((tau[j] + R - tau[i]) @ at)
            J = {0.433: 4e-3, 0.707: -1e-3}.get(round(length, 3), 0.0)
            turn = phi * (j - i) - 2 * np.pi * q @ (R + tau[j] - tau[i])
            energy -= 0.5 * J * np.cos(turn)          # the loop finds each pair twice
    return energy

rng = np.random.default_rng(0)
q = rng.uniform(-0.5, 0.5, size=(30, 3))
phi = rng.uniform(0.0, 2 * np.pi, size=30)
energy = np.array([model_energy(*point) for point in zip(q, phi)])

fit = sublattice_exchange(q, phi, energy, cell, structure,
                          shells=[(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0))],
                          sublattice=[0, 1])
print("bonds per shell", [len(star) for star in fit.bonds])
print("J (mRy)", np.round(fit.couplings * 1e3, 6), "residual", f"{fit.residual:.1e}")
```

```
bonds per shell [4, 12]
J (mRy) [ 4. -1.] residual 2.4e-18
```

The first shell has the four bonds of each carbon to its neighbours. The second
has six bonds from each sublattice, twelve in all, because an inversion with a
translation swaps the two sublattices, so their bonds have one $J$. With two
species labels for the two sites no operation swaps them, and the two
sublattices get a shell each. The $J$ are in Ry for unit vectors, so the lengths
of the moments are inside them. The relative angle itself can be relaxed with
`calc.get_relaxed_sublattice_angle()`, see the page on magnetism.

??? note "If your angle is per cell and not in the turning frame"

    If your angle is per cell instead, without the turn across the cell, you pass
    `frame="cell"`. The two differ by
    $2\pi\,\mathbf q\cdot(\boldsymbol\tau_B - \boldsymbol\tau_A)$, so at the
    zone boundary a phase of 60 degrees in the turning frame can be the
    ferromagnet of the cell.

## The Dzyaloshinskii-Moriya energy

Let us now ask what tells a spiral from its mirror image. Without spin-orbit
coupling the spirals at $\mathbf q$ and at $-\mathbf q$ have the same energy. With
spin-orbit coupling, in a crystal without inversion, they do not. The simplest
picture has three atoms. These are two moments $\mathbf S_i$ and $\mathbf S_j$,
and a heavy atom beside the bond between them. An electron that hops from one
moment to the other through the heavy atom feels its spin-orbit coupling, and
this adds a term to the energy of the pair:

$$
E = \mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j) ,
$$

meaning that the energy depends on the sense in which the moment turns from $i$
to $j$, and not only on the angle between the two. The plane of the three atoms
is a mirror plane, and a mirror plane that contains the bond forces
$\mathbf D_{ij}$ to be normal to it. Symmetry does not fix the sign of
$\mathbf D_{ij}$. The sign depends on the material.

![Sketch: the Dzyaloshinskii-Moriya vector of a bond with a heavy atom beside it, and the two cycloids of opposite sense.](img/spirals_sketch_dm.png#only-light)
![Sketch: the Dzyaloshinskii-Moriya vector of a bond with a heavy atom beside it, and the two cycloids of opposite sense.](img/spirals_sketch_dm-dark.png#only-dark)

In the right panel the two cycloids turn in the plane of the triangle by the same
angle $\theta$ per bond, in opposite senses. For the upper one
$\mathbf S_i\times\mathbf S_j$ points into the page, and for the lower one it
points toward the reader. So their energies differ by $2D\sin\theta$ per bond,
and the sign of $\mathbf D_{ij}$ says which one is lower. A helix that turns about
the bond has $\mathbf S_i\times\mathbf S_j$ along the bond, which is normal to
$\mathbf D_{ij}$, so it does not feel this term.

??? example "Code of this figure (docs/figures/spirals_sketch_dm/)"

    ```python title="plot.py"
    --8<-- "spirals_sketch_dm/plot.py"
    ```

This energy difference is the Dzyaloshinskii-Moriya energy. It selects one sense
of rotation in a chiral magnet, and spin-polarized STM sees it in the images of
skyrmions and cycloids. Spin-orbit coupling breaks the generalized Bloch theorem,
so the code adds it to first order on top of the spiral computed without it. The
first-order energy is linear in the axis $\hat{\mathbf n}$ that the spins turn
about:

$$
E_1 = \hat{\mathbf n}\cdot\mathbf V(\mathbf q) .
$$

In the spin model above, with one moment per cell, the moment turns by
$-\mathbf q\cdot\mathbf a$ about $\hat{\mathbf n}$ along a bond $\mathbf a$. Then
$\mathbf S_0\times\mathbf S_{\mathbf a} = -\hat{\mathbf n}\sin(\mathbf q\cdot\mathbf a)$,
and the sum over the bonds of one cell gives
$\mathbf V(\mathbf q) = -\sum_{\mathbf a}\mathbf D_{\mathbf a}\sin(\mathbf q\cdot\mathbf a)$,
with each pair counted once. So $\mathbf V$ is odd in $\mathbf q$, and it is the sum of the
Dzyaloshinskii-Moriya vectors of the bonds, each with the sine of the angle that
the moment turns along it.

We run the spiral on fully relativistic datasets with `soc_scale = 0`. Here we take
a nickel chain with an iodine atom beside each Ni-Ni bond, which breaks inversion.
We compute $\mathbf V$ with `nii.get_spiral_spin_orbit_energy()`:

```python
nii = Calculator.from_keywords(
    lattice="orthorhombic", a=13.0 * bohr, b=12.0 * bohr, c=4.4 * bohr,
    coordinates="angstrom",
    atoms=[("Ni", (4.3 * bohr, 6.0 * bohr, 0.0)),
           ("I", (8.7 * bohr, 6.0 * bohr, 2.2 * bohr))],
    pseudos={"Ni": "Ni.rel-pbe-nc-dojo.UPF", "I": "I.rel-pbe-nc-dojo.UPF"},
    pseudo_dir="tests/data/pseudo",
    ecut=34.0 * RY_TO_EV, kmesh=(1, 1, 8), nbands=34,
    smearing=0.03 * RY_TO_EV, smearing_type="mv", spin_orbit=True,
    qe={"system": {"soc_scale": 0.0, "spiral_q(3)": 0.25, "nosym": True,
                   "starting_magnetization(1)": 0.5, "angle1(1)": 90.0},
        "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.3}})
first = nii.get_spiral_spin_orbit_energy()
print(f"V(q) = {np.round(first.vector_mev, 5)} meV per cell")
for axis in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
    print(f"axis {axis}: {first.energy_mev(axis):+.5f} meV")
```

```
V(q) = [ 0.     -1.4035 -0.    ] meV per cell
axis (1, 0, 0): +0.00000 meV
axis (0, 1, 0): -1.40350 meV
axis (0, 0, 1): -0.00000 meV
```

We see that $\mathbf V$ points along $y$, the normal to the plane of the atoms, so
only a cycloid that turns in that plane feels the coupling at first order. The
mirror in the plane of the atoms forces this. A run at $-\mathbf q$ gives the
opposite sign, so all of $E_1$ is chirality. The sketch above is drawn with the
axes of this cell. The chain is along $z$, the iodine atom is on the $+x$ side,
and $y$ points toward the reader. The axis $+y$ at $q_3 = +1/4$ is the upper
cycloid of the sketch, and its energy is negative, so in this cell the upper
cycloid is the lower one in energy. This cell has a low cutoff and eight
k-points, so this number is far from converged. It is a sum of contributions of
both signs over the k-points, so it moves a lot with the cutoff and with the mesh.
It also depends on the gradient correction of the noncollinear GGA. The default,
`noncollinear_gga = 'grad_m'`, gives the $-1.4035$ meV above, and the older
`noncollinear_gga = 'kubler'` gives $-1.219$ meV on the same cell.

## A real spiral: NiI$_2$

The chains above are the simplest cells that show each effect. NiI$_2$ is the
real material of this page. It is a layered insulator, and in each layer the
nickel atoms form a triangular lattice. In the bulk the moments form a spiral
below about 60 K, with an in-plane wavevector of about 0.14 reciprocal lattice
units, and the spiral creates an electric polarization. So the question for a
calculation is where the minimum of $E(\mathbf q)$ is in the hexagonal Brillouin
zone, and how deep it is below the ferromagnet at $\Gamma$ and below the
antiferromagnet at M.

The calculation is set up in
[`calculations/nii2-spiral/`](https://github.com/joselado/defuqumat/tree/master/calculations/nii2-spiral).
It is one layer of NiI$_2$ with norm-conserving PBE datasets, a cutoff of 80 Ry
and a $9\times9\times1$ k-mesh. It computes $E(\mathbf q)$ and $dE/d\mathbf q$ at
20 wavevectors along M, K, $\Gamma$, M, with one job for each wavevector, so it
is a run for a cluster. Its results are not in the repository yet, so we do not
show a figure here.

## What a frozen spiral leaves out

A spiral of this page is static, and it has one wavevector. So three things are
outside it. The first one is the dynamics. $E(\mathbf q)$ gives the energy of a
magnon only where the size of the moment does not change with $\mathbf q$, and
the hydrogen chain above shows a case where it changes. The second one is
spin-orbit coupling beyond first order. The first order is odd in
$\mathbf q$ and gives the sense of rotation. The part that is even in
$\mathbf q$, the anisotropy of a spiral, starts at second order, and we do not
compute it. The third one is a texture with more than one wavevector, for
example a lattice of skyrmions or a conical state in a field. Also the exchange
constants of a correlated insulator depend on the value of $U$, so a
$\mathbf q$ computed with DFT+U is as good as the choice of $U$.

## The gradient correction of a turning moment

We now ask what a gradient functional such as PBE does with a moment that turns.
The answer of `pw.x`, which is `noncollinear_gga = 'kubler'` here, is to evaluate the
collinear functional on $(n\pm|\mathbf m|)/2$. On a spiral $|\mathbf m|$ has a kink
at every node of $\mathbf m$, so its gradient diverges there and the SCF needs many
iterations. With `noncollinear_gga = 'grad_m'` in `&system`, the default for every
noncollinear magnetic run with a gradient or meta-GGA functional, we build exchange
from the gradients of the components of $\mathbf m$ instead, meaning that it is the
collinear exchange wherever $\nabla\mathbf m$ is parallel to $\mathbf m$ and it is
smooth where $\mathbf m$ vanishes. On a spiral this gradient carries $\mathbf q$, so
it also enters $dE/d\mathbf q$. The two choices are one functional on a collinear
state and differ on a canted or spiral one, so when you compare such a state with
`pw.x` or Elk you set `noncollinear_gga = 'kubler'`.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **No spin-orbit coupling in the SCF.** A spiral with spin-orbit coupling
      switched on gives an error, because the coupling breaks the generalized
      Bloch theorem, and Elk refuses this too. At `soc_scale = 0` a fully
      relativistic dataset is allowed, and the coupling enters to first order.
    - **Starting moments off the rotation axis.** A spiral needs starting moments
      off the rotation axis $z$, because a moment along $z$ does not turn and the
      run would converge to the ferromagnet. So you set `angle1` or give the
      moments a transverse part.
    - **When you need `nosym`.** A spiral uses symmetry, but some runs still need
      `nosym`: an ultrasoft or PAW dataset, DFT+U, a fully relativistic dataset,
      and an SCF on an explicit list of k-points. A band structure along a path
      works after an SCF with symmetry, because the path is solved with `nosym`.
      A change of $\mathbf q$ also needs `nosym`, so $dE/d\mathbf q$, the
      relaxation of $\mathbf q$ and the scan need it too.
    - **The projected density of states is along the local moment.** It works
      for a spiral, with norm-conserving, ultrasoft and PAW datasets. By default
      each atom is resolved along its own moment, which shows the exchange
      splitting. This default differs from `projwfc.x` on the supercell and from
      Elk, which both give the up and down curves along the rotation axis $z$.
      You get those with `spin_axis="z"`, and on a flat spiral the two curves
      are almost equal.
    - **No magnons of a spiral.** A spin spiral has no orbital magnetization and
      no magnons in the code.
    - **The frozen landscape holds the moments rigid.** It gets the slope of
      $E(\mathbf q)$ right, and the curvature only as far as the moments are
      rigid: 1.45 to 1.49 times the converged curvature on the hydrogen chain
      with a $U$, and 1.2 to 1.3 times without the $U$. The excess is in the
      frozen lengths of the moments.
    - **Two overlapping atoms are turned by one factor.** The density is
      multiplied by one factor $F$, which cannot give two overlapping tails two
      different phases. Near $\mathbf q = 1/2$, where neighbours point opposite
      ways, the excess of the frozen curvature is almost all in the directions,
      and it grows with the width of the atomic weights.

??? note "All the limits of a spiral, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The SCF of a spiral**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Spin-orbit coupling switched on | Error | The coupling breaks the generalized Bloch theorem. Elk refuses this too. |
    | A fully relativistic dataset at `soc_scale = 0` | Works | It needs `nosym`. |
    | Symmetry | Works | The code keeps the operations that leave $\mathbf q$ unchanged and that map the moment of each atom onto the moment of its image. It reduces the k-mesh with them, without time reversal. The energy, the moments, the forces, the stress and the density of states are then the same as with `nosym`. |
    | Symmetry with an ultrasoft or PAW dataset, DFT+U, a fully relativistic dataset or an explicit list of k-points in the SCF | Needs `nosym` | |
    | The bands and the fat bands along a path after an SCF with symmetry, `get_bands()` and `get_band_projections()` | Works | A path is never reduced, so the code solves it with `nosym` at the converged density. The result is the same as after an SCF with `nosym`. In a few cells `nosym` changes the FFT box, because the box follows the fractional translations of the group. Then the code gives an error, and you run the SCF with `nosym`. |
    | A change of $\mathbf q$: $dE/d\mathbf q$, the relaxation of $\mathbf q$, the scan | Needs `nosym` | |
    | Starting moments along the rotation axis $z$ | Do not use | A moment along $z$ does not turn, and the run would converge to the ferromagnet. Set `angle1` or give the moments a transverse part. |
    | The sphere of the spiral does not fit in the FFT box | Works | The box is made one size larger along that axis. The energy then changes a little, because the grid is finer. |
    | A box that you give yourself, or a $\mathbf q$ that you change on a frozen basis, when the sphere does not fit | Error | |
    | `get_scf(starting_from=result)` from a spiral at another $\mathbf q$ | Works, the state is carried with rigid moments | The transverse density is turned around each atom, and `becsum` and `ns` take the phase of the atom position. The wavefunctions and the kinetic energy density of a meta-GGA are not carried. At the same $\mathbf q$ nothing changes. |
    | `get_spiral_scan(wavevectors, warm_start=True)` | Works | Each point starts from the carried state of the point before, so the order of `wavevectors` is the order of the walk. A starting state passed as well gives an error. |
    | `get_frozen_spiral_landscape(wavevectors)` | Works | One iteration at each wavevector, at `diago_thr_init = 1e-10`. The energy is the Harris-Foulkes energy of the carried state. |
    | `get_frozen_spiral_landscape` after a run under a field or with a constrained moment | Error | The energy of the field is not in the total, so one iteration is right only to first order. Converge the state without it. |
    | `get_frozen_spiral_landscape` with `mixing_mode='robust'` | Error | Its last rung mixes the Hamiltonian and has no Harris-Foulkes term. |
    | `get_spiral_scan(wavevectors, checkpoint_dir=...)` | Works, one folder for each wavevector | Each point writes to `scan-spiral-<digest>/q_0_0_0.25` under the directory. The digest holds the input, the list of wavevectors in its order and `warm_start`, because in a warm walk the order can decide which solution a point reaches. The same command again continues each finished point from its converged state, in one iteration on the hydrogen chain at 16 and 25 Ry and in two at 12 Ry. Another list, order or walk starts again in another folder. A cold scan is cold: each point starts from its own atoms, and no longer from the file of the point before. The same holds with the automatic checkpoint. |
    | A checkpoint at another $\mathbf q$, given by hand to `get_scf(checkpoint_dir=...)` | Works, as a starting state | A checkpoint records its $\mathbf q$. A file of another $\mathbf q$ is not a resume: its state is carried with rigid moments, and its iteration count and mixer history are not taken. A file written before the code recorded $\mathbf q$ is read as a resume, as before. |

    **Mixing and solvers**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `mixing_space = 'g'` on a magnetic spiral | Works | The transverse magnetization is mixed on the sphere displaced by $\mathbf q$, so nothing is cut. It gives the same result as `'r'`. |
    | The Newton solver, `scf_solver='newton-krylov'` | Works | It finds the same state as mixing. |
    | The Newton solver on a norm-conserving spiral with a Hubbard $U$ | Works | It keeps the real and the imaginary part of the complex occupation matrix, as the mixing loop does. A spiral with a $U$ can have more than one self-consistent state, and then the two solvers can find different ones. So if you run both solvers, compare their energies. |
    | The Newton solver on a spiral with a Hubbard $U$ on an ultrasoft or PAW dataset, on a spiral with a meta-GGA, or on a spiral under a magnetic field or a constrained moment | Error | We have not checked these cases. |
    | The `"jvp": "sternheimer"` Jacobian of the Newton solver | Error | |

    **Functionals and DFT+U**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A meta-GGA on a norm-conserving dataset with `noncollinear_gga = 'kubler'` | Works | Each spinor component gives its kinetic energy density on its own sphere. |
    | A meta-GGA under `'grad_m'`, the default, or on a PAW dataset | Error | |
    | DFT+U, also on an ultrasoft or PAW dataset | Works | The Hubbard projector of each spinor component is built on its own sphere. On an ultrasoft or PAW dataset the projector contains the overlap $S$, and $S$ is also taken on the sphere of each component. |
    | An explicit `noncollinear_gga = 'grad_m'` on a collinear or unpolarized run, or with a local functional such as LDA | Error | These runs have nothing for it to change. They keep `'kubler'` by default. |
    | A `nosource` run | Keeps `'kubler'` by default | `'grad_m'` works there if you ask for it. |

    **The slope $dE/d\mathbf q$, the relaxation of $\mathbf q$ and the scan with `gradients=True`**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Under a magnetic field or a constrained moment | Error | The energy of the field is not part of the total energy. |
    | With a potential-only meta-GGA (`tb09`, `bj06`) or under `nosource` | Error | There the SCF does not minimise any energy. |
    | With DFT+U | Works | The Hubbard projectors move with $\mathbf q$, and the Hubbard energy is part of the energy we differentiate. |
    | On large cells above `DEFUQUMAT_AUG_MAX_BYTES` | Works | There the augmentation charge is kept as a radial table. |

    **Forces, stress and relaxations**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The forces and the stress, on norm-conserving, ultrasoft and PAW datasets, and with DFT+U | Works | A strain keeps `spiral_q` fixed in units of the reciprocal lattice vectors, so the spiral is strained as its supercell is. On an ultrasoft or PAW dataset the augmentation charge between the two spinor components is the displaced table $Q_{ij}(\mathbf G - \mathbf q)$, and it moves with the atoms and with the strain. |
    | A fully relativistic ultrasoft dataset at `soc_scale = 0` | Works | |
    | A fully relativistic PAW dataset | Error | We have not checked it. |
    | `norm-atomic` Hubbard projectors on a norm-conserving dataset | Works | These projectors depend on the choice of cell, also without a spiral and also in `pw.x`. So a spiral and its supercell are two different calculations, and the supercell cannot check them. |
    | The forces and the stress with `norm-atomic` projectors on an ultrasoft or PAW dataset | Error | There the normalisation of the projectors moves with every atom, and we have not checked it. |
    | A variable-cell relaxation | Works | It keeps `spiral_q` fixed in units of the reciprocal lattice vectors, and it keeps the plane waves of the starting cell, as for any crystal. |
    | `calc.with_positions(p)` | Works | The new calculator builds its own plane waves, and they are the same as before the move, because they depend on the cell, the k-points, $\mathbf q$ and the cutoffs only. If the old calculator has a converged SCF, its density is the starting guess. |
    | A relaxation of the positions alone, `get_relax()` | Runs | On the chain with two oxygen atoms it converged in 18 steps, but the two atoms bonded at 2.3 bohr and the moment went to zero. So the run ends as a nonmagnetic molecule, and we have no relaxed spiral to show. |
    | A `'kubler'` spiral compared with its supercell | Start the moments of the supercell along the spiral | With `'kubler'` a spiral always uses $\lvert\mathbf m\rvert$. A supercell whose starting moments are all parallel takes the sign of $\mathbf m$ along that direction instead, as `pw.x` does, and for a turning moment this is another functional. So you start the moments of the supercell along the spiral, with `angle1` and `angle2` per species or with a `STARTING_MOMENTS` card. |

    **States in host memory and k-point pools**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The forces and the stress with the states in host memory, which is the default on a GPU in memory mode, and with k-point pools | Works | The code goes through the k-points in chunks, and each k-point uses the plane waves and projectors of both of its spheres, $\mathbf k + \mathbf q/2$ and $\mathbf k - \mathbf q/2$. |
    | The states on the device | Works | A spiral still takes one pass over all k-points, as before. |
    | A spiral with `lelfield` and its states in host memory, the force | Error | |
    | The other quantities that go through the k-points in chunks, for example the responses | Error | Each gives the error at its own entry point. |

    **The first-order spin-orbit energy**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A norm-conserving fully relativistic dataset at `soc_scale = 0` | Works | This is what it needs. |
    | A scalar-relativistic dataset | Error | It has no coupling to switch on. |
    | An ultrasoft or PAW dataset | Error | The spin-orbit part of its augmentation charge on a spiral is not derived. |
    | A $\mathbf q$ in the reciprocal lattice | Error | That is a uniform magnet, and for a uniform magnet you call `get_first_order_soc()` instead. |
    | A spiral converged under a field or a constraint | Error | |
    | A spiral with DFT+U | Error | |
    | The bands in single precision, with `band_precision="single"` or `"mixed"` or with `DEFUQUMAT_BAND_PRECISION` | Error | This energy is a sum of terms of both signs, and we have not measured it in single precision. |

    **The Heisenberg fits**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `heisenberg_exchange` in `defuqumat.workflows.spiral`, the fit of a Heisenberg model to $E(\mathbf q)$, with a shell vector that is not a nonzero integer lattice vector in crystal coordinates | Error | |
    | `heisenberg_exchange` with two shells in the same star | Error | Their two $J$ would be one parameter, and the fit would be singular. |
    | `sublattice_exchange` with a bond that touches an atom marked `-1`, an atom with no moment | Error | |
    | `sublattice_exchange` with two shells in the same star | Error | |

    **Other quantities**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The projected density of states, `get_pdos()` | Works | Each spinor component is projected on the atomic orbitals of its own sphere, $\mathbf k + \mathbf q/2$ or $\mathbf k - \mathbf q/2$. On an ultrasoft or PAW dataset the overlap $S$ is also taken on that sphere. The result is the projected density of states of the supercell, for the atom of every cell. |
    | The spin axis of the projected density of states | `spin_axis="local"` by default, or `"z"` | The default resolves each atom along its own moment, which shows the exchange splitting. This differs from `projwfc.x` on the supercell and from Elk, which both resolve along the rotation axis $z$, and `spin_axis="z"` gives that. On a flat spiral the two curves along $z$ are equal when the moment has no $z$ part, so they say little. An atom with a moment below $10^{-3}$ electrons keeps $z$, with a warning. `pdos.spin_axes` holds the axis of each atom in the laboratory frame of the home cell, the frame of `get_angular_momenta()`. |
    | A fixed spin axis with a part across $z$ | Error | The moment turns from one cell to the next, so the weight along a fixed transverse axis is not the same in every cell. An axis along $+z$ or $-z$ works. |
    | The projected density of states with symmetry | Works | It is for a norm-conserving dataset without DFT+U, because the other cases need `nosym` for the SCF. It gives the same result as `nosym`. |
    | The projected density of states with a fully relativistic dataset at `soc_scale = 0` | Works, resolved by spin | Each shell has one radial function, the average of its $j = l + 1/2$ and $j = l - 1/2$ functions that DFT+U also uses. The curves are resolved by $l$, $m$ and spin. The weight of a state on an $\lvert l\,j\,m_j\rangle$ orbital is not the same in every cell of a spiral, so the code does not offer it. On an ultrasoft dataset this works too, because its overlap has no part that couples the two spins at `soc_scale = 0`. |
    | The weights along a band path, `get_band_projections()` | Works, also after an SCF with symmetry | The axis of each atom comes from the ground state, because a path has no occupations. Inside a degenerate multiplet only the sum over the bands is defined, as in `projwfc.x`. |
    | The files of `write_pdos` with `spin_axis="local"` | The columns of `projwfc.x`, with the axis in the header | The up and down columns are along the local axis and not along $z$. So the first line of each file names the axis of its atom, in the laboratory frame of the home cell. |
    | The density of states and the projected density of states by KPM, `get_kpm_dos()`, `get_kpm_pdos()` | Works, norm-conserving | The Chebyshev recursion runs on the two spheres of a spiral. The projected curves are along the moment of each atom by default, as for `get_pdos()`, and the axes are the ones `get_pdos()` takes from the SCF. The total DOS also runs with symmetry. An ultrasoft or PAW spiral gives an error. |
    | The local DOS and the conductivity by KPM, `get_kpm_ldos()`, `get_kpm_conductivity()` | Works, norm-conserving, with `nosym` | The point vector and the velocity are taken on the sphere of each spinor component. With symmetry they give an error, and so does the projected KPM density of states, because they need the whole grid of k-points. |
    | The spin-resolved KPM DOS, and the KPM unfolding | Error | The spin of a spiral is defined in the frame that turns with $\mathbf q$, and the two spheres are not aligned for it yet. The unfolding has no convention for the momentum of each component. |
    | The site angular momenta, `get_angular_momenta()` | Works | Also with an ultrasoft or PAW dataset, with symmetry and with the states in host memory. A fully relativistic ultrasoft or PAW dataset gives an error. |
    | The orbital magnetization | Not in the code | |
    | Magnons | Not in the code | |

??? note "What we checked, and the numbers"

    Most checks compare a spiral with the supercell that it repeats in. The
    oxygen chains are ultrasoft or PAW, and all our PAW checks use oxygen:
    `O.pz-kjpaw.UPF` on two cells and `O.pbe-kjpaw.UPF` on one. A silicon chain
    and an arsenic chain with PAW datasets did not keep a moment, so they could
    not check anything.

    | What we checked | Against | Agreement |
    |---|---|---|
    | `mixing_space = 'g'` on the ultrasoft oxygen chain at `conv_thr = 1e-13` | `mixing_space = 'r'` | The two energies differ by $1\times10^{-13}$ Ry. |
    | The FFT box made larger: the ultrasoft oxygen chain at `ecutrho = 240`, `q` equal to $\mathbf b_3/4$, where the box becomes (60, 60, 27) | The four-cell supercell | The energy agrees to $3\times10^{-10}$ Ry at `conv_thr = 1e-9` and to $4\times10^{-13}$ Ry at `conv_thr = 1e-11`. |
    | The Newton solver on `nii-chain-spiral.in` with $U$ = 4 eV | The mixing loop | From the atomic start the Newton solver finds a state 7.3 mRy lower than the one of mixing, with a smaller moment. Started from the state of mixing, it stays there to 7e-9 Ry. Both states stay when the mixing loop continues from them to `conv_thr = 1e-11`, so both are self-consistent. |
    | DFT+U: the energy of the oxygen chain with $U = 4$ eV on O-2p at $\mathbf q = \mathbf b_3/4$ | The four-cell supercell with the same $U$ | $1\times10^{-11}$ Ry for ultrasoft and $1.2\times10^{-10}$ Ry for PAW. |
    | $dE/d\mathbf q$ with DFT+U on a hydrogen chain with $U = 4$ eV | The slope of two converged energies at $q \pm 0.01$ | $4\times10^{-6}$ Ry. |
    | $dE/d\mathbf q$ with DFT+U on the ultrasoft oxygen chain with $U = 4$ eV | The slope of two converged energies | The difference falls as $\delta^2$, to $3\times10^{-7}$ Ry at $q \pm 0.0025$. |
    | $dE/d\mathbf q$ with DFT+U on PAW | The slope of two converged energies | It stops near $3\times10^{-6}$ Ry at `ecutrho = 200` and falls to $5\times10^{-7}$ at `ecutrho = 400`, so it is the dense grid, as for PAW without $U$. |
    | $dE/d\mathbf q$ with the augmentation charge kept as a radial table | The stored table | 4e-11 Ry per unit of $\mathbf q$. |
    | The forces and the stress on a chain with two oxygen atoms per cell at $\mathbf q = \mathbf b_3/4$, ultrasoft or PAW, LDA or PBE, with or without $U = 4$ eV on O-2p | The four-cell supercell, with both cells diagonalised at the same density | The force agrees to about $2\times10^{-8}$ Ry/bohr and the stress to $1\times10^{-9}$ Ry/bohr$^3$. |
    | Four more cases on a triclinic cell with three oxygen atoms at $\mathbf q = \mathbf b_3/3$: PAW with $U$ and $J$, ultrasoft `ortho-atomic` projectors with $U$ and $J$, the fully relativistic ultrasoft dataset with $U$, and PBE with `noncollinear_gga = 'kubler'` | Its three-cell supercell | The force agrees to about $1\times10^{-8}$ Ry/bohr and the stress to $5\times10^{-10}$ Ry/bohr$^3$. For the fully relativistic dataset with $U$ the force agrees to $4\times10^{-8}$, and to $1.5\times10^{-8}$ when both cells are diagonalised to $10^{-13}$ instead of $10^{-10}$. |
    | A `'kubler'` spiral on the oxygen cell | A supercell whose starting moments are all parallel | The levels of the two differ by $2\times10^{-3}$ Ry at the same density, because the two are different functionals. |
    | `norm-atomic` Hubbard projectors on a norm-conserving hydrogen chain, the force and the stress along the chain | The slope of two converged energies | This check replaces the supercell, which cannot check this case. We give no number for it. |
    | One step of a variable-cell relaxation | A new spiral run in a cell scaled by 1.02, with both cutoffs scaled so that the two runs have the same plane waves | The energy, the forces and the stress agree, apart from the Ewald sum, which differs by $4\times10^{-8}$ Ry on the oxygen chain. This is inside the tolerance of the Ewald sum itself. |
    | `calc.with_positions(p)` on the hydrogen chain with $U = 4$ eV | A new calculator at the same positions | The forces are the same to the last digit. With the density of the old SCF as the starting guess, the forces agree to $2\times10^{-6}$ Ry/bohr at `conv_thr = 1e-10`. |
    | The forces and the stress in chunks, on the chains with two atoms per cell, with norm-conserving, ultrasoft and PAW datasets and with DFT+U | One pass over all k-points | Round-off, about $10^{-15}$ Ry/bohr. |
    | Two k-point pools, on the hydrogen chain and on the ultrasoft oxygen chain, both with DFT+U | One process | Round-off too. We did not run a PAW spiral with pools. |
    | The projection of a spiral state on the orbitals of each atom, on random states of the hydrogen chain and of the oxygen chain with ultrasoft and PAW datasets at $\mathbf q = \mathbf b_3/4$ | The same state written in the four-cell supercell | The weight on every orbital agrees to $2\times10^{-16}$, of weights up to $6\times10^{-3}$. The orbitals of the other sphere, or the overlap $S$ left out, miss by half of the weight or more. |
    | The projected density of states of the oxygen chain, ultrasoft and PAW, along $z$ and along the local moment | The four-cell supercell at the same density | Each curve agrees to $2\times10^{-10}$ of its largest value. Along the local moment the majority and the minority curves differ by almost the whole curve. Along $z$ they differ by $10^{-3}$ of it, because the converged moment has a small $z$ part, about $10^{-4}$ of its size. |
    | The same on the NiI chain with fully relativistic datasets at `soc_scale = 0` | The four-cell supercell projected on the same averaged orbitals | $2\times10^{-9}$ of the largest curve. The $\lvert l\,j\,m_j\rangle$ curves of the supercell differ from one nickel atom to the next by 2.1 of 27.9 states/Ry, which is why a spiral does not offer them. Summed over each $j$ shell they differ by only $1.5\times10^{-3}$. |
    | The projected density of states with symmetry, on two zigzag hydrogen chains, an fcc silicon cell with a $p$ shell and a helix of three silicon atoms | The whole k-mesh at the same density | The weights agree to $5\times10^{-10}$ and the curves to $4\times10^{-9}$. A wrong rule for the spin misses by 35 to 100 per cent of the transverse weight. |
    | The KPM traces of a spiral on two hydrogen chains, one with a conical moment and a moment turned out of the $xz$ plane, and on a chain of two silicon atoms | The dense matrix of the spiral at the same density, diagonalised | The exact DOS moments agree to $1\times10^{-13}$ of 212 states. The moments of the projected curves along given axes agree to $3\times10^{-15}$ with the projections that `get_pdos()` makes, taken on the same states. We have not yet compared `get_kpm_pdos()` with `get_pdos()` after an SCF. The local DOS at a point agrees to $4\times10^{-16}$, and the conductivity moments to $2\times10^{-12}$ of $10^3$. Each wrong rule misses by about $10^{-2}$ or more. Before the code was written, we measured the DOS against the four-cell supercell to $2\times10^{-11}$ of 848 states. |
    | A spiral state carried from $q = 0.25$ to $0.31$ with rigid moments, on the hydrogen chain with $U = 3$ eV | The converged state at $0.31$ | The transverse density is $8\times10^{-3}$ of its norm away and `ns[1]` $3\times10^{-3}$. The copy is $4\times10^{-2}$ and $6\times10^{-2}$ away, and the conjugate phase twice that. |
    | `ns` carried on the oxygen chain with $U = 4$ eV on O-2p, two correlated atoms with `ortho-atomic` projectors | The state moved by a grid vector, one iteration | The moved state is self-consistent to $1\times10^{-10}$ Ry with the phase of the atom position, and $5\times10^{-2}$ Ry off with `ns` copied. |
    | The frozen energy at $q'$ under a common translation of the atoms, oxygen PAW chain with and without $U$ | The home cell | $1\times10^{-13}$ Ry and below. With the state copied, $2.5\times10^{-4}$ Ry, and $7.4\times10^{-3}$ Ry with $U$. |
    | The frozen energy of one H atom in a 12 bohr cube, $\lvert dq\rvert$ up to 0.25 | The converged energy at each $q'$ | $1.7\times10^{-6}$ Ry at 40 Ry. The copy is off by $1.25\times10^{-2}\,dq^2$ Ry, $8\times10^{-4}$ Ry at $dq = 0.25$. |
    | The frozen curvature on the hydrogen chain with $U = 3$ eV, at 12 and 40 Ry | The curvature from $dE/dq$ at the converged states | 1.45 to 1.49 times the converged one, an excess $D$ of 0.0065 to 0.0093 Ry per (r.l.u.)$^2$. The copy gives 9 to 12 times, $D$ = 0.17. Without the $U$, 1.2 to 1.3 ($D$ = 0.003 to 0.010), and the copy 1.7 to 1.9. 95 to 99 per cent of $D$ is in the frozen lengths with the $U$. |
    | The walking scan on the hydrogen chain with $U = 3$ eV, seven points, walked up and down | The cold scan, and a cold scan from another starting moment | All agree to $6\times10^{-12}$ Ry at `conv_thr = 1e-11`. |
    | The site angular momenta of the oxygen chain, ultrasoft and PAW | The four-cell supercell, turned onto each cell | $6\times10^{-11}$, of moments of 0.4 to 0.6. With symmetry, against the whole k-mesh: $2\times10^{-10}$, where the rule of a normal magnetic crystal misses by the whole moment. |

## Things to try

- **Stretch the hydrogen chain.** Change `c=5.0 * bohr` to `c=6.0 * bohr` in
  `hydrogen_chain` and run the scan of the figure again. Its call is in the
  folded `compute.py` under the figure. A longer bond makes the band narrower, so
  the moment should be more stable. Does the moment now survive below
  $q \approx 0.1$, and is the curve closer to the cosine of a Heisenberg chain?
- **Mirror the iodine atom.** Move the iodine atom of the nickel chain to the
  other side of the chain, from `8.7 * bohr` to `-0.1 * bohr` in $x$, and compute
  $\mathbf V$ again. The triangle of the sketch is now upside down. Which
  cycloid is lower now, and what does the mirror say about the sign of $V_y$?

The notebooks for this page are
[12, spin spirals](https://github.com/joselado/defuqumat/blob/master/notebooks/12_spin_spirals.ipynb),
[14, spiral relaxation](https://github.com/joselado/defuqumat/blob/master/notebooks/14_spiral_relaxation.ipynb),
[48, spiral chirality](https://github.com/joselado/defuqumat/blob/master/notebooks/48_spiral_chirality.ipynb)
and
[68, the frozen spiral landscape](https://github.com/joselado/defuqumat/blob/master/notebooks/68_frozen_spiral_landscape.ipynb).
