# From DFT to a spin model

Which spin model describes a magnet, and can we get its parameters from first
principles? In this page we write the Heisenberg model with an exchange
$J_{ij}$, an anisotropy $K$ and a Dzyaloshinskii-Moriya vector $\mathbf D_{ij}$.
This is the model that is fitted to the magnons that inelastic neutron
scattering measures, for example in EuO or in CrI$_3$. We say which calculation
of the other pages gives each parameter, we run them again on the cells of those
pages, and we say where the code has no route and where the mapping itself
fails.

| | In short |
|---|---|
| **What we compute** | The exchange $J_{ij}$ from the energy $E(\mathbf q)$ of spin spirals, the anisotropy $K$ from the energy against the direction of the moment, and the Dzyaloshinskii-Moriya vector from the first-order spin-orbit energy of a spiral |
| **What measures it** | Inelastic neutron scattering gives $J_{ij}$ from the magnon dispersion and $K$ from its gap. Torque magnetometry and ferromagnetic resonance give $K$. Neutron diffraction and spin-polarized STM give the pitch and the sense of a spiral, which depend on $\mathbf D$ and $J$. |
| **Where it appears** | Insulators with local moments (EuO, CrI$_3$, NiI$_2$), chiral magnets (MnSi), and with less accuracy band magnets (Fe, Ni) |
| **The calls** | `calc.get_spiral_scan(wavevectors)` with `heisenberg_exchange`, `scalar.get_anisotropy(spinor)`, `scalar.get_torque(spinor)`, `calc.get_spiral_spin_orbit_energy()`, `energy_mapping(states, ...)` for a model of spins and orbitals, `calc.get_exchange(num_wann, projections)` for $J_{ij}$ from one state, and `calc.get_magnon_dispersion(qpoints, frequencies)` as the check |

## Three terms for moments that only turn

Let us start from the assumption of every spin model. Each magnetic atom has a
moment of fixed length, and the only thing that it can do is turn. So the state
of the magnet is one unit vector $\mathbf e_i$ for each atom, and the energy is
a function of these vectors. The simplest function that has the three effects of
the last pages is:

$$
H = -\sum_{\langle ij\rangle} J_{ij}\,\mathbf e_i\cdot\mathbf e_j
    \;-\; K\sum_i (\mathbf e_i\cdot\hat{\mathbf n})^2
    \;+\; \sum_{\langle ij\rangle} \mathbf D_{ij}\cdot(\mathbf e_i\times\mathbf e_j) ,
$$

where each pair of atoms is counted once. The first term is the exchange, and it
depends only on the angle between two moments. For $J_{ij} > 0$ it wants them
parallel. The second term is the anisotropy, and it depends on the angle
between a moment and an axis $\hat{\mathbf n}$ of the crystal. The third term is
the Dzyaloshinskii-Moriya interaction, and it depends on the sense in which the
moment turns from $i$ to $j$. The vectors have unit length, so the lengths of
the moments are inside $J$, $K$ and $\mathbf D$, which are all energies. This is
the convention of the page about [spin spirals](spirals.md).

![Sketch: the three terms of the spin model, each as a picture of one or two moments.](img/spin-model_sketch_terms.png#only-light)
![Sketch: the three terms of the spin model, each as a picture of one or two moments.](img/spin-model_sketch_terms-dark.png#only-dark)

In the left panel the energy of the pair is $-J_{ij}\cos\theta$, whatever the
direction of the two moments in the crystal. In the middle panel the energy is
$K\sin^2\theta$ up to a constant, with $\theta$ the angle from the axis, so
$K > 0$ is an easy axis. In the right panel the moment turns clockwise from $i$
to $j$, so $\mathbf e_i\times\mathbf e_j$ points into the page. With
$\mathbf D_{ij}$ toward the reader this sense has the energy $-D\sin\theta$, and
the other sense has $+D\sin\theta$.

The first term has no spin-orbit coupling in it, and the other two come from
the coupling. In a 3d magnet $J$ is the largest of the three, and $K$ and
$\mathbf D$ are small corrections. They still decide what we see. The ratio of
$\mathbf D$ and $J$ sets the pitch of a chiral spiral. The ratio of $J$ and $K$
sets the width of a domain wall, which is of the order of $a\sqrt{J/K}$ for a
lattice constant $a$. And $K$ gives the magnon a gap at $\mathbf q = 0$.

??? example "Code of this figure (docs/figures/spin-model_sketch_terms/)"

    ```python title="plot.py"
    --8<-- "spin-model_sketch_terms/plot.py"
    ```

## Where a spin model is used

- **Insulators with local moments.** In EuO the moment is in the 4f shell, and
  a model with two exchange constants describes the measured magnons. In a layer
  of CrI$_3$ the exchange between the chromium moments is ferromagnetic, and the
  anisotropy from the iodine atoms is what lets the layer order. In NiI$_2$ the
  couplings to the first and to the third neighbours compete, and the result is
  a spiral.
- **Chiral magnets.** In MnSi the exchange is ferromagnetic and the crystal has
  no inversion centre. The Dzyaloshinskii-Moriya term turns the ferromagnet into
  a helix with a pitch of about 18 nm, many lattice constants, so $\mathbf D$ is
  much smaller than $J$ there.
- **Band magnets.** For iron and nickel the model is an approximation. The
  moment is carried by band electrons, the couplings reach many neighbours, and
  the size of the moment can change when the moments turn.

## From an energy landscape to the parameters

We now see how a calculation gives the parameters. We do not compute the
couplings one by one. We compute the energy of a family of states and we compare
it with the energy of the model for the same states. The simplest family is the
flat spiral, where the moment turns by the angle $-\mathbf q\cdot\mathbf R$ from
a cell to the cell at $\mathbf R$, about an axis $\hat{\mathbf n}$, as on the page
about spin spirals. For one
magnetic atom per cell the model gives:

$$
E(\mathbf q) = E(0) + \sum_{\mathbf R} J_{\mathbf R}\,[1 - \cos(\mathbf q\cdot\mathbf R)]
   - \hat{\mathbf n}\cdot\sum_{\mathbf R}\mathbf D_{\mathbf R}\sin(\mathbf q\cdot\mathbf R) ,
$$

where the sums count $\mathbf R$ and $-\mathbf R$ as one bond. So the part of
$E(\mathbf q)$ that is even in $\mathbf q$ is a Fourier series whose
coefficients are the $J$. The part that is odd in $\mathbf q$ gives
$\mathbf D$, with the signs of the page about spin spirals. The anisotropy does
not appear, because the spirals are computed without spin-orbit coupling. With
it, the average over a turn would add a constant. So the anisotropy comes from
the uniform magnet,
whose energy against the angle $\theta$ of the moment from the axis is
$K\sin^2\theta$.

![Sketch: the energy of a chain against the wavevector with its two exchange terms, the same with a Dzyaloshinskii-Moriya term, and the energy against the angle of the moment.](img/spin-model_sketch_landscape.png#only-light)
![Sketch: the energy of a chain against the wavevector with its two exchange terms, the same with a Dzyaloshinskii-Moriya term, and the energy against the angle of the moment.](img/spin-model_sketch_landscape-dark.png#only-dark)

The sketch is a chain with $J_2 = -0.15\,J_1$ and $D = 0.25\,J_1$. In the left
panel each point is one SCF of a spiral, and the curve is the sum of the two
cosines, so a fit of the points gives $J_1$ and $J_2$. In the middle panel the
Dzyaloshinskii-Moriya term makes the curve different for $q$ and $-q$. The
minimum moves away from $q = 0$, to $q \simeq D/(J_1 + 4J_2)$ for a small $D$.
In the sketch $D$ is not small, and the minimum is at about 0.5 rad, where the
formula gives 0.63 rad. This is the pitch of a chiral magnet. In the right panel the energy of the uniform magnet rises by
$K$ from the easy axis to the hard plane, and its slope at 45 degrees is also
$K$.

| Parameter | What we compute | The call | The page |
|---|---|---|---|
| $J_{ij}$ from one state | The force theorem on Wannier functions of the two spin channels | `calc.get_exchange(num_wann, projections)` | This page |
| $J_{ij}$ | $E(\mathbf q)$ of flat spirals without spin-orbit coupling, then a fit | `calc.get_spiral_scan(wavevectors)`, then `heisenberg_exchange` or `sublattice_exchange` of `defuqumat.workflows.spiral` | [Spin spirals](spirals.md) |
| $K$ | The energy against the direction of the moment, or its slope | `scalar.get_anisotropy(spinor)`, `scalar.get_torque(spinor)` | [Magnetic anisotropy](anisotropy.md) |
| $\mathbf D$ | The first-order spin-orbit energy of a spiral, $\hat{\mathbf n}\cdot\mathbf V(\mathbf q)$ | `calc.get_spiral_spin_orbit_energy()` | [Spin spirals](spirals.md) |
| The check | The magnon energies $\omega(\mathbf q)$ | `calc.get_magnon_dispersion(qpoints, frequencies)` | [Magnons](magnons.md) |

??? example "Code of this figure (docs/figures/spin-model_sketch_landscape/)"

    ```python title="plot.py"
    --8<-- "spin-model_sketch_landscape/plot.py"
    ```

## The exchange from E(q), and a chain where the mapping fails

Here we take the chain of hydrogen atoms of the page about spin spirals. We
compute $E(q)$ at 21 wavevectors with `chain.get_spiral_scan()`, and we fit two
shells of neighbours with `heisenberg_exchange`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.spiral import heisenberg_exchange

bohr = 0.529177210903          # angstrom
RY_TO_MEV = 1e3 * RY_TO_EV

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
q = np.linspace(0.0, 0.5, 21)
scan = chain.get_spiral_scan([[0.0, 0.0, x] for x in q], max_iterations=200)
moment = np.linalg.norm(scan.moments, axis=1)
J = heisenberg_exchange(scan, chain.system.cell, [[0, 0, 1], [0, 0, 2]])
m2 = np.mean(moment[moment > 0.0]) ** 2          # the fit divides by this
model = sum(m2 * J[n] * (1 - np.cos(2 * np.pi * q * (n + 1))) for n in range(2))
energy = scan.energies - scan.energies[0]
print(f"J1 = {m2 * J[0] * RY_TO_MEV:+.2f} meV, J2 = {m2 * J[1] * RY_TO_MEV:+.2f} meV")
print(f"depth of E(q) {energy.min() * RY_TO_MEV:.2f} meV, "
      f"largest miss of the fit {np.abs(model - energy).max() * RY_TO_MEV:.2f} meV")
print(f"moment from {moment.min():.3f} to {moment.max():.3f} mu_B")
```

```
J1 = -18.56 meV, J2 = +4.75 meV
depth of E(q) -37.25 meV, largest miss of the fit 1.36 meV
moment from 0.000 to 0.632 mu_B
```

The scan is the one of the figure of the page about spin spirals, and its depth
of $-37.25$ meV is $-2.74$ mRy, the last point of the figure on that page. The first shell is the vector
$(0, 0, 1)$ in crystal coordinates and the second is $(0, 0, 2)$. The fit gives
an antiferromagnetic $J_1$ and a smaller ferromagnetic $J_2$, and it misses the
curve by 1.36 meV at most.

The last line of the output says that these two numbers are not the parameters
of a spin model. The moment goes from zero to 0.632 $\mu_B$ along the scan.
Below $q \approx 0.1$ the chain has no moment at all, so $E(0)$ is the energy of
a nonmagnetic chain and not of a ferromagnet. A Heisenberg model keeps the
length of the moment fixed, and here most of the energy comes from the change of
the length. So before you trust a fit, read `scan.moments`. The fit is
meaningful when the moment changes by a few per cent along the scan and the miss
is small against the depth.

??? note "The conventions of the two fits"

    - `heisenberg_exchange(scan, cell, shells)` is for one magnetic atom per
      cell. A shell is one lattice vector in crystal coordinates, and the code
      adds the other vectors of its star. It fits
      $E(\mathbf q) - E(\mathbf q_0) = m^2\sum_s J_s\sum_{\mathbf R\in s}[1 - \cos(\mathbf q\cdot\mathbf R)]$,
      where $\mathbf q_0$ is the first point of the scan and $m$ is the mean of
      the moments of the scan. So the scan must start at $\mathbf q = 0$, and
      the $J$ of this page is $m^2 J_s$.
    - `sublattice_exchange` is for two sublattices, with the angle between them
      as a second coordinate. Its $J$ are for unit vectors, as on this page. It
      is shown on the page about spin spirals.

## The anisotropy and the Dzyaloshinskii-Moriya vector

For $K$ we take the cobalt of the page about
[magnetic anisotropy](anisotropy.md). There the free energy of the moment in
the plane is 0.5522 meV above the one along $c$, and the torque at 45 degrees
gives 0.5523 meV. So for that cell $K = 0.55$ meV per atom, with $c$ as the easy
axis. The fit of the curve of that page separates it into $K_1 = 0.539$ meV and
a small $K_2$.

For $\mathbf D$ we take the nickel chain with an iodine atom beside each bond,
again from the page about spin spirals. We compute the first-order spin-orbit
energy with `nii.get_spiral_spin_orbit_energy()`:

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
V = first.vector_mev
turn = 2 * np.pi * nii.system.spiral_q[2]        # q . a along the Ni-Ni bond
print(f"V(q) = {np.round(V, 5)} meV per cell")
print(f"D = -V / sin(q.a) = {np.round(-V / np.sin(turn), 4)} meV")
```

```
V(q) = [ 0.     -1.4035 -0.    ] meV per cell
D = -V / sin(q.a) = [-0.      1.4035  0.    ] meV
```

The spin model gives
$\mathbf V(\mathbf q) = -\sum_{\mathbf a}\mathbf D_{\mathbf a}\sin(\mathbf q\cdot\mathbf a)$.
At $q_3 = 1/4$ the moment turns by 90 degrees along the bond, so if only first
neighbours count, $\mathbf D = -\mathbf V$, which is 1.40 meV along $y$, the
normal to the plane of the atoms. One wavevector gives one combination only. At
this $q$ the second neighbours drop out, because their sine is zero, and the
third neighbours enter with the opposite sign. To separate the shells you need
$\mathbf V$ at several wavevectors, as for the $J$. As the page about spin
spirals says, this cell is far from converged, so the number shows the route and
not a material.

## The magnon as the check

Is the model that we fitted to static spirals also right for the dynamics? For a
Heisenberg model with one atom per cell and a moment of $M$ Bohr magnetons, the
energy of a magnon follows from the energy of the flat spiral:

$$
\hbar\omega(\mathbf q) = \frac{4}{M}\,[E(\mathbf q) - E(0)] ,
$$

meaning that the same $J$ give the spirals and the spin waves.

![Sketch: the precession frequencies of a simulated chain of moments lie on the curve from the energies of its frozen spirals.](img/spin-model_sketch_check.png#only-light)
![Sketch: the precession frequencies of a simulated chain of moments lie on the curve from the energies of its frozen spirals.](img/spin-model_sketch_check-dark.png#only-dark)

The sketch checks this formula on a chain with two couplings and
$M = 0.6\,\mu_B$. The line is $4[E(q) - E(0)]/M$. The points are the
frequencies of a chain of 24 moments that we let precess in time, and they are
on the line.

??? example "Code of this figure (docs/figures/spin-model_sketch_check/)"

    ```python title="plot.py"
    --8<-- "spin-model_sketch_check/plot.py"
    ```

For a real magnet the two sides of the formula are two different calculations,
a set of spirals and a response function, so their comparison is a test of the
model. No page computes both for one crystal yet. What we can do is to read the
magnon of nickel of the page about [magnons](magnons.md) with the model. With a
coupling $J_1$ between first neighbours only, the fcc lattice gives
$\hbar\omega = (16J_1/M)\,[1 - \cos(2\pi s)]$ at the wavevector $(0, s, s)$ of
that page. The moment there is 0.624 $\mu_B$. The magnon of 269 meV at $s = 1/6$
then gives $J_1 = 21$ meV, the 515 meV at $s = 1/3$ gives 13 meV, and the 483 meV
at X gives 9 meV. One coupling cannot give all three, so nickel is not a
first-neighbour Heisenberg magnet. It needs couplings to further neighbours, and
the Stoner continuum of the figure of that page is not in any spin model.

## Spins and orbitals in one fit

What changes when each ion also has an orbital to choose? In a magnet with an
orbital degeneracy, the exchange between two spins depends on which orbitals the
two ions fill. An orbital order also breaks the symmetry of the site, so the
bonds of one shell are no longer equivalent. So the model needs more terms: spin
terms of each bond, $(\mathbf e_i\cdot\mathbf e_j)^p$, orbital terms of the angle
$\theta_i$ of each ion (the pseudospin of a doublet, see the page on
[DFT+U](dft-plus-u.md)), and products of the two. We fit such a model with
`energy_mapping` of `defuqumat.workflows.mapping`. It takes states, each a
supercell with one unit vector per magnetic atom (`SupercellState`) or a flat
spiral in the turning frame of the spiral code (`SpiralState`, with its slopes
$dE/d\mathbf q$ if you have them), with its energy and, if you give them, one
orbital angle per atom. The model is:

$$
E = E_0 - \sum_k c_k\, I_k ,
$$

where $I_k$ is one term summed over all the bonds that the symmetry group makes
equivalent to a chosen one. The code builds these sums from the group, keeps
only the combinations that the group allows, and names the ones that are zero.
So the coefficient of $\mathbf e_i\cdot\mathbf e_j$ is the $J$ of this page,
with each pair counted once.

We start with spins only. Our test chain of two oxygen atoms per cell, with a
PAW dataset and $U = 4$ eV on the $2p$ shell, has a magnetic state whose four
collinear cells we computed: both moments up, the two opposite, and the same two
in a cell doubled along the chain. The chain has two atoms per cell, A and B,
and three shells: A-B in one cell, A-B across the cell boundary, and the bond
along the chain. If we give the bonds A-A and B-B along the chain as two terms,
the four states cannot tell them apart, and the fit says so:

```python
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.workflows.mapping import BondTerm, SupercellState, energy_mapping, MappingRankError

bohr = 0.529177210903          # angstrom
chain = Calculator.from_keywords(
    lattice=bohr * np.diag([9.0, 9.0, 5.2]),
    atoms=[("O", (0.0, 0.0, 0.7 / 5.2)), ("O", (3.0 / 9.0, 1.0 / 9.0, 2.9 / 5.2))],
    pseudos={"O": "O.pbe-kjpaw.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=25.0 * RY_TO_EV, kmesh=(1, 1, 4))
cell, structure = chain.system.cell, chain.system.structure

double = np.diag([1, 1, 2])            # two cells along the chain
states = [                             # energies of the whole supercell, Ry
    SupercellState.collinear(np.eye(3), [[1, 1]], energy=-82.4435924660),
    SupercellState.collinear(np.eye(3), [[1, -1]], energy=-82.4667603447),
    SupercellState.collinear(double, [[1, 1], [-1, -1]], energy=2 * -82.4497529031),
    SupercellState.collinear(double, [[1, -1], [-1, 1]], energy=2 * -82.4672959985),
]
bonds = [(0, 1, (0, 0, 0)), (0, 1, (0, 0, -1)), (0, 0, (0, 0, 1)), (1, 1, (0, 0, 1))]
try:
    energy_mapping(states, cell, structure, [0, 1], [BondTerm(b) for b in bonds])
except MappingRankError as error:
    print(error)
```

```
the states do not separate these terms: on every state +1 [0-0 R=(0,0,1): (e_i.e_j)] -1 [1-1 R=(0,0,1): (e_i.e_j)] = 0. There are 4 rows for 5 parameters
```

The chain only fixes the geometry here, and the energies are those of our
SCF runs. The message is the combination of terms that has the same value on
every state. So we drop the B-B bond, and the A-A term then holds both:

```python
fit = energy_mapping(states, cell, structure, [0, 1], [BondTerm(b) for b in bonds[:3]])
for name, value in zip(fit.names, fit.parameters):
    if name != "offset":
        print(f"{name:28s} {value * RY_TO_EV * 1e3:+8.2f} meV")
print(f"condition number {fit.condition:.2f}, states unpredictable without themselves "
      f"{list(fit.unpredictable)}")
```

```
0-1 R=(0,0,0): (e_i.e_j)      -138.48 meV
0-1 R=(0,0,-1): (e_i.e_j)      -19.13 meV
0-0 R=(0,0,1): (e_i.e_j)       -22.78 meV
condition number 1.00, states unpredictable without themselves [0, 1, 2, 3]
```

These are the numbers that `sublattice_exchange` gives on the same four
energies. Four states fix four numbers exactly, so the fit itself checks
nothing, and no state can be predicted by the others. A fifth state is the
check. A free spiral of the same chain at $q = b_3/2$, a separate SCF, is
predicted by these three couplings to 0.0074 meV, where the opposite sense of
the angle would miss by 225 meV. That spiral relaxes to 0.28 degrees from the
third state of the fit, so it checks the frame and the sense of the angle of the
spiral, not the couplings. The pseudopotential of the snippet only builds the
cell, and the energies are those of our runs with it and the $U$.

Now the orbitals. Which orbital terms does the group of FeO allow? We take
`feo_u` and the basis of the page on DFT+U, and we ask for the single-ion terms of
orders 1 to 3 on one iron and the bilinear orbital term of a bond between two
irons in the (111) plane:

```python
from defuqumat.hubbard.orbitals import OrbitalBasis
from defuqumat.workflows.mapping import MappingModel, SiteTerm

eg = np.diag([1.0, 0, 0, 1.0, 0])
basis = OrbitalBasis.from_calculation(feo_u, reference={2: eg, 3: eg})

terms = [SiteTerm(2, 1), SiteTerm(2, 2), SiteTerm(2, 3),
         BondTerm((2, 2, (1, -1, 0)), spin=0, orbital=(1, 1))]
model = MappingModel(feo_u.system.cell, feo_u.system.structure, [2, 3], terms,
                     basis=basis, doublet=0)
print("kept:", [inv.name for inv in model.invariants])
print("zero by symmetry:", list(model.vanishing))
```

```
kept: ['site 2: cos(3 th)', '2-2 R=(1,-1,0): cos(th_i) cos(th_j)', '2-2 R=(1,-1,0): cos(th_i) sin(th_j)']
zero by symmetry: ['site 2: cos(th)', 'site 2: sin(th)', 'site 2: cos(2 th)', 'site 2: sin(2 th)', 'site 2: sin(3 th)']
```

For one ion, the terms of order 1 and 2 are zero, and of order 3 only
$\cos3\theta$ is left. This is the term of the curve $E(\theta)$ on the page on
DFT+U. For the bond, two of the four products of $(\cos\theta_i, \sin\theta_i)$
and $(\cos\theta_j, \sin\theta_j)$ are independent. You can take them as
$\boldsymbol\tau_i\cdot\boldsymbol\tau_j$ and one form that depends on the
direction of the bond. The other two products are combinations of the two kept
ones, and `model.dependent` lists them. You then pass states with orbital angles
(`SupercellState(..., orbitals=...)`) to `energy_mapping` with the same terms.
`suggest_states` proposes collinear supercells that fix a given set of terms.

## The exchange from one state

Can we get every $J_{ij}$ from one converged state, without a family of spirals or
supercells? The magnetic force theorem does this. We turn the exchange fields of two
atoms by a small angle and take the second derivative of the band energy. To first
order the density does not need to relax, so one state is enough. We work on Wannier
functions of the two spin channels, made on the same trial orbitals, and the exchange
field of atom $i$ is its part of $\Delta = H^\uparrow - H^\downarrow$. With pairs
counted once, the code computes:

$$
J_{ij}(\mathbf R) = \frac{s_i s_j}{2\pi}\,\mathrm{Im}\!\int^{E_F}\! dE\;
\mathrm{Tr}\left[\Delta_i\,G^\uparrow_{ij}(\mathbf R, E)\,\Delta_j\,
G^\downarrow_{ji}(-\mathbf R, E)\right] ,
$$

meaning that $J$ is the static transverse susceptibility of the model between the two
exchange fields, and $s_i = \pm1$ is the direction of the moment of atom $i$ in the
reference state. Here $G^\sigma(E) = (E + i0 - H^\sigma)^{-1}$ is the retarded Green's function
of the model, and the sign of the formula holds for this choice. The code takes this sum over the states of the model, with the
smearing of the run. The sign convention is the one of this page, so $J > 0$ is
ferromagnetic. One published form of this formula has the opposite sign in print. We
fixed the sign with the second derivative of the energy of a supercell of the model,
with the signs of the moments read from that supercell, so the check also fixes the
factor $s_i s_j$ of an antiferromagnet.

Which part of $\Delta$ belongs to an atom is a choice. With `vertex="bond"`, the
default, an atom turns its own block, its elements to the ligand functions and half of
its elements to the other magnetic atoms. With `vertex="onsite"` it turns its own block
alone, as the two published implementations on local orbitals do
(arXiv:2009.01910 and arXiv:1710.07533). Here we take antiferromagnetic FeO in its
$a_{1g}$ state on a $4\times4\times4$ mesh, with the Wannier functions of the page on
[Wannier functions](wannier.md):

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
from defuqumat.hubbard import seed_occupations
from defuqumat.hubbard.orbitals import complete_orbitals

bohr = 0.529177210903          # angstrom


def feo4(second):
    """FeO on a 4x4x4 mesh, the second iron at starting_magnetization = second."""
    return Calculator.from_keywords(
        lattice=8.19 * bohr * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
        atoms=[("O", (0.25,) * 3), ("O", (0.75,) * 3), ("Fe1", (0, 0, 0)), ("Fe2", (0.5,) * 3)],
        pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF",
                 "Fe2": "Fe.pz-nd-rrkjus.UPF"}, pseudo_dir="tests/data/pseudo",
        ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(4, 4, 4), nbands=20,
        smearing=0.01 * RY_TO_EV, spin="collinear", hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
        qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": second,
                       "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0},
            "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-9}})


a1g = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)       # -(xy + yz + zx)/sqrt3


def minority_in_a1g(calc):
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(a1g)) for atom in (2, 3)})


afm = feo4(-0.5)
afm = afm.with_seed_group(minority_in_a1g(afm))
scf = afm.get_scf(starting_ns=minority_in_a1g(afm))
ef = scf.fermi_energy * RY_TO_EV
ex = afm.get_exchange(18, ["Fe1:s;d", "Fe2:s;d", "O:p"], num_bands=24,
                      dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
                      engine_options=dict(guiding_centres=True))
mev = RY_TO_EV * 1e3
print(f"vertex {ex.vertex}, eta_2 {np.round(ex.band_distance, 4).tolist()} eV")
for length, mean, spread, rows in ex.shells()[:2]:
    values = sorted({(a, b, round(j * mev, 3)) for a, b, r, v, l, j, f in rows})
    print(f"{length * bohr:.3f} A:", values)
print(f"J'_12(0) = {ex.jq_mesh_mev[0, 0, 1].real:+.2f} meV")

fm = feo4(0.5)
fm = fm.with_seed_group(minority_in_a1g(fm))
scf_fm = fm.get_scf(starting_ns=minority_in_a1g(fm))
print(f"E_FM - E_AF per Fe = {(scf_fm.total_energy - scf.total_energy) / 2 * mev:.1f} meV")
```

```
vertex bond, eta_2 [0.0135, 0.0135] eV
3.065 A: [(2, 2, 1.035), (2, 3, 1.407), (3, 3, 1.035)]
4.334 A: [(2, 3, -15.447)]
J'_12(0) = -86.04 meV
E_FM - E_AF per Fe = 68.6 meV
```

The run also warns: "the ligand share of the torque, the elements of H_up - H_dn
between a site and a ligand, is [-151.0, -151.0] meV per site against sum_j J s s =
[84.1, 84.1] meV, so J depends on how they turn, which the vertex fixes". The warning
gives only the numbers of the run. What they mean on FeO, measured against a route with
no Wannier function, comes below.

`eta_2` is the distance between the bands of the Wannier model and the bands of the SCF,
off the mesh, for each channel. Above 0.03 eV the code gives an error, since then the
model does not describe the crystal. So the $2\times2\times2$ mesh of the page on DFT+U
(0.125 eV) gives an error here. The shells are the bonds, each pair once, with the two
atoms and $J$ in meV. The second shell, the six bonds at 4.334 Å through one oxygen
along a cube axis, is the exchange of FeO: $J_2 = -15.4$ meV, antiferromagnetic. The
first shell is small and ferromagnetic here. `ex.jq(points)` and `ex.along(path)` give
$J'_{ab}(\mathbf q)$, `ex.luttinger_tisza()` its largest eigenvalue over the mesh, and
`ex.orbital_resolved(a, b, R)` the part of one bond carried by each pair of functions. `ex` is an
`ExchangeResult`. If you have made the two Wannier sets yourself (with
`keep_states=True`), `exchange_from_wannier(up, down, ...)` of `defuqumat.workflows.exchange`
gives the same result from them.

What can we compare with? With pairs once and unit vectors, every pair Fe1-Fe2 is
antiparallel in the antiferromagnet and parallel in the ferromagnet, so
$E_{FM} - E_{AF} = -J'_{12}(0)$ per iron, every shell included. The theorem gives 86.0
meV, the two total energies 68.6 meV. The two need not agree, because the theorem is a
derivative at the antiferromagnet and the ferromagnet has other moments and half the gap.
From the ferromagnet as the reference, the same theorem gives 150.9 meV, so the number also
depends on the reference state.
A route with no Wannier function in it is the static transverse susceptibility of the
crystal between the exchange fields of the two iron spheres
(`defuqumat.tddft.siteexchange`). On the same 4x4x4 mesh it gives $78.5 \pm 1$ meV, with
its response sphere converged at 90 Ry. With `vertex="onsite"` the theorem gives 114.0 meV.
The bond vertex is above the susceptibility on every mesh we ran: 161.4 against 142.1 meV
at 2x2x2, 86.0 against 78.5 at 4x4x4, and 96.2 against 84.1 at 6x6x6. So the gap is 10 to
15 per cent, and neither route is converged in the k-mesh. In bonds, the second neighbour
agrees to 1 per cent ($-16.05$ against $-15.91$ meV in a two-shell fit at 4x4x4), and the
first neighbour of the other sublattice is 1.1 meV smaller with the bond vertex ($+1.71$
against $+2.83$ meV). We have not measured the cause. What we know is that the elements
between iron and oxygen carry more torque than the bonds, as the warning above says, so $J$
depends on how they turn. So on an oxide such as FeO the susceptibility route gives the
number of record, and this route gives the bonds and their orbital resolution, with an
uncertainty of this size. The susceptibility route has no
`get_*` method. Its calls are `site_vectors`, `site_energies` and `exchange_from_response`
of `defuqumat.tddft.siteexchange`, on the static `transverse_response` of
`defuqumat.tddft.spinchi0` of a run under `nosym` and `noinv`, one $\mathbf q$ at a time.
On fcc nickel, a metal with no ligand, the
first-neighbour $J$ is 6.3 meV with the onsite vertex and 8.3 meV with the bond vertex,
and we have no independent number to choose between them. The fit of the magnon of nickel
above gives 9 to 21 meV, but a model with one shell puts all the longer bonds into $J_1$, so it
cannot choose either.

## What a spin model leaves out

The mapping assumes moments of fixed length that only turn, so three things
are outside it. The first one is the change of the length of the moment, as in
the hydrogen chain above and, to a smaller degree, in every band magnet. The
second one is the electrons themselves. A spin model has no Stoner continuum, so
its magnons never get a width from single spin flips. The third one is the
terms that the model above does not have: couplings of four spins, and an
exchange that depends on the direction of the bond. These appear in the fit only
as its miss. Also the parameters are as good as the functional. For an insulator
with a localized shell they depend on the value of $U$. And the temperature at
which the magnet orders does not come from this page. It needs a statistical
calculation with the model, which the code does not do.

!!! note "Limits"
    These are the limits that you meet first. The table after this note says
    where the code has no route.

    - **A fit is a function, not a method of the calculator.**
      `heisenberg_exchange` and `sublattice_exchange` are in
      `defuqumat.workflows.spiral`, and you call them on the result of a scan.
      `energy_mapping` is in `defuqumat.workflows.mapping`, and you give it the
      energies of your runs.
    - **The exchange from one state is collinear, and on an oxide it is uncertain.**
      `get_exchange` needs a collinear `nspin = 2` state. On FeO its numbers depend on
      `vertex`: $J'_{12}(0)$ by about a third, the second shell by 16 per cent, and one
      first-shell bond changes sign. The static susceptibility gives the number of record.
    - **A held orbital order is refused.** A state converged under
      `with_orbital_constraint` or a `TENSOR_MOMENTS` card gives an error before the
      SCF. Its Hubbard potential carries the potential of the penalty, which is not part
      of the physical Hamiltonian, and it would turn with the atom. You release the
      constraint (`without_orbital_constraints()`) and converge first.
    - **The model of spins and orbitals is isotropic in spin.** It has no
      spin-orbit term, and the orbital labels are real angles $\theta$ only.
    - **The scan starts at $\mathbf q = 0$.** `heisenberg_exchange` measures
      the energies from the first point of the scan, and the model is zero only
      at $\mathbf q = 0$.
    - **The spirals have no spin-orbit coupling.** So the $J$ are the exchange
      without it, and $\mathbf D$ comes to first order in the coupling, on a
      norm-conserving dataset.
    - **Magnons for a collinear ferromagnet only.** The check of the last
      section is not available for a spiral or with spin-orbit coupling.

??? note "Where the code has no route, as a table"

    | What you want | What the code has | What is missing, or what to do |
    |---|---|---|
    | $J_{ij}$ from $E(\mathbf q)$, one magnetic atom per cell | `get_spiral_scan`, then `heisenberg_exchange` | The scan must start at $\mathbf q = 0$. The function gives $J$ divided by the square of the mean moment. |
    | $J_{ij}$ with two magnetic sublattices | A set of runs at several $\mathbf q$ and angles, then `sublattice_exchange` | See the page about spin spirals. |
    | $J_{ij}$ from a small rotation of two moments in one collinear state, the force theorem | `get_exchange` | On Wannier functions of the two channels, projection only. On an oxide the result depends on how the metal-ligand elements turn (`vertex`), and the static susceptibility of `defuqumat.tddft.siteexchange` gives the number of record. |
    | $J_{ij}$ from the magnon kernel | Not in the code | You fit the magnon energies yourself, as we did for nickel above, or you use the spirals. |
    | `get_exchange` on a spin spiral, with spin-orbit coupling, on a noncollinear or spinor state, at `nspin = 1`, under a magnetic field or a constrained moment, with two Fermi levels under a smearing (a fixed `tot_magnetization`), with `use_spinflip`, or with `projections="auto"` or `"scdm"` | Error, before the SCF | The theorem here is for one collinear state with given trial orbitals. The spinor form, which would give the Dzyaloshinskii-Moriya vectors, is not built. |
    | `get_exchange` on a state held by `with_orbital_constraint` or a `TENSOR_MOMENTS` card | Error, before the SCF | The penalty's potential is in $H^\uparrow - H^\downarrow$ and is not physical. Release the constraint and converge first. The exchange of a held state against the same state released is not measured. |
    | `get_exchange` with a Wannier model whose bands miss those of the SCF by more than 0.03 eV off the mesh (`eta_2`) | Error (`ExchangeBasisError`) | The number and the bound are in the message. You raise the bound with its keyword, `max_band_distance` for `eta_2`. A coarse mesh is the usual cause: FeO on $2\times2\times2$ reads 0.125 eV. |
    | `get_exchange` with a minimised basis (`num_iter > 0`) | Error before the SCF, unless `accept_minimisation=True` | On FeO it moves $J_2$ by 11 per cent (bond vertex) to 23 per cent (onsite vertex), and no number of the basis sees it. |
    | A site with almost no moment | Error | It has no exchange field to turn. |
    | The elements between a magnetic atom and a ligand carry a share of the torque of 0.1 of $\sum_j J_{ij} s_i s_j$ or more | Warning | $J$ then depends on how they turn. The 0.1 is our choice and is not measured. |
    | $K$ of the cell | `get_anisotropy`, `get_torque`, `get_relaxed_anisotropy` | This is the anisotropy of the whole cell. The code does not separate a term of one atom from an anisotropic exchange between two atoms. |
    | $\mathbf D$ | `get_spiral_spin_orbit_energy`, which gives $\mathbf V(\mathbf q)$ | It is a sum over the bonds, so a single $\mathbf D_{ij}$ needs several $\mathbf q$ and a fit that you do yourself. It gives an error for an ultrasoft or PAW dataset and with DFT+U. |
    | The anisotropy of a spiral, the part of the spin-orbit energy that is even in $\mathbf q$ | Not in the code | It starts at second order in the coupling. |
    | Couplings of four spins | Not in the code | They are in the miss of the fit. |
    | A model with orbital terms, biquadratic terms $(\mathbf e_i\cdot\mathbf e_j)^2$, and bonds of one shell told apart by direction | `energy_mapping`, with `BondTerm`, `SiteTerm`, an `OrbitalBasis` for the angles and `suggest_states` for the states | You compute the states yourself. The model has no spin-orbit term, no single-ion spin anisotropy and no Dzyaloshinskii-Moriya term. |
    | States that do not separate two terms | Error (`MappingRankError`) | The message names the combination. Add states, or drop one term. |
    | A complex orbital label ($\tau^y$), an orbital order above 1 for an Ising label, Ising angles without a basis, a constant term, an operation that the `OrbitalBasis` does not have, a set of operations that is not a group, `slope_sigma` without `energy_sigma` | Error | |
    | Ising labels $\pm1$ whose two orbital states no operation of the site exchanges | Works, with a warning | The model adds a single-ion term and the bond terms odd in the labels, and it needs the state with both labels reversed. |
    | Four states for four parameters | Works, with no error bars | The fit is exact and checks nothing. Every state is listed in `fit.unpredictable`. |
    | The magnons of a spiral, or magnons with spin-orbit coupling | Not in the code | |
    | The ordering temperature, domain walls, spin dynamics | Not in the code | These need a calculation with the spin model itself. |

## Things to try

- **Fit the magnetic part only.** In the snippet of the hydrogen chain, start
  the scan at $q = 0.15$ and fit the model yourself with `np.linalg.lstsq`, with
  a constant as one more parameter, because `heisenberg_exchange` needs a scan
  that starts at zero. Do $J_1$ and $J_2$ change, and is the miss smaller where
  the moment is almost constant?
- **Turn the spiral the other way.** Change `"spiral_q(3)": 0.25` to `-0.25`
  for the nickel chain. The page about spin spirals says that $\mathbf V$
  changes sign. What does this mean for the $\mathbf D$ that you get from it?
- **Split the bonds of FeO by an orbital order.** With `minority_in` and
  `orbitals` of the page on DFT+U, take the group of the $e_g'$ seed,
  `group = feo_u.with_seed_group(minority_in(feo_u, orbitals["eg'"])).calculation.symmetries`,
  and pass `symmetries=group` to `MappingModel` in the snippet of FeO. The group
  has 4 operations. Does the bond in the (111) plane get more independent terms
  when the order breaks the threefold axis?
- **Turn the block alone.** In the snippet of the exchange of FeO, pass
  `vertex="onsite"` to `get_exchange`. Notebook 66 says that $J'_{12}(0)$ goes to
  -114.0 meV. Which shell moves most, and does the sign of the first shell change?

The notebooks for this page are
[12, spin spirals](https://github.com/joselado/defuqumat/blob/master/notebooks/12_spin_spirals.ipynb),
[36, magnetocrystalline anisotropy](https://github.com/joselado/defuqumat/blob/master/notebooks/36_magnetic_anisotropy.ipynb),
[38, magnons](https://github.com/joselado/defuqumat/blob/master/notebooks/38_magnons.ipynb),
[48, spiral chirality](https://github.com/joselado/defuqumat/blob/master/notebooks/48_spiral_chirality.ipynb)
and
[66, the exchange of FeO from one state](https://github.com/joselado/defuqumat/blob/master/notebooks/66_exchange_force_theorem.ipynb).
