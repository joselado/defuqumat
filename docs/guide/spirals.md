# Spin spirals

In this page we compute flat spin spirals of any wavevector in one unit cell. We
compute the energy $E(\mathbf q)$ as a function of the wavevector, we relax the
wavevector, and we compute the Dzyaloshinskii-Moriya energy, the energy that tells
a spiral from its mirror image.

## The generalized Bloch theorem

We start with what a spiral does to the periodicity. A flat spiral turns the moment
by $\mathbf q\cdot\mathbf R$ from one cell to the next. For a general $\mathbf q$
it is not periodic, so a supercell would have to be very large. Without spin-orbit
coupling there is a way around this. In a frame that turns with the spins, the
density and the potential are periodic again, so the two spinor components carry
Bloch phases that differ by $\mathbf q$:

$$
\psi_{n\mathbf k}(\mathbf r) = e^{i\mathbf k\cdot\mathbf r}
  \begin{pmatrix}
    e^{-i\mathbf q\cdot\mathbf r/2}\; u^{\uparrow}_{n\mathbf k}(\mathbf r) \\[3pt]
    e^{+i\mathbf q\cdot\mathbf r/2}\; u^{\downarrow}_{n\mathbf k}(\mathbf r)
  \end{pmatrix} .
$$

This is the generalized Bloch theorem. The up component lives at
$\mathbf k + \mathbf q/2$ and the down component at $\mathbf k - \mathbf q/2$,
each on its own plane-wave sphere, meaning that any $\mathbf q$ is a calculation in
one cell. You set it with `spiral_q(1:3)` in `&system`, in crystal units of the
reciprocal lattice vectors (`vqlss` in Elk). `pw.x` has no spin spiral. Neutron
diffraction sees a spiral as magnetic satellites at $\pm\mathbf q$ around the
Bragg peaks.

```python
import numpy as np
from defuqumat import Calculator

chain = Calculator.from_file("docs/figures/spirals_eq/h-chain.in",
                             pseudo_dir="tests/data/pseudo")
scf = chain.get_scf()
print(f"q = {chain.system.spiral_q}, E = {scf.total_energy:.8f} Ry")
print(f"|m| = {np.linalg.norm(scf.magnetization_vector):.4f} mu_B per cell")
```

```
q = (0.0, 0.0, 0.25), E = -0.95474611 Ry
|m| = 0.5397 mu_B per cell
```

Here we take a chain of hydrogen atoms along $z$, with one atom per cell, and the
moment turns by a quarter turn per cell. In the turning frame this is a normal SCF.
The moment of the cell depends on the frame, so only the energy and the size of the
moment are physical.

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

## E(q) and its slope

Let us now compute the energy as a function of $\mathbf q$. We do this with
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
polarization gains, so the SCF finds the nonmagnetic state there.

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
text = open("docs/figures/spirals_eq/h-chain.in").read()
start = Calculator.from_text(text.replace("spiral_q(3) = 0.25", "spiral_q(3) = 0.30"),
                             pseudo_dir="tests/data/pseudo")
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
between the two sees $\phi$ as well. If your angle is per cell instead, without
the turn across the cell, you pass `frame="cell"`. The two differ by
$2\pi\,\mathbf q\cdot(\boldsymbol\tau_B - \boldsymbol\tau_A)$, so at the
zone boundary a phase of 60 degrees in the turning frame can be the
ferromagnet of the cell. `sublattice_exchange` in
`defuqumat.workflows.spiral` fits the $J_s$ to a set of runs. You give one bond
$(i, j, \mathbf R)$ for each shell, and the code finds the other bonds of the
shell with the space group. Here we check it on diamond with two couplings we
chose, $J_1 = 4$ mRy between the sublattices and $J_2 = -1$ mRy inside them:

```python
fit = sublattice_exchange(q, phi, energy, cell, structure,
                          shells=[(0, 1, (0, 0, 0)), (0, 0, (1, 0, 0))],
                          sublattice=[0, 1])
print("bonds per shell", [len(star) for star in fit.bonds])
print("J (mRy)", np.round(fit.couplings * 1e3, 6), "residual", f"{fit.residual:.1e}")
```

```
bonds per shell [4, 12]
J (mRy) [ 4. -1.] residual 3.8e-18
```

The first shell has the four bonds of each carbon to its neighbours. The second
has six bonds from each sublattice, twelve in all, because an inversion with a
translation swaps the two sublattices, so their bonds have one $J$. With two
species labels for the two sites no operation swaps them, and the two
sublattices get a shell each. The $J$ are in Ry for unit vectors, so the lengths
of the moments are inside them. The relative angle itself can be relaxed with
`calc.get_relaxed_sublattice_angle()`, see the page on magnetism.

## The Dzyaloshinskii-Moriya energy

Let us now ask what tells a spiral from its mirror image. Without spin-orbit
coupling the spirals at $\mathbf q$ and at $-\mathbf q$ have the same energy. With
spin-orbit coupling, in a crystal without inversion, they do not. This energy
difference is the Dzyaloshinskii-Moriya energy. It selects one sense of rotation in
a chiral magnet, and spin-polarized STM sees it in the images of skyrmions and
cycloids. Spin-orbit coupling breaks the generalized Bloch theorem, so the code
adds it to first order on top of the spiral computed without it. The first-order
energy is linear in the axis $\hat{\mathbf n}$ that the spins turn about:

$$
E_1 = \hat{\mathbf n}\cdot\mathbf V(\mathbf q) .
$$

We run the spiral on fully relativistic datasets with `soc_scale = 0`. Here we take
a nickel chain with an iodine atom beside each Ni-Ni bond, which breaks inversion:

```python
nii = Calculator.from_file("docs/figures/spirals_eq/nii-chain.in",
                           pseudo_dir="tests/data/pseudo")
first = nii.get_spiral_spin_orbit_energy()
print(f"V(q) = {np.round(first.vector_mev, 5)} meV per cell")
for axis in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
    print(f"axis {axis}: {first.energy_mev(axis):+.5f} meV")
```

```
V(q) = [ 0.      -1.40272  0.     ] meV per cell
axis (1, 0, 0): +0.00000 meV
axis (0, 1, 0): -1.40272 meV
axis (0, 0, 1): +0.00000 meV
```

We see that $\mathbf V$ points along $y$, the normal to the plane of the atoms, so
only a cycloid that turns in that plane feels the coupling at first order. The
mirror in the plane of the atoms forces this. A run at $-\mathbf q$ gives the
opposite sign, so all of $E_1$ is chirality. This cell has a low cutoff and eight
k-points, so this number is far from converged. It is a sum of contributions of
both signs over the k-points, so it moves a lot with the cutoff and with the mesh.
It also depends on the gradient correction of the noncollinear GGA. The default,
`noncollinear_gga = 'grad_m'`, gives $-1.403$ meV, and the older
`noncollinear_gga = 'kubler'` gives $-1.219$ meV on the same cell.

!!! note "Limits"
    A spiral with spin-orbit coupling switched on gives an error, because the
    coupling breaks the generalized Bloch theorem, and Elk refuses this too. At
    `soc_scale = 0` a fully relativistic dataset is allowed. A spiral uses
    symmetry. The code keeps the operations that leave $\mathbf q$ unchanged and
    that map the moment of each atom onto the moment of its image, and it reduces
    the k-mesh with them, without time reversal. The energy, the moments, the
    forces, the stress and the density of states are then the same as with
    `nosym`. Some runs still need `nosym`: an ultrasoft or PAW dataset, DFT+U, a
    fully relativistic dataset, an explicit list of k-points (so also a band
    structure along a path) and the site angular momenta. A change of
    $\mathbf q$ also needs `nosym`, so $dE/d\mathbf q$,
    the relaxation of $\mathbf q$ and the scan need it too.
    The projected density of states of a spiral gives an error, also with
    `nosym`. The reason is that the two spinor components are on the spheres of
    $\mathbf k + \mathbf q/2$ and $\mathbf k - \mathbf q/2$, and the projection
    on the orbitals of each sphere is not written. For a commensurate
    $\mathbf q$ you can use the supercell instead.
    It also needs starting moments off the rotation axis $z$, because a moment
    along $z$ does not turn and the run would converge to the ferromagnet, so you
    set `angle1` or give the moments a transverse part.

    `mixing_space = 'g'` works for a magnetic spiral. The transverse
    magnetization is mixed on the sphere displaced by $\mathbf q$, so nothing is
    cut. It gives the same result as `'r'`: on the ultrasoft oxygen chain at
    `conv_thr = 1e-13` the two energies differ by $1\times10^{-13}$ Ry.
    If the sphere of the spiral does not fit in the FFT box, the box is made one
    size larger along that axis. The energy then changes a little, because the
    grid is finer. On the ultrasoft oxygen chain at `ecutrho = 240`, `q` equal to
    $\mathbf b_3/4$, the box becomes (60, 60, 27), and the energy agrees with the
    four-cell supercell to $3\times10^{-10}$ Ry at `conv_thr = 1e-9` and to
    $4\times10^{-13}$ Ry at `conv_thr = 1e-11`. A box that you give yourself, or a
    $\mathbf q$ that you change on a frozen basis, still gives an error when the
    sphere does not fit.

    The Newton solver, `scf_solver='newton-krylov'`, works on a spiral and finds
    the same state as mixing. It also works on a norm-conserving spiral with a
    Hubbard $U$, because it keeps the real and the imaginary part of the complex
    occupation matrix, as the mixing loop does. A spiral with a $U$ can have more
    than one self-consistent state, and then the two solvers can find different
    ones. On `nii-chain-spiral.in` with $U$ = 4 eV, the Newton solver from the
    atomic start finds a state 7.3 mRy lower than the one of mixing, with a
    smaller moment. Started from the state of mixing, it stays there to 7e-9 Ry.
    Both states stay when the mixing loop continues from them to
    `conv_thr = 1e-11`, so both are self-consistent. So if you run both
    solvers, compare their energies. It gives an error for a spiral
    with a Hubbard $U$ on an ultrasoft or PAW dataset, for a spiral with a
    meta-GGA and for a spiral under a magnetic field or a constrained moment,
    because we have not checked these cases. Its `"jvp": "sternheimer"` Jacobian
    gives an error on a spiral.

    A spiral with a meta-GGA works on a norm-conserving dataset with
    `noncollinear_gga = 'kubler'`, and each spinor component gives its kinetic
    energy density on its own sphere. Under `'grad_m'`, the default, and on a
    PAW dataset it gives an error. DFT+U on a spiral works, also on an
    ultrasoft or PAW dataset, and the Hubbard projector of each spinor
    component is built on its own sphere. On an ultrasoft or PAW dataset the
    projector contains the overlap $S$, and $S$ is also taken on the sphere of
    each component. On the oxygen chain with $U = 4$ eV on O-2p at
    $\mathbf q = \mathbf b_3/4$, the energy agrees with the four-cell
    supercell with the same $U$ to $1\times10^{-11}$ Ry for ultrasoft and to
    $1.2\times10^{-10}$ Ry for PAW. The first-order spin-orbit energy of a
    spiral with DFT+U gives an error. An
    explicit `noncollinear_gga = 'grad_m'` gives an error on a collinear or
    unpolarized run and with a local functional such as LDA, which have nothing
    for it to change. These runs keep `'kubler'` by default. A `nosource` run
    also keeps `'kubler'` by default, but `'grad_m'` works there if you ask for
    it.

    $dE/d\mathbf q$, and with it the relaxation of $\mathbf q$ and the scan with
    `gradients=True`, gives an error under a magnetic field or a constrained
    moment, because the energy of the field is not part of the total energy.
    It also gives an error with a potential-only meta-GGA (`tb09`, `bj06`) and
    under `nosource`, because there the SCF does not minimise any energy. With
    DFT+U it works: the Hubbard projectors move with $\mathbf q$, and the
    Hubbard energy is part of the energy we differentiate. On a hydrogen chain
    with $U = 4$ eV it agrees with the slope of two converged energies at
    $q \pm 0.01$ to $4\times10^{-6}$ Ry. On the ultrasoft oxygen chain with
    $U = 4$ eV the difference falls as $\delta^2$, to $3\times10^{-7}$ Ry at
    $q \pm 0.0025$. On PAW it stops near $3\times10^{-6}$ Ry at
    `ecutrho = 200` and falls to $5\times10^{-7}$ at `ecutrho = 400`, so it is the
    dense grid, as for PAW without $U$.
    On large cells above `DEFUQUMAT_AUG_MAX_BYTES` the augmentation charge is
    kept as a radial table. $dE/d\mathbf q$ works there too. It agrees with the
    stored table to 4e-11 Ry per unit of $\mathbf q$.

    The forces and the stress of a spiral work on norm-conserving, ultrasoft
    and PAW datasets, and with DFT+U. A strain keeps `spiral_q` fixed in units
    of the reciprocal lattice vectors, so the spiral is strained as its
    supercell is. We checked each case against the four-cell supercell at
    $\mathbf q = \mathbf b_3/4$, with both cells diagonalised at the same
    density. On a chain with two oxygen atoms per cell, ultrasoft or PAW, LDA
    or PBE, with or without $U = 4$ eV on O-2p, the force agrees to about
    $2\times10^{-8}$ Ry/bohr and the stress to $1\times10^{-9}$ Ry/bohr$^3$.
    A fully relativistic ultrasoft dataset at `soc_scale = 0` works too, and a
    fully relativistic PAW dataset gives an error, because we have not checked
    it. We also checked four more cases on a triclinic cell with three oxygen
    atoms at $\mathbf q = \mathbf b_3/3$, against its three-cell supercell.
    These are PAW with $U$ and $J$, ultrasoft `ortho-atomic` projectors with
    $U$ and $J$, the fully relativistic ultrasoft dataset with $U$, and PBE
    with `noncollinear_gga = 'kubler'`. The force agrees to about
    $1\times10^{-8}$ Ry/bohr and the stress to $5\times10^{-10}$ Ry/bohr$^3$.
    For the fully relativistic dataset with $U$ the force agrees to
    $4\times10^{-8}$, and to $1.5\times10^{-8}$ when both cells are
    diagonalised to $10^{-13}$ instead of $10^{-10}$.
    With `'kubler'` a spiral always uses $|\mathbf m|$. A supercell whose
    starting moments are all parallel takes the sign of $\mathbf m$ along that
    direction instead, as `pw.x` does, and for a turning moment this is another
    functional. On the oxygen cell the levels of the two then differ by
    $2\times10^{-3}$ Ry at the same density. So, to compare a `'kubler'` spiral
    with its supercell, start the moments of the supercell along the spiral,
    with `angle1` and `angle2` per species or with a `STARTING_MOMENTS` card.
    On an ultrasoft or PAW dataset the augmentation charge between the two
    spinor components is the displaced table $Q_{ij}(\mathbf G - \mathbf q)$,
    and it moves with the atoms and with the strain. `norm-atomic` Hubbard
    projectors depend on the choice of cell, also without a spiral and also in
    `pw.x`, so a spiral and its supercell are two different calculations and
    the supercell cannot check them. On a norm-conserving dataset they work. There
    we checked them against the slope of two converged energies instead, for
    the force and for the stress along the chain, on a hydrogen chain. On an
    ultrasoft or PAW dataset the forces and the stress with `norm-atomic`
    projectors give an error, because there the normalisation of the
    projectors moves with every atom, and we have not checked it. A
    variable-cell relaxation of a spiral keeps `spiral_q` fixed in units of the
    reciprocal lattice vectors, and it keeps the plane waves of the starting
    cell, as for any crystal. We checked one step of it against a new spiral
    run in a cell scaled by 1.02, with both cutoffs scaled so that the two
    runs have the same plane waves. The energy, the forces and the stress
    agree, apart from the Ewald sum, which differs by $4\times10^{-8}$ Ry on
    the oxygen chain. This is inside the tolerance of the Ewald sum itself.
    `calc.with_positions(p)` works on a spiral. The new calculator builds its
    own plane waves, and they are the same as before the move, because they
    depend on the cell, the k-points, $\mathbf q$ and the cutoffs only. On the
    hydrogen chain with $U = 4$ eV its forces are those of a new calculator
    at the same positions, to the last digit. If the old calculator has a
    converged SCF, its density is the starting guess, and the forces then
    agree to $2\times10^{-6}$ Ry/bohr at `conv_thr = 1e-10`.
    A relaxation of the positions alone, `get_relax()`, runs on a spiral. On
    the chain with two oxygen atoms it converged in 18 steps, but the two atoms
    bonded at 2.3 bohr and the moment went to zero. So the run ends as a
    nonmagnetic molecule, and we have no relaxed spiral to show.
    All our PAW checks use oxygen: `O.pz-kjpaw.UPF` on two cells and
    `O.pbe-kjpaw.UPF` on one. A silicon chain and an arsenic chain with PAW
    datasets did not keep a moment, so they could not check anything.

    The forces and the stress of a spiral also work when the states are kept
    in host memory, which is the default on a GPU in memory mode, and with
    k-point pools. Then the code goes through the k-points in chunks, and each
    k-point uses the plane waves and projectors of both of its spheres,
    $\mathbf k + \mathbf q/2$ and $\mathbf k - \mathbf q/2$. On the chains with
    two atoms per cell, the force and the stress in chunks are those of one
    pass over all k-points to round-off, about $10^{-15}$ Ry/bohr, with
    norm-conserving, ultrasoft and PAW datasets and with DFT+U. We also checked
    two k-point pools against one process, on the hydrogen chain and on the
    ultrasoft oxygen chain, both with DFT+U, and they agree to round-off too.
    We did not run a PAW spiral with pools. With the states on the device, a
    spiral still takes one pass over all k-points, as before. A spiral with
    `lelfield` and its states in host memory gives an error for the force. The
    other quantities that go through the k-points in chunks, for example the
    responses, give an error for a spiral at their own entry point.

    The first-order spin-orbit energy needs a norm-conserving fully relativistic
    dataset at `soc_scale = 0`. A scalar-relativistic dataset gives an error,
    because it has no coupling to switch on, and so does an ultrasoft or PAW
    dataset, because the spin-orbit part of its augmentation charge on a spiral
    is not derived. It gives an error for a $\mathbf q$ in the reciprocal lattice,
    because that is a uniform magnet, and for a uniform magnet you call
    `get_first_order_soc()` instead. It also gives an error for a spiral
    converged under a field or a constraint. It gives an error too when the
    bands are in single precision, with `band_precision="single"` or `"mixed"`
    or with `DEFUQUMAT_BAND_PRECISION`, because this energy is a sum of terms
    of both signs and we have not measured it in single precision.

    The fit of a Heisenberg model to $E(\mathbf q)$ is `heisenberg_exchange` in
    `defuqumat.workflows.spiral`. It gives an error for a shell vector that is not
    a nonzero integer lattice vector in crystal coordinates. It also gives an
    error for two shells in the same star, because their two $J$ would be one
    parameter and the fit would be singular. `sublattice_exchange` gives an error
    for a bond that touches an atom marked `-1`, an atom with no moment, and for
    two shells in the same star.

    A spin spiral has no orbital magnetization and no magnons in the code.

The notebooks for this page are
[12, spin spirals](https://github.com/joselado/defuqumat/blob/master/notebooks/12_spin_spirals.ipynb),
[14, spiral relaxation](https://github.com/joselado/defuqumat/blob/master/notebooks/14_spiral_relaxation.ipynb)
and
[48, spiral chirality](https://github.com/joselado/defuqumat/blob/master/notebooks/48_spiral_chirality.ipynb).
