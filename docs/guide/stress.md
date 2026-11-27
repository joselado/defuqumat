# Stress and the cell

In this page we compute the stress tensor and the equation of state, we relax
the cell at an applied pressure, and we compute the elastic constants.

## The stress tensor

We deform the cell with a small strain $\epsilon$, so each lattice vector becomes
$\mathbf a_i \to (1 + \epsilon)\,\mathbf a_i$. The stress is the derivative of
the energy with respect to the strain, per volume:

$$
\sigma_{ab} = -\frac{1}{\Omega}
  \left.\frac{\partial E}{\partial \epsilon_{ab}}\right|_{\psi\ \text{fixed}},
\qquad
P = \tfrac13\,\mathrm{tr}\,\sigma .
$$

As for the forces, the wavefunctions stay fixed, because the energy is
stationary in them, and we take this derivative with automatic differentiation.
A positive pressure means that the crystal wants to expand. The stress tells us
whether the lattice constant is at its equilibrium, and it is what a diamond
anvil cell or a strained substrate puts on the crystal. We compute it with
`calc.get_stress()`:

```python
from defuqumat import Calculator

calc = Calculator.from_file("docs/figures/stress_eos/si-eos.in",
                            pseudo_dir="tests/data/pseudo")
stress = calc.get_stress()
print(stress.kbar.diagonal().round(3))    # xx, yy, zz in kbar
print(f"pressure {stress.pressure_kbar:.2f} kbar")
```

```
[7.369 7.369 7.369]
pressure 7.37 kbar
```

`stress.kbar` is the tensor in kbar, and `stress.tensor` the same in
Ry/bohr$^3$. The cubic symmetry makes the tensor diagonal with three equal
entries, and the three printed entries are indeed equal. `calc.get_stress(terms=True).terms` gives
the kinetic, Hartree, local, nonlocal, exchange-correlation and Ewald parts. If
the input has `tstress = .true.`, the SCF already computes the stress and
`get_stress()` returns it.

## The equation of state

We now get the pressure in a second way. The pressure is also $P = -dE/dV$, a
derivative along a series of separate SCF runs at different volumes. This curve
$E(V)$ is the equation of state. Its minimum is the equilibrium volume, and its
curvature gives the bulk modulus, $B = V\,d^2E/dV^2$.

![The equation of state of silicon, and the pressure from the stress and from -dE/dV.](img/stress_eos.png#only-light)
![The equation of state of silicon, and the pressure from the stress and from -dE/dV.](img/stress_eos-dark.png#only-dark)

The left panel is the total energy of silicon against the volume, at 40 Ry, for
nine lattice constants from 0.96 to 1.04 times 10.20 bohr. The right panel shows
the pressure in two ways. The line with points is the pressure from the stress,
one SCF per volume. The dashed line is $-dE/dV$ along the curve on the left,
which uses central differences, so it has no value at the two end points. On the
seven inner volumes the two agree to 1.9 kbar or better, on a pressure from
$-83$ to 161 kbar. The difference comes from the finite difference along the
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

$P$ is the applied pressure, `press` in the `&cell` namelist, in kbar. At the
minimum of $H$ the stress is $\sigma = P\,\mathbf 1$, so a relaxed crystal
carries the applied pressure and not zero stress. Here we relax the eight-atom
cubic cell of silicon at 100 kbar:

```python
cell = Calculator.from_file("docs/figures/stress_eos/si8-pressure.in",
                            pseudo_dir="tests/data/pseudo")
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

We see that the volume falls by 8%. The relaxation runs in the plane-wave basis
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
We compute them from the linear response of the wavefunctions to a strain, in
one calculation and with no strained cells, with
`silicon.get_elastic_constants()`:

```python
silicon = Calculator.from_file("docs/figures/stress_eos/si-elastic.in",
                               pseudo_dir="tests/data/pseudo")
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
cell against each other, and this internal relaxation lowers $C_{44}$.

!!! note "Limits"
    The elastic constants work with norm-conserving, ultrasoft and PAW datasets. For an
    ultrasoft or PAW dataset they need every k-point in memory at once. In
    `memory_mode='memory'`, the default, the code then holds every k-point for this
    step. On a CPU this costs what `memory_mode='speed'` costs. On a GPU, or with a
    streamed wavefunction store, it puts all the wavefunctions on the card, and it
    gives a warning. The elastic constants also need the full k-mesh (`nosym`),
    so a symmetry-reduced k-set gives an error. The full k-mesh
    must also be an unshifted Monkhorst-Pack grid. A shifted grid with `nosym`
    gives an error, because a shifted grid does not have the symmetry of the
    crystal. They are clamped-ion only. The page about piezoelectric and strain responses has the
    other strain responses, which also work for ultrasoft and PAW.

    The elastic constants of an insulator also work with spin. For `nspin = 2` they
    work with the LDA and no magnetization, on all three kinds of dataset. Silicon
    with two equal spin channels gives the `nspin = 1` result to about 1e-13 with
    all three, when we converge the response far beyond the default (`tr2 = 1e-24`,
    and `tr2 = 1e-28` for PAW). For a noncollinear
    or spin-orbit run they work with no magnetization and a norm-conserving dataset.
    Silicon as a spinor without spin-orbit coupling gives the `nspin = 1` result to
    about 1e-13. With spin-orbit coupling, $C_{1111}$ of trigonal Se agrees with a
    five-point difference of the energy to 2e-8. A magnet gives an error, because
    we have not checked it. This is a nonzero `tot_magnetization`, and also an
    antiferromagnet, whose two spin densities differ while the total moment is
    zero. To find an antiferromagnet, the code compares the two spin densities of
    the SCF. A cell with no magnetization that you start with a moment keeps a
    small difference. On the silicon cells we tried, this difference is at most
    0.3 times the square root of `conv_thr` of the SCF. So the code accepts a
    difference up to the square root
    of `conv_thr`, and at least 1e-8, relative to the largest density. For
    example, at `conv_thr = 1e-6` it accepts up to 1e-3. The magnets we tried
    have 0.3 to 1. If you call `elastic_constants` yourself with `nspin = 2`,
    you give it the density of the SCF and `ground_state_conv_thr=scf.conv_thr`.
    Without the density it gives an error, and without `conv_thr` it accepts
    only 1e-8. A GGA at `nspin = 2`, a noncollinear magnetization and an ultrasoft or
    PAW spinor also give an error.

    A metal works if it uses a smearing, a norm-conserving dataset and
    `nspin = 1`. A metal with `nspin = 2` or with spinors gives an error.
    Tetrahedra give an error, and so does an ultrasoft or PAW dataset for a
    metal. A metal also needs every k-point in memory at once, and the code
    holds them in the same way. The highest band must
    be empty, so if it holds an occupation above 1e-12 at any k-point, the code
    gives an error and you increase `nbnd`. Fermi-Dirac smearing has a long tail,
    so it needs many more bands. On `al2-metal.in` with `degauss = 0.05` it needs
    `nbnd = 17`, where the default is 7. With 17 bands the elastic constants of
    this cell take about 70 s on one core, against 40 s with 10 bands. The other smearings need one band more than the
    default, or none. This limit also gives an error for some cases that would be
    right. There is one case it does not catch: a highest band between 4.97 and
    5.20 times `degauss` above the Fermi level for Gaussian smearing, or between
    4.47 and 5.20 for Marzari-Vanderbilt, passes the check, and if `nbnd` then
    splits a degenerate pair of bands, the elastic constants are 2.7e-6 to 7.0e-6
    off. On `al2-metal.in` the elastic constants agree with a five-point
    difference of the free energy to 2e-7 with Marzari-Vanderbilt smearing, and to
    about 1e-6 with Methfessel-Paxton, Gaussian or Fermi-Dirac smearing.

    A strain response that did not converge gives an error, because a diverged
    response gives an elastic tensor that is not even symmetric under
    $C_{ijkl} = C_{klij}$. This happens mainly on a slab with vacuum, where the
    response diverges at `alpha_mix = 0.7`. If you set `mixing_mode='linear'`,
    first try the default Anderson mixer. Otherwise use a larger
    `max_iterations` or a smaller `alpha_mix`, which you pass to
    `get_strain_response()`. `allow_unconverged=True` in
    `get_elastic_constants()` turns the error off for a diagnostic run.

    A potential-only meta-GGA (`tb09`, `bj06`) has no stress. Its total energy
    is not the minimum of any functional, so its derivative has no meaning.

    An electric field (`tefield` or `lelfield`) gives no stress, and so no
    `vc-relax`, as in `pw.x`.

    With k-point pools (`DEFUQUMAT_POOLS`) the stress works, but
    `get_stress(terms=True)` gives an error. The split into terms needs every
    k-point at once, and a pool holds only its share. In `memory_mode='memory'`
    the split also takes every k-point at once, so it needs more memory than the
    total stress.

    A `vc-relax` with `cell_dynamics = 'none'` gives an error. In `pw.x` this
    input keeps the cell fixed and moves only the ions, by damped dynamics. Our
    BFGS would also relax the cell and give another crystal. For the ions at a
    fixed cell you call `get_relax()` without `variable_cell`. The damped cell
    dynamics `'damp-w'` and `'damp-pr'` also give an error.

The notebooks for this page are
[15, the stress tensor](https://github.com/joselado/defuqumat/blob/master/notebooks/15_stress.ipynb),
[23, variable-cell relaxation](https://github.com/joselado/defuqumat/blob/master/notebooks/23_variable_cell_relaxation.ipynb)
and
[21, electrostriction and the elastic constants](https://github.com/joselado/defuqumat/blob/master/notebooks/21_electrostriction.ipynb).
