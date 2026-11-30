# The orbital order of FeO

Which orbital does the one minority electron of Fe$^{2+}$ fill? In FeO each iron sits on a
site with a threefold axis along the body diagonal $[111]$ of the cube, the axis of the
antiferromagnetic order. Its $d$ shell splits into one singlet $a_{1g}$ and two doublets
$E_g$. With one electron in a doublet the ion has a second degree of freedom beside its spin:
which orbital of the doublet is filled. This is an orbital order, and you can think of it as a
pseudospin $\boldsymbol\tau$ of the doublet. For two real orbitals $|a\rangle$, $|b\rangle$ of
the doublet:

$$\tau^z = n_{aa} - n_{bb}, \qquad \tau^x = 2\,n_{ab}, \qquad \theta = \operatorname{atan2}(\tau^x, \tau^z),$$

meaning that a real orbital order is a point on a circle with the angle $\theta$.

In this notebook we read the orbital order of a DFT+U run in the local orbitals of the site,
we start two runs with the electron in chosen orbitals, and we hold the angle $\theta$ to get
the energy $E(\theta)$. The answer on a $2\times2\times2$ mesh: the electron in $a_{1g}$ along
$[111]$ is the lowest of the states we tried (real orbitals, in the undistorted cell), an
insulator. The electron in the $a_{1g}$-type orbital of
another body diagonal is a second insulating solution, 3.78 mRy higher. On finer meshes the
difference is 0.323 mRy ($4\times4\times4$) and 0.335 mRy ($6\times6\times6$). So the coarse
mesh makes this difference more than ten times too large, and we use it here only because it is
fast.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

feo = Calculator.from_keywords(
    lattice=8.19 * BOHR_TO_ANGSTROM * np.array([[0.5, 0.5, 1], [0.5, 1, 0.5], [1, 0.5, 0.5]]),
    atoms=[('O', (0.25,) * 3), ('O', (0.75,) * 3), ('Fe1', (0, 0, 0)), ('Fe2', (0.5,) * 3)],
    pseudos={'O': 'O.pz-rrkjus.UPF', 'Fe1': 'Fe.pz-nd-rrkjus.UPF', 'Fe2': 'Fe.pz-nd-rrkjus.UPF'},
    pseudo_dir='../tests/data/pseudo', ecut=30 * RY_TO_EV, ecutrho=240 * RY_TO_EV, kmesh=(2, 2, 2),
    nbands=20, smearing=0.01 * RY_TO_EV, spin='collinear', hubbard={'U': {'Fe1-3d': 4.3, 'Fe2-3d': 4.3}},
    qe={'system': {'starting_magnetization(2)': 0.5, 'starting_magnetization(3)': -0.5,
                   'hubbard_occ(2,1)': 6.0, 'hubbard_occ(3,1)': 6.0},
        'electrons': {'mixing_mode': 'plain', 'mixing_beta': 0.3, 'conv_thr': 1e-9}})
```

## The local orbitals of the site

The site group of each iron is $D_{3d}$, and the $d$ shell is $A_{1g} + 2E_g$. The two
doublets have the same symmetry, so the group alone does not say which pair is which. We name
them with a reference matrix, the projector on the cubic $e_g$ pair ($3z^2-r^2$ and
$x^2-y^2$). Then doublet 0 is the pair that comes from $t_{2g}$, doublet 1 is the cubic $e_g$
pair, and multiplet 2 is $a_{1g} = -(xy + yz + zx)/\sqrt3$. The vectors are in the order of the
real harmonics of `pw.x`, $z^2, -xz, -yz, x^2-y^2, xy$.

A seed puts the minority electron of each iron in one chosen orbital. The orbital
`doublet_seed(basis, atom, 0, theta)` is the point $\theta$ on the circle of doublet 0.


```python
from defuqumat.hubbard import seed_occupations                       # no get_ method builds a seed
from defuqumat.hubbard.orbitals import OrbitalBasis, complete_orbitals, doublet_seed  # the local orbitals

eg = np.diag([1.0, 0, 0, 1.0, 0])                     # the projector on 3z2-r2 and x2-y2
basis = OrbitalBasis.from_calculation(feo, reference={2: eg, 3: eg})
for m in basis.multiplets[2]:
    print(m.index, 'dimension', m.dimension, np.round(basis.vectors[2][m.index].T, 3) + 0.0)

def seed(calc, orbital):    # the minority electron of both irons in orbital(atom)
    return seed_occupations(calc.calculation, {
        atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(orbital(atom))) for atom in (2, 3)})
```

    0 dimension 2 [[ 0.     0.408  0.408  0.     0.816]
     [ 0.     0.707 -0.707  0.     0.   ]]
    1 dimension 2 [[1. 0. 0. 0. 0.]
     [0. 0. 0. 1. 0.]]
    2 dimension 1 [[ 0.     0.577  0.577  0.    -0.577]]


## Two seeds, and the group that keeps each one

The run averages the occupation matrix over the symmetry group at every iteration. If the
group moves the seed, the order is averaged away at the first iteration. So each seed runs on
a calculator whose group keeps it, `feo.with_seed_group(seed)`. The $a_{1g}$ orbital along
$[111]$ keeps all 12 operations of the cell. The orbital at $\theta = 0$ of doublet 0 keeps
only 4 of them.

We print, for the minority channel of the first iron, the filling of each multiplet and the
element between $a_{1g}$ and the first orbital of doublet 0.


```python
orbitals = {'a1g': lambda atom: basis.vectors[atom][2][:, 0],
            'doublet 0, theta = 0': lambda atom: np.real(doublet_seed(basis, atom, 0, 0.0))}
energy = {}
for name, orbital in orbitals.items():
    seeded = feo.with_seed_group(seed(feo, orbital))
    scf = seeded.get_scf(starting_ns=seed(seeded, orbital))
    order = scf.orbital_order(basis)[2]['minority']
    energy[name] = scf.total_energy
    print(f"{name:21s} {seeded.calculation.symmetries.nsym:2d} operations  E = {scf.total_energy:.8f} Ry"
          f"  fillings {np.round(order.fillings, 3)}  a1g-doublet {order.blocks[(0, 2)][0, 0]:+.3f}"
          f"  tau {np.round(order.tau[0], 3) + 0.0}")
print(f"difference {(energy['doublet 0, theta = 0'] - energy['a1g']) * 1e3:.3f} mRy")
```

    a1g                   12 operations  E = -174.53741692 Ry  fillings [0.208 0.582 0.984]  a1g-doublet +0.000  tau [0. 0. 0.]


    doublet 0, theta = 0   4 operations  E = -174.53363671 Ry  fillings [0.913 0.587 0.271]  a1g-doublet +0.342  tau [0.    0.    0.706]
    difference 3.780 mRy


The $a_{1g}$ run keeps the full group and fills $a_{1g}$ with 0.984 of an electron. The
second run keeps its electron in doublet 0, with $\tau^z \approx 0.71$ and $\theta = 0$, but
it also mixes in $a_{1g}$: the element between them is 0.342. The orbital it fills is close to
the $a_{1g}$-type orbital $(\pm xy \pm yz \pm zx)/\sqrt3$ of the body diagonal $[11\bar1]$, not of
$[111]$. The cell is cubic in its geometry, and only the magnetic order singles out $[111]$.
So this difference is how much the magnetic order prefers the orbital along its own axis. Both
runs are insulators.

## The energy against the angle

Now we move the order along the circle. A penalty $(\lambda/2)\,\tau_\perp^2$ on the part of
$\tau$ perpendicular to a target direction holds the angle and leaves the length $|\tau|$ free.
The reported total energy has no penalty in it. A penalty does not reach its target, so we
read the angle that the run reached, not the target. At $\lambda = 1$ Ry it misses by about
0.4 degrees.

The angles away from the multiples of 60 degrees are kept only by the inversion, so this walk runs on
a calculator with the group of a seed at 30 degrees (2 operations). We start from the state at
$\theta = 0$, and each held run starts from the one before. At 60 degrees the order sits on
the mirror line of the site, where the two ways of mixing in $a_{1g}$ meet. There we start
from the orbital at 60 degrees itself, `doublet_seed(basis, atom, 0, 60 degrees)`, as the runs
on the $4\times4\times4$ mesh did. A walk in steps of 5 degrees from 45 degrees reaches the
same state, while a single step from 45 to 60 degrees ends on another held state 0.56 mRy
higher, so near 60 degrees small steps or this seed are needed.


```python
at = lambda angle: lambda atom: np.real(doublet_seed(basis, atom, 0, np.radians(angle)))
both = lambda angle: {2: (0, np.radians(angle)), 3: (0, np.radians(angle))}
walk = feo.with_seed_group(seed(feo, at(30)))
start = walk.get_scf(starting_ns=seed(walk, at(0)))
theta, held, state = [0.0], [0.0], walk
for target in (15, 30, 45, 60):
    if target < 60:
        state = state.with_orbital_constraint(basis, both(target), penalty=1.0)
        scf = state.get_scf()
    else:
        rim = feo.with_seed_group(seed(feo, at(30))).with_orbital_constraint(basis, both(60), penalty=1.0)
        scf = rim.get_scf(starting_ns=seed(rim, at(60)))
    record = scf.orbital_constraints[0]
    theta.append(np.degrees(record.theta))
    held.append((scf.total_energy - start.total_energy) * 1e3)
    print(f"target {target:2d}  theta {theta[-1]:7.3f}  {record.verdict:5s}  E - E(0) {held[-1]:+.3f} mRy"
          f"  slope {record.slope_theta * 1e3:+.3f} mRy/rad")
```

    target 15  theta  14.767  held   E - E(0) +0.530 mRy  slope +2.035 mRy/rad


    target 30  theta  29.567  held   E - E(0) +2.058 mRy  slope +3.817 mRy/rad


    target 45  theta  44.455  held   E - E(0) +4.392 mRy  slope +5.043 mRy/rad


    target 60  theta  59.999  held   E - E(0) +6.674 mRy  slope +0.008 mRy/rad


We plot $E(\theta)$ for the two irons held at the same angle. As a reference we add the same
curve on the $4\times4\times4$ mesh, from runs made in the same way.


```python
import matplotlib.pyplot as plt

fine_theta = [0.0, 9.944, 19.897, 29.870, 39.876, 49.922, 60.0]          # 4x4x4, both irons
fine_energy = [0.0, 0.1019, 0.3965, 0.8508, 1.3899, 1.8654, 2.0629]     # mRy
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.plot(theta, held, 'o-', label='2x2x2 (this notebook)')
ax.plot(fine_theta, fine_energy, 's--', label='4x4x4')
ax.set_xlabel('theta of both irons (degrees)')
ax.set_ylabel('E(theta) - E(0) (mRy)')
ax.legend()
plt.tight_layout()
```


    
![png](65_orbital_order_files/65_orbital_order_10_0.png)
    


## Reading the result

The minimum is at $\theta = 0$ and the maximum is at 60 degrees. The curve has a period of 120
degrees, because the threefold axis turns $\theta$ by 120 degrees, and it is even in $\theta$,
because a mirror of the site sends $\theta$ to $-\theta$. So the first term the site allows is
$\cos 3\theta$, and on the $4\times4\times4$ mesh a fit gives
$E = a + b\cos3\theta + c\cos6\theta$ with $b = -1.021$ mRy and $c = +0.087$ mRy.

This energy is not the energy of one ion. The orbital orders of the two irons also couple:
on the $4\times4\times4$ mesh the two irons on two different body diagonals, $(0, 120)$
degrees, cost 0.369 mRy more than both on the same one. So half of $E(60) - E(0)$ is not an
energy per iron.

| | $2\times2\times2$ | $4\times4\times4$ |
|---|---|---|
| $E$(doublet 0, $\theta = 0$) $- E(a_{1g})$ | 3.780 mRy | 0.323 mRy |
| $E(30) - E(0)$, both irons | 2.058 mRy | 0.851 mRy |
| $E(60) - E(0)$, both irons | 6.674 mRy | 2.063 mRy |

The coarse mesh gets the order of the states right, and the minimum and the maximum of the
curve at the same angles. The numbers are not converged: the $2\times2\times2$ mesh makes the
first difference about twelve times too large and the curve about three times too large. For
numbers you would use, run on $4\times4\times4$ or finer.

The checks of these calls are in the test suite: `tests/unit/test_orbital_basis.py` (the
basis, the seeds and the group of a seed), `tests/unit/test_orbital_constraint.py` (the
penalty and its slope), and the slow files `tests/regression/test_orbital_seed_scf.py` and
`tests/regression/test_feo_held_orbital.py` (the runs of FeO).
