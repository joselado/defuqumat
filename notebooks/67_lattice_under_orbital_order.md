# The lattice under an orbital order

Does an orbital order push on the atoms? When the electron of an ion fills one orbital of a
degenerate set, the charge around the ion is no longer as symmetric as the crystal. Then the
neighbours feel a force that the symmetric crystal does not allow. This is the cooperative
Jahn-Teller effect, and it is seen as a lattice distortion in x-ray diffraction and as shifted or
split phonon lines in Raman and infrared spectra.

In this notebook we take the phonons at $\Gamma$ from the forces of displaced crystals, the
finite-displacement route. The force constants are

$$C_{I\alpha,J\beta} = \frac{\partial^2 E}{\partial u_{I\alpha}\partial u_{J\beta}}
\approx -\frac{F_{J\beta}(u_{I\alpha} = +h) - F_{J\beta}(u_{I\alpha} = -h)}{2h},$$

meaning that each column is the change of all forces when one atom moves by $\pm h$. Each
displaced crystal is one SCF, so the route works wherever the forces work, also with a Hubbard
$U$. We check it on silicon against the linear response, and then we look at FeO with its
minority electron in two different orbitals.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

silicon = Calculator.from_keywords(
    lattice="fcc", a=5.43, atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="../tests/data/pseudo",
    ecut=16 * RY_TO_EV, kmesh=(4, 4, 4), qe={"electrons": {"conv_thr": 1e-12}})
finite = silicon.get_phonons(method="finite")
linear = silicon.get_phonons()
print("finite displacements:", np.round(finite.frequencies, 3), "cm^-1")
print("linear response:     ", np.round(linear.frequencies, 3), "cm^-1")
```

    [defuqumat] the finite-displacement phonons: no ground state cached, running the SCF first (conv_thr = 1e-12). Call get_scf() to do this explicitly.


    finite displacements: [  2.059   2.059   2.059 516.821 516.821 516.821] cm^-1
    linear response:      [  3.488   3.488   3.488 516.851 516.851 516.851] cm^-1


The optical mode of silicon, the Raman line, is the same in the two routes to a few hundredths
of a cm$^{-1}$. By symmetry the code moved only one of the two atoms, in three directions and two
signs, so this took six SCF runs. The three acoustic modes should be at zero. Here they are at a
few cm$^{-1}$ in both routes, because the energy changes a little when the atoms move relative to
the real-space grid. The finite route cannot resolve this small number better than its own
noise, which is the force error divided by $2h$.

## FeO with two orbital orders

FeO is a rock-salt antiferromagnet, and the magnetic order makes the cell rhombohedral, along
$[111]$. With a $U$ on the iron $3d$ shell, the one minority electron of each Fe$^{2+}$ can sit in
different orbitals, and each choice is a different self-consistent state. We take two of them.
In state b both irons hold the $a_{1g}$ orbital along $[111]$, which keeps the threefold axis. In
state m the first iron holds an $e_g'$ orbital, which breaks the threefold axis, and the second
holds $a_{1g}$.


```python
from defuqumat.hubbard import seed_occupations                 # no get_ method builds a seed
from defuqumat.hubbard.orbitals import complete_orbitals       # the rest of the shell

a = 8.19 * BOHR_TO_ANGSTROM
feo = lambda: Calculator.from_keywords(
    lattice=a * np.array([[0.5, 0.5, 1], [0.5, 1, 0.5], [1, 0.5, 0.5]]),
    atoms=[("O", (0.25,) * 3), ("O", (0.75,) * 3), ("Fe1", (0, 0, 0)), ("Fe2", (0.5,) * 3)],
    pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF", "Fe2": "Fe.pz-nd-rrkjus.UPF"},
    pseudo_dir="../tests/data/pseudo", ecut=30 * RY_TO_EV, ecutrho=240 * RY_TO_EV,
    kmesh=(2, 2, 2), nbands=20, smearing=0.01 * RY_TO_EV, spin="collinear",
    hubbard={"U": {"Fe1-3d": 4.3, "Fe2-3d": 4.3}},
    qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": -0.5,
                   "hubbard_occ(2,1)": 6.0, "hubbard_occ(3,1)": 6.0, "nosym": True},
        "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-11}})
a1g = np.array([0, -1, -1, 0, 1]) / np.sqrt(3)     # (xy + yz + zx)/sqrt3, in z2, -xz, -yz, x2-y2, xy
egp = np.array([0, 1, 1, 0, 2]) / np.sqrt(6)       # (2xy - yz - zx)/sqrt6
states = {"b": (a1g, a1g), "m": (egp, a1g)}
calc = {}
for name, (first, second) in states.items():
    calc[name] = feo()
    seed = seed_occupations(calc[name].calculation, {
        2: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(first)),
        3: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(second))})
    calc[name].get_scf(starting_ns=seed, max_iterations=300)
```

Both oxygen atoms sit on the $[111]$ axis between the two irons. The threefold axis then forbids
any force on them perpendicular to $[111]$. We read the force on the first oxygen along
$[11\bar 2]$, a direction perpendicular to the axis.


```python
n = np.array([1, 1, -2]) / np.sqrt(6)
force = {name: np.asarray(calc[name].get_forces().forces) for name in states}
for name in states:
    print(f"state {name}: force on the first O along [11-2] = {force[name][0] @ n:+.2e} Ry/bohr")
```

    state b: force on the first O along [11-2] = -1.06e-06 Ry/bohr
    state m: force on the first O along [11-2] = +3.99e-03 Ry/bohr


In state b the force is zero to the accuracy of the run. In state m it is about
$4\times 10^{-3}$ Ry/bohr, so the order pushes the oxygen sideways. Is this number the slope of
the energy? We move the two oxygen atoms by $\pm h$ along $\pm[11\bar 2]$, a pattern that keeps
the inversion centre at the iron, and compute the energy at each end. Each displaced run starts
from the state at the centre, so it stays in the same orbital state.


```python
import matplotlib.pyplot as plt

h = np.array([-0.02, 0.0, 0.02])
fig, ax = plt.subplots(figsize=(5, 3.6))
for name, color in (("b", "C0"), ("m", "C3")):
    pos = np.asarray(calc[name].system.structure.positions)
    energy = []
    for step in h:
        moved = pos.copy()
        moved[0] += step * n
        moved[1] -= step * n
        energy.append(calc[name].with_positions(moved).get_scf(max_iterations=300).total_energy)
    energy = np.array(energy) - energy[1]
    slope = -(force[name][0] - force[name][1]) @ n
    print(f"state {name}: central difference {(energy[2] - energy[0]) / 0.04:+.4e}, "
          f"from the forces {slope:+.4e} Ry/bohr")
    ax.plot(h, 1e6 * energy, "o", color=color, label=f"state {name}")
    ax.plot(h, 1e6 * slope * h, "-", color=color, lw=1)
ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02])
ax.set_xlabel(r"oxygen displacement $h$ along $\pm[11\bar 2]$ (bohr)")
ax.set_ylabel(r"$E(h) - E(0)$ ($\mu$Ry)")
ax.legend()
plt.tight_layout()
```

    state b: central difference +7.9581e-11, from the forces +1.9675e-06 Ry/bohr


    state m: central difference -7.9844e-03, from the forces -7.9799e-03 Ry/bohr



    
![png](67_lattice_under_orbital_order_files/67_lattice_under_orbital_order_7_2.png)
    


The points are the energies, and the lines are the slope that the forces give at $h = 0$. In
state b the slope is zero and the energy is even in $h$, so both ends are higher by the same
amount. In state m the line is the tangent of the points at $h = 0$, and the central difference
of the two ends is the same slope to $5\times 10^{-6}$ Ry/bohr. So the force is the derivative of
the energy. The order pushes the two oxygen atoms along $[11\bar 2]$, with a slope of about
$8\times 10^{-3}$ Ry/bohr in this pattern. The small bend of the points away from the line is
the force constant of this displacement.

What we learn is that an orbital order that breaks a symmetry gives a force that the symmetric
crystal does not allow. A relaxation then moves the atoms, and with a $U$ every ionic step starts
from the occupation matrix of the step before, so the relaxation stays in the orbital state it
started from. Note that in the ordered state with the same orbital on both irons (state c of
notebook 65) all these forces are zero, because a translation that swaps the two irons and their
spins is still a symmetry. There the order couples to a strain of the cell.

The checks behind this notebook are in `tests/unit/test_finite_phonons.py`,
`tests/unit/test_relax_carries_ns.py` and `tests/regression/test_finite_phonons.py`.
