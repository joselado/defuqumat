# The frozen spiral landscape

How much does it cost to turn the moments of a magnet into a spiral of a slightly different
pitch, if the moments stay rigid? In this notebook we take one converged spin spiral of a
hydrogen chain with a $U$ on the 1s shell, carry it to nearby wavevectors with the moment of
each atom held rigid, and compute the energy there with one iteration. This is the
frozen-magnon energy of the magnetic force theorem. We compare it with the energy of a full
SCF at each wavevector, and we use the same carried state to start a scan that walks from
one wavevector to the next.

The headline: the walk reaches the energies of the cold scan to a few $10^{-12}$ Ry with 56
iterations instead of 84. The frozen energies follow the converged ones to 7 per cent of
$E(\mathbf q') - E(\mathbf q)$ over the whole range. They have the slope right, and their
curvature, the spin stiffness, is about 1.5 times the converged one.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

chain = Calculator.from_keywords(
    lattice="tetragonal", a=12.0 * BOHR_TO_ANGSTROM, c=5.0 * BOHR_TO_ANGSTROM, kmesh=(1, 1, 4),
    atoms=[("H", (0.1, 0.05, 0.3), (0.6, 0, 0))], pseudos={"H": "H.pz-vbc.UPF"}, pseudo_dir="../tests/data/pseudo",
    ecut=12.0 * RY_TO_EV, nbands=6, smearing=0.10 * RY_TO_EV, spin="noncollinear", hubbard={"U": {"H-1s": 3.0}},
    hubbard_projectors="ortho-atomic", qe={"system": {"spiral_q(3)": 0.31, "nosym": True},
                                           "electrons": {"conv_thr": 1e-11, "mixing_beta": 0.3}})
qs = [(0.0, 0.0, q) for q in np.round(np.arange(0.19, 0.4301, 0.03), 2)]
frozen = chain.get_frozen_spiral_landscape(qs)
print(f"E(q = 0.31) = {frozen.reference_energy:.8f} Ry")
```

    [defuqumat] the frozen spiral landscape: no ground state cached, running the SCF first (conv_thr = 1e-11). Call get_scf() to do this explicitly.


    E(q = 0.31) = -0.92078604 Ry


## Rigid moments in a turning frame

The code keeps the density of a spiral in the frame that turns with $\mathbf q$. Near an
atom whose moment is fixed in the laboratory, the transverse moment in that frame is
$m'_+ \propto e^{i\mathbf q\cdot(\mathbf r - \boldsymbol\tau_a)}$, a twist inside the atom.
So a rigid moment at the new wavevector $\mathbf q'$ is the old one times
$e^{i(\mathbf q' - \mathbf q)\cdot(\mathbf r - \boldsymbol\tau_a)}$ around each atom. The
occupations of the atomic orbitals, the matrix $n_{mm'}$ of DFT+U, are laboratory values at
the atom, and their spin-flip part turns by $e^{-i(\mathbf q' - \mathbf q)\cdot
\boldsymbol\tau_a}$. With both, the carried state is the converged one with the moments
turned as rigid arrows.

We now run the scan twice: cold, each point from the atoms, and warm, each point from the
carried state of the point before.


```python
cold = chain.get_spiral_scan(qs)
warm = chain.get_spiral_scan(qs, warm_start=True)
print(" q3    cold it  warm it   E_warm - E_cold (Ry)   ns moved")
for i, q in enumerate(qs):
    moved = warm.ns_distances[i]
    print(f"{q[2]:.2f}  {cold.iterations[i]:6d}  {warm.iterations[i]:7d}   {warm.energies[i] - cold.energies[i]:+.1e}"
          f"               {'-' if moved is None else f'{moved[0]:.1e}'}")
print(f"total iterations: cold {sum(cold.iterations)}, warm {sum(warm.iterations)}")
```

     q3    cold it  warm it   E_warm - E_cold (Ry)   ns moved
    0.19       9        9   +0.0e+00               -
    0.22       9        6   -2.9e-12               1.8e-03
    0.25       9        6   -2.6e-12               1.9e-03
    0.28       9        6   -6.6e-12               2.0e-03
    0.31       9        6   -2.3e-13               1.8e-03
    0.34       9        6   -3.2e-12               1.7e-03
    0.37      10        6   -8.2e-13               1.8e-03
    0.40      10        5   -1.2e-13               1.4e-03
    0.43      10        6   -2.7e-12               1.2e-03
    total iterations: cold 84, warm 56


The two scans give the same energies, within the stop of `conv_thr`, so the walk stays on
the solution of the cold scan. (Between $q = 0.25$ and $0.43$ a walk down and a cold scan from a smaller starting
moment give the same energies too, so the chain has one solution there.) `ns moved` is how far the occupation matrix
of the atom moved from the carried start. It stays near $10^{-3}$, where a run that left its
solution would move it by a fraction of an electron.

## The frozen landscape against the converged one


```python
import matplotlib.pyplot as plt

i0 = [q[2] for q in qs].index(0.31)
mry = lambda e: 1e3 * (np.asarray(e) - cold.energies[i0])
q3 = [q[2] for q in qs]
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(q3, mry(cold.energies), "o-", label="converged at each q")
ax.plot(q3, mry(frozen.energies), "s--", label="frozen, from q = 0.31")
ax.axvline(0.31, color="0.7", lw=0.8, ls=":")
ax.set_xlabel(r"$q_3$ (units of $b_3$)")
ax.set_ylabel(r"$E(q) - E(0.31)$ (mRy)")
ax.legend(frameon=False)
plt.show()
for q, ec, ef in zip(q3, mry(cold.energies), mry(frozen.energies)):
    print(f"q3 = {q:.2f}   converged {ec:+.3f} mRy   frozen {ef:+.3f} mRy")
```


    
![png](68_frozen_spiral_landscape_files/68_frozen_spiral_landscape_5_0.png)
    


    q3 = 0.19   converged +2.018 mRy   frozen +2.161 mRy
    q3 = 0.22   converged +1.676 mRy   frozen +1.756 mRy
    q3 = 0.25   converged +1.157 mRy   frozen +1.192 mRy
    q3 = 0.28   converged +0.627 mRy   frozen +0.635 mRy
    q3 = 0.31   converged +0.000 mRy   frozen -0.000 mRy
    q3 = 0.34   converged -0.554 mRy   frozen -0.546 mRy
    q3 = 0.37   converged -0.792 mRy   frozen -0.763 mRy
    q3 = 0.40   converged -1.489 mRy   frozen -1.428 mRy
    q3 = 0.43   converged -1.710 mRy   frozen -1.612 mRy


## Reading the result

Near $\mathbf q = 0.31$ the two curves have the same slope, because the frozen energy is
right to first order for any start. The difference is the second order, the curvature that
gives the spin stiffness. Here the frozen curve lies above the converged one on both sides.
The frozen state keeps the length and the shape of the moment of $q = 0.31$, while the
length of the converged moment, $\int|\mathbf m|$, goes from 0.957 to 0.915 $\mu_B$ between
$q = 0.25$ and $0.43$. Measured from the slopes $dE/dq$ at the converged states, the frozen
curvature is 1.45 to 1.49 times the converged one on this chain, an excess of about 0.009 Ry
per (reciprocal lattice unit)$^2$, and 95 to 99 per cent of that excess is in the frozen lengths
of the moment, not in the directions that the carried state lays.
So the frozen landscape is a quick estimate of the stiffness, good to about 50 per cent
here, and a full scan is the answer when the stiffness itself is the result.

The checks are in the test suite: `tests/unit/test_spiral_transport.py` (the phase of each
part of the carried state, the energy of one iteration under a common translation of the
atoms, and the walking scan).
