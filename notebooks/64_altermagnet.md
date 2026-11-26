# An altermagnet: the symmetry that swaps the spins

What is the symmetry group of a collinear antiferromagnet? Some operations of the crystal
keep every moment in place. Others carry the up sublattice onto the down sublattice. These
are symmetries only together with a swap of the two spin channels, $n_\uparrow \leftrightarrow
n_\downarrow$. With `use_spinflip = .true.` the code keeps them, as `pw.x` does with the same
keyword.

In NiO the two sublattices are related by a translation, and the extra operations add
nothing new. In an altermagnet they are related by a rotation. Then the extra operations
say something about the bands: the up band at $\mathbf k$ is the down band at the rotated
point $C\mathbf k$,

$$\varepsilon_{n\uparrow}(\mathbf k) = \varepsilon_{n\downarrow}(C\mathbf k),$$

while at $\mathbf k$ itself the two channels are split, with zero net moment. This spin
splitting is what spin-resolved ARPES looks for in RuO$_2$ and MnTe. We take a rutile toy:
hydrogen on the two cation sites with opposite moments, and hydrogen on the four ligand
sites. The energy agrees with `pw.x` to the eight digits it prints, with the group doubled
from 8 to 16 operations in both codes.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

u = 0.3   # the ligand coordinate, and the moments in Bohr magnetons
atoms = [('H', (0, 0, 0), 0.8), ('H', (0.5, 0.5, 0.5), -0.8),
         ('H', (u, u, 0), 0.4), ('H', (1 - u, 1 - u, 0), 0.4),
         ('H', (0.5 + u, 0.5 - u, 0.5), -0.4), ('H', (0.5 - u, 0.5 + u, 0.5), -0.4)]
rutile = {flip: Calculator.from_keywords(
    lattice=np.diag([12.0, 12.0, 8.0]) * BOHR_TO_ANGSTROM, atoms=atoms,
    pseudos={'H': 'H.pz-vbc.UPF'}, pseudo_dir='../tests/data/pseudo', ecut=20 * RY_TO_EV,
    kmesh=(3, 3, 2), smearing=0.005 * RY_TO_EV, spin='collinear',
    qe={'control': {'use_spinflip': flip}, 'electrons': {'conv_thr': 1e-12}}) for flip in (False, True)}
```

## The group with and without the swap

We run the same cell twice. Without the swap the code keeps only the operations that map
each sublattice onto itself. With it, the four-fold rotation followed by a half translation,
which carries one cation onto the other, comes back. The energy must not change, and the
k-points must go down.


```python
pw_x = {False: (8, 4, -5.68747467), True: (16, 3, -5.68747467)}   # pw.x 7.5, same cell
print('use_spinflip  operations  k per spin   E (Ry)          pw.x')
for flip, calc in rutile.items():
    scf = calc.get_scf()
    nsym, nk = calc.system.symmetry_group().nsym, len(calc.system.kpoints.weights) // 2
    print(f'{flip!s:>12}  {nsym:10d}  {nk:10d}   {scf.total_energy:.10f}   {pw_x[flip]}')
moments = np.asarray(rutile[True].get_scf().site_moments)[:, 0]
print('site moments (mu_B):', np.round(moments, 3))
```

    use_spinflip  operations  k per spin   E (Ry)          pw.x


           False           8           4   -5.6874746662   (8, 4, -5.68747467)


            True          16           3   -5.6874746662   (16, 3, -5.68747467)
    site moments (mu_B): [ 0.71  -0.71   0.749  0.749 -0.749 -0.749]


The two runs give the same energy, and `pw.x` gives the same counts. The net moment is zero,
and each cation carries the same moment with opposite signs.

## The spin splitting

We now compute the bands of the two channels along the two diagonals of the square,
$\Gamma \to (1/2, 1/2, 0)$ and $\Gamma \to (1/2, -1/2, 0)$. These two lines are exchanged by
the four-fold rotation. In an ordinary antiferromagnet the two channels would be degenerate
everywhere. Here they are not.


```python
from defuqumat.system.kpoints import KPoints

t = np.linspace(0, 0.5, 21)
cell = rutile[True].system.cell
lines = {'G to (1/2, 1/2, 0)': np.c_[t, t, 0 * t], 'G to (1/2, -1/2, 0)': np.c_[t, -t, 0 * t]}
bands = {name: rutile[True].get_bands(KPoints.from_crystal(k, np.ones(len(k)), cell))
         for name, k in lines.items()}
ef = rutile[True].get_scf().fermi_energy
```


```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, (name, b) in zip(axes, bands.items()):
    e = (np.asarray(b.eigenvalues_by_spin) - ef) * RY_TO_EV
    for n in range(3):
        ax.plot(t, e[0, :, n], color='tab:blue', label='up' if n == 0 else None)
        ax.plot(t, e[1, :, n], color='tab:orange', ls='--', label='down' if n == 0 else None)
    ax.set_title(name); ax.set_xlabel('t (k = t, +-t, 0)')
axes[0].set_ylabel('E - E_F (eV)'); axes[0].legend()
plt.tight_layout()
```


    
![png](64_altermagnet_files/64_altermagnet_6_0.png)
    



```python
up, down = (np.asarray(bands['G to (1/2, 1/2, 0)'].eigenvalues_by_spin)[:, :, 0] - ef) * RY_TO_EV
up2, down2 = (np.asarray(bands['G to (1/2, -1/2, 0)'].eigenvalues_by_spin)[:, :, 0] - ef) * RY_TO_EV
print(f'largest splitting of the lowest band: {np.abs(up - down).max() * 1e3:.1f} meV')
print(f'up on one diagonal minus down on the other: {np.abs(up - down2).max():.1e} eV')
```

    largest splitting of the lowest band: 156.6 meV
    up on one diagonal minus down on the other: 1.1e-13 eV


The lowest band of the two channels splits away from $\Gamma$, and the splitting changes
sign between the two diagonals: on one diagonal up is below down, on the other it is above.
Up on one diagonal equals down on the other. This is the $d$-wave pattern of an altermagnet,
fixed by the rotation that maps one sublattice onto the other. The toy is not a real
material, and its bands are narrow because the atoms are 5 bohr apart, so the numbers are
not those of RuO$_2$. The pattern is the same, because it comes from the symmetry.

The checks of the swap itself (the density, the projector occupations of an ultrasoft or
PAW dataset and the Hubbard occupation matrix, each against the run without the flip and
against `pw.x`) are in `tests/unit/test_spin_flip_symmetry.py`.
