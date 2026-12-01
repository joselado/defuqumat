# A layer without its images: the 2D Coulomb cutoff

A plane-wave code puts a layer in a periodic cell, so the layer has copies above and below it,
separated by vacuum. Do these copies change the result? In this notebook we compute a monolayer
of hexagonal boron nitride with the 2D Coulomb cutoff of `pw.x`, `assume_isolated = '2D'`. The
cutoff removes the Coulomb interaction across the vacuum, so the layer sees only itself and its
in-plane neighbours.

The headline: the flat layer of the Quantum ESPRESSO test-suite gives $E = -26.70549012$ Ry,
the value of `pw.x` 7.5 on the same input, and the in-plane stress equal to the printed digits.
For a buckled layer, which has a dipole along $z$, the force on boron with the cutoff stays
within $10^{-4}$ Ry/bohr between cell heights of 22 and 48 bohr, while without the cutoff it
moves by $10^{-3}$ Ry/bohr, as $1/c$.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

def layer(c_bohr, buckling=0.0, cut=True, ecut_ry=40.0):
    qe = {'electrons': {'conv_thr': 1e-10}, **({'system': {'assume_isolated': '2D'}} if cut else {})}
    z = buckling / c_bohr                     # crystal coordinate of +-buckling bohr
    return Calculator.from_keywords(
        lattice='hexagonal', a=4.6895 * BOHR_TO_ANGSTROM, c=c_bohr * BOHR_TO_ANGSTROM,
        atoms=[('B', (0, 0, z)), ('N', (2 / 3, 1 / 3, -z))],
        pseudos={'B': 'B-PBE.upf', 'N': 'N-PBE.upf'}, pseudo_dir='../tests/data/pseudo',
        ecut=ecut_ry * RY_TO_EV, kmesh=(4, 4, 1), qe=qe, announce=False)
```

## The flat layer against `pw.x`

The cell of the test-suite input `ph_2d/scf.in`: the hBN lattice constant 4.6895 bohr, a cell
height of 40 bohr, 40 Ry. The stress of a layer is a stress of the cell, so only its in-plane
part has a meaning for the layer.


```python
flat = layer(40.0)
scf = flat.get_scf()
stress = np.asarray(flat.get_stress().tensor)
print(f"E          = {scf.total_energy:.8f} Ry   (pw.x 7.5: -26.70549012)")
print(f"sigma_xx   = {stress[0, 0]:.8f} Ry/bohr^3   (pw.x: -0.00028946)")
print(f"sigma_zz   = {stress[2, 2]:.8f} Ry/bohr^3   (pw.x: -0.00045249)")
```

    E          = -26.70549012 Ry   (pw.x 7.5: -26.70549012)
    sigma_xx   = -0.00028946 Ry/bohr^3   (pw.x: -0.00028946)
    sigma_zz   = -0.00045253 Ry/bohr^3   (pw.x: -0.00045249)


## How the cutoff works

The interaction $e^2/r$ is replaced by $e^2/r$ truncated at $|z| > l_z$, with $l_z = c/2$ half
the height of the cell. Its Fourier transform is the 3D one times a factor:

$$v(\mathbf G) = \frac{4\pi e^2}{G^2}\left[1 - e^{-|\mathbf G_\parallel| l_z}\cos(G_z l_z)\right].$$

On the reciprocal lattice of the cell $G_z l_z = \pi n$, so for $\mathbf G_\parallel = 0$ the
factor is 0 for even $n$ and 2 for odd $n$. These are the components that carry a dipole along
$z$ across the vacuum. For $\mathbf G_\parallel \neq 0$ the factor differs from 1 only by
$e^{-|\mathbf G_\parallel| l_z}$, which is about $10^{-14}$ here. The same factor goes into
the Hartree potential, the long-range part of the local pseudopotential and the Ewald sum, so
the forces and the stress come from the derivative of one energy.

## A layer with a dipole

We now move boron 0.3 bohr above the plane and nitrogen 0.3 bohr below it. The layer then has
a dipole along $z$. Without the cutoff, the field of the periodic copies of this dipole falls
as $1/c$, so the force on the atoms converges slowly with the vacuum. We use 60 Ry here: at
40 Ry the force moves by about $5\times10^{-4}$ Ry/bohr from one height to the next in both
cases, and in `pw.x` too, because the plane-wave basis of the layer changes with the height.


```python
heights = [22.0, 28.0, 36.0, 48.0]
force = {}
for cut in (True, False):
    force[cut] = []
    for c in heights:
        calc = layer(c, buckling=0.3, cut=cut, ecut_ry=60.0)
        calc.get_scf()
        force[cut].append(np.asarray(calc.get_forces().forces)[0, 2])
for c, f2d, f3d in zip(heights, force[True], force[False]):
    print(f"c = {c:4.0f} bohr   F_z(B) cutoff {f2d * 1e3:9.4f}   3D {f3d * 1e3:9.4f}  mRy/bohr")
```

    c =   22 bohr   F_z(B) cutoff -182.8974   3D -181.3478  mRy/bohr
    c =   28 bohr   F_z(B) cutoff -182.8441   3D -181.6980  mRy/bohr
    c =   36 bohr   F_z(B) cutoff -182.8714   3D -182.0210  mRy/bohr
    c =   48 bohr   F_z(B) cutoff -182.8589   3D -182.2413  mRy/bohr



```python
import matplotlib.pyplot as plt
x = 1 / np.array(heights)
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.plot(x, np.array(force[False]) * 1e3, 'o-', label='3D Coulomb interaction')
ax.plot(x, np.array(force[True]) * 1e3, 's-', label="2D cutoff")
ax.set_xlim(left=0)
ax.set_xlabel('1/c (1/bohr), c the height of the cell')
ax.set_ylabel('$F_z$ on B (mRy/bohr)')
ax.legend()
plt.tight_layout()
```


    
![png](69_two_dimensional_cutoff_files/69_two_dimensional_cutoff_6_0.png)
    


With the cutoff the force is flat in $1/c$, up to the small changes of the basis, as soon as the
vacuum is larger than what the layer and its pseudopotentials need. The code refuses a cell lower
than twice the 10 bohr radius of the pseudopotential mesh, as `pw.x` does. Without the cutoff the
force moves linearly in $1/c$, towards the value with the cutoff at $1/c = 0$, the isolated
layer.

What the cutoff does not do: it does not remove the dipole itself, so the potential in the vacuum
is still different on the two sides of the layer. It also does not apply to the linear response
here (phonons, the dielectric tensor), which gives an error with the cutoff.

The numbers against `pw.x` for an ultrasoft carbon trilayer and for a tilted layer with forces
along $x$ and $z$ are tested in `tests/unit/test_cutoff_2d.py`.
