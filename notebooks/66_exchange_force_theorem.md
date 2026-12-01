# The exchange of FeO from one state

How strongly do the iron moments of FeO couple, bond by bond? In this notebook we compute the
exchange $J_{ij}$ from one converged antiferromagnetic state, by the magnetic force theorem. We
turn the exchange field of two atoms by a small angle and take the second derivative of the band
energy. The model is

$$E = E_0 - \sum_{\langle ij\rangle} J_{ij}\,\mathbf e_i\cdot\mathbf e_j ,$$

with each pair counted once and unit vectors, so $J > 0$ is ferromagnetic. The calculation runs
on Wannier functions of the two spin channels, so it gives every bond, $J(\mathbf q)$ and the
part of each bond carried by each pair of orbitals.

The headline: the 180 degree Fe-O-Fe bond of the second shell is the exchange of FeO,
$J_2 = -15.4$ meV, more than ten times any bond of the first shell. The theorem gives 86.0 meV per iron for the
energy of the ferromagnet above the antiferromagnet, where the two total energies give 68.6 meV
and a route with no Wannier function, the static spin susceptibility, gives 78.5 $\pm$ 1 meV on the same 4x4x4 mesh.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV, BOHR_TO_ANGSTROM

feo = {second: Calculator.from_keywords(
    lattice=8.19 * BOHR_TO_ANGSTROM * np.array([[0.5, 0.5, 1], [0.5, 1, 0.5], [1, 0.5, 0.5]]),
    atoms=[('O', (0.25,) * 3), ('O', (0.75,) * 3), ('Fe1', (0, 0, 0)), ('Fe2', (0.5,) * 3)],
    pseudos={'O': 'O.pz-rrkjus.UPF', 'Fe1': 'Fe.pz-nd-rrkjus.UPF', 'Fe2': 'Fe.pz-nd-rrkjus.UPF'},
    pseudo_dir='../tests/data/pseudo', ecut=30 * RY_TO_EV, ecutrho=240 * RY_TO_EV, kmesh=(4, 4, 4),
    nbands=20, smearing=0.01 * RY_TO_EV, spin='collinear', hubbard={'U': {'Fe1-3d': 4.3, 'Fe2-3d': 4.3}},
    qe={'system': {'starting_magnetization(2)': 0.5, 'starting_magnetization(3)': second,
                   'hubbard_occ(2,1)': 6.0, 'hubbard_occ(3,1)': 6.0},
        'electrons': {'mixing_mode': 'plain', 'mixing_beta': 0.3, 'conv_thr': 1e-9}}) for second in (-0.5, 0.5)}
```

## The state

We start the minority electron of each iron in the $a_{1g}$ orbital along $[111]$, the lowest
orbital state of FeO (notebook 65), on a calculator whose group keeps that start. We run the
antiferromagnet and, for the comparison at the end, the ferromagnet.


```python
from defuqumat.hubbard import seed_occupations                       # no get_ method builds a seed
from defuqumat.hubbard.orbitals import complete_orbitals             # the orbital of the seed

a1g = np.array([0, 1, 1, 0, -1]) / np.sqrt(3)       # -(xy + yz + zx)/sqrt3, in z2, -xz, -yz, x2-y2, xy
seed = lambda calc: seed_occupations(calc.calculation, {
    atom: (np.ones(5), [1, 0, 0, 0, 0], complete_orbitals(a1g)) for atom in (2, 3)})
scf = {}
for second, calc in feo.items():
    feo[second] = calc.with_seed_group(seed(calc))
    scf[second] = feo[second].get_scf(starting_ns=seed(feo[second]))
afm = feo[-0.5]
mev = RY_TO_EV * 1e3
print(f"E_FM - E_AF per Fe = {(scf[0.5].total_energy - scf[-0.5].total_energy) / 2 * mev:.1f} meV")
```

    E_FM - E_AF per Fe = 68.6 meV


## The exchange by the force theorem

The two spin channels are made into Wannier functions on the same trial orbitals: Fe $s$ and
$d$, O $p$, projection only. The exchange field of an atom is its part of
$\Delta = H^\uparrow - H^\downarrow$. With `vertex='bond'` (the default) an atom turns its own
block, its elements to the oxygen functions and half of its elements to the other iron.
`vertex='onsite'` turns the block of the atom alone, as the two published implementations on local orbitals do (arXiv:2009.01910 and arXiv:1710.07533). The run warns
that the elements between iron and oxygen carry a large part of the torque, so here $J$ depends on
how they turn.


```python
import warnings

ef = scf[-0.5].fermi_energy * RY_TO_EV
options = dict(num_bands=24, dis_win=(ef - 15.0, None), dis_froz=(ef - 15.0, ef + 2.0),
               engine_options=dict(guiding_centres=True))
ex = {}
with warnings.catch_warnings():
    warnings.simplefilter('ignore')     # the warning about the iron-oxygen elements, read above
    for vertex in ('bond', 'onsite'):
        ex[vertex] = afm.get_exchange(18, ['Fe1:s;d', 'Fe2:s;d', 'O:p'], vertex=vertex, **options)
for vertex, r in ex.items():
    shells = [f"{length * BOHR_TO_ANGSTROM:.3f} A: " + ', '.join(sorted(
        {f'{a}-{b} {j * mev:+.3f}' for a, b, R, v, l, j, f in rows})) for length, mean, spread, rows in r.shells()[:2]]
    print(f"{vertex:6s} J'_12(0) = {r.jq_mesh_mev[0, 0, 1].real:+.2f} meV;  " + ';  '.join(shells))
```

    bond   J'_12(0) = -86.04 meV;  3.065 A: 2-2 +1.035, 2-3 +1.407, 3-3 +1.035;  4.334 A: 2-3 -15.447
    onsite J'_12(0) = -114.03 meV;  3.065 A: 2-2 +0.306, 2-3 -0.549, 3-3 +0.306;  4.334 A: 2-3 -17.981


The second shell, six bonds at 4.334 A along the cube axes through an oxygen, is the exchange
of FeO, and it is antiferromagnetic. The first shell, twelve bonds at 3.065 A, is small. Its sign
depends on the vertex.

## $J(\mathbf q)$

$J'_{ab}(\mathbf q) = \sum_{\mathbf R} e^{2\pi i\mathbf q\cdot\mathbf R} J_{ab}(\mathbf R)$ is a
$2\times2$ matrix for the two iron sublattices. In the classical model the largest eigenvalue
over all $\mathbf q$ is the Luttinger-Tisza bound: the model prefers the wavevector where it
sits, and the computed order is $\mathbf q = 0$ with opposite moments on the two sublattices.
We plot the two eigenvalues along a path in units of the reciprocal vectors of the
antiferromagnetic cell, for the two vertices, and print the bound.


```python
import matplotlib.pyplot as plt

path = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0.5], [0, 0, 0]]
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for vertex, style in (('bond', '-'), ('onsite', '--')):
    points, jq = ex[vertex].along(path, n=20)
    values = np.linalg.eigvalsh(jq) * mev
    ax.plot(values[:, 1], style, color='tab:blue', label=f"{vertex}, upper")
    ax.plot(values[:, 0], style, color='tab:orange', label=f"{vertex}, lower")
ax.set_xticks([0, 20, 40, 60], ['0', '(1/2,1/2,1/2)', '(1/2,0,1/2)', '0'])
ax.set_ylabel("eigenvalues of J'(q) (meV)")
ax.legend(fontsize=8)
plt.tight_layout()
for vertex, r in ex.items():
    lt = r.luttinger_tisza()
    print(f"{vertex:6s} largest at q = {np.round(lt.q, 3)}: {lt.value * mev:.1f} meV; at the computed order {lt.reference * mev:.1f} meV")
```

    bond   largest at q = [0.5 0.  0.5]: 89.2 meV; at the computed order 84.1 meV
    onsite largest at q = [0. 0. 0.]: 107.6 meV; at the computed order 107.6 meV



    
![png](66_exchange_force_theorem_files/66_exchange_force_theorem_7_1.png)
    


## Which orbitals carry the bond

The force theorem also splits one bond over the functions of its two atoms. We take the second
shell bond from Fe1 to Fe2 two cells away along the first lattice vector, and sum the table over
the three $t_{2g}$-like and the two $e_g$-like functions of each iron (the Wannier functions are in
the cubic axes, $d_{z^2}, d_{xz}, d_{yz}, d_{x^2-y^2}, d_{xy}$ after the $s$ function). The split
depends on how the four orbital indices are contracted, and the sum does not.


```python
table = ex['bond'].orbital_resolved(2, 3, (-2, 0, 0), contraction='site') * mev
groups = {'s': [0], 'eg': [1, 4], 't2g': [2, 3, 5]}
print(f"J_23(-2, 0, 0) = {table.sum():+.3f} meV")
for gi, i in groups.items():
    print(f"  Fe1 {gi:3s}:", '  '.join(f"Fe2 {gj:3s} {table[np.ix_(i, j)].sum():+7.3f}" for gj, j in groups.items()))
```

    J_23(-2, 0, 0) = -15.447 meV
      Fe1 s  : Fe2 s    -0.012  Fe2 eg   +1.577  Fe2 t2g  -0.021
      Fe1 eg : Fe2 s    +1.577  Fe2 eg  -18.659  Fe2 t2g  +0.246
      Fe1 t2g: Fe2 s    -0.021  Fe2 eg   +0.246  Fe2 t2g  -0.379


## Reading the result

| route | $E_{FM} - E_{AF}$ per Fe | what it shares with this notebook |
|---|---|---|
| the two SCF energies | 68.6 meV | the states |
| the force theorem, bond vertex | 86.0 meV | |
| the force theorem, onsite vertex | 114.0 meV | |
| the static spin susceptibility, no Wannier function | 78.5 $\pm$ 1 meV | the antiferromagnetic state |

Two states fix one number: with each pair once, $E_{FM} - E_{AF} = -J'_{12}(0)$ per iron, every
shell included. The theorem is a derivative at the antiferromagnet, and the energies are a
difference between two states with different moments and gaps, so they need not agree. What
decides between the vertices is the susceptibility route, which turns the exchange field of each
iron in its sphere and has no Wannier function in it. The bond vertex is 10 to 15 per cent above
it on every mesh we ran (86.0 against 78.5 meV at 4x4x4, 96.2 against 84.1 at 6x6x6), and the
onsite vertex is further away. Neither route is converged in the k-mesh. At $\mathbf q = (0, 0, 1/4)$
the bond vertex still gives 15.4 meV for $|J'_{12}|$ against 10.5 meV from the susceptibility. So on an oxide like
this one the susceptibility route gives the number of record, and the Wannier route is the one
that resolves a bond by orbitals.

Two more readings. With the bond vertex the largest eigenvalue of $J'(\mathbf q)$ sits at three
equal points, of which the code prints $\mathbf q = (1/2, 0, 1/2)$. It is 89.2 meV there, above
the 84.1 meV of the computed order. With the onsite vertex it sits at $\mathbf q = 0$. This
$\mathbf q$, with opposite moments on the two sublattices, is the same antiferromagnetic order
with its ferromagnetic planes normal to another body diagonal, while the $a_{1g}$ orbital stays
along the first one. So the question is whether the magnetic axis prefers to follow the axis of
the orbital. The energy per iron is minus half the eigenvalue. The bond vertex says no, by
2.5 meV per iron, and the onsite vertex says yes, by 3.5 meV. The total energies of the two
orbital states of notebook 65 make the same comparison with the orbital relaxed, and they have
the sign of the onsite vertex, 2.2 meV per iron. The first shell sets the sign of the bond vertex
and gives 3.0 of its 5.1 meV, and longer bonds give the rest. A margin this small is below what
the theorem resolves here, so we do not read it as an instability. The second-shell bond is carried by the $e_g$-like
functions of the two irons: their block gives $-18.66$ meV of the $-15.45$ meV, and the $s$
functions give $+3.10$ meV back. The $e_g$ pair holds the $\sigma$ path through the oxygen $p$
orbital along the bond, which is the superexchange of the 180 degree bond. The sum over the pair
does not separate the $\sigma$ member from the other one.

The checks of the formula, its sign and the factor $s_i s_j$ of an antiferromagnet are in the
test suite: `tests/unit/test_exchange.py` (the second derivative of the energy of a supercell
of the model, both vertices) and `tests/unit/test_exchange_workflow.py`, and the slow files
`tests/regression/test_exchange_feo.py` and `tests/regression/test_exchange_chi0.py`.
