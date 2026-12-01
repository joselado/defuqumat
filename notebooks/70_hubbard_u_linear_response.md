# The Hubbard U from linear response

Which value of $U$ should a DFT+U calculation take? A value of $U$ belongs to the
projectors it is used with, so a number taken from another code or from another set of
projectors belongs to another functional. In this notebook we measure $U$ for the
projectors of the run itself, with the linear-response method of Cococcioni and de
Gironcoli. We shift the potential on the $3d$ shell of one iron atom of antiferromagnetic
FeO, and we see how the occupation of every iron shell responds, once with the potential of
the other electrons frozen and once at self-consistency.

The headline: in the two-iron cell $U = 2.23$ eV, and `pw.x` run the same way gives the
same slopes to $3\times10^{-5}$ per eV and the same $U$ to $5\times10^{-4}$ eV.


```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV
a = 8.19 * 0.529177210903
feo = Calculator.from_keywords(
    lattice=a * np.array([[0.5, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 0.5]]),
    atoms=[("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75)), ("Fe1", (0, 0, 0)), ("Fe2", (0.5, 0.5, 0.5))],
    pseudos={"O": "O.pz-rrkjus.UPF", "Fe1": "Fe.pz-nd-rrkjus.UPF", "Fe2": "Fe.pz-nd-rrkjus.UPF"},
    pseudo_dir="../tests/data/pseudo", ecut=30.0 * RY_TO_EV, ecutrho=240.0 * RY_TO_EV, kmesh=(2, 2, 2),
    nbands=20, smearing=0.01 * RY_TO_EV, spin="collinear", hubbard={"U": {"Fe1-3d": 1e-8, "Fe2-3d": 1e-8}},
    qe={"system": {"starting_magnetization(2)": 0.5, "starting_magnetization(3)": -0.5},
        "electrons": {"mixing_mode": "plain", "mixing_beta": 0.3, "conv_thr": 1e-10}})
```

## A shift on one shell

We add to the energy the term $\alpha\,\mathrm{Tr}\,n^I$, a shift $\alpha$ of the
potential felt by the $3d$ orbitals of atom $I$. This is the `ALPHA` of the `HUBBARD` card
of `pw.x`. The occupation $N_J = \mathrm{Tr}\,n^J$ of every shell changes, and we read
the change twice. At the first iteration, starting from the potential of the ground state,
the other electrons have not moved yet, and the slope is the bare response
$\chi^0_{IJ} = \partial N_J / \partial \alpha_I$. At self-consistency the other electrons
screen the shift, and the slope is the screened response $\chi_{IJ}$. The band energy is
in both and the interaction only in the second, so

$$U_I = \left(\chi_0^{-1} - \chi^{-1}\right)_{II}.$$

The ground state is computed without $U$. The tiny $U$ of the card above only names the
shells that are measured. The perturbation is repeated in every copy of the cell, so the two
iron atoms here are two sublattices, and a larger supercell isolates one atom better.


```python
response = feo.get_hubbard_u(supercell=(1, 1, 1), alphas=(-0.1, -0.05, 0.05, 0.1))
print(response.summary())
```

    supercell (1, 1, 1), 2 Hubbard sites, background 'neutral'
    atom 3: chi0_II = -1.13073 1/eV, chi_II = -0.17002 1/eV, linearity residual 9.5e-04 (bare) 7.3e-06 (screened) electrons
    atom 4: chi0_II = -1.13073 1/eV, chi_II = -0.17002 1/eV, linearity residual 9.5e-04 (bare) 6.3e-06 (screened) electrons
    bare offset at alpha = 0: 3.5e-04 electrons
    U(atom 3) = 2.2310 eV
    U(atom 4) = 2.2310 eV


## The occupations against the shift

The figure shows the occupation of the shell of each iron atom when $\alpha$ acts on the
first one. The bare response is about seven times the screened one: the other electrons
undo most of the shift. At the first iteration the second atom gains 84 per cent of what the
first loses, because the electron count is kept and the two shells share the states at the
Fermi level of this metal.


```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5.5, 3.8))
x = np.concatenate([[0.0], response.alphas])
for j, (name, color) in enumerate([("Fe1, the shifted atom", "C0"), ("Fe2", "C3")]):
    bare = response.bare[0, :, j] - response.ground[j]
    screened = np.concatenate([[0.0], response.screened[0, :, j] - response.ground[j]])
    ax.plot(response.alphas, bare, "o--", color=color, label=f"{name}, first iteration")
    ax.plot(x, screened, "s-", color=color, label=f"{name}, self-consistent")
ax.set_xlabel(r"$\alpha$ on Fe1 (eV)")
ax.set_ylabel(r"$N_J(\alpha) - N_J(0)$")
ax.axhline(0, color="0.7", lw=0.8)
ax.legend(fontsize=8)
fig.tight_layout()
```


    
![png](70_hubbard_u_linear_response_files/70_hubbard_u_linear_response_5_0.png)
    


## The two matrices and the background

The matrices run over the sites of the supercell. With the neutral background of the
method, an extra row and column make every row and column sum to zero, so a constant
shift of the potential moves no charge. This changes $U$ in a small cell, and its effect
goes to zero as the supercell grows.


```python
np.set_printoptions(precision=4, suppress=True)
print("chi0 (1/eV):\n", response.chi0)
print("chi (1/eV):\n", response.chi)
print("U with the neutral background:", {atom + 1: round(u, 4) for atom, u in response.u("neutral").items()})
print("U without it:                 ", {atom + 1: round(u, 4) for atom, u in response.u("no").items()})
```

    chi0 (1/eV):
     [[-1.1307  0.948 ]
     [ 0.948  -1.1307]]
    chi (1/eV):
     [[-0.17    0.0442]
     [ 0.0442 -0.17  ]]
    U with the neutral background: {3: 2.231, 4: 2.231}
    U without it:                  {3: 3.3307, 4: 3.3307}


## Against `pw.x`, and with the size of the supercell

We ran `pw.x` 7.5 on the same inputs (`ALPHA` on the `HUBBARD` card, each run restarted
from the ground state), and we put its printed occupations through the same fit and the
same inversion.

| | this code | `pw.x` |
|---|---|---|
| $\chi^0_{11}$ (1/eV) | -1.13073 | -1.13072 to -1.13074 |
| $\chi_{11}$ (1/eV) | -0.17002 | -0.17004 to -0.17006 |
| $U$, neutral background (eV) | 2.2310 | 2.2305 to 2.2308 |
| $U$, no background (eV) | 3.3307 | 3.3292 to 3.3299 |

In the cell with two irons the shift acts on a whole sublattice of iron. In the
$2\times2\times2$ supercell, with 16 irons and the $\Gamma$ point as its k-mesh (the same
sampling of the zone), we get $\chi^0_{11} = -1.7224$ and $\chi_{11} = -0.2029$ per eV, and
$U = 4.010$ eV with the background and 4.164 eV without it, where `pw.x` gives 4.0096 to
4.0105 and 4.1636 to 4.1647 eV. So the background matters much less in the larger cell, but
$U$ moves by 1.8 eV between the two sizes, and it is not converged at 16 irons. That run takes
about an hour on one core, so it is quoted here and not run.

The tests of the method are in `tests/unit/test_hubbard_u.py`, and the guide page on
DFT+U has the limits.
