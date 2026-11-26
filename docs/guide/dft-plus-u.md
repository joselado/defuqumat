# DFT+U

In this page we add a Hubbard $U$ to a localized shell, here the $3d$ shell of iron
in FeO, and we see what it does to the occupations and to the density of states.

## The Hubbard correction

We start with what goes wrong without $U$. LDA and GGA spread the electrons of a
localized $d$ or $f$ shell too evenly over its orbitals, so they often make a metal
of an oxide that is an insulator. DFT+U adds an energy that is zero when each
orbital of the shell is full or empty, and positive in between. In the simplest
form (Dudarev) it is:

$$
E_U = \sum_{I,\sigma} \frac{U^I}{2}\,
   \mathrm{Tr}\Big[ n^{I\sigma} \big( 1 - n^{I\sigma} \big) \Big],
\qquad
n^{I\sigma}_{mm'} = \sum_{n\mathbf k} f_{n\mathbf k\sigma}
   \langle \psi_{n\mathbf k\sigma} | \hat S | \varphi^I_{m'}\rangle
   \langle \varphi^I_{m} | \hat S | \psi_{n\mathbf k\sigma}\rangle .
$$

Here $n^{I\sigma}$ is the occupation matrix of the shell on atom $I$, the
projection of the occupied states on its atomic orbitals $\varphi^I_m$. The
potential of $E_U$ pushes the occupied orbitals down and the empty ones up, by
about $U/2$ each. This is the physics of a Mott insulator that the functional
misses, and photoemission and inverse photoemission see the gap between the two.

You give $U$ in the `HUBBARD` card of `pw.x`, in eV:

```
HUBBARD {atomic}
U Fe1-3d 4.3
U Fe2-3d 4.3
```

The projectors are `atomic`, `ortho-atomic` or `norm-atomic`. A value of $U$ is
only meaningful together with the projectors it was chosen for. Here we take
antiferromagnetic FeO, with the moments of the two iron atoms opposite, and we
compute its ground state with `get_scf()`:

```python
from defuqumat import Calculator

folder = "docs/figures/dft-plus-u_feo/"
feo = Calculator.from_file(folder + "feo.in", pseudo_dir="tests/data/pseudo")
scf = feo.get_scf()
print(f"total energy {scf.total_energy:.8f} Ry")
print(f"Hubbard term {scf.energy_terms['hubbard']:.8f} Ry")
for atom, (up, down, total) in scf.hubbard_occupations.items():
    print(f"atom {atom + 1}: Tr n = {up:.4f} up, {down:.4f} down")
```

```
total energy -174.47156068 Ry
Hubbard term 0.31370438 Ry
atom 3: Tr n = 4.9911 up, 1.8454 down
atom 4: Tr n = 1.8454 up, 4.9911 down
```

`scf.energy_terms["hubbard"]` is $E_U$, and it is part of the total energy.
`scf.hubbard_occupations` gives, for each atom with a $U$, the traces of
$n^{I\uparrow}$ and $n^{I\downarrow}$ and their sum. `scf.ns` is the occupation
matrix itself, with the axes (spin, atom, $m$, $m'$). We see that atom 3 has 4.99
electrons in its majority shell and 1.85 in its minority shell, and atom 4 is its
mirror image. The forces and the stress include the Hubbard term.

![The DOS of FeO and the eigenvalues of the occupation matrices, with U close to zero and with U = 4.3 eV.](img/dft-plus-u_feo.png#only-light)
![The DOS of FeO and the eigenvalues of the occupation matrices, with U close to zero and with U = 4.3 eV.](img/dft-plus-u_feo-dark.png#only-dark)

In the right panel we see what $U$ does. The eigenvalues of the occupation matrix
are the occupations of the natural orbitals of the shell. With $U = 4.3$ eV they
move towards 0 and 1, and their mean distance from the nearer of 0 and 1 falls from
0.200 to 0.148. The left panel shows the DOS of the cell. $U$ pushes the empty
minority $d$ states up, to about 2 eV, and the occupied $d$ states down. But a
narrow peak stays at the Fermi level, so this run is still a metal. The reason is
the one minority $d$ electron of Fe$^{2+}$. In this cell it is shared by a pair of
degenerate orbitals, with 0.59 in each. As long as the symmetry keeps the two
orbitals equal, $U$ cannot fill one and empty the other. To get the insulator, we
must break this degeneracy, for example with a lower symmetry or a starting
occupation (`starting_ns_eigenvalue`, as in `pw.x`). The run above uses neither.

We can also give the starting occupation matrix ourselves. `seed_occupations` puts
chosen occupations on the orbitals of chosen atoms, the majority ones along the
spin axis of the atom and the minority ones against it, in a collinear or a
spinor run. Here we put the minority electron of each iron in the $xz$ orbital
alone, and read the occupations of the natural orbitals back with
`occupation_eigenvalues`:

```python
import numpy as np
from defuqumat.hubbard import occupation_eigenvalues, seed_occupations

seed = seed_occupations(feo.calculation, {2: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0]),
                                          3: ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0])})
for atom, values in occupation_eigenvalues(seed, feo.calculation.hubbard).items():
    print(f"atom {atom + 1}: {np.round(values, 3).tolist()}")
```

```
atom 3: [[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.0]]
atom 4: [[0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]
```

The rows are the two spin channels, and each atom keeps its own majority channel.
The orbitals are in the order of the real harmonics of `pw.x`, $z^2, xz, yz,
x^2-y^2, xy$. You pass `seed` as `feo.get_scf(starting_ns=seed)`. After the run,
`scf.hubbard_eigenvalues` gives the same numbers for the converged matrix. Two
values near 0.5 then mean an electron shared by a pair of orbitals, and one value
near 1 an electron in one orbital, which the traces of `hubbard_occupations`
cannot tell apart. In a spinor run each atom gives the $2(2l+1)$ eigenvalues of
its whole matrix, as `pw.x` prints them.

??? example "Code of this figure (docs/figures/dft-plus-u_feo/)"

    ```python title="compute.py"
    --8<-- "dft-plus-u_feo/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "dft-plus-u_feo/plot.py"
    ```

## The full interaction, and the double counting

Let us now go beyond a single $U$. $U$ alone is the cost of two electrons in the
same shell, and it does not say which two. Hund's rule says that two electrons in
different orbitals with parallel spins cost less. To describe this, you add a `J`
on the card, which asks for the full interaction of the shell, built from the
Slater integrals $F^0 = U$, $F^2$ and $F^4$:

```
HUBBARD {atomic}
U Fe1-3d 4.3
J Fe1-3d 1.0
```

The functional already counts part of the interaction, and the double counting
removes it. You choose how with `hubbard_double_counting`. The fully localized
limit (`'fll'`, the default) assumes that each orbital is full or empty, which fits
a magnetic insulator. Around mean field (`'amf'`) assumes that the shell is filled
evenly, so an even shell gets no correction:

```python
for name in ("feo-fll.in", "feo-amf.in"):
    scf = Calculator.from_file(folder + name, pseudo_dir="tests/data/pseudo").get_scf()
    print(f"{name}: E_U = {scf.energy_terms['hubbard']:+.4f} Ry")
```

```
feo-fll.in: E_U = +0.2321 Ry
feo-amf.in: E_U = -0.0052 Ry
```

The two runs have the same $U$ and $J$, and only the double counting differs. We
see that $E_U$ changes from 0.23 Ry to almost nothing. Which one to use is a
statement about the material.

With `hubbard_slater = 'yukawa'` the code computes $F^2$, $F^4$ and $J$ from the
radial function of the shell itself, with a screened Coulomb interaction. The
screening length is chosen so that $F^0$ is the $U$ on the card. This needs a PAW
dataset, because only PAW has the all-electron partial wave.

## Fixing a tensor moment

The occupation matrix of a shell can also be written as a sum of multipoles, the
tensor moments $w^{kpr}_t$, with $k$ the rank in the orbital index, $p$ the rank in
spin and $r$ their coupling. The charge is $w^{000}$, the spin moment is $w^{011}$,
and $\mathbf{L}\cdot\mathbf{S}$ is $w^{110}_0$. With a `TENSOR_MOMENTS` card you
fix one of them, and the SCF converges to a state that carries it, which selects an
orbital or multipolar order that the SCF would not find on its own:

```
&system
   tensor_moment_penalty = 20.0
/
TENSOR_MOMENTS
 N-2p 1 1 0 0 -0.40      # hold L.S at -0.40
```

The constraint is a quadratic penalty with strength `tensor_moment_penalty`, so the
moment approaches its target as the penalty grows rather than reaching it. The energy
of the penalty is not part of the reported total energy.

## DFT+U with the Tran-Blaha potential

Let us now combine $U$ with the Tran-Blaha potential (`tb09`). The two fix
different things. The Tran-Blaha potential corrects the band gap of an
$sp$ semiconductor, and $U$ pushes a localized shell away from the Fermi level.
In a correlated oxide one often wants both. The Hubbard potential is a separate
operator in the Hamiltonian, and it does not depend on the kinetic energy
density, so the two terms simply add up. Here we take AlAs with $U = 3$ eV on the
arsenic $4p$ shell, which is the top of the valence band, and we compare the gap
of the four combinations:

```python
import numpy as np
from defuqumat import Calculator

def alas(functional, hubbard):
    return Calculator.from_keywords(
        lattice="fcc", a=5.596, atoms=[("Al", (0, 0, 0)), ("As", (0.25, 0.25, 0.25))],
        pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
        ecut=136.0, kmesh=(4, 4, 4), nbands=8, functional=functional,
        hubbard=hubbard, pseudo_dir="tests/data/pseudo")

for functional in ("pz", "tb09"):
    for hubbard in (None, {"U": {"As-4p": 3.0}}):
        scf = alas(functional, hubbard).get_scf()
        e = np.asarray(scf.eigenvalues) * 13.605693          # eV
        gap = e[:, 4].min() - e[:, 3].max()
        label = functional + (" + U" if hubbard else "")
        print(f"{label:10s} gap {gap:.3f} eV")
```

```
pz         gap 1.388 eV
pz + U     gap 2.068 eV
tb09       gap 2.028 eV
tb09 + U   gap 2.750 eV
```

The gap is taken on the $4\times4\times4$ mesh, so it is an upper bound of the
true one. Each term opens the gap by about 0.7 eV, and together they open it by
1.36 eV, a little less than the sum. There is no reference in `pw.x` for this
run, because its `tb09` is a different potential (see the Limits note of the
page on your own crystal). So we checked it on its own. With $U = 0$ the run is
the same as `tb09` alone, exactly. The mixing loop and the Newton-Krylov solver
land on the same state, as close as they do without $U$. A band calculation on the
converged density, $\tau$ and occupation matrix gives back the SCF eigenvalues
to 1e-8 Ry. Without the occupation matrix it misses them by 0.34 Ry, so this
check sees the Hubbard term. We made the same checks on a PAW dataset and at
`nspin = 2`. As with `tb09` alone, the total energy is not the energy of any
functional, so forces and stress give an error. A spinor run (`noncolin`) and
`lmbj` with a $U$ also give an error, because we have not checked them.

!!! note "Limits"
    The intersite $V$ gives an error, and so do background channels (a second
    manifold on the same species, or `hubbard_occ` for a second channel), orbital
    indices on a `HUBBARD` line (the orbital-resolved form) and the `wf` and
    `pseudo` projectors.

    `hubbard_double_counting = 'amf'` needs the full form of DFT+U, which a `J` on
    the card or `hubbard_slater = 'yukawa'` selects. Without them it gives an
    error, because the simple form of DFT+U is the fully localized limit itself.
    `ALPHA`, `J0` or `BETA` together with a `J` give an error, as in `pw.x`. There is no input for Slater
    or Racah integrals given directly (Elk's `inpdftu = 2` and `3`), since they are
    the same three numbers as $U$, $J$ and $B$, and there is no interpolation
    between the fully localized limit and around mean field.

    In a collinear DFT+U run the code drops the operations that reverse every
    moment, as in any collinear run, so you do not need `nosym`. With
    `use_spinflip = .true.` it keeps them and swaps the two spin channels of the
    occupation matrix, as `pw.x` does (see the Limits note of the magnetism
    page). On a rutile test cell with U on H 1s the energy is the same as without
    the flip to 5e-14 Ry. A spinor run (`noncolin = .true.`) keeps these
    operations anyway.

    A spinor run without magnetization differs from `pw.x` in one place. Its
    k-points are reduced with time reversal, so $k$ and $-k$ count as one point.
    We average the occupation matrix with its time-reversed image, and `pw.x`
    does not. In a crystal with inversion this changes nothing: for fcc and hcp
    Pt the matrix is the same as without the average to 5e-15. In a crystal
    without inversion (wurtzite,
    zincblende) `pw.x` keeps a part of the matrix that is odd under time
    reversal, and its value depends on which point of each $k$, $-k$ pair the
    reduction kept. We remove it. This holds for an automatic grid reduced by
    symmetry, and also for a `K_POINTS tpiba` or `crystal` list, because `pw.x`
    also reads such a list as reduced with time reversal. The only list that keeps
    the average over the space group alone is a whole grid written out, with equal
    weights on every point of an $n_1 \times n_2 \times n_3$ mesh, since there
    $k$ and $-k$ are both in the list. A magnetic run, `noinv = .true.` and a
    fixed tensor moment keep the average over the space group only.

    A fixed tensor moment needs a spinor run, because in a collinear run it
    reduces to the fixed spin moment that `constrained_magnetization` already
    gives.

    With a fixed tensor moment the forces, the stress and the gradient in the
    spiral wavevector give an error. The energy of the penalty is not in the
    total energy, so the converged state is not a stationary point of the
    energy we differentiate, and the force would miss the derivative of the
    penalty. On the BN layer of `tests/data/qe/bn-ldau-noncol.in` with the card
    above, at `ecutwfc = 25` and a penalty of 20 Ry, this missing force on N is
    $4.9\times10^{-3}$ Ry/bohr. A
    `tstress = .true.` in the input then gives a warning, and `scf.stress` is
    `None`. A constrained moment (`constrained_magnetization`) gives the same
    error for the same reason.

    `starting_ns_eigenvalue` gives an error with `scf_solver='newton-krylov'`.
    `pw.x` applies it once, to the occupation matrix of the first iteration of
    the mixing loop, and the Newton solver has no such iteration. You can run the
    request with the mixing loop and give that result to the Newton solver with
    `starting_from`, or give the occupation matrix you want with `starting_ns`.

    `hubbard_slater = 'yukawa'` needs a PAW dataset. A norm-conserving or
    ultrasoft orbital would give a far too small $F^0$, so it gives an error.
    It also gives an error when the partial wave has a norm below 0.7 inside the
    cutoff, which is by default the augmentation radius of the dataset, and you
    can set a larger one with `hubbard_radial_cutoff`. The run keeps, with each
    manifold, the cutoff it used and the norm inside it, and this norm tells you
    whether the shell is bound inside the cutoff. `J0`, `ALPHA` and `BETA` give
    an error with `'yukawa'`.

    A Hubbard $U$ gives an error in the force theorem for the anisotropy and in
    the linear response. The magnons work with the simplified functional. The
    relaxed anisotropy works.

The notebook for this page is
[13, DFT+U](https://github.com/joselado/defuqumat/blob/master/notebooks/13_dft_plus_u.ipynb).
