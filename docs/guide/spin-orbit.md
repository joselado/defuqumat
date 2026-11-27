# Spin-orbit coupling

What does the motion of an electron do to its spin? In this page we first see how
spin-orbit coupling splits the levels of an atom and the bands of a crystal, with
bismuth as the heavy element and with ARPES and XMCD as the experiments. Then we
switch the coupling on in a calculation. We see the gap it opens in bismuthene,
and we compute the orbital moment on each atom of nickel and the orbital moment
of a whole cell.

| | In short |
|---|---|
| **What we compute** | The bands with spin-orbit coupling, the angular momenta $\langle\mathbf L\rangle$, $\langle\mathbf S\rangle$ and $\langle\mathbf J\rangle$ on each atom, and the orbital magnetization $\mathbf M$ of the cell |
| **What measures it** | ARPES sees the splitting of the bands. XMCD gives the orbital and the spin moment of an element apart. STM and edge transport see the gap of a quantum spin Hall insulator. |
| **Where it appears** | The valence bands of semiconductors (Ge, GaAs), Rashba surfaces and polar crystals (Au(111), BiTeI), topological insulators (Bi$_2$Se$_3$, bismuthene), the orbital moments of magnets (Fe, Co, Ni) |
| **The calls** | `Calculator.from_keywords(..., spin_orbit=True)`, `calc.get_scf()`, `calc.get_angular_momenta()`, `calc.get_orbital_magnetization()` |

## Why does the spin feel the orbit?

Let us take the simplest case, one electron that moves around a nucleus. In the
frame of the electron the nucleus moves, so its electric field is in part a
magnetic field, and this field acts on the spin. For a central potential $V(r)$
the energy of this is:

$$
H_{\rm SO} = \xi\,\mathbf L\cdot\mathbf S ,
\qquad \xi \propto \Big\langle \frac1r\frac{dV}{dr}\Big\rangle ,
$$

meaning that the spin is coupled to the orbital motion, with a strength $\xi$
that comes from the region close to the nucleus, where the potential is steep.
So $\xi$ grows fast with the charge of the nucleus, and the effect is small in
carbon and silicon and large in bismuth.

What does this do to a level? We can write
$\mathbf L\cdot\mathbf S = \tfrac12(J^2 - L^2 - S^2)$, with
$\mathbf J = \mathbf L + \mathbf S$. So the states are labelled by $j$, and a $p$
level, with $l = 1$, splits in two.

![Sketch: spin-orbit coupling splits a p level into j = 3/2 and j = 1/2, and it splits the top of a valence band in the same way.](img/spin-orbit_sketch_levels.png#only-light)
![Sketch: spin-orbit coupling splits a p level into j = 3/2 and j = 1/2, and it splits the top of a valence band in the same way.](img/spin-orbit_sketch_levels-dark.png#only-dark)

In the left panel the six states of a $p$ level split into four states with
$j = 3/2$, at $+\xi/2$, and two states with $j = 1/2$, at $-\xi$. The two are
$\tfrac32\xi$ apart, and their average, with four and two as weights, stays
where the level was. This average is the level of a scalar-relativistic
calculation. The right panel shows the same splitting in a crystal. The top of
the valence band of a cubic semiconductor is made of $p$ states. The bands of
heavy and light holes are the $j = 3/2$ states, and they touch at $\Gamma$.
The split-off band is the $j = 1/2$ states, lower by $\Delta_{\rm SO}$. This is
what is called spin-orbit coupling, and $\Delta_{\rm SO}$ is its most direct
measure in a solid.

??? example "Code of this figure (docs/figures/spin-orbit_sketch_levels/)"

    ```python title="plot.py"
    --8<-- "spin-orbit_sketch_levels/plot.py"
    ```

In a crystal the coupling does three more things, and they are the topics of
this page and of the next ones. It can split bands that are degenerate in spin,
when the crystal has no inversion centre. It can open a gap where two bands
cross, which is how a topological insulator forms. And in a magnet it ties the
moment to the lattice, which gives the orbital moment of this page and the
magnetic anisotropy.

## Where it appears

- **Semiconductors.** At the top of the valence band the split-off band is
  about 0.04 eV below the other two in silicon, about 0.3 eV in germanium and
  about 0.34 eV in GaAs. Optical absorption and ARPES see it.
- **Surfaces and polar crystals.** A surface has no inversion centre. On
  Au(111) the surface state is split into two parabolas that are shifted in
  $\mathbf k$, and ARPES resolves the two. This is the Rashba splitting. BiTeI
  is a polar crystal, and its bulk bands have a Rashba splitting that is among
  the largest known.
- **Topological insulators.** In Bi$_2$Se$_3$ the coupling inverts the order of
  two bands at $\Gamma$, and the gap is about 0.3 eV. ARPES sees the Dirac cone
  of its surface. Bismuthene on SiC is a quantum spin Hall insulator with a gap
  of about 0.8 eV, which STM sees. The 0.8 eV of bismuthene on SiC belongs to a
  layer whose $p_z$ orbitals bond to the substrate, so it is not the gap of the
  free layer here.
- **Magnets.** The coupling gives the moment an orbital part. In iron, cobalt
  and nickel it is about 0.09, 0.15 and 0.05 $\mu_B$ per atom, and XMCD measures
  it apart from the spin part. The coupling also gives the
  [magnetic anisotropy](anisotropy.md).

## Spinors and fully relativistic pseudopotentials

We start with the spinors. With `spin_orbit=True`, which is `noncolin = .true.`
and `lspinorb = .true.` in a `pw.x` file, a wavefunction is a spinor with two
components, so there is one Hamiltonian on a space twice as large. `noncolin`
alone gives the spinors, and `lspinorb = .true.` then adds the coupling of the
spin to the orbital motion,

$$
H_{\rm SO} \propto \boldsymbol\sigma \cdot \mathbf L ,
$$

through a fully relativistic pseudopotential (a file with `rel` in its name). Such
a file has two projectors for each $l$, one for $j = l - \tfrac12$ and one for
$j = l + \tfrac12$, which are the two levels of the sketch. A scalar-relativistic
file has one, their average, and the difference of the two is the coupling.
Spin-orbit coupling is what gives rise to the Rashba splitting that ARPES sees,
the gap of a topological insulator, and the magnetic anisotropy of a magnet.
Here we take bismuthene, and we compute it with `calc.get_scf()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.109950 * bohr

calc = Calculator.from_keywords(
    lattice="hexagonal", a=a, c=1.978248 * a,
    atoms=[("Bi", (1 / 3, 2 / 3, 0)), ("Bi", (2 / 3, 1 / 3, 0))],
    pseudos={"Bi": "Bi.rel-pbe-dn-rrkjus_psl.1.0.0.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=20.0 * RY_TO_EV, ecutrho=160.0 * RY_TO_EV, kmesh=(6, 6, 1),
    smearing=0.01 * RY_TO_EV, spin_orbit=True,
    qe={"electrons": {"conv_thr": 1e-10}})
scf = calc.get_scf()
print(calc.system.nspin, calc.system.npol)
print(np.round(scf.eigenvalues[0, 24:34] * RY_TO_EV, 4))   # eV, first k-point
```

```
4 2
[-3.9727 -3.9727 -3.1025 -3.1025 -2.4528 -2.4528  0.3142  0.3142  0.9062
  0.9062]
```

A spinor run has `nspin = 4` and `npol = 2`. Each band holds one electron, so a
run has twice as many bands as without spinors. We see that the levels come in
pairs. Why is this?

![Sketch: a band with an inversion centre, the Rashba pair without one, and the spins of the pair at one energy.](img/spin-orbit_sketch_kramers.png#only-light)
![Sketch: a band with an inversion centre, the Rashba pair without one, and the spins of the pair at one energy.](img/spin-orbit_sketch_kramers-dark.png#only-dark)

Time reversal turns the spin and takes $\mathbf k$ to $-\mathbf k$, so
$E_\uparrow(\mathbf k) = E_\downarrow(-\mathbf k)$. This is Kramers' theorem
in a crystal.
Inversion takes $\mathbf k$ to $-\mathbf k$ and leaves the spin. With both, as in
the left panel, every band has two states at every $\mathbf k$, however strong
the coupling is. Without an inversion centre only time reversal is left. The
middle panel is the simplest model of this, the Rashba Hamiltonian of a
surface, with the bands $E = k^2/2m \mp \alpha|\mathbf k|$. The two bands meet
at $\mathbf k = 0$, which is its own image under time reversal, and they are
split everywhere else. The minima of the lower band are $2m\alpha$ apart. Along
$k_x$ the spin of the lower band is along $+y$ on one side and along $-y$ on the
other, as time reversal asks. The right panel shows the spins on the two circles
of one energy. The spin is normal to $\mathbf k$, and it turns in opposite
senses on the two circles. Which sense belongs to which circle depends on the
sign of $\alpha$, so on the material.

??? example "Code of this figure (docs/figures/spin-orbit_sketch_kramers/)"

    ```python title="plot.py"
    --8<-- "spin-orbit_sketch_kramers/plot.py"
    ```

Bismuthene has inversion and time-reversal symmetry, and together they keep
every level doubly degenerate, however strong the coupling is. This is the case
of the left panel, and we see it in the pairs above. The code does not impose
it. You can also switch the coupling off inside the same fully relativistic file
with `soc_scale = 0`, or scale it with a value between 0 and 1, which is useful
to see which part of a result comes from the coupling.

![The bands of bismuthene without and with spin-orbit coupling.](img/spin-orbit_bismuthene.png#only-light)
![The bands of bismuthene without and with spin-orbit coupling.](img/spin-orbit_bismuthene-dark.png#only-dark)

The figure shows bismuthene, a honeycomb layer of bismuth, at a small cutoff and
on a $6\times6\times1$ mesh. The two runs differ only in `noncolin`, `lspinorb`
and the pseudopotential file, so with keywords in `spin_orbit` and in the file.
Without the coupling, two bands nearly touch between M and K, 0.05 eV apart. The
valence and the conduction bands also overlap in energy, by 0.01 eV, so the
layer is a semimetal. With the coupling a gap opens everywhere on the path. The
smallest direct gap is 0.58 eV, and the indirect gap is 0.49 eV, from the top of
the valence band near K to the bottom of the conduction band near M. This gap
comes only from the coupling, and it makes bismuthene a quantum spin Hall
insulator. We compute its $Z_2$ invariant in the page about
[topology](topology.md).

??? example "Code of this figure (docs/figures/spin-orbit_bismuthene/)"

    ```python title="compute.py"
    --8<-- "spin-orbit_bismuthene/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "spin-orbit_bismuthene/plot.py"
    ```

## The angular momenta on each atom

Let us now ask where a moment lives, and how much of it is orbital. We start
with one atom.

![Sketch: a real orbital with no orbital moment, a complex one with a circulating electron, and the currents of a crystal.](img/spin-orbit_sketch_orbital.png#only-light)
![Sketch: a real orbital with no orbital moment, a complex one with a circulating electron, and the currents of a crystal.](img/spin-orbit_sketch_orbital-dark.png#only-dark)

The left panel is a real orbital, $p_x$. It is a standing wave, so it carries no
current and $\langle L_z\rangle = 0$. The crystal field of a solid selects real
orbitals like this one, and this is why the orbital moment of a $3d$ metal is
almost zero. This is what is called quenching. The middle panel is the
combination $p_x + i\,p_y$. Its density is a ring, the electron turns around the
nucleus, and $\langle L_z\rangle = +1$. Spin-orbit coupling mixes a little of
such a combination into the states of a magnet, with the sign set by the spin,
and this small part is the orbital moment. The electron has a negative charge,
so its orbital magnetic moment is $-\mu_B \mathbf L$, opposite to $\mathbf L$.
We come back to the right panel in the next section.

??? example "Code of this figure (docs/figures/spin-orbit_sketch_orbital/)"

    ```python title="plot.py"
    --8<-- "spin-orbit_sketch_orbital/plot.py"
    ```

In the calculation we project the states on the atomic orbitals of each atom, as
for the projected DOS, and we take the expectation values of $\mathbf L$ and of
$\mathbf S = \boldsymbol\sigma/2$:

$$
\langle L_i\rangle = \sum_s \mathrm{Tr}_m \left(L_i\,\rho_{ss}\right),
\qquad
\langle S_i\rangle = \tfrac12 \sum_m \mathrm{Tr}_s\left(\sigma_i\,\rho_{mm}\right),
\qquad
\mathbf J = \mathbf L + \mathbf S .
$$

XMCD measures the orbital and the spin moment of an element apart, with its sum
rules. Here we take fcc nickel with spin-orbit coupling and the moment along $z$,
and we compute them with `nickel.get_angular_momenta()`:

```python
nickel = Calculator.from_keywords(
    lattice="fcc", a=6.65 * bohr, atoms=[("Ni", (0, 0, 0))],
    pseudos={"Ni": "Ni.rel-pbe-nc-dojo.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=60.0 * RY_TO_EV, kmesh=(4, 4, 4), smearing=0.02 * RY_TO_EV,
    smearing_type="mv", spin_orbit=True,
    qe={"system": {"nosym": True, "starting_magnetization(1)": 0.3, "angle1(1)": 0.0},
        "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.3}})
print(nickel.get_angular_momenta().table())
```

```
Angular momenta on the ortho-atomic projectors (units of hbar)

  Ni1  L = (-0.00000,-0.00000, 0.03647)  S = (-0.00001,-0.00000, 0.31270)  J = (-0.00001,-0.00000, 0.34918)

  total L = (-0.00000,-0.00000, 0.03647)
  total S = (-0.00001,-0.00000, 0.31270)
```

The values are in units of $\hbar$. We see that $\langle L_z\rangle = 0.036\,\hbar$
is parallel to $\langle S_z\rangle$, as Hund's third rule says for a shell that is
more than half full. The orbital moment is $0.036\,\mu_B$ and the spin moment
$2\langle S_z\rangle\mu_B = 0.625\,\mu_B$, so their ratio is 0.058, against a
measured ratio of about 0.09. A local functional gives orbital moments that are
too small, as we see below. Without spin-orbit coupling $\langle L\rangle$ is zero, because the
crystal field quenches it, as in the left panel of the sketch. The result has
`.atoms`, with `.l`, `.s` and `.j` for each atom, and `.orbital` and `.spin` as
arrays with one row per atom. This cell uses no symmetry and the whole k-mesh,
with `nosym`.

## The orbital magnetization of the cell

We now compute the orbital moment of the whole cell. The orbital moment of a
crystal is not the sum of the moments on its atoms, because the currents of the
Bloch states run through the whole crystal. The right panel of the sketch above
shows this. A crystal with a current that turns inside each cell also has a
current along its edge, and how much of the total belongs to each depends on
where we draw the cells. So $\int \mathbf r\times\mathbf j$ depends on where you
cut the cell, as for the polarization. The quantity that is well defined is an
integral over the Brillouin zone (the modern theory of the orbital
magnetization):

$$
\mathbf M = \frac{e}{2\hbar c}\,\mathrm{Im} \sum_n \int \frac{d\mathbf k}{(2\pi)^3}\,
   \big\langle \partial_{\mathbf k} u_n \big| \times
   \big( H_{\mathbf k} + \varepsilon_{n\mathbf k} - 2\mu \big)
   \big| \partial_{\mathbf k} u_n \big\rangle .
$$

It has a local and an itinerant part, and only their sum is measurable. It needs
broken time reversal (a magnet) and spin-orbit coupling. Here we take one iodine
atom in a box, $5s^2 5p^5$, with one hole in the $p$ shell, and we compute it
with `iodine.get_orbital_magnetization()`:

```python
iodine = Calculator.from_keywords(
    lattice="sc", a=12.0 * bohr, atoms=[("I", (0, 0, 0))],
    pseudos={"I": "I.rel-pbe-nc-dojo.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=45.0 * RY_TO_EV, kmesh=(1, 1, 1), nbands=8, spin_orbit=True,
    qe={"system": {"occupations": "fixed", "nosym": True, "noinv": True,
                   "starting_magnetization(1)": 0.5, "angle1(1)": 0.0},
        "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.3}})
orbm = iodine.get_orbital_magnetization(divisions=(3, 3, 3))
print(f"local      {orbm.lc[2]:.5f} mu_B")
print(f"itinerant  {orbm.ic[2]:.5f} mu_B")
print(f"total      {orbm.total[2]:.5f} mu_B")
```

```
local      -0.59864 mu_B
itinerant  -0.57580 mu_B
total      -1.17444 mu_B
```

The total is $-1.17\,\mu_B$, about one Bohr magneton, as Hund's rules ask for a
$p$ shell with one hole and $L = 1$. The sign is the charge of the electron, as
in the middle panel of the sketch. The spin magnetization of this run,
`iodine.get_scf().magnetization_vector`, is $+1.00\,\mu_B$ along $z$, because it counts
$n_\uparrow - n_\downarrow$ without the sign of the charge. So $\mathbf L$ is
parallel to $\mathbf S$ here, as for nickel. `orbm.lc` and `orbm.ic` are the
two terms that `pw.x` prints. They are not the local and itinerant parts of the
papers, and only their sum is a physical quantity. `orbm.lc`, `orbm.ic` and
`orbm.total` are vectors in $\mu_B$ per cell, and `divisions` is
the k-mesh of the derivative. The occupied states must be separated from the
empty ones by a gap, which is why the input uses fixed occupations. This is the
quantity `pw.x` computes with `lorbm`.

## What this calculation leaves out

The coupling of this page comes from the pseudopotential, so it is the coupling
of the valence electrons to their own orbit, built once for the atom. Three
things are outside it. The first one is the size of the orbital moment. A local
functional has no term for Hund's second rule, and it often gives orbital
moments of the $3d$ metals that are too small, with cobalt as the usual example.
The second one is the gap. The 0.49 eV of bismuthene is the gap of a gradient
functional at a small cutoff, and such a functional gives band gaps that are in
general too small. The third one is the gradient correction of a magnet with
spin-orbit coupling. The coupling turns the magnetization a little in space, and
there the correction is not unique. Our default is
`noncollinear_gga = 'grad_m'`, and `pw.x` uses the Kubler form. So a magnet with
spin-orbit coupling and a gradient functional is compared with `pw.x` at
`noncollinear_gga = 'kubler'`, as [Accuracy](accuracy.md) shows on nickel and
cobalt.

!!! note "Limits"
    These are the limits that you meet first. The tables after this note have
    the complete list and the numbers of our checks.

    - **The coupling needs a fully relativistic file.** `spin_orbit=True` needs
      a pseudopotential with `rel` in its name. `soc_scale = 0` switches the
      coupling off inside such a file.
    - **A comparison with `pw.x` needs `noncollinear_gga = 'kubler'`**, for a
      magnet with spin-orbit coupling and a gradient functional. Our default
      there is `'grad_m'`.
    - **No spin spiral with the coupling switched on.** It gives an error,
      because the coupling breaks the generalized Bloch theorem.
    - **The orbital magnetization needs an insulator and a norm-conserving
      file.** A metal, an ultrasoft or a PAW dataset give an error.
    - **A mesh with two divisions gives an error for the orbital
      magnetization.** Use one division, or three and more.
    - **The response of a spinor run needs a run without magnetization.** A
      spinor with a magnetization gives an error for the strain response and
      for the elastic constants.

??? note "All the limits of a run with spin-orbit coupling, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **Fully relativistic files**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A spin spiral with spin-orbit coupling | Error | The coupling breaks the generalized Bloch theorem that the spiral rests on. |
    | A spin spiral with a fully relativistic file at `soc_scale = 0` | Works | |
    | A fully relativistic norm-conserving file in a run without `lspinorb` | Works, as in `pw.x` | The code merges the two $j$ projectors of each $l$ into one projector, with the weights `pw.x` uses (`average_pp`), and averages the atomic orbitals in the same way. So the run uses a scalar-relativistic form of the file. This is not the same as `soc_scale = 0`, which keeps the two projectors and removes only their spin-dependent part. |
    | A fully relativistic ultrasoft or PAW file without `lspinorb` | Error | `pw.x` stops on it too. |
    | A DFT+U run with a fully relativistic file and no `lspinorb` | Error | `pw.x` stops on it too. |
    | A fully relativistic file without `lspinorb` whose $D$ matrix is not diagonal | Error | `pw.x` averages only its diagonal. The four fully relativistic norm-conserving files in `tests/data/pseudo` have a diagonal one. |

    **The angular momenta on each atom**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A fully relativistic ultrasoft or PAW dataset | Works, with a small error | The site angular momenta use the $\lvert l\,j\,m_j\rangle$ orbitals of `projwfc.x`. So the charge on each atom is the Löwdin charge of `projwfc.x`. In such a file the two $j$ shells of one $l$ have two radial functions, and $\langle L\rangle$ and $\langle S\rangle$ treat them as one function. |
    | A spin spiral | Works | Each spinor component is projected on the atomic orbitals of its own sphere. This works also with an ultrasoft or PAW dataset, with symmetry and with the states in host memory. |
    | A spin spiral on a fully relativistic ultrasoft or PAW dataset at `soc_scale = 0` | Error | Its site angular momenta would use the $\lvert l\,j\,m_j\rangle$ orbitals, which mix the two spinor components, and these live on two different spheres. The projected density of states of such a spiral works, on the averaged orbitals of each shell. |
    | A run with `K_POINTS gamma` | Works | |
    | A k-set reduced by symmetry | Works | |

    **The orbital magnetization**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | An ultrasoft or PAW dataset | Error | As in `pw.x`. |
    | A run without spinors (`noncolin = .false.`), or with `nspin = 2` | Error | There the orbital moment is zero. |
    | A spinor run without the coupling | Works | It gives zero. |
    | A metal, or any occupied manifold whose gap to the band above is smaller than `gap_tol` (1e-4 Ry by default) at some k-point | Error | |
    | A spin spiral | Error | |
    | A mesh with two divisions along a direction | Error | The two neighbours of a point are then the same k-point. |
    | A mesh with one division along a direction | Works | It sets that derivative to zero, as for a slab. |
    | No `divisions`, with k-points that do not come from a uniform grid | Error | |

    **The response of a spinor run, and the forces**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The strain response and the elastic constants of a spinor run, with or without spin-orbit coupling | Works | If the dataset is norm-conserving and the run has no magnetization. |
    | The same for a spinor with a magnetization, an ultrasoft or PAW spinor, or a spinor metal | Error | |
    | The Raman tensors, the piezoelectric tensor and the electrostriction tensors of a spinor run without a magnetization, with or without spin-orbit coupling | Works | The electrostriction needs a norm-conserving dataset. The Raman and piezoelectric tensors also work with an ultrasoft dataset, and with a PAW dataset without spin-orbit coupling. The pages about [Raman spectra](raman.md) and about [piezoelectricity](piezo.md) give the checks. |
    | `get_forces(method="analytic")` for a spinor run | Error | The default forces and the stress work. |

    **The density of states by KPM**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `get_kpm_dos` and `get_kpm_pdos` of a spinor with an ultrasoft or PAW dataset, with or without spin-orbit coupling | Works | The overlap $S$ couples the two spin components, so the code takes $S^{-1/2}$ of the whole spinor. The [DOS page](dos.md) gives the checks. |
    | `spin_resolved=True` with an ultrasoft or PAW dataset and spin-orbit coupling | Error | The overlap does not commute with the spin there. Without spin-orbit coupling, and at `soc_scale = 0`, it works. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | A fully relativistic norm-conserving file without `lspinorb`, on selenium at `nspin = 1`, and on nickel at `nspin = 2` and with spinors | `pw.x` | The total energies agree to 2e-8 Ry, the forces to 1e-6 Ry/bohr and the stress to 2e-7 Ry/bohr$^3$. |
    | The site angular momenta of a fully relativistic ultrasoft or PAW dataset, on cobalt with the coupling switched off | The exact value, zero | $\lvert\langle L\rangle\rvert = 1\times10^{-3}\,\hbar$. |
    | The same with the coupling on | | The one radial function changes $\langle L\rangle$ by 1.7 per cent. |
    | Magnetic nickel with spin-orbit coupling and a gradient functional, the moment along $z$ | `pw.x` | With `noncollinear_gga = 'kubler'` the bands agree to 1.8e-6 eV and the moment to 2e-7 $\mu_B$. With `'grad_m'` the bands differ by 3.9e-4 eV, because the two forms are two functionals. The numbers are those of [Accuracy](accuracy.md). |

## Things to try

- **Switch the coupling off inside the same file.** Add
  `"system": {"soc_scale": 0.0}` to the `qe` dictionary of the bismuthene run
  and print the same ten levels. The pairs must stay. Do some pairs merge into
  a level with four states, and how far do the levels move? This distance is
  the size of the coupling in the $6p$ shell of bismuth.
- **Turn the moment of nickel into the plane.** Change `"angle1(1)": 0.0` to
  `"angle1(1)": 90.0` in the nickel run, so that the moment is along $x$, and
  print the table again. Does $\langle\mathbf L\rangle$ follow
  $\langle\mathbf S\rangle$? In a cubic crystal $x$ and $z$ are equivalent, so
  the size of $\langle\mathbf L\rangle$ must be the same. Is it, on this
  k-mesh? In a crystal that is not cubic, a change of this size with the
  direction goes together with the magnetic anisotropy.

The notebooks for this page are
[08, spin-orbit coupling](https://github.com/joselado/defuqumat/blob/master/notebooks/08_spin_orbit_coupling.ipynb),
[29, effective mass and angular momenta](https://github.com/joselado/defuqumat/blob/master/notebooks/29_effective_mass_and_angular_momenta.ipynb)
and
[39, orbital magnetization](https://github.com/joselado/defuqumat/blob/master/notebooks/39_orbital_magnetization.ipynb).
