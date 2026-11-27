# Magnons

What is the cheapest way to change the spin of a ferromagnet? It is not to flip
the spin of one electron, but to tip all the moments a little, in a wave. In this
page we compute these spin waves, the magnons, for nickel, together with the
Stoner continuum of single spin flips. Inelastic neutron scattering measures
both. We first see the two excitations in the simplest models, and then we
compute them from the transverse spin susceptibility.

| | In short |
|---|---|
| **What we compute** | The transverse spin susceptibility $\chi^{+-}(\mathbf q,\omega)$, the magnon energy $\omega(\mathbf q)$ from its pole, the Stoner continuum, and the enhancement at zero frequency |
| **What measures it** | Inelastic neutron scattering gives $\omega(\mathbf q)$ and the width of the magnon. Spin-polarized electron energy loss spectroscopy gives it in thin films. Ferromagnetic resonance and Brillouin light scattering give the long wavelengths. |
| **Where it appears** | Band ferromagnets (Fe, Co, Ni), ferromagnets with local moments (EuO), magnetic insulators with long-lived magnons (yttrium iron garnet) |
| **The calls** | `calc.get_magnon_dispersion(qpoints, frequencies)`, `calc.get_spin_susceptibility(q, frequencies)` |

## A tip that moves, and a spin that flips

Let us take the simplest ferromagnet, a chain of moments that all point up. Each
atom has a moment of $M$ Bohr magnetons along the unit vector $\mathbf e_n$, and
neighbours are coupled by an exchange $J > 0$, so the energy is
$-J\sum_n \mathbf e_n\cdot\mathbf e_{n+1}$. How do we lower the total moment by
one spin flip, which is 2 $\mu_B$? The first idea is to reverse the moment of
one atom, which for $M = 1$ is one spin flip. This breaks two bonds and costs
$4J$. The second idea is to share the reversal between all the atoms. We tip
every moment by the same small angle, and we let the tips turn around the
magnetization with a phase that grows by $qa$ from one atom to the next. Then
each bond is only a little away from parallel. The exchange pulls each tipped
moment back toward its neighbours, so the tips precess, and the pattern moves
through the crystal as a wave of energy:

$$
\hbar\omega(q) = \frac{4J}{M}\,(1 - \cos qa) \simeq D q^2 ,
\qquad D = \frac{2Ja^2}{M} ,
$$

meaning that a long wave costs almost nothing. This is a spin wave, and its
quantum is a magnon. The constant $D$ is the spin-wave stiffness.

![Sketch: a spin wave on a chain seen from the side and from above, and its dispersion in a Heisenberg model.](img/magnons_sketch_precession.png#only-light)
![Sketch: a spin wave on a chain seen from the side and from above, and its dispersion in a Heisenberg model.](img/magnons_sketch_precession-dark.png#only-dark)

In the upper row of the left panel we see the chain from the side. Every moment
is tipped away from the magnetization by the same angle, and its tip is on a
circle. In the lower row we see the same moments from above. The transverse part
of the moment turns by $qa$, here 45 degrees, from one atom to the next, so the
wave repeats after eight atoms. In time every tip goes around its circle with
the frequency $\omega(q)$. The right panel is the dispersion above. It starts as
$Dq^2$, the dashed line, and it is largest at the zone boundary, where
neighbouring tips are opposite.

In a metal there is a second way to change the spin. The moment is carried by
band electrons, and we can move one electron from the majority band at
$\mathbf k$ to the minority band at $\mathbf k + \mathbf q$. At $\mathbf q = 0$
this costs the exchange splitting of the bands. At a finite $\mathbf q$ it costs
a whole range of energies, one for each $\mathbf k$. These single spin flips are
the Stoner excitations, and the range is the Stoner continuum. Where the magnon
meets the continuum it can decay into single spin flips, so it gets a width.

??? example "Code of this figure (docs/figures/magnons_sketch_precession/)"

    ```python title="plot.py"
    --8<-- "magnons_sketch_precession/plot.py"
    ```

## Where magnons are measured

- **Band ferromagnets.** In iron, cobalt and nickel, neutrons see spin waves
  that start as $Dq^2$, with $D$ of about 300 meV Å$^2$ in iron and about
  550 meV Å$^2$ in nickel. The moment is carried by band electrons, so the
  Stoner continuum is there too. The magnons are sharp at low energy and become
  broad at high energy.
- **Ferromagnets with local moments.** In EuO the moment is in the 4f shell of
  europium and the crystal is an insulator, so there are no single spin flips at
  low energy. The magnons are sharp over the whole Brillouin zone, and a
  Heisenberg model with two exchange constants describes them.
- **Magnetic insulators for magnonics.** In yttrium iron garnet the magnons live
  for a very long time, so they can carry a signal. Ferromagnetic resonance and
  Brillouin light scattering see them at long wavelengths.

Inelastic neutron scattering measures the energy and the momentum that a neutron
gives to the crystal, so it gives $\omega(\mathbf q)$ and the width of the magnon
directly. In a film of a few atomic layers there is too little material for
neutrons, and spin-polarized electron energy loss spectroscopy is used instead.
Ferromagnetic resonance measures the mode at $\mathbf q = 0$. Without
spin-orbit coupling this mode is at zero energy in zero field. The magnetic anisotropy pushes
it up, and we compute the anisotropy on the page about
[magnetic anisotropy](anisotropy.md).

## The transverse spin susceptibility

We now compute both excitations from first principles. Both live in the
transverse spin susceptibility $\chi^{+-}(\mathbf q,\omega)$, the response of
the magnetization to a transverse field of wavevector $\mathbf q$ and frequency
$\omega$:

$$
\chi^{+-} = \bigl[1 - \chi_0^{+-} f_{xc}^{+-}\bigr]^{-1}\chi_0^{+-},
\qquad
f_{xc}^{+-}(\mathbf r) = \frac{B_{xc}(\mathbf r)}{m(\mathbf r)} .
$$

Here $\chi_0^{+-}$ is the Kohn-Sham response, a sum over pairs of states with the
majority state at $\mathbf k$ and the minority state at $\mathbf k + \mathbf q$,
and its spectral weight is the Stoner continuum. The kernel $B_{xc}/m$ is the
exchange field of the electrons, and it pulls a pole out below the continuum. This
pole is the magnon. There is no Coulomb term, because a transverse spin fluctuation
moves no charge.

The simplest model that has both excitations is a chain with one band for each
spin and an interaction $U$ on each atom. In mean field the two bands are split
by $\Delta = Um$, where $m$ is the moment of an atom. The equation above then
reads $\chi = \chi_0/(1 - U\chi_0)$, so $U = \Delta/m$ takes the place of the
kernel $B_{xc}/m$.

![Sketch: the bands of a chain with an exchange splitting, its spin excitations against the wavevector, and the spectral weight at one wavevector.](img/magnons_sketch_stoner.png#only-light)
![Sketch: the bands of a chain with an exchange splitting, its spin excitations against the wavevector, and the spectral weight at one wavevector.](img/magnons_sketch_stoner-dark.png#only-dark)

The left panel shows the two bands. The majority band is filled up to the Fermi
level and the minority band is empty. The arrow is one Stoner excitation, from
an occupied majority state at $k$ to a minority state at $k + q$. The middle
panel is the spectral weight of $\chi^{+-}$ in the plane of $q$ and $\omega$.
Between the dashed lines is the Stoner continuum. At $q = 0$ it is the single
energy $\Delta$, and it becomes wider with $q$. Below it there is one sharp
line that starts at zero energy at $q = 0$, the magnon. The right panel is a cut
at $q = \pi/2$. The grey area is the weight of the independent spin flips,
$\chi_0$. With the interaction most of the weight is in the sharp peak below the
continuum. In this model the magnon stays below the continuum for every $q$. In
a real metal the continuum also comes down to low energy at some wavevectors,
and there the magnon is broad.

??? example "Code of this figure (docs/figures/magnons_sketch_stoner/)"

    ```python title="plot.py"
    --8<-- "magnons_sketch_stoner/plot.py"
    ```

## The Goldstone condition

One condition is exact. Turning all spins together costs nothing, so the magnon at
$\mathbf q = 0$ has zero energy. This is Goldstone's theorem. The code checks it
through the identity $\chi_0^{+-}(0, 0)\,B_{xc} = m$. A finite basis and a finite
number of bands break it, so how far a calculation misses it is the error bar of
that calculation. With `goldstone_correction=True` we scale the kernel by one
number, the same at every $\mathbf q$, so that the magnon at $\mathbf q = 0$ is
exactly at zero energy. The result reports the miss before the correction.

![Sketch: the enhancement against the wavevector for a stable and an unstable ferromagnet, and the magnon with a kernel that is too weak.](img/magnons_sketch_goldstone.png#only-light)
![Sketch: the enhancement against the wavevector for a stable and an unstable ferromagnet, and the magnon with a kernel that is too weak.](img/magnons_sketch_goldstone-dark.png#only-dark)

The sketch shows the condition in the chain of the last section. The left panel
is the enhancement, which is $U\chi_0(q, 0)$ in the model and the largest
eigenvalue of $\chi_0^{+-} f_{xc}^{+-}$ at zero frequency in the code. It is
exactly 1 at $q = 0$. For the splitting $\Delta = 3t$ it is below 1 everywhere
else, and the ferromagnet is stable. For $\Delta = 1.6t$ it goes above 1 at
small $q$. There a spiral of that $q$ has a lower energy than the ferromagnet,
and there is no magnon. The right panel shows what a missed condition does. With
a kernel that is 5% too weak, the magnon at $q = 0$ is not at zero but at
$0.05\,\Delta$, and the whole branch is shifted up. One scale factor on the
kernel puts it back on the blue line. A kernel that is too strong does the
opposite. It pushes the enhancement at $q = 0$ above 1, so the ferromagnet looks
unstable there.

??? example "Code of this figure (docs/figures/magnons_sketch_goldstone/)"

    ```python title="plot.py"
    --8<-- "magnons_sketch_goldstone/plot.py"
    ```

## The magnon of nickel

Here we take fcc nickel, collinear, on a $4\times4\times4$ mesh with `nosym`. We
compute the dispersion with `nickel.get_magnon_dispersion()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

nickel = Calculator.from_keywords(
    lattice="fcc", a=6.65 * bohr, atoms=[("Ni", (0, 0, 0))],
    pseudos={"Ni": "Ni.pbe-nc-sg15.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=60.0 * RY_TO_EV, kmesh=(4, 4, 4), smearing=0.02 * RY_TO_EV,
    spin="collinear",
    qe={"system": {"starting_magnetization(1)": 0.3, "nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.3}})
disp = nickel.get_magnon_dispersion([(0, 0, 0), (0, 0.25, 0.25)],
                                    np.linspace(0, 0.06, 13), nbnd=24,
                                    ecut_response=40.0, broadening=3e-3,
                                    goldstone_correction=True)
print(f"moment          {nickel.get_scf().magnetization:.3f} mu_B")
print(f"Goldstone miss  {100 * disp.goldstone:.2f} %")
print(f"magnon          {disp.energies_mev[1]:.0f} meV at q = (0, 1/4, 1/4)")
print(f"enhancement     {np.round(disp.enhancements, 4)}")
```

```
moment          0.579 mu_B
Goldstone miss  2.29 %
magnon          431 meV at q = (0, 1/4, 1/4)
enhancement     [1.     0.6457]
```

The magnon energy depends on how far the SCF is converged. At the
`conv_thr = 1e-9` of this input it is 431 meV, and with `conv_thr = 1e-12` it is
433.8 meV, so the printed value carries about 3 meV of SCF error. For nickel the
Goldstone miss comes from `ecut_response`: more bands change nothing, while a
larger `ecut_response` takes the miss from 10% to 2%. The `enhancement` is the
largest eigenvalue of $\chi_0^{+-} f_{xc}^{+-}$ at zero frequency, and it is 1
at $\mathbf q = 0$. Where it is above 1 the ferromagnet is not stable, meaning
that a spiral of that $\mathbf q$ has a lower energy, and the code reports an
instability instead of a magnon.

??? note "The arguments of the call"

    - A $\mathbf q$ in crystal coordinates must be a difference of two k-points
      of this mesh, because the states at $\mathbf k + \mathbf q$ come from the
      same mesh.
    - The frequencies are in Ry.
    - `nbnd` is the number of bands in the sum over states.
    - `ecut_response` is the cutoff in Ry of the reciprocal-lattice vectors of
      the response.
    - If you want $\chi^{+-}$ at one $\mathbf q$, you can use
      `get_spin_susceptibility(q, frequencies)`, which gives
      `.spectral_function`, `.kohn_sham_spectral_function` and `.goldstone`.

![The magnon of nickel along Gamma-X, and the spectral function at X with the Stoner continuum.](img/magnons_dispersion.png#only-light)
![The magnon of nickel along Gamma-X, and the spectral function at X with the Stoner continuum.](img/magnons_dispersion-dark.png#only-dark)

Here we follow the magnon of nickel from $\Gamma$ to X, on a $6\times6\times6$ mesh,
so the wavevectors are $(0, s, s)$ with $s = 0, 1/6, 1/3, 1/2$. On this mesh the
moment is 0.624 $\mu_B$ and the Goldstone miss is 2.2%. In the left panel we see
that the magnon starts at zero energy at $\Gamma$, as it must, and rises to 269 meV
at 0.60 Å$^{-1}$ and 515 meV at 1.19 Å$^{-1}$, and then comes down a little to
483 meV at X. Four points are all that this mesh gives, so the curve between them
is only a guide to the eye, and a finer mesh is what a real dispersion needs. The
measured spin-wave stiffness of nickel, about 550 meV Å$^2$, would give 195 meV at
0.60 Å$^{-1}$, but the quadratic law holds only at smaller $q$ than this mesh can
reach. In the right panel we show the spectral function at X. The grey area is the
Stoner continuum of independent spin flips, which peaks near 790 meV. With the
exchange kernel, the weight moves into a sharp peak at 480 meV, below the
continuum. This peak is the magnon, a collective mode in which no single electron
flips its spin. It is the right panel of the sketch of the chain, now for a real
metal.

The script of this figure still reads the `pw.x` file `ni.in`. The figure takes
49 minutes on one core, so we did not run it again with the keyword input.

??? example "Code of this figure (docs/figures/magnons_dispersion/)"

    ```python title="compute.py"
    --8<-- "magnons_dispersion/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "magnons_dispersion/plot.py"
    ```

## What the adiabatic kernel leaves out

The kernel $B_{xc}/m$ is local in space and does not depend on the frequency,
so three things are outside this calculation. The first one is the size of the
exchange splitting. The kernel is the exchange field of the ground state, so an
error of the functional in the splitting goes directly into the magnon energy.
For nickel the local and gradient functionals give a splitting about twice as
large as the one that photoemission measures, so we expect the magnon of this
page to be too high. The second one is the lifetime. The only damping here is
the decay into single spin flips. The scattering of a magnon by other magnons
and by phonons is not in the kernel. The third one is temperature. The
calculation is for the ground state, and the measured stiffness falls as the
crystal warms up. Spin-orbit coupling is also left out, so the magnon at
$\mathbf q = 0$ has no anisotropy gap.

!!! note "Limits"
    These are the limits that you meet first. The table after this note has the
    complete list.

    - **A collinear magnet.** Magnons need `nspin = 2`, because without a
      collinear magnetization there is no transverse channel and the kernel
      $B_{xc}/m$ does not exist. A noncollinear texture, spin-orbit coupling and
      a spin spiral give an error.
    - **The full k-mesh.** A symmetry-reduced k-set gives an error, and you run
      with `nosym = .true.` and `noinv = .true.`.
    - **A $\mathbf q$ of the mesh.** A $\mathbf q$ that is not a difference of
      two k-points of the mesh gives an error.
    - **No PAW.** A PAW dataset gives an error. Norm-conserving and ultrasoft
      datasets work.

??? note "All the limits of the magnons, as a table"

    Each row is one combination, what the code does with it, and why or what to
    do.

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | An unpolarized run | Error | Magnons need `nspin = 2`. Without a collinear magnetization there is no transverse channel and the kernel $B_{xc}/m$ does not exist. |
    | A spinor run (`noncolin = .true.`) with its moment along $z$ and no spin-orbit coupling | Works | It gives the same numbers as the `nspin = 2` run. |
    | A noncollinear texture | Error | It needs the full $4\times4$ spin-density response. |
    | Spin-orbit coupling, or an ultrasoft spinor run | Error | |
    | A symmetry-reduced k-set | Error | Magnons need the full k-mesh, so you run with `nosym = .true.` and `noinv = .true.`. The reason is that $\chi_0^{+-}(\mathbf G,\mathbf G')$ is a matrix in two $\mathbf G$ indices that we do not symmetrise, and the states at $\mathbf k + \mathbf q$ must come from the same mesh. |
    | A $\mathbf q$ that is not a difference of two k-points of the mesh | Error | |
    | A negative `ecut_response` | Error | |
    | `ecut_response = 0` | Works | It keeps $\mathbf G = 0$ alone. |
    | A PAW dataset | Error | Its exchange field has a part on the spheres that the kernel does not see, so the enhancement would be wrong. |
    | An ultrasoft dataset | Works | We include its augmentation charge in every matrix element. |
    | A spin spiral | Error | Its two spinor components live on plane-wave spheres centred at $\mathbf k$ plus and minus half the spiral wave vector, and the matrix elements we compute need one sphere. |
    | A Hubbard $U$ with the simplified functional | Works | The response then has one more entry for each pair of orbitals of a correlated atom, and you pass nothing new. |
    | A Hubbard $J$ (the full functional), or `BETA` | Error | |
    | A uniform `B_field` | Works | The magnon at $\mathbf q = 0$ then sits at the Zeeman energy $2B$, not at zero, and `.goldstone` is read there. `.larmor` gives this energy. |
    | A constrained moment | Error | It changes the functional. |
    | A `LOCAL_MAGNETIC_FIELDS` card | Error | A field inside spheres has no single Zeeman energy. |
    | A potential-only meta-GGA | Error | It has no exchange-correlation energy, and the kernel comes from the energy staying the same under a global spin rotation. |
    | A run with `nosource` | Error | The kernel $B_{xc}/m$ is a scalar only while $B_{xc}$ is parallel to $\mathbf m$, which is what the source-free projection breaks. |
    | `goldstone_correction=True` with `interacting=False` | Error | The correction needs the interacting response at $\mathbf q = 0$. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | A spinor run of a collinear magnet, with its moment along $z$ and no spin-orbit coupling | The `nspin = 2` run | The same numbers. |
    | The magnon of nickel at $\mathbf q = (0, 1/4, 1/4)$ at `conv_thr = 1e-9` | The same run at `conv_thr = 1e-12` | 431 meV against 433.8 meV, so about 3 meV of SCF error. |
    | The Goldstone miss of nickel against `nbnd` and `ecut_response` | | More bands change nothing. A larger `ecut_response` takes the miss from 10% to 2%. |

## Things to try

- **Switch the correction off.** Set `goldstone_correction=False` in the call
  for nickel. The enhancement at $\mathbf q = 0$ is then slightly above 1, by
  less than one per cent. What does the code report at $\mathbf q = 0$, and how
  much does the magnon at $(0, 1/4, 1/4)$ move?
- **Keep one plane wave.** Set `ecut_response=0.0`, which keeps
  $\mathbf G = 0$ alone in the response. The exchange field of nickel is
  concentrated on the $d$ shell, far from uniform. How large is the Goldstone
  miss now, and is the magnon still below the continuum?

The notebook for this page is
[38, magnons](https://github.com/joselado/defuqumat/blob/master/notebooks/38_magnons.ipynb).
