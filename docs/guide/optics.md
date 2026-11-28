# Optical spectra

Which photons does a crystal absorb, and what does the light that it reflects
say about its electrons? In this page we first see how the bands decide the
absorption, and where the bands alone are not enough. Then we compute the
absorption spectrum of silicon from time-dependent density-functional theory
(TDDFT), which is what ellipsometry measures, and we see what a kernel must do
to bind an electron and a hole into an exciton. We also compute the whole
optical conductivity tensor of nickel, a magnetic metal, and from its
off-diagonal part the Kerr rotation of the light it reflects. At the end we
compute the optical conductivity with no band at all, for large supercells.

| | In short |
|---|---|
| **What we compute** | The macroscopic dielectric function $\epsilon_M(\omega)$ with an exchange-correlation kernel, the optical conductivity tensor $\sigma_{ij}(\omega)$ with its Drude term, the Kerr angle $\theta_K + i\eta_K$, and $\mathrm{Re}\,\sigma$ from the Kubo-Greenwood formula |
| **What measures it** | Ellipsometry and optical absorption give $\epsilon_M$. Reflectivity gives $\sigma_{xx}$. A magneto-optical Kerr measurement gives $\sigma_{xy}$, and a Hall bar gives its static limit. |
| **Where it appears** | Semiconductors (Si, GaAs), insulators with strong excitons (LiF, one layer of MoS$_2$), the coloured metals (Cu, Au), magnetic metals (Ni, Fe) |
| **The calls** | `calc.get_absorption(frequencies)`, `calc.get_optical_conductivity()` with `sigma.kerr`, `calc.get_kpm_conductivity()` |

## Which photons does a crystal absorb?

Let us take the simplest insulator, with one occupied band $E_v(\mathbf k)$ and
one empty band $E_c(\mathbf k)$. A photon of visible light has a wavelength of
hundreds of nanometres, a thousand times the lattice constant, so on the scale
of the Brillouin zone it carries no momentum. When an electron absorbs it, the
electron goes up in energy at the same $\mathbf k$. So a photon of energy
$\hbar\omega$ can be absorbed only at the k-points where

$$
E_c(\mathbf k) - E_v(\mathbf k) = \hbar\omega ,
$$

and how much is absorbed depends on how many k-points these are. This number is
the joint density of states. It is zero below the smallest vertical distance
between the two bands, the direct gap, and it is large where the two bands are
parallel, because there many k-points have the same transition energy.

![Sketch: vertical transitions between a valence and a conduction band of a chain, and the joint density of states.](img/optics_sketch_transitions.png#only-light)
![Sketch: vertical transitions between a valence and a conduction band of a chain, and the joint density of states.](img/optics_sketch_transitions-dark.png#only-dark)

The left panel shows the two bands of a chain, and three vertical transitions.
The green one, at $k = 0$, is the smallest, the gap $E_g$. The pink one, at the
zone boundary, is the largest, $3E_g$ in this model. The right panel is the
joint density of states. It starts at the gap, and it has a peak at each of the
two energies, because at $k = 0$ and at the zone boundary both bands are flat,
so they are parallel. In three dimensions these peaks become weaker, kinks or
shoulders, but a region of the zone where two bands run parallel still gives a
strong peak. The $E_1$ and $E_2$ peaks of silicon, which we compute below, are
of this kind.

??? example "Code of this figure (docs/figures/optics_sketch_transitions/)"

    ```python title="plot.py"
    --8<-- "optics_sketch_transitions/plot.py"
    ```

This is what is called interband absorption, and the peaks are the critical
points of the band structure. Two things are missing from this picture. The
first one is that the electron and the hole that it leaves attract each other,
so they can form a bound pair, an exciton, with an energy below the gap. The
second one is a metal. There an electron can also be excited inside one band,
at the Fermi level, and this gives the Drude peak at low frequency. We meet
both in this page.

## Where it appears

- **Silicon and GaAs.** The absorption of silicon has two strong peaks, $E_1$
  at about 3.4 eV and $E_2$ at about 4.25 eV, from regions where the valence and
  the conduction band are parallel. Ellipsometry measures them. GaAs has a
  direct gap of about 1.42 eV, so it absorbs strongly from the gap on, which is
  why it is a material for solar cells and lasers.
- **LiF and other wide-gap insulators.** The screening is weak, so the electron
  and the hole bind strongly. The absorption of LiF starts with a sharp exciton
  peak near 12.6 eV, more than 1 eV below the gap.
- **One layer of MoS$_2$.** In two dimensions the screening is even weaker. The
  absorption has two exciton peaks, A and B, at about 1.9 and 2.0 eV, and their
  binding energy is a few tenths of an eV.
- **Copper, gold and silver.** A metal reflects because of its free carriers,
  the Drude term. Copper and gold are coloured because interband transitions
  from the d bands start at about 2 eV, inside the visible. In silver they
  start near 4 eV, so silver reflects all visible light.
- **Nickel and iron.** A magnet with spin-orbit coupling turns the polarization
  of the light that it reflects. For nickel the rotation in the visible is
  about 0.1 degree. A magneto-optical microscope uses it to image magnetic
  domains.

## The absorption spectrum

What does an optical absorption experiment measure? It measures the imaginary part
of the macroscopic dielectric function, $\mathrm{Im}\,\epsilon_M(\omega)$, which is
also what ellipsometry gives. We build it in two steps. The first is the response
of independent Kohn-Sham electrons, as a matrix in the reciprocal lattice vectors
$\mathbf G$:

$$
\chi^0_{\mathbf G\mathbf G'}(\omega) = \frac{1}{\Omega}\sum_{\mathbf k}\sum_{ij}
\frac{(f_i-f_j)\,\rho^{ij}_{\mathbf G}\,\rho^{ij*}_{\mathbf G'}}
     {\epsilon_i-\epsilon_j+\omega+i\eta},
\qquad
\rho^{ij}_{\mathbf G}=\langle u_i|e^{-i\mathbf G\cdot\mathbf r}|u_j\rangle .
$$

This is a sum over pairs of occupied and empty bands, the vertical transitions of
the sketch, so it needs empty bands, and $\eta$ is the broadening of every peak.
The second step is a Dyson equation, which adds the Coulomb interaction $v$ and
the exchange-correlation kernel $f_{xc}$:

$$
\epsilon^{-1} = 1 + X\left(1 - X - \tilde f_{xc}X\right)^{-1},
\qquad X = v^{1/2}\chi^0 v^{1/2},
\qquad \tilde f_{xc} = v^{-1/2} f_{xc} v^{-1/2},
\qquad
\epsilon_M(\omega) = \frac{1}{\left[\epsilon^{-1}(\omega)\right]_{00}} .
$$

The macroscopic dielectric function is the inverse of the head of
$\epsilon^{-1}$, meaning that the other elements of the matrix, the local fields,
enter $\epsilon_M$ through the inversion. With $f_{xc}=0$ the result is the
random-phase approximation (RPA). The kernel is what can bind an electron-hole
pair into an exciton, and here the question is how strong the kernel is at long
wavelength. We measure it with one number,

$$
\alpha = -4\pi\,[\tilde f_{xc}]_{00} .
$$

This is the $\alpha$ of the long-range kernel $f_{xc}=-\alpha/q^2$ that has the
same head as our kernel. In ALDA the kernel is finite at $\mathbf q = 0$ while
$v$ diverges, so $\alpha$ is exactly zero, and so ALDA cannot bind an exciton in
a crystal.

![Sketch: the energy levels of an electron-hole pair, the absorption with and without the attraction, and the size of two kinds of kernel at small q.](img/optics_sketch_exciton.png#only-light)
![Sketch: the energy levels of an electron-hole pair, the absorption with and without the attraction, and the size of two kinds of kernel at small q.](img/optics_sketch_exciton-dark.png#only-dark)

The sketch shows what is at stake. In the left panel, a free electron and a free
hole have at least the energy of the gap. With the attraction between them, the
pair also has bound states below the gap, at $E_g - R/n^2$ for two parabolic
bands, as the levels of a hydrogen atom. The middle panel is the absorption of
this model. Without the attraction it starts at the gap as a square root, the
dashed line. With it, there is a strong line at $n = 1$, a weaker one at
$n = 2$, and the absorption above the gap is also larger. The binding energy
$R$ is about 15 meV in silicon and more than 1 eV in LiF. The right panel shows
why a local kernel cannot do this. Light probes the crystal at $q \to 0$, where
the Coulomb interaction goes as $1/q^2$. A kernel that goes as $-\alpha/q^2$ keeps
a fixed fraction $\alpha/4\pi$ of it. A kernel that is finite at $q = 0$ is
smaller than $v$ by a factor $q^2$, so nothing of it is left in the limit.

??? example "Code of this figure (docs/figures/optics_sketch_exciton/)"

    ```python title="plot.py"
    --8<-- "optics_sketch_exciton/plot.py"
    ```

The bootstrap kernel of Sharma, Dewhurst, Sanna and Gross,

$$
f^{\rm BS}_{xc} = -\,\frac{\epsilon^{-1}(\mathbf q,0)\,v(\mathbf q)}{\epsilon_0(\mathbf q,0)-1},
\qquad \epsilon_0 = 1 - v\chi^0 ,
$$

goes as $1/q^2$, so its $\alpha$ is not zero. It has no free parameter, and since it
depends on $\epsilon^{-1}$ itself, the kernel and the Dyson equation are solved
together until they agree. Here we take silicon in LDA on a $4\times4\times4$ grid,
and we compute its spectrum with `calc.get_absorption()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom

silicon = Calculator.from_keywords(
    lattice="fcc", a=10.20 * bohr,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=18.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"system": {"nosym": True, "noinv": True},
        "electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
omega = np.arange(0.0, 0.60, 0.004)          # Ry
spectrum = silicon.get_absorption(omega, kernel="bootstrap", nbnd=60,
                                  ecut_response=8.0, broadening=0.012)

print(f"alpha = {spectrum.alpha:+.4f} after {spectrum.iterations} passes")
print(f"eps_M(0) in RPA = {spectrum.static_rpa:.3f}, "
      f"band truncation {spectrum.static_residual:+.4f}")
peak = np.argmax(spectrum.absorption)
print(f"largest Im eps_M = {spectrum.absorption[peak]:.2f} "
      f"at {spectrum.frequencies_ev[peak]:.2f} eV")
```

```
alpha = +0.0232 after 9 passes
eps_M(0) in RPA = 22.332, band truncation -0.0129
largest Im eps_M = 79.18 at 3.76 eV
```

The bootstrap kernel converged in 9 passes, and its long-range strength is
$\alpha = +0.0232$. The second line is a check on the number of empty bands, which
is the one error of a sum over states that gives no visible symptom. The band
truncation is $\epsilon_M(0)$ of this run in RPA minus the same quantity from the
static linear response, which needs no empty bands at all, so the sum over 60
bands is 0.013 below the complete value, and `nbnd` is what makes the difference
smaller. The value 22.33 itself is far from the measured dielectric constant of
silicon, 11.7. A converged LDA calculation gives about 13 to 14, already above
11.7, so most of the distance to 22.33 comes from this $4\times4\times4$ grid,
which is too coarse even for the static limit, and you should read the spectra
below as a demonstration of the method rather than as
converged numbers. The largest absorption is at 3.76 eV, below the measured $E_2$
peak of silicon at 4.25 eV, and 64 k-points give a spectrum made of separate peaks
of width $\eta$ rather than a smooth curve. The keywords `nosym` and `noinv` keep
all 64 points of the grid.

??? note "The keywords of `get_absorption`, and what it returns"

    - **`frequencies`**: the photon energies, in Ry. This is the one argument you
      must give.
    - **`kernel`**: `"rpa"`, `"alda"`, `"lrc"`, `"bootstrap"` or `"bootstrap-1"`.
      `"lrc"` is the long-range kernel $f_{xc} = -\alpha/q^2$ and needs `alpha=`, an
      empirical number for each material. `"bootstrap-1"` is the bootstrap evaluated
      once from the RPA $\epsilon^{-1}$, with no iteration.
    - **`nbnd`**: the number of bands of the sum over states. If you do not give it,
      the code takes four times the number of occupied bands.
    - **`ecut_response`**: the cutoff in Ry of the $\mathbf G$ vectors of the matrix
      $\chi^0_{\mathbf G\mathbf G'}$. Too small a value leaves out the local fields,
      and the cost grows as its square.
    - **`broadening`**: $\eta$ in Ry, the width of every peak.
    - **`scissor`**: a rigid shift of the empty bands in Ry, which corrects the LDA
      gap. It is applied to the energies and to the velocity matrix elements.
    - **`kpoints`**: a denser full k-grid for the spectrum than the one of the SCF.
      It can be the whole grid or its irreducible wedge.

    `spectrum.absorption` is $\mathrm{Im}\,\epsilon_M$ averaged over the three
    directions, on `spectrum.frequencies_ev`. `spectrum.epsilon` is the whole complex
    $3\times3$ tensor at each frequency, and `spectrum.epsilon_no_local_fields` is the
    same without the local fields. `spectrum.plot()` draws the spectrum.

![The absorption spectrum of silicon with the RPA, ALDA and bootstrap kernels, and what each kernel changes.](img/optics_absorption.png#only-light)
![The absorption spectrum of silicon with the RPA, ALDA and bootstrap kernels, and what each kernel changes.](img/optics_absorption-dark.png#only-dark)

On the left we see the spectrum of silicon with three kernels, on the same
$\chi^0$, and in the right panel the difference of each kernel to RPA. We see two
peaks, at 2.8 and 3.76 eV, which are the $E_1$ and $E_2$ peaks of silicon, both
below the measured 3.4 and 4.25 eV because of the LDA gap. The dashed curve is RPA
without the local fields, and the local fields take its $E_2$ peak down from 89.0
to 80.1, about 10%. Both kernels are attractive, so they move oscillator strength
down in energy, from $E_2$ to $E_1$, and the first moment of the spectrum goes
from 3.648 eV in RPA to 3.592 eV with ALDA and 3.587 eV with the bootstrap. The
bootstrap raises the $E_1$ peak by up to 10.9 and ALDA by up to 12.8, so on this
plot ALDA moves about as much weight as the bootstrap does. Silicon has only a weakly
bound exciton, of about 15 meV, far below the broadening here, so there is no peak
below the gap for either kernel to create. The
difference between the two is the number $\alpha$, exactly zero for ALDA and
$+0.0232$ for the bootstrap, and it decides what happens in a crystal where the
electron-hole attraction is strong enough to bind a pair below the gap.

??? example "Code of this figure (docs/figures/optics_absorption/)"

    ```python title="compute.py"
    --8<-- "optics_absorption/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "optics_absorption/plot.py"
    ```

## The optical conductivity

We now go to a metal, and to the whole tensor of the optical conductivity, which
is the current along $i$ that a field along $j$ at frequency $\omega$ drives. In
the independent-particle picture it is a sum over pairs of bands, plus the Drude
term of the carriers at the Fermi level:

$$
\sigma_{ij}(\omega) = \frac{i}{\Omega}\sum_{\mathbf k}\sum_{n,m}
  \frac{W_n\,(1-f_m)}{\epsilon_{mn}}
  \left[\frac{v^i_{nm}v^j_{mn}}{\omega-\epsilon_{mn}+i\eta}
      + \frac{\overline{v^i_{nm}v^j_{mn}}}{\omega+\epsilon_{mn}+i\eta}\right]
  + \frac{\omega_{p,ij}^2}{4\pi(\gamma - i\omega)},
\qquad
\omega_{p,ij}^2 = \frac{4\pi}{\Omega}\sum_{\mathbf k} w_{\mathbf k}\sum_n
   v^i_{nn}\,v^j_{nn}\,\delta(\epsilon_{n\mathbf k} - E_F) .
$$

Here $v = \partial H/\partial\mathbf k$ is the velocity operator, which includes
the nonlocal part of the pseudopotential, $\epsilon_{mn}$ is the energy of the
transition and $\omega_p$ is the plasma frequency, a Fermi-surface average of the
squared band velocity. $W_n$ is the occupation of band $n$ times its k weight,
$f_m$ the occupation of band $m$, and $\gamma$ the relaxation rate of the Drude
term. The diagonal part, $\mathrm{Re}\,\sigma_{xx}$, is the
normal absorption of the metal, and the optical constants that reflectivity and
ellipsometry measure follow from it through
$\epsilon_{ij}(\omega) = \delta_{ij} + 4\pi i\sigma_{ij}/\omega$.

![Sketch: the two kinds of excitation in a metal, and the Drude and interband parts of its conductivity.](img/optics_sketch_metal.png#only-light)
![Sketch: the two kinds of excitation in a metal, and the Drude and interband parts of its conductivity.](img/optics_sketch_metal-dark.png#only-dark)

The sketch shows the two terms. In the left panel the Fermi level cuts the lower
band. The green arrow is an excitation inside this band, at the Fermi level,
which needs almost no energy. The pink arrow is a vertical transition to the
empty band. In the right panel the first kind gives the Drude peak at
$\omega = 0$. Its width is the relaxation rate $\gamma$, and its area is
$\omega_p^2/8$, so it does not depend on $\gamma$. The second kind gives the
interband part, which starts at the smallest vertical transition from an occupied
state. A metal looks coloured when this part starts inside the visible.

??? example "Code of this figure (docs/figures/optics_sketch_metal/)"

    ```python title="plot.py"
    --8<-- "optics_sketch_metal/plot.py"
    ```

The antisymmetric part, $\sigma_{xy} = -\sigma_{yx}$, is different. Time reversal
makes it zero, so a crystal with no magnetic order has none, however heavy its
atoms are. A collinear magnet without spin-orbit coupling has none either, because
a spin rotation combined with time reversal is still a symmetry. So
$\sigma_{xy}$ needs magnetism and spin-orbit coupling together, and fcc nickel has
both. Its static limit, taken with $\eta \to 0$ first, is the anomalous Hall
conductivity, the transverse current that flows with no applied magnetic field. Here we take nickel with spin-orbit
coupling and the moment along $z$, on a $4\times4\times4$ grid, and we compute
the tensor with `calc.get_optical_conductivity()`:

```python
nickel = Calculator.from_keywords(
    lattice="fcc", a=6.65 * bohr, atoms=[("Ni", (0, 0, 0))],
    pseudos={"Ni": "Ni.rel-pbe-nc-dojo.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=60.0 * RY_TO_EV, kmesh=(4, 4, 4),
    smearing=0.02 * RY_TO_EV, smearing_type="mv", spin_orbit=True,
    qe={"system": {"nosym": True,
                   "starting_magnetization(1)": 0.3, "angle1(1)": 0.0},
        "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.3}})
sigma = nickel.get_optical_conductivity(nbnd=36, window=0.6, nw=200,
                                        broadening=0.01)

ev = sigma.frequencies_ev
s = sigma.sigma_s_per_cm                     # (frequency, 3, 3), S/cm
i = np.argmin(abs(ev - 1.0))
print(f"at {ev[i]:.2f} eV: sigma_xx = {s[i, 0, 0].real:8.1f} S/cm")
print(f"           sigma_xy = {s[i, 0, 1].real:8.1f} S/cm")
print(f"gap at the band cut {sigma.band_cut_gap:.4f} Ry, "
      f"{sigma.degenerate_pairs} pairs dropped")
```

```
at 0.98 eV: sigma_xx =   2917.3 S/cm
           sigma_xy =   -139.4 S/cm
gap at the band cut 0.0054 Ry, 0 pairs dropped
```

At 1 eV the off-diagonal conductivity is about 5% of the diagonal one, and this
small ratio is the reason a Kerr angle is a fraction of a degree. The last line
says that the sum over 36 bands stops at a gap of 0.0054 Ry and that no pair of
bands was dropped as degenerate. The conductivity is a fixed-density calculation
with empty bands on top of the SCF, on the k-points of the SCF unless you give
others. Note that 64 k-points are far too few for a metal, so these two numbers
are not converged, and in the next section we see by how much. The starting
moment goes in the `qe` dictionary as `starting_magnetization(1)` with
`angle1(1) = 0`, which puts it along $z$.

??? note "The keywords of `get_optical_conductivity`, and what it returns"

    - **`nbnd`**: the number of bands. If you do not give it, the code takes three
      times the number of occupied bands.
    - **`window`, `nw`**: the frequency grid, from zero to `window` Ry in `nw` points.
      The first point is $\omega = 0$, which is what `sigma.hall_conductivity` reads.
    - **`frequencies`**: your own frequencies in Ry, in place of `window` and `nw`.
    - **`broadening`**: $\eta$ in Ry, the width of every interband transition.
    - **`relaxation`**: $\gamma$ in Ry of the Drude term. If you do not give it, the
      code takes `broadening`.
    - **`intraband`**: `False` leaves out the Drude term.
    - **`scissor`**: a rigid shift of the empty bands in Ry.
    - **`kpoints`**: a denser full grid for the sum, in place of the grid of the SCF.
      It can be the whole grid or its irreducible wedge.
    - **`fermi_energy`**: the Fermi level in Ry. With a denser grid you give the one of
      the SCF, `fermi_energy=scf.fermi_energy`, so the occupations stay those of the
      ground state. A run with `tot_magnetization` has one Fermi level per spin
      channel. Then you give the pair, `fermi_energy=(ef_up, ef_dw)`, and one number
      gives an error, because `scf.fermi_energy` is only the mean of the two.
    - **`method`**: `"frequency"`, the default, or `"curvature"`. `"frequency"` gives
      the whole spectrum, and its value at $\omega = 0$ is the conductivity at the
      finite broadening $\eta$, which is what a measured spectrum goes to at zero
      frequency. `"curvature"` gives only $\omega = 0$, as the Berry-curvature
      integral with $\eta \to 0$, which is the intrinsic anomalous Hall
      conductivity. For an insulator the two are the same, and for a metal they are
      not.
    - **`degeneracy_tol`**: the gap in Ry below which an occupied and an empty band
      count as degenerate, so their pair is dropped. The tables of limits below say
      how the code chooses it when you do not give it.

    `sigma.sigma_s_per_cm` is the complex tensor in S/cm with the shape
    (frequency, 3, 3), and `sigma.sigma` the same in atomic units.
    `sigma.dielectric` is $\epsilon_{ij}(\omega)$, `sigma.plasma_ev` is the
    $3\times3$ tensor $\hbar\omega_p$ in eV, and `sigma.hall_conductivity` is the
    antisymmetric part at $\omega = 0$ in S/cm, which is the intrinsic anomalous
    Hall conductivity only with `method="curvature"`.

## The Kerr angle

Let us now ask what $\sigma_{xy}$ does to light. Linearly polarized light reflected
at normal incidence from a magnet with its moment along $z$ comes back rotated by
a small angle $\theta_K$ and with a small ellipticity $\eta_K$, which is the polar
magneto-optical Kerr effect.

![Sketch: linear light as two circular waves, and the rotated ellipse that comes back from a magnet.](img/optics_sketch_kerr.png#only-light)
![Sketch: linear light as two circular waves, and the rotated ellipse that comes back from a magnet.](img/optics_sketch_kerr-dark.png#only-dark)

The sketch shows where the rotation comes from. Linear light is the sum of two
circular waves of equal size that turn in opposite senses. In a magnet along $z$
the two circular waves see two different conductivities,
$\sigma_{xx} \pm i\sigma_{xy}$, so the magnet reflects them with two different
complex amplitudes, $r_+$ and $r_-$. A difference of their phases turns the
polarization, by $\theta_K$. A difference of their sizes makes the light
elliptical, with $\tan\eta_K = b/a$, the ratio of the two axes of the ellipse.
In the sketch both angles are many times larger than in a real magnet, and the
sketch does not say which sense of rotation is positive, because this depends on
the convention. Both angles come from the conductivity tensor alone:

$$
\theta_K + i\,\eta_K = \frac{-\sigma_{xy}}
   {\sigma_{xx}\sqrt{1 + 4\pi i\,\sigma_{xx}/\omega}} .
$$

??? example "Code of this figure (docs/figures/optics_sketch_kerr/)"

    ```python title="plot.py"
    --8<-- "optics_sketch_kerr/plot.py"
    ```

So nothing new is computed for the Kerr angle, and `sigma.kerr` gives it in
degrees at each frequency. The Kerr rotation is what a magneto-optical microscope
measures to image the domains of a magnetic film. Note that the expression divides
by $\sigma_{xx}$, so it becomes large wherever $\sigma_{xx}$ is small. Here we
read it in the visible, with the `sigma` of nickel from above:

```python
kerr = sigma.kerr                            # theta_K + i eta_K, degrees
visible = (ev > 1.5) & (ev < 3.5)
j = np.argmax(np.where(visible, abs(kerr.real), 0.0))
print(f"largest rotation in 1.5 to 3.5 eV: {kerr.real[j]:+.3f} deg at {ev[j]:.2f} eV")
print(f"ellipticity there: {kerr.imag[j]:+.3f} deg")
```

```
largest rotation in 1.5 to 3.5 eV: +1.031 deg at 1.85 eV
ellipticity there: -0.902 deg
```

Is this number converged? A metal has a Fermi surface, and both the Drude term
and the static Hall conductivity are integrals over it, so they need many more
k-points than an insulator does. In the figure we repeat the same calculation on
the whole $4\times4\times4$, $6\times6\times6$ and $8\times8\times8$ grids, with the
Fermi level of the SCF and the same 36 bands and $\eta = 0.01$ Ry. Each denser
grid is the whole Monkhorst-Pack grid, which is what `KPoints.automatic()` gives
when we pass it no symmetry operations:

```python
from defuqumat.system.kpoints import KPoints

cell = nickel.system.cell
mesh = KPoints.automatic((8, 8, 8), (0, 0, 0), cell, precision=cell.precision)
print(f"{len(mesh.weights)} k-points")
```

```
512 k-points
```

and we give it as `kpoints=mesh`, with `fermi_energy=scf.fermi_energy` where
`scf = nickel.get_scf()`. The figure
takes 12 minutes on one core, most of it on the $8\times8\times8$ grid of 512
k-points.

![The optical conductivity and the Kerr rotation of fcc nickel on three k-meshes.](img/optics_kerr.png#only-light)
![The optical conductivity and the Kerr rotation of fcc nickel on three k-meshes.](img/optics_kerr-dark.png#only-dark)

The SCF gives a moment of $0.617\,\mu_B$ along $z$. On the left we see
$\mathrm{Re}\,\sigma_{xx}$, and the Drude peak at $\omega = 0$ grows with the mesh,
because the plasma frequency $\hbar\omega_p$ goes from 0.85 eV to 4.42 eV and
then 5.74 eV, which means that the Fermi surface is not converged even on 512
k-points. In the middle panel we see $\mathrm{Re}\,\sigma_{xy}$, and its static
value at $\eta = 0.01$ Ry is $-1103$, $+1713$ and $+5310$ S/cm on
the three meshes, so it changes sign and then grows. The static Hall
conductivity of nickel is a sum dominated by a few k-points where two bands are
almost degenerate at the Fermi level, and a converged value needs meshes much
denser than these, so you should not read any of the three numbers as the Hall
conductivity of nickel. Above about 1 eV the three curves of $\sigma_{xy}$ come
closer, because there the interband transitions spread over the whole zone. On
the right we see the Kerr rotation, and in the visible, the grey band, it stays
within about 1 degree of zero, but its shape still moves with the mesh. The largest
rotation in the visible is $+1.03$ degrees at 1.85 eV on $4\times4\times4$,
$+0.81$ at 3.28 eV on $6\times6\times6$ and $+0.50$ at 2.42 eV on
$8\times8\times8$, and the curve changes by up to 0.59 degrees between the last
two meshes. The measured rotation of bulk nickel in the visible is about 0.1
degree, so all three meshes give a rotation several times too large, and the
spectrum is not converged. A converged one needs a denser grid than we can show
here.

??? example "Code of this figure (docs/figures/optics_kerr/)"

    ```python title="compute.py"
    --8<-- "optics_kerr/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "optics_kerr/plot.py"
    ```

## The optical conductivity without bands

We now compute the same absorptive conductivity with no band at all. This is useful for
a large supercell, for example a defect or a disordered crystal, where the sum over
pairs of bands needs hundreds or thousands of empty bands. The Kubo-Greenwood formula
does not need a band index:

$$\mathrm{Re}\,\sigma_{ab}(\omega) = \frac{\pi}{\Omega\,\omega} \sum_{\mathbf k} w_{\mathbf k}
\int dE\, [f(E) - f(E + \omega)]\,
\mathrm{Tr}\left[v_b\, \delta(E - H)\, v_a\, \delta(E + \omega - H)\right],$$

meaning that an occupied state at $E$ goes to an empty state at $E + \omega$, with the
weight of the velocity matrix element between them. The velocity
$v_a = \partial H/\partial k_a$ includes the nonlocal part of the pseudopotential, as in
the band sum. We expand each $\delta(E - H)$ in Chebyshev polynomials of $H$, as for the
density of states without bands in the page on [the density of states](dos.md),
so the trace becomes a matrix of moments $\mathrm{Tr}[v_b T_n(H)\, v_a T_m(H)]$. We take this
trace with a few random vectors at each k-point. We compute it with
`calc.get_kpm_conductivity()`:

```python
si = Calculator.from_keywords(lattice="fcc", a=5.43, ecut=163.3, kmesh=(4, 4, 4),
                              atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
                              pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo")
sigma = si.get_kpm_conductivity(broadening=0.02, n_random=4, window=0.6,
                                directions=("x",))

ev = sigma.frequencies_ev
i = np.argmax(sigma.sigma[:, 0, 0].real)
print(f"{sigma.n_moments} moments, Fermi level {sigma.fermi_energy:.4f} Ry")
print(f"peak of Re sigma_xx at {ev[i]:.2f} eV: "
      f"{sigma.sigma_s_per_cm[i, 0, 0].real:.0f} S/cm")
print(f"width of a transition {sigma.transition_broadening * 13.6057:.3f} eV")
```

```
660 moments, Fermi level 0.4760 Ry
peak of Re sigma_xx at 3.73 eV: 32416 S/cm
width of a transition 0.388 eV
```

The peak is at 3.73 eV. The measured peak of silicon is at 4.2 eV with about
$2.9\times10^4$ S/cm, and the local density approximation puts it too low in energy. A
$4\times4\times4$ mesh is also coarse for a spectrum. The code chooses the number of
moments so that each delta function has a half width of 0.02 Ry at the top of the valence
band. A transition is two delta functions, so its width is $\sqrt2$ times larger. The run
reports this width at the Fermi level, 0.388 eV, which is also what
`sigma.broadening_for("jackson")` gives. On one core of a busy machine the run took about 50 s,
including the compilation. The atomic orbitals remove most of the noise of the 4
random vectors (`control_variate`, below).

The Fermi level is 0.4760 Ry, in the middle of the gap. The top of the valence band is
0.4515 Ry. For a metal, `get_kpm_conductivity` takes the Fermi level of the SCF, and with
a constrained moment it takes one level per spin channel. An insulator with fixed
occupations has no Fermi level in the SCF. Then the code counts the moments at the top
of the valence band, and it puts the level in the middle of the gap from the approximate
eigenstates of the atomic orbitals (see `control_variate` below). These are the band
energies to about 1e-4 Ry near the gap. If you call `run_kpm_conductivity` directly, you
give `fermi_energy`, or `reference_energy` for an insulator. Without the atomic orbitals
the code cannot find the gap, so you give `fermi_energy`, and the code gives an error if
you do not.

??? note "The keywords of `get_kpm_conductivity`, and what it returns"

    - **`directions`**: the axes of the tensor, `"x"`, `"y"`, `"z"` or 3-vectors. Each one
      costs one more expansion, and the cost of the products grows as the square of their
      number. The default is all three.
    - **`broadening`**: the half width in Ry of one delta function at the Fermi level. It
      sets the number of moments.
    - **`kernel`**: `"jackson"`, the default, gives Gaussian transitions. `"lorentz"` gives
      Lorentzian ones, the shape of the band sum.
    - **`n_random`, `seed`**: the random vectors per k-point.
    - **`control_variate`**: the code also uses the atomic orbitals, filtered to low
      energy, as for the density of states. It removes the noise of the transitions between
      states that these orbitals describe, and the result stays unbiased. It lowers the
      error about twenty times for less than twice the cost, so it is on by default
      (`"auto"`) whenever the pseudopotential files carry atomic orbitals and the trace is
      random. `False` switches it off. `filter_degree` (16 if you do not give it) sets how
      sharp the filter is.
    - **`trace="exact"`**: one expansion per plane wave instead of random vectors, for small
      cells.
    - **`window`, `delta_e`**: the largest photon energy and the step, in Ry.
    - **`fermi_energy`, `temperature`**: the occupation, a step at zero temperature. With a
      constrained moment you give one level per spin channel.
    - **`reference_energy`**: the energy where `broadening` holds when you do not give
      `fermi_energy`, for an insulator. `get_kpm_conductivity` passes the top of the valence
      band.

    `sigma.sigma` is the absorptive part of the tensor, with the shape (frequency, direction,
    direction), in atomic units, and `sigma.sigma_s_per_cm` the same in S/cm. Its diagonal is
    $\mathrm{Re}\,\sigma_{aa}$. The first frequency is zero, and there it is the DC
    conductivity of the Kubo-Greenwood formula, which is zero for an insulator.
    `sigma.epsilon_imaginary` is $\mathrm{Im}\,\epsilon_{ab} = 4\pi\sigma_{ab}/\omega$. The
    moments are kept, so `sigma.reconstructed(kernel=..., fermi_energy=..., temperature=...)`
    gives the spectrum again with another kernel or occupation and no new expansion, and
    `sigma.broadening_for(kernel)` gives the width of a transition with that kernel.

Is this the band sum of the previous section? Not exactly, and the difference is in the
broadening. The band sum occupies the states by band and then broadens each
transition. The Kubo-Greenwood integral broadens the states first and then occupies them
by energy, so the part of a broadened state across the Fermi level is not counted. So the
long Lorentzian tails of the band sum below the absorption edge are not there. With the
exact trace and the Lorentz kernel on silicon at $2\times2\times2$, the KPM spectrum has
0.78 of the weight of the band sum between 0.1 and 0.8 Ry at a transition width of 0.08 Ry,
and 0.86 at 0.04 Ry, and the peaks are 0.515 against 0.601 and 0.793 against 0.841. Both
are the same quantity as the broadening goes to zero. With the same energy integral done
over every eigenstate of the Hamiltonian, the KPM result is the same to round-off.

How many random vectors do you need? Without the atomic orbitals
(`control_variate=False`), many more than for the density of states. On a silicon
supercell of 64 atoms with one k-point, one random vector then gives an error of 28 per
cent over the spectrum, and 4 give 19 per cent. With the atomic orbitals, the default,
one random vector gives 1.1 per cent in 47 s, while the bands and the band sum take 86 s.
The atomic orbitals, filtered to low energy, describe the occupied states and the empty
states of the window well, so the transitions between them are computed in that small
space, and the random vector only has to carry the rest. On a cell of 16 atoms the error
falls from 38 per cent to 1.2 per cent, but there the bands take only 2 s. Notebook
[62](https://github.com/joselado/defuqumat/blob/master/notebooks/62_kpm_optical_conductivity.ipynb)
computes the absorption of a silicon supercell with a vacancy.

## What these spectra leave out

Three things are outside the spectra of this page. The first one is the gap. The
LDA gap is too small, so every peak is too low in energy, and `scissor` moves the
empty bands by hand. The second one is the electron-hole attraction beyond a
simple kernel. The kernels here do not depend on the frequency, and the
bootstrap and the long-range kernel describe the attraction with one number
$\alpha$. This can give a bound peak in a wide-gap insulator, but it is not the
solution of the two-particle problem, so the binding energy and the series of
lines of the sketch are not reliable. The optical conductivity and the
Kubo-Greenwood formula have no kernel at all, so they are independent-particle
spectra, without local fields. The third one is the motion of the atoms. Below
its direct gap silicon still absorbs weakly, down to its indirect gap of about
1.1 eV, because a phonon gives the missing momentum. A calculation with the atoms
at rest has no such absorption, and the widths of its peaks are the $\eta$ that
you choose and not a lifetime.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Empty bands.** The absorption spectrum and the optical conductivity are
      sums over states, so `nbnd` is a convergence parameter. You read
      `spectrum.static_residual` and `sigma.band_cut_gap` before you trust a
      number.
    - **No PAW for the absorption spectrum.** PAW gives an error there, because
      its one-centre terms are not in the matrix. Norm-conserving datasets work,
      and ultrasoft ones work for an insulator without spin.
    - **Light only, $\mathbf q = 0$.** The spectrum is at $\mathbf q = 0$ only,
      since a finite $\mathbf q$ needs the states at $\mathbf k + \mathbf q$.
    - **Unshifted meshes.** On a symmetry-reduced k-set the spectra are the same
      as on the whole grid, but a shifted mesh that is reduced by symmetry gives
      an error. A magnetic run of
      the absorption spectrum needs the whole unshifted grid, with `nosym`.
    - **A metal needs a dense mesh.** The Drude term and the anomalous Hall
      conductivity converge slowly with the k-mesh, as we saw for nickel, so you
      quote them with their convergence.
    - **No ultrasoft or PAW without bands.** `get_kpm_conductivity` works for
      norm-conserving datasets only.

??? note "All the limits of the optical spectra, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **The absorption spectrum: occupations**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Fixed occupations, or smearing | Works | With smearing the sum runs over every band that is partly filled at some k-point, and the code adds the intraband (Drude) term, $\omega_p^2/(\omega + i\eta)^2$ on the head. |
    | Smearing with the `bootstrap` kernels or with `static_residual=True` | Error | The static dielectric constant of a metal is infinite. |
    | A scissors shift with smearing | Error | |
    | Tetrahedron occupations | Error | |
    | Smearing with `nspin = 2`, with a spinor or on a symmetry-reduced k-set | Error | We have not checked these cases. Then you pass the whole unshifted grid with `nosym`. |

    **The absorption spectrum: datasets and spin**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | An ultrasoft dataset, for an insulator without spin | Works | Then every matrix element has the augmentation charge, and the optical matrix elements use the velocity of the generalised eigenproblem. |
    | The `alda` kernel, a scissors shift or a symmetry-reduced k-set with an ultrasoft dataset | Works | We checked each of them. |
    | An ultrasoft dataset with smearing, with `nspin = 2` or with a spinor | Error | We have not checked these cases. |
    | PAW | Error | Its one-centre terms are not in the matrix. |
    | A noncollinear magnetization, a spin spiral or a Hubbard $U$ | Error | |
    | A spinor run without a magnetization, with or without spin-orbit coupling | Works | |
    | `nspin = 2` | Works | The spectrum is the response of the charge. The `bootstrap` and `lrc` kernels act on the charge only. |
    | `nspin = 2` with the `alda` kernel, if the ground state has a moment | Error | Then the kernel couples the charge to the magnetization. |
    | A finite $\mathbf q$ | Not in the code | The spectrum is at $\mathbf q = 0$ only, since a finite $\mathbf q$ needs the states at $\mathbf k + \mathbf q$. |

    **The kernels**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The `alda` kernel with a gradient-corrected functional, such as PBE | Works | It is the adiabatic kernel of that functional. It keeps the gradient terms. |
    | The `alda` kernel with a meta-GGA functional | Error | Its potential depends on the kinetic energy density of the states. |
    | The `alda` kernel with a GGA on a noncollinear density | Error | |
    | The `lrc` kernel without `alpha` | Error | |
    | A bootstrap kernel that does not converge | Error, and no spectrum | A spectrum from a kernel still in motion belongs to no functional. |

    **The k-points of the absorption spectrum and of the optical conductivity**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A symmetry-reduced k-set | Works for both | Both are averaged over the group the k-set was cut with, so they come out the same as on the whole grid. For the spectrum this rotates the two $\mathbf G$ indices of $\chi^0_{\mathbf G\mathbf G'}$ at once, and for the conductivity it makes the antisymmetric part zero when there is time reversal. |
    | The conductivity of a magnet with spin-orbit coupling on a reduced k-set | Works | Some operations of the group reverse the moment and come with time reversal. Such an operation turns the tensor into its transpose before the rotation, so the Hall part is kept, and the conductivity is the same as on the whole grid. |
    | The absorption spectrum of a magnetic run on a reduced k-set | Error | |
    | A shifted mesh, reduced by symmetry | Error for both | The group does not map a shifted mesh onto itself. |
    | The spectrum on a reduced k-set with `nspin = 2` or a spinor | Error | That case has not been checked. Then you pass the whole unshifted grid as `kpoints`. |
    | A shifted whole grid | Works for the spectrum itself | The band-truncation check `static_residual` gives an error on it, so you pass `static_residual=False`. |
    | The absorption spectrum with `K_POINTS gamma` | Works | The bands are solved again on the whole sphere. |
    | The conductivity by KPM (`get_kpm_conductivity`) on a list of k-points | A whole grid only | It runs on the whole grid of the k-set. So a list of k-points must be a whole grid, as for the KPM traces in the DOS page. Any other list gives an error. |

    **The optical conductivity**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A spin spiral | Error | Its two spinor components live on different spheres. The conductivity by KPM, `get_kpm_conductivity()`, works for a norm-conserving spiral with `nosym`. |
    | Tetrahedra | Works | The Drude term uses the tetrahedron weights at the Fermi level, so it needs no smearing width. We suggest `tetrahedra_lin` or `tetrahedra_opt`. The memory grows fast with the mesh. |
    | The Bloechl variant, `occupations = 'tetrahedra'`, on the whole grid with `nosym` | Works, but not cubic | It gives a tensor that is not cubic on a cubic crystal. This comes from the way it cuts the mesh into tetrahedra. It also converges the slowest. |
    | Ultrasoft and PAW datasets | Works | |
    | `nspin = 2` | Works | The conductivities of the two spin channels are added. |
    | `sigma.hall_conductivity` when your frequencies do not start at $\omega = 0$ | Error | It is the static limit. |
    | The anomalous Hall conductivity of a metal | Needs a very dense k-mesh | As we saw above, so you quote it with its convergence in the k-mesh. |
    | A sum that stops inside a degenerate set of bands | Warning | `sigma.band_cut_gap` is the gap between the last band in the sum and the first band left out. If it is close to zero, the result is wrong, so the code warns and you change `nbnd`. |
    | Occupied and empty pairs of bands closer in energy than `degeneracy_tol` (in Ry) | Dropped | `sigma.degenerate_pairs` counts them, and it is normally zero. If you do not give `degeneracy_tol`, the code takes it from how well the bands were converged, which is 1e-5 Ry at the default `conv_thr`. A value you give below what the eigensolver resolves is used, and the code warns. With smearing the dropped pairs cancel and change nothing, and the code warns where they do not cancel, which is with fixed occupations and with `method="curvature"`. |
    | `degeneracy_tol` on other calls | Works the same way | On `get_berry_curvature`, `get_shift_current`, `get_shg`, `get_vertical_transport`, `get_ultracell`, `get_ultracell_transport` and `get_scf`. |

    **The optical conductivity without bands (`get_kpm_conductivity`)**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A norm-conserving dataset, with or without spin, and a spinor | Works | |
    | An ultrasoft or PAW dataset | Error | Then the states solve $H\psi = \epsilon S\psi$ and the moments of $H$ alone give another spectrum. |
    | `K_POINTS gamma`, a Hubbard $U$ or the Berry-phase electric field | Error | The Hubbard term has a velocity of its own, which we have not checked. |
    | A norm-conserving spin spiral | Works with `nosym` | The velocity is taken on the sphere of each spinor component, $\mathbf k + \mathbf q/2$ and $\mathbf k - \mathbf q/2$, both moved by the same $d\mathbf k$. With symmetry it gives an error, because a spiral is not moved to the whole grid. An ultrasoft or PAW spiral gives an error, as above. |
    | A symmetry-reduced k-set | Replaced by its whole grid | A tensor is not completed by the weights of the wedge, so the cost is that of the whole grid. |
    | A constrained moment and smearing | Works | The code takes one Fermi level per spin channel from the SCF. |
    | A constrained moment and fixed occupations | You give the levels | One level in the gap of each channel. |
    | No atomic orbitals in the pseudopotential files, or `trace="exact"`, for an insulator | You give `fermi_energy` | The code cannot find the middle of the gap. |
    | The reactive part, or a separate Drude term | Not computed | The result is the absorptive part only, the real part of the diagonal and the antisymmetric imaginary part of the off-diagonal entries. For a metal its value at zero frequency is the DC conductivity with the broadening of the kernel. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The Drude term of the absorption spectrum, on aluminium | The plasma frequency of the optical conductivity | 4e-13. |
    | The spectrum of silicon with a Gaussian smearing, as `degauss` goes down | The spectrum with fixed occupations | The difference is 0.84 at `degauss = 0.02`, 3e-2 at 0.01 and 2e-8 at 0.005. |
    | The f-sum rule of the spectrum of aluminium, with the Drude term, `degauss = 0.2` on an 8x8x8 mesh | The diamagnetic weight | 0.979 at 16 bands and 0.994 at 40 bands. Without the Drude term it is 0.37. |
    | The static value in RPA of silicon with an ultrasoft dataset, at 60 bands | The Sternheimer solve | It is 0.05 away, out of 56.6, and the difference goes down with `nbnd` as for a norm-conserving dataset. |
    | The static value of selenium with spin-orbit coupling, at 144 bands and `ecut_response = 12` | The Sternheimer solve | 0.27 per cent. |
    | The Hall part of the conductivity on a reduced k-set, on fcc nickel, tetragonal cobalt and AlAs in a magnetic field | The whole grid | $10^{-6}$ of its size. |
    | The absorption spectrum with `K_POINTS gamma` | An explicit $k = 0$ | 1.4e-9. |
    | The static limit of the `alda` kernel with PBE, on our silicon test | The dielectric constant of the Sternheimer solve | 2e-3, if `ecut_response` is 20 Ry. At 8 Ry the difference is 3e-2. |
    | The plasma frequency of aluminium with `tetrahedra_lin`, on meshes from 40x40x40 to 72x72x72 | The smeared value, taken to zero width | `tetrahedra_lin` gives 12.43 to 12.49 eV, changing with the mesh. The smeared value is between 12.39 and 12.47 eV, so the two agree to about 0.03 to 0.05 eV. |
    | The three tetrahedron variants on aluminium | Each other | They come closer to each other as the mesh gets denser. The Bloechl variant is 0.03 eV below `tetrahedra_lin` on 72x72x72. With 6 GB, `tetrahedra_opt` stopped at 64x64x64 and `tetrahedra_lin` at 80x80x80. |
    | The moments of `get_kpm_conductivity` for a spinor run of silicon | The run without spin | 1e-7. |

## Things to try

- **Take the kernel away.** In the first snippet, change `kernel="bootstrap"` to
  `kernel="rpa"` and then to `kernel="alda"`, and print `spectrum.alpha` each
  time. Which kernels have $\alpha = 0$, and where does the largest peak of
  $\mathrm{Im}\,\epsilon_M$ move when the kernel is attractive?
- **Take the free carriers away.** In the nickel snippet, add `intraband=False`
  to `get_optical_conductivity` and print $\sigma_{xx}$ at the first point after
  $\omega = 0$. Which part of the sketch of the metal has gone, and does the Kerr
  angle in the visible change?

The notebooks for this page are
[27, excitons and TDDFT](https://github.com/joselado/defuqumat/blob/master/notebooks/27_excitons_and_tddft.ipynb),
[30, magneto-optics](https://github.com/joselado/defuqumat/blob/master/notebooks/30_magneto_optics.ipynb),
and
[62, the absorption of a defect with no bands](https://github.com/joselado/defuqumat/blob/master/notebooks/62_kpm_optical_conductivity.ipynb).
