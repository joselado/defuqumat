# Raman and infrared spectra

Which vibrations of a crystal does light see? In this page we first see why a
mode scatters light only if it changes the polarizability, and why it absorbs
infrared light only if it carries a dipole, with the molecule CO$_2$ as the
simplest case. Then we compute the vibrational spectra of AlAs and of silicon at
$\Gamma$, the lines that a Raman spectrometer and an infrared spectrometer
record. We start with the Raman tensor of each atom, then we project it on the
phonon modes to get the activity of each line, and finally we add the long-range
electric field of a polar crystal, which splits its optical mode into a
transverse and a longitudinal one.

| | In short |
|---|---|
| **What we compute** | The Raman tensor $\partial\varepsilon_{ij}/\partial\tau_{a,k}$ of each atom, the Raman and infrared activity of each mode at $\Gamma$, the frequencies $\omega_{\rm TO}$ and $\omega_{\rm LO}$, and the static dielectric constant $\varepsilon^0$ |
| **What measures it** | A Raman spectrometer gives the lines of the modes that change the polarizability. Infrared absorption and reflectivity give the modes that carry a dipole, with $\omega_{\rm TO}$ and $\omega_{\rm LO}$. A capacitance gives $\varepsilon^0$. |
| **Where it appears** | Silicon and diamond (one Raman line), graphene and MoS$_2$ (lines that count the layers), NaCl (infrared only), GaAs and AlAs (both, with an LO-TO splitting) |
| **The calls** | `calc.get_raman_tensors()`, `calc.get_vibrational_spectrum()`, and its keyword `loto_direction` |

## Why a vibration scatters light

Let us take the simplest case, a molecule in the electric field of a laser,
$\mathcal E\cos\omega_L t$. The laser frequency is far above the frequencies of
the vibrations and below the electronic excitations. So the electrons follow the
field at every instant, and the molecule gets a dipole
$p = \alpha\,\mathcal E\cos\omega_L t$, where $\alpha$ is its polarizability.
This dipole radiates at $\omega_L$, which is the elastic scattering of light.

Now the molecule vibrates. Its coordinate is $Q = Q_0\cos\omega t$, and the
polarizability depends on $Q$:

$$
\alpha(Q) = \alpha_0 + \frac{\partial\alpha}{\partial Q}\,Q + \dots ,
\qquad
p = \alpha_0\,\mathcal E\cos\omega_L t
  + \tfrac12\,\frac{\partial\alpha}{\partial Q}\,Q_0\,\mathcal E\,
    \big[\cos(\omega_L - \omega)t + \cos(\omega_L + \omega)t\big] ,
$$

meaning that the dipole also radiates at $\omega_L - \omega$ and at
$\omega_L + \omega$. These two weak lines beside the laser line are the Raman
effect, and their distance from the laser line is the frequency of the
vibration. Their strength is set by $\partial\alpha/\partial Q$. So a mode
scatters light only if it changes the polarizability at first order.

![Sketch: the Raman process as two photons and a virtual level, the spectrum with its Stokes and anti-Stokes lines, and the polarizability of an active and of a silent mode.](img/raman_sketch_process.png#only-light)
![Sketch: the Raman process as two photons and a virtual level, the spectrum with its Stokes and anti-Stokes lines, and the polarizability of an active and of a silent mode.](img/raman_sketch_process-dark.png#only-dark)

The left panel shows the same process with photons. A photon of the laser takes
the system to a virtual level, which is below the electronic excitations, and a
second photon leaves. If one phonon is left behind, the photon that leaves has
$\omega_L - \omega$, and this is the Stokes line. If one phonon is taken away, it
has $\omega_L + \omega$, the anti-Stokes line. The middle panel is the spectrum.
The anti-Stokes line needs a phonon that is already there, so it is weaker by
the factor $e^{-\hbar\omega/k_BT}$. The right panel shows the rule. A mode whose
$\alpha(Q)$ has a slope at $Q = 0$ makes $\alpha$ oscillate at $\omega$, and it
gives a line. A mode whose $\alpha(Q)$ is even in $Q$ has no slope. It makes
$\alpha$ oscillate at $2\omega$ only, and it has no line at $\omega$.

??? example "Code of this figure (docs/figures/raman_sketch_process/)"

    ```python title="plot.py"
    --8<-- "raman_sketch_process/plot.py"
    ```

## Three vibrations of one molecule

Infrared light works in another way. Its frequency is the one of the vibration,
and its field pushes directly on the charges of the atoms. So a mode absorbs
infrared light only if it carries a dipole. The molecule CO$_2$ shows both
rules. It is a line, O=C=O, with the carbon atom in the middle, and the middle
is an inversion centre.

![Sketch: the symmetric stretch, the asymmetric stretch and the bend of CO2, with the dipole and the polarizability of each one.](img/raman_sketch_co2.png#only-light)
![Sketch: the symmetric stretch, the asymmetric stretch and the bend of CO2, with the dipole and the polarizability of each one.](img/raman_sketch_co2-dark.png#only-dark)

In the symmetric stretch the two oxygen atoms move apart and come back, and the
carbon atom stays. The molecule looks the same from both ends at every instant,
so it has no dipole, and infrared light does not see this mode. The molecule is
more polarizable when it is longer and less when it is shorter, so $\alpha(Q)$
has a slope and the mode is Raman active. In the asymmetric stretch the carbon
atom moves against the two oxygen atoms. Now there is a dipole along the line,
and the mode absorbs infrared light, at about 2350 cm$^{-1}$. The
displacements $Q$ and $-Q$ are mirror images of each other, so $\alpha(Q)$ is
even and the mode is Raman silent. The bend is like the asymmetric stretch,
with a dipole across the line, and it absorbs at about 670 cm$^{-1}$.

??? example "Code of this figure (docs/figures/raman_sketch_co2/)"

    ```python title="plot.py"
    --8<-- "raman_sketch_co2/plot.py"
    ```

This is a general rule. In a molecule or a crystal with an inversion centre, a
mode is even or odd under the inversion. An even mode can be Raman active and
has no dipole. An odd mode can have a dipole and is Raman silent. Without an
inversion centre one mode can be seen in both ways.

## Where these lines appear

- **Silicon.** The optical mode at $\Gamma$ is even under the inversion that
  swaps the two atoms. It gives one Raman line at 520 cm$^{-1}$ and no infrared
  absorption. Raman spectrometers are calibrated on this line.
- **Diamond and graphene.** Diamond has the same structure, and its line is at
  about 1332 cm$^{-1}$. Graphene has a line at about 1580 cm$^{-1}$, the
  stretching of its bonds. A second line near 2700 cm$^{-1}$ involves two
  phonons, and its shape changes with the number of layers, which is how one
  layer is told from two.
- **Rocksalt crystals.** In NaCl every atom sits on an inversion centre, so the
  optical mode is odd. It absorbs infrared light strongly, with
  $\omega_{\rm TO}$ at about 164 cm$^{-1}$ and $\omega_{\rm LO}$ at about
  264 cm$^{-1}$, and it has no Raman line at first order.
- **Polar semiconductors.** GaAs and AlAs have no inversion centre, so the same
  optical mode is seen in both ways. In GaAs Raman scattering finds the
  transverse mode at about 269 cm$^{-1}$ and the longitudinal one at about
  292 cm$^{-1}$.
- **Layered MoS$_2$.** Its two strongest Raman lines are about 25 cm$^{-1}$
  apart in the bulk. Their distance changes with the number of layers, so it is
  used to count them.

## The Raman tensor

What changes in a crystal when an atom moves? The electrons follow the atom, so
the dielectric tensor changes. The dielectric tensor is the polarizability of
the crystal, so this is the slope of the first section. The Raman tensor of an
atom is this change:

$$
\frac{\partial \varepsilon_{ij}}{\partial \tau_{a,k}} ,
$$

where $\tau_{a,k}$ is the position of atom $a$ along the cartesian direction
$k$. It is a third derivative of the energy, two times with respect to an
electric field and one time with respect to a position, and it is the quantity
from which a Raman intensity is built. We take it as a derivative of the energy
itself, so no displaced cells are needed. Here we take
zincblende AlAs, and we compute it with `calc.get_raman_tensors()`:

```python
import numpy as np
from defuqumat import Calculator
from defuqumat.units import RY_TO_EV

bohr = 0.529177210903          # angstrom
a = 10.575 * bohr              # the lattice constant of AlAs

alas = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Al", (0, 0, 0)), ("As", (0.25 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Al": "Al.pz-vbc.UPF", "As": "As.pz-bhs.UPF"},
    masses={"Al": 26.98, "As": 74.92}, pseudo_dir="tests/data/pseudo",
    ecut=10.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
raman = alas.get_raman_tensors()
print(raman.raman.shape)                  # (atom, direction of the move, i, j)
print(f"Al moved along x, eps_yz: {raman.raman[0, 0, 1, 2]:+.6f} 1/bohr")
print(f"As moved along x, eps_yz: {raman.raman[1, 0, 1, 2]:+.6f} 1/bohr")
print(f"Al moved along x, eps_xx: {raman.raman[0, 0, 0, 0]:+.1e} 1/bohr")
print(f"sum over the atoms: {raman.sum_rule_relative:.1e} of the largest entry")
```

```
(2, 3, 3, 3)
Al moved along x, eps_yz: -3.137194 1/bohr
As moved along x, eps_yz: +3.138085 1/bohr
Al moved along x, eps_xx: -1.2e-16 1/bohr
sum over the atoms: 2.8e-04 of the largest entry
```

The keywords are in angstrom and eV, so we convert the 10.575 bohr and the
cutoff of 10 Ry. With `coordinates="angstrom"` the positions are Cartesian, and
As is at $(1/4, 1/4, 1/4)\,a$. The sign of a Raman tensor depends on this
choice, because the mirror image of the cell has As at $(-1/4, 1/4, 1/4)\,a$.
`masses` gives the mass of each species in amu. If you do not give it, the code
uses the standard atomic weights.

`raman.raman` has one $3\times3$ tensor for each atom and each direction of the
move, in inverse bohr, and `raman.epsilon` is the dielectric tensor it was taken
at. AlAs has the point group $\bar 4 3m$, where a tensor of rank three has only
one independent component, the one with three different indices. So moving Al
along $x$ changes only $\varepsilon_{yz}$, by $-3.137$ per bohr, and every other
entry is zero to $10^{-16}$. The code averages the tensors over the operations
of the crystal, so these zeros are exact by construction. The sum over the atoms
is not imposed by this average. Moving the whole crystal cannot change $\varepsilon$, so the
tensors of the two atoms should add up to zero. Here they cancel to
$2.8\times10^{-4}$ of their size, which is the error of this unconverged cell. The
code reports this sum and does not force it to zero.

## Modes and their activities

An experiment does not see the tensor of one atom, it sees a mode, which is a
frequency, an intensity and, for Raman, a depolarization ratio. We now project
the Raman tensors and the Born effective charges $Z^*$ on the eigendisplacement
$z^\nu$ of each phonon mode $\nu$:

$$
R^{\nu}_{ij} = \sum_{a,k} \frac{\partial \chi_{ij}}{\partial \tau_{a,k}}\, z^{\nu}_{a,k},
\qquad
p^{\nu}_i = \sum_{a,k} Z^{*}_{a,ik}\, z^{\nu}_{a,k} .
$$

$R^\nu$ is the Raman tensor of the mode, with $\chi = (\varepsilon - 1)/4\pi$,
and $p^\nu$ is its dipole. These are $\partial\alpha/\partial Q$ and the dipole
of the two rules above. For a powder only two invariants of $R^\nu$ survive
the average over orientations, the trace $\alpha = \mathrm{tr}\,R^\nu/3$ and the
anisotropy $\beta^2$, and the Raman activity and the depolarization ratio are

$$
I^\nu_{\rm Raman} = 45\alpha^2 + 7\beta^2,
\qquad
\rho^\nu = \frac{3\beta^2}{45\alpha^2 + 4\beta^2},
$$

while the infrared activity is $|p^\nu|^2$. So a mode is Raman active if it
changes the polarizability, and it is infrared active if it carries a dipole.
These are two separate questions. We compute the whole spectrum with
`calc.get_vibrational_spectrum()`, which computes the Raman tensors, the Born
charges and the phonons at $\Gamma$ in one call:

```python
spectrum = alas.get_vibrational_spectrum()
print(spectrum.table())
```

```
# mode   [cm-1]    [THz]      IR          Raman   depol.fact
    1      1.86    0.0557    0.3600         0.0000    0.7500
    2      1.86    0.0557    0.3600         0.0000    0.7500
    3      1.86    0.0557    0.3600         0.0000    0.7500
    4    353.25   10.5902    5.9216       452.3232    0.7500
    5    353.25   10.5902    5.9216       452.3232    0.7500
    6    353.25   10.5902    5.9216       452.3232    0.7500
```

The infrared activity is in (D/Å)$^2$/amu and the Raman activity in
Å$^4$/amu. The same numbers are in `spectrum.frequencies`,
`spectrum.infrared`, `spectrum.raman_activity` and `spectrum.depolarisation`.
The optical triplet of AlAs at 353.25 cm$^{-1}$ is active in both channels, as
we expect in a crystal without an inversion centre, and
its depolarization ratio is 3/4, because its Raman tensor has no trace. The
acoustic triplet should be at zero frequency with no activity. It comes out at
1.86 cm$^{-1}$ with an infrared activity of 0.36, because the acoustic sum rule
and the charge neutrality of $Z^*$ are not imposed, so these numbers measure how
far this cell is from converged, in the cutoff and in the k-mesh. The acoustic
triplet has no Raman activity, so its depolarization ratio of 0.7500 is a ratio
of two numbers that should be zero, and it has no meaning. Let us now take silicon:

```python
a = 10.20 * bohr               # the lattice constant of silicon
silicon = Calculator.from_keywords(
    lattice="fcc", a=a, coordinates="angstrom",
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25 * a, 0.25 * a, 0.25 * a))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, masses={"Si": 28.086},
    pseudo_dir="tests/data/pseudo",
    ecut=18.0 * RY_TO_EV, kmesh=(4, 4, 4),
    qe={"electrons": {"conv_thr": 1e-12, "mixing_beta": 0.7}})
si = silicon.get_vibrational_spectrum()
print(si.table())
```

```
# mode   [cm-1]    [THz]      IR          Raman   depol.fact
    1      4.31    0.1292    2.3509         0.0000    0.6859
    2      4.31    0.1292    2.3509         0.0000    0.7440
    3      4.31    0.1292    2.3509         0.0000    0.6341
    4    519.20   15.5654    0.0000      9750.4879    0.7500
    5    519.20   15.5654    0.0000      9750.4879    0.7500
    6    519.20   15.5654    0.0000      9750.4879    0.7500
```

For a mode with no Raman activity, as the acoustic modes, the ratio is 0/0 and
the printed value has no meaning, as for AlAs above. The Raman tensor of the acoustic modes of
silicon is round-off after the average over the group, and the code sets the
ratio to zero only when its denominator is exactly zero, so the last column of
the first three rows is the ratio of two numbers at the level of round-off.

The optical triplet of silicon is at 519.20 cm$^{-1}$, against 520 cm$^{-1}$
measured, which is the line every Raman spectrometer is calibrated on. This
cell is far from converged, as we see below, so this agreement is not a measure
of the accuracy. The line is Raman active and infrared silent. The reason is symmetry: one operation of the
crystal maps one silicon atom onto the other, so the two atoms have the same
$Z^*$, and the optical mode moves them against each other, so its dipole is zero.
This is why silicon has no one-phonon infrared absorption. It is the symmetric
stretch of CO$_2$ in a crystal. The acoustic triplet again
carries the residue of the sum rules, here 4.31 cm$^{-1}$, which is the error of
the finite basis, as on the page about phonons, and an infrared
activity of 2.35, because on this cell each silicon atom carries $Z^* = -1.20$
instead of zero. The $4\times4\times4$ mesh contains $\Gamma$, where the gap is
smallest, so the dielectric constant of silicon is 23.6 here against 11.7
measured.

A degenerate multiplet has no preferred basis, so the code can return any
rotation of its modes, and the activity of one mode inside the multiplet can
depend on that rotation. The sum over the multiplet does not, because both
invariants are quadratic in $R^\nu$. So when you compare two runs or two codes,
you compare the sums, which `spectrum.by_manifold()` gives:

```python
for freq, raman_sum, ir_sum in si.by_manifold():
    print(f"{freq:7.2f} cm^-1   Raman {raman_sum:10.4f}   IR {ir_sum:.1e}")
```

```
   4.31 cm^-1   Raman     0.0000   IR 7.1e+00
 519.20 cm^-1   Raman 29251.4636   IR 1.1e-30
```

Each row is one multiplet, with its mean frequency and the activities summed over
its modes. The infrared activity of the optical triplet of silicon is
$1\times10^{-30}$, which is zero to round-off.

## LO-TO splitting and the static dielectric constant

We now add the long-range electric field. In AlAs the two atoms carry opposite
charges, so the optical mode that moves them against each other gives every cell
a dipole. For a wave of long wavelength these dipoles are a wave of
polarization $\mathbf P$, and what it does depends on its direction with respect
to the wavevector $\mathbf q$.

![Sketch: the polarization of a transverse and of a longitudinal optical mode, with the planes of charge and the field of the longitudinal one, and the reflectivity between the two frequencies.](img/raman_sketch_loto.png#only-light)
![Sketch: the polarization of a transverse and of a longitudinal optical mode, with the planes of charge and the field of the longitudinal one, and the reflectivity between the two frequencies.](img/raman_sketch_loto-dark.png#only-dark)

In the upper row of the left panel the dipoles are normal to $\mathbf q$. This is
the transverse mode. No arrow ends on another one, so no charge collects
anywhere, and there is no field. In the lower row the dipoles are along
$\mathbf q$. This is the longitudinal mode. Where the arrows meet head to head
there is a plane of positive charge, and where they part there is a plane of
negative charge. Between the planes there is an electric field
$\mathbf E = -4\pi\mathbf P$, which points against the polarization. It pulls
every ion back to its place, on top of the springs, so the longitudinal mode has
a higher frequency. The right panel is the reflectivity of a crystal with one
such mode, with the three numbers that we compute below for AlAs and a damping
that we chose. Between the two frequencies the dielectric function is negative,
light cannot enter the crystal, and almost all of it is reflected.

??? example "Code of this figure (docs/figures/raman_sketch_loto/)"

    ```python title="plot.py"
    --8<-- "raman_sketch_loto/plot.py"
    ```

This field costs energy, and how
much depends on the direction $\hat{\mathbf q}$ from which we approach $\Gamma$,
so the force-constant matrix $C$ gets a non-analytic term of rank one:

$$
C_{a\alpha,b\beta} \;\to\; C_{a\alpha,b\beta}
  + \frac{4\pi e^2}{\Omega}\,
    \frac{(\hat{\mathbf q}\cdot Z^{*}_a)_\alpha\,(\hat{\mathbf q}\cdot Z^{*}_b)_\beta}
         {\hat{\mathbf q}\cdot\varepsilon^\infty\cdot\hat{\mathbf q}} .
$$

The term pushes up the mode that is longitudinal along $\hat{\mathbf q}$ and
leaves the two transverse ones alone, so a polar crystal has two optical
frequencies at $\Gamma$, $\omega_{\rm TO}$ and $\omega_{\rm LO}$. In silicon
the two atoms have the same $Z^*$, and the charges must add up to zero, so $Z^*$
is zero and the term is zero (with `neutralize=True` on this cell). Without it,
the charge of $-1.20$ on each atom pushes one acoustic mode of silicon up to
73.6 cm$^{-1}$, while the optical line stays at 519.20 cm$^{-1}$. The two
frequencies are what infrared reflectivity and Raman scattering measure, and the
band between them is where a polar crystal reflects almost all the light. We get it with
`loto_direction`, the direction $\hat{\mathbf q}$ in cartesian coordinates:

```python
lo = alas.get_vibrational_spectrum(loto_direction=(1, 0, 0), neutralize=True)
print(np.round(lo.frequencies, 1))        # cm^-1, LO along x
print(np.round(lo.transverse_frequencies, 1))
to_freq, lo_freq = lo.transverse_frequencies.max(), lo.frequencies.max()
print(f"splitting {lo_freq - to_freq:.1f} cm^-1")
```

```
[  1.9   1.9   1.9 353.3 353.3 391.4]
[  1.9   1.9   1.9 353.3 353.3 353.3]
splitting 38.1 cm^-1
```

With a direction, `lo.frequencies` are the modes with the field and
`lo.transverse_frequencies` are the modes without it. The triplet splits into
two TO modes at 353.3 cm$^{-1}$ and one LO mode at 391.4 cm$^{-1}$, so the
splitting is 38.1 cm$^{-1}$, against 361, 402 and 41 cm$^{-1}$ measured.

`neutralize=True` is important here. A crystal that is moved as a whole creates
no field, so the Born charges must add up to zero, $\sum_a Z^*_a = 0$. On this
cell, with a $\Gamma$-centred $4\times4\times4$ mesh and 10 Ry, the charges add up
to $-1.26$ instead of zero, so the cell has a net charge. Why the sum is this
far from zero is not measured yet, and
[`OPEN.md`](https://github.com/joselado/defuqumat/blob/master/OPEN.md), Part XXXV,
item 3, keeps the question. The non-analytic
term sees this charge and pushes up a longitudinal acoustic mode. We see it if we
leave the charges as they are:

```python
raw = alas.get_vibrational_spectrum(loto_direction=(1, 0, 0))
print(np.round(raw.frequencies, 1))       # without neutralize
```

```
[  1.9   1.9  33.9 353.3 353.3 383.6]
```

One acoustic mode is now at 33.9 cm$^{-1}$ and the LO mode is 7.8 cm$^{-1}$
lower, at 383.6 cm$^{-1}$, which are both wrong. `neutralize=True` shares the
missing charge equally over the atoms before anything else is computed. So for a
polar crystal you should always pass `neutralize=True` together with
`loto_direction`.

The same charges also screen a static field. Each polar mode is an oscillator
that the field drives, so the static dielectric constant is the electronic one
plus one term for each mode:

$$
\varepsilon^0_{ij} = \varepsilon^\infty_{ij}
  + \frac{4\pi e^2}{\Omega}\sum_\nu \frac{p^\nu_i\,p^\nu_j}{\omega_\nu^2} ,
$$

with the mode dipole $p^\nu$ from above. $\varepsilon^\infty$ is what an optical
measurement sees, far above the phonon frequencies, and $\varepsilon^0$ is what a
capacitance measures. Together with the two frequencies they obey the
Lyddane-Sachs-Teller relation,
$\varepsilon^0/\varepsilon^\infty = (\omega_{\rm LO}/\omega_{\rm TO})^2$:

```python
eps_inf = lo.epsilon[0, 0]
eps_0 = lo.static_permittivity[0, 0]
print(f"eps_inf {eps_inf:.3f}   eps_0 {eps_0:.3f}   ionic part {lo.ionic_permittivity[0, 0]:.3f}")
print(f"eps_0 / eps_inf   {eps_0 / eps_inf:.5f}")
print(f"(w_LO / w_TO)^2   {(lo_freq / to_freq) ** 2:.5f}")
```

```
eps_inf 13.004   eps_0 15.961   ionic part 2.957
eps_0 / eps_inf   1.22742
(w_LO / w_TO)^2   1.22742
```

`lo.static_permittivity` is $\varepsilon^0$ and `lo.ionic_permittivity` is the
part of it that comes from the polar modes, both as $3\times3$ tensors. The
relation holds to every printed digit. For a crystal with one polar mode this
relation is exact, so here it checks that the LO frequency and $\varepsilon^0$
are built from the same charges and the same constants. It does not tell us that
either number is converged. The two dielectric constants are not converged. This
cell has a cutoff of 10 Ry and a $4\times4\times4$ mesh that contains $\Gamma$, and it
gives 13.00 and 15.96, against 8.16 and 10.06 measured. Their ratio is much
better, 1.227 against 1.233 from the two measured constants, because the error
that pushes one constant up pushes the other up too.

![The Raman and infrared spectra of silicon and AlAs at Gamma, with the TO and LO frequencies of AlAs.](img/raman_spectrum.png#only-light)
![The Raman and infrared spectra of silicon and AlAs at Gamma, with the TO and LO frequencies of AlAs.](img/raman_spectrum-dark.png#only-dark)

The figure shows the two spectra as a spectrometer would record them. Each mode
is a Lorentzian with a half-width of 8 cm$^{-1}$, which stands for the resolution
of the instrument and is not computed, and we leave out the acoustic modes below
20 cm$^{-1}$. In the Raman panel each curve is scaled to its own peak, since the
activity of silicon, 9750.5 per mode, is about 22 times that of AlAs, 452.3. We see one
line in each crystal, silicon at 519 cm$^{-1}$ and AlAs at 353 cm$^{-1}$. In the
infrared panel both crystals are on one scale. AlAs absorbs at its TO frequency,
353 cm$^{-1}$. The dashed line is its LO frequency, 391 cm$^{-1}$, which the
absorption does not show. It is the upper edge of the band between
$\omega_{\rm TO}$ and $\omega_{\rm LO}$ where the crystal reflects the light,
and a reflectivity measurement sees it. Silicon is a flat line at zero, which we lift by 0.02 so that it can be seen. The AlAs spectra of this
figure are computed with `neutralize=True`, and this changes the infrared
activity of the optical mode from 5.92 to 7.58 per mode, so the sum rule of the
charges matters for the intensities as well as for the LO frequency. The figure
takes 89 s on one core.

??? example "Code of this figure (docs/figures/raman_spectrum/)"

    ```python title="compute.py"
    --8<-- "raman_spectrum/compute.py"
    ```

    ```python title="plot.py"
    --8<-- "raman_spectrum/plot.py"
    ```

## What a static Raman tensor leaves out

The Raman tensor of this page is the change of the static dielectric tensor, so
it is the limit of a laser frequency far below the gap. Three things are
outside it. The first one is resonance. When the laser is close to an
electronic transition the intensities change a lot, and they depend on the
laser. In graphene, which has no gap, the scattering is always of this kind.
The second one is everything beyond one harmonic phonon. A line with two
phonons, such as the line of graphene near 2700 cm$^{-1}$, is not in the
calculation, and the lines have no width. The width in the figure is put in by
hand. The third one is temperature. An activity is a property of the mode
alone. A measured intensity also has the number of phonons that are present,
which is what makes the anti-Stokes line weak, and a factor that grows with
the frequency of the scattered light. Also the dielectric constant of LDA is too
large, so the Raman tensor has the same kind of error.

!!! note "Limits"
    These are the limits that you meet first. The two tables after this note
    have the complete list and the numbers of our checks.

    - **Fixed occupations only.** The Raman tensors and the spectra need a
      ground state with `occupations='fixed'`. A smearing gives an error, also
      for a crystal with a gap.
    - **No `nspin = 2`, no DFT+U.** The Raman tensors give an error for two
      spin channels, for DFT+U, for spin spirals and for a potential-only
      meta-GGA. A noncollinear or spin-orbit run without a magnetization works.
    - **PAW needs the whole k-mesh.** With a PAW dataset you run an unshifted
      mesh with `nosym`.
    - **No `K_POINTS gamma` and no pools.** You use an explicit
      $\mathbf k = 0$ mesh, and you run in one process.
    - **Always `neutralize=True` with `loto_direction`** for a polar crystal.
    - **Only at $\Gamma$.** The LO-TO splitting is the limit
      $\mathbf q \to 0$, and the code does not give the phonon dispersion
      through $\Gamma$.

??? note "All the limits of the Raman tensors and the spectra, as tables"

    Each row is one combination, what the code does with it, and why or what to
    do.

    **Occupations and fields**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | A ground state with `occupations='fixed'` | Works | The Raman tensors and the spectra need it. |
    | Any other occupations, also a gapped crystal run with a smearing | Error | A metal has no $\varepsilon^\infty$. |
    | `occupations='from_input'` and the tetrahedra | Error | |
    | A ground state converged under a magnetic field or with a constrained moment | Error | You run the ground state again without them. |
    | A ground state with a sawtooth electric field (`tefield`, with or without `dipfield`) or with a Berry-phase field (`lelfield`) | Error | It gives an error for any linear response, so also for the Raman tensors and the spectra. |

    **Spin, functionals and DFT+U**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | Two spin channels (`nspin = 2`) | Error | |
    | DFT+U, spin spirals, a potential-only meta-GGA | Error | |
    | A noncollinear or spin-orbit run without a magnetization | Works | Without spin-orbit coupling such a run gives the `nspin = 1` tensors. In `memory_mode = 'memory'` it walks the k-points in chunks, as a scalar run does. `ph.x` gives an error for `lraman` with `noncolin`, so `ph.x` has no reference for them. |
    | A spinor with a magnetization | Error | |
    | A fully relativistic PAW dataset | Error | We have no check for it. |
    | The phonons under the spectra | Their own limits | The page about phonons gives them. |

    **The k-mesh and the way of running**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | `K_POINTS gamma` | Error | The field enters through a term that is not written for the gamma-only storage. You run the same cell with an explicit $\mathbf k = 0$ mesh, `K_POINTS automatic` with `1 1 1 0 0 0`, which is the same physics. With keywords this is `kmesh=(1, 1, 1)`. |
    | k-point pools (`DEFUQUMAT_POOLS`) | Error | You run them in one process. |
    | With `nosym`, a shifted k-mesh | Error | A shifted mesh does not have the symmetry of the crystal. Use an unshifted mesh, as here, or let the code use the symmetry. |
    | A PAW dataset on a symmetry-reduced k-mesh | Error | The one-centre terms of PAW are then built from the occupations of the k-points in the reduced mesh, which are not the ones of the whole zone, and the symmetrisation at the end does not repair this. So with PAW you run the whole mesh, an unshifted mesh with `nosym`. |
    | Norm-conserving and ultrasoft datasets on the reduced mesh | Works | |

    **Other quantities**

    | What you ask for | What happens | Why, or what to do |
    |---|---|---|
    | The second-order susceptibility $\chi^{(2)}$ and the electro-optic tensor | Error | They need one term that the code does not compute, and this term is 42 per cent of the answer. |
    | `loto_direction` with `infrared=False` | Error | The LO-TO splitting is built from the Born charges and $\varepsilon^\infty$. |
    | A `loto_direction` with no length | Error | The term needs a direction from which to approach $\Gamma$. |
    | The phonon dispersion through $\Gamma$ | Not in the code | The LO-TO splitting is a quantity at $\Gamma$, the limit $\mathbf q \to 0$. A phonon at one $\mathbf q$ away from $\Gamma$ is `calc.get_phonons_at_q()`, but the code has no interpolation over the zone. |

??? note "What we checked, and the numbers"

    | What we checked | Against | Agreement |
    |---|---|---|
    | The Raman tensors of a spinor run without spin-orbit coupling, on AlAs and on silicon, with norm-conserving, ultrasoft and PAW datasets | The `nspin = 1` tensors, with both runs started from the same ground state | About 1e-10. |
    | The Raman tensors with spin-orbit coupling, trigonal Se with a norm-conserving dataset | A finite difference of the dielectric tensor over displaced atoms | About 2e-5. |
    | The Raman tensors with spin-orbit coupling, AlAs with a fully relativistic ultrasoft dataset | The same finite difference | About 4e-6. |
    | The Raman tensor of PAW silicon on a symmetry-reduced k-mesh | The whole mesh | A relative error of 1.8e-5, which is why the reduced mesh gives an error with PAW. |

## Things to try

- **Turn the field.** Change `loto_direction=(1, 0, 0)` to
  `loto_direction=(1, 1, 1)` in the AlAs spectrum. Do the LO and TO
  frequencies change? What does the cubic symmetry say about
  $\varepsilon^\infty$ and $Z^*$, and so about the non-analytic term?
- **Ask silicon for an LO-TO splitting.** Call
  `silicon.get_vibrational_spectrum(loto_direction=(1, 0, 0), neutralize=True)`.
  Does the optical triplet of silicon split? Then leave `neutralize=True` out,
  and see which mode moves.

The notebook for this page is
[26, Raman and infrared spectra](https://github.com/joselado/defuqumat/blob/master/notebooks/26_raman_and_infrared_spectra.ipynb).
