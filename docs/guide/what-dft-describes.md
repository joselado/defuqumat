# What DFT describes, and what it does not

Which numbers of a DFT calculation can we compare with an experiment, and which
ones can we not? In this page we answer this for each class of material. We first
say what a Kohn-Sham calculation is. Then we go through the classes, and for each
we say what comes out right, what comes out wrong and by how much, and what the
code offers. The numbers are those of the other pages of this guide, and each one
has a link to its page. At the end we list what is not in the code.

## The density is the physical object

What does a Kohn-Sham calculation give us? The theory says that the ground-state
energy of the interacting electrons is a functional of their density
$n(\mathbf r)$ alone. To find this density, we replace the interacting electrons
by non-interacting ones in an effective potential, which is chosen so that both
have the same density. These are the Kohn-Sham electrons, and the page
[Total energy and the density](ground-state.md) gives their equations. Everything
that we do not know is in one term, the exchange-correlation energy
$E_{\rm xc}[n]$. With the exact $E_{\rm xc}$ the density and the total energy
would be exact. What we have is LDA and the gradient corrections PBE, revPBE and
PBEsol, which build $E_{\rm xc}$ from the density and its gradient at each point.
These are what is called semilocal functionals.

So a calculation gives two kinds of numbers. The first kind is the total energy,
the density and their derivatives: the structure, the forces, the stress, the
phonons, the moment of a magnet and the polarization. The theory is built for
these, and with a semilocal functional they are often right to a few per cent.

The second kind is the Kohn-Sham bands $\varepsilon_{n\mathbf k}$. They are the
levels of the auxiliary electrons. Only for the highest occupied level does the
theory say that it is the energy needed to remove an electron. For the other
levels it does not say this. In practice the bands are close to what ARPES sees
in many materials, and this is why we plot them. But one number is wrong in a
known way, the band gap:

$$
E_g = \varepsilon_c - \varepsilon_v + \Delta_{\rm xc} .
$$

Here $E_g$ is the gap that photoemission and inverse photoemission measure,
$\varepsilon_c - \varepsilon_v$ is the Kohn-Sham gap between the conduction and
the valence band, and $\Delta_{\rm xc}$ is the jump of the exchange-correlation
potential when we add one electron to the insulator. In a semilocal functional
this jump is zero. So the gap we compute is the Kohn-Sham gap alone, and it is
too small also when the density is good.

## The classes of materials

We now go through the materials. This table is the short answer, and the sections
below give the numbers.

| Class of system | What comes out right | What comes out wrong, or is less sure | What the code offers |
|-------------------|--------------------|--------------------|--------------------|
| $sp$ semiconductors and insulators, such as Si, diamond and AlAs | the structure, the shape of the bands | the gap, and with it the optical peaks and the dielectric constant | the Tran-Blaha potential, a scissor shift in the spectra |
| Simple metals, such as Al | the structure, the Fermi surface | little, and the k-mesh decides the accuracy | the smearings of `pw.x`, the nesting function, the phonon linewidth |
| Band magnets, such as Fe, Co and Ni | the moment and its orbital part | the exchange splitting of the bands is a Kohn-Sham number, and the magnon energies depend on it | collinear and noncollinear magnetism, spirals, magnons |
| Oxides with a localized $d$ or $f$ shell, such as FeO and NiO | with $U$, the localized shell and its moment | without $U$, often a metal where the crystal is an insulator | DFT+U, where $U$ is a parameter |
| Heavy elements, such as Bi and Pt | the splittings from spin-orbit coupling | the gap, as in a semiconductor | fully relativistic pseudopotentials |
| Layered crystals, such as graphite | the bonds inside a layer | the binding between the layers | the D2 correction of Grimme |
| Topological insulators | the invariant, if the order of the bands is right | the order of the bands when the gap is small | the invariant by two routes, also with the Tran-Blaha potential |
| Optical spectra and excitons, such as in Si and LiF | the shape of the spectrum above the gap | the positions of the peaks, and no bound exciton with a local kernel | the bootstrap and the long-range kernel |

### Semiconductors and insulators

We take silicon as the reference. Its lattice constant in LDA is 10.23 bohr,
against 10.26 bohr measured ([Stress and the cell](stress.md)). The two masses of
its conduction valley are 0.952 and 0.190 $m_e$, against 0.92 and 0.19 $m_e$ from
cyclotron resonance ([Band structure](bands.md)). So the structure and the shape
of the bands are right to a few per cent.

The gap is not. It is 0.50 eV in LDA, against 1.17 eV measured
([Band structure](bands.md)). The same error moves the optical spectrum. The two
absorption peaks of silicon are at 2.8 and 3.76 eV, against 3.4 and 4.25 eV
measured ([Optical spectra](optics.md)). That spectrum is on a coarse
$4\times4\times4$ grid, so its peak positions are not converged numbers, but both
are below the measured ones, as the gap is. A crystal with a gap that is too
small is also too easy to polarize, so a converged LDA calculation gives a
dielectric constant of about 13 to 14, against 11.7 measured.

What the code offers here is the Tran-Blaha potential, `input_dft = 'tb09'`. For
silicon it gives a gap of 1.13 eV, in a run where LDA gives 0.49 eV
([Your own crystal](own-crystal.md)). This potential has a price. There is no
energy functional behind it, so the forces, the stress, the phonons and the
responses give an error with it. In practice you relax the structure with LDA or
PBE, and then you compute the bands with `tb09`. For a slab or a two-dimensional
material there is a local form, `input_dft = 'lmbj'`. In an optical spectrum you
can also move the empty bands up rigidly, with the keyword `scissor` of
`calc.get_absorption()`.

### Metals and band magnets

A simple metal such as aluminium has no gap and no localized shell, and a
semilocal functional describes it well. What decides the accuracy there is the
numerics. On the page about [phonons](phonons.md), one phonon frequency of
aluminium changes by 20 per cent between two k-meshes. So for a metal you
converge the k-mesh and the smearing before you ask about the functional.

In a band magnet, such as iron, cobalt or nickel, the moment comes out close to
the measured one. For nickel we get 0.728 $\mu_B$ on the page about
[magnetism](magnetism.md), on a compressed cell with a coarse 4x4x4 mesh and a broad
smearing, and 0.624 $\mu_B$ on the denser mesh of the page about
[magnons](magnons.md), against 0.61 $\mu_B$ measured. A converged local-functional run
gives about 0.6 $\mu_B$, so the larger number comes from the cell and the mesh, and
not from the functional. The orbital moment of nickel is
0.036 $\mu_B$ and the spin moment 0.625 $\mu_B$, so their ratio is 0.058, against
a measured ratio of about 0.09. A local functional gives orbital moments that are
too small ([Spin-orbit coupling](spin-orbit.md)).

The excitations are less sure. LSDA pushes the minority $d$ bands of nickel up by
0.5 to 0.9 eV. This exchange splitting is a difference of Kohn-Sham levels, like
the gap, so it is not one of the numbers that the theory is built for. The
magnons depend on it. Their kernel is $B_{xc}/m$, the exchange field of the same
ground state, and it does not depend on the frequency. So an error of the
functional in the exchange splitting goes directly into the magnon energy, and
nothing in the calculation corrects it. On the page about magnons, the magnon of
nickel is at 269 meV at 0.60 Å$^{-1}$. The measured spin-wave stiffness would
give 195 meV there, if the quadratic law still held at this wavevector. The mesh
of that run is coarse, so this distance is not yet a statement about the
functional.

### Oxides with a localized shell

In an oxide of a $3d$ metal the $d$ electrons stay on their atom, and the
repulsion between them opens a gap. A semilocal functional misses this. It
spreads the electrons of the shell evenly over its orbitals, and so it often
gives a metal where the crystal is an insulator. DFT+U adds an energy that pushes
each orbital of the shell to be full or empty ([DFT+U](dft-plus-u.md)).

Two things are important here. First, $U$ is a parameter. We do not compute it
from the crystal, and a value of $U$ has a meaning only together with the
projectors that it was chosen for. Second, $U$ alone does not always give the
insulator. On the page about DFT+U, FeO with $U$ = 4.3 eV is still a metal,
because the symmetry of the cell keeps two orbitals equal, and they share one
electron. The insulator needs a lower symmetry or a starting occupation that
breaks it. The same page shows how to give this starting occupation.

A calculation with $U$ is still a static mean field with one determinant. So it
describes a Mott insulator only when the insulator has magnetic or orbital order.
The paramagnetic insulator above the ordering temperature is outside of it.

### Heavy elements

Spin-orbit coupling is an atomic effect of the region near the nucleus, and the
fully relativistic pseudopotential carries it. So the splittings that it creates
are as good as the pseudopotential. In bismuthene the coupling turns a semimetal
into an insulator with a gap of 0.49 eV, at the small cutoff of the page about
[spin-orbit coupling](spin-orbit.md). This gap is still a Kohn-Sham gap, so what
we said about the gap of silicon holds for it too.

One quantity that comes from the coupling needs care for another reason. The
magnetic anisotropy of the cobalt cell on the page about
[magnetic anisotropy](anisotropy.md) is about 1 meV, on a total energy of about
1000 eV. Here the question is first the convergence with the k-mesh, and only
then the functional.

### Layered crystals

Two layers of graphene attract each other through the van der Waals interaction.
It comes from the correlation between charge fluctuations on the two layers, and
a functional that sees only the local density and its gradient does not have it.
On the page about [forces](forces.md), PBE does not bind bilayer graphene. Its
energy is repulsive below 8 bohr and flat to 0.3 meV per atom beyond. With the D2
correction of Grimme the layers bind at 3.22 Å, against 3.35 Å measured in
graphite.

D2 is a sum over pairs of atoms with fixed coefficients. It does not change the
density or the bands, only the energy, the forces and the stress. The other
dispersion corrections of `pw.x` (D3, Tkatchenko-Scheffler, MBD and XDM) give an
error.

### Topological insulators

A topological invariant is an integer, so it does not change with a small error
in the bands. If the order of the bands is right, the invariant is right. On the
page about [topology](topology.md), the Bi(111) bilayer has $\nu = 1$ from the
parities of the occupied states, and the flow of the Wannier centres agrees. That
run has a low cutoff, so what we trust there is the integer and not the size of
the gap.

The weak point is the order of the bands. In a crystal with an inversion centre,
the insulator is topological when two bands of opposite parity are inverted. If
the gap is small, the error of the functional on the gap can be larger than the
gap itself, and then the calculation can give the wrong order. The
$\mathbb Z_2$ invariant also works with the Tran-Blaha potential, so you can
check that the inversion is still there when the gap is corrected.

### Light and excitons

The absorption spectrum of independent Kohn-Sham electrons has its peaks at the
wrong energies, as we saw for silicon. The second error is the missing
attraction between the electron and the hole. The adiabatic local kernel is finite
at long wavelength, where the Coulomb interaction diverges. So it cannot bind an
exciton, however strong it is ([Optical spectra](optics.md)).

What the code offers is two kernels that are not local. These are the bootstrap
kernel, which has no parameter, and the long-range kernel $-\alpha/q^2$, where
$\alpha$ is an empirical number for each material. With the bootstrap kernel the exciton
peak of LiF is at 14.05 eV, and Elk gives 13.67 eV in its own example
([Accuracy](accuracy.md)). There is no Bethe-Salpeter equation in the code.

## The pseudopotential is also an approximation

A pseudopotential keeps only the valence electrons. This is good for the bonds
and the bands, but two results on this site show its limit. The structure factors
of [Diffraction and nesting](scattering.md) are those of the valence density, so
an allowed X-ray reflection is not the measured one. And the exciton of LiF above
is 0.37 eV away from Elk because our pseudopotential has no Li semicore states
([Accuracy](accuracy.md)).

## What is not in the code

If something is not implemented, the code stops with an error that says what is
missing. It does not replace it with something else. These are the methods that
you may look for and that are not here.

- **Exact exchange and the hybrid functionals.** They give an error. This is the
  usual way to get a better gap together with forces.
- **Meta-GGAs with an energy.** TPSS, SCAN and M06L give an error.
- **$GW$ and the Bethe-Salpeter equation.** They are not in the code. These are
  the reference methods for quasiparticle bands and for excitons.
- **The phonon dispersion by interpolation.** We compute the phonons at one
  wavevector at a time. There is no Fourier interpolation of the force constants
  between wavevectors.
- **The superconducting $T_c$.** We compute the electron-phonon linewidth and
  $\lambda$ of each mode at one wavevector. There is no $\alpha^2F(\omega)$, no
  $\lambda$ averaged over the zone and no $T_c$.
- **Dynamical correlations.** A Kohn-Sham state is one determinant in a static
  potential. A Kondo singlet, a heavy-fermion metal and a spin liquid are states
  where the electrons fluctuate between many configurations, and they are outside
  of it. There is no dynamical mean-field theory in the code.
- **Temperature.** The only temperature is in the occupations of the electrons,
  with the `fermi-dirac` smearing. The atoms and the moments have none. There is
  no molecular dynamics, and we do not compute the ordering temperature of a
  magnet.

For exact exchange and for the phonon dispersion you can use Quantum ESPRESSO,
which reads the same input. You can also write our converged density as a save
folder that `pw.x` starts from, as the page about
[a Quantum ESPRESSO ground state](qe-seed.md) shows.
