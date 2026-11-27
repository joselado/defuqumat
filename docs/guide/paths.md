# Paths through the guide

In which order should we read the pages if we have one physical question in
mind? In this page we give four paths through the guide. Each path is an ordered
list of pages, and each step has the one question that its page answers. You can
start a path at any step, because each `get_` method runs the SCF first when
there is no ground state yet.

## From a structure to its bands

This is the path to start with. At the end of it you have a converged ground
state of your own crystal, its bands and its density of states, and you know
which of these numbers you can compare with an experiment.

1. [Your own crystal](own-crystal.md). Which four choices give a number of a
   plane-wave code a meaning, and how do we converge the cutoff and the k-mesh?
2. [Total energy and the density](ground-state.md). What does the SCF minimize,
   and what do we do when it does not converge?
3. [Band structure](bands.md). Which energies can an electron have at each
   crystal momentum, and how fast and how heavy is it there?
4. [Density of states](dos.md). How many states does the crystal have at each
   energy, and on which atom and orbital are they?
5. [What DFT describes, and what it does not](what-dft-describes.md). Which of
   these numbers are right, and which one is the gap problem?

If the atoms of your structure are not at their equilibrium positions, you add
[Forces and relaxation](forces.md) and [Stress and the cell](stress.md) after the
second step.

## A magnet from first principles

Here the question is which magnetic order a crystal has, and what its low-energy
excitations are. The path goes from the size of the moment to its direction, then
to orders that turn in space, and then to the spin waves.

1. [Collinear and noncollinear magnetism](magnetism.md). Does the crystal have a
   moment, how large is it, and on which atom is it?
2. [Spin-orbit coupling](spin-orbit.md). What ties the spin to the lattice, and
   how large is the orbital moment?
3. [Magnetic anisotropy](anisotropy.md). Along which direction of the crystal
   does the moment point, and what does it cost to turn it?
4. [Spin spirals](spirals.md). Do the moments prefer to turn from one cell to the
   next, and with which wavevector?
5. [Magnons](magnons.md). What is the energy of a spin wave, and where does it
   meet the continuum of single spin flips?
6. [From DFT to a spin model](spin-model.md). Which exchange, anisotropy and
   Dzyaloshinskii-Moriya constants do these calculations give, and when is a
   spin model not enough?

If your magnet is an oxide with a localized $d$ or $f$ shell, you read
[DFT+U](dft-plus-u.md) after the first step, because without $U$ the calculation
often gives a metal.

## Is my insulator topological?

Here the question is not about the energies of the bands but about how the
occupied states change over the Brillouin zone. The answer is an integer.

1. [Spin-orbit coupling](spin-orbit.md). Does the coupling open a gap, and how
   large is it?
2. [Topology](topology.md). What is the $\mathbb Z_2$ invariant or the Chern
   number of the occupied bands, and which symmetry forces it to be zero?
3. [Wannier functions](wannier.md). Can we write the bands as a tight-binding
   model with localized orbitals?
4. [Landau levels in a magnetic field](magnetic-field.md). What do the bands
   become in a magnetic field, and what is the Chern number of each level?

The fourth step needs the third one for a laboratory field. There the Landau
levels come from a tight-binding model of Wannier functions, where each hopping
gets the Peierls phase of the field.

## Light and a crystal

Here we follow the frequency of the light upwards, from a static field to the
phonons, to the optical gap, and then to strong fields.

1. [Dielectric constant, Born charges and phonons](phonons.md). How does the
   crystal screen a static field, and how do its atoms vibrate?
2. [Raman and infrared](raman.md). Which vibrations does light see, and with
   which intensity?
3. [Optical spectra](optics.md). At which photon energies does the crystal
   absorb, and how does a magnet rotate the polarization of the light?
4. [Nonlinear optics](nonlinear.md). What does the crystal do at second and
   third order in the field, and what does inversion symmetry forbid?
5. [Strain and polarization couplings](piezo.md). How does a strain or a
   magnetic field create a polarization?

Before this path you can read
[Electric fields and polarization](electric-field.md), which says what the
polarization of a periodic crystal is.

## The other pages

The three pages on microscopy and scattering stand on their own after the first
path. [STM images and tunnelling](stm.md) says what a tip sees,
[Diffraction and nesting](scattering.md) what X-rays and neutrons see, and
[Long-range modulations](ultracell.md) how to compute an order that is many cells
long. The pages of the Reference group are for when you need them:
[Accuracy](accuracy.md) before you trust a number, and
[Performance and many cores](performance.md) before a large run.
