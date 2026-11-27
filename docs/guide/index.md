# defuqumat

What can we say about a crystal if we know only which atoms it has and where they
are? In this page we give a map of the answer. Density-functional theory gives
the ground state from this alone, and from the ground state we get the bands, the
magnetic order, the vibrations, the response to light, and what a microscope sees
on the surface. We say which experiment measures each quantity and which page
computes it, and we install the code and run a first calculation.

defuqumat is a plane-wave density-functional theory code in Python. You give it a
crystal as a few keywords, or as a normal Quantum ESPRESSO `pw.x` input file. In
this guide we take one phenomenon at a time. For each one we say what happens
physically and which experiment sees it, we give the equation, and we give the few
lines of Python that compute it on a real crystal.

## What we can compute

The guide has six groups of pages, one for each kind of physics. Here we say in a
few lines what each group describes and in which systems.

**Electrons in a crystal.** We start with the ground state, which is the total
energy and the electron density. From it we get the band structure that ARPES
sees, the density of states, the effective masses, and a tight-binding model of
the bands in a basis of Wannier functions. This works for semiconductors,
insulators and metals. An oxide with a localized $d$ or $f$ shell needs a Hubbard
$U$ on top. The pages are [Total energy and the density](ground-state.md),
[Band structure](bands.md), [Density of states](dos.md),
[Wannier functions](wannier.md) and [DFT+U](dft-plus-u.md).

![The band structure of silicon in LDA, computed with defuqumat.](img/bands_silicon.png#only-light)
![The band structure of silicon in LDA, computed with defuqumat.](img/bands_silicon-dark.png#only-dark)

**The lattice.** The total energy depends on where the atoms are, so its
derivatives are the forces and the stress. With them we relax a structure, and we
compute the equation of state and the elastic constants. The second derivatives
give the phonons at any wavevector, the Born charges and the dielectric constant,
and from these the Raman and infrared lines. In a metal we also get the linewidth
that the electrons give to a phonon. The pages are
[Forces and relaxation](forces.md), [Stress and the cell](stress.md),
[Dielectric constant, Born charges and phonons](phonons.md) and
[Raman and infrared](raman.md).

![The phonon branches of silicon along Gamma-X-K-Gamma-L.](img/phonons_silicon_q.png#only-light)
![The phonon branches of silicon along Gamma-X-K-Gamma-L.](img/phonons_silicon_q-dark.png#only-dark)

**Magnetism.** We compute band magnets such as nickel, with the moment on each
atom and the exchange splitting of the bands. The moments can also point in
different directions, as in a noncollinear texture, or turn from cell to cell, as
in a spin spiral. Spin-orbit coupling gives the orbital moment and the magnetic
anisotropy, which says where the moment wants to point. The excitations of the
magnet, the magnons, come from the spin susceptibility. The pages are
[Collinear and noncollinear magnetism](magnetism.md),
[Spin-orbit coupling](spin-orbit.md), [Magnetic anisotropy](anisotropy.md),
[Spin spirals](spirals.md), [Magnons](magnons.md) and
[From DFT to a spin model](spin-model.md).

![The bands and the DOS of fcc nickel, for the majority and the minority channel.](img/magnetism_nickel_dos.png#only-light)
![The bands and the DOS of fcc nickel, for the majority and the minority channel.](img/magnetism_nickel_dos-dark.png#only-dark)

**Topology and strong fields.** Here the question is about the geometry of the
occupied bands and not about their energies. We compute the Berry curvature and
the quantum metric, the Chern number, and the $\mathbb Z_2$ invariant that says if
an insulator with spin-orbit coupling is a quantum spin Hall insulator or a
topological insulator. In a uniform magnetic field the bands become Landau levels,
and in a strong field the Hofstadter butterfly. The pages are
[Topology](topology.md) and
[Landau levels in a magnetic field](magnetic-field.md).

![The Hofstadter butterfly of the honeycomb model: Landau levels at small flux, a fractal set of bands at large flux.](img/landau_butterfly.png#only-light)
![The Hofstadter butterfly of the honeycomb model: Landau levels at small flux, a fractal set of bands at large flux.](img/landau_butterfly-dark.png#only-dark)

**Polarization and light.** We put a slab or a crystal in an electric field, and
we compute the polarization of a crystal as a Berry phase. For light we compute
the absorption spectrum with the attraction between the electron and the hole,
the optical conductivity of a metal, and the Kerr rotation of a magnet. At higher
order in the light field we get the shift current, the second harmonic, the high
harmonics of a strong laser pulse and the third harmonic. The couplings between
strain, polarization and a magnetic field are here too. The pages are
[Electric fields and polarization](electric-field.md),
[Optical spectra](optics.md), [Nonlinear optics](nonlinear.md) and
[Strain and polarization couplings](piezo.md).

![The absorption spectrum of silicon with the RPA, ALDA and bootstrap kernels, and what each kernel changes.](img/optics_absorption.png#only-light)
![The absorption spectrum of silicon with the RPA, ALDA and bootstrap kernels, and what each kernel changes.](img/optics_absorption-dark.png#only-dark)

**Microscopy and scattering.** We compute what a scanning-tunnelling microscope
sees: the image at one bias, the spectrum $\mathrm dI/\mathrm dV$ at one place,
the current through a two-dimensional layer, and the interference pattern around
an impurity. For scattering we compute the structure factors that X-rays and
neutrons see, and the nesting of the Fermi surface of a metal. We also compute
modulations that are much longer than the unit cell, for example a spin density
wave. The pages are [STM images and tunnelling](stm.md),
[Diffraction and nesting](scattering.md) and
[Long-range modulations](ultracell.md).

![The STM image of graphite at constant height, and the decay of the tunnelling density into the vacuum.](img/stm_graphite.png#only-light)
![The STM image of graphite at constant height, and the decay of the tunnelling density into the vacuum.](img/stm_graphite-dark.png#only-dark)

Not every number of such a calculation can be compared with an experiment. The
page [What DFT describes, and what it does not](what-dft-describes.md) says which
ones can, class of material by class of material. If you want an order in which to
read the pages, [Paths through the guide](paths.md) gives four of them.

## From an experiment to a calculation

Which calculation do we need for a given experiment? In this table we start from
what is measured. The second column is what we compute for it, with its call, and
the third column is the page.

| What is measured | What we compute | Page |
|----------------|--------------------------------|------------|
| ARPES | the occupied bands $\varepsilon_{n\mathbf k}$, `calc.get_bands()` | [Band structure](bands.md) |
| Cyclotron resonance | the effective masses, `calc.get_effective_mass(kpoint)`, and the Landau levels, `calc.get_landau_levels(B)` | [Band structure](bands.md), [Landau levels](magnetic-field.md) |
| Photoemission and tunnelling spectroscopy | the density of states, `calc.get_dos()` | [Density of states](dos.md) |
| X-ray diffraction | the equilibrium structure, `calc.get_relax()`, and the structure factors of the valence density, `calc.get_structure_factors()` | [Forces and relaxation](forces.md), [Diffraction and nesting](scattering.md) |
| Ultrasound and Brillouin scattering | the elastic constants, `calc.get_elastic_constants()` | [Stress and the cell](stress.md) |
| Inelastic neutron and X-ray scattering | the phonons at a wavevector, `calc.get_phonons_at_q(q)`, and their linewidth in a metal, `calc.get_electron_phonon(q)` | [Phonons](phonons.md) |
| Raman and infrared spectroscopy | the lines at $\Gamma$ and their activities, `calc.get_vibrational_spectrum()` | [Raman and infrared](raman.md) |
| A magnetometer | the moment of the cell, `calc.get_scf().magnetization` | [Magnetism](magnetism.md) |
| Neutron diffraction | the moment on each atom, `calc.get_scf().site_moments`, and the magnetic structure factors, `calc.get_structure_factors()` | [Magnetism](magnetism.md), [Diffraction and nesting](scattering.md) |
| Neutron diffraction on a spiral magnet | the wavevector where the energy $E(\mathbf q)$ of a spiral is lowest, `calc.get_spiral_scan(wavevectors)` | [Spin spirals](spirals.md) |
| XMCD | the orbital and the spin moment of each atom, `calc.get_angular_momenta()` | [Spin-orbit coupling](spin-orbit.md) |
| Torque magnetometry and ferromagnetic resonance | the anisotropy energy, `calc.get_anisotropy(spinor)`, and the torque, `calc.get_torque(spinor)` | [Magnetic anisotropy](anisotropy.md) |
| Inelastic neutron scattering on a magnet | the magnon dispersion, `calc.get_magnon_dispersion(qpoints, frequencies)` | [Magnons](magnons.md) |
| The quantized Hall conductance | the Chern number, `calc.get_chern()` | [Topology](topology.md) |
| The edge conductance of a quantum spin Hall insulator | the $\mathbb Z_2$ invariant, `calc.get_z2()` | [Topology](topology.md) |
| Tunnelling spectroscopy in a magnetic field, the quantum Hall effect | the Landau levels, `calc.get_landau_levels(B)`, and the Chern number of each level, `calc.get_magnetic_bands(flux=(p, q), chern=True)` | [Landau levels](magnetic-field.md) |
| Ellipsometry | the dielectric constant $\epsilon^\infty$, `calc.get_dielectric_tensor()`, and the absorption $\mathrm{Im}\,\epsilon_M(\omega)$, `calc.get_absorption(frequencies)` | [Phonons](phonons.md), [Optical spectra](optics.md) |
| A Kerr microscope | the Kerr rotation, `calc.get_optical_conductivity().kerr` | [Optical spectra](optics.md) |
| A frequency-doubling experiment | the second-harmonic susceptibility, `calc.get_shg()` | [Nonlinear optics](nonlinear.md) |
| The direct current of a single crystal under uniform light | the shift current, `calc.get_shift_current()` | [Nonlinear optics](nonlinear.md) |
| A ferroelectric hysteresis loop | the difference of polarization between two structures, `calc.get_polarization()` | [Electric fields and polarization](electric-field.md) |
| The charge on a strained crystal | the piezoelectric tensor, `calc.get_piezoelectric_tensor()` | [Strain and polarization couplings](piezo.md) |
| An STM image, a $\mathrm dI/\mathrm dV$ spectrum, quasiparticle interference | `calc.get_stm()`, `calc.get_sts()`, `calc.get_qpi()` | [STM images and tunnelling](stm.md) |

Two rows need a remark. The core electrons give most of the X-ray scattering of
an allowed reflection, and a pseudopotential has only the valence electrons, so
our structure factors are those of the valence density. Also the structure
factors give an error for a spin spiral, so for a spiral we compute the
wavevector and not the intensity of its satellites.

## Installing

```bash
git clone https://github.com/joselado/defuqumat
cd defuqumat
pip install -e ".[notebooks]"
```

You need Python 3.10 or newer, and `pip` installs JAX, NumPy, SciPy, Numba and
equinox. The `[notebooks]` part adds matplotlib and Jupyter, which you need for
the plots. We run every example in this guide from the root of the repository.

## A first calculation

We start with silicon in the diamond structure, with LDA:

```python
from defuqumat import Calculator

calc = Calculator.from_keywords(
    lattice="fcc", a=5.40,                        # angstrom
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=217.7,                                   # eV
    kmesh=(6, 6, 6), kshift=(1, 1, 1),
)
scf = calc.get_scf()

print(f"converged in {scf.iterations} iterations")
print(f"total energy {scf.total_energy:.8f} Ry")
```

```
converged in 5 iterations
total energy -15.83937240 Ry
```

We give the crystal with `Calculator.from_keywords`, with lengths in angstrom and
energies in eV. Here it is the fcc lattice with $a$ = 5.40 Å, two silicon atoms
in crystal coordinates, the cutoff of the plane waves and the k-mesh. `pseudos`
gives the pseudopotential file of each element, and `pseudo_dir` says where these
files are. The pseudopotential also fixes the functional, which here is LDA. The
object `calc` is the crystal together with its pseudopotentials, and every
quantity in this guide is a method of this object, with a name that starts with
`get_`. If there is no self-consistent ground state yet, the method computes it
first, so this is also a valid script:

```python
calc = Calculator.from_keywords(
    lattice="fcc", a=5.40,
    atoms=[("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25))],
    pseudos={"Si": "Si.pz-vbc.UPF"}, pseudo_dir="tests/data/pseudo",
    ecut=217.7, kmesh=(6, 6, 6), kshift=(1, 1, 1),
)
dos = calc.get_dos(grid=(12, 12, 12))   # runs the SCF, then the DOS
```

The code also reads a normal `pw.x` input file. The file
`docs/figures/bands_silicon/si.in` is silicon as such a file, with
$a$ = 10.20 bohr, and we read it with
`Calculator.from_file("docs/figures/bands_silicon/si.in", pseudo_dir="tests/data/pseudo")`.
If you have the text of an input file and not a file, you can use
`Calculator.from_text(text, pseudo_dir=...)`, which works in the same way. The
page [Your own crystal](own-crystal.md) shows both forms and all the keywords.

## How this guide is organized

- **Start here** is this page and three more. [Your own crystal](own-crystal.md)
  is how we compute a crystal of your own: the input, the pseudopotentials, and
  the two convergence tests you always need.
  [What DFT describes, and what it does not](what-dft-describes.md) says which
  numbers you can compare with an experiment, and
  [Paths through the guide](paths.md) gives four orders in which to read the
  pages.
- **Electrons in a crystal** is the total energy and the density, the band
  structure, the density of states, the Wannier functions and DFT+U.
- **The lattice** is the forces, the stress, the phonons and the vibrational
  spectra.
- **Magnetism** is collinear and noncollinear magnets, spin-orbit coupling, the
  anisotropy, spin spirals and magnons.
- **Topology and strong fields** is the topological invariants and the Landau
  levels.
- **Polarization and light** is electric fields, optical spectra, nonlinear
  optics and the couplings to strain.
- **Microscopy and scattering** is tunnelling, diffraction, nesting and the
  long-range modulations.
- **Reference** is the accuracy against other codes, the performance, and how to
  read and write the ground state of Elk and of Quantum ESPRESSO.

Every page about a quantity follows the same order. We first give the equation, then what it
means and which experiment measures it, then the code, then a figure, and at the
end the limits of the code. The code under each figure is the code that made the
figure. In the plots we use moderate meshes, so that each figure computes in a
few minutes.

## Accuracy, and where to find more

When Quantum ESPRESSO or Elk compute the same number, we compared the two codes
on the same input. The page [Accuracy](accuracy.md) has these comparisons, and a
shorter table is in the
[README](https://github.com/joselado/defuqumat#readme). The
[notebooks](https://github.com/joselado/defuqumat/tree/master/notebooks) show
each feature on a real crystal, with more detail than this guide, and the file
[`notebooks/README.md`](https://github.com/joselado/defuqumat/blob/master/notebooks/README.md)
lists them by the property you want to compute.
