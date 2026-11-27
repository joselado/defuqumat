# Plan: a user guide that teaches the physics

Written 2026-11-27 on master at `dac51654`, at the request of the user: the pages of the
website "go through all the different modes", but "there's a lot of emphasis of this
keyword, this parameter of the code", and the guide should serve "more as a way to learn
the physics and what does it mean physically, which types of systems one can describe,
which types of phenomena one can describe", with "schematics", "which material, which
phenomenology", and "of course to use the code after".

**Status: stages 1 to 7 done 2026-11-27.** Stage 1 (Home, `what-dft-describes.md`, `paths.md`, the nav), the
spirals pilot the user accepted, and every other page in the shape of `.claude/rules/user-docs-style.md`
("The shape of a guide page"), plus the new page `spin-model.md`, with about 85 matplotlib sketches. Each page was
rechecked by a second model (`guide-physics-checker`) and its findings applied. Stage 8, the real-material runs,
is not started (the user's decision 10).
When the plan was written the guide was `docs/guide/*.md`, 29 pages. The
diagnosis rests on a full reading of the body of 14 pages (index, ground-state, bands,
magnetism, spin-orbit, anisotropy, spirals, magnons, magnetic-field, dft-plus-u, forces,
stress, topology, stm), four of them with their Limits note (spirals, anisotropy,
magnons, magnetic-field). Of the other 15 pages only the opening and the first paragraphs
of every section were read, so their entries below are less sure. The counts come from a
script over all 29 pages.

## 0. The question, and the answer in one paragraph

Why does a guide that already has an equation and an experiment on every page still read
as a list of keywords? Because of where the words are, not because the physics is missing.
The body of most pages is good: it gives the equation, says what it means and names an
experiment. But one third of all the prose is in the Limits notes, the keyword lists sit
in the middle of the physics, no figure is a schematic, the examples are mostly toy cells,
and the site is grouped by code feature. So the plan does not rewrite the physics that is
there. It adds what is missing in front of it (the question, a picture, the materials,
what the approximation gets wrong), it moves the reference material behind it without
deleting a word of it, and it gives the site a map by phenomenon. The first stage is
writing only: a new Home, a page on what DFT describes and what it does not, a page of
paths through the guide, and one pilot page (spin spirals) in the new shape with its
schematic, so that the user can judge the shape before the other 23 pages follow.

## 1. The guide as it is

### What the counts say

- The guide has 87 thousand words of prose outside code blocks. 27.7 thousand of them,
  32%, are inside the `!!! note "Limits"` admonitions. On four pages the Limits note is
  more than half of the page: anisotropy 62%, spirals 59%, ground-state 57%, stress 51%.
- There are 45 figures, and all 45 are plots of computed data. There is no schematic on
  the site.
- There are 16 keyword lists ("The keywords of `get_stm` are:") in the body of 7 pages.
  The STM page has five of them.
- Home says "How this guide is organized" and then names two groups, Getting started and
  Ground state. The navigation has ten.
- The plan of the website (`plans/user-guide-web.md`, 2026-10-15) had a page
  `functionals.md`, "Choosing the functional and the pseudopotential". It was never
  written. The band gap problem of DFT is one sentence on the bands page.
- The same plan had a rule: "A page never names a mixer, a solver, an array layout, a
  `PLAN.md` phase, a QE routine or a benchmark number against `pw.x`." The pages have
  moved away from it. The 61 `refuses` boxes of the old `features.tex` went into the
  Limits notes on 2026-10-15, and every phase since then added its refusals and its check
  numbers there, because the phase rules ask for it.

So the emphasis on parameters that the user sees is real, and it has three sources that
can be measured: the Limits notes, the keyword lists, and the missing physics frame.

### What is already good, and stays

The body text often teaches well, and the new shape should keep these paragraphs as they
are. Three examples:

- magnons: "If we tip one spin, its neighbours pull it back, so the tip moves through the
  crystal. This is a spin wave, and its quantum is a magnon."
- stm: "so an STM image is not a picture of the atoms and not a picture of the charge. It
  is a picture of the states near the Fermi level, seen in the vacuum where the tip is."
- anisotropy: "It is small, about 1 meV in the cobalt below, on a total energy of about
  1000 eV, so two separate SCF runs would have to agree in their ninth digit."

The magnons page and the nesting section of the scattering page are the closest to the
target today. They ask a question, build the mechanism, name the experiment, and read the
figure with honest numbers.

### Page by page

For each page: the words of prose and the share of the Limits note, what a reader learns
about physics, what is mostly parameters, and what is missing for learning.

**Start and ground state**

- **index** (414 words). Learns: how to install and run silicon. Missing: which physics
  the code describes, a map of the site by phenomenon, where to start for a given
  experiment. "In this guide we take one quantity at a time" is the sentence that sets
  the feature-by-feature frame.
- **own-crystal** (2497, 36%). Learns: the four choices before a number has a meaning,
  and the two convergence tests. "The first two are physics. The last two are numerical
  parameters" is a good line. Missing: which functional for which physics. The choice of
  functional is two paragraphs here and the Tran-Blaha section of the DFT+U page, and
  no page says what each functional gets right and wrong.
- **ground-state** (3226, 57%). Learns: the Kohn-Sham energy, the SCF as a fixed point,
  the bond charge of silicon. Parameters: the section "When the SCF does not converge" is
  five mixers and a solver ("`mixing_mode='adaptive'` is the mixer of Elk. It keeps a
  separate step length for each component of the density"). Missing: what the Kohn-Sham
  states are and are not (the density is the physical object, the eigenvalues are an
  interpretation), and why some systems are hard to converge in physical terms (charge
  sloshing, several magnetic solutions).
- **bands** (1422, 16%). Learns: bands, velocities, masses, with ARPES and cyclotron
  resonance, and the valleys of silicon against experiment. Missing: the gap problem as a
  topic. It is one sentence: "This error comes from LDA and not from the code, since
  semilocal functionals underestimate band gaps."
- **dos** (4076, 21%). Learns: the DOS and its projection. Parameters: two of the four
  sections, 65% of the lines, are the kernel polynomial method. Missing: how to read a
  DOS as physics. The van Hove singularities are one clause about the smearing, and
  $D(E_F)$ with the Stoner criterion is not there.

**Structure**

- **forces** (1660, 40%). Learns: Hellmann-Feynman, relaxation, why a semilocal
  functional does not bind graphite, with a good binding curve. Missing: little. A
  sketch of two fluctuating dipoles would help the van der Waals section.
- **stress** (1748, 51%). Learns: stress, equation of state, Pulay stress, elastic
  constants against experiment. Missing: little in the body. Half of the page is the
  Limits note.
- **electric-field** (2207, 35%). Learns: the saw-tooth, the electric enthalpy, the
  Berry-phase polarization. Parameters: the first paragraph already is keywords: "You
  switch the field on with `tefield = .true.`, and `eamp` is its amplitude in Hartree
  atomic units. `edir` and `emaxpos` set its direction and where it falls back." Missing:
  a picture. The text already says that the dipole of a cell "depends on where you cut
  the cell" and names the ferroelectric hysteresis loop, but only in words, and no
  ferroelectric is computed.

**Magnetism**

- **magnetism** (4609, 45%). Learns: exchange splitting and the Stoner picture on nickel,
  the spin density against polarized neutrons, an altermagnet, a noncollinear texture.
  Parameters: the page opens on a keyword ("With `nspin = 2` the density has two parts"),
  and the sections on constraints and on `with_spin` are procedures ("The per-atom field
  needs the mixer of Elk, `mixing_mode='adaptive'` with `mixing_beta=0.05`"). Missing:
  why a metal becomes magnetic (the Stoner criterion as a picture), itinerant against
  local moments, and a real noncollinear magnet. The altermagnet is a rutile cell of
  hydrogen atoms.
- **spin-orbit** (1397, 38%). Learns: Kramers pairs, the gap of bismuthene, $L$ and $S$
  of nickel against XMCD. Parameters: opens on `noncolin = .true.` and `lspinorb`.
  Missing: the scale of the coupling (it grows fast with the atomic number, meV in a 3d
  metal and eV in bismuth), Rashba splitting as a picture, and which phenomena need it.
- **anisotropy** (1968, 62%). Learns: why the anisotropy is hard, the force theorem, the
  torque. Parameters: 1212 of the 1968 words are the Limits note. Missing: the mechanism
  (second order in the coupling, so it follows the orbital moment), easy axis against
  easy plane, and real materials. The example is cobalt in a tetragonal cell with
  $c/a = 1.3$, which is not a real crystal, while `co-hcp-anisotropy-soc.in` is in the
  tests.
- **spirals** (3538, 59%). Learns: the generalized Bloch theorem, $E(\mathbf q)$, the
  Dzyaloshinskii-Moriya energy. Parameters: the theorem is followed at once by "You set
  it with `spiral_q(1:3)` in `&system`, in crystal units of the reciprocal lattice
  vectors (`vqlss` in Elk). `pw.x` has no spin spiral." The Limits note is 2091 words.
  Missing: why a magnet would turn at all, which materials do, and a picture. All the
  examples are chains of hydrogen, oxygen or nickel atoms.
- **magnons** (1175, 35%). Learns the most per word of the whole guide. Missing: a
  sketch of the precession, and a remark on what the adiabatic local density kernel does
  to the magnon of nickel against experiment.
- **dft-plus-u** (2061, 35%). Learns: what goes wrong without $U$, the penalty, the
  double counting. Missing: the page that teaches the Mott insulator shows a metal: "But
  a narrow peak stays at the Fermi level, so this run is still a metal." It needs one run
  that opens the gap, and how one chooses $U$ in practice.
- **magnetic-field** (2648, 17%). Learns: magnetic translations, Landau levels against
  the Dirac formula, the butterfly, Chern numbers of levels. This page already opens with
  the physics and the experiments. Missing: a sketch of the magnetic cell and the orbit.
  It sits under Magnetism in the navigation, but it is orbital physics.

**Response and spectra**

- **phonons** (3657, 36%). Learns: three perturbations and their second derivatives,
  each with its experiment. Missing: the one picture that orders the whole group, the
  table of the second derivatives of the energy (field, displacement, strain). The page
  has the branches of silicon along a path, which is a good figure to keep.
- **raman** (2161, 20%). Learns: the Raman tensor, activities, the LO-TO splitting.
  Missing: a sketch of why the longitudinal mode feels a field and the transverse does
  not.
- **optics** (4919, 30%). Learns: opens well ("What does an optical absorption experiment
  measure?"), and the text explains what a kernel must do to bind an exciton. Missing: a
  sketch of the exciton, and a material where it is a visible peak. The figure and
  notebook 27 are silicon, where the exciton is far below the broadening. LiF is in the
  README, and `lif-tddft.in` is used by `tests/regression/test_tddft.py` only.
- **nonlinear** (4282, 31%). Learns: shift current, second harmonic, high harmonics, each
  with its mechanism, and silicon as the control with inversion. Missing: one sketch with
  the three processes, and the materials where each is large.
- **piezo** (2722, 27%). Learns: the couplings and their symmetry conditions.
  Parameters: the second section is a convergence study ("The k-mesh of the piezoelectric
  tensor"). Missing: a real magnetoelectric. The page uses AlAs in an applied field,
  while `cr2o3-magnetoelectric.in` is in the tests.

**Topology, Wannier functions, microscopy, modulations**

- **topology** (3798, 20%). Learns: curvature, metric, Chern number, $\mathbb Z_2$ by
  parities and by the flow of the Wannier centres, with what symmetry forces. Parameters:
  the keyword list and result attributes in the first section ("`omega.truncation` is the
  largest change of the map when the highest empty band is left out"). Missing: the Berry
  phase as a picture, band inversion as a picture, and the bulk-boundary statement with
  materials. The only topological system is the Bi(111) bilayer at a low cutoff.
- **wannier** (5869, 18%). Parameters: the page defines its subject by two other
  programs: "This is the work that `pw2wannier90.x` and `wannier90.x` do after a `pw.x`
  run, here in one call." The opening does say that the result is a tight-binding model
  of the bands. Missing: what one then does with the model (the Landau levels page uses
  it, and the centres are the polarization), and a sketch of how Bloch states of many
  $\mathbf k$ add up to one localized function.
- **stm** (7786, 26%). Learns: a lot, and well: the image against the charge, the
  sublattices of graphite, interference through a bilayer, the orbital of the tip, QPI.
  Parameters: five keyword lists and sentences like "`get_stm` does not take `states`,
  because its k-set is the reduced wedge of the denser grid." Missing: a sketch of the
  junction, and a real material for QPI and for momentum filtering. Both use a square
  sheet of hydrogen, while `calculations/nbse2-fermi-surface/` has NbSe$_2$.
- **scattering** (2592, 17%). Learns: structure factors and nesting, with the Peierls
  chain told well. Missing: a real metal with a charge density wave next to the chain.
- **ultracell** (4242, 35%). Learns: the idea of a slow envelope. The page opens with "A
  spin density wave in chromium repeats every 21 unit cells, and a skyrmion is hundreds
  of cells across", and then computes silicon under an applied potential. The last
  section does compute a wave that the calculation keeps with no field, on a simple
  cubic lattice of hydrogen. Missing: a real material.

**More**

- **accuracy, performance, elk-seed, qe-seed** (2647, 3291, 2498, 1834). These are
  reference pages by design. They stay as they are and form the Reference group.

## 2. The target shape of a page

### What binds the shape

Five existing rules constrain the plan. They are stated here so that the shape below
does not break them.

- Nothing is deleted. `.claude/rules/user-docs-style.md` ("What stays") keeps every
  formula, call, number, link and printed output. So reference text can move or fold, but
  it does not go.
- The Limits note is a phase deliverable. `CLAUDE.md`,
  `.claude/skills/phase-audit/deliverables.md` (line 47),
  `.claude/skills/phase-audit/SKILL.md` (line 80) and `.claude/rules/scope.md` (line 15)
  put the refusals in the `!!! note "Limits"` admonition of the page. If the refusals
  move and these four files do not change, the next phase grows the note again. The two
  tests of the guide and `tools/check_guide.py` do not look for the word Limits.
- A page opens with "In this page we ...". This is the user's decision of 2026-10-15.
  The draft below keeps it and puts the question in the first section.
- A page that is rewritten moves its examples to `Calculator.from_keywords` (the user's
  decision of 2026-10-22). This means that its snippets are executed again. It is a cost
  of every stage, unless the user separates the two (decision 7).
- `mkdocs.yml` has `strict: true`, and `tools/check_guide.py` with its two tests reads
  every page. A renamed file breaks links and anchors. A new order in `nav` costs
  nothing.

### The order of a page

1. **The opening.** "In this page we ..." in three sentences. It names the phenomenon, a
   material and an experiment before it names a call.
2. **The question and the simplest picture.** One section of 250 to 450 words. It asks
   the physical question, builds the mechanism on the simplest model (two levels, a
   chain, two spins), and shows a schematic. The name of the effect comes after the
   mechanism.
3. **Where it appears.** A short catalogue of three to five systems: the material, what
   is seen in it, and which experiment sees it. Numbers from the published record are
   given as "about", without citations by year.
4. **The equation, read in words.** This is the text that the pages have now.
5. **The calculation.** The simplest cell first, as now: "We compute it with
   `calc.get_x()`", the snippet, the output. The toy cell stays, as the simplest case.
6. **Reading the result.** The figure and the paragraph that reads it, as now, with what
   is converged and what is not, in specific terms.
7. **A real material.** Where the repository has one: the same call on it, one figure.
8. **What the approximation gets wrong.** 100 to 150 words on the physics that this
   calculation leaves out or gets wrong: the functional, the adiabatic assumption, the
   missing temperature. This is different from what the code refuses.
9. **Reference, folded.** The keyword lists move to a folded block after the snippet
   they belong to. The Limits note splits in three: a short visible note with the limits
   a reader meets first, a folded complete list of refusals as a table (combination,
   works or gives an error, why), and the check numbers ("agrees to $3\times10^{-10}$
   Ry") either folded or on the Accuracy page (decisions 3 and 4).
10. **The notebooks.**

Steps 2, 3 and 8 are new text. Steps 1 and 9 are edits of text that exists. Steps 4 to 6
stay almost as they are. So a page grows by 500 to 800 words of physics, and its visible
length still falls, because the Limits note folds.

Two small devices can be added to every page if the user wants them (decision 2): a
table of four rows at the top (the quantity, what measures it, where it is large, the
call), and two "things to try" at the end, small changes of the example with a physical
question each.

### The shape shown on one page: spin spirals

Spirals is the pilot because the gap is the largest there (59% of the words are Limits,
no picture, no material), because its schematic is easy to specify, and because the
repository has a real spiral magnet, `calculations/nii2-spiral/`.

The outline, with where each existing part goes:

1. Opening. New, drafted below.
2. "Why would a magnet turn?" New, drafted below, with the schematic of section 4.
3. "Where spirals appear." New, drafted below.
4. "One cell is enough: the generalized Bloch theorem." The existing section, with one
   new sentence that joins it to the picture. The sentence on `spiral_q` and `vqlss`
   moves after the snippet.
5. "$E(\mathbf q)$ and its slope." Existing, with its figure. Its reading already has
   the best line of the page: below $q \approx 0.1$ the chain has no moment at all.
6. "Relaxing the wavevector." Existing.
7. "Two magnetic sublattices." Existing. The text on `frame="cell"` folds.
8. "The Dzyaloshinskii-Moriya energy." Existing, opened by the three-site picture: two
   moments and a heavy atom off the bond, with the vector $\mathbf D$ normal to the
   triangle.
9. "A real spiral: NiI$_2$." New, stage 8. One figure from `calculations/nii2-spiral/`.
10. "What a frozen spiral leaves out." New, 120 words: the spiral is static, so
    $E(\mathbf q)$ gives magnon energies only where the size of the moment does not
    change. Spin-orbit coupling enters at first order only. One wavevector cannot
    describe a skyrmion lattice or a conical state in a field. The exchange constants of
    a correlated insulator depend on $U$.
11. "The gradient correction of a turning moment." Existing. It moves here, after the
    physics, because it is a statement about the functional.
12. Limits. Visible: five lines (no spin-orbit coupling in the SCF of a spiral and why,
    starting moments off the rotation axis, when `nosym` is needed, no projected DOS, no
    magnons of a spiral). Folded: the complete list as a table, every sentence and number
    of today kept. Folded or on Accuracy: the supercell checks.

The draft of the first three parts, in the style of the guide:

> # Spin spirals
>
> In this page we compute magnets whose moments turn from one cell to the next, the spin
> spirals. We first see why a magnet would turn and in which materials it does. Then we
> compute the energy $E(\mathbf q)$ of a spiral as a function of its wavevector, we find
> the wavevector that the crystal prefers, and we compute the energy that tells a spiral
> from its mirror image.
>
> ## Why would a magnet turn?
>
> What is the ground state of a magnet whose exchange couplings do not agree with each
> other? Let us take the simplest case, a chain of classical spins. The coupling between
> first neighbours is ferromagnetic, $J_1 > 0$, and the coupling between second
> neighbours is antiferromagnetic, $J_2 < 0$. The first one wants all spins parallel and
> the second one wants every second spin reversed, so the two cannot both be satisfied.
> So each spin turns by the same angle $q$ with respect to the previous one, which
> satisfies each coupling in part. The energy per spin is then
>
> $$
> E(q) = -J_1\cos q - J_2\cos 2q ,
> $$
>
> meaning that $q = 0$ is the ferromagnet, $q = \pi$ is the antiferromagnet, and
> everything in between is a spiral. When $J_1 < 4|J_2|$ the minimum is at
> $\cos q = J_1/(4|J_2|)$. So the angle is set by a ratio of two couplings and not by
> the lattice, and in general the magnetic order never repeats on the lattice. This is
> what is called an incommensurate spiral.
>
> *(schematic: the chain with turning moments, and $E(q)$ for three ratios $J_2/J_1$)*
>
> Competing exchange is one of three reasons for a spiral. The second one is the Fermi
> surface of a metal. There the moments talk to each other through the conduction
> electrons, and this coupling is largest at the wavevector that joins two flat parts of
> the Fermi surface, as we see in the page about nesting. The third one is spin-orbit
> coupling in a crystal without an inversion centre, which gives the
> Dzyaloshinskii-Moriya interaction. It turns a ferromagnet into a spiral with a long
> pitch and with one sense of rotation only.
>
> ## Where spirals appear
>
> - **The rare-earth metals.** Holmium, terbium and dysprosium order as helices along the
>   $c$ axis, with a pitch of several lattice planes that changes with temperature. This
>   is the Fermi surface mechanism.
> - **Frustrated insulators.** In NiI$_2$ the nickel moments form a spiral because the
>   couplings to the first and to the third neighbours compete. The spiral also creates
>   an electric polarization, so the material is a multiferroic.
> - **Chiral magnets.** MnSi has no inversion centre, and its moments form a helix with a
>   pitch of about 18 nm, many lattice constants. In a small field, close to the ordering
>   temperature, the helices combine into a lattice of skyrmions.
> - **Films on heavy metals.** In one layer of manganese on W(110) the moments turn
>   slowly as a cycloid with one sense of rotation, which the surface selects through the
>   Dzyaloshinskii-Moriya interaction.
>
> Neutron diffraction sees a spiral as a pair of magnetic satellites at $\pm\mathbf q$
> around each Bragg peak, and spin-polarized STM sees it in real space as stripes with
> the period of the spiral. So the wavevector is what the experiment gives, and it is
> also what we compute.
>
> ## One cell is enough: the generalized Bloch theorem
>
> We start with what a spiral does to the periodicity. A flat spiral turns the moment by
> $\mathbf q\cdot\mathbf R$ from one cell to the next. *(the existing text follows)*

The materials catalogue is written from what is known about these materials, not from a
calculation here. Each such catalogue is checked by the user or by a second reader before
it is published, since a wrong statement about a material costs more than a missing one.

## 3. The structure of the site

### The navigation, by phenomenon

The recommendation is to regroup the pages in `nav` and keep every file name. Only three
links from outside the guide go to the site (`own-crystal/`, `accuracy/` and the PDF, all
in the README), and twelve links go from one page to another. `PLAN.md` and the audit
notes name the pages by their file path. So a rename would be cheap but not free, while a
new order in `nav` is free, and it is enough.

- **Start here.** Home. Your own crystal. What DFT describes, and what it does not (new).
  Paths through the guide (new).
- **Electrons in a crystal.** Total energy and the density. Band structure. Density of
  states. Wannier functions. DFT+U (from Magnetism).
- **The lattice.** Forces and relaxation. Stress and the cell. Dielectric constant, Born
  charges and phonons. Raman and infrared.
- **Magnetism.** Collinear and noncollinear magnetism. Spin-orbit coupling. Magnetic
  anisotropy. Spin spirals. Magnons. From DFT to a spin model (new, stage 3).
- **Topology and strong fields.** Topology. Landau levels in a magnetic field (from
  Magnetism).
- **Polarization and light.** Electric fields and polarization. Optical spectra.
  Nonlinear optics. Strain and polarization couplings.
- **Microscopy and scattering.** STM images and tunnelling. Diffraction and nesting.
  Long-range modulations.
- **Reference.** Accuracy. Performance and many cores. An all-electron ground state. A
  Quantum ESPRESSO ground state. If the user picks it in decision 3, one page with the
  refusals of every quantity.

Each physics group can start with a short page that is its map: one schematic, the
phenomena of the group, and which page computes what. These maps are normal titled pages
at the head of their group. A section index page without a title in `nav` would not be
found by `docs/build_guide_pdf.py`, whose `nav_pages` reads only entries of the form
"title: file.md".

Three pages are long enough to split later: stm (999 lines) into images and spectra,
tunnelling through a layer with the tip, and QPI. phonons into the dielectric response
and the phonons. magnetism into collinear and noncollinear. A split changes anchors, so
it is a separate decision (decision 1) and not part of the first stages.

### The new pages

- **Home.** It keeps the installation and the first calculation. The new part is a map:
  what the code describes in six lines, by phenomenon, each with one small figure from
  the site. And a table from an experiment to a calculation: ARPES to bands, STM and STS
  and QPI to the STM page, neutron diffraction to structure factors and spirals,
  inelastic neutrons to magnons and phonons, Raman and infrared, ellipsometry to optics,
  the Kerr microscope, second harmonic, XMCD to the angular momenta, torque magnetometry
  to the anisotropy, Landau level spectroscopy, the quantum Hall conductance to the Chern
  number. Every row of this table can be written from sentences that are already on the
  pages.
- **What DFT describes, and what it does not.** The page that `functionals.md` was meant
  to be, told as physics. First what a Kohn-Sham calculation is: the density and the
  energy are the physical objects, and the bands are an interpretation. Then a table by
  class of system: what comes out right, what comes out wrong, and what the code offers.
  Almost every number it needs is already on the site: the gap of silicon (0.50 eV
  against 1.17 eV) and the Tran-Blaha value from the README (1.13 eV), the lattice
  constant (10.23 against 10.26 bohr), the masses (0.952 and 0.190 against 0.92 and
  0.19), the moment of nickel (0.728 against 0.61 $\mu_B$), bilayer graphene that PBE
  does not bind and D2 binds at 3.22 Å against 3.35 Å, FeO that stays a metal. The rows:
  $sp$ semiconductors and insulators, simple metals, itinerant magnets, oxides with a
  localized shell (DFT+U, and that $U$ is a parameter), heavy elements (spin-orbit
  coupling), layered crystals (van der Waals), topological insulators (the invariant is
  safe once the bands are inverted, the inversion itself depends on the gap), excitons
  (the TDDFT kernel, no Bethe-Salpeter equation). Then what is not here and where to go:
  exact exchange and hybrids, GW, the Fourier interpolation of the phonons between
  wavevectors, a superconducting $T_c$,
  dynamical correlations (Kondo, heavy fermions, spin liquids), finite temperature beyond
  the smearing. The out-of-scope list comes from `CLAUDE.md` and from the README section
  "What it refuses, and what it does not do", and each row is checked against the
  feature table before it is written.
- **Paths through the guide.** Four ordered reading lists, each step with the one
  question it answers. From a structure to its bands (your own crystal, ground state,
  bands, DOS, what DFT describes). A magnet from first principles (magnetism, spin-orbit
  coupling, anisotropy, spirals, magnons, the spin model). Is my insulator topological
  (spin-orbit coupling, topology, Wannier functions, Landau levels). Light and a crystal
  (dielectric constant, optics, Raman, nonlinear optics, the couplings).
- **From DFT to a spin model** (stage 3). One page that writes
  $H = -\sum J_{ij}\,\mathbf S_i\cdot\mathbf S_j - K\sum (\mathbf S_i\cdot\hat{\mathbf n})^2
  + \sum \mathbf D_{ij}\cdot(\mathbf S_i\times\mathbf S_j)$ and says which page gives
  each term: $J$ from $E(\mathbf q)$, $K$ from the force theorem or the torque,
  $\mathbf D$ from the first-order spin-orbit energy of a spiral, and the magnon
  dispersion as the check. It also says when the mapping fails, with the hydrogen chain
  that loses its moment at small $q$ as the example.

### Where the reference material lives

The reference material is of three kinds, and each has a natural home.

- **Keywords of a call.** They stay on the page of the call, folded, directly after the
  snippet. A reader who runs the snippet finds them there.
- **Refusals.** They stay complete. The recommendation is to keep them on each page,
  with a short visible note and the full list folded as a table. This keeps the phase
  rule almost as it is. The other choice is one reference page (decision 3). In both
  cases four rule files name the new form in the same commit: `deliverables.md` and
  `SKILL.md` of the phase audit, `scope.md` and the table in `CLAUDE.md`. Two lines of
  the README also change: line 158
  ("the Limits note of each page"), and line 932, which still says "the amber boxes of
  the user guide" and is already stale.
- **Check numbers.** "Agrees with the supercell to $1\times10^{-11}$ Ry" belongs to the
  Accuracy page by the rule of 2026-10-15. Moving them is the larger edit. Folding them
  with the refusals is the smaller one (decision 4).

One technical point for the folded blocks: `docs/build_guide_pdf.py` turns only `!!!`
admonitions into quotes (`admonitions_to_quotes`), and of the `???` blocks it knows only
the "Code of this figure" one. A folded Limits note needs one more pattern there, or the
PDF prints it as a code block.

## 4. Schematics and figures

### How to make them

A schematic is a figure of the existing pipeline: a folder `docs/figures/<page>_sketch_<name>/`
with a `plot.py` that ends in `style.main(draw)`. It uses `style.ink()` and
`style.color(k)`, so it comes out in the light and in the dark theme like every other
figure, and `tools/check_guide.py` checks its two PNG files as it does now. A schematic
has no `compute.py`. When it shows a curve, the curve comes from a model of a few lines of
numpy inside `plot.py` (a Heisenberg chain, a two-band model, a honeycomb tight-binding
model), so the sketch is still exact about what it shows. One small change is needed:
`docs/figures/plot.py all` takes only folders that have a `data.npz`, so it must also
take a folder with a `plot.py` and no `compute.py`. The folded code block of a schematic
includes `plot.py` alone.

A caption of a schematic starts with "Sketch:", so that a reader never takes it for a
result. And where a real calculation says more than a cartoon, the figure is computed:
the butterfly, the flow of the Wannier centres and the spin density of nickel are already
better than a drawing.

### Which schematics teach the most

In the order of what they add, with the page they go to:

1. **The spin spiral and the generalized Bloch theorem** (spirals). Specified below.
2. **The table of second derivatives** (the map of the lattice and response pages). A
   3 by 3 grid with electric field, displacement and strain on both axes. Each cell names
   its quantity and its page: dielectric constant, Born charges, force constants,
   piezoelectric tensor, internal strain, elastic constants. One picture orders five
   pages.
3. **The tunnelling junction** (stm). The tip, the vacuum, the tail $e^{-\kappa z}$ of a
   sample state, the window between $E_F$ and $E_F + eV$, and a second state with a
   large $k_\parallel$ that decays faster. A second panel for QPI: a Fermi contour with
   two vectors $\mathbf q$ that join its points, and the pattern they give.
4. **The Berry phase on a loop of k-points** (topology). A plaquette of four k-points
   with the overlaps around it, beside a two-level spinor on its sphere, where the phase
   is half the solid angle. A second sketch for the band inversion: the parities at the
   time-reversal-invariant momenta, before and after two bands cross.
5. **The Stoner picture** (magnetism). Two copies of a DOS shifted by the exchange
   splitting, with one Fermi level. The computed nickel figure follows it.
6. **The anisotropy energy** (anisotropy). The energy on the sphere of directions for an
   easy axis and for an easy plane, and a level diagram for the second-order shift.
7. **The Dzyaloshinskii-Moriya vector** (spirals). Two moments, a heavy atom off the
   bond, $\mathbf D$ normal to the triangle, and the two cycloids of opposite sense.
8. **The magnetic cell and the cyclotron orbit** (magnetic-field). $q$ cells with the
   flux $p/q$, an orbit of radius $\ell_B$ over them, and the two level ladders:
   $\sqrt{nB}$ for a Dirac cone and $(n + \tfrac12)B$ for a parabola.
9. **The Hubbard penalty** (dft-plus-u). The parabola $\tfrac U2 n(1-n)$ and a level that
   splits into an occupied and an empty one.
10. **The dipole of a cell depends on the cut** (electric-field). A chain of positive and
    negative charges with two choices of cell and two opposite dipoles.
11. **The magnon and the Stoner continuum** (magnons). The precession cone along a chain,
    and $\omega(q)$ with the continuum shaded.
12. **The three nonlinear processes** (nonlinear). Photon diagrams of the shift current,
    the second harmonic and a high harmonic, on two bands.
13. **The longitudinal and the transverse optical mode** (raman). The planes of charge
    of the two modes, and the field of the longitudinal one.
14. **The slow envelope** (ultracell). Atoms, a moment modulated over many cells, and the
    vectors $\mathbf Q$ inside the Brillouin zone.

The first eight are the ones to do. The others can follow page by page.

### One schematic in detail: `spirals_sketch_bloch`

Three panels, the size `style.SIZES[3]`.

- **Left, the spiral in real space.** Eight atoms on a line, as grey circles, with the
  chemical cell drawn as a box around one of them. On each atom an arrow of fixed length
  in the plane of the drawing, at the angle $q n$ with $q = 1$ rad, in `style.color(0)`.
  A bracket under the chain marks the wavelength $2\pi/q$, which is 6.28 cells, with
  the label "not a multiple of the cell". Under it the same chain again, "in the frame that turns with the spins":
  all arrows parallel, with the label "periodic again, one cell".
- **Middle, the two spheres in reciprocal space.** A square lattice of points
  $\mathbf G$ in the secondary ink. Two circles of the same radius $\sqrt{E_{\rm cut}}$:
  one centred at $\mathbf k + \mathbf q/2$ in `style.color(0)` with the label "up", one
  at $\mathbf k - \mathbf q/2$ in `style.color(1)` with the label "down". The points
  inside each circle take its color, and the points inside both are drawn half and half.
  An arrow labelled $\mathbf q$ joins the two centres, and a cross marks $\mathbf k$.
  This is the statement "each on its own plane-wave sphere" as a picture.
- **Right, why a spiral wins.** $E(q) = -J_1\cos q - J_2\cos 2q$ for $q$ from 0 to
  $\pi$, with $J_1 = 1$ and three values $J_2 = 0$, $-0.25$ and $-0.6$, in three series
  colors. A marker sits at each minimum: $q = 0$ for the first two, and
  $\cos q = 1/2.4$ for the third. The axis labels are "$q$ (angle between neighbours)"
  and "$E(q)/J_1$".

The whole script is about 80 lines of matplotlib and numpy, with `FancyArrowPatch` for
the moments. It needs no calculation and no input file.

## 5. Materials and phenomenology

For each topic: the systems that make it concrete, what the repository already has, and
what a new figure would need. The column of systems is written from memory of the
physics, like the catalogue in the draft above, and it is checked before any of it goes
on a page. The recorded times are the `wall_time_s` of the committed
`data.npz` files, on one core of D22. A time marked "estimate" is not measured.

| topic | systems that make it concrete | in the repository | a new calculation |
|---|---|---|---|
| bands and gaps | Si, diamond, GaAs, Ge | Si and diamond figures (9 to 43 s), `tb09` in notebook 24 | Si with LDA and Tran-Blaha on one plot for the DFT page: minutes, estimate from the 9 s of the bands figure |
| itinerant magnets | Fe, Co, Ni | Ni figures (13 to 39 s), inputs for bcc Fe and hcp Co in `tests/data/qe/` | Fe, Co and Ni moments in one table: minutes each, estimate |
| Mott and charge-transfer insulators | NiO, FeO, MnO | FeO with $U$ (82 s), it stays a metal | FeO with a seeded orbital occupation, or NiO (pseudopotentials for Ni and O are there), so that the page shows a gap: minutes, estimate from the 82 s |
| anisotropy | hcp Co, FePt, CrI$_3$ | tetragonal Co (32 s), `co-hcp-anisotropy-soc.in`, the CrI$_3$ input and scripts of the logo (`docs/logo/cri3.in`, `tools/logo/`, SCF 2110 s on D22, its density file is not committed) | hcp Co: its anisotropy is below 0.1 meV per atom (from memory, to be checked), so the k-mesh it needs is the lesson, and a converged number is a cluster run. CrI$_3$: the SCF again, and a second one with the moment in the plane |
| spin spirals | Ho, NiI$_2$, MnSi, fcc Fe, Mn on W(110) | hydrogen chain (46 s), Ni chain with iodine, `calculations/nii2-spiral/` with its `sbatch` scripts | NiI$_2$ $E(\mathbf q)$ along M, K, $\Gamma$, M: a cluster run that is already set up. Whether its results are on Triton is in the handoff file, not in the repository |
| magnons | Fe, Ni, Co | Ni along $\Gamma$-X (2939 s) | bcc Fe on the same mesh: about an hour, estimate from nickel. Magnons give an error for PAW, so the dataset must be ultrasoft or norm-conserving |
| altermagnets | RuO$_2$, MnTe, MnF$_2$ | a rutile cell of hydrogen (notebook 64) | none proposed: no Ru, Mn or Te pseudopotential is committed. The materials are named in the text |
| spin-orbit coupling and Rashba | Bi, Pt, Au(111), BiTeI | bismuthene (528 s), Pt and iodine inputs | none needed |
| topology | Bi(111) bilayer, bismuthene, Bi$_2$Se$_3$, HgTe wells, germanene | Bi bilayer flow (343 s), `germanene-soc.in` | Bi$_2$Se$_3$ by parities at the eight momenta: Bi and Se pseudopotentials are there. Tens of minutes at a low cutoff, estimate from the 343 s of the bilayer, cluster for a converged gap |
| Landau levels | graphene, bilayer graphene, a 2D electron gas | graphene at 10 T (94 s), the butterfly (62 s), the magnetizability of diamond (95 minutes on four cores) | none needed |
| phonons and electron-phonon | Si, AlAs, Al, Pb, MgB$_2$ | the branches of Si and AlAs along a path (422 s), Al linewidth (485 s) | none needed |
| polarization and ferroelectrics | BaTiO$_3$, PbTiO$_3$, AlAs | AlAs Born charges (504 s) | none proposed: no Ba or Ti pseudopotential. Named in the text |
| magnetoelectric | Cr$_2$O$_3$ | AlAs in a field (101 s for the piezo figure), `cr2o3-magnetoelectric.in` in the tests | Cr$_2$O$_3$: ten atoms, noncollinear with spin-orbit coupling. Not sized, the test that uses the input says what it costs |
| optics and excitons | Si, LiF, MoS$_2$, hBN | Si absorption (223 s) and notebook 27, both silicon, Ni Kerr (700 s), `lif-tddft.in` in a regression test | LiF absorption with the bootstrap kernel beside silicon: not sized, the regression test that runs the input says what it costs |
| nonlinear optics | GaAs, AlAs, BaTiO$_3$, TaAs | AlAs and Si (131 and 273 s) | none needed |
| STM and QPI | graphite, NbSe$_2$, Cu(111), Bi$_2$Se$_3$ | graphite and graphene (13 to 234 s), hydrogen sheet QPI (20 s), `calculations/nbse2-fermi-surface/` (ground state in about twelve minutes by its README), `calculations/nbse2-qpi/` with GPU `sbatch` scripts | NbSe$_2$ Fermi surface with the tunnelling weight: the existing calculation, run again for the figure. NbSe$_2$ QPI: a GPU cluster run |
| nesting and density waves | NbSe$_2$, Cr, TTF-TCNQ | hydrogen chain and Al (17 s) | the nesting function of NbSe$_2$ from the same ground state: minutes more, estimate |
| long-range modulations | Cr, MnSi, a moiré bilayer | Si and hydrogen under an applied field (37 s) | Cr with its spin density wave is a cluster project of its own, not part of this plan |

Two rules of the project apply to every new figure. A run above 5 GB or beside another
Python process does not happen on the workstation. And a `sbatch` is proposed to the
user with its exact command and grouped so that each job is at least about 30 minutes.

## 6. The order of the work

Each stage ends with `mkdocs build --strict`, `python3 tools/check_guide.py` and the two
named tests of the guide, which are light. Sizes are in pages.

**Stage 0. The decisions of section 7.** No writing. The answers to decisions 1, 2, 3
and 7 change the size of everything after.

**Stage 1. The frame. 3 pages, writing only, one session.** The new Home with the map by
phenomenon and the table from experiment to calculation. "What DFT describes, and what it
does not", written from numbers that are already on the site. "Paths through the guide".
The new order of `nav`, with no file renamed. The two new pages have no snippet. Home
keeps its two silicon snippets, and if decision 7 puts the keyword pass in the same
stage, these two run again, which is seconds.
This stage alone answers "which types of systems one can describe, which types of
phenomena".

**Stage 2. The pilot. 1 page and 2 schematics, one session.** Spirals in the target
shape, with `spirals_sketch_bloch` and the sketch of the Dzyaloshinskii-Moriya vector,
the folded keywords and the Limits note in its new form. It needs the small change of
`docs/figures/plot.py` and of `docs/build_guide_pdf.py`. If decision 7 says so, its
snippets move to keywords and are executed again: these are hydrogen chains of seconds.
The user reads this page and corrects the shape. Then the shape goes into
`.claude/rules/user-docs-style.md` as a rule, with the four rule files of section 3.

**Stage 3. Magnetism. 5 pages, 4 schematics, 1 new page. Two sessions.** magnetism,
spin-orbit, anisotropy, magnons, dft-plus-u, and "From DFT to a spin model". Writing and
sketches. The largest Limits notes of the site are here, so this stage also shows whether
the table form of the refusals holds.

**Stage 4. Topology and fields. 3 pages, 3 schematics. One session.** topology,
magnetic-field, wannier.

**Stage 5. The lattice and light. 8 pages, 4 schematics. Two to three sessions.**
phonons, raman, forces, stress, electric-field, optics, nonlinear, piezo, with the table
of second derivatives as the map of the group.

**Stage 6. Microscopy. 3 pages, 2 schematics. One to two sessions.** stm, scattering,
ultracell. The STM page is the longest of the site, and its five keyword lists fold here.

**Stage 7. The basics. 4 pages, 1 schematic. One session.** ground-state, bands, dos,
own-crystal. They come last because they are the least far from the target.

**Stage 8. Real materials. Computations.** In the order of what they add per cost:

1. Runs that are set up: the NbSe$_2$ Fermi surface and tunnelling weight (about twelve
   minutes for the ground state, by its README), and the CrI$_3$ spin density of the
   logo (its SCF was 2110 s on D22, and its data are not committed).
2. Small new runs on D22, one at a time: Si with LDA and Tran-Blaha, the oxide with a
   gap, LiF absorption, the moments of Fe, Co and Ni, the nesting of NbSe$_2$, Bi$_2$Se$_3$
   by parities at a low cutoff.
3. Cluster runs, each proposed to the user: NiI$_2$ $E(\mathbf q)$, hcp Co anisotropy,
   Cr$_2$O$_3$, NbSe$_2$ QPI.

Stage 8 does not block the others. A page is written with its toy cell and its materials
in the text, and the real figure is added when its run exists.

What one writing session can do, with no computation: stage 1, the text of every page of
stages 2 to 7, and every schematic. What needs computations: the keyword pass of each
rewritten page (seconds to minutes per page, the times of the figures above are the upper
bound), and stage 8.

## 7. The decisions that are the user's

They are asked one at a time, in this order. The first option of each is the
recommendation.

**1. The structure of the site.**

- Regroup the navigation by phenomenon, keep every file. It gives the map and breaks no
  link.
- Keep the navigation, add the physics opening to each page. The smallest change.
- Regroup and also split the three long pages (stm, phonons, magnetism). The best
  reading, and the anchors change.

**2. How much theory on a page.**

- One picture and one section of 250 to 450 words before the equation. The page stays a
  page about one quantity.
- The same, plus the table of four rows at the top and two "things to try" at the end.
  More to learn from, more to maintain.
- A full minimal model with its own small calculation in numpy, 600 to 800 words. The
  closest to lecture notes, and the pages get long.
- Theory on the map pages of each group only, and the feature pages stay as they are.
  The least work, and the keyword feeling stays on the pages.

**3. The refusals.**

- On each page, a short visible note and the complete list folded as a table. The phase
  rule changes by one sentence in each of four rule files.
- All on one Reference page, and each page keeps five lines and a link. The pages are
  the cleanest, and the four rule files and the phase audit change more.
- As they are now. No work, and one third of the guide stays Limits.

**4. The check numbers inside the Limits notes.**

- Fold them with the refusals. Nothing moves between pages.
- Move them to the Accuracy page. This is the rule of 2026-10-15, and it is the larger
  edit.

**5. Toy cells and real materials.**

- Keep the toy cell as the simplest case and add one real material where the repository
  has it. Simple first, then real.
- Replace the toy cells by real materials. More convincing, and every snippet gets
  slower.
- Keep the toy cells and name the materials in the text only. No computation at all.

**6. How the schematics are made.**

- matplotlib sketches in the figure pipeline. Reproducible, both themes, checked by the
  build.
- SVG drawn by hand in Inkscape. Nicer lines, and nobody can rebuild them from a script.
- Blender renders for a few of them, as for the logo. The best looking, hours each.

**7. The keyword pass.**

- Text and sketches first, the move of the snippets to `from_keywords` as its own later
  stage. The pedagogy arrives sooner, and it needs the user to suspend the rule of
  2026-10-22 for these stages.
- Both in the same pass, as the rule says. Each page is touched once, and each stage
  runs its snippets again.

**8. The first sentence of a page.**

- "In this page we ..." stays, and it names the phenomenon before the call. The decision
  of 2026-10-15 holds.
- The page opens with the physical question, and "In this page we ..." comes second.

**9. The pilot page.**

- Spin spirals. The largest gap, and its schematic is specified here.
- Topology. The most abstract subject, where a picture helps the most.
- STM. The longest page, where the folding shows the most.

**10. New computations.**

- None now. Writing and sketches, with the real figures later.
- Only the runs that are set up and the small runs on D22 (stage 8, items 1 and 2).
- The whole list, with the cluster runs proposed one by one.

## 8. What the user decided, 2026-11-27

Asked one at a time in the order of section 7, the same afternoon.

1. Structure: regroup the navigation by phenomenon and keep every file (the recommendation).
2. Theory per page: one picture and 250 to 450 words before the equation, **plus** the table of four
   rows at the top and two "things to try" at the end.
3. Refusals: on each page, a short visible note and the complete list folded as a table (the
   recommendation).
4. Check numbers in the Limits notes: folded with the refusals (the recommendation).
5. Materials: the toy cell first as the simplest case, then one real material where the repository
   has it (the recommendation).
6. Schematics: matplotlib sketches in the figure pipeline (the recommendation).
7. Keywords: **both in the same pass**, as the rule of 2026-10-22 says. Each rewritten page moves
   its snippets to `Calculator.from_keywords` at the same time, and reruns them.
8. First sentence: **the physical question first**, and "In this page we ..." comes second. This
   changes the decision of 2026-10-15 for the guide pages; `.claude/rules/user-docs-style.md`
   needs that sentence changed when the first page is written.
9. Pilot: spin spirals (the recommendation).
10. Computations: none now (the recommendation). Writing and sketches only; real-material figures
    come later.
