# What each tick in the README's table rests on

The feature table in `README.md` says, quantity by quantity, whether Quantum
ESPRESSO and Elk compute it too, and each tick is a claim about someone else's
source. This file is the evidence: for every note the table qualifies a tick
with, the routine, task or file in the other code that was located, and what it
does and does not do. The numbers match the notes under the table. The audience
is whoever has to defend or update a tick, so the routine names, line numbers
and phase references are kept here where the README carries one sentence.

The vendored Quantum ESPRESSO 7.5 tree is under
`quantum_espresso/qe-7.5-ReleasePack/qe-7.5/`; Elk's task list is §5.127 of
`docs/elk_manual.txt` and `notes/ELK-FEATURES.md` surveys it against QE 7.5.

## The notes

**1. Projected density of states, Elk (✓).** Elk's partial density of states
(task 10) is resolved over $(l, m)$ and over spin: `dosmsum` and `dosssum` sum
those away, and `lmirep` transforms the $Y_{lm}$ basis into irreducible
representations (manual §5.25, §5.26, §5.59). None of that is a $j$ resolution,
since there is no decomposition onto the spin-angle functions
$\lvert l\,j\,m_j\rangle$, which is what a spin-orbit run's orbital character
means. `projwfc.x` has it (`atomic_wfc_nc_proj`, `partialdos_nc`) and is what the
$j$-resolved projection here is validated against.

**2. Band velocities, QE (✓).** `fermi_velocity.x` finite-differences eigenvalues
and reports only the magnitude.

**3. Starting from an all-electron ground state, blank in both.** Neither code
reads the other's ground state. `pw.x` restarts from its own `charge-density.dat`
(`potinit.f90`'s `read_rhog`, reached by `startingpot = 'file'`) and has no reader
for a foreign format; Elk restarts from its own `STATE.OUT` and no task in its
list reads or writes another code's density. Elk's own `STATE.OUT` reader is not
the same claim: what is ticked here is crossing from an all-electron muffin-tin
representation into a plane-wave pseudopotential one, which is a transfer
neither code has a reason to implement.

**4. Band gaps from the Tran-Blaha potential, QE (✓).** Quantum ESPRESSO reaches
it only through libxc (`XClib/dft_setting_routines.f90` maps `tb09` to libxc
208), and then passes a zero Laplacian, never sets the functional's
coefficient and adds TPSS correlation (libxc 231). So what it runs under that
name is a different functional: on silicon its gap is 2.53 eV on the 6x6x6
mesh, against 1.27 eV for Tran and Blaha's.

**5. Orbital, spin and total angular momentum on each atom, QE (✓).** `lorbm`
gives the cell's orbital magnetization and nothing per atom; Elk has the site
decomposition (`writelsj`).

**6. Orbital magnetization of the cell, Elk blank.** Elk has no orbital
magnetization by the modern theory. Its moments are integrals of the
magnetization over the muffin tins and the interstitial, and its orbital
information is the per-atom `writelsj` decomposition of the row above; the
phrase does not occur anywhere in its manual.

**7. Magnetocrystalline anisotropy by the force theorem, Elk (✓).** Elk's
`mae.f90` (tasks 28/29) computes a magnetic anisotropy energy, but by a
different method: it re-converges a full ground state for each direction of the
moment, rotating the lattice rather than the moment. It is not the force theorem,
and the two answers differ by the self-consistency the force theorem does
without. What transfers from it is `socscf`, its direction sets (`gentpmae`), and
the binary as an independent check. That method is now here too, as the relaxed
row (note 8), so this note records why the two rows are separate rather than a
gap: the difference between them is measured, 0.447 against 0.552 meV on
tetragonal cobalt, and is the quantity the force theorem approximates.

**8. Relaxed magnetocrystalline anisotropy, QE (✓).** `pw.x` converges a
noncollinear spin-orbit run at a stated moment direction and prints its total
energy, so the quantity is reachable by running it once per direction and
subtracting by hand. There is no routine: nothing in QE sets up the directions,
holds the k-set fixed across them, or reports how far a moment drifted from
where it was put. Elk's `mae.f90` (tasks 28/29) is the full tick and is the same
method, down to rotating the lattice rather than the moment, which is a neater
way of avoiding the quantization-axis trap than rebuilding `angle1`/`angle2`,
and is the obvious thing to try if that rebuild ever becomes expensive. Done
that way against `pw.x` 7.5 on tetragonal cobalt: the two total energies agree
to the eight decimals `pw.x` prints and the anisotropy is 0.447302 meV here
against 0.4474 (`PLAN.md` P87).

**9. Magnons, QE (✓).** `TDDFPT`'s turboMagnon (`lr_magnons_main.f90`) is a
Liouville-Lanczos solver: it propagates a response vector and never forms
$\chi_0$ as a matrix over reciprocal lattice vectors, so there is no Dyson
equation and no eigenvalue whose crossing of one is the mode. Nothing in
`PW/src` or `PP/src` computes a spin susceptibility at all. Elk's tasks 330/331
(`tddftsplr.f90`) do exactly this, for the general $4\times4$ spin-density
response of which the transverse block computed here is the collinear corner.

**10. Raman tensors, QE (✓).** `ph.x` refuses a gradient-corrected functional
here (`phq_setup.f90`), where this does not. `ph.x` also gives an error for a
noncollinear or spin-orbit run and for ultrasoft and PAW datasets
(`phq_readin.f90`), and this code computes these cases.

**11. LO-TO splitting and the static dielectric constant, Elk (✓).** Elk adds
the same non-analytic term (`dynqnat.f90`, under `tphnat`) and computes Born
effective charges (task 208), but its static dielectric tensor is read in rather
than assembled from the modes: nothing there sums the oscillator strengths into
$\epsilon^0$, which is the half `dynmat.x`'s `lperm` does.

**12. Optical conductivity, the Kerr angle and the anomalous Hall conductivity,
QE (✓).** `epsilon.x`'s `offdiag_calc` forms the dielectric tensor, but computes
no conductivity and no Kerr angle, refuses ultrasoft datasets outright, and
builds its dipole from momentum matrix elements, which is not $[H, \mathbf r]$
when the pseudopotential is nonlocal.

**13. Shift current, QE blank.** Blank rather than ticked, and the distinction is
worth stating because the QE tarball does contain an implementation:
`external/wannier90`'s `berry_task = 'sc'` computes a shift current, but
Wannier90 is a separate code bundled beside Quantum ESPRESSO rather than part of
it, it needs a wannierisation first, and nothing in `PW/src`, `PP/src` or
`PHonon` computes a photocurrent of any kind. Elk has none either: its
`nonlinopt.f90` is second-harmonic generation, which is a different response.

**14. Second-harmonic generation, QE (✓).** `PHonon`'s `el_opt.f90` computes the
electro-optic tensor, which is the static second-order response and not
$\chi^{(2)}(-2\omega;\omega,\omega)$; nothing in the tree computes a
frequency-dependent second-harmonic tensor, and the `lraman`/`elop` branch that
reaches even the static one is the branch `PLAN.md` P35 established does not
reproduce QE's own committed example. Elk's `nonlinopt.f90` (task 125) is the
real reference and is what this was validated against.

**15. Scanning-tunnelling microscopy images, (✓) in both.** Both codes compute
the charge image and neither computes the spin-polarized one. QE's
`PP/src/stm.f90` (`plot_num = 5`) sums $\lvert\psi\rvert^2$ over a bias window
with no spin channel and no `addusdens`, so it is norm-conserving and
charge-only; Elk's task 162 (`wfplot.f90`) is the zero-bias delta only, has no
bias window, and plots `rhomt`/`rhoir`, the charge, whatever the run's
magnetism. Constant current is QE's alone (`pp.x`'s `ISOSTM` card,
`chdens_module.f90`) and Elk has none; QE's returns the FFT plane index at which
the density first exceeds the set-point, along the third axis only, so its
corrugation is quantised to the grid spacing where this one is interpolated
between scan planes and takes the plane's own normal.

**16. Vertical tunnelling transport through a 2D material, QE (✓).** QE computes
a Landauer transmission and it is a different geometry: `PWCOND` (`pwcond.x`,
Choi and Ihm's complex-band-structure method, `PWCOND/src/transmit.f90`) solves
the scattering problem between two semi-infinite crystalline leads with the
current along one axis, and returns one conductance per energy for that
junction. It has no point contact and therefore no map: nothing in it is a
function of where a tip is, which is the whole output here. Elk has neither: no
task in its list computes a conductance, and `notes/ELK-FEATURES.md` records none.

**17. Which k-points the tunnelling current comes from, blank in both.** That
is a claim about two sources rather than a gap in the search. `pw.x` has nothing
of the kind; `PWCOND/` is a Landauer transmission of a different geometry, two
semi-infinite crystalline leads, one conductance per energy, no tip and so no
momentum resolution. Elk's task list has no vertical junction at all, and its
Fermi-surface tasks (100/101, `fermisurf.f90`) write the bands for a plotting
program rather than weighting them by anything. The one other implementation
known is elkpy's Elk patch (task 9007), which is not stock Elk; it is what the
NbSe2 numbers here are checked against, and the two agree on the contraction
independently.

**18. Electron-phonon coupling, Elk (✓).** Elk's tasks 240 and 241 (`ephcouple.f90`)
compute the matrix elements and the linewidth, so the quantity is there, but the
linewidth is not the same sum as `ph.x`'s. `ephcouple.f90:139-146` puts the first
state at the Fermi level, `sdelta((evalsv(ist,jkq)-efermi)/swidth)`, and keeps the
phonon frequency in the second, `sdelta((wphq(i,iq)+evalsv(jst,jk)-evalsv(ist,jkq))/swidth)`,
which is $\delta(\omega_{\mathbf q\nu} + \varepsilon_{n\mathbf k} - \varepsilon_{m\mathbf k+\mathbf q})$.
`PHonon/PH/elphon.f90:1296-1302` weights by `w0gauss((ef1 - et(ibnd,ikk))/degauss1)`
times `w0gauss((ef1 - et(jbnd,ikq))/degauss1)`, both states at $E_F$ and no phonon
frequency, and that is the double-delta form this code computes and is checked
against. The two agree in the limit $\omega_{\mathbf q\nu} \to 0$ and differ by
the phonon energy against the smearing otherwise. `PLAN.md` P132.

**19. Real-time response to a laser pulse, Elk (✓).** Elk propagates in time
(tasks 460 to 463, `tddft.f90`) with the field coupled linearly in a basis of
ground-state bands and the potential updated at every step, and transforms the
current it writes into a dielectric function (tasks 480 and 481,
`dielectric_tdrt.f90`). That is the current a harmonic spectrum is read from, and
no task reads the harmonics off, so the high-harmonic spectrum is the part Elk
does not have. `TDDFPT/` in Quantum ESPRESSO (`lr_main.f90`) is the
Liouville-Lanczos route to a linear spectrum and propagates nothing in time, so
`pw.x` and its tools have no real-time response at all. `PLAN.md` P134 to P137.

**20. An electric field across a slab, Elk (✓).** Elk's `efieldc`
(`potefield.f90`, called from `potcoul.f90`) adds `-E . (r - r_c)` to the Coulomb
potential, measured from the centre of the cell and clamped at a distance
`dmaxefc` from it. It is a linear ramp cut off in the vacuum, not the saw-tooth of
`pw.x`, and Elk has no dipole correction. `PLAN.md` P144.

**21. Quantum metric, QE blank.** Nothing in `PW/src`, `PP/src`, `PHonon`,
`LR_Modules` or `Modules` computes the quantum metric or the localization tensor
(searched for "quantum metric", "geometric tensor", "Fubini" and "qgt"). The
nearest routine is `compute_density_k` in `PW/src/exx.f90`, which gives a
log-form spread of one orbital pair for the SCDM localization
(`loc_scdm_k.f90`), and that is not the second-moment tensor. The bundled
`external/wannier90` computes the gauge-invariant spread $\Omega_I$ in
`wann_omega` (`src/wannierise.F90`) and prints it as "Omega I" in the `.wout`,
but Wannier90 is a separate code that QE reaches through `pw2wannier90.x`. Elk
has none of the three, and gets $\Omega_I$ only through an installed Wannier90
(`setupw90.f90`, `writew90.f90`).

**22. Maximally localized Wannier functions, QE (✓) and Elk (✓).** Both codes
have the interface and neither minimises the spread itself. In QE,
`PP/src/pw2wannier90.f90` computes $M_{mn}(\mathbf k,\mathbf b)$, $A_{mn}(\mathbf k)$
and the eigenvalues, and the minimisation is Wannier90, shipped in
`external/wannier90` and called either as `wannier90.x` or, with `__WANLIB`, as
the library inside `pw2wannier90.x` (its `wannier_run` call). Elk's task 550
(`writew90.f90`) writes the `.win`, `.eig`, `.amn`, `.mmn` and `.spn` files and
calls only `wannier_setup`; no Elk routine calls `wannier_run`. The other files
in `PP/src` named `wannier_*.f90` and `poormanwannier.f90` build a Hamiltonian on
projected orbitals and do not minimise a spread. The engine here is a port of
Wannier90 3.1.0 (the user's `wannierpy`), and `pw2wannier90.f90` is what the
overlaps and the trial orbitals were transcribed from. The automatic set
(`projections="auto"`) is in neither code as one call. `pw2wannier90.f90` writes the
projections on the orthonormal atomic orbitals (`atom_proj`, `atom_proj_ortho`,
`atom_proj_exclude`), and Wannier90 3.1.0 has no projectability window, so the choice
of the kept and left-out states by projectability (Qiao, Pizzi and Marzari) is done
outside both, in the AiiDA workflows of the paper. The SCDM projections
(`projections="scdm"`) are `compute_amn_with_scdm` in `pw2wannier90.f90`
(`scdm_proj`, `scdm_entanglement`, `scdm_mu`, `scdm_sigma`), and this code transcribes
that routine. The choice of `scdm_mu` and `scdm_sigma` from an erfc fit of the
projectability (Vitale and coworkers) is in neither code: it is done in the AiiDA
workflows of that paper. Elk has no SCDM (no `ZGEQP3` call in its source).

**23. Wannier functions with the symmetry of the crystal, QE (✓), not Elk.** In QE,
`compute_dmn` in `PP/src/pw2wannier90.f90` writes the `.dmn` file (`write_dmn`),
the matrices $D$ of the trial orbitals and $d$ of the Bloch states for every
operation and irreducible k-point. The constrained minimisation is Wannier90's
`site_symmetry` (`external/wannier90/src/sitesym.F90`), so the tick is in brackets
for the same reason as note 22. Elk's `writew90.f90` writes no `.dmn` file, and no
Elk routine builds these matrices. The engine here is a port of Wannier90's
`sitesym.F90` (through the user's `wannierpy`), and $D$, $d$ were transcribed from
`compute_dmn`. A frozen window with symmetry is not in Wannier90 3.1
(`disentangle.F90` stops with "in symmetry-adapted mode, frozen window not
implemented yet"), so that part, and with it the automatic set with
symmetry, has no counterpart in either code. We checked it against identities
instead: the frozen states stay in the subspace, the subspace is covariant, and
it is a stationary point of the free functional.

**24. The orbital order of a correlated shell, QE (✓) and Elk (✓).** Neither code reads an
occupation matrix in the multiplets of the site group or gives the pseudospin of a doublet. QE seeds
the eigenvalues of `ns` only (`starting_ns_eigenvalue`, read in `PW/src/input.f90` and applied in
`PW/src/ns_adj.f90`) and prints the matrix and its eigenvalues (`PW/src/write_ns.f90`); it has no seed
along an arbitrary orbital and no subgroup that keeps a seed. Elk decomposes the shell in tensor
moments (`dmtotm3`, `tm3todm`, task 400, the row above), and `findsym.f90` (lines 139-150) keeps only
the operations under which a fixed tensor moment's density matrix is invariant, which is the nearest
thing to the group of a seed. Both are partial, so both ticks are in brackets.

**25. Holding an orbital order in a collinear run, Elk (✓), not QE.** Elk's fixed tensor moments
(`ftmtype`, `tm3fix`, the penalty matrix `vmatmtftm` of strength `tauftm` added in `genvmatmt.f90`)
hold an orbital order by a penalty, but `init0.f90` (lines 239-247) stops a run without spin-orbit
coupling ("tensor moments require spin-orbit coupling enabled"), so a collinear run cannot use them.
QE has no constraint on `ns` beyond `starting_ns_eigenvalue` and `mixing_fixed_ns`. Neither code fits
a model to the energies of many states, and neither gives an onsite block on Wannier functions or
writes `_hr.dat` itself: `pw2wannier90.x` writes the matrices for `wannier90.x`, which writes it, the
only `_hr.dat` writer in QE is the Koopmans one (`KCW/src/write_hr_to_file.f90`), and Elk's
`writew90*.f90` write no `_hr.dat`. The two rows of the fit and the onsite block are blank in both.

**26. The exchange from one state, blank in both.** Neither code computes `J_ij` by the force
theorem or by any route from one state. QE 7.5 has no Liechtenstein or Green's-function exchange
(the Liechtenstein hits are its DFT+U functional, and the force-theorem switch of
`Modules/noncol.f90` is for the anisotropy); its turboMagnon (`TDDFPT/src/lr_magnons_main.f90`)
gives the transverse susceptibility and the magnons, another quantity. Elk gives `E(q)` of spin
spirals (`spinsprl`, `vqlss`), from which the exchange is fitted, and the transverse response in
tasks 330 and 331, and no task reports `J_ij`. The checks of the row are identities and the static
spin susceptibility of this code (`PLAN.md` P213).

**27. A spiral scan that walks, Elk (✓), not QE.** `pw.x` has no spin spirals. Elk's batch
mode walks a scan: with `batch` and `spinsprl`, `vqlss` holds a start and an increment
(`readinput.f90`), `batchdv.f90` adds the increment after each task, and each task 1 reads
`STATE.OUT` of the point before (`gndstate.f90`). It copies the state, with no phase, and does
not check `vqlss` on the restart. Here the state is carried with rigid atomic moments, the
transverse density turned around each atom and the site quantities by `exp(-i dq.tau)`
(`PLAN.md` P216).

**28. The frozen spiral landscape, blank in both.** Neither code has a one-iteration energy of
a spiral at another wavevector. QE's `lforcet` rotates a collinear density for the anisotropy,
and Elk's tasks 28 and 29 run a full ground state per direction. In Elk, task 1 with `maxscl 1`
at a new `vqlss` would give one iteration from a copied `STATE.OUT`, a recipe and not a task,
and without the transport (`PLAN.md` P216).

## The convergence workflows, which have no row

Six rows about getting a calculation to converge left the table when the README
was reorganised, because they are workflows rather than quantities; the README
describes them in one paragraph under "Magnetism". Their former ticks, and the
evidence under them, are kept here so that the claims are not lost.

| Former row | How to ask for it | QE | Elk |
|---|---|:-:|:-:|
| Restarting an SCF from the middle | `checkpoint_dir`, `checkpoint_every`, `max_seconds` on `run_scf` and `Calculator` | ✓ | ✓ |
| A starting magnetic texture, one direction per atom | `STARTING_MOMENTS` card, `Calculator.with_moments` | | |
| Converging a magnetic structure that is not the ground state | `constrained_magnetization = 'atomic'` with a `STARTING_MOMENTS` card | (✓) a | (✓) a |
| Holding a texture with a field instead of a penalty | `constrained_magnetization = 'atomic fsm'`, `'atomic fsm direction'` | | ✓ b |
| Continuing one run from another across a change of spin regime | `run_scf(starting_from=...)`, `System.with_spin` | (✓) c | |
| Reaching self-consistency: mixers, preconditioners, the residual solver | `run_scf(mixing_mode=...)`, `run_scf(scf_solver=...)` | (✓) d | (✓) d |

**a. Converging a magnetic structure that is not the ground state.** Both codes
hold a moment per atom and neither holds a texture the way this row means it.
QE's `constrained_magnetization = 'atomic'` (`i_cons = 1`, `add_bfield.f90`)
takes its target from `starting_magnetization` and `angle1`/`angle2`, which are
per species, so a 120-degree Néel state on one species has one target for all
three sites and cannot be stated. Elk's `fsmtype = 2`/`3` does fix
`mommtfix(:, ia, is)` per atom (`bfieldfsm.f90:32-73`) and is a feedback field
rather than a penalty, so it converges to a genuine stationary point where a
penalty leaves a residual; that is the better mechanism, and it is implemented
here as `'atomic fsm'` (entry b).

**b. Holding a texture with a field instead of a penalty.** Measured against Elk
on the same cell, and it wins on a robust magnet. Two iron moments at 90 degrees
without spin-orbit coupling (`tests/data/qe/fe2-canted-nosoc.in`):
`'atomic fsm'` converges in 46 iterations with the pair at 90.002 degrees and
both lengths on target, where the vector penalty holds 89.2 degrees in 76 and
Elk's own `fsmtype = -2` holds the direction in 55 loops. It needs Elk's three
choices: the moment read off the output density, Elk's history-free mixer
(`mixing_mode = 'adaptive'`, `mixing_beta = 0.05`), which is warned about when
absent, and Elk's gain in this code's units (0.02 Ry per $\mu_B$, the default).
The earlier verdict that it does not converge was measured on a hydrogen pair
that is barely magnetic unconstrained and with the first two choices wrong.
`PLAN.md` P108.

**c. Continuing one run from another.** `startingpot = 'file'` reads a density
across a change of `nspin`, but zero-fills the missing components, so a magnetic
run started that way converges back to the unpolarized answer.

**d. Reaching self-consistency.** Both codes have mixing and preconditioning, and
Elk additionally has the adaptive scheme (`mixtype = 1`, `src/mixadapt.f90`)
where `pw.x` has no adaptive mode at all; the residual solver, which is what
reaches the extra solutions, is in neither.
