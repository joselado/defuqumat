# The memory inventory of `Calculator.get_*`

The first part of Phase 4 of `plans/memory-management.md`, written 2026-12-01 on branch
`memory-inventory` from master `544d5397`. We will now see, for every public `get_*` of the
facade, what the step holds at its peak, which entry point it delegates to, whether it walks the
k axis or holds every k-point at once, which size line covers it, and which open item it belongs
to. Then the routes that hold a whole set are ranked by bytes on one reference cell. No route was
changed and no estimate was written. The registry that the test reads is
`defuqumat/memory.py` (`SIZED_GET`, `UNSIZED_GET`), and the test is
`tests/unit/test_memory_registry.py`.

**How it was read.** Two readers (Opus, read-only, no code run) took half of the 83 methods
each, with `file:line` for every claim. The routes ranked first were then read again by hand:
the KPM conductivity's tangents (`kpm/conductivity.py:167-201`, `:843`), the Raman gate
(`response/nonlinear.py:507-510`, `response/efield.py:545-632`), the walked response stores
(`response/chunked.py:237-238`, `chunked_phonon.py:137-140`, `chunked_strain.py:93-96`), the
Wannier solve (`workflows/topology.py:412`), the band slice of the sum-over-states workflows
(`workflows/conductivity.py:151-167`), the velocity tangents (`response/velocity.py:772`), the
piezoelectric result (`response/piezo.py:1748-1760`), the exchange's two kept sets
(`workflows/exchange.py:876-881`) and the gate of the k walk (`forces/chunked.py:90-146`).
Everything else in the table is the readers' reading, with the line they cite.

## The count, and what "sized" means

There are **83** public `get_*` methods on `Calculator` at this commit. **4 are sized and 79
are not.** The acceptance number of Phase 4 is the 79. The test constant
`UNSIZED_CEILING = 79` must equal the count: a rise fails, and a fall fails until the constant
is lowered, so a landing cannot leave slack for a new unsized method.

A method counts as sized only when its peak **is** the step that `memory.check_step` sizes
before it starts, with `memory.step_estimate`: the SCF at the start of `run_scf`
(`scf/driver.py:9761`), or a fixed-density solve at the start of `fixed_density_states`
(`workflows/nscf.py:254`) whose caller forms nothing larger after it. And its entry point takes
`memory_check`, so the caller's switch reaches the check. The four are `get_scf`, `get_bands`,
`get_nscf` and `get_dos`. `get_dos` forms its DOS after the solve in energy blocks
(`SMEARING_CHUNK_BYTES` = 16 MiB, `ENERGY_CHUNK` = 32 for the tetrahedra), which is small beside
the solve.

About thirty other methods pass through `check_step` too, because they call
`fixed_density_states` or `run_scf`. They are not counted as sized. Each forms something after
the checked step that no line counts (a projection table, a response's stores, a tape, a band
slice, a chi_0), or keeps a second set beside it. Five of them have the checked solve as their
whole peak and miss only the keyword: `get_qpi_bands` and `get_tunnelling_states`
(`whole_grid_states`), `get_nesting` (`run_nesting`), `get_first_order_soc`
(`frozen_expectation`) and `get_spiral_spin_orbit_energy`. Forwarding `memory_check` through
those five entry points is the cheapest next landing. They are candidates, not yet sized: the
gamma unfold of `whole_grid_states` (`transport.py:897`) and the extra `Calculation`s of
`get_nesting` and `get_first_order_soc` were not checked against the criterion.

## Conventions of the table

- `S` is one state set, `(nspin, nk, nbnd, npwx npol)` complex, and `O` the same at `nocc` bands.
- "CPU" is the default on a CPU: `memory_mode = 'memory'`, `k_batch = 1`, `band_batch = 1`,
  `wfc_store = 'device'` (`batching.py:483`, `:511-514`). "card" is memory mode on an
  accelerator where the SCF's store streams to host memory.
- Two gates decide a walk, and they differ on a CPU:
  - The fixed-density solve walks only where the store is `stream` (`nscf.py:312`). On a CPU
    the store is always `device`, so `calculation.diagonalize` returns `S` for the whole k-set
    (`nscf.py:323`) even when the caller keeps nothing. Phase 1 (branch `bands-robust`) changes
    this, and it is not merged.
  - The forces, the stress and the response use `walks_chunks` (`forces/chunked.py:90`). It
    walks on a CPU in memory mode whenever `k_batch < nk` (`:144-146`), and not in speed mode,
    not for a spiral on a device store (`:137-142`). A walked response still keeps its
    per-perturbation stores for every k-point in host memory (`response/chunked.py:237-238`),
    which on a CPU is the same RAM. So on a CPU the walk removes the per-k temporaries and the
    tape, and not the stores.
- "checked" says whether the step passes `check_step`. Only two sites call it.
- "lines" is the size line that covers the peak. `force_memory.py`, `stress_memory.py` and
  `torque_tape.py` under `tools/gpu/` are compile-only probes. `response_memory.py` is a card
  measurement by stage. None of them is a size function a step can call.

## The ranking of the routes that hold a whole set

The reference cell is `calculations/nbse2-fermi-surface/nbse2.in` with `tests/data/pseudo`
(1H-NbSe2, norm-conserving SG15, `ecutwfc = 60`). `Calculator.estimate()` gives it in 0.39 s:
`nat = 3`, `nk = 43` (the wedge of the 12x12x1 grid, 144 points in full), `nbnd = 24`,
`npwx = 9804`, `nkb = 54`, `ngm = 78041`, a 36x36x180 grid, `nspin = npol = 1`, and a peak of
546 MB. We take `nocc = 13` (25 electrons) as a shape. The SG15 files carry no atomic orbitals
(`number_of_wfc="0"`), so the routes that project on them refuse or skip this exact cell; their
rows are evaluated at `natw = 18` (Nb 4s 4p 4d 5s, Se 4s 4p), a stated assumption.
With `zc = 16` B, one set is `S = 43 x 24 x 9804 x 16 = 161.9 MB` and `O = 43 x 13 x 9804 x 16
= 87.7 MB`.

The bytes are what the route holds beyond the cached ground state, on a CPU at the default
dials, from the shapes alone. A tape has no formula from shapes and is "not determined", which
needs a `memory_analysis()`.

| rank | method | what is held | formula | bytes |
|---|---|---|---|---|
| 1 | `get_kpm_conductivity` | the projector table of the whole grid and one jvp tangent of it per direction | `(1 + ndir) nk_g npwx nkb zc`, `ndir = 3`, `nk_g = 144`: a wedge is moved to the whole grid (`kpm/conductivity.py:787`); 1.46 GB on the 43-point wedge | 4.88 GB |
| 2 | `get_raman_tensors` | refined states (a copy of the store on the walk, `electrostriction.py:368`), the field's 6 sets, the displacements' 6 nat sets | `S + (6 + 6 nat) O` | 2.27 GB |
| 2 | `get_vibrational_spectrum` | the Raman peak with the displacement response kept; on the whole route (a spinor, speed mode) a second refined set, `2 S + (6 + 6 nat) O` = 2.43 GB | `S + (6 + 6 nat) O` | 2.27 GB |
| 4 | `get_electrostriction` | refined states, the field's 6 sets, the strain response's 12 sets, then the elastic tape | `S + 18 O`, plus a tape not determined | 1.74 GB |
| 4 | `get_phonons_at_q` | the states at k+q and 6 nat sets at k+q (`get_electron_phonon` the same, plus `g` of 3.6 MB) | `S + 6 nat O` | 1.74 GB |
| 6 | `get_phonons` | bare and first-order states of 3 nat displacements | `6 nat O` | 1.58 GB |
| 7 | `get_exchange` | two Wannier solves, one per channel, both kept | `2 nk_g (nbnd + 4) npwx zc` | 1.26 GB |
| 8 | `get_strain_response` | 6 bare and 6 first-order sets (the whole route's bare is `S`-shaped: 1.50 GB) | `12 O` | 1.05 GB |
| 9 | `get_kpm_pdos` | the atomic orbitals of the whole grid and their `S^(-1/2)` images | `2 nk_g natw npwx zc`, on the whole grid (`kpm/traces.py:291`) | 813 MB |
| 10 | `get_piezoelectric_tensor` | refined states and the field's 6 sets, kept on the result | `S + 6 O` | 688 MB |
| 11 | `get_wannier` | the states of the whole mesh at `nbnd + 4` | `nk_g (nbnd + 4) npwx zc` | 632 MB |
| 12 | `get_orbital_magnetization` | the states of the volume mesh, with the Hamiltonians kept | `nk_g nbnd npwx zc`, plus the Hamiltonians | 542 MB |
| 12 | `get_ultracell` (3x3x1) | the folded states of `nk0 N = 16 x 9` points, put on the device whole | `nk0 N nbnd npwx zc` | 542 MB |
| 14 | `get_dielectric_tensor` | bare and first-order states of 3 fields | `6 O` | 526 MB |
| 15 | `get_band_velocities` | the states and two tangents of their shape per direction | `3 S` | 486 MB |
| 16 | `get_optical_conductivity`, `get_shift_current`, `get_shg`, `get_quantum_metric` (kubo) | the solve at `nbnd + 1` and a band slice of it, a second set | `nk (2 nbnd + 1) npwx zc` | 331 MB |
| 20 | `get_berry_curvature` (and `get_chern`) | the occupied states of the 12x12 plane | `n1 n2 nocc npwx zc` | 294 MB |
| 21 | `get_absorption` | the solve at `3 nocc` bands, then chi_0 | `nk 3 nocc npwx zc`, plus `(nw, nm, nm)` | 263 MB |
| 22 | `get_kpm_dos` (control variate) | the atomic orbitals of every k | `nk natw npwx zc` | 121 MB |

The four sized methods hold `S` or less on this cell (162 MB), and so do `get_pdos`,
`get_band_projections`, `get_stm` and the other kept-states routes before their projections.
`get_elastic_constants` holds the strain response (1.05 GB) and a forward-over-reverse tape
that is not determined. `get_forces`, `get_stress`, `get_relax` and the spiral gradients are
tapes, walked on a CPU in memory mode and whole in speed mode, and are not ranked.
`get_hubbard_u` holds two supercell ground states and does not run on this cell.

What the ranking says. The largest object on this cell is not a set of states. It is the KPM
conductivity's projector table for the whole grid and its three tangents, `(nk, npwx, nkb)`
each, at 4.9 GB, and nothing sizes or walks it. Next come the response stores, which the walk
of `GPU-MEMORY-NEXT.md` item 2 keeps whole on a CPU, at `6 nat O` for a phonon. A spinor Raman
tensor takes the whole-k route by rule, with `ndim` doubled, which is the exit 137 at 6 GB on
record (`OPEN.md` Part XXXIV item 2).

## The table

One row per method, in the order of `calculator.py`. The entry point is the function the facade
calls. Line numbers are at `544d5397`.

| method | entry point | holds at peak | CPU | card | checked, lines | open item |
|---|---|---|---|---|---|---|
| `get_scf` | `scf/driver.py:9249` `run_scf` | `S`, the per-k tables, the Davidson buffer, the mixer history; with `tstress` the stress tape after the loop (`driver.py:12488`) | stacks the store, Davidson walks k | streams the store | yes, `driver.py:9761`; `step_estimate`. **SIZED** | MEMORY-AUDIT A15 (`scf/density.py:131`), D2 (`sizing.py:639-642`), D7 |
| `get_elk_seed` | `io/elk_density.py:580` | one dense grid in host numpy | no k axis | same | no; none (small) | none |
| `get_qe_seed` | `io/qe_density.py:533` | dense grids, `tau`, `becsum`, `ns` | no k axis | same | no; none (small) | none |
| `get_bands` | `workflows/bands.py:233` `run_bands` | energies kept; `S` of the path transient (`nscf.py:323`) | stacks, `kset_blocks` is `None` (`nscf.py:608`) | walks blocks of the path (`bands.py:297-315`), `stream_eigenvalues` | yes, `nscf.py:254`, `keep_states=False`; `step_estimate`. **SIZED** | item 1 and item 6 (path) done on a card; Phase 1 on a CPU |
| `get_nscf` | `workflows/nscf.py:717` `run_nscf` | energies and occupations; `S` transient | stacks | `stream_eigenvalues`, whole per-k tables | yes, `keep_states=False`; `step_estimate`. **SIZED** | item 6, a dense mesh in blocks, open |
| `get_dos` | `workflows/dos.py:418` `run_dos` | `run_nscf`'s solve, then the DOS in energy blocks | stacks in the solve | `stream_eigenvalues` | yes, `keep_states=False`; `step_estimate`. **SIZED** | item 6, open |
| `get_kpm_dos` | `kpm/dos.py:585` | per-k Hamiltonians, `S^(-1/2)` tables on US/PAW (`kpm/overlap.py:69-75`), moments `(nk, n_random, N)`, with the variate the orbitals `(nk, natw, ndim)` (`kpm/dos.py:878`) | walks k with `map_k`; orbitals and moments stacked | same | no; none | not filed; the shape of OPEN Part XXIII item 17 |
| `get_kpm_pdos` | `kpm/traces.py:248` | orbitals of the whole grid `(nk_g, natw, ndim)` and their `S^(-1/2)` images (`traces.py:296`, `:301`) | recursion walks with `map_k`; orbitals stacked | same | no; none | not filed; the shape of item 17 |
| `get_kpm_ldos` | `kpm/traces.py:515` | point vectors `(nk_g, npoints npol, ndim)` (`traces.py:543`), moments | walks; start vectors stacked | same | no; none | none |
| `get_kpm_unfolded` | `kpm/traces.py:614` | moments `(nk, width, N)` (`traces.py:689`), per-k start blocks | walks; moments stacked | same | no; none | none |
| `get_kpm_conductivity` | `kpm/conductivity.py:700` | the projector table of the whole grid `(nk_g, npwx, nkb)` from one `at_kcart` and a jvp tangent per direction (`conductivity.py:167-201`, `:843`); with the variate the orbitals (`:415`) | moments walk with `sum_k`; table and tangents stacked | same, moment chunk capped at `MOMENT_BUDGET` (`:242`) | no; none | not filed; the conductivity form of MEMORY-AUDIT A14's tail |
| `get_pdos` | `workflows/pdos.py:990` `run_pdos` | kept `S` (the SCF's, or a re-solve with `keep_states=True`, `pdos.py:1070`), orbitals in 16 MiB blocks (`projections.py:70`, `:756-766`), the table `(nspin, nk, nproj, nbnd)` (`projections.py:788`) | stacks the states, walks the projection | `stream_states`, rows to the device per block (`projections.py:769-770`) | the re-solve only; `step_estimate` for it, nothing for orbitals or table | item 6: the orbitals' `i^l` (`pseudo/atomic.py:216`) and a dense mesh in blocks, open; OPEN XXIII item 24 done here |
| `get_band_projections` | `workflows/pdos.py:1175` | kept `S` of the path, orbital blocks, weights `(nspin, nk_path, nproj, nbnd)` | stacks | `stream_states`; the path is not blocked | yes, `keep_states=True`; the projection is not | item 6, the path blocking done for `run_bands` only |
| `get_forces` | `forces/autodiff.py:28` | the reverse tape of the frozen energy over the k axis (`autodiff.py:51-58`), or one chunk's per pass (`forces/chunked.py:331-357`) | walks (`autodiff.py:35-37`); whole in speed mode, at `nk = 1`, for a spiral, and with `lelfield` | walks a host store; whole when `'fit'` keeps the mesh on the device | the SCF only; `tools/gpu/force_memory.py` | item 3 done; item 17 open (`forces/energy.py:122-123` lacks `wfcU` and the symmetry maps); MEMORY-AUDIT C5 |
| `get_stress` | `stress/autodiff.py:46` | the SCF's stress if computed, else the reverse tape of the strained energy; `terms=True` is a whole `jacfwd` (`autodiff.py:65-72`) | walks (`autodiff.py:53`); whole in speed mode and with `terms` | as the force | the SCF only; `tools/gpu/stress_memory.py` | items 3, 13 done; item 17 open; C5 |
| `get_relax` | `workflows/relax.py:444`, `vc_relax.py:191` | an SCF per step, then the force tape, and the stress tape in a vc-relax | the SCF stacks, the force walks | streams, walks | each SCF; the tapes are not; probes as above | MEMORY-AUDIT A2, A3 done (`relax.py:769`, `vc_relax.py:420`); C5 |
| `get_band_velocities` | `response/velocity.py:853` | `S` and per direction two tangents of its shape (`velocity.py:772`), stacked by `map_k` (`:819-830`) | stacks | a streamed store crosses whole (`velocity.py:172`) | with `kpoints=` the solve (`keep_states=True`); the tangents are not | MEMORY-AUDIT A14's tail open; item 20 open on the `kpoints` route (`velocity.py:928-934`); item 4 open (`velocity.py:172`) |
| `get_effective_mass` | `response/effmass.py:266` | the velocity route on its stencil (13 points with Richardson), or energies on 49 points | stacks | streams, then uploads whole | yes, the stencil's solve; the tangents are not | A14's tail; item 20 open (`effmass.py:447-450`, `:560-567`) |
| `get_angular_momenta` | `projwfc/angular_momentum.py:242` | coefficients `(nk, nbnd, natomwfc)` per spin in host arrays (`:515-517`), one k-block of projectors | walks k-blocks of 16 MiB on `at_rows` (`:413-423`); whole in speed mode | walks | the SCF only; none | OPEN XXIII item 17 done (`:413-414`) |
| `get_dielectric_tensor` | `response/efield.py:285` | bare and first-order `3 x O` each, commutators on US/PAW, projector velocities `3 x (nk, npwx, nkb)` for Z* on US/PAW (`efield.py:691-693`) | walks (`efield.py:593-594`), stores whole in host RAM (`chunked.py:237-238`); whole in speed mode | walks always (`efield.py:609-610`) | the SCF only; `tools/gpu/response_memory.py` (card) | item 2 done; MEMORY-AUDIT D6 open |
| `get_born_charges` | alias of `get_dielectric_tensor(born_charges=True)` | the same | | | | |
| `get_phonons` | `response/phonon.py:307` (`method='finite'`: `workflows/finite_phonons.py`) | bare and first-order `(3 nat) x O` each (`chunked_phonon.py:137-140`) | walks with stores whole; whole-k for a sawtooth, `nspin = 2`, an overlap metal, a symmetrised subset, an unmagnetised spinor (`phonon.py:2443-2467`), silently | walks; the whole-k regimes `jnp.asarray` the store (`phonon.py:513`) | the SCF only (`'finite'`: every displaced SCF); `response_memory.py` | item 2 done; the spinor walk open (OPEN XXXIV item 2); D6 |
| `get_phonons_at_q` | `response/phononq.py:1911` | the states at k+q (`phononq.py:181-182`, unchecked) and `(3 nat)` bare and first-order sets at k+q | walks; whole-k for `nspin = 2` or a metal at `q = 0` (`:1983-1985`) | walks | the SCF only; `response_memory.py` | item 2 done; D6 |
| `get_electron_phonon` | `response/elph.py:273` | `get_phonons_at_q`'s internals kept, then `g` of `(nat, 3, nspin, nk, nbnd, nbnd)` (`elph.py:124-150`) | walks | walks | the SCF only; none | D6 |
| `get_raman_tensors` | `response/nonlinear.py` (gate `:507-510`) | refined `S` (`electrostriction.py:372`, unchecked), field `6 O`, displacements `6 nat O` | walks with stores whole; **every spinor whole-k, silently on a CPU** | walks; a spinor warns and puts the store on the device | the SCF only; `response_memory.py` | OPEN XXXIV item 2 open (no `qq_so` in `chunked_phonon.py`); D6 |
| `get_vibrational_spectrum` | `response/spectra.py` | Raman's peak with the displacement response kept, a second refined `S` on the whole route (`spectra.py:687`) | as Raman | as Raman | the SCF only; `response_memory.py` | as Raman; D6 |
| `get_strain_response` | `response/strain.py` | 6 bare (`S`-shaped on the whole route) and 6 first-order sets (`chunked_strain.py:93-96`), cached on the facade | walks; a metal whole-k (`strain.py:379-389`) | walks; a metal `jnp.asarray` | the SCF only; `response_memory.py` | items 2, 13 done; D6 |
| `get_elastic_constants` | `response/elastic.py` | the cached strain response and a forward-over-reverse tape (`elastic.py:301`, `:316`) | walks; US/PAW and metals whole-k (`elastic.py:483-494`) | walks; US/PAW `jnp.asarray` (`elastic.py:254`) | the SCF only; `response_memory.py` | item 16 not determined; D6 |
| `get_piezoelectric_tensor` | `response/piezo.py` (gate `:1748-1750`) | refined `S`, field `6 O`, kept after the call as `PiezoelectricTensor.dielectric` with its internals (`piezo.py:1756-1760`) | walks (`autodiff`); `zstar_eu` whole-k | walks | the SCF only; `response_memory.py` | item 2 done; D6; the kept internals are in no list |
| `get_piezoelectric_kmesh_ladder` | `workflows/piezo_ladder.py:143` | per rung an SCF, then the piezoelectric peak; every rung's tensor kept with its internals (`piezo_ladder.py:240`) | as above per rung | same | each rung's SCF; none | D6 |
| `get_electrostriction` | `response/electrostriction.py` (route `:1141-1160`) | refined `S`, field `6 O`, strain `12 O`, the third derivative and the `C_ijkl` tape | walks; whole-k for every spinor, a metal, and `elastic=True` on US/PAW (`:1146-1158`) | walks; whole-k cases on the device | the SCF only; `response_memory.py` | OPEN XXXIV item 1 avoided by whole-k; D6 |
| `get_absorption` | `workflows/tddft.py:145` | `S` at `3 nocc` bands (`tddft.py:294-298`), chi_0 `(nw, nm, nm)`, with `static_residual` a field response on the occupied slice (`tddft.py:404-407`) | the solve stacks; chi_0 walks (`chi0.py:798`) | `stream_states`, `store_rows` (`chi0.py:780`) | the solve (`keep_states=True`); `step_estimate` for it | OPEN XXIII item 24 done; item 12 budgeted; D6 |
| `get_optical_conductivity` | `workflows/conductivity.py:38` | `S` at `nbnd + 1` and its band slice, a second set on a device store (`conductivity.py:167`) | the solve stacks; the sum walks | the slice is a view of the host store | the solve; the slice is not | item 20, OPEN XXIII item 24 done |
| `get_hubbard_u` | `workflows/hubbard_u.py:642` | the supercell's ground state and its `Calculation` beside each perturbed SCF (`hubbard_u.py:690-745`) | as `get_scf`, per run | same | each SCF, without the held ground state; none | none filed |
| `get_quantum_metric` | `workflows/geometry.py:50` | kubo: `S` at `nbnd + 1` and its slice (`geometry.py:132`); overlap: `DFTSource.states` on a whole mesh (`geometry.py:180-181`) | kubo: solve stacks, sum walks; overlap: stacks | kubo: streams; overlap: stacks | kubo: the solve; overlap: none | item 5 not reached by the overlap route |
| `get_wannier` | `workflows/wannier.py:376` | `S` of its own full mesh at `nbnd + 4` from one `diagonalize` (`topology.py:412`), `vkb` on US/PAW with `keep_projectors`, `mmn` `(nb, nb, nntot, nk)` | stacks | stacks: `DFTSource.states` has no stream | no; none | item 5 did not reach this caller |
| `get_exchange` | `workflows/exchange.py:829` | two `run_wannier` sets kept (`exchange.py:876-881`), the first alive while the second solves | stacks twice | same | no; none | none filed |
| `get_landau_levels` | `_landau_levels`, `calculator.py:4025` | Peierls: `get_wannier`'s peak, then host matrices per kappa (`magnetic/peierls.py:376-410`); ultracell: `S` of its own folded set (`landau_ultracell.py:437`, `:453`) | Peierls host loop; ultracell stacks | same | no; none | none |
| `get_magnetic_bands` | `workflows/magnetic_bands.py:146` (`fold.run_magnetic_scf` with `scf=True`) | one k-point's Davidson at `ndim = q prod(grid)`; with `chern` or `keep_states` `(nk, nbnd, ndim)` in host numpy (`magnetic_bands.py:253`) | Python loop over k | same | its own gate, `blochgrid.estimate_bytes` and `MEMORY_LIMIT = 26e9` (`blochgrid.py:112`) | none |
| `get_magnetizability` | `magnetic/fold.py:460` | one route-P SCF per flux, `(nrep, nsolve, ndim)` in host memory (`fold.py:313-326`) | Python loop over k | same | its own gate (`fold.py:291-293`) | none |
| `get_structure_factors` | `workflows/sfac.py:61` | one dense-grid density and its transform; with `window` a sum over the SCF's states (`sfac.py:243`) | no k axis, or the `sum_band` walk | `Calculation.density` streams (`driver.py:6425`) | no; none | item 4 done here; item 20 with `window` (`sfac.py:242`) |
| `get_stm` | `workflows/stm.py:70` | kept `S` (the SCF's or a re-solve, `stm.py:194`), one tunnelling density `(nspin_mag, n1, n2, n3)` (`stm.py:221`) | the solve stacks; the density walks | streams | a re-solve only; `step_estimate` for it | item 4 done; A15 (`density.py:131`) |
| `get_sts` | `workflows/stm.py:280` | kept `S`, weights `(nE, nspin, nk, nbnd)`, the total `(nspin_mag, nE, npoints)` (`stm.py:519-541`) | Python loop over k on the stacked store | one row at a time from the host store | a re-solve only | none |
| `get_qpi` | `workflows/qpi.py:54` | kept `S`, tip samples `(nk, nwindow, m1 m2)` (`qpi.py:253`), maps `(nspin, nE, nr, m1 m2)` (`qpi.py:258`) | Python loop over k, samples stacked | same | a re-solve only | none filed |
| `get_qpi_bands` | `workflows/qpi.py:381` via `transport.whole_grid_states` | kept `S` (`transport.py:879`) | stacks | `stream_states` | yes, `keep_states=True`; its whole peak, but no `memory_check` | item 6, open |
| `get_tunnelling_states` | `workflows/transport.py:832` | kept `S` | stacks | `stream_states` | yes; its whole peak, but no `memory_check` | item 6, open |
| `get_vertical_transport` | `workflows/transport.py:106` | kept `S`, weights `(nspin, nE, nk, nbnd)`, per-k amplitudes in pixel blocks (`transport.py:1206`) | Python loop over k (`:1125`) | same | a re-solve only | none |
| `get_momentum_transport` | `workflows/transport.py:567` | kept `S`, Gram matrices `(nk, nbnd, nbnd)` per plane (`:1686`), `(nb, nb, nk, nbnd, nbnd)` with a tip orbital (`:1706`) | Python loop over k, Grams stacked | same | a re-solve only | none |
| `get_ultracell` | `ultracell/driver.py:1034` | the folded `S` `(blocks, nk0, N, nbnd, npol npwx)` on the device (`driver.py:1544`), per k0 an `(N nbnd)^2` matrix, all vectors kept (`:2401-2404`), cached on the facade | the solve stacks; Python loop over k0 | the solve streams, then `jnp.asarray` uploads it whole (`:1544`) | the folded solve only | OPEN XXIII item 13 second half; the upload is item 24's shape, not filed; item 20 (`driver.py:1499`) |
| `get_ultracell_stm` | `workflows/ultracell.py:73` | the cached ultracell states and one density grid | loop over k0 | same | no; none | none |
| `get_ultracell_sts` | `workflows/ultracell.py:424` | the cached states and one k0 block `N^2 nbnd npwx npol` (`ultracell/states.py:52-58`) | loop over k0 | same | no; none | none |
| `get_ultracell_transport` | `workflows/ultracell.py:249` | the cached states and per-k0 buffers | loop over k0 | same | no; none | none |
| `get_nesting` | `workflows/nesting.py:40` | energies after a solve on its own mesh, weights and one `fftn` | the solve stacks | `stream_eigenvalues` | yes, `keep_states=False`, but no `memory_check` | OPEN XXIII item 14 open: two `Calculation`s beside the facade's (`nesting.py:106`, `nscf.py:233`) |
| `get_spin_susceptibility` | `workflows/magnons.py:231` | kept `S`, transverse chi_0 `(nw, nm, nm)` (`spinchi0.py:817`) | the solve stacks, chi_0 walks | `store_rows` | the solve only | OPEN XXIII item 24 done; D6 |
| `get_magnon_dispersion` | `workflows/magnons.py:524` | kept `S` across every q, chi_0 per q | the solve stacks, chi_0 walks | `store_rows` | the one solve | item 24 done; D6 |
| `get_shift_current` | `workflows/photocurrent.py:44` | `S` at `nbnd + 1` and its slice (`photocurrent.py:150`) | the solve stacks, the sum walks | view slice, `store_rows` | the solve only | item 24, item 20 done |
| `get_shg` | `workflows/shg.py:48` | `S` at `nbnd + 1` and its slice (`shg.py:151`) | the solve stacks, the sum walks | view slice | the solve only | item 24, item 20 done |
| `get_realtime` | `workflows/realtime.py:354` | `S` copied to the host (`realtime.py:298`); frozen: per chunk Taylor terms and `vkb` at `k + kappa`; `'hartree'`/`'hxc'`: the whole set on the device (`selfconsistent.py:406`) | frozen walks k chunks (`propagate.py:1014`); self-consistent stacks | same | the solve only | D6 |
| `get_realtime_dielectric` | `workflows/realtime.py:420` | as `get_realtime`, or a first-order tower per chunk (`orders.py:249`) | as `get_realtime` | same | the solve only | D6 |
| `get_hhg` | `workflows/realtime.py:482` | as `get_realtime`, plus a spectrum | as `get_realtime` | same | the solve only | D6 |
| `get_harmonic_orders` | `workflows/realtime.py:542` | `S` on the host, per chunk `2^order` copies of the chunk's states in nested `jvp` | walks k chunks (`orders.py:246-249`) | same | the solve only | D6 |
| `get_third_harmonic` | `workflows/realtime.py:672` | two order-3 runs, the first kept while the second solves (`realtime.py:700-704`) | walks | same | both solves only | D6 |
| `get_nonlinear_spectrum` | `workflows/realtime.py:799` | every computed band on the host (`realtime.py:845`), the hierarchy per chunk; block shapes not determined | walks k chunks (`hierarchy.py:587`, `:886`) | same | the solve only | D6 |
| `get_berry_curvature` | `workflows/topology.py:591`, `invariants.py:120` | the states of the whole plane `(n1 n2, nocc, ndim)` (`invariants.py:171`); with `kubo` every band and the velocity operator | stacks: `DFTSource.streams` is false on a CPU (`topology.py:216-227`) | column by column (`invariants.py:181-210`) | no; none | item 5 done on a card |
| `get_orbital_magnetization` | `workflows/orbital_magnetization.py:56` | the states of the volume mesh with the Hamiltonians | stacks (`orbital_magnetization.py:156-161`) | five planes resident | no; none | item 5 done on a card |
| `get_polarization` | `workflows/polarization.py:62` | one string's states | Python loop over strings (`polarization.py:181`) | same | no; none | item 20 open: its own `Calculation` (`polarization.py:151`, `topology.py:201`) |
| `get_magnetoelectric_tensor` | `response/magnetoelectric.py:110` | one SCF at a time (six), the previous kept as the seed with `chain`, then three Berry-phase runs | each SCF as `run_scf`; strings one at a time | same | each SCF; the strings are not | none filed |
| `get_chern` | alias of `get_berry_curvature(...).chern_number` | the same | | | | |
| `get_anisotropy` | `workflows/anisotropy.py:1031` | per direction a solve with `keep_states=projected`; with `projected=True` atomic spinors of every k (`anisotropy.py:1121-1126`) | stacks; the projection loops over k | streams | each direction's solve | item 6 open (`anisotropy.py:1121-1126`) |
| `get_relaxed_anisotropy` | `workflows/anisotropy.py:2761` | a constrained SCF per direction beside the facade's cached ground state | as `run_scf` | same | each SCF | none filed |
| `get_exchange_torque` | `scf/spin_torque.py:155` | `v_of_rho` on the dense grid (`spin_torque.py:232-240`) | no k axis | same | the SCF only; the dense-grid line is its order of size | none |
| `get_torque` | `workflows/anisotropy.py:1788`, `forces/torque.py:294` | kept `S`, then one `jvp` over a `sum_k` | `sum_k` inside the `jvp` | the store crosses whole (`torque.py:218`, `:259`) | the solve only; none | OPEN XXIII item 14 open (a `Calculation` per call); item 24's torque half open (`torque.py:259`) |
| `get_orientation_torque` | `workflows/anisotropy.py:2032`, `torque.py:392` | kept `S`, then three `jvp` over a `sum_k` | as above | whole upload (`torque.py:259`) | the solve only; `torque_tape.py` probe | item 14 open (`anisotropy.py:2079`); item 24's torque half open |
| `get_relaxed_orientation` | `workflows/anisotropy.py:2297` | up to 30 one-shots of the orientation torque on one `Calculation` | as above | same | each solve | item 14 done here; item 24's torque half open |
| `get_first_order_soc` | `workflows/anisotropy.py:1570` | kept `S`, then a sum over k chunks (`anisotropy.py:1673-1683`) | the solve stacks | streams | yes; its whole peak, but no `memory_check` | OPEN XXIII item 14 open (`anisotropy.py:1656-1658`) |
| `get_force_theorem` | `workflows/anisotropy.py:759` | as `get_anisotropy` | stacks | streams | the solve; not the projection | item 14 open (`anisotropy.py:840-843`); item 6 open |
| `get_z2` | `workflows/topology.py:661` | one Wilson loop's states `(nloop, nocc, ndim)`; parity 4 points with `vkb` | walks loop by loop (`invariants.py:313-323`) | same | no; none | none |
| `get_z2_3d` | `workflows/topology.py:709` | one loop's states over six planes | walks | same | no; none | none |
| `get_spiral_scan` | `workflows/spiral.py:281` | an SCF per q; with `gradients` the `dE/dq` tape (`spiral.py:426`); with `keep_results` every result | the SCF stacks; the gradient walks at `k_batch = 1` (`forces/spiral.py:664-677`) | streams | each SCF, sized on the unshifted list | MEMORY-AUDIT D2 open (`sizing.py:639-642`); C6 unmeasured |
| `get_frozen_spiral_landscape` | `workflows/spiral.py:530` | a one-iteration SCF per q beside the cached ground state | as `run_scf` | same | each SCF (D2) | D2, C6 |
| `get_spiral_relaxation` | `workflows/spiral.py:955` | an SCF per step, then the `dE/dq` tape | the tape walks | walks | each SCF; no line for the tape | D2, C6 |
| `get_relaxed_sublattice_angle` | `workflows/sublattice.py:99` | a constrained SCF per step, the previous result kept as its seed (`sublattice.py:161`, `:190`) | as `run_scf` | same | each SCF; the seed is not in it | none filed |
| `get_spiral_spin_orbit_energy` | `workflows/spiral_soc.py:178` | kept `S`, then a sum over k chunks (`spiral_soc.py:279-290`) | the solve stacks | streams | yes; its whole peak, but no `memory_check` | item 20 done |

## The open items, as the code reads at `544d5397`

`notes/GPU-MEMORY-NEXT.md` was last reconciled on 2026-10-03. Read again against the code:

- Item 1, the fixed-density solve: done on a card. **On a CPU it still stacks** (`nscf.py:312`,
  `:323`); Phase 1 on `bands-robust` is the fix and is not merged.
- Item 2, the response: done, and the walk runs on a CPU in memory mode too. **Its stores stay
  whole in host memory** on a CPU, and several regimes take the whole-k route by rule, silently
  on a CPU: every spinor in the Raman tensor, the vibrational spectrum and the electrostriction,
  a metal in the strain response, US/PAW and metals in the elastic constants, a sawtooth,
  `nspin = 2`, an overlap metal and an unmagnetised spinor in the phonon at Gamma. The spinor
  walk (`qq_so` in `chunked_phonon.py`) is open, `OPEN.md` Part XXXIV item 2.
- Item 4, a streamed store moved whole: done for the sum-over-states workflows
  (`store_rows`). **Still open** at `response/velocity.py:172`, `forces/torque.py:218` and
  `:259`, `ultracell/driver.py:1544`, and in the whole-k fallbacks (`phonon.py:513`,
  `strain.py:389`, `elastic.py:254`).
- Item 5, the Chern number and the orbital magnetization: done on a card. On a CPU they stack
  by design (`topology.py:216-227`). `get_wannier`, `get_exchange` and the overlap route of the
  quantum metric call the same `DFTSource.states` and never walk.
- Item 6: the atomic orbitals' `i^l` keeps their columns complex (`pseudo/atomic.py:216`), and
  a dense NSCF, DOS or PDOS mesh is not walked in blocks (`kset_blocks` is used only at
  `bands.py:297`). Both open. The band projections' path is not blocked either.
- Item 14 (a) and (c), item 24 (the core build's transient, the `qgm` accumulator) and item 26
  (the setup cast) were not read again in this pass.
- Item 17: still open. `HOISTED_FIELDS` (`forces/energy.py:122-123`) lacks `wfcU` and the
  symmetry maps.
- Item 20, a second `Calculation`: still open at `get_band_velocities` on its `kpoints` route,
  `get_effective_mass`, `get_nesting` (two), `get_polarization`, `get_first_order_soc`,
  `get_torque`, `get_orientation_torque`, `get_force_theorem` and `get_ultracell`. Closed for
  `get_relaxed_orientation` and the sum-over-states workflows.

`notes/MEMORY-AUDIT.md`, the ids a `get_*` row touches:

- A14's tail: open. `band_velocities` forms the two whole tangent blocks (`velocity.py:772`),
  and the KPM conductivity does the same for the projector table.
- A15: open. `sum_band` vmaps the spin axis (`scf/density.py:131`).
- C5: open and unmeasured (`pseudo/projectors.py:689`). C6: open and unmeasured.
- D2: open. A spiral is sized on `system.kpoints.coords` (`sizing.py:639-642`).
- D3: **closed by the code**. `estimate_size` has the mixer's history as a host line
  (`sizing.py:1058-1066`), and `step_estimate` adds it to the SCF's check. The audit still
  says open.
- D6: open. No step of the response stack has an estimate.
- D7 was not read again, and neither were B2, C2, A16, A17, D1, D4 and D8, which no `get_*`
  row leads to. This section says nothing about them.

## Found here, in no list

- `PiezoelectricTensor.dielectric` keeps the field response's internals (the solver, `bare`,
  `dpsi` or the `StreamedField`) after the call: `_piezoelectric_from_states` returns the field
  as `dielectric_tensor` filled it (`response/piezo.py:1859`) and nothing in `piezo.py` sets
  `internals` to `None` before it is stored (`:1756-1760`), so the result
  holds `6 O`. `get_piezoelectric_kmesh_ladder` keeps one per rung.
- The band slice of the conductivity, the shift current, the SHG and the kubo quantum metric
  is a second state set on a device store (`workflows/conductivity.py:167`), formed after the
  checked solve.
- The KPM conductivity's projector table and tangents are the largest object on the
  reference cell (4.9 GB), unwalked and unsized.
- On a CPU, the whole-k fallback of `efield._unless_whole_k` warns only on a card or a host
  store (`efield.py:624`), so a CPU run switches to the whole-k route without a word.

## What could not be determined

- Every tape: the force, the stress, `dE/dq`, the elastic constants' forward-over-reverse,
  the torque `jvp`. They need `memory_analysis()`; only the force, the stress and the
  orientation torque have a probe.
- The block shapes of the nonlinear-spectrum hierarchy (`realtime/hierarchy.py`).
- Whether the ultracell's `nbnd + 1` solve is alive beside the folded states (`driver.py:1520`,
  `del wider` at `:1542`).
- The orbital-magnetization Hamiltonians' bytes, beyond the states.

## Proposed record (PLAN.md P226)

### P226 -- Every `get_*` of the facade is on one of two lists: sized, or unsized with a reason (the first part of Phase 4 of `plans/memory-management.md`). DONE 2026-12-01 on branch `memory-inventory` from master `544d5397`, not merged, not pushed (`defuqumat/memory.py` `StepSize`, `SIZED_GET`, `UNSIZED_GET`, `entry_point`, `facade_registry_problems`; tests `tests/unit/test_memory_registry.py` (8, fast, 2.1 s); `notes/memory-inventory.md`)

What was built. `memory.SIZED_GET` maps the four `get_*` whose peak is the step
`check_step` sizes (`get_scf`, `get_bands`, `get_nscf`, `get_dos`) to `step_estimate` and to
the entry point that runs the check, which takes `memory_check`. `memory.UNSIZED_GET` maps the
other 79 to the reason each has no size line. Both are `MappingProxyType`, keyed by name, so
the module does not import the calculator. `facade_registry_problems` lists a method in neither,
a stale name in either, a name in both and an empty reason. No route, dial or estimate changed.

The numbers:

- 83 public `get_*`, 4 sized, 79 unsized. `UNSIZED_CEILING = 79` in the test must equal the
  count, so a rise fails and a fall forces the constant down.
- `tests/unit/test_memory_registry.py`, 8 tests in 2.1 s. Each check is also run on an injected
  registry: a new name, a stale name, a doubled name, an empty reason, one name more and one
  name less than the ceiling each give a problem. The first run, before two reasons were written, failed on
  `get_angular_momenta` and `get_structure_factors`, which is the guard firing on real omissions.
  At `544d5397` the file does not import.
- The ranking on `calculations/nbse2-fermi-surface/nbse2.in` (43 k-points, 144 on the full grid,
  24 bands, `npwx` 9804, `nkb` 54): the KPM conductivity 4.88 GB (on the whole grid of
  144 points, where it moves any wedge, `kpm/conductivity.py:787`), the Raman tensor and the
  vibrational spectrum 2.27 GB, the electrostriction and the phonon at q 1.74 GB, the phonon at Gamma
  1.58 GB, the exchange 1.26 GB, the strain response 1.05 GB, the KPM PDOS 813 MB (at an assumed
  18 orbitals) and the piezoelectric tensor 688 MB, against a state set of 162 MB.
- The fast files `test_memory_budget` (23), `test_sizing` (23), `test_facade_documentation` (6)
  and `test_calculator` (55) pass, one process each.

What is outstanding:

- Five methods have the checked solve as their whole peak and lack only the keyword
  (`get_qpi_bands`, `get_tunnelling_states`, `get_nesting`, `get_first_order_soc`,
  `get_spiral_spin_orbit_energy`). They are candidates for forwarding `memory_check`, after the
  gamma unfold and their extra `Calculation`s are checked against the criterion.
- A response estimator (MEMORY-AUDIT D6): the stores are `6 O` per field set and `6 nat O` per
  displacement set, so a line from shapes exists for the stores. The tapes need
  `memory_analysis()`.
- The walk of the KPM conductivity's projector table, the largest route on the reference cell.
- The second half of Phase 4: walk the stacked routes in the order of the ranking, each with an
  identity against the whole-k route on a small cell.
