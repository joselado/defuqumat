# Wannier90 references

Each directory holds the inputs of one reference run and its outputs. The run is
QE 7.5 `pw.x` (scf, then nscf on the full mesh with `nosym`), `wannier90.x -pp`,
`pw2wannier90.x`, then Wannier90 3.1.0 `wannier90.x`, all on one core. The
`.win` gives the cell in bohr to twelve digits. An angstrom cell to six
decimals moves the spread by 1e-6 A^2. `pseudo_dir` is `../../pseudo/`, so
`pw.x` is run from inside the directory.

- `diamond/`: C.pbe-hgh, ecutwfc 25, scf 4x4x4, four bond-centred s orbitals
  on the 4x4x4 mesh. Holds the `.mmn`, `.amn` and `.eig` of `pw2wannier90.x`.
- `si/`: Si.pz-vbc, ecutwfc 20, 12 bands and 8 sp3 orbitals, frozen window
  below 6.4 eV. Holds the matrices (gzipped), and `si_band.dat` and
  `si_band.kpt` along L-G-X.
- `si-us/`, `si-paw/`: the ultrasoft and PAW `psl` 0.1 datasets, ecutwfc 30,
  ecutrho 240, frozen window below 6.6 eV (the top of the valence band is
  6.404 and 6.405 eV there). Inputs and `.wout` only.
- `scdm/`: `pw2wannier90.x` with `scdm_proj = .true.`, then `wannier90.x` with
  `dis_num_iter = 0`, `num_iter = 3000`, `conv_window = 3`, `conv_tol = 1e-10`, on the
  4x4x4 mesh. `diamond-iso` is the `diamond/` cell, four isolated bands. `si-iso-g16`
  (four valence bands, `exclude_bands = 5-16`) and `si-erfc16-g16` (16 bands to 8, erfc,
  `scdm_mu = -6.302716706994456`, `scdm_sigma = 6.509102310175368`) are the `si-pdwf/`
  cell with the nscf on a 16x16x16 grid (`nr1 = nr2 = nr3 = 16`), the grid of our SCF.
  The `nosym` nscf alone would use 15x15x15. Each holds `pw2wan.in`, `w.win`, the `.wout`
  (gzipped for the long one) and `pw2wan.out`, which prints the selected points. The
  `pseudo_dir` in the nscf inputs is the absolute path of the D22 run.
- `se-soc/`, `pt-soc/` (2026-11-27, this workstation): spinor references
  (`noncolin`, `lspinorb`), `spinors = .true.` in the `.win`, so `wannier90.x -pp`
  writes a `spinor_projections` block and `pw2wannier90.x` builds `A` with the spinor
  trial orbital. `se-soc` is trigonal selenium with the fully relativistic
  norm-conserving `Se.rel-pbe-nc-sg15`, ecutwfc 20, scf 4x4x4, `Se:p` (18 spinor
  functions) on bands 7 to 24, an isolated set (gaps 4.5 eV below and 1.18 eV above,
  `exclude_bands = 1-6, 25-36`). `se_mz` is the same with the quantisation axis
  `[0,0,-1]`, which puts spin up in the lower component (only `se_mz.amn.gz`,
  `write_mmn = .false.`). The `.nnkp` prints the projection centres to five decimals,
  so `pw2wannier90.x` reads 1/3 as 0.33333; our run takes the `.nnkp` sites,
  `f=0.22540,0.00000,0.33333:p` and the two others. `pt-soc` is fcc platinum with the
  ultrasoft `Pt.rel-pz-n-rrkjus`, ecutwfc 30, ecutrho 250, scf 6x6x6, `Pt:s;p;d` (18) on
  24 bands (`exclude_bands = 25-30`; band 25 is at least 0.187 eV above band 24 at every
  k, so no Kramers pair or quartet is cut), outer window to 60 eV, frozen below 19 eV.
  Both on the 4x4x4 mesh with `num_iter = 400`, where neither minimisation has
  converged (the spread still falls by 1e-5 and 3e-7 A^2 a step). Each holds the
  inputs, the `.eig`, the `.amn` of `pw2wannier90.x` and the `.wout` of `wannier90.x` on
  its files (both gzipped). The `.mmn` files are not committed (2.3 and 4.0 MB
  gzipped); the inputs regenerate them in about two minutes each.
- `pt-paw-soc/`, `ni-soc/` (2026-11-27): inputs, `.eig` and the gzipped `.wout` only.
  `pt-paw-soc` is `pt-soc` with the PAW `Pt.rel-pbe-n-kjpaw_psl.0.1` (band 25 at least
  0.181 eV above band 24). `ni-soc` is magnetic fcc nickel with spin-orbit coupling,
  `Ni.rel-pbe-nc-dojo` (norm-conserving), ecutwfc 45, Marzari-Vanderbilt 0.02, the moment
  along z (0.62 mu_B in `pw.x`), scf 6x6x6, `Ni:s;p;d` (18) on bands 9 to 34 (the eight
  semicore bands and 35-36 excluded; band 35 is at least 0.625 eV above band 34), outer
  window to 80 eV, frozen below 19.4 eV. No Kramers degeneracy there.
