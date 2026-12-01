# I131 second read: the force theorem with a U

Second reader of branch `anisotropy-u` (code diff `8b68d62c..anisotropy-u -- defuqumat tests`),
read on 2026-12-01 before the record. Read-only on the code. The scripts are in
`notes/incompat/I131-review/` and run locally without an SCF, through `tools/local/py1.sh` with
`PYTHONPATH` set to the worktree (each prints `defuqumat.__file__`, which is the worktree).

**Verdict: nothing blocks the merge.** The turn of `ns` is the right rotation, in the right
sense, on the spin indices only, and the facade never forwards `ns` on its own. Six findings,
all small, are listed below with a correction each. The one most worth fixing before users
read it is the first: the numbers the refusal quotes are free energies, while the headline of
`MagneticAnisotropy` is the band sum, which reads with the other sign on the same run.

## What I checked and found right

The turn, checked against an independent rebuild (`check_turn.py`). We take random complex
spinor projections `p[b, s, m]`, build `ns` with the einsum of `hubbard/occupations.py`
(`conj(p)` on the first index, so `ns` is rho transposed in spin), turn the states by
`spinor_rotation(w)` and rebuild. The results, over twenty random `w`:

```
rotate_ns(ns, w) - ns(U psi)             5.36e-15
m(U psi) - R m(psi), density formula     7.11e-15
m(rotate_ns) - R m(ns)                   8.88e-15
moment of ns and of the states agree in sense: True
_turned_ns, density and ns along random a, onto random n: 1.35e-15
n = -a: moment of the turned ns / moment of ns along a: 1.0
```

So `conj(U) N U^T` is the law of this packing (`ns[2 s + t] = N^{st}`, the up-down block
in slot 1 and the down-up block in slot 2, with `N^{du}_{ac} = conj(N^{ud}_{ca})`, the
conjugate transpose in the orbital indices: 4.6e-16 on the random complex `ns`, and 6.5 without
the transpose), the moment of the turned `ns` is `R m` with the same
`rotation_matrix(w)` that the spin density of `scf/density.py` follows (m_y = 2 Im of
conj(up) down, the same sense as the `ns` moment), and `_turned_ns` lays a collinear `ns` along
`n` from the axis the density defines, for any `a` and `n`, the antiparallel case included.
The orbital indices are untouched: the einsum acts on the two spin indices only. This is exact
because the projectors are spin-rotation invariant on this regime: `_spinor_expand` puts the
same j-averaged spatial function in the up and the down column, and with a norm-conserving
dataset `S = 1`.

The handoff reaches the operator once per direction. `fixed_density_hamiltonians` builds
`v_ns` from the `ns` it is handed at every call (`Calculation.hubbard_terms`), so the
`with_texture` reuse in `run_anisotropy` does not carry the first direction's `ns` into the
next one.

No silent forwarding. Both facade calls build their options with `_defaults_for`, which
forwards the calculator's shared options and the caller's own, and not with `_call_options`,
which is the method that fills `ns`, `tau` and `becsum` from the result
(`_STATE_ARGUMENTS`). The only route with `carries_ns=True` is `_force_theorem`; the torque,
`frozen_expectation` and the other callers of `_refuse_system` still refuse a U. An `ns` passed
to a run without a U is dropped (`ns if system.hubbard else None`), which is harmless.

Every Hubbard refusal reads a real attribute and fires (`check_refusals.py`, with
`dataclasses.replace` on the measured input): a J through `hubbard.full`, `J0`,
`Hubbard_alpha`, `Hubbard_beta`, an orbital constraint and a tensor moment are each refused by
name, as are the projectors, the ultrasoft and PAW datasets, `amf`, a missing `nosym`, a
missing `ns` and a collinear `ns` (the fast tests). In the workflow they all fire before the
one-shot diagonalisation.

## Findings, ranked

1. **The quoted numbers are free energies, the headline is the band sum** (does not block).
   The refusal message, the module docstring and the guide's table of checks say the theorem
   gave -27.2 micro-eV for `E(x) - E(z)` where the relaxed totals give +29.4, so the two differ
   in sign, and none of the three says which curve that is. That -27.2
   is `free_energies`. `MagneticAnisotropy.difference`, `.energies`, `.anisotropy` and
   `.easy_axis` are band sums, and the record gives +23.5 micro-eV for the band sum of the same
   run, the same sign as the relaxed +29.4. A caller who opts in and reads the headline sees
   agreement in sign where the message warns of the opposite. The headline being the band sum
   is older than this branch (it is what `pw.x` prints on `lforcet`), and the guide's main text
   already prints both and says the free energy is the variational one. Correction: name the
   curve in the message, the docstring and the guide's row of checks ("-27.2 micro-eV in free
   energy, `free_energies`; the band sum reads +23.5"), and in the Limits row on the U say to
   compare `free_energies` with `get_relaxed_anisotropy()`.

2. **Nothing checks that the handed `ns` is collinear with the density's axis** (does not
   block). The density is projected on its axis and laid along `n`, so any transverse part is
   dropped; `ns` is rotated, so a transverse part is kept and turned by the shortest rotation,
   which is one choice among many. With a collinear `ns` the choice does not matter (4.4e-16
   between two rotations that take z to x); with a transverse spin part of 5 per cent the two
   give `ns` differing by 0.22, and by 0.23 when that part has zero trace over the orbitals, so
   that the traced moment does not move at all (`check_turn.py`, last lines). This is what a
   first leg with the coupling on would hand over. `checked_leg_ns` says "at soc_scale = 0" in
   its message but reads the files and the shape only, and the facade has the first leg's
   `System` (`soc_scale`, `lspinorb`, `noncolin`) to read. Correction: in `checked_leg_ns`,
   refuse unless the first leg is `noncolin` and has no coupling (`soc_scale = 0`; whether
   `lspinorb = .false.` on the same file is the same leg I did not check, so the test should
   accept both or say why not); in `_turned_ns`, measure the spin-off-diagonal blocks of `ns` in
   the frame of the density's axis, orbital by orbital and not through the traced moment,
   against the diagonal ones, and refuse above a tolerance, as `_collinear_axis` does for the
   density.

3. **The J clause reads `hubbard.full`, while `kind = 1` is also chosen by
   `hubbard_slater = 'yukawa'`** (does not block). The yukawa input with `U` alone passes
   `_refuse_hubbard` (`check_guard.py`) although it selects the full functional
   (`manifold.py`, `kind = 1 if (liechtenstein or slater_source == "yukawa")`). It is not
   reachable today: building the `Calculation` refuses yukawa on a norm-conserving dataset
   (it needs the all-electron partial wave of a PAW one), and the guard refuses PAW. The `amf`
   clause is different and does fire: `amf` with `U` alone is refused by
   `build_hubbard_setup` only when a `Calculation` (or the sizing) is built, and in
   `run_force_theorem` called on a `System` the guard runs before that, so the guard's message
   is the one a caller sees there. Correction: refuse
   on the resolved kind, or on `hubbard.slater != "parameters"`, in the J clause.

4. **A real-valued `ns` is turned wrong with only a warning** (does not block). `rotate_ns`
   casts `U` to `ns.dtype`, so a float `ns` loses the imaginary part of `U`. A collinear `ns`
   along z, passed as `ns.real` and turned onto y, came out with its moment along -z at half
   length, and only a `ComplexWarning` was raised. A spinor `SCFResult.ns` is complex, so only a
   caller's conversion reaches this. Correction: promote with
   `np.result_type(ns, u)` in `rotate_ns` (no literal dtype), or refuse a real `ns` in
   `_refuse_hubbard`.

5. **Three gaps in the fast tests** (do not block). `_collinear_ns` draws real symmetric
   orbital blocks, so a turn that also transposes the orbital indices survives (M4a below); it
   is killed by the complex projections of `check_turn.py` (7.1 instead of 5e-15). It is an
   equivalent mutant on the measured regime only if the leg's blocks are real symmetric, which
   time reversal at `soc_scale = 0` on a whole Gamma-centred grid suggests and I did not verify.
   The refusals of a J through `full`, of `Hubbard_alpha`, `Hubbard_beta`, the orbital and the
   tensor-moment constraints have no test (M10 survives, M9 is killed by `J0` alone). The wiring
   test of `run_anisotropy` has one direction, so a turn hoisted out of the loop would pass the
   fast set and be caught by the slow identity only. Corrections: complex Hermitian A and B in
   `_collinear_ns` (`_laid_along` holds for any); the cases of `check_refusals.py` as a
   parametrized test; a stub that returns, records every call and runs two directions.

6. **The facade docstring names the wrong leg** (does not block). `get_anisotropy` says
   "With a Hubbard U, `ns=sr.get_scf().ns` is the opt-in", where `sr` is the
   scalar-relativistic collinear leg of the example just above; that `ns` is `(2, ...)` and is
   refused. The guide has it right. Correction: say that with a U the first calculator is the
   same fully relativistic file with `noncolin` and `soc_scale = 0`, and `ns=` is its own
   `get_scf().ns`.

A seventh point is older than the branch: at the facade, `_ground_state` runs the first leg's
SCF when none is cached, before any refusal. In practice a caller who passes `ns` has already
run it, so I rank it below the six.

## Mutations against the fast tests

`mutate.py` applies one text change, runs `tests/unit/test_anisotropy_hubbard.py` and the
calculator test, and restores the file from git (the tree was clean after each run).

| mutation | result |
|---|---|
| M1 inverse sense of the turn (`omega -> -omega`) | killed, 8 tests |
| M2 rho's law `U N U^dag` in place of `conj(U) N U^T` | killed, 7 tests |
| M3 `ns` handed over unturned | killed, 2 tests |
| M4a orbital indices transposed with the turn | **survives** |
| M4b the turn also mixes the orbitals | killed, 9 tests |
| M5 the density's axis replaced by z | killed, 1 test |
| M6 the facade forwards the first leg's `ns` on its own | killed, 1 test |
| M7 `checked_leg_ns` removed from `get_force_theorem` | killed, 1 test |
| M7b `checked_leg_ns` removed from `get_anisotropy` | killed, 1 test |
| M8 the `nosym` refusal removed | killed, 1 test |
| M9 the J, `J0`, alpha, beta refusal removed | killed, 1 test (`J0`) |
| M10 the constraint refusal removed | **survives** |
| M11 the ultrasoft and PAW refusal removed | killed, 2 tests |
| M12 the spinor-shape refusal removed | killed, 1 test |

## The claim about the gap

I read the record after the code. Its Harris fractions follow from its table:
(H - FT)/(relaxed - FT) is 32.43/56.57, 9.92/16.38, 2.96/4.76 and 0.88/1.40, that is 0.573,
0.606, 0.621 and 0.629 at `soc_scale` 1, 0.6, 0.35 and 0.2, and the remainder at full coupling,
24.1 micro-eV, is 7.7 times the no-U gap of 3.1. Divided by `soc_scale^2`, the gap reads 56.6,
45.5, 38.9 and 35.1, close to linear in the coupling, and a straight line through the two
smallest couplings meets zero coupling at about 30. The same line gives about -27.7 for the
theorem and about +2.3 for the relaxed anisotropy. So at weak coupling the gap is of second
order, as the record says, and there it is roughly ten times the relaxed anisotropy itself.
Note that the relaxed arm changes by a factor of four in `E / soc_scale^2` between 0.2 and 1;
the record calls this a large third-order part and does not trace it.

What the Harris arm shows is that putting the relaxed `ns` back, with the density frozen,
closes 57 to 63 per cent of the gap. It does not by itself say that the rest is the density's
response. The error of a frozen-potential energy is a quadratic form in the changes of the
density and of `ns`, with a cross term, so the share given to `ns` depends on which one is
relaxed first. The record states that the rest being the density's response is likely and not
measured, which is the honest statement. The arm that would split it is the complementary one,
the relaxed density with the turned leg `ns`: if the two arms' gains add up to the whole gap,
the cross term is small.

## What I did not verify

- The slow identity at `soc_scale = 0` (`test_the_force_theorem_with_a_u_is_isotropic_without_the_coupling`)
  was not run, by the rule on slow tests, and no harness number was rerun (they are D22 runs).
- That the leg's own `ns` blocks are real symmetric, which decides whether M4a matters.
- Whether a first leg with the coupling on is caught anywhere downstream for `ns`; for the
  density it is caught only if its transverse fraction exceeds `TRANSVERSE_TOL = 1e-6`.
- The remaining 37 to 43 per cent of the gap, the complementary arm above, and the
  dependence on the k-mesh and the smearing: every number is on one 4x4x4 mesh with
  Methfessel-Paxton at 0.02 Ry.

## Fix log (2026-12-01, the author, on `anisotropy-u`)

1. **The curve is named.** The refusal message of `_refuse_hubbard`, the module docstring of
   `workflows/anisotropy.py` and the guide's row of checks say that -27.2 micro-eV is the free
   energy (`free_energies`, band sum plus `-TS`) and that the band sum, the headline
   (`anisotropy`, `difference`, `easy_axis`), reads +23.5 on the same run; the guide's Limits
   bullet and its Limits row on the U say to compare `free_energies` with
   `get_relaxed_anisotropy()`.
2. **The first leg and the collinearity of `ns` are checked.** `checked_leg_ns(options, source,
   pseudos, first)` refuses unless the first leg's `System` is `noncolin` and has no coupling
   (`soc_scale = 0`, or no `lspinorb`); both facade calls pass `self.system`. `_turned_ns` turns
   `ns` into the frame of the density's axis and refuses when its largest up-down element
   exceeds `NS_TRANSVERSE_TOL = 1e-4` of its largest diagonal one. Measured on the D22 legs:
   1.7e-6 (norm-conserving, `soc_scale = 0`, U = 3 eV), 1.5e-6 (U = 1.5 eV), 8.6e-5 (the
   ultrasoft leg), 1.2e-3 (the relaxed state at `soc_scale = 0.2`). The leg's own diagonal
   blocks are real to 4e-13 and Hermitian to 1e-17, so M4a was equivalent on the measured
   regime, as you suspected. The turn is now written through `_rotation_between`.
3. **The J clause reads `hubbard.slater`** as well as `full`, `J0`, `alpha` and `beta`, so
   `yukawa` with U alone is refused there.
4. **`rotate_ns` promotes a real `ns`** with `np.result_type(ns.dtype, u.dtype)` and keeps a
   complex one's own dtype; a test turns a real collinear `ns` onto y and gets the right matrix.
5. **The test gaps.** `_collinear_ns` draws complex Hermitian blocks (M4a, the orbital
   transpose, now fails 11 tests); the clauses of `check_refusals.py` plus `yukawa` are one
   parametrized test (M10, the constraint clause removed, now fails 2); a stub that records
   every call runs `run_anisotropy` over two directions and checks each one's `ns`; a test of
   the transverse refusal. `tests/unit/test_anisotropy_hubbard.py` is 30 tests, all pass, as do
   the not-slow parts of `test_calculator.py` (the facade test now also refuses a collinear
   first leg), `test_rotating_moments.py`, `test_orientation_torque.py` and `test_site_turn.py`.
6. **The facade docstring** of `get_anisotropy` says that with a U the first calculator is the
   same fully relativistic file with `noncolin` and `soc_scale = 0`, and `ns=` its own
   `get_scf().ns`.

Not done: the seventh point (`_ground_state` runs the first leg's SCF before any refusal), and
the complementary Harris arm (the relaxed density with the turned leg `ns`), which is now in
`OPEN.md` Part XL item 1's "What to measure first".
