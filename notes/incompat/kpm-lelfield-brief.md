# The KPM traces of a run with `lelfield`: the brief for the planner (2026-11-28)

**Status: brief only, nothing planned or measured.** The user chose on 2026-11-28 to build H_E into the
KPM traces ("make it work with field, i guess option 3"), the third of three options for `OPEN.md`
Part XXXVI item 6:
1. refuse every KPM trace under an active field;
2. keep the zero-field spectrum, with a warning;
3. build `H_E` into the fixed-density Hamiltonians, checked against the dense matrix with `berry.matrix`.

An Opus planner was started on this branch at 06:25 and stopped on an API connection error before it
wrote anything. The next session starts the planner again from this brief. The plan then goes to a
Fable review before any code. After that come an Opus executor and a Fable read of the diff, as
for P205 and P206.

## What is known

- The fixed-density Hamiltonians the KPM builds never attach `h.berry`. Only the SCF loop attaches it
  (`scf/driver.py` near 10084 to 10125). So the KPM DOS, PDOS and LDOS of a plain `lelfield` run give
  the spectrum of `H` without `H_E`, with no error.
- The conductivity of every run and every trace of a spiral refuse a field already, through
  `kpm/dos.py:carries_a_berry_field`, which reads `Calculation.berry_field.active` (P206).
- `H_E` is a per-k Hermitian operator, `BerryTerm.apply(psi, ik)` and `.matrix(ik)`
  (`scf/berryfield.py`). It is built from the converged occupied states at the two neighbours on
  each string: `BerryFieldSetup.term(wavefunctions, spin, calculation)`, and `host_term` with
  `chunk_term` for a streamed store. `hamiltonian/operator.py:528` adds it in `apply` and `:739` in
  `matrix`.
- So the KPM needs the SCF's states to build `H_E` once and attach it. The facade has the result, and
  the rest of the engine is per k.
- The committed `lelfield` inputs are `tests/data/qe/h-chain-90deg-lelfield.in`,
  `h-chain-spiral-lelfield.in`, `si8-lelfield.in` and `si8-paw-lelfield.in`, with their siblings.
- A sibling to check and report, not to fix here: whether `get_bands`, `run_nscf`, `get_dos` and
  `get_pdos` of a `lelfield` run carry `H_E` or drop it. No file under `defuqumat/workflows/`
  mentions it.

## What the plan must settle

Each point has a measured number from a probe where one can be had.

1. **Inventory** (lift-a-refusal step 1). Every guard and every silent path, by file and line:
   - every KPM entry point, including the ones below the facade (`run_kpm_*`, `kpm_setup`,
     `kpm_moments`, `spin_resolved_dos`, `symmetrized`);
   - the `lelfield` regimes the SCF supports (`require_a_berry_field_regime`);
   - the sibling above.
2. **Where the states come from.** Probably `result=` on the KPM entry points, passed by the facade.
   A direct call without states is refused by name. That refusal is visible to the user, so the plan
   states it.
3. **The term must be the converged one** (`nberrycyc`), so that the SCF's own eigenvalues are
   eigenvalues of `H + H_E` at a fixed term.
4. **Each trace.**
   - The DOS and the PDOS.
   - The LDOS.
   - `spin_resolved`.
   - The conductivity. It probably stays refused, since the velocity of `H_E` at one k is not
     defined.
   - The unfolding.
   - A symmetry wedge.
5. **Ultrasoft and PAW at `nspin = 1`.** The augmented `H_E` (`_augment`) inside the
   `S^(-1/2) H S^(-1/2)` wrapper and in `fold=True`: in or out, with a reason.
6. **Spirals with `lelfield`** (I85). The same attachment lifts it, or it stays refused, with a reason.
7. **The identity.**
   - The main reference: the exact KPM moments against the dense `matrix(ik)` plus `berry.matrix(ik)`.
   - A second reference that does not share `matrix`: the SCF eigenvalues, or a hand-built `H_E` from
     `_duals`.
   - The arm: `H_E` dropped, with its factor stated.
   - The cell: the cheapest with a field effect that is not zero.
8. **Test placement.** Fast tests under about 5 s each; slow tests written and not run.

## The plan file and its record

The plan goes in `notes/incompat/kpm-lelfield.md`, with its harness in
`notes/incompat/kpm-lelfield-harness/`. Its sections follow `notes/incompat/kpm-spiral.md`. The
record: `PLAN.md` P207, `OPEN.md` XXXVI.6 closed, `.claude/rules/scope.md`,
`notes/INCOMPATIBILITIES.md`, the README, and the guide pages `docs/guide/dos.md` and the
electric-field page.
