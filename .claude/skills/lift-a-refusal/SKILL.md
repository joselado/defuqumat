---
name: lift-a-refusal
description: The procedure for turning a refusal of defuqumat (a combination that raises an error by name instead of being approximated) into a measured, working route - inventory of every guard and the machine it belongs to, a plan reviewed by another model, an identity that shares no machinery with the new route, a guard shown to fire, test placement and bounds, the trap check, and the record in PLAN.md, scope.md, OPEN.md, the incompatibility list, the README and the guide's tables of limits. Use for any item of notes/INCOMPATIBILITIES.md, any nc/* style branch, an OPEN.md item that says "refused", and whenever a feature runs in one regime and errors in another. Triggers - "lift a refusal", "make X compatible with Y", "X gives an error with Y", "X refuses Y", "incompatibility item", "OPEN item", "I123", "fill the holes in compatibility".
---

# Lift a refusal

A refusal here is a promise: a run that starts has its physics, and a run that does not
says which term is missing. Lifting one replaces that promise with a number. The `nc/*`
branches of 2026-11-26 and 27 (`PLAN.md` P188 to P199) and the October batches (P154 to
P158) each did the eight steps below, and each relearned some of them. Do them in order.
The pointer after each rule is the phase where it was learned; read that entry when the
rule seems not to apply.

## 1. Inventory: every guard, by file and line, and the machine it belongs to

- **Start from the entry.** `notes/INCOMPATIBILITIES.md` has most pairs as `### I<n>.`, with
  the guard, the test that asserts the refusal, the missing term, the check and the QE/Elk
  facts. Its line numbers are of `0feb4ee`, so grep the function name.
- **Grep the error text and the guards, not only the one the user hit.** The message, the
  `require_*`, `_require_*`, `_refuse_*` functions on the path, allow-lists such as
  `SPIN_FLIP_AWARE`, the refusals of `row_leaves`, routings such as `_walk_lacks` (it sends
  memory mode to the whole-k route instead of refusing, P192), and every `pytest.raises` that matches the message. Those tests must be retargeted or dropped
  (P199: `test_parallel.py` asserted the old blanket refusal).
- **Read the code around the guard before you trust what it says is missing.** The entries
  were written from a read of the refusals, and the sizing has been wrong many times: the
  defect a guard named was already fixed (P186), two premises of the entry were false in
  QE 7.5 (P188), the guard was reachable by no input (P185, I16), and an offset read as a
  packing defect was two SCF states (P199). Before calling an item open, `git log` the file
  and read the function it would live in.
- **Say which machine the refusal belongs to.** A refusal of the Sternheimer stack is not a
  refusal of a sum over states (P54), and the whole-k phonon of a spinor runs while the
  walked route contracts the collinear `qq` (P192). Inherit a refusal only after that check.
- **List the routes behind the guard, since lifting it exposes what it hid.** The chunked
  route, which is the CPU default (P184 found two `dE/dq` defects there), the walked route
  of memory mode (P191, P192), and every entry point below the facade: `run_pdos` called
  directly gave a wrong PDOS with no error (P185).
- **Ask what QE and Elk do**, through the `reference-source` agent. If QE refuses the pair
  (T5 in the list's tiers), there is no reference and the check must be an identity (P202,
  on branch `spinor-third`: `ph.x` refuses the Raman tensor of a spinor).

## 2. Plan: the identity first, and a reviewer on another model

Write the plan before code, into the record `notes/incompat/<ID>.md`. It names:

- the missing term as found in the code;
- **the identity that will validate it**, the cell, and the convergence parameter;
- **the control arm**: the wrong rule (term off, mutated sign, collinear `qq` for `qq_so`) and
  what it should read;
- the regimes that stay refused.

A phase-sized plan is reviewed by **Fable** before any code (`CLAUDE.md`, "Which model runs
an agent"). Give the reviewer the plan file and the decisive source files by path, ask
whether the central claim is true, and expect a number back. Meanwhile do only what the
review cannot invalidate (P89, P202). A guard-only lift (P186) needs no plan review, only
the second read of the diff in step 6.

**Who decides.** A convention or a route inside the work can go to Fable (P188 took its
three choices that way). A default that changes, or a choice between two behaviours a
user sees, goes to the user as a pick list (step 8). In an unattended workflow, keep the
refusal and record the question.

## 3. Validate by an identity that shares no machinery with the new route

These are the patterns that recur, each with where it was measured:

- **A commensurate spiral against its supercell**: one input density unfolded onto the
  supercell, with `becsum` and `ns` turned cell by cell, so the derivative is compared and
  not two SCF convergences (P184, P193).
- **`q = 0` against the plain noncollinear run** (P95).
- **Symmetry against `nosym`**, or the wedge against the whole grid passed as `kpoints=`
  (P185, P189, P190). On a nonsymmorphic cell, first make both runs use the same FFT box
  (P189).
- **The spinor without spin-orbit coupling against `nspin = 1`**, on one ground state: the
  scalar states written as Kramers pairs, each turned by a random U(2). Two separate SCFs
  differ by their stop (P191, P202).
- **Finite differences against the derivative**, at two or more steps, with the truncation
  falling as it should (a ratio of 4 for a central difference) down to a named floor (P184,
  P192).
- **A switch at zero against the run without it** (U = 0 against no U), and the fixed-density
  run against the SCF, with the new term zeroed as the control (P186).
- **`pw.x`, `projwfc.x` or `pw2wannier90.x` where QE has the quantity**, through the
  `pwx-compare` skill. Use the same functional (`noncollinear_gga = 'kubler'` on a magnetic
  spin-orbit GGA, P201). Compare k-points through the star, not by index (P188, P190).
  Compare gauge invariants such as `A^H A`, not the raw matrices (P197). Converge the
  reference as tightly as this side (P198, P192).

**A route identity holds at any cutoff, so choose the cell for its cost.** Drop the cutoff
and the mesh until the run is cheap, then check that the defect still shows. Say in the
input's header that the cell is chosen for cost (P50).

**The cell must allow the quantity to be nonzero.** Every committed augmented spiral had a
force that symmetry sets to zero (P193). A denser toy was nonmagnetic (P185). The SHG check
ran on a group with inversion (P189). A residue that symmetry forces is not a check.

**Two SCF minima are not a disagreement.** Start each solver or group from the other's state
and see that each stays where it is (P185, P186, P199).

**An exact identity from a fresh SCF moves with the random start.** Pin
`startingwfc = 'atomic'` for it (P196).

## 4. A guard that fires

- **The wrong rule must miss by a stated factor**, beside the agreement. Examples:
  `S = 1` in `wfcU` at 7.6e-2 Ry against 1.2e-10 (P184), and `soc_scale = 0` at 1e4 times the
  agreement (P198). A null that cannot be told from a pass is not a check.
- **The new test fails with the change reverted.** Check this in a worktree of the old code.
- **Mutate the wiring and see each mutant die in a fast test.** Seven wiring mutations
  passed every fast test of P189, and some survived in P190 and P191 (M13 among them). A guard that
  no input reaches is tested by setting its condition by hand (P184, `qq_so`).
- **Keep every regime you did not measure refused, with a test for each sibling refusal.** A
  partial lift never lifts the guard. The message names what was measured and why the rest
  refuses (P194).

## 5. Test placement and bounds

- **Fast or slow is `test-runs`' rule.** A direct number against `pw.x`, `projwfc.x` or Elk
  stays fast up to about a minute (P201, 77 s). An identity, a refusal or a guard above about
  five seconds is slow. Mark the expensive parameter, not the test.
- **A slow test is written, marked and never run** (the user's rule of 2026-10-16). Measure
  its computation with a harness committed under `notes/incompat/<ID>-harness/`, put the
  harness numbers in the record, and list the test for the user.
- **Set the bound from what `conv_thr` and the eigensolver deliver, not from the gap you
  hope for.** P200's bound is 2e-4, set by the 1e-4 its first iteration moves with the
  eigensolver's stop, not by the 9.5e-6 it measured. Show the discrepancy at two values of
  the convergence parameter. A bound loosened to absorb a gap nobody explained is a finding
  (P201: two sessions absorbed a functional choice that way).
- Run tests one file per process, under the cap of the `test-runs` skill. A measurement too
  heavy for this workstation goes to D22 or Triton. Print `defuqumat.__file__` in a harness
  run from a worktree, since the package is installed from the main checkout.

## 6. Trap check

Run the `trap-check` skill on the diff. Besides a wedge completed with the wrong image
(P189), the incompatibility verifiers were told to look for `np.asarray` on a differentiated
path, a hand-rolled `vmap` instead of `map_k`/`sum_k`, a caller-built k-set without
`for_spin`, rule D4 and a hardcoded dtype. Physics code and test bounds are read a second
time by another model: Fable reads what Opus wrote (`CLAUDE.md`, "Which model runs an
agent"). Run that read as the `nc/<x>-ver` branches did: the verifier reverts the change, reads the reference constant in its file, changes what the
identity must not depend on, and measures at one more value of the convergence parameter.

## 7. Record

Each of these has been skipped at least once, so grep each one before you stop.

- **`PLAN.md` §3, a new P entry.** Its header gives the date, the branch, the files and the
  tests. Then: why, what was missing, a numbers table with a control column, "Still refused,
  by name", the tests (fast, and slow for the user), the timing or why there is none, and
  which of the five deliverables are not done. Model it on P193 or P198.
- **`notes/incompat/<ID>.md`**, with the harness beside it. When a later phase overturns a
  number, append a dated correction to the old record (P201 corrected `I17-mag.md` and
  `wannier-spinor.md`).
- **`notes/INCOMPATIBILITIES.md`**: a dated "Done" or "Closed" line under the entry with the
  P number and the record, and a line in "Closed since the notes were written".
- **`.claude/rules/scope.md`**: move the regime out of the refused list of its bullet and say
  what now runs. Check it with `grep -n P<n> .claude/rules/scope.md`.
- **`OPEN.md`**: close the item in its heading (`[closed <date> in P<n>: ...]`) and add a fix
  log after it (Part XXXIII items 3 and 4). For an audit item, add the fix log at the end of
  its `notes/AUDIT-*.md`.
- **`README.md`**: the regime in the feature table's row, with the `QE` and `Elk` ticks
  checked in their sources.
- **The guide page.** On a page in the shape of 2026-11-27, move the row of the folded
  `??? note "All the limits of ..., as tables"` from an error to "Works", put the numbers in
  `??? note "What we checked, and the numbers"`, and remove the visible Limits line if it
  named the refusal (`.claude/rules/user-docs-style.md`, the last section). On an older page,
  edit the `!!! note "Limits"` sentence. Use simple English, and make
  `tools/check_guide.py` pass.
- **The notebook** (`.claude/rules/notebooks.md`: every new feature adds one or extends
  one). Extend the notebook that covers the feature (P186, notebook 24), or add one when the
  lift opens a regime worth showing (P185, notebook 64). Where neither was done, the P entry
  lists it under what is not done (P184), since it is a debt and not an exemption. The
  `phase-audit` skill runs the full check of the five deliverables.

## 8. What goes to the user

- **The slow files to run**: every slow test written, and every slow file whose assertions
  the change can move (P196 listed the files whose iteration counts may move).
- **A default that changes**, with its old and new values and what moves (P196,
  `startingwfc`). Also a default left alone on purpose, such as `grad_m` in P201.
- **A choice between two behaviours**, as a pick list. Each option is the actual change and
  what it buys in one clause, one question at a time.
- Anything left on D22 or Triton (worktrees, bundles, jobs prepared and not submitted). An
  `sbatch` is proposed, never run.
