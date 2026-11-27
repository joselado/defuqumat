---
name: pwx-compare
description: Compare a defuqumat ground state with pw.x (or projwfc.x) point by point, so that a gap is measured correctly and explained correctly - eigenvalues from pw.x's XML at full precision, k-points matched by coordinates and the rest folded by the crystal's operations, each code's conv_thr floor read from its accuracy history, and the checklist that turns a gap into a cause (same text and datasets, the wedges, noncollinear_gga = 'kubler' for a magnetic spin-orbit GGA, an LDA control, an A/B that could have read otherwise). Use it before recording any number against pw.x, before calling a gap "the floor between the two codes", before loosening a test bound to absorb a gap, and whenever two runs of the same input disagree. Triggers - "compare with pw.x", "against QE", "the gap to pw.x", "projwfc.x", "why do the eigenvalues differ", "does it match pw.x", "the floor between the two codes".
---

# A state against `pw.x`, point by point

Two sessions recorded "a floor between the two codes" that was a functional choice: this
code's default `noncollinear_gga = 'grad_m'` against `pw.x`'s Kubler form, 3.9e-4 eV on nickel
and 1.4e-2 eV on cobalt, and test bounds were loosened to absorb it
(`notes/incompat/xxxiii3.md`, `PLAN.md` P201). Under `'kubler'` the same nickel cell meets
`pw.x` to 1.8e-6 eV. So the question is never only "how far apart", it is also "is that more
than the two convergences allow, and what would read differently if the cause were another
one". This skill is how to ask both.

`tools/compare_pwx.py` is the tool. `tools/compare_qe.py` is a different one: it times the two
codes and says nothing about accuracy (the `reference-timing` skill).

## The tool

The library reads and compares in a fraction of a second with numpy alone. Only `run_ours`
and `run_pwx` import defuqumat or start a process.

```python
import sys; sys.path.insert(0, "tools")
from compare_pwx import read_pwx, load_state, run_ours, save_state, compare, scf_floor

ref = read_pwx("runs/ni.save", text_output="runs/ni.out")   # .save dir, the XML, or .xml.gz
ours = run_ours(text, overrides={"noncollinear_gga": "kubler"}, pseudo_dir="tests/data/pseudo")
save_state(ours, "ni-kubler.npz")                            # load_state() reads it back
c = compare(ref, ours)                                       # bands: nbnd - 4 by default
print(c.table())                                             # one table, then the verdict
```

The command line does the same:

```bash
# this code on the input, with an override for this code only, then the table
python3 tools/compare_pwx.py compare runs/ni.save --pwx-out runs/ni.out \
    --input ni.in --set noncollinear_gga=kubler --save ni-kubler.npz
# a saved state (the tool's own .npz, or the xxxiii3 harness's, which needs --ours-conv-thr)
python3 tools/compare_pwx.py compare runs/ni.save --pwx-out runs/ni.out --ours ni-kubler.npz
# pw.x serial on the same text; --both changes the text of both codes (the LDA arm)
python3 tools/compare_pwx.py run-pwx ni.in --workdir runs --prefix ni-lda --both input_dft=pz \
    --pwx /l/ladovj1/qe-7.5/bin/pw.x
python3 tools/compare_pwx.py run-ours ni.in --both input_dft=pz --save ni-lda.npz
```

What the table holds, row by row: `conv_thr`, the iteration count and whether it converged,
the last accuracy, the verdict on the accuracy history (`converged`, `converged on a floor`,
`floor`, `not converged`), the total and dE (marked unconverged when either side is), the
magnetization and dm, the k-points (shared, only in `pw.x`'s wedge, only in ours), max and
median |d eps| over the shared points and the lowest bands, the max over occupied states
alone (`wg/wk >= 0.01`), the max at the folded points, and the eigenvalue noise
`sqrt(accuracy)`. The lines under the table name the worst (k, band) with its occupation, any
fold that took an operation of the lattice rather than of the crystal, and the verdict.

On a machine here every Python goes through `tools/local/py1.sh` (one at a time, 4 GB), and a
script run from a worktree needs `PYTHONPATH=<worktree>`.

## The checklist that turns a gap into a cause

Work through it in this order. Each item has produced a wrong conclusion here at least once.

1. **The same input text and the same datasets.** Run both codes from one text, with only
   `prefix`, `outdir` and `pseudo_dir` changed (`run_pwx` writes those into `&control`).
   An override that `pw.x` does not know, such as `noncollinear_gga`, goes to this code alone
   (`--set`). A change of physics, such as `input_dft = 'pz'`, goes to both (`--both`), or the
   two runs are two calculations.
2. **The XML, never the printed decimals.** `pw.x` prints eigenvalues with four decimals in eV,
   so its text output cannot tell 5e-5 eV from zero. `data-file-schema.xml` holds them in
   Hartree at full precision, and its `conv_thr` and `scf_error` are in Hartree too (the tool
   converts). The text output is read only for the per-iteration accuracy, which the XML does
   not keep. A `projwfc.x` comparison has no XML for its projections: its eigenvalues come off
   its print at the 5e-5 eV rounding, and the projections and PDOS from `filproj` and the
   `pdos_*` files, as `notes/incompat/xxxiii3-harness/compare_qe.py` does it (with the wrong
   symmetrisation rules as controls).
3. **The wedges differ, so match by coordinates and fold the rest.** Each code reduces the grid
   with its own symmetry search and can keep another member of a star. On fcc Ni with the
   moment along z, 19 of 30 points share coordinates and the other 11 are images under the
   four-fold axis along the moment. Matching by index compares different points. The tool
   folds each point only `pw.x` holds by `pw.x`'s own crystal operations (k -> -k where an
   operation carries time reversal) and checks the fold by its eigenvalues. An operation of
   the lattice that is not in the magnetic group reads 1.5e-2 to 0.18 eV on that cell, so a
   fold that does not verify is said, never averaged in.
4. **A magnetic spin-orbit GGA takes `noncollinear_gga = 'kubler'`.** The default `'grad_m'`
   writes the gradient correction in the invariants of `grad n` and `grad m_k`, while `pw.x`
   evaluates it on `n +- |m|` (Kubler). They are one functional for a collinear texture only,
   and spin-orbit coupling always turns `m` a little in space. Without the override the gap is
   the functional, whatever else is or is not wrong (nickel 3.9e-4 against 1.8e-6 eV, cobalt
   1.4e-2 against 1.7e-4).
5. **Each code's `conv_thr` floor.** The eigenvalues carry about `sqrt(accuracy)` Ry of error,
   since the accuracy is second order in the density and an eigenvalue first order: 1e-13 gives
   4e-6 eV against 1.8e-6 measured, 1e-12 gives 1.4e-5 against 1.6e-5. A gap at or below that
   noise says nothing until both codes are tightened. A run can also stall: the Kubler form on
   hcp Co sits between 6e-11 and 4e-9 Ry from iteration 16 on and stops at 100 in `pw.x` and at
   200 here, so at 1e-13 neither converges, and the 1.4e-5 eV between them is agreement to that
   floor. At `conv_thr = 1e-10`, which sits inside that floor, this code took 30 iterations
   against `pw.x`'s 17; the record reads that as each code meeting 1e-10 when its bounce dips
   below it, which was not measured. The tool calls these `floor` and `converged on a floor`,
   and it can say so only from a saved accuracy history: the record's states have none, so
   that pair reads `converged` on both sides.
   **An unconverged total is first order in the density error**, unless it is the
   Harris-Foulkes one, which this code reports for a run that stopped without converging
   (P200). The two codes do not build that total the same way: `pw.x`'s `etot` adds
   `delta_escf` at the mixed density (`electrons.f90`), and its "Harris-Foulkes estimate" line
   is printed only with `verbosity = 'high'` (`iverbosity > 1` in `print_energies`), which the
   record's runs did not set. So a dE between two unconverged runs (1.4e-5 Ry on the cobalt
   floor) is a reading of the floor, not a gap.
6. **An LDA arm as the control.** The same cell with `input_dft = 'pz'` in both codes has no
   gradient term at all. If it agrees and the GGA does not, the cause is in the gradient term.
   On nickel the LDA arm reads 1.2e-5 eV at 1e-12, which is the `'kubler'` gap, and that is what
   showed the rest of the spinor SCF was fine.
7. **An A/B that would have read differently under the other hypothesis**
   (`.claude/skills/trap-check/traps.md`, "a confirming number counts only if the alternative
   hypothesis would have read differently"). Before you write down a cause, say what the gap
   would have been if the cause were another one, and run the arm that tells them apart: the
   functional against the SCF (the LDA arm), a convergence floor against a defect (tighten
   `conv_thr` in both and see whether the gap follows `sqrt(accuracy)` down), a wedge against a
   symmetriser (the same cell with `nosym`). A gap that stays where it is under a change that
   should have moved it is the answer; a gap that moves with `conv_thr` is not a defect.

## Where the binaries are

- **This workstation**: the vendored `pw.x` 7.5 under `quantum_espresso/` has **no libxc and no
  HDF5** (`CLAUDE.local.md`), so `input_dft = 'tb09'` and a `charge-density.hdf5` cannot run or
  be read here. Built-in functionals (LDA, the PBE family, TPSS) run.
- **D22**: `pw.x` 7.5 is `/l/ladovj1/qe-7.5/bin/pw.x`, serial, run one per slot through
  `/l/ladovj1/review/guide/slot.sh` (the `remote-runs` skill, and `docs/d22-notes.local.md`).
  It prints `Authorization required, but no authorization protocol specified` at its start and
  then runs normally. A one-atom Ni spinor SCF at 45 Ry on 6x6x6 takes 14 to 16 s there.
- The runs of the record are on D22 under `/l/ladovj1/review/xxxiii3/runs/` (the `.save`
  directories, the `.out` files and this code's states as `*-ours.npz`), and the smallest of
  them are committed, gzipped, in `tests/data/qe/compare_pwx/`.

## The test

`tests/unit/test_compare_pwx.py` (fast, under two seconds) runs the tool on those committed
files: every committed `pw.x` XML reads, the nickel row of the record comes out (19 shared, 11
folded, 1.81e-6 eV), shuffling this code's points changes nothing, a broken fold and a fold by
an operation outside the magnetic group are both said, an image under a time-reversed operation
folds with k -> -k and misses without the flag, the cobalt history reads as a floor where
nickel's and a slow descent do not, a saved state keeps its history, and `'grad_m'` reads as a
cause where `'kubler'` reads as noise.
