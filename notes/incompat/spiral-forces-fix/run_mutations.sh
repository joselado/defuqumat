#!/usr/bin/env bash
# The fix round's two mutations of the displaced-table route (2026-11-27), from the worktree root:
#   PY1=<py1.sh> bash run_mutations.sh
# Each patch is applied, run against the fast tests that existed before the fix round and
# then against the new route test alone, and reverted; the tree is checked clean after each.
set -uo pipefail
L=notes/incompat/spiral-forces-fix
LOG=$L/mutations.log
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
export PY1_WAIT=${PY1_WAIT:-3000}
NEW=tests/unit/test_moved_cell_routes.py::test_a_moved_spiral_cell_stores_its_displaced_table
OLD=(tests/unit/test_stress_machinery.py tests/unit/test_spinor_refusals.py
     tests/unit/test_moved_cell_routes.py)
for name in M9-atcell-scanned-cross M10-strain-stored-cross; do
  git apply -p1 "$L/$name.patch" || { echo "$name: does not apply" | tee -a "$LOG"; continue; }
  echo "=== $name $(date +%T)" >> "$LOG"
  "$PY1" -m pytest -m 'not slow' -rfEs -q -p no:cacheprovider "${OLD[@]}" \
      --deselect "$NEW" > "$L/$name-old.out" 2>&1
  echo "$name, the fast tests before the fix round: rc=$? $(tail -1 "$L/$name-old.out")" >> "$LOG"
  "$PY1" -m pytest -m 'not slow' -rfEs -q -p no:cacheprovider "$NEW" > "$L/$name-new.out" 2>&1
  echo "$name, the new route test: rc=$? $(tail -1 "$L/$name-new.out")" >> "$LOG"
  git apply -R -p1 "$L/$name.patch"
  git diff --quiet -- defuqumat || { echo "TREE NOT CLEAN after $name" | tee -a "$LOG"; exit 1; }
done
echo "=== done $(date +%T)" >> "$LOG"
