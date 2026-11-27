#!/usr/bin/env bash
# The fix round's fast tests, one process per group so the 4 GB cap is not reached by the
# compiled code of several files together (one process with all of them was killed at
# about 94 tests). From the worktree root:  PY1=<py1.sh> bash fast_tests.sh
set -uo pipefail
export PY1_WAIT=${PY1_WAIT:-3000}
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
L=notes/incompat/spiral-forces-fix/fast-tests.log
: > "$L"
run() {
  echo "=== $* $(date +%T)" >> "$L"
  "$PY1" -m pytest -m 'not slow' -rfEs -q -p no:cacheprovider --durations=5 "$@" >> "$L" 2>&1
  echo "--- rc=$? $(date +%T)" >> "$L"
}
run tests/unit/test_stress_machinery.py tests/unit/test_moved_cell_routes.py
run tests/unit/test_spinor_refusals.py
run tests/unit/test_calculator.py
run tests/unit/test_check_guide.py tests/regression/test_spiral_forces_augmented.py \
  "tests/unit/test_checkpoint_scope.py::test_a_child_does_not_read_the_checkpoint_of_its_parent" \
  "tests/unit/test_continuation_machinery.py::test_tau_crosses_untouched_when_the_magnetization_does" \
  "tests/unit/test_continuation_machinery.py::test_with_positions_freezes_the_fft_grid" \
  "tests/unit/test_continuation_machinery.py::test_with_positions_rebuilds_where_a_frozen_grid_would_be_unsound" \
  "tests/unit/test_projector_storage.py::test_the_dial_survives_into_a_derived_calculator" \
  "tests/unit/test_relax_carries_states.py::test_a_carried_start_does_not_lose_a_state_that_changes_sector"
echo "=== done $(date +%T)" >> "$L"
