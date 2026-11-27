#!/usr/bin/env bash
# Apply each mutation patch, run the fast tests named, record the outcome, revert.
# Run from the worktree root: PY1=<py1.sh> bash run_mutations.sh <log> <pytest selection...> -- <patch names...>
set -uo pipefail
ROOT=$(pwd)
DIR=$ROOT/notes/incompat/spiral-forces-verify
LOG=$1
shift
TESTS=()
while [ "$1" != "--" ]; do TESTS+=("$1"); shift; done
shift
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
export PY1_WAIT=${PY1_WAIT:-3000}
for name in "$@"; do
  patch=$DIR/mutations/$name.patch
  git apply -p1 "$patch" || { echo "$name: does not apply" | tee -a "$LOG"; continue; }
  echo "=== $name $(date +%T)" >> "$LOG"
  "$PY1" -m pytest -m 'not slow' -rs -q -p no:cacheprovider "${TESTS[@]}" > "$DIR/mutations/$name.out" 2>&1
  rc=$?
  git apply -R -p1 "$patch"
  summary=$(grep -E "^(FAILED|ERROR)|passed|failed" "$DIR/mutations/$name.out" | tail -8)
  echo "$name rc=$rc" >> "$LOG"
  echo "$summary" >> "$LOG"
  if ! git diff --quiet -- defuqumat; then
    echo "TREE NOT CLEAN after $name" | tee -a "$LOG"
    exit 1
  fi
done
echo "=== done $(date +%T)" >> "$LOG"
