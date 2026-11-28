#!/usr/bin/env bash
# The mutants of notes/incompat/kpm-spiral.md section 10, each applied to the committed code,
# the fast tests run, the code restored with git checkout. Usage: run_mutants.sh <worktree> [m...]
# One Python at a time through tools/local/py1.sh. m2 (P203's splice) also runs P203's own file.
set -u
W=$(cd "$1" && pwd)
shift
M=$W/notes/incompat/kpm-spiral-harness/mutants
PY=${PY1:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh}
export PYTHONPATH=$W PY1_WAIT=1800
cd "$W" || exit 1
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  names=($(ls "$M"/m*.patch | xargs -n1 basename | sed 's/\.patch$//'))
fi
for name in "${names[@]}"; do
  log=$M/$name.log
  if ! git diff --quiet -- defuqumat; then echo "defuqumat is not clean, stop"; exit 1; fi
  git apply "$M/$name.patch" || { echo "$name: patch does not apply" > "$log"; continue; }
  {
    echo "mutant $name: git diff of defuqumat/"
    git diff -- defuqumat
    "$PY" -c "import defuqumat; print('defuqumat from', defuqumat.__file__)"
    "$PY" -m pytest tests/unit/test_kpm_spiral.py -m 'not slow' -p no:cacheprovider -q 2>&1 \
      | grep -E "^FAILED|^ERROR|passed|failed"
    if [ "$name" = "m2-orbitals-unspliced" ]; then
      "$PY" -m pytest tests/unit/test_spiral_projections.py -m 'not slow' -p no:cacheprovider -q \
        2>&1 | grep -E "^FAILED|^ERROR|passed|failed"
    fi
  } > "$log" 2>&1
  git checkout -- defuqumat
  echo "$name: $(grep -cE '^FAILED|^ERROR' "$log") failing"
done
git diff --quiet -- defuqumat && echo "clean" || echo "NOT CLEAN"
