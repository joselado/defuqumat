#!/usr/bin/env bash
# Verifier: each mutation of mutate.py against the fast tests of the files it touches.
# usage: mutrun.sh <log> <mutation>[ <mutation> ...]     (the name "none" is the baseline)
# Every python goes through the session's py1.sh; the source is restored after each run.
set -u
W=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/agent-a8749b6200339305c
PY1=/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad/py1.sh
LOG=$1; shift
cd "$W" || exit 1
export PYTHONPATH=$W DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
export OMP_NUM_THREADS=4 PY1_WAIT=3600
FILES=${MUT_FILES:-"tests/unit/test_wedge_refusals.py tests/unit/test_conductivity_machinery.py tests/unit/test_shg_machinery.py tests/unit/test_stm_machinery.py tests/unit/test_photocurrent_machinery.py tests/unit/test_quantum_metric.py"}
for m in "$@"; do
  if [ -n "$(git status --short -- defuqumat/)" ]; then echo "dirty source before $m, stop" >> "$LOG"; exit 1; fi
  echo "=== $m $(date +%T)" >> "$LOG"
  if [ "$m" != none ]; then
    "$PY1" notes/incompat/magwedge-ver/mutate.py "$m" >> "$LOG" 2>&1 || { echo "apply failed" >> "$LOG"; git checkout -- defuqumat/; continue; }
  fi
  start=$(date +%s)
  "$PY1" -m pytest -m 'not slow' -q -rs -p no:cacheprovider --tb=line $FILES > /tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad/mut-$m.out 2>&1
  rc=$?
  git checkout -- defuqumat/
  echo "exit $rc in $(( $(date +%s) - start )) s" >> "$LOG"
  grep -E "^(FAILED|ERROR)|passed|failed|^/.*Error|^E " /tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/3d37ee5e-fa47-493f-95ac-b3c315b9a589/scratchpad/mut-$m.out | head -12 >> "$LOG"
done
git status --short -- defuqumat/ >> "$LOG"
echo "=== done $(date +%T)" >> "$LOG"
