#!/usr/bin/env bash
# One pytest call through the one-python wrapper, retried while the lock is busy (exit 75).
# Usage, from the worktree root: PY1=<py1.sh> bash notes/incompat/I11-harness/run_pytest.sh <log> <pytest args...>
log=$1; shift
export DEFUQUMAT_QE_ROOT=${DEFUQUMAT_QE_ROOT:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5}
for attempt in 1 2 3 4 5 6; do
  timeout 2400 "$PY1" -m pytest "$@" > "$log" 2>&1
  rc=$?
  [ $rc -ne 75 ] && break
done
echo "$(date +%T) pytest $log: rc=$rc" >> notes/incompat/I11-harness/logs/queue.log
