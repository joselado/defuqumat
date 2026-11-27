#!/usr/bin/env bash
# Run verifier arms one after the other through the one-python wrapper.
# Usage, from the worktree root:
#   PY1=<path to py1.sh> bash notes/incompat/I11-ver/run_queue.sh "floor" "afm" "se cur" ...
# An arm may carry environment settings before its name, e.g. "I11_TR2=1e-28 se tight".
# Each arm writes logs/<arm with spaces as dashes>.log; the queue writes logs/queue.log.
H=notes/incompat/I11-ver
export DEFUQUMAT_QE_ROOT=${DEFUQUMAT_QE_ROOT:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PY1_WAIT=${PY1_WAIT:-3000}
mkdir -p $H/logs
for arm in "$@"; do
  name=$(echo "$arm" | tr ' =' '--')
  for attempt in 1 2 3 4; do
    ( set -- $arm; envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
      timeout 3600 env "${envs[@]}" "$PY1" $H/harness.py "$@" ) > $H/logs/$name.log 2>&1
    rc=$?
    [ $rc -ne 75 ] && break
    echo "$(date +%T) $arm: lock busy, attempt $attempt" >> $H/logs/queue.log
  done
  echo "$(date +%T) $arm: rc=$rc" >> $H/logs/queue.log
done
echo "$(date +%T) queue done" >> $H/logs/queue.log
