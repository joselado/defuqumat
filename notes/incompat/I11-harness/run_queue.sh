#!/usr/bin/env bash
# Run harness arms one after the other through the one-python wrapper, retrying an
# arm whose lock wait timed out (exit 75). Usage, from the worktree root:
#   PY1=<path to py1.sh> bash notes/incompat/I11-harness/run_queue.sh "si spinor whole" "us one" ...
# Each arm writes logs/<arm with dashes>.log; the queue writes logs/queue.log.
H=notes/incompat/I11-harness
export DEFUQUMAT_QE_ROOT=${DEFUQUMAT_QE_ROOT:-/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $H/logs
for arm in "$@"; do
  name=$(echo "$arm" | tr ' ' '-')
  for attempt in 1 2 3 4 5 6; do
    timeout 2400 "$PY1" $H/harness.py $arm > $H/logs/$name.log 2>&1
    rc=$?
    [ $rc -ne 75 ] && break
    echo "$(date +%T) $arm: lock busy, attempt $attempt" >> $H/logs/queue.log
  done
  echo "$(date +%T) $arm: rc=$rc" >> $H/logs/queue.log
done
echo "$(date +%T) queue done" >> $H/logs/queue.log
