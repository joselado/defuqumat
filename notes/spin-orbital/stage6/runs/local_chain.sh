#!/bin/bash
# The cheap hydrogen runs of Stage 6, on the workstation under one py1 lock.
cd "$(dirname "$0")"
export PYTHONPATH=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/spin-orbital-transport
for args in "frozen.py curvature h_u" "frozen.py box" "walk.py h" "frozen.py curvature h_plain" "start_from.py h_u"; do
  name=$(echo $args | tr ' ' '_' | sed 's/\.py//')
  python3 -u $args > local_$name.log 2>&1
  echo "$args exit $?" >> local_chain.status
done
