#!/bin/bash
# The basis-step checks of Stage 6b at a higher cutoff, and the walk timed again.
cd "$(dirname "$0")"
export PYTHONPATH=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/.claude/worktrees/spin-orbital-transport
python3 -u walk.py h > local_walk_h2.log 2>&1; echo "walk exit $?" >> local_chain2.status
python3 -u frozen.py curvature h_u 40 0.04,0.08 > local_curv_h_u_40.log 2>&1; echo "curv exit $?" >> local_chain2.status
python3 -u frozen.py box h_box 40 > local_box_40.log 2>&1; echo "box exit $?" >> local_chain2.status
