#!/bin/bash
# run.sh <tag-of-log> <probe args...>: one probe arm in a D22 slot, in the foreground.
# The worktree is at b8573f65, which has the package of master 2f0d9027 (no diff under defuqumat/).
W=/l/ladovj1/w-sramanwalk1
D=/l/ladovj1/review/sraman
LOG=$1; shift
bash /l/ladovj1/review/guide/slot.sh $W . $D/$LOG.log $D/probe5.py "$@" --out=$D/out > /dev/null 2>&1 < /dev/null
