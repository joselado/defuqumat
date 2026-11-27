#!/bin/bash
# job.sh <worktree> <tag> <harness script> <args...>: one harness arm in a slot, detached.
W=$1; TAG=$2; SCRIPT=$3; shift 3
D=/l/ladovj1/review/spinor-third
mkdir -p $D/out
export S3_OUT=${S3_OUT:-$D/out}
export DEFUQUMAT_QE_ROOT=/l/ladovj1/qe-7.5/qe-7.5
setsid -f nohup bash /l/ladovj1/review/guide/slot.sh $W . $D/$TAG.log $W/notes/incompat/spinor-third-harness/$SCRIPT "$@" > $D/$TAG.x.out 2>&1 < /dev/null
