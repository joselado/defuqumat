#!/bin/bash
# cmp.sh <cell> [worktree letter]: the comparison arm, a few seconds of numpy on one core.
L=${2:-c}
W=/l/ladovj1/w-spinor-third-$L
export S3_OUT=/l/ladovj1/review/spinor-third/out JAX_PLATFORMS=cpu PYTHONPATH=$W
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 DEFUQUMAT_THREADS=1
cd $W && taskset -c 9 /l/ladovj1/venv/bin/python -u notes/incompat/spinor-third-harness/soc.py $1 compare 2>&1 | grep -v "^defuqumat from\|^route"
