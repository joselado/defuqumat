#!/bin/bash
# clean-arm.sh <tag> <cap> <cpu> <probe args...>: one arm in a fresh process with the compiled
# kernel cache off (DEFUQUMAT_CACHE_DIR=off), under its own scope, outside the queue. For a
# memory number: a peak says what the cache held (CLAUDE.md, "Performance"), so the
# acceptance numbers are taken with nothing in it.
TAG=$1; CAP=$2; CPU=$3; shift 3
W=/l/ladovj1/w-sramanwalk1; D=/l/ladovj1/review/sraman
cd $W
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=off
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEFUQUMAT_THREADS=1
echo "# clean $TAG cap $CAP cpu $CPU cache off $(date '+%F %T'): $*" > $D/$TAG.log
start=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 taskset -c $CPU /l/ladovj1/venv/bin/python -u $D/probe5.py "$@" --out=$D/out-clean >> $D/$TAG.log 2>&1
echo "# exit $? after $(( $(date +%s) - start )) s" >> $D/$TAG.log
