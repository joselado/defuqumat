#!/bin/bash
# big-whole.sh <tag> <cap> <cpu> <probe args...>: one whole-k arm outside the queue, under its
# own scope, for a route that does not fit a 6 GB slot. One at a time.
TAG=$1; CAP=$2; CPU=$3; shift 3
W=/l/ladovj1/w-sramanwalk1; D=/l/ladovj1/review/sraman
cd $W
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=/l/ladovj1/jaxcache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEFUQUMAT_THREADS=1
echo "# big $TAG cap $CAP cpu $CPU $(date '+%F %T'): $*" > $D/$TAG.log
start=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 taskset -c $CPU /l/ladovj1/venv/bin/python -u $D/probe4.py "$@" --out=$D/out >> $D/$TAG.log 2>&1
echo "# exit $? after $(( $(date +%s) - start )) s" >> $D/$TAG.log
