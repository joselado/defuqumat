#!/bin/bash
# The card arm of the second read's finding 1: the fully relativistic ultrasoft AlAs spinor
# walked on D22's RTX A2000 (memory mode on a card always walks), with the card line of
# phonon._spinor_walk_lacks bypassed by the probe (no --real), against the CPU whole-k arms
# of the planning. One arm at a time, outside the slot queue, the kernel cache off.
W=/l/ladovj1/w-sramanw1
D=/l/ladovj1/review/sraman2
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
mkdir -p $D/out-gpu
cp -n /l/ladovj1/review/sraman/out/alasfr-ground.npz $D/out-gpu/ 2>/dev/null
arm() { local log=$1; shift
    echo "# gpu $log $(date '+%F %T'): $*" > $D/$log.log
    local start=$(date +%s)
    (cd $W; env -u JAX_PLATFORMS PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=off \
        XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 1 \
        /l/ladovj1/venv/bin/python -u -c "import jax; print('backend', jax.default_backend(), jax.devices())" ) >> $D/$log.log 2>&1
    (cd $W; env -u JAX_PLATFORMS PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=off \
        XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 1 \
        /l/ladovj1/venv/bin/python -u $D/probe.py "$@" --out=$D/out-gpu) >> $D/$log.log 2>&1
    echo "# exit $? after $(( $(date +%s) - start )) s" >> $D/$log.log
}
arm gpu-alasfr-walk1 walk $A --kb=1
arm gpu-alasfr-std-walk1 walk $A --kb=1 --standalone
echo "# gpu lane done $(date '+%F %T')"
