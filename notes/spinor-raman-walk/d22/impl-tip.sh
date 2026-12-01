#!/bin/bash
# The card and the subset at the branch tip (w-sramanw2), with --real: no routing patched, so
# the lifted lines of _spinor_walk_lacks are what lets each arm walk (the arms of impl-lanes.sh
# b and impl-gpu.sh ran at e44ee8a3 with the lines bypassed by the probe).
#   impl-tip.sh cpu   the two subset arms in D22 slots
#   impl-tip.sh gpu   the two card arms on the RTX A2000, kernel cache off
W=/l/ladovj1/w-sramanw2
D=/l/ladovj1/review/sraman2
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
mkdir -p $D/out-tip $D/out-tip-gpu
cp -n /l/ladovj1/review/sraman/out/alasfr-ground.npz $D/out-tip/ 2>/dev/null
cp -n /l/ladovj1/review/sraman/out/alasfr-ground.npz $D/out-tip-gpu/ 2>/dev/null
case $1 in
cpu)
    run() { local log=$1; shift
        bash /l/ladovj1/review/guide/slot.sh $W . $D/$log.log $D/probe.py "$@" --out=$D/out-tip > /dev/null 2>&1 < /dev/null; }
    run tip-alasfr-std-walk1-atoms0 walk $A --kb=1 --standalone --atoms=0 --real &
    run tip-alasfr-walk1-atoms0 walk $A --kb=1 --atoms=0 --real &
    wait
    ;;
gpu)
    arm() { local log=$1; shift
        echo "# gpu $log $(date '+%F %T'): $*" > $D/$log.log
        local start=$(date +%s)
        (cd $W; env -u JAX_PLATFORMS PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=off \
            XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 1 \
            /l/ladovj1/venv/bin/python -u $D/probe.py "$@" --out=$D/out-tip-gpu) >> $D/$log.log 2>&1
        echo "# exit $? after $(( $(date +%s) - start )) s" >> $D/$log.log
    }
    arm tip-gpu-alasfr-walk1 walk $A --kb=1 --real
    arm tip-gpu-alasfr-std-walk1 walk $A --kb=1 --standalone --real
    ;;
esac
echo "# tip $1 done $(date '+%F %T')"
