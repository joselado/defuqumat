#!/bin/bash
# The baselines step 1 of the plan was missing (the second read, finding 6), from the base
# tree w-sramanwalk1 (b8573f65, master's package): the walked Born charges and the walked
# piezoelectric tensor of a collinear PAW cell, and the walked piezoelectric tensor of the
# fully relativistic ultrasoft AlAs spinor. Each arm twice, into out/ and out-null/, for the
# null of the bit comparison. Run folder /l/ladovj1/review/sraman2/.
W=/l/ladovj1/w-sramanwalk1
D=/l/ladovj1/review/sraman2
S=/l/ladovj1/review/guide/slot.sh
mkdir -p $D/out $D/out-null
cp -n /l/ladovj1/review/sraman/out/alasfr-ground.npz $D/out/
run() { # run <log> <out> <probe args...>
    local log=$1 out=$2; shift 2
    bash $S $W . $D/$log.log $D/probe.py "$@" --out=$D/$out > /dev/null 2>&1 < /dev/null
}
run base-basepaw-ground out ground alas-piezo-tiny-paw basepaw
cp $D/out/basepaw-ground.npz $D/out-null/
cp $D/out/alasfr-ground.npz $D/out-null/
run base-basepaw-born out walk alas-piezo-tiny-paw basepaw --kb=3 --born --no-matrix --real &
run base-basepaw-piezo out piezo alas-piezo-tiny-paw basepaw --kb=3 &
wait
run base-alasfr-piezo out piezo alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160 --kb=3 &
run null-basepaw-born out-null walk alas-piezo-tiny-paw basepaw --kb=3 --born --no-matrix --real &
wait
run null-basepaw-piezo out-null piezo alas-piezo-tiny-paw basepaw --kb=3 &
run null-alasfr-piezo out-null piezo alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160 --kb=3 &
wait
echo "# chain done $(date '+%F %T')"
