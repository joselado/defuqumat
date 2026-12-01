#!/bin/bash
# The arms of steps 1 to 4 on the branch's code (w-sramanw1), in three lanes of D22 slots.
#   lane a: the bit identities of steps 1 and 2 (collinear Raman and matrix, collinear and
#           spinor Born charges, collinear and spinor piezoelectric tensor) and of step 3
#           (the whole-k spinor arms with memory_mode='speed');
#   lane b: the regimes of the second read's finding 1 (a device store, an atoms= subset);
#   lane c: the route identities of the plan's table with --real (no routing patched).
# Usage: impl-lanes.sh a|b|c. Every arm reads a ground state of the planning (out/ of
# /l/ladovj1/review/sraman) copied into out-new/.
W=/l/ladovj1/w-sramanw1
D=/l/ladovj1/review/sraman2
S=/l/ladovj1/review/guide/slot.sh
mkdir -p $D/out-new
for g in /l/ladovj1/review/sraman/out/*-ground.npz $D/out/basepaw-ground.npz; do
    [ -e $D/out-new/$(basename $g) ] || cp $g $D/out-new/
done
run() { local log=$1; shift
    bash $S $W . $D/$log.log $D/probe.py "$@" --out=$D/out-new > /dev/null 2>&1 < /dev/null; }
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
case $1 in
a)
    run new-base-si-us-nosym-walk3 walk si-us-nosym base-si-us-nosym --kb=3 --real
    run new-base-si-paw-nosym-walk3 walk si-paw-nosym base-si-paw-nosym --kb=3 --real
    run new-base-si-electrostriction-walk3 walk si-electrostriction base-si-electrostriction --kb=3 --real
    run new-basepaw-born walk alas-piezo-tiny-paw basepaw --kb=3 --born --no-matrix --real
    run new-basepaw-piezo piezo alas-piezo-tiny-paw basepaw --kb=3
    run new-alasfr-piezo piezo $A --kb=3
    run new-alas-whole whole alas-raman alas --k=2 --noncolin
    ;;
b)
    run new-alasfr-std-walk1-device walk $A --kb=1 --standalone --device --real
    run new-alasfr-std-whole-atoms0 whole $A --standalone --atoms=0
    run new-alasfr-std-walk1-atoms0 walk $A --kb=1 --standalone --atoms=0
    run new-alasfr-whole-atoms0 whole $A --atoms=0
    run new-alasfr-walk1-atoms0 walk $A --kb=1 --atoms=0
    run new-alasfr-born-walk3 walk $A --kb=3 --born --no-matrix --real
    run new-sius-born-walk3 walk si-us-nosym sius --noncolin --kb=3 --born --no-matrix --real
    run new-alasfr-whole whole $A
    ;;
c)
    run new-alas-walk1 walk alas-raman alas --k=2 --noncolin --kb=1 --real
    run new-alas-walk3 walk alas-raman alas --k=2 --noncolin --kb=3 --real
    run new-alasfr-walk1 walk $A --kb=1 --real
    run new-alasfr-walk3 walk $A --kb=3 --real
    run new-alasfr-std-walk1 walk $A --kb=1 --standalone --real
    run new-sius-walk1 walk si-us-nosym sius --noncolin --kb=1 --real
    run new-sius-walk3 walk si-us-nosym sius --noncolin --kb=3 --real
    run new-sipaw-walk1 walk si-paw-nosym sipaw --noncolin --kb=1 --real
    run new-sipaw-walk3 walk si-paw-nosym sipaw --noncolin --kb=3 --real
    run new-alasw-walk3 walk alas-raman-wedge alasw --wedge --noncolin --kb=3 --real
    run new-alasfrw-walk2 walk alas-epsilon-us-soc alasfrw --wedge --k=2 --ecut=20 --ecutrho=160 --kb=2 --real
    run new-alas-std-walk1 walk alas-raman alas --k=2 --noncolin --kb=1 --standalone --real
    run new-alas-std-walk3 walk alas-raman alas --k=2 --noncolin --kb=3 --standalone --real
    run new-sius-std-walk3 walk si-us-nosym sius --noncolin --kb=3 --standalone --real
    run new-sipaww-std-walk3 walk si-epsilon-paw sipaww --wedge --noncolin --standalone --kb=3 --real
    run new-alaspawk1-walk1 walk alas-piezo-tiny-paw alaspawk1 --k=1 --noncolin --kb=1 --real
    run new-se12-walk1 walk se-trigonal-soc se12 --ecut=12 --kb=1 --real
    run new-alaspaw-walk3 walk alas-piezo-tiny-paw alaspaw --noncolin --kb=3 --real
    ;;
esac
echo "# lane $1 done $(date '+%F %T')"
