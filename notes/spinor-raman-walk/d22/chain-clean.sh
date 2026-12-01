#!/bin/bash
# The memory number of the plan on the cell of the recorded kill (alas-piezo-tiny-paw.in as a
# spinor), with the kernel cache off: walked (the prototype) and whole-k, at 8 and at 27
# k-points, one process each, one at a time, all at tr2 = 1e-14 and a CG threshold of 1e-10.
C=/l/ladovj1/review/sraman/clean-arm.sh
D=/l/ladovj1/review/sraman
until grep -q '^# exit' $D/alaspaw-whole-10g-tight.log 2>/dev/null; do sleep 20; done
mkdir -p $D/out-clean
cp $D/out/alaspaw-ground.npz $D/out/alaspaw27-ground.npz $D/out-clean/
L="--tr2=1e-14 --thr=1e-10 --allow --no-matrix"
bash $C clean-alaspaw8-walk1 6G 2 walk alas-piezo-tiny-paw alaspaw --noncolin --kb=1 --proto $L
bash $C clean-alaspaw8-whole 9G 2 whole alas-piezo-tiny-paw alaspaw --noncolin $L
bash $C clean-alaspaw27-walk1 6G 2 walk alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin --kb=1 --proto $L
bash $C clean-alaspaw27-whole 9G 2 whole alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin $L
