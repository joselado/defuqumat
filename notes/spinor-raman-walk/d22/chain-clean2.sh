#!/bin/bash
# The same four cache-off arms on a cell with a larger sphere, where the k axis is a visible
# part of the working set: norm-conserving AlAs as a spinor at 25 Ry (npwx = 634), 8 and 27
# k-points, the Raman step alone, tr2 = 1e-14 and a CG threshold of 1e-10. No prototype is
# needed for a norm-conserving spinor. One at a time on CPU 2.
C=/l/ladovj1/review/sraman/clean-arm.sh
D=/l/ladovj1/review/sraman
cp $D/out/alas25k2-ground.npz $D/out/alas25k3-ground.npz $D/out-clean/
L="--noncolin --ecut=25 --tr2=1e-14 --thr=1e-10 --allow --no-matrix"
bash $C clean-alas25k2-walk1 6G 2 walk alas-raman alas25k2 --k=2 --kb=1 $L
bash $C clean-alas25k2-whole 6G 2 whole alas-raman alas25k2 --k=2 $L
bash $C clean-alas25k3-walk1 6G 2 walk alas-raman alas25k3 --k=3 --kb=1 $L
bash $C clean-alas25k3-whole 6G 2 whole alas-raman alas25k3 --k=3 $L
