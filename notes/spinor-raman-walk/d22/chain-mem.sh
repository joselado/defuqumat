#!/bin/bash
# The memory number on the cell of the recorded kill (alas-piezo-tiny-paw.in as a spinor,
# OPEN XXXIV item 2): the prototype walk at 27 k-points in a slot (8 k-points is chain-aug1's),
# both at loose stops, since a peak does not depend on the stop.
R=/l/ladovj1/review/sraman/run4.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/alaspaw-ground.log 2>/dev/null; do sleep 30; done
bash $R alaspaw27-ground ground alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin
bash $R alaspaw27-walk1 walk alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin --kb=1 --proto --tr2=1e-14 --thr=1e-10 --allow
