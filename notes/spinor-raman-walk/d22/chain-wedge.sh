#!/bin/bash
# With the point group on (a symmetry-reduced k-set): norm-conserving AlAs as a spinor
# (alas-raman-wedge.in, 8 of 64 points), and the fully relativistic ultrasoft pair on 2 2 2.
# Then the nspin = 1 baselines of step 0 of the plan: the walked Raman tensors and matrix of
# the three cells of tests/regression/test_streamed_third.py, at k_batch = 3, before any edit.
R=/l/ladovj1/review/sraman/run4.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/se12-walk3.log 2>/dev/null; do sleep 30; done
bash $R alasw-ground ground alas-raman-wedge alasw --wedge --noncolin
bash $R alasw-whole whole alas-raman-wedge alasw --wedge --noncolin
bash $R alasw-walk3 walk alas-raman-wedge alasw --wedge --noncolin --kb=3
A="alas-epsilon-us-soc alasfrw --wedge --k=2 --ecut=20 --ecutrho=160"
bash $R alasfrw-ground ground $A --conv=1e-13
bash $R alasfrw-whole whole $A
bash $R alasfrw-walk3 walk $A --kb=3 --proto
for c in si-electrostriction si-us-nosym si-paw-nosym; do
  bash $R base-$c-ground ground $c base-$c
  bash $R base-$c-walk3 walk $c base-$c --kb=3
  bash $R base-$c-whole whole $c base-$c
done
