#!/bin/bash
# The fully relativistic ultrasoft AlAs pair (alas-epsilon-us-soc.in on 2 2 2, 20/160 Ry, P202's
# cell): whole-k, the prototype walk, and the four wrong rules as controls.
R=/l/ladovj1/review/sraman/run2.sh
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
until grep -q '^# exit' /l/ladovj1/review/sraman/alas25k3-whole.log 2>/dev/null; do sleep 30; done
bash $R alasfr-ground ground $A --conv=1e-13
bash $R alasfr-whole whole $A
bash $R alasfr-walk1 walk $A --kb=1 --proto
bash $R alasfr-walk3 walk $A --kb=3 --proto
for m in mixed-scalar mixed-transpose sep-scalar sep-transpose; do
  bash $R alasfr-walk1-$m walk $A --kb=1 --proto --mutant=$m
done
