#!/bin/bash
# What chain-wedge and chain-pawk1 had left when they were stopped at 22:24 (D22 was out of
# memory beside another project's uncapped test run), as one chain after chain-std:
# the PAW AlAs spinor at one k-point, the relativistic ultrasoft wedge (3 points, so a chunk of
# 2 pads), and the nspin = 1 baselines of step 0.
R=/l/ladovj1/review/sraman/run5.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/alasfr-std-walk1.log 2>/dev/null; do sleep 30; done
A="alas-piezo-tiny-paw alaspawk1 --k=1 --noncolin"
bash $R alaspawk1-ground ground $A
bash $R alaspawk1-walk1 walk $A --kb=1 --proto
bash $R alaspawk1-whole whole $A
A="alas-epsilon-us-soc alasfrw --wedge --k=2 --ecut=20 --ecutrho=160"
bash $R alasfrw-whole whole $A
bash $R alasfrw-walk2 walk $A --kb=2 --proto
for c in si-electrostriction si-us-nosym si-paw-nosym; do
  bash $R base-$c-ground ground $c base-$c
  bash $R base-$c-walk3 walk $c base-$c --kb=3
  bash $R base-$c-whole whole $c base-$c
done
