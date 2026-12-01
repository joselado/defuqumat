#!/bin/bash
# One slot only, after the wrong-rule controls: what the stopped chains (born, late) had left.
# D22 was out of memory twice this evening beside another project's uncapped test run
# (30 of 31.8 GB used at 22:30), so nothing here runs beside another arm of this folder.
R=/l/ladovj1/review/sraman/run5.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/alasfr-walk1-sep-transpose.log 2>/dev/null; do sleep 30; done
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
bash $R alasfr-born-whole whole $A --born --no-matrix
bash $R alasfr-born-walk3 walk $A --kb=3 --proto --born --no-matrix
A="alas-epsilon-us-soc alasfrw --wedge --k=2 --ecut=20 --ecutrho=160"
bash $R alasfrw-whole whole $A
bash $R alasfrw-walk2 walk $A --kb=2 --proto
A="alas-piezo-tiny-paw alaspawk1 --k=1 --noncolin"
bash $R alaspawk1-walk1 walk $A --kb=1 --proto
bash $R alaspawk1-whole whole $A
for c in si-electrostriction si-us-nosym si-paw-nosym; do
  bash $R base-$c-ground ground $c base-$c
  bash $R base-$c-walk3 walk $c base-$c --kb=3
  bash $R base-$c-whole whole $c base-$c
done
