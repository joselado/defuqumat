#!/bin/bash
# The dynamical matrix solved by dynamical_matrix itself (get_phonons' route), walked against
# whole-k: norm-conserving AlAs as a spinor, ultrasoft silicon as a spinor, and the fully
# relativistic ultrasoft AlAs pair. Starts after chain-aug1, to leave a slot of the pool free.
R=/l/ladovj1/review/sraman/run3.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/alaspaw-whole.log 2>/dev/null; do sleep 30; done
bash $R alas-std-whole whole alas-raman alas --k=2 --noncolin --standalone
bash $R alas-std-walk1 walk alas-raman alas --k=2 --noncolin --kb=1 --standalone
bash $R alas-std-walk3 walk alas-raman alas --k=2 --noncolin --kb=3 --standalone
bash $R sius-std-whole whole si-us-nosym sius --noncolin --standalone
bash $R sius-std-walk3 walk si-us-nosym sius --noncolin --kb=3 --proto --standalone
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
until grep -q '^# exit' /l/ladovj1/review/sraman/alasfr-ground.log 2>/dev/null; do sleep 30; done
bash $R alasfr-std-whole whole $A --standalone
bash $R alasfr-std-walk1 walk $A --kb=1 --proto --standalone
