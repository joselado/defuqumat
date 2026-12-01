#!/bin/bash
# The Born charges inside the Raman call (vibrational_spectrum's default, infrared=True),
# walked against whole-k, for a spinor: the walked Born split has its own spinor branch
# (response/chunked.py:709-719).
R=/l/ladovj1/review/sraman/run5.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/alasfr-walk1.log 2>/dev/null; do sleep 30; done
bash $R alas-born-whole whole alas-raman alas --k=2 --noncolin --born --no-matrix
bash $R alas-born-walk3 walk alas-raman alas --k=2 --noncolin --kb=3 --born --no-matrix
bash $R sius-born-whole whole si-us-nosym sius --noncolin --born --no-matrix
bash $R sius-born-walk3 walk si-us-nosym sius --noncolin --kb=3 --proto --born --no-matrix
A="alas-epsilon-us-soc alasfr --k=2 --ecut=20 --ecutrho=160"
bash $R alasfr-born-whole whole $A --born --no-matrix
bash $R alasfr-born-walk3 walk $A --kb=3 --proto --born --no-matrix
