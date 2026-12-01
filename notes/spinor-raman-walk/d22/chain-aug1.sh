#!/bin/bash
# The augmented spinors with the prototype passes (probe2.py --proto): ultrasoft and PAW silicon
# without spin-orbit coupling, then the PAW AlAs cell whose whole-k spinor Raman died at 6 GB.
R=/l/ladovj1/review/sraman/run2.sh
bash $R sius-walk1-bare walk si-us-nosym sius --noncolin --kb=1 --tr2=1e-14 --thr=1e-10 --allow
bash $R sius-whole whole si-us-nosym sius --noncolin
bash $R sius-walk1 walk si-us-nosym sius --noncolin --kb=1 --proto
bash $R sius-walk3 walk si-us-nosym sius --noncolin --kb=3 --proto
bash $R sipaw-ground ground si-paw-nosym sipaw --noncolin
bash $R sipaw-whole whole si-paw-nosym sipaw --noncolin
bash $R sipaw-walk1 walk si-paw-nosym sipaw --noncolin --kb=1 --proto
bash $R sipaw-walk3 walk si-paw-nosym sipaw --noncolin --kb=3 --proto
bash $R alaspaw-ground ground alas-piezo-tiny-paw alaspaw --noncolin
bash $R alaspaw-walk1 walk alas-piezo-tiny-paw alaspaw --noncolin --kb=1 --proto
bash $R alaspaw-walk3 walk alas-piezo-tiny-paw alaspaw --noncolin --kb=3 --proto
bash $R alaspaw-whole whole alas-piezo-tiny-paw alaspaw --noncolin
