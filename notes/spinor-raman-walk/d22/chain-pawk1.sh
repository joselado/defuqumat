#!/bin/bash
# The PAW AlAs spinor at one k-point, where the whole-k route fits a slot: the reference the
# 8 k-point cell cannot give (its whole-k route is the kill on record). The walk is one chunk.
R=/l/ladovj1/review/sraman/run5.sh
A="alas-piezo-tiny-paw alaspawk1 --k=1 --noncolin"
bash $R alaspawk1-ground ground $A
bash $R alaspawk1-walk1 walk $A --kb=1 --proto
bash $R alaspawk1-whole whole $A
