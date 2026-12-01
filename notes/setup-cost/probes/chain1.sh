#!/bin/bash
# Stage 9a, round 1: the baseline on master's code (w-setup1), nosym and sym, one slot.
R=/l/ladovj1/review/setup
W=/l/ladovj1/w-setup1
cd $R
bash /l/ladovj1/review/guide/slot.sh $W . $R/base.log $R/series_base.py
