#!/bin/bash
# The same cell walked, one k-point a chunk, then three (pads on 8 points).
R=/l/ladovj1/review/sraman/run.sh
until grep -q '^# exit' /l/ladovj1/review/sraman/se20-ground.log 2>/dev/null; do sleep 20; done
bash $R se20-walk1 walk se-trigonal-soc se20 --kb=1
bash $R se20-walk3 walk se-trigonal-soc se20 --kb=3
