#!/bin/bash
R=/l/ladovj1/review/setup
N=/l/ladovj1/w-setup3/notes/setup-cost
until [ -f $R/ab3-convn.log ] && grep -q '^# exit' $R/ab3-convn.log; do sleep 15; done
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup3 . $R/ab4-nosym.log $N/ab.py $R/ab4 3 p256=/l/ladovj1/w-setup2 p1024=/l/ladovj1/w-setup3 -- --sym nosym
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup3 . $R/ab4-sym.log $N/ab.py $R/ab4 3 p256sym=/l/ladovj1/w-setup2 p1024sym=/l/ladovj1/w-setup3 -- --sym sym
