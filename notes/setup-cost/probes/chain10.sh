#!/bin/bash
# The PAW one-centre term timed per call and the peak RSS, old against new, one slot each regime.
R=/l/ladovj1/review/setup
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup2 . $R/ab5-nosym.log $R/ab.py $R/ab5 2 old=/l/ladovj1/w-setup1 new=/l/ladovj1/w-setup2 -- --sym nosym
