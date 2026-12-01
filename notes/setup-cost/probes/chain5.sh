#!/bin/bash
R=/l/ladovj1/review/setup
N=/l/ladovj1/w-setup2/notes/setup-cost
until grep -q '^# exit' $R/ab1-nosym.log; do sleep 15; done
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup2 . $R/sync2.log $N/profile_setup.py --sym nosym --sync --profile $R/ab1/new-sync.prof --out $R/ab1/new-sync.json
