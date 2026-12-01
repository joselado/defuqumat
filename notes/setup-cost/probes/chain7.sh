#!/bin/bash
R=/l/ladovj1/review/setup
N=/l/ladovj1/w-setup2/notes/setup-cost
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup2 . $R/ab3-conv.log $N/ab.py $R/ab3 0 oldconv=/l/ladovj1/w-setup1 newconv=/l/ladovj1/w-setup2 -- --sym sym --iterations 100
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup2 . $R/ab3-convn.log $N/ab.py $R/ab3 0 oldconvn=/l/ladovj1/w-setup1 newconvn=/l/ladovj1/w-setup2 -- --sym nosym --iterations 100
