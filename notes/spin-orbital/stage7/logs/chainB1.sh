#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
bash $S $W notes/spin-orbital/stage7 $L/k2_111_a1g.log run_soc.py a1g --kmesh 2 --axis 111
bash $S $W notes/spin-orbital/stage7 $L/k2_111_egp.log run_soc.py egp --kmesh 2 --axis 111
bash $S $W notes/spin-orbital/stage7 $L/k2_1-10_a1g.log run_soc.py a1g --kmesh 2 --axis 1-10
