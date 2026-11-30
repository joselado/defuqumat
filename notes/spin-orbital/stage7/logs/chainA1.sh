#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxP.log run_soc.py cplxP --kmesh 2 --axis 111
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxA.log run_soc.py cplxA --kmesh 2 --axis 111
bash $S $W notes/spin-orbital/stage7 $L/k2_1-10_cplxP.log run_soc.py cplxP --kmesh 2 --axis 1-10
