#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
bash $S $W notes/spin-orbital/stage7 $L/k2_111_egp_c45.log run_soc.py egp --kmesh 2 --axis 111 --ecut 45 360 --maxit 150 --from runs/k2_111_egp.npz --tag _c45
