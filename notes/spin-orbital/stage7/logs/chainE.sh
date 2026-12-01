#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
until grep -q '^# exit' $L/k4_111_a1g.log 2>/dev/null; do sleep 20; done
bash $S $W notes/spin-orbital/stage7 $L/k2_111_a1g_c45.log run_soc.py a1g --kmesh 2 --axis 111 --ecut 45 360 --tag _c45
bash $S $W notes/spin-orbital/stage7 $L/k2_111_egp_b01.log run_soc.py egp --kmesh 2 --axis 111 --beta 0.1 --tag _b01
bash $S $W notes/spin-orbital/stage7 $L/k4_111_egp.log run_soc.py egp --kmesh 4 --axis 111 --beta 0.1 --maxit 200 --from runs/k2_111_egp_b01.npz --tag _from2
