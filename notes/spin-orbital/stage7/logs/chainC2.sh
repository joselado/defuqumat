#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
until grep -q '^# exit' $L/k2_1-10_cplxP.log 2>/dev/null; do sleep 30; done
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxP_restart.log run_soc.py cplxP --kmesh 2 --axis 111 --from runs/k2_111_cplxP.npz --tag _restart
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxT.log run_soc.py cplxT --kmesh 2 --axis 111
bash $S $W notes/spin-orbital/stage7 $L/k4_111_cplxP.log run_soc.py cplxP --kmesh 4 --axis 111 --from runs/k2_111_cplxP.npz --tag _from2
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxP_c45.log run_soc.py cplxP --kmesh 2 --axis 111 --ecut 45 360 --tag _c45
