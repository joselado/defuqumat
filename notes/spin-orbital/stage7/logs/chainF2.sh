#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
until grep -q '^# exit' $L/k2_111_cplxP_c45.log 2>/dev/null; do sleep 20; done
bash $S $W notes/spin-orbital/stage7 $L/k2_111_a1g_c60.log run_soc.py a1g --kmesh 2 --axis 111 --ecut 60 480 --tag _c60
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxP_c60.log run_soc.py cplxP --kmesh 2 --axis 111 --ecut 60 480 --tag _c60
bash $S $W notes/spin-orbital/stage7 $L/k4_111_a1g_c45.log run_soc.py a1g --kmesh 4 --axis 111 --ecut 45 360 --from runs/k2_111_a1g_c45.npz --tag _c45
bash $S $W notes/spin-orbital/stage7 $L/k4_111_cplxP_c45.log run_soc.py cplxP --kmesh 4 --axis 111 --ecut 45 360 --from runs/k2_111_cplxP_c45.npz --tag _c45
bash $S $W notes/spin-orbital/stage7 $L/k3_111_a1g.log run_soc.py a1g --kmesh 3 --axis 111 --from runs/k2_111_a1g.npz --tag _from2
bash $S $W notes/spin-orbital/stage7 $L/k3_111_cplxP.log run_soc.py cplxP --kmesh 3 --axis 111 --from runs/k2_111_cplxP.npz --tag _from2
