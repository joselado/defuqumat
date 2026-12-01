#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
bash $S $W notes/spin-orbital/stage7 $L/k3_111_a1g.log run_soc.py a1g --kmesh 3 --axis 111 --from runs/k2_111_a1g.npz --tag _from2
bash $S $W notes/spin-orbital/stage7 $L/k3_111_cplxP.log run_soc.py cplxP --kmesh 3 --axis 111 --from runs/k2_111_cplxP.npz --tag _from2
