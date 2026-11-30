#!/bin/bash
S=/l/ladovj1/review/guide/slot.sh
W=/l/ladovj1/w-sosoc1
L=/l/ladovj1/review/sosoc
bash $S $W notes/spin-orbital/stage7 $L/k2_111_a1g_c45r12.log run_soc.py a1g --kmesh 2 --axis 111 --ecut 45 540 --tag _c45r12
bash $S $W notes/spin-orbital/stage7 $L/k2_111_cplxP_c45r12.log run_soc.py cplxP --kmesh 2 --axis 111 --ecut 45 540 --tag _c45r12
