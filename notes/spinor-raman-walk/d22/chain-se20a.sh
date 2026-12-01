#!/bin/bash
# Trigonal Se with spin-orbit coupling, the committed cell (20 Ry, 2 2 2): ground state, whole-k.
R=/l/ladovj1/review/sraman/run.sh
bash $R se20-ground ground se-trigonal-soc se20 --conv=1e-13
bash $R se20-whole whole se-trigonal-soc se20
