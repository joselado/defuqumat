#!/bin/bash
# Trigonal Se with spin-orbit coupling at 12 Ry, chosen for cost (a route identity holds at any cutoff).
R=/l/ladovj1/review/sraman/run.sh
bash $R se12-ground ground se-trigonal-soc se12 --ecut=12 --conv=1e-13
bash $R se12-whole whole se-trigonal-soc se12 --ecut=12
bash $R se12-walk1 walk se-trigonal-soc se12 --ecut=12 --kb=1
bash $R se12-walk3 walk se-trigonal-soc se12 --ecut=12 --kb=3
