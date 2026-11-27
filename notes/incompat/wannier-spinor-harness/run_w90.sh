#!/usr/bin/env bash
# run_w90.sh <case dir> <seed> [-pp]: Wannier90 3.1.0 wannier90.x inside the case dir.
set -e
cd "$1"
start=$(date +%s)
OMP_NUM_THREADS=1 /u/40/ladovj1/data/Documents/programs/claude/wannierpy/wannier90-3.1.0/wannier90.x $3 "$2"
end=$(date +%s)
echo "wannier90.x $3 $2 took $((end - start)) s"
