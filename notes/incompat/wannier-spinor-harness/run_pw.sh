#!/usr/bin/env bash
# run_pw.sh <case dir> <input> <output>: serial pw.x (or another QE binary via BIN) inside the case dir.
set -e
export DEFUQUMAT_QE_ROOT=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/quantum_espresso/qe-7.5-ReleasePack/qe-7.5
BIN=${BIN:-pw.x}
cd "$1"
start=$(date +%s)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$DEFUQUMAT_QE_ROOT/bin/$BIN" -in "$2" > "$3"
end=$(date +%s)
echo "$BIN $2 took $((end - start)) s"
