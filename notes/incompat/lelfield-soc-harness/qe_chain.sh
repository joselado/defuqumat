#!/usr/bin/env bash
# The pw_electric chain of a lelfield input through serial pw.x 7.5:
# efield = 0 from random states, then each field in turn from the state before it.
# Usage: qe_chain.sh <case> <outdir> [field ...]   (default fields: 0.001 0.002)
# Writes <outdir>/<case>-zero.out and <outdir>/<case>-<i>.out (i = 1, 2, ...).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
QE=${DEFUQUMAT_QE_ROOT:?export DEFUQUMAT_QE_ROOT}
case=$1; out=$2; shift 2
if [ $# -eq 0 ]; then fields=(0.001 0.002); else fields=("$@"); fi
mkdir -p "$out"
src="$REPO/tests/data/qe/$case.in"
prep() {  # <efield> <random|file>
  sed -e "s|&control|\&control\n    pseudo_dir = '$REPO/tests/data/pseudo', outdir = '$out/tmp'|" \
      -e "s|efield=0.001|efield=$1|" \
      -e "s|conv_thr = 1.0d-13|conv_thr = ${CONV_THR:-1.0d-13}|" "$src" |
  if [ "$2" = file ]; then
    sed -e "s|startingwfc = 'random'|startingwfc = 'file', startingpot = 'file'|"
  else cat; fi
}
export OMP_NUM_THREADS=1
prep 0.0 random > "$out/$case-zero.in"
/usr/bin/time -f "%e s" "$QE/bin/pw.x" < "$out/$case-zero.in" > "$out/$case-zero.out"
i=1
for e in "${fields[@]}"; do
  prep "$e" file > "$out/$case-$i.in"
  /usr/bin/time -f "%e s" "$QE/bin/pw.x" < "$out/$case-$i.in" > "$out/$case-$i.out"
  i=$((i + 1))
done
