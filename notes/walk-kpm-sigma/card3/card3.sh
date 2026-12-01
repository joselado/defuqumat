#!/usr/bin/env bash
# The card pairs of P227 at 0fab434b: master bae3ff06 against the branch, one GPU run at a time.
OUT=/l/ladovj1/review/walksig
SCRIPT=/l/ladovj1/w-walksig3/notes/walk-kpm-sigma/card_time.py
run() {  # label worktree dial [whole]
  local label=$1 tree=$2 dial=$3 extra=$4
  echo "# $(date +%T) start $label" >> $OUT/card3.log
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >> $OUT/card3.log
  PYTHONPATH=$tree DEFUQUMAT_CACHE_DIR=/l/ladovj1/jaxcache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    systemd-run --user --quiet --scope -p MemoryMax=8G -p MemorySwapMax=0 \
    taskset -c 0-3 /l/ladovj1/venv/bin/python -u $SCRIPT $label $dial 3 5 $extra \
    > $OUT/$label.out 2>&1
  echo "# $(date +%T) end $label exit $?" >> $OUT/card3.log
  grep -E "^label|RESULT|Error|error" $OUT/$label.out | grep -v Warning >> $OUT/card3.log
}
: > $OUT/card3.log
run m3-split /l/ladovj1/w-walksig0 bandsplit
run b3-split /l/ladovj1/w-walksig3 bandsplit
run m3-memory /l/ladovj1/w-walksig0 memory
run b3-memory /l/ladovj1/w-walksig3 memory
run m3-speed /l/ladovj1/w-walksig0 speed
run b3-speed /l/ladovj1/w-walksig3 speed
run b3-k1 /l/ladovj1/w-walksig3 kbatch=1
run m3-k1 /l/ladovj1/w-walksig0 kbatch=1
run b3-split-again /l/ladovj1/w-walksig3 bandsplit
run m3-split-again /l/ladovj1/w-walksig0 bandsplit
echo "# exit all done" >> $OUT/card3.log
