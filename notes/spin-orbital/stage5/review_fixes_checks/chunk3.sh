#!/usr/bin/env bash
# the mutations run against the whole workflow file, and the two fast files with their durations
cd "$(dirname "$0")"
python3 mutations_fixes2.py \
  "columns: a contiguous slice from the first kept band of the model" \
  "columns: the kept bands from the lowest (below[0] dropped)" \
  "run_exchange: k_batch not forwarded to the band check" \
  > mutations_fixes2_whole.log 2>&1; echo "mutations whole rc=$?"
cd ../../../..
python3 -m pytest tests/unit/test_exchange_workflow.py -q -m "not slow" -p no:cacheprovider --durations=0 > notes/spin-orbital/stage5/review_fixes_checks/fast_workflow.log 2>&1; echo "workflow rc=$?"
python3 -m pytest tests/unit/test_exchange.py -q -m "not slow" -p no:cacheprovider --durations=8 > notes/spin-orbital/stage5/review_fixes_checks/fast_unit.log 2>&1; echo "unit rc=$?"
