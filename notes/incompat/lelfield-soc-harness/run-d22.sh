#!/usr/bin/env bash
# lelfield x SOC on D22: the 2x2x8 fields and Sternheimer, then the two check scripts.
W=/l/ladovj1/w-lelfield-soc
H=$W/notes/incompat/lelfield-soc-harness
export PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=/l/ladovj1/jaxcache JAX_PLATFORMS=cpu
PY=/l/ladovj1/venv/bin/python
cd $W
run() {  # <log> <args...>
  local log=$1; shift
  systemd-run --user --quiet --scope -p MemoryMax=12G -p MemorySwapMax=0 \
    taskset -c 0-11 $PY "$@" > $H/$log 2>&1
  echo "$log exit $?"
}
run dq-fields8.log notes/incompat/lelfield-soc-harness/dq.py fields $H/dq-fields8.json 8 0.0005 2
run dq-stern8.log notes/incompat/lelfield-soc-harness/dq.py stern $H/dq-stern8.json 8 0 2
run check_refs.log notes/incompat/lelfield-soc-harness/check_refs.py
run eps_table.log notes/incompat/lelfield-soc-harness/eps_table.py
echo ALL DONE
