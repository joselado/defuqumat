#!/usr/bin/env bash
# the baseline of the group check and the off-mesh band distance, under one lock
cd "$(dirname "$0")"
python3 mutations_fixes2.py "no change (the baseline of the group check)" \
  "run_exchange: the group check at the top dropped" > mutations_fixes2_group.log 2>&1; echo "group rc=$?"
python3 eta_offmesh.py > eta_offmesh.log 2>&1; echo "eta rc=$?"
