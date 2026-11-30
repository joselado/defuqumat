#!/usr/bin/env bash
# the probes with no SCF and the mutations of the unit file, under one lock
cd "$(dirname "$0")"
python3 old_new_ab.py > old_new_ab.log 2>&1; echo "old_new_ab rc=$?"
python3 refusal_probe.py > refusal_probe.log 2>&1; echo "refusal_probe rc=$?"
python3 mutations_fixes2.py \
  "exchange_result without s_a s_b on J(R) only" \
  "exchange_result without s_a s_b on J(q) only" \
  "the warning: never scanned" \
  "the warning: Fermi-Dirac scanned too" \
  "the warning: a tolerance of 0.1 electrons" \
  "the warning: one point per two widths" \
  "the warning: more than three crossings" \
  "the warning: zeros of the gap kept in the sign list" \
  "_gap_middle: every excluded band counted as occupied" \
  "_gap_middle: the refusal of a band among the kept ones dropped" \
  "_gap_middle: one electron per excluded band, not one per channel" \
  "_gap_middle: the refusal of a degenerate cut dropped" \
  > mutations_fixes2_unit.log 2>&1; echo "mutations unit rc=$?"
