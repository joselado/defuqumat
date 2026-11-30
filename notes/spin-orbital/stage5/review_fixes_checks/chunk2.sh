#!/usr/bin/env bash
# the mutations of the workflow file that one selected test answers, under one lock
cd "$(dirname "$0")"
python3 mutations_fixes2.py \
  "columns: the old offset" \
  "the refusal of a held orbital order dropped" \
  "the num_iter refusal dropped from the guard" \
  "the guard ignores accept_minimisation" \
  "the smearing-name refusal dropped" \
  "vertex 'onsite' for a result with no model" \
  "run_exchange: the group check at the top dropped" \
  "facade: the guard after the ground state" \
  "facade: engine_options not handed to the guard" \
  "facade: accept_minimisation not handed to the guard" \
  > mutations_fixes2_workflow.log 2>&1; echo "mutations workflow rc=$?"
