#!/bin/bash
# The P207 plan probes, one Python at a time through the lock wrapper, each log beside its script.
# Usage: runall.sh <worktree> [probe ...]
WT=$1; shift
PY1=/u/40/ladovj1/data/Documents/programs/claude/defuqumat/tools/local/py1.sh
cd "$(dirname "$0")"
export PYTHONPATH=$WT
run() { log=$1; shift; PY1_WAIT=3600 $PY1 "$@" 2>&1 | grep -v -E 'Warning|warnings.warn' > "$log"; echo "$log exit ${PIPESTATUS[0]}"; }
for p in "$@"; do
  case $p in
    route-h2c) run probe_route-h2c.log probe_route.py $WT h2c ;;
    route-h4) run probe_route-h4.log probe_route.py $WT h4 ;;
    route-h2c-nc) run probe_route-h2c-nc.log probe_route.py $WT h2c-nc ;;
    spiral-rows) run probe_spiral_rows.log probe_spiral_rows.py $WT ;;
    charges) run probe_charges.log probe_charges.py $WT ;;
    charges-8) run probe_charges-1e-8.log probe_charges.py $WT 1e-8 ;;
    c2field) run probe_extra-c2field.log probe_extra.py $WT c2field ;;
    ratios) run probe_extra-ratios.log probe_extra.py $WT ratios ;;
    v9) run probe_extra-v9.log probe_extra.py $WT v9 ;;
    paw-check) run check_paw.log check_paw.py $WT $PWD ;;
    route-hsp) run probe_route-hsp.log probe_route.py $WT hsp ;;
    scf-h2c-8) run probe_scf-h2c-1e-8.log probe_scf.py $WT h2c 1e-8 ;;
    scf-h2c-11) run probe_scf-h2c-1e-11.log probe_scf.py $WT h2c 1e-11 ;;
    scf-h2c-0) run probe_scf-h2c-zero.log probe_scf.py $WT h2c 1e-11 0.0 ;;
    scf-h2c-nc) run probe_scf-h2c-nc-1e-10.log probe_scf.py $WT h2c-nc 1e-10 ;;
    scf-h4) run probe_scf-h4-1e-10.log probe_scf.py $WT h4 1e-10 ;;
    kset) run probe_kset.log probe_kset.py $WT ;;
    us) run probe_augmented-us.log probe_augmented.py $WT us ;;
    paw) run probe_augmented-paw.log probe_augmented.py $WT paw ;;
    spin2) run probe_spin2.log probe_spin2.py $WT ;;
  esac
done
