#!/bin/bash
# The whole-k arm of the PAW AlAs spinor in a 6 GB slot is the kill already on record
# (OPEN XXXIV item 2). With D22 short of memory it is stopped as soon as it starts, by PID.
until grep -q 'probe2.py whole alas-piezo-tiny-paw' /l/ladovj1/review/sraman/alaspaw-whole.log 2>/dev/null; do sleep 10; done
sleep 5
pid=$(ps -eo pid,args | grep -E "[v]env/bin/python -u /l/ladovj1/review/sraman/probe2.py whole alas-piezo-tiny-paw" | awk '{print $1}')
echo "stopping $pid at $(date '+%T')"
[ -n "$pid" ] && kill $pid
