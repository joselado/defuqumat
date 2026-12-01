#!/bin/bash
# stop-chain.sh <name>...: stop chain-<name>.sh and the slot job it is running, by PID.
for name in "$@"; do
  for pid in $(ps -eo pid,args | grep -E "[b]ash /l/ladovj1/review/sraman/chain-$name.sh" | awk '{print $1}'); do
    kids=$(pgrep -P $pid)
    kill $pid
    for kid in $kids; do
      for grandkid in $(pgrep -P $kid); do pkill -P $grandkid; kill $grandkid; done
      pkill -P $kid; kill $kid
    done
    echo "stopped chain-$name ($pid; children $kids)"
  done
done
sleep 2
ps -eo pid,etime,rss,args | grep -E "[p]ython -u /l/ladovj1/review/sraman" | cut -c1-140
free -m | head -3
