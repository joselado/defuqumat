#!/bin/bash
cd /l/ladovj1/review/sraman
for c in aug1 aug2; do
  setsid -f nohup bash /l/ladovj1/review/sraman/chain-$c.sh > /l/ladovj1/review/sraman/chain-$c.out 2>&1 < /dev/null
done
sleep 2
ps -eo pid,etime,args | grep -E "[c]hain-" | head
