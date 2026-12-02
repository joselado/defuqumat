#!/bin/bash
# Hand the norm-conserving lane's second sample over to impl-mem3.sh on CPU 3, so that its
# third sample, already running on CPU 11 (impl-mem3.sh n 3 11), is not run twice: wait until
# the first lane has written its s1 arms and started s2, stop that lane's bash and its s2 arm,
# and run s2 again from the start.
D=/l/ladovj1/review/sraman2
until [ -e $D/mem-alas25k2-walk1-s2.log ]; do sleep 5; done
lane=$(ps -eo pid,args | grep -E "[b]ash impl-mem.sh n$" | awk '{print $1}')
echo "# handover $(date '+%F %T'): lane bash $lane"
[ -n "$lane" ] && kill $lane
sleep 2
for pid in $(ps -eo pid,args | grep -E "[p]ython -u $D/probe.py walk alas-raman alas25k2 --k=2 --kb=1 --real --noncolin --ecut=25" | grep -v "systemd-run" | awk '{print $1}'); do
    if taskset -cp $pid | grep -q ": 3$"; then echo "# stop s2 arm $pid"; kill $pid; fi
done
sleep 5
cd $D
bash impl-mem3.sh n 2 3
