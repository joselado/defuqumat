#!/bin/bash
# After the tight whole-k arm at 8 k-points: the whole-k arm at 27 k-points under a 9 GB cap
# (loose stops, a peak does not depend on the stop). One at a time, outside the queue.
until grep -q '^# exit' /l/ladovj1/review/sraman/alaspaw-whole-10g-tight.log 2>/dev/null; do sleep 20; done
bash /l/ladovj1/review/sraman/big-whole.sh alaspaw27-whole-9g 9G 2 whole alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin --tr2=1e-14 --thr=1e-10 --allow
