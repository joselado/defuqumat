#!/bin/bash
R=/l/ladovj1/review/setup
N=/l/ladovj1/w-setup2/notes/setup-cost
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup2 . $R/ab1-sym.log $N/ab.py $R/ab1 3 oldsym=/l/ladovj1/w-setup1 newsym=/l/ladovj1/w-setup2 -- --sym sym
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup1 . $R/pw2.log -c "import runpy,sys; sys.argv=['runpw.py','slab-noinv']; runpy.run_path('$R/pw/runpw.py')"
