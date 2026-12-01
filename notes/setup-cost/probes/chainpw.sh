#!/bin/bash
R=/l/ladovj1/review/setup
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup1 . $R/pw.log -c "import runpy,sys; sys.argv=['runpw.py','slab-nosym','slab-sym']; runpy.run_path('$R/pw/runpw.py')"
