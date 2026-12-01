#!/bin/bash
R=/l/ladovj1/review/setup
bash /l/ladovj1/review/guide/slot.sh /l/ladovj1/w-setup1 . $R/pw3.log -c "import runpy,sys; sys.argv=['runpw.py','slab-noinv-k12']; runpy.run_path('$R/pw/runpw.py')"
