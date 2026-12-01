#!/bin/bash
# Two chains on D22's slot pool: A = tests, then this code's runs; B = pw.x on the same inputs.
R=/l/ladovj1/review/hubu/feo
W=/l/ladovj1/w-hubu2
SLOT=/l/ladovj1/review/guide/slot.sh
cd $R
chainA() {
  DEFUQUMAT_QE_ROOT=/l/ladovj1/qe-7.5/qe-7.5 bash $SLOT $W . $R/test.log -m pytest -q -rs -p no:cacheprovider tests/unit/test_hubbard_u.py
  bash $SLOT $W . $R/dq111.log $R/run_feo.py 1 1 1
  bash $SLOT $W . $R/dq222.log $R/run_feo.py 2 2 2
}
chainB() {
  until [ -f $R/pw-111/plan.json ]; do sleep 20; done
  bash $SLOT /l/ladovj1/defumat . $R/pw111.log $R/pw_chain.py $R/pw-111
  until [ -f $R/pw-222/plan.json ]; do sleep 20; done
  bash $SLOT /l/ladovj1/defumat . $R/pw222.log $R/pw_chain.py $R/pw-222
}
chainA > $R/chainA.out 2>&1 &
chainB > $R/chainB.out 2>&1 &
wait
