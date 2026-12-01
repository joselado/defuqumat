#!/bin/bash
# Every difference the plan quotes, from the .npz of out/ and out-null/, into compare.log.
cd /l/ladovj1/review/sraman
P=/l/ladovj1/venv/bin/python
pair() { [ -f $1 ] && [ -f $2 ] && { echo "== $1 against $2"; $P probe5.py compare $1 $2; } || echo "== missing: $1 or $2"; }
{
date '+# %F %T'
for t in alas se12 se20 sius sipaw alasfr alaspaw; do for w in walk1 walk3; do pair out/$t-$w.npz out/$t-whole.npz; done; done
pair out/alasw-walk3.npz out/alasw-whole.npz
pair out/alasfrw-walk2.npz out/alasfrw-whole.npz
pair out/alaspawk1-walk1.npz out/alaspawk1-whole.npz
pair out/alaspaw-walk3.npz out/alaspaw-walk1.npz
pair out/alaspaw-walk1.npz out/alaspaw-whole-loose.npz
for m in mixed-scalar mixed-transpose sep-scalar sep-transpose; do pair out/alasfr-walk1-$m.npz out/alasfr-whole.npz; done
for t in alas sius alasfr; do for w in walk1 walk3; do pair out/$t-standalone-$w.npz out/$t-standalone-whole.npz; done; done
pair out/sipaww-standalone-walk3.npz out/sipaww-standalone-whole.npz
for t in alas sius alasfr; do pair out/$t-walk3-born.npz out/$t-whole-born.npz; done
for t in alas25k2 alas25k3; do pair out/$t-walk1.npz out/$t-whole.npz; done
for c in si-electrostriction si-us-nosym si-paw-nosym; do pair out/base-$c-walk3.npz out/base-$c-whole.npz; done
pair out-null/alas-walk1.npz out/alas-walk1.npz
pair out-null/alas-whole.npz out/alas-whole.npz
} > compare.log 2>&1
grep -c "^==" compare.log; grep "missing" compare.log
