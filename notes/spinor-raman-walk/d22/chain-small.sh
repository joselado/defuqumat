#!/bin/bash
# Norm-conserving AlAs as a spinor without spin-orbit coupling (the identity's floor), the
# ultrasoft silicon spinor with the walk forced (what the collinear qq does to a spinor), and
# the peak at two nk on AlAs at 25 Ry.
R=/l/ladovj1/review/sraman/run.sh
bash $R alas-ground ground alas-raman alas --k=2 --noncolin
bash $R alas-whole whole alas-raman alas --k=2 --noncolin
bash $R alas-walk1 walk alas-raman alas --k=2 --noncolin --kb=1
bash $R alas-walk3 walk alas-raman alas --k=2 --noncolin --kb=3
bash $R sius-ground ground si-us-nosym sius --noncolin
bash $R sius-walk1 walk si-us-nosym sius --noncolin --kb=1 --tr2=1e-14 --thr=1e-10 --allow
for n in 2 3; do
  bash $R alas25k$n-ground ground alas-raman alas25k$n --k=$n --noncolin --ecut=25
  bash $R alas25k$n-walk1 walk alas-raman alas25k$n --k=$n --noncolin --ecut=25 --kb=1 --tr2=1e-14 --thr=1e-10 --allow
  bash $R alas25k$n-whole whole alas-raman alas25k$n --k=$n --noncolin --ecut=25 --tr2=1e-14 --thr=1e-10 --allow
done
