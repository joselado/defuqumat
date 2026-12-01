#!/bin/bash
# (a) The null of a bit comparison: the same walked arm (norm-conserving AlAs spinor, one k-point
#     a chunk) a second time in another slot, into out-null/, to be compared with out/ to the bit.
# (b) A PAW spinor on a symmetry-reduced k-set (si-epsilon-paw.in as a spinor, its own shifted
#     grid and point group): the dynamical matrix solved on the walk against whole-k. The Raman
#     door refuses a PAW wedge, so the matrix is the only quantity there.
R=/l/ladovj1/review/sraman/run5.sh
D=/l/ladovj1/review/sraman
mkdir -p $D/out-null
cp $D/out/alas-ground.npz $D/out-null/
bash $R null-alas-walk1 walk alas-raman alas --k=2 --noncolin --kb=1 --out=$D/out-null
bash $R null-alas-whole whole alas-raman alas --k=2 --noncolin --out=$D/out-null
A="si-epsilon-paw sipaww --wedge --noncolin --standalone"
bash $R sipaww-ground ground si-epsilon-paw sipaww --wedge --noncolin
bash $R sipaww-std-whole whole $A
bash $R sipaww-std-walk3 walk $A --kb=3 --proto
