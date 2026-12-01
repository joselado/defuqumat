#!/bin/bash
# Step 5, the memory number on the code (--real), with the compiled kernel cache off: one
# fresh process an arm under its own scope (cgroup memory.peak after the setup, after the
# Raman tensors and after the matrix), three samples an arm (the second read, finding 7).
#   lane p: AlAs PAW as a spinor (alas-piezo-tiny-paw.in, the cell of the recorded kill),
#           8 and 27 k-points, on CPU 2;
#   lane n: norm-conserving AlAs as a spinor at 25 Ry (634 plane waves), 8, 27 and 64
#           k-points, on CPU 3.
# Every arm at tr2 = 1e-14 and a CG threshold of 1e-10, walked at one k-point a chunk.
# Usage: impl-mem.sh p|n [samples] [cpu]   (impl-mem3.sh: a copy that takes the samples and the CPU)
W=/l/ladovj1/w-sramanw1
D=/l/ladovj1/review/sraman2
O=$D/out-clean
mkdir -p $O
arm() { # arm <tag> <cap> <cpu> <probe args...>
    local tag=$1 cap=$2 cpu=$3; shift 3
    echo "# clean $tag cap $cap cpu $cpu cache off $(date '+%F %T'): $*" > $D/$tag.log
    local start=$(date +%s)
    (cd $W; JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=$W DEFUQUMAT_CACHE_DIR=off \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEFUQUMAT_THREADS=1 \
        systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 taskset -c $cpu \
        /l/ladovj1/venv/bin/python -u $D/probe.py "$@" --out=$O) >> $D/$tag.log 2>&1
    echo "# exit $? after $(( $(date +%s) - start )) s" >> $D/$tag.log
}
L="--tr2=1e-14 --thr=1e-10 --allow"
case $1 in
p)
    for g in alaspaw alaspaw27; do
        [ -e $O/$g-ground.npz ] || cp /l/ladovj1/review/sraman/out/$g-ground.npz $O/
    done
    for s in ${2:-1 2 3}; do
        arm mem-alaspaw8-walk1-s$s 7G ${3:-2} walk alas-piezo-tiny-paw alaspaw --noncolin --kb=1 --real $L
        arm mem-alaspaw8-whole-s$s 9G ${3:-2} whole alas-piezo-tiny-paw alaspaw --noncolin $L
        arm mem-alaspaw27-walk1-s$s 7G ${3:-2} walk alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin --kb=1 --real $L
        arm mem-alaspaw27-whole-s$s 9G ${3:-2} whole alas-piezo-tiny-paw alaspaw27 --k=3 --noncolin $L
    done
    ;;
n)
    for g in alas25k2 alas25k3; do
        [ -e $O/$g-ground.npz ] || cp /l/ladovj1/review/sraman/out/$g-ground.npz $O/
    done
    N="--noncolin --ecut=25"
    [ -e $O/alas25k4-ground.npz ] || arm mem-alas25k4-ground 8G ${3:-3} ground alas-raman alas25k4 --k=4 $N
    for s in ${2:-1 2 3}; do
        for k in 2 3 4; do
            arm mem-alas25k$k-walk1-s$s 6G ${3:-3} walk alas-raman alas25k$k --k=$k --kb=1 --real $N $L
            arm mem-alas25k$k-whole-s$s 6G ${3:-3} whole alas-raman alas25k$k --k=$k $N $L
        done
    done
    ;;
esac
echo "# mem lane $1 done $(date '+%F %T')"
