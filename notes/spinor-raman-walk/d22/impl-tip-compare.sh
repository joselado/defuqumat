#!/bin/bash
# The tip's card and subset arms (--real) against the whole-k arms, into compare-tip.log.
D=/l/ladovj1/review/sraman2
P=/l/ladovj1/review/sraman/out
N=$D/out-new
T=$D/out-tip
G=$D/out-tip-gpu
cd /l/ladovj1/w-sramanw2
c() { echo "## $1"; JAX_PLATFORMS=cpu /l/ladovj1/venv/bin/python $D/probe.py compare "$2" "$3" | sed 's/^/   /'; }
{
c "tip: atoms=(0,), standalone, walk1 --real against whole" $T/alasfr-standalone-walk1-atoms0.npz $N/alasfr-standalone-whole-atoms0.npz
c "tip: atoms=(0,), kept response, walk1 --real against whole" $T/alasfr-walk1-atoms0.npz $N/alasfr-whole-atoms0.npz
c "tip: card, Raman + matrix, --real against CPU whole-k" $G/alasfr-walk1.npz $P/alasfr-whole.npz
c "tip: card, standalone, --real against CPU whole-k" $G/alasfr-standalone-walk1.npz $P/alasfr-standalone-whole.npz
c "tip against e44ee8a3 (bypassed): subset standalone" $T/alasfr-standalone-walk1-atoms0.npz $N/alasfr-standalone-walk1-atoms0.npz
c "tip against e44ee8a3 (bypassed): subset kept response" $T/alasfr-walk1-atoms0.npz $N/alasfr-walk1-atoms0.npz
c "tip against e44ee8a3 (bypassed): card Raman + matrix" $G/alasfr-walk1.npz $D/out-gpu/alasfr-walk1.npz
} > $D/compare-tip.log 2>&1
grep -h "walked assembly calls\|displacement walked\|routing seen" $D/tip-*.log >> $D/compare-tip.log
