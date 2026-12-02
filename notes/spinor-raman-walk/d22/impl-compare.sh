#!/bin/bash
# Every comparison of the implementation's arms, into compare-impl.log.
# P = the planning's out/ (master's package, the prototype), N = this branch's arms.
D=/l/ladovj1/review/sraman2
P=/l/ladovj1/review/sraman/out
N=$D/out-new
G=$D/out-gpu
B=$D/out
U=$D/out-null
cd /l/ladovj1/w-sramanw1
c() { echo "## $1"; echo "   $2"; echo "   $3"
      if [ -e "$2" ] && [ -e "$3" ]; then
          JAX_PLATFORMS=cpu /l/ladovj1/venv/bin/python $D/probe.py compare "$2" "$3" | sed 's/^/   /'
      else echo "   MISSING"; fi; }
{
echo "# compare-impl $(date '+%F %T'), branch arms in $N"
echo "### the nulls of the new baselines (base tree twice)"
c "null: collinear PAW walked Born charges" $U/basepaw-walk3-born.npz $B/basepaw-walk3-born.npz
c "null: collinear PAW walked piezo" $U/basepaw-piezo-walk3.npz $B/basepaw-piezo-walk3.npz
c "null: spinor US rel walked piezo" $U/alasfr-piezo-walk3.npz $B/alasfr-piezo-walk3.npz
echo "### step 1 and 2 bit identities: branch against master's package"
c "collinear US Si walked Raman + matrix" $N/base-si-us-nosym-walk3.npz $P/base-si-us-nosym-walk3.npz
c "collinear PAW Si walked Raman + matrix" $N/base-si-paw-nosym-walk3.npz $P/base-si-paw-nosym-walk3.npz
c "collinear NC Si walked Raman + matrix" $N/base-si-electrostriction-walk3.npz $P/base-si-electrostriction-walk3.npz
c "collinear PAW AlAs walked Born charges (and Raman)" $N/basepaw-walk3-born.npz $B/basepaw-walk3-born.npz
c "collinear PAW AlAs walked piezo" $N/basepaw-piezo-walk3.npz $B/basepaw-piezo-walk3.npz
c "spinor US rel AlAs walked piezo" $N/alasfr-piezo-walk3.npz $B/alasfr-piezo-walk3.npz
c "spinor US rel AlAs walked Born charges (field walk)" $N/alasfr-walk3-born.npz $P/alasfr-walk3-born.npz
c "spinor US Si walked Born charges (field walk)" $N/sius-walk3-born.npz $P/sius-walk3-born.npz
echo "### step 3: the whole-k spinor arms, branch against master"
c "NC AlAs spinor whole-k" $N/alas-whole.npz $P/alas-whole.npz
c "US rel AlAs spinor whole-k" $N/alasfr-whole.npz $P/alasfr-whole.npz
echo "### step 4: route identities on the code (--real), walked against whole-k"
for pair in "alas-walk1 alas-whole" "alas-walk3 alas-whole" "alasw-walk3 alasw-whole" \
            "sius-walk1 sius-whole" "sius-walk3 sius-whole" "sipaw-walk1 sipaw-whole" \
            "sipaw-walk3 sipaw-whole" "alasfr-walk1 alasfr-whole" "alasfr-walk3 alasfr-whole" \
            "alasfrw-walk2 alasfrw-whole" "se12-walk1 se12-whole" "alaspawk1-walk1 alaspawk1-whole" \
            "alaspaw-walk3 alaspaw-whole" "alasfr-walk3-born alasfr-whole-born" "sius-walk3-born sius-whole-born" \
            "alas-standalone-walk1 alas-standalone-whole" "alas-standalone-walk3 alas-standalone-whole" \
            "sius-standalone-walk3 sius-standalone-whole" "sipaww-standalone-walk3 sipaww-standalone-whole" \
            "alasfr-standalone-walk1 alasfr-standalone-whole"; do
    set -- $pair
    c "$1 against $2" $N/$1.npz $P/$2.npz
done
echo "### step 4: the code against the prototype of the planning"
for t in alas-walk1 alas-walk3 alasw-walk3 sius-walk1 sius-walk3 sipaw-walk1 sipaw-walk3 \
         alasfr-walk1 alasfr-walk3 alasfrw-walk2 se12-walk1 alaspawk1-walk1 alaspaw-walk3 \
         alas-standalone-walk1 alas-standalone-walk3 sius-standalone-walk3 \
         sipaww-standalone-walk3 alasfr-standalone-walk1; do
    c "$t: code against prototype" $N/$t.npz $P/$t.npz
done
echo "### finding 1: a device store, an atoms= subset, a card"
c "device store, standalone, walk1 against whole" $N/alasfr-standalone-walk1-device.npz $P/alasfr-standalone-whole.npz
c "atoms=(0,), standalone, walk1 against whole" $N/alasfr-standalone-walk1-atoms0.npz $N/alasfr-standalone-whole-atoms0.npz
c "atoms=(0,), from the Raman tensors' kept response, walk1 against whole" $N/alasfr-walk1-atoms0.npz $N/alasfr-whole-atoms0.npz
c "card: Raman + matrix walked on the RTX A2000 against CPU whole-k" $G/alasfr-walk1.npz $P/alasfr-whole.npz
c "card: standalone matrix walked on the card against CPU whole-k" $G/alasfr-standalone-walk1.npz $P/alasfr-standalone-whole.npz
} > $D/compare-impl.log 2>&1
echo done
