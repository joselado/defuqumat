#!/usr/bin/env bash
# gaps.sh <pw.x output> <nbnd>: for each band n, min over k of e(n+1)-e(n), and min/max of e(n).
awk -v nb=$2 '
/ k =.*bands \(ev\)/ {nk++; nread=0; reading=1; next}
reading && NF>0 && $1 !~ /occupation/ {
  for(i=1;i<=NF;i++){ nread++; e[nk,nread]=$i }
  if(nread>=nb) reading=0
}
END{
  for(n=1;n<=nb;n++){ lo=1e9; hi=-1e9; g=1e9
    for(k=1;k<=nk;k++){ if(e[k,n]<lo)lo=e[k,n]; if(e[k,n]>hi)hi=e[k,n]; if(n<nb){d=e[k,n+1]-e[k,n]; if(d<g)g=d} }
    printf "band %3d  min %10.4f  max %10.4f  min gap to next %10.5f\n", n, lo, hi, g }
  printf "nk = %d\n", nk
}' "$1"
