#!/usr/bin/env bash
# mesh.sh n1 n2 n3 [w]: the Gamma-centred mesh in crystal coordinates, last index
# fastest (Wannier90's kmesh.pl order); with a fourth argument 1, the weights too.
awk -v n1=$1 -v n2=$2 -v n3=$3 -v w=${4:-0} 'BEGIN{for(i=0;i<n1;i++)for(j=0;j<n2;j++)for(k=0;k<n3;k++){ if(w) printf "  %.8f  %.8f  %.8f  %.6e\n", i/n1, j/n2, k/n3, 1/(n1*n2*n3); else printf "  %.8f  %.8f  %.8f\n", i/n1, j/n2, k/n3}}'
