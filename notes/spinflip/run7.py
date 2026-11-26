import sys, numpy as np
from defuqumat import Calculator
d=sys.argv[1]
R={}
import os; P=os.environ['P']
for f in [P+'.in',P+'-noflip.in',P+'-nosym.in']:
    c=Calculator.from_file(d+f)
    r=c.get_scf(); F=np.asarray(c.get_forces().forces); st=c.get_stress(); S=np.asarray(st.tensor)
    D=c.get_dos(delta_e=0.005, degauss=0.01, scheme='gaussian')
    R[f]=(r,F,S,D,len(c.system.kpoints.weights))
    print(f,'nk',R[f][4],'E',repr(float(r.total_energy)),flush=True)
ref=R[P+'-nosym.in']
for f in [P+'.in',P+'-noflip.in']:
    r,F,S,D,_=R[f]
    print(f,'dE',float(r.total_energy-ref[0].total_energy),'|dF|',abs(F-ref[1]).max(),'|F|',abs(ref[1]).max(),'|dS|',abs(S-ref[2]).max(),'|S|',abs(ref[2]).max(),
          'dDOS_up',abs(D.dos_by_spin[0]-ref[3].dos_by_spin[0]).max(),'dDOS_dn',abs(D.dos_by_spin[1]-ref[3].dos_by_spin[1]).max(),'maxDOS',ref[3].dos_by_spin.max())
