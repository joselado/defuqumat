import sys, os, numpy as np
from defuqumat import Calculator
d=sys.argv[1]; P=os.environ['P']
R={}
for f in [P+'.in',P+'-noflip.in']:
    c=Calculator.from_file(d+f)
    r=c.get_scf(); F=np.asarray(c.get_forces().forces); S=np.asarray(c.get_stress().tensor)
    D=c.get_dos(delta_e=0.005, degauss=0.01, scheme='gaussian', emin=-2.0, emax=1.0)
    R[f]=(r,F,S,D)
    print(f,'nk',len(c.system.kpoints.weights),'E',repr(float(r.total_energy)),'sites',np.round(np.asarray(r.site_moments)[:,0],6),flush=True)
a,b=R[P+'.in'],R[P+'-noflip.in']
print('dE',float(a[0].total_energy-b[0].total_energy),'|dF|',abs(a[1]-b[1]).max(),'|F|',abs(b[1]).max(),'|dS|',abs(a[2]-b[2]).max(),'|S|',abs(b[2]).max(),
      'dDOS',abs(a[3].dos_by_spin-b[3].dos_by_spin).max(),'maxDOS',b[3].dos_by_spin.max(),
      'drho',abs(np.asarray(a[0].density)-np.asarray(b[0].density)).max(),
      'dbecsum',max(float(abs(np.asarray(x)-np.asarray(y)).max()) for x,y in zip(a[0].becsum,b[0].becsum) if x is not None))
import defuqumat.paw.symmetry as ps
orig=ps.build_becsum_symmetry
def nosw(*args,**kw):
    o=orig(*args,**kw)
    if o is not None: o.spin_signs=None
    return o
import defuqumat.scf.driver as drv
drv.build_becsum_symmetry=nosw
r=Calculator.from_file(d+P+'.in').get_scf()
print('becsum without swap: E',repr(float(r.total_energy)),'sites',np.round(np.asarray(r.site_moments)[:,0],6))
