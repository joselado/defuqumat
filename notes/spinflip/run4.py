import sys, numpy as np
from defuqumat import Calculator
import defuqumat.scf.driver as drv
d=sys.argv[1]
res={}
for f in ['rutile-h.in','rutile-h-noflip.in','rutile-h-nosym.in']:
    c=Calculator.from_file(d+f); r=c.get_scf(); res[f]=r
    print(f,'nk',len(c.system.kpoints.weights),'E',repr(float(r.total_energy)),'iters',r.iterations,'site0',float(np.asarray(r.site_moments)[0,0]),flush=True)
a=np.asarray(res['rutile-h.in'].density); b=np.asarray(res['rutile-h-nosym.in'].density); n=np.asarray(res['rutile-h-noflip.in'].density)
print('flip-nosym',abs(a-b).max(),'noflip-nosym',abs(n-b).max(),'flip-noflip',abs(a-n).max())
# the alternative: flipped operations treated as ordinary ones
orig=drv._symmetrize_spin_flip
drv._symmetrize_spin_flip=lambda rho,fi,g,maps,signs: drv._symmetrize(rho,fi,g,maps)
r=Calculator.from_file(d+'rutile-h.in').get_scf()
print('no swap: E',repr(float(r.total_energy)),'site moments',np.round(np.asarray(r.site_moments)[:,0],6))
