import sys, os, numpy as np
from defuqumat import Calculator
d=sys.argv[1]; P=os.environ['P']
R={}
for f in [P+'.in',P+'-noflip.in']:
    c=Calculator.from_file(d+f)
    r=c.get_scf(); F=np.asarray(c.get_forces().forces); S=np.asarray(c.get_stress().tensor)
    R[f]=(r,F,S)
    print(f,'iters',r.iterations,'nk',len(c.system.kpoints.weights),'E',repr(float(r.total_energy)),'sites',np.round(np.asarray(r.site_moments)[:,0],6),flush=True)
a,b=R[P+'.in'],R[P+'-noflip.in']
ns_a,ns_b=np.asarray(a[0].ns),np.asarray(b[0].ns)
print('dE',float(a[0].total_energy-b[0].total_energy),'|dF|',abs(a[1]-b[1]).max(),'|F|',abs(b[1]).max(),'|dS|',abs(a[2]-b[2]).max(),'|S|',abs(b[2]).max(),
      'dns',abs(ns_a-ns_b).max(),'tr ns per slot/spin',np.round(np.trace(ns_b,axis1=-2,axis2=-1),5).tolist())
import defuqumat.hubbard.occupations as occ
orig=occ.NsSymmetry._spatial_average
def nosw(self,ns):
    keep=self.spin_flipped; self.spin_flipped=None
    try: return orig(self,ns)
    finally: self.spin_flipped=keep
occ.NsSymmetry._spatial_average=nosw
r=Calculator.from_file(d+P+'.in').get_scf()
print('ns without swap: E',repr(float(r.total_energy)),'tr ns',np.round(np.trace(np.asarray(r.ns),axis1=-2,axis2=-1),5).tolist())
