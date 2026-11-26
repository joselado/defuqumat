import sys, numpy as np
from defuqumat import Calculator
d=sys.argv[1]; P='rutile-o-us'
cn=Calculator.from_file(d+P+'-noflip.in'); rn=cn.get_scf()
cf=Calculator.from_file(d+P+'.in')
print('S_flip residual of the noflip state', cf.calculation.symmetry_residual(rn.density))
rf=cf.get_scf(starting_from=rn)
print('flip from noflip: E',repr(float(rf.total_energy)),'noflip E',repr(float(rn.total_energy)),'iters',rf.iterations,'sites',np.round(np.asarray(rf.site_moments)[:,0],6))
print('drho',abs(np.asarray(rf.density)-np.asarray(rn.density)).max())
cf2=Calculator.from_file(d+P+'.in'); rf2=cf2.get_scf()
cn2=Calculator.from_file(d+P+'-noflip.in'); rn2=cn2.get_scf(starting_from=rf2)
print('noflip from flip: E',repr(float(rn2.total_energy)),'flip E',repr(float(rf2.total_energy)),'sites',np.round(np.asarray(rn2.site_moments)[:,0],6))
