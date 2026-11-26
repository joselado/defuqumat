import sys, time, numpy as np
from defuqumat import Calculator
d=sys.argv[1]
out={}
for f in ['rutile-h.in','rutile-h-noflip.in','rutile-h-nosym.in']:
    t=time.time()
    c=Calculator.from_file(d+f)
    r=c.get_scf()
    rho=np.asarray(r.density)
    out[f]=r
    print(f, 'E', repr(float(r.total_energy)), 'Ef', float(r.fermi_energy) if r.fermi_energy is not None else None,
          'iters', r.iterations, 'mtot', float(r.magnetization), 'mabs', float(r.absolute_magnetization),
          'sites', getattr(r,'site_moments',None) is not None and np.round(np.asarray(r.site_moments),6), 't', round(time.time()-t,1), flush=True)
a=np.asarray(out['rutile-h.in'].density); b=np.asarray(out['rutile-h-nosym.in'].density); c_=np.asarray(out['rutile-h-noflip.in'].density)
print('max|rho_flip - rho_nosym|', abs(a-b).max(), 'max|rho_noflip - rho_nosym|', abs(c_-b).max(), 'max rho', a.max())
