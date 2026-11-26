import sys, numpy as np
from defuqumat import Calculator
d=sys.argv[1]; thr=float(sys.argv[2])
res={}
for f in ['rutile-h.in','rutile-h-noflip.in']:
    c=Calculator.from_file(d+f, conv_thr=thr) if False else Calculator.from_file(d+f)
    r=c.get_scf(conv_thr=thr); res[f]=r
    print(f,'iters',r.iterations,'acc',r.accuracy,flush=True)
a=np.asarray(res['rutile-h.in'].density); n=np.asarray(res['rutile-h-noflip.in'].density)
print(thr,'flip-noflip',abs(a-n).max())
