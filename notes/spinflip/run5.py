import sys, numpy as np, jax.numpy as jnp
from defuqumat import Calculator
from defuqumat.scf.driver import Calculation
d=sys.argv[1]
cf=Calculator.from_file(d+'rutile-h.in'); cn=Calculator.from_file(d+'rutile-h-noflip.in'); cs=Calculator.from_file(d+'rutile-h-nosym.in')
rf=cf.get_scf(); rn=cn.get_scf(); rs=cs.get_scf()
calc=cf.calculation
for name,r in [('flip',rf),('noflip',rn),('nosym',rs)]:
    rho=jnp.asarray(r.density)
    print(name,'|S_flip rho - rho|',float(jnp.abs(calc.symmetrize(rho)-rho).max()))
