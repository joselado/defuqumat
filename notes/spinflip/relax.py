import numpy as np, warnings
warnings.simplefilter("ignore")
from defuqumat import Calculator
from pathlib import Path
src=Path('tests/data/qe/rutile-h-spinflip.in').read_text()
out={}
for flip in (True, False):
    p=Path(f'/tmp/claude-3291340/-u-40-ladovj1-data-Documents-programs-claude-defuqumat/209942a4-e8bc-40a3-bfe7-22138ea26773/scratchpad/cm2/relax-{flip}.in')
    p.write_text(src.replace("use_spinflip = .true.", f"use_spinflip = .{str(flip).lower()}."))
    c=Calculator.from_file(p, pseudo_dir='tests/data/pseudo', announce=False)
    r=c.get_relax()
    e=getattr(r,'energy',None) or getattr(r,'final_energy',None) or getattr(r,'total_energy',None)
    pos=np.asarray(getattr(r,'positions',getattr(r,'final_positions',None)))
    out[flip]=(e,pos)
    print(flip, [a for a in dir(r) if not a.startswith('_')][:30] if e is None else repr(float(e)), flush=True)
print('dE',float(out[True][0]-out[False][0]),'dpos',abs(out[True][1]-out[False][1]).max())
