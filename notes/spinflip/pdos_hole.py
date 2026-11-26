import warnings; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.scf.driver import run_scf
from defuqumat.workflows.pdos import run_pdos
R=Path("tests/data/qe"); P=Path("tests/data/pseudo")
src=(R/"rutile-h-spinflip.in").read_text()
out={}
for flip in ("true","false"):
    p=Path(f"{__import__('sys').argv[1]}/p-{flip}.in"); p.write_text(src.replace("use_spinflip = .true.",f"use_spinflip = .{flip}."))
    s=build_system(read_pw_input(p)); ps=tuple(read_upf(P/x.pseudo_file) for x in s.structure.species)
    r=run_scf(s,ps,conv_thr=1e-11)
    pd,_=run_pdos(s,ps,r)
    out[flip]=pd
    print(flip, type(pd).__name__, list(getattr(pd,"__dataclass_fields__",{}) or vars(pd)))
a,b=out["true"],out["false"]
for name in ("pdos_by_spin","ldos_by_spin","pdos","ldos"):
    if hasattr(a,name):
        x,y=np.asarray(getattr(a,name)),np.asarray(getattr(b,name)); print(name,x.shape,"max|diff|",np.abs(x-y).max(),"max",np.abs(y).max())
