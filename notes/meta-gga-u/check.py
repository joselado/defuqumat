import sys, warnings, time; warnings.simplefilter("ignore")
import numpy as np
from pathlib import Path
W=Path(sys.argv[1]); D=Path(sys.argv[2])
from defuqumat.io.pwin import read_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.system import build_system
from defuqumat.scf.driver import run_scf, Calculation
src=(W/"tests/data/qe/alas-ldau.in").read_text().replace("    nosym = .true.\n    noinv = .true.\n","    input_dft = 'tb09'\n    nbnd = 8\n")
def make(name, text):
    p=D/f"{name}.in"; p.write_text(text); s=build_system(read_pw_input(p))
    return s, tuple(read_upf(W/"tests/data/pseudo"/x.pseudo_file) for x in s.structure.species)
def go(name,text,**kw):
    s,ps=make(name,text); t=time.time(); r=run_scf(s,ps,conv_thr=1e-12,**kw)
    print(f"{name}: conv={r.converged} it={r.iterations} E={r.total_energy:.10f} t={time.time()-t:.1f}s nk={len(s.kpoints.weights)}",flush=True)
    return s,ps,r
mode=sys.argv[3]
if mode=="solvers":
    _,_,a=go("mix",src)
    _,_,b=go("nk",src,scf_solver="newton-krylov")
    for f in ("eigenvalues","density","hubbard_ns","ns","tau","kinetic_density"):
        if hasattr(a,f) and getattr(a,f) is not None:
            x,y=np.asarray(getattr(a,f)),np.asarray(getattr(b,f)); print(f, "max|diff|", np.abs(x-y).max(), "scale", np.abs(x).max())
    print("dE", abs(a.total_energy-b.total_energy))
    ev=np.asarray(a.eigenvalues)*13.605693; print("gap-ish (eV): band4 max, band5 min", ev[...,3].max(), ev[...,4].min())
elif mode=="u0":
    _,_,a=go("u0",src.replace("U As-4p 3.0","U As-4p 0.0"))
    _,_,b=go("plain",src.split("HUBBARD")[0])
    print("dE", abs(a.total_energy-b.total_energy), "deig", np.abs(np.asarray(a.eigenvalues)-np.asarray(b.eigenvalues)).max(), "drho", np.abs(np.asarray(a.density)-np.asarray(b.density)).max())
    _,_,c=go("pbeU",src.replace("    input_dft = 'tb09'\n",""))
    _,_,d=go("tb09U",src)
    for n,r in (("lda+U",c),("tb09+U",d),("tb09",b)):
        ev=np.asarray(r.eigenvalues)*13.605693; print(n,"gap",ev[...,4].min()-ev[...,3].max())
if mode=="controls":
    for label,text in (("tb09",src.split("HUBBARD")[0]),("ldaU",src.replace("    input_dft = 'tb09'\n","")),("tb09U",src)):
        _,_,a=go(label+"-mix",text); _,_,b=go(label+"-nk",text,scf_solver="newton-krylov")
        occ=np.abs(np.asarray(a.eigenvalues)[...,:4]-np.asarray(b.eigenvalues)[...,:4]).max()
        out=[f"{label}: dE {abs(a.total_energy-b.total_energy):.2e}", f"deig(occ) {occ:.2e}", f"drho {np.abs(np.asarray(a.density)-np.asarray(b.density)).max():.2e}"]
        for f in ("ns","tau"):
            if getattr(a,f,None) is not None: out.append(f"d{f} {np.abs(np.asarray(getattr(a,f))-np.asarray(getattr(b,f))).max():.2e}")
        print(" | ".join(out), flush=True)
if mode=="nscf":
    s0,_=make("u0",src.replace("U As-4p 3.0","U As-4p 0.0")); print("U=0 hubbard kept:", bool(s0.hubbard), s0.hubbard if s0.hubbard else "")
    from defuqumat.workflows.nscf import run_nscf
    s,ps,a=go("tb09U",src)
    n=run_nscf(s,ps,a.density,s.kpoints,ns=a.ns,tau=a.tau)
    n0=run_nscf(s,ps,a.density,s.kpoints,ns=0*a.ns,tau=a.tau)
    ea=np.asarray(a.eigenvalues)[...,:4]; en=np.asarray(n.eigenvalues)
    print("nscf shape",en.shape, "deig(occ) vs scf", np.abs(en[...,:4]-ea).max(), "| with ns = 0:", np.abs(np.asarray(n0.eigenvalues)[...,:4]-ea).max())
    # the same NSCF with ns zeroed would read differently: the Hubbard term is ~ eV
    for U in ("0.001","0.002"):
        _,_,r=go("U"+U,src.replace("U As-4p 3.0",f"U As-4p {U}"))
        ev=np.asarray(r.eigenvalues)*13.605693; print(U,"gap",ev[...,4].min()-ev[...,3].max(), "E", r.total_energy)
if mode=="spin":
    base=(W/"tests/data/qe/rutile-hu-spinflip.in").read_text().replace("  nspin = 2\n","  nspin = 2\n  input_dft = 'tb09'\n")
    res={}
    for flip in ("true","false"):
        _,_,res[flip]=go("rut-"+flip, base.replace("use_spinflip = .true.",f"use_spinflip = .{flip}."))
    a,b=res["true"],res["false"]
    print("dE",abs(a.total_energy-b.total_energy), "dns", np.abs(np.asarray(a.ns)-np.asarray(b.ns)).max(), "|ns|", np.abs(np.asarray(a.ns)).max())
    print("moments", np.round(np.asarray(getattr(a,"site_moments",[])),4), np.round(np.asarray(getattr(b,"site_moments",[])),4))
if mode=="spin0":
    base=(W/"tests/data/qe/rutile-h-spinflip.in").read_text().replace("  nspin = 2\n","  nspin = 2\n  input_dft = 'tb09'\n")
    res={}
    for flip in ("true","false"):
        _,_,res[flip]=go("rut0-"+flip, base.replace("use_spinflip = .true.",f"use_spinflip = .{flip}."))
    a,b=res["true"],res["false"]
    print("noU dE",abs(a.total_energy-b.total_energy), "drho", np.abs(np.asarray(a.density)-np.asarray(b.density)).max(), "dtau", np.abs(np.asarray(a.tau)-np.asarray(b.tau)).max())
    for r in (a,b): print("moments", np.round(np.asarray(r.site_moments).ravel(),4))
if mode=="cross":
    base=(W/"tests/data/qe/rutile-hu-spinflip.in").read_text().replace("  nspin = 2\n","  nspin = 2\n  input_dft = 'tb09'\n")
    sy={}; res={}
    for flip in ("true","false"):
        sy[flip]=make("x-"+flip, base.replace("use_spinflip = .true.",f"use_spinflip = .{flip}."))
        res[flip]=run_scf(*sy[flip],conv_thr=1e-12)
        print(flip, res[flip].converged, res[flip].iterations, f"{res[flip].total_energy:.10f}", flush=True)
    for flip,other in (("true","false"),("false","true")):
        o=res[other]
        r=run_scf(*sy[flip],conv_thr=1e-12,starting_density=o.density,starting_ns=o.ns,starting_tau=o.tau)
        print(f"{flip} from {other}'s state: conv={r.converged} it={r.iterations} E={r.total_energy:.10f}  dE vs {other}: {abs(r.total_energy-o.total_energy):.2e}  dE vs own: {abs(r.total_energy-res[flip].total_energy):.2e}", flush=True)
if mode=="fcc":
    from defuqumat.workflows.nscf import run_nscf
    base=(W/"tests/data/qe/h-fcc-magnon-ldau.in").read_text().replace("    nspin = 2\n","    nspin = 2\n    input_dft = 'tb09'\n").replace("1.0d-10","1.0d-12")
    for label,text in (("tb09",base.split("HUBBARD")[0]),("tb09U",base)):
        s,ps,a=go(label+"-mix",text); _,_,b=go(label+"-nk",text,scf_solver="newton-krylov")
        out=[f"{label}: dE {abs(a.total_energy-b.total_energy):.2e}", f"deig {np.abs(np.asarray(a.eigenvalues)[...,:2]-np.asarray(b.eigenvalues)[...,:2]).max():.2e}", f"drho {np.abs(np.asarray(a.density)-np.asarray(b.density)).max():.2e}", f"dtau {np.abs(np.asarray(a.tau)-np.asarray(b.tau)).max():.2e}"]
        if a.ns is not None: out.append(f"dns {np.abs(np.asarray(a.ns)-np.asarray(b.ns)).max():.2e}")
        m=np.asarray(a.density); out.append(f"M {float((m[0]-m[1]).mean()*s.cell.volume if hasattr(s.cell,'volume') else 0):.4f}")
        print(" | ".join(out), flush=True)
        if a.ns is not None:
            n=run_nscf(s,ps,a.density,s.kpoints,ns=a.ns,tau=a.tau,conv_thr=1e-10)
            n0=run_nscf(s,ps,a.density,s.kpoints,ns=0*a.ns,tau=a.tau,conv_thr=1e-10)
            e=np.asarray(a.eigenvalues)[...,:2]
            print("nscf deig(low 2 bands)", np.abs(np.asarray(n.eigenvalues)[...,:2]-e).max(), "| ns=0:", np.abs(np.asarray(n0.eigenvalues)[...,:2]-e).max(), flush=True)
if mode=="fcc2":
    raw=(W/"tests/data/qe/h-fcc-magnon-ldau.in").read_text().replace("1.0d-10","1.0d-12")
    s,ps,a=go("ldaU-mix",raw); _,_,b=go("ldaU-nk",raw,scf_solver="newton-krylov")
    print(f"ldaU: dE {abs(a.total_energy-b.total_energy):.2e} dns {np.abs(np.asarray(a.ns)-np.asarray(b.ns)).max():.2e}", flush=True)
    base=raw.replace("    nspin = 2\n","    nspin = 2\n    input_dft = 'tb09'\n")
    s,ps,a=go("tb09U-mix",base); _,_,b=go("tb09U-nk",base,scf_solver="newton-krylov")
    r1=run_scf(s,ps,conv_thr=1e-12,starting_density=b.density,starting_ns=b.ns,starting_tau=b.tau)
    print(f"mixer from nk state: conv={r1.converged} it={r1.iterations} E={r1.total_energy:.10f} dE vs nk {abs(r1.total_energy-b.total_energy):.2e} vs mix {abs(r1.total_energy-a.total_energy):.2e}", flush=True)
    r2=run_scf(s,ps,conv_thr=1e-12,scf_solver="newton-krylov",starting_density=a.density,starting_ns=a.ns,starting_tau=a.tau)
    print(f"nk from mixer state: conv={r2.converged} it={r2.iterations} E={r2.total_energy:.10f} dE vs mix {abs(r2.total_energy-a.total_energy):.2e} vs nk {abs(r2.total_energy-b.total_energy):.2e}", flush=True)
    for n,r in (("mix",a),("nk",b)): print(n,"ns diag", np.round(np.asarray(r.ns).reshape(-1)[:4],5))
if mode=="paw":
    from defuqumat.workflows.nscf import run_nscf
    base="""&control
  calculation = 'scf'
/
&system
  ibrav = 2, celldm(1) = 10.2, nat = 2, ntyp = 1,
  ecutwfc = 15.0, ecutrho = 120.0, nbnd = 8
  input_dft = 'tb09'
/
&electrons
  conv_thr = 1e-12
/
ATOMIC_SPECIES
 Si 28.086 Si.pbe-n-kjpaw_psl.0.1.UPF
ATOMIC_POSITIONS crystal
 Si 0.00 0.00 0.00
 Si 0.25 0.25 0.25
K_POINTS automatic
 4 4 4 0 0 0
HUBBARD {atomic}
U Si-3p 3.0
"""
    s,ps,a=go("pawU-mix",base); _,_,b=go("pawU-nk",base,scf_solver="newton-krylov")
    print(f"pawU solvers: dE {abs(a.total_energy-b.total_energy):.2e} deig(occ) {np.abs(np.asarray(a.eigenvalues)[...,:4]-np.asarray(b.eigenvalues)[...,:4]).max():.2e} dns {np.abs(np.asarray(a.ns)-np.asarray(b.ns)).max():.2e} dtau {np.abs(np.asarray(a.tau)-np.asarray(b.tau)).max():.2e}", flush=True)
    _,_,c=go("paw-mix",base.split("HUBBARD")[0]); _,_,d=go("paw-nk",base.split("HUBBARD")[0],scf_solver="newton-krylov")
    print(f"paw (no U) solvers: dE {abs(c.total_energy-d.total_energy):.2e} deig(occ) {np.abs(np.asarray(c.eigenvalues)[...,:4]-np.asarray(d.eigenvalues)[...,:4]).max():.2e}", flush=True)
    _,_,z=go("pawU0",base.replace("U Si-3p 3.0","U Si-3p 0.0"))
    print(f"U=0 vs no U: dE {abs(z.total_energy-c.total_energy):.2e} deig {np.abs(np.asarray(z.eigenvalues)-np.asarray(c.eigenvalues)).max():.2e}", flush=True)
    kw=dict(ns=a.ns,tau=a.tau,conv_thr=1e-10)
    if "becsum" in run_nscf.__code__.co_varnames: kw["becsum"]=a.becsum
    n=run_nscf(s,ps,a.density,s.kpoints,**kw); kw["ns"]=0*a.ns; n0=run_nscf(s,ps,a.density,s.kpoints,**kw)
    e=np.asarray(a.eigenvalues)[...,:4]
    print("nscf deig(occ)", np.abs(np.asarray(n.eigenvalues)[...,:4]-e).max(), "| ns=0:", np.abs(np.asarray(n0.eigenvalues)[...,:4]-e).max(), flush=True)
    for nm,r in (("tb09",c),("tb09+U",a)):
        ev=np.asarray(r.eigenvalues)*13.605693; print(nm,"gap",ev[...,4].min()-ev[...,3].max())
if mode=="spinor":
    from defuqumat.workflows.nscf import run_nscf
    raw=(W/"tests/data/qe/h-fcc-magnon-ldau.in").read_text().replace("1.0d-10","1.0d-12")
    base=raw.replace("    nspin = 2\n","    noncolin = .true.\n    angle1(1) = 30.0, angle2(1) = 20.0\n    input_dft = 'tb09'\n")
    s,ps,a=go("sp-mix",base); _,_,b=go("sp-nk",base,scf_solver="newton-krylov")
    print(f"spinor solvers: dE {abs(a.total_energy-b.total_energy):.2e} dns {np.abs(np.asarray(a.ns)-np.asarray(b.ns)).max():.2e} dtau {np.abs(np.asarray(a.tau)-np.asarray(b.tau)).max():.2e}", flush=True)
    if abs(a.total_energy-b.total_energy)>1e-5:
        r1=run_scf(s,ps,conv_thr=1e-12,starting_density=b.density,starting_ns=b.ns,starting_tau=b.tau)
        r2=run_scf(s,ps,conv_thr=1e-12,scf_solver="newton-krylov",starting_density=a.density,starting_ns=a.ns,starting_tau=a.tau)
        print(f"cross: mixer from nk {abs(r1.total_energy-b.total_energy):.2e}, nk from mixer {abs(r2.total_energy-a.total_energy):.2e}", flush=True)
    _,_,z=go("sp-U0",base.replace("U H-1s 2.0","U H-1s 0.0")); _,_,c=go("sp-noU",base.split("HUBBARD")[0])
    print(f"spinor U=0 vs no U: dE {abs(z.total_energy-c.total_energy):.2e} deig {np.abs(np.asarray(z.eigenvalues)-np.asarray(c.eigenvalues)).max():.2e}", flush=True)
    n=run_nscf(s,ps,a.density,s.kpoints,ns=a.ns,tau=a.tau,conv_thr=1e-10); n0=run_nscf(s,ps,a.density,s.kpoints,ns=0*a.ns,tau=a.tau,conv_thr=1e-10)
    e=np.asarray(a.eigenvalues)[...,:1]
    print("spinor nscf deig(occ)", np.abs(np.asarray(n.eigenvalues)[...,:1]-e).max(), "| ns=0:", np.abs(np.asarray(n0.eigenvalues)[...,:1]-e).max(), flush=True)
