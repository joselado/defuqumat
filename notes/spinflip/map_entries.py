import ast, collections
src=open("defuqumat/calculator.py").read(); tree=ast.parse(src)
AWARE={"get_scf","get_forces","get_stress","get_relax","get_bands","get_nscf","get_dos"}
cls=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Calculator"][0]
uses=collections.defaultdict(set); aware_uses=collections.defaultdict(set)
for f in cls.body:
    if not isinstance(f,ast.FunctionDef) or not f.name.startswith(("get_","write_")): continue
    imported={}
    for n in ast.walk(f):
        if isinstance(n,ast.ImportFrom) and n.module and n.module.startswith("defuqumat"):
            for a in n.names: imported[a.asname or a.name]=(n.module,a.name)
    called=set()
    for n in ast.walk(f):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in imported: called.add(imported[n.func.id])
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=="self" and n.func.attr.startswith("_"): called.add(("self",n.func.attr))
    for c in called: (aware_uses if f.name in AWARE else uses)[c].add(f.name)
for c in sorted(uses):
    flag = " ALSO-AWARE:"+",".join(sorted(aware_uses[c])) if c in aware_uses else ""
    print(c[0], c[1], "<-", ",".join(sorted(uses[c])), flag)
