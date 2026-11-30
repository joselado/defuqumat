import sys, os, warnings
import numpy as np
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.hubbard.orbitals import _operation_keys, _require_closed, _compose
WT = sys.argv[1]
for name in ("co-hcp-anisotropy-sr.in", "al-elph-nosym.in", "se-trigonal.in"):
    system = build_system(parse_pw_input(open(os.path.join(WT, "tests/data/qe", name)).read()))
    group = system.symmetry_group(parent=True)
    keys = _operation_keys(group)
    kept = set(keys)
    ts = sorted({t for k in keys for t in k[1]})
    print(name, "nsym", group.nsym, "translation components in keys:", ts)
    raw = sorted({round(float(t), 12) for tr in group.translations for t in tr})
    print("   raw:", raw)
    shown = 0
    for a in keys:
        for b in keys:
            c = _compose(a, b)
            if c not in kept and shown < 2:
                # nearest key with the same rotation
                same = [k for k in keys if k[0] == c[0]]
                print("   product translation", c[1], "nearest in group", [k[1] for k in same])
                shown += 1
