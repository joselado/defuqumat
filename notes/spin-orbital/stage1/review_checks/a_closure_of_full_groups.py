"""A: closure of full groups under _compose; nonsymmorphic cells."""
import sys, glob, os, warnings
import numpy as np
import defuqumat
print("defuqumat:", defuqumat.__file__)
from defuqumat.io.pwin import parse_pw_input
from defuqumat.system.builder import build_system
from defuqumat.hubbard.orbitals import _operation_keys, _require_closed, _compose

WT = sys.argv[1]
files = sorted(glob.glob(os.path.join(WT, "tests/data/qe/*.in")))
seen = {}
bad = []
n = 0
for f in files:
    if f.endswith(".ph.in") or f.endswith(".pp.in"):
        continue
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            system = build_system(parse_pw_input(open(f).read()))
            group = system.symmetry_group(parent=True)
    except Exception as e:
        continue
    n += 1
    keys = _operation_keys(group)
    symm = group.symmorphic
    dup = len(set(keys)) != len(keys)
    try:
        _require_closed(keys)
        ok = True
    except ValueError:
        ok = False
    if not ok or dup:
        # how many products miss
        kept = set(keys)
        miss = sum(1 for a in keys for b in keys if _compose(a, b) not in kept)
        bad.append((os.path.basename(f), group.nsym, symm, dup, miss))
print("cells tried:", n)
print("full groups refused as 'not a group' or duplicate keys:", len(bad))
for b in bad[:60]:
    print("  ", b)
