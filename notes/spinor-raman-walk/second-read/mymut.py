import sys
from pathlib import Path
root, name = Path(sys.argv[1]), sys.argv[2]
ph = root / "defuqumat/response/phonon.py"
nl = root / "defuqumat/response/nonlinear.py"
cp = root / "defuqumat/response/chunked_phonon.py"
def sub(path, old, new):
    s = path.read_text(); assert s.count(old) == 1, (name, s.count(old)); path.write_text(s.replace(old, new))
if name == "lacks-none":
    sub(ph, "    from defuqumat.response.electrostriction import fully_relativistic_paw\n\n    if fully_relativistic_paw(calculation):",
        "    from defuqumat.response.electrostriction import fully_relativistic_paw\n\n    return None\n    if fully_relativistic_paw(calculation):")
elif name == "no-backstop":
    sub(ph, "    if streamed and calculation.noncolin and calculation.nspin_mag != 1:", "    if False:")
elif name == "raman-no-rule":
    sub(nl, "        whole_k=_walk_lacks(calculation, None))", "        whole_k=None)")
elif name == "mixed-conj":
    sub(cp, "                qq = jnp.asarray(moved.qq_so).astype(psi.dtype)", "                qq = jnp.asarray(moved.qq_so).conj().astype(psi.dtype)")
elif name == "metal-line":
    sub(ph, '    if calculation.system.occupations != "fixed":\n        # :func:`_overlap_metal`', '    if False:\n        # :func:`_overlap_metal`')
else:
    raise SystemExit(name)
print("mutated", name)
