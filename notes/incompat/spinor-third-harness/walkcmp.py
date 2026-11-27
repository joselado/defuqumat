"""The walked spin-orbit Se arms against the whole-k ones."""
import glob

import numpy as np

whole, walk = {}, {}
for path in sorted(glob.glob("out/se-base-*.npz")) + sorted(glob.glob("out-e/se-base-*.npz")):
    if "soc0" in path or "mut" in path:
        continue
    whole.update(dict(np.load(path)))
for path in sorted(glob.glob("out-walk/se-base-*.npz")):
    walk.update(dict(np.load(path)))
for key in sorted(set(whole) & set(walk)):
    if key == "volume":
        continue
    a, b = walk[key], whole[key]
    print(f"{key}: walked against whole {np.abs(a - b).max() / np.abs(b).max():.3e}")
