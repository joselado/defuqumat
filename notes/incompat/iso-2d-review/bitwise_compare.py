"""Compare the two arms of bitwise.py key by key: python bitwise_compare.py <master.npz> <branch.npz>"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for key in sorted(a.files):
    same = np.array_equal(a[key], b[key])
    print(f"{key:18s} bit-identical={same}  max|diff|={np.abs(a[key] - b[key]).max():.1e}")
