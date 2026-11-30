"""Timing probe: one SCF of each candidate cell, to decide what runs here."""
import sys
import numpy as np
import common

which = sys.argv[1]
if which == "h":
    text = (common.QE / "h-chain-spiral-offset.in").read_text()
    opts = dict(conv_thr=1e-11, mixing_beta=0.3, max_iterations=200)
elif which == "hu":
    text = (common.QE / "h-chain-spiral-offset.in").read_text() + "HUBBARD {ortho-atomic}\nU H-1s 3.0\n"
    opts = dict(conv_thr=1e-11, mixing_beta=0.3, max_iterations=200)
elif which == "o2us":
    text = (common.QE / "o2-chain-spiral-us.in").read_text()
    opts = dict(conv_thr=1e-8, mixing_beta=0.3, max_iterations=200)
system, result, seconds = common.scf(text, **opts)
print(which, "converged", result.converged, "iterations", result.iterations,
      "E", result.total_energy, f"{seconds:.1f}s")
print("density", np.shape(result.density), "site_moments", result.site_moments)
print("ns", None if result.ns is None else np.shape(result.ns))
b = getattr(result, "becsum", None)
print("becsum", None if not b else [None if x is None else np.shape(x) for x in b])
import resource
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
print("absolute magnetization", result.absolute_magnetization, "vector", result.magnetization_vector)
d = np.asarray(result.density)
print("max |m'_+|", np.abs(d[1] + 1j * d[2]).max(), "max |m_z|", np.abs(d[3]).max(), "max n", d[0].max())
if result.ns is not None:
    print("ns[0..3] slot 0:\n", np.asarray(result.ns)[:, 0])
