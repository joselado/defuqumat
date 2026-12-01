"""Second read of Stage 6: the modulus of F halfway between an atom and its image.

For one atom per cell and dq along the chain, the two nearest images weigh the
same on the mid plane, so F = cos(pi dq) there, whatever the width. Checked on
the hydrogen chain's cell for grids that do and do not hold the mid plane, and
against a direct sum over images with no rescaling.
"""
import numpy as np

from defuqumat.scf.spiral_transport import SpiralTransport, transport_factor

at = np.diag([12.0, 12.0, 5.0])
tau = np.array([[0.1, 0.05, 0.3]])
for dq3 in (0.04, 0.06):
    for nz in (10, 15, 20):
        shape = (24, 24, nz)
        t = SpiralTransport(dq=(0.0, 0.0, dq3), positions=tau, lattice=at)
        f = transport_factor(shape, t)
        x = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), axis=-1)
        num = np.zeros(shape, complex)
        den = np.zeros(shape)
        for i in range(-2, 3):
            for j in range(-2, 3):
                for k in range(-6, 7):
                    d = x - (tau[0] + np.array([i, j, k]))
                    w = np.exp(-np.sum((d @ at) ** 2, axis=-1))
                    num += w * np.exp(2j * np.pi * (d @ np.array(t.dq)))
                    den += w
        ok = den > 1e-200
        direct = float(np.max(np.abs(f - num / np.where(ok, den, 1.0))[ok]))
        on_axis = np.abs(f[2, 1, :])          # a column near the atom
        print(f"dq = {dq3}, nz = {nz}: min |F| = {np.min(np.abs(f)):.5f}, cos(pi dq) = "
              f"{np.cos(np.pi * dq3):.5f}, |F| along z on a column near the atom "
              f"{np.round(on_axis, 5)}; against the direct sum where it does not underflow: "
              f"{direct:.1e}", flush=True)
