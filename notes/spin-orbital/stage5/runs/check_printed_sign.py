"""The sign of arXiv:2009.01910, Eq. (19), applied literally to the two-site model.

Eq. (19): J_ij = -(1/4 pi) Im int^{E_F} Tr(Delta_i G^up_ij Delta_j G^dn_ji), pairs twice
(its Eq. (1): E = -sum_{i != j} J S_i.S_j, unit spins), Delta = p^up - p^dn = H_up - H_dn,
G = (eps - H)^-1 on a contour in the upper half plane (its Eq. (5) and Sec. 3). The exact
energy of the pair at an angle gamma is E(gamma) = -sqrt(a + D t cos(gamma/2)) - sqrt(a - D t
cos(gamma/2)), whose minimum decides the sign: pairs twice, E = -2 J cos(gamma).

Also Eq. (12) against a two-level system: the second-order energy of an occupied level a and
an empty level b coupled by v is -|v|^2/(b - a), and -(1/2 pi) Im int f Tr(G V G V) gives it.
"""
import numpy as np

delta, t = 3.0, 0.4
hup = np.array([[-delta / 2, -t], [-t, -delta / 2]])
hdn = hup + delta * np.eye(2)
d1 = np.diag([-delta, 0.0])
d2 = np.diag([0.0, -delta])
x, w = np.polynomial.legendre.leggauss(400)
phi = 0.5 * np.pi * (1 - x)
c, r = -5.0, 5.0                      # from -10 to E_F = 0 through the upper half plane
z = c + r * np.exp(1j * phi)
dz = 1j * r * np.exp(1j * phi) * (-0.5 * np.pi) * w


def contour(f):
    return sum(dzi * f(zi) for zi, dzi in zip(z, dz))


def trace(zi):
    gu = np.linalg.inv(zi * np.eye(2) - hup)
    gd = np.linalg.inv(zi * np.eye(2) - hdn)
    return np.trace(d1 @ gu @ d2 @ gd)


integral = contour(trace).imag
a = delta ** 2 / 4 + t ** 2
energy = lambda g: -np.sqrt(a + delta * t * np.cos(g / 2)) - np.sqrt(a - delta * t * np.cos(g / 2))
print(f"Im int Tr(D1 Gup_12 D2 Gdn_21)          {integral:+.10f}")
print(f"Eq. (19) as printed, -(1/4pi) Im int    {-integral / (4 * np.pi):+.10f}  (pairs twice)")
print(f"the code's form, +(1/4pi) Im int        {+integral / (4 * np.pi):+.10f}  (pairs twice)")
print(f"exact: E(pi) - E(0) = {energy(np.pi) - energy(0.0):+.10f}, so the pair is antiferromagnetic;"
      f" J (pairs twice) from d2E/dgamma2 at 0, divided by 2: "
      f"{(energy(1e-3) - 2 * energy(0) + energy(-1e-3)) / 1e-6 / 2:+.10f}")
# Eq. (12): a two-level system
ea, eb, v = -1.0, 0.5, 0.2
h0 = np.diag([ea, eb])
V = np.array([[0, v], [v, 0]])
second = contour(lambda zi: np.trace(np.linalg.inv(zi * np.eye(2) - h0) @ V
                                     @ np.linalg.inv(zi * np.eye(2) - h0) @ V)).imag
print(f"two levels: -(1/2pi) Im int Tr(GVGV) = {-second / (2 * np.pi):+.10f}, exact -v^2/(b-a) = "
      f"{-v * v / (eb - ea):+.10f}")
