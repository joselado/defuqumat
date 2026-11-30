"""The two-site model of the plan: one orbital per site, exchange splitting Delta, hopping t,
both up states filled. Four routes to J (each pair once, E = -J e1.e2):

  1. the closed form -Delta t^2 / (Delta^2 - 4 t^2);
  2. the state sum -(1/2) sum_nm (f_n - f_m)/(e_n - e_m) Re <n|D1|m><m|D2|n>;
  3. (1/2 pi) Im of the integral of Tr[D1 G_up_12 D2 G_dn_21] up to E_F, retarded G, on a
     semicircle in the upper half plane;
  4. the exact energy of the pair at a relative angle, E(theta), from the 4x4 spinor matrix:
     its second derivative at 0, and E(pi) - E(0) against 2 J.
"""
import numpy as np

import defuqumat

print("defuqumat from", defuqumat.__file__)
delta, t = 3.0, 0.4
closed = -delta * t ** 2 / (delta ** 2 - 4 * t ** 2)

hup = np.array([[-delta / 2, -t], [-t, -delta / 2]])
hdn = np.array([[+delta / 2, -t], [-t, +delta / 2]])
eu, cu = np.linalg.eigh(hup)
ed, cd = np.linalg.eigh(hdn)
fu, fd = np.ones(2), np.zeros(2)
d1 = np.diag([hup[0, 0] - hdn[0, 0], 0.0])        # Delta_1 = (H_up - H_dn) on site 1 = -Delta
d2 = np.diag([0.0, hup[1, 1] - hdn[1, 1]])
kernel = (fu[:, None] - fd[None, :]) / (eu[:, None] - ed[None, :])
t1 = cu.T @ d1 @ cd
t2 = cu.T @ d2 @ cd
state_sum = -0.5 * np.sum(kernel * t1 * t2)

# the contour: z = c + r exp(i phi), phi from pi to 0, between a point below the bands and E_F = 0
x, w = np.polynomial.legendre.leggauss(200)
phi = 0.5 * np.pi * (1 - x)                         # pi .. 0
c, r = -5.0, 5.0                                    # from -10 to 0
z = c + r * np.exp(1j * phi)
dz = 1j * r * np.exp(1j * phi) * (-0.5 * np.pi) * w
integral = 0.0
for zi, dzi in zip(z, dz):
    gu = np.linalg.inv(zi * np.eye(2) - hup)
    gd = np.linalg.inv(zi * np.eye(2) - hdn)
    integral += dzi * (d1[0, 0] * gu[0, 1] * d2[1, 1] * gd[1, 0])
green = integral.imag / (2 * np.pi)


def energy(theta):
    """The two lowest levels of the pair with the moment of site 2 turned by theta."""
    h = np.zeros((4, 4), dtype=complex)             # order: 1 up, 2 up, 1 dn, 2 dn
    b = -delta / 2                                  # B = (H_up - H_dn)/2 on a site
    h[0, 0], h[2, 2] = b, -b
    h[1, 1], h[3, 3] = b * np.cos(theta), -b * np.cos(theta)
    h[1, 3] = h[3, 1] = b * np.sin(theta)
    h[0, 1] = h[1, 0] = h[2, 3] = h[3, 2] = -t
    return np.sort(np.linalg.eigvalsh(h))[:2].sum()


print(f"closed form                     {closed:+.10f}")
print(f"state sum, prefactor -1/2       {state_sum:+.10f}")
print(f"(1/2pi) Im integral, retarded G {green:+.10f}")
for h in (0.2, 0.1, 0.05, 0.025):
    curvature = (energy(h) - 2 * energy(0.0) + energy(-h)) / h ** 2
    print(f"d2E/dtheta2 at step {h:<6}      {curvature:+.10f}   error {curvature - closed:+.2e}")
gap = energy(np.pi) - energy(0.0)
print(f"E(pi) - E(0)                    {gap:+.10f}  exact {delta - np.sqrt(delta**2 + 4*t**2):+.10f}")
print(f"2 J                             {2 * closed:+.10f}")
print(f"[E(pi) - E(0)] / (2 J)          {gap / (2 * closed):.6f}   ({100 * (1 - gap / (2 * closed)):.2f} per cent below)")
print(f"expansion: 1 - 4t^2/Delta^2 * (1 + 1/4) = {1 - 5 * t**2 / delta**2:.6f}")

# ---------------------------------------------------------------------------
# The antiferromagnetic reference: site 1 has the up level lower, site 2 the down level,
# and the lowest state of each channel is filled. The state sum is the second derivative in
# the angles by which the two onsite blocks turn. The moment of site 2 points down, so the
# angle between the moments is pi + theta_1 - theta_2 and e_1.e_2 = -cos(theta_1 - theta_2).
# J for E = -J e_1.e_2 is then s_1 s_2 times the state sum, with s the sign of each moment.
hup = np.array([[-delta / 2, -t], [-t, +delta / 2]])
hdn = np.array([[+delta / 2, -t], [-t, -delta / 2]])
eu, cu = np.linalg.eigh(hup)
ed, cd = np.linalg.eigh(hdn)
fu = fd = np.array([1.0, 0.0])
d1 = np.diag([hup[0, 0] - hdn[0, 0], 0.0])
d2 = np.diag([0.0, hup[1, 1] - hdn[1, 1]])
de = eu[:, None] - ed[None, :]
df = fu[:, None] - fd[None, :]
kernel = np.where(np.abs(de) < 1e-8, 0.0, df / np.where(np.abs(de) < 1e-8, 1.0, de))
raw = -0.5 * np.sum(kernel * (cu.T @ d1 @ cd) * (cu.T @ d2 @ cd))
rho_u = np.outer(cu[:, 0], cu[:, 0])
rho_d = np.outer(cd[:, 0], cd[:, 0])
signs = np.sign(np.diag(rho_u - rho_d))
a = delta ** 2 / 4 + t ** 2
exact = -(delta * t) ** 2 / (8 * a ** 1.5)          # from E(gamma) at gamma = pi, see DESIGN.md




print("\nantiferromagnetic reference")
print(f"moment signs                    {signs}")
print(f"state sum as it stands          {raw:+.10f}")
print(f"times s_1 s_2                   {signs[0] * signs[1] * raw:+.10f}")
print(f"closed form -(Dt)^2/(8 a^1.5)   {exact:+.10f}")
for h in (0.1, 0.05, 0.025):
    curvature = (energy(np.pi + h) - 2 * energy(np.pi) + energy(np.pi - h)) / h ** 2
    # E = -J cos(gamma): d2E/dgamma2 at pi is -J
    print(f"-d2E/dgamma2 at pi, step {h:<6} {-curvature:+.10f}")
print(f"J of the mapping, [E(pi) - E(0)]/2 = {(energy(np.pi) - energy(0.0)) / 2:+.10f}; "
      f"theorem at the ferromagnetic state {closed:+.10f}, at the antiferromagnetic state {exact:+.10f}")
