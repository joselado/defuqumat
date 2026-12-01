"""Is the torque the gradient of the Harris-Foulkes energy under the per-atom turn?

A finite difference of the one-shot functional at an input that is not
self-consistent, against ``-T_a``, with overlapping weights. On the toy chain of
``toy.py`` (a field parallel to the local magnetization, as LSDA).
"""
import numpy as np
import defuqumat
from toy import pair_model, canted_start, turn, torque

print("defuqumat from", defuqumat.__file__)
model = pair_model()
rng = np.random.default_rng(0)
x = canted_start(model, {0: [1, 0, 0], 2: [0.2, 1, 0.1], 1: [0.3, 0.2, 0.1], 3: [-0.1, 0.3, 0.2]},
                 charge=[1.0, 1.9, 1.1, 2.0])
x[1:4, 1] *= 0.1
x[1:4, 3] *= 0.1
weights = {"spheres": np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float),
           "partition": np.array([[1, .5, 0, .5], [0, .5, 1, .5]], float),
           "overlap": np.array([[1, .7, .2, .4], [.1, .6, 1, .5]], float)}
x_out, e0 = model.solve(x)
print("residual |x_out - x_in| =", np.linalg.norm(x_out - x))
h = 1e-4
for name, w in weights.items():
    t = torque(model, w, x, x_out)
    t_written = torque(model, w, x, x_out, residual_form=False)
    worst = 0.0
    for a in range(2):
        for c in range(3):
            om = np.zeros((2, 3)); om[a, c] = h
            ep = model.solve(turn(x, w, om))[1]
            em = model.solve(turn(x, w, -om))[1]
            fd = (ep - em) / (2 * h)
            worst = max(worst, abs(fd + t[a, c]))
    print(f"{name:10s} max|dE/dw (fd) + T| = {worst:.2e}   max|T| = {np.abs(t).max():.3e}"
          f"   max|T - T_as_written| = {np.abs(t - t_written).max():.2e}")
# the sign: the first step along +T turns the input moment toward the output moment
w = weights["spheres"]
t = torque(model, w, x, x_out)
for a, site in enumerate((0, 2)):
    m_in, m_out = x[1:4, site], x_out[1:4, site]
    before = np.degrees(np.arccos(m_in @ m_out / np.linalg.norm(m_in) / np.linalg.norm(m_out)))
    om = np.zeros((2, 3)); om[a] = 1e-3 * t[a] / np.linalg.norm(t[a])
    m_new = turn(x, w, om)[1:4, site]
    after = np.degrees(np.arccos(m_new @ m_out / np.linalg.norm(m_new) / np.linalg.norm(m_out)))
    print(f"atom {a}: angle(m_in, m_out) {before:.4f} deg -> {after:.4f} deg after a step of 0.057 deg along +T")
