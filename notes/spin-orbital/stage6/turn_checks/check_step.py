"""The step rules of the per-atom stepper, on closed forms and on the toy SCF.

1. Two atoms with E = -J cos(phi_1 - phi_2), turned about one axis. Two separate
   per-atom Newton steps against the joint step.
2. The trust rule from a start past 90 degrees, where the torque grows along the
   descent: "halve when |G| did not fall" (OrientationStepper) against "halve
   when the gradient changed sign along the last step".
3. On the toy SCF: the sign of the step, the mask, the trust radius, and the
   plan's torque (m_out in place of m_out - m_in) with a field that is not
   parallel to the magnetization.
"""
import warnings
import numpy as np
import defuqumat
from defuqumat.scf.mixing import AndersonMixer
from toy import SiteStepper, pair_model, canted_start, run, angles, frozen_rows, Chain

warnings.simplefilter("ignore")
print("defuqumat from", defuqumat.__file__)
J = 0.01

print("\n1. separate Newton steps per atom on E = -J cos(phi1 - phi2), from 60 degrees")
phi = np.radians([0.0, 60.0])
for it in range(6):
    d = phi[0] - phi[1]
    g = J * np.sin(d) * np.array([1.0, -1.0])
    h = J * np.cos(d)                      # each atom's own curvature, the other held
    phi = phi - g / h
    print(f"   step {it + 1}: phi1 - phi2 = {np.degrees(phi[0] - phi[1]):+9.3f} deg")

print("\n2. the joint stepper on the same energy, turns about z, moments in the plane")


def closed_form(start_deg, halve_on, trust, steps=60, grow=True):
    phi = np.radians([0.0, start_deg])
    stepper = SiteStepper(2, trust=trust, start=1e9, start_rule="accuracy", halve_on=halve_on,
                          grow=grow)
    for it in range(1, steps + 1):
        d = phi[0] - phi[1]
        grad = np.zeros((2, 3)); grad[0, 2] = J * np.sin(d); grad[1, 2] = -J * np.sin(d)
        if abs(grad[0, 2]) < 1e-10:
            return it - 1, np.degrees(d)
        moments = np.array([[np.cos(p), np.sin(p), 0.0] for p in phi])
        frozen = frozen_rows(moments, np.array([True, True]))
        step = stepper.propose(grad, 0.0, frozen)
        phi = phi + step[:, 2]
    return steps, np.degrees(phi[0] - phi[1])


for start in (60.0, 120.0, 170.0, 179.0):
    for rule, grow in (("norm", False), ("overshoot", False), ("overshoot", True)):
        for trust in (0.1, 0.3):
            n, d = closed_form(start, rule, trust, grow=grow)
            label = rule + (" + grow" if grow else "")
            print(f"   from {start:5.1f} deg, halve on {label:16s}, trust {trust}: "
                  f"{n:3d} steps, ends at {d:+9.4f} deg")

print("\n3. on the toy pair (U = 12), Anderson 0.3, history rotate, a turn at every iteration")
model = Chain(eps=[0.0, -3.0, 0.0, -3.0], u=[12.0, 0.5, 12.0, 0.5],
              hops=[(0, 1, -1.0, 0), (1, 2, -1.0, 0), (2, 3, -1.0, 0), (3, 0, -1.0, 1)], nelec=6.0)
x0 = canted_start(model, {0: [1, 0, 0], 2: [0, 1, 0]}, charge=[1., 2., 1., 2.])
part = np.array([[1, .5, 0, .5], [0, .5, 1, .5]], float)
always = dict(start_rule="accuracy", start=1e9)
ref = run(model, x0, AndersonMixer(beta=0.3), weights=part, history="rotate", conv_thr=1e-14,
          torque_thr=1e-8, stepper_kw=always)
print(f"   reference arm: {ref['iterations']} it, E = {ref['energy']:.12f}")
for label, kw in [("sign of the step reversed", dict(sign=-1.0)),
                  ("trust 0.1", dict(stepper_kw=dict(always, trust=0.1))),
                  ("trust 1.0", dict(stepper_kw=dict(always, trust=1.0))),
                  ("old trust rule (halve on |G|)", dict(stepper_kw=dict(always, halve_on="norm"))),
                  ("growing first steps", dict(stepper_kw=dict(always, grow=True))),
                  ("common rotation not projected", dict(global_modes=False))]:
    r = run(model, x0, AndersonMixer(beta=0.3), weights=part, history="rotate", conv_thr=1e-14,
            torque_thr=1e-8, maxiter=600, **kw)
    a = angles(r["x"], [0, 2])[0, 1]
    print(f"   {label:32s}: conv {str(r['converged']):5s} it {r['iterations']:4d} turns {r['steps']:4d} "
          f"dE {r['energy'] - ref['energy']:+.1e} angle {a:8.3f}")

print("\n   the mask: a third turned 'atom' on a ligand, whose moment is induced and small, with")
print("   noise in the output density as a stand-in for the eigensolver's (the toy has none)")
w3 = np.array([[1, 0, 0, .5], [0, 0, 1, .5], [0, 1, 0, 0]], float)
for noise in (0.0, 1e-7, 1e-5):
    for label, use in (("masked below 0.1", True), ("mask dropped", False)):
        r = run(model, x0, AndersonMixer(beta=0.3), weights=w3, history="rotate",
                conv_thr=max(1e-14, 1e3 * noise ** 2), torque_thr=max(1e-8, 30 * noise),
                maxiter=600, stepper_kw=always, use_mask=use, noise=noise)
        print(f"   noise {noise:.0e}, {label:18s}: conv {str(r['converged']):5s} it {r['iterations']:4d} "
              f"turns {r['steps']:4d} dE {r['energy'] - ref['energy']:+.1e}")

print("\n   the plan's torque (m_out, not m_out - m_in) at a fixed point whose field is not parallel")
print("   to m: a uniform field h along x is added to the ligand-free pair, in the Hamiltonian only")


class Fielded(Chain):
    """The chain with a fixed Zeeman field: ``B_in`` then holds a part not parallel to m."""
    h = np.array([0.05, 0.0, 0.0])

    def hamiltonian(self, x):
        from toy import SIGMA
        ham = super().hamiltonian(x)
        z = -np.einsum("a,ast->st", self.h, SIGMA)
        for i in range(self.ns):
            ham[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2] += z
        return ham

    def field(self, x, total=False):
        b = super().field(x)
        return b - self.h[:, None] if total else b


fm = Fielded(eps=[0.0, 0.0], u=[6.0, 6.0], hops=[(0, 1, -1.0, 0), (1, 0, -1.0, 1)], nelec=2.0)
x1 = canted_start(fm, {0: [0.3, 1, 0], 1: [0.3, -1, 0.1]})
conv = run(fm, x1, AndersonMixer(beta=0.3), conv_thr=1e-24, maxiter=20000)
x = conv["x"]
x_out, _ = fm.solve(x)
w = np.eye(2)
b_total = fm.field(x, total=True)
t_plan = w @ np.cross(x_out[1:4].T, b_total.T)
t_res = w @ np.cross((x_out[1:4] - x[1:4]).T, fm.field(x).T)
print(f"   converged: {conv['converged']} in {conv['iterations']}, angle {angles(x, [0, 1])[0, 1]:.3f} deg, "
      f"|x_out - x_in| = {np.linalg.norm(x_out - x):.1e}")
print(f"   plan's torque with the whole field, per atom: {np.linalg.norm(t_plan, axis=1)}"
      f"   sum over atoms: {np.linalg.norm(t_plan.sum(axis=0)):.1e}")
print(f"   residual form, exchange field only, per atom: {np.linalg.norm(t_res, axis=1)}")
