"""The driver's wiring of the per-atom turn, checked without an SCF (second read).

Every check here builds a ``Calculation`` and synthetic fields and calls the
code the driver calls, so it costs the setup of three cells and no
diagonalisation. Each is a candidate for the fast gate, which today reaches
``SiteTurn`` and ``_turn_sites`` only through the slow SCF tests.

1. Iron pair (ultrasoft): ``_turn_sites`` on a full Anderson history built by
   ``_mix`` under the default ``rho_ddot`` fit. A zero step keeps every entry
   and its recomputed fit vector equals the one ``_mix`` stored, which holds the
   unpacking of the history against the packing of ``_mix``. Equal steps of the
   two atoms are the global ``rotate_texture`` on every block of every entry,
   ``becsum`` included. ``'drop'`` empties the history. Elk's mixer keeps its
   steps and turns its last residual. And the cost of one turn of the history.
2. PAW oxygen chain (a spiral): the PAW share of ``SiteTurn.torques`` against a
   central difference of ``deband`` of the ``becsum`` turned by ``SiteTurn.turn``,
   every atom and axis, which holds ``at_atoms`` and ``omega_at``.
   With one turned atom the other is a ligand at ``w_0 = 1``, and its share must
   land on atom 0, which is the only reach of the ligand split through ``SiteTurn``.
3. Hydrogen spiral with a U: the same for the Hubbard share through ``turn_ns``.
4. Cell C's own layout (PAW PBE, ``ortho-atomic`` U, a spiral): the history with
   density, PAW ``becsum`` and a complex ``ns`` packed, a zero step against
   ``_mix``'s fit vectors (``ns_ddot`` included), and equal steps about ``z``
   against ``rotate_texture`` and ``rotate_ns`` on every block.

Section 1 also checks that a one-atom turn leaves nothing outside the dense list.

Run from the worktree root, one Python at a time:

    PYTHONPATH=$PWD tools/local/py1.sh notes/spin-orbital/stage6/review_turn/wiring.py
"""

import time
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import defuqumat
from defuqumat.basis.fft import g_to_r
from defuqumat.forces.torque import rotate_texture
from defuqumat.io.pwin import parse_pw_input
from defuqumat.pseudo import read_upf
from defuqumat.scf.driver import Calculation, _mix, _paw_deband, _rho_ddot_metric, _turn_sites
from defuqumat.scf.mixing import AdaptiveMixer, AndersonMixer
from defuqumat.scf.orientation import rotation_matrix
from defuqumat.scf.site_turn import SiteTurn
from defuqumat.system import build_system

print("defuqumat from", defuqumat.__file__, flush=True)
ROOT = Path(defuqumat.__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
rng = np.random.default_rng(17)


def cell(name, replace=(), extra=""):
    text = (DATA / "qe" / name).read_text()
    for old, new in replace:
        assert old in text
        text = text.replace(old, new)
    system = build_system(parse_pw_input(text + extra))
    pseudos = tuple(read_upf(DATA / "pseudo" / s.pseudo_file)
                    for s in system.structure.species)
    t = time.time()
    calculation = Calculation(system, pseudos)
    print(f"  Calculation of {name}: {time.time() - t:.1f} s", flush=True)
    return calculation


def smooth_density(calculation, scale=1.0):
    """A real four-channel field with every coefficient on the dense list."""
    dense = calculation.basis.dense
    grid = tuple(int(n) for n in dense.grid)
    n = len(np.asarray(dense.fft_index))
    c = (rng.normal(size=(4, n)) + 1j * rng.normal(size=(4, n))) / np.sqrt(n)
    field = np.array(np.real(np.asarray(g_to_r(jnp.asarray(c), jnp.asarray(dense.fft_index), grid))))
    field[0] += 1.0
    return scale * field


def random_becsum(calculation):
    out = []
    for channels in calculation.species_channels:
        if channels is None:
            out.append(None)
            continue
        nat_t, nh = np.shape(channels)
        b = rng.normal(size=(4, nat_t, nh, nh))
        out.append(b + np.swapaxes(b, -1, -2))
    return tuple(out)


def packed_blocks(vector, rho_shape, becsum_shapes):
    head = int(np.prod(rho_shape))
    blocks = [vector[:head].reshape(rho_shape)]
    offset = head
    for shape in becsum_shapes:
        if shape is None:
            continue
        size = int(np.prod(shape))
        blocks.append(vector[offset:offset + size].reshape(shape))
        offset += size
    return blocks


def report(label, value, bound):
    verdict = "ok" if value < bound else "FAIL"
    print(f"  {label:62s} {value:.2e}  (bound {bound:.0e})  {verdict}", flush=True)
    return value < bound


# -- 1. the iron pair ------------------------------------------------------------
print("1. iron pair, ultrasoft, the history under the default fit", flush=True)
calc = cell("fe2-canted-nosoc.in")
turn = SiteTurn(calc, (0, 1))
mixer = AndersonMixer(beta=0.3, history=8)
mixer.metric = _rho_ddot_metric(calc)
rho = smooth_density(calc)
becsum = random_becsum(calc)
for _ in range(8):
    rho_out = rho + 0.05 * smooth_density(calc, 0.0) + 0.02 * smooth_density(calc)
    becsum_out = tuple(None if b is None else b + 0.05 * rng.normal(size=b.shape)
                       for b in becsum)
    mixed = _mix(mixer, jnp.asarray(rho), jnp.asarray(rho_out), becsum, becsum_out)
    rho, becsum = np.asarray(mixed[0]), tuple(None if b is None else np.asarray(b)
                                              for b in mixed[1])
fits_before = [f.copy() for f in mixer._fits]
densities_before = [d.copy() for d in mixer._densities]
residuals_before = [r.copy() for r in mixer._residuals]
rho_shape = rho.shape
becsum_shapes = [None if b is None else b.shape for b in becsum]
print(f"  history {len(mixer._residuals)} entries, packed length "
      f"{mixer._residuals[0].size}, fit length {fits_before[0].size}", flush=True)

zero = np.zeros((2, 3))
_turn_sites(turn, zero, mixer, jnp.asarray(rho), becsum, None, "rotate")
ok = len(mixer._fits) == len(fits_before) == len(mixer._residuals)
print(f"  zero step: history kept at {len(mixer._fits)} entries: {ok}", flush=True)
miss = max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(mixer._fits, fits_before))
report("zero step: refit of each packed residual vs _mix's fit vector", miss, 1e-12)
miss = max(np.abs(a - b).max() for a, b in zip(mixer._densities, densities_before))
report("zero step: stored inputs unchanged", miss, 1e-13)
print(f"  zero step: Gram matrix dropped: {mixer._gram is None}", flush=True)

# Equal steps of both atoms: the global rotation on every block of every entry.
omega = np.array([0.2, -0.1, 0.25])
before = [d.copy() for d in mixer._densities]
res_before = [r.copy() for r in mixer._residuals]
t = time.time()
rho_turned, becsum_turned, _ = _turn_sites(turn, np.stack([omega, omega]), mixer,
                                           jnp.asarray(rho), becsum, None, "rotate")
cost = time.time() - t
R = rotation_matrix(omega)
worst = 0.0
for new, old in zip(mixer._densities + mixer._residuals, before + res_before):
    for a, b in zip(packed_blocks(new, rho_shape, becsum_shapes),
                    packed_blocks(old, rho_shape, becsum_shapes)):
        expect = np.asarray(rotate_texture(b, R))
        worst = max(worst, np.abs(a - expect).max() / np.abs(expect).max())
report("equal steps: every history block is the global rotation", worst, 1e-12)
worst = np.abs(np.asarray(rho_turned) - np.asarray(rotate_texture(rho, R))).max()
report("equal steps: the next input is the global rotation", worst, 1e-12)
worst = max(np.abs(np.asarray(a) - np.asarray(rotate_texture(b, R))).max()
            for a, b in zip(becsum_turned, becsum) if b is not None)
report("equal steps: the next becsum is the global rotation", worst, 1e-12)
miss = max(np.abs(np.asarray(f) - np.asarray(mixer.metric(
    jnp.asarray(packed_blocks(r, rho_shape, becsum_shapes)[0]), None, None))).max()
    for f, r in zip(mixer._fits, mixer._residuals))
report("equal steps: each fit vector is the metric of its turned residual", miss, 1e-12)

# A turn of one atom: the change stays on the dense list (the projection).
index = np.asarray(calc.basis.dense.fft_index)
one = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3]])
changed = np.asarray(turn.turn_grid(jnp.asarray(rho), one)) - rho
box = np.fft.fftn(changed[1:], axes=(-3, -2, -1)).reshape(3, -1)
outside = np.ones(box.shape[1], dtype=bool)
outside[index] = False
report("one-atom turn: change outside the dense list / inside",
       np.abs(box[:, outside]).max() / np.abs(box[:, ~outside]).max(), 1e-12)

# A turn of one atom: time it with a full history.
step = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])
times = []
for _ in range(3):
    t = time.time()
    _turn_sites(turn, step, mixer, jnp.asarray(rho), becsum, None, "rotate")
    times.append(time.time() - t)
print(f"  one turn of a history of {len(mixer._residuals)} entries: "
      f"{np.median(times):.3f} s median of 3 (first call {cost:.3f} s)", flush=True)
grid_v = smooth_density(calc)
times = []
for _ in range(3):
    t = time.time()
    turn.torques(jnp.asarray(rho), jnp.asarray(rho_out), jnp.asarray(grid_v))
    turn.site_moments(jnp.asarray(rho))
    times.append(time.time() - t)
print(f"  the grid torque and site moments: {np.median(times) * 1e3:.1f} ms median of 3",
      flush=True)

_turn_sites(turn, step, mixer, jnp.asarray(rho), becsum, None, "drop")
print(f"  'drop': history emptied: {len(mixer._residuals) == 0 and len(mixer._fits) == 0}",
      flush=True)

elk = AdaptiveMixer(beta=0.05)
for _ in range(3):
    rho_out = rho + 0.02 * smooth_density(calc)
    _mix(elk, jnp.asarray(rho), jnp.asarray(rho_out), becsum, becsum)
betas, previous = elk._betas.copy(), elk._previous.copy()
_turn_sites(turn, np.stack([omega, omega]), elk, jnp.asarray(rho), becsum, None, "rotate")
same_steps = np.array_equal(elk._betas, betas)
worst = max(np.abs(a - np.asarray(rotate_texture(b, R))).max()
            for a, b in zip(packed_blocks(elk._previous, rho_shape, becsum_shapes),
                            packed_blocks(previous, rho_shape, becsum_shapes)))
print(f"  Elk's mixer: step lengths kept: {same_steps}", flush=True)
report("Elk's mixer: last residual is the global rotation", worst, 1e-12)


# -- 2. the PAW share on a PAW spiral ---------------------------------------------
def share_check(calc, label, becsum_pair=None, ns_pair=None, deband=None, v_ns=None,
                atoms=(0, 1)):
    turn = SiteTurn(calc, atoms)
    nt = len(atoms)
    rho0 = smooth_density(calc)
    v0 = smooth_density(calc)
    kwargs = {}
    if becsum_pair is not None:
        kwargs.update(becsum_in=becsum_pair[0], becsum_out=becsum_pair[1], deband=deband)
        delta = tuple(None if a is None else np.asarray(b) - np.asarray(a)
                      for a, b in zip(*becsum_pair))

        def energy(omegas):
            return float(deband(tuple(turn.turn(rho0, delta, None, omegas)[1])))
    else:
        kwargs.update(ns_in=ns_pair[0], ns_out=ns_pair[1], v_ns=v_ns)
        delta_ns = np.asarray(ns_pair[1]) - np.asarray(ns_pair[0])

        def energy(omegas):
            turned = np.asarray(turn.turn(rho0, (), jnp.asarray(delta_ns), omegas)[2])
            return float(np.real(np.sum(turned * np.asarray(v_ns))))
    grid_only = turn.torques(rho0, rho0, v0)
    total = turn.torques(rho0, rho0, v0, **kwargs)
    assert np.abs(grid_only).max() == 0.0
    h = 1e-4
    fd = np.zeros((nt, 3))
    for a in range(nt):
        for c in range(3):
            plus, minus = np.zeros((nt, 3)), np.zeros((nt, 3))
            plus[a, c], minus[a, c] = h, -h
            fd[a, c] = (energy(plus) - energy(minus)) / (2 * h)
    print(f"  {label}: torque\n{np.round(total, 6)}\n  central difference\n{np.round(fd, 6)}",
          flush=True)
    report(f"{label}: share against the difference of the turned pairing",
           np.abs(total - fd).max() / np.abs(fd).max(), 1e-6)


print("2. PAW oxygen chain (spiral): the PAW share through at_atoms", flush=True)
calc = cell("o2-chain-spiral-us.in", replace=(("O.pz-rrkjus.UPF", "O.pz-kjpaw.UPF"),))
aug = calc.augmentation
nkb = max(aug.channel_offsets) + max(np.shape(c)[-1] for c in calc.species_channels
                                     if c is not None)
ddd = rng.normal(size=(4, nkb, nkb))
ddd = jnp.asarray(ddd + np.swapaxes(ddd, -1, -2))
b_in = random_becsum(calc)
b_out = tuple(None if b is None else b + rng.normal(size=b.shape) for b in b_in)
share_check(calc, "PAW", becsum_pair=(b_in, b_out),
            deband=partial(_paw_deband, ddd, aug))
# One turned atom: the other is then a ligand with w_0(tau_1) = 1, so its share
# goes to atom 0 through at_atoms. (SiteTurn itself takes one atom; only the
# driver's guard asks for two.) This is the only place the ligand split of
# at_atoms is reached through SiteTurn: on the two-atom cells it is the identity.
share_check(calc, "PAW, atom 1 as a ligand of atom 0", becsum_pair=(b_in, b_out),
            deband=partial(_paw_deband, ddd, aug), atoms=(0,))

print("3. hydrogen spiral with a U: the Hubbard share through turn_ns", flush=True)
calc = cell("h2-chain-spiral.in", extra="HUBBARD {atomic}\nU H-1s 4.0\n")
ns0 = np.asarray(calc.starting_ns())
shape = ns0.shape
n_in = rng.normal(size=shape) + 1j * rng.normal(size=shape)
n_out = n_in + rng.normal(size=shape) + 1j * rng.normal(size=shape)
v = rng.normal(size=shape) + 1j * rng.normal(size=shape)
print(f"  ns shape {shape}, slot atoms {SiteTurn(calc, (0, 1)).slot_atoms}", flush=True)
share_check(calc, "Hubbard", ns_pair=(jnp.asarray(n_in), jnp.asarray(n_out)),
            v_ns=jnp.asarray(v))


print("4. cell C's own layout (PAW PBE, ortho-atomic U, spiral): density, becsum, ns", flush=True)
calc = cell("o2-chain-spiral-us.in", replace=(("O.pz-rrkjus.UPF", "O.pbe-kjpaw.UPF"),),
            extra="HUBBARD {ortho-atomic}\nU O-2p 4.0\n")
turn = SiteTurn(calc, (0, 1))
mixer = AndersonMixer(beta=0.3, history=8)
mixer.metric = _rho_ddot_metric(calc)


def spiral_density(scale=1.0):
    """On a spiral the transverse pair lives on the displaced list: put it there."""
    return np.array(np.asarray(turn.project(jnp.asarray(smooth_density(calc, scale)))))


rho = spiral_density()
becsum = random_becsum(calc)
ns_shape = np.shape(calc.starting_ns())
ns = rng.normal(size=ns_shape) + 1j * rng.normal(size=ns_shape)
for _ in range(6):
    rho_out = rho + 0.02 * spiral_density()
    becsum_out = tuple(None if b is None else b + 0.05 * rng.normal(size=b.shape)
                       for b in becsum)
    ns_out = ns + 0.05 * (rng.normal(size=ns_shape) + 1j * rng.normal(size=ns_shape))
    mixed = _mix(mixer, jnp.asarray(rho), jnp.asarray(rho_out), becsum, becsum_out,
                 jnp.asarray(ns), jnp.asarray(ns_out))
    rho = np.asarray(mixed[0])
    becsum = tuple(None if b is None else np.asarray(b) for b in mixed[1])
    ns = np.asarray(mixed[2])
fits_before = [f.copy() for f in mixer._fits]
print(f"  history {len(mixer._residuals)} entries, packed length {mixer._residuals[0].size}, "
      f"fit length {fits_before[0].size} (ns term included)", flush=True)
_turn_sites(turn, np.zeros((2, 3)), mixer, jnp.asarray(rho), becsum, jnp.asarray(ns), "rotate")
miss = max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(mixer._fits, fits_before))
report("zero step: refit (density and ns) vs _mix's fit vector", miss, 1e-12)
before = [d.copy() for d in mixer._densities + mixer._residuals]
phi = 0.4
omega_z = np.array([0.0, 0.0, phi])
rho_t, becsum_t, ns_t = _turn_sites(turn, np.stack([omega_z, omega_z]), mixer,
                                    jnp.asarray(rho), becsum, jnp.asarray(ns), "rotate")
R = rotation_matrix(omega_z)
from defuqumat.scf.driver import _ns_dtypes, _pack_ns  # noqa: E402
from defuqumat.scf.orientation import rotate_ns  # noqa: E402
rho_shape, becsum_shapes = rho.shape, [None if b is None else b.shape for b in becsum]
head = int(np.prod(rho_shape)) + sum(int(np.prod(b)) for b in becsum_shapes if b is not None)
dtype, real = _ns_dtypes(ns)
worst = worst_ns = 0.0
for new, old in zip(mixer._densities + mixer._residuals, before):
    for a, b in zip(packed_blocks(new, rho_shape, becsum_shapes),
                    packed_blocks(old, rho_shape, becsum_shapes)):
        expect = np.asarray(rotate_texture(b, R))
        worst = max(worst, np.abs(a - expect).max() / np.abs(expect).max())
    old_ns = np.ascontiguousarray(old[head:], dtype=real).view(dtype).reshape(ns_shape)
    expect = _pack_ns(rotate_ns(old_ns, omega_z), dtype, real)
    worst_ns = max(worst_ns, np.abs(new[head:] - expect).max() / np.abs(expect).max())
report("equal z-steps: density and becsum blocks are the global rotation", worst, 1e-12)
report("equal z-steps: every ns block is rotate_ns", worst_ns, 1e-12)
report("equal z-steps: the next ns is rotate_ns",
       np.abs(np.asarray(ns_t) - rotate_ns(ns, omega_z)).max(), 1e-12)
