"""Second read of Stage 6: which mutations of the transport code do the fast tests kill?

Run on a scratch copy of the package (``git archive`` of the branch with
``tests/unit/test_spiral_transport.py``), never on the worktree:
``mutations.py <copy> [names...]``. Each mutation is one exact replacement in one
file; the fast tests of the unit file are then run in a child Python with the
copy first on the path, and the file is restored. The first two are controls
that the author's list has as killed.
"""
import os
import subprocess
import sys
import time

COPY = os.path.abspath(sys.argv[1])
ONLY = sys.argv[2:]
TEST = "tests/unit/test_spiral_transport.py"
ST = "defuqumat/scf/spiral_transport.py"
CO = "defuqumat/scf/continuation.py"
SP = "defuqumat/workflows/spiral.py"

MUTATIONS = [
    ("C1 control: ns[1] with the conjugate phase", ST,
     "phase = np.exp(-1j * theta)", "phase = np.exp(+1j * theta)"),
    ("C2 control: the density not transported in continued_state", CO,
     "        density = transport_density(density, transfer.transport)\n", "        pass\n"),
    ("M1 becsum not transported in continued_state", CO,
     "        out = transport_becsum(out, calculation.augmentation.species_atoms,\n"
     "                               transfer.transport)\n", "        pass\n"),
    ("M2 ns: the slot index read as the atom index", CO,
     "converted = transport_ns(converted, calculation.hubbard.atoms,",
     "converted = transport_ns(converted, tuple(range(len(calculation.hubbard.atoms))),"),
    ("M3 between() folds the stored positions", ST,
     "                               dtype=float).reshape(-1, 3)\n"
     "        lattice = np.asarray(system.cell.at, dtype=float)\n",
     "                               dtype=float).reshape(-1, 3)\n"
     "        positions = positions - np.floor(positions)\n"
     "        lattice = np.asarray(system.cell.at, dtype=float)\n"),
    ("M4 the geometry of the target run, not the source", CO,
     "transport = SpiralTransport.between(system, system.spiral_q,",
     "transport = SpiralTransport.between(calculation.system, system.spiral_q,"),
    ("M5 the wavefunction span crosses a transport", CO,
     "    if wavefunctions and transfer.transport is None:\n", "    if wavefunctions:\n"),
    ("M6 tau crosses a transport", CO,
     "    if (state.frame is not None or state.transport is not None\n",
     "    if (state.frame is not None\n"),
    ("M7 F over its modulus", ST,
     "    return numerator / denominator\n", "    return numerator / np.abs(numerator)\n"),
    ("M8 the width 2 bohr", ST, "TRANSPORT_WIDTH = 1.0", "TRANSPORT_WIDTH = 2.0"),
    ("M9 the image reach 2 widths", ST, "IMAGE_REACH = 6.0", "IMAGE_REACH = 2.0"),
    ("M10 warm_start ignored", SP,
     "        if warm_start:\n            # Only what", "        if False:\n            # Only what"),
    ("M11 warm_start with a starting state not refused", SP,
     "    if warm_start and any(scf_options.get(name) is not None for name in (",
     "    if False and any(scf_options.get(name) is not None for name in ("),
    ("M12 frozen: only the source's constraints read", SP,
     "    held = _constraints(source) or _constraints(system)\n",
     "    held = _constraints(source)\n"),
    ("M13 frozen: only the system's constraints read", SP,
     "    held = _constraints(source) or _constraints(system)\n",
     "    held = _constraints(system)\n"),
    ("M14 frozen: the Harris term not asserted", SP,
     '        if "harris_correction" not in point.energy_terms:\n', "        if False:\n"),
    ("M15 frozen: the first diagonalisation at 1e-2", SP,
     "FROZEN_DIAGO_THR = 1.0e-10", "FROZEN_DIAGO_THR = 1.0e-2"),
    ("M16 frozen: a reachable conv_thr", SP,
     "starting_from=state, conv_thr=1.0e-300, max_iterations=1,",
     "starting_from=state, conv_thr=1.0e-2, max_iterations=1,"),
    ("M17 the transport applied to a seeded magnetization too", CO,
     '    if transfer.mode != "carry" or transfer.source != 4 or transfer.target != 4:\n'
     "        return None\n    system = getattr(result, \"system\", None)\n"
     "    if system is None or system.spiral_q is None or calculation.system.spiral_q is None:",
     "    if transfer.source != 4 or transfer.target != 4:\n"
     "        return None\n    system = getattr(result, \"system\", None)\n"
     "    if system is None or system.spiral_q is None or calculation.system.spiral_q is None:"),
    ("M18 frozen: a checkpoint_dir not refused", SP,
     '                 "starting_ns", "checkpoint_dir"):\n        if scf_options.get(name) is not None:\n'
     '            raise ValueError(f"{name} is not used by a frozen landscape',
     '                 "starting_ns"):\n        if scf_options.get(name) is not None:\n'
     '            raise ValueError(f"{name} is not used by a frozen landscape'),
    ("M19 several atoms: only the first one weighs in F", ST,
     "    for home in homes:\n        for shift in _image_range(lattice, reach):\n",
     "    for home in homes[:1]:\n        for shift in _image_range(lattice, reach):\n"),
]

env = dict(os.environ, PYTHONPATH=COPY, JAX_PLATFORMS="cpu")
for name, path, old, new in MUTATIONS:
    if ONLY and name.split()[0] not in ONLY:
        continue
    full = os.path.join(COPY, path)
    text = open(full).read()
    if text.count(old) != 1:
        print(f"{name}: NOT APPLIED ({text.count(old)} matches)", flush=True)
        continue
    open(full, "w").write(text.replace(old, new))
    t = time.time()
    try:
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-m", "not slow", "-p",
                              "no:cacheprovider", TEST], cwd=COPY, env=env,
                             capture_output=True, text=True)
    finally:
        open(full, "w").write(text)
    lines = [line for line in run.stdout.strip().splitlines() if line.strip()]
    last = lines[-1] if lines else run.stderr.strip().splitlines()[-1]
    failed = [line.split(" ")[1].split("::")[-1] for line in run.stdout.splitlines()
              if line.startswith("FAILED")]
    print(f"{name}: {'KILLED' if run.returncode else 'SURVIVED'} ({time.time() - t:.0f} s) "
          f"{last}  {' '.join(failed)}", flush=True)
