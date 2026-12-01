"""The smallest weight of each turned atom inside its own PAW sphere, on cell C.

``O.pbe-kjpaw.UPF`` has ``cutoff_r = 1.3`` bohr; the dense grid of the chain at
200 Ry is 45 x 45 x 24. The design's setup line, not written in the code.
"""
import numpy as np

from common import O2C
from defuqumat.io.pwin import parse_pw_input
from defuqumat.scf.locals import _grid_points, _minimum_image_distances
from defuqumat.scf.site_turn import build_site_weights
from defuqumat.system import build_system

system = build_system(parse_pw_input(O2C))
grid = (45, 45, 24)
weights = np.asarray(build_site_weights(system.cell, system.structure, grid, (0, 1)).weights)
positions = np.asarray(system.structure.positions_crystal(system.cell)) % 1.0
d = _minimum_image_distances(_grid_points(grid), positions, np.asarray(system.cell.at))
for a in range(2):
    inside = d[:, a] <= 1.3
    print(f"atom {a}: {inside.sum()} points within 1.3 bohr, smallest w_a "
          f"{weights[a].reshape(-1)[inside].min():.6f}")
print("nearest distance between the atoms",
      _minimum_image_distances(positions[:1], positions[1:], np.asarray(system.cell.at)))
