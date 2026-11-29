"""Acceptance check for risk.py (written by the planner, not by the implementer)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from risk import RiskGrid, signed_distance, slice_2d  # noqa: E402
from sim import Obstacle, shelf_scenario  # noqa: E402

wall = Obstacle("wall", "box", (0.0, 2.0), (2.0, 0.05, 0.6), 1.0)
vase = Obstacle("vase", "cylinder", (0.0, -2.0), (0.15, 0.3), 5.0)
person = Obstacle("person", "person", (2.5, 0.0), (0.25, 0.85), 10.0, (0.0, 1.0))
obs = [wall, vase, person]
pos = {o.name: np.array(o.pos, float) for o in obs}

# signed distance
p = np.array([[0.0, 2.0 - 0.05 - 0.4, 0.3]])
assert abs(signed_distance(wall, pos["wall"], p)[0] - 0.4) < 1e-6
assert signed_distance(vase, pos["vase"], np.array([[0.0, -2.0, 0.2]]))[0] <= 0
assert abs(signed_distance(vase, pos["vase"], np.array([[0.0, -2.0, 0.6 + 0.3]]))[0] - 0.3) < 1e-6  # above top
assert signed_distance(wall, pos["wall"], np.zeros((5, 7, 3))).shape == (5, 7)

# severity ordering at equal (0.4 m) clearance, mid height; static grid (horizon 0 effect excluded by side)
g = RiskGrid.build(obs, pos, center_xy=(0.0, 0.0), size=(8.0, 6.0, 2.0), res=0.05, sigma=0.25)
q = np.array([
    [2.5 - 0.25 - 0.4, 0.0, 0.3],      # 0.4 m behind the person (opposite to its motion)
    [0.0, -2.0 + 0.15 + 0.4, 0.3],     # 0.4 m from vase
    [0.0, 2.0 - 0.05 - 0.4, 0.3],      # 0.4 m from wall
])
r = g.query(q)
assert r[0] > r[1] > r[2] > 0, r
assert g.query(np.array([[100.0, 100.0, 0.5]]))[0] == 0.0

# moving person: risk is pushed along its velocity (+y)
ahead, behind = g.query(np.array([[2.5, 1.0, 0.5], [2.5, -1.0, 0.5]]))
assert ahead > 2 * behind, (ahead, behind)

# binary mode ignores severity
b = RiskGrid.build([wall, vase], pos, center_xy=(0, 0), mode="binary", inflate=0.35)
rb = b.query(np.array([[0.0, 2.0 - 0.05 - 0.2, 0.3], [0.0, -2.0 + 0.15 + 0.2, 0.3], [0.0, 0.0, 0.3]]))
assert rb[0] == rb[1] > 0 and rb[2] == 0, rb

# 3D: shelf is risky at chest height, not at the floor below it; a 2D slice misses it entirely
sc = shelf_scenario()
sh = {o.name: o for o in sc}["shelf"]
spos = {o.name: np.array(o.pos, float) for o in sc}
g3 = RiskGrid.build(sc, spos, center_xy=sh.pos, res=0.1)
x, y = sh.pos
chest, floor = g3.query(np.array([[x, y, 1.0], [x, y, 0.1]]))
assert chest > 5.0 and floor < 0.5 * chest, (chest, floor)
names2d = {o.name for o in slice_2d(sc, z=0.3)}
assert "shelf" not in names2d and "wall_l" in names2d and "vase" in names2d, names2d
g2 = RiskGrid.build(slice_2d(sc), spos, center_xy=sh.pos, res=0.1)
assert g2.query(np.array([[x, y, 1.0]]))[0] < 0.1 * chest, "2D slice should not see the shelf (only the nearby wall)"

# performance
t0 = time.perf_counter()
for _ in range(5):
    RiskGrid.build(obs, pos, center_xy=(0, 0), size=(8.0, 6.0, 2.0), res=0.1)
tb = (time.perf_counter() - t0) / 5
pts = np.random.default_rng(0).uniform([-4, -3, 0], [4, 3, 2], (30000, 3))
t0 = time.perf_counter()
for _ in range(20):
    g.query(pts)
tq = (time.perf_counter() - t0) / 20
assert tb < 0.05, f"build {tb*1e3:.1f} ms"
assert tq < 0.002, f"query {tq*1e3:.2f} ms"
print(f"test_risk OK  build {tb*1e3:.1f} ms  query(30k) {tq*1e3:.2f} ms")
