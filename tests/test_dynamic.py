"""Acceptance check for the spatio-temporal ('4D') agent cost (written by the planner, criteria fixed beforehand).

Kinematic robot, open corridor, one person crossing at x = 3 m, arriving at the centreline when a 0.6 m/s robot
would (offset -1, 0, +1 s). Pass: the 4D planner reaches the goal in every case with robot-centre to person-surface
distance > 0.3 m, and its mean distance beats the old static smear (all predicted positions in one grid).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mppi import MPPI  # noqa: E402
from risk import RiskGrid  # noqa: E402
from sim import Obstacle  # noqa: E402

walls = [Obstacle("wall_l", "box", (4.0, 1.2), (4.5, 0.05, 0.6), 1.0),
         Obstacle("wall_r", "box", (4.0, -1.2), (4.5, 0.05, 0.6), 1.0)]
GOAL, XC, V, R = np.array([6.0, 0.0]), 3.0, 0.8, 0.25
KW = dict(w_head=3.0, w_back=10.0, w_lat=0.5)


def run(mode, offset):
    t0 = XC / 0.6 + offset - 1.8 / V  # person starts at y = -1.8 and walks +y at V from t0
    ctrl = MPPI(seed=0, dyn_lethal=0.25, **KW)
    pose, best = np.zeros(3), np.inf
    for k in range(300):
        t = 0.1 * k
        walked = max(t - t0, 0.0)
        ppos, pvel = np.array([XC, -1.8 + V * walked]), np.array([0.0, V if t >= t0 else 0.0])
        if mode == "4d":
            grid = RiskGrid.build(walls, {o.name: np.array(o.pos) for o in walls}, center_xy=pose[:2], lethal=0.25)
            u = ctrl.plan(pose, GOAL, grid.query, agents=np.array([[*ppos, *pvel, 10.0, R]]))
        else:  # old: the person (with its velocity, or none) inside one static grid
            person = Obstacle("person", "person", tuple(ppos), (R, 0.85), 10.0, tuple(pvel) if mode == "smear" else (0, 0))
            obs = walls + [person]
            grid = RiskGrid.build(obs, {o.name: np.array(o.pos) for o in obs}, center_xy=pose[:2], lethal=0.25)
            u = ctrl.plan(pose, GOAL, grid.query)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        pose = pose + 0.1 * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c, u[2]])
        best = min(best, np.hypot(*(pose[:2] - ppos)) - R)
        if np.hypot(*(pose[:2] - GOAL)) < 0.3:
            return True, best, t
    return False, best, 30.0


res = {m: [run(m, off) for off in (-1.0, 0.0, 1.0)] for m in ("4d", "smear", "nopred")}
for m, rs in res.items():
    print(m, [(ok, round(d, 2), round(t, 1)) for ok, d, t in rs])
assert all(ok and d > 0.3 for ok, d, _ in res["4d"]), res["4d"]
assert np.mean([d for _, d, _ in res["4d"]]) > np.mean([d for _, d, _ in res["smear"]]), "4D should beat the smear"
print("test_dynamic OK")
