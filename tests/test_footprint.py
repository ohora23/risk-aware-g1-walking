"""Acceptance check for US-005 (written by the planner): oriented footprint passes the gap, circular does not.

Kinematic robot with perfect tracking, nominal gap (0.32 m), risk grid from risk.py.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mppi import BODY_Z, MPPI  # noqa: E402
from risk import RiskGrid, signed_distance  # noqa: E402
from sim import GOAL, gap_scenario  # noqa: E402

HALF_W, X_BACK, X_FRONT = 0.185, -0.07, 0.16   # measured 29dof G1 (elbows 1 rad), see progress.txt
ORIENTED = [(x, y) for x in (X_BACK, (X_BACK + X_FRONT) / 2, X_FRONT) for y in (-HALF_W, 0.0, HALF_W)]
MARGIN = 0.03
obs = gap_scenario()
pos = {o.name: np.array(o.pos, float) for o in obs}
# dense outline of the real (rectangular) body, used only to judge collisions
OUTLINE = [(x, y) for x in np.linspace(X_BACK, X_FRONT, 7) for y in np.linspace(-HALF_W, HALF_W, 9)]


def body_clearance(pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    pts = np.array([[pose[0] + c * x - s * y, pose[1] + s * x + c * y, z] for x, y in OUTLINE for z in BODY_Z])
    return min(float(signed_distance(o, pos[o.name], pts).min()) for o in obs)


def run(footprint, lethal):
    ctrl = MPPI(seed=0, footprint=footprint)
    pose, goal, yaw_at_gap, clear = np.zeros(3), np.array(GOAL), None, np.inf
    for _ in range(400):
        grid = RiskGrid.build(obs, pos, center_xy=pose[:2], lethal=lethal)
        u = ctrl.plan(pose, goal, grid.query)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        pose = pose + 0.1 * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c, u[2]])
        clear = min(clear, body_clearance(pose))
        if abs(pose[0] - 4.0) < 0.1:
            yaw_at_gap = pose[2]
        if np.hypot(*(pose[:2] - goal)) < 0.3:
            return True, clear, yaw_at_gap
    return False, clear, yaw_at_gap


ok_o, clear_o, yaw_o = run(ORIENTED, MARGIN)
assert ok_o, "oriented footprint did not reach the goal"
assert clear_o > 0, f"oriented footprint collided (clearance {clear_o:.3f})"
assert yaw_o is not None and abs(abs(np.sin(yaw_o)) - 1) < 1 - np.cos(np.radians(30)), f"not sideways at gap: {yaw_o}"
ok_c, clear_c, _ = run([(0.0, 0.0)], HALF_W + MARGIN)
assert not (ok_c and clear_c > 0), "circular footprint should not pass the gap without collision"
print(f"test_footprint OK  oriented clear {clear_o:.3f} m yaw@gap {np.degrees(yaw_o):.0f} deg | circular passed={ok_c}")
