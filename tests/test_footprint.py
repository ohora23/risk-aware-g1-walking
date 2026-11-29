"""Acceptance check for US-005 (written by the planner).

Kinematic robot through the gap scenario (nominal 0.345 m and seeds 0..4):
- hierarchical (MPPI + gap detection + GapPasser, oriented footprint) reaches the goal with true body clearance > 0,
  sideways (within 30 deg of perpendicular) while inside the gap,
  both with perfect tracking and with a perturbed robot built from the measured 29dof G1 behaviour;
- plain MPPI with the circular footprint does not get through without collision.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gap import HALF_W, X_BACK, X_FRONT, GapPasser, find_narrow_gap  # noqa: E402
from mppi import BODY_Z, MPPI  # noqa: E402
from risk import RiskGrid, signed_distance  # noqa: E402
from sim import GOAL, gap_scenario  # noqa: E402

MARGIN = 0.03
ORIENTED = [(x, y) for x in (X_BACK, (X_BACK + X_FRONT) / 2, X_FRONT) for y in (-HALF_W, 0.0, HALF_W)]
OUTLINE = [(x, y) for x in np.linspace(X_BACK, X_FRONT, 7) for y in np.linspace(-HALF_W, HALF_W, 9)]
GRID = dict(size=(5.0, 3.0, 1.6), res=0.05)


def body_clearance(obs, pos, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    pts = np.array([[pose[0] + c * x - s * y, pose[1] + s * x + c * y, z] for x, y in OUTLINE for z in BODY_Z])
    return min(float(signed_distance(o, pos[o.name], pts).min()) for o in obs)


def robot_step(pose, u, rng, perturbed):
    if perturbed:  # measured 29dof G1: vy +0.3 -> +0.21, -0.3 -> -0.32; yaw bias -0.04 rad/s; ~2 cm sway
        vy = u[1] * (0.71 if u[1] > 0 else 1.07)
        u = np.array([u[0] + rng.normal(0, 0.1), vy + rng.normal(0, 0.05), 0.79 * u[2] - 0.04])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pose + 0.1 * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c, u[2]])


def run(obs, hierarchical, perturbed, seed=0):
    pos = {o.name: np.array(o.pos, float) for o in obs}
    fp, lethal = (ORIENTED, MARGIN) if hierarchical else ([(0.0, 0.0)], HALF_W + MARGIN)
    ctrl, passer = MPPI(seed=seed, footprint=fp), None
    rng = np.random.default_rng(seed)
    pose, goal, clear, yaw_in_gap = np.zeros(3), np.array(GOAL), np.inf, []
    for _ in range(500):
        grid = RiskGrid.build(obs, pos, center_xy=pose[:2], lethal=lethal, **GRID)
        u = None
        if hierarchical and passer is None:
            g = find_narrow_gap(grid.query, pose, goal)
            if g is not None and g["s0"] < 1.2:
                passer = GapPasser(g)
        if passer:
            u = passer.step(pose)
            if u is None:
                passer, ctrl = False, MPPI(seed=seed, footprint=fp)  # done: back to MPPI, never re-enter
        if u is None:
            u = ctrl.plan(pose, goal, grid.query)
        pose = robot_step(pose, u, rng, perturbed)
        clear = min(clear, body_clearance(obs, pos, pose))
        if abs(pose[0] - 4.0) < 0.05:
            yaw_in_gap.append(pose[2])
        if np.hypot(*(pose[:2] - goal)) < 0.3:
            return True, clear, yaw_in_gap
    return False, clear, yaw_in_gap


def sideways(yaws):
    return len(yaws) > 0 and all(abs(np.sin(y)) > np.cos(np.radians(30)) for y in yaws)


for perturbed in (False, True):
    for seed in (None, 0, 1, 2, 3, 4):
        ok, clear, yaws = run(gap_scenario(seed), True, perturbed, seed=seed or 0)
        tag = f"perturbed={perturbed} seed={seed}"
        assert ok, f"hierarchical did not reach the goal ({tag})"
        assert clear > 0, f"hierarchical collided, clearance {clear:.3f} ({tag})"
        assert sideways(yaws), f"not sideways in the gap ({tag}): {np.degrees(yaws)}"
        print(f"  hierarchical {tag}: clear {clear:.3f} m, yaw in gap {np.degrees(np.mean(yaws)):.0f} deg")
ok_c, clear_c, _ = run(gap_scenario(), False, False)
assert not (ok_c and clear_c > 0), "circular footprint should not pass the gap without collision"
print(f"test_footprint OK  circular passed={ok_c} clear={clear_c:.3f}")
