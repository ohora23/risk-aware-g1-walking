"""Acceptance check for mppi.py (written by the planner, not by the implementer).

Uses an analytic cost (no risk.py dependency) and a kinematic robot, so it is independent of story 1.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mppi import BODY_Z, MPPI  # noqa: E402

# corridor |y| < 1.15, two pillars; one chest-height bar that only blocks z in [0.9, 1.1]
pillars = [((3.0, 0.25), 0.15, 5.0), ((5.5, -0.4), 0.25, 10.0)]
bar = ((4.0, 0.6), (0.4, 0.4), (0.9, 1.1))  # center xy, half xy, z range


def clearance(pts):
    """min signed distance to any solid, (...,)"""
    d = [1.15 - np.abs(pts[..., 1])]
    for (cx, cy), rad, _ in pillars:
        d.append(np.hypot(pts[..., 0] - cx, pts[..., 1] - cy) - rad)
    (bx, by), (hx, hy), (z0, z1) = bar
    dxy = np.maximum(np.abs(pts[..., 0] - bx) - hx, 0), np.maximum(np.abs(pts[..., 1] - by) - hy, 0)
    dz = np.maximum(np.maximum(z0 - pts[..., 2], pts[..., 2] - z1), 0)
    d.append(np.sqrt(dxy[0] ** 2 + dxy[1] ** 2 + dz**2))
    return np.min(np.stack(d), axis=0)


def _g(d):
    return np.exp(-np.maximum(d, 0) ** 2 / (2 * 0.25**2))


def cost(pts):
    """severity-weighted gaussian risk: walls 1, pillars 5 / 10, bar 8 (same form as risk.py mode 'risk')."""
    r = 1.0 * _g(1.15 - np.abs(pts[..., 1]))
    for (cx, cy), rad, sev in pillars:
        r = r + sev * _g(np.hypot(pts[..., 0] - cx, pts[..., 1] - cy) - rad)
    (bx, by), (hx, hy), (z0, z1) = bar
    dxy = np.maximum(np.abs(pts[..., 0] - bx) - hx, 0), np.maximum(np.abs(pts[..., 1] - by) - hy, 0)
    dz = np.maximum(np.maximum(z0 - pts[..., 2], pts[..., 2] - z1), 0)
    r = r + 8.0 * _g(np.sqrt(dxy[0] ** 2 + dxy[1] ** 2 + dz**2))
    return np.where(clearance(pts) < 0.1, 100.0, r)  # collision core, as risk.py lethal=0.1


assert len(BODY_Z) == 4 and max(BODY_Z) >= 1.1
ctrl = MPPI(seed=0)
pose, goal = np.array([0.0, 0.0, 0.0]), np.array([8.0, 0.0])
dt, times, min_clear, speeds = 0.1, [], np.inf, []
for step in range(400):  # 40 s
    t0 = time.perf_counter()
    u = ctrl.plan(pose, goal, cost)
    times.append(time.perf_counter() - t0)
    assert u.shape == (3,) and np.all(np.abs(u) <= np.array([0.8, 0.3, 0.8]) + 1e-9), u
    c, s = np.cos(pose[2]), np.sin(pose[2])
    pose = pose + dt * np.array([u[0] * c - u[1] * s, u[0] * s + u[1] * c, u[2]])
    body = np.array([[pose[0], pose[1], z] for z in BODY_Z])
    min_clear = min(min_clear, clearance(body).min())
    speeds.append(np.hypot(u[0], u[1]))
    if np.hypot(*(pose[:2] - goal)) < 0.3:
        break
else:
    raise AssertionError(f"did not reach goal, final pose {pose}")

assert min_clear > 0.05, f"collided: min clearance {min_clear:.3f}"
# speed cap: slower when near obstacles than in the open start segment
assert np.mean(speeds[:5]) > 0.3, speeds[:5]
med = float(np.median(times))
assert med < 0.02, f"plan median {med*1e3:.1f} ms"

# determinism with a seed
a = MPPI(seed=3).plan(np.zeros(3), goal, cost)
b = MPPI(seed=3).plan(np.zeros(3), goal, cost)
assert np.allclose(a, b)
print(f"test_mppi OK  steps {step+1}  min_clear {min_clear:.2f} m  plan {med*1e3:.1f} ms")
