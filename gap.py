"""Narrow-gap passing: detect a gap that only fits sideways, then pass it with a feedback controller.

MPPI alone never threaded a gap that needs ~cm alignment (sampled averages drift off the 8-11 cm feasible
window, see progress.txt), so the risk map is used to *detect* the gap and pick the mode; a deterministic
controller does approach -> rotate 90 deg -> align + side-step, then hands back to MPPI.
"""
import numpy as np

from mppi import BODY_Z

# measured 29dof G1, elbows 1 rad (progress.txt): body x in [-0.07, +0.16], y in [-0.185, +0.185]
HALF_W, X_BACK, X_FRONT = 0.185, -0.07, 0.16
X_MID = (X_BACK + X_FRONT) / 2


def find_narrow_gap(query, pose, goal, lethal_cost=100.0, s_max=1.6, half_span=1.3):
    """Scan lines across the robot->goal heading. Returns None, or dict(center, normal, s0, s1, width)
    for the first barrier whose widest free interval fits the body depth but not its width.

    # ponytail: barrier assumed perpendicular to the robot->goal heading; scan a fan of headings if walls are angled.
    """
    p = np.asarray(pose[:2], float)
    n = np.asarray(goal, float) - p
    n /= np.linalg.norm(n)
    t = np.array([-n[1], n[0]])
    offs = np.arange(-half_span, half_span, 0.01)
    found = None
    for s in np.arange(0.3, s_max, 0.05):
        xy = p + s * n + offs[:, None] * t
        pts = np.concatenate([np.c_[xy, np.full(len(xy), z)] for z in BODY_Z])
        blocked = (query(pts).reshape(len(BODY_Z), -1) >= lethal_cost).any(0)
        # widest free interval of point centers (the grid's lethal margin is already included)
        free = ~blocked
        best = (0.0, None)
        i = 0
        while i < len(free):
            if free[i]:
                j = i
                while j + 1 < len(free) and free[j + 1]:
                    j += 1
                w = offs[j] - offs[i]
                if w > best[0]:
                    best = (w, (offs[i] + offs[j]) / 2)
                i = j + 1
            else:
                i += 1
        w, c = best
        if w >= 2 * HALF_W:  # this line fits facing forward (e.g. only the side walls are blocked)
            if found:
                break  # past the barrier
            continue
        if w < X_FRONT - X_BACK:  # nothing fits on this line
            if found:
                break
            continue
        if found is None:
            found = dict(center=p + s * n + c * t, normal=n, s0=s, s1=s, width=w)
        else:
            found["s1"] = s
    return found


class GapPasser:
    """approach -> rotate -> slide -> turn. step(pose) returns a body-frame command, or None when done."""

    def __init__(self, gap, gains=(1.0, 1.0, 1.0), v_max=(0.8, 0.3, 0.8), standoff=0.5, exit_margin=0.4,
                 v_slide=0.12, kp_pos=1.0, kp_lat=3.0, kp_yaw=1.5):
        self.n = np.asarray(gap["normal"], float)
        self.t = np.array([-self.n[1], self.n[0]])
        self.yaw_side = np.arctan2(self.n[1], self.n[0]) + np.pi / 2  # face +t: body x across the gap
        # pelvis centerline: the body's x-midpoint (not the pelvis) must sit on the gap center.
        # gap["center"] is on the first blocked scan line (s0); move it to the middle of the barrier.
        half_thick = (gap["s1"] - gap["s0"]) / 2
        self.c = np.asarray(gap["center"], float) - X_MID * self.t + half_thick * self.n
        self.entry = self.c - self.n * (standoff + half_thick)
        self.exit_s = half_thick + exit_margin
        self.gains, self.v_max = np.asarray(gains, float), np.asarray(v_max, float)
        self.v_slide, self.kp_pos, self.kp_lat, self.kp_yaw = v_slide, kp_pos, kp_lat, kp_yaw
        self.mode = "approach"

    def _cmd(self, v_world, wz, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        body = np.array([c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1], wz])
        return np.clip(body / self.gains, -self.v_max, self.v_max)  # feed-forward the measured tracking gains

    def _yaw_err(self, yaw):
        e = self.yaw_side - yaw
        return np.arctan2(np.sin(e), np.cos(e))

    def step(self, pose):
        p, yaw = np.asarray(pose[:2], float), pose[2]
        ey = self._yaw_err(yaw)
        if self.mode == "approach":
            e = self.entry - p
            if np.linalg.norm(e) < 0.05:
                self.mode = "rotate"
            v = np.clip(self.kp_pos * e, -0.4, 0.4)
            return self._cmd(v, self.kp_yaw * ey if np.linalg.norm(e) < 0.3 else 0.0, yaw)
        if self.mode == "rotate":
            if abs(ey) < np.radians(3):
                self.mode = "slide"
            return self._cmd(np.clip(self.kp_pos * (self.entry - p), -0.2, 0.2), self.kp_yaw * ey, yaw)
        if self.mode == "turn":
            # face the travel direction in place before handing back: a sideways hand-off made MPPI mix
            # backward steps into its turn (gap seed 1: 57 commands with vx < -0.1, down to -0.78 m/s)
            e = np.arctan2(self.n[1], self.n[0]) - yaw
            e = np.arctan2(np.sin(e), np.cos(e))
            if abs(e) < np.radians(10):
                return None
            return self._cmd(np.clip(self.kp_pos * (self.hold - p), -0.2, 0.2), self.kp_yaw * e, yaw)
        # slide: constant speed along the normal, P-control onto the centerline and the sideways heading
        along = (p - self.c) @ self.n
        if along > self.exit_s:
            self.mode, self.hold = "turn", p.copy()
            return self.step(pose)
        lat = (self.c - p) @ self.t
        v = self.v_slide * self.n + self.kp_lat * lat * self.t
        return self._cmd(v, self.kp_yaw * ey, yaw)
