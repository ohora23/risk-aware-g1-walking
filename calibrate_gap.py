"""Measure how the 29dof G1 policy tracks body-frame velocity commands (for MPPI's rollout model).

Fits  vx_eff = gx * vx + c * |vy|,  vy_eff = gy * vy,  wz_eff = gw * wz  from steady-state segments.
"""
import json

import numpy as np

from sim import G1Walker


def measure(cmd, settle=2.0, dur=6.0):
    w = G1Walker([], model="29dof")
    w.step([0, 0, 0], 1.0)
    w.step(cmd, settle)
    p0, t0 = w.pose(), w.t
    yaw, path = [p0[2]], []
    prev = p0
    for _ in range(int(dur / 0.1)):
        w.step(cmd, 0.1)
        p = w.pose()
        c, s = np.cos(prev[2]), np.sin(prev[2])
        d = p - prev
        path.append([c * d[0] + s * d[1], -s * d[0] + c * d[1], np.arctan2(np.sin(d[2]), np.cos(d[2]))])
        prev = p
    v = np.sum(path, axis=0) / (w.t - t0)
    return v, w.fallen()


if __name__ == "__main__":
    rows = []
    for cmd in ([0.3, 0, 0], [0.6, 0, 0], [0, 0.2, 0], [0, 0.3, 0], [0, -0.3, 0], [0, 0, 0.4], [0, 0, 0.8]):
        v, fell = measure(cmd)
        rows.append((cmd, v))
        print(f"cmd {cmd} -> body vel {np.round(v, 3)} fell {fell}")
        assert not fell
    gx = np.mean([v[0] / c[0] for c, v in rows if c[0]])
    gy = np.mean([v[1] / c[1] for c, v in rows if c[1]])
    gw = np.mean([v[2] / c[2] for c, v in rows if c[2]])
    cdrift = np.mean([v[0] / abs(c[1]) for c, v in rows if c[1]])
    cal = dict(gx=round(gx, 3), gy=round(gy, 3), gw=round(gw, 3), c_vy_drift=round(cdrift, 3))
    print(json.dumps(cal))
