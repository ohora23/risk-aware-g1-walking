"""3D risk grid around the robot: R = sum_k severity_k * exp(-d_k^2 / 2 sigma^2), with motion prediction.

Dense numpy array on purpose: risk is a smooth field (nonzero far from surfaces), so an octree would
barely compress it, and MPPI needs ~30k vectorized lookups per plan.
# ponytail: dense local window; an octree map (OctoMap/nvblox) feeds this window once real depth is used.
"""
from dataclasses import replace

import numpy as np


def signed_distance(o, xy_now, pts):
    """Distance from pts (..., 3) to obstacle solid at xy_now; <= 0 inside."""
    z0, z1 = o.z_range
    p = np.asarray(pts, float)
    dx, dy = p[..., 0] - xy_now[0], p[..., 1] - xy_now[1]
    dz = np.abs(p[..., 2] - (z0 + z1) / 2) - (z1 - z0) / 2
    if o.kind == "box":
        q = np.stack([np.abs(dx) - o.size[0], np.abs(dy) - o.size[1], dz])
    else:  # cylinder / person: vertical cylinder
        q = np.stack([np.hypot(dx, dy) - o.size[0], dz])
    outside = np.sqrt((np.maximum(q, 0) ** 2).sum(0))
    inside = np.minimum(q.max(0), 0)
    return outside + inside


def slice_2d(obstacles, z=0.3):
    """What a 2D LiDAR at height z sees, extruded floor-to-2 m."""
    out = []
    for o in obstacles:
        lo, hi = o.z_range
        if lo <= z <= hi:
            size = (o.size[0], o.size[1], 1.0) if o.kind == "box" else (o.size[0], 1.0)
            out.append(replace(o, z0=0.0, size=size))
    return out


class RiskGrid:
    def __init__(self, origin, res, data):
        self.origin, self.res, self.data = np.asarray(origin, float), res, data

    @classmethod
    def build(cls, obstacles, positions, center_xy, size=(8.0, 6.0, 2.0), res=0.1, sigma=0.25,
              horizon=1.5, n_pred=4, mode="risk", inflate=0.35, lethal=0.0, lethal_cost=100.0):
        n = np.maximum(np.round(np.asarray(size) / res).astype(int), 1)
        origin = np.array([center_xy[0] - size[0] / 2, center_xy[1] - size[1] / 2, 0.0]) + res / 2
        axes = [origin[i] + res * np.arange(n[i]) for i in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        data = np.zeros(tuple(n), np.float32)
        for o in obstacles:
            xy = np.asarray(positions[o.name], float)
            if mode == "binary":
                data[signed_distance(o, xy, pts) < inflate] = lethal_cost  # Nav2-like: inflated = lethal
                continue
            term = o.severity * np.exp(-np.maximum(signed_distance(o, xy, pts), 0) ** 2 / (2 * sigma**2))
            vel = np.asarray(getattr(o, "vel", (0.0, 0.0)), float)
            if np.any(vel):
                for i in range(1, n_pred + 1):
                    d = signed_distance(o, xy + vel * horizon * i / n_pred, pts)
                    w = 1 - 0.5 * i / n_pred
                    term = np.maximum(term, w * o.severity * np.exp(-np.maximum(d, 0) ** 2 / (2 * sigma**2)))
            data += term.astype(np.float32)
            if lethal > 0:  # collision core: severity-independent, so touching a low-severity wall is never cheap
                data[signed_distance(o, xy, pts) < lethal] = lethal_cost
        return cls(origin, res, data)

    def query(self, pts):
        """Nearest-voxel lookup for pts (..., 3); 0 outside the grid."""
        idx = np.rint((np.asarray(pts, float) - self.origin) / self.res).astype(int)
        shape = np.array(self.data.shape)
        ok = np.all((idx >= 0) & (idx < shape), axis=-1)
        out = np.zeros(idx.shape[:-1], np.float32)
        i = idx[ok]
        out[ok] = self.data[i[:, 0], i[:, 1], i[:, 2]]
        return out
