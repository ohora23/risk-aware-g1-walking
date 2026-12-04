"""Perceived risk map: G1 head depth camera (physicalai-sim2real-camera) -> world points -> voxel map -> risk grid.

Geometry comes from a noisy virtual D435i depth image; class labels come from MuJoCo segmentation as a stand-in
for a perfect detector. The map lives in the *estimated* odometry frame (Localizer adds drift), so a drifting
pose distorts the map exactly like it would on a robot. People are not mapped: they are tracked from their
points and fed to the risk grid as moving cylinders with a velocity estimate.
# ponytail: dense world-fixed voxel grid (fine for an 11 x 5 m scene); swap for an octree when maps grow.
"""
import os
import sys
from dataclasses import replace

import cv2
import mujoco
import numpy as np

from risk import RiskGrid, signed_distance

# physicalai-sim2real-camera (github.com/ohora23/physicalai-sim2real-camera) checkout; override with REALSENSOR_ROOT
sys.path.insert(0, os.environ.get("REALSENSOR_ROOT", os.path.expanduser("~/0_AI/mujoco_sensor_plugin")))
from physicalai_sim2real_camera import CameraConfig, SimCamera  # noqa: E402

# D435i depth: 87 x 58 deg FOV, decimated to 212 x 120; z^2 noise, edge holes, 0.2-10 m (physicalai-sim2real-camera's
# TYPICAL_UNCALIBRATED depth fields; placeholders, not a calibrated unit)
DEPTH_CFG = dict(width=212, height=120, depth_sigma_a=0.001, depth_sigma_b=0.0036, depth_min_m=0.2,
                 depth_max_m=10.0, depth_edge_hole_px=2)
CAM_FOVY, CAM_PITCH_DEG = 58.0, 25.0
SEVERITY = {"wall": 1.0, "part": 1.0, "cabinet": 3.0, "vase": 5.0, "shelf": 8.0, "person": 10.0}
UNKNOWN_CLASS = "static"


def class_of(name):
    """Obstacle name -> class ('wall_l' -> 'wall', 'part_r' -> 'part')."""
    return name.split("_")[0]


def add_head_camera(spec):
    """Head camera on torso_link (29dof) or pelvis (12dof: torso merged into it), pitched down."""
    try:
        body, pos = spec.body("torso_link"), [0.09, 0.0, 0.43]
    except Exception:
        body = None
    if body is None:
        body, pos = spec.body("pelvis"), [0.086, 0.0, 0.474]
    p = np.radians(CAM_PITCH_DEG)
    fwd, up = np.array([np.cos(p), 0, -np.sin(p)]), np.array([np.sin(p), 0, np.cos(p)])
    xaxis = np.cross(fwd, up)  # camera x (image right) = forward x up
    body.add_camera(name="head_cam", pos=pos, xyaxes=[*xaxis, *up], fovy=CAM_FOVY)


class Localizer:
    """Estimated planar pose = GT odometry increments with scale error and yaw drift per metre travelled."""

    def __init__(self, scale_err=0.0, yaw_drift_deg_per_m=0.0):
        self.s, self.k = scale_err, np.radians(yaw_drift_deg_per_m)
        self.prev, self.est = None, None

    def update(self, gt):
        gt = np.asarray(gt, float)
        if self.prev is None:
            self.prev, self.est = gt.copy(), gt.copy()
            return self.est.copy()
        c, s = np.cos(self.prev[2]), np.sin(self.prev[2])
        d = gt[:2] - self.prev[:2]
        fwd, lat = c * d[0] + s * d[1], -s * d[0] + c * d[1]  # increment in the previous body frame
        dyaw = np.arctan2(np.sin(gt[2] - self.prev[2]), np.cos(gt[2] - self.prev[2]))
        dist = np.hypot(fwd, lat)
        fwd, lat, dyaw = fwd * (1 + self.s), lat * (1 + self.s), dyaw + self.k * dist
        ce, se = np.cos(self.est[2]), np.sin(self.est[2])
        self.est += [ce * fwd - se * lat, se * fwd + ce * lat, dyaw]
        self.prev = gt.copy()
        return self.est.copy()

    def to_est(self):
        """2D rigid transform (R, t) mapping GT world -> estimated frame, from the current GT/est pair."""
        a = self.est[2] - self.prev[2]
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return R, self.est[:2] - R @ self.prev[:2]


class HeadSensor:
    """Depth (physicalai-sim2real-camera) + segmentation from the same pinhole head camera -> labelled world points."""

    def __init__(self, walker, stride=2):
        m = walker.m
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, 640)
        m.vis.global_.offheight = max(m.vis.global_.offheight, 480)
        self.cam = SimCamera(m, "head_cam", CameraConfig(**DEPTH_CFG))
        W, H = DEPTH_CFG["width"], DEPTH_CFG["height"]
        self.seg_r = mujoco.Renderer(m, H, W)
        self.seg_r.enable_segmentation_rendering()
        self.cam_id = m.camera("head_cam").id
        K = self.cam.K_out
        v, u = np.mgrid[0:H:stride, 0:W:stride]
        self.u, self.v = u.ravel(), v.ravel()
        self.rx, self.ry = (self.u - K[0, 2]) / K[0, 0], -(self.v - K[1, 2]) / K[1, 1]
        # geom id -> class name ('' = drop: robot or floor)
        self.geom_cls = np.full(m.ngeom, UNKNOWN_CLASS, object)
        for g in walker.robot_geoms:
            self.geom_cls[g] = ""
        self.geom_cls[m.geom("floor").id] = ""
        for g, o in walker.obstacle_geoms.items():
            self.geom_cls[g] = class_of(o.name)
        self.geom_name = {g: o.name for g, o in walker.obstacle_geoms.items()}

    def close(self):
        self.seg_r.close()
        self.cam.close()

    def capture(self, walker):
        """(points (N,3) in GT world, class names (N,), source geom ids (N,), camera position (3,))."""
        d = walker.d
        _, depth = self.cam.render(d, depth=True)
        self.last_depth = depth  # kept for visualisation
        self.seg_r.update_scene(d, self.cam_id)
        seg = self.seg_r.render()
        z = depth[self.v, self.u]
        gid = seg[self.v, self.u, 0]
        ok = (z > 0) & (gid >= 0) & (seg[self.v, self.u, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        cls = np.where(ok, self.geom_cls[np.maximum(gid, 0)], "")
        ok &= cls != ""
        z, gid, cls = z[ok], gid[ok], cls[ok]
        pc = np.stack([self.rx[ok] * z, self.ry[ok] * z, -z], 1)  # MuJoCo camera looks down -z, y up
        R, t = d.cam_xmat[self.cam_id].reshape(3, 3), d.cam_xpos[self.cam_id]
        return pc @ R.T + t, cls, gid, t.copy()


class VoxelMap:
    """World-fixed occupancy (log-odds), class votes and observed flags; free space by sampling camera rays."""

    def __init__(self, origin=(-1.0, -2.5, 0.0), size=(11.0, 5.0, 2.0), res=0.1, l_hit=0.85, l_free=0.4,
                 l_occ=1.0, l_min=-2.0, l_max=3.5):
        # l_occ 1.0 = at least two hits: single flying pixels at depth edges (seen behind the gap partition,
        # never re-observed because occluded) otherwise became phantom obstacles
        self.origin, self.res = np.asarray(origin, float), res
        self.n = np.round(np.asarray(size) / res).astype(int)
        self.L = np.zeros(self.n, np.float32)
        self.seen = np.zeros(self.n, bool)
        self.classes = sorted(set(SEVERITY) - {"person"}) + [UNKNOWN_CLASS]
        self.votes = np.zeros((*self.n, len(self.classes)), np.uint16)
        self.l_hit, self.l_free, self.l_occ, self.l_min, self.l_max = l_hit, l_free, l_occ, l_min, l_max

    def _idx(self, pts):
        i = np.floor((pts - self.origin) / self.res).astype(int)
        ok = np.all((i >= 0) & (i < self.n), axis=1)
        return i[ok], ok

    def update(self, pts, cls, cam_pos, ray_stride=3):
        """Integrate one frame of labelled points (in the map frame) seen from cam_pos."""
        stat = cls != "person"
        p, c = pts[stat], cls[stat]
        # free space: samples along every ray_stride-th ray, stopping one voxel short of the hit
        rays = p[::ray_stride] - cam_pos
        dist = np.linalg.norm(rays, axis=1)
        steps = np.arange(self.res / 2, dist.max() if len(dist) else 0, self.res / 2)
        if len(steps):
            frac = steps[None, :] / np.maximum(dist[:, None], 1e-6)
            keep = steps[None, :] < dist[:, None] - self.res
            fp = (cam_pos + rays[:, None, :] * frac[..., None])[keep]
            fi, _ = self._idx(fp)
            fi = np.unique(fi, axis=0)
            self.L[fi[:, 0], fi[:, 1], fi[:, 2]] -= self.l_free
            self.seen[fi[:, 0], fi[:, 1], fi[:, 2]] = True
        hi, ok = self._idx(p)
        if len(hi):
            uniq, inv = np.unique(hi, axis=0, return_inverse=True)
            self.L[uniq[:, 0], uniq[:, 1], uniq[:, 2]] += self.l_hit
            self.seen[uniq[:, 0], uniq[:, 1], uniq[:, 2]] = True
            ci = np.array([self.classes.index(x) for x in c[ok]])
            np.add.at(self.votes, (hi[:, 0], hi[:, 1], hi[:, 2], ci), 1)
        np.clip(self.L, self.l_min, self.l_max, out=self.L)

    def clear_footprint(self, xy, radius=0.3, z_max=1.4):
        """The robot stands here, so this column is free: clears phantoms the camera can no longer see."""
        lo, _ = self._idx(np.array([[xy[0] - radius, xy[1] - radius, 0.0]]))
        hi, _ = self._idx(np.array([[xy[0] + radius, xy[1] + radius, min(z_max, self.origin[2] + self.n[2] * self.res - 1e-6)]]))
        if len(lo) and len(hi):
            (a, b, _), (c, d, e) = lo[0], hi[0]
            self.L[a:c + 1, b:d + 1, :e + 1] = self.l_min
            self.seen[a:c + 1, b:d + 1, :e + 1] = True

    def occupied(self):
        return self.L > self.l_occ

    def label(self):
        return np.argmax(self.votes, axis=-1)


def edt3(mask, res):
    """Exact Euclidean distance (m) from every voxel to the nearest True voxel; inf if none.

    2D exact EDT per z layer (cv2 DIST_MASK_PRECISE) then the exact 1D lower envelope along z by brute force
    over the (small) number of layers.
    """
    nx, ny, nz = mask.shape
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    big = np.float32(1e4)
    d2 = np.empty(mask.shape, np.float32)
    for k in range(nz):
        layer = mask[:, :, k]
        if layer.any():
            d2[:, :, k] = cv2.distanceTransform((~layer).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) ** 2
        else:
            d2[:, :, k] = big
    z = np.arange(nz, dtype=np.float32)
    dz2 = (z[:, None] - z[None, :]) ** 2  # (target z, source z')
    out = np.min(d2[:, :, None, :] + dz2[None, None, :, :], axis=-1)
    return np.sqrt(out) * res


class PeopleTracker:
    """Per-person centroid of labelled points with an EMA velocity (positions in the map frame)."""

    def __init__(self, alpha=0.3, size=(0.25, 0.85)):
        self.alpha, self.size, self.state = alpha, size, {}

    def update(self, pts, gid, geom_name, cls, t):
        seen = set()
        for g in np.unique(gid[cls == "person"]):
            name = geom_name.get(int(g), f"person{g}")
            xy = pts[gid == g, :2]
            # the visible surface is the near side of the body: push the centroid back by the radius
            c = xy.mean(0)
            st = self.state.get(name)
            if st is None:
                self.state[name] = dict(pos=c, vel=np.zeros(2), t=t)
            else:
                dt = max(t - st["t"], 1e-3)
                v = (c - st["pos"]) / dt
                st["vel"] = (1 - self.alpha) * st["vel"] + self.alpha * v
                st["pos"], st["t"] = c, t
            seen.add(name)
        for name in list(self.state):  # keep a lost track for 1 s, coasting at its velocity
            st = self.state[name]
            if name not in seen:
                if t - st["t"] > 1.0:
                    del self.state[name]
                else:
                    st["pos"] = st["pos"] + st["vel"] * 0.1
        return self.state


def risk_from_map(vmap, center_xy, people, person_template, size=(8.0, 6.0, 2.0), sigma=0.25, lethal=0.0,
                  lethal_cost=100.0, s_unknown=1.0, unknown_z=(0.05, 1.4), horizon=1.5, n_pred=4, slice_z=None):
    """Risk grid over a window of the map: per-class EDT -> severity gaussian, lethal core, unknown term, people.

    slice_z: if set, keep only voxels occupied at that height and extrude them floor-to-ceiling (2D LiDAR view).
    """
    res = vmap.res
    n = np.round(np.asarray(size) / res).astype(int)
    lo = np.floor((np.array([center_xy[0] - size[0] / 2, center_xy[1] - size[1] / 2, 0.0]) - vmap.origin) / res).astype(int)
    lo[2] = 0
    sl = tuple(slice(max(lo[i], 0), max(min(lo[i] + n[i], vmap.n[i]), 0)) for i in range(3))
    occ = np.zeros(n, bool)
    lab = np.zeros(n, int)
    seen = np.zeros(n, bool)
    dst = tuple(slice(s.start - lo[i], s.stop - lo[i]) for i, s in enumerate(sl))
    occ[dst], lab[dst], seen[dst] = vmap.occupied()[sl], vmap.label()[sl], vmap.seen[sl]
    if slice_z is not None:
        k = int(slice_z / res)
        col = occ[:, :, k]
        occ = np.repeat(col[:, :, None], n[2], axis=2)
        lab = np.repeat(lab[:, :, k][:, :, None], n[2], axis=2)
    data = np.zeros(n, np.float32)
    for ci, name in enumerate(vmap.classes):
        m = occ & (lab == ci)
        if m.any():
            d = np.maximum(edt3(m, res) - res / 2, 0)  # voxel centre -> surface
            data += SEVERITY.get(name, 1.0) * np.exp(-d**2 / (2 * sigma**2))
    if s_unknown > 0:
        unk = ~seen
        z0, z1 = int(unknown_z[0] / res), int(unknown_z[1] / res)
        unk[:, :, :z0] = False
        unk[:, :, z1:] = False
        if unk.any():
            data = np.maximum(data, s_unknown * np.exp(-edt3(unk, res) ** 2 / (2 * sigma**2)))
    origin = vmap.origin + (lo + 0.5) * res
    grid = RiskGrid(origin, res, data)
    if people:  # moving cylinders through the analytic path (prediction included)
        pobs = [replace(person_template, name=k, vel=tuple(v["vel"])) for k, v in people.items()]
        ppos = {k: v["pos"] for k, v in people.items()}
        pg = RiskGrid.build(pobs, ppos, center_xy=center_xy, size=tuple(np.asarray(size) + 2 * res), res=res,
                            sigma=sigma, horizon=horizon, n_pred=n_pred, lethal=lethal, lethal_cost=lethal_cost)
        axes = [origin[i] + res * np.arange(n[i]) for i in range(3)]
        centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        grid.data = grid.data + pg.query(centers)  # sampled at this grid's voxel centres (origins differ)
    if lethal > 0 and occ.any():
        d = np.maximum(edt3(occ, res) - res / 2, 0)
        grid.data[d < lethal] = lethal_cost
    return grid


def transform_points(pts, R, t):
    """Apply a planar rigid transform to (N,3) points (z unchanged)."""
    out = pts.copy()
    out[:, :2] = pts[:, :2] @ R.T + t
    return out


__all__ = ["HeadSensor", "VoxelMap", "Localizer", "PeopleTracker", "risk_from_map", "add_head_camera", "edt3",
           "transform_points", "SEVERITY", "signed_distance"]
