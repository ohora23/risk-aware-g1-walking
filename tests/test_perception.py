"""Acceptance check for the perceived risk map (written by the planner)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception import HeadSensor, Localizer, VoxelMap, edt3, risk_from_map  # noqa: E402
from risk import RiskGrid, signed_distance  # noqa: E402
from sim import G1Walker, Obstacle, shelf_scenario  # noqa: E402

# 1) exact EDT against brute force
rng = np.random.default_rng(0)
mask = rng.random((9, 7, 5)) < 0.05
mask[4, 3, 2] = True
pts = np.argwhere(mask)
grid = np.stack(np.meshgrid(*[np.arange(s) for s in mask.shape], indexing="ij"), -1)
brute = np.min(np.linalg.norm(grid[..., None, :] - pts[None, None, None], axis=-1), axis=-1) * 0.1
assert np.allclose(edt3(mask, 0.1), brute, atol=1e-4), "edt3 not exact"

# 2) points: a cabinet 2 m ahead of a standing G1
cab = Obstacle("cabinet_t", "box", (2.0, 0.0), (0.2, 0.5, 0.4), 3.0)
w = G1Walker([cab], model="29dof", camera=True)
w.step([0, 0, 0], 1.0)
sens = HeadSensor(w)
p, cls, gid, cam_pos = sens.capture(w)
assert len(p) > 200, len(p)
assert set(cls) <= {"cabinet"}, set(cls)  # floor and robot dropped, only the cabinet is labelled
err = signed_distance(cab, np.array(cab.pos), p)
assert np.quantile(np.abs(err), 0.95) < 0.05, f"surface error p95 {np.quantile(np.abs(err), 0.95):.3f}"
assert np.linalg.norm(p[:, :2] - w.pose()[:2], axis=1).min() > 1.5  # nothing on the robot itself

# 3) map: front face occupied, behind it unseen, in front seen-free
vm = VoxelMap()
for _ in range(5):
    w.step([0, 0, 0], 0.1)
    p, cls, gid, cam_pos = sens.capture(w)
    vm.update(p, cls, cam_pos)
idx = lambda q: tuple(np.floor((np.array(q) - vm.origin) / vm.res).astype(int))  # noqa: E731
assert vm.occupied()[idx((1.82, 0.0, 0.35))], "cabinet front face not occupied"
assert not vm.seen[idx((2.55, 0.0, 0.35))], "voxel behind the cabinet should be unseen"
assert vm.seen[idx((1.2, 0.0, 0.35))] and not vm.occupied()[idx((1.2, 0.0, 0.35))], "free space in front"

# 4) perceived risk in front of the cabinet matches the ground-truth risk grid (same sigma, no lethal)
pr = risk_from_map(vm, (1.5, 0.0), {}, None, s_unknown=0.0)
gt = RiskGrid.build([cab], {cab.name: np.array(cab.pos)}, center_xy=(1.5, 0.0))
q = np.array([[x, y, 0.35] for x in np.arange(1.3, 1.76, 0.05) for y in np.arange(-0.3, 0.31, 0.1)])
diff = np.abs(pr.query(q) - gt.query(q))
assert diff.max() < 0.25 * 3.0, f"perceived vs GT risk max diff {diff.max():.2f}"
sens.close()

# 5) shelf seen at chest height from 1.5 m away; floor below it is not risky
sc = shelf_scenario()
sh = {o.name: o for o in sc}["shelf"]
w = G1Walker(sc, model="29dof", camera=True)
w.d.qpos[0] = sh.pos[0] - 1.6
w.step([0, 0, 0], 1.0)
sens, vm = HeadSensor(w), VoxelMap()
for _ in range(5):
    w.step([0, 0, 0], 0.1)
    p, cls, gid, cam_pos = sens.capture(w)
    vm.update(p, cls, cam_pos)
assert "shelf" in set(cls), set(cls)
pr = risk_from_map(vm, w.pose()[:2], {}, None, s_unknown=0.0)
x, y = sh.pos
chest, floor = pr.query(np.array([[x - 0.35, y, 1.0], [x - 0.35, y, 0.15]]))
assert chest > 4.0 and floor < 0.5 * chest, (chest, floor)
sl = risk_from_map(vm, w.pose()[:2], {}, None, s_unknown=0.0, slice_z=0.3)
assert sl.query(np.array([[x - 0.35, y, 1.0]]))[0] < 0.25 * chest, "2D slice should not see the shelf"
sens.close()

# 6) drift: 5 m straight with 1 % scale error and 0.5 deg/m yaw drift
loc = Localizer(scale_err=0.01, yaw_drift_deg_per_m=0.5)
for x in np.linspace(0, 5, 51):
    est = loc.update([x, 0.0, 0.0])
assert abs(np.hypot(*est[:2]) - 5.05) < 0.01 and abs(np.degrees(est[2]) - 2.5) < 0.05, est
print(f"test_perception OK  points {len(p)}  surface p95 {np.quantile(np.abs(err), 0.95)*100:.1f} cm  "
      f"risk diff {diff.max():.2f}  shelf chest {chest:.1f} floor {floor:.1f}")
