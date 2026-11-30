"""One closed-loop episode: risk grid -> MPPI -> pretrained G1 policy in MuJoCo.

PY run.py --scenario corridor --seed 0 --method ours3d
Prints one JSON line; exit 0 iff the robot reached the goal without falling or touching anything.
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # one GL backend: depth renders differ slightly between backends
import json
import sys
from pathlib import Path

import numpy as np

from gap import HALF_W, X_BACK, X_FRONT, GapPasser, find_narrow_gap
from mppi import BODY_Z, MPPI
from risk import RiskGrid, signed_distance, slice_2d
from sim import GOAL, SCENARIOS, G1Walker

HERE = Path(__file__).resolve().parent
METHODS = ("ours3d", "ours2d", "binary2d", "ours3d_nopred", "ours4d")
# nopred: people at their current position only; 4d: people out of the grid, evaluated per rollout time in MPPI
PERC_METHODS = ("perc3d", "perc2d", "perc3d_drift", "perc4d")  # risk from the head depth camera map (perception.py)
FOOTPRINTS = ("point", "circular", "oriented", "body12")
# body12: measured g1_12dof outline incl. the forward-fixed forearms (x -0.07..+0.38, y +-0.18; progress.txt),
# one conservative rectangle at every body height. The pelvis column + 0.25 m ('point') missed the 0.37 m forearms.
BODY12 = [(x, y) for x in (-0.07, 0.155, 0.38) for y in (-0.18, 0.0, 0.18)]
ORIENTED = [(x, y) for x in (X_BACK, (X_BACK + X_FRONT) / 2, X_FRONT) for y in (-HALF_W, 0.0, HALF_W)]


def load_params(path):
    return json.loads(Path(path).read_text())


def build_grid(method, obstacles, positions, center, p, lethal=None):
    kw = dict(center_xy=center, size=tuple(p["grid_size"]), res=p["res"], sigma=p["sigma"],
              horizon=p["pred_horizon"], n_pred=p["n_pred"])
    lethal = p["lethal"] if lethal is None else lethal
    if method == "ours4d":  # static obstacles only; people go to MPPI as time-indexed agents
        static = [o for o in obstacles if o.kind != "person"]
        return RiskGrid.build(static, positions, mode="risk", lethal=lethal, **kw)
    if method == "ours3d_nopred":
        return RiskGrid.build(obstacles, positions, mode="risk", lethal=lethal, **{**kw, "n_pred": 0})
    if method == "ours3d":
        return RiskGrid.build(obstacles, positions, mode="risk", lethal=lethal, **kw)
    if method == "ours2d":
        return RiskGrid.build(slice_2d(obstacles, z=p["lidar_z"]), positions, mode="risk", lethal=lethal, **kw)
    return RiskGrid.build(slice_2d(obstacles, z=p["lidar_z"]), positions, mode="binary", inflate=p["inflate"], **kw)


class Perceiver:
    """Head camera -> voxel map in the estimated (drifting) frame -> risk grid; also returns the estimated pose."""

    def __init__(self, w, method, p):
        from perception import HeadSensor, Localizer, PeopleTracker, VoxelMap
        from sim import Obstacle
        q = p["perception"]
        drift = method.endswith("_drift")
        self.loc = Localizer(q["drift_scale"] if drift else 0.0, q["drift_yaw_deg_per_m"] if drift else 0.0)
        self.sens, self.map = HeadSensor(w), VoxelMap(res=q["map_res"])
        self.people = PeopleTracker()
        self.tmpl = Obstacle("person", "person", (0.0, 0.0), (0.25, 0.85), 10.0)
        self.slice_z = p["lidar_z"] if method == "perc2d" else None
        self.four_d = method == "perc4d"
        self.agents = np.zeros((0, 6))
        self.q, self.p = q, p

    def __call__(self, w, lethal):
        from perception import risk_from_map, transform_points
        est = self.loc.update(w.pose())
        R, t = self.loc.to_est()
        pts, cls, gid, cam = self.sens.capture(w)
        pts = transform_points(pts, R, t)
        cam = transform_points(cam[None], R, t)[0]
        self.map.update(pts, cls, cam)
        self.map.clear_footprint(est[:2])
        people = self.people.update(pts, gid, self.sens.geom_name, cls, w.t)
        self.agents = np.array([[*v["pos"], *v["vel"], self.tmpl.severity, self.tmpl.size[0]]
                                for v in people.values()]).reshape(-1, 6)
        grid = risk_from_map(self.map, est[:2], {} if self.four_d else people, self.tmpl, size=tuple(self.p["grid_size"]),
                             sigma=self.p["sigma"], lethal=lethal, s_unknown=self.q["s_unknown"],
                             horizon=self.p["pred_horizon"], n_pred=self.p["n_pred"], slice_z=self.slice_z)
        self.last = dict(grid=grid, est=est, depth=self.sens.last_depth)  # for visualisation
        return grid, est

    def close(self):
        self.sens.close()


def episode(scenario, seed, method, p, footprint="point", on_step=None):
    """footprint: "point" (US-004: pelvis column + lethal radius p["lethal"]), "circular" (column, lethal =
    half width + margin), "oriented" (measured body rectangle + margin, with narrow-gap passing mode)."""
    obstacles = SCENARIOS[scenario](seed)
    perc_method = method in PERC_METHODS
    w = G1Walker(obstacles, model=p.get("model", "12dof"), camera=perc_method)
    m = dict(p["mppi"])
    margin = p.get("margin", 0.03)
    if footprint == "oriented":
        m.update(footprint=ORIENTED, gains=p.get("gains", (1, 1, 1)), c_vy_drift=p.get("c_vy_drift", 0.0))
        lethal = margin
    elif footprint == "body12":
        m.update(footprint=BODY12)
        lethal = p["body12_margin"]
    else:
        lethal = HALF_W + margin if footprint == "circular" else p["lethal"]
    if method.endswith("4d"):
        m.update(dyn_sigma=p["sigma"], dyn_lethal=lethal, dyn_sigma_v=p.get("dyn_sigma_v", 0.15))
    ctrl = MPPI(seed=seed, **m)
    passer, yaw_in_gap = None, []
    perceiver = Perceiver(w, method, p) if perc_method else None
    est_err = 0.0
    goal = np.array(GOAL)
    cmd = np.zeros(3)
    v_max = np.array(m["v_max"])
    contacts, exposure = set(), 0.0
    min_clear = {o.name: np.inf for o in obstacles}
    dt = p["control_dt"]
    success = False
    while w.t < p["timeout"]:
        pose = w.pose()
        pos = w.obstacle_positions()
        if perceiver:  # plan in the estimated frame on the perceived map
            grid, pose_plan = perceiver(w, lethal)
            est_err = max(est_err, float(np.hypot(*(pose_plan[:2] - pose[:2]))))
            goal_plan = goal  # fixed in the map frame (= world at start); drift makes the robot aim off it
        else:
            grid, pose_plan, goal_plan = build_grid(method, w.current_obstacles(), pos, pose[:2], p, lethal), pose, goal
        agents = None
        if method == "ours4d":
            agents = np.array([[*pos[o.name], *o.vel, o.severity, o.size[0]]
                               for o in w.current_obstacles() if o.kind == "person"]).reshape(-1, 6)
        elif method == "perc4d":
            agents = perceiver.agents
        pose = pose_plan
        u = None
        if footprint == "oriented" and passer is None:
            g = find_narrow_gap(grid.query, pose, goal_plan)
            if g is not None and g["s0"] < p.get("gap_trigger", 1.2):
                passer = GapPasser(g, gains=p.get("gains", (1, 1, 1)), v_max=m["v_max"], **p.get("gap_ctrl", {}))
        if passer:
            u = passer.step(pose)
            if passer.mode == "slide" and abs((pose[:2] - passer.c) @ passer.n) < 0.1:
                yaw_in_gap.append(float(np.degrees(pose[2])))
            if u is None:  # through: back to MPPI with a fresh warm start; a gap is passed only once
                passer, ctrl = False, MPPI(seed=seed, **m)
        if u is None:
            u = ctrl.plan(pose, goal_plan, grid.query, agents=agents)
        cmd = p["lowpass_alpha"] * u + (1 - p["lowpass_alpha"]) * cmd
        cmd = np.clip(cmd, -v_max, v_max)
        w.step(cmd, dt)

        # evaluation, identical for all methods: ours3d grid at the robot body column
        pose = w.pose()
        pos = w.obstacle_positions()
        body = np.array([[pose[0], pose[1], z] for z in BODY_Z])
        ref = build_grid("ours3d", w.current_obstacles(), pos, pose[:2], {**p, "lethal": 0.0})  # pure risk, no core
        exposure += float(ref.query(body).max()) * dt
        for o in obstacles:
            min_clear[o.name] = min(min_clear[o.name], float(signed_distance(o, pos[o.name], body).min()))
        contacts |= w.contacts()
        if on_step:
            on_step(w, passer.mode if passer else "mppi", perceiver)
        if w.fallen():
            break
        believed = perceiver.loc.update(pose) if perceiver else pose  # the robot stops where it thinks the goal is
        if np.hypot(*(believed[:2] - goal)) < p["goal_tol"]:
            success = bool(np.hypot(*(pose[:2] - goal)) < p.get("goal_tol_eval", p["goal_tol"]))
            break
    if perceiver:
        perceiver.close()
    top = max(obstacles, key=lambda o: o.severity).name
    return dict(scenario=scenario, seed=seed, method=method, footprint=footprint, success=success, fell=bool(w.fallen()),
                yaw_in_gap=round(float(np.mean(yaw_in_gap)), 1) if yaw_in_gap else None,
                time=round(w.t, 2), contacts=sorted(contacts), risk_exposure=round(exposure, 3),
                min_clear={k: round(v, 3) for k, v in min_clear.items()}, top=top,
                min_clear_top=round(min_clear[top], 3), est_err=round(est_err, 3),
                goal_err=round(float(np.hypot(*(w.pose()[:2] - goal))), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="corridor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=METHODS + PERC_METHODS, default="ours3d")
    ap.add_argument("--footprint", choices=FOOTPRINTS, default="point")
    ap.add_argument("--params", default=str(HERE / "params.json"))
    a = ap.parse_args()
    r = episode(a.scenario, a.seed, a.method, load_params(a.params), a.footprint)
    print(json.dumps(r))
    sys.exit(0 if r["success"] and not r["fell"] and not r["contacts"] else 1)
