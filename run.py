"""One closed-loop episode: risk grid -> MPPI -> pretrained G1 policy in MuJoCo.

PY run.py --scenario corridor --seed 0 --method ours3d
Prints one JSON line; exit 0 iff the robot reached the goal without falling or touching anything.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gap import HALF_W, X_BACK, X_FRONT, GapPasser, find_narrow_gap
from mppi import BODY_Z, MPPI
from risk import RiskGrid, signed_distance, slice_2d
from sim import GOAL, SCENARIOS, G1Walker

HERE = Path(__file__).resolve().parent
METHODS = ("ours3d", "ours2d", "binary2d")
FOOTPRINTS = ("point", "circular", "oriented")
ORIENTED = [(x, y) for x in (X_BACK, (X_BACK + X_FRONT) / 2, X_FRONT) for y in (-HALF_W, 0.0, HALF_W)]


def load_params(path):
    return json.loads(Path(path).read_text())


def build_grid(method, obstacles, positions, center, p, lethal=None):
    kw = dict(center_xy=center, size=tuple(p["grid_size"]), res=p["res"], sigma=p["sigma"],
              horizon=p["pred_horizon"], n_pred=p["n_pred"])
    lethal = p["lethal"] if lethal is None else lethal
    if method == "ours3d":
        return RiskGrid.build(obstacles, positions, mode="risk", lethal=lethal, **kw)
    if method == "ours2d":
        return RiskGrid.build(slice_2d(obstacles, z=p["lidar_z"]), positions, mode="risk", lethal=lethal, **kw)
    return RiskGrid.build(slice_2d(obstacles, z=p["lidar_z"]), positions, mode="binary", inflate=p["inflate"], **kw)


def episode(scenario, seed, method, p, footprint="point", on_step=None):
    """footprint: "point" (US-004: pelvis column + lethal radius p["lethal"]), "circular" (column, lethal =
    half width + margin), "oriented" (measured body rectangle + margin, with narrow-gap passing mode)."""
    obstacles = SCENARIOS[scenario](seed)
    w = G1Walker(obstacles, model=p.get("model", "12dof"))
    m = dict(p["mppi"])
    margin = p.get("margin", 0.03)
    if footprint == "oriented":
        m.update(footprint=ORIENTED, gains=p.get("gains", (1, 1, 1)), c_vy_drift=p.get("c_vy_drift", 0.0))
        lethal = margin
    else:
        lethal = HALF_W + margin if footprint == "circular" else p["lethal"]
    ctrl = MPPI(seed=seed, **m)
    passer, yaw_in_gap = None, []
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
        grid = build_grid(method, obstacles, pos, pose[:2], p, lethal)
        u = None
        if footprint == "oriented" and passer is None:
            g = find_narrow_gap(grid.query, pose, goal)
            if g is not None and g["s0"] < p.get("gap_trigger", 1.2):
                passer = GapPasser(g, gains=p.get("gains", (1, 1, 1)), v_max=m["v_max"], **p.get("gap_ctrl", {}))
        if passer:
            u = passer.step(pose)
            if passer.mode == "slide" and abs((pose[:2] - passer.c) @ passer.n) < 0.1:
                yaw_in_gap.append(float(np.degrees(pose[2])))
            if u is None:  # through: back to MPPI with a fresh warm start; a gap is passed only once
                passer, ctrl = False, MPPI(seed=seed, **m)
        if u is None:
            u = ctrl.plan(pose, goal, grid.query)
        cmd = p["lowpass_alpha"] * u + (1 - p["lowpass_alpha"]) * cmd
        cmd = np.clip(cmd, -v_max, v_max)
        w.step(cmd, dt)

        # evaluation, identical for all methods: ours3d grid at the robot body column
        pose = w.pose()
        pos = w.obstacle_positions()
        body = np.array([[pose[0], pose[1], z] for z in BODY_Z])
        ref = build_grid("ours3d", obstacles, pos, pose[:2], {**p, "lethal": 0.0})  # pure risk, no collision core
        exposure += float(ref.query(body).max()) * dt
        for o in obstacles:
            min_clear[o.name] = min(min_clear[o.name], float(signed_distance(o, pos[o.name], body).min()))
        contacts |= w.contacts()
        if on_step:
            on_step(w, passer.mode if passer else "mppi")
        if w.fallen():
            break
        if np.hypot(*(pose[:2] - goal)) < p["goal_tol"]:
            success = True
            break
    top = max(obstacles, key=lambda o: o.severity).name
    return dict(scenario=scenario, seed=seed, method=method, footprint=footprint, success=success, fell=bool(w.fallen()),
                yaw_in_gap=round(float(np.mean(yaw_in_gap)), 1) if yaw_in_gap else None,
                time=round(w.t, 2), contacts=sorted(contacts), risk_exposure=round(exposure, 3),
                min_clear={k: round(v, 3) for k, v in min_clear.items()}, top=top,
                min_clear_top=round(min_clear[top], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="corridor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=METHODS, default="ours3d")
    ap.add_argument("--footprint", choices=FOOTPRINTS, default="point")
    ap.add_argument("--params", default=str(HERE / "params.json"))
    a = ap.parse_args()
    r = episode(a.scenario, a.seed, a.method, load_params(a.params), a.footprint)
    print(json.dumps(r))
    sys.exit(0 if r["success"] and not r["fell"] and not r["contacts"] else 1)
