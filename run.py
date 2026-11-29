"""One closed-loop episode: risk grid -> MPPI -> pretrained G1 policy in MuJoCo.

PY run.py --scenario corridor --seed 0 --method ours3d
Prints one JSON line; exit 0 iff the robot reached the goal without falling or touching anything.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mppi import BODY_Z, MPPI
from risk import RiskGrid, signed_distance, slice_2d
from sim import GOAL, SCENARIOS, G1Walker

HERE = Path(__file__).resolve().parent
METHODS = ("ours3d", "ours2d", "binary2d")


def load_params(path):
    return json.loads(Path(path).read_text())


def build_grid(method, obstacles, positions, center, p):
    kw = dict(center_xy=center, size=tuple(p["grid_size"]), res=p["res"], sigma=p["sigma"],
              horizon=p["pred_horizon"], n_pred=p["n_pred"])
    if method == "ours3d":
        return RiskGrid.build(obstacles, positions, mode="risk", lethal=p["lethal"], **kw)
    if method == "ours2d":
        return RiskGrid.build(slice_2d(obstacles, z=p["lidar_z"]), positions, mode="risk", lethal=p["lethal"], **kw)
    return RiskGrid.build(slice_2d(obstacles, z=p["lidar_z"]), positions, mode="binary", inflate=p["inflate"], **kw)


def episode(scenario, seed, method, p):
    obstacles = SCENARIOS[scenario](seed)
    w = G1Walker(obstacles)
    m = p["mppi"]
    ctrl = MPPI(seed=seed, **m)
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
        grid = build_grid(method, obstacles, pos, pose[:2], p)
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
        if w.fallen():
            break
        if np.hypot(*(pose[:2] - goal)) < p["goal_tol"]:
            success = True
            break
    top = max(obstacles, key=lambda o: o.severity).name
    return dict(scenario=scenario, seed=seed, method=method, success=success, fell=bool(w.fallen()),
                time=round(w.t, 2), contacts=sorted(contacts), risk_exposure=round(exposure, 3),
                min_clear={k: round(v, 3) for k, v in min_clear.items()}, top=top,
                min_clear_top=round(min_clear[top], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="corridor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=METHODS, default="ours3d")
    ap.add_argument("--params", default=str(HERE / "params.json"))
    a = ap.parse_args()
    r = episode(a.scenario, a.seed, a.method, load_params(a.params))
    print(json.dumps(r))
    sys.exit(0 if r["success"] and not r["fell"] and not r["contacts"] else 1)
