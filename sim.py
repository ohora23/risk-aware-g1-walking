"""G1 walking in MuJoCo driven by velocity commands, with risk-tagged obstacles.

Wraps unitree_rl_gym's pretrained G1 policy (deploy_mujoco.py loop) as
`G1Walker.step(cmd)` so a planner can drive it headless.
"""
import os
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

# unitree_rl_gym checkout (pretrained G1 policy + MJCF); override with UNITREE_RL_GYM
GYM = Path(os.environ.get("UNITREE_RL_GYM", Path.home() / "0_AI/mujoco_sensor_plugin/third_party/ext/unitree_rl_gym"))
# ponytail: copied from deploy/deploy_mujoco/configs/g1.yaml (avoids a PyYAML dep); re-copy if the policy changes
CFG = dict(
    simulation_dt=0.002, control_decimation=10,
    kps=[100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40],
    kds=[2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2],
    default_angles=[-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0],
    ang_vel_scale=0.25, dof_pos_scale=1.0, dof_vel_scale=0.05, action_scale=0.25,
    cmd_scale=[2.0, 2.0, 0.25], num_actions=12, num_obs=47,
)


@dataclass
class Obstacle:
    name: str
    kind: str            # "box" | "cylinder" | "person"
    pos: tuple           # (x, y)
    size: tuple          # box: (hx, hy, hz); cylinder/person: (radius, half_height)
    severity: float      # cost of hitting it (wall 1 ... person 10)
    vel: tuple = (0.0, 0.0)  # person only: constant velocity (m/s)
    z0: float = 0.0          # bottom height (m); > 0 for overhangs such as a wall-mounted shelf
    t0: float = 0.0          # person only: stands still until t0, then walks at vel
    yield_dist: float = 0.0  # person only: > 0 -> stops while the robot is ahead within this gap (m), then resumes

    @property
    def z_range(self):
        h = 2 * self.size[2] if self.kind == "box" else 2 * self.size[1]
        return self.z0, self.z0 + h


GOAL = (8.0, 0.0)


def corridor_scenario(seed=None):
    """Straight corridor with a vase near the centerline and a person crossing.

    seed=None gives the nominal layout; an int jitters vase position and person timing/speed.
    """
    r = np.random.default_rng(seed)
    j = (lambda lo, hi: r.uniform(lo, hi)) if seed is not None else (lambda lo, hi: (lo + hi) / 2)
    return [
        Obstacle("wall_l", "box", (4.0, 1.2), (4.5, 0.05, 0.6), 1.0),
        Obstacle("wall_r", "box", (4.0, -1.2), (4.5, 0.05, 0.6), 1.0),
        Obstacle("vase", "cylinder", (j(2.5, 3.5), j(0.0, 0.5)), (0.15, 0.3), 5.0),
        Obstacle("person", "person", (j(5.0, 6.0), j(-1.8, -0.6)), (0.25, 0.85), 10.0, (0.0, j(0.25, 0.45))),
    ]


def shelf_scenario(seed=None):
    """Corridor with a chest-height shelf sticking out of the left wall.

    A 2D LiDAR slice at 0.3 m does not see the shelf (z 0.95-1.05 m); a 3D map does.
    The free gap under/next to it is on the right side of the corridor.
    """
    r = np.random.default_rng(seed)
    j = (lambda lo, hi: r.uniform(lo, hi)) if seed is not None else (lambda lo, hi: (lo + hi) / 2)
    depth = j(0.55, 0.75)  # how far the shelf sticks out from the left wall (y=1.15)
    sx = j(3.5, 4.5)
    # A low cabinet opposite the shelf makes the floor-level free space lie under the shelf:
    # a 0.3 m LiDAR slice sees a wide gap on the left, the chest-height shelf leaves only the middle.
    return [
        Obstacle("wall_l", "box", (4.0, 1.2), (4.5, 0.05, 0.6), 1.0),
        Obstacle("wall_r", "box", (4.0, -1.2), (4.5, 0.05, 0.6), 1.0),
        Obstacle("shelf", "box", (sx, 1.15 - depth / 2), (0.4, depth / 2, 0.05), 8.0, z0=0.95),
        Obstacle("cabinet", "box", (sx, -0.8), (0.4, 0.35, 0.4), 3.0),
        Obstacle("vase", "cylinder", (j(5.5, 6.5), j(-0.6, -0.2)), (0.15, 0.3), 5.0),
    ]


def gap_scenario(seed=None):
    """Corridor closed by a full-height partition at x=4 with one opening.

    Opening 0.33-0.36 m: wider than the 29dof G1 depth (0.23 m) and narrower than its width (0.37 m),
    so the robot only fits through turned sideways.
    """
    r = np.random.default_rng(seed)
    j = (lambda lo, hi: r.uniform(lo, hi)) if seed is not None else (lambda lo, hi: (lo + hi) / 2)
    g, c = j(0.33, 0.36), j(-0.3, 0.3)
    top, bot = c + g / 2, c - g / 2
    return [
        Obstacle("wall_l", "box", (4.0, 1.2), (4.5, 0.05, 0.6), 1.0),
        Obstacle("wall_r", "box", (4.0, -1.2), (4.5, 0.05, 0.6), 1.0),
        Obstacle("part_l", "box", (4.0, (top + 1.15) / 2), (0.05, (1.15 - top) / 2, 0.75), 1.0),
        Obstacle("part_r", "box", (4.0, (bot - 1.15) / 2), (0.05, (bot + 1.15) / 2, 0.75), 1.0),
    ]


def crossing_scenario(seed=None, v_robot=0.6, yield_dist=0.0):
    """A person crosses the corridor through doorways in both walls, timed to meet the robot.

    The person waits in the right doorway and starts so that it reaches the corridor centreline when a robot
    walking at v_robot would arrive there, +-1.5 s (seeded). Crossing point x 4.5-5.5 m, speed 0.6-1.0 m/s.
    """
    r = np.random.default_rng(seed)
    j = (lambda lo, hi: r.uniform(lo, hi)) if seed is not None else (lambda lo, hi: (lo + hi) / 2)
    xp, v, dt = j(4.5, 5.5), j(0.6, 1.0), j(-1.5, 1.5)
    y_start = -1.8
    t0 = max(xp / v_robot + dt - abs(y_start) / v, 0.0)
    door = 0.6  # half width of each doorway
    walls = []
    for side, y in (("l", 1.2), ("r", -1.2)):  # each wall split into two boxes around the doorway at xp
        a, b = (-0.5, xp - door), (xp + door, 8.5)
        walls += [Obstacle(f"wall_{side}a", "box", ((a[0] + a[1]) / 2, y), ((a[1] - a[0]) / 2, 0.05, 0.6), 1.0),
                  Obstacle(f"wall_{side}b", "box", ((b[0] + b[1]) / 2, y), ((b[1] - b[0]) / 2, 0.05, 0.6), 1.0)]
    return walls + [Obstacle("person", "person", (xp, y_start), (0.25, 0.85), 10.0, (0.0, v), t0=t0,
                             yield_dist=yield_dist)]


def crossing_yield_scenario(seed=None):
    """Same as crossing, but the person stops 0.5 m before the robot when walking toward it."""
    return crossing_scenario(seed, yield_dist=0.5)


SCENARIOS = {"corridor": corridor_scenario, "shelf": shelf_scenario, "gap": gap_scenario,
             "crossing": crossing_scenario, "crossing_yield": crossing_yield_scenario}


RGBA = {"box": [0.6, 0.6, 0.6, 1], "cylinder": [0.9, 0.5, 0.1, 1], "person": [0.9, 0.2, 0.2, 1]}


def build_model(obstacles, model="12dof", camera=False):
    desc = GYM / "resources/robots/g1_description"
    if model == "12dof":  # arms fixed forward-bent inside the pelvis body (policy's training model)
        spec = mujoco.MjSpec.from_file(str(desc / "scene.xml"))
    else:  # 29dof: same 12 leg joints first, plus waist and arms that we PD-hold (see HOLD_29)
        spec = mujoco.MjSpec.from_file(str(desc / "g1_29dof.xml"))  # already has floor + light
    for o in obstacles:
        if o.kind == "person":
            # ponytail: mocap body, moved kinematically; no pushing physics needed for the MVP
            b = spec.worldbody.add_body(name=o.name, pos=[*o.pos, o.size[1]], mocap=True)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[o.size[0], o.size[1] - o.size[0], 0], rgba=RGBA["person"])
        elif o.kind == "box":
            spec.worldbody.add_geom(name=o.name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[*o.pos, o.z0 + o.size[2]],
                                    size=list(o.size), rgba=RGBA["box"])
        else:
            spec.worldbody.add_geom(name=o.name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[*o.pos, o.z0 + o.size[1]],
                                    size=[o.size[0], o.size[1], 0], rgba=RGBA["cylinder"])
    if camera:
        from perception import add_head_camera
        add_head_camera(spec)
    return spec.compile()


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


# 29dof non-leg joints: waist (yaw, roll, pitch) + 2 x arm (shoulder p/r/y, elbow, wrist r/p/y).
# ponytail: hand-picked hold pose and gains; arm swing is not modelled (policy never saw these arms).
HOLD_29 = np.zeros(17, np.float32)
HOLD_29[[6, 13]] = 1.0  # elbows bent 1 rad: measured depth 0.22 m x width 0.37 m above 0.45 m (vs 0.31 at elbow 0)
_ARM_KP, _ARM_KD = [40, 40, 40, 40, 10, 10, 10], [1, 1, 1, 1, 0.2, 0.2, 0.2]
KP_HOLD = np.array([300, 300, 300] + _ARM_KP * 2, np.float32)
KD_HOLD = np.array([5, 5, 5] + _ARM_KD * 2, np.float32)


class G1Walker:
    def __init__(self, obstacles=(), model="12dof", camera=False):
        self.obstacles = list(obstacles)
        self.m = build_model(self.obstacles, model, camera)
        if model != "12dof":  # joint dynamics of the policy's training model (g1_12dof.xml); 29dof xml has none
            self.m.dof_armature[6:], self.m.dof_damping[6:], self.m.dof_frictionloss[6:] = 0.01, 0.001, 0.1
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = CFG["simulation_dt"]
        self.policy = torch.jit.load(str(GYM / "deploy/pre_train/g1/motion.pt"))
        self.kps = np.array(CFG["kps"], np.float32)
        self.kds = np.array(CFG["kds"], np.float32)
        self.q0 = np.array(CFG["default_angles"], np.float32)
        self.cmd_scale = np.array(CFG["cmd_scale"], np.float32)
        self.dec = CFG["control_decimation"]
        self.na = CFG["num_actions"]
        self.action = np.zeros(self.na, np.float32)
        self.target = self.q0.copy()
        self.obs = np.zeros(CFG["num_obs"], np.float32)
        self.counter = 0
        self._walked = {}  # yielding people: seconds actually walked
        self.mocap = {o.name: self.m.body(o.name).mocapid[0] for o in self.obstacles if o.kind == "person"}
        robot_geoms = {i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] != 0 and self.m.body_mocapid[self.m.geom_bodyid[i]] < 0}
        self.obstacle_geoms = {self.m.geom(o.name).id: o for o in self.obstacles if o.kind != "person"}
        for o in self.obstacles:
            if o.kind == "person":
                for g in range(self.m.ngeom):
                    if self.m.geom_bodyid[g] == self.m.body(o.name).id:
                        self.obstacle_geoms[g] = o
        self.robot_geoms = robot_geoms - set(self.obstacle_geoms)
        mujoco.mj_forward(self.m, self.d)

    @property
    def t(self):
        return self.d.time

    def pose(self):
        """(x, y, yaw) of the pelvis."""
        qw, qx, qy, qz = self.d.qpos[3:7]
        return np.array([self.d.qpos[0], self.d.qpos[1], np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))])

    def fallen(self):
        return self.d.qpos[2] < 0.5

    def obstacle_positions(self):
        """Current (x, y) of each obstacle, persons moved along their constant velocity."""
        out = {}
        for o in self.obstacles:
            if o.kind == "person" and o.yield_dist > 0:
                walked = self._walked.get(o.name, 0.0)  # integrated: a yielding person may pause
            else:
                walked = max(self.t - o.t0, 0.0) if o.kind == "person" else 0.0  # closed form (bit-identical to v2)
            out[o.name] = np.array(o.pos) + np.array(o.vel) * walked
        return out

    def _blocked(self, o, pos):
        """A yielding person stops while the robot is ahead of it, in its walking lane, within yield_dist of it.
        The gap is person surface to robot body (pelvis + 0.2 m)."""
        v = np.array(o.vel, float)
        sp = np.linalg.norm(v)
        if sp == 0:
            return False
        d = np.array(self.d.qpos[:2]) - pos
        along, across = d @ v / sp, abs(d[0] * v[1] - d[1] * v[0]) / sp
        return along > 0 and across < o.size[0] + 0.4 and np.linalg.norm(d) - o.size[0] - 0.2 <= o.yield_dist

    def _advance_people(self, dt):
        for o in self.obstacles:
            if o.kind == "person" and o.yield_dist > 0 and self.t >= o.t0:
                pos = np.array(o.pos) + np.array(o.vel) * self._walked.get(o.name, 0.0)
                if not self._blocked(o, pos):
                    self._walked[o.name] = self._walked.get(o.name, 0.0) + dt

    def current_obstacles(self):
        """Obstacles with the velocity they have *now* (0 while waiting or yielding): what a planner may know."""
        out, pos = [], self.obstacle_positions()
        for o in self.obstacles:
            still = o.kind == "person" and (self.t < o.t0 or (o.yield_dist > 0 and self._blocked(o, pos[o.name])))
            out.append(replace(o, vel=(0.0, 0.0)) if still else o)
        return out

    def contacts(self):
        """Names of obstacles the robot is touching right now."""
        hit = set()
        for c in self.d.contact[: self.d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.robot_geoms and b in self.obstacle_geoms:
                    hit.add(self.obstacle_geoms[b].name)
        return hit

    def step(self, cmd, duration=0.02):
        """Hold body-frame velocity command [vx, vy, wz] for `duration` seconds."""
        cmd = np.asarray(cmd, np.float32)
        for _ in range(max(1, round(duration / self.m.opt.timestep))):
            self._advance_people(self.m.opt.timestep)
            for name, mid in self.mocap.items():
                self.d.mocap_pos[mid][:2] = self.obstacle_positions()[name]
            na = self.na
            self.d.ctrl[:na] = (self.target - self.d.qpos[7:7 + na]) * self.kps - self.d.qvel[6:6 + na] * self.kds
            if self.m.nu > na:
                self.d.ctrl[na:] = (HOLD_29 - self.d.qpos[7 + na:]) * KP_HOLD - self.d.qvel[6 + na:] * KD_HOLD
            mujoco.mj_step(self.m, self.d)
            self.counter += 1
            if self.counter % self.dec == 0:
                self._policy(cmd)

    def _policy(self, cmd):
        na, o = self.na, self.obs
        phase = (self.counter * self.m.opt.timestep) % 0.8 / 0.8
        o[:3] = self.d.qvel[3:6] * CFG["ang_vel_scale"]
        o[3:6] = gravity_orientation(self.d.qpos[3:7])
        o[6:9] = cmd * self.cmd_scale
        o[9:9 + na] = (self.d.qpos[7:7 + na] - self.q0) * CFG["dof_pos_scale"]
        o[9 + na:9 + 2 * na] = self.d.qvel[6:6 + na] * CFG["dof_vel_scale"]
        o[9 + 2 * na:9 + 3 * na] = self.action
        o[9 + 3 * na:9 + 3 * na + 2] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(o).unsqueeze(0)).numpy().squeeze()
        self.target = self.action * CFG["action_scale"] + self.q0


if __name__ == "__main__":
    # Self-check: G1 walks forward, then turns, without falling; obstacles and contacts are wired.
    w = G1Walker(corridor_scenario())
    for _ in range(250):          # 5 s straight
        w.step([0.5, 0.0, 0.0])
    x1, y1, _ = w.pose()
    for _ in range(150):          # 3 s turning left
        w.step([0.3, 0.0, 0.5])
    x2, y2, yaw2 = w.pose()
    print(f"after 5s: x={x1:.2f} y={y1:.2f} | after turn: x={x2:.2f} y={y2:.2f} yaw={np.degrees(yaw2):.0f}deg"
          f" | z={w.d.qpos[2]:.2f} contacts={w.contacts()} person={w.obstacle_positions()['person']}")
    assert not w.fallen(), "G1 fell"
    assert x1 > 1.5, f"did not walk forward enough: {x1:.2f}"
    assert yaw2 > 0.5, f"did not turn left: {yaw2:.2f}"
    assert abs(w.obstacle_positions()["person"][1] - (-1.2 + 0.35 * w.t)) < 1e-6
    sh = {o.name: o for o in shelf_scenario()}["shelf"]
    assert sh.z_range[0] > 0.9 and sh.z_range[1] < 1.1, sh.z_range
    assert corridor_scenario(1)[2].pos != corridor_scenario(2)[2].pos
    G1Walker(shelf_scenario(0))  # shelf scenario compiles
    gp = {o.name: o for o in gap_scenario()}
    assert abs((gp["part_l"].pos[1] - gp["part_l"].size[1]) - (gp["part_r"].pos[1] + gp["part_r"].size[1]) - 0.345) < 1e-9
    G1Walker(gap_scenario(0), model="29dof")
    print("OK")
