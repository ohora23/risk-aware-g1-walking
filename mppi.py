import numpy as np
from numpy import cos, sin

BODY_Z = (0.1, 0.5, 0.9, 1.2)


def dynamic_risk(xy, agents, t, sigma=0.25, sigma_v=0.15, lethal=0.0, lethal_cost=100.0):
    """Risk of moving agents at time t ahead (spatio-temporal / '4D' cost).

    xy (..., 2) query points; agents (M, 6) rows (x, y, vx, vy, severity, radius) observed now. Each agent is a
    vertical cylinder at its constant-velocity prediction p + v t; the gaussian widens with t (velocity error).
    """
    r = np.zeros(xy.shape[:-1])
    for x, y, vx, vy, sev, rad in np.asarray(agents, float).reshape(-1, 6):
        d = np.hypot(xy[..., 0] - (x + vx * t), xy[..., 1] - (y + vy * t)) - rad
        s = sigma + sigma_v * t
        r = r + sev * np.exp(-np.maximum(d, 0) ** 2 / (2 * s * s))
        if lethal > 0:
            r = np.where(d < lethal, lethal_cost, r)
    return r


def body_points(px, py, yaw, footprint):
    """World points (n, K*len(BODY_Z), 3) of a body-frame footprint (K, 2) at each BODY_Z height."""
    fp = np.asarray(footprint, float)
    c, s = cos(yaw)[:, None], sin(yaw)[:, None]
    wx = px[:, None] + c * fp[None, :, 0] - s * fp[None, :, 1]
    wy = py[:, None] + s * fp[None, :, 0] + c * fp[None, :, 1]
    nz = len(BODY_Z)
    z = np.broadcast_to(np.repeat(np.array(BODY_Z), len(fp))[None], (len(px), nz * len(fp)))
    return np.stack([np.tile(wx, nz), np.tile(wy, nz), z], axis=2)


class MPPI:
    def __init__(self, horizon=30, dt=0.1, n_samples=256, lam=0.1,
                 noise=(0.3, 0.15, 0.6), v_max=(0.8, 0.3, 0.8), w_goal=10.0, w_risk=1.0, w_ctrl=0.005, w_term=10.0, w_head=0.0, w_back=0.0, w_lat=0.0,
                 beta=0.5, explore=0.2, footprint=((0.0, 0.0),), gains=(1.0, 1.0, 1.0), c_vy_drift=0.0, dyn_sigma=0.25, dyn_sigma_v=0.15, dyn_lethal=0.0, seed=0):
        self.horizon = horizon
        self.dt = dt
        self.n_samples = n_samples
        self.lam = lam
        self.noise = np.array(noise)
        self.v_max = np.array(v_max)
        self.w_goal = w_goal
        self.w_risk = w_risk
        self.w_ctrl = w_ctrl
        self.beta = beta
        self.w_term = w_term
        # direction terms (0 = position-only goal, the original cost): face the goal, walk forward
        self.w_head, self.w_back, self.w_lat = w_head, w_back, w_lat
        self.explore = explore
        self.footprint = np.asarray(footprint, float)  # body-frame (x fwd, y left) sample points, (K, 2)
        self.gains = np.asarray(gains, float)          # measured command tracking: v_eff = gains * cmd
        self.c_vy_drift = c_vy_drift                   # measured forward drift per |vy| while side-stepping
        self.dyn_sigma, self.dyn_sigma_v, self.dyn_lethal = dyn_sigma, dyn_sigma_v, dyn_lethal
        self.rng = np.random.default_rng(seed)
        self.u_nom = np.zeros((horizon, 3))

    def plan(self, pose, goal, cost_fn, agents=None):
        """agents: optional (M, 6) moving obstacles (x, y, vx, vy, severity, radius) evaluated *at the rollout time*
        of each step (spatio-temporal cost); cost_fn should then hold static obstacles only."""
        n, h, dt = self.n_samples, self.horizon, self.dt
        g = np.array(goal, dtype=np.float64)

        u_shifted = np.roll(self.u_nom, -1, axis=0)
        u_shifted[-1] = 0.0

        noise = self.rng.normal(0, self.noise, (n, h, 3))
        mean = np.broadcast_to(u_shifted, (n, h, 3)).copy()
        # exploration: a fraction of samples ignore the warm start and use 2x noise around zero,
        # so the planner can leave a local minimum in front of an obstacle (warm start alone stalled)
        k = int(n * self.explore)
        mean[:k] = 0.0
        noise[:k] *= 2.0
        samples = np.clip(mean + noise, -self.v_max, self.v_max)

        px = np.full(n, pose[0])
        py = np.full(n, pose[1])
        yaw = np.full(n, pose[2])

        goal_costs = np.zeros(n)
        risk_costs = np.zeros(n)
        ctrl_costs = np.zeros(n)
        dir_costs, back_costs, lat_costs = np.zeros(n), np.zeros(n), np.zeros(n)

        for t in range(h):
            c = cos(yaw)
            s = sin(yaw)
            vx = self.gains[0] * samples[:, t, 0] + self.c_vy_drift * np.abs(samples[:, t, 1])
            vy = self.gains[1] * samples[:, t, 1]
            px += (vx * c - vy * s) * dt
            py += (vx * s + vy * c) * dt
            yaw += self.gains[2] * samples[:, t, 2] * dt

            dist = np.hypot(px - g[0], py - g[1])
            goal_costs += dist
            if self.w_head:  # body x toward the goal; fades out within 1 m of it (bearing is ill-defined there)
                bearing = np.arctan2(g[1] - py, g[0] - px)
                dir_costs += (1 - np.cos(yaw - bearing)) * np.minimum(dist, 1.0)
            back_costs += np.maximum(-samples[:, t, 0], 0) ** 2
            lat_costs += samples[:, t, 1] ** 2
            ctrl_costs += np.sum(samples[:, t] ** 2, axis=1)

            pts = body_points(px, py, yaw, self.footprint)
            rk = cost_fn(pts)
            if agents is not None and len(agents):
                rk = rk + dynamic_risk(pts[..., :2], agents, (t + 1) * dt, self.dyn_sigma, self.dyn_sigma_v,
                                       self.dyn_lethal)
            r = rk.max(axis=1)
            risk_costs = np.maximum(risk_costs, r)

        # terminal distance = cost-to-go proxy; without it "stand still" beat any risky-but-feasible pass (deadlock)
        total = (self.w_goal * goal_costs / h
                 + self.w_term * np.hypot(px - g[0], py - g[1])
                 + self.w_risk * risk_costs
                 + self.w_ctrl * ctrl_costs
                 + self.w_head * dir_costs / h + self.w_back * back_costs + self.w_lat * lat_costs)

        # temperature relative to the min..median cost gap: scale-free (a fixed lam stalled) and not inflated by
        # collision-core outliers (a max-based spread made all non-colliding samples weigh the same)
        spread = np.median(total) - total.min() + 1e-9
        exp_w = np.exp(-(total - total.min()) / (self.lam * spread))
        weights = exp_w / exp_w.sum()

        weighted_mean = (samples * weights[:, None, None]).sum(axis=0)
        self.u_nom = weighted_mean.copy()

        u = weighted_mean[0].copy()

        p0 = body_points(np.array([pose[0]]), np.array([pose[1]]), np.array([pose[2]]), self.footprint)
        r0 = cost_fn(p0)
        if agents is not None and len(agents):  # speed cap from the present only: future paths must not slow us here
            r0 = r0 + dynamic_risk(p0[..., :2], agents, 0.0, self.dyn_sigma, 0.0, self.dyn_lethal)
        r0 = r0.max()
        u[:2] /= 1.0 + self.beta * r0

        return np.clip(u, -self.v_max, self.v_max)
