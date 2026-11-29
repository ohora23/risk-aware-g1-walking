import numpy as np
from numpy import cos, sin

BODY_Z = (0.1, 0.5, 0.9, 1.2)


class MPPI:
    def __init__(self, horizon=30, dt=0.1, n_samples=256, lam=0.1,
                 noise=(0.3, 0.15, 0.6), v_max=(0.8, 0.3, 0.8), w_goal=10.0, w_risk=1.0, w_ctrl=0.005, w_term=10.0,
                 beta=0.5, explore=0.2, seed=0):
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
        self.explore = explore
        self.rng = np.random.default_rng(seed)
        self.u_nom = np.zeros((horizon, 3))

    def plan(self, pose, goal, cost_fn):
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

        for t in range(h):
            c = cos(yaw)
            s = sin(yaw)
            px += (samples[:, t, 0] * c - samples[:, t, 1] * s) * dt
            py += (samples[:, t, 0] * s + samples[:, t, 1] * c) * dt
            yaw += samples[:, t, 2] * dt

            goal_costs += np.hypot(px - g[0], py - g[1])
            ctrl_costs += np.sum(samples[:, t] ** 2, axis=1)

            b = np.broadcast_to(np.array(BODY_Z), (n, len(BODY_Z)))
            pts = np.stack([np.repeat(px[:, None], len(BODY_Z), axis=1),
                            np.repeat(py[:, None], len(BODY_Z), axis=1),
                            b], axis=2)
            r = cost_fn(pts).max(axis=1)
            risk_costs = np.maximum(risk_costs, r)

        # terminal distance = cost-to-go proxy; without it "stand still" beat any risky-but-feasible pass (deadlock)
        total = (self.w_goal * goal_costs / h
                 + self.w_term * np.hypot(px - g[0], py - g[1])
                 + self.w_risk * risk_costs
                 + self.w_ctrl * ctrl_costs)

        # temperature relative to the min..median cost gap: scale-free (a fixed lam stalled) and not inflated by
        # collision-core outliers (a max-based spread made all non-colliding samples weigh the same)
        spread = np.median(total) - total.min() + 1e-9
        exp_w = np.exp(-(total - total.min()) / (self.lam * spread))
        weights = exp_w / exp_w.sum()

        weighted_mean = (samples * weights[:, None, None]).sum(axis=0)
        self.u_nom = weighted_mean.copy()

        u = weighted_mean[0].copy()

        b0 = np.broadcast_to(np.array(BODY_Z), (1, len(BODY_Z)))
        pts0 = np.stack([np.full((1, len(BODY_Z)), pose[0]),
                         np.full((1, len(BODY_Z)), pose[1]),
                         b0], axis=2)
        r0 = cost_fn(pts0).max()
        u[:2] /= 1.0 + self.beta * r0

        return np.clip(u, -self.v_max, self.v_max)
