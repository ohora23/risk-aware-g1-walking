# mpc_walking — risk-aware G1 walking MVP: interfaces

Python: `~/0_AI/mujoco_sensor_plugin/.venv/bin/python` (mujoco 3.14, torch, numpy). Do NOT install packages.
Only numpy (+ stdlib) in `risk.py` and `mppi.py`. No scipy, no jax.
`sim.py` exists (G1Walker, Obstacle, scenarios). Do not change its public API.

## Obstacle (from sim.py)
`Obstacle(name, kind, pos=(x,y), size, severity, vel=(vx,vy), z0)`
- kind "box": size = (hx, hy, hz) half extents; occupies z in [z0, z0+2*hz], xy center pos.
- kind "cylinder": size = (radius, half_height); z in [z0, z0+2*half_height].
- kind "person": like cylinder (radius, half_height), z0 = 0, moves with constant `vel`.
- `o.z_range` -> (zmin, zmax).

## risk.py

```python
def signed_distance(o: Obstacle, xy_now: np.ndarray, pts: np.ndarray) -> np.ndarray
    # pts (..., 3). Euclidean distance from each point to the obstacle solid placed at xy_now (2,),
    # negative (or 0) inside. Box: axis-aligned. Cylinder/person: vertical cylinder.

def slice_2d(obstacles, z=0.3) -> list[Obstacle]
    # obstacles whose z_range contains z, re-made as floor-to-2 m extrusions (z0=0, height 2.0):
    # what a 2D LiDAR at height z sees, assumed to be a full-height wall.

class RiskGrid:
    origin: np.ndarray  # (3,) world coord of voxel [0,0,0] center
    res: float          # voxel edge (m)
    data: np.ndarray    # (nx, ny, nz) float32

    @classmethod
    def build(cls, obstacles, positions: dict[str, np.ndarray], center_xy, size=(8.0, 6.0, 2.0),
              res=0.1, sigma=0.25, horizon=1.5, n_pred=4, mode="risk", inflate=0.35) -> "RiskGrid"
        # grid covers center_xy +- size/2 in x,y and z in [0, size[2]].
        # mode "risk":   R = sum_k S_k * exp(-max(d_k,0)^2 / (2 sigma^2)); d_k = signed_distance.
        #                For moving obstacles (nonzero vel) also evaluate at predicted positions
        #                p + vel * t_i, t_i = horizon * i / n_pred, i = 1..n_pred, with weight (1 - 0.5 * i / n_pred);
        #                that obstacle's term is the max over i = 0..n_pred.
        # mode "binary": R = lethal_cost (100) where d_k < inflate for any k, else 0 (Nav2-like, severity ignored).
        # lethal > 0 (mode "risk"): R = lethal_cost (100) where d_k < lethal, a severity-independent collision
        #   core (robot radius), so touching a low-severity wall is never cheap.

    def query(self, pts: np.ndarray) -> np.ndarray
        # pts (..., 3) -> (...,) nearest-voxel lookup, fully vectorized; 0 outside the grid.
```
Performance: `build` for 8x6x2 m @0.1 m with 4 obstacles < 50 ms; `query` of 30k points < 2 ms.

## mppi.py

```python
BODY_Z = (0.1, 0.5, 0.9, 1.2)   # body sample heights (m) along the robot's vertical axis

class MPPI:
    def __init__(self, horizon=30, dt=0.1, n_samples=256, lam=0.1,
                 noise=(0.3, 0.15, 0.6), v_max=(0.8, 0.3, 0.8), w_goal=10.0, w_risk=1.0, w_ctrl=0.005, w_term=10.0,
                 beta=0.5, explore=0.2, seed=0)
    def plan(self, pose, goal, cost_fn) -> np.ndarray   # returns cmd (vx, vy, wz), body frame
        # pose (x, y, yaw); goal (x, y); cost_fn(pts (..., 3)) -> risk (...,), e.g. RiskGrid.query.
        # Rollout: holonomic-in-body-frame unicycle  x += (vx cos - vy sin) dt, y += (vx sin + vy cos) dt, yaw += wz dt.
        # Samples = previous nominal sequence (shifted by one step) + gaussian noise, clipped to +-v_max.
        # Stage cost per sample: w_goal * dist(xy_t, goal) summed over t / horizon
        #   + w_risk * max over (t, BODY_Z) of cost_fn([x_t, y_t, z])
        #   + w_ctrl * sum ||u||^2  + w_term * terminal dist(xy_H, goal)  (cost-to-go; avoids stand-still deadlock).
        # Exploration: fraction `explore` of samples use zero mean and 2x noise (escape local minima).
        # Weights softmax(-(c - c.min()) / (lam * (median(c) - c.min())))  (scale-free, robust to collision outliers); nominal = weighted mean; keep nominal for warm start.
        # Speed cap: r0 = max over BODY_Z of cost_fn at current pose; returned vx, vy scaled by 1 / (1 + beta * r0).
```
Performance: one `plan` call median < 20 ms (256 x 30).

## run.py (story 3)
`python run.py --scenario {corridor,shelf} --seed N --method {ours3d,ours2d,binary2d} [--params params.json]`
- ours3d: RiskGrid mode "risk" over all obstacles; ours2d: mode "risk" over slice_2d(obstacles);
  binary2d: mode "binary" over slice_2d(obstacles).
- Loop: every 0.1 s sim time rebuild grid centered at robot xy from `walker.obstacle_positions()`, plan,
  low-pass the command (alpha from params), clip, `walker.step(cmd, 0.1)`. Stop on goal (< 0.3 m), fall, or 40 s.
- Prints one JSON line: {scenario, seed, method, success, fell, time, contacts: [names], min_clear: {name: m},
  risk_exposure} and exits 0 iff success and not fell and no contacts.
- `risk_exposure` = integral over time of max over BODY_Z of the ours3d grid at the robot pose (same evaluator for all methods).
- `min_clear[name]` = min over time of signed_distance from the robot pelvis column (x, y, z in BODY_Z) to that obstacle.

## eval.py (story 4)
Runs methods x scenarios x seeds 0..19 with the frozen `params.json`, writes `results.csv` (one row per episode)
and `results.md` (per scenario x method: success rate, falls, contact rate, mean min clearance to the
highest-severity obstacle, mean risk exposure, mean time).
