<p align="center"><img src="docs/img/banner.jpg" width="100%" alt="Risk-aware G1 walking: a Unitree G1 on a 3D risk map with MPPI rollouts, people inside risk domes, and the key results (person contacts 18/30 to 3/30, narrow gap 20/20, overhang collisions 0/20)"></p>

# risk-aware-g1-walking

A risk-aware local planner for a velocity-commanded humanoid walking policy (Unitree G1, MuJoCo).
The pretrained walking policy is unchanged; only the layer that decides *where and how fast to walk* is replaced:

- **3D risk grid** — every obstacle contributes `severity * exp(-d^2 / 2 sigma^2)` at each body height, plus a
  severity-independent collision core. A 2D LiDAR slice misses overhangs such as a chest-height shelf; the 3D grid does not.
- **MPPI** (numpy, 256 samples x 3 s, ~4 ms per plan) with goal, heading/forward-walking and risk costs.
- **Spatio-temporal ("4D") person cost** — people are evaluated at their predicted position *at each rollout time*,
  instead of smearing their future path into one static map.
- **Narrow-gap mode** — detects an opening that fits the body sideways but not facing forward and side-steps through it.
- **Docs** — [project page](https://ohora23.github.io/risk-aware-g1-walking/) and
  [technical report](https://ohora23.github.io/risk-aware-g1-walking/technical_report.html) (method, equations, all
  results, failure analysis); sources in `docs/`.
- **Camera map** — the grid can be built from a noisy virtual D435i head depth camera
  ([physicalai-sim2real-camera](https://github.com/ohora23/physicalai-sim2real-camera)) with a voxel map, unknown-space risk and a
  person tracker, optionally with odometry drift.

<p>
<img src="media/perc_shelf_s5_perc3d.jpg" width="49%" alt="camera 3D map: G1 passes between a cabinet and a chest-height shelf; right panels show head depth and the perceived risk map">
<img src="media/gap_s0_oriented.jpg" width="49%" alt="G1 side-stepping through a 0.35 m gap">
</p>

## Architecture

```mermaid
flowchart LR
  subgraph sense["Map source (one of)"]
    GT["Ground-truth obstacles<br/>(sim state)"]
    CAM["Head depth camera<br/>virtual D435i: z² noise, holes"] -->|"depth + segmentation labels"| VOX["Voxel map<br/>log-odds, class votes,<br/>ray-cast free space"]
    LOC["Odometry<br/>(+ drift variant)"] -->|"estimated pose"| VOX
    CAM -->|"person points"| TRK["Person tracker<br/>centroid + EMA velocity"]
  end
  GT -->|"static obstacles"| GRID["3D risk grid<br/>per-class EDT → severity risk<br/>+ lethal core + unknown space"]
  VOX --> GRID
  GT -->|"person: pos, current vel"| AG["Agents<br/>(x, y, vx, vy, S, r)"]
  TRK --> AG
  GRID -->|"R(x) lookups"| MPPI["MPPI, 256 × 3 s<br/>goal · heading · risk costs"]
  AG -->|"risk at rollout time t_k"| MPPI
  GRID -->|"lethal scan lines"| GAP{"Narrow gap?<br/>fits depth, not width"}
  GAP -->|"no"| MPPI
  GAP -->|"yes"| PASS["Gap passer<br/>approach → rotate → slide → turn"]
  MPPI -->|"v_x, v_y, ω @ 10 Hz"| LP["low-pass + limits"]
  PASS -->|"v_x, v_y, ω"| LP
  LP --> POL["Pretrained G1 policy<br/>(unitree_rl_gym), 50 Hz"] --> SIM["MuJoCo"]
  SIM -->|"pose, depth"| CAM
  SIM -->|"pose"| LOC
```

The walking policy is never retrained; everything left of it is the planning layer this repo adds.

<p align="center"><img src="docs/img/smear_vs_4d.svg" width="92%" alt="v2 smears the person's future path into one map; v3 compares robot and person at the same future time"></p>

## Method

**Static risk.** For a point $\mathbf{x}$ (sampled on the body at heights 0.1, 0.5, 0.9, 1.2 m) and obstacles $k$ with
severity $S_k$ and signed distance $d_k(\mathbf{x})$:

```math
R_s(\mathbf{x}) = \sum_k S_k \exp\!\left(-\frac{\max(d_k(\mathbf{x}),0)^2}{2\sigma^2}\right),\qquad
R_s(\mathbf{x}) \leftarrow 100 \;\; \text{if } \min_k d_k(\mathbf{x}) < r_{\text{lethal}}
```

On the camera map, $d_k$ comes from an exact 3D Euclidean distance transform per class, and unseen voxels add
$R_u = s_u \exp(-d_u^2/2\sigma^2)$ (combined by max).

**Moving people (4D).** Agent $j$ observed at $(\mathbf{p}_j, \mathbf{v}_j)$ is evaluated at the rollout time
$`t_k = (k+1)\,\Delta t`$ of each MPPI step:

```math
R_d(\mathbf{x}, t_k) = \sum_j S_j \exp\!\left(-\frac{\max(\lVert \mathbf{x} - (\mathbf{p}_j + \mathbf{v}_j t_k)\rVert - r_j, 0)^2}{2\,(\sigma + \sigma_v t_k)^2}\right)
```

**MPPI cost** for a sampled control sequence $u_{0:H-1}$ with rollout poses $(\mathbf{p}_t, \psi_t)$, goal $\mathbf{g}$
and bearing $\beta_t$ to the goal:

```math
\begin{aligned}
J =\;& \frac{w_g}{H}\sum_t \lVert\mathbf{p}_t-\mathbf{g}\rVert + w_T \lVert\mathbf{p}_H-\mathbf{g}\rVert
+ w_r \max_{t,\,b}\big(R_s + R_d\big)(\mathbf{x}_{t,b}, t) + w_c \sum_t \lVert u_t\rVert^2 \\
&+ \frac{w_h}{H}\sum_t \big(1-\cos(\psi_t-\beta_t)\big)\min(\lVert\mathbf{p}_t-\mathbf{g}\rVert,1)
+ w_b \sum_t \max(0,-v_{x,t})^2 + w_l \sum_t v_{y,t}^2
\end{aligned}
```

Samples are weighted $`\omega_i \propto \exp\!\big(-(J_i - J_{\min}) / (\lambda\,(J_{\text{med}} - J_{\min}))\big)`$
(a scale-free temperature), and the first command is scaled by $1/(1+\beta R_0)$ where $R_0$ is the risk at the
current pose (static + people at $t=0$ only). Weights: $w_g=10, w_T=10, w_r=1, w_h=3, w_b=10, w_l=0.5$.

**Narrow-gap mode.** Scanning lines across the goal heading, an opening whose free width $w$ satisfies
$\text{depth} \le w < 2\cdot\text{half-width}$ (0.23 m ≤ w < 0.37 m for the 29-dof G1) triggers:

```mermaid
stateDiagram-v2
  [*] --> MPPI
  MPPI --> approach: narrow gap ahead (s₀ < 1.2 m)
  approach --> rotate: at stand-off point (< 5 cm)
  rotate --> slide: sideways (yaw error < 3°)
  slide --> turn: past the barrier
  turn --> MPPI: facing travel direction (< 10°)
  note right of slide: v = 0.12 m/s along the normal,<br/>P-control onto the centreline (k = 3)
```

**Evaluation protocol.**

```mermaid
flowchart LR
  A["Write acceptance test<br/>(criteria fixed first)"] --> B["Implement / tune on seed 0"]
  B --> C["Freeze params*.json<br/>record sha256"]
  C --> D["Batch eval, 20–30 seeds<br/>results*.csv / .md"]
  D -->|"any later change"| E["New version (v2, v3)<br/>old hashes marked superseded"]
  E --> C
```

All numbers below come from frozen-parameter evaluations: parameters were fixed and hashed before each batch run,
and changes after seeing results are re-frozen as a new version (see `progress.txt`).

## Results

### Overhang (chest-height shelf), 20 seeds, v2

| map | method | collisions | min distance to shelf, mean (worst) | time |
|---|---|---|---|---|
| ground truth | **3D risk** | **0/20** | 0.49 m (0.44) | 15.3 s |
| ground truth | 2D slice risk | 1/20 | 0.27 m (0.18) | 13.1 s |
| ground truth | 2D binary inflation (Nav2-like) | 1/20 | 0.32 m (0.20) | 12.9 s |
| camera | **3D risk** | **0/20** | 0.49 m (0.42) | 18.1 s |
| camera | 2D slice | 0/20 | 0.33 m (0.22) | 14.9 s |
| camera + drift (~0.27 m) | 3D risk | 0/20 | 0.49 m (0.43) | 18.8 s |

### Narrow gap (0.33–0.36 m, body 0.23 m deep / 0.37 m wide), 20 seeds, v2

| map | method | clean passes | time |
|---|---|---|---|
| ground truth | side-step gap mode (29-dof G1, arms held) | **20/20** | 24.9 s |
| ground truth | circular-footprint MPPI | 0/20 (cannot fit by construction) | timeout |
| camera | side-step gap mode | 20/20 | 33.9 s |
| camera + drift | side-step gap mode | 17/20 (1 contact) | 33.7 s |

### A person crossing the robot's path, 30 seeds, v3 (body12 footprint)

The person enters through a doorway timed to meet a 0.6 m/s robot (±1.5 s). Planners only see the person's
*current* velocity.

| method | person does not yield: contacts / falls | person stops 0.5 m before the robot: contacts / worst distance |
|---|---|---|
| 3D risk, prediction smeared into the grid | 18/30 · 3 | 2/30 · 0.30 m |
| 3D risk, no prediction | 16/30 · 3 | 4/30 · 0.19 m |
| 2D binary inflation | 14/30 · 3 | 4/30 · 0.16 m |
| **4D (spatio-temporal) cost** | **3/30 · 0** | **0/30 · 0.54 m** |

Camera-map variants had 0/30 contacts in both conditions, **but they do not test avoidance**: they arrive ~5 s
later than the person's timing assumes and never meet it (minimum distance ≥ 0.84 m).

## Limitations

- Simulation only. Class labels come from MuJoCo segmentation (a perfect-detector stand-in); pose drift is a model,
  not SLAM. Severities are hand-set (wall 1, cabinet 3, vase 5, shelf 8, person 10).
- 20–30 seeds per condition: 0/20 vs 1/20 is not a strong statistical difference.
- The gap mode is a rule-based controller: MPPI alone never found the cm-level alignment; detection assumes the
  barrier is perpendicular to the robot–goal heading.
- The person is a kinematic body that does not avoid the robot (or simply stops when yielding).
- Camera-based person avoidance is not yet evaluated fairly (see above).

## Running

Requirements: Python 3.12, `pip install -r requirements.txt`, plus two checkouts:

- [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) — set `UNITREE_RL_GYM` to its path
  (uses `deploy/pre_train/g1/motion.pt` and `resources/robots/g1_description`).
- [physicalai-sim2real-camera](https://github.com/ohora23/physicalai-sim2real-camera) — only for the camera map; set `REALSENSOR_ROOT`.

```bash
export MUJOCO_GL=egl
python sim.py                                                    # G1 walker self-check
python run.py --scenario shelf --seed 4 --method ours3d          # one episode, prints a JSON line
python run.py --scenario gap --seed 0 --method ours3d --footprint oriented --params params_gap.json
python run.py --scenario crossing --seed 2 --method ours4d --footprint body12 --params params_v3.json
python run.py --scenario shelf --seed 5 --method perc3d --params params_perc.json   # camera map
python eval.py            # corridor + shelf;  --gap, --perc, --crossing, --crossing-yield, --body12
python render_videos.py   # report videos (WebM) into media/
for t in tests/test_*.py; do python $t; done
```

## Layout

| file | role |
|---|---|
| `sim.py` | G1 walker (pretrained policy, 12- or 29-dof), obstacles, scenarios incl. timed/yielding person |
| `risk.py` | signed distances, 2D slice, dense 3D risk grid |
| `mppi.py` | MPPI with footprint, tracking gains, heading costs, spatio-temporal agent cost |
| `gap.py` | narrow-gap detection and side-step controller |
| `perception.py` | head depth camera, voxel map, exact 3D EDT, drift localizer, person tracker |
| `run.py` / `eval.py` | closed-loop episode / frozen batch evaluations (`results*.md`, `results*.csv`) |
| `params*.json` | frozen parameters (hashes and version history in `progress.txt`) |
| `tests/` | acceptance checks written before the implementations they test |
| `progress.txt` | development log: measurements, design changes, superseded versions, negative results |

## License

Apache-2.0
