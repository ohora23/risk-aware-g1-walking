# risk-aware-g1-walking

A risk-aware local planner for a velocity-commanded humanoid walking policy (Unitree G1, MuJoCo).
The pretrained walking policy is unchanged; only the layer that decides *where and how fast to walk* is replaced:

- **3D risk grid** — every obstacle contributes `severity * exp(-d^2 / 2 sigma^2)` at each body height, plus a
  severity-independent collision core. A 2D LiDAR slice misses overhangs such as a chest-height shelf; the 3D grid does not.
- **MPPI** (numpy, 256 samples x 3 s, ~4 ms per plan) with goal, heading/forward-walking and risk costs.
- **Spatio-temporal ("4D") person cost** — people are evaluated at their predicted position *at each rollout time*,
  instead of smearing their future path into one static map.
- **Narrow-gap mode** — detects an opening that fits the body sideways but not facing forward and side-steps through it.
- **Camera map** — the grid can be built from a noisy virtual D435i head depth camera
  ([mujoco-realsensor](https://github.com/ohora23/mujoco-realsensor)) with a voxel map, unknown-space risk and a
  person tracker, optionally with odometry drift.

<p>
<img src="media/perc_shelf_s5_perc3d.jpg" width="49%" alt="camera 3D map: G1 passes between a cabinet and a chest-height shelf; right panels show head depth and the perceived risk map">
<img src="media/gap_s0_oriented.jpg" width="49%" alt="G1 side-stepping through a 0.35 m gap">
</p>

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
- [mujoco-realsensor](https://github.com/ohora23/mujoco-realsensor) — only for the camera map; set `REALSENSOR_ROOT`.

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
