"""Render report videos (VP9 WebM, 2x speed) of selected frozen-eval episodes with a tracking camera."""
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from run import episode, load_params  # noqa: E402

EPISODES = [  # (file, scenario, seed, method, footprint, params, label)
    ("shelf_s4_ours3d", "shelf", 4, "ours3d", "point", "params.json", "3D risk (ours)"),
    ("shelf_s4_ours2d", "shelf", 4, "ours2d", "point", "params.json", "2D LiDAR-slice risk"),
    ("gap_s0_oriented", "gap", 0, "ours3d", "oriented", "params_gap.json", "oriented body + gap mode (ours)"),
    ("gap_s0_circular", "gap", 0, "ours3d", "circular", "params_gap.json", "circular body, plain MPPI"),
]
W, H, FPS = 960, 540, 20  # control step 0.1 s -> 20 fps = 2x speed


def record(name, scenario, seed, method, footprint, params, label):
    frames = []
    state = {}

    def on_step(w, mode, perceiver=None):
        if "r" not in state:
            w.m.vis.global_.offwidth, w.m.vis.global_.offheight = W, H
            state["r"] = mujoco.Renderer(w.m, H, W)
            state["cam"] = mujoco.MjvCamera()
        cam = state["cam"]
        cam.lookat[:] = [w.d.qpos[0], w.d.qpos[1], 0.8]
        cam.distance, cam.azimuth, cam.elevation = 3.6, 210.0, -28.0
        state["r"].update_scene(w.d, cam)
        img = cv2.cvtColor(state["r"].render(), cv2.COLOR_RGB2BGR)
        hit = w.contacts()
        cv2.rectangle(img, (0, 0), (W, 64), (25, 25, 25), -1)
        cv2.putText(img, f"{scenario}  seed {seed}  |  {label}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2)
        info = f"t {w.t:5.1f} s   mode {mode}   " + (f"CONTACT: {', '.join(sorted(hit))}" if hit else "no contact")
        cv2.putText(img, info, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 255) if hit else (180, 230, 180), 2)
        frames.append(img)

    r = episode(scenario, seed, method, load_params(params), footprint, on_step=on_step)
    out = cv2.VideoWriter(f"media/{name}.webm", cv2.VideoWriter_fourcc(*"VP90"), FPS, (W, H))
    for f in frames + [frames[-1]] * FPS:  # hold the last frame 1 s
        out.write(f)
    out.release()
    cv2.imwrite(f"media/{name}.jpg", frames[len(frames) // 2], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {k: r[k] for k in ("scenario", "seed", "method", "footprint", "success", "time", "contacts", "yaw_in_gap", "min_clear_top")}


if __name__ == "__main__":
    summary = {e[0]: record(*e) for e in EPISODES}
    json.dump(summary, open("media/episodes.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
