"""Report videos for the perceived-map runs: third-person view | head depth image | top-down perceived risk."""
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from run import episode, load_params  # noqa: E402

EPISODES = [  # (file, scenario, seed, method, footprint, params, label)
    ("perc_shelf_s4_perc3d", "shelf", 4, "perc3d", "point", "params_perc.json", "perceived 3D map (ours)"),
    ("perc_shelf_s4_perc2d", "shelf", 4, "perc2d", "point", "params_perc.json", "perceived 2D slice"),
    ("perc_gap_s0_perc3d", "gap", 0, "perc3d", "oriented", "params_gap_perc.json", "perceived 3D map + gap mode"),
]
LW, H, RW, FPS = 880, 540, 400, 20
BAND = (0.05, 1.35)  # body heights shown in the top-down risk view


def heat(v):
    """risk -> BGR: 0 dark, ~1 (unknown) dim blue, high = yellow/red, lethal = white."""
    img = cv2.applyColorMap(np.clip(v / 10.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img[v >= 100] = (255, 255, 255)
    return img


def side_panel(perceiver):
    panel = np.full((H, RW, 3), 24, np.uint8)
    last = perceiver.last
    dep = last["depth"]
    dimg = cv2.applyColorMap(np.clip(255 - dep / 6.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dimg[dep <= 0] = (0, 0, 0)
    dimg = cv2.resize(dimg, (RW - 20, int((RW - 20) * dep.shape[0] / dep.shape[1])), interpolation=cv2.INTER_NEAREST)
    panel[30:30 + dimg.shape[0], 10:10 + dimg.shape[1]] = dimg
    cv2.putText(panel, "head depth (virtual D435i, noise + holes)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    g, est = last["grid"], last["est"]
    k0, k1 = int(BAND[0] / g.res), int(BAND[1] / g.res)
    top = g.data[:, :, k0:k1].max(axis=2)          # (nx, ny): x forward = up, y left = left
    img = heat(top[::-1, ::-1])                       # rows: +x at top; cols: +y at left
    y0 = 40 + dimg.shape[0]
    cv2.putText(panel, "perceived risk map, top view (8 x 6 m)", (10, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    s = min((RW - 20) / img.shape[1], (H - y0 - 30) / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    ox = (RW - img.shape[1]) // 2
    panel[y0:y0 + img.shape[0], ox:ox + img.shape[1]] = img
    # robot marker (pose in the grid frame)
    nx, ny = top.shape
    ix, iy = (est[0] - g.origin[0]) / g.res, (est[1] - g.origin[1]) / g.res
    px, py = int(ox + (ny - 1 - iy) * s), int(y0 + (nx - 1 - ix) * s)
    hx, hy = -np.sin(est[2]), -np.cos(est[2])
    cv2.circle(panel, (px, py), 5, (80, 255, 80), -1)
    cv2.line(panel, (px, py), (int(px + 14 * hx), int(py + 14 * hy)), (80, 255, 80), 2)
    cv2.putText(panel, "dark free  blue unknown  yellow/red risk  white lethal", (10, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    return panel


def record(name, scenario, seed, method, footprint, params, label):
    frames, state = [], {}

    def on_step(w, mode, perceiver=None):
        if "r" not in state:
            w.m.vis.global_.offwidth, w.m.vis.global_.offheight = max(LW, 640), max(H, 480)
            state["r"], state["cam"] = mujoco.Renderer(w.m, H, LW), mujoco.MjvCamera()
        cam = state["cam"]
        cam.lookat[:] = [w.d.qpos[0], w.d.qpos[1], 0.8]
        cam.distance, cam.azimuth, cam.elevation = 3.6, 210.0, -28.0
        state["r"].update_scene(w.d, cam)
        img = cv2.cvtColor(state["r"].render(), cv2.COLOR_RGB2BGR)
        hit = w.contacts()
        cv2.rectangle(img, (0, 0), (LW, 64), (25, 25, 25), -1)
        cv2.putText(img, f"{scenario}  seed {seed}  |  {label}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        info = f"t {w.t:5.1f} s   mode {mode}   " + (f"CONTACT: {', '.join(sorted(hit))}" if hit else "no contact")
        cv2.putText(img, info, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 90, 255) if hit else (180, 230, 180), 2)
        frames.append(np.hstack([img, side_panel(perceiver)]))

    r = episode(scenario, seed, method, load_params(params), footprint, on_step=on_step)
    state["r"].close()
    out = cv2.VideoWriter(f"media/{name}.webm", cv2.VideoWriter_fourcc(*"VP90"), FPS, (LW + RW, H))
    for f in frames + [frames[-1]] * FPS:
        out.write(f)
    out.release()
    cv2.imwrite(f"media/{name}.jpg", frames[int(len(frames) * 0.55)], [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {k: r[k] for k in ("scenario", "seed", "method", "success", "time", "contacts", "yaw_in_gap", "min_clear_top")}


if __name__ == "__main__":
    summary = {e[0]: record(*e) for e in EPISODES}
    json.dump(summary, open("media/episodes_perc.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
