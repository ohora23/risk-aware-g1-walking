"""Report videos for the person-crossing study (v3, body12 footprint): smeared prediction vs 4D cost."""
import json

from render_videos import record

EPISODES = [  # (file, scenario, seed, method, footprint, params, label)
    ("cross_s13_ours3d", "crossing", 13, "ours3d", "body12", "params_v3.json", "prediction smeared in grid"),
    ("cross_s13_ours4d", "crossing", 13, "ours4d", "body12", "params_v3.json", "4D spatio-temporal cost (ours)"),
    ("yield_s6_ours3d", "crossing_yield", 6, "ours3d", "body12", "params_v3.json", "prediction smeared in grid"),
    ("yield_s6_ours4d", "crossing_yield", 6, "ours4d", "body12", "params_v3.json", "4D spatio-temporal cost (ours)"),
]

if __name__ == "__main__":
    summary = {e[0]: record(*e) for e in EPISODES}
    json.dump(summary, open("media/episodes_crossing.json", "w"), indent=1)
    print(json.dumps(summary))
