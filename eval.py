"""Batch eval with the frozen params.json: 3 methods x 2 scenarios x seeds 0..19 -> results.csv, results.md."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from run import METHODS, episode, load_params
from sim import SCENARIOS

HERE = Path(__file__).resolve().parent
SEEDS = range(20)
COLS = ["scenario", "seed", "method", "success", "fell", "contacts", "time", "risk_exposure", "min_clear_top", "top"]


def job(args):
    s, seed, m = args
    return episode(s, seed, m, load_params(HERE / "params.json"))


if __name__ == "__main__":
    digest = hashlib.sha256((HERE / "params.json").read_bytes()).hexdigest()
    jobs = [(s, seed, m) for s in sorted(SCENARIOS) for m in METHODS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:  # ponytail: torch threads per worker left default
        rows = list(ex.map(job, jobs))
    with open(HERE / "results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "contacts": ";".join(r["contacts"])})

    lines = [f"params.json sha256 `{digest}`", "",
             "| scenario | method | success | falls | contact rate | min clearance to top-severity obstacle (m) | risk exposure | time (s, successes) |",
             "|---|---|---|---|---|---|---|---|"]
    for s in sorted(SCENARIOS):
        for m in METHODS:
            g = [r for r in rows if r["scenario"] == s and r["method"] == m]
            ok = [r["time"] for r in g if r["success"]]
            lines.append(f"| {s} | {m} | {sum(r['success'] for r in g)}/{len(g)} | {sum(r['fell'] for r in g)} | "
                         f"{np.mean([bool(r['contacts']) for r in g]):.2f} | "
                         f"{np.mean([r['min_clear_top'] for r in g]):.2f} ({g[0]['top']}) | "
                         f"{np.mean([r['risk_exposure'] for r in g]):.2f} | "
                         f"{np.mean(ok) if ok else float('nan'):.1f} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({"rows": len(rows), "sha256": digest}))
