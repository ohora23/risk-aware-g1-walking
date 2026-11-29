"""Batch eval with the frozen params.json: 3 methods x 2 scenarios x seeds 0..19 -> results.csv, results.md."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from run import METHODS, episode, load_params

HERE = Path(__file__).resolve().parent
SEEDS = range(20)
COLS = ["scenario", "seed", "method", "success", "fell", "contacts", "time", "risk_exposure", "min_clear_top", "top"]


def job(args):
    s, seed, m = args
    return episode(s, seed, m, load_params(HERE / "params.json"))


def job_gap(args):
    seed, fp = args
    return episode("gap", seed, "ours3d", load_params(HERE / "params_gap.json"), fp)


def eval_gap():
    """US-005: gap scenario, oriented (with gap mode) vs circular footprint, frozen params_gap.json."""
    digest = hashlib.sha256((HERE / "params_gap.json").read_bytes()).hexdigest()
    jobs = [(seed, fp) for fp in ("oriented", "circular") for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(job_gap, jobs))
    cols = ["seed", "footprint", "success", "fell", "contacts", "time", "yaw_in_gap", "risk_exposure"]
    with open(HERE / "results_gap.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "contacts": ";".join(r["contacts"])})
    lines = [f"params_gap.json sha256 `{digest}`", "",
             "| footprint | success | falls | contact rate | clean passes | yaw in gap (deg, mean) | time (s, successes) |",
             "|---|---|---|---|---|---|---|"]
    for fp in ("oriented", "circular"):
        g = [r for r in rows if r["footprint"] == fp]
        ok = [r["time"] for r in g if r["success"]]
        yaws = [abs(r["yaw_in_gap"]) for r in g if r["yaw_in_gap"] is not None]
        clean = sum(r["success"] and not r["fell"] and not r["contacts"] for r in g)
        lines.append(f"| {fp} | {sum(r['success'] for r in g)}/{len(g)} | {sum(r['fell'] for r in g)} | "
                     f"{np.mean([bool(r['contacts']) for r in g]):.2f} | {clean}/{len(g)} | "
                     f"{np.mean(yaws) if yaws else float('nan'):.0f} | {np.mean(ok) if ok else float('nan'):.1f} |")
    lines += ["", "Caveat: the circular arm cannot pass by construction (its lethal radius 0.215 m leaves no free centers in a",
              "0.33-0.36 m opening) and has no gap mode, so this compares the hierarchical controller against plain MPPI.",
              "Oriented-footprint MPPI *without* the gap passer also fails (progress.txt, US-005)."]
    (HERE / "results_gap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({"rows": len(rows), "sha256": digest}))


if __name__ == "__main__":
    import sys
    if "--gap" in sys.argv:
        eval_gap()
        raise SystemExit
    digest = hashlib.sha256((HERE / "params.json").read_bytes()).hexdigest()
    jobs = [(s, seed, m) for s in ("corridor", "shelf") for m in METHODS for seed in SEEDS]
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
    for s in ("corridor", "shelf"):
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
