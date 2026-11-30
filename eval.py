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


def job_perc(args):
    s, seed, m, fp, pf = args
    return episode(s, seed, m, load_params(HERE / pf), fp)


def eval_perc():
    """Perceived map (head depth camera): perc3d / perc2d / perc3d_drift, frozen params_perc*.json."""
    dig = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("params_perc.json", "params_gap_perc.json")}
    jobs = [(s, seed, m, "point", "params_perc.json") for s in ("corridor", "shelf")
            for m in ("perc3d", "perc2d", "perc3d_drift") for seed in SEEDS]
    jobs += [("gap", seed, m, "oriented", "params_gap_perc.json") for m in ("perc3d", "perc3d_drift") for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(job_perc, jobs))
    cols = ["scenario", "seed", "method", "footprint", "success", "fell", "contacts", "time", "risk_exposure",
            "min_clear_top", "top", "yaw_in_gap", "est_err", "goal_err"]
    with open(HERE / "results_perc.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "contacts": ";".join(r["contacts"])})
    ref = list(csv.DictReader(open(HERE / "results.csv"))) + [
        {**r, "scenario": "gap", "method": "ours3d (GT, oriented)", "min_clear_top": "", "top": ""}
        for r in csv.DictReader(open(HERE / "results_gap.csv")) if r["footprint"] == "oriented"]
    lines = [f"params_perc.json sha256 `{dig['params_perc.json']}`  ",
             f"params_gap_perc.json sha256 `{dig['params_gap_perc.json']}`", "",
             "| scenario | method | success | falls | contact rate | min clearance to top-severity (m, mean / worst) | risk exposure | time (s, successes) | max pose error (m) | goal error (m) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("corridor", "shelf", "gap"):
        gt = [r for r in ref if r["scenario"] == s and r["method"] in ("ours3d", "ours3d (GT, oriented)")]
        if gt:
            ok = [float(r["time"]) for r in gt if r["success"] == "True"]
            mc = [float(r["min_clear_top"]) for r in gt if r.get("min_clear_top")]
            lines.append(f"| {s} | GT map (ours3d, reference) | {sum(r['success'] == 'True' for r in gt)}/{len(gt)} | "
                         f"{sum(r['fell'] == 'True' for r in gt)} | {np.mean([bool(r['contacts']) for r in gt]):.2f} | "
                         f"{(f'{np.mean(mc):.2f} / {min(mc):.2f}') if mc else '-'} | "
                         f"{np.mean([float(r['risk_exposure']) for r in gt]):.2f} | {np.mean(ok):.1f} | 0 | - |")
        for m in ("perc3d", "perc2d", "perc3d_drift"):
            g = [r for r in rows if r["scenario"] == s and r["method"] == m]
            if not g:
                continue
            ok = [r["time"] for r in g if r["success"]]
            mc = [r["min_clear_top"] for r in g]
            lines.append(f"| {s} | {m} | {sum(r['success'] for r in g)}/{len(g)} | {sum(r['fell'] for r in g)} | "
                         f"{np.mean([bool(r['contacts']) for r in g]):.2f} | "
                         f"{(f'{np.mean(mc):.2f} / {min(mc):.2f}') if s != 'gap' else '-'} | "
                         f"{np.mean([r['risk_exposure'] for r in g]):.2f} | {np.mean(ok) if ok else float('nan'):.1f} | "
                         f"{np.mean([r['est_err'] for r in g]):.2f} | {np.mean([r['goal_err'] for r in g]):.2f} |")
    (HERE / "results_perc.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({"rows": len(rows), **dig}))


def job_cross(args):
    seed, m, pf, sc, fp = args
    return episode(sc, seed, m, load_params(HERE / pf), fp)


def eval_crossing(seeds=range(30), scenario="crossing", footprint="point"):
    """A person crosses the robot's path (timed to meet it). Frozen v2 params; methods incl. no-prediction ablation."""
    v = "_v3" if footprint == "body12" else ""
    pg, pp = f"params{v}.json", f"params_perc{v}.json"
    dig = {"params.json": hashlib.sha256((HERE / pg).read_bytes()).hexdigest(),
           "params_perc.json": hashlib.sha256((HERE / pp).read_bytes()).hexdigest()}
    arms = [("ours3d", pg), ("ours3d_nopred", pg), ("binary2d", pg), ("ours4d", pg), ("perc3d", pp), ("perc4d", pp)]
    jobs = [(s, m, pf, scenario, footprint) for m, pf in arms for s in seeds]
    scenario_out = scenario + ("_body12" if footprint == "body12" else "")
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(job_cross, jobs))
    cols = ["seed", "method", "success", "fell", "contacts", "time", "risk_exposure", "person_clear"]
    with open(HERE / f"results_{scenario_out}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "contacts": ";".join(r["contacts"]), "person_clear": r["min_clear"]["person"]})
    lines = [f"footprint {footprint}; {pg} `{dig['params.json'][:16]}…`, {pp} `{dig['params_perc.json'][:16]}…`", "",
             "| method | success | falls | person contact | min distance to person (m): mean / p10 / worst | < 0.5 m | risk exposure | time (s, successes) |",
             "|---|---|---|---|---|---|---|---|"]
    for m, _ in arms:
        g = [r for r in rows if r["method"] == m]
        d = np.array([r["min_clear"]["person"] for r in g])
        ok = [r["time"] for r in g if r["success"]]
        lines.append(f"| {m} | {sum(r['success'] for r in g)}/{len(g)} | {sum(r['fell'] for r in g)} | "
                     f"{sum('person' in r['contacts'] for r in g)}/{len(g)} | {d.mean():.2f} / {np.quantile(d, 0.1):.2f} / {d.min():.2f} | "
                     f"{(d < 0.5).mean():.2f} | {np.mean([r['risk_exposure'] for r in g]):.2f} | {np.mean(ok) if ok else float('nan'):.1f} |")
    # regression: the old corridor scenario (person far from the path) with the 4D methods
    cj = [] if (scenario != "crossing" or footprint != "point") else [("corridor", s_, m, "point", pf) for m, pf in (("ours4d", "params.json"), ("perc4d", "params_perc.json"))
          for s_ in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        crow = list(ex.map(job_perc, cj))
    if cj:
        lines += ["", "Corridor regression (20 seeds):", ""]
    for m in (("ours4d", "perc4d") if cj else ()):
        g = [r for r in crow if r["method"] == m]
        lines.append(f"- {m}: success {sum(r['success'] for r in g)}/20, contacts {sum(bool(r['contacts']) for r in g)}, "
                     f"falls {sum(r['fell'] for r in g)}, min person distance {min(r['min_clear']['person'] for r in g):.2f} m, "
                     f"time {np.mean([r['time'] for r in g if r['success']]):.1f} s")
    (HERE / f"results_{scenario_out}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    if "--body12" in sys.argv:  # v3 footprint: both crossing conditions
        eval_crossing(scenario="crossing", footprint="body12")
        eval_crossing(scenario="crossing_yield", footprint="body12")
        raise SystemExit
    if "--crossing-yield" in sys.argv:
        eval_crossing(scenario="crossing_yield")
        raise SystemExit
    if "--crossing" in sys.argv:
        eval_crossing()
        raise SystemExit
    if "--perc" in sys.argv:
        eval_perc()
        raise SystemExit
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
