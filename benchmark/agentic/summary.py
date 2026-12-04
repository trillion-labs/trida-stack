#!/usr/bin/env python3
"""Score agentic-suite output dirs (written by run_suite.sh) on the four tool-use benchmarks.

usage: python benchmark/agentic/summary.py <out_dir> [<out_dir> ...]   -> markdown table

Scores (all as fractions):
  BFCL      non-live overall accuracy (bfcl_score/data_non_live.csv)
  KOAB      judge-voted success rate (SR) over every evaluated task, all levels pooled
  FC        mean of FunctionChat singlecall total, dialog avg(micro) and call-decision total
  tau2      plain mean of the airline / retail / telecom scores (each the mean over its tasks of the task's mean
            reward over trials), as the official tau2 leaderboard; a task without a reward (simulation error,
            timeout) counts as 0
  mean      mean of the four, each benchmark weighted equally
A benchmark that did not run, or is incomplete, shows "-" and leaves the mean empty.
"""

import csv
import glob
import json
import os
import statistics
import sys

DOMAINS = ("airline", "retail", "telecom")


def bfcl(d):
    p = f"{d}/bfcl_score/data_non_live.csv"
    if not os.path.exists(p):
        return None
    return float(list(csv.DictReader(open(p)))[0]["Non-Live Overall Acc"].rstrip("%")) / 100


def koab(d):
    ps = glob.glob(f"{d}/koab_reports/*/evaluation_report.json")
    if not ps:
        return None
    lv = json.load(open(ps[0]))["by_level"]
    n = sum(v["evaluated_tasks"] for v in lv.values())
    return sum(v["metrics"]["SR"] * v["evaluated_tasks"] for v in lv.values()) / n if n else None


def fc(d):
    ps = glob.glob(f"{d}/fc_output/*/FunctionChat-*.eval_score.json")
    if not ps:
        return None
    s = json.load(open(ps[0]))
    parts = [
        s.get("singlecall_score", {}).get("total_pass_rate"),
        s.get("dialog_score", {}).get("avg(micro)"),
        s.get("calldecision_score", {}).get("total_pass_rate"),
    ]
    parts = [x for x in parts if x is not None]
    return statistics.mean(parts) if len(parts) == 3 else None


def tau2(d):
    out = []
    for dom in DOMAINS:
        p = f"{d}/tau2_results/trida_{dom}/results.json"
        if not os.path.exists(p):
            return None
        r = json.load(open(p))
        rw = {}
        for s in r["simulations"]:
            rw.setdefault(str(s["task_id"]), []).append(
                (s.get("reward_info") or {}).get("reward") or 0.0
            )
        # per task the mean over its trials, so the score stays in [0, 1] with NUM_TRIALS > 1
        out.append(
            statistics.mean(statistics.mean(rw.get(str(t["id"]), [0.0])) for t in r["tasks"])
        )
    return statistics.mean(out)


def row(d):
    v = {"BFCL": bfcl(d), "KOAB": koab(d), "FC": fc(d), "tau2": tau2(d)}
    v["mean"] = statistics.mean(v.values()) if all(x is not None for x in v.values()) else None
    return v


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    print("| run | BFCL non-live | Ko-AgentBench | FunctionChat | tau2 (3-domain avg) | mean |")
    print("|---|---|---|---|---|---|")
    for d in dirs:
        r = row(d)

        def f(x):
            return f"{x:.3f}" if x is not None else "-"

        print(
            f"| {os.path.basename(d.rstrip('/'))} | {f(r['BFCL'])} | {f(r['KOAB'])} | {f(r['FC'])} | "
            f"{f(r['tau2'])} | {f(r['mean'])} |"
        )


if __name__ == "__main__":
    main()
