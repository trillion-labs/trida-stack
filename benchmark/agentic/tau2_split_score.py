#!/usr/bin/env python3
"""tau2 score of agentic-suite output dirs on one of tau2-bench's task splits (default: test).

tau2-bench ships train/test splits per domain (data/tau2/domains/<domain>/split_tasks.json; airline 30/20,
retail 74/40, telecom 74/40). A model tuned on train-split trajectories is only uncontaminated on the test
split; the base set (all tasks, what run_suite.sh runs) includes the train tasks. The test split is 100 tasks,
so one run is noisy (one task = 2.5 points in retail or telecom, 5 in airline).

usage: python benchmark/agentic/tau2_split_score.py <out_dir> [...] [--split test] [--tau2-dir $SCRATCH/tau2-bench]
Score = mean reward over all the split's tasks of the three domains pooled (task-weighted: each task counts once,
so a domain counts by its task count; a task without a simulation counts as 0). Per-domain columns are each
domain's mean reward; "unweighted" is the plain mean of the three domain scores, for reference. The last column is
the task-weighted score over all tasks (base).
"""

import argparse
import json
import os
import statistics

DOMAINS = ("airline", "retail", "telecom")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--tau2-dir",
        default=os.environ.get("TAU2_DIR")
        or os.path.join(os.environ.get("SCRATCH", "."), "tau2-bench"),
    )
    a = ap.parse_args()
    spl = os.path.join(a.tau2_dir, "data", "tau2", "domains", "{}", "split_tasks.json")
    print(
        f"| run | airline | retail | telecom | tau2 {a.split} (task-weighted) | unweighted | base (task-weighted) |"
    )
    print("|---|---|---|---|---|---|---|")
    for d in a.dirs:
        sc, base, pooled, pooled_base = [], [], [], []
        for dom in DOMAINS:
            f = f"{d}/tau2_results/trida_{dom}/results.json"
            if not os.path.exists(f):
                sc.append(None)
                continue
            r = json.load(open(f))
            ids = set(map(str, json.load(open(spl.format(dom)))[a.split]))
            rw = {}
            for s in r["simulations"]:
                rw.setdefault(str(s["task_id"]), []).append(
                    (s.get("reward_info") or {}).get("reward") or 0.0
                )
            per_task = [statistics.mean(rw.get(t, [0.0])) for t in ids]
            pooled += per_task
            sc.append(statistics.mean(per_task))
            base_task = [statistics.mean(rw.get(str(t["id"]), [0.0])) for t in r["tasks"]]
            pooled_base += base_task
            base.append(statistics.mean(base_task))

        def fmt(x):
            return "-" if x is None else f"{x:.3f}"

        ok = all(x is not None for x in sc)
        print(
            f"| {os.path.basename(d.rstrip('/'))} | {' | '.join(map(fmt, sc))} | "
            f"{fmt(statistics.mean(pooled)) if ok else '-'} | {fmt(statistics.mean(sc)) if ok else '-'} | "
            f"{fmt(statistics.mean(pooled_base)) if len(base) == 3 else '-'} |"
        )


if __name__ == "__main__":
    main()
