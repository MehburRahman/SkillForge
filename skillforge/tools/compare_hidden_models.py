"""Compare benchmark runs that differ only in the model (7B, 14B, auto) on the same tasks.

Reads data/experiments.sqlite3: per-task results (benchmark_tasks) and every model
request (model_requests, linked by the task's history_run_id) and prints pass rates,
paired exact McNemar tests, time and model calls, auto's routing, and a 7B-then-14B
cascade computed from the two single-model runs.

    python tools/compare_hidden_models.py auto=hidden-p0-seed42-auto-01 \
        7b=hidden-p0-seed42-7b-01 14b=hidden-p0-seed42-14b-01
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from math import comb
import sqlite3
from statistics import mean, median

DB = "data/experiments.sqlite3"


def load(db, run_id):
    rows = db.execute("SELECT task_id, result_json FROM benchmark_tasks WHERE benchmark_run_id=? AND result_json "
                      "IS NOT NULL", (run_id,)).fetchall()
    return {task: json.loads(result) for task, result in rows}


def passed(result):
    return result.get("hidden_score") == 1.0


def mcnemar(a, b, tasks):
    """Exact two-sided McNemar test on paired pass/fail outcomes."""
    only_a = sum(1 for t in tasks if passed(a[t]) and not passed(b[t]))
    only_b = sum(1 for t in tasks if passed(b[t]) and not passed(a[t]))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def requests_by_model(db, results):
    counts, seconds = Counter(), Counter()
    escalated = 0
    for result in results.values():
        owner = db.execute("SELECT request_log_id FROM runs WHERE run_id=?",
                           (result.get("history_run_id"),)).fetchone()
        rows = db.execute("SELECT json_extract(request_json, '$.model'), stage, duration_seconds FROM model_requests "
                          "WHERE owner_id=?", (owner[0] if owner else None,)).fetchall()
        models = [m for m, _, _ in rows if m]
        for model, _, duration in rows:
            counts[model] += 1
            seconds[model] += duration or 0
        if any("14b" in (m or "") for m in models) and any("7b" in (m or "") for m in models):
            escalated += 1
    return counts, seconds, escalated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="label=run_id")
    parser.add_argument("--db", default=DB)
    args = parser.parse_args(argv)
    db = sqlite3.connect(args.db)
    runs = dict(item.split("=", 1) for item in args.runs)
    data = {label: load(db, run_id) for label, run_id in runs.items()}
    tasks = sorted(set.intersection(*(set(d) for d in data.values())))
    print(f"Paired tasks (finished in every run): {len(tasks)}\n")

    print(f"{'run':6} {'pass all hidden':>16} {'mean hidden':>12} {'first try':>10} {'s/task (med)':>13} "
          f"{'calls/task':>11}")
    for label, results in data.items():
        rows = [results[t] for t in tasks]
        full = sum(passed(r) for r in rows)
        first = sum(1 for r in rows if r.get("first_attempt_score") == 1.0)
        seconds = [r.get("wall_clock_seconds", 0) for r in rows]
        calls = mean(r.get("model_calls", 0) for r in rows)
        print(f"{label:6} {full:>5}/{len(rows):<3} {full / len(rows):6.1%} {mean(r.get('hidden_score', 0) for r in rows):>12.3f} "
              f"{first:>10} {mean(seconds):>7.0f} ({median(seconds):.0f}) {calls:>11.1f}")

    print("\nTask analysis (TaskSpec) per run: cache hits reuse an earlier run's analysis by the same model,")
    print("so they make a run look faster without changing how it solves:")
    for label, results in data.items():
        rows = [results[t] for t in tasks]
        hits = sum(1 for r in rows if r.get("task_spec_cache_hit"))
        analysis = sum(r.get("analysis_wall_clock_seconds", 0) for r in rows) / len(rows)
        solving = mean(r.get("wall_clock_seconds", 0) - r.get("analysis_wall_clock_seconds", 0) for r in rows)
        print(f"  {label:6} cache hits {hits:>2}/{len(rows)}, analysis {analysis:5.0f} s/task, "
              f"solving without analysis {solving:5.0f} s/task")

    print("\nPaired exact McNemar (pass all hidden tests):")
    for a, b in combinations(data, 2):
        only_a, only_b, p = mcnemar(data[a], data[b], tasks)
        print(f"  {a} vs {b}: only {a} {only_a}, only {b} {only_b}, p = {p:.3f}")

    for label, results in data.items():
        counts, seconds, escalated = requests_by_model(db, {t: results[t] for t in tasks})
        share = ", ".join(f"{m}: {c} calls, {seconds[m] / 60:.0f} min" for m, c in counts.most_common())
        print(f"\nModel requests in {label}: {share}")
        if label == "auto":
            print(f"  tasks that used both 7B and 14B (escalated): {escalated}/{len(tasks)}")

    small = next((label for label in data if "7b" in label.lower()), None)
    large = next((label for label in data if "14b" in label.lower()), None)
    if small and large:
        cascade = sum(1 for t in tasks if passed(data[small][t]) or passed(data[large][t]))
        cost = sum(data[small][t].get("wall_clock_seconds", 0) + (0 if passed(data[small][t]) else
                   data[large][t].get("wall_clock_seconds", 0)) for t in tasks)
        print(f"\nCascade {small} then {large} on {small}'s failures (computed from the two runs): "
              f"{cascade}/{len(tasks)} = {cascade / len(tasks):.1%}, {cost / len(tasks):.0f} s/task")
        both = sum(1 for t in tasks if passed(data[small][t]) and passed(data[large][t]))
        print(f"  both pass {both}, only {small} {sum(1 for t in tasks if passed(data[small][t]) and not passed(data[large][t]))}, "
              f"only {large} {sum(1 for t in tasks if passed(data[large][t]) and not passed(data[small][t]))}, "
              f"neither {sum(1 for t in tasks if not passed(data[small][t]) and not passed(data[large][t]))}")


if __name__ == "__main__":
    main()
