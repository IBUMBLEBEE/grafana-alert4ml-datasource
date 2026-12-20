"""Evaluate persistent faults and replay the NAB real series outside the development set."""

import argparse
import csv
import json
import random
import statistics
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dynamics_eval import (DAY, WORKER, aggregate, clean_history, evaluate, real_cases,
                           replay, stack_params, unpack, write_csv)

# Full upstream files, including all time outside the original short test slices.
DEVELOPMENT = {
    "ec2_cpu_utilization_24ae8d", "ec2_cpu_utilization_53ea38",
    "rds_cpu_utilization_cc0c53", "rds_cpu_utilization_e47b3b",
    "exchange-2_cpc_results", "exchange-2_cpm_results",
    "cpu_utilization_asg_misconfiguration", "nyc_taxi",
}


def millis(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


def series(root):
    windows = json.loads((root / "labels/combined_windows.json").read_text())
    for path in sorted((root / "data").glob("real*/*.csv")):
        if path.stem in DEVELOPMENT:
            continue
        points = defaultdict(list)
        with path.open() as f:
            for row in csv.DictReader(f):
                points[millis(row["timestamp"])].append(float(row["value"]))
        times = sorted(points)
        values = [statistics.mean(points[t]) for t in times]
        step = statistics.mode(b - a for a, b in zip(times, times[1:]))
        if DAY % step:
            raise ValueError(f"Non-daily cadence on {path.name}")
        # Three days leaves a test span even on the shortest four-day file.
        first = bisect_left(times, times[0] + 3 * DAY)
        key = f"{path.parent.name}/{path.name}"
        spans = [(millis(a), millis(b)) for a, b in windows[key]]
        labels = [int(any(lo <= t <= hi for lo, hi in spans)) for t in times[first:]]
        yield path.stem, dict(times=times, values=values, first=first, step_ms=step), labels


def predict(worker, inputs, method, days, guard=None, aligned=False):
    stack = stack_params(method)
    if aligned:
        stack["alignToInterval"] = True
    if guard:
        stack["historyGuard"] = guard
    blocks, _ = replay(worker, inputs, (method, days, 2), time_stack=stack)
    return unpack(inputs, blocks)[0], [x for block in blocks for x in block["pred"]]


def persistent(worker, out):
    rng = random.Random(17)
    n = 288
    before = [10 + rng.uniform(-.25, .25) for _ in range(14 * n)]
    results = []
    for case, level in (("increase", 20), ("drop", 2), ("flat", 20), ("zero", 0)):
        changed = [level + (rng.uniform(-.2, .2) if case in ("increase", "drop") else 0)
                   for _ in range(9 * n)]
        values = before + changed + before[:2*n]
        inputs = dict(first=len(before), times=[i*300000 for i in range(len(values))],
                      values=values, step_ms=300000)
        for guard in (None, dict(min=5, max=15, reserveShifts=14)):
            flags, centers = predict(worker, inputs, "stack-breakout", 21, guard)
            if guard and (flags != [1]*len(changed) + [0]*(2*n)
                          or any(c is None or abs(c - 10) > .25 for c in centers)):
                raise ValueError(f"Training contamination or recovery regression on {case}")
            for day in range(11):
                segment = slice(day*n, (day+1)*n)
                results.append(dict(case=case, guarded=bool(guard), day=day+1, fault=day < 9,
                                    valid=n-flags[segment].count(None), alerts=flags[segment].count(1),
                                    median_center=round(statistics.median(centers[segment]), 4)))
    write_csv(out / "persistent.csv", results)


def inject(worker, name, inputs, labels, aligned=False):
    # Simulate an upstream -1 error code on a non-negative measurement.
    # Score nine days of outage, then compare two days of actual recovery.
    ts = inputs["times"]
    start = (ts[0] // DAY + 8)*DAY
    first, end, stop = (bisect_left(ts, start + days*DAY) for days in (0, 9, 11))
    if ts[-1] < start + 11*DAY or min(inputs["values"]) < 0:
        return []
    values = inputs["values"][:stop]
    values[first:end] = [-1.]*(end-first)
    changed = dict(inputs, values=values, times=ts[:stop], first=first)
    recovery = labels[end-inputs["first"]:stop-inputs["first"]]
    result, paired = [], []
    for guard in (None, dict(min=0, reserveShifts=14)):
        flags, centers = predict(worker, changed, "stack-breakout", 21, guard, aligned)
        fault, after = flags[:end-first], flags[end-first:]
        normal = [s for s, y in zip(after, recovery, strict=True) if not y]
        paired.append((fault, normal))
        if guard and (0 in fault or any(c is not None and c < 0 for c in centers)):
            raise ValueError(f"Excluded value in baseline for {name}")
        result.append(dict(source=name, guarded=bool(guard), fault_points=len(fault),
                           valid=len(fault)-fault.count(None), detected=fault.count(1),
                           recovery_normal=len(normal), recovery_valid=len(normal)-normal.count(None),
                           recovery_fp=normal.count(1)))
    for row, (fault, normal) in zip(result, paired, strict=True):
        common_fault = [x for x, a, b in zip(fault, paired[0][0], paired[1][0], strict=True)
                        if a is not None and b is not None]
        common_normal = [x for x, a, b in zip(normal, paired[0][1], paired[1][1], strict=True)
                         if a is not None and b is not None]
        row.update(common_fault=len(common_fault), common_detected=common_fault.count(1),
                   common_recovery=len(common_normal), common_recovery_fp=common_normal.count(1))
    return result


def check_reduction(name, reference, candidate):
    before, original = reference
    after, centers = candidate
    if original != centers or any(a != b and (a, b) != (1, 0)
                                  for a, b in zip(before, after, strict=True)):
        raise ValueError(f"Reduce-only regression on {name}")


def development(worker, out):
    results = []
    groups = defaultdict(list)
    for group, name, inputs, labels in [*real_cases(), *clean_history()]:
        times = inputs["times"][inputs["first"]:]
        outputs = {key: predict(worker, inputs, key, 7) for key in ("stack-calibrated", "stack-reduce")}
        check_reduction(name, outputs["stack-calibrated"], outputs["stack-reduce"])
        for method, (flags, _) in outputs.items():
            row = evaluate(flags, labels, times, inputs["step_ms"])
            results.append(dict(config=method, **aggregate(group, name, [row])))
            groups[group, method].append(row)
    for (group, method), rows in groups.items():
        results.append(dict(config=method, **aggregate(group, "micro", rows)))
    write_csv(out / "development.csv", results)


def external(worker, root, out):
    results, injected = [], []
    by_method = defaultdict(list)
    for name, inputs, labels in series(root):
        times = inputs["times"][inputs["first"]:]
        for method in ("stack-median", "stack-calibrated", "stack-reduce", "stack-events", "stack-breakout"):
            flags, centers = predict(worker, inputs, method, 7)
            if method == "stack-calibrated":
                reference = flags, centers
            if method == "stack-reduce":
                check_reduction(name, reference, (flags, centers))
            row = evaluate(flags, labels, times, inputs["step_ms"])
            results.append(dict(config=method, **aggregate("external", name, [row])))
            by_method[method].append(row)
        injected.extend(inject(worker, name, inputs, labels))
    for method, rows in by_method.items():
        results.append(dict(config=method, **aggregate("external", "micro", rows)))
    write_csv(out / "external.csv", results)
    write_csv(out / "injected.csv", injected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--nab", type=Path, help="Local NAB checkout with data/ and labels/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    persistent(args.worker, args.output)
    development(args.worker, args.output)
    if args.nab:
        external(args.worker, args.nab, args.output)


if __name__ == "__main__":
    main()
