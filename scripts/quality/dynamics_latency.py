"""Compare one-sided confirmation and the existing intervals at NAB reference times."""

import argparse
import json
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

from dynamics_eval import (WORKER, aggregate, check_breakout, clean_history, correlated_cases,
                           evaluate, moderate_cases, real_cases, replay, stack_params, unpack, write_csv)
from dynamics_incidents import check_reduction, millis, series


def reference_slices(times, references, windows):
    """Start at the labeled timestamp. Never credit a later incident's signal."""
    ordered = sorted(references)
    for j, ref in enumerate(ordered):
        if not times[0] <= ref <= times[-1]:
            continue
        ends = [end for start, end in windows if start <= ref <= end]
        if len(ends) != 1:
            raise ValueError(f"Expected one NAB window containing {ref}")
        stop = bisect_right(times, ends[0])
        if j + 1 < len(ordered):
            stop = min(stop, bisect_left(times, ordered[j + 1]))
        yield ref, bisect_left(times, ref), stop


def latency(flags, times, ref, start, stop, step, aligned):
    valid = sum(v is not None for v in flags[start:stop])
    first = next((i for i in range(start, stop) if flags[i] == 1), None)
    def adjacent(i):
        if aligned:
            return times[i] // step == times[i - 1] // step + 1
        return times[i] == times[i - 1] + step

    onset = next((i for i in range(start, stop)
                  if i and flags[i - 1] == 0 and flags[i] == 1 and adjacent(i)), None)
    return dict(valid=valid, points=stop - start, hit=int(first is not None),
                onset_minutes=None if onset is None else (times[onset] - ref) / 60000,
                minutes=None if first is None else (times[first] - ref) / 60000,
                active_at_ref=int(start < stop and times[start] == ref and flags[start] == 1))


def summaries(delays):
    grouped = defaultdict(list)
    for row in delays:
        grouped[row["matching"], row["config"]].append(row)
    for (match, method), rows in grouped.items():
        minutes = sorted(r["minutes"] for r in rows if r["hit"])
        yield dict(matching=match, config=method, references=len(rows), hits=len(minutes),
                   unavailable=sum(r["valid"] == 0 for r in rows),
                   active_at_ref=sum(r["active_at_ref"] for r in rows),
                   onsets=sum(r["onset_minutes"] is not None for r in rows),
                   p95_minutes=minutes[math.ceil(.95 * len(minutes)) - 1] if minutes else None)


def predict(worker, inputs, aligned, method):
    stack = dict(stack_params("stack-calibrated" if method == "pointwise" else "stack-reduce"),
                 alignToInterval=aligned)
    if method == "confirm":
        stack["confirmBias"] = True
    blocks, _ = replay(worker, inputs, (method, 7, 2), time_stack=stack)
    return unpack(inputs, blocks)[0], [x for block in blocks for x in block["pred"]]


def compare(worker, inputs, labels, name, aligned, stress=False):
    modes = ("reduce", "confirm") if stress else ("pointwise", "reduce", "confirm")
    outputs = {m: predict(worker, inputs, aligned, m) for m in modes}
    if not stress:
        for m in ("reduce", "confirm"):
            check_reduction(name, outputs["pointwise"], outputs[m])
    before, after = outputs["reduce"], outputs["confirm"]
    if before[1] != after[1]:
        raise ValueError(f"Changed center for {name}")
    # On the fixed fixtures, forbid even one new false positive, a removed
    # signal, or changed coverage. Labels never enter the Rust worker.
    check_breakout(name, labels, before[0], after[0])
    return {m: pair[0] for m, pair in outputs.items()}


def stress(worker, out, group, cases):
    stats = defaultdict(list)
    for name, seed, inputs, labels in cases:
        times = inputs["times"][inputs["first"]:]
        pair = compare(worker, inputs, labels, f"{name}/{seed}", False, stress=True)
        for method, flags in pair.items():
            row = evaluate(flags, labels, times, inputs["step_ms"])
            for key in (name, "micro"):
                stats[key, method].append(row)
    write_csv(out / f"{group}.csv", [dict(config=m, **aggregate(group, n, rows))
                                     for (n, m), rows in stats.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--nab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stress:
        stress(args.worker, args.output, "shift", moderate_cases())
        stress(args.worker, args.output, "holdout", moderate_cases(range(961000, 961120)))
        stress(args.worker, args.output, "noise",
               correlated_cases((60, 30, 15, 5), seeds=10, offset=20000, correlations=(0, .5, .8, .95)))
    root = args.nab / "labels"
    refs = json.loads((root / "combined_labels.json").read_text())
    spans = json.loads((root / "combined_windows.json").read_text())
    paths = {Path(key).stem: key for key in refs}
    stats = defaultdict(list)
    metrics, delays = [], []
    external = [("external", *case) for case in series(args.nab)]
    if len(external) != 39:
        raise ValueError("Expected the 39-series external NAB split")
    for group, name, inputs, labels in [*external, *real_cases(), *clean_history()]:
        times = inputs["times"][inputs["first"]:]
        for aligned in (False, True):
            match = "utc" if aligned else "exact"
            outputs = compare(args.worker, inputs, labels, name, aligned)
            for method, flags in outputs.items():
                row = evaluate(flags, labels, times, inputs["step_ms"])
                stats[group, match, method].append(row)
                metrics.append(dict(matching=match, config=method, **aggregate(group, name, [row])))
            if group != "external":
                continue
            key = paths[name]
            points = [millis(t) for t in refs[key]]
            windows = [(millis(a), millis(b)) for a, b in spans[key]]
            for ref, start, stop in reference_slices(times, points, windows):
                for method, flags in outputs.items():
                    delays.append(dict(source=name, matching=match, config=method, reference_ms=ref,
                                       **latency(flags, times, ref, start, stop, inputs["step_ms"], aligned)))
    for (group, match, method), rows in stats.items():
        metrics.append(dict(matching=match, config=method, **aggregate(group, "micro", rows)))
    write_csv(args.output / "metrics.csv", metrics)
    write_csv(args.output / "latency.csv", delays)
    write_csv(args.output / "summary.csv", list(summaries(delays)))


if __name__ == "__main__":
    main()
