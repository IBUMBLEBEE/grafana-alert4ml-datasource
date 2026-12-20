"""Compare raw timestamp alignment and Graphite 1.1.10 on the external NAB split."""

import argparse
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from dynamics_eval import DAY, WORKER, aggregate, evaluate, replay, stack_params, unpack, write_csv
from dynamics_incidents import check_reduction, inject, series
from metrics import ratio


def load_graphite():
    # Skip the optional Cairo chart renderer in this offline replay.
    os.environ.update(DJANGO_SETTINGS_MODULE="graphite.settings", READTHEDOCS="1")
    import django
    django.setup()
    from django.conf import settings
    from graphite.render import functions
    from graphite.render.datalib import TimeSeries
    if settings.WEBAPP_VERSION != "1.1.10" or settings.RENDER_TRIM_RECENT_IN_AGGREGATE:
        raise ValueError("Use graphite-web 1.1.10 without recent-point trimming")
    functions.TimeSeries = TimeSeries
    return functions


def slots(inputs):
    """Last raw row of each occupied UTC interval, including its own label index."""
    step = inputs["step_ms"]
    return {t - t % step: i for i, t in enumerate(inputs["times"])}


def native(functions, inputs, grid):
    """Replay one day per query, same seven-day bootstrap as the Rust worker."""
    step = inputs["step_ms"]
    times = inputs["times"]
    if step % 1000 or DAY % step:
        raise ValueError("Graphite replay needs whole seconds dividing a day")

    def fetch(context, target):
        start, end = (int(context[k].timestamp()) * 1000 for k in ("startTime", "endTime"))
        values = [inputs["values"][grid[t]] if t in grid else None for t in range(start, end, step)]
        return [functions.TimeSeries(target, start // 1000, end // 1000, step // 1000, values)]

    centers, alarms = [], []
    first = times[inputs["first"]]
    with patch.object(functions, "evaluateTarget", fetch):
        for anchor in range(first - first % DAY, times[-1] + 1, DAY):
            ctx = dict(startTime=datetime.fromtimestamp(anchor // 1000, timezone.utc),
                       endTime=datetime.fromtimestamp((anchor + DAY) // 1000, timezone.utc),
                       args=["s"])
            data = fetch(ctx, "s")
            shifts = functions.timeStack(ctx, data, "1d", 1, 8)
            median, = functions.aggregate(ctx, shifts, "median", 0)
            bands = functions.holtWintersConfidenceBands(ctx, data)
            aberration, = functions.holtWintersAberration(ctx, data)
            for j, t in enumerate(range(anchor, anchor + DAY, step)):
                if t not in grid or grid[t] < inputs["first"]:
                    continue
                centers.append(median[j])
                # Graphite also returns zero aberration without a forecast.
                # Require both bounds before counting this as a normal decision.
                ready = all(b[j] is not None and math.isfinite(b[j]) for b in bands)
                alarms.append(int(aberration[j] != 0) if ready else None)
    return centers, alarms


def predict(worker, inputs, method, aligned, multiplier=2):
    stack = dict(stack_params(method), alignToInterval=aligned)
    blocks, _ = replay(worker, inputs, (method, 7, multiplier), time_stack=stack)
    return unpack(inputs, blocks)[0], [x for block in blocks for x in block["pred"]]


def compare(name, before, after, labels):
    pairs = list(zip(before, after, labels, strict=True))
    if any(a is not None and b is None for a, b, _ in pairs):
        raise ValueError(f"Lost an existing decision on {name}")
    common = [(a, b, y) for a, b, y in pairs if a is not None]
    added = [(b, y) for a, b, y in pairs if a is None and b is not None]
    return dict(common=len(common), common_normal=sum(y == 0 for _, _, y in common),
                old_fp=sum(a == 1 and y == 0 for a, _, y in common),
                kept_set_fp=sum(b == 1 and y == 0 for _, b, y in common),
                normal_to_fp=common.count((0, 1, 0)), fp_to_normal=common.count((1, 0, 0)),
                added=len(added), added_normal=sum(y == 0 for _, y in added),
                added_fp=added.count((1, 0)), added_tp=added.count((1, 1)))


def check_centers(name, expected, actual):
    for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
        if a != b and (a is None or b is None or not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"Graphite median mismatch on {name} at {i}: {a} vs {b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--nab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="Requires a local Graphite installation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    functions = load_graphite() if args.native else None
    traffic = {p.stem for p in (args.nab / "data/realTraffic").glob("*.csv")}
    results, paired, injected = [], [], []
    groups = defaultdict(list)
    for name, inputs, labels in series(args.nab):
        first, step = inputs["first"], inputs["step_ms"]
        times = inputs["times"][first:]
        grid = slots(inputs)
        injected.extend(inject(args.worker, name, inputs, labels, aligned=True))
        last = [i - first for i in grid.values() if i >= first]
        methods = ("stack-median", "stack-calibrated", "stack-reduce")
        aligned = {m: predict(args.worker, inputs, m, True) for m in methods}
        check_reduction(name, aligned["stack-calibrated"], aligned["stack-reduce"])

        def record(group, method, flags, indices=None):
            idx = range(len(labels)) if indices is None else indices
            row = evaluate(flags, [labels[i] for i in idx], [times[i] for i in idx], step)
            groups[group, method].append(row)
            results.append(dict(config=method, **aggregate(group, name, [row])))
            return row

        original = {m: predict(args.worker, inputs, m, False) for m in methods}
        for method in methods:
            exact = original[method]
            if len({t % step for t in inputs["times"]}) == 1 and exact != aligned[method]:
                raise ValueError(f"Changed regular series {name}")
            before, after = exact[0], aligned[method][0]
            old = record("raw", method + "-exact", before)
            new = record("raw", method + "-utc", after)
            pair = compare(name, before, after, labels)
            paired.append(dict(config=method, source=name, **pair))
            if method == "stack-reduce" and (pair["kept_set_fp"] > pair["old_fp"] or new["hits"] < old["hits"]):
                raise ValueError(f"Common false positives increased or event hits fell on {name}")
            if (new["fp"] * (old["valid"] - old["tp"] - old["fn"]) >
                    old["fp"] * (new["valid"] - new["tp"] - new["fn"])):
                raise ValueError(f"FPR increased for {name} with {method}")

        # Sensitivity analysis on the full realTraffic family only. Keep
        # multiplier changes separate from the alignment-only comparison.
        if name in traffic:
            method = "stack-reduce"
            record("traffic", "exact-2", original[method][0])
            record("traffic", "utc-2", aligned[method][0])
            for multiplier in (2.5, 3, 3.5, 4):
                flags, centers = predict(args.worker, inputs, method, True, multiplier)
                if centers != aligned[method][1] or any((a is None) != (b is None)
                        for a, b in zip(aligned[method][0], flags, strict=True)):
                    raise ValueError(f"Interval multiplier changed the baseline or coverage on {name}")
                record("traffic", f"utc-{multiplier}", flags)

        if functions:
            centers, hw = native(functions, inputs, grid)
            check_centers(name, centers, [aligned["stack-median"][1][i] for i in last])
            # One measurement per slot for both engines. Compare on the intersection too.
            native_flags = {m: [aligned[m][0][i] for i in last] for m in methods}
            native_flags["graphite-hw"] = hw
            valid = [all(x is not None for x in p) for p in zip(*native_flags.values(), strict=True)]
            for method, flags in native_flags.items():
                record("last", method, flags, last)
                record("common", method, [x if v else None for x, v in zip(flags, valid, strict=True)], last)
    if len(groups["raw", "stack-reduce-utc"]) != 39 or len(groups["traffic", "utc-2"]) != 7:
        raise ValueError("Expected the complete 39-series external split including 7 traffic series")
    for (group, method), rows in groups.items():
        results.append(dict(config=method, **aggregate(group, "micro", rows)))
    for method in sorted({r["config"] for r in paired}):
        rows = [r for r in paired if r["config"] == method]
        counts = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("source", "config")}
        paired.append(dict(config=method, source="micro", **counts))
    for row in paired:
        row["added_fpr"] = ratio(row["added_fp"], row["added_normal"])
    write_csv(args.output / "metrics.csv", results)
    write_csv(args.output / "paired.csv", paired)
    write_csv(args.output / "injected.csv", injected)


if __name__ == "__main__":
    main()
