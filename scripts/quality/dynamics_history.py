"""Paired, label-free timeStack experiments on contamination of daily history."""

import argparse
import math
import random
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from dynamics_eval import DAY, WORKER, write_csv
from dynamics_incidents import series
from dynamics_kpi import REDUCE, decisions, finals, measure, summarize
from metrics import ratio, runs

HOUR = DAY // 24
HOLDS = (7, 14)


@dataclass
class Result:
    flags: list
    center: list
    lo: list
    hi: list

    def skip(self, count):
        return Result(*(v[count:] for v in (self.flags, self.center, self.lo, self.hi)))


def score(worker, inputs):
    flags, blocks = decisions(worker, inputs, REDUCE)
    return Result(flags, *([v for b in blocks for v in b[k]] for k in ("pred", "lo", "hi")))


def clipped(values, offset, result):
    """Only the historical copy is modified. No recursive use of clipped predictions."""
    out = values.copy()
    for i, flag in enumerate(result.flags):
        if flag == 1:
            out[offset+i] = min(result.hi[i], max(result.lo[i], values[offset+i]))
    return out


def plan(times, values, step, offset, result, hold):
    """Choose an earlier daily snapshot solely from completed raw timeStack runs."""
    if step <= 0 or DAY % step:
        raise ValueError("Expected a positive step dividing a UTC day")
    if len(result.flags) != len(times)-offset or len(times) != len(values):
        raise ValueError("Misaligned observations and reference")
    # Duplicated slots get one vote from the final observation, just as in timeStack.
    counts = Counter()
    last = {}
    for i, t in enumerate(times):
        slot = t // step
        if i+1 < len(times) and times[i+1] // step == slot:
            continue
        day = t // DAY
        if not math.isfinite(values[i]):
            continue
        counts[day] += 1
        if i < offset or result.flags[i-offset] != 1:
            continue
        direction = 1 if values[i] > result.hi[i-offset] else -1
        last[slot] = direction

    # The first uninterrupted two-hour breach in a UTC day is evidence.
    # Require at least three observations even for coarse sources.
    minimum = max(3, math.ceil(2*HOUR/step))
    triggers = {}
    previous, sign, streak = -2, 0, 0
    for slot, direction in last.items():
        day = slot*step // DAY
        contiguous = slot == previous+1 and direction == sign and previous*step // DAY == day
        streak = streak+1 if contiguous else 1
        previous, sign = slot, direction
        if streak == minimum and all(counts[d] >= .75*(DAY//step) for d in range(day-7, day)):
            triggers.setdefault(day, direction)

    snapshots = {}
    for day in sorted(counts):
        # No trigger from the visible day may change its own history.
        for old in range(day-hold, day):
            if old in triggers:
                snapshots[day] = (day-old, triggers[old])
                break
    return snapshots


def combine(times, values, step, raw, frozen, snapshots):
    """Compare freezing vs only vetoing alarms on the return from a displacement."""
    full = Result(raw.flags.copy(), raw.center.copy(), raw.lo.copy(), raw.hi.copy())
    recovery, confirmed, onset = raw.flags.copy(), raw.flags.copy(), raw.flags.copy()
    required = max(3, math.ceil(HOUR/step))
    clean = 0
    previous = None
    valid_slot = False
    unavailable = []
    for i, t in enumerate(times):
        slot = t//step
        if slot != previous:
            if valid_slot and slot == previous+1 and times[i-1]//DAY == t//DAY:
                clean += 1
            else:
                clean = 0
            previous, valid_slot = slot, True
        snapshot = snapshots.get(t//DAY)
        valid_slot &= frozen.flags[i] == 0 and raw.flags[i] is not None
        if not snapshot or raw.flags[i] is None:
            continue
        if frozen.flags[i] is None:
            unavailable.append(i)
            continue
        full.flags[i], full.center[i] = frozen.flags[i], frozen.center[i]
        full.lo[i], full.hi[i] = frozen.lo[i], frozen.hi[i]
        # A preceding high regime can only veto a low alarm and vice versa.
        # Keep the current center. The frozen band's other side must also hold.
        if raw.flags[i] == 1 and frozen.flags[i] == 0:
            if snapshot[1] == 1 and values[i] < raw.lo[i]:
                recovery[i] = 0
            elif snapshot[1] == -1 and values[i] > raw.hi[i]:
                recovery[i] = 0
            if (recovery[i] == 0 and clean >= required
                    and (raw.lo[i] > frozen.hi[i] or raw.hi[i] < frozen.lo[i])):
                confirmed[i] = 0
            # Only withhold a prefix. Once an alert is displayed, never split
            # it. Across midnight fail open until an active raw run ends.
            if recovery[i] == 0 and clean >= required and onset[i-1] != 1:
                onset[i] = 0
    return full, dict(recovery=recovery, confirmed=confirmed, onset=onset), unavailable


def predict(worker, inputs):
    ts, xs, step, first = (inputs[k] for k in ("times", "values", "step_ms", "first"))
    # Include the hidden part of the first UTC day in the preceding-hour check.
    begin = bisect_left(ts, ts[first]//DAY*DAY)
    skip = first-begin
    inputs = dict(inputs, first=begin)
    start = bisect_left(ts, (ts[first]//DAY-max(HOLDS))*DAY)
    prior = score(worker, dict(inputs, first=start))
    raw = prior.skip(begin-start)
    clip = score(worker, dict(inputs, training_values=clipped(xs, start, prior)))
    variants = dict(reduce=raw, clip=clip)
    recovery, metadata = {}, {"reduce": (0, 0), "clip": (0, 0)}
    for hold in HOLDS:
        snapshots = plan(ts, xs, step, start, prior, hold)
        offsets = {d*DAY: shift for d, (shift, _) in snapshots.items() if d >= ts[first]//DAY}
        frozen = score(worker, dict(inputs, freeze_days=offsets)) if offsets else raw
        full, filters, unavailable = combine(ts[begin:], xs[begin:], step, raw, frozen, snapshots)
        variants[f"freeze{hold}"] = full
        for key, flags in filters.items():
            recovery[f"{key}{hold}"] = flags
        for key in ("freeze", *filters):
            metadata[f"{key}{hold}"] = len(offsets), sum(i >= skip for i in unavailable)
    for model in variants.values():
        if any((a is None) != (b is None) for a, b in zip(raw.flags, model.flags, strict=True)):
            raise ValueError("Changed availability")
    for flags in recovery.values():
        if any(a != b and (a, b) != (1, 0) for a, b in zip(raw.flags, flags, strict=True)):
            raise ValueError("New recovery signal")
    for hold in HOLDS:
        flags = recovery[f"onset{hold}"]
        if any(a == 1 and b == 0 and x == 1 for a, b, x in zip(flags, flags[1:], raw.flags[1:])):
            raise ValueError("Split an active alarm")
    if skip:
        variants = {name: result.skip(skip) for name, result in variants.items()}
        recovery = {name: flags[skip:] for name, flags in recovery.items()}
    return variants, recovery, metadata


def benchmark(worker, cases, nab):
    groups, rows = defaultdict(list), []
    for key, inputs, labels in cases:
        print(key, flush=True)
        times = inputs["times"][inputs["first"]:]
        variants, recovery, metadata = predict(worker, inputs)
        decisions_by_model = {name: r.flags for name, r in variants.items()}
        decisions_by_model.update(recovery)
        base = decisions_by_model["reduce"]
        for name, flags in decisions_by_model.items():
            metrics = measure(flags, labels, times, inputs["step_ms"], base,
                              event_ranges=runs(labels) if nab else None)
            metrics.update(removed_fp=sum(a == 1 and b == 0 and not y for a, b, y in zip(base, flags, labels)),
                           added_tp=sum(a == 0 and b == 1 and y for a, b, y in zip(base, flags, labels)),
                           removed_tp=sum(a == 1 and b == 0 and y for a, b, y in zip(base, flags, labels)))
            groups[name].append(metrics)
            days, fallback = metadata[name]
            rows.append(dict(**summarize(key, name, [metrics]), snapshot_days=days, fallback_points=fallback))
    totals = []
    for name, group in groups.items():
        counts = {f"more_{k}": sum(a[k] > b[k] for a, b in zip(group, groups["reduce"]))
                  for k in ("fp", "false_starts", "false_runs")}
        totals.append(dict(**summarize("micro", name, group), **counts))
    return rows, totals


def real(worker, root, nab, output):
    kpis = ((name, data, labels) for name, data, labels, _ in finals(root))
    for name, cases in (("kpi", kpis), ("nab", series(nab))):
        rows, totals = benchmark(worker, cases, name == "nab")
        write_csv(output / f"{name}-series.csv", rows)
        write_csv(output / f"{name}-summary.csv", totals)


def synthetic(worker):
    """Keep timestamps, noise and seasonality identical in the paired trajectories."""
    rows = []
    for minutes in (1, 5):
        step = minutes*60000
        n = DAY//step
        first = 16*n
        for seed in range(4):
            rng = random.Random(283700+seed)
            normal = [100+10*math.sin(math.tau*i/n)+rng.gauss(0, 1) for i in range(first+17*n)]
            inputs = dict(times=[i*step for i in range(len(normal))], values=normal, first=first, step_ms=step)
            clean = score(worker, inputs)
            for magnitude in (6, 12):
                shift = magnitude if seed % 2 else -magnitude
                for case, length in (("spike", 1), ("6h", n//4), ("9d", 9*n)):
                    stop = first+length+8*n
                    values = normal[:stop]
                    for i in range(first, first+length):
                        values[i] += shift
                    changed = dict(inputs, times=inputs["times"][:stop], values=values)
                    variants, filters, _ = predict(worker, changed)
                    for name, flags in [(k, v.flags) for k, v in variants.items()] + list(filters.items()):
                        result = variants.get(name, variants["reduce"])
                        if None in flags:
                            raise ValueError("Expected full coverage on dense synthetic inputs")
                        # First score the displaced period. Then score eight days of
                        # recovery, including the first full day outside a 7d window.
                        for phase, a, b in (("shift", 0, length), ("return", length, length+8*n)):
                            for day, start in enumerate(range(a, b, n), 1):
                                end = min(start+n, b)
                                ix = range(start, end)
                                alerts = sum(flags[start:end])
                                delta = [abs(result.center[i]-clean.center[i]) for i in ix]
                                width = [(result.hi[i]-result.lo[i])/(clean.hi[i]-clean.lo[i]) for i in ix]
                                rows.append(dict(case=case, minutes=minutes, seed=seed, shift=shift, mode=name,
                                                 phase=phase, day=day, points=end-start, alerts=alerts,
                                                 clean_alerts=sum(clean.flags[start:end]),
                                                 new_vs_clean=sum(flags[i] and not clean.flags[i] for i in ix),
                                                 median_center_delta=round(median(delta), 6),
                                                 median_width_ratio=round(median(width), 6),
                                                 max_center_delta=round(max(delta), 6),
                                                 max_width_ratio=round(max(width), 6)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--finals", required=True, type=Path)
    parser.add_argument("--nab", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    real(args.worker, args.finals, args.nab, args.output)
    write_csv(args.output / "paired.csv", synthetic(args.worker))


if __name__ == "__main__":
    main()
