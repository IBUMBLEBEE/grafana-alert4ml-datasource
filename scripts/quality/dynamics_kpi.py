"""Evaluate timeStack on the 2018 AIOps finals. No labels enter the detector or gates."""

import argparse
import csv
import hashlib
import io
import math
import statistics
import zipfile
from collections import defaultdict, deque
from itertools import groupby, pairwise
from pathlib import Path

from dynamics_eval import DAY, WORKER, replay, stack_params, unpack, write_csv
from metrics import ratio

REDUCE = dict(stack_params("stack-reduce"), alignToInterval=True)
CONFIRM = dict(REDUCE, confirmBias=True)


def gate(flags, distances, times, step, method):
    """Causal suffix of each raw breach run. Keep the suffix until recovery."""
    if method not in ("pair", "extreme", "support"):
        raise ValueError(method)
    result = []
    previous = None
    for i, (flag, distance, t) in enumerate(zip(flags, distances, times, strict=True)):
        adjacent = i and t // step == times[i-1] // step + 1
        if not adjacent:
            previous = None
        if flag == 1:
            # A previous accepted alarm remains active even if direction changes.
            active = adjacent and result[-1] == 1
            strong = method != "pair" and abs(distance) >= 2
            cutoff = .5 if method == "support" else 1
            backed = (previous is not None and abs(previous) > cutoff
                      and (previous > 0) == (distance > 0))
            result.append(int(active or strong or backed))
        else:
            result.append(flag)
        previous = distance if flag is not None else None
    return result


def distance(x, center, lo, hi):
    if None in (center, lo, hi):
        return None
    if x == center:
        return 0.
    width = hi - center if x > center else center - lo
    return (x - center) / width if width > 0 else math.copysign(math.inf, x - center)


def spans(bits, times, step):
    """Split at missing slots, including gaps inside labeled incidents."""
    start = None
    for i, bit in enumerate(bits):
        if start is not None and (not bit or times[i] // step != times[i-1] // step + 1):
            yield start, i
            start = None
        if bit and start is None:
            start = i
    if start is not None:
        yield start, len(bits)


def measure(flags, labels, times, step, base, *, event_ranges=None):
    if len(flags) != len(labels) or len(flags) != len(times) or len(flags) != len(base):
        raise ValueError("Inconsistent sample counts")
    valid = len(flags) - flags.count(None)
    tp = sum(s == 1 and y for s, y in zip(flags, labels))
    fp = flags.count(1) - tp
    normal = sum(s is not None and not y for s, y in zip(flags, labels))
    # NAB windows may span missing samples. The KPI task uses contiguous slots.
    events = list(spans(labels, times, step) if event_ranges is None else event_ranges)
    alarms = list(spans(flags, times, step))
    delays, hits, sizes = [], [0]*3, [0]*3
    lost = later = gained = 0
    for a, b in events:
        group = 0 if b-a == 1 else 1 if b-a < 10 else 2
        sizes[group] += 1
        first = next((i for i in range(a, b) if flags[i] == 1), None)
        old = next((i for i in range(a, b) if base[i] == 1), None)
        lost += int(first is None and old is not None)
        gained += int(first is not None and old is None)
        if first is not None:
            hits[group] += 1
            later += int(old is not None and first > old)
            delays.append((times[first] - times[a]) / 60000)
    false = [(a, b) for a, b in alarms if not any(labels[a:b])]
    return dict(points=len(labels), valid=valid, normal=normal, positives=sum(labels),
                tp=tp, fp=fp, alarms=len(alarms), false_runs=len(false),
                false_starts=sum(not labels[a] for a, _ in alarms),
                isolated_false=sum(b-a == 1 for a, b in false),
                events=len(events), hits=len(delays), within5=sum(d <= 5 for d in delays),
                single=sizes[0], single_hits=hits[0], short=sizes[1], short_hits=hits[1],
                long=sizes[2], long_hits=hits[2], lost=lost, gained=gained, later=later,
                new_fp=sum(a != 1 and b == 1 and not y for a, b, y in zip(base, flags, labels)),
                delays=delays)


def summarize(source, mode, rows):
    r = {k: sum(row[k] for row in rows) for k in rows[0] if k != "delays"}
    delays = sorted(d for row in rows for d in row["delays"])
    return dict(source=source, mode=mode, **r, coverage=ratio(r["valid"], r["points"]),
                precision=ratio(r["tp"], r["tp"]+r["fp"]), recall_all=ratio(r["tp"], r["positives"]),
                fpr=ratio(r["fp"], r["normal"]), event_recall=ratio(r["hits"], r["events"]),
                p95_minutes=delays[math.ceil(.95*len(delays))-1] if delays else None)


def read_member(root, name, digest):
    archive = (root / (name + ".zip")).read_bytes()
    if hashlib.sha256(archive).hexdigest() != digest:
        raise ValueError(f"Unexpected 2018 finals archive for {name}")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        return io.BytesIO(z.read(name))


def kpi_ids(data):
    # Read the fixed pandas UUID column as data, without unpickling objects.
    from pickletools import genops
    from uuid import UUID
    memo, ids = 0, {}
    for op, value, _ in genops(data):
        if op.name == "MEMOIZE":
            memo += 1
        elif op.name == "NEWOBJ":
            slot = memo
        elif op.name == "LONG1":
            ids[slot] = str(UUID(int=value))
            yield ids[slot]
        elif op.name == "BINGET" and value in ids:
            yield ids[value]


def finals(root, history_days=23):
    import h5py
    history = defaultdict(deque)
    train = read_member(root, "phase2_train.csv", "5611dec5c912353427ac28f6c6481126a485b1229d0ca9692dc3462aa9116081")
    for t, x, y, key in training_rows(train):
        q = history[key]
        t = int(t)*1000
        if q and q[-1][0] >= t:
            raise ValueError(f"Unordered training set for {key}")
        q.append((t, float(x), int(y)))
        while q[0][0] < t - history_days*DAY:
            q.popleft()
    test = read_member(root, "phase2_ground_truth.hdf", "308b0e58555ccdc71d852aa53d15be8f24d415fef599136763e3df3849e29bd2")
    with h5py.File(test, "r") as f:
        table = f["data"]
        if list(table["block1_items"]) != [b"timestamp", b"label"]:
            raise ValueError("Unexpected timestamp/label layout")
        start, seen = 0, set()
        for key, ids in groupby(kpi_ids(bytes(table["block2_values"][0]))):
            if key in seen or key not in history:
                raise ValueError(f"Unmatched KPI {key}")
            seen.add(key)
            end = start + sum(1 for _ in ids)
            ts, ys = table["block1_values"][start:end].T
            xs = table["block0_values"][start:end, 0]
            prior = history[key]
            step = statistics.mode(b[0]-a[0] for a, b in pairwise(prior))
            times = [p[0] for p in prior] + (ts*1000).tolist()
            values = [p[1] for p in prior] + xs.tolist()
            if DAY % step or any(b <= a for a, b in zip(times, times[1:])) or not set(ys) <= {0, 1}:
                raise ValueError(f"Invalid cadence, split or labels for {key}")
            yield key, dict(times=times, values=values, first=len(prior), step_ms=step), ys.tolist(), [p[2] for p in prior]
            start = end
        if start != len(table["axis1"]) or seen != set(history) or len(seen) != 29:
            raise ValueError("Incomplete finals split")


def training_rows(data):
    rows = csv.reader(io.TextIOWrapper(data))
    if next(rows) != ["timestamp", "value", "label", "KPI ID"]:
        raise ValueError("Unexpected training layout")
    return (row for row in rows if row)


def decisions(worker, inputs, stack):
    blocks, _ = replay(worker, inputs, ("stack", 7, 2), time_stack=stack)
    return unpack(inputs, blocks)[0], blocks


def five_minutes(inputs, labels, flags):
    """Use the same UTC buckets for the raw decisions and the simulated archive."""
    if inputs["step_ms"] != 60000:
        raise ValueError("Expected one-minute samples")
    ts, xs, first = inputs["times"], inputs["values"], inputs["first"]
    times, values, truth, raw = [], [], [], []
    for bucket, indices in groupby(range(len(ts)), lambda i: ts[i] // 300000):
        ix = list(indices)
        if len({ts[i] // 60000 for i in ix}) != 5 or len(ix) != 5 or ix[0] < first <= ix[-1]:
            continue
        times.append(bucket*300000)
        values.append(sum(xs[i] for i in ix)/5)
        if ix[0] >= first:
            truth.append(max(labels[i-first] for i in ix))
            signals = flags[ix[0]-first:ix[-1]-first+1]
            raw.append(None if None in signals else max(signals))
    return dict(times=times, values=values, first=len(times)-len(raw), step_ms=300000), truth, raw


def resolution(worker, inputs, labels, flags):
    archived, truth, raw = five_minutes(inputs, labels, flags)
    coarse, _ = decisions(worker, archived, CONFIRM)
    rows = [(a, b, y) for a, b, y in zip(raw, coarse, truth, strict=True) if None not in (a, b)]
    return dict(complete=len(raw), common=len(rows), normal=sum(not y for _, _, y in rows),
                positives=sum(y for _, _, y in rows),
                raw_tp=sum(a and y for a, _, y in rows), coarse_tp=sum(b and y for _, b, y in rows),
                raw_fp=sum(a and not y for a, _, y in rows), coarse_fp=sum(b and not y for _, b, y in rows),
                new_fp=rows.count((0, 1, 0)), removed_fp=rows.count((1, 0, 0)),
                new_tp=rows.count((0, 1, 1)), removed_tp=rows.count((1, 0, 1)))


def analyze(worker, inputs, labels):
    step = inputs["step_ms"]
    first = inputs["first"]
    # Warm up the offline gate on preceding observations before scoring the test set.
    prefix = max(0, first - DAY // step)
    expanded = dict(inputs, first=prefix)
    times = inputs["times"][prefix:]
    values = inputs["values"][prefix:]
    offset = first - prefix
    raw, blocks = decisions(worker, expanded, CONFIRM)
    reference = raw[offset:]
    for mode, stack in [("default", {}), ("reduce", REDUCE)]:
        flags, _ = decisions(worker, inputs, stack)
        yield mode, measure(flags, labels, times[offset:], step, reference), flags
    limits = (row for b in blocks for row in zip(b["pred"], b["lo"], b["hi"], strict=True))
    distances = [distance(x, *bounds) for x, bounds in zip(values, limits, strict=True)]
    for mode in ("confirm", "pair", "extreme", "support"):
        flags = raw if mode == "confirm" else gate(raw, distances, times, step, mode)
        if any(a != b and (a, b) != (1, 0) for a, b in zip(raw, flags, strict=True)):
            raise ValueError("New signal or changed coverage")
        yield mode, measure(flags[offset:], labels, times[offset:], step, reference), flags[offset:]


def historical_precision(worker, inputs, train_labels):
    """Use only historical samples. The final fourteen days are scored after warmup."""
    from bisect import bisect_right
    stop = inputs["first"]
    times = inputs["times"][:stop]
    first = bisect_right(times, times[-1] - 14*DAY)
    if len(train_labels) != stop or times[first]-times[0] < 8*DAY:
        raise ValueError("Insufficient historical labels or warmup")
    past = dict(times=times, values=inputs["values"][:stop], first=first, step_ms=inputs["step_ms"])
    flags, _ = decisions(worker, past, REDUCE)
    tp = sum(s == 1 and y for s, y in zip(flags, train_labels[first:], strict=True))
    alerts = flags.count(1)
    return dict(history_tp=tp, history_alerts=alerts, history_precision=ratio(tp, alerts),
                passes=int(alerts >= 20 and 2*tp >= alerts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finals", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    rows, paired, history = [], [], []
    for name, inputs, labels, train_labels in finals(args.finals):
        print(name, inputs["step_ms"], len(labels), flush=True)
        check = historical_precision(args.worker, inputs, train_labels)
        for method, row, flags in analyze(args.worker, inputs, labels):
            groups["micro", method].append(row)
            groups[str(inputs["step_ms"]), method].append(row)
            rows.append(dict(step_ms=inputs["step_ms"], **summarize(name, method, [row])))
            if method == "reduce":
                history.append(dict(source=name, **check, test_precision=rows[-1]["precision"],
                                    test_events=row["events"], test_hits=row["hits"], test_fp=row["fp"]))
                groups["pass" if check["passes"] else "review", method].append(row)
            if method == "confirm" and inputs["step_ms"] == 60000:
                paired.append(dict(source=name, **resolution(args.worker, inputs, labels, flags)))
    write_csv(args.output / "series.csv", rows)
    write_csv(args.output / "history.csv", history)
    write_csv(args.output / "summary.csv", [summarize(k, m, g) for (k, m), g in groups.items()])
    total = {k: sum(r[k] for r in paired) for k in paired[0] if k != "source"}
    write_csv(args.output / "resolution.csv", [*paired, dict(source="micro", **total)])


if __name__ == "__main__":
    main()
