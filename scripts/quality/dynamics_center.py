"""Measure the baseline center independently of alert thresholds or band validity."""

import argparse
import csv
import json
import math
import statistics
import subprocess
from itertools import groupby
from pathlib import Path

from dynamics_eval import DAY, ROOT, WORKER, replay, write_csv


def fixtures():
    root = ROOT / "dataset/testdata"
    paths = sorted(root.glob("real*/*_clean_hist_*.csv")) + sorted(root.glob("artificialNoAnomaly/*.csv"))
    for path in paths:
        with path.open() as f:
            rows = list(csv.DictReader(f))
        real = "timestamp_ms" in rows[0]
        times = [int(r["timestamp_ms"]) if real else 1000 * int(r["timestamp_s"]) for r in rows]
        step = times[1] - times[0]
        if (any(int(r["is_anomaly"]) for r in rows) or DAY % step
                or any(b - a != step for a, b in zip(times, times[1:]))):
            raise ValueError(f"Expected regular clean observations in {path}")
        values = [float(r["value"]) for r in rows]
        # Reserve 7 complete UTC days when possible. For shorter series the
        # first day can be partial; missing slots remain unavailable.
        anchor = (times[0] + DAY - 1) // DAY * DAY + 7 * DAY
        if anchor > times[-1]:
            anchor = (times[0] // DAY + 1) * DAY
        first = max(next(i for i, t in enumerate(times) if t >= anchor), len(times) - 21 * DAY // step)
        name = path.stem.split("_hist_" if real else "_clean_")[1]
        yield name, dict(times=times, values=values, step_ms=step, first=first), values[first:]


def controls():
    # Each curve has a known noise-free center. Only past samples are perturbed.
    n = 288
    first = 28 * n
    times = [1735689600000 + i * 300_000 for i in range(first + n)]
    for name in ("pulse", "pulse_early", "smooth", "linear", "contaminated"):
        values = []
        for i in range(len(times)):
            minute = i % n * 5
            x = 100.
            if ((name == "pulse" and 560 <= minute < 580)
                    or (name == "pulse_early" and 540 <= minute < 560)):
                x = 1000.
            if name == "smooth":
                x += 40 * math.sin(math.tau * i / n)
            if name == "linear":
                x += 2 * i / n
            if name == "contaminated" and first - 7 * n <= i < first - 7 * n + 12:
                x = 1000.
            values.append(x)
        yield name, dict(times=times, values=values, step_ms=300_000, first=first), values[first:]


def aligned(inputs, period, days, reducer):
    # For each timestamp, look back by exact calendar days on the UTC grid.
    history = dict(zip(inputs["times"], inputs["values"], strict=True))
    for t in inputs["times"][inputs["first"]:]:
        samples = [history[t - k * DAY] for k in range(period, days + 1, period) if t - k * DAY in history]
        yield reducer(samples) if samples else None


def centers(inputs, days):
    for trend in ("none", "daily", "weekly"):
        for transition in ([15] if trend == "none" else [15, 0]):
            blocks, _ = replay(WORKER, inputs, (trend, days, 2), transition=transition)
            yield f"{trend}-{transition}m", [x for block in blocks for x in block["pred"]]
        if trend != "none":
            period = 1 if trend == "daily" else 7
            for fn in (statistics.mean, statistics.median):
                method = f"{trend}-slot-{fn.__name__}"
                stack = dict(timeShiftUnit=f"{period}d", timeShiftStart=1, timeShiftEnd=days // period + 1,
                             aggregate="average" if fn == statistics.mean else "median")
                blocks, _ = replay(WORKER, inputs, (trend, days, 2), time_stack=stack)
                pred = [x for block in blocks for x in block["pred"]]
                reference = aligned(inputs, period, days, fn)
                for i, (value, expected) in enumerate(zip(pred, reference, strict=True)):
                    if value != expected and (value is None or expected is None or
                                              not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)):
                        raise ValueError(f"{method} point {i} returned {value}, expected {expected}")
                yield method, pred


def metrics(actual, pred):
    pairs = [(y, p - y) for y, p in zip(actual, pred, strict=True) if p is not None]
    absolute = sorted(abs(e) for _, e in pairs)
    scale = sum(abs(y) for y, _ in pairs)
    n = len(pairs)
    return dict(points=len(actual), valid=n, coverage=n / len(actual),
                mae=statistics.mean(absolute) if n else None,
                rmse=math.sqrt(sum(e * e for _, e in pairs) / n) if n else None,
                wape=sum(absolute) / scale if scale else None,
                bias=statistics.mean(e for _, e in pairs) if n else None,
                p95_abs=absolute[math.ceil(.95 * n) - 1] if n else None,
                max_abs=max(absolute, default=None))


def hourly_metrics(times, actual, pred, step):
    # Compare the same predictions with a different target: complete UTC hour means.
    expected, fitted = [], []
    for _, group in groupby(range(len(times)), key=lambda i: times[i] // 3_600_000):
        indices = list(group)
        if len(indices) * step != 3_600_000:
            continue
        expected.append(statistics.mean(actual[i] for i in indices))
        values = [pred[i] for i in indices]
        fitted.append(None if None in values else statistics.mean(values))
    score = metrics(expected, fitted)
    return dict(hours=score["points"], valid_hours=score["valid"], hourly_wape=score["wape"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "rsod-backend",
                    "--example", "dynamics_eval"], cwd=ROOT / "rsod", check=True)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, inputs, actual in [*fixtures(), *controls()]:
        times = inputs["times"][inputs["first"]:]
        for days in (7, 28):
            if days == 28 and times[0] // DAY - 28 < (inputs["times"][0] + DAY - 1) // DAY:
                continue
            predictions = dict(centers(inputs, days))
            for method, pred in predictions.items():
                rows.append(dict(source=name, days=days, method=method, **metrics(actual, pred),
                                 **hourly_metrics(times, actual, pred, inputs["step_ms"])))
            (args.output / f"{name}-{days}d.json").write_text(json.dumps(
                dict(times=times, actual=actual, centers=predictions), allow_nan=False))
    write_csv(args.output / "center.csv", rows)


if __name__ == "__main__":
    main()
