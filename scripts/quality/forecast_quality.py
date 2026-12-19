"""Replay Forecast on labeled windows and paired synthetic runs."""

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import forecast_errors
from metrics import labeled, ratio, runs

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "rsod/target/release/examples/forecast_quality"


def real_cases():
    for path in sorted((ROOT / "dataset/testdata").glob("real*/*_anom_curr_*.csv")):
        history = path.with_name(path.name.replace("anom_curr", "clean_hist"))
        with history.open() as f, path.open() as g:
            before, test = list(csv.DictReader(f)), list(csv.DictReader(g))
        times = [int(r["timestamp_ms"]) for r in before + test]
        values = [float(r["value"]) for r in before + test]
        labels = [int(r["is_anomaly"]) for r in test]
        step = times[len(before) + 1] - times[len(before)]
        yield "nab", path.stem.split("_curr_")[1], dict(
            times=times, values=values, first=len(before), step_ms=step, periods="24h,7d"
        ), labels


def synthetic_cases(seed):
    # Separate noise streams for three cycles. Each pair shares the identical
    # normal trajectory. Seven days of warmup precede 28 days of evaluation.
    day = 96
    first, n = 7 * day, 35 * day
    step = 900_000
    for hours, level in [(6, 4.), (24, 700.), (168, 110.)]:
        rng = random.Random(seed + hours)
        phase = rng.random() * math.tau
        clean = []
        for i in range(n):
            angle = math.tau * i / (hours * 4) + phase
            x = level * (1 + .28 * math.sin(angle) + .08 * math.cos(2 * angle) + rng.gauss(0, .025))
            clean.append(round(x) if level > 10 else x)
        inputs = dict(
            times=[1735689600000 + i * step for i in range(n)],
            step_ms=step, periods=f"{hours}h", first=first,
        )
        name = f"cycle-{hours}h"
        yield "clean", name, dict(inputs, values=clean), [0] * (n - first)
        changed, labels = clean.copy(), [0] * (n - first)
        for week, (length, factor) in enumerate([(1, 3.), (6, .25), (8, 1.5), (10, 0.)]):
            start = first + (7 * week + 3) * day + rng.randrange(day)
            for j in range(start, start + length):
                changed[j] *= factor
                labels[j - first] = 1
        yield "rare", name, dict(inputs, values=changed), labels


def summary(group, name, rows):
    keys = ("reviewed", "valid", "tp", "fp", "fn", "hits", "events", "false_starts")
    counts = {key: sum(r[key] for r in rows) for key in keys}
    n, tp, fp, fn = (counts[k] for k in ("valid", "tp", "fp", "fn"))
    tn = n - tp - fp - fn
    delays = sorted(v for r in rows for v in r["delays"])
    return dict(
        group=group, source=name, **counts, tn=tn,
        coverage=ratio(n, counts["reviewed"]),
        recall=ratio(tp, tp + fn),
        precision=ratio(tp, tp + fp),
        accuracy=ratio(tp + tn, n),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        fpr=ratio(fp, tn + fp),
        event_recall=ratio(counts["hits"], counts["events"]),
        p95_minutes=delays[math.ceil(.95 * len(delays)) - 1] if delays else None,
    )


def score(signals, labels, times, step_ms):
    m = labeled(signals, labels, step_ms / 60000)
    # Include elapsed time over any gaps. Use the end of the first alarm bin.
    m["delays"] = []
    for start, end in runs(labels):
        hit = next((i for i in range(start, end) if signals[i] == 1), None)
        if hit is not None:
            m["delays"].append((times[hit] - times[start] + step_ms) / 60000)
    return m


def measure(command, out, case):
    group, name, inputs, labels = case
    raw = json.dumps(inputs, allow_nan=False).encode()
    data = subprocess.run(command, input=raw, stdout=subprocess.PIPE, check=True).stdout
    blocks = list(map(json.loads, data.splitlines()))
    signals = []
    for block in blocks:
        if block["pos"] != len(signals) + inputs["first"]:
            raise ValueError(f"Misaligned forecast for {name}")
        signals.extend(block["s"])
    times = inputs["times"][inputs["first"]:]
    m = score(signals, labels, times, inputs["step_ms"])
    m["errors"] = forecast_errors.errors(inputs, blocks)
    m["intervals"] = forecast_errors.intervals(inputs, blocks, labels)
    output = dict(
        source=name, group=group, input_sha256=hashlib.sha256(raw).hexdigest(),
        labels=labels, blocks=blocks,
    )
    (out / f"{group}-{name}.json").write_text(json.dumps(output))
    return group, name, m


def failures(row):
    if row["valid"] != row["reviewed"] or not row["reviewed"]:
        yield "incomplete coverage"
    if row["fpr"] is None or row["fpr"] >= .05:
        yield "FPR must be below 5%"
    if row["group"] == "clean":
        return
    for key, minimum in (("recall", .50), ("precision", .65), ("event_recall", .90)):
        if row[key] is None or row[key] < minimum:
            yield f"{key} must reach {minimum:.0%}"
    if row["f1"] is None or row["f1"] <= .60:
        yield "F1 must exceed 60%"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", type=Path, help="Use a previously compiled replay executable")
    p.add_argument("--seed", type=int, action="append", help="Repeat for multiple synthetic runs")
    p.add_argument("--suite", choices=["all", "nab", "synthetic", "http"], default="all")
    p.add_argument("--conformal", action="store_true", help="Evaluate Conformal instead of Adaptive")
    p.add_argument("--filters", action="store_true", help="Adaptive with 1% tolerance and volatility scaling")
    p.add_argument("--fixed-lags", action="store_true", help="Disable automatic lag selection")
    p.add_argument("--nasa", type=Path, help="Optional NASA requests 5m CSV")
    p.add_argument("--check", action="store_true", help="Enforce group-level quality targets")
    args = p.parse_args()
    if args.filters and args.conformal:
        p.error("--filters requires Adaptive")
    seeds = args.seed or [872613, 872614, 872615]
    if len(set(seeds)) != len(seeds):
        p.error("Use distinct seeds")
    if not args.worker:
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "-p", "rsod-backend",
             "--example", "forecast_quality"],
            cwd=ROOT / "rsod", check=True,
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    if args.suite in ("all", "nab"):
        cases.extend(real_cases())
        if len(cases) != 8:
            raise ValueError("Expected the eight labeled Forecast fixtures")
    if args.suite in ("all", "synthetic"):
        for seed in seeds:
            for group, name, inputs, labels in synthetic_cases(seed):
                cases.append((group, f"{name}-{seed}", inputs, labels))
    if args.suite in ("all", "http"):
        cases.extend(forecast_errors.http_cases(ROOT, args.nasa))
    command = [args.worker or WORKER]
    if args.conformal:
        command.append("--conformal")
    if args.filters:
        command.append("--filters")
    if args.fixed_lags:
        command.append("--fixed-lags")
    (out / "run.json").write_text(json.dumps(
        dict(seeds=seeds, suite=args.suite, intervalMode="conformal" if args.conformal else "adaptive",
             autoLags=not args.fixed_lags, tolerancePct=1 if args.filters else 0, volatilityScaling=args.filters)
    ))
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda c: measure(command, out, c), cases))
    forecast_errors.report(out, results)
    forecast_errors.interval_report(out, results)
    errors = [f"{name} incomplete prediction coverage" for _, name, r in results
              if r["errors"]["scored"] != r["errors"]["points"]]
    results = [r for r in results if r[0] != "http"]
    rows = [summary(group, name, [r]) for group, name, r in results]
    for key in dict.fromkeys(g for g, _, _ in results):
        total = summary(key, "micro", [r for g, _, r in results if key == g])
        rows.append(total)
        print(total)
        errors.extend(f"{key} {msg}" for msg in failures(total))
    if rows:
        with (out / "metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if args.check and errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
