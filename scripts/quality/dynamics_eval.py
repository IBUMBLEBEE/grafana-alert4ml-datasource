"""Replay the Grafana Dynamics engine and time repeated single-day evaluations."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

from forecast_errors import errors, http_cases
from forecast_quality import ROOT, real_cases, score, summary, synthetic_cases
from metrics import ratio, runs

WORKER = ROOT / "rsod/target/release/examples/dynamics_eval"
SEEDS = (872613, 872614, 872615)
# Keep Monthly separate from the common-point comparison: a short history
# cannot usually supply a previous observation on the same day of the month.
CONFIGS = (("weekly", 7, 2), ("daily", 7, 2), ("weekly", 28, 2), ("daily", 28, 2),
           ("weekly", 7, 3), ("daily", 7, 3), ("none", 7, 2), ("monthly", 7, 2))
STACK_CONFIGS = (("daily", 7, 2), ("stack-median", 7, 2), ("stack-average", 7, 2),
                 ("stack-calibrated", 7, 2), ("stack-events", 7, 2), ("stack-breakout", 7, 2))
DAY = 86_400_000


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay(worker, inputs, config, threads=1, rounds=0, transition=15, time_stack=None):
    trend, days, sigma = config
    params = dict(trend=trend, stdDevMultiplier=sigma, transitionMinutes=transition)
    if time_stack is not None:
        params = dict(timeStack=time_stack, stdDevMultiplier=sigma)
    data = dict(inputs, params=params, history_days=days, rounds=rounds)
    data.pop("periods", None)
    raw = json.dumps(data, allow_nan=False).encode()
    result = subprocess.run([worker], input=raw, stdout=subprocess.PIPE, check=True,
                            env=dict(os.environ, POLARS_MAX_THREADS=str(threads)))
    return [json.loads(line) for line in result.stdout.splitlines()], hashlib.sha256(raw).hexdigest()


def unpack(inputs, blocks):
    signals = []
    zero_width = 0
    for block in blocks:
        n = len(block["s"])
        if (not n or block["pos"] != inputs["first"] + len(signals)
                or any(len(block[k]) != n for k in ("lo", "pred", "hi"))):
            raise ValueError("Misaligned Dynamics output")
        signals.extend(block["s"])
        zero_width += sum(s is not None and a == b for s, a, b in zip(block["s"], block["lo"], block["hi"]))
    if len(signals) + inputs["first"] != len(inputs["times"]):
        raise ValueError("Incomplete Dynamics output")
    return signals, zero_width


def evaluate(signals, labels, times, step_ms):
    row = score(signals, labels, times, step_ms)
    row["positives"] = sum(labels)
    # A signal already high throughout an event is not a new alert.
    row["new_hits"] = sum(
        any(i > 0 and signals[i - 1] == 0 and signals[i] == 1
            and times[i] - times[i - 1] == step_ms for i in range(a, b))
        for a, b in runs(labels)
    )
    return row


def aggregate(group, name, rows):
    total = summary(group, name, rows)
    positives = sum(r["positives"] for r in rows)
    total.update(new_hits=sum(r["new_hits"] for r in rows),
                 unscored_positive=positives - total["tp"] - total["fn"],
                 recall_all=ratio(total["tp"], positives))
    return total


def common_points(sequences):
    return [all(s is not None for s in point) for point in zip(*sequences, strict=True)]


def clean_history():
    for path in sorted((ROOT / "dataset/testdata/realKnownCause").glob("*_clean_hist_*.csv")):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        times = [int(r["timestamp_ms"]) for r in rows]
        step = times[1] - times[0]
        first = len(times) - 21 * DAY // step
        labels = [int(r["is_anomaly"]) for r in rows[first:]]
        if first <= 0 or any(labels) or any(b - a != step for a, b in zip(times, times[1:])):
            raise ValueError(f"Expected 21 continuous normal days in {path}")
        yield "nab_clean", path.stem.split("_hist_")[1], dict(
            times=times, values=[float(r["value"]) for r in rows], first=first, step_ms=step
        ), labels


def check_breakout(name, labels, previous, candidate):
    """A new true positive must never hide a regression on another point."""
    for i, (label, before, after) in enumerate(zip(labels, previous, candidate, strict=True)):
        if before != after and (label, before, after) != (1, 0, 1):
            raise ValueError(f"Unexpected breakout decision on {name} at point {i}")


def check_event_quality(rows):
    """Protect each real series and aggregate simulations against residual-only regressions."""
    calibrated = {(r["group"], r["source"]): r for r in rows if r["config"].startswith("stack-calibrated")}
    for row in rows:
        if not row["config"].startswith("stack-events"):
            continue
        key = row["group"], row["source"]
        if key[0] in ("clean", "rare") and key[1] not in ("all", "micro"):
            continue
        ref = calibrated[key]
        if (row["valid"] != ref["valid"] or row["fp"] > ref["fp"]
                or row["false_starts"] > ref["false_starts"]):
            raise ValueError(f"Event handling increased false alarms or changed coverage on {key}")
        if row["hits"] < ref["hits"] or row["new_hits"] < ref["new_hits"]:
            raise ValueError(f"Event handling lost an event on {key}")
        if key == ("nab", "micro") and row["tp"] < ref["tp"]:
            raise ValueError("Event handling reduced aggregate NAB recall")


def check_stack_quality(rows):
    """Regression checks on the repository's fixed fixtures, independent of F1."""
    check_event_quality(rows)
    daily = {(r["group"], r["source"]): r for r in rows if r["config"] == "daily-7d-2sd"}
    for r in rows:
        if not r["config"].startswith("stack-"):
            continue
        group, source = r["group"], r["source"]
        if group not in ("nab", "nab_common", "nab_clean") and source != "micro":
            continue
        old = daily[group, source]
        # A lower FPR from dropping decisions must not pass the replay.
        if source == "micro":
            # Eighteen normal RDS points have only one matching shift.
            minimum = old["reviewed"] - (18 if group in ("nab", "nab_common") else 0)
            if r["valid"] < minimum or r["unscored_positive"]:
                raise ValueError(f"Lost decision coverage for {r['config']} on {group}")
        if r["fpr"] is None or r["fpr"] > old["fpr"] or r["false_starts"] > old["false_starts"]:
            raise ValueError(f"False positive regression for {r['config']} on {group}/{source}")
        if group == "nab" and (r["new_hits"] < old["new_hits"] or r["hits"] < old["hits"]):
            raise ValueError(f"Lost event for {r['config']} on {source}")
        if group == "nab" and source == "micro" and r["tp"] < old["tp"]:
            raise ValueError(f"Lost overall recall for {r['config']} on {group}")


def validate_seeds(worker, out, seeds, filename):
    """Separate seeds for the same simulator, with no changes to the fitted parameters."""
    stats = defaultdict(list)
    for seed in seeds:
        for group, name, inputs, labels in synthetic_cases(seed):
            times = inputs["times"][inputs["first"]:]
            previous = None
            for config in STACK_CONFIGS:
                if config[0] == "stack-average":
                    continue
                trend = config[0]
                blocks, _ = replay(worker, inputs, config, time_stack=stack_params(trend))
                signals, _ = unpack(inputs, blocks)
                if trend == "stack-events":
                    previous = signals
                elif trend == "stack-breakout":
                    check_breakout(f"{name}/{group}/{seed}", labels, previous, signals)
                row = evaluate(signals, labels, times, inputs["step_ms"])
                for source in (name, "all"):
                    stats[group, source, trend].append(row)
    rows = [dict(config=trend, **aggregate(group, source, samples))
            for (group, source, trend), samples in sorted(stats.items())]
    write_csv(out / filename, rows)
    check_event_quality(rows)


def quality(worker, out, configs=CONFIGS):
    cases = list(real_cases())
    if len(cases) != 8:
        raise ValueError("Expected eight NAB fixtures")
    cases.extend(clean_history())
    for seed in SEEDS:
        for g, name, inputs, labels in synthetic_cases(seed):
            cases.append((g, f"{name}-{seed}", inputs, labels))
    cases.extend(http_cases(ROOT))
    results, predictions, delays = [], [], []
    by_group = defaultdict(list)
    for group, name, inputs, labels in cases:
        times = inputs["times"][inputs["first"]:]
        decisions = {}
        stack_outputs = {}
        for config in configs:
            trend, days, sigma = config
            key = f"{trend}-{days}d-{sigma}sd"
            blocks, digest = replay(worker, inputs, config, time_stack=stack_params(trend))
            signals, zero_width = unpack(inputs, blocks)
            if trend in ("stack-median", "stack-calibrated", "stack-events", "stack-breakout"):
                stack_outputs[trend] = ([p for block in blocks for p in block["pred"]], signals)
            decisions[key] = signals
            fit = errors(inputs, blocks)
            predictions.append(dict(config=key, group=group, source=name, **fit,
                                    coverage=ratio(fit["scored"], fit["points"]),
                                    alerts=signals.count(1), zero_width=zero_width))
            (out / f"{key}-{group}-{name}.json").write_text(json.dumps(dict(
                input_sha256=digest, times=times, labels=labels, blocks=blocks)))
        if "stack-calibrated" in stack_outputs:
            original, reference = stack_outputs["stack-median"]
            calibrated, result = stack_outputs["stack-calibrated"]
            if calibrated != original:
                raise ValueError(f"Calibration changed the center on {name}")
            for a, b in zip(reference, result, strict=True):
                if (a is None) != (b is None) or (a == 0 and b == 1):
                    raise ValueError(f"Calibration lost coverage or added alarms on {name}")
        if "stack-events" in stack_outputs:
            centers, events = stack_outputs["stack-events"]
            original, reference = stack_outputs["stack-median"]
            if centers != original or any((a is None) != (b is None) for a, b in zip(events, reference, strict=True)):
                raise ValueError(f"Event handling changed center or decision availability on {name}")
        if group == "http":
            continue
        if "stack-breakout" in stack_outputs:
            centers, candidate = stack_outputs["stack-breakout"]
            original, previous = stack_outputs["stack-events"]
            if centers != original:
                raise ValueError(f"Early breakout changed center on {name}")
            check_breakout(name, labels, previous, candidate)
            if group == "nab":
                for start, end in runs(labels):
                    entry = dict(source=name, start_ms=times[start], points=end-start)
                    for method, flags in (("events", previous), ("breakout", candidate)):
                        hit = next((i for i in range(start, end) if flags[i] == 1), None)
                        entry[f"{method}_minutes"] = (None if hit is None else
                            (times[hit] - times[start] + inputs["step_ms"]) / 60000)
                        entry[f"{method}_tp"] = flags[start:end].count(1)
                    delays.append(entry)
        mask = common_points([s for key, s in decisions.items() if not key.startswith("monthly-")])
        for key, signals in decisions.items():
            row = evaluate(signals, labels, times, inputs["step_ms"])
            results.append(dict(config=key, **aggregate(group, name, [row])))
            by_group[key, group].append(row)
            if group == "nab" and not key.startswith("monthly-"):
                # Preserve event boundaries and elapsed times across unavailable points.
                shared = evaluate([s if ok else None for s, ok in zip(signals, mask)], labels,
                                  times, inputs["step_ms"])
                by_group[key, "nab_common"].append(shared)
    for (key, group), rows in by_group.items():
        results.append(dict(config=key, **aggregate(group, "micro", rows)))
    write_csv(out / "metrics.csv", results)
    write_csv(out / "predictions.csv", predictions)
    if configs == STACK_CONFIGS:
        write_csv(out / "delays.csv", delays)
        check_stack_quality(results)
        validate_seeds(worker, out, range(911000, 911020), "validation.csv")
        validate_seeds(worker, out, range(911100, 911120), "holdout.csv")
        check_level_changes(worker)
        check_moderate_shifts(worker, out)
        check_correlated_noise(worker, out)


def check_level_changes(worker):
    """Replay a ten-hour change across UTC midnight and then an extra spike and drop."""
    rng = random.Random(46)
    first = 7 * 288
    prefix = 20 * 12
    history = [10 + rng.uniform(-.25, .25) for _ in range(first + prefix)]
    for kind, level in (("increase", 20), ("drop", 2), ("freeze", 20)):
        changed = [level if kind == "freeze" else level + rng.uniform(-.2, .2) for _ in range(120)]
        values = history + changed + [40, 0]
        inputs = dict(first=first, step_ms=300000, times=[i * 300000 for i in range(len(values))], values=values)

        expected = [1] * 72 + [0] * 48 + [1, 1] if kind == "increase" else [1] * 122
        for trend in ("stack-events", "stack-breakout"):
            blocks, _ = replay(worker, inputs, (trend, 7, 2), time_stack=stack_params(trend))
            actual = unpack(inputs, blocks)[0][prefix:]
            if actual != expected:
                raise ValueError(f"Unexpected alert runs for {trend}/{kind}: {list(runs(actual))}")


def compare_event_modes(worker, inputs, labels, name):
    times = inputs["times"][inputs["first"]:]
    decisions = {}
    for trend in ("stack-events", "stack-breakout"):
        blocks, _ = replay(worker, inputs, (trend, 7, 2), time_stack=stack_params(trend))
        decisions[trend], _ = unpack(inputs, blocks)
    check_breakout(name, labels, decisions["stack-events"], decisions["stack-breakout"])
    return {key: evaluate(flags, labels, times, inputs["step_ms"]) for key, flags in decisions.items()}


def correlated_cases(minutes_list=(60, 30, 15), seeds=40, offset=0, correlations=(0, .5, .8)):
    """Normal traffic with autocorrelated residuals and a daily cycle."""
    for minutes in minutes_list:
        n = 1440 // minutes
        step = minutes * 60_000
        times = [i * step for i in range(n * 35)]
        for level, amplitude, start in [(100, 10, 932000), (10, 1, 932100), (10, 5, 932200)]:
            for rho in correlations:
                name = f"{minutes}m-level{level}-amplitude{amplitude}-rho{rho}"
                for seed in range(start + offset, start + offset + seeds):
                    rng = random.Random(seed)
                    noise = rng.gauss(0, 1)
                    values = []
                    for i in range(len(times)):
                        noise = rho * noise + math.sqrt(1 - rho**2) * rng.gauss(0, 1)
                        values.append(level + amplitude * math.sin(math.tau * i / n) + noise)
                    inputs = dict(times=times, step_ms=step, first=7*n, values=values)
                    yield name, seed, inputs, [0] * (28*n)


def check_correlated_noise(worker, out):
    """All observations are normal. Compare decisions point by point, including missing values."""
    stats = defaultdict(list)
    for name, seed, inputs, labels in correlated_cases():
        pair = compare_event_modes(worker, inputs, labels, f"{name}/{seed}")
        for trend, row in pair.items():
            stats[name, trend].append(row)
    results = [dict(config=trend, **aggregate("correlated", name, rows))
               for (name, trend), rows in stats.items()]
    write_csv(out / "correlated.csv", results)


def moderate_cases(seeds=range(931000, 931060)):
    """Twelve-hour shifts of 2.5 noise standard deviations, alternating up and down."""
    for minutes in (5, 15, 30, 60):
        step = minutes * 60_000
        n = DAY // step
        first = 7 * n
        times = [i * step for i in range(8 * n)]
        for level, amplitude in [(100, 10), (10, 5)]:
            name = f"{minutes}m-level{level}-amplitude{amplitude}"
            for seed in seeds:
                rng = random.Random(seed)
                values = [level + amplitude * math.sin(math.tau * i / n) + rng.gauss(0, 1) for i in range(8 * n)]
                offset = rng.randrange(n // 2)
                labels = [int(offset <= i < offset + n // 2) for i in range(n)]
                for i in range(offset, offset + n // 2):
                    values[first + i] += 2.5 if seed % 2 else -2.5
                inputs = dict(times=times, step_ms=step, first=first, values=values)
                yield name, seed, inputs, labels


def check_moderate_shifts(worker, out):
    stats = defaultdict(list)
    for name, seed, inputs, labels in moderate_cases():
        for trend, row in compare_event_modes(worker, inputs, labels, f"{name}/{seed}").items():
            stats[name, trend].append(row)
    results = [dict(config=trend, **aggregate("shift", name, rows))
               for (name, trend), rows in stats.items()]
    write_csv(out / "shifts.csv", results)


def workload(step_seconds, days):
    step_ms = step_seconds * 1000
    n = DAY // step_ms
    rng = random.Random(42)
    # Integer counts keep parallel sums exact, including sum of squares.
    values = [round(700 + 180 * math.sin(math.tau * i / n) + rng.gauss(0, 20))
              for i in range(n * (days + 1))]
    values[-5:] = [1500] * 5
    times = [1735689600000 + (i - days * n) * step_ms for i in range(len(values))]
    return dict(times=times, values=values, first=days * n, step_ms=step_ms)


def stack_params(trend):
    if trend == "stack-guard":
        return dict(residualCoverage=.98, adaptHighLevel=True, reduceOnly=True,
                    historyGuard=dict(min=0, max=1200, reserveShifts=7))
    if trend == "stack-reduce":
        return dict(residualCoverage=.98, adaptHighLevel=True, reduceOnly=True)
    if trend == "stack-breakout":
        return dict(residualCoverage=.98, adaptHighLevel=True, earlyBreakout=True)
    if trend == "stack-events":
        return dict(residualCoverage=.98, adaptHighLevel=True)
    if trend == "stack-calibrated":
        return dict(residualCoverage=.98)
    return dict(aggregate=trend.removeprefix("stack-")) if trend.startswith("stack-") else None


def performance(worker, out, rounds):
    rows = []
    for trend, days, step in (("weekly", 7, 60), ("daily", 7, 60), ("stack-median", 7, 60),
                              ("stack-average", 7, 60), ("stack-calibrated", 7, 60),
                              ("stack-events", 7, 60), ("stack-breakout", 7, 60),
                              ("stack-reduce", 7, 60), ("stack-guard", 14, 60), ("weekly", 28, 60),
                              ("weekly", 90, 60), ("weekly", 7, 300), ("weekly", 7, 10)):
        inputs = workload(step, days)
        expected = None
        stack = stack_params(trend)
        for threads in (1, 8):
            (run,), digest = replay(worker, inputs, (trend, days, 2), threads, rounds, time_stack=stack)
            ns = sorted(run["ns"])
            if (len(ns) != rounds or run["history"] != inputs["first"]
                    or run["points"] != DAY // inputs["step_ms"]
                    or (expected is not None and expected != run["s"])):
                raise ValueError("Benchmark output or sample count changed")
            expected = run["s"]
            (out / f"{trend}-{days}d-{step}s-{threads}t.json").write_text(json.dumps(run))
            rows.append(dict(trend=trend, days=days, step_s=step, threads=threads, rounds=rounds,
                             history=run["history"], points=run["points"], alerts=sum(expected),
                             p50_ms=round(statistics.median(ns) / 1e6, 5),
                             p95_ms=round(ns[math.ceil(rounds * .95) - 1] / 1e6, 5),
                             peak_kib=run["peak_kib"], input_sha256=digest))
    write_csv(out / "performance.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-stack", action="store_true", help="Compare daily stacks with legacy Daily in quality replay")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--worker", type=Path, help="Use a previously built release worker")
    parser.add_argument("--suite", choices=("quality", "performance", "all"), default="all")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected positive rounds")
    if not args.worker:
        subprocess.run(["cargo", "build", "--locked", "--release", "-p", "rsod-backend",
                        "--example", "dynamics_eval"], cwd=ROOT / "rsod", check=True)
    args.output.mkdir(parents=True, exist_ok=False)
    worker = args.worker or WORKER
    if args.suite != "performance":
        quality(worker, args.output, STACK_CONFIGS if args.time_stack else CONFIGS)
    if args.suite != "quality":
        performance(worker, args.output, args.rounds)
    print(f"Results in {args.output}")


if __name__ == "__main__":
    main()
