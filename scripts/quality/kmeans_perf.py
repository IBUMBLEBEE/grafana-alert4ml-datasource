"""Run the release K-means engine and check every sample against frozen engine outputs."""
import argparse
import csv
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINES = Path(__file__).with_name("kmeans-baseline")
BINARY = ROOT / "rsod/target/release/examples/kmeans_perf"


def read_summary(path):
    with path.open() as f:
        return {(r["case"], r["phase"]): r for r in csv.DictReader(f)}


def verified_samples(data, rounds, expected):
    samples = defaultdict(list)
    for row in csv.DictReader(data.splitlines()):
        key = row["case"], row["phase"]
        ns = int(row.pop("ns"))
        reference = {k: v for k, v in expected.get(key, {}).items()
                     if k not in ("samples", "p50_us", "p95_us")}
        if row != reference:
            raise ValueError(f"Engine output or workload changed for {key}: {row}")
        samples[key].append(ns)
    if samples.keys() != expected.keys() or any(len(v) != rounds for v in samples.values()):
        raise ValueError("Incomplete K-means measurements")
    return samples


def storage_expectations(baseline):
    # A database restore must reproduce the preceding roll without training.
    rows = {}
    for (case, phase), row in baseline.items():
        rows[case, phase] = row
        if phase == "roll":
            rows[case, "restore"] = dict(row, phase="restore", trained="0", reused="18")
    return rows


def report(path, samples, baseline, *, compare=True):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(baseline.values())), lineterminator="\n")
        writer.writeheader()
        for key, ref in baseline.items():
            times = sorted(samples[key])
            p50 = statistics.median(times) / 1000
            p95 = times[math.ceil(0.95 * len(times)) - 1] / 1000
            writer.writerow(dict(ref, samples=len(times), p50_us=f"{p50:.3f}", p95_us=f"{p95:.3f}"))
            delta = ""
            if compare:
                delta = f"{p50 / float(ref['p50_us']) - 1:+6.1%} {p95 / float(ref['p95_us']) - 1:+6.1%}"
            print(f"{key[0]:15} {key[1]:8} {p50:9.2f} {p95:9.2f} us  {delta}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--baseline", choices=("v1", "v2"), default="v2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-bin", type=Path, help="Alternate runs with a saved binary")
    mode.add_argument("--storage", action="store_true", help="Compare SQLite with RSOD_TEST_PG_A")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/kmeans-perf")
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if min(args.batches, args.rounds) < 1:
        parser.error("batches and rounds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = read_summary(BASELINES / f"{args.baseline}.csv")
    runs = [("current", args.binary)]
    if args.reference_bin:
        runs.insert(0, ("reference", args.reference_bin))
    if args.storage:
        runs = [("sqlite", args.binary), ("postgres", args.binary)]
        baseline = storage_expectations(baseline)
    results = {name: defaultdict(list) for name, _ in runs}
    for _ in range(args.batches):
        for name, binary in runs:
            cmd = [binary, str(args.rounds)]
            if args.storage:
                cmd.append(name)
            data = subprocess.check_output(cmd, text=True)
            for key, times in verified_samples(data, args.rounds, baseline).items():
                results[name][key].extend(times)
        runs.reverse()
    for name, samples in results.items():
        change = "" if name == "sqlite" else "       ΔP50    ΔP95"
        print(f"{name:15} phase       P50       P95{change}")
        path = args.output / f"{name}.csv"
        report(path, samples, baseline, compare=name != "sqlite")
        if name in ("reference", "sqlite"):
            baseline = read_summary(path)


if __name__ == "__main__":
    main()
