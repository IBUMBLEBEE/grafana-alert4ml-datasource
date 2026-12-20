"""Paired timeStack scale check. Optionally check an archived binary against the disabled feature."""

import argparse
import math
import random
from collections import defaultdict
from pathlib import Path

from dynamics_eval import DAY, WORKER, clean_history, real_cases, write_csv
from dynamics_incidents import series
from dynamics_kpi import REDUCE, decisions, finals, measure, summarize
from metrics import runs


def paired(old, new, inputs, stack):
    original, baseline = decisions(new, inputs, stack)
    if old and (original, baseline) != decisions(old, inputs, stack):
        raise ValueError("Disabling the repeated spike limit changed existing results")
    fixed, candidate = decisions(new, inputs, dict(stack, limitRepeatedSpikes=True))
    changes = []
    for a, b in zip(baseline, candidate, strict=True):
        if a["pos"] != b["pos"] or a["pred"] != b["pred"]:
            raise ValueError("Changed timestamps or center")
        for i, (lo, hi, l, h, x, y) in enumerate(zip(
                a["lo"], a["hi"], b["lo"], b["hi"], a["s"], b["s"], strict=True)):
            if ((lo is None) != (l is None) or (hi is None) != (h is None)
                    or (x != y and (x, y) != (0, 1))):
                raise ValueError("Removed signal or changed availability")
            if (l, h) == (lo, hi):
                if x != y:
                    raise ValueError("Changed a signal without changing bounds")
                continue
            if l < lo or h > hi or l > h or (l != lo and h != hi):
                raise ValueError("Expected a one-sided cap")
            changes.append(a["pos"] + i - inputs["first"])
    return original, fixed, changes


def regression(before, after):
    return (after["new_fp"] or after["lost"] or after["later"]
            or after["false_starts"] > before["false_starts"]
            or after["false_runs"] > before["false_runs"])


def compare(old, new, cases, name, output):
    rows, details, failures = [], [], []
    groups = defaultdict(list)
    for key, inputs, labels in cases:
        print(name, key, flush=True)
        first = inputs["first"]
        ts = inputs["times"][first:]
        for config, stack in (("default", {}), ("reduce", REDUCE)):
            ref, result, changes = paired(old, new, inputs, stack)
            for method, flags in [("before", ref), ("after", result)]:
                r = measure(flags, labels, ts, inputs["step_ms"], ref,
                            event_ranges=runs(labels) if name == "nab" else None)
                r["capped"] = len(changes) if method == "after" else 0
                groups[config, method].append(r)
                rows.append(dict(config=config, **summarize(key, method, [r])))
            if name == "stress" and key.startswith("repeat-"):
                n = DAY // inputs["step_ms"]
                for d in (2, 3):
                    i = d*n + n//2
                    if (ref[i], result[i]) != (0, 1):
                        raise ValueError(f"Expected to recover spike {d+1} on {key} {config}")
            if regression(groups[config, "before"][-1], groups[config, "after"][-1]):
                failures.append((name, key, config))
            for i in changes:
                if ref[i] != result[i]:
                    details.append(dict(config=config, source=key, time_ms=ts[i], label=labels[i]))
    write_csv(output / f"{name}-series.csv", rows)
    write_csv(output / f"{name}-summary.csv", [
        dict(config=k, **summarize("micro", method, group),
             more_false_starts=sum(a["false_starts"] > b["false_starts"]
                                   for a, b in zip(group, groups[k, "before"])))
        for (k, method), group in groups.items()])
    if details:
        write_csv(output / f"{name}-changes.csv", details)
    return failures


def stress():
    """Hold seasonality and noise fixed across repeat, recovery and sustained shifts."""
    for minutes in (1, 5, 60):
        step = minutes * 60000
        n = DAY // step
        first = 8 * n
        for seed in range(4):
            shift = (1 if seed % 2 else -1) * (12 if seed >= 2 else 6)
            rng = random.Random(283700 + seed)
            normal = [100 + 10 * math.sin(math.tau * i / n) + rng.gauss(0, 1) for i in range(25*n)]
            for case in ("repeat", "noisy", "decline", "regular", "6h", "9d"):
                size = {"6h": n//4, "9d": 9*n}.get(case, 0)
                length = size + 8*n
                labels = [0]*length
                if size:
                    values = normal[:first+length]
                    for i in range(size):
                        values[first+i] += shift
                        labels[i] = 1
                else:
                    values = normal[:first+length] if case == "noisy" else [100.]*(first+length)
                    for d in range(-8 if case == "regular" else 0, 8 if case == "regular" else 4):
                        i = d*n + n//2
                        values[first+i] += shift * (.75 if case == "decline" and d >= 2 else 1)
                        if case in ("repeat", "noisy") or (case == "decline" and d < 2):
                            labels[i] = 1
                inputs = dict(times=list(range(0, len(values)*step, step)), values=values,
                              first=first, step_ms=step)
                yield f"{case}-{minutes}m-{seed}", inputs, labels


def controls(old, new, output):
    local = ((f"{g}-{k}", v, y) for cases in (real_cases(), clean_history()) for g, k, v, y in cases)
    failures = compare(old, new, local, "local", output)
    failures.extend(compare(old, new, stress(), "stress", output))
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path)
    p.add_argument("--worker", type=Path, default=WORKER)
    p.add_argument("--finals", type=Path, required=True)
    p.add_argument("--nab", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    failures = controls(args.before, args.worker, args.output)
    failures.extend(compare(args.before, args.worker, series(args.nab), "nab", args.output))
    cases = ((k, v, y) for k, v, y, _ in finals(args.finals))
    failures.extend(compare(args.before, args.worker, cases, "kpi", args.output))
    if failures:
        raise SystemExit(f"Regression in paired replay: {failures}")


if __name__ == "__main__":
    main()
